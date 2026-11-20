# /// script
# requires-python = ">=3.11"
# dependencies = ["httpx>=0.28,<1"]
# ///
"""Measure prefill, decode, and decode while prompt processing runs.

uv run scripts/mixed_load_bench.py http://127.0.0.1:8083 --output artifacts/mixed.json

The script attaches to a running server. It does not start one. It runs three sections:

1. Prefill at c=1: one request at each word count, with `max_tokens` 1. Reports TTFT and prompt
   tokens per second.
2. Decode at c=4: four streams with a prompt that generates a long answer. Reports the total
   decode rate after a warmup.
3. Mixed at c=4: two decode streams run throughout. One prompt-heavy stream starts, finishes,
   and then two prompt-heavy streams start together. A sampler records the rate every interval
   for the whole section, so the samples during prompt processing are part of the result.
   `--decode-max-tokens` must outlast this section, which takes about the warmup plus three
   times `--phase-seconds` plus the time of the three prompt-heavy requests.

The sampler does not pause for prompt processing. Each sample covers the interval that ends at
its timestamp. The report groups the samples into `--report-seconds` windows. Token arrival
times come from the stream, so a window of any width is exact.

Notes:

- The server must stream one token per chunk: `--stream-interval 1`, which is the default.
- DeepSeek-V4.1-Flash makes drafts only on decode steps of 2 requests or fewer. Thus in section 3
  the two decode streams lose DSpark drafts as soon as a prompt-heavy stream joins them. Part of
  the drop is that loss, not only the prefill work.
- A prompt-heavy stream stays in the prefix cache after it ends, so later samples decode with a
  fuller cache.
- Every prompt starts with a random word, so the prefix cache cannot serve it.
- The prompts are made of whole words, so the token counts are approximate. The script reports
  the exact count from `/tokenize`, and it shortens a prompt that does not fit `--context-limit`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import httpx

PASSAGE = (
    "The river ran past the old mill, and the wheel turned through the night. Each morning "
    "the miller walked the bank, counted the sacks, and wrote the numbers in a book. "
)
PASSAGE_WORDS = PASSAGE.split()
DECODE_PROMPT = (
    "Write a complete technical reference of about ten thousand words on the history, design "
    "and failure modes of cargo ships. Use numbered chapters. Write no preamble and no closing "
    "summary. Do not use any tools."
)
SUMMARIZE = "Summarize the text above in one sentence."


@dataclass
class Stream:
    """One streaming request: when it started, when each token arrived, and how it ended."""

    label: str
    kind: str  # "decode" or "prefill"
    sent: float
    prompt_tokens: int | None = None
    arrivals: list[float] = field(default_factory=list)
    finished: float | None = None
    usage: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def first(self) -> float | None:
        return self.arrivals[0] if self.arrivals else None

    @property
    def ttft(self) -> float | None:
        return None if self.first is None else self.first - self.sent

    @property
    def ok(self) -> bool:
        return self.error is None and bool(self.arrivals)

    def tokens_between(self, start: float, end: float) -> int:
        return sum(1 for at in self.arrivals if start <= at < end)


@dataclass
class Session:
    """The streams, the phase events and the samples of one section, on one clock."""

    client: httpx.AsyncClient
    url: str
    args: argparse.Namespace
    phase: str = "start"
    streams: list[Stream] = field(default_factory=list)
    tasks: list[asyncio.Task] = field(default_factory=list)
    events: list[tuple[float, str]] = field(default_factory=list)
    samples: list[dict] = field(default_factory=list)
    started: float = field(default_factory=time.perf_counter)
    ended: float | None = None

    def mark(self, label: str) -> None:
        self.phase = label
        self.events.append((time.perf_counter(), label))

    def start(self, label: str, kind: str, body: dict) -> Stream:
        stream = Stream(label=label, kind=kind, sent=time.perf_counter())
        self.streams.append(stream)
        self.tasks.append(asyncio.create_task(consume(self.client, self.url, body, stream)))
        return stream

    def close(self) -> None:
        self.ended = time.perf_counter()
        for task in self.tasks:
            task.cancel()


def chat_body(model: str, content: str, max_tokens: int, effort: str | None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort:
        body["reasoning_effort"] = effort
    return body


def words_text(words: int) -> str:
    """About `words` words of prose, behind a random word that the prefix cache cannot hold."""
    repeats = max(1, math.ceil(words / len(PASSAGE_WORDS)))
    body = " ".join((PASSAGE_WORDS * repeats)[:words])
    return f"wordmark-{secrets.token_hex(6)}. {SUMMARIZE}\n\n{body}"


async def consume(
    client: httpx.AsyncClient, url: str, body: dict, stream: Stream
) -> None:
    """Read one event stream and record the time of each token. A chunk with reasoning or text
    is one token, because the server streams one token per chunk."""
    try:
        async with client.stream(
            "POST", f"{url}/v1/chat/completions", json=body
        ) as response:
            if response.status_code >= 400:
                raw = (await response.aread()).decode(errors="replace")
                stream.error = f"HTTP {response.status_code}: {raw[:300]}"
                return
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    stream.error = str(chunk["error"])[:300]
                if chunk.get("usage"):
                    stream.usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if choices and any(
                    (choices[0].get("delta") or {}).get(key)
                    for key in ("content", "reasoning_content", "reasoning")
                ):
                    stream.arrivals.append(time.perf_counter())
    except (httpx.HTTPError, json.JSONDecodeError) as error:
        stream.error = repr(error)[:300]
    finally:
        stream.finished = time.perf_counter()


async def model_name(client: httpx.AsyncClient, url: str) -> str:
    response = await client.get(f"{url}/v1/models")
    response.raise_for_status()
    return response.json()["data"][0]["id"]


def normalize_url(url: str) -> str:
    """The server root, without a trailing slash or a `/v1` suffix. The OpenAI paths start at
    `/v1`, but `/tokenize` and `/metrics` do not."""
    base = url.rstrip("/")
    if base.endswith("/v1"):
        base = base[: -len("/v1")]
    return base


async def probe(client: httpx.AsyncClient, url: str, model: str, args) -> dict:
    """One short request to learn whether each chunk holds one token. A wider interval makes
    the arrival times coarse, and the prefill windows short."""
    body = chat_body(model, "Write the numbers from 1 to 16, one on each line.", 16, args.effort)
    stream = Stream(label="probe", kind="probe", sent=time.perf_counter())
    await consume(client, url, body, stream)
    tokens = int(stream.usage.get("completion_tokens") or 0)
    return {"chunks": len(stream.arrivals), "output_tokens": tokens, "error": stream.error}


async def token_count(
    client: httpx.AsyncClient, url: str, body: dict
) -> int:
    """The exact prompt tokens of a chat body, from the server's own recipe and tokenizer."""
    response = await client.post(f"{url}/tokenize", json=body)
    response.raise_for_status()
    return int(response.json()["count"])


async def prompt_body(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    words: int,
    max_tokens: int,
    effort: str | None,
    limit: int,
) -> tuple[dict, int, int]:
    """A prompt body of about `words` words, its exact prompt tokens, and the words it kept.
    A prompt that does not fit `limit` loses words until it fits."""
    kept = max(1, words)
    body = chat_body(model, words_text(kept), max_tokens, effort)
    count = await token_count(client, url, body)
    for _ in range(4):
        if count + max_tokens <= limit or kept <= 1:
            break
        kept = max(1, int(kept * limit / (count + max_tokens)) - 1)
        body = chat_body(model, words_text(kept), max_tokens, effort)
        count = await token_count(client, url, body)
    return body, count, kept


def words_body(model: str, words: int, max_tokens: int, effort: str | None) -> dict:
    """A new prompt with the same word count and a new wordmark of its own."""
    return chat_body(model, words_text(words), max_tokens, effort)


def parse_metrics(text: str) -> dict[str, float]:
    """The counters of interest from the Prometheus text view."""
    values: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name, _, raw = line.rpartition(" ")
        if not name:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if name.startswith("resin:realtime_tokens_total") and 'mode="decode"' in name:
            values["decode_tokens"] = values.get("decode_tokens", 0.0) + value
        elif name.startswith("resin:num_running_reqs"):
            values["running"] = values.get("running", 0.0) + value
        elif name.startswith("resin:num_queue_reqs"):
            values["queued"] = values.get("queued", 0.0) + value
    return values


async def sample_loop(session: Session) -> None:
    """Record one sample each interval for the life of the session. The timestamps are absolute,
    so the report can regroup these samples into windows of any width."""
    interval = session.args.sample_seconds
    next_at = time.perf_counter()
    previous: dict[str, int] = {}
    previous_at = next_at
    while True:
        now = time.perf_counter()
        counts = {s.label: len(s.arrivals) for s in session.streams}
        try:
            response = await session.client.get(f"{session.url}/metrics", timeout=5.0)
            metrics = parse_metrics(response.text) if response.status_code == 200 else {}
        except httpx.HTTPError:
            metrics = {}
        session.samples.append(
            {"t": now, "phase": session.phase, "tokens": counts, "metrics": metrics}
        )
        if session.args.progress:
            kinds = {s.label: s.kind for s in session.streams}
            gained = sum(
                count - previous.get(label, 0)
                for label, count in counts.items()
                if kinds.get(label) == "decode"
            )
            span = max(now - previous_at, 1e-9)
            print(
                f"[sample] t={now - session.started:6.1f} s {session.phase:<14} "
                f"decode {gained / span:6.1f} tok/s, {metrics.get('running', 0):.0f} "
                f"running, {metrics.get('queued', 0):.0f} queued",
                flush=True,
            )
        previous = counts
        previous_at = now
        next_at += interval
        await asyncio.sleep(max(0.0, next_at - time.perf_counter()))


async def wait_until(predicate, timeout: float, what: str) -> None:
    deadline = time.perf_counter() + timeout
    while not predicate():
        if time.perf_counter() > deadline:
            raise RuntimeError(f"timed out after {timeout:.0f} s waiting for {what}")
        await asyncio.sleep(0.05)


async def wait_for(stream: Stream, timeout: float) -> None:
    await wait_until(lambda: stream.finished is not None, timeout, stream.label)
    if stream.error:
        raise RuntimeError(f"{stream.label}: {stream.error}")


def stream_record(stream: Stream) -> dict:
    return {
        "label": stream.label,
        "kind": stream.kind,
        "ok": stream.ok,
        "error": stream.error,
        "prompt_tokens": stream.prompt_tokens,
        "output_tokens": len(stream.arrivals),
        "ttft_s": stream.ttft,
        "seconds": (stream.finished or time.perf_counter()) - stream.sent,
        "usage": stream.usage,
    }


async def prefill_section(client, url, model, args) -> list[dict]:
    """One request at each word count. `max_tokens` 1 keeps the time to the first token close to
    the prefill time."""
    rows = []
    for words in args.prefill_words:
        session = Session(client, url, args)
        session.mark(f"prefill-{words}")
        try:
            body, count, kept = await prompt_body(
                client, url, model, words, args.prefill_max_tokens, args.effort,
                args.context_limit,
            )
            stream = session.start(f"prefill-{words}", "prefill", body)
            stream.prompt_tokens = count
            await wait_for(stream, args.timeout)
            ttft = stream.ttft or 0.0
            row = {
                "words_requested": words,
                "words_sent": kept,
                "prompt_tokens": count,
                "ttft_s": ttft,
                "prompt_tokens_per_s": count / ttft if ttft > 0 else None,
                "ok": stream.ok,
                "error": stream.error,
            }
        except (RuntimeError, httpx.HTTPError) as error:
            row = {"words_requested": words, "ok": False, "error": str(error)[:300]}
        session.close()
        await asyncio.gather(*session.tasks, return_exceptions=True)
        rows.append(row)
        print(
            f"[prefill] {words:>7} words: {row.get('prompt_tokens') or 0:>7} tokens, "
            f"TTFT {show(row.get('ttft_s'), 2)} s, "
            f"{show(row.get('prompt_tokens_per_s'), 0)} tok/s"
            + (f", ERROR {row['error']}" if row.get("error") else ""),
            flush=True,
        )
    return rows


async def decode_section(client, url, model, args) -> dict:
    """Four streams with a long answer. The window starts after the warmup tokens, and ends when
    the first stream ends or after `--decode-seconds`."""
    session = Session(client, url, args)
    session.mark("decode")
    sampler = asyncio.create_task(sample_loop(session))
    try:
        body = chat_body(model, DECODE_PROMPT, args.decode_max_tokens, args.effort)
        streams = [
            session.start(f"d{index + 1}", "decode", body)
            for index in range(args.decode_streams)
        ]
        deadline = time.perf_counter() + args.timeout
        await wait_until(
            lambda: all(len(s.arrivals) >= args.warmup_tokens for s in streams)
            or any(s.finished is not None for s in streams),
            args.timeout,
            "the decode streams to start",
        )
        if any(s.finished is not None for s in streams):
            errors = [s.error for s in streams if s.error]
            raise RuntimeError(
                f"a decode stream ended during warmup: {errors or 'no error'}"
            )
        started = time.perf_counter()
        if args.decode_seconds > 0:
            await asyncio.sleep(args.decode_seconds)
        else:
            await wait_until(
                lambda: any(s.finished is not None for s in streams),
                max(0.0, deadline - time.perf_counter()),
                "a decode stream to end",
            )
        ended = time.perf_counter()
    finally:
        session.close()
        await asyncio.gather(*session.tasks, return_exceptions=True)
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    tokens = sum(s.tokens_between(started, ended) for s in streams)
    duration = ended - started
    return {
        "streams": [stream_record(s) for s in streams],
        "seconds": duration,
        "tokens": tokens,
        "tokens_per_s": tokens / duration if duration > 0 else None,
        "per_stream_tokens_per_s": [
            s.tokens_between(started, ended) / duration if duration > 0 else None
            for s in streams
        ],
        "stream_errors": [s.error for s in streams if s.error],
    }


async def mixed_section(client, url, model, args) -> dict:
    """Two decode streams run throughout. One prompt-heavy stream starts and ends. Then two
    prompt-heavy streams start together and end. The sampler runs from the first stream to the
    last, so the prompt processing is measured, not skipped."""
    session = Session(client, url, args)
    sampler = asyncio.create_task(sample_loop(session))
    decode = []
    heavy = []
    try:
        session.mark("start")
        body = chat_body(model, DECODE_PROMPT, args.decode_max_tokens, args.effort)
        decode = [session.start(f"d{index + 1}", "decode", body) for index in range(2)]
        await wait_until(
            lambda: all(len(s.arrivals) >= args.warmup_tokens for s in decode)
            or any(s.finished is not None for s in decode),
            args.timeout,
            "the decode streams to start",
        )
        if any(s.finished is not None for s in decode):
            errors = [s.error for s in decode if s.error]
            raise RuntimeError(
                f"a decode stream ended during warmup: {errors or 'no error'}"
            )

        session.mark("decode-only-1")
        await asyncio.sleep(args.phase_seconds)

        heavy_body, count, kept = await prompt_body(
            client, url, model, args.heavy_words, args.heavy_max_tokens, args.effort,
            args.context_limit,
        )
        session.mark("add-heavy-1")
        one = session.start("h1", "prefill", heavy_body)
        one.prompt_tokens = count
        await wait_for(one, args.timeout)
        session.mark("heavy-1-done")
        heavy.append(one)
        print(
            f"[mixed] heavy 1: {count:,} tokens, TTFT {one.ttft or 0:.2f} s",
            flush=True,
        )
        await asyncio.sleep(args.phase_seconds)

        session.mark("add-heavy-2")
        pair = []
        for label in ("h2", "h3"):
            # A new random wordmark gives each prompt its own prefix, so the cache cannot
            # serve the second and the third from the first.
            stream = session.start(
                label, "prefill",
                words_body(model, kept, args.heavy_max_tokens, args.effort),
            )
            stream.prompt_tokens = count
            pair.append(stream)
        for stream in pair:
            await wait_for(stream, args.timeout)
        heavy.extend(pair)
        session.mark("heavy-2-done")
        print(
            f"[mixed] heavy 2 and 3: {count:,} tokens each, TTFT "
            f"{', '.join(f'{s.ttft or 0:.2f}' for s in pair)} s",
            flush=True,
        )
        await asyncio.sleep(args.phase_seconds)
        session.mark("end")
    finally:
        session.close()
        await asyncio.gather(*session.tasks, return_exceptions=True)
        sampler.cancel()
        await asyncio.gather(sampler, return_exceptions=True)
    report = mixed_report(session, decode, heavy)
    report["heavy_words_sent"] = kept
    return report


def phase_at(events: list[tuple[float, str]], at: float) -> str:
    label = events[0][1]
    for when, name in events:
        if when <= at:
            label = name
        else:
            break
    return label


def mixed_report(session: Session, decode: list[Stream], heavy: list[Stream]) -> dict:
    """One row for each window of `report_seconds`, built from the token arrival times."""
    width = session.args.report_seconds
    start = session.events[0][0]
    end = session.ended or time.perf_counter()
    bins = []
    at = start
    while at < end - 1e-9:
        stop = min(at + width, end)
        row = {
            "t": at - start,
            "seconds": stop - at,
            "phase": phase_at(session.events, at),
            "decode_tokens": 0,
            "decode_tokens_per_s": 0.0,
            "server_decode_tokens_per_s": metrics_rate(session.samples, at, stop),
            "streams": {},
            "events": [
                label for when, label in session.events if at <= when < stop
            ],
            "heavy_prefilling": 0,
            "heavy_running": 0,
        }
        for stream in decode:
            count = stream.tokens_between(at, stop)
            row["streams"][stream.label] = count / row["seconds"]
            row["decode_tokens"] += count
        row["decode_tokens_per_s"] = row["decode_tokens"] / row["seconds"]
        for stream in heavy:
            ends = stream.finished if stream.finished is not None else stop
            live = stream.sent <= stop and ends >= at
            if live:
                row["heavy_running"] += 1
                if stream.first is None or stream.first > at:
                    row["heavy_prefilling"] += 1
        bins.append(row)
        at = stop

    summaries = []
    for stream in heavy:
        window = (stream.sent, stream.first or stream.sent)
        before = (window[0] - width, window[0])
        after_end = stream.finished or window[1]
        summaries.append(
            {
                "label": stream.label,
                "prompt_tokens": stream.usage.get("prompt_tokens")
                or stream.prompt_tokens,
                "ttft_s": stream.ttft,
                "prefill_tokens_per_s": (
                    stream.prompt_tokens / (window[1] - window[0])
                    if stream.prompt_tokens and window[1] > window[0]
                    else None
                ),
                "decode_tokens_per_s_before": rate(decode, *before),
                "decode_tokens_per_s_during": rate(decode, *window),
                "decode_tokens_per_s_after": rate(decode, after_end, after_end + width),
            }
        )
    return {
        "decode_streams": [stream_record(s) for s in decode],
        "heavy_streams": summaries,
        "events": [
            {"t": when - start, "label": label} for when, label in session.events
        ],
        "bins": bins,
        "samples": [
            {**sample, "t": sample["t"] - start} for sample in session.samples
        ],
        "decode_streams_ended_early": [
            s.label for s in decode if s.finished is not None
        ],
        "stream_errors": [s.error for s in decode + heavy if s.error],
    }


def rate(streams: list[Stream], start: float, end: float) -> float | None:
    if end <= start:
        return None
    return sum(s.tokens_between(start, end) for s in streams) / (end - start)


def metrics_rate(samples: list[dict], start: float, end: float) -> float | None:
    """Decode rate from the server counters between two samples of the window."""
    inside = [s for s in samples if start <= s["t"] <= end]
    first = next(
        (s for s in reversed(samples) if s["t"] <= start and "decode_tokens" in s["metrics"]),
        None,
    )
    last = next(
        (s for s in reversed(inside) if "decode_tokens" in s["metrics"]), None
    )
    if first is None or last is None or last["t"] <= first["t"]:
        return None
    delta = last["metrics"]["decode_tokens"] - first["metrics"]["decode_tokens"]
    return delta / (last["t"] - first["t"])


def show(value, digits: int = 1) -> str:
    return "-" if value is None else f"{value:,.{digits}f}"


def print_prefill(rows: list[dict]) -> None:
    print("\n**Prefill, 1 request**\n")
    print("| Words | Prompt tokens | TTFT (s) | Prompt tok/s |")
    print("|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row['words_requested']:,} | {row.get('prompt_tokens', '-')} "
            f"| {show(row.get('ttft_s'), 2)} | {show(row.get('prompt_tokens_per_s'), 0)} |"
        )


def print_decode(report: dict) -> None:
    print(f"\n**Decode, {len(report['streams'])} requests**\n")
    print("| Stream | Output tokens | Seconds | Tok/s | TTFT (s) |")
    print("|---|---:|---:|---:|---:|")
    for stream, speed in zip(
        report["streams"], report["per_stream_tokens_per_s"], strict=False
    ):
        print(
            f"| {stream['label']} | {stream['output_tokens']:,} | "
            f"{show(stream['seconds'], 1)} | {show(speed)} | {show(stream['ttft_s'], 2)} |"
        )
    print(
        f"\nTotal: {report['tokens']:,} tokens in {show(report['seconds'], 1)} s, "
        f"**{show(report['tokens_per_s'])} tok/s**"
    )


def print_mixed(report: dict) -> None:
    print("\n**Mixed, 2 decode streams and 1 then 2 prompt-heavy streams**\n")
    print(
        "| Time (s) | Phase | Events | d1 tok/s | d2 tok/s | Total tok/s "
        "| Server tok/s | Heavy in flight |"
    )
    print("|---:|---|---|---:|---:|---:|---:|---:|")
    for row in report["bins"]:
        print(
            f"| {row['t']:,.0f} | {row['phase']} | {', '.join(row['events']) or '-'} "
            f"| {show(row['streams'].get('d1'))} "
            f"| {show(row['streams'].get('d2'))} | {show(row['decode_tokens_per_s'])} "
            f"| {show(row['server_decode_tokens_per_s'])} "
            f"| {row['heavy_running']} |"
        )
    print(
        "\n| Heavy | Prompt tokens | TTFT (s) | Prefill tok/s "
        "| Decode tok/s before | during | after |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|")
    for row in report["heavy_streams"]:
        print(
            f"| {row['label']} | {row['prompt_tokens']:,} | {show(row['ttft_s'], 2)} "
            f"| {show(row['prefill_tokens_per_s'], 0)} "
            f"| {show(row['decode_tokens_per_s_before'])} "
            f"| {show(row['decode_tokens_per_s_during'])} "
            f"| {show(row['decode_tokens_per_s_after'])} |"
        )
    if report["decode_streams_ended_early"]:
        print(
            f"\nDecode streams that ended early: "
            f"{', '.join(report['decode_streams_ended_early'])}. The totals above are low "
            "for the time after they ended. Raise --decode-max-tokens."
        )


async def run(args) -> dict:
    limits = httpx.Limits(max_connections=64)
    timeout = httpx.Timeout(args.timeout, connect=30.0)
    report: dict = {
        "url": args.url,
        "effort": args.effort,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "sample_seconds": args.sample_seconds,
        "report_seconds": args.report_seconds,
    }
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        args.url = normalize_url(args.url)
        model = args.model or await model_name(client, args.url)
        report["model"] = model
        print(f"[bench] {args.url}, model {model}, effort {args.effort}", flush=True)
        report["probe"] = await probe(client, args.url, model, args)
        chunks = report["probe"]["chunks"]
        tokens = report["probe"]["output_tokens"]
        if tokens and chunks and tokens != chunks:
            print(
                f"[bench] WARNING: {tokens} output tokens arrived in {chunks} chunks. Start the "
                "server with --stream-interval 1, or the sample windows are coarse.",
                flush=True,
            )
        if "prefill" in args.sections:
            report["prefill"] = await prefill_section(client, args.url, model, args)
        if "decode" in args.sections:
            report["decode"] = await decode_section(client, args.url, model, args)
        if "mixed" in args.sections:
            report["mixed"] = await mixed_section(client, args.url, model, args)
    if "prefill" in args.sections:
        print_prefill(report["prefill"])
    if "decode" in args.sections:
        print_decode(report["decode"])
    if "mixed" in args.sections:
        print_mixed(report["mixed"])
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url", help="server root, such as http://127.0.0.1:8083")
    parser.add_argument("--model", help="model name (default: the first in /v1/models)")
    parser.add_argument(
        "--effort",
        default="high",
        help="reasoning_effort of every request (default: %(default)s)",
    )
    parser.add_argument(
        "--sections",
        type=lambda text: tuple(text.split(",")),
        default=("prefill", "decode", "mixed"),
        help="sections to run (default: prefill,decode,mixed)",
    )
    parser.add_argument(
        "--prefill-words",
        type=lambda text: tuple(int(value) for value in text.split(",")),
        default=(1000, 10000, 100000),
        help="word counts of the prefill requests (default: 1000,10000,100000)",
    )
    parser.add_argument(
        "--prefill-max-tokens",
        type=int,
        default=1,
        help="reply length of a prefill request (default: %(default)s)",
    )
    parser.add_argument(
        "--decode-streams",
        type=int,
        default=4,
        help="streams in the decode section (default: %(default)s)",
    )
    parser.add_argument(
        "--decode-max-tokens",
        type=int,
        default=12000,
        help="reply limit of a decode stream, in tokens (default: %(default)s)",
    )
    parser.add_argument(
        "--decode-seconds",
        type=float,
        default=0.0,
        help="measured seconds of the decode section, 0 to stop at the first stream that ends "
        "(default: 0)",
    )
    parser.add_argument(
        "--heavy-words",
        type=int,
        default=20000,
        help="word count of a prompt-heavy stream (default: %(default)s)",
    )
    parser.add_argument(
        "--heavy-max-tokens",
        type=int,
        default=8,
        help="reply limit of a prompt-heavy stream (default: %(default)s)",
    )
    parser.add_argument(
        "--context-limit",
        type=int,
        default=131_072,
        help="prompt plus reply tokens that a prompt may not exceed (default: %(default)s)",
    )
    parser.add_argument(
        "--warmup-tokens",
        type=int,
        default=32,
        help="decode tokens before a section measures (default: %(default)s)",
    )
    parser.add_argument(
        "--phase-seconds",
        type=float,
        default=20.0,
        help="measured seconds of each decode-only phase in the mixed section "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--sample-seconds",
        type=float,
        default=1.0,
        help="seconds between samples; token times make a wider window exact (default: 1)",
    )
    parser.add_argument(
        "--report-seconds",
        type=float,
        default=5.0,
        help="width of a printed window (default: %(default)s)",
    )
    parser.add_argument("--timeout", type=float, default=1200.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--progress", action="store_true", help="print one line for each sample"
    )
    args = parser.parse_args()
    if args.sample_seconds <= 0 or args.report_seconds <= 0:
        parser.error("sample and report seconds must be positive")
    if args.context_limit < 64:
        parser.error("context limit must hold the prompt and the reply")
    unknown = set(args.sections) - {"prefill", "decode", "mixed"}
    if unknown:
        parser.error(f"unknown sections: {', '.join(sorted(unknown))}")
    report = asyncio.run(run(args))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
