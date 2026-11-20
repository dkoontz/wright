"""Hardware-free tests for scripts/mixed_load_bench.py.

The mixed section is the interesting part: the sample rows come from token arrival times rather
than from the sampler, so the windows and the phase labels are pure functions of a timeline.
These tests pin that arithmetic and the metric and prompt helpers. No server runs.
"""

import argparse
import asyncio
import json
import time

import httpx

from scripts.mixed_load_bench import (
    Session,
    Stream,
    consume,
    mixed_report,
    normalize_url,
    parse_metrics,
    phase_at,
    rate,
    words_text,
)


def session(report_seconds=1.0) -> Session:
    return Session(
        client=httpx.AsyncClient(),
        url="http://test",
        args=argparse.Namespace(report_seconds=report_seconds),
    )


def arrivals(start: float, count: int, step: float = 0.1) -> list[float]:
    return [start + index * step for index in range(count)]


def test_normalize_url_accepts_a_root_or_an_openai_base():
    assert normalize_url("http://host:8083") == "http://host:8083"
    assert normalize_url("http://host:8083/") == "http://host:8083"
    assert normalize_url("http://host:8083/v1") == "http://host:8083"
    assert normalize_url("http://host:8083/v1/") == "http://host:8083"
    assert normalize_url("http://host:8083/openai/v1") == "http://host:8083/openai"


def test_words_text_keeps_the_word_count_and_a_new_wordmark():
    first = words_text(500)
    second = words_text(500)
    assert len(first.split("\n\n", 1)[1].split()) == 500
    assert first.split()[0] != second.split()[0]


def test_parse_metrics_sums_decode_modes_and_reads_counts():
    text = "\n".join(
        [
            "# HELP resin:realtime_tokens_total live token work",
            'resin:realtime_tokens_total{mode="decode",rank="0"} 100',
            'resin:realtime_tokens_total{mode="decode",rank="1"} 50',
            'resin:realtime_tokens_total{mode="prefill_compute",rank="0"} 9000',
            "resin:num_running_reqs 3",
            "resin:num_queue_reqs 1",
        ]
    )
    values = parse_metrics(text)
    assert values["decode_tokens"] == 150.0
    assert values["running"] == 3.0
    assert values["queued"] == 1.0


def test_phase_at_keeps_the_last_event_at_or_before_the_time():
    events = [(100.0, "start"), (101.5, "add-heavy-1"), (103.0, "heavy-1-done")]
    assert phase_at(events, 100.0) == "start"
    assert phase_at(events, 101.4) == "start"
    assert phase_at(events, 101.5) == "add-heavy-1"
    assert phase_at(events, 104.0) == "heavy-1-done"


def test_rate_divides_the_tokens_of_every_stream_by_the_window():
    first = Stream(label="d1", kind="decode", sent=0.0, arrivals=arrivals(10.0, 10))
    second = Stream(label="d2", kind="decode", sent=0.0, arrivals=arrivals(10.0, 10))
    assert rate([first, second], 10.0, 11.0) == 20.0
    assert rate([first, second], 11.0, 12.0) == 0.0
    assert rate([first, second], 11.0, 11.0) is None


def test_mixed_report_bins_tokens_by_arrival_time_and_names_the_phase():
    bench = session()
    start = 100.0
    bench.events = [(start, "start"), (start + 1.5, "add-heavy-1")]
    bench.ended = start + 3.0
    decode = [
        Stream(label="d1", kind="decode", sent=start, arrivals=arrivals(start, 10)),
        Stream(label="d2", kind="decode", sent=start, arrivals=arrivals(start, 10)),
    ]
    heavy = Stream(
        label="h1",
        kind="prefill",
        sent=start + 1.5,
        prompt_tokens=1000,
        arrivals=[start + 2.0],
        finished=start + 2.5,
    )
    report = mixed_report(bench, decode, [heavy])

    assert [bin_["t"] for bin_ in report["bins"]] == [0.0, 1.0, 2.0]
    assert [bin_["phase"] for bin_ in report["bins"]] == [
        "start",
        "start",
        "add-heavy-1",
    ]
    # The event that a window misses in its phase column stays visible in the event column.
    assert report["bins"][1]["events"] == ["add-heavy-1"]
    assert report["bins"][0]["events"] == ["start"]
    assert report["bins"][2]["events"] == []

    # Ten tokens of each stream inside the first second.
    assert report["bins"][0]["decode_tokens"] == 20
    assert report["bins"][0]["decode_tokens_per_s"] == 20.0
    assert report["bins"][0]["streams"] == {"d1": 10.0, "d2": 10.0}
    assert report["bins"][1]["decode_tokens"] == 0
    assert report["bins"][1]["heavy_running"] == 1
    assert report["bins"][1]["heavy_prefilling"] == 1
    assert report["bins"][2]["heavy_running"] == 1
    assert report["bins"][2]["heavy_prefilling"] == 0

    summary = report["heavy_streams"][0]
    assert summary["ttft_s"] == 0.5
    assert summary["prefill_tokens_per_s"] == 2000.0
    # The window before the heavy stream holds the last five tokens of each decode stream.
    assert summary["decode_tokens_per_s_before"] == 10.0
    assert summary["decode_tokens_per_s_during"] == 0.0
    assert report["decode_streams_ended_early"] == []


def test_mixed_report_marks_a_decode_stream_that_ended():
    bench = session()
    start = 10.0
    bench.events = [(start, "start")]
    bench.ended = start + 2.0
    stopped = Stream(
        label="d1", kind="decode", sent=start, arrivals=arrivals(start, 3),
        finished=start + 0.3,
    )
    running = Stream(
        label="d2", kind="decode", sent=start, arrivals=arrivals(start, 20)
    )
    report = mixed_report(bench, [stopped, running], [])
    assert report["decode_streams_ended_early"] == ["d1"]


def test_consume_counts_one_token_for_each_content_or_reasoning_chunk():
    lines = [
        {"choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"reasoning_content": "think"}}]},
        {"choices": [{"delta": {"reasoning": "more"}}]},
        {"choices": [{"delta": {"content": "answer"}}]},
        {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}},
    ]
    payload = "".join(f"data: {json.dumps(line)}\n\n" for line in lines)
    payload += "data: [DONE]\n\n"

    async def run():
        async def handle(request):
            return httpx.Response(200, text=payload)

        stream = Stream(label="d1", kind="decode", sent=time.perf_counter())
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await consume(client, "http://test", {}, stream)
        return stream

    stream = asyncio.run(run())
    assert len(stream.arrivals) == 3
    assert stream.usage["prompt_tokens"] == 7
    assert stream.error is None
    assert stream.finished is not None


def test_consume_records_a_refused_request():
    async def run():
        async def handle(request):
            return httpx.Response(400, json={"error": {"message": "too long"}})

        stream = Stream(label="h1", kind="prefill", sent=time.perf_counter())
        async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
            await consume(client, "http://test", {}, stream)
        return stream

    stream = asyncio.run(run())
    assert stream.error is not None and "HTTP 400" in stream.error
    assert stream.arrivals == []
    assert stream.finished is not None
