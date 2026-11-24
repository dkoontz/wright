"""Probe a vision server with one image per turn, so the first bad turn shows.

uv run --no-sync python scripts/probe_vision_turns.py http://192.168.50.25:8083/v1 \\
    --turns 8 --output artifacts/vision-turns.json

Each turn adds one 100 x 100 PNG to a growing chat conversation, and the turn's
question asks only about the image in that message ("the image in this
message"), so turn k tests image k and nothing else. The probe records the
status, the answer, the grading, the token usage, the wall time and the vision
counters of every turn, and checks /health after a failed turn.

**The image does not carry its own position.** Image 1 is not labelled "1".
Labels come from a fixed permutation (``LABELS``), so the expected answer never
appears in the question. Without that, a model can grade itself correct by
copying the number out of the prompt, and a conversation that has stopped
reading new images still looks healthy.

`--question colour` asks for each image's background colour instead. The
palette was measured on the serving model, so a wrong colour is evidence of the
wrong image and not of a vague colour name. `--question number colour` asks
both. `--ask-index` also asks, at the end of the run, about every image by
position ("image 3"), which shows which image a wrong answer came from.

`--independent` sends each image in a fresh one-message conversation, so a
failure that grows with the conversation separates from a failure of one
request. `--check-first` asks about image 1 again after every turn.

Nothing but the Python standard library is needed: the PNGs are built here.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from dataclasses import dataclass, field
from pathlib import Path

# Five by seven blocky digit glyphs, so a small image still shows a clear number.
FONT = {
    "0": "01110 10001 10011 10101 11001 10001 01110",
    "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111",
    "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010",
    "5": "11111 10000 10000 11110 00001 00001 11110",
    "6": "01110 10000 10000 11110 10001 10001 01110",
    "7": "11111 00001 00010 00100 00100 00100 00100",
    "8": "01110 10001 10001 01110 10001 10001 01110",
    "9": "01110 10001 10001 01111 00001 00001 01110",
}

# Distinct, easily named backgrounds. The palette was measured on the serving model:
# each colour below came back as its own name alone in an image, so a wrong colour
# answer is evidence of the wrong image and not of a weak colour name. Muddy
# colours were dropped because the model reads them as their parent colour (a dark
# navy came back "Blue", a yellow-green came back "Green").
PALETTE = (
    ("red", (255, 0, 0)),
    ("green", (0, 170, 0)),
    ("blue", (0, 0, 255)),
    ("yellow", (255, 255, 0)),
    ("purple", (128, 0, 128)),
    ("orange", (255, 128, 0)),
    ("cyan", (0, 255, 255)),
    ("brown", (139, 69, 19)),
    ("magenta", (200, 0, 120)),
    ("grey", (128, 128, 128)),
    ("teal", (0, 128, 128)),
    ("black", (0, 0, 0)),
)

# Labels for the images, in turn order. Shuffled and non-monotonic on purpose: a model
# that has stopped reading new images still guesses an arithmetic sequence (1, 2, 3 ...
# or 2, 3, 4 ...) and looks correct. No label equals its own position either, so the
# expected answer never appears in the question.
LABELS = (
    "14",
    "3",
    "27",
    "9",
    "41",
    "7",
    "33",
    "2",
    "19",
    "8",
    "25",
    "11",
)

# Per question kind: the current-image question, the first-image question, and the words
# that name a palette colour, so a synonym is not graded wrong. The current image is
# "the image in this message", because that is the only unambiguous way to name it: a
# numbered reference lets the model answer from the prompt instead of the image.
QUESTIONS = {
    "number": (
        "What number is written in the image in this message? Answer with the number only.",
        "What number is written in the first image of this conversation? Answer with the number only.",
    ),
    "colour": (
        "What is the background colour of the image in this message? Answer with one word.",
        "What was the background colour of the first image in this conversation? Answer with one word.",
    ),
}
# How the end-of-run position questions name an image. These are asked only after the
# turns finish, so a numbered reference cannot leak into a turn's own answer.
INDEX_QUESTION = {
    "number": "What number is written in image {image}? Answer with the number only.",
    "colour": "What is the background colour of image {image}? Answer with one word.",
}
COLOUR_WORDS = {
    "magenta": ("magenta", "pink", "fuchsia"),
    "cyan": ("cyan", "turquoise", "light blue"),
    "grey": ("grey", "gray", "silver"),
    "teal": ("teal", "blue-green", "blue green"),
}
# Colour words that name a colour but not the expected one; they make an answer wrong,
# not empty. A reply with none of these ("I cannot tell") is empty.
COMMON_COLOURS = (
    "red",
    "green",
    "blue",
    "yellow",
    "purple",
    "orange",
    "cyan",
    "turquoise",
    "brown",
    "magenta",
    "pink",
    "fuchsia",
    "grey",
    "gray",
    "silver",
    "teal",
    "white",
    "black",
    "beige",
    "violet",
)

VISION_METRICS = (
    "resin:vision_images_total",
    "resin:vision_seconds_total",
    "resin:vision_cache_hits_total",
)


def chunk(tag: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def png_bytes(width: int, height: int, pixel) -> bytes:
    """Encode an RGB PNG; pixel(x, y) returns (r, g, b)."""
    raw = b"".join(
        b"\x00" + b"".join(bytes(pixel(x, y)) for x in range(width))
        for y in range(height)
    )
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )


def labeled_png(
    width: int,
    height: int | None = None,
    background: tuple[int, int, int] = (255, 255, 255),
    label: str = "1",
) -> bytes:
    """A solid background with the label centred as white blocky digits."""
    height = width if height is None else height
    scale = max(2, min(width, height) // 16)
    glyph_w, glyph_h = 6 * scale, 7 * scale
    span = len(label) * glyph_w
    ox, oy = (width - span) // 2 + scale, (height - glyph_h) // 2

    def pixel(x: int, y: int) -> tuple[int, int, int]:
        tx, ty = (x - ox) // glyph_w, (y - oy) // glyph_h
        if 0 <= tx < len(label) and 0 <= ty < 1:
            rows = FONT[label[tx]].split()
            row = (y - oy) % glyph_h // scale
            col = (x - ox) % glyph_w // scale
            if row < 7 and col < 5 and rows[row][col] == "1":
                return (255, 255, 255)
        return background

    return png_bytes(width, height, pixel)


def turn_image(args, number: int) -> bytes:
    """Turn ``number``'s image: a palette background with the turn's label on it."""
    _, rgb = PALETTE[(number - 1) % len(PALETTE)]
    label = LABELS[(number - 1) % len(LABELS)]
    width, height = args.image_size
    return labeled_png(width, height, rgb, label)


def image_part(png: bytes) -> dict:
    return {
        "type": "image_url",
        "image_url": {
            "url": "data:image/png;base64," + base64.b64encode(png).decode(),
        },
    }


def origin(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def chat_url(url: str) -> str:
    base = url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def grade(answer: str | None, expected: str) -> str:
    """Grade an answer against the number the image holds.

    "correct" is the expected number and no other number, "wrong" is only other
    numbers, "ambiguous" is several numbers including the expected one, and
    "empty" is no number at all.
    """
    if not answer or not answer.strip():
        return "empty"
    found = set(re.findall(r"\d+", answer))
    if not found:
        return "empty"
    if expected not in found:
        return "wrong"
    return "correct" if len(found) == 1 else "ambiguous"


def grade_colour(answer: str | None, expected: str) -> str:
    """Grade a colour answer: the expected colour or one of its usual names is correct."""
    if not answer or not answer.strip():
        return "empty"
    words = answer.lower()
    if any(name in words for name in COLOUR_WORDS.get(expected, (expected,))):
        return "correct"
    said_other = any(name in words for name in COMMON_COLOURS)
    return "wrong" if said_other else "empty"


def parse_metrics(text: str) -> dict[str, float]:
    """Sum each vision counter over all ranks; every rank reports the same value."""
    totals = dict.fromkeys(VISION_METRICS, 0.0)
    for line in text.splitlines():
        if line.startswith("#") or " " not in line:
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name in totals:
            totals[name] += float(line.rsplit(" ", 1)[1])
    return totals


def get_text(url: str, timeout: float) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read().decode("utf-8", "replace")
    except (urllib.error.URLError, OSError):
        return None


def post_chat(url: str, body: dict, timeout: float) -> tuple[int, bytes, float]:
    request = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read(), time.perf_counter() - started
    except urllib.error.HTTPError as error:
        return error.code, error.read(), time.perf_counter() - started
    except (urllib.error.URLError, OSError) as error:
        return 0, str(error).encode(), time.perf_counter() - started


def sse_answer(raw: bytes) -> tuple[str, dict]:
    """Join a streamed answer and read its final usage block."""
    content, usage = [], {}
    for line in raw.decode("utf-8", "replace").splitlines():
        if not line.startswith("data:"):
            continue
        payload = line[len("data:") :].strip()
        if payload == "[DONE]":
            break
        try:
            event = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            piece = (choice.get("delta") or {}).get("content")
            if isinstance(piece, str):
                content.append(piece)
    return "".join(content), usage


def blocked_answer(raw: bytes, usage: dict) -> str | None:
    """The answer text of a completed non-streamed response."""
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return None
    message = (body.get("choices") or [{}])[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        content = "".join(part.get("text", "") for part in content)
    usage.update(body.get("usage") or {})
    return content if isinstance(content, str) else None


def ask(
    url: str,
    model: str,
    messages: list,
    *,
    stream: bool,
    max_tokens: int,
    timeout: float,
) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if stream:
        body["stream_options"] = {"include_usage": True}
    status, raw, wall = post_chat(url, body, timeout)
    usage: dict = {}
    if status != 200:
        answer = None
    elif stream:
        answer, usage = sse_answer(raw)
    else:
        answer = blocked_answer(raw, usage)
    return dict(
        status=status,
        answer=answer,
        usage=usage,
        wall_seconds=round(wall, 3),
        error=None if status == 200 else raw.decode("utf-8", "replace")[:400],
    )


@dataclass
class Turn:
    number: int
    label: str
    colour: str
    result: dict = field(default_factory=dict)
    first_check: dict | None = None
    metrics: dict = field(default_factory=dict)
    server_alive: bool = True

    @property
    def failed(self) -> bool:
        """True when any question of this turn got a non-200 answer."""
        return any(item["status"] != 200 for item in self.result.values())


def pick_model(url: str, model: str | None, timeout: float) -> str:
    if model:
        return model
    text = get_text(origin(url) + "/v1/models", timeout)
    if text:
        try:
            data = json.loads(text).get("data") or []
            if data and data[0].get("id"):
                return data[0]["id"]
        except json.JSONDecodeError:
            pass
    raise SystemExit("cannot name a model: pass --model or serve GET /v1/models")


def probe(args, url: str, model: str) -> dict:
    """Run the turns, then the by-position questions, and return the report."""
    health_url = origin(url) + args.health_path
    questions = args.question
    messages: list = []
    turns = []
    for number in range(1, args.turns + 1):
        colour, rgb = PALETTE[(number - 1) % len(PALETTE)]
        label = LABELS[(number - 1) % len(LABELS)]
        turn = Turn(number, label, colour)
        image = image_part(turn_image(args, number))
        if args.independent:
            conversation = [{"role": "user", "content": [image]}]
        else:
            messages.append({"role": "user", "content": [image]})
            conversation = messages
        for kind in questions:
            answer = ask(
                url,
                model,
                [*conversation, {"role": "user", "content": QUESTIONS[kind][0]}],
                stream=args.stream,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            expected = label if kind == "number" else colour
            answer["expected"] = expected
            answer["grade"] = grader(kind)(answer["answer"], expected)
            turn.result[kind] = answer
        # The run keeps only the turn's first answer: a turn is one exchange, and the
        # extra questions of `--question number colour` are checks, not conversation.
        if not args.independent:
            messages.append(
                {
                    "role": "assistant",
                    "content": turn.result[questions[0]]["answer"] or "",
                }
            )
        if args.check_first:
            turn.first_check = first_check(args, url, model, conversation)
        turn.metrics = metrics_delta(args, url)
        turn.server_alive = get_text(health_url, args.timeout) is not None
        turns.append(turn)
        print_line(turn)
        if turn.failed and not args.keep_going:
            print(f"stopped at turn {number}: the request failed", file=sys.stderr)
            break
    by_index = (
        ask_by_index(args, url, model)
        if args.ask_index and not args.independent
        else []
    )
    return dict(
        url=url,
        model=model,
        mode="independent" if args.independent else "conversation",
        question=questions,
        stream=args.stream,
        image_size=list(args.image_size),
        messages_sent=len(messages),
        turns=[
            dict(
                turn=turn.number,
                label=turn.label,
                background=turn.colour,
                metrics=turn.metrics,
                first_check=turn.first_check,
                server_alive=turn.server_alive,
                **turn.result,
            )
            for turn in turns
        ],
        by_index=by_index,
    )


def grader(kind: str):
    """The grading function for a question kind."""
    return grade if kind == "number" else grade_colour


def metrics_delta(args, url: str) -> dict:
    """This turn's share of the vision counters, summed over ranks.

    The counters are cumulative, so the previous snapshot is kept on ``args`` and
    the difference is returned. Every rank runs the tower itself and reports the
    same value, so the summed figure is 8x one rank's work on the 8-card layout;
    it is compared between turns, never read as a count of images served.
    """
    text = get_text(origin(url) + args.metrics_path, args.timeout) or ""
    now = parse_metrics(text)
    delta = {
        name: round(now[name] - args.last_metrics[name], 3) for name in VISION_METRICS
    }
    args.last_metrics = now
    return delta


def first_check(args, url: str, model: str, conversation: list) -> dict:
    """Ask about image 1 again, so a first image that stops being visible shows."""
    kind = args.question[0]
    expected = LABELS[0] if kind == "number" else PALETTE[0][0]
    answer = ask(
        url,
        model,
        [*conversation, {"role": "user", "content": QUESTIONS[kind][1]}],
        stream=args.stream,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )
    answer["expected"] = expected
    answer["grade"] = grader(kind)(answer["answer"], expected)
    return answer


def ask_by_index(args, url: str, model: str) -> list[dict]:
    """Ask about every image of the finished conversation by its position.

    This finds where a wrong answer came from. An answer to "image 9" that names
    image 7's content means the model reads another image; an answer that names no
    image's content means image 9 was never visible.
    """
    kind = args.question[0]
    conversation = conversation_of(args)
    rows = []
    for number in range(1, args.turns + 1):
        colour, _ = PALETTE[(number - 1) % len(PALETTE)]
        label = LABELS[(number - 1) % len(LABELS)]
        expected = label if kind == "number" else colour
        answer = ask(
            url,
            model,
            [
                *conversation,
                {"role": "user", "content": INDEX_QUESTION[kind].format(image=number)},
            ],
            stream=args.stream,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
        )
        answer["grade"] = grader(kind)(answer["answer"], expected)
        named = describe_answer(kind, answer["answer"])
        rows.append(
            dict(image=number, expected=expected, colour=colour, label=label, **answer)
        )
        print(
            f"  image {number:>2}  expect {expected:>8}  got {answer['answer']!r}"
            f"  {answer['grade']:<9} {named}"
        )
    return rows


def conversation_of(args) -> list:
    """The conversation the turns built, image by image, rebuilt from the same inputs.

    An assistant turn is a placeholder: only the images and their order matter to
    the question asked, and the turns' own answers would be a second variable.
    """
    messages: list = []
    for number in range(1, args.turns + 1):
        messages.append(
            {"role": "user", "content": [image_part(turn_image(args, number))]}
        )
        messages.append({"role": "assistant", "content": "ok"})
    return messages


def describe_answer(kind: str, answer: str | None) -> str:
    """Which image's content an answer names, when it names one."""
    said = (answer or "").lower()
    owners = []
    if kind == "number":
        found = set(re.findall(r"\d+", answer or ""))
        owners = [f"image {i}" for i, label in enumerate(LABELS, 1) if label in found]
    else:
        owners = [
            f"image {i}"
            for i, (name, _) in enumerate(PALETTE, 1)
            if name in said or any(word in said for word in COLOUR_WORDS.get(name, ()))
        ]
    return f"(names {', '.join(owners)})" if owners else ""


def print_line(turn: Turn) -> None:
    for kind, result in turn.result.items():
        usage = result.get("usage") or {}
        metrics = turn.metrics
        fields = [
            f"turn {turn.number:>2}",
            f"{kind:<6}",
            f"expect {result['expected']:>8}",
            f"status {result['status']}",
            f"{result['grade']:<9}",
            f"answer {result['answer']!r}",
            f"prompt {usage.get('prompt_tokens', '?')}",
            f"images +{metrics.get('resin:vision_images_total', 0):g}",
            f"hits +{metrics.get('resin:vision_cache_hits_total', 0):g}",
            f"tower +{metrics.get('resin:vision_seconds_total', 0):.2f}s",
            f"wall {result['wall_seconds']:.2f}s",
        ]
        print("  ".join(fields))
        if result["error"]:
            print(f"          error: {result['error']!r}")
    if turn.first_check:
        print(
            f"          image 1 again: expect {turn.first_check['expected']!r}"
            f" got {turn.first_check['answer']!r} {turn.first_check['grade']}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", help="server URL, such as http://host:8083/v1")
    parser.add_argument(
        "--model", help="model ID; the first /v1/models entry by default"
    )
    parser.add_argument("--turns", type=int, default=8, help="images, one per turn")
    parser.add_argument(
        "--question",
        nargs="+",
        choices=sorted(QUESTIONS),
        default=["number"],
        help="what each turn asks about its image: number, colour, or both",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        nargs="+",
        default=[100],
        metavar="PIXELS",
        help="square PNG side, or a width and a height (default: 100)",
    )
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--stream", action="store_true", help="stream each answer")
    parser.add_argument(
        "--ask-index",
        action="store_true",
        help="after the turns, ask about every image by its position",
    )
    parser.add_argument(
        "--independent",
        action="store_true",
        help="send each image alone, with no earlier turns",
    )
    parser.add_argument(
        "--check-first",
        action="store_true",
        help="also ask about image 1 after each turn's own question",
    )
    parser.add_argument(
        "--keep-going",
        action="store_true",
        help="continue after a failed turn instead of stopping",
    )
    parser.add_argument("--metrics-path", default="/metrics")
    parser.add_argument("--health-path", default="/health")
    parser.add_argument("--output", type=Path, help="write the JSON report here")
    args = parser.parse_args(argv)
    if args.turns < 1 or min(args.image_size) < 16 or args.max_tokens < 1:
        parser.error("turns, image sizes and max tokens must be positive")
    if len(args.image_size) == 1:
        args.image_size = args.image_size * 2
    elif len(args.image_size) != 2:
        parser.error("--image-size takes one side or a width and a height")
    if not args.metrics_path.startswith("/") or not args.health_path.startswith("/"):
        parser.error("metrics and health paths must start with / on the same server")
    if len(set(args.question)) != len(args.question):
        parser.error("a question kind is listed twice")
    args.last_metrics = dict.fromkeys(VISION_METRICS, 0.0)
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    url = chat_url(args.url)
    model = pick_model(args.url, args.model, args.timeout)
    args.last_metrics = parse_metrics(
        get_text(origin(args.url) + args.metrics_path, args.timeout) or ""
    )
    report = probe(args, url, model)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    kinds = [kind for kind in args.question if report["turns"]]
    failed = False
    for kind in kinds:
        grades = [turn[kind]["grade"] for turn in report["turns"] if kind in turn]
        passed = sum(grade_ == "correct" for grade_ in grades)
        print(f"{passed}/{len(grades)} turns correct for the {kind} question")
        failed = failed or passed != len(grades)
    print(f"server: {report['url']}")
    if report["by_index"]:
        right = sum(row["grade"] == "correct" for row in report["by_index"])
        print(
            f"{right}/{len(report['by_index'])} images correct when asked by position"
        )
    firsts = [
        turn["first_check"]["grade"]
        for turn in report["turns"]
        if turn.get("first_check")
    ]
    if firsts:
        print(
            f"image 1 again: {sum(g == 'correct' for g in firsts)}/{len(firsts)} correct"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
