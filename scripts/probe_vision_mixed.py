"""Post an image request and a text request in flight together, so a shared step shows.

A text request that shares a step with an image-carrying request can answer with the
image's own content, at HTTP 200. This probe is the witness: it holds one image request
and one text request in flight, then grades both answers. The image answer must be the
number written on the image, and the text answer must be the first twenty primes.

    uv run --no-sync python scripts/probe_vision_mixed.py http://HOST:8083/v1 --trials 12

The controls are the same probe with another shape, and each one must stay clean:

    ... --shape text         # the text request alone
    ... --shape text-text    # two text requests, no image anywhere
    ... --shape image-image  # two image requests, each asking about its own image

`--stagger 0.4` holds the text request back by 0.4 s, so the image finishes its prefill
first and the two meet in a decode step only. `--text-words 1800` prepends filler to the
text prompt, which moves the text row's own positions past the image's token span.

Nothing but the Python standard library is used, and the images come from
`scripts/probe_vision_turns.py`.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import probe_vision_turns as probe  # noqa: E402

# The image's label. It is not a prime, so a text answer that holds it read the image.
LABEL = "55"
SECOND_LABEL = "42"
QUESTION = "What number is written in the image? Number only."
PRIMES = "List the first twenty prime numbers, separated by commas."
FIBONACCI = "Name the first twenty Fibonacci numbers, separated by commas."
FILLER = "Please note this context line. " * 300
# The twentieth prime, graded as a whole word so that a garbled "171717" cannot pass.
LAST_PRIME = "71"


def post(url: str, model: str, content: object, max_tokens: int) -> dict[str, Any]:
    """One chat request. An HTTP error is a result, not an exception, so a 400 is reported."""
    body = json.dumps(
        {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": 0,
            "messages": [{"role": "user", "content": content}],
        }
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return {
                "status": response.status,
                "answer": json.load(response)["choices"][0]["message"][
                    "content"
                ].strip(),
                "seconds": time.time() - start,
            }
    except urllib.error.HTTPError as error:
        return {
            "status": error.code,
            "answer": error.read()[:160].decode("utf-8", "replace"),
            "seconds": time.time() - start,
        }
    except Exception as error:  # noqa: BLE001 - report whatever the server or socket said
        return {"status": 0, "answer": str(error)[:160], "seconds": time.time() - start}


def words(answer: str) -> list[str]:
    """The answer's whole words, with commas and newlines as separators."""
    return answer.replace(",", " ").split()


def image_content(png: bytes, question: str) -> list[dict[str, Any]]:
    return [probe.image_part(png), {"type": "text", "text": question}]


def trial(
    url: str,
    model: str,
    shape: str,
    image: bytes,
    second: bytes,
    prompt: list[dict[str, Any]],
    stagger: float,
) -> dict[str, Any]:
    """One trial of one shape, as a dict of the results it produced."""
    with cf.ThreadPoolExecutor(2) as pool:
        if shape == "text":
            return {"text": post(url, model, prompt, 120)}
        if shape == "text-text":
            first = pool.submit(post, url, model, prompt, 120)
            other = pool.submit(
                post, url, model, [{"type": "text", "text": FIBONACCI}], 120
            )
            return {"text": first.result(), "second": other.result()}
        if shape == "image-image":
            first = pool.submit(post, url, model, image_content(image, QUESTION), 8)

            def later_image() -> dict[str, Any]:
                time.sleep(stagger)
                return post(url, model, image_content(second, QUESTION), 8)

            other = pool.submit(later_image)
            return {"image": first.result(), "second": other.result()}
        # "mixed": the image request first, the text request held back by `stagger`
        first = pool.submit(post, url, model, image_content(image, QUESTION), 8)

        def delayed() -> dict[str, Any]:
            time.sleep(stagger)
            return post(url, model, prompt, 120)

        text = pool.submit(delayed)
        return {"image": first.result(), "text": text.result()}


def assess(
    shape: str, results: dict[str, Any], label: str, second_label: str
) -> tuple[bool, list[str]]:
    """Is this trial clean, and which check failed when it is not."""
    problems: list[str] = []

    def want_image(result: dict[str, Any], expected: str) -> None:
        if result["status"] != 200 or result["answer"].strip() != expected:
            problems.append(
                f"image status {result['status']} answer {result['answer'][:40]!r}"
                f" wants {expected}"
            )

    if shape == "mixed":
        want_image(results["image"], label)
    if shape == "image-image":
        want_image(results["image"], label)
        want_image(results["second"], second_label)
    if shape in ("mixed", "text", "text-text"):
        text = results["text"]
        if text["status"] != 200 or LAST_PRIME not in words(text["answer"]):
            problems.append(
                f"text status {text['status']} answer {text['answer'][:40]!r}"
                f" has no {LAST_PRIME}"
            )
        # An image's label inside the text answer means the text row read the image row.
        # Only the mixed shape has an image in flight, so only it can show this.
        if shape == "mixed" and label in words(text["answer"]):
            problems.append(f"text answer holds the image's label {label}")
    if shape == "text-text":
        other = results["second"]
        # 55 is the eleventh Fibonacci number, so this control cannot be graded on labels.
        if other["status"] != 200 or not {"610", "987"} <= set(words(other["answer"])):
            problems.append(
                f"second text answer {other['answer'][:40]!r} is not Fibonacci"
            )
    return not problems, problems


def main() -> int:
    parser = argparse.ArgumentParser(
        __doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument(
        "--shape",
        choices=("mixed", "text", "text-text", "image-image"),
        default="mixed",
        help="what to put in flight (default: one image request and one text request)",
    )
    parser.add_argument("--trials", type=int, default=12)
    parser.add_argument("--size", default="1280x800", help="WIDTHxHEIGHT, or a side")
    parser.add_argument(
        "--stagger",
        type=float,
        default=0.0,
        help="seconds to hold the text request back, so the image prefills first",
    )
    parser.add_argument(
        "--text-words",
        type=int,
        default=0,
        help="words of filler to prepend to the text prompt, to move the text row's "
        "own positions past the image's span",
    )
    args = parser.parse_args()

    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    parts = tuple(int(part) for part in args.size.lower().split("x"))
    size = (parts[0], parts[-1])
    image = probe.labeled_png(size[0], size[1], probe.PALETTE[3][1], LABEL)
    second = probe.labeled_png(size[0], size[1], probe.PALETTE[2][1], SECOND_LABEL)
    filler = FILLER * (args.text_words // 300) if args.text_words else ""
    prompt = [{"type": "text", "text": filler + PRIMES}]

    print(
        f"{args.shape}: {args.trials} trials of {size[0]}x{size[1]} on {url}"
        f", stagger {args.stagger}s, {args.text_words} filler words",
        flush=True,
    )
    bad = 0
    for index in range(args.trials):
        results = trial(url, model, args.shape, image, second, prompt, args.stagger)
        clean, problems = assess(args.shape, results, LABEL, SECOND_LABEL)
        bad += not clean
        detail = "; ".join(problems) if problems else "clean"
        print(f"  {index + 1:>2}/{args.trials} {detail}", flush=True)
    print(
        f"{args.shape}: {bad}/{args.trials} corrupted"
        + ("" if bad == 0 else " (each line above names its failed check)"),
        flush=True,
    )
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
