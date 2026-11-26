"""Concurrent one-image requests, so one step carries several requests' images.

    uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
        http://HOST:8083/v1 --count 2 --size 100x100

Each request carries its own image and asks about it, so an answer names its own request even
when the requests run at once. The labels are shuffled and never equal to a position, and the
background colours differ, so a guessed answer is unlikely.

`--delay` staggers the requests. With `--delay 0` they land in one prefill step; with a second or
two between them, each gets a step of its own. The difference is the batch's story: a step packs
every image of every request it selected into one aligner region, each at its own base row
(`VisionTower.meta`), so a step that lands them wrong shows up here as several requests naming the
same image.

Story 17 bounds the images of ONE request against the region (1024 rows) at admission, and story
18 bounds the images of ONE STEP the same way, in `runner._check_region`. This asks the question
neither can see from a single request: whether a step that batches several requests' images still
reads each of them correctly.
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

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from scripts import probe_vision_turns as probe  # noqa: E402

# No label equals its own position, and the sequence is not arithmetic: a model that reads
# nothing cannot guess its way to a correct answer.
LABELS = ("14", "3", "27", "41", "8", "55", "62", "9", "33", "2", "19", "82")
QUESTION = "What number is written in the image? Number only."


def align_rows(width: int, height: int) -> int:
    """One image's aligner rows: the min_pixels upscale, 14 px patches, then the 3 x 3 aligner."""
    width, height = max(width, 544), max(height, 544)
    return (-(-(-(-width // 14)) // 3)) * (-(-(-(-height // 14)) // 3))


def ask_one(url: str, model: str, size: tuple[int, int], number: int, delay: float) -> dict:
    """Request ``number``'s own image and its own question, after ``delay`` times its number."""
    time.sleep(number * delay)
    label = LABELS[number % len(LABELS)]
    background = probe.PALETTE[number % len(probe.PALETTE)][1]
    body = json.dumps(
        {
            "model": model,
            "max_tokens": 8,
            "temperature": 0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        probe.image_part(
                            probe.labeled_png(size[0], size[1], background, label)
                        ),
                        {"type": "text", "text": QUESTION},
                    ],
                }
            ],
        }
    ).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return {
                "label": label,
                "status": response.status,
                "answer": json.load(response)["choices"][0]["message"]["content"].strip(),
            }
    except urllib.error.HTTPError as error:
        return {
            "label": label,
            "status": error.code,
            "answer": error.read()[:120].decode("utf-8", "replace"),
        }


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--count", type=int, default=2, help="requests, each with its own image")
    parser.add_argument("--size", default="100x100", help="WIDTHxHEIGHT, or a side")
    parser.add_argument("--delay", type=float, default=0.0, help="seconds between requests")
    args = parser.parse_args()

    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    parts = tuple(int(part) for part in args.size.lower().split("x"))
    size = (parts[0], parts[-1])
    rows = align_rows(*size)

    start = time.time()
    with cf.ThreadPoolExecutor(args.count) as pool:
        results = list(
            pool.map(
                lambda number: ask_one(url, model, size, number, args.delay),
                range(args.count),
            )
        )

    correct = 0
    for result in results:
        ok = result["status"] == 200 and result["answer"] == result["label"]
        correct += ok
        print(
            f"  {'ok ' if ok else 'BAD'} label {result['label']:>3} status {result['status']}"
            f" answer {result['answer']!r}",
            flush=True,
        )
    print(
        f"{args.count} x {size[0]}x{size[1]} (~{rows} rows each, {args.count * rows} in a step)"
        f" delay {args.delay}s: {correct}/{args.count} read their own image"
        f" in {time.time() - start:.1f}s",
        flush=True,
    )
    return 0 if correct == args.count else 1


if __name__ == "__main__":
    sys.exit(main())
