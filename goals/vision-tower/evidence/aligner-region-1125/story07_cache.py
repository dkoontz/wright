"""Story 07 on a running server: repeat one image and read the vision counters.

    uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/story07_cache.py \
        http://HOST:8083

Three requests carry the SAME image (896 x 448 red, "42"), the middle one asking a
different question, which is story 07's shape: a repeat the align cache should answer from
its earlier work. The report is the delta of the three counters over the three calls —
images launched, align-cache hits, and tower seconds — beside the answers, so a hit that
changed no answer still shows.

The counters are per rank; rank 0's series is what the story quotes.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts import probe_vision_turns as probe  # noqa: E402

COUNTERS = (
    "resin:vision_images_total",
    "resin:vision_cache_hits_total",
    "resin:vision_seconds_total",
)
QUESTIONS = (
    "What number is written in the image? Number only.",
    "Name one visible color in the image.",
    "What number is written in the image? Number only.",
)


def counter(origin: str, name: str, timeout: float) -> float:
    text = probe.get_text(origin + "/metrics", timeout) or ""
    for line in text.splitlines():
        if line.startswith(name) and 'rank="0"' in line:
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} for rank 0 is not in /metrics")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    image = probe.image_part(probe.labeled_png(896, 448, (255, 0, 0), "42"))
    before = [counter(probe.origin(url), name, 30) for name in COUNTERS]

    for question in QUESTIONS:
        body = json.dumps(
            {
                "model": model,
                "max_tokens": 8,
                "temperature": 0,
                "messages": [
                    {
                        "role": "user",
                        "content": [image, {"type": "text", "text": question}],
                    }
                ],
            }
        ).encode()
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            answer = json.load(response)["choices"][0]["message"]["content"].strip()
        print(f"  asked {question.split('?')[0].strip()[:38]!r:>42} -> {answer!r}")

    after = [counter(probe.origin(url), name, 30) for name in COUNTERS]
    images, hits = after[0] - before[0], after[1] - before[1]
    print(
        f"story 07, three calls of one image: launches +{images:.0f},"
        f" cache hits +{hits:.0f}, tower seconds +{after[2] - before[2]:.3f}"
    )
    # Three calls of one image: one launch and two hits is the cache working. A launch on
    # every call (3 and 0) is story 07's NEEDS-CHANGE result.
    return 0 if images <= 1 and hits >= 2 else 1


if __name__ == "__main__":
    sys.exit(main())
