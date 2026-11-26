"""Every position of one request, at a fixed size and count (story 17's third criterion).

    uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/positions.py \
        http://HOST:8083/v1 --size 672x672 --count 4

The third criterion asks about EACH image by position, not only the last one, so this varies the
label of one position at a time and asks about that position. Labels are shuffled and none equals
its own position, so a model that reads nothing has nothing to guess from. A position whose answer
never changes is a position whose content never arrived; a position that tracks its label reads at
its size's baseline, which is the thing the criterion asks for.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from scripts import probe_vision_turns as probe  # noqa: E402

FILLERS = ("51", "29", "60", "93", "16", "19", "78", "22", "37", "44", "83", "12")
LABELS = ("14", "3", "27", "41", "8", "55", "62", "9")


def image(size: tuple[int, int], label: str) -> dict:
    _, rgb = probe.PALETTE[int(label) % len(probe.PALETTE)]
    return probe.image_part(probe.labeled_png(size[0], size[1], rgb, label))


def align_rows(width: int, height: int) -> int:
    """One image's aligner rows: the min_pixels upscale, 14 px patches, the 3 x 3 aligner."""
    width, height = max(width, 544), max(height, 544)
    return (-(-(-(-width // 14)) // 3)) * (-(-(-(-height // 14)) // 3))


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--size", default="672x672")
    parser.add_argument("--count", type=int, default=4)
    parser.add_argument("--trials", type=int, default=len(LABELS))
    args = parser.parse_args()

    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    parts = tuple(int(part) for part in args.size.lower().split("x"))
    size = (parts[0], parts[-1])
    print(
        f"# {url} model {model}: {args.count} x {size[0]}x{size[1]}"
        f" = {args.count * align_rows(*size)} aligner rows",
        flush=True,
    )
    failed = 0
    for position in range(1, args.count + 1):
        followed, answers = 0, []
        for label in LABELS[: args.trials]:
            images = [
                image(size, label if k == position else FILLERS[(k - 1) % len(FILLERS)])
                for k in range(1, args.count + 1)
            ]
            answer = probe.ask(
                url,
                model,
                [
                    {
                        "role": "user",
                        "content": [
                            *images,
                            {
                                "type": "text",
                                "text": f"You are shown exactly {args.count} images.",
                            },
                        ],
                    },
                    {"role": "assistant", "content": "OK"},
                    {
                        "role": "user",
                        "content": (
                            f"What number is written in image {position}? Number only."
                        ),
                    },
                ],
                stream=False,
                max_tokens=8,
                timeout=900,
            )
            text = (answer["answer"] or f"<{answer['status']}>").strip()
            followed += text == label
            answers.append((label, text))
        tracks = followed >= 6  # the size's own baseline; see reports/aligner-region-cap.md
        failed += not tracks
        print(
            f"{'ok ' if tracks else 'BAD'} image {position} followed {followed}/{args.trials}"
            f" | {answers}",
            flush=True,
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
