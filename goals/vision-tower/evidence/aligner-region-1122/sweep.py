"""Find the image count at which the vision server stops reading a new image.

    uv run --no-sync python goals/vision-tower/evidence/aligner-region-1122/sweep.py \
        http://192.168.50.25:8083/v1

The decisive test varies **only the last image's number** and asks several times
with different numbers. If the answer follows the number, that image's content
reached the model; if every answer is identical, it never arrived. A single
question cannot tell "image dropped" from "digit misread", so one label is not
enough.

Labels are shuffled and non-monotonic. An arithmetic sequence (1, 2, 3 ... or
2, 3, 4 ...) can be guessed by a model that has stopped reading images, which
makes a broken server look correct; that mistake is easy to make and is recorded
in the report.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from scripts import probe_vision_turns as probe  # noqa: E402

# The numbers written on the images that are not under test. Random-looking and
# non-monotonic, so the sequence gives nothing away.
FILLERS = ("51", "29", "60", "93", "16", "19", "78", "22", "37", "44", "83", "12")
# The numbers written on the image under test, one per trial.
LABELS = ("14", "3", "27", "41", "8", "55", "62", "9")
SIZES = (
    (100, 100),
    (560, 560),
    (630, 630),
    (672, 672),
    (700, 700),
    (840, 840),
    (1280, 800),
)


def aligner_rows(width: int, height: int) -> int:
    """One image's aligner rows.

    Geometry from crates/resin-recipe/src/media/deepseek.rs: an image smaller than
    min_pixels (544 x 544) is upscaled to it, patches are 14 px, and the 3 x 3
    aligner divides each side.
    """
    width, height = max(width, 544), max(height, 544)
    cells_w = -(-(-(-width // 14)) // 3)
    cells_h = -(-(-(-height // 14)) // 3)
    return cells_w * cells_h


def image(size: tuple[int, int], label: str) -> dict:
    """One PNG of ``size`` carrying ``label`` on a palette background."""
    _, rgb = probe.PALETTE[(int(label) % len(probe.PALETTE))]
    return probe.image_part(probe.labeled_png(size[0], size[1], rgb, label))


def read_last(
    url: str, model: str, size: tuple[int, int], count: int
) -> tuple[int, list]:
    """How many of the trials made the answer follow the last image's number."""
    followed, answers = 0, []
    for label in LABELS:
        images = [
            image(size, label if k == count else FILLERS[(k - 1) % len(FILLERS)])
            for k in range(1, count + 1)
        ]
        conversation = [
            {
                "role": "user",
                "content": [
                    *images,
                    {"type": "text", "text": f"You are shown exactly {count} images."},
                ],
            },
            {"role": "assistant", "content": "OK"},
        ]
        answer = probe.ask(
            url,
            model,
            [
                *conversation,
                {
                    "role": "user",
                    "content": f"What number is written in image {count}? Number only.",
                },
            ],
            stream=False,
            max_tokens=8,
            timeout=900,
        )
        text = (answer["answer"] or "").strip()
        answers.append((label, text))
        followed += text == label
    return followed, answers


def main() -> int:
    url = probe.chat_url(
        sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8083/v1"
    )
    model = probe.pick_model(url, None, 60)
    print(
        f"{'size':>10} {'rows':>5} {'n':>3} {'total rows':>11} {'rows inside':>12} {'followed':>9}"
    )
    for size in SIZES:
        rows = aligner_rows(*size)
        for count in range(1, 9):
            inside = max(0, min(rows, 1024 - (count - 1) * rows))
            followed, answers = read_last(url, model, size, count)
            print(
                f"{str(size):>10} {rows:>5} {count:>3} {count * rows:>11}"
                f" {inside:>12} {followed:>6}/{len(LABELS)}"
            )
            if followed <= 1:
                print(
                    f"           first image that does not arrive: {count}; answers {answers}"
                )
                break
    return 0


if __name__ == "__main__":
    sys.exit(main())
