"""Live checks for stories 17 and 18 on a vision server.

    uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/cases.py \
        http://HOST:8083/v1 --status      # every request's status at the row boundary
    ... --baseline                        # do the fitting requests still read their images
    ... --single                          # one image per request, five sizes
    ... --liveness                        # a refusal with a neighbour in flight

`--status` answers story 17's first two criteria: the requests that need more rows than one
step's aligner region (1024) must come back 400 `invalid_request_error` with both numbers in the
message, and the requests that fit must still be served. `aligner_rows` is the geometry the
refusal counts, from crates/resin-recipe/src/media/deepseek.rs.

`--baseline` answers the third. It is `../aligner-region-1122/sweep.py`'s decisive test, held to
the requests the amended criterion keeps: the count is fixed at the largest that fits, and only
the LAST image's number varies over eight trials. If the answer follows the label, that image's
content arrived; eight identical answers mean it never did. Labels are shuffled and never equal to
an image's position, so a model that reads nothing cannot guess its way to "correct".

Nothing but the standard library is used; the images come from scripts/probe_vision_turns.py.
"""

from __future__ import annotations

import argparse
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

from scripts import probe_vision_turns as probe  # noqa: E402

# Numbers for the images not under test: shuffled, non-monotonic, none equal to a position.
FILLERS = ("51", "29", "60", "93", "16", "19", "78", "22", "37", "44", "83", "12")
# The number written on the image under test, one per trial.
LABELS = ("14", "3", "27", "41", "8", "55", "62", "9")

# The story's measured sizes and the rows one image of each fills.
SIZE_ROWS = {(100, 100): 169, (672, 672): 256, (700, 700): 289, (1280, 800): 620}
LIMIT = 1024
# The question never names the number it expects, so a model that reads nothing has nothing to
# copy out of the prompt.
QUESTION = "What number is written in the image? Number only."


def aligner_rows(width: int, height: int) -> int:
    """One image's aligner rows: min_pixels upscale, 14 px patches, then the 3 x 3 aligner."""
    width, height = max(width, 544), max(height, 544)
    return (-(-(-(-width // 14)) // 3)) * (-(-(-(-height // 14)) // 3))


def image(size: tuple[int, int], label: str) -> dict:
    _, rgb = probe.PALETTE[int(label) % len(probe.PALETTE)]
    return probe.image_part(probe.labeled_png(size[0], size[1], rgb, label))


def one(url: str, model: str, part: dict, question: str = QUESTION) -> dict:
    """One image, one question, in a single-turn request."""
    return probe.ask(
        url,
        model,
        [{"role": "user", "content": [part, {"type": "text", "text": question}]}],
        stream=False,
        max_tokens=8,
        timeout=900,
    )


def request_with(url: str, model: str, images: list[dict], count: int, question: str) -> dict:
    """One request that carries all ``images``, asked in a second turn."""
    return probe.ask(
        url,
        model,
        [
            {
                "role": "user",
                "content": [
                    *images,
                    {"type": "text", "text": f"You are shown exactly {count} images."},
                ],
            },
            {"role": "assistant", "content": "OK"},
            {"role": "user", "content": question},
        ],
        stream=False,
        max_tokens=8,
        timeout=900,
    )


def status_row(url: str, model: str, size: tuple[int, int], count: int) -> None:
    """The status of one request at a given size and count. Only the verdict is read here, so the
    labels carry no trial meaning; they are still shuffled, so nothing can guess its way to a 200."""
    rows = count * aligner_rows(*size)
    answer = request_with(
        url,
        model,
        [image(size, FILLERS[(k - 1) % len(FILLERS)]) for k in range(1, count + 1)],
        count,
        QUESTION,
    )
    expect = "400" if rows > LIMIT else "200"
    got = str(answer["status"])
    detail = (answer["answer"] or answer["error"] or "").replace("\n", " ")[:170]
    print(
        f"{'ok ' if got == expect else 'BAD'} {size[0]}x{size[1]} n={count} rows={rows}"
        f" want {expect} got {got} | {detail}",
        flush=True,
    )


def status_matrix(url: str, model: str) -> None:
    """Each size at the largest count that fits and the count just past it."""
    for size, rows in SIZE_ROWS.items():
        for count in (LIMIT // rows, LIMIT // rows + 1):
            status_row(url, model, size, count)


def baseline(url: str, model: str, size: tuple[int, int], count: int, trials: int) -> None:
    """How many of ``trials`` label changes the last image's answer followed."""
    rows = count * aligner_rows(*size)
    followed, answers = 0, []
    for label in LABELS[:trials]:
        images = [
            image(size, label if k == count else FILLERS[(k - 1) % len(FILLERS)])
            for k in range(1, count + 1)
        ]
        answer = request_with(
            url, model, images, count, f"What number is written in image {count}? Number only."
        )
        text = (answer["answer"] or f"<{answer['status']}>").strip()
        followed += text == label
        answers.append((label, text))
    print(
        f"{'ok ' if followed == trials else 'BAD'} {size[0]}x{size[1]} n={count} rows={rows}"
        f" followed {followed}/{trials} | {answers}",
        flush=True,
    )


def liveness(url: str, model: str) -> None:
    """A refused request beside a live one: both must reach their own verdict, and the server
    must still answer afterwards."""
    outcome: list = []
    lock = threading.Lock()

    def record(result: dict) -> None:
        with lock:
            outcome.append(result)

    def refused() -> None:
        record(
            request_with(
                url,
                model,
                [image((672, 672), label) for label in FILLERS[:5]],
                5,
                QUESTION,
            )
        )

    def served() -> None:
        record(one(url, model, image((100, 100), "27")))

    threads = [threading.Thread(target=run) for run in (refused, served)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    for item in outcome:
        print(f"  in flight: status {item['status']} {item['answer'] or item['error']}", flush=True)
    later = one(url, model, image((100, 100), "41"))
    print(f"{'ok ' if later['status'] == 200 else 'BAD'} after the refusal: status"
          f" {later['status']} answer {later['answer']!r}", flush=True)
    with urllib.request.urlopen(probe.origin(url) + "/health", timeout=30) as response:
        print(f"  /health {response.status} {response.read()[:60]!r}", flush=True)


def single(url: str, model: str) -> None:
    """One image per request at each measured size: never refused, always read (story 17's
    fourth criterion, and story 18's reserve change must not disturb it)."""
    for size in ((100, 100), (560, 560), (672, 672), (840, 840), (1280, 800)):
        good = 0
        for number in range(1, 5):
            _, rgb = probe.PALETTE[(number - 1) % len(probe.PALETTE)]
            label = probe.LABELS[(number - 1) % len(probe.LABELS)]
            answer = one(url, model, probe.image_part(probe.labeled_png(*size, rgb, label)))
            good += answer["status"] == 200
            if answer["status"] != 200:
                print(f"  {size} status {answer['status']} {(answer['error'] or '')[:150]}",
                      flush=True)
        print(f"{'ok ' if good == 4 else 'BAD'} one image per request "
              f"{size[0]}x{size[1]}: {good}/4 served", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:8083/v1")
    parser.add_argument("--model", default=None)
    parser.add_argument("--status", action="store_true", help="the boundary status matrix")
    parser.add_argument("--baseline", action="store_true", help="do the fitting sizes still read?")
    parser.add_argument("--single", action="store_true", help="one image per request")
    parser.add_argument("--liveness", action="store_true", help="refusal beside a live request")
    parser.add_argument("--trials", type=int, default=len(LABELS))
    args = parser.parse_args()
    url = probe.chat_url(args.url)
    model = probe.pick_model(url, args.model, 60)
    print(f"# {url} model {model}", flush=True)
    chosen = False
    if args.status:
        chosen = True
        status_matrix(url, model)
    if args.baseline:
        chosen = True
        # the largest count each size can carry within one step's region
        baseline(url, model, (100, 100), LIMIT // aligner_rows(100, 100), args.trials)
        baseline(url, model, (672, 672), LIMIT // aligner_rows(672, 672), args.trials)
    if args.single:
        chosen = True
        single(url, model)
    if args.liveness:
        chosen = True
        liveness(url, model)
    if not chosen:
        raise SystemExit("name a check: --status, --baseline, --single, --liveness")
    return 0


if __name__ == "__main__":
    sys.exit(main())
