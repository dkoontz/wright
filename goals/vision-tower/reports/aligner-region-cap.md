# A step's aligner region holds 1024 rows, so a long request silently drops image rows

Found on the Typhon vision server (`http://192.168.50.25:8083/v1`, model
`ds41-vision`) on 2026-11-22 with `scripts/probe_vision_turns.py`.

## The symptom

An app sends several screenshots in one conversation, one image per user turn,
and asks about each one. The first images answer correctly. Past a certain
number of images, a new image's answer describes an **earlier** image. Nothing
fails: every request returns HTTP 200 with a wrong answer.

The reply the user reported ("the first image works, later ones do not") is this
defect. It needs no crash and no turn boundary: it is a count of image rows.

## The cause

`VisionTower.meta` (`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py`)
stacks a request's images into one aligner region of `MAXLL = 1024` rows:

```python
MAXLL = 1024  # max_image_tokens: one image's rows; a request's images stack after each other
base, out = 0, []
for ... image in item.images:
    out.append((image.start, h, w, base))
    base += h * w
```

`VisionTower.forward` writes each image at its `base` and clamps the copy to the
region's end (`rows = min(align_grid(n_h) * align_grid(n_w), MAXLL - base)`). The
media table written for the step (`media_table`, `crates/resin-gaudi/src/ds41/mod.rs`)
lists the spans the merge kernel reads. Rows past 1024 are not written, and
`VisionTower.forward` returns early with no error when `base >= MAXLL`.

The merge kernel then leaves those image spans with the rows already in the
region, which are an earlier image's rows. That is exactly what the answers
show: the image that did not fit answers with the content of the image that
occupied that region.

The boundary is the image's **first** row. An image that starts at or past 1024
is dropped whole by the `base >= MAXLL` early return, and its span merges
whatever rows are already there. An image that starts below 1024 is clamped to
the region's end, so only the rows that fit are written — which is why a barely
inside image reads unreliably rather than either normally or not at all (see the
measurements below).

A single image is capped at `max_image_tokens = 1024` by the geometry in
`crates/resin-recipe/src/media/deepseek.rs`, so one image always fits. Only a
**sum** over a request's images overflows. The comment on `MAXLL` says this is
intended for one image; nothing checks the sum.

## Measured

One request of several 100 x 100 images. `--ask-index` asks about each image by
position and reports which image's content the answer names. Labels come from a
shuffled list, so the number on an image cannot be guessed from its neighbours:

| Images in the request | Rows wanted | Images read |
|---|---|---|
| 4 | 676 | all 4 |
| 6 | 1014 | all 6 |
| 7 | 1183 | 1-6 read; image 7 reads half the time (10 rows inside) |
| 8 | 1352 | 1-6 read; images 7-8 never arrive |

Measured with `evidence/aligner-region-1122/sweep.py`, which varies only the last
image's number across eight shuffled labels and counts how often the answer
follows it. Each size has its own baseline (`n = 1`): a blocky glyph is misread
once in a while at some sizes, so 6/8 is that size's normal, not a failure.

| Image size | Rows | Baseline | Largest n at baseline | Rows inside that image | First n at 0/8 |
|---|---|---|---|---|---|
| 100 x 100 | 169 | 8/8 | 6 (1014 rows) | 169 | 8 (1183) |
| 560 x 560 | 196 | 7-8/8 | 5 (980 rows) | 196 | 7 (1372) |
| 630 x 630 | 225 | 8/8 | 5 (1125 rows) | 124 | 6 (1350) |
| 672 x 672 | 256 | 6/8 | 4 (1024 rows) | 256 | 5 (1280) |
| 700 x 700 | 289 | 8/8 | 4 (1156 rows) | 157 | 5 (1445) |
| 840 x 840 | 400 | 7/8 | 3 (1200 rows) | 224 | 4 (1600) |
| 1280 x 800 | 620 | 7/8 | 2 (1240 rows) | 404 | 3 (1860) |

The region holds 1024 rows, but the boundary is not a clean cliff; three
behaviours show up:

- **The image fits (or nearly does): normal.** 700 x 700 at n = 4 starts at row
  867 with 157 of 289 rows inside and reads at its 8/8 baseline; 1280 x 800 at
  n = 2 has 404 of 620 rows inside and reads at 7/8, its baseline.
- **Barely inside: degraded.** 100 x 100 at n = 7 starts at row 1014 with only 10
  of 169 rows inside and reads 4/8, half its baseline. 560 x 560 at n = 6, 44 rows
  inside, reads 6/8 against a 7-8/8 baseline.
- **Not inside at all: absent.** 0/8 with every label: the answer is some other
  image's number, or a sentence about "the visual pattern". `VisionTower.forward`
  returns early on `base >= MAXLL`, so nothing of the image is written.

So the practical limit is the last image whose aligner grid fits in the region.
Just past it the behaviour degrades from "normal" to "half" to "absent" within a
few rows, and a client cannot predict which side of that line its own payload
lands on. That is why this wants a boundary at admission rather than a
best-effort allowance.

The conversation form (one image per turn, a growing history) shows the same
thing, because every turn resends the whole history: the images are re-packed
into the step each time. `evidence/aligner-region-1122/turns-100x100.txt` at 8
turns of 100 x 100 is 6/8 by position: images 1-6 read correctly and 7-8 do not.
`turns-1280x800.txt` at 4 turns of a realistic screenshot size is 2/4: images 1-2
read and 3-4 do not, so a 1280 x 800 conversation reaches the limit at image 3.

## What is not broken

- The tower reads every image whose rows reach the region. Each image answered
  correctly on the turn that introduced it while it was inside the first 1024
  rows, and `--ask-index` answers correctly for every image that fits there.
- The align cache (story 07) is not involved. `--independent`, one image per
  request, passes at every size tested.
- No request failed and the server stayed healthy throughout.

## Why it is silent

`VisionTower.forward` deliberately returns without raising for a base past the
region, because a runner error after the Engine accepted a request ends the
inference actor and the server (story 14). `media_table` likewise truncates past
`VMETA_MAX` (32 images) with a comment that "a cap belongs at admission". Neither
place refuses the request, so the wrong answer is the only signal.

## Suggested fix

Cap at admission, not in the runner: an image request whose images need more
than `MAXLL` aligner rows in one step should be refused with the same clear
`invalid_request_error` the other bad-image cases use (story 03). The row count
is known from the geometry before the request is planned
(`media::deepseek::Config::token_count`, and the aligner grid is
`ceil(h/3) * ceil(w/3)`), so the check needs no card. A larger region is the
other option, but it costs device memory on every rank, and 1024 rows is the
checkpoint's own `max_image_tokens`.

Until then the limit is real: about 6 images of 100 x 100, or 4 of 1280 x 800,
per request. The last image may straddle the region's end; how much of it is read
depends on how far in it starts, from "most of it" down to nothing within a few
rows.

## A measurement trap worth recording

Three mistakes produced wrong limits first, and all are easy to repeat:

1. **Labels in a sequence.** The probe first wrote image k's number as k, then
   as a cycle 2, 3, 4, ... A model that has stopped reading images still guesses
   the arithmetic sequence and looks correct. Fillers such as 91, 92, 93 do the
   same. Labels must be shuffled and non-monotonic, or the measurement is
   meaningless.
2. **Asking about the last image only.** Under shuffled labels the question must
   vary the *content* of one image and check that the answer follows it. A single
   question can be answered wrong by a misread digit (a blocky 3 read as 37) and
   look like a dropped image; tracking several labels separates the two.
3. **Forgetting each size's baseline.** A blocky glyph is misread once in a while,
   and how often depends on the size: 672 x 672 reads 6/8 even with one image, so
   6/8 there is normal and not a failure. Compare each n against that size's own
   `n = 1`, never against a perfect 8/8.

## Reproduction

```sh
# one image per turn, then a question per position
uv run --no-sync python scripts/probe_vision_turns.py http://192.168.50.25:8083/v1 \
    --turns 10 --ask-index --output artifacts/probe-100.json

# the same rows with bigger images, which break earlier
uv run --no-sync python scripts/probe_vision_turns.py http://192.168.50.25:8083/v1 \
    --turns 4 --image-size 1280 800 --ask-index --output artifacts/probe-1280x800.json

# the control: no shared request, so every image is alone and every turn passes
uv run --no-sync python scripts/probe_vision_turns.py http://192.168.50.25:8083/v1 \
    --turns 8 --independent
```

## Evidence

`goals/vision-tower/evidence/aligner-region-1122/` holds the probe output and
the boundary sweep. The probe is `scripts/probe_vision_turns.py`, its tests are
`tests/test_probe_vision_turns.py`.
