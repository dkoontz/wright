# A request past the aligner region drops image rows

As an app developer, I want a request whose images exceed one step's aligner
region to be refused with a clear error, so that I get no silent wrong answer.

Requires: #2

Found 2026-11-22 on the Typhon vision server (`ds41-vision`, 8 Gaudi 2 cards)
while testing several screenshots in one conversation. Diagnosis and raw
measurements: [reports/aligner-region-cap.md](reports/aligner-region-cap.md).

## The problem

One step's aligner region holds `MAXLL = 1024` rows
(`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py:31`). A request's images
stack into that region, one after another. Rows past 1024 never reach the merge
kernel, so an image that wanted them answers from whatever rows are already
there — an earlier image's content. An image that starts past row 1024 is lost
whole; one that reaches only a little way into the region reads part of its rows
and is correspondingly unreliable.

Nothing fails. Every request returns HTTP 200. The first images of a conversation
are correct, which is why this reads as "vision works for the first image only".

The three places that could refuse it are all silent by design:

- `VisionTower.forward` returns early on `base >= MAXLL` with a comment that a
  step's forward must not raise (story 14: a post-accept runner error ends the
  server).
- `snapshot`/`meta` clamp rows to the region's end without a word.
- `media_table` (`crates/resin-gaudi/src/ds41/mod.rs:865`) truncates past
  `VMETA_MAX` and notes that "a cap belongs at admission".

So the defect is not a missing check in the runner. It is a missing check in
front of it.

## Who this hits

Any request whose images together exceed the region. One image always fits,
because `max_image_tokens = 1024` caps one image's geometry at exactly the region
(`crates/resin-recipe/src/media/deepseek.rs`). The overflow is always a **sum**:
several images in one request, or a conversation that resends its history and so
re-packs every image into each step.

Measured limits on the live server, one request. Each size has its own baseline,
because a blocky glyph is misread occasionally:

| Image size | Rows per image | Largest n read | First n not read |
|---|---|---|---|
| 100 x 100 | 169 | 6 (1014 rows) | 8 (1183 rows, 10 inside) |
| 560 x 560 | 196 | 5 (980 rows) | 7 (1372 rows, 0 inside) |
| 630 x 630 | 225 | 5 (1125 rows, 124 inside) | 6 (1350 rows) |
| 672 x 672 | 256 | 4 (1024 rows) | 5 (1280 rows) |
| 700 x 700 | 289 | 4 (1156 rows, 157 inside) | 5 (1445 rows) |
| 840 x 840 | 400 | 3 (1200 rows, 224 inside) | 4 (1600 rows) |
| 1280 x 800 | 620 | 2 (1240 rows, 404 inside) | 3 (1860 rows) |

Six 100 x 100 images fit, the seventh reads only half the time, and the eighth's
content never arrives. Two 1280 x 800 screenshots fit and the third does not.
That is a realistic app request, not a synthetic edge case.

The edge is not a clean cliff. An image that just fits reads normally; one that
barely fits reads about half as often; one with no rows inside is gone. Details
and the per-size baselines are in
[reports/aligner-region-cap.md](reports/aligner-region-cap.md).

## How to test it (methodology)

The measurements above are only trustworthy because of three traps that produced
wrong answers first. All are recorded in the report; the first two are guarded by
tests.

**1. Labels that cannot be guessed.** A model that has stopped reading new images
still guesses a plausible sequence. A probe that writes image k's number as k, or
labels 2, 3, 4, 5, ... (an arithmetic cycle), or fillers 91, 92, 93, grades itself
correct while reading nothing. Labels must be shuffled and non-monotonic: the
probe uses `14, 3, 27, 9, 41, 7, 33, 2, 19, 8, 25, 11`, with no label equal to
its own position. `tests/test_probe_vision_turns.py` asserts both properties.

**2. Vary one image's content, not one image's answer.** A single wrong answer
cannot separate "image dropped" from "digit misread" — a blocky 3 came back as
`37`. The decisive test varies **only image n's** number, five to eight times, and
checks that the answer follows it. If the answer is identical for every label,
image n's content never arrived. Anything else is model noise.

The tool is `scripts/probe_vision_turns.py`:

```sh
# one image per turn, then a question per position
uv run --no-sync python scripts/probe_vision_turns.py http://HOST:8083/v1 \
    --turns 10 --ask-index

# the same rows with realistic screenshots, which break sooner
uv run --no-sync python scripts/probe_vision_turns.py http://HOST:8083/v1 \
    --turns 4 --image-size 1280 800 --ask-index

# the negative control: one image per request passes at every size
uv run --no-sync python scripts/probe_vision_turns.py http://HOST:8083/v1 \
    --turns 8 --independent
```

`--ask-index` asks about each image by position and prints which image the answer
names, so a dropped image shows as a shift. `evidence/aligner-region-1122/sweep.py`
runs the vary-the-content test across sizes and prints the first image that does
not arrive.

**3. Expect degraded, not binary, results just past the limit.** Compare each n
against that size's own `n = 1` baseline, because a blocky glyph is misread
occasionally. At 700 x 700 with 157 of 289 rows inside, the last image reads at
its full baseline (8/8); at 100 x 100 with 10 of 169 rows inside it reads 4/8,
half its baseline; with no rows inside it reads 0/8 whatever the label. So the
question is not "was the answer wrong once" but "does the answer still follow the
image's content". That is why the fix must be a refusal at the boundary and not a
"best effort" allowance: a client cannot tell from its payload which side of the
line it is on.

## Acceptance criteria

**Amendment (2026-11-24), the third criterion.** As first written it required 4 x 700 x 700 and
2 x 1280 x 800 to still be served. Those requests need 1156 and 1240 aligner rows, past the 1024
this story's fix refuses against, so serving them was the defect, not a behaviour to keep: the
sweep shows them reading at 157 of 289 and 404 of 620 rows inside the region, which the story's
own prose calls unreliable in a way a client cannot predict. The report's "Largest n read" column
counted them because a partially inside image still answers *sometimes*.

Two workers and the coordinator reached this independently. The owner chose to keep `MAXLL = 1024`
rather than grow the region, so the criterion now asks that the *fitting* requests keep working:
6 x 100 x 100 (1014 rows) and 4 x 672 x 672 (1024 rows exactly) must still be served and still read
at their baseline, and the largest request each measured size admits is 3 x 700 x 700 and 1 x
1280 x 800. The refused counts are documented as a deliberate change in `CHANGELOG.md`, so an app
developer meets a 400 with numbers instead of a 200 with another image's content.

- [x] Given a request whose images need more than `MAXLL` aligner rows in one
      step, when I POST it, then the request is refused at admission with HTTP 400
      and an `invalid_request_error` whose message names the rows the request
      needs and the limit that applies. The refusal happens before any card work.
      Measured 2026-11-26 on Typhon (8 cards, the shipped 1024-row region): at each
      measured size the largest count that fits is served and the count just past it
      is refused with both numbers — 1014/1183 at 100 x 100, 1024/1280 at 672 x 672,
      867/1156 at 700 x 700, 620/1240 at 1280 x 800.
      `evidence/aligner-region-1125/results.md`, `evidence/aligner-region-1125/cases.py --status`.
- [x] Given that refusal, when it is returned, then the server stays up and its
      other in-flight and later requests complete (story 14 and story 15 already
      prove this path for other admission refusals; this request must use it).
      Measured: a 5 x 672 x 672 refusal sent at the same instant as a valid one-image
      request — the refusal 400, its neighbour 200 with the right answer, the next
      request 200, `/health` ok. `cases.py --liveness`.
- [x] Given a request whose images fit the region, when I ask about each image by
      position, then every image's answer tracks its own content. 6 x 100 x 100
      (1014 rows) and 4 x 672 x 672 (1024 rows, the limit exactly) must still be
      served, and each position must read at its size's baseline in
      `evidence/aligner-region-1122/sweep.txt`. See the amendment above for why
      4 x 700 x 700 and 2 x 1280 x 800 are refused instead of served.
      Measured, against each size's own baseline rather than a flat 8/8: 6 x 100 x 100
      follows its label 8/8 at every position; 4 x 672 x 672 follows it 6/8 at every
      position, which is 672 x 672's own baseline (the 11-22 sweep gives 6/8 at
      n = 1, 2, 3 and 4 alike — a blocky glyph misread, since an image that never
      arrives reads 0/8 whatever its label). `evidence/aligner-region-1125/positions.py`
      asks each position, which the last-image-only probe did not.
      **Within one request.** Several *requests* whose images land in one step answer
      one image between them, which this story's rule cannot see and
      [story 19](19-two-image-requests-in-one-step-answer-one-image.md) owns.
- [x] Given one image per request, when I probe at 100, 560, 672, 840 and 1280 x 800,
      then every turn passes. The check must not reject a single image, which is
      capped at `max_image_tokens = 1024` by geometry and always fits this region.
      Measured: 4/4 served at each of the five sizes. A single image is served alone;
      two single images batched into one step are story 19.
- [x] Given a hardware-free test, when the row sum crosses the limit, then the
      refusal is raised and its message carries both numbers; and when the sum
      equals the limit exactly (4 x 672 x 672 = 1024 rows), then the request is
      still accepted. The row count must come from the image grids, so the test
      needs no card, no checkpoint and no decode.
      `tests/test_aligner_region_admission.py` and `cargo test -p resin-recipe`, both
      run on Linux (`resin-py` does not build on a mac). Three Linux-only failures
      found in this window are fixed: the test needed a native tokenizer to have a
      preparation cache at all, and one parametrised case asserted an image shape that
      media preparation has always refused before the row check, now pinned as its own
      case.
- [x] Given the refusal message, when it is read by an app developer, then it
      gives the numbers needed to fix the request in one pass: the rows the
      request needs, the limit, and that the limit is per step rather than per
      request (it comes from `max_image_tokens`). A message that reports only
      "too many images" leaves the client guessing at the boundary, which is the
      failure this story is fixing. This is the same rule `qwen3_5/model.py:617-619`
      applies to its reserve.

## Where the check belongs

At admission, in `render_request` (`crates/resin-py/src/recipe.rs:529`), right
after `media_preprocess::process` returns. That is the first point where every
image's grid is known:

- `Prepared.images` already carries `n_vit_h` and `n_vit_w` per image
  (`crates/resin-recipe/src/media/deepseek.rs:139`), so no decode, resize or
  second `token_count` call is needed.
- The row count is `ceil(n_vit_h / 3) * ceil(n_vit_w / 3)` per image, summed over
  the request — the same `align_grid` product the tower uses to place rows.
- Raising `PyValueError` there already maps to `GenerationEvent::Rejected`, hence
  HTTP 400 with the server intact (`crates/resin-py/src/http_session.rs:1117`).
  No new plumbing, and no post-accept failure, so story 14's rule holds.

The check is on rows in **one step**, not rows in the request, because the region
is rewritten every step. Today every image of a request is packed into one step,
so the two are the same; a future change that spreads images across steps must
move the check with the packing.

Do **not** fix this in `VisionTower.forward`. A runner error after acceptance ends
the inference actor and takes the server down with it (story 14), which trades a
wrong answer for an outage. Do not fix it by growing the region either, without a
decision: the region costs `5120 x rows x 4` bytes on every rank (`ALIGN_BYTES`),
1024 rows is the checkpoint's own `max_image_tokens`, and the launch's staging
buffer (`ABUF_COLS`) is sized from it. If the region is ever grown, story 18
owns the accounting that has to come with it (the vision buffers draw on
`workspace_reserve` without being counted in it). Note that the size a step can
want is a sum over the selected requests, not one request's cap: story 18 records
why `TMAX = 2048` bounds one request and not a batch.

## Open questions

- **Limit or grow?** Refusing is honest and free. Growing the region serves more
  screenshots per request and costs device memory on all 8 ranks. Record the
  choice, and if it is "grow", record the new limit and why. Story 18 carries the
  memory arithmetic and the per-step bound for the "grow" option; this story stays
  correct either way, because it refuses against whichever `MAXLL` is configured.
- **What should the number be?** `MAXLL` is already the checkpoint's own
  `max_image_tokens`, so a request may carry the rows of one maximum image. That
  reads like the intended contract, which supports refusing rather than growing.
- **Should a partially-fitting request be allowed?** No. Measurements show it is
  unreliable in a way a client cannot predict from its own payload (10 of 169
  rows inside reads nothing; 44 of 196 reads most). A boundary is enforceable;
  a ragged allowance is not.

## Also worth telling users

`docs/vision-examples.md` publishes worked examples and should state the limit
next to them once the fix lands, so an app developer can size a request before
sending it.
