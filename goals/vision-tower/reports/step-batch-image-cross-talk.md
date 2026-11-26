# A step of two image requests answers one image for all of them

Found 2026-11-26 on the Typhon vision server (`ds41-vision`, 8 Gaudi 2 cards), testing story 18's
"the region is bounded per step, summed over requests" rule live.

## The defect

Send two one-image requests at the same instant. Each is legal on its own and each is far under
the 1024-row region. They land in one prefill step. **Both answers describe one of the two
images**, and every request returns HTTP 200.

```
want 14 on red     -> 200 '14 red'
want 3  on green   -> 200 '14 red'      (the other request's image, number and colour both)
```

Reproduce:

```sh
uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
    http://HOST:8083/v1 --count 2 --size 100x100 --delay 0     # 1/2 — the second names the first
uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
    http://HOST:8083/v1 --count 2 --size 100x100 --delay 2     # 2/2 — not batched, both right
```

Two requests per trial, `--count 2 --size 100x100`:

| sent | batched | trials | read their own image |
|---|---|---|---|
| together (`--delay 0`) | yes | 8 | 0/8 — in every trial, one request named the other's image |
| 0.1 s to 5 s apart | no | 8 | 8/8 |

`serve.log` shows the batching directly. Sent together, both prefills report the same duration and
the same `computed (cached)` pair — one native call — and their decode step names both IDs:

```
chatcmpl_...f1: prefill done: 200 tokens computed (0 cached) in 351.5 ms; first token 828.9 ms after admission
chatcmpl_...f2: prefill done: 200 tokens computed (0 cached) in 351.5 ms; first token 703.4 ms after admission
step 360 verify: 2 rows [chatcmpl_...f1, chatcmpl_...f2]
```

1 s apart, each decode step names one ID (`verify: 1 rows`) and both answers are right.

Nine at once: 3/9, and the wrong answers come in runs — four requests saying `3`, four saying `55`
— several requests sharing one image.

## What is ruled out

Each of these was a plausible cause and each is measured false.

| Hypothesis | Test | Result |
|---|---|---|
| The images are too small, and their rows collide in the region | 100 x 100 and 300 x 300 upscale to the **same** 39 x 39 grid and the same 169 rows. 100 x 100 fails 8/8, 300 x 300 fails 1/8, 544 x 544 fails 0/8, 672 x 672 fails 0/8. | geometry is not the cause |
| The align cache keyed two different images alike (`image.digest`) | Rendered the two images through the recipe and compared digests, and repeated the live probe with labels the server had never seen. | digests differ; fresh labels fail the same way, and the counters show 2 tower launches plus 2 cache hits |
| The prefix cache reused one prompt's tokens | Read `prompt_tokens_details.cached_tokens` on both requests | 0 cached on both |
| Identical prompt text confused the two rows | Second request asks a longer, different question | still wrong |
| A mixed-size step hides it | 100 x 100 paired with 672 x 672, 1280 x 800 | the 100 x 100 request is the wrong one every time, whichever position it holds |
| A story 17 or 18 change caused it | Neither story touches the step fill or the packing. `crates/resin-gaudi/` — the fill, the media table, the merge glue — is untouched between `588ac09` and `0e863b8`, and `VisionTower.run`, `meta` and `set_media` are unchanged apart from comments. | presumed pre-existing, **not bisected** — see below |

The one variable that decides it is **whether the two requests share a prefill step**. That is
the same fact story 18's `_check_region` is built on.

## The cause

**A prefill step runs its rows one at a time, and each row's fill is given the whole step's image
list.** `media_table` lists every image in that list whose token span overlaps the row it is
filling, and the merge takes the first group whose span holds a column. Two requests that start at
the same position overlap each other's columns, so each row's fill lists both images, the first
wins everywhere, and every row of the step merges the first row's image.

The three pieces:

- `crates/resin-py/src/gaudi_ds41.rs:1132` — a prefill plan runs `prefill_row` in a loop, one row
  per call. Inside, `rows.push(0, p, n, …)` (`:1236`) builds a **one-row** `Rows`.
- `crates/resin-gaudi/src/ds41/mod.rs::media_table` — walks `model.media`, the whole step's list,
  and lists each image whose span overlaps the row's positions, at `column + start - pos0`. Two
  sequences of the same prompt length share `pos0`, so each row matches the other's image. The
  fill has no idea which row of the plan it is filling, so it cannot filter.
- `models/gaudi/resin_models_gaudi/kernels/vit_merge.c` — scans the groups in order and `break`s on
  the first whose span holds the column: "the spans do not overlap".

The claim that they do not overlap is `vit_merge.c`'s comment, and it points at
`crates/resin-py/src/media_payload.rs:657-660`, which enforces ordering and separation **within one
request's payload**. Nothing separates the rows of a batch, and no code ever claimed to.

A probe on the real code, no card needed, on a step of two rows starting at position 0 with one
2 x 3 image each (`(1,2,3,base 0)` and `(5,2,3,base 6)`), filling **row 1**:

```
row 1's media table: [[1, 2, 3, 0], [5, 2, 3, 6]]
                      ^^^^^^^^^^^ row 0's image, listed at row 1's own step column 1
```

`crates/resin-gaudi/src/ds41/mod.rs::a_row_of_a_multi_row_prefill_lists_another_rows_image` pins
that output. A fixing change inverts it.

The speculative path has the same absence and shows it more bluntly. `speculate` (`gaudi_ds41.rs:878`)
pushes **all** `b` rows into one `StepRows`, at columns `r * width` and their own `starts`, and the
verify step is one fill. A probe of that shape — two rows at the same `pos0`, one 2 x 3 image each —
gives:

```
verify step groups: [[-7, 2, 3, 0], [-7, 2, 3, 6]]
                                  two groups, the same step column
```

The probe gives row 1 a `pos0` of 8 against an image whose span is positions 1..9, so its span does
reach the row — longer than a real decode row's, which story 18's phase rule counts on ending before
`pos0`. Whether a real decode step can reach an image's rows is a separate question and this run did
not settle it. It is recorded because the missing row index is one fact about `media_table`, not one
about prefill, and the same absence shows in a shape that takes one fill.

The aligner region itself is **not** the problem. `VisionTower.meta` stacks the bases across every
image of the step, and `run` writes each image at its own base, so both images' rows are sitting in
the region correctly. Only the listing is wrong: the merge is never told that the second image owns
those columns.

This explains every measurement above. Two 200-token prompts put their spans at the same step
columns, so they collide; the first image of the step wins, which is why the **first** request of
each run is the right one and the rest repeat it. Larger images usually survive because the tower
is slower per image (~190 ms at 256 rows, ~30 ms at 169), which narrows the window in which the
second request is admitted into the same plan — the same reason `--delay` fixes it. Nothing about
image geometry is involved, which is why 100 x 100 and 300 x 300, whose rows are identical, differ
only in how often the race is won.

## Why it is not a story 17 or 18 defect, and what they changed

Stories 17 and 18 add checks. Neither packs rows, lists images in a step, nor merges anything:

- story 17 refuses at admission (`crates/resin-recipe/src/media/deepseek.rs`,
  `crates/resin-py/src/recipe.rs`),
- story 18 refuses a step whose rows add up past the region
  (`deepseek_v41/runner.py::_check_region`), before anything runs,
- `git diff --stat 588ac09..HEAD -- crates/resin-gaudi` is empty.

So the wrong answer was reachable before: nothing in these stories opened the path. **This run
did not prove it**, because proving it needs a boot of the earlier build, and the tree was not
reverted for that. If that check matters, boot `588ac09` and run the same probe — about 25 minutes.

What the stories did change is what a client sees at the **edge** of this rule: two 620-row
requests in one step now get a clean 400 naming the step's 1240 rows, where before they would
have been served and one of them would have read the other's rows. Inside the rule — two 169-row
requests, 338 rows, well under 1024 — the server still answers silently and wrongly, which is the
behaviour story 17 exists to end, in a place story 17 does not look.

## Where the step's sum is enforced unevenly

| request | rows summed | outcome |
|---|---|---|
| 4 x 1280 x 800 | 2480 | 400, all four (step guard) |
| 2 x 1280 x 800 | 1240 | 400, both (step guard) |
| 3 x 1024 x 768 | 1425 | 400, all three (step guard) |
| 7 x 100 x 100 | 1183 | **served** |
| 9 x 100 x 100 | 1521 | **served**, 3/9 correct |

This is not two rules. `_check_region` sums `plan.media` over the rows of **one plan**, and how
many requests land in one prefill plan is a scheduling race. A 1280 x 800 request holds the tower
long enough that a concurrent pair is usually planned together, so the sum is visible and the guard
fires. Nine 100 x 100 requests are planned in several small plans, none of them passing 1024 on its
own, so the guard sees a small sum each time and never fires — and each multi-row plan answers from
its first row's image. The 3/9 is consistent with two or three plans of three or four rows each.

## The fix, and what it touches

The listing needs a row. Two shapes, both small:

- **Tell the fill which row it is filling.** `prefill_row` knows `r`; pass it down, and give
  `Model.media` a row index per image (or a `media_indptr` alongside `Rows`). `media_table` then
  lists the images of that row alone. The region already holds them at the right base, so nothing
  else moves, and `vit_merge.c` needs no change: each column then meets one span.
- Or **give each row its own media table**, if the fill ever wants one table per launch. That is a
  kernel change and a wider step-table change; the first option needs neither.

`vision.py::vmeta_groups` mirrors `media_table` and has the same one-list-per-step shape, so it
changes with it. Story 04 (several images in one request) and story 07 (the align cache) both
travel through `meta` and `run`, which are correct as they stand — a fix that changed `meta`'s
stacking would break them, and neither is a reason to leave this.

### Written (2026-11-26), as the first option

`ds41::Model.media`'s entries grew a fifth word, the plan row that carries the image, and
`VisionTower.meta` numbers it from `enumerate(media)` (a plan's `media` is one item per row).
`Ds41Executor::fill_row` binds that list for the row it is about to fill and `media_table` tests it
against the row being filled: `ds41::media_row(own, r)` reduces the row to `0` for that row's own
images and `MEDIA_ROW_NONE` for the rest, and a prefill chunk's one row is column `0`
(`prefill_row` pushes `column: 0`), while a decode fill hands its rows' real columns and so meets
the same test. The step frame widened from 32 to 40 bytes per entry for the followers.

Nothing else moved: `vit_merge.c`, the region, `meta`'s stacking and `run`'s per-image base are all
untouched. The card measurement is still open.

## The client contract a step's sum needs

Story 18 makes a step's images a sum over its rows, so two requests of 620 rows each are refused
together when each succeeds alone. The refusal is right on its own terms and the server stays up,
but the 400 says "send fewer images per request" to a client that sent **one**, and
`docs/vision-examples.md` promises "one image always fits", which a concurrent pair disproves. The
fix above does not remove that: a step's rows still stack in one 1024-row region. The message and
the docs should name the real cause — another request's images filled the step — and say to retry.
