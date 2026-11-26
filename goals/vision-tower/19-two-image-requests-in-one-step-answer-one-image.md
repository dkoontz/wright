# Two image requests in one step answer one image

As an app developer, I want each of my concurrent image requests to answer from its own image, so
that sending two screenshots at once is not a lottery.

Found 2026-11-26 on the Typhon vision server (`ds41-vision`, 8 Gaudi 2 cards), while testing story
18's rule that a step's aligner rows are a sum over its requests. Diagnosis and every measurement:
[reports/step-batch-image-cross-talk.md](reports/step-batch-image-cross-talk.md).

Requires: #2, #4

**Fixed without a card; the card criteria are open.** The sections below are the diagnosis as it was
written, so they describe the defect in the present tense. [The fix, as written](#the-fix-as-written)
names what changed, and the acceptance criteria record what is checked and what still needs a
Typhon window.

## The defect

Two one-image requests, posted at the same instant, land in one prefill step. Both answers
describe **one** of the two images. Every request returns HTTP 200.

```
want 14 on a red background    -> 200 "14 red"
want  3 on a green background  -> 200 "14 red"     the other request's image, both channels
```

Eight trials of two requests sent together: the second request named the first request's image
8/8. The same two requests, 0.1 s to 5 s apart, so they are never batched: 8 trials, 8/8 correct.
Eight requests sent at once: 3/8, and the wrong answers come in runs — four requests saying `3`,
four saying `55` — several requests sharing one step and one image.

Nothing reports it. A step whose images add up past the region is refused by story 18's
`_check_region`; these two images need 338 of the 1024 rows and are served. This is story 17's
silent wrong answer, reached by a route story 17 does not check.

## Why 17 and 18 do not cover it

Story 17 bounds **one request's** images against the region, at admission, where one request is
visible. Story 18 bounds **one step's** images, summed, and that check works: two 1280 x 800
requests are refused together with a message that names the step's 1240 rows. Both checks answer
"do the rows fit". Neither asks "did each row get its own rows", which is the question this defect
fails. The two requests here are within both bounds and still misread.

Nothing here came from those two stories: `crates/resin-gaudi/`, the step fill, the media table
and the merge glue, is unchanged between `588ac09` and `0e863b8`, and `VisionTower.run`, `meta` and
`set_media` differ only in comments. `media_table`'s row-blind listing and `vit_merge.c`'s
first-match scan both predate this fork's vision work, so the wrong answer was reachable long before
either story. **Not bisected**; a boot of `588ac09` plus this probe (~25 minutes) would pin the date.

## What is ruled out

| Hypothesis | Measurement |
|---|---|
| Small images collide in the region | 100 x 100 and 300 x 300 upscale to the **same** 39 x 39 grid and the same 169 rows: 100 x 100 fails 8/8, 300 x 300 fails 1/8, 544 x 544, 672 x 672, 1280 x 800 fail 0/8 |
| The align cache gives two images one key | The two images' `digest`s differ, and labels the server has never seen fail identically (the counters show 2 tower launches, so no cache shortcut) |
| The prefix cache reuses one prompt | `usage.prompt_tokens_details.cached_tokens` is 0 on both requests |
| The identical prompt text | Making the second request's question longer and different changes nothing |
| Only a same-size step breaks | 100 x 100 paired with 672 x 672, and with 1280 x 800: the 100 x 100 request is the wrong one, whichever position it holds |

The size pattern is a red herring worth keeping in mind, because it nearly fooled this investigation
twice. The rows and the grids are identical for 100 x 100 and 300 x 300; only the tower's duration
differs, and the duration decides how often two requests land in one plan — see "The cause".

## The cause

**A prefill step runs its rows one at a time, and each row's fill is handed the whole step's image
list.** `media_table` lists every image of that list whose token span overlaps the row it is filling,
and the merge takes the first group whose span holds a column. Two requests that start at the same
position overlap each other's columns, so each row lists both images, the first wins everywhere, and
every row of the step merges the first row's image.

- `crates/resin-py/src/gaudi_ds41.rs:1132` — a prefill plan loops `for r in 0..plan.sequence_ids.len()`
  calling `prefill_row`, which builds a **one-row** `Rows` (`rows.push(0, p, n, …)`, `:1236`). The
  fill cannot see which plan row it is filling.
- `crates/resin-gaudi/src/ds41/mod.rs::media_table` — walks `model.media`, the whole step's list, and
  lists each image whose span overlaps the row's positions. Requests of the same prompt length share
  `pos0`, so each row matches the other's image.
- `models/gaudi/resin_models_gaudi/kernels/vit_merge.c` — scans the groups in order and `break`s on
  the first whose span holds the column, because "the spans do not overlap". `media_payload.rs:657`
  enforces that **within one request's payload**. Nothing separates the rows of a batch, and no code
  ever claimed to.

A probe on the real code, no card — two rows starting at position 0, one 2 x 3 image each, filling
**row 1** — wrote `[[1, 2, 3, 0], [5, 2, 3, 6]]`: row 0's image, listed at row 1's own step column.
`ds41/mod.rs::a_row_of_a_multi_row_prefill_lists_its_own_image_only` now inverts that: filling row
1 writes `[[5, 2, 3, 6]]`.

The aligner region is **not** the problem, and neither is the align cache. `VisionTower.meta` stacks
the bases across the step's images and `run` writes each image at its own base, so both images' rows
are sitting in the region correctly. The merge is just never told the second image owns those
columns.

That accounts for the size pattern, which fooled this investigation twice. No geometry is involved:
only how often the arrival race puts two requests into one plan. A 256-row image costs the tower
~190 ms against ~30 ms for a 169-row one, so a big-image step usually finishes before the second
request is admitted — the same reason a 0.1 s delay fixes it, and the reason 100 x 100 and 300 x 300
(different sizes, identical rows) fail at different rates. Any fix has to keep explaining that.

## Acceptance criteria

**The fix is written and green without a card.** The two card criteria below need a Typhon window.

- [ ] Given two one-image requests whose images each fit the region, when they are posted so that
      they land in one prefill step, then each answer tracks its own image. The check is the label
      swap, not a status: `evidence/aligner-region-1125/burst.py --count 2 --size 100x100
      --delay 0` must read 2/2 where it now reads 1/2. `--delay 2` proves the harness is honest,
      because separate steps are already right.
- [ ] Given a step that carries N image requests' images, when each of them asks about its own
      image, then all N answer correctly: `burst.py --count 8 --size 100x100` must read 8/8, not
      3/8, and the answers must not come in runs.
- [x] Given a hardware-free test of the step's media table, when a step selects two rows that each
      carry one image, then each row's group points at that row's image: its own step column and
      its own aligner base. `ds41/mod.rs::a_row_of_a_multi_row_prefill_lists_its_own_image_only`
      produces and pins the correct output: filling row 1 lists row 1's image at row 1's own step
      column and base, and no group of row 0's. `ds41::tests::the_row_word_reduces_a_step_to_the_row_being_filled`
      pins the mapping, and `a_row_whose_column_is_not_zero_still_lists_its_own_images` pins the
      decode path, where a row's column is its real step column.
- [ ] Given a step of two image requests whose images are under the region together, when the step
      runs, then each request's answer comes from its own image even when the images differ in
      size, when they share a shape, and when one shape is 100 x 100 — the three cases this report
      measured separately because they disagreed with each other.
- [ ] Given the fix, when story 04 and story 07 are re-run on the card, then several images in one
      request and a repeated image keep working. Both write the same region, so either can be
      broken by a change here.
- [ ] Given the fix, when the align cache holds several requests' images at once, then a cache hit
      stages the image it was keyed for. Story 07 measures a repeat within one conversation; a
      hit from another row of the same step is the case this report cannot tell apart from a
      packing error.

## The fix, as written

The listing has a row now. `prefill_row` knows `r`, and the executor hands it down:

- `ds41::Model.media` grew a fifth word: each image's prompt position, aligned height and width,
  first aligner row, **and the plan row that carries it**.
- `VisionTower.meta` (`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py`) numbers that row
  from `enumerate(media)`: a plan's `media` is one item per row, so the row is the index of the item
  an image came from. `run`, `snapshot` and `vmeta_groups` take the extra word.
- `ds41::media_row(own, r)` reduces a plan row to what a fill of one row can test: `0` for that
  row's own images and `MEDIA_ROW_NONE` (`usize::MAX`) for every other row's. A prefill chunk says
  which row it is by its one row's step column, which `prefill_row` pushes as `0`; a decode fill
  hands its rows' real columns, so the test is the same one either way.
- `Ds41Executor::fill_row` binds the media list for the row it is about to fill and restores it
  after, so `media_table` lists that row's images alone. Both of `prefill_row`'s fills go through
  it, including the two inside `replay_chunk`.
- `media_table` lists an image only where the row word is the step column of the row being filled
  (and the span still reaches it). No kernel change and no region change: the region already holds
  each image at its own base, and each column of a row now meets one span.
- The step frame grew from 32 to 40 bytes per media entry, so a follower merges from the driver's
  row-scoped listing.

Story 04 (several images in one request) and story 07 (the align cache) both travel through `meta`
and `run`, whose stacking is unchanged: `meta` still adds `h * w` per image and `run` still writes
that image at that base. Only the word after the base is new.

## Also decide: what a client may send

Story 18 makes a step's images a sum, so **two requests of 620 rows each are refused together**,
each of which succeeds alone:

```
2 x 1280 x 800 (1240 rows in the step)   400  "the step's images need 1240 aligner rows,
                                                        past the 1024 the vision region holds"
2 x 1024 x 768 (950)                      200  both
```

The refusal is right on its own terms and the server stays up. But it tells a client who sent
**one** image to "send fewer images per request", which it cannot act on, and
`docs/vision-examples.md` promises "one image always fits", which a concurrent pair disproves.
**Still open.** The fix below does not touch it: a step's rows still stack in one 1024-row region, so
two 620-row requests in flight together are still refused. Three ways out; none is free and this
story does not choose. [Story 20](20-one-image-request-per-step.md) writes out the first one:

- **Spend a step on an image request.** Refuse to batch a second image request into a step that
  already carries one. Costs image throughput under load, and makes the sum refusal unreachable.
  It would have hidden the wrong answers in the table above rather than ended them, which is why it
  is no longer a candidate for them now that they have a cause and a fix; it would still answer
  this refusal, if a worst-case image latency is worth the throughput. **Written out as
  [story 20](20-one-image-request-per-step.md).**
- **Say what a step is, in the message and the docs.** Keep the rule and name the cause:
  "another request's images filled this step's aligner region; retry" plus the row counts, which
  turns an unsolvable message into a retry. Then `docs/vision-examples.md` must carry the same.
  This is the cheapest and the one that matches what the server now does.
- **Grow the region.** `MAXLL = 2048` doubles what a step holds (story 18's `V(MAXLL)`: +200 MiB
  per rank) and only moves the boundary, because the sum is unbounded in the batch size. It also
  recompiles the vision recipes under a new graph identity (story 18's open question).
