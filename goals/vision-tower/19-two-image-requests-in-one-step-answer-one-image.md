# Two image requests in one step answer one image

As an app developer, I want each of my concurrent image requests to answer from its own image, so
that sending two screenshots at once is not a lottery.

Found 2026-11-26 on the Typhon vision server (`ds41-vision`, 8 Gaudi 2 cards), while testing story
18's rule that a step's aligner rows are a sum over its requests. Diagnosis and every measurement:
[reports/step-batch-image-cross-talk.md](reports/step-batch-image-cross-talk.md).

Requires: #2, #4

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
`set_media` differ only in comments. The read is that this predates them — **unbisected**; a boot
of `588ac09` plus this probe (~25 minutes) would prove it.

## What is ruled out

| Hypothesis | Measurement |
|---|---|
| Small images collide in the region | 100 x 100 and 300 x 300 upscale to the **same** 39 x 39 grid and the same 169 rows: 100 x 100 fails 8/8, 300 x 300 fails 1/8, 544 x 544, 672 x 672, 1280 x 800 fail 0/8 |
| The align cache gives two images one key | The two images' `digest`s differ, and labels the server has never seen fail identically (the counters show 2 tower launches, so no cache shortcut) |
| The prefix cache reuses one prompt | `usage.prompt_tokens_details.cached_tokens` is 0 on both requests |
| The identical prompt text | Making the second request's question longer and different changes nothing |
| Only a same-size step breaks | 100 x 100 paired with 672 x 672, and with 1280 x 800: the 100 x 100 request is the wrong one, whichever position it holds |

The size pattern is a red herring worth keeping in mind, because it nearly fooled this
investigation twice. Whatever differs between a 100 x 100 and a 300 x 300 request at the merge is
not in the image's rows — the grids and the row counts are the same — so it is in timing or in
padding, and any fix has to explain it.

## The leading suspicion, and what to read first

`vit_merge` picks a column's source by scanning a flat list of groups
(`kernels/vit_merge.c`: "the first group whose span holds a column owns it", `break` after a
match). Each group is `(start column, H, W, aligner base)` — a **step** column and a step-wide
aligner row, with no row index in the group. `media_table` (`crates/resin-gaudi/src/ds41/mod.rs`)
builds the list by walking every image of every row of the step and taking the first step row
whose position range overlaps the image's span, writing `rows.column[k] + start - pos0`.

So one flat table serves every row of the step, and the merge's scan has no row index to filter
on. Two image requests whose prompts put their spans at the same step columns are one table with
two groups over the same columns, first match wins, and both rows merge the same image — which
matches the failure, the runs of repeated answers, and the dependence on prompt shape. Two
100 x 100 requests have prompts of 200 tokens with the span at the same offset, so their spans
overlap column-for-column; the same pair 2 s apart never shares a table and is correct.

The table's own comment says "spans cannot overlap — the payload's checks order and separate them
(`crates/resin-py/src/media_payload.rs`)", which is true **within one request** and unproven
across the rows of a batch. What the measurements do not explain is why 300 x 300 and 672 x 672
pairs usually survive: their spans sit at the same offsets the same way, so something else must
keep them out of one table — the likeliest being that a 256-row image costs the tower ~190 ms
against ~30 ms for a 169-row one, so a slow step lets the second request arrive after it. That
matches the one clean control here: the same pair 0.1 s apart is correct whatever the size. Any
fix has to explain the size pattern too, because "never batch two image requests" looks like it
works on the sizes where it happens to be timing out.

## Acceptance criteria

None are checked. The card ones need a Typhon window.

- [ ] Given two one-image requests whose images each fit the region, when they are posted so that
      they land in one prefill step, then each answer tracks its own image. The check is the label
      swap, not a status: `evidence/aligner-region-1125/burst.py --count 2 --size 100x100
      --delay 0` must read 2/2 where it now reads 1/2. `--delay 2` proves the harness is honest,
      because separate steps are already right.
- [ ] Given a step that carries N image requests' images, when each of them asks about its own
      image, then all N answer correctly: `burst.py --count 8 --size 100x100` must read 8/8, not
      3/8, and the answers must not come in runs.
- [ ] Given a hardware-free test of the step's media table, when a step selects two rows that each
      carry one image, then each row's group points at that row's image: its own step column and
      its own aligner base. Today's `media_table` output for that step is what the test must pin,
      and it is the smallest thing here that can be wrong.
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
Three ways out; none is free and this story does not choose:

- **Spend a step on an image request.** Refuse to batch a second image request into a step that
  already carries one. Costs image throughput under load; makes both this defect and the sum
  refusal unreachable, and today the failure already serialises them in another sense.
- **Say what a step is, in the message and the docs.** Keep the rule and name the cause:
  "another request's images filled this step's aligner region; retry" plus the row counts, which
  turns an unsolvable message into a retry. Then `docs/vision-examples.md` must carry the same.
- **Grow the region.** `MAXLL = 2048` doubles what a step holds (story 18's `V(MAXLL)`: +200 MiB
  per rank) and only moves the boundary, because the sum is unbounded in the batch size. It also
  recompiles the vision recipes under a new graph identity (story 18's open question).
