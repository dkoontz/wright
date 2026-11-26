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

## The two things the batch rule needs

1. **A step's images must reach their own rows.** Where a step selects several image requests,
   each row's span must merge from its own image. Today the step's media table appears to carry
   the images of all rows in one list, and the merge's column arithmetic is relative to the step,
   so two rows with prompts of the same shape can both be merged from one image
   (`crates/resin-gaudi/src/ds41/mod.rs::media_table`, `vision.py::vmeta_groups`,
   `kernels/vit_merge.c`). The first thing to establish is what the merge kernel uses to decide
   which row a group belongs to, because `media_table` writes no row index into the group.
2. **Decide the client contract for a step's sum.** Story 18 says a step's rows are a sum over
   requests, so two requests of 620 rows each are refused together, each of which succeeds alone.
   That is a real refusal for a client that broke no rule per request, and the 400 says "send
   fewer images per request" — advice that cannot help, since the client sent one.
   `docs/vision-examples.md` promises "one image always fits", which a concurrent pair disproves.

## Where the step's sum is enforced unevenly

From the same window, N concurrent one-image requests:

| request | rows in the step | outcome |
|---|---|---|
| 4 x 1280 x 800 | 2480 | 400, all four (step guard) |
| 2 x 1280 x 800 | 1240 | 400, both (step guard) |
| 3 x 1024 x 768 | 1425 | 400, all three (step guard) |
| 7 x 100 x 100 | 1183 | **served** |
| 9 x 100 x 100 | 1521 | **served**, 3/9 correct |

The large sizes trip `_check_region`; the small ones never do, because the step's 2048-token
prefill chunk fills before the step's rows pass 1024. So the guard that makes the batch case safe
for big images does not run for small ones, and the small-image case answers 200 with the wrong
image. Whether the served 1183-row step merges more rows than the region holds is the question the
next story has to answer; the 3/9 above is consistent with it doing so.
