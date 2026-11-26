"""Live results for stories 17 and 18, measured on Typhon on 2026-11-25/26.

Server: `~/inference/wright-vision/ds4.1/serve.sh` — 8 Gaudi 2 cards, checkpoint
`/mnt/inference/models/DeepSeek-V4.1-Flash-1017`, `-c 262144 -np 8 -b 2048`,
`--spec-draft-n-max 3`, alias `ds41-vision`, port 8083. The tree is the mac checkout at
`0e863b8`, synced with `scripts/sync-typhon.sh` and built with `scripts/build_gaudi.sh --dev`.

## The KV capacity (story 18's fourth criterion)

Same cards, same checkpoint, same flags, two builds:

| build | log line |
|---|---|
| before (`588ac09`, `serve.log.prev.story1718`) | `ds41: cache 8598 slabs, 23.1 GiB per card` |
| after (`0e863b8`) | `ds41: cache 8510 slabs, 22.9 GiB per card` |

88 fewer slabs. One DeepSeek-V4.1 slab is `5632 rows x 512 B` (2.75 MiB: 40 layers plus the draft
layer at 128 rows, rounded up to the 128-row unit), so the loss is 242.0 MiB per rank against a
vision cost of 245.17 MiB — 98.7% of it, the remainder being the 2-slab slack of
`capacity_for` (`cache.py:capacity_for` returns `free // per - 2`). The story expected "at most
the vision cost", and it is.

## Admission refusals: the row boundary (story 17's first criterion)

`cases.py --status`. For each measured size, the largest image count that fits one step's 1024-row
region and the count just past it. `want` is the row sum against the limit; `got` is the server.

```
ok  100x100  n=6  rows=1014  want 200 got 200
ok  100x100  n=7  rows=1183  want 400 got 400
ok  672x672  n=4  rows=1024  want 200 got 200
ok  672x672  n=5  rows=1280  want 400 got 400
ok  700x700  n=3  rows=867   want 200 got 200
ok  700x700  n=4  rows=1156  want 400 got 400
ok  1280x800 n=1  rows=620   want 200 got 200
ok  1280x800 n=2  rows=1240  want 400 got 400
```

The 400's body, verbatim:

```json
{"error": {"message": "request admission failed: ValueError: the request's images need 1280 aligner
rows in one step, and one step's aligner region holds 1024 rows (max_image_tokens). The engine
rewrites the region every step, so one image always fits and several images stack their rows. Send
fewer images per request.", "type": "invalid_request_error"}}
```

## The fitting requests still read (story 17's third criterion, as amended)

`cases.py --baseline`, the vary-the-last-image's-label test from
[../aligner-region-1122/sweep.py](../aligner-region-1122/sweep.py), eight trials, labels
`14, 3, 27, 41, 8, 55, 62, 9`:

```
ok  100x100  n=6 rows=1014  followed 8/8
BAD 672x672  n=4 rows=1024  followed 6/8  [('27','35'), ('62','63')]
```

`positions.py` asks each position of the request, not only the last, which is what the criterion
literally asks:

```
6 x 100x100 = 1014 rows: image 1 8/8, image 2 8/8, image 3 8/8, image 4 8/8, image 5 8/8, image 6 8/8
4 x 672x672 = 1024 rows: image 1 6/8, image 2 6/8, image 3 6/8, image 4 6/8
```

672 x 672 at 6/8 matches that size's own `n = 1` baseline in
[../aligner-region-1122/sweep.txt](../aligner-region-1122/sweep.txt), which measured 6/8 at n = 1,
2, 3 and 4 alike. The two misses are digit misreads inside a number that arrived (35 for 27, 63 for
62), not a dropped image: an image that never arrives gives eight identical answers. So the
criterion's "at its size's baseline" holds. `BAD` is the harness's own 8/8 bar, not a regression.

## One image per request, five sizes (story 17's fourth criterion)

`cases.py --single`: 4 served out of 4 at 100 x 100, 560 x 560, 672 x 672, 840 x 840 and
1280 x 800. No single image is refused at any size.

## A refusal leaves the server alone (story 17's second criterion)

`cases.py --liveness`: a 5 x 672 request (1280 rows) sent beside a valid one-image request —

```
in flight: status 400 (the refusal, with the message above)
in flight: status 200, answer '27'        (its neighbour, unaffected)
ok  after the refusal: status 200 answer '41'
    /health 200 {"status":"ok"}
```

## Conversations (story 05 must not regress; story 18's ceiling)

`probe_vision_turns.py --turns 6 --ask-index`: 6/6 turns correct, 6/6 images correct when asked by
position, and the align cache advancing on every turn (`hits +8, +40, +56, +72, +88`). Six 100 x 100
images are 1014 rows, so the conversation still fits one step.

At 8 turns the seventh is refused, which is story 18's "What this does not fix" table (6 images at
100 x 100) arriving as a refusal rather than as another image's content:

```
turn 7  status 400  the request's images need 1183 aligner rows in one step ...
turn 8  status 400  the request's images need 1352 aligner rows in one step ...
```

Turns 1 to 6 stay correct. `--independent --turns 8` is 8/8, so the growth is the conversation's.

## Several requests inside one step: a new defect

`/tmp/burst.py` and `burst.py` here send N one-image requests at once, so one step carries them
all. Story 18's step guard, `_check_region`, is what answers most of them — and the run found a
defect that is neither story's:

**Two one-image requests posted at the same instant both answer one of the two images, and both
return HTTP 200.**

```
want 14 on red  -> 200 '14 red'
want  3 on green -> 200 '14 red'      the other request's image, number and colour both
```

The control is timing, not payload. `serve.log` shows what differs:

```
sent together:  prefill done ... in 351.5 ms / prefill done ... in 351.5 ms   (one native call)
                step 360 verify: 2 rows [chatcmpl_...f1, chatcmpl_...f2]
                -> 1 correct, 1 wrong
1 s apart:      step N verify: 1 rows [chatcmpl_...g1]  x2
                -> 2 correct
```

Sent together, 8 trials: 0/8 trials fully right. 0.1 s apart or more, 8 trials: 8/8. Nine at once:
3/9, the wrong answers arriving in runs (four `'3'`, four `'55'`).

Measured and ruled out: the region's rows (100 x 100 and 300 x 300 upscale to the same 39 x 39
grid and the same 169 rows, and 100 x 100 fails 8/8 where 300 x 300 fails 1/8), the align cache
(the two images' digests differ, and labels the server had never seen fail the same way with 2
tower launches), the prefix cache (`cached_tokens` 0 on both), identical prompt text (a different
question changes nothing), and same-size batching (a 100 x 100 request paired with a 672 x 672 or
a 1280 x 800 is the wrong one, in either position). `crates/resin-gaudi/` — the step fill, the
media table, the merge glue — is unchanged between `588ac09` and `0e863b8`, so stories 17 and 18
opened nothing here; the claim that it predates them is **unbisected**.

Full diagnosis, the table of ruled-out hypotheses and the next steps:
[../../reports/step-batch-image-cross-talk.md](../../reports/step-batch-image-cross-talk.md).

The guard's own behaviour, for the record:

| request | rows in the step | outcome |
|---|---|---|
| 4 x 1280 x 800 | 2480 | 400, all four (step guard) |
| 2 x 1280 x 800 | 1240 | 400, both (step guard) |
| 3 x 1024 x 768 | 1425 | 400, all three (step guard) |
| 2 x 1024 x 768 | 950 | 200, both correct |
| 2 x 840 x 840 | 800 | 200, both correct |
| 2 x 700 x 700 | 578 | 200, both correct |
| 4 x 700 x 700 | 1156 | 400, all four (step guard) |
| 3 x 672 x 672 | 768 | 200, three correct |
| 7 x 100 x 100 | 1183 | **served** — the guard never ran, the 2048-token chunk filled first |
| 9 x 100 x 100 | 1521 | **served**, 3/9 correct |

Three things to read out of this.

1. **The guard works and the server survives every one of them**: 37 refusals in `serve.log`, no
   traceback, no poisoned Engine, and a retry after each burst is a 200.
2. **Two requests of 620 rows each, every one of them legal alone, are refused together.** An app
   that sends two screenshots concurrently can be refused where either request sent alone succeeds,
   and the message says "send fewer images per request" to a client that sent one. Story 18's
   "a batch is a sum" rule working as designed, reaching a client for the first time.
3. **The batch rule is enforced unevenly**, per the last two rows: the big sizes trip the guard and
   the small ones slip past it into the wrong-answer case above.

The shipped layout runs `attn_dp_rank = 0` on all eight ranks, so every admitted image request is a
candidate for the same step — data parallelism does not bound this.

## What the runs also cleared

The three Linux-only test failures the merge left behind are fixed and were not story 17 or 18
defects: `_post`'s note swallowing the error body (`tests/test_distributed_http.py`), a cache test
that needs a native tokenizer to have a cache at all
(`tests/test_aligner_region_admission.py`), a shared-arena reserve composed with `max` instead of
`+` (`tests/test_vision_memory_in_the_shared_arena.py`), and the purge script's test refusing to
run on a host that is serving (`tests/test_purge_typhon_deploy_script.py`).
