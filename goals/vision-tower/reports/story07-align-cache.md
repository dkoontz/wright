# Story 07 card verification: the align cache crashes on a cache hit

Repo 8eb80db (align-cache implementation), typhon.lan, 8x Gaudi 2, purge boot.
Verdict: **FAIL**. The first cache hit crashes the server. Evidence:
`goals/vision-tower/evidence/story07/fix1/`.

## Boot

- Purge: server-down ok; cache and logs renamed aside
  (`*.purged.20261119T111422Z`). Sync verified by content-diffing
  `deepseek_v41/vision.py` against `git show 8eb80db:` (rsync leaves the
  deploy's own commits in place, so the deploy HEAD reads ba51e63).
- `maturin develop --uv`: finished in 12 s, `resin-0.1.0` installed.
- serve.sh: `ready after 20 min 30 s: kernels 21 s, weights 20 min 05 s (63.4
  GiB per card, 54 MiB/s), recipes 3 s (352 compiled, 0 from the cache)`.
  The 32x64 tower compiled on the first image call
  (serve.log 11:37:17), as in story 11.

## The align cache under test

`VisionTower` (models/gaudi/resin_models_gaudi/deepseek_v41/vision.py) keeps
8 slots of staged aligner rows per rank (MAX_ALIGN_ROWS = 8 * MAXLL, 160 MiB
per rank), keyed by `image.digest` (SHA-256 over grid + patches, domain
`resin.deepseek.image.v1`). A hit is one d2d copy, no tower launch, so
`vision_cache_hits_total` advances while `vision_images_total` and
`vision_seconds_total` stay put.

## V table

Metrics are the sum over ranks 0-7 of `resin:vision_{images,seconds,cache_hits}_total`
plus `resin:prefix_cache_hits_total`, from `/metrics` before and after each call
(`/tmp/snap.sh`, copies as m*.txt in the evidence dir). Images: red42.png,
blue99.png (sha256 verified against png-sha256.txt on typhon). temperature 0,
max_tokens 64.

| # | Request | Expected | Observed | Verdict |
|---|---|---|---|---|
| V1 | red42, "what color and text?" (cold) | images +1/rank, seconds +~0.2 (+ tower compile), hits +0 | images +8 (1/rank), seconds +6.50 (incl. the one-time 32x64 tower compile), hits +0; answer "red ... HELLO 42" | PASS |
| V2 | red42, "one line only" (expect HIT) | images +0, seconds +0, hits +1 | **HTTP 500**: `AttributeError: 'dict' object has no attribute 'move_to_end'`; the serving process died | FAIL |
| V3 | blue99 (cold) | +1 image | not run — server dead | — |
| V4 | red42 again (HIT) | hits +1 | not run | — |
| V5 | V4 repeated byte-identical (HIT) | hits +1, same answer | not run | — |
| V6 | [red42, blue99], both (story 04 x 07) | hits +2, images +0, two distinct correct answers | not run | — |
| V7 | 25k-token text + red42, twice | record counters + prefix behavior | not run | — |
| V8 | red42, one pixel changed (PIL on typhon) | cold: +1 image, not a hit | not run | — |

## Root cause

vision.py:283 types the cache as a plain dict:

```python
self._lru: dict[str, int] = {}
```

The hit path (vision.py:341) and the re-stage path (vision.py:378) call
`self._lru.move_to_end(key)`, and `dict.popitem(last=False)` (vision.py:382)
also needs insertion order with an LRU twist. `dict` has neither
`move_to_end` nor ordered eviction with `last=`. The first cache hit therefore
raises, and the exception kills the serving actor, which takes down the whole
rank process. The fix is `collections.OrderedDict` (one import, one
annotation). The CPU tests missed it because
`tests/test_vision_align_cache.py` and the model tests stub the tower or the
device, so no real `dict` ever reaches `move_to_end` — or they replace
`_lru` wholesale.

## V7 note for the next round

The prefix-cache question stays open: `prefix_cache_hits_total` was 0 at V1
(the 272-token prompt reported `cached_tokens: 0`). The lead remains the
`radix_min` 20480 gate in `crates/resin-gaudi/src/ds41/mod.rs:522` — a
short-prompt request can never register a prefix hit. V7 on the next round
just records whether a 25k-token prompt crosses that gate.

## Server state after the crash

`serve-stop.sh` reported a stale pid; `hl-smi` shows all 8 cards at 768 MiB.
The CHANGELOG entry worker 18 pre-wrote ("A repeated image reuses its earlier
vision work") is reverted in this round's paperwork, since the behavior is
disproved.

---

# Round 2 (fix commit 581c124, 2026-11-19)

Verdict: **FAIL on correctness**. The crash is gone and the counters behave, but
a cached image can answer with another image's rows. Evidence:
`goals/vision-tower/evidence/story07/fix2/`.

The crash was the story 14 class: a post-accept runner error ended the whole
server, so one bad image call took down every other request. This round proves
story 14's priority.

## Boot

- Purge: server down, cache and logs renamed aside
  (`*.purged.20261119T114210Z`). Python-only change, so no maturin step. The
  sync was checked by grepping `OrderedDict` in the deploy's vision.py.
- serve.sh, purge cache: `ready` at 12:05:15 (about 22 min 58 s after launch:
  kernels 264, weights 59.4 GiB per card, 352 recipes compiled, 0 from the
  cache). The 32x64 tower compiled on the first image call (serve.log 12:05:29).

## V table

Order: V1, V2, V3, V4, V5, V6, V8, V7. Metrics are the sum over ranks 0-7,
taken before and after each call (`m*.txt` in the evidence dir). x8 per rank is
the same event on every rank. temperature 0, max_tokens 64. The hit counters
advance more than one per call when a request runs several step programs
(prefill chunks, draft and verify passes), which re-enter `_forward_vision`.

| # | Request | Expected | Observed | Verdict |
|---|---|---|---|---|
| V1 | red42, "what color and text?" (cold) | images +1/rank, hits +0 | images +8, seconds +6.2916 (includes the one-time 32x64 tower compile), hits +0; answer red / HELLO 42 | PASS |
| V2 | red42, "one line only" (regression check for the round-1 crash) | no 500, images +0, seconds +0, hits +1/rank | HTTP 200 in 0.60 s, images +0, seconds +0, hits +8; answer "HELLO 42" | PASS (crash fixed) |
| V3 | blue99 (cold) | images +1/rank, hits +0 | images +8, seconds +0.7271, hits +0; answer blue / HELLO 99 | PASS |
| V4 | red42, V1's question again (HIT) | hits +1/rank, images +0, red / HELLO 42 | hits +8, images +0, **answer blue / HELLO 99** (blue99's content) | FAIL |
| V5 | V4 repeated byte-identical | hits, same answer | hits +8, images +0, answer byte-identical to V4 (wrong, and deterministically so) | FAIL (same cause) |
| V6 | [red42, blue99], "each image color+text" (story 04 x 07) | hits +2/rank, images +0, two distinct correct answers | hits +32, images +0, both images answered blue / HELLO 99 | FAIL (the decisive check) |
| V7 | 25k-token text + red42, twice | record counters and prefix behavior | pass 1: images +0, hits +120, `cached_tokens: 0`, prefix hits +0. pass 2: images +0, hits +16, `cached_tokens: 27904`, prefix hits +1 | recorded |
| V8 | red42 with one pixel changed (PIL on typhon) | cold: images +1/rank, not a hit, answer still correct | images +8, seconds +0.7252, hits +16 from later passes of the same request (the image's own rows, staged by its cold launch — not a false hit on red42), answer red / HELLO 42 | PASS (no digest collision) |

Image digests (`imgdigests.txt`). The two align keys differ, which is why V3 was
cold and why the round-1 failure was not a digest collision.

```
red42.png  6ea249695e982eae31bb980b98ef51aab8f60578c720ea701d8339fbff9d832b  align-key 5ece866f...
blue99.png 3670826ab4d0a011985a45a78b90af16005ecaf8859ed2af824f300609ec89e0  align-key bea6c866...
red42px.png edd75f952f9ea27254204649b7450c22ccce3d5054e4b93e810c6a0b57a6da59  (V8, one pixel)
```

## Root cause of V4/V5/V6: the align cache never allocates a free slot

`_stage` (vision.py:376-386) picks a slot for a new key like this:

```python
slot = 0
if len(self._lru) == MAX_ALIGN_ROWS // MAXLL:
    _, slot = self._lru.popitem(last=False)
```

`MAX_ALIGN_ROWS // MAXLL` is 8, so while the cache holds fewer than 8 keys every
new image takes slot 0. Slots 1-7 stay unused. The staging copy then writes the
new image's rows over the previous image's rows in slot 0, while the older key
still maps to slot 0:

- V1 stages red42 into slot 0. V3 stages blue99 into slot 0 too, over it.
- V4 finds red42's key present, calls it a hit, and copies slot 0 — blue99's
  rows. Counters right, content wrong.
- V6 maps both keys to slot 0, so both image spans get blue99's rows.

So a wrong answer is silent: the metrics say a hit and the tokens are plausible.
The cache is a correctness bug, not just a missing speedup.

Fix, for round 3: allocate a free slot for a new key (take the lowest unused
index, or `popitem` only when full and pick from a free list), and keep the LRU
touch on a hit. A CPU guard can pin it without cards: call `_stage` with two
keys and a recording device stub, and assert the two keys land on different
slots. Round 2's container guard passes because no test ever stages two images.

## Server state

`serve-stop.sh` ran clean. `hl-smi` shows 8 cards at 768 MiB. The CHANGELOG reuse
claim stays reverted, since V4 and V6 disprove it.

---

# Round 3 (fix commit b8c4813, 2026-11-19): PASS

`_stage` now gives a new key the lowest FREE slot, and eviction reuses the
freed slot (vision.py:382-388). A CPU guard runs the real `_stage` with a fake
device and asserts two images land on two slots. Verdict: **PASS**. Evidence:
`goals/vision-tower/evidence/story07/fix3/`.

## Boot

- Purge: server down, cache and logs renamed aside
  (`*.purged.20261119T121826Z`). Python-only change; no maturin. Sync checked
  by grepping the free-slot line in the deploy's vision.py.
- serve.sh, purge cache: `ready after 24 min 53 s: kernels 20 s, weights 24 min
  28 s (63.4 GiB per card, 44 MiB/s), recipes 3 s (352 compiled, 0 from the
  cache)`. The 32x64 tower compiled on the first image call (12:43:45).

## V table

Metrics are the sum over ranks 0-7, before and after each call. A cold pass
adds 8 images (1 per rank); a hit adds 8 hits (or a multiple, when the
request's step programs re-enter `_forward_vision`). temperature 0,
max_tokens 64. The sequence starts with a cold red42 load, which gives V2 its
resident image.

| # | Request | Expected | Observed | Verdict |
|---|---|---|---|---|
| c1 | red42, cold load for V2 | images +1/rank, hits +0 | images +8, seconds +6.5371 (incl. tower compile), hits +0, answer red / HELLO 42 | PASS |
| V2 | red42, "one line only" (HIT) | images +0, seconds +0, hits +1/rank, answer HELLO 42 | images +0, seconds +0, hits +8, answer "HELLO 42" in 0.6 s | PASS |
| V3 | blue99 (cold) | images +1/rank, hits +0 | images +8, seconds +0.7295, hits +0, answer blue / HELLO 99 | PASS |
| V4 | red42, V1's question, with blue99 resident (the round-2 collision) | HIT, images +0, answer red / HELLO 42 | images +0, seconds +0, hits +8, answer red / HELLO 42 | PASS |
| V5 | V4 repeated byte-identical | HIT, same answer | bodies byte-identical, hits +8, images +0, answer identical to V4 | PASS |
| V6 | [red42, blue99], "each image color+text" (story 04 x 07) | hits, images +0, two distinct correct answers | images +0, seconds +0, hits +32, Image 1 red/HELLO 42, Image 2 blue/HELLO 99 | PASS |
| V4b | red42 again, byte-identical to V4, after V6 | HIT, answer red | answer red / HELLO 42, images +0, seconds +0, hits +0 | PASS on the answer; counter gap below |
| V8 | red42 with one pixel changed | cold: images +1/rank, not a hit, answer correct | images +8, seconds +0.7300, answer red / HELLO 42 | PASS |

## V4b: a correct answer that moves no counter

V4b repeats V4's body byte-identically. The answer is right, and no counter
moves: no images, no seconds, no hits. The reuse happened below the point
where the tower counts, so `vision_cache_hits_total` under-reads on this
path. Nothing user-visible is wrong; the metric just understates the reuse.
A later round can name that path (or make it go through the align cache and
count itself). This matches the round-1 note that an identical prompt scores
no prefix hit either.

## Round 2's bug, closed

Round 2's collision needs two different images in the cache. c1 staged red42
in slot 0 and V3 staged blue99 in slot 1. V4's answer, red / HELLO 42, proves
the two keys now own separate slots. V6 proves it again in one request.
