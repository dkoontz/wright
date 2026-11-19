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
