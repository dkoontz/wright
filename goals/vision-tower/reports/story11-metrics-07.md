# Story 11 (image work in the metrics) and the story 07 re-measure

Date: 2026-11-19. Tree at 4e9c9eb plus this change. Cards: typhon, 8x Gaudi 2, port
8083, `--spec-draft-n-max 3`, ctx 262144. Purge boot: **352 compiled, 0 from the
cache**, ready after 22 min 06 s (`serve.log`, 09:50:54 UTC). One tower compile during
the run: `ds41 vision: compiling the 55x74 tower` (09:51:28), from the first request.

## What the change adds

Two per-rank counters on `/metrics`, filled by the ds41 runner's step program:

- `resin:vision_images_total` — images this rank pushed through the tower.
- `resin:vision_seconds_total` — seconds this rank spent in tower passes (compile,
  uploads, launch, sync, and the `d2d` staging copy).

Emit site: `_forward_vision`
(`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py`), which wraps
`VisionTower.run` with `time.perf_counter()` and adds `len(meta)` images. The
runner's `metrics_snapshot` now calls the executor's snapshot, keeps its native
fields, and adds the two totals. The counters are cumulative, like the
speculation counters.

Sites changed (the map's four, all of them): `RunnerMetricsSnapshot`
(`crates/resin-core/src/metrics.rs`), the PyO3 constructor/getters
(`crates/resin-py/src/metrics.rs`, plus the hand-refreshed `resin/_resin.pyi`),
`MetricsEncoder::runner` (`crates/resin-http/src/metrics_encoder.rs`), and the
runner. `docs/metrics.md` gained the rows. No Rust signature broke, so
`RunnerMetrics(**as_dict())` in the distributed gather round-trips (verified on
typhon). Because the tree has a Rust change, the deploy needed the maturin
rebuild after the rsync.

Per-rank duplication: tensor parallel runs the same tower on every rank, so all
eight series carry the same value, exactly like `spec_*`. Summing ranks gives
card-seconds, not wall time.

Gap, recorded: CPU media preparation (decode/resize/patchify in
`media_preprocess`) is NOT in these numbers. Its cache stats live in
`_media_preparation_cache_info`, not `/metrics`, and no existing hook feeds
`/metrics` without a second cross-boundary channel. A slow preparation shows
only in the HTTP latency histograms.

## Story 11 verdict: PASS

Image request (page.png + "What text appears in this image?", temperature 0),
then a text request (count to forty), each after a scrape
(`evidence/story11/m_*.txt`; rank 0 shown, ranks 1-7 match to ~0.03 s):

| scrape | after | images | seconds | Δseconds |
|---|---|---|---|---|
| m_0 | boot + warm-up | 0 | 0.000 | — |
| m_1 | 1 image request | 1 | 2.1232 | +2.1232 |
| m_2 | 1 text request | 1 | 2.1232 | +0.0000 |

Both counters move only for the image request. The 2.12 s includes the one-time
55x74 tower compile; later image requests add ~0.219 s each. A text request
leaves both counters exactly equal.

## Story 07 re-measure: NEEDS-CHANGE (the tower reruns on every repeat)

What "reuse" would mean, defined first: a plan carrying media runs
`vision.run` before the step — `_forward_vision` fires per step whose plan has
media, regardless of whether the Engine restored the span's KV from the prefix
cache. So the metric advances per image per request, and a repeat that saves
only prefill time still pays the full tower pass. The metric cannot lie about
this, because the counter sits at the launch, not at a cache lookup.

Same image (`/tmp/s11_page.png`, sha256
`ecf673b956a0ff57b657841eb5a322459839356e9a486723cacfb3cc356c4a73`, matching
the mac copy), temperature 0, `max_tokens` 32
(`evidence/story07/`, bodies mirrored in `evidence/story11/`):

| call | question | time_total | prompt | cached | Δimages | Δseconds |
|---|---|---|---|---|---|---|
| img_q1 | "What text appears…" (first) | 3.883 s | 508 | 0 | +1 | +2.123 (incl. compile) |
| txt | text-only, 19 prompt tokens | 0.173 s | 19 | 0 | 0 | 0 |
| img_q2 | "How many words…" | 0.881 s | 509 | 0 | +1 | +0.2187 |
| img_q3 | identical body to q1 | 0.930 s | 508 | 0 | +1 | +0.2190 |
| img_q4 | identical body (again) | 0.928 s | 508 | 0 | +1 | +0.2182 |
| img_q5 | identical body (again) | 0.930 s | 508 | 0 | +1 | +0.2195 |

Two findings:

1. Different question, same image (q1 → q2): the tower reran. Δimages +1,
   Δseconds +0.2187. Wall time dropped 3.883 → 0.881 s, but that is the tower
   compile leaving the first call, not reuse.
2. Fully identical request four times (q3/q4/q5): the tower reran every time —
   +1 image and ~+0.219 s each call — and `prefix_cache_hits_total` stayed 0
   with `cached_tokens: 0` in every usage record. The identical-prompt repeat
   does not skip prefill either: `prefix_cache_entries` reports 0 throughout,
   so nothing from the earlier call was still resident to reuse.

Fix, NOT implemented (per the task): key a small align-row cache by
`media.digest()` in `_forward_vision`, or skip the tower when the span is
fully resident (the map's proposal,
`reports/story-validation-map.md` story 07). The numbers above size it: ~0.22
s of device time per repeat call, ~25% of the repeat's 0.9 s wall time. A
separate question remains why an identical prompt never registers a prefix
cache hit at all; that belongs to the same fix round.

## Checks

- mac: `cargo clippy/test -p resin-gaudi` green; `resin-py` does not compile on
  macOS (Linux-only `libc`/`http_replicas` cfgs), as before the change; the
  Linux build on typhon (maturin) succeeded, which covers resin-py.
- `pytest tests/test_vision_metrics.py` (new, source-reading guard) 4 passed;
  `tests/test_ds41_multimage_vision.py` + `tests/test_ds41_draft_binds.py` 15
  passed. The wider `tests/` run stays broken on the mac for the pre-existing
  reason: `resin/_resin.abi3.so` is older than the tree (missing `CachePool`),
  identical before and after this change. ruff clean; `ty` shows the 5
  pre-existing environment import errors only.
- Server stopped; cards back to the 768 MiB baseline.
