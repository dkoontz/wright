# Image work in the metrics

As a server operator, I want each request's image work in the metrics, so that I can find a slow one.

Requires: #2

## Result (validation pass 1, 2026-11-19)

FAIL. `/metrics` exposes no image, vision, or media metric; a slow image
request is indistinguishable from a slow text request. Smallest fix: a
vision-work counter and seconds histogram emitted from the tower loop in
`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py`.

## Result (card run, 2026-11-19): PASS

`resin:vision_images_total` and `resin:vision_seconds_total` now appear on
`/metrics`, one series per rank (tensor-parallel ranks run the same tower, so
all eight carry the same value, like the speculation counters). The emit site is
`_forward_vision` in the ds41 runner; a tower pass adds its image and its
seconds, including the first request's one-time graph compile.

Purge boot (352 compiled, 0 from the cache): one image request moved the
counters +1 image / +2.123 s; the next text-only request moved both by exactly
0 (`evidence/story11/`, `reports/story11-metrics-07.md`).

Not covered, recorded as a gap: CPU media preparation time is not on
`/metrics` (its cache stats live in `_media_preparation_cache_info`), and
there is no per-request attribution — the counters are per-rank cumulative.
