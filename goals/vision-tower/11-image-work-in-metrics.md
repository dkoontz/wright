# Image work in the metrics

As a server operator, I want each request's image work in the metrics, so that I can find a slow one.

Requires: #2

## Result (validation pass 1, 2026-11-19)

FAIL. `/metrics` exposes no image, vision, or media metric; a slow image
request is indistinguishable from a slow text request. Smallest fix: a
vision-work counter and seconds histogram emitted from the tower loop in
`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py`.
