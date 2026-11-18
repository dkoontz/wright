# /v1/models reports vision

As a server operator, I want `/v1/models` to show that this model takes images, so that clients pick it for vision.

Requires: #2

## Note from story 02 refinement

Story 02 clears the registry's media flag, which makes `/v1/models` report
image input at the same time. This story is now a verification of that
report, not an implementation.

## Result (validation pass 1, 2026-11-19)

PASS on the live server. `/v1/models` reports `supports_vision: true` and
`input_modalities: ["text","image"]`.
