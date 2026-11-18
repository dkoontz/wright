# Repeat an image without repeat work

As an app developer, I want a repeated image to reuse its earlier work, so that repeat calls stay fast.

Requires: #2

## Result (validation pass 1, 2026-11-19)

PARTIAL. The second call with the same image is 2.2x faster, but no metric
proves the tower was skipped: the prefix cache only hit the differing text, and
no vision-work counter exists (story 11). Re-measure after story 11 lands.
