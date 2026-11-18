# Several images in one request

As an app developer, I want several images in one request to stay distinct, so that I can compare screenshots.

Requires: #2

## Result (validation pass 1, 2026-11-19)

FAIL on the live server. The request 200s with the right token budget, but the
model sees only the last image: `rg_vit_copy_f32` (vision.py:163) always copies
the aligner output to region row 0, so each image overwrites the previous one,
while `Vision.meta` assigns distinct base rows. Fix in progress
(`reports/story04-multimage-fix.md`); card verification pending.
