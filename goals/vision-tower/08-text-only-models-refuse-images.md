# Text-only models refuse images

As an app developer, I want a text-only model to refuse images clearly, so that I get no silent wrong answer.

Requires: #2

## Result (validation pass 1, 2026-11-19)

NOT RUNNABLE on the vision server (it serves only ds41-vision). Code path
verified: `TextOnlyRecipe.render` in `deploy/models.py` raises, and the HTTP
layer returns 400 "this model serves text only; remove image and video
inputs". A live check needs a text-only preset on any machine.
