# Text-only models refuse images

As an app developer, I want a text-only model to refuse images clearly, so that I get no silent wrong answer.

Requires: #2

## Result (card session, 2026-11-20)

RUNNABLE and PASS. A text-only preset booted live on typhon: Qwen3.8-Flash-Next-FP8
(preset `qwen4_exp-gaudi2`, ctx 2048, port 8085), ready after 13 min 18 s. One
image POST returned 400 with the message "request admission failed: ValueError:
this model serves text only; remove image and video inputs", matching the
published message. A text request to the same server served normally. Evidence:
`evidence/card-session-1120/story08/`.

## Result (validation pass 1, 2026-11-19)

NOT RUNNABLE on the vision server (it serves only ds41-vision). Code path
verified: `TextOnlyRecipe.render` in `deploy/models.py` raises, and the HTTP
layer returns 400 "this model serves text only; remove image and video
inputs". A live check needs a text-only preset on any machine.
