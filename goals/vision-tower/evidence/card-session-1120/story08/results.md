# Story 08 live check, 2026-11-20 08:49Z, typhon, 8 Gaudi 2 cards

A text-only model booted and served on port 8085: Qwen3.8-Flash-Next-FP8 at
/mnt/inference/models/Qwen3.8-Flash-Next-FP8, preset qwen4_exp-gaudi2, ctx 2048
(the preset's pinned context), 8 ranks, `python -m deploy.serving` from the
session repo. Ready after 13 min 18 s (boot.txt). `/v1/models` reports
`supports_vision: false`.

- Image request (the same red42.png data URL, refuse.json): HTTP 400,
  error.message "request admission failed: ValueError: this model serves text
  only; remove image and video inputs". Matches the published message.
- Text control (text-ok.json): HTTP 200, tokens generated (content empty
  because the 16-token budget went to reasoning at effort default; the serve
  path works).

Verdict: PASS. The 400 and its message come from the live server, not the code
path alone.
