# Validation pass 1 — evidence

Server: `ds41-vision` on typhon.lan (`http://127.0.0.1:8083`), DeepSeek-V4.1-Flash
with the vision tower, ctx 262144, `--spec-draft-n-max 3`. Live server with other
traffic. 20 chat requests total, sequential, `temperature 0`, small `max_tokens`.

## Files

| File | Contents |
|---|---|
| `NNx.json` | The exact request body sent for case `NNx` (`NNx.json` → `NNx.resp`). Two giant bodies are described below instead of stored: `03f` (19.8 MB random PNG) and `06b` (261,757-token text + big.png). |
| `NNx.resp` | Raw response body. |
| `timings.txt` | One `curl -w` line per request, in send order (from `time_total` and `http`). |
| `models.pretty.json` | `GET /v1/models`. |
| `m07_before/mid/after.txt` | Full `/metrics` for story 07 (before 07a, between 07a and 07b, after 07b). |
| `m11_0/1/2.txt` | Full `/metrics` for story 11 (before, after one image request, after one text request). |
| `png-sha256.txt` | sha256 prefixes of the image files used, so payloads are reproducible. |
| `red42.png` `blue99.png` `page.png` `one.png` | The images. `big.png` = 3000x2200 random-noise PNG (sha `6ade71b9…`, 19,808,308 bytes), regenerable with `mkpng.py`. |
| `mkpng.py` `build.py` | The generators used on typhon (pure stdlib PNG writer + request builder). |

## Request order

03a, 03b, 03b2, 03c, 03d, 03e, 03f, 03g, 04a, 04b, 05a, 05b, 06a, 06b, 07a, 07b,
04c, 12a, txt, 12b, 12c, plus `/v1/models` ×1 and `/metrics` ×7 (no body files).

## Observed image-token sizes (from `usage.prompt_tokens`)

Checkpoint geometry (`config.json` → `vision_config`): `patch_size 14`,
`downsample_ratio 3`, `max_image_tokens 1024`, `min_pixels 295936`.

| Image | Pixels | prompt_tokens (case) | approx image tokens |
|---|---|---|---|
| red42.png 896x448 | 401,408 | 266 (06a), 273 (12a) | ~256 |
| 2 × 896x448 | — | 533 (04a) | ~2×253 |
| page.png 1024x768 | 786,432 | 508 (07a, 12c) | ~495 |
| big.png 3000x2200 | 6,600,000 | 1010 (03f) | ~995 (at the 1024 cap) |

Text-only control prompt ("Say ok.") = 7 prompt tokens.
