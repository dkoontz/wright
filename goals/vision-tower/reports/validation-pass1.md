# validation-pass1 — report

Server: `ds41-vision` on typhon.lan, `http://127.0.0.1:8083`, DeepSeek-V4.1-Flash +
vision tower, ctx 262144, `--spec-draft-n-max 3`. Read-only checks; 20 chat
requests, sequential, `temperature 0`. Raw evidence:
`goals/vision-tower/evidence/validation-pass1/` (see its `README.md`).

Images used (see `png-sha256.txt`): `red42.png` (896x448, red background, white
"HELLO 42"), `blue99.png` (896x448, blue background, white "HELLO 99"),
`page.png` (1024x768, dark blue page, "INVOICE 7 / TOTAL 148 / PAGE 3"),
`one.png` (1x1), `big.png` (3000x2200 random noise, 19.8 MB).

---

## Story 03 — Clear errors for bad image input

**VERDICT: PASS**

Evidence: `03a.json`/`03a.resp` … `03g.resp`, `timings.txt`.

Every bad input returned HTTP 400 with a specific `invalid_request_error`
message. The server never crashed and never answered a broken image.

| Case | HTTP | Error body (message) |
|---|---|---|
| a not-base64 data URL | 400 | `request admission failed: ValueError: image data URL contains invalid base64` |
| b truncated PNG (valid base64, half the file) | 400 | `… ValueError: invalid image: unexpected end of file` (`03b2.resp`) |
| b′ truncated data URL string | 400 | same as (a) — `03b.resp` |
| c zero-byte image | 400 | `… ValueError: image bytes must not be empty` |
| d `data:text/plain` | 400 | `… ValueError: unsupported image media type: "text/plain"` |
| e 1x1 pixel | **200** | answered "This image is entirely **black**." (real pixel is rgb(10,20,30)) |
| f ~20 MB PNG (19.8 MB, 3000x2200) | 200 | described as "a uniform, full-frame field of visual noise", 12.8 s |
| g remote `https://` URL | 400 | `… ValueError: image URLs must be base64 data URLs; remote fetching is disabled` |

Notes: (e) is a valid image, so a 200 is correct; the near-black answer is a model
quality point, not an input-validation bug. (f) shows no size cap — 19.8 MB was
accepted and served (the 12.8 s was mostly request upload plus the token cap hit).

## Story 04 — Several images in one request

**VERDICT: FAIL**

Evidence: `04a.*`, `04b.*`, `04c.*`, `timings.txt`.

The request succeeds (HTTP 200) and the image token budget is correct (two
896x448 images cost 533 prompt tokens ≈ 2 × ~253; three images 1030). The
**images are not kept distinct**: the model sees only one of them.

- 04a (red42 + blue99), answer verbatim:
  `Based on the image provided:\n\n**Background Color:** Solid blue\n**Text:** HELLO 99`
  — the red image is missing entirely.
- 04b (red42 + blue99 + page), answer verbatim:
  three sections, all three `Dark navy blue` / `0 CE 7\nTOTAL 148\nPAGE 3`
  (the third image, garbled). The model had one picture, not three.
- 04c (two images, forced two-line format, to rule out phrasing):
  `Image 1: blue, HELLO 99\nImage 2: blue, HELLO 99` — same image twice.

Root cause in the code (read, not run): `Vision.meta` gives each image a
distinct first aligner row `base`, and `Vision.snapshot` reads rows up to
`max(base + h*w)`, so the fill expects the images stacked in the region. But
`Vision.forward` runs the tower per image and the graph's last node,
`rg_vit_copy_f32 [a2] -> [vit.align]` (`vision.py:163`), always copies to region
row 0 — image *i+1* overwrites image *i*. The last image's rows are all that
survive, matching the answers above.

Smallest fix: pass each image's `base` into `VisionProgram.forward` and give
`rg_vit_copy_f32` that row offset (the kernel already takes the destination
region as its operand).

## Story 05 — Images stay in the conversation

**VERDICT: PASS**

Evidence: `05a.*`, `05b.*`.

- 05a (image in user turn 1, assistant turn, text-only follow-up "What color was
  the background in my first message?"): `The background color was blue.` ✔
- 05b (image in turn 1, second text question about number + color):
  `The number in the image is 42, and the background color is red.` ✔

The image part in the earlier turn is retained and re-read by the follow-up
(prompt_tokens 294 / 293 ≈ 256 image tokens + chat template).

## Story 06 — Image tokens count in the context limit

**VERDICT: PASS**

Evidence: `models.pretty.json`, `06a.*`, `06b.json` is described in the README,
`06b.resp`, `timings.txt`.

`/v1/models` reports `max_context_tokens: 262144`. One image request (06a) used
266 prompt tokens for a 10-word question, so the image is ~256 prompt tokens
(the 896x448 image; the cap `max_image_tokens 1024` was confirmed by big.png,
1010 prompt tokens).

The over-limit request (06b) was 261,757 text tokens (counted with the
checkpoint's own `tokenizer.json`) + `big.png` + a short instruction, `max_tokens
1`:

```
HTTP 400  {"error":{"message":"request admission failed: ValueError: request
context length 262769 exceeds Engine context_length 262144","type":"invalid_request_error"}}
```

262769 − 261757 ≈ 1012, so the image's ~1000 tokens are inside the rejected
count. Text alone (261,757) fits. No crash, no silent truncation.

## Story 07 — Repeat an image without repeat work

**VERDICT: PARTIAL (reuse not demonstrated)**

Evidence: `07a.*`, `07b.*`, `m07_before.txt`, `m07_mid.txt`, `m07_after.txt`,
`timings.txt`.

Same image (`page.png`), two questions:

| Call | time_total | prompt_tokens | cached_tokens |
|---|---|---|---|
| 07a "What text appears…" | 2.018 s | 508 | 0 |
| 07b "How many words…" | 0.917 s | 511 | 0 |

The second call was 2.2× faster wall-clock. But `/metrics` shows no number that
proves vision work was skipped: `prefix_cache_hits_total` rose 141 → 142 (the
~14-word text prefix hit) and `prefix_cache_misses_total` 20 → 21; the question
text differs, so the image tokens sit after a differing prefix and are *not*
prefix-cached. `uncached_prompt_tokens_histogram_sum` grew by 2,482 over the 3
requests in the window, which is consistent with full re-prefill. No metric
exposes image-encoder work at all (see story 11), so reuse cannot be confirmed or
denied from the counters. The code does have a media/pixel cache
(`crates/resin-py/src/media_payload.rs` `cache_key`, tested in
`tests/test_recipe_media_cache.py`), which would skip decode+preprocess but not
the tower. Smallest next step: expose a vision counter (story 11's fix), then
re-measure.

## Story 08 — Text-only models refuse images

**VERDICT: NOT RUNNABLE HERE (code path verified)**

`deploy/models.py` sets `media=False` for `qwen3-8-27b-gaudi2`,
`mistral_large4-gaudi2` and others (`media: bool = True` default, line 78). This
server serves only `ds41-vision`, so no live check is possible.

Code path: `deploy/models.py` `TextOnlyRecipe.render` raises
`ValueError("this model serves text only; remove image and video inputs")` when
`prompt.media is not None`, and `crates/resin-http` maps an admission `ValueError`
to HTTP 400 `invalid_request_error` — the same envelope seen in story 03. So a
media request to a `media:false` model returns 400 before the Engine sees it.
`model_capabilities` also reports `input_modalities=("text",)` for those presets.

## Story 09 — /v1/models reports vision

**VERDICT: PASS**

Evidence: `models.pretty.json`.

```json
{"id":"ds41-vision","max_context_tokens":262144,"supports_vision":true,
 "input_modalities":["text","image"],"output_modalities":["text"]}
```

## Story 11 — Image work in the metrics

**VERDICT: FAIL (no per-request image metric)**

Evidence: `m11_0.txt` (before), `m11_1.txt` (after one image request),
`m11_2.txt` (after one text request).

`/metrics` exposes no image, vision, media or preprocessing metric. The full
metric-name list on this server has nothing matching image/vision/media/preprocess.
Per-request image work is invisible: a slow image request looks like a slow text
request in `http_request_latency_seconds` / `time_to_first_token_seconds`.

Speculation counters are present and move (story 13 evidence, rank="0"; all 8
ranks carry the same values):

| Counter | m11_0 | m11_1 (after image req 12a) | m11_2 (after text req txt) |
|---|---|---|---|
| `resin:spec_draft_tokens_total` | 105,612 | 106,131 (+519) | 110,634 (+4,503, other traffic) |
| `resin:spec_accepted_tokens_total` | 58,867 | 59,071 (+204) | 61,304 (+2,233, other traffic) |
| `resin:spec_verify_rows_total` | 35,204 | 35,377 (+173) | 36,878 (+1,501, other traffic) |

Drafting is active during image generation too (the image request moved all
three), which is the story-13 evidence that vision runs with drafting on.

Smallest fix: add counters/histograms for image work — for example
`resin:vision_work_seconds` (count + sum) and `resin:vision_pixels_total` or
`resin:vision_images_total`, incremented in the runner's `_forward_vision` loop
(`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py`) where each image's
tower pass is obvious.

## Story 12 — Published image examples (draft only, nothing published)

**VERDICT: PASS (as a draft collection)**

Evidence: `examples-draft.md`, `12a.*`, `12b.*`, `12c.*`, `red42.png`,
`blue99.png`, `page.png`.

---

## Summary

| Story | Verdict | Reason |
|---|---|---|
| 03 bad image input | PASS | All 7 cases: HTTP 400 with a specific message; no crash; 1x1 validly answered |
| 04 several images | FAIL | 200 OK, correct token count, but the model sees one image: 2-image reply repeats the last image |
| 05 images stay | PASS | Both follow-up variants answered correctly from the earlier turn's image |
| 06 image tokens in limit | PASS | 261,757 text + ~1012 image tokens → 400 "context length 262769 exceeds 262144" |
| 07 repeat without repeat work | PARTIAL | Second call 2.2× faster, but no metric proves the tower was skipped; prefix cache only hit the text |
| 08 text-only refuses images | NOT RUNNABLE HERE | Only ds41-vision served; code returns 400 "this model serves text only; remove image and video inputs" |
| 09 /v1/models reports vision | PASS | supports_vision=true, input_modalities ["text","image"] |
| 11 image work in metrics | FAIL | No image/vision/media metric exists; speculation counters present and correct |
| 12 published examples | PASS (draft) | 3 images + questions + answers collected; nothing published |

### Smallest fix per FAIL/PARTIAL

- **04**: pass the image's `base` row from `Vision.meta` into the tower's final
  `rg_vit_copy_f32` so image *i* lands at its own aligner rows instead of row 0
  (`deepseek_v41/vision.py:163`, `:234`, `:266`).
- **07**: no product change yet; needs the story-11 counter to prove or disprove
  tower reuse. If the tower does re-run per request, reuse the media embedding by
  content digest at prefill.
- **11**: expose `resin:vision_images_total` and `resin:vision_work_seconds`
  (count/sum) from `_forward_vision` in `deepseek_v41/runner.py`.
