# Story validation map: which remaining stories need a wright change

Worker: story-validation-map (task_5cd4e139be4f). Read-only research. No file
changed except this report. No ssh to typhon.lan, no request to port 8083, no
card run. Every claim below is read from source at HEAD `9b3e27c` with a
file:line reference. Two places give a status from a library's source rather
than a run, and each says so.

Legend for the verdicts:

- VERIFY-ONLY — the code already gives the behavior. It needs evidence from a
  live server, not a patch.
- NEEDS-CHANGE — name the file and function, then the check.
- BLOCKED — say on what.

Traffic: "light" means a few requests against the running server. "heavy"
means a throughput test or many image requests. "exclusive server" means the
check needs a restart, a different preset, or different flags.

## The one finding that changes the plan

A plan the runner refuses *after* the Engine accepts the request ends the
inference actor, which ends the server. The chain, all read from source:

1. The runner raises a plain `PyNotImplementedError` / `PyValueError` from
   `forward` — for example `check_plan` in
   `crates/resin-py/src/gaudi_ds41.rs:795-808`.
2. `crates/resin-py/src/lib.rs:1448` routes it through `fail_output`
   (`crates/resin-py/src/lib.rs:1528-1547`). `runner_error_is_post_accept`
   (`crates/resin-py/src/runner.rs:203-211`) returns false, so the error is
   `core::Error::rejected`.
3. A rejected execution makes `EngineCore` put the rows back on the scheduler
   (`crates/resin-core/src/engine.rs:1129-1140`,
   `crates/resin-core/src/scheduler.rs:189-195`) and return `Err`.
4. `engine.step` propagates that `Err` to the actor loop, which ends with
   `?` — `crates/resin-py/src/http.rs:856-870`. The thread prints
   `[resin-http] inference actor failed: ...`
   (`crates/resin-py/src/http.rs:589-592`) and the server returns from
   `run_server`. Every in-flight request dies with it.

Admission-time refusals are different and correct: they become HTTP 400
(`crates/resin-py/src/http_session.rs:1060-1073`,
`crates/resin-http/src/openai.rs:774-790`). So every story below whose check
makes the *runner* refuse a plan needs a test server, not 8083, and story 03
and 04 share that fix.

## Per-story verdicts

| Story | Verdict | Card time |
|---|---|---|
| 03 bad image input errors | VERIFY-ONLY, one gap (no pixel cap) | light, on 8083 |
| 04 several images in one request | NEEDS-CHANGE (3 sites) | exclusive server, then light |
| 05 images stay in the conversation | VERIFY-ONLY | light, on 8083 |
| 06 image tokens in the context limit | VERIFY-ONLY for the counting; the `--ctx-size` check is story 13's | light, on 8083 |
| 07 repeat an image without repeat work | NEEDS-CHANGE (1 site) | light, on 8083 |
| 08 text-only models refuse images | VERIFY-ONLY | light, needs a text-only preset booted |
| 09 /v1/models reports vision | VERIFY-ONLY, already evidenced | light |
| 11 image work in metrics | NEEDS-CHANGE (4 sites) | light, after the change |
| 12 published image examples | VERIFY-ONLY (documentation) | light-to-medium |
| 13 vision with drafting on | NEEDS-CHANGE (fail-fast) + exclusive server for the matrix | 4 boots |

---

## Story 03 — clear errors for bad image input

**VERDICT: VERIFY-ONLY.** Every bad-input path the story names already gives a
400 with a specific message. One gap: no cap on decoded pixels.

Where the behavior lives:

- `Block::from_wire` accepts `image`, `image_url`, and `input_image` and keeps
  the URL string as the source: `crates/resin-py/src/recipe_types.rs:338-368`.
- The HTTP layer adds nothing about images. It validates only messages, `n`,
  and sampling: `crates/resin-http/src/openai.rs:243-266`.
- The image URL is decoded in the render thread. `render` → `NativeRecipe::render`
  → `render_request` → `media_preprocess::sources` → `image_source`
  (`crates/resin-py/src/http_session.rs:844-905`,
  `crates/resin-py/src/recipe.rs:622-631`,
  `crates/resin-py/src/media_preprocess.rs:521-530, 440-444`).
- A `PyValueError` from that path makes the request a client error:
  `crates/resin-py/src/http_session.rs:1060-1073` sends
  `GenerationEvent::Rejected`, and `crates/resin-http/src/openai.rs:786-790`
  turns that into 400 `invalid_request_error`. The message carries the prefix
  `request admission failed: ` (`crates/resin-py/src/http.rs:890-892`).

Exact text the server returns today (each is the quoted string, prefixed by
`request admission failed: `):

| Case | Message | Code |
|---|---|---|
| Remote URL (`"url": "https://…"`), or a data URL with no comma, or a header that is not `data:…;base64` | `image URLs must be base64 data URLs; remote fetching is disabled` | `crates/resin-recipe/src/media/mod.rs:86-99` |
| Bad base64 payload | `image data URL contains invalid base64` | `crates/resin-recipe/src/media/mod.rs:96-98` |
| MIME the decoder list omits (for example `image/svg+xml`) | `unsupported image media type: "image/svg+xml"` | `crates/resin-recipe/src/media/mod.rs:62-74` |
| Bytes that are not that format, or are truncated | `invalid image: <decoder message>` | `crates/resin-recipe/src/media/mod.rs:75-77` |
| Empty byte string | `image bytes must not be empty` | `crates/resin-recipe/src/media/mod.rs:59-61` |
| Video part | `this recipe does not support video input` | `crates/resin-py/src/media_preprocess.rs:216-219` |
| Audio part | `this recipe does not support audio input` | `crates/resin-py/src/media_preprocess.rs:521-530` |
| Image larger than the whole request body cap | HTTP 413, body `Failed to buffer the request body`, no JSON error envelope | `crates/resin-http/src/lib.rs:303`, axum 0.8.9 `src/extract/rejection.rs:133-138` → axum-core 0.5.6 `src/extract/rejection.rs:9-46` (read from the vendored crate source, not measured) |

Gap: an image that decodes but is huge costs memory before any limit. The
DeepSeek geometry caps the *output* grid, not the input
(`crates/resin-recipe/src/media/deepseek.rs:71-113`), and the 32 MiB body cap
allows roughly a 24 MB file, which can decode to gigabytes of `f32` RGB
(`crates/resin-recipe/src/media/mod.rs:75-77`). The story's "oversized"
criterion has no pixel or dimension check behind it. Add one in
`RgbImage::decode` (`crates/resin-recipe/src/media/mod.rs:59-84`) if the
criterion stays as written.

Cheapest live check on `http://127.0.0.1:8083` (light, five POSTs): one remote
URL, one bad base64, one `image/svg+xml` data URL, one PNG truncated to half
its bytes, one >32 MiB body. Read `error.message` from each. Nothing here
reaches the runner, so the actor-abort finding above does not apply.

---

## Story 04 — several images in one request

**VERDICT: NEEDS-CHANGE.** Three sites. Today a two-image request is accepted
and answered from the wrong vectors, with no error.

1. `check_plan` in `crates/resin-py/src/gaudi_ds41.rs:795-808`. It counts
   `plan.media` entries that are `Some` — that is one per *row*, not one per
   image (`crates/resin-py/src/planning.rs:7-12` puts the request's single
   payload in one slot). Two images in one message are two `images` inside one
   `DeepSeekV41Media`, so the `images > 1` guard never fires. The message
   `one image per request; several images come with a later story` is dead
   code for the single-message case.
2. The aligner region is one scratch buffer with no per-image offset.
   `VisionTower.forward` runs the tower per image
   (`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:297-305`), but the
   tower graph writes aligner rows `0 .. nl` every time:
   `align = g.input("vit.align", (LLM, MAXLL), F32)` and the final
   `rg_vit_copy_f32` node (`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py:163`,
   `models/gaudi/resin_models_gaudi/kernels/vit_copy.c:11-24`). The second image
   overwrites the first. `VisionTower.meta` already gives each image its own
   `base` (`vision.py:265-277`), so the fill and the merge expect distinct
   regions that the graph never writes.
3. The merge reads one image per step. The fill writes four words into
   `vit.vmeta` and stops at the first image whose span overlaps the step
   (`crates/resin-gaudi/src/ds41/mod.rs:825-847`); `vit_merge.c:26-40` reads
   that one `(start, H, W, base)`
   (`models/gaudi/resin_models_gaudi/kernels/vit_merge.c:26-40`,
   `models/gaudi/resin_models_gaudi/deepseek_v41/layers.py:259-267`). The table
   region is 8 i32 words (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:224-226`),
   so two images fit — but the fill and the kernel must be taught to read two.

Net effect today: a second image's span keeps the raw marker embedding, which
is exactly the "silent wrong answer" the backlog wants to avoid.

Cheapest check: needs an exclusive server. Do not POST two images to 8083 —
once site 1 is fixed to refuse them, the refusal lands in the runner and ends
the actor (see "The one finding"). On a test server, one POST with two
different images and a question that needs both ("Which file is on the
left?"). Fix the actor-abort path first, so a refusal is a 400 and not a
server death. Traffic: light.

---

## Story 05 — images stay in the conversation

**VERDICT: VERIFY-ONLY.**

- Every message renders its own blocks, so an earlier user turn's image is
  re-expanded into each later prompt:
  `crates/resin-recipe/src/deepseek.rs:452-470` (`Some("image" | "image_url")`
  → `prompt.special(IMAGE)`), and the sources come from all messages in
  `crates/resin-py/src/recipe.rs:486-529`.
- Spans must be ordered, disjoint, and inside the prompt; the payload checks
  that, and that every marker token lies in a span:
  `crates/resin-py/src/media_payload.rs:627-676`,
  `crates/resin-core/src/engine.rs:920-933`.
- A span crossing a prefill-chunk boundary merges column by column from the
  chunk it started in: `crates/resin-gaudi/src/ds41/mod.rs:829-838`,
  `models/gaudi/resin_models_gaudi/kernels/vit_merge.c:13-16, 32`.
- `DeepSeekV41Media.token_spans` returns empty
  (`crates/resin-py/src/media_payload.rs:612-616`), so the planner adds no
  atomic-span constraint for DeepSeek
  (`crates/resin-core/src/engine.rs:920-933`,
  `crates/resin-core/src/planning.rs:104-125`). The negative-start path in the
  kernel is what makes chunk splitting correct.

Cheapest check on 8083 (light, 3 POSTs, one conversation): turn 1 with one
image and a question, turn 2 a follow-up with no image, turn 3 a follow-up
that quotes a detail only the image holds. Greedy sampling makes the answer
checkable. Watch the server log line `admitted as engine request #N … N
prompt tokens, N cached` (`crates/resin-py/src/http_session.rs:1013-1018`) to
confirm turn 2 reuses turn 1's KV.

---

## Story 06 — image tokens count in the context limit

**VERDICT: VERIFY-ONLY for the counting. The `--ctx-size` startup check is a
change, and story 13 owns it.**

Answer to the extra question: yes, image tokens count, and the place is
`crates/resin-core/src/engine.rs:942-953`. The mechanism:

- The image's placeholder tokens are real tokens in `token_ids` before
  submission. `recipe_media::encode` replaces the `<｜deepseek_image｜>`
  special with `vec![image_token_id; count]` and records the span
  (`crates/resin-py/src/media_preprocess.rs:265-288`,
  `crates/resin-py/src/recipe_media.rs:58-113`).
- The Engine's limit test then sees the full length:
  `max_input_tokens = token_ids.len() + max_output_tokens - 1`, and an
  over-long request fails at admission with
  `request context length {N} exceeds Engine context_length {M}`
  (`crates/resin-core/src/engine.rs:942-953`), which is a `PyValueError`
  (`crates/resin-py/src/lib.rs:1193-1199`) and so HTTP 400. The runner's own
  row check, `a row exceeds {N} positions`
  (`crates/resin-py/src/gaudi_ds41.rs:823-833`), only fires on the Engine's
  tail path.

Nothing validates `--ctx-size` at startup. `--context-length` takes
`type=positive_int` and nothing else (`deploy/serving.py:317-321`),
`_validate` never passes the value
(`deploy/serving.py:419-430`), and `validate_gaudi_options` does not receive a
`context_length` parameter (`deploy/models.py:839-893`). The preset value
131,072 (`deploy/models.py:292`) is a default, not a ceiling
(`deploy/serving.py:1166`). `/v1/models` then reports whatever the flag said.
That is the same gap story 13's fourth criterion names.

Cheapest check on 8083 (light, 2 POSTs): (1) one image plus a short question
with `max_tokens` large enough that `prompt + max_tokens - 1 > 131072`, expect
400 with the message above; (2) the same question with no image, and compare
`usage.prompt_tokens` — the difference is the image's token count, which proves
the counting without a huge prompt. Traffic: light.

---

## Story 07 — repeat an image without repeat work

**VERDICT: NEEDS-CHANGE** at one site, to reuse the tower's output by content.

Answer to the extra question: image work is reused on two levels, and not on
the third.

- CPU preparation is reused, keyed by content. `media_preprocess::cache_key`
  hashes the literal data-URL strings with SHA-256 under the domain
  `resin.native-image-preparation.v1`
  (`crates/resin-py/src/media_preprocess.rs:128-157`), and `render_request`
  looks it up before it decodes or resizes
  (`crates/resin-py/src/recipe.rs:536-580`). It is an 8-entry, 128 MiB LRU
  (`crates/resin-py/src/media_preprocess.rs:53-111`), and
  `_media_preparation_cache_info` exposes hits and misses
  (`crates/resin-py/src/recipe.rs:607-614`).
- The prefix KV cache is keyed by a content digest. `Identity::new` hashes the
  pixels and grid (`resin.deepseek.media.v2`,
  `crates/resin-py/src/media_payload.rs:627-676, 80-96`), derives random
  replacement keys for the span positions with SHAKE-256, and
  `DeepSeekV41Media.cache_key` returns that stream
  (`crates/resin-py/src/media_payload.rs:618-622`,
  `crates/resin-py/src/lib.rs:1691-1699`). The Engine uses it instead of raw
  tokens for `restore_prefix` (`crates/resin-core/src/engine.rs:983-996`). A
  different image at the same position therefore cannot fake a cache hit.
- The vision tower is NOT reused, and nothing keys it by content.
  `_forward_vision` calls `self.model.vision.forward(image)` for the first step
  of every plan that carries media (`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:297-308`),
  and `VisionTower._program` caches only the compiled graph per grid shape
  (`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py:224-232`). The align
  region is one scratch buffer (`vision.py:211-221`). A repeat request whose
  image tokens are fully KV-cached still runs the 32-block tower.

Fix: key a small align-row cache by `media.digest()` (already exposed,
`crates/resin-py/src/media_payload.rs:605-607`) in `_forward_vision`
(`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:297-308`), or skip the
tower when the span is fully resident. Story 04's per-image `base` fix
(`vision.py:100, 163`) is the natural place to hold those rows.

Cheapest check on 8083 (light, 4 POSTs): text-only prompt of the same length,
then the image prompt twice, greedy. Compare `usage.prompt_tokens_details.
cached_tokens` (`crates/resin-http/src/openai.rs:801-808`) and time to first
token across the two image calls. A cached KV plus a tower rerun shows up as a
high `cached_tokens` with a first-token time still above the text-only
baseline. Traffic: light.

---

## Story 08 — text-only models refuse images

**VERDICT: VERIFY-ONLY.** Needs a text-only preset running, so plan one boot.

Answer to the extra question — the exact path and text:

- The registry flag: `media: bool` (`deploy/models.py:74-78`), false for every
  Gaudi preset except `deepseek_v41-gaudi2` (`deploy/models.py:296`), which
  story 02 cleared.
- `create_recipe` wraps the recipe in `TextOnlyRecipe` when `media` is false
  (`deploy/models.py:1038-1046`).
- `TextOnlyRecipe.render` raises after rendering:
  `raise ValueError("this model serves text only; remove image and video
  inputs")` (`deploy/models.py:953-959`). A `ValueError` is a client error, so
  the client gets HTTP 400 with the message
  `request admission failed: this model serves text only; remove image and
  video inputs`. It never reaches the runner, so it cannot be a silent wrong
  answer and cannot end the actor.
- A second, deeper guard exists for a runner with `marker <= 0`:
  `this runner has no vision tower; text prompts only`
  (`crates/resin-py/src/gaudi_ds41.rs:795-802`, and the same string in
  `crates/resin-py/src/gaudi_glm.rs:922-926`,
  `crates/resin-py/src/gaudi_qwen.rs:875-879`). With `media=False` the client
  never sees it, because the recipe refuses first. Note this one *is* a runner
  error, so on the actor-abort path it would be fatal. Keep it unreachable.
- A hardware-free guard already exists: `tests/test_deploy_models.py` builds a
  `TextOnlyRecipe` and exercises the refusal.

Cheapest check: boot any text-only preset (for example
`mistral_large4-gaudi2`, `deploy/models.py:300-345`) with one card-free check
first, then POST one image. That needs an exclusive server. If the operator
will not stop 8083, run `uv run python -m pytest tests/test_deploy_models.py`
for the message, and mark the live cell "not run". Traffic when the server is
up: light (one request).

---

## Story 09 — /v1/models reports vision

**VERDICT: VERIFY-ONLY, and already evidenced.**

- `media=True` on the preset: `deploy/models.py:289-296`.
- `model_capabilities` turns it into `input_modalities=("text", "image")`
  (`deploy/models.py:1000-1021`), and `model_metadata` derives
  `supports_vision` from it (`crates/resin-py/src/http.rs:155-176`).
- Evidence on file: `goals/vision-tower/evidence/story02-v6/05-models.json`
  shows `supports_vision: true`, `input_modalities: ["text", "image"]`, and
  `max_context_tokens: 131072`.

Cheapest check on 8083: `curl -s http://127.0.0.1:8083/v1/models`, one GET.
Traffic: light.

---

## Story 11 — image work in the metrics

**VERDICT: NEEDS-CHANGE.** No metric exposes image or vision work today.

Answer to the extra question — I grepped every emit site:

- The runner's metric record is `RunnerMetricsSnapshot`, which holds
  `forward_execution_seconds`, three speculation counters, and one DP-wait
  histogram (`crates/resin-core/src/metrics.rs:11-18`).
- The DeepSeek runner fills only the speculation fields, and passes no
  forward categories
  (`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:281-287`).
- The encoder writes `resin:forward_execution_seconds_total{category=…}`,
  `spec_draft_tokens_total`, `spec_accepted_tokens_total`,
  `spec_verify_rows_total`, and `spec_accept_rate`
  (`crates/resin-http/src/metrics_encoder.rs:387-423`). Categories are
  prefill, target_verify, draft, decode, and idle
  (`resin/backend/metrics.py:5`). None names images.
- The engine counters and histograms are token and time based
  (`docs/metrics.md:104-118, 166-172`).
- The one vision-adjacent step record is the follower's align-upload submit
  under the name `"vision"` (`crates/resin-py/src/gaudi_ds41.rs:1113-1119`),
  which goes to step timings, not to `/metrics`.
- Beware a false positive: `Timings.image_wait`
  (`crates/resin-py/src/gaudi_ds41.rs:481-490, 1651-1663`) is the wait for a
  *table image* host copy (`crates/resin-py/src/gaudi_ds41.rs:51-53`), not
  picture work. `/metrics` never shows it either way.

Sites to change: add a `vision` category or a
`vit_seconds_total` / `vit_images_total` pair to `RunnerMetricsSnapshot`
(`crates/resin-core/src/metrics.rs:11-18`); carry it in `RunnerMetrics::new`
and its getters (`crates/resin-py/src/metrics.rs:120-165`); emit it in
`MetricsEncoder::runner` (`crates/resin-http/src/metrics_encoder.rs:387-423`);
and fill it from the ds41 runner around the tower call
(`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:281-287, 297-308`).
`docs/metrics.md` needs the new row. Per-request attribution would also need
the HTTP usage record to carry it (`crates/resin-py/src/http_session.rs:1013-1018`);
decide whether the story wants a per-request field or a per-rank counter, since
only the second is cheap.

Cheapest check, after the change and on a restarted server (so it needs an
exclusive server for the deploy): `curl -s http://127.0.0.1:8083/metrics`
before and after one image request, then diff. The counter must rise for the
image call and stay flat for a text call. Traffic: light.

---

## Story 12 — published image examples

**VERDICT: VERIFY-ONLY (documentation).** No code change. Nothing in `docs/`
or `README.md` holds image examples today — a grep for image examples in the
docs finds only `docs/deepseek-vision-build.md`, which is a pin record, not
examples.

Work: one new file (for example `docs/deepseek-vision-examples.md`) with the
request, the image, and the answer it gets. Reuse the images and the request
shape from `scripts/check_server.py:393-412` and
`goals/vision-tower/evidence/story02-v6/01-nonstream.raw`.

Cheapest check: needs the live server to capture each answer, and every
example is a real POST. Six to ten image requests is enough. Traffic:
light-to-medium — not a throughput test, but a batch of image calls that
should not run during peak traffic on 8083.

---

## Story 13 — vision with drafting on

Answer to the extra question, split as asked.

Needs a server restart with `--spec-draft-n-max` in {0, 5} — so an exclusive
server — for criteria 1, 2, 3, and 5:

- Criterion 1 (reaches ready at drafts 1..5): two boots, drafts 0 and 5.
- Criterion 2 (image answered with drafting on): rides the drafts-5 boot.
- Criterion 3 (acceptance rate above 1.0 token per draft): one text-only
  qualification run on the drafts-5 boot. `spec_accept_rate`,
  `spec_draft_tokens_total`, and `spec_accepted_tokens_total` already exist
  (`crates/resin-http/src/metrics_encoder.rs:395-423`), so no code change
  blocks it.
- Criterion 5 (the {0,5} × {text, image} boot matrix): four boots, each with a
  ~21 minute weight load. Log run times in `goals/vision-tower/evidence/`.

Needs a wright change, for criterion 4 (fail before the weight upload):

- `validate_gaudi_options` in `deploy/models.py:839-893`: add a
  `context_length` argument and reject a value above `spec.context_length`,
  naming the flag, the preset value, and the given value. Today
  `--context-length` takes `type=positive_int` only
  (`deploy/serving.py:317-321`) and `_validate` never passes the value
  (`deploy/serving.py:419-430`). `reports/failfast-startup-checks.md` section 4
  covers the same gap and its table of what a raised `-c` costs.
- The same call is the place to reject a flag combination no path boots.
- The `unbound vit.vmeta` class is already gone: `_embed_names` gives both the
  target and the draft program the embedding binds
  (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:955-961, 988, 1249`),
  guarded by `tests/test_ds41_draft_binds.py`. A card-free name-set check
  before the upload would still need the table name set, which
  `_Tables.__init__` computes from config alone
  (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:208-293`). That is
  worth adding only if the criterion demands proof, not just a fix.

No preflight can shorten the weight load: `reports/failfast-startup-checks.md`
section 2 says so, and rows 23-32 of its table need a claimed card.

---

## Suggested order for card time

1. Verify-only, light, on the running 8083: 09, 06, 05, 03, 07-measurement.
   These need no restart and no patch.
2. Patches, no cards: 04 (three sites), 11 (four sites), 13's `--ctx-size`
   check, and the actor-abort fix under "The one finding".
3. Exclusive server, one boot: 08 (text-only preset), 11's live diff, 12's
   example captures.
4. Exclusive server, four boots: 13's matrix, 10.
