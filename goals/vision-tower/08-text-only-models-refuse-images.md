# Text-only presets refuse images

As an app developer, I want a preset that serves text only to refuse images clearly, so that I get no silent wrong answer.

Requires: #2

## Why this story says preset, not model

No checkpoint that wright supports is natively text-only. Every one declares a vision
tower in `config.json`:

| Checkpoint | Architecture | Vision |
|---|---|---|
| Qwen3.8-27B-FP8 and Qwen3.5 dense 0.8B to 9B | `Qwen3_5ForConditionalGeneration` | `vision_config` |
| Qwen3.8-Flash-Next-FP8 | `Qwen4ExpForConditionalGeneration` | `vision_config` |
| GLM-5.3-Flash | `glm5_next` | `vision_config` |
| DeepSeek-V4.1-Flash | `DeepseekV41ForCausalLM` | `vision_config` |

A criterion written against "a model without vision support" cannot be met by any
supported model. This story therefore measures the behaviour an app developer meets: a
preset with `media=False` refuses media instead of answering it silently.

The refusal has two parts, both before the Engine accepts the request:

- `deploy/models.py` sets `media=False` per preset, and `/v1/models` reports it as
  `supports_vision: false`.
- `TextOnlyRecipe.render` raises
  `ValueError("this model serves text only; remove image and video inputs")`, which the
  HTTP layer returns as 400 `invalid_request_error`.

Test preset: `qwen3_5-0.8b-gaudi2` (Qwen3.5-0.8B-FP8, one card, `media=False`). Weights
on typhon: `/mnt/inference/models/Qwen3.5-0.8B-FP8`, revision
`1423a80c469215a6045bd4cdb9f342fcc293d0ea`. Start it with
`wright -m /mnt/inference/models/Qwen3.5-0.8B-FP8`; detect.py maps hidden size 1024 with
24 layers to this preset, so no `--model` override is needed.

## Acceptance criteria

- [x] Given the text-only preset `qwen3_5-0.8b-gaudi2` at ready, when I POST one base64
      data-URL PNG with a text question, then I get HTTP 400 with type
      `invalid_request_error` and a message that names the reason, and no tokens are
      generated. Measured 2026-11-20 on typhon, one card, port 8085: 400
      `invalid_request_error`, "request admission failed: ValueError: this model serves
      text only; remove image and video inputs", twice in a row, server alive after both
      (`evidence/story08-qwen35-08b/`). The same 400 came from a second `media=False`
      preset, `qwen4_exp-gaudi2`, on 2026-11-20 (`evidence/card-session-1120/story08/`).
- [x] Given the same server, when I POST the same question without the image, then I get
      HTTP 200 and a normal answer, so the refusal is specific to media. Measured
      2026-11-20: 200 `finish_reason` stop, "Paris" before the refusals and "Berlin"
      after them, 24 prompt tokens each.
- [x] Given the same server, when I read `/v1/models`, then the preset reports
      `supports_vision: false` and `input_modalities: ["text"]`. Measured 2026-11-20:
      `supports_vision: false`, `input_modalities: ["text"]`, `output_modalities:
      ["text"]`.

## Result (Qwen3.5-0.8B preset on cards, 2026-11-20): PASS

All three criteria measured on `qwen3_5-0.8b-gaudi2` — one card, ctx 32,768, port 8085,
ready after 22 s, tree 953a08b. Image POST → 400 with the published message; text control
→ 200 stop; `/v1/models` → `supports_vision: false`. Cards back to the 768 MiB baseline,
no server left running. Evidence: `evidence/story08-qwen35-08b/`.

## Result (card session, 2026-11-20): PASS on qwen4_exp-gaudi2

A `media=False` preset booted live on typhon: Qwen3.8-Flash-Next-FP8 (preset
`qwen4_exp-gaudi2`, ctx 2048, port 8085), ready after 13 min 18 s. One image POST
returned 400 with the message above. A text request to the same server served normally.
Evidence: `evidence/card-session-1120/story08/`.

This run proved the preset refusal path, but the model's checkpoint has its own vision
tower, so it did not prove "a model without vision support". That is why the story now
names the preset as the subject.

## Result (validation pass 1, 2026-11-19)

NOT RUNNABLE on the vision server (it serves only ds41-vision). Code path verified:
`TextOnlyRecipe.render` in `deploy/models.py` raises, and the HTTP layer returns 400.
A live check needs a text-only preset on any machine.

## Out of scope

Models without a vision tower (none exist in the registry), presets that serve images,
and the message text of other refusal paths (stories 03 and 06).
