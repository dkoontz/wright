# Story 08 live check on a text-only preset (2026-11-20, typhon)

Preset `qwen3_5-0.8b-gaudi2` (Qwen3.5-0.8B-FP8, `media=False`), one card (module 0),
port 8085, ctx 32,768 (the preset's pinned context), alias `qwen35-08b-textonly`.

- Checkpoint: `/mnt/inference/models/Qwen3.5-0.8B-FP8`, `surogate/Qwen3.5-0.8B-FP8` at
  revision `1423a80c469215a6045bd4cdb9f342fcc293d0ea` (1.2 GiB, downloaded this session).
- Server: `/mnt/inference/wright/ds4.1/repo` at 953a08b (production tree, Wright 0.3.0),
  started with `python -m deploy.serving --model qwen3_5-0.8b-gaudi2 --checkpoint
  /mnt/inference/models/Qwen3.5-0.8B-FP8 --gpu 0 --port 8085`. `wright -m <path>` works
  too: detect.py maps (hidden 1024, 24 layers) to this preset.
- Ready after 22 s (kernels 14 s, weights 1 s, recipes 5 s, 86 compiled, 0 from the cache).
  Stop at 18:17:44 UTC; all 8 cards back to the 768 MiB baseline. No server left running.
- Image input: `/tmp/hello42.png` (896x448, sha256
  `0127610a88144fb53938258ac66abcfde635ee28055861d57c2e6f9118ecfd0c`) as a base64 data URL.

## Results

| Check | Result |
|---|---|
| `GET /v1/models` | PASS. `supports_vision: false`, `input_modalities: ["text"]`, `output_modalities: ["text"]` (`models.json`). |
| Image POST (`image.json`) | PASS. HTTP 400, `type: invalid_request_error`, message "request admission failed: ValueError: this model serves text only; remove image and video inputs" (`image.resp`). Same 400 on a second identical POST (`image2.resp`). |
| Text POST, before and after the refusal | PASS. HTTP 200, `finish_reason: stop`, "Paris" (`text.resp`), "Berlin" after the refusals (`text2.resp`). 24 prompt tokens, 2 completion tokens. |
| Server survives the refusals | PASS. pid alive after both image POSTs; the log holds two INFO admission lines and no traceback (`serve.log`). |

Verdict: PASS on all three criteria. The refusal is the same 400 and the same message that
`qwen4_exp-gaudi2` gave on 2026-11-20, so the path is preset-driven, not model-driven.

Note: this checkpoint declares a `vision_config` tower in `config.json`. Wright's
`qwen3_5` runner has no media encoder, so the preset is text-only. That is why story 08
now names a preset, not a model.
