# The pinned DeepSeek vision build

All vision-tower work (goals/vision-tower) runs against one build of
DeepSeek-V4.1-Flash. This page records that build. `scripts/check_vision_pin.py`
checks a checkpoint copy against it, and
`tests/test_deepseek_vision_pin.py` keeps the engine's vision constants equal to
the values here. [Image examples](vision-examples.md) publishes sample images
with the answer each one gets on this build.

## The checkpoint

| Item | Value |
| --- | --- |
| Repository | `deepseek-ai/DeepSeek-V4.1-Flash-1017` |
| Revision | `1bae0e1088993b9b82de08f59de5be5a34e42170` |
| Mount on the serving host | `/models/deepseek-v41-flash-1017` |
| Copy used for checks | `~/inference/models/DeepSeek-V4.1-Flash-1017` on `typhon` (`ssh dkoontz@typhon.lan`) |
| Vision weights | 259 `vision.*` tensors, all in `model-00001-of-00048.safetensors` |
| Image token id | `image_token_id: 129264` (`<｜deepseek_image｜>`) |
| Reference code in the checkpoint | `inference/vision.py`, `inference/image_processor.py` |

Story 02 ports the vision tower from the two reference files. Read them inside
the checkpoint before changing the engine's image geometry.

## The vision geometry

`config.json` keeps these fields under `vision_config`. The engine reads the
first five as the defaults of
`crates/resin-recipe/src/media/deepseek.rs` (`Config::default()`). The rest
describe the tower. The engine has no constants for them yet. Story 02 adds
them.

| Field | Value | Engine source |
| --- | --- | --- |
| `patch_size` | 14 | Rust default |
| `downsample_ratio` | 3 | Rust default |
| `max_image_tokens` | 1024 | Rust default |
| `min_pixels` | 295936 (544 x 544) | Rust default |
| `max_wh_ratio` | null | Rust default (none) |
| `model_type` | `deepseek_v41_vision` | none yet |
| `num_hidden_layers` | 32 | none yet |
| `hidden_size` | 1024 | none yet |
| `num_attention_heads` | 16 | none yet |
| `intermediate_size` | 2816 | none yet |
| `rope_theta` | 10000 | none yet |

The tower runs in BF16. The model has no video path. The image token id default
lives in the engine binding in `crates/resin-py/src/media_payload.rs`.

## Checking a copy

Run the pin check against any copy of the checkpoint:

```bash
uv run scripts/check_vision_pin.py CHECKPOINT_DIR
```

The command confirms the revision, the 259 `vision.*` tensors and their shard,
each geometry value in `config.json` against the engine's own source, the image
token id, and the two reference files. It exits 0 and prints one `ok:` line per
item, or it exits 1 and names every mismatch.

On the checks host, run the script from a Wright checkout, or pass
`--repo-root PATH` to name one. The checkout supplies the engine sources and
the registry pin. Point the command at
`~/inference/models/DeepSeek-V4.1-Flash-1017`.

The pinned values live in one place: `tests/fixtures/deepseek_v41_vision_pin.json`
plus the registry entry `deepseek_v41-gaudi2` in `deploy/models.py`. The script
and the test read them from there. The server still refuses image requests.
Story 02 lifts that.
