# Pin the DeepSeek vision setup

As a server operator, I want the DeepSeek vision setup pinned, so that all
stories share one build.

## Acceptance criteria

- [x] Given the checkpoint copy on the checks host, when I run one pin-check
      command pointed at its directory, then it exits 0 and prints each thing
      it confirmed: revision, the 259 `vision.*` tensors and the shard they
      live in, and every vision geometry value in `config.json` equal to the
      value the engine uses.
- [x] Given that copy has drifted (wrong revision, a missing vision tensor, or
      a changed geometry value), when I run the same command, then it fails
      with a message naming the mismatch.
- [x] Given a fresh checkout and no Gaudi cards, when I run the hardware-free
      test suite, then a test comparing the engine's vision geometry constants
      against the pinned values from this checkpoint passes, and a changed
      constant makes it fail.

## Plan

- Add the pin-check script to `scripts/` with the other checkpoint tools; it
  takes any checkpoint directory and reports revision, the 259 `vision.*`
  tensors and their shard, and each `config.json` vision value against the
  engine's own geometry source (asked up, not restated).
- One hardware-free test: pin the checkpoint's vision values into a fixture,
  assert the engine constants still equal them.
- Record the build in a doc: revision hash, mount path, shard holding the
  vision weights, image token id, and the two reference files inside the
  checkpoint that later stories port from.
- No runner changes: the server still refuses image requests until story 02.

## Out of scope

- Loading or running the vision tower (story 02).
- Flipping the registry's `media` flag or `/v1/models` output (story 09).
- Byte hashes of all 48 weight shards; the revision pin already covers them.
- Any check that needs Gaudi cards.

## Notes from refinement

Verified against the checks copy on `typhon` (`~/inference/models/
DeepSeek-V4.1-Flash-1017`):

- `config.json` holds the vision fields under `vision_config`
  (`model_type: deepseek_v41_vision`, 32 layers, hidden 1024, 16 heads,
  intermediate 2816, patch 14, `rope_theta` 10000, downsample 3,
  `max_image_tokens` 1024, `min_pixels` 295936). `image_token_id: 129264` is
  at the top level.
- The safetensors index lists exactly 259 `vision.*` tensors, all in
  `model-00001-of-00048.safetensors`.
- The Rust geometry constants in `crates/resin-recipe/src/media/deepseek.rs`
  already match these values.
- Reference code inside the checkpoint: `inference/vision.py`,
  `inference/image_processor.py`.
