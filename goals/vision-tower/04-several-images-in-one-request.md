# Several images in one request

As an app developer, I want several images in one request to stay distinct, so that I can compare screenshots.

Requires: #2

## Acceptance criteria

- [ ] Given the server serves the pinned DeepSeek model, when I POST one request
      with two different base64 data-URL PNGs and a question that needs both,
      then I get 200 and an answer that describes each image correctly.
- [ ] Given three different images in one request, when I POST it, then the
      answer describes all three, not the last one three times.
- [ ] Given one image in an earlier turn and another in the current turn, when I
      ask about both, then the answer keeps them distinct.
- [x] Given any machine without Gaudi cards, when I run
      `uv run --no-sync python -m pytest -q tests/test_ds41_multimage_vision.py
      tests/test_ds41_draft_binds.py` and `cargo test --locked -p resin-gaudi`,
      then the story 04 guards pass: one launch per image at its own aligner
      region row, the step's media table listing every image whose span reaches
      it, the merge scanning that list, and no several-image refusal in the
      runner's plan check.

Card verification pending: the three live-server criteria above need the cards.
The Rust change means the deploy must run the maturin rebuild first
(`reports/story04-multimage-fix.md`, "Card verification checklist").

## Result (validation pass 1, 2026-11-19)

FAIL on the live server. The request 200s with the right token budget, but the
model sees only the last image: `rg_vit_copy_f32` (vision.py:163) always copies
the aligner output to region row 0, so each image overwrites the previous one,
while `Vision.meta` assigns distinct base rows. Fixed in code
(`reports/story04-multimage-fix.md`); card verification pending.
