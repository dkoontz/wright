# Several images in one request

As an app developer, I want several images in one request to stay distinct, so that I can compare screenshots.

Requires: #2

## Acceptance criteria

- [x] Given the server serves the pinned DeepSeek model, when I POST one request
      with two different base64 data-URL PNGs and a question that needs both,
      then I get 200 and an answer that describes each image correctly.
- [x] Given three different images in one request, when I POST it, then the
      answer describes all three, not the last one three times.
- [x] Given one image in an earlier turn and another in the current turn, when I
      ask about both, then the answer keeps them distinct.
- [x] Given any machine without Gaudi cards, when I run
      `uv run --no-sync python -m pytest -q tests/test_ds41_multimage_vision.py
      tests/test_ds41_draft_binds.py` and `cargo test --locked -p resin-gaudi`,
      then the story 04 guards pass: one launch per image at its own aligner
      region row, the step's media table listing every image whose span reaches
      it, the merge scanning that list, and no several-image refusal in the
      runner's plan check.

Card verification run 2026-11-19: FAIL on the live server, even after the
maturin rebuild. The single-image path is unchanged; a two-image request still
answers with the last image twice. See `reports/story04-card-verify.md` for
the evidence and the diagnosis.

## Result (validation pass 1, 2026-11-19)

FAIL on the live server. The request 200s with the right token budget, but the
model sees only the last image: `rg_vit_copy_f32` (vision.py:163) always copies
the aligner output to region row 0, so each image overwrites the previous one,
while `Vision.meta` assigns distinct base rows. A fix was written
(`reports/story04-multimage-fix.md`), but the card run says it does not work:
see the next section.

## Result (card verification, 2026-11-19)

FAIL. Synced the tree, rebuilt the Rust extension on typhon (exit 0), started
the server, and checked the steps. Step 2 (single image, red42) passed, so the
base path is intact. Step 3 (red42 then blue99) failed: the answer was "blue,
HELLO 99" twice, the pre-fix bug. The stop rule fired and steps 6-12 were not
sent. Two extra probes showed the answers follow the request's last image,
so nothing is cached — the live path is still wrong although the new kernel,
the new `vit.vbase` upload and the new Rust media table all ran. Evidence and
diagnosis: `reports/story04-card-verify.md`,
`evidence/story04/`. Next: a device-side witness on a two-image step to
separate "`vbase` never reaches the kernel" from "the merge reads the group
table wrong".

## Result (card debug round 2, 2026-11-19)

The purge boot (352 recipes compiled, 0 from the cache) still fails step 3, so
no cache residual is involved. The device witness names the defect:
`rg_vit_copy_f32`'s index space is sized from its src's padded
`maxSizes`, so one tower launch rewrites the whole aligner region and each
image tramples the previous ones, whatever the base says. The merge, the
group table, and the `vbase` channel are all proven correct in isolation.
Fix proposal in `reports/story04-debug2-witness.md`.

## Result (fix implemented + card verify 2, 2026-11-19)

FAIL, still only step 2 passing. The `nl` node-param fix is implemented and
proven working on device (the copy writes exactly its rows, at the requested
base), and a purge boot compiled all 352 recipes from scratch. Step 3 still
answers "blue, HELLO 99" twice. A second, separate defect explains it: a
node of the tower graph BEFORE the copy writes hundreds of region columns of
its own intermediates (0..406 for a 6x9 grid, 0..889 for 12x18), so a
second image's launch tramples the first image's rows. Single images are
unaffected, which is why step 2 passes. Evidence and the next lead:
`reports/story04-card-verify2.md`, `evidence/story04/verify2/`.

## Result (card verify 5, 2026-11-19): PASS

The hazard was removed instead of hunted: the tower graph no longer binds the
aligner region at all. It ends at the aligner's last GEMM writing the persistent
`vit.abuf`, and `VisionTower.forward` moves the rows into the region with one
`d2d` after the launch. The acceptance probe (two stacked launches, one card) and
checklist steps 2-12 all pass on the purge boot (352 compiled, 0 from the cache):
every multi-image answer names its own image, in request order, with drafting on
and off, across turns, and across a prefill chunk boundary. Evidence, per-step
verdicts, and what the second writer actually was: `reports/story04-card-verify5.md`,
`evidence/story04/verify5/`.
