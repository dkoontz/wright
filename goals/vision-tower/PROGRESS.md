# Vision tower work log

One history of in-progress work on goals/vision-tower. Newest entry first.
Each entry names the agent that wrote it. Raw worker reports, if separate,
live in `reports/`; a synthesis entry collapses them when more than two pile
up.

---

## 2026-02-11 — Story #2 attempt 2: vision tower numerics CORRECT at 4x4 (worker 2)

Full handoff: `reports/story02-attempt2.md`. Headline: the 32-block aligner
output matches the numpy reference at 1.2e-3 (bf16 noise) at a 4x4 grid;
the two real bugs were `vit_rope3` (tensor-select + 128-lane store) and the
missing sdpa pad mask (new `vit_smask*` kernels). OPEN: any grid other than
4x4 now fails `synGraphCompile` (status 26) — bisect next. No servers were
started; the typhon box is idle. Tree left dirty per directive.

---

## 2026-02-11 — Story #2 attempt 2: numerics correct at 4x4; compile blocker (coordinator)

Worker 2 (dispatch ctx_ed36a8c4edd9) ran from WIP `772766a`, retired by
pre-emptive freeze before compaction (the new rule: retire workers BEFORE
auto-compaction; a compacted worker degrades and never reports). Its report:
`reports/story02-attempt2.md`.

- Vision tower numerically correct at a 4x4 grid: 32-block aligner err
  1.2e-3 vs numpy (bf16 noise), no NaN. Attempt 1's
  0.78/1.29/3.7e-7 contradiction was three probe bugs, not device bugs.
- Real fixes: `vit_rope3` rewritten (tensor-select-by-param was invalid;
  128-lane stores into a 64-wide dim silently clamped); sdpa pad-mask
  kernels `vit_smask`/`vit_smask64` added (unmasked padding was the whole
  block>=1 error and the NaN).
- NEW BLOCKER: any grid other than 4x4 fails `synGraphCompile status=26`
  with a fresh cache. Suspects: vit_smask geometry vs 128-lane stores, the
  rope3/vqkv geometry, vit_unfold at nl > 4. Bisect lead in the report.
- Leftovers: debug kernels vit_dump3/4/b to delete before commit; one stray
  bash PID 3739752 on typhon from attempt 1 to kill.
- No servers run; cards idle; no acceptance evidence captured yet.

Worker 3 starts from this commit. Reports so far (PROGRESS + attempt1 +
attempt2) exceed two, so a synthesis worker merges them into this file.

---

## 2026-02-11 — Story #2 attempt 1 ends; worker replaced (coordinator)

### Story #1 — DONE, committed `ba51e63`

- `scripts/check_vision_pin.py`, `tests/test_deepseek_vision_pin.py` +
  fixture, `docs/deepseek-vision-build.md`. Verified on typhon: 17 `ok:`
  lines exit 0 on the checkpoint copy; three doctored copies each failed with
  a named mismatch. Acceptance boxes checked in the story file.

### Story #2 — IN PROGRESS, uncommitted work in the tree (WIP commit follows)

Worker 1 (pi, flourite/qwen3.8-flash-next, dispatch ctx_db8cb6b0a305) ran
~3.5h. It became unstable from repeated context auto-compaction (turns cut
mid-tool-call) and was fenced. Its own handoff report is
`reports/story02-attempt1.md` — the authoritative account of state, verified
numerics, typhon layout, exact repro commands, and rules learned. Read it
before touching story 02 code.

What the coordinator observed from the worker's terminal and the tree:

- Code written (see WIP commit):
  - 9 new TPC kernels: `models/gaudi/resin_models_gaudi/kernels/vit_*.c`
    (unfold, rope3, gelu, swiglu32, norm, zero, merge) and `moe_route_vl.c`.
  - New `models/gaudi/resin_models_gaudi/deepseek_v41/vision.py` (weights,
    tables, Synapse graph, program, preforward).
  - Edits: ds41 `layers.py`, `model.py`, `native.py`, `runner.py`,
    `weights.py`; `glue.cpp` (geometry entries for the vit kernels);
    Rust `resin-gaudi/src/ds41/mod.rs`, `resin-py/src/gaudi*.rs`;
    `resin/models/deepseek_v41/config.py`; `deploy/models.py` (media flag);
    CHANGELOG.md.
- Design decisions taken (from the worker's working notes):
  - Vision graph runs per image before language prefill; align-region
    rebinding per image handles multi-image later (story 4 path noted, not
    built).
  - `vmeta` table (8 i32) per row carries (start_pos, h, w, align base) to
    the merge kernel; span kept intact across prefill chunks by design.
  - New kernels needed explicit geometry entries in `glue.cpp`;
    `moe_route_vl` inherits the `moe_route` prefix entry.
- Open problem at cutoff: numeric error in the vision graph output on
  typhon; see "Where the bug stands" below and the tables in the report.
- Typhon: test scripts at `~/vit_smoke.py`, `~/vit_bisect.py`; logs in
  `/tmp/vit_*.log`; build lives in `~/inference/wright-vision/ds4.1/repo`.
  No full server bring-up was reached; no acceptance evidence captured yet.

### Where the bug stands (from worker 1's report, condensed)

- The device vision chain is proven correct at 4x4 by identity probes
  (`~/probe13.py`, err 3.7e-7). The same graph fed weights from
  `prepare_vision` gives 1.29, and the tower path gives 0.78 — three
  deterministic results for identical device work.
- Prime suspect: `prepare_vision`/`bf16_to_f32` emitting non-C-contiguous
  (F-order) arrays that `h2d` uploads byte-wrong despite elementwise-equal
  comparisons. Next move: d2h + byte-hash each bound region, first mismatch
  names the bug.
- blocks-1 error is small and finite; blocks-2 NaN likely follows from
  blocks-1.

### Next steps (for worker 2)

Follow "Recommended next steps" in `reports/story02-attempt1.md` (numbered
there, 1-5). In short: fix the upload-byte contradiction, re-run the bisect
table, verify the LM merge side, then server bring-up and the four evidence
items (single-image POST, SSE, `check_server.py --image`, Gaudi test).

### Reporting discipline for every worker (new rule)

Context auto-compaction destabilized worker 1 at ~3.5h / 100M tokens.
Every worker keeps a live handoff file (`reports/story02-attempt<N>.md`),
written early and updated whenever it learns something a successor must
know. Never let the context fill without a current report. When the report
is current, report `worker_done`; the coordinator queues the next worker.
When reports exceed two, the coordinator queues a synthesis worker to
merge them into this file.

### Standing facts for all workers

- Build on typhon with `scripts/build_gaudi.sh --dev` (commit d434144).
- Pinned build facts: `docs/deepseek-vision-build.md`.
- Story #1 is done; do not redo it. `/v1/models` vision reporting (story
  09) rides on the `deploy/models.py` media flag flip.
