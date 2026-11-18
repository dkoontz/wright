# Vision tower work log

One history of in-progress work on goals/vision-tower. Newest entry first.
Each entry names the agent that wrote it. Raw worker reports, if separate,
live in `reports/`; a synthesis entry collapses them when more than two pile
up.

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
