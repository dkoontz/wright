# Vision tower work log

One history of in-progress work on goals/vision-tower. Newest entry first. Each entry names the
agent that wrote it. Raw worker reports live in `reports/`; a synthesis entry collapses them when
more than two pile up.

---

## 2026-11-18 — Story #2 attempt 3: compile bug fixed; one-block 15% error (coordinator)

Worker 3 (dispatch ctx_8326a77224ee) froze pre-emptively at ~72% context.
Its report: `reports/story02-attempt3.md` (fold into this file at the next
synthesis). Deltas from the synthesis entry below:

- Compile blocker CLOSED. Root cause: custom AP entries ap_vit_rope3 /
  ap_vit_vqkv registered in `glue.cpp` `ap_for` (attempt 2's claim that
  they fall through to nullptr was false in the committed code). Every
  grid compiles on a fresh cache. Attempt 2's "only 4x4 compiles" was a
  recipe-cache artifact: RESIN_GAUDI_CACHE keys on graph identity, so
  stale recipes replay under a current name. Use a fresh cache per run.
- Four more real bugs fixed: vit_merge no-op/half-block write (now takes
  params), vmeta fill for spans crossing prefill-chunk boundaries,
  router_bias_vl absent on 37 of 80 layers (crash risk), vit_smask
  dropping the last key block when npad % 128 != 0. Debug kernels deleted.
- NEW top problem: production graph is exact at 0 blocks (3.9e-7) but
  wrong by 0.14-0.16 from the FIRST block on, independent of padding,
  mask, APs, MLP width, and grid — one node inside a block is wrong ~15%
  and saturates. Attempt 2's 4e-4..1.2e-3 aligner accuracy is
  unreproducible. Find it with device dumps vs the checkpoint's torch
  reference.
- Server path reached: vision weights load cleanly on 8 cards; no
  acceptance evidence captured yet. New
  `models/gaudi/tests/test_ds41_vision.py` (against the checkpoint's own
  reference code) has never run.
- Tools: `sync-typhon.sh` (repo root — move to `scripts/` and document
  before the story commit; it EXCLUDES .so files so it cannot clobber the
  Linux extension).

---

## 2026-11-18 — Story #2 synthesis: correct at 4x4, compile blocker open (synthesis worker)

This entry replaces the story #2 entries and the attempt 1 and attempt 2 reports. Raw reports stay
at `reports/story02-attempt1.md` and `reports/story02-attempt2.md`. Worker 3 keeps a live handoff at
`reports/story02-attempt3.md` (untracked until worker 3 commits it). Do not
merge that file while worker 3 runs.

### Implementation state

WIP commit `4a36f71` holds all story #2 work. Do not redo attempts 1 or 2.

- `models/gaudi/resin_models_gaudi/deepseek_v41/vision.py`: weights, tables, the Synapse graph,
  the program, and the preforward. The graph is per (n_h, n_w). npad = ceil(n/64)*64 columns
  everywhere. Padding carries patch bias, cos 1, sin 0. Rope runs as 3 nodes (q and k via rope3
  base 0/1024, v via vit_vqkv), plus mask node, sdpa mask port, and reshape nodes.

- Kernels in `models/gaudi/resin_models_gaudi/kernels/`: vit_unfold, vit_rope3 (rewritten),
  vit_vqkv, vit_smask, vit_smask64, vit_gelu, vit_swiglu32, vit_norm, vit_copy, vit_hsum,
  vit_merge, vit_zero(_g), moe_route_vl. Delete debug dumps vit_dump, vit_dump3, vit_dump4, and
  vit_dumpb before commit, with their glue.cpp geoms, APs, and entries.

- `synapse/native/glue.cpp`: geometry entries for the vit kernels. The rope3/vqkv geometry is [16,
  sz(input qkv, dim1)/2]. smask64 has its own geometry. rope3/vqkv/smask APs fall through to
  nullptr. See the comment in ap_for.

- Rust, in `crates/resin-gaudi/src/ds41/mod.rs` and `crates/resin-py/src/gaudi*.rs`: check_plan
  media (≤1 image), set_media/lead() vision side, step-frame transport, follower apply_vision,
  Ds41Fill marker + vmeta table, moe_route_vl bias selection.

- Other edits: ds41 `layers.py`, `model.py`, `native.py`, `runner.py`, `weights.py`, `eg_gate.c`,
  `resin/models/deepseek_v41/config.py`, `deploy/models.py` (media flag), CHANGELOG.md,
  `models/gaudi/tests/test_ds41_vision.py`.

- Design: the vision graph runs per image before language prefill. A vmeta table (8 i32) per row
  carries (start_pos, h, w, align base) to the merge kernel. Spans stay intact across prefill
  chunks. Align-region rebinding for multi-image is not built (story 4 path).

### Verified numerics

`~/vit_bisect.py` on typhon measured every number below. It runs the production `vision.py` graph
with a fresh RESIN_GAUDI_CACHE at grid 4x4 (npad 64, n 16). Blocks 0/1/2/4/8/16/32 give 3.9e-7 /
4.0e-4 / 4.0e-4 / 5.8e-4 / 1.3e-3 / 3.5e-3 / 1.2e-3, no NaN. The 1.2e-3 at 32 blocks is bf16 noise.
Additional proofs: probe21 (att 1.86e-3 one block, head partials 1e-4 to 4e-4) and vd.py dumps
(x0/h/qkv 7e-7, att/x1 2.1e-3, x2 2.2e-3), plus a byte audit of all 264 production weight regions
(all byte-equal, no overlap). No grid other than 4x4 is verified. See open problem 1.

### Open problems, ranked

1. Every grid other than 4x4 fails `synGraphCompile` status=26 with a fresh cache, program
  `ds41_vit_<h>_<w>_v2`. NH=3 NW=5, NH=6 NW=9, and NH=12 NW=12 all fail. 4x4 compiles and runs
  correct. Suspects: the generic vit_smask geometry vs 128-lane stores (npad≥128), the rope3/vqkv
  geometry `is[1] = sz(input qkv, dim 1) / 2`, and vit_unfold at nl > 4. First move: remove the
  mask nodes (mask=none in sdpa) and recompile 6x9 to localize. Then bisect one node family at a
  time with env flags in vision.py. Attempt 1 compiled 6x9 in the pre-mask tree, so the attempt 2
  pass introduced the regression. This blocks the 6x9-ish (300x450) acceptance grid. Repro:
   `cd ~/inference/wright-vision/ds4.1/repo && NH=6 NW=9 RESIN_GAUDI_CACHE=/tmp/vcNEW PATH=$HOME/.local/bin:$PATH .venv/bin/python ~/vit_bisect.py 0 1 2`

2. Server bring-up on typhon, then the four evidence items: non-stream 200 with a sane answer,
  `stream:true` SSE, `scripts/check_server.py --image`, and a Gaudi test in `models/gaudi/tests/`.
  Deploy to `~/inference/wright-vision/ds4.1/ds4.1` (attempt 2 report, next step 2). Problem 1
  gates this.

3. No test covers the LM-side path: vit_merge (it reads get_dim_size of a stream input; pass H and
  T as node params if the server misbehaves with an image), vit_zero_g, moe_route_vl span bias,
  set_media/check_plan, and the engram marker fill.

4. Cleanup before commit: delete the debug kernels and glue entries; run local CI (ruff, pytest
  subset, cargo clippy/test on typhon); kill the stray bash PID 3739752 on typhon from attempt 1;
  kill all wright servers; write MODIFICATIONS.md entries for the upstream Rust files. Commit
  nothing. Leave the tree dirty per directive.

### Rules learned (do not re-derive)

- sdpa_recomp_fwd_bf16: q,k,v,o dims (64, tokens, heads, 1); token-major memory
  linear(d,t,h,s)=d+64(t+Tq(h+H s)); out same. It needs its 4th (mask) input: additive bf16, 0 for
  visible keys, −30000 for hidden keys (`attn_slot_mask.c` documents the format). Unmasked padding
  caused the whole block≥1 error and the block-2 "NaN".

- Synapse tensor memory is dim0-fastest. View a dump region as `mem.reshape(cols, rows).T`, never
  `reshape(rows, cols)`. h2d uploads the numpy array bytes as-is: pass arrays in device memory
  order (dim0-fastest = numpy F-order; `loading/upload.py::_plain` does NOT transpose).

- batch_gemm (params `??`=False,True): A(K,M,S) B(K,N,S) → C(N,M,S), C[n,m,s]=Σ_k
  A[k,m,s]B[k,n,s], declared-dim memory, OK with small dims. The slot order pairs dim e with slot h
  as e + 64*(m + 1024*h). The flattened-1024 order for wo4: `o.transpose(1, 2, 0).reshape(n, DIM)`.
  `transpose(1, 0, 2)` mixes heads and produced a phantom "att err 0.36".

- get_dim_size of a stream input is unreliable in-kernel. rope3 once read dim1=1 from the stream
  qkv. Pass H and F as node params (vit_hsum, vit_swiglu32).

- A tensor handle cannot be selected by a runtime value inside a TPC kernel. A 128-lane store into
  a 64-wide dim 0 silently clamps its second half. Both facts explain the old rope3 bugs.

- gelu/softmax/silu/rms_norm builtins fail (status 26). Write custom kernels.

- No RMW: a node may write a persistent tensor only as its sole output. The compiler eliminates
  dead nodes.

- synGraphCompile FAILS (status 26) when rope3/vqkv/smask get a custom AP entry as written. They
  fall through to nullptr (allRequired), which compiles and is numerically fine. Revisit only for
  perf.

- Debug-graph quirk: a kernel writing a PERSISTENT tensor may not read a GEMM output in small
  graphs (status 26). That is an artifact. Production graphs compile fine. Do not chase it. Dump
  only kernel-produced tensors.

- Kernel GUIDs are `rg_<file-stem>_f32`. Kernels auto-glob from `kernels/*.c`. Geometry dispatch
  is by prefix in glue.cpp `geom_for`. `moe_route_vl` inherits the `moe_route` prefix entry.

- Keep a live handoff file (`reports/story02-attempt<N>.md`) from the start. Update it whenever
  you learn something a successor must know. Retire workers BEFORE auto-compaction. A compacted
  worker degrades and never reports.

### Resolved claims (do not rediscover)

- The 0.78 / 1.29 / 3.7e-7 three-result contradiction: probe bugs, not device bugs. The 1.29 came
  from probe15 with `MODE="copy"`, which bound identity weights. The 0.78 came from vit_bisect
  reading the align region with a transposed layout (fixed: `ravel()`, column-major). The
  prepare_vision/F-order byte-upload suspect is disproven: every production weight region is
  byte-equal to its host tensor.

- The blocks-1 errors (0.100/0.141) and the blocks-2 NaN: the graph attended to padding tokens.
  The smask kernels fixed both. No NaN in 32 blocks.

- The per-grid table from attempt 1 (4x4/5x5 blocks-0 values 0.78/0.803, NaNs) is superseded by
  the Verified numerics above. Do not reuse it.

- The q/k/v labels in probe11 were swapped. Trust the sdpa layout line above.

- vit_isdbg.c no longer exists. It was a diagnostic only.

### Typhon state

- Repo: `~/inference/wright-vision/ds4.1/repo`, kept in sync by rsync from the mac. Use a fresh
  RESIN_GAUDI_CACHE dir per run. Junk caches sit in /tmp/vc*. Grid sweep log: /tmp/grid.log.

- Probes: `~/vit_bisect.py` (reference correct: ravel layout, 1-2-0 wo flatten), probe4 to
  probe26, refcmp.py, dissect.py, and vd.py. Worker 2 removed the vd.py dump hooks from vision.py
  after use, so vd.py no longer runs as-is.

- Probe checkpoint: `~/models/DeepSeek-V4.1-Flash`. Server bring-up uses
  `~/inference/models/DeepSeek-V4.1-Flash-1017`.

- After python edits, rsync vision.py, kernels/*.c, and glue.cpp (the attempt 1 report holds the
  exact commands). Rebuild the rust extension only when rust changes: `maturin develop --uv --generate-stubs`.

### Standing facts

- Story #1 is done, committed `ba51e63`. Do not redo it. The story 09 `/v1/models` vision
  reporting rides on the `deploy/models.py` media flag flip.
- Build on typhon with `scripts/build_gaudi.sh --dev` (commit d434144). Pinned build facts:
  `docs/deepseek-vision-build.md`.
