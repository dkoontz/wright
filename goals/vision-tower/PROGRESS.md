# Vision tower work log

In-progress work on goals/vision-tower, newest first, each entry naming its author. Raw
reports live in `reports/`; a synthesis entry collapses them when more than two pile up.

## 2026-11-18 — Story #2 attempt 4: tower numerics GOOD; evidence pending (coordinator)

Worker 4 (dispatch ctx_700d55e35f1b) froze at ~73% context. Its report:
`reports/story02-attempt4.md` (fold into the synthesis below at the next
pass). Deltas from the synthesis entry below:

- The one-block ~15% error is FOUND AND FIXED. Root cause: rank-2 TPC
  index spaces on rg_vit_rope3/rg_vit_vqkv. Synapse splits the flattened
  space across ~74 members; a member chunk ending on a column edge
  decodes end[0] <= off[0] and its rectangular loop skips it, losing
  head slots 1..5 at every npad. Fix: rank-1 flat index space (kernel
  decodes h,t from u) in vit_rope3.c, vit_vqkv.c, vit_hsum.c with glue
  geometries and vision.py params. RULE: prefer rank-1 kernel geometries
  (or rank-2 whose chunk overcovers the column); check with coverage
  probing (`~/cover_probe.py` on typhon).
- Verified on typhon (fresh caches): node-level all bf16 noise at 8x8;
  vit_bisect 8x8 6.1e-7..2.3e-3 through 32 blocks, no NaN; 6x9 4.5e-3 at
  32 blocks; coverage FULL at npad 64..256. The tower is correct.
- Left undone: the Gaudi test fails on two TEST-ONLY bugs (Device.destroy
  missing; _Args needs dim=5120); none of the four server evidence items
  captured; MODIFICATIONS.md/CHANGELOG and the local CI subset pending.
- Typhon has no running processes; cards idle (768 MiB baseline). One
  debug kernel (vit_dumpb.c) plus glue edits exist ONLY in typhon's
  deploy repo; delete at cleanup. Check stray python pid 3931471
  ownership.

Worker 5 starts from this commit. Its job: Gaudi test fixes, server
bring-up, four evidence items, cleanup, MODIFICATIONS.md.

## 2026-11-18 — Story #2 synthesis: compile fixed, one-block 15% error open (synthesis worker)

This entry folds attempts 1 to 3 (raw reports: `reports/story02-attempt{1,2,3}.md`; do not
redo them). Worker 3 froze at ~72% context (coordinator's call). All story #2 work is the
uncommitted tree atop WIP commit `4a36f71` (glue.cpp, vision.py, weights.py, vit_merge.c,
ds41/mod.rs, the gaudi test, deleted vit_dump3/4/b.c, untracked sync-typhon.sh + report).

### Implementation state

- `models/gaudi/resin_models_gaudi/deepseek_v41/vision.py`: weights, tables, the Synapse graph
  (one program per (n_h, n_w), compiled on first use), the preforward. npad = ceil(n/64)*64
  columns everywhere, now including the MLP region `u` (at `n` columns the w2 GEMM and
  `rg_add_rms_f32` read past tensor ends; synapse does not check bounds). Padding carries
  patch bias, cos 1, sin 0. Rope runs as 3 nodes (q and k via rope3 base 0/1024, v via
  vit_vqkv), plus mask node, sdpa mask port, reshape nodes. The tower runs on every rank (the
  replicated embedding graph needs all 5120 aligner rows): `_load` uploads the 259
  `vision.*`/`aligner.*` tensors under `vit.` (~1.4 GiB bf16, 2.8 GiB f32 per card), and
  `runner._forward_vision` forwards per image. `native.build_executor`'s follower path
  (`vision=` + `VisionSide`) exists but does not run.
- Kernels in `models/gaudi/resin_models_gaudi/kernels/`: vit_unfold, vit_rope3, vit_vqkv,
  vit_smask, vit_smask64, vit_gelu, vit_swiglu32, vit_norm, vit_copy, vit_hsum, vit_merge
  (rewritten: reads vmeta (start, H, W, base), maps IMAGE_START/IMAGE/IMAGE_NEW_LINE/IMAGE_END
  as `image_processor.py:132` does, two 64-lane stores per member), vit_zero(_g), moe_route_vl.
  Deleted debug dumps vit_dump3/4/b with their glue.cpp geoms, APs, entries; vit_dump.c stays.
- `synapse/native/glue.cpp`: geometry entries for the vit kernels. The rope3/vqkv geometry is
  [16, sz(input qkv, dim1)/2]. smask64 has its own geometry. `geom_vit_smask` now rounds the
  key-block count up (at `npad/128` it dropped the last key block when npad % 128 != 0). The
  `ap_for` entries for ap_vit_rope3/ap_vit_vqkv are removed (the compile fix), and the
  functions stay `[[maybe_unused]]` with a comment why.
- Rust, in `crates/resin-gaudi/src/ds41/mod.rs` and `crates/resin-py/src/gaudi*.rs`: check_plan
  media (≤1 image), set_media/lead() vision side, step-frame transport, follower
  apply_vision, Ds41Fill marker + vmeta table, moe_route_vl bias selection. The vmeta fill
  now picks the first image whose span overlaps the step (`start < pos0+real && start+span >
  pos0`), so a span crossing a prefill-chunk boundary still merges, and it zeroes vmeta[4..8].
- Other edits: ds41 `layers.py` (the merge node needs no params, vit.align/vit.delims bind by
  name, vit_zero_g zeroes image columns), `model.py`, `native.py`, `runner.py`, `weights.py`
  (router_bias_vl falls back to router_bias), `eg_gate.c`,
  `resin/models/deepseek_v41/config.py`, `deploy/models.py` (media flag, flipped in 772766a),
  CHANGELOG.md, `models/gaudi/tests/test_ds41_vision.py` (rewritten; test 1 binds a pinned
  320x224 PNG through the checkpoint's own `image_processor.load_image` plus torch ViT/Aligner
  in bf16 against the device aligner rows, bound 0.02 (bf16 noise ~0.004); test 2 (greedy)
  waits behind `WRIGHT_VISION_E2E`; never run on typhon).
- Design: the vision graph runs per image before language prefill. A vmeta table (8 i32) per
  row carries (start_pos, h, w, align base) to the merge kernel. Spans stay intact across
  prefill chunks. Align-region rebinding for multi-image is not built (story 4 path).
- `sync-typhon.sh` (repo root, untracked) rsyncs to the typhon deploy repo and excludes `.git
  .venv target *.so`. Keep the `*.so` exclusion: the mac `_resin.abi3.so` would clobber the
  Linux one and break the venv until maturin rebuilds. Move it to `scripts/` (cleanup 4).

### Verified numerics

`~/vit_bisect.py` on typhon, production graph, fresh RESIN_GAUDI_CACHE:

| run | blocks 0 | blocks 1 | blocks 32 |
|---|---|---|---|
| 4x4, MLP region npad (current tree) | 3.9e-7 | 0.147 | 0.160 |
| 4x4, MLP region n (as in 4a36f71) | — | 0.151 | 0.140 |
| 4x4, old AP entries restored | — | 0.152 | 0.132 |
| 8x8 (n = npad = 64: no padding, mask irrelevant) | — | 0.138 | 0.266 |

Blocks 0 (patch GEMM + 3x3 unfold + aligner) is exact. The error appears at block 1, saturates
(~0.15, no growth), and is independent of padding, the mask, the APs, the MLP width, and the
grid. Attempt 2's 4e-4..1.2e-3 table is unreproducible (stale recipes, see Rules learned). The
attempt-2 byte audit stands: all 264 production weight regions are byte-equal to their host
tensors. After the AP fix every grid compiles (vit_cv: 2x3/3x5/4x4/6x9/8x8/12x12/16x16 at 1
block, fresh cache each; production: 4x4 and 8x8 at 1 and 32 blocks). Only 4x4 and 8x8 have
numerics.

### Open problems, ranked

1. One-block ~15% error. One node inside each transformer block is wrong ~15% and saturates.
  Candidates: norm1, wqkv gemm, vit_rope3, vit_vqkv, sdpa_recomp_fwd_bf16, wo4 batch_gemm,
  vit_hsum, add_rms, norm2, w1, vit_swiglu32, w2. Suspects: the wo4 batch_gemm slot order, or
  `apply_rotary`'s half layout (vision.py builds `cos_sin` as `[c32,c32]/[-s32,s32]`; the
  reference `get_vision_cos_sin` uses rope_dim = head_dim/2 = 32). Next: a scratch vision.py
  with dump hooks on att, x1, mlp, u, mlp_out (attempt 2's `~/vd.py` pattern), one block,
  dumped with `rg_vit_dump_f32`, read as `mem.reshape(cols, rows).T` (dim0-fastest), compared
  with the checkpoint's torch `inference/vision.py` in bf16 (needs no wo4/rope layout
  re-derivation, and the gaudi test uses it). Repro:
   `cd ~/inference/wright-vision/ds4.1/repo && NH=4 NW=4 RESIN_GAUDI_CACHE=/tmp/vNEW PATH=$HOME/.local/bin:$PATH .venv/bin/python ~/vit_bisect.py 0 1 32`
2. Server evidence, gated on 1 for correctness (a 15% aligner error may still answer, so the
  curl is a useful second opinion now). `~/inference/wright-vision/ds4.1/serve.sh` starts 8
  cards (~10 min, port 8093, private `cache/`). The four items: a non-stream 200 with a sane
  answer (data-URL PNG "red square, HELLO 42", temperature 0), the same with `"stream": true`
  SSE, `scripts/check_server.py URL --image`, and a passing gaudi test:
  `DEEPSEEK_V4_CKPT=~/inference/models/DeepSeek-V4.1-Flash-1017 RESIN_GAUDI_CACHE=/tmp/v3t \
   .venv/bin/python -m pytest models/gaudi/tests/test_ds41_vision.py -x -q -s` (one card, ~2
  min plus the 32-block compile). It must fail at ~0.14 until 1 lands (that failure is evidence).
3. No test covers the LM-side path: vit_merge (vmeta read, delims mapping), vit_zero_g,
  moe_route_vl span bias, set_media/check_plan, the engram marker fill.
4. Cleanup before commit: move `sync-typhon.sh` to `scripts/` and document it; write
  MODIFICATIONS.md entries for the upstream files (`crates/resin-gaudi/src/ds41/mod.rs`,
  `crates/resin-py/src/gaudi*.rs`, `deploy/models.py`, CHANGELOG.md); run local CI (ruff,
  pytest subset, cargo clippy/test on typhon); verify `/v1/models` reports vision (story 09,
  rides the media flag); kill all wright servers. Commit nothing, per the dirty-tree directive.

### Rules learned (do not re-derive)

- RESIN_GAUDI_CACHE gotcha: `RecipeCache.compile` keys the recipe file on
  `{graph.name}-{identity[:32]}.recipe`, so a reused cache dir replays a recipe built by an
  EARLIER graph under the current name. Use a fresh cache dir per run (the deploy's `cache/`
  is per-graph-identity), and never reuse `/tmp/vc*`. To check whether a graph ever compiled,
  compare `graph.identity()[:32]` (`~/ident.py`) with `<cache>/recipes-*/<name>-<hash>.recipe`.
- A custom AP entry for rope3/vqkv in glue.cpp `ap_for` fails `synGraphCompile` (status=26) in
  any graph with those nodes, at any size. Keep them out of `ap_for`: the nullptr fall-through
  (allRequired) compiles and is numerically fine. Revisit only for perf.
- router_bias_vl exists on 43 of 80 checkpoint layers (Optional per layer,
  `inference/model.py:809,821`); an unconditional read fails the load at layer 0 (weights.py
  falls back to router_bias).
- `half` is a reserved word in the TPC C dialect. Use `part`.
- sdpa_recomp_fwd_bf16: q,k,v,o dims (64, tokens, heads, 1). Token-major memory
  linear(d,t,h,s)=d+64(t+Tq(h+H s)), out same. It needs its 4th (mask) input: additive bf16,
  0 for visible keys, −30000 for hidden keys (`attn_slot_mask.c`). Unmasked padding caused the
  old block≥1 error and the block-2 "NaN".
- Synapse tensor memory is dim0-fastest. View a dump region as `mem.reshape(cols, rows).T`,
  never `reshape(rows, cols)`. h2d uploads the numpy bytes as-is, so pass arrays in device
  order (numpy F-order; `loading/upload.py::_plain` does not transpose).
- batch_gemm (params `??`=False,True): A(K,M,S) B(K,N,S) → C(N,M,S), declared-dim memory, OK
  with small dims. The slot order pairs dim e with slot h as e + 64*(m + 1024*h). The
  flattened-1024 order for wo4: `o.transpose(1, 2, 0).reshape(n, DIM)`. `transpose(1, 0, 2)`
  mixes heads and made a phantom "att err 0.36".
- get_dim_size of a stream input is unreliable in-kernel (rope3 once read dim1=1 from the
  stream qkv). Pass sizes as node params (vit_hsum, vit_swiglu32) or a table (vit_merge).
- A tensor handle cannot be selected by a runtime value inside a TPC kernel. A 128-lane store
  into a 64-wide dim 0 silently clamps its second half.
- gelu/softmax/silu/rms_norm builtins fail (status 26). Write custom kernels. No RMW: a node
  may write a persistent tensor only as its sole output. The compiler eliminates dead nodes.
- Small-graph artifact: a kernel writing a PERSISTENT tensor may not read a GEMM output in
  small graphs (status 26; `~/probe_cv.py` always fails for this reason). Production graphs
  compile fine. Dump only kernel-produced tensors.
- Kernel GUIDs are `rg_<file-stem>_f32`. Kernels auto-glob from `kernels/*.c`. Geometry
  dispatch is by prefix in glue.cpp `geom_for`; `moe_route_vl` inherits the `moe_route` entry.
- Compile bisect: `~/vit_cv.py` + `~/vit_cv_run.sh grid:drop:mlp`, a compile-only build_graph
  copy with per-node stubs (V_DROP=family, V_MLP=region width), ~30 s per variant. They
  predate the smask edit: refresh them from the current build_graph first. `~/ident.py`
  prints a graph identity.
- Probes need `PATH=$HOME/.local/bin:$PATH` (tpc-clang) and a fresh cache dir. Card 0 suffices.
  `pkill -f vit_...` from an ssh command line kills your own shell (match `pgrep -x python`).
- Keep a live handoff file (`reports/story02-attempt<N>.md`) from the start and update it
  whenever you learn something a successor must know. Retire workers BEFORE auto-compaction.
  A compacted worker degrades and never reports.

### Resolved claims (do not rediscover)

- The compile blocker (attempt 2's top problem) was never grid-dependent. Root cause: `ap_for`
  registered `ap_vit_rope3`/`ap_vit_vqkv`, and any graph with those nodes failed
  status=26 at any size. Attempt 2's claim that they fall through to nullptr was false in the
  committed code. Removing the entries fixed every grid (smallest pre-fix repro: any 1-block
  graph with one `rg_vit_rope3_f32` node). Ruled out via V_DROP: mask nodes, vit_unfold,
  vit_smask geometry, sdpa, batch_gemm, hsum, add_rms, aligner GEMMs, MLP region shape.
- The "only 4x4 compiles fresh" claim: false. 4x4 never compiled fresh on the 4a36f71 tree.
  The old successes replayed stale `ds41_vit_4_4_v2-*.recipe` files (cache gotcha above).
- vit_merge: no-op (read params H/T it never received, so `c < H` with H=0), aligner indexed
  by `t` not the span layout, half-block writes (40 64-lane stores for 5120 rows), and the
  row loop inside the member index space (40x redundant). Fixed by the vmeta rewrite.
- vmeta at prefill-chunk boundaries: fixed by span-overlap selection in ds41/mod.rs.
- vit_smask dropped the last key block when npad % 128 != 0: fixed by the geometry round-up.
- router_bias_vl missing on 37 of 80 layers (load crash at layer 0): fixed in weights.py.
- The MLP region at `n` columns read past tensor ends: fixed to npad (numerics match).
- Debug kernels vit_dump3/4/b and their glue entries: deleted. vit_dump.c stays (probes).
- The 0.78 / 1.29 / 3.7e-7 contradiction: probe bugs, not device bugs. The 1.29 came from
  probe15 with `MODE="copy"` (identity weights), the 0.78 from vit_bisect's transposed
  align-region read (fixed: `ravel()`). prepare_vision/F-order byte-upload: disproven.
- The blocks-1 errors (0.100/0.141) and the blocks-2 NaN: the graph attended to padding
  tokens. The smask kernels fixed both. No NaN in 32 blocks.
- Attempt 2's 4e-4..1.2e-3 table: a stale-recipe artifact. Attempt 1's per-grid table
  (blocks-0 0.78/0.803 at 4x4/5x5, NaNs) is superseded. Do not reuse either.
- The q/k/v labels in probe11 were swapped; trust the sdpa and batch_gemm layout lines.
- Vision weights on every rank are by design (replicated embedding graph), not a bug.

### Typhon state

- Deploy: `~/inference/wright-vision/ds4.1/{serve.sh,serve-stop.sh}` (new; port 8093, host
  127.0.0.1, `-np 8 -b 2048 --spec-draft-n-max 0`, ctx 131072, alias `ds41-vision`,
  checkpoint `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`, private `cache/`,
  `serve.log`/`serve.pid`; `$HOME` resolves to `/mnt`). At freeze the loading server was
  stopped (serve-stop.sh), 8 cards idle at the 768 MiB baseline (verified), vision weights
  loaded cleanly (21%). No acceptance evidence captured yet.
- `repo/` is the rsync'd mac tree with its own `.venv`. After rust edits rebuild:
  `cd repo && PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH .venv/bin/maturin develop --uv`.
- Probe checkpoint: `~/models/DeepSeek-V4.1-Flash`, whose `inference/vision.py` is the torch
  reference for problem 1. Server bring-up uses `~/inference/models/DeepSeek-V4.1-Flash-1017`.
- Probes: `~/vit_bisect.py` (working), `~/vit_cv.py`, `~/vit_cv_run.sh`, `~/ident.py`,
  `~/probe_cv.py` (useless, artifact above), probe4 to probe26, refcmp.py, dissect.py, vd.py
  (vision.py's dump hooks are out of the tree, so vd.py no longer runs as-is). Caches:
  `/tmp/v3*` (attempt 3), `/tmp/vc*` (stale recipes, never reuse), `$HOME/.cache/resin/gaudi`
  (shared kernel cache). Logs: `/tmp/n4*.log`, `/tmp/cvb*.log`, `/tmp/grid3.log`.

### Standing facts

- Story #1 is done, committed `ba51e63`. Do not redo it. The story 09 `/v1/models` vision
  reporting rides on the `deploy/models.py` media flag flip. Build on typhon with
  `scripts/build_gaudi.sh --dev` (commit d434144); pinned facts: `docs/deepseek-vision-build.md`.
