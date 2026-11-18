# Vision tower work log

In-progress work on goals/vision-tower, newest first, each entry naming its author. Raw
reports live in `reports/`. A synthesis entry collapses them when more than two pile up.

## 2026-11-18 — Story #2 attempt 5: server reached; vit_merge blocker (coordinator)

Worker 5 (dispatch ctx_b5298511b583) froze at ~70% context. Its report:
`reports/story02-attempt5.md` (fold at next synthesis). Deltas from the
synthesis below:

- BLOCKER (well-localized, fix pattern known): rg_vit_merge_f32 leaves
  80% of output unwritten (sentinel cells) at every step size — its
  rank-2 [40, T] index space does not match the kernel's
  one-row-block-per-member loop, so 4 of 5 embedding rows are
  uninitialized memory in vision builds. Every request, text included,
  returns noise. ~/v5merge.py on one card proves it. Fix = rank-1
  geometry + u/nb decode (attempt-4 pattern), spelled out in the report.
  Same-class risk: vit_unfold and vit_smask need coverage probes before
  trusting any image answer.
- Server was brought to ready twice on 8 cards; /v1/models reports
  supports_vision true. Evidence item 4 (Gaudi test) PASSED
  (/tmp/evidence/gaudi-test-pass.log). Items 1-3 (non-stream answer, SSE,
  check_server --image) NOT captured. Server stopped; cards idle.
- Fixed en route: 5 test-only bugs in test_ds41_vision.py; 3 real startup
  blockers (struct.pack for rg_moe_route_vl_f32, tok never bound for ffn
  ops, a ty diagnostic in the config loader + a registry test the media
  flag broke); sync-typhon.sh moved to scripts/ with docs line; ruff/ty/
  full hardware-free pytest clean on typhon.
- Worker 6 also needs two rg_eg_gate_f32 call-site fixes in
  models/gaudi/tests/test_ds41_kernels.py (old kernel signature).

---

## 2026-11-18 — Story #2 synthesis: numerics good, evidence pending (synthesis worker)

This entry folds attempts 1 to 4 (raw reports: `reports/story02-attempt{1,2,3,4}.md`. Do not
redo them). Worker 4 (dispatch ctx_700d55e35f1b) froze at ~73% context. The story #2 work is
WIP commits `772766a`, `4a36f71`, `eb24ed9`, `11d9187`. Squash them into the story commit when
the story lands. The tower is numerically correct: the one-block ~15% error is found and fixed
via rank-1 index spaces (see Resolved claims).

### Implementation state

- `models/gaudi/resin_models_gaudi/deepseek_v41/vision.py`: weights, tables, the Synapse graph
  (one program per (n_h, n_w), compiled on first use), the preforward. npad = ceil(n/64)*64
  columns everywhere, now including the MLP region `u` (at `n` columns the w2 GEMM and
  `rg_add_rms_f32` read past tensor ends. Synapse does not check bounds). Padding carries
  patch bias, cos 1, sin 0. Rope runs as 3 nodes (q and k via rope3 base 0/1024, v via
  vit_vqkv), plus mask node, sdpa mask port, and reshape nodes. The vit_hsum node takes
  params `struct.pack("ii", HEADS, npad)`. The tower runs on every rank (the replicated
  embedding graph needs all 5120 aligner rows): `_load` uploads the 259 `vision.*` /
  `aligner.*` tensors under `vit.` (~1.4 GiB bf16, 2.8 GiB f32 per card), and
  `runner._forward_vision` forwards per image. The follower path of `native.build_executor`
  (`vision=` + `VisionSide`) exists but does not run.
- Kernels in `models/gaudi/resin_models_gaudi/kernels/`: vit_unfold, vit_rope3, vit_vqkv,
  vit_smask, vit_smask64, vit_gelu, vit_swiglu32, vit_norm, vit_copy, vit_hsum, vit_merge
  (rewritten: reads vmeta (start, H, W, base), maps IMAGE_START/IMAGE/IMAGE_NEW_LINE/IMAGE_END
  as `image_processor.py:132` does, two 64-lane stores per member), vit_zero(_g), moe_route_vl.
  vit_rope3, vit_vqkv and vit_hsum use rank-1 flat index spaces. The kernel decodes
  (h, t) = (u / nhalf, u % nhalf). Rank-2 member chunks can skip cells (Rules learned), and
  comments in the kernels explain the hazard. Deleted debug dumps vit_dump3/4/b with their
  glue.cpp geoms, APs, entries. vit_dump.c stays.
- `synapse/native/glue.cpp`: geometry entries for the vit kernels. geom_vit_rope3 and
  geom_vit_hsum are rank 1: is[0] = 16 * (sz(in qkv, dim1) / 2) and is[0] = (sz(out, 0) / 64)
  * sz(out, 1). smask64 has its own geometry. `geom_vit_smask` rounds the key-block count up
  (at `npad/128` it dropped the last key block when npad % 128 != 0). The `ap_for` entries
  for ap_vit_rope3/ap_vit_vqkv are removed (the compile fix), and the functions stay
  `[[maybe_unused]]` with a comment why.
- Rust, in `crates/resin-gaudi/src/ds41/mod.rs` and `crates/resin-py/src/gaudi*.rs`: check_plan
  media (≤1 image), set_media/lead() vision side, step-frame transport, follower
  apply_vision, Ds41Fill marker + vmeta table, moe_route_vl bias selection. The vmeta fill
  picks the first image whose span overlaps the step (`start < pos0+real && start+span >
  pos0`), so a span crossing a prefill-chunk boundary still merges, and it zeroes vmeta[4..8].
- Other edits: ds41 `layers.py` (the merge node needs no params, vit.align/vit.delims bind by
  name, vit_zero_g zeroes image columns), `model.py`, `native.py`, `runner.py`, `weights.py`
  (router_bias_vl falls back to router_bias), `eg_gate.c`,
  `resin/models/deepseek_v41/config.py`, `deploy/models.py` (media flag, flipped in 772766a,
  verified set at line 296), CHANGELOG.md,
  `models/gaudi/tests/test_ds41_vision.py` (rewritten). `_weights()` reads shards 1 AND 2,
  because image_start/newline/end live in shard 2, with @functools.cache. Test 1 binds a
  pinned 320x224 PNG through `image_processor.load_image` of the checkpoint itself plus torch
  ViT/Aligner in bf16 against the device aligner rows, bound 0.02 (bf16 noise ~0.004). Test 2
  (greedy) waits behind `WRIGHT_VISION_E2E`. Never run test 2 on typhon.
- Design: the vision graph runs per image before language prefill. A vmeta table (8 i32) per
  row carries (start_pos, h, w, align base) to the merge kernel. Spans stay intact across
  prefill chunks. Align-region rebinding for multi-image is not built (story 4 path).
- `sync-typhon.sh` (repo root, untracked) rsyncs to the typhon deploy repo and excludes `.git
  .venv target *.so`. Keep the `*.so` exclusion: the mac `_resin.abi3.so` would clobber the
  Linux one and break the venv until maturin rebuilds. Move it to `scripts/` (cleanup, open
  problem 4).

### Verified numerics

Attempt-4 numbers, all with fresh RESIN_GAUDI_CACHE per run, production graph. They supersede
every earlier accuracy claim (the attempt-1, -2 and -3 tables are dead, see Resolved claims).

- `~/vit_bisect.py` 8x8 (npad 64, no mask action), blocks 0/1/2/4/8/16/32 = 6.1e-7 / 3.2e-4 /
  3.9e-4 / 6.6e-4 / 1.1e-3 / 2.7e-3 / 2.3e-3, no NaN.
- `~/vit_bisect.py` 6x9 (n = 54, npad 64, mask hides 10 padding columns), blocks 0/1/16/32 =
  4.8e-7 / 4.5e-4 / 1.3e-2 / 4.5e-3, no NaN.
- `~/vd4.py` per-node dump, 8x8, one block: x0 7.7e-7, h1 5.4e-7, qkv 4.3e-6, o 6.0e-3,
  c4 1.6e-3, att 2.1e-3, x1 2.1e-3, h2 1.1e-3, mlp 3.4e-3, u 4.6e-3, mout 2.0e-3, x2 2.1e-3,
  tq/tk ≤ 0.029 (bf16 ulp at |q| ~ 5), tv 4.9e-4. Every stage is bf16 noise.
- `~/cover_probe.py`: kernel coverage FULL at npad 64, 128, 192, 256.
- The attempt-2 byte audit stands: all 264 production weight regions are byte-equal to their
  host tensors.
- After the AP fix every grid compiles (vit_cv: 2x3/3x5/4x4/6x9/8x8/12x12/16x16 at 1 block,
  fresh cache each). Post-fix multi-block numerics exist only for 8x8 and 6x9.

### Open problems, ranked

1. Gaudi test fails on two TEST-only bugs, not numerics. (a) The fixture teardown calls
  `opened.destroy()` and `Device` has no destroy method. Find the close idiom in runtime.py,
  which other Gaudi tests show. (b) `_Args` needs `dim = 5120`, because `vref.Aligner` reads
  `args.dim`. Failed-run log: `/tmp/v4test.log` on typhon. After the fixes expect err < 0.02.
  Never trust a 0.1x failure without re-running `~/vd4.py` first.
2. Server evidence: four items, none captured. `~/inference/wright-vision/ds4.1/serve.sh`
  starts 8 cards (~10 min, port 8093, private `cache/`). Items: a non-stream 200 with a sane
  answer (data-URL PNG "red square, HELLO 42", temperature 0), the same request with
  `"stream": true` (the SSE stream ends `[DONE]`), `scripts/check_server.py URL --image`, and
  a passing gaudi test (`DEEPSEEK_V4_CKPT=~/inference/models/DeepSeek-V4.1-Flash-1017
  RESIN_GAUDI_CACHE=/tmp/vNEW .venv/bin/python -m pytest
  models/gaudi/tests/test_ds41_vision.py -x -q -s`, one card, ~2 min plus the 32-block
  compile). Do not rebuild Rust. rsync is enough, because glue and kernels build at runtime
  keyed by digest.
3. No test covers the LM-side path: vit_merge (vmeta read, delims mapping), vit_zero_g,
  moe_route_vl span bias, set_media/check_plan, the engram marker fill.
4. Cleanup before commit:
   1. Delete `kernels/vit_dumpb.c` from the typhon deploy repo ONLY. The mac tree is clean.
      `~/vd4.py` still needs it until the evidence lands. It works through the vit_dump
      geometry prefix, so no glue entry is needed.
   2. Move `sync-typhon.sh` to `scripts/` and add a `docs/scripts.md` line.
   3. Write MODIFICATIONS.md entries for the upstream files
      (`crates/resin-gaudi/src/ds41/mod.rs`, `crates/resin-py/src/gaudi*.rs`,
      `deploy/models.py`, CHANGELOG.md). Update CHANGELOG per release convention.
   4. Run local CI: the pytest subset, ruff, and ty on mac, plus cargo clippy/test on
      typhon, because mac cannot build resin-py.
   5. Verify `/v1/models` reports vision (story 09, rides the media flag).
   6. Kill all wright servers. Check stray python pid 3931471 ownership on typhon.
5. The rank-2 index-space hazard remains in vit_smask [(npad+127)/128, npad] and vit_unfold
  [72, nl]. At acceptance-grid sizes the member chunk exceeds the column length, so they
  overcover only (benign). Tiny align grids (nl = 1..4, npad ≤ 128) can skip cells. Apply the
  rank-1 conversion if a small-grid test misbehaves. Do this after the evidence lands.

### Rules learned (do not re-derive)

- Rank-2 index spaces can LOSE cells, a general TPC rule from attempt 4. Synapse splits a
  flattened rank-2 index space across ~74 TPC members. When the flat chunk of a member ends
  exactly on a dim0 column edge, the decode gives end[0] = 0 <= off[0] and the rectangular
  loop of that member never runs: those cells are lost. Cells vanish when cells/74 is below
  the column length. A chunk at least as long as the column merely overcovers (duplicate
  identical writes, benign). That is why LM rank-2 geometries ([40, 2048] etc.) and vit_dump
  ([8, 512]) run clean, and why rank-2 vit_rope3/vit_vqkv lost head slots 1..5 at every npad.
  Prefer rank-1 kernel geometries with the kernel decoding the cell from u.
- Coverage probing finds that bug cheaply: `~/cover_probe.py NPAD` on typhon (patterned vqkv
  writes, count the cells written per head slot) shows exactly which cells the kernel never
  processes. Run it at npad 64, 128, 192, 256.
- In-kernel off/end dbg stores inside a production-style graph are unreliable: they reported
  off = end = 0 while cells ran. Do not chase them. Use coverage probing.
- A probe graph with an unused OUTPUT lets the compiler DCE the kernel. Always dump the
  output in probes.
- Host-side dump-region views, from attempt 4. Use these formulas, not a blind
  `reshape(...).T`: element (i, j) with i = dim0 sits at flat i + X*j, so a token-major dump
  is `f.reshape(Y, X)`, NOT `reshape(X, Y).T`. sdpa o4 (64, npad, 16, 1) flat memory is
  `f.reshape(HEADS, npad, 64)[h, t, d]` (address d + 64t + 4096h). The c4 (1024, npad*16)
  region is `f.reshape(16, npad, 1024)[h, t, i]`. Probe graphs upload dim0-fastest bytes:
  host matrix (Y, X) C-order equals device (X, Y).
- RESIN_GAUDI_CACHE gotcha: `RecipeCache.compile` keys the recipe file on
  `{graph.name}-{identity[:32]}.recipe`, so a reused cache dir replays a recipe built by an
  EARLIER graph under the current name. Use a fresh cache dir per run (the `cache/` of the
  deploy is per-graph-identity), and never reuse `/tmp/vc*`. To check whether a graph ever
  compiled, compare `graph.identity()[:32]` (`~/ident.py`) with
  `<cache>/recipes-*/<name>-<hash>.recipe`.
- A custom AP entry for rope3/vqkv in glue.cpp `ap_for` fails `synGraphCompile` (status=26) in
  any graph with those nodes, at any size. Keep them out of `ap_for`: the nullptr fall-through
  (allRequired) compiles and is numerically fine. Revisit only for perf.
- router_bias_vl exists on 43 of 80 checkpoint layers (Optional per layer,
  `inference/model.py:809,821`). An unconditional read fails the load at layer 0 (weights.py
  falls back to router_bias).
- `half` is a reserved word in the TPC C dialect. Use `part`.
- sdpa_recomp_fwd_bf16: q,k,v,o dims (64, tokens, heads, 1). Token-major memory
  linear(d,t,h,s)=d+64(t+Tq(h+H s)), out same. It needs its 4th (mask) input: additive bf16,
  0 for visible keys, −30000 for hidden keys (`attn_slot_mask.c`). Unmasked padding caused the
  old block≥1 error and the block-2 "NaN".
- Synapse tensor memory is dim0-fastest, and h2d uploads the numpy bytes as-is, so pass
  arrays in device order (numpy F-order, see `loading/upload.py::_plain`, which does not
  transpose). For reading dumps back on the host, use the attempt-4 layout formulas above.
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
  small graphs (status 26, and `~/probe_cv.py` always fails for this reason). Production
  graphs compile fine. Dump only kernel-produced tensors.
- Kernel GUIDs are `rg_<file-stem>_f32`. Kernels auto-glob from `kernels/*.c`. Geometry
  dispatch is by prefix in glue.cpp `geom_for`. `moe_route_vl` inherits the `moe_route` entry.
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

- The one-block ~15% error: found and fixed in attempt 4. Root cause: the rank-2 TPC index
  spaces of rg_vit_rope3/rg_vit_vqkv lost head slots 1..5 at every npad, because member
  chunks ending on a column edge skip their rectangular loop (Rules learned). Rank-1 index
  spaces in vit_rope3.c, vit_vqkv.c and vit_hsum.c, with the glue geometries and vision.py
  params, fixed it: coverage FULL at npad 64..256, every node at bf16 noise through 32
  blocks. The attempt-3 suspect list (wo4 batch_gemm slot order, apply_rotary half layout)
  was moot.
- The sdpa "heads 1..15 wrong" red herring: sdpa_recomp_fwd_bf16 was used correctly.
  `~/sdpa_test.py` with q/k/v uploaded in the exact linear(d, t, h, s) layout and a zero mask
  gives every head at bf16 noise (≤ 8.5e-3). The wrong heads came from the rope3/vqkv writes
  upstream of sdpa.
- The o4/c4 host-view mistakes: reading raw sdpa output o4 as "i = d + 64h in a (1024, npad)
  matrix" is wrong. It is `f.reshape(HEADS, npad, 64)[h, t, d]`. The c4 (1024, npad*16)
  region is `f.reshape(16, npad, 1024)[h, t, i]`, not a flat (1024, npad) read.
  `vit_bisect.py` is correct and self-consistent in its o/wo flatten pair
  (o.transpose(1, 2, 0) with wo4.transpose(1, 2, 0)).
- The compile blocker (the top problem of attempt 2) was never grid-dependent. Root cause:
  `ap_for` registered `ap_vit_rope3`/`ap_vit_vqkv`, and any graph with those nodes failed
  status=26 at any size. The claim in attempt 2 that they fall through to nullptr was false
  in the committed code. Removing the entries fixed every grid (smallest pre-fix repro: any
  1-block graph with one `rg_vit_rope3_f32` node). Ruled out via V_DROP: mask nodes,
  vit_unfold, vit_smask geometry, sdpa, batch_gemm, hsum, add_rms, aligner GEMMs, MLP region
  shape.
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
  probe15 with `MODE="copy"` (identity weights), and the 0.78 from the transposed
  align-region read in vit_bisect (fixed: `ravel()`). prepare_vision/F-order byte-upload:
  disproven.
- The blocks-1 errors (0.100/0.141) and the blocks-2 NaN: the graph attended to padding
  tokens. The smask kernels fixed both. A saturating ~0.15 error remained after that. The
  rank-2 claim above explains it. No NaN in 32 blocks.
- The attempt-1 per-grid table (blocks-0 0.78/0.803 at 4x4/5x5, NaNs), the attempt-2
  4e-4..1.2e-3 table, and the attempt-3 ~0.15 table are all superseded: stale recipes for
  attempts 1-2, the rank-2 bug for attempt 3. The attempt-4 numbers above are the baseline.
  Do not reuse any earlier table.
- probe11 swapped the q/k/v labels. Trust the sdpa and batch_gemm layout lines.
- Vision weights on every rank are by design (replicated embedding graph), not a bug.

### Typhon state

- Deploy: `~/inference/wright-vision/ds4.1/{serve.sh,serve-stop.sh}` (port 8093, host
  127.0.0.1, `-np 8 -b 2048 --spec-draft-n-max 0`, ctx 131072, alias `ds41-vision`,
  checkpoint `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`, private `cache/`,
  `serve.log`/`serve.pid`. `$HOME` resolves to `/mnt`). At the attempt-4 freeze: no servers,
  no long jobs, 8 cards idle at the 768 MiB baseline. Stray python pid 3931471, check
  ownership at cleanup.
- `repo/` is the mac tree copied with rsync, with its own `.venv`, PLUS the typhon-only probe
  kernel `kernels/vit_dumpb.c`. vd4.py needs it. sync overwrote its glue edit, and it works
  through the vit_dump geometry prefix. Delete it at cleanup. After rust edits rebuild:
  `cd repo && PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH .venv/bin/maturin develop --uv`.
- Probe checkpoint: `~/models/DeepSeek-V4.1-Flash`, whose `inference/vision.py` is the torch
  reference. Server bring-up uses `~/inference/models/DeepSeek-V4.1-Flash-1017`.
- Probes: `~/vit_bisect.py` (multi-block numerics), `~/vd4.py` (dump bisect, NH/NW env,
  default 8x8), `~/cover_probe.py` (vqkv coverage), `~/sdpa_test.py`, `~/vit_cv.py` +
  `~/vit_cv_run.sh` (compile bisect), `~/ident.py`. Obsolete: `~/vqkv_probe.py`
  (dbg-instrumented), `~/probe_cv.py` (artifact above), `~/vd.py`, probe4 to probe26,
  refcmp.py, dissect.py. `~/vit_vqkv.c.bak` is the PRE-FIX kernel. Never copy it over the
  fixed `kernels/vit_vqkv.c`. Caches: `/tmp/v3*`, `/tmp/v4*`, `/tmp/vc*`, all suspect, so use
  a fresh dir per run. `$HOME/.cache/resin/gaudi` is the shared kernel cache. Logs:
  `/tmp/v4test.log` (failed pytest), `/tmp/n4*.log`, `/tmp/cvb*.log`, `/tmp/grid3.log`.

### Standing facts

- Story #1 is done, committed `ba51e63`. Do not redo it. The story 09 `/v1/models` vision
  reporting rides on the `deploy/models.py` media flag flip. Build on typhon with
  `scripts/build_gaudi.sh --dev` (commit d434144). Pinned facts: `docs/deepseek-vision-build.md`.
