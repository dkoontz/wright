# Story 2 (one image, one question) — attempt 3

Worker 3 (pi). Started from WIP commit 4a36f71 (tree clean). Live handoff
file; updated as I learn things. Read attempt-2 and attempt-1 reports first.

## Task order

1. OPEN PROBLEM: non-4x4 grids fail `synGraphCompile` status=26 with a fresh
   cache (attempt-2 report). Bisect on a 6x9 grid.
2. Server bring-up on typhon + the four evidence items.
3. LM-side checks (attempt-2 next steps 3).
4. Delete debug kernels vit_dump3/vit_dump4/vit_dumpb + glue entries; local CI;
   kill servers; MODIFICATIONS.md; do not commit.

## Status log

- (init) Read AGENTS.md, story, docs, PROGRESS, attempt1/attempt2 reports.
- typhon reachable; `~/inference/wright-vision/ds4.1/` has `repo` plus probe
  scripts pb*.py. No wright servers running.

## Finding 1 (early, changes the problem): the compile failure is NOT grid-dependent

- The attempt-2 OPEN PROBLEM says "only 4x4 compiles fresh". False on this tree.
  `NH=4 NW=4` with a truly fresh `RESIN_GAUDI_CACHE=/tmp/v3fresh` FAILS
  `synGraphCompile status=26` with the committed `4a36f71` `vision.py`
  (mlp region at `n` columns). Every grid tried (3x5, 4x4, 6x9, 12x12) fails.
- Why attempt 2 believed 4x4 compiled: cache. `RecipeCache.compile` keys the
  recipe file on `{graph.name}-{identity[:32]}.recipe`, so a reused
  `/tmp/vcX` silently replays a recipe built by an EARLIER graph. Current
  1-block 4x4 identity = `81b74f4e...`; no `.recipe` on the box (any
  `/tmp/vc*`) matches that hash, and the older `ds41_vit_4_4_v2-*` recipes are
  from a tree state that compiled. Their runs loaded those.
- Consequence: bisect with a compile-only probe on a FRESH cache dir, one dir
  per variant. `~/vit_cv.py` (typhon) is a copy of `build_graph` with per-node
  stubs (`V_DROP=family,...` replaces a node by a reshape from a scratch
  region), `V_MLP=n` picks `n` instead of `npad` columns for the MLP region,
  `NH/NW/BLOCKS` as env; `~/vit_cv_run.sh grid:drop:mlp` runs it. It prints
  PASS/FAIL and needs no weights, so a variant is ~30 s.
  NOTE `~/probe_cv.py` (a 5-node mini graph) is useless: it always fails, the
  attempt-1 "kernel writing a persistent tensor reads a GEMM output in a small
  graph" artifact.
- Rule for everyone: when a vision graph changes, always use a fresh cache dir;
  and to check that a graph ever compiled, look for
  `/tmp/vc*/recipes-*/ds41_vit_*-<identity[:32]>.recipe`.

## Finding 2 (ROOT CAUSE of the compile failure): the rope3/vqkv access patterns

- `ap_for` in `synapse/native/glue.cpp` registered custom access patterns
  `ap_vit_rope3` / `ap_vit_vqkv`. They make `synGraphCompile` fail with
  status=26 for ANY grid and ANY graph that contains those two nodes. Attempt
  2's report says they "fall through to nullptr"; the committed code does not
  — the `ap_for` entries were still there. Their 4x4 "fresh-cache" numbers came
  from a recipe built before the entries went in (Finding 1 hid it).
- Fix (applied): drop the two `ap_for` entries; the functions stay, marked
  `[[maybe_unused]]`, with a comment saying why they must stay out of `ap_for`.
- With that, `~/vit_cv.py` compiles at 4x4 (npad), 6x9 (npad), 2x3, 8x8 (in
  flight: 3x5, 12x12, 16x16). The vision graph is no longer blocked.
- `u = g.tensor((INTER, n))` (the MLP region at `n` columns, not `npad`) is a
  real shape bug: the w2 GEMM then reads and the add_rms then reads columns
  past the end of a smaller tensor (synapse does not check), so the padding
  columns of x hold garbage. I set the region to `npad`, which is what the
  compiled-and-correct graph should use; check the numerics table before
  believing either version.

## Finding 3: the vision graph compiles; blocks>=1 error is 0.14-0.16, not 4e-4

- After the `ap_for` fix, every grid compiles on a fresh cache (vit_cv: 2x3, 3x5,
  4x4, 6x9, 8x8, 12x12, 16x16, 1 block).
- `vit_bisect.py` (production graph, fresh cache, 4x4): blocks 0 = 3.9e-7,
  blocks 1 = 0.147, blocks 32 = 0.16. With the MLP region at `n` columns
  instead: 0.151 / 0.140. With the custom APs back: 0.152 / 0.132. At 8x8
  (n = 64 = npad, so NO padding and the mask irrelevant): 0.138 / 0.266.
  So the ~0.15 is not about padding, the mask, the APs, or the MLP width. It
  appears with the FIRST block and does not grow. Attempt 2's 4e-4 table is not
  reproducible on this tree (Finding 1: it came from an older recipe).
- blocks 0 (patch GEMM + aligner, no block) is exact, so the bug is inside one
  block: one of norm1 / wqkv / rope3 / vqkv / sdpa / wo4 batch_gemm / hsum /
  add_rms / norm2 / w1 / swiglu / w2. NEXT: dump one block's `att` and the MLP
  output against numpy (attempt 2's ~/vd.py had the dump hooks; they are out of
  the tree now, so re-add them in a scratch copy of vision.py).

## What is loaded and run where

- Vision weights: `prepare_vision` in `deepseek_v41/vision.py` reads the 259
  `vision.*` + `aligner.*` + `image_start/newline/end` tensors (all in shard 1)
  and `model.py:_load` uploads them under the `vit.` prefix on EVERY rank
  (`put("vit.", prepare_vision(src))`). ~1.4 GiB bf16 -> 2.8 GiB f32 per card.
- The tower runs on every rank (`runner._forward_vision` calls
  `model.vision.forward(image)` per image) because the embedding graph is
  replicated: each rank needs all 5120 aligner rows. The follower upload path
  (`native.build_executor`'s `vision=` + `VisionSide`) exists too but is not
  what runs today.
- Aligner rows land in `VisionTower.align`, a 20 MiB region
  (`LLM * MAXLL * 4` bytes), memset once at construction; one program per
  (n_h, n_w) grid, compiled on first use, persistent tensors bound from
  `model.w`.

## typhon deployment (story layout)

- `~/inference/wright-vision/ds4.1/serve.sh` + `serve-stop.sh` (new; same shape
  as `/mnt/inference/wright/ds4.1/serve.sh`, port 8093, host 127.0.0.1, `-np 8
  -b 2048`, `--spec-draft-n-max 0`, alias `ds41-vision`, checkpoint
  `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`). Logs `serve.log`, pid
  `serve.pid`, cache `cache/` (private RESIN_GAUDI_CACHE). Repo =
  `~/inference/wright-vision/ds4.1/repo` (rsync from mac; the script
  `sync-typhon.sh` in the mac checkout does it, and it EXCLUDES .git .venv
  target *.so, which used to clobber the Linux `_resin.abi3.so` with the mac
  one — that broke the venv until `maturin develop` rebuilt it).

---

# HANDOFF (frozen at the coordinator's call; worker 3 -> worker 4)

## 1. The compile failure: SOLVED (and it was never grid-dependent)

Attempt 2's OPEN PROBLEM ("only 4x4 compiles fresh; other grids die with
synGraphCompile status=26") is wrong on two counts:

- 4x4 does NOT compile on this tree with a truly fresh cache. Verified:
  `rm -rf /tmp/v3fresh && NH=4 NW=4 RESIN_GAUDI_CACHE=/tmp/v3fresh python
  ~/vit_bisect.py 1` FAILS with the committed `4a36f71` code. Every grid fails.
  The recipe cache keys a file `{name}-{identity[:32]}.recipe`, so a reused
  `/tmp/vcX` silently replays a recipe from an older graph. Current 1-block 4x4
  identity `81b74f4e...`; no `.recipe` anywhere on typhon has that hash, while
  older `ds41_vit_4_4_v2-*.recipe` files exist -> earlier "successes" were loads.
  RULE: a fresh `RESIN_GAUDI_CACHE` dir per run (or the deploy's `cache/`, which
  is per-graph-identity anyway). To check whether a graph ever compiled, compare
  `graph.identity()[:32]` (`~/ident.py`) against
  `<cache>/recipes-*/<name>-<hash>.recipe`.
- Real cause: `ap_for` in `synapse/native/glue.cpp` registered custom access
  patterns `ap_vit_rope3` / `ap_vit_vqkv`. Any graph containing those two
  kernels then fails to compile, at any size. Attempt 2's report says they fall
  through to `nullptr`; the committed code did register them. FIX (in the tree):
  the two `ap_for` lines removed, the functions kept `[[maybe_unused]]` with a
  comment. `geom_vit_rope3` / the kernels themselves are fine.
- Proof: after the fix, `~/vit_cv.py` compiles 2x3, 3x5, 4x4, 6x9, 8x8, 12x12,
  16x16 (1 block, fresh cache each) and the production graph compiles at 4x4 and
  8x8 with 1 and 32 blocks.
- Ruled out along the way: `npad` vs `n` for the MLP region (compiles either
  way), the mask nodes, `vit_unfold`, `vit_smask` geometry, sdpa, batch_gemm,
  hsum, add_rms, the aligner GEMMs (all PASS individually with `V_DROP=`).
  Smallest failing repro (before the fix): any 1-block graph containing one
  `rg_vit_rope3_f32` node, e.g. `NH=4 NW=4 BLOCKS=1 ~/vit_cv.py`.
- Tools: `~/vit_cv.py` (+ `~/vit_cv_run.sh grid:drop:mlp`) = a copy of
  `build_graph` with per-node stubs, compile-only, no weights, ~30 s a variant;
  `~/ident.py` prints a graph's identity. Both are stale w.r.t. the tree now
  (they predate the smask-geometry edit); copy the current `build_graph` into
  them before trusting them.

## 2. Numerics since 4a36f71: the tower is NOT correct; blocks>=1 is 0.14-0.16

`vit_bisect.py`, fresh caches, production graph:

| run | blocks 0 | blocks 1 | blocks 32 |
|---|---|---|---|
| 4x4, MLP region npad (current tree) | 3.9e-7 | 0.147 | 0.160 |
| 4x4, MLP region n (4a36f71) | - | 0.151 | 0.140 |
| 4x4, with the AP entries back | - | 0.152 | 0.132 |
| 8x8 (n = npad = 64: no padding, mask irrelevant) | - | 0.138 | 0.266 |

- Blocks 0 (patch GEMM + 3x3 unfold + aligner) is exact -> those parts are right.
- The error appears with the first block and does not grow with more blocks, and
  it is unaffected by padding, the mask, the APs, and the MLP width. One of
  norm1 / wqkv gemm / vit_rope3 / vit_vqkv / sdpa_recomp_fwd_bf16 / wo4
  batch_gemm / vit_hsum / add_rms / norm2 / w1 / vit_swiglu32 / w2 is wrong by
  ~15 %, in a way that saturates.
- Attempt 2's 4e-4 table is unreproducible (see the cache finding). Treat every
  number in it as unverified.

## 3. Files changed since 4a36f71 (mac tree, uncommitted; no git commit)

`git status --porcelain` at freeze: modified `crates/resin-gaudi/src/ds41/mod.rs`,
`deepseek_v41/vision.py`, `deepseek_v41/weights.py`, `kernels/vit_merge.c`,
`synapse/native/glue.cpp`, `models/gaudi/tests/test_ds41_vision.py`; deleted
`kernels/vit_dump3.c`, `vit_dump4.c`, `vit_dumpb.c`; untracked `sync-typhon.sh`
and this report. Details:

- `synapse/native/glue.cpp` — the `ap_for` fix (THE fix for status 26);
  `geom_vit_smask` now rounds its key-block count up (was `npad/128`, which
  silently dropped the last key block whenever npad was not a multiple of 128);
  debug kernels' geometry entries removed.
- `kernels/vit_merge.c` — rewritten. It took no node params but read params H
  and T (so `c < H` with H = 0 and the merge did NOTHING), it indexed the
  aligner by `t` instead of the reference's span layout, it wrote only half of
  each 128-row block (40 stores of 64 lanes for 5120 rows), and it looped the
  row loop inside the member index space (40x redundant). Now: reads
  `vmeta` (start, H, W, base), maps `IMAGE_START`/`IMAGE`/`IMAGE_NEW_LINE`/
  `IMAGE_END` as `image_processor.py:132` does, two 64-lane stores per member.
  Span columns after the image no longer shift. NOTE `half` is a reserved word
  in the TPC C dialect (use `part`).
- `crates/resin-gaudi/src/ds41/mod.rs` — the vmeta fill now picks the first
  image whose SPAN overlaps the step (`start < pos0+real && start+span > pos0`),
  so a span crossing a prefill-chunk boundary still merges (the merge handles a
  negative or past-the-step start), and it zeroes vmeta[4..8].
- `deepseek_v41/vision.py` — the MLP region (`u`, hence the w2 GEMM's input and
  output) now has `npad` columns, not `n`. The old shapes made the w2 GEMM and
  `rg_add_rms_f32` read past the end of smaller tensors (synapse does not
  check); padding columns were garbage. Same numerics either way (table above).
- `deepseek_v41/weights.py` — `router_bias_vl` now falls back to `router_bias`
  when the layer has no `ffn.gate.bias_vl`: the checkpoint carries it on 43
  layers only, so the old unconditional read would have failed the load on
  layer 0. (`inference/model.py:809,821` — bias_vl is Optional per layer.)
- `kernels/vit_dump3.c`, `vit_dump4.c`, `vit_dumpb.c` — deleted (debug).
  `vit_dump.c` kept (the probes use it).
- `models/gaudi/tests/test_ds41_vision.py` — rewritten (the attempt-1 file was a
  broken stub with a nonexistent API). Test 1: a pinned 320x224 PNG through the
  checkpoint's own `image_processor.load_image` + `ViT`/`Aligner` in bf16 vs the
  device tower's aligner rows, bound 0.02 (bf16 noise ~0.004). It WILL FAIL
  today with ~0.14: that is the finding, not a test bug. Test 2 (greedy answer)
  is skipped behind `WRIGHT_VISION_E2E` (a full model load is 10 min; the story's
  greedy evidence is the temperature-0 curl + `check_server.py --image`).
  NOT YET RUN on typhon.
- `sync-typhon.sh` (untracked, mac checkout root) — rsync to the deploy repo,
  excluding `.git .venv target *.so` (an earlier version copied the mac
  `_resin.abi3.so` over the Linux one and broke the venv until
  `maturin develop`).

Untouched but checked and believed right: `layers.py` (the merge node needs no
params now; `vit.align`/`vit.delims` bind by name; the gather path zeroes image
columns in `vit_zero_g`), `moe_route_vl.c`, `eg_gate.c`, `vit_zero_g.c`, the
Rust `set_media`/`VisionSide`/`check_plan` plumbing, the `media=True` flag in
`deploy/models.py` (already flipped in 772766a), `native.py`.
Not done: MODIFICATIONS.md, CHANGELOG.md (decide per release convention),
`/v1/models` verification (story 09; should ride on the flag).

## 4. typhon state at freeze

- A server was LOADING (not yet ready) at freeze: pid 3925912
  (`~/inference/wright-vision/ds4.1/serve.pid`), alias `ds41-vision`, port
  8093, host 127.0.0.1, `-np 8 -b 2048 --spec-draft-n-max 0`, ctx 131072,
  checkpoint `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`. Vision weights
  loaded fine before `layer 0 in 18 s`; weights were at 21 % when frozen.
  STOPPED at the end of this session with `serve-stop.sh`: no `wright` process,
  no python, all 8 cards back to the 768 MiB idle baseline (verified).
- Deploy: `~/inference/wright-vision/ds4.1/{serve.sh,serve-stop.sh}` (new, modelled
  on `/mnt/inference/wright/ds4.1/serve.sh`; `$HOME` resolves to `/mnt`, so the
  dir is `/mnt/inference/wright-vision/ds4.1`), `repo/` = rsync'd mac tree with
  its own `.venv` (Rust extension rebuilt with maturin at 08:38 UTC), `cache/` =
  its private RESIN_GAUDI_CACHE, `logs/`, `serve.log`.
  Rebuild after Rust edits:
  `cd repo && PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH .venv/bin/maturin develop --uv`.
  Nothing else on the 8 cards (no docker serves, no other wright pids).
- Recipe caches: `/tmp/v3*` (mine, this session), `/tmp/vc*` (attempt 1/2 — DO
  NOT reuse: they hold stale recipes), `$HOME/.cache/resin/gaudi` (shared kernel
  cache). Probe scripts: `~/vit_bisect.py` (working), `~/vit_cv.py`,
  `~/vit_cv_run.sh`, `~/ident.py`, `~/probe_cv.py` (useless: mini graphs trip the
  persistent-write artifact). `/tmp/n4*.log`, `/tmp/cvb*.log`, `/tmp/grid3.log`.
- No stray processes from this worker besides the server above (the earlier
  `vit_grid.sh` / `vit_cv_run.sh` sweeps were killed; `pkill -f vit_...` from an
  ssh command line kills your own shell — match with `pgrep -x python` instead).
- Card 0 only was used by every probe; probes need `PATH=$HOME/.local/bin:$PATH`
  (tpc-clang) and a fresh `RESIN_GAUDI_CACHE`.

## 5. Next steps for worker 4

1. Kill the loading server (`serve-stop.sh`), confirm the cards are idle.
2. Find the one-block error. Fastest: a scratch copy of `vision.py` with dump
   hooks on `att`, `x1`, `mlp`, `u`, `mlp_out` (attempt 2's `~/vd.py` pattern)
   and one block, dumped with `rg_vit_dump_f32` and read as
   `mem.reshape(cols, rows).T` (dim0-fastest!). Compare with the checkpoint's
   `inference/vision.py` in torch (bf16), which is a much better reference than
   vit_bisect's numpy one: it needs no re-derivation of the wo4/rope layouts and
   it is what `models/gaudi/tests/test_ds41_vision.py` now uses. Suspect the
   `wo4` batch_gemm slot order or `apply_rotary`'s half layout (`cos_sin` in
   vision.py builds `[c32,c32] / [-s32,s32]`; the reference uses
   `get_vision_cos_sin` with `rope_dim = head_dim/2 = 32`).
3. Re-run the new pytest on typhon:
   `DEEPSEEK_V4_CKPT=~/inference/models/DeepSeek-V4.1-Flash-1017 RESIN_GAUDI_CACHE=/tmp/v3t \
    .venv/bin/python -m pytest models/gaudi/tests/test_ds41_vision.py -x -q -s`
   (one card; ~2 min plus the 32-block compile). It should fail with ~0.14 until
   step 2 lands; that failure is the evidence for the numerics bug.
4. Only then the four server evidence items: bring the server up on 8 cards
   (~10 min, `serve.sh`), curl a data-URL PNG ("red square, HELLO 42") at
   temperature 0, the same with `"stream": true`, and
   `scripts/check_server.py URL --image`. A 15 % aligner error will probably
   still be answerable by the LM, so the curl is a useful second opinion on
   step 2 even now.
5. Then MODIFICATIONS.md (upstream Resin files touched this story:
   `crates/resin-gaudi/src/ds41/mod.rs`, `crates/resin-py/src/gaudi*.rs`,
   `deploy/models.py`, `CHANGELOG.md`), the local CI subset, and stop everything.
