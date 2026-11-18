# Story 2 (one image, one question) — attempt 2

Worker 2 (pi). Started from WIP commit 772766a (attempt 1). The vision tower
is now NUMERICALLY CORRECT end to end (aligner output vs numpy reference:
1.2e-3 with all 32 blocks at a 4x4 grid — bf16 noise; 4e-7 with 0 blocks).
Not yet committed (per directive). Server bring-up is next.

## OPEN PROBLEM (new, top priority): non-4x4 grids fail to compile

`vit_bisect.py` with NH=3 NW=5 or NH=6 NW=9 (npad still 64) or NH=12 NW=12
(npad 192) dies with `synGraphCompile failed: status=26 (Generic failure)`
for program `ds41_vit_<h>_<w>_v2`, with a FRESH RESIN_GAUDI_CACHE. NH=4 NW=4
compiles fresh and runs correct. So some node this pass added (or its
geometry) only builds when npad = 64 AND n = 16 — the grid-size-dependent
candidates are the mask kernels (vit_smask / vit_smask64), the rope3/vqkv
geometry `is[1] = sz(input qkv, dim 1) / 2`, and vit_unfold with nl > 4.
NOTE attempt 1's 6x9 programs compiled in an OLDER tree state (pre-mask).
Bisect by disabling one node family at a time (env flags in vision.py) or
compile the same shapes in the pre-this-pass tree.

## Files changed since 772766a

* `kernels/vit_rope3.c` — rewritten (fixed geometry, `base`/`nhalf` params,
  128-lane pair stores).
* `kernels/vit_vqkv.c`, `kernels/vit_smask.c`, `kernels/vit_smask64.c` — new
  (v cast; attention pad mask, npad>=128 and npad=64 variants).
* `kernels/vit_dump3.c`, `vit_dump4.c`, `vit_dumpb.c` — debug dumps; DELETE
  before commit (with their glue.cpp geoms/APs/entries).
* `kernels/vit_hsum.c`, `vit_swiglu32.c` — H/F now node params, not
  in-kernel get_dim_size of stream inputs.
* `deepseek_v41/vision.py` — rope split into 3 nodes (q, k via base 0/1024,
  v via vit_vqkv), mask node + sdpa mask port, reshape nodes, hsum/swiglu
  params. Debug VDUMP hooks removed again.
* `synapse/native/glue.cpp` — geoms for rope3/vqkv ([16, npad/2] from the
  qkv dim) and smask64; kElfs entries; ap_for: rope3/vqkv/smask fall through
  to nullptr (custom AP entries made synGraphCompile FAIL; see comment).
* `vit_isdbg.c` deleted (diagnostic).

## RESOLVED: the 0.78 / 1.29 / 3.7e-7 contradiction

* 1.29 (probe15): probe artifact (`MODE="copy"` binds identity weights).
* 0.78 (vit_bisect nb=0): vit_bisect reference read the align region with a
  transposed layout. Fixed (`a.ravel()`, column-major like the memory).
* The "three results" were probe bugs; the device tail path was fine (3.7e-7,
  byte-hash verified).

## The two real bugs found this pass

1. `vit_rope3` never applied rotary correctly:
   * It selected its output tensor with `which == 0 ? q : k` inside the TPC
     kernel — a tensor handle cannot be selected by a runtime value; every
     store went to q (k/v kept q's data), and stores at head coordinates past
     the operand were dropped.
   * It stored 128 bf16 lanes into a (64, n, H, 1) operand — dim 0 is 64
     wide, so the second half of every store was clamped away. Half of every
     head (odd head slots) was silently zero, and `nh =
     get_dim_size(qkv, 1) / 2` read 1 for the stream input → nh = 0 → all
     heads collapsed onto the token-0 slot region.
   * Fix: `vit_rope3.c` (one output per node, `base` param picks q or k) plus
     `vit_vqkv.c` (v cast), each called once from `vision.py`. Each member
     writes ONE TOKEN'S head pair as 128 contiguous lanes.
2. The padding tokens were attended to. sdpa_recomp_fwd_bf16 must be given
   its 4th (mask) input; `attn_slot_mask.c` documents the format (additive
   bf16, 0 for visible keys, −30000 for hidden ones). New kernels
   `vit_smask.c` (npad ≥ 128 keys) and `vit_smask64.c` (npad = 64, where the
   mask's dim 0 cannot fit a 128-lane store; writes (128, n/2), reshaped) fill
   the mask `mask[j, q] = (j < nlive) ? 0 : -30000`. With the mask the padded
   softmax equals the real one exactly. (Without a mask the padded graph had
   a floor error ≈0.16; with it 4e-4 at 1 block.) This was the whole block≥1
   error, and the block-2 "NaN": an unmasked pad path amplified until
   downstream f32 overflowed — with the mask, no NaN in 32 blocks.

Also fixed en route (attempt-1 geometry leftovers, in glue.cpp):
* `geom_vit_rope3` read H and the token count from OUTPUT tensors; now [16,
  sz(input qkv, dim1) / 2]. Access patterns `ap_vit_rope3` / `ap_vit_vqkv`
  added — and NOTE: synGraphCompile FAILS (status 26) if those kernels get a
  custom AP entry as written; they currently fall through to `nullptr`
  (allRequired), which compiles and is numerically fine. Revisit if perf
  needs it (see the comment in ap_for).
* `vit_hsum` and `vit_swiglu32` take H / F as node params instead of
  `get_dim_size` of stream inputs (dims proved unreliable in-kernel; e.g.
  rope3 read dim1=1 for the stream qkv above). Harmless either way.

## Reference-script traps (fixed on typhon, DO NOT re-break)

* Synapse tensor memory is dim0-fastest: a dump region must be viewed
  `mem.reshape(cols, rows).T`, never `reshape(rows, cols)`.
* wo4's flattened-1024 order: `o.transpose(1, 2, 0).reshape(n, DIM)` (the
  batch_gemm slot order pairs dim e with slot h as e + 64*(m + 1024*h));
  `transpose(1, 0, 2)` mixes heads and produced the phantom "att err 0.36"
  that cost this session an hour (vit_bisect.py line patched on typhon).

## Verified

vit_bisect at NH=4 NW=4 (npad 64, n 16), device = the production `vision.py`
graph, fresh cache: blocks 0/1/2/4/8/16/32 → 3.9e-7 / 4.0e-4 / 4.0e-4 /
5.8e-4 / 1.3e-3 / 3.5e-3 / 1.2e-3, no NaN. Probe21 (one block, bound
inputs) att 1.86e-3; c4 head partials 1e-4–4e-4 per head; production-graph
dumps (~/vd.py): x0/h/qkv 7e-7, att/x1 2.1e-3, x2 2.2e-3; all 264 production
weight regions byte-equal host tensors, no region overlap (audit in vd.py).
NOT verified at any other grid size (see OPEN PROBLEM).

## Next steps (worker 3)

1. Fix the non-4x4 compile failure (OPEN PROBLEM above). Fastest lead: the
   12x12 failure is the generic `vit_smask` geometry (npad/128 vs 128-lane
   stores); the 6x9/3x5 failures show it's NOT only that — try removing the
   mask nodes (mask=none in sdpa) and recompile 6x9 to localize.
2. Server bring-up per story spec on typhon (deploy to
   ~/inference/wright-vision/ds4.1/ds4.1 per docs/deploy layout), then the
   four evidence items: non-stream 200 + sane answer, stream:true SSE,
   `scripts/check_server.py --image`, a Gaudi test in models/gaudi/tests/.
   The acceptance image grid is 6x9-ish (300x450) — step 1 gates everything.
3. LM side: vit_merge reads get_dim_size of a stream input — pass (H, T) as
   params if the server misbehaves with an image; also vit_zero_g, moe_route_vl
   span bias, set_media/check_plan, engram marker fill (all untested).
4. Delete debug kernels + glue entries; run local CI (ruff, pytest subset,
   cargo clippy/test on typhon); kill all servers; commit nothing (leave
   tree dirty per directive).

## Typhon processes left running

None. All probes/grid jobs exited; no wright servers were started. Grid
sweep output: /tmp/grid.log (all four grids — only 4x4 runs, others fail
compile). Caches: /tmp/vc*, /tmp/vcGRID, /tmp/vcG69, /tmp/vcG35.

## Typhon state

* Repo synced to mac tree; recipe cache dirs /tmp/vc* per probe; probes
  probe15-26, refcmp.py, dissect.py, vd.py (production graph + dumps audit;
  the dump hooks in vision.py were REMOVED after use — vd.py no longer
  runs as-is), vit_bisect.py (reference now correct: ravel layout, 1-2-0
  wo flatten).
* Run cmd: `cd ~/inference/wright-vision/ds4.1/repo && NH=4 NW=4
  RESIN_GAUDI_CACHE=/tmp/vcA PATH=$HOME/.local/bin:$PATH .venv/bin/python
  ~/vit_bisect.py 1 32`
* Checkpoint for probes: ~/models/DeepSeek-V4.1-Flash; server deploy uses
  ~/inference/models/DeepSeek-V4.1-Flash-1017.
* Kernels kept: vit_dump3/vit_dump4 are debug dumps — delete before commit.
* A bash process (PID from a previous session, PID 3739752) was left
  running by attempt 1; kill before/after server runs. All wright servers
  must be dead at handoff.
