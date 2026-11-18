# Story 2 (one image, one question) — attempt 4

Worker 4 (pi). Started from WIP commit eb24ed9 (tree clean). Live handoff
file; read attempt-3 handoff, the synthesis entry, and "Rules learned" in
PROGRESS.md first.

## Plan (from the attempt-3 handoff + coordinator message)

1. Localize the ~0.15 one-block error with device dumps vs the checkpoint's
   torch reference (`inference/vision.py`). Dump between nodes inside one
   block: rope3 outputs, sdpa out, wo4 batch_gemm, vit_hsum, swiglu32,
   aligner chain.
2. Fix it; re-verify with vit_bisect-style numbers on a FRESH cache.
3. Run `models/gaudi/tests/test_ds41_vision.py` on typhon.
4. Server bring-up on 8 cards; capture the four evidence items (curl, SSE,
   check_server --image, Gaudi test).
5. Cleanup: sync-typhon.sh -> scripts/ + docs/scripts.md line,
   MODIFICATIONS.md, CHANGELOG decision, local CI subset, kill servers.

## Status log

- (init) Read AGENTS.md, story 02, PROGRESS synthesis, attempt-3 handoff,
  docs/deepseek-vision-build.md. typhon reachable; cards idle baseline
  (768 MiB); one python pid noted (3931471) — check ownership.

## Finding 1: the block error is localized to vit_rope3 / vit_vqkv head slots h >= 1

Dump probe `~/vd4.py` on typhon (production graph, `V.BLOCKS=1`, NH/NW env,
default 8x8 so n = npad = 64, no padding, mask all-visible):

- Dumps: x0, h1, qkv, att, x1, h2, mlp, u, mout, x2 (f32 via `rg_vit_dump_f32`),
  c4 (via reshape to (1024, npad*16)), raw sdpa o4 (reshape to (1024, npad)),
  and the bf16 tq/tk/tv via a TEMP probe kernel `kernels/vit_dumpb.c`
  (+ `geom_vit_dumpb` in typhon's glue.cpp). The kernel + glue entry exist
  ONLY in the typhon deploy repo, not in the mac tree; delete at cleanup.
- Results (8x8, random patches seed 3): x0 7.7e-7, h1 5.4e-7, qkv 4.3e-6 —
  exact. att 0.53, then everything downstream 0.2-0.6. Raw sdpa out o4:
  head 0 exact (3e-4 = bf16 noise), heads 1..15 wrong (max 1.13 at head 12).
- `~/sdpa_test.py`: sdpa alone, q/k/v uploaded in the exact layout
  linear(d,t,h) = d + 64*(t + 64h), all-zero mask -> ALL heads correct
  (<= 8.5e-3 bf16 noise). sdpa is used correctly.
- tq/tk/tv dumps: head 0 correct (tq/tk 0.008, tv 3e-5), heads 1..15 WRONG.
  Both rope3 and vqkv (which has no rope at all) are wrong for h >= 1.
  => the bug is the head-slot addressing in vit_rope3.c / vit_vqkv.c (or the
  64-lane transposed load `v_f32_ld_tnsr_b` at dim0 offset 64*h, h >= 1).
  The kernels' address math LOOKS right on paper (write slot 128*(t +
  (npad/2)*h) = d + 64t + 4096h), so suspect a TPC load/store alignment or
  index-space (geometry is [16, npad/2]) problem.
- Smear analysis (which ref head each got head matches) inconclusive so far.

## Rules learned (this attempt)

- Host-side view of a dump region: element (i, j) (i = dim0) is at flat
  i + X*j, so token-major = f.reshape(Y, X) (NOT reshape(X, Y).T).
- sdpa o4 (64, npad, 16, 1) flat memory is f.reshape(HEADS, npad, 64)[h, t, d]
  (address d + 64t + 4096h). "i = d + 64h as a (1024, npad) matrix" is WRONG.
- c4 (1024, npad, 16) -> region (1024, npad*16): f.reshape(16, npad, 1024)[h, t, i].
- `vit_bisect.py`'s o/wo flatten pair (o.transpose(1,2,0) with
  wo4.transpose(1,2,0)) is self-consistent and correct.

## typhon state (update)

- Deploy repo edited on typhon ONLY: added kernels/vit_dumpb.c, glue.cpp
  geometry entry (TEMP probe). Mac tree untouched except this report.
- Probes: ~/vd4.py (dump bisect), ~/sdpa_test.py. Caches /tmp/v4[a-e].
- No servers running. Cards idle.

## Next step

- Minimal probe: qkv stream (3072, 64) -> one rope3 node -> dumpb, h map check;
  and try (a) a 128-aligned load variant of rope3/vqkv (load two 64-blocks
  from a 128-aligned vector, shuffle), (b) moving the h loop into the store
  index only. Fix goes into kernels/vit_rope3.c + vit_vqkv.c; re-run vd4.py,
  then vit_bisect-style 32-block numbers, then the four evidence items.

## Finding 2 (ROOT CAUSE): rg_vit_rope3 / rg_vit_vqkv index-space skips cells

`~/cover_probe.py NPAD...` (patterned vqkv, coverage check; kernel restored
clean after) — cells the kernel never processes, ALL npad:

  npad= 64: per-slot written: [64,0,0,0,0,64,52,64,64,64,42,42,42,42,42]
  npad=128: [0,0,0,0,0,128,124,124,124,124,84,80,80,80,80]
  npad=192: [0,0,0,0,0,128,...(h6..15 = 128/128)]
  npad=256: [0,0,0,0,0,256,254,254,254,254,252,252,252,252]

(slot 0 fine at every npad.) The geometry is rank 2 [16, npad/2]; synapse
splits the flattened index space across ~74 TPC members (8x10, a few idle),
and when a member's flat chunk END lands exactly at a dim0-column edge,
decode gives end[0]=0 < off[0] and the kernel's rectangular loop
`for h=off[0]..end[0]  for t=off[1]..end[1]` never runs for that member —
those cells are lost. Everything else duplicates harmlessly. That predicts
exactly: head rows 1..5 lost at every npad tried (chunk ~6.9..35 vs column
16/... wraps) and ~74 members seen running when instrumented (dbg stores:
74-75 distinct windows; per-member off/end READS misbehaved, don't chase).

Implication: ANY rank-2 geometry whose total cells / 74 does not tile the
column length can lose cells; kernels whose chunk >= column length merely
OVERCOVER (benign, duplicate identical writes) — this is why LM rank-2
geometries ([40, T=2048] etc.) run clean in production and why vit_dump/
dumpb ([8, 512], [8, n]) survived. Fix = rank-1 flat index space with the
kernel decoding (h, t) = (u / nhalf, u % nhalf); do it for vit_rope3 AND
vit_vqkv. CHECK vit_hsum ([16, npad]) and vit_smask ([(npad+127)/128, npad])
for the same pattern later (npad=1152: hsum 18432 cells / 74 = 249.1 —
chunk > column 16 -> overcover-only; still verify on the acceptance grid).

Instrumentation notes (dead ends, do not repeat):
- off/end dbg stores inside a production-style graph reported off=end=0
  even while cells ran. Do not chase; coverage-pattern probing works.
- dbg/pattern probe: an unused OUTPUT lets the compiler DCE the kernel —
  always dump the output in probes.
- probe graphs upload with dim0-fastest bytes: host matrix (Y, X) C-order
  == device (X, Y).

## Immediate next steps

1. Rewrite vit_rope3/vit_vqkv to rank-1 [16 * npad/2] in kernels + glue
   (geom_vit_rope3: is[0] = 16 * (sz(in qkv, dim1)/2), rank 1). Re-run
   cover_probe (expect FULL at all npad), vd4.py (expect all stages <= 5e-3
   at 8x8), then vit_bisect 1/32 blocks (fresh cache), 6x9 too.
2. Delete debug kernels + dbg glue edits when done (vit_dumpb.c etc.).
3. Gaudi test (fix the shard-2 image_* read in the test first!), server,
   evidence, cleanup, as before.

## Finding 3: FIX LANDED and verified at node level

vit_rope3.c / vit_vqkv.c now use a rank-1 flat index space (geom
is[0] = 16 * npad/2, kernel decodes h = u / nhalf, t = u % nhalf);
vit_hsum converted too (params (H, npad), geom (M/64)*n rank 1). Files: the
two kernels, vit_hsum.c, glue.cpp (geom_vit_rope3, geom_vit_hsum),
vision.py (hsum node params). cover_probe: FULL coverage at npad 64..256.
vd4.py 8x8, one block: x0 7.7e-7, h1 5.4e-7, qkv 4.3e-6, o 6.0e-3, c4
1.6e-3, att 2.1e-3, x1 2.1e-3, h2 1.1e-3, mlp 3.4e-3, u 4.6e-3, mout 2.0e-3,
x2 2.1e-3, tq/tk <= 0.029 (bf16 ulp on |q|~5), tv 4.9e-4. All bf16 noise.

NOT YET DONE: multi-block check (vit_bisect 1..32, fresh cache), 6x9 grid,
the pytest, server evidence, cleanup (vit_dumpb.c + typhon-only glue edits
are still on typhon; mac tree is clean of probes).

## Freeze report for worker 5 (coordinator call, ~73% context)

### The one-block 15% error: SOLVED. Status: tower numerics are production-good.

Root cause was the rank-2 index space of rg_vit_rope3/rg_vit_vqkv (see
Findings 2 and 3 above). Fixed, synced to typhon, verified:

- vit_bisect.py 8x8 (npad 64, no mask action), fresh cache:
  blocks 0/1/2/4/8/16/32 = 6.1e-7 / 3.2e-4 / 3.9e-4 / 6.6e-4 / 1.1e-3 /
  2.7e-3 / 2.3e-3, no NaN.
- vit_bisect.py 6x9 (n=54, npad 64, mask hides 10 padding columns), fresh
  cache: 0/1/16/32 = 4.8e-7 / 4.5e-4 / 1.3e-2 / 4.5e-3, no NaN.
- vd4.py per-node dump 8x8 one block: every stage at bf16 noise (see
  Finding 3).

### Files changed in the mac tree since eb24ed9 (uncommitted)

- kernels/vit_rope3.c, kernels/vit_vqkv.c: rank-1 flat index space, kernel
  decodes (h, t) = (u / nhalf, u % nhalf). Comments explain the hazard.
- kernels/vit_hsum.c: rank-1 too; node params now (H, npad).
- synapse/native/glue.cpp: geom_vit_rope3 -> is[0] = 16 * (sz(in, dim1)/2),
  rank 1; geom_vit_hsum -> is[0] = (sz(out,0)/64) * sz(out,1), rank 1.
- deepseek_v41/vision.py: hsum node params struct.pack("ii", HEADS, npad).
- models/gaudi/tests/test_ds41_vision.py: _weights() reads shards 1 AND 2
  (image_start/newline/end are in shard 2), @functools.cache on _weights.
- goals/vision-tower/reports/story02-attempt4.md: this file.
- NOT changed: deploy/models.py (media=True already set, verified line 296),
  Rust (unchanged since eb24ed9; the deploy .so is still valid), PROGRESS.md.

### Open items, in order (for worker 5)

1. The Gaudi test fails on two TEST bugs (not numerics):
   a) fixture teardown calls `opened.destroy()` — Device has no destroy
      method (check runtime.py for the right close call; other Gaudi tests
      show the idiom).
   b) `_Args` needs `dim = 5120` (vref.Aligner reads args.dim).
   Then it should reach the real compare; expect err < 0.02 (tower is good;
   do NOT trust a 0.1x failure without re-running vd4.py first).
   Log of the failed run: /tmp/v4test.log on typhon.
2. Server bring-up on 8 cards (serve.sh / serve-stop.sh exist in
   ~/inference/wright-vision/ds4.1), then the four evidence items:
   curl non-stream (make a "HELLO 42" red-square PNG), curl stream:true
   (SSE ends [DONE]), scripts/check_server.py URL --image, test pass.
   No Rust rebuild needed; rsync is enough (glue+kernels build at runtime,
   keyed by digest).
3. Cleanup before story commit: delete kernels/vit_dumpb.c (typhon deploy
   repo ONLY, mac tree is clean) + the geom_vit_dumpb glue entry (typhon
   glue gets overwritten by sync anyway — just re-run sync-typhon.sh);
   move sync-typhon.sh -> scripts/ + a docs/scripts.md line; MODIFICATIONS.md
   for upstream files touched in this story (crates/resin-gaudi/src/ds41/
   mod.rs, crates/resin-py/src/gaudi*.rs, deploy/models.py); CHANGELOG per
   release convention. Local CI subset (pytest subset, ruff, ty); cargo
   clippy/test on typhon (Linux) since mac cannot build resin-py.
4. Rank-2 index-space hazard for the OTHER vit kernels (do after evidence):
   vit_smask [(npad+127)/128, npad] and vit_unfold [72, nl] — at acceptance
   grid sizes chunk >= column so they OVERCOVER only (benign), but at tiny
   align grids (nl=1..4, npad<=128) they can skip cells. Same rank-1
   conversion pattern if any small-grid test misbehaves. THIS IS A GENERAL
    TPC RULE: a rank-2 custom-kernel index space can lose cells when
    cells/74 < its dim0 column length; LM geoms escape by overcover.

### typhon state at freeze

- NO servers, NO long jobs running (the pytest exited; cards idle). PIDs
  mentioned in old reports are dead.
- Deploy ~/inference/wright-vision/ds4.1/repo = mac tree (synced), PLUS two
  typhon-only probe artifacts: kernels/vit_dumpb.c (still NEEDED by vd4.py;
  harmless otherwise) and no glue edits (sync overwrote them; dumpb keeps
  working via the vit_dump geometry prefix).
- Probes in ~: vd4.py (dump bisect, NH/NW env), cover_probe.py (vqkv
  coverage), vit_bisect.py (multi-block), sdpa_test.py, vqkv_probe.py
  (dbg-instrumented; obsolete), + old pb*/probe*. Caches /tmp/v4*, /tmp/vc*,
  /tmp/v3* — all suspect for reuse; use fresh per run.
- ~/vit_vqkv.c.bak = the PRE-FIX kernel; do NOT copy it over the current
  kernels/vit_vqkv.c (deploy repo kernel is already restored+fixed).

### Smallest repro of the (now fixed) bug

`RESIN_GAUDI_CACHE=$(mktemp -d) ~/cover_probe.py 64` on typhon with the
pre-fix kernels: slots 1..5 of the vqkv operand never written. With the
fix: FULL.
