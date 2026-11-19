# Story 04 debug round 2: the defect is vit_copy's index space, not the cache

Worker: story04 debug round 2 (task_292566b648cf), typhon.lan, tree 30a9b43.
Evidence: `goals/vision-tower/evidence/story04/debug2/`. Boots used: 1 (of the
3 allowed), the purge discriminator (`boot2-lines.txt`: kernels built in
12.1 s; "352 graphs ... 0 from the cache"; ready after 20 min 08 s at
03:43:35 UTC). Server stopped afterwards; all 8 cards at 768 MiB, no process.

**Verdict: the code is NOT correct. The recipe cache is NOT the defect.** A
genuine full-compile boot (0 from the cache) still fails step 3: single image
PASS, red42+blue99 answers "blue, HELLO 99" twice (`02-single-red.resp`,
`03-red-blue.resp`, `timings-boot2.txt`). The device witness names the defect:

> **`rg_vit_copy_f32`'s index space comes out huge when its src is a graph
> intermediate. One tower launch writes ~all 1024 aligner-region columns
> (stores past dim 1 wrap to column 0), so every image's copy tramples every
> other image's rows, whatever the base says.** Story 04's `vbase` mechanism
> rides on top of this and cannot show effect.

## Step 1 — cache inventory and the key question (`step1-cache-inventory.md`)

- Three roots exist: the deploy's `RESIN_GAUDI_CACHE` (serve.sh →
  `$HERE/cache`), the default `~/.cache/resin/gaudi` (used when the env var
  is unset — every probe without it), and `~/.cache/resin/ds41-recipes`
  (dev tool only; the server never reads it). Round 1's boot used only the
  first, and `cache/` was NOT fresh — 1032 recipe files from Nov 18. That
  is where round 1's "340 from the cache" came from. No hidden fourth path;
  no persistent /tmp scratch (builds use per-process `TemporaryDirectory`).
- **Does a `.c` edit change the recipe key? YES.** `build.py` hashes each
  kernel's source bytes (with includes, flags, tpc-clang version) into
  `kernel_digests`; `Graph.identity()` folds in every custom kernel's
  digest; the recipe FILENAME is `{name}-{identity[:32]}`. On-disk proof:
  the deploy cache holds `ds41_vit_32_64_v2-1a07a39c…` (old kernel) and
  `ds41_vit_32_64_v2-89d6d4a1…` (current kernel) as separate files.
  `ArtifactCache` validates by content hash and never reads mtimes. A
  stale-key recipe replay is therefore not a mechanism this codebase has;
  "340 from the cache" hits were non-vision graphs. The claim is confirmed
  by round 1's native-dirs: the new identity appears in exactly one place.
- The purge discriminator was run next: old shared cache renamed to
  `~/.cache/resin/gaudi.old.1795058606`, and the boot given a fresh
  `RESIN_GAUDI_CACHE=/mnt/inference/wright-vision/ds4.1/cache04d2`. (The
  reusable purge script below came after this boot; it was then run for real
  against the whole host, `purge-run.txt`.) Boot: 352 compiled, 0 from the
  cache. Step 3 still failed.

## Steps 2-3 — the boot discriminator

Same requests as round 1. Step 2 PASS ("red ... HELLO 42", 272/18 tokens);
step 3 FAIL ("blue, HELLO 99" twice, 560/24 tokens). With 0 recipes and 0
kernel artifacts from cache: the defect lives in the current code and
kernels, not in a residual artifact.

## Step 4 — the device witness (no boots; one card; ~5 probe runs)

Probes are in this directory (`witness_probe.py`, `vbase_probe.py`,
`copy_shape_probe.py`, `src_kind_probe.py`); raw logs beside them. The
chain, in order:

1. **The merge is correct.** Hand-built merge graph, two groups (start 2 /
   start 12, both 2x3, bases 0 and 6) plus the marker: all 22 span columns
   hit their expected align rows — rows 6..8 and 9..11 (image 2's base 6)
   included. `witness.log` part B, "match".
2. **The media-table mechanism is right**: the merge reading correct bases
   in isolation shows the (start, h, w, base) + marker format works. A
   server-side all-zeros table remains a merge-side suspect, but the copy
   defect in item 5 already explains the server's answers without it.
3. **The vbase upload round-trips.** `d2h` reads back [64] after
   `h2d([64])`; it survives a launch unchanged (`vbase.log`).
4. **An isolated copy node honours the base** — with its src as a bound
   INPUT: bases 0, 5, 64 each write the source's columns at exactly
   [base, base+nl), both (1,) and (128,) vbase shapes, single or repeated
   launches (`copy_shape.log`, `copy_shape2.log`).
5. **The tower's copy writes 406+ region columns per launch — columns 0..
   ~406 regardless of the uploaded base** (`witness2.log`, `src_kind.log`:
   "tower base 0/6/64: 406 nonzero columns, first=[0..] last=[..406]"; a
   pattern-preserving pass wrote 996 distinct columns across 0..1023,
   non-contiguous; `vbase` on device read back [0], [6], [64] each time).
6. **The minimal split** (`src_kind.log` final block): the same
   `rg_vit_copy_f32` node with the same (5120, 6) declared src —

   | graph | src tensor | base 0 | base 6 | base 64 |
   |---|---|---|---|---|
   | tower (src = intermediate a2, 600-node graph) | intermediate | 406 cols at 0 | 406 cols at 0 | 406 cols at 0 |
   | clone (src = bound input (5120, 6)) | persistent input | 6 cols at 0 | 6 cols at 6 | 6 cols at 64 |

   **Index-space geometry, therefore:** `geom_vit_copy`
   (`synapse/native/glue.cpp:490-492`) sizes the space as
   `(5120/128) * maxSizes[1]` of the src input. Synapse reports a PADDED
   `maxSizes[1]` for the GEMM-produced intermediate (standing fact:
   "a custom node's index space comes from `geometry.maxSizes`"; "a
   128-lane store into a 64-wide dim 0 silently clamps"), and stores
   past dim 1 wrap modulo the region. One launch then rewrites the
   whole region; the value that survives in column j depends on base only
   modulo the wrap, which is exactly why every image answers "the last
   image" at the server, and why 996 ≠ 6 columns move when base changes.
   (A 2-node gemm→copy graph to shrink the case further failed
   `synGraphCompile` status=26 — the probe pattern needs the graph's norms;
   `src_kind2.log`. The 5-vs-600-node pair above stands on its own.)

The two-graph split is airtight: identical kernel, identical tensors, only
the src tensor's KIND differs. Whether `vbase` reaches the kernel inside the
tower can no longer be tested meaningfully — the wrap rewrites columns 0..5
on every launch regardless — but it does not matter: with the wrap gone the
clone shows base reaches fine.

## Why the server's answers looked like the OLD kernel

The old code copied every image's rows to 0 (last image wins). The new code
copies EVERY column on every launch, with column j ending up a wrapped,
base-shifted sample of the last launch's rows. At the merge's bases (0, 248)
both paths yield "image 2's content everywhere the merge looks". Pass 1's
signature was a red herring.

## Fix proposal (NOT implemented — for the next task)

1. **Size the copy from a param, not from the intermediate.** Each tower
   program already compiles per `(n_h, n_w)` and params fold into the
   recipe identity, so `vision.build_graph` can pass `n` (the vit-token
   count): `g.node("rg_vit_copy_f32", [a2, vbase], [align],
   struct.pack("i", n))`; `geom_vit_copy` takes the cell count from
   `HabanaKernelParams`' params (or a fixed (5120/128) * MAXN ceiling), and
   `vit_copy.c` skips `c0 >= n`. Same rule as `vit_unfold`, whose `n`
   already flows as a param (`vision.py` pack "iii" on unfold). No Rust, no
   maturin: glue.cpp and vit_copy.c live in the runtime-built
   `libresin_gaudi_tpc.so`; the glue/kernel digests already key every
   affected recipe. One purge boot + steps 2-12 confirms.
2. Keep `vbase` (the clone proves the per-launch tensor is the right
   channel once the index space is honest).
3. Standing hazard this exposed: any custom kernel whose glue reads
   `maxSizes` of a non-persistent operand may see padded values. An audit
   of `ap_for`/`geom_*` users of `sz(p, false, ...)` on intermediates is
   worth a story; `vit_copy` is the first known hit. A defensive general
   fix would be a Synapse query for DECLARED sizes in glue, if one exists.
4. Also still open (unchanged from round 1): the `media_table` negative
   `pos0` arithmetic in `crates/resin-gaudi/src/ds41/mod.rs` remains
   suspect-by-reading only, and the >1024-row truncation gap. Fix the
   index space first; then step 9 tests the chunk-boundary claim directly.

## Purge script (coordinator's added deliverable)

`scripts/purge-typhon-deploy.sh` (+ `tests/test_purge_typhon_deploy_script.py`,
3 passed, hardware-free; documented in `docs/scripts.md`). Discovers targets
from the code (all three resin cache roots, Synapse logs, stale pid; proved
there is no persistent /tmp scratch); `--list` prints the manifest; purge
renames each to `<path>.purged.<UTC-stamp>` and refuses when a `bin/wright`
process or an hl-smi card holder exists. The discriminator boot above was
purged BY HAND (`mv ~/.cache/resin/gaudi …`, fresh `cache04d2/`) because the
script did not exist yet; the script was then written and proven on typhon —
`purge-list.txt` (the manifest, 04:35 UTC) and `purge-run.txt` (the purge,
which moved `cache/`, `logs/`, `~/.cache/resin/gaudi` and
`~/.cache/resin/ds41-recipes` to `.purged.20261119T043628Z`). Use it before
every future test boot so "from the cache" claims are checkable. Nothing
committed. Card state at hand-off: 8 x 768 MiB, no processes.
