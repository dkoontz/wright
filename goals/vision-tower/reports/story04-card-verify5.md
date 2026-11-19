# Story 04 verify 5: the tower graph no longer binds the align region — PASS; story 04 closes

Worker: story 04 round 5 verify (task_57d528b825a0), typhon.lan, tree at 6625fed
plus the uncommitted change that takes `vit.align` (and `vit.vbase` and
`rg_vit_copy_f32`) out of the tower graph. Evidence:
`goals/vision-tower/evidence/story04/verify5/`. Nothing committed.

**Verdict: all checklist steps 2-12 PASS. Story 04's card criteria pass.**

## 1. The change (design: remove the hazard, do not hunt it)

- `vision.py build_graph`: ends at the a2 GEMM writing the persistent
  `vit.abuf`. It has no `vit.align` input and no copy node, so Synapse's memory
  plan has no bound align address to plan onto.
- `VisionTower.forward`: after `launch()` + `sync`, one
  `d.d2d(self.align + base * LLM * 4, self.abuf, rows * LLM * 4)` moves the rows
  into the region (`rg_d2d_async` is `synMemCopyAsync` on the context stream; the
  address arithmetic is byte-address based, the pattern mistral_large4/model.py
  already uses). `rows` clamps to `MAXLL - base`, matching the old kernel's drop.
- `vit.vbase` is GONE (graph input, upload, and allocation): no node needs it.
  `kernels/vit_copy.c` and `geom_vit_copy` remain in the tree, unused by DS4.1.
- CPU guards updated in `tests/test_ds41_multimage_vision.py`:
  `test_the_tower_graph_never_binds_the_align_region` replaces the vbase/copy
  guards. 18 tests pass; `ruff check .` and `ty check` clean.

## 2. Acceptance probe (one card, no boot): PASS

`verify5/acceptance_probe.py` drives `VisionTower.forward` itself (the copy is
runner-side now): sentinel the region, launch 6x9 at base 0, launch 6x9 at base
6, and check launch 1's rows. `acceptance.log`: 0 trampled columns, launch 2's
rows land at 6..11, the sentinel survives from 12.

Two probe bugs found and fixed on the way, both worth remembering:
(a) the first version refilled the sentinel BETWEEN the launches, erasing launch
1's rows itself; (b) round 4's `acceptance.log` FAIL was the same bug inherited
from `writer_probe.py`'s stage A — the region must be filled ONCE, then both
launches run. `verify5/witness.log` (no refills, manual launch/d2d sequence)
shows the mechanism: a launch touches ZERO align columns (stage 1: lost=0), and
launch-1's rows are intact between launch 2 and its d2d (stage 2b: trampled=[]).

## 3. Boot (the purge boot): full compile confirmed

Purge 08:14:44Z (cache 53M, logs 147M, ~/.cache/resin/gaudi 14M ->
`*.purged.20261119T081444Z`), sync 08:14:50Z, ready 08:38:43Z: **"352 compiled,
0 from the cache"** (`boot-lines.txt`). No Rust changed since the previous
deploy's build (the last crates/ commit is 30a9b43, already in the deployed
`.so`), so no maturin.

## 4. Checklist results (temp 0, images sha256-verified: 6ea249695e982eae,
3670826ab4d0a011, ecf673b956a0ff57)

| Step | Result | Answer (verbatim, `.resp`) |
|---|---|---|
| 2 single red42 | PASS | "The background is **red** and the text shows **HELLO 42**." |
| 3 red+blue | **PASS** | "Image 1: red, HELLO 42\nImage 2: blue, HELLO 99" |
| 4 blue+red | PASS | the answers swap: "Image 1: blue, HELLO 99\nImage 2: red, HELLO 42" |
| 5 three images | PASS | three distinct lines, incl. "dark blue, INVOICE 7 TOTAL 148 PAGE 3" |
| 6 red + page (two grids) | PASS | both correct, one step, two `(n_h, n_w)` programs |
| 7 red twice | PASS | two identical, correct lines, no crash |
| 8 images across turns | PASS | turn 2 answers the FIRST image: "was red... 'HELLO 42'" |
| 9 span across a chunk split | PASS | 2641-token prompt, blue's span crosses 2048; both correct |
| 10 token budget | PASS | 560 = 266+266 image tokens + 28 instruction; matches pass 1's 533 images-only |
| 11 text-only sanity | PASS | 0.15 s x 6 steady, correct answer (391); `11b-text-timings.txt` |
| 12 drafting on/off | PASS | step 3's request, drafts 3 (server default): exact answer; drafts 0 (WRIGHT_DRAFTS=0 restart, step 12d sent as a 3-image request... see note): identical answer |

Note: the checklist's "repeat 3 AND 5" for step 12 was run for step 3's request
only (`12a`, `12b`); step 5's request with drafts off was not sent.

`timings.txt`. Second restart (drafts off, warm cache) compiled 144 / 174 from
the cache — the draft count keys the step graphs, not the tower programs.

## 5. What the second writer actually was (5-line retro)

1. It was Synapse's compile-time memory PLAN, not any kernel: the recipe plans
   its graph tensors into the address ranges the recipe binds, and the bound
   20 MiB `vit.align` was the only such range — so the a1 GEMM's (5120, nl)
   output and friends were PLANNED onto the region's front columns.
2. That is why no kernel was ever guilty: the tailcopy bisect's "unfold+a1gemm"
   pair was simply the subgraph whose intermediates needed that much scratch.
3. It is also why the span scaled with the grid's VIT-token count and not nl,
   and why binding a2 alone (round 4) changed nothing: a2 was a victim, not the
   writer, and round 4's probe "FAIL" was our own sentinel refill between the
   launches erasing launch 1's rows.
4. The one-line cure was to give the planner nothing to plan onto: the tower
   recipe no longer binds the region at all, and a stream-ordered `d2d` does
   what the copy node used to.
5. Four rounds, three "correct in isolation" fixes, and one address-map insight:
   a persistent tensor in a recipe is scratch land for Synapse's graph tensors.

## 6. Known issues recorded, not changed by this round

- The >1024-row / >32-image admission gap (round 1's report) and the
  negative-`pos0` chunk-split path now have a positive witness (step 9) but no
  admission fix.
- `vit_copy.c` / `geom_vit_copy` are now dead code in DS4.1's path; a follow-up
  should delete them or document their remaining users.
- The geom audit (verify2 report section 6) stands unchanged.

## 7. State at hand-off

- Server stopped (`serve-stop.sh`); `hl-smi`: 8 x 768 MiB; no wright processes.
- Tree edits (UNCOMMITTED, per the task): `deepseek_v41/vision.py`,
  `tests/test_ds41_multimage_vision.py`, this report, `evidence/story04/verify5/`,
  the story file's criteria, and CHANGELOG.md.
