# Story 04 verify 2: the vit_copy param fix is correct and deployed; a second
# writer into the aligner region still fails step 3 — FAIL, stopped per rule

Worker: story 04 fix + verify (task_a5aad9989718), typhon.lan, tree at a02a9ce
plus the three-file fix (vision.py, glue.cpp, vit_copy.c). Evidence:
`goals/vision-tower/evidence/story04/verify2/`. Boots used: 1 of the 2 this
task allowed. Server stopped after the run; all 8 cards at 768 MiB, no
processes. Nothing committed.

**Verdict: step 2 PASS, step 3 FAIL (same answer as rounds 1 and 2), so
steps 4-12 stop per the task rule (steps 4 and 5 were run as the witness).**
The fix this task implemented is proven correct and is definitely running;
the failure moved to a second, distinct defect: a node of the tower graph
writes ~400 region columns of the aligner's own intermediates BEFORE the
copy node runs. Story 04 stays open.

## 1. The fix (implemented as proposed in debug2, item 1)

- `vision.py`: the copy node passes `struct.pack("i", nl)` (per-program
  constant, comment explains the padded-maxSizes reason).
- `glue.cpp geom_vit_copy`: index space = `(5120/128) * nl` from
  `nodeParams` (pattern of `geom_param0`), never `sz()` — the key change.
- `vit_copy.c`: takes `int nl` (pattern of `vit_unfold`), skips `c0 >= nl`;
  index-space comment names the probe class (padded maxSizes on graph
  tensors).
- `vbase` kept unchanged, as instructed.

## 2. Checks before the boot

| Check | Result |
|---|---|
| `pytest tests/test_ds41_multimage_vision.py tests/test_ds41_draft_binds.py` | 14 passed (copy test now requires the param AND a `geom_vit_copy` that does not read `sz(`) |
| `ruff check .`, `ty check` | clean |
| `cargo clippy -p resin-gaudi` | clean (no Rust changed) |
| On-device proof (one card, no boot): telemetry build of vit_copy | kernel sees `base=0/6/64, nl=6, stop=10` — 240 cells at the right columns. The param path works end to end (`telemetry.log`). |
| The copy writes its cell ids when told to | exactly the 240 intended cells (`telemetry.log` cells_written, `trampler.log`) |

## 3. Boot (1 of 2): purge + full compile confirmed

- `scripts/purge-typhon-deploy.sh --list` then purge: cache 4K,
  `~/.cache/resin/gaudi` 30M → `.purged.20261119T054432Z`.
- Start 05:44:33 UTC, pid 324604, ready 06:06:02: **"352 compiled, 0 from the
  cache"** (`boot-lines.txt`, `serve.log.txt`). The changed kernels compiled
  (kernels phase 20 s, no recipe reuse anywhere).

## 4. Checklist results (requests identical to rounds 1/2, temp 0)

| Step | Result | Answer (verbatim) |
|---|---|---|
| 2 single image | PASS | "The background is **red** and the text shows **HELLO 42**." (`02-single-red.resp`) |
| 3 red+blue | **FAIL** | "Image 1: blue, HELLO 99\nImage 2: blue, HELLO 99" (`03-red-blue.resp`) |
| 4 blue+red (witness) | FAIL | "Image 1: red, HELLO 42\nImage 2: red, HELLO 42" (`04-blue-red.resp`) |
| 5 three images (witness) | FAIL | "Image 1: dark blue, ivia\nImage 2: dark blue, ivia\nImage 3: dark blue, INVOICE 7 TOTAL 148 PAGE 3" (`05-three.resp`) |

Steps 6-12 not sent (stop rule). `timings.txt`. The answers are byte-equal to
round 1's and round 2's, although the merge fix and the copy fix are both
now proven correct in isolation.

## 5. The witness: what the remaining defect is

One-card probes (`ws_alias_probe.py` + logs, `zero_launch_probe.py`,
`no_launch_control.py`), all on the FIXED tree:

1. Fill the region with a sentinel (1234.5 everywhere), upload base=6, launch
   the 6x9 tower once. Result: columns 0..5 hold the COPY's six a2 rows (the
   fix works, at the right base); columns **6..406** hold data from the
   launch's intermediates (min/max −316..0.8 — the same vectors at columns
   6 and 7, a2-like elsewhere); columns 407..1023 keep the sentinel. The
   12x18 grid tramples columns 0..889 — the span GROWS with the grid.
2. No-launch controls: compile+bind alone leaves the region untouched; a
   guard malloc before align is undisturbed. So the writer is a NODE of the
   tower graph, and its stores land in align's memory from the front of the
   region regardless of where align sits (`align allocated AFTER a compile`
   gives the identical 0..406 span).
3. Ordering: within the launch the COPY runs last (the sentinel survives at
   0..5 as the copy's data), so the merge sees the copy's rows — but a step
   with TWO images launches the tower twice, and the SECOND launch's
   pre-copy trampling overwrites the FIRST image's rows. That is exactly the
   server's "last image answers everywhere" signature, even with every
   mechanism from story 04's fix correct. For a SINGLE image the trampling
   touches rows ≥ nl (which that request never reads), which is why step 2
   keeps passing and story 02 never noticed.

**Conclusion for the next worker:** some node BEFORE the copy writes far
beyond its declared columns and its overflow lands on the align region —
prime suspect `vit_gelu`'s `geom_elem` (`is[0] = ceil(out dim0 / 128)`,
`is[1] = out dim1`) or the final aligner GEMM reading a padded geometry for
the (5120, nl) intermediate; the 12x18 span (890 columns for n=216 tokens)
says the overflow scales with the grid's VIT-token count, not nl. Start from
`zero_launch.log` and `ws_alias*.log`; the witness needs no server. The fix
will NOT be a recipe-cache change.

## 6. Audit (recorded, NOT fixed): geom_* that read INPUT maxSizes

From the dispatchers in glue.cpp, cross-checked against every rg_* node the
DS4.1 graphs create (this script ran from the dispatcher source; list
verified by hand for the vit_ kernels):

Tower-relevant (same padded-maxSizes class as vit_copy was):
- `vit_hsum` — `is[0] = sz(in0,0)/64; is[1] = sz(in0,1)`: input 0 is the
  batch_gemm output (a graph tensor); in the tower its dim1 is npad (64),
  so it is at the boundary of "padded == declared"; safe today BY THE
  64-padding rule only.
- `vit_smask64` — `is[0] = sz(in0, 1)`: the mask graph tensor, npad columns;
  same caveat.
- `vit_rope3`/`vit_vqkv` read the qkv GEMM output's dim1 (`sz(true,0,1)` is
  on an OUTPUT; the note says it "comes from input 0" — it reads the output
  tensor's padded geometry per the comment in geom_vit_rope3).
- `vit_merge`/`vit_unfold`/`vit_smask`/`vit_gelu`/`vit_swiglu32` read
  OUTPUT maxSizes; the same padding caveat applies whenever the output is a
  graph tensor (gelu on (5120, nl): if its maxSizes[1] is padded, geom_elem
  launches a 40 x npad grid — a candidate for the trampler above).

Outside the tower, `geom_*` reading INPUT (non-persistent operands
possible): `ds_cstate`, `ds_ix_qacc`, `ds_mk_add`, `ds_slot_p`, `ds_xact_pg`,
`ds_xg`, `eg_gather`, `ix_bgather`, `ix_cfix` (9 more; their operands are
persistent KV/token tables in the current graphs, which is why nothing else
is known broken). A follow-up story should make the rule explicit: a geom
may read maxSizes ONLY of a persistent tensor, else take the size from a
param.

## 7. Known issues recorded, unchanged by this task

- The `media_table` negative-`pos0` arithmetic question (debug2, item 4.4):
  still untested on cards; step 9 (chunk-split) never got sent in any round.
- The >1024-row / >32-image admission gap (round 1's report): unchanged.

## 8. State at hand-off

- Server stopped (serve-stop.sh); `hl-smi`: 8 x 768 MiB; no python, no wright
  processes. Boot 2 of the task's 2 NOT used (the rule: no second boot on a
  guess after a step 3 fail).
- Tree edits (uncommitted): the three fix files, this report,
  `evidence/story04/verify2/`. The story-file criteria and CHANGELOG are
  NOT updated: the card criteria did not pass. PROGRESS.md untouched.
- The fix should be KEPT (it is correct, proven, and removes one of the two
  defects). The story needs one more investigation + fix round.
