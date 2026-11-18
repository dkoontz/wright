# Vision tower work log

In-progress work on goals/vision-tower, newest first, each entry naming its author. Raw
reports live in `reports/`. A synthesis entry collapses them when more than two pile up.

## 2026-11-19 — Story 04 fixed in code; card verification pending deploy (worker 12 + coordinator)

Worker 12 (dispatch ctx_88d59a8905ae) fixed all three story-04 sites; report
`reports/story04-multimage-fix.md`. The mechanism for a per-launch value: node params are
hashed into the recipe cache key and `rg_launch` takes no arguments, so a persistent
(1,) i32 staging tensor (`vit.vbase`, h2d'd before each launch) is the only way to tell
the kernel its destination row without bloating the compile cache. The step media table
grew from 4 words to `VMETA_WORDS = 132` (32 (start,H,W,base) groups + a (0,-1,0,0) end
marker); the Rust fill (`media_table()` in ds41/mod.rs) lists every image whose span
reaches the step, and `vit_merge.c` scans the groups and stops at the marker — a text or
draft step reads one word, so story 10's speed path is untouched. check_plan's dead
`images > 1` refusal is removed (it counted slots, not images). Beyond 32 images or 1024
stacked region rows, extra images merge from raw marker embeddings: clamped, not raised,
because a post-accept raise kills the server (story 14). A cap at admission is a known
gap, unowned.

Coordinator re-ran the checks on the mac: `cargo clippy -p resin-gaudi` clean, `cargo
test -p resin-gaudi` 47 passed, pytest 14 passed (the 10 new story-04 guards fail
pre-fix), ruff clean, ty clean. `resin-py` cannot compile on macOS (Linux-only cfgs), so
workspace-wide clippy was not run; that was already true pre-change.

Deploy note: BOTH crates changed, so the typhon deploy needs the maturin rebuild
(`cd repo && .venv/bin/maturin develop --uv`) after rsync, or the bug reproduces. The
report carries a 14-step card checklist; steps 1-8 are the core, 9-14 are the edges.
The deploy directory on typhon IS the live server, so card verification needs the
server exclusively (~20 min restart). Paused for the user to clear the traffic.

## 2026-11-19 — Story 04 scope: three sites, not one; server-kill hazard (coordinator)

Worker 10's map report (`reports/story-validation-map.md`, commit `e323a6e`) arrived late
and independently confirms the `vit_copy` row-0 bug and adds two sites story 04 needs:
the vmeta fill and `vit_merge.c` merge ONE image per step (ds41/mod.rs:825-847, the
`break 'image` at the first overlapping span), and `check_plan` (gaudi_ds41.rs:795-808)
counts media SLOTS not images, so its multi-image refusal is dead code — that is why pass
1 got a silent wrong answer, not an error.

Hazard found in the same read, outside any story today: a runner error raised AFTER the
Engine accepts a request is `Error::rejected`, which propagates out of `engine.step` and
ends the inference actor — the whole server dies (lib.rs:1448, runner.rs:203-211,
engine.rs:1129-1140, http.rs:856-870). Admission-time refusals are fine (HTTP 400).
Coordinator verified all four links in source. Surface to the user; no story owns it.

Guidance sent to worker 12 (msg_58dc84bbbeb8): fix all three sites, keep the refusal out
of the post-accept path, note whether a Rust rebuild lands on the deploy checklist.

## 2026-11-19 — Validation pass 1 results; story 04 needs a change (coordinator)

Worker 11 (dispatch ctx_335a60a7b67e) verified stories 03-09, 11, 12 against the live
server with 21 sequential requests, no restart. Report `reports/validation-pass1.md`,
evidence `evidence/validation-pass1/`, commit `0cc7c40`. Verdicts: 03 PASS, 04 FAIL,
05 PASS, 06 PASS, 07 PARTIAL (needs story 11's counter to prove reuse), 08 not runnable
on this server (code path verified), 09 PASS, 11 FAIL (no vision metric exists), 12 draft
collected, nothing published. Each story file now carries its result.

Story 04 is the first story that needs a change to wright, as expected. The user was
shown the failure and the one-line root cause (`rg_vit_copy_f32` writes aligner row 0 for
every image; `Vision.meta` expects stacked rows), and approved: fix now, PAUSE before
deploying to the cards.

Worker 12 (dispatch ctx_88d59a8905ae, kept open) writes the story 04 fix, card-free only:
per-image destination offset for the aligner copy, a CPU regression guard, no ssh, no
requests to 8083, no commits. Report target `reports/story04-multimage-fix.md`. Rust
rebuilt? noted there; decide the deploy (rsync + maybe maturin + a restart that needs the
server exclusively) after it reports.

The live server (ctx 262144, drafts 3) keeps serving other traffic throughout. Worker 10
(the code map) failed three times with no output; closed, not retried — worker 11's report
and coordinator code reads cover its scope.

Still to schedule, in order after the story 04 fix verifies on cards: story 11 (metric
emit, a small change), story 07 re-measure, story 13 (boot matrix + fail-fast preflight,
needs the server exclusively), story 10 (text-only speed, needs the server exclusively),
story 12 publication (ask the user where), story 08 live check (needs a text-only preset
somewhere).

## 2026-11-19 — Stories 03-13: validation phase starts (coordinator)

Story 02 is confirmed working by the user (the server answered the content of a live input
image). The rest of the backlog is expected to be validation, not implementation. Rule for
this phase: proceed story by story; stop and surface to the user the first story that needs
a change to wright.

Server state on typhon: the vision build is LIVE at `http://127.0.0.1:8083`, alias
`ds41-vision`, ctx 262144, `--spec-draft-n-max 3`, pid from `serve.pid`, up since the
attempt-7 verification. It serves other people's traffic. Any story that needs the server
exclusively (a restart with different flags, or a throughput test) pauses for the user to
stop the other workloads first.

Workers dispatched:
- Worker 10 (dispatch ctx_b604a881caa1) maps the code, no cards, no requests: writes
  `reports/story-validation-map.md` with a per-story verdict of VERIFY-ONLY vs NEEDS-CHANGE,
  the file/function that would change, and the cheapest live check. Answers up front: how
  image tokens reach the context limit (06), whether image work is keyed by content and
  reused (07), which metrics expose vision work (11), which story-13 criteria need an
  exclusive server vs a code change, and today's error text for bad media (03, 08).
- Worker 11 (dispatch ctx_335a60a7b67e) verifies 03, 04, 05, 06, 07, 08, 09, 11, 12 against
  the live server under a strict traffic budget (~25 sequential requests, no benchmarks, no
  restart). Evidence to `evidence/validation-pass1/`, report to `reports/validation-pass1.md`.

Nothing is committed from either worker until the coordinator reads their reports.

## 2026-11-18 — Story #2 fix: the draft program binds the media table (coordinator)

Fix: `DeepSeekV41Gaudi._embed_names(s, head)` in
`models/gaudi/resin_models_gaudi/deepseek_v41/model.py`. `_program` and
`_draft_program` both take the embedding op's binds from it, so the vision step table
`vit.vmeta` cannot bind in one program and go missing in the other. Worker 7
(dispatch ctx_b389a414957f) made the change, +11/-13. Report:
`reports/spec-draft-vmeta.md`.

Audit of the other draft ops: `embed_graph` (`layers.py:239`) is the only language-model
graph with a `vit.*` input. `dsp_ffn` builds `rg_moe_route_vl_f32` (`layers.py:537`) and
does bind `tok`, because `d_draft` is `replace(self.d, ...)` and keeps `vision`. `dsp_attn`,
`head` and `markov` read no `vit.*` and no `tok`. `inject` is target-only.

Guard: `tests/test_ds41_draft_binds.py`, four CPU-only checks that read the two modules'
source. Two of the four fail against the pre-fix code, so the guard bites. A per-launch
check is the wrong shape: `_op` binds by name once, and an unused extra name is harmless.

Not a defect, checked twice: a draft step cannot read a stale `vit.vmeta`. `_Tables`
lays the table out in `add` order, so `vit.vmeta` sits inside a zeroed range; `fill`
zeroes those ranges (`ds41/mod.rs:273-275`) and then writes all 8 words
(`ds41/mod.rs:841-846`); `fill_draft` zeroes the whole host image (`mod.rs:911`) before an
`nbytes` upload. The merge node needs `h > 0` and `wd > 0` before it merges, so a draft step
copies x to out. A device address such as `0x13200` is the table base `0x13000` plus the
offset, not the offset.

Fail-fast study: `reports/failfast-startup-checks.md` (worker 8, dispatch
ctx_7d7fce92f7c4, code reading only, no card runs). It lists 35 startup failure points; a
preflight can prove 20 fully and 5 partly. It measures nothing, so it has no boot matrix.
Two useful lines: `-c` is checked against nothing (`serving.py:318-322` type only;
`validate_gaudi_options` never receives `context_length`, `models.py:839-893`), and the
`vit.vmeta` class of error is provable with no card. It recommends a new story 13, "Vision
with drafting on", as the owner of the boot matrix, because story 10 is a stub about speed
and a drafts-0 run never builds a draft program. Story 13 now exists; it owns that matrix.

Corrections to what the coordinator reported mid-flight. Two claims were wrong and came
from no worker: a second defect where `_fill` leaves a stale `vit.vmeta` (does not exist,
see the paragraph above), and a 35-point measured boot matrix with named error strings
(never measured). Read this entry and the two reports, not the chat.

Verification: worker 9 (dispatch ctx_5491876fad4c) runs the 8-card server at ctx 262144
with drafts 3 — boot, text request, image request, repeat image, streaming,
`check_server.py --image` — with a fresh `RESIN_GAUDI_CACHE`. Evidence goes to
`evidence/story02-v7-drafts/`, report to `reports/story02-attempt7.md`.

## 2026-11-18 — Story #2 regression: DSpark drafting crashes the vision build (coordinator)

The operator changed `~/inference/wright-vision/ds4.1/serve.sh` and restarted. The server
loaded all weights, compiled the graphs, then rank 3 died: `ValueError:
ds41_embed_T8_g8: unbound vit.vmeta` (`model.py:952`, called from `_draft_program`,
`model.py:1251`).

Config diff (`serve.sh.bak` to `serve.sh`): port 8093 to 8083, host 127.0.0.1 to 0.0.0.0,
`WRIGHT_CTX` 131072 to 262144, `WRIGHT_DRAFTS` 0 to 3. Only the draft count caused this
crash. `--spec-draft-n-max 3` is a legal value for this model (0 to 5; the preset default
is 0). No typo, no missing field.

Root cause: a story 02 gap, not a config error. `embed_graph` (`layers.py:239`) adds
`vit.align`, `vit.delims` and `vit.vmeta` to the embed recipe of every shape when
`dims.vision` is set. `_op` resolves `vit.align` and `vit.delims` from the weight and
constant tables. `vit.vmeta` lives in the per-shape step table, so only an explicit names
entry can reach it. `_program` (`model.py:981`) passes it; `_draft_program`
(`model.py:1251`) does not. The draft program exists only when
`runner.speculative_tokens > 0` (`native.py:61`), and every story 02 run used drafts 0, so
no vision build ever built a draft program. Commit `bf3210c` does not touch `model.py`.

No coming story fixes it. Story 10 (text-only speed holds) runs DSpark on a vision build,
so it hits the same crash and cannot start before this fix. Draft verification with an
image is a new case; add it to story 02's criteria.

The bind is the whole fix, because a draft step must not merge. `fill_draft`
(`ds41/mod.rs:910`) zeroes the whole host table image before it writes its own tables, and
`vit_merge.c:34` needs `h > 0` and `wd > 0` before `span` is non-zero, so the node copies x
to out. `fill` cannot leave a stale vmeta either: `model.py:284-293` puts `vit.vmeta` in
the first zero range, `ds41/mod.rs:273-275` zeroes it, and `ds41/mod.rs:841-846` writes all
8 words every time.

Workers: ctx_b389a414957f binds `vit.vmeta` in the draft program, shares one embed bind
builder between the two programs, and adds a guard. ctx_7d7fce92f7c8 studies the startup
order and reports what can move before the weight load. A third worker verifies on the
cards after the first lands.

## 2026-11-18 — Story #2 DONE: one image, one question (coordinator)

Worker 6 (dispatch ctx_15a72e114c79) finished the story; this commit
lands it. Report: `reports/story02-attempt6.md`. Evidence (verified by the
coordinator): `evidence/story02-v6/` — non-stream 200 answering "HELLO 42"
with finish_reason stop; SSE ending [DONE]; `check_server.py --image`
passed with a correct image description; the Gaudi test green; `/v1/models`
reports `supports_vision: true`. Final fixes since `5b28e03`:
`rg_vit_merge_f32` rank-1 conversion (plus vit_unfold/vit_smask/vit_copy
of the same index-space class), `vit.delims` layout mismatch (now an
(LLM,3) F32 tensor end to end), vit_merge span guard at prefill-chunk
boundaries (Rust fill writes a negative start; span keys on h/w), and the
two rg_eg_gate_f32 test call sites.

Open follow-ups (not blocking story 02): audit the old LM `geom_elem`
rank-2 kernels for the same cell-loss class; the unused follower vision
path in `native.build_executor` still exists.

---

## 2026-11-18 — Story #2 synthesis: server boots; vit_merge is the blocker (synthesis worker)

This entry folds attempts 1 to 5 (raw reports: `reports/story02-attempt{1,2,3,4,5}.md`. Do not
redo them). Worker 4 (dispatch ctx_700d55e35f1b) froze at ~73% context; worker 5 (dispatch
ctx_b5298511b583) at ~70%. The story #2 work is WIP commits `772766a`, `4a36f71`, `eb24ed9`,
`11d9187`, `5b28e03`. Squash them into the story commit when the story lands. Current state:
the tower numerics are correct, the Gaudi test passes, the server reaches ready on 8 cards,
and `/v1/models` reports `supports_vision: true`. Every request, text included, returns noise,
because `rg_vit_merge_f32` leaves 80% of its output unwritten (Open problems 1).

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
  comments in the kernels explain the hazard. vit_merge is still rank 2 and loses cells in
  the production path (Open problems 1). Deleted debug dumps vit_dump3/4/b with their
  glue.cpp geoms, APs, entries. vit_dump.c stays.
- `synapse/native/glue.cpp`: geometry entries for the vit kernels. geom_vit_rope3 and
  geom_vit_hsum are rank 1: is[0] = 16 * (sz(in qkv, dim1) / 2) and is[0] = (sz(out, 0) / 64)
  * sz(out, 1). smask64 has its own geometry. `geom_vit_smask` rounds the key-block count up
  (at `npad/128` it dropped the last key block when npad % 128 != 0). The `ap_for` entries
  for ap_vit_rope3/ap_vit_vqkv are removed (the compile fix), and the functions stay
  `[[maybe_unused]]` with a comment why. `geom_vit_merge` is still rank 2 `[out_dim0/128,
  out_dim1]`; the rank-1 fix waits in Open problems 1.
- Rust, in `crates/resin-gaudi/src/ds41/mod.rs` and `crates/resin-py/src/gaudi*.rs`: check_plan
  media (≤1 image), set_media/lead() vision side, step-frame transport, follower
  apply_vision, Ds41Fill marker + vmeta table, moe_route_vl bias selection. The vmeta fill
  picks the first image whose span overlaps the step (`start < pos0+real && start+span >
  pos0`), so a span crossing a prefill-chunk boundary still merges, and it zeroes vmeta[4..8].
- Other edits: ds41 `layers.py` (the merge node needs no params, vit.align/vit.delims bind by
  name, vit_zero_g zeroes image columns; attempt 5 fixed the moe_route_vl param pack there),
  `model.py` (attempt 5: `ffn` and `dsp_ffn` ops bind `tok`), `native.py`, `runner.py`,
  `weights.py` (router_bias_vl falls back to router_bias), `eg_gate.c`,
  `resin/models/deepseek_v41/config.py` (attempt 5: tuples build via
  `isinstance(value, list)`, behaviour-identical, no `ty` diagnostic), `deploy/models.py`
  (media flag, flipped in 772766a, verified set at line 296), CHANGELOG.md,
  `tests/test_deploy_models.py` (attempt 5: modalities follow `spec.media`; story 09
  mechanism), `models/gaudi/tests/test_ds41_vision.py` (rewritten, then attempt 5 fixed five
  test-only bugs — see Resolved claims). `_weights()` reads shards 1 AND 2, because
  image_start/newline/end live in shard 2, with @functools.cache. Test 1 binds a pinned
  320x224 PNG through `image_processor.load_image` of the checkpoint itself, compares the
  device aligner rows against a torch ViT/Aligner reference run in f32, bound 0.05; green on
  typhon. A bf16 reference cannot meet 0.02 (Verified numerics). Test 2 (greedy) waits behind
  `WRIGHT_VISION_E2E`; it rides the server path and skips. Never run test 2 on typhon.
- Design: the vision graph runs per image before language prefill. A vmeta table (8 i32) per
  row carries (start_pos, h, w, align base) to the merge kernel. Spans stay intact across
  prefill chunks. Align-region rebinding for multi-image is not built (story 4 path).
- Server startup works end to end: weight load → graph compile → ready, 8 cards, ~21 min,
  `318 compiled, 0 from the cache` with a fresh RESIN_GAUDI_CACHE. Attempt 5 removed the last
  three startup blockers (Resolved claims). The remaining failure is Open problem 1.
- Check-in: `scripts/sync-typhon.sh` (git mv from the repo root, documented in
  `docs/scripts.md`) rsyncs to the typhon deploy repo and excludes `.git .venv target *.so`.
  Keep the `*.so` exclusion: the mac `_resin.abi3.so` would clobber the Linux one and break
  the venv until maturin rebuilds.
- Local CI: mac `ruff check .` and `ty check` pass. The mac pytest subset cannot import the
  extension (88 collection errors, identical at HEAD; not a regression). typhon
  `pytest -q tests`: 1625 passed, 31 skipped; the 3 remaining failures are environment
  leftovers that CI excludes (test_backend_plans `init=False` dataclass replace, test_demo_ui
  missing node `crypto`, test_recipe_media_preparation imports the removed
  resin_models_cuda). cargo clippy/test on typhon: not run (no Rust change in attempt 5);
  keep it on the cleanup list.

### Verified numerics

The attempt-4 tower numbers stand unchanged; attempt 5 touched no numerics path. All with
fresh RESIN_GAUDI_CACHE per run, production graph. They supersede every earlier accuracy
claim (the attempt-1, -2 and -3 tables are dead, see Resolved claims).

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
- Attempt 5: the story's Gaudi test is GREEN on typhon (one card): `1 passed, 1 skipped in
  25.79 s` (`/tmp/evidence/gaudi-test-pass.log`; the skip is the greedy e2e that rides the
  server). Device aligner output vs the f32 reference, pinned 320x224 PNG (vit grid 33x47,
  align 11x16, 176 rows), fresh cache: max 0.0147, mean 3.9e-4, against a 0.05 bound.
- The bf16 reference is not comparable at 0.02: the same reference in bf16 differs from its
  own f32 run by 0.053 max (mean 1e-3) at the aligner output, and device-vs-bf16-reference
  measures 0.047 max. The graph keeps the math in f32; only the attention operands are bf16.
  Compare in f32 (`~/v5cmp.py`). Attempt 4's 0.1287 failure was this bound, not a tower bug.
- `/v1/models` reports `supports_vision: true` with `max_context_tokens 131072`
  (`/tmp/evidence/models.json`). Story 09's mechanism holds.

### Open problems, ranked

1. THE BLOCKER: `rg_vit_merge_f32` leaves 80% of its output unwritten (sentinel cells) at
  every step size, so 4 of 5 embedding rows are uninitialized memory in vision builds. The
  embedding graph runs the node on every step, so every request, text included, returns
  noise (wrong first sampled token, random top logprobs; `/tmp/evidence/text-noise.txt`).
  Repro: `~/v5merge.py` on one card, ~1 min, server stopped (vmeta = (-1, 0, 0, 0, ...), out
  prefilled with the 0x41414141 sentinel, the node must copy x to out element for element):
  T=1 2560/5120 unwritten, T=8 37888/40960, T=256 1048576/1310720, T=2048
  8388608/10485760. Only the 40 row blocks at member-chunk starts execute (8 of 40).
  Cause: `geom_vit_merge` (`synapse/native/glue.cpp:500`) is rank 2, `is = [out_dim0/128,
  out_dim1]` = [40, T], while the kernel reads ONE member index for the row block
  (`128 * off[0]`) and loops columns off[1]..end[1]. Synapse splits a flattened rank-2 space
  into flat chunks across ~74 members, so a chunk does not map to one row block over a
  column run. Same class as attempt 4's rope3/vqkv loss (Rules learned), in a kernel never
  run outside a probe until now. Fix (the proven rank-1 pattern, spelled out in
  `reports/story02-attempt5.md` Finding 7): glue `is[0] = (sz(out, 0) / 128) * sz(out, 1)`
  with rank 1, and the kernel decodes `nb = get_dim_size(out, 0) / 128`, `blk = u % nb`,
  `col = u / nb`, replacing `128 * off[0]` in two places (the oc/ic column start, the
  delim_row row argument). If `get_dim_size(out, 0)` proves unreliable in-kernel, pass 40 as
  a node param. Accept: `~/v5merge.py` reports 0 unwritten on every line. This bug slipped
  because no test covers the LM-side path (vit_merge vmeta read + delims mapping, vit_zero_g,
  moe_route_vl span bias, set_media/check_plan, the engram marker fill).
2. The same rank-2 hazard sits in `vit_unfold` [72, nl] and `vit_smask` [(npad+127)/128,
  npad]. Attempt 4 judged them "overcover only, benign" from sizes alone; vit_merge proves
  that reading can be wrong. Probe both with a patterned-input coverage probe
  (`~/cover_probe.py` pattern) before trusting an image answer at a grid the tests have not
  covered.
3. `models/gaudi/tests/test_ds41_kernels.py` builds `rg_eg_gate_f32` at two call sites
  (lines ~534 and ~1315) with the OLD signature (3 tensors + eps). The kernel now takes
  `tok` and `marker` (`kernels/eg_gate.c`, changed in 772766a). Add the extra tensor and
  `struct.pack("fi", eps, 0)`, then run the file on typhon (part of the Gaudi test set).
4. Server evidence items 1-3, none captured (item 4, the Gaudi test, is captured; see
  Verified numerics). Items: a non-stream 200 whose answer reflects the image (data-URL PNG
  "red square, HELLO 42", temperature 0), the same request with `"stream": true` (the SSE
  stream ends `[DONE]`), and `scripts/check_server.py URL --image`. All wait on problem 1.
  Bring-up and request commands: `reports/story02-attempt5.md` ("Server bring-up, exact
  commands"). Use a fresh `RESIN_GAUDI_CACHE` every run (the attempt-3 recipe rule). No Rust
  rebuild is due: rsync is enough, because glue and kernels build at runtime keyed by digest.
5. Cleanup left: cargo clippy + cargo test on typhon (mac cannot build resin-py), the wiki
   work-log page, and the story commit with the squashed WIP commits (the coordinator
   commits, not the workers). Done already: vit_dumpb.c deleted on typhon, `sync-typhon.sh`
   moved to `scripts/` with the docs line, MODIFICATIONS.md checked (only `deploy/models.py`,
   `docs/scripts.md` and `resin/models/deepseek_v41/config.py` are upstream files and all
   three are already listed; the crates files are Wright-only, absent at the fork commit),
   CHANGELOG.md carries the story's Unreleased entry (772766a), servers killed, cards idle.

### Rules learned (do not re-derive)

- Rank-2 index spaces can LOSE cells, a general TPC rule from attempt 4. Synapse splits a
  flattened rank-2 index space across ~74 TPC members. When the flat chunk of a member ends
  exactly on a dim0 column edge, the decode gives end[0] = 0 <= off[0] and the rectangular
  loop of that member never runs: those cells are lost. Cells vanish when cells/74 is below
  the column length. A chunk at least as long as the column merely overcovers (duplicate
  identical writes, benign). That is why LM rank-2 geometries ([40, 2048] etc.) and vit_dump
  ([8, 512]) run clean, and why rank-2 vit_rope3/vit_vqkv lost head slots 1..5 at every npad.
  Prefer rank-1 kernel geometries with the kernel decoding the cell from u. vit_merge (rank 2
  [40, T], run on every step) is the third victim and the first in a production path. Never
  infer "overcover only" from the sizes — probe coverage.
- Coverage probing finds that bug cheaply: `~/cover_probe.py NPAD` on typhon (patterned vqkv
  writes, count the cells written per head slot) shows exactly which cells the kernel never
  processes. Run it at npad 64, 128, 192, 256. A sentinel-prefill probe is the zero-cost
  variant for copy-style kernels: `~/v5merge.py` preloads 0x41414141 and counts unwritten
  cells per T.
- In-kernel off/end dbg stores inside a production-style graph are unreliable: they reported
  off = end = 0 while cells ran. Do not chase them. Use coverage probing.
- A probe graph with an unused OUTPUT lets the compiler DCE the kernel. Always dump the
  output in probes.
- Host-side dump-region views, from attempt 4. Use these formulas, not a blind
  `reshape(...).T`: element (i, j) with i = dim0 sits at flat i + X*j, so a token-major dump
  is `f.reshape(Y, X)`, NOT `reshape(X, Y).T`. sdpa o4 (64, npad, 16, 1) flat memory is
  `f.reshape(HEADS, npad, 64)[h, t, d]` (address d + 64t + 4096h). The c4 (1024, npad*16)
  region is `f.reshape(16, npad, 1024)[h, t, i]`. Probe graphs upload dim0-fastest bytes:
  host matrix (Y, X) C-order equals device (X, Y). `d2h`'s shape is an ELEMENT count, not
  bytes.
- RESIN_GAUDI_CACHE gotcha: `RecipeCache.compile` keys the recipe file on
  `{graph.name}-{identity[:32]}.recipe`, so a reused cache dir replays a recipe built by an
  EARLIER graph under the current name. Use a fresh cache dir per run (the `cache/` of the
  deploy is per-graph-identity), and never reuse `/tmp/vc*`. To check whether a graph ever
  compiled, compare `graph.identity()[:32]` (`~/ident.py`) with
  `<cache>/recipes-*/<name>-<hash>.recipe`.
- A custom AP entry for rope3/vqkv in glue.cpp `ap_for` fails `synGraphCompile` (status=26) in
  any graph with those nodes, at any size. Keep them out of `ap_for`: the nullptr fall-through
  (allRequired) compiles and is numerically fine. Revisit only for perf.
- `struct.pack` for a node's params must match the kernel signature exactly, in type AND
  order: `rg_moe_route_vl_f32` takes (int K, int E, float scale, int marker), so the pack is
  `struct.pack("<iifi", ...)` (a `<iiif` pack put the float in the int slot and crashed the
  server at graph compile). A pack mismatch fails AFTER the weight load, where earlier
  attempts never reached. Audit each story-02 pack against its kernel before a run; attempt 5
  checked the other eight and they agree.
- Any kernel that reads the step's token table needs `"tok"` bound in the bind dicts of the
  ops that run it. `rg_moe_route_vl_f32` lives in the `ffn` and `dsp_ffn` ops, and `model.py`
  bound tok only for the embedding, Engram and gate graphs — the step died with
  "ds41_ffn_T1_g8: unbound tok". Extra bind names are harmless: `_op` binds only the names a
  recipe declares.
- Evidence lives in `/tmp/evidence/` on typhon (gaudi-test-pass.log, models.json,
  text-noise.txt). Evidence inputs: `/tmp/hello42.png` (896x448 red square, white "HELLO 42")
  + `.dataurl`, `/tmp/v5req.json`, `/tmp/v5req_stream.json`, `/tmp/v5evidence.sh`.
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
- bf16 numpy bits convert with `torch.from_numpy(v).view(torch.bfloat16)`, never
  `.astype(np.float32).to(torch.bfloat16)`: the cast reads bf16 bit patterns as integers
  (0x3DCC became 15820.0, the reference ViT reached 1.8e19).
- Keep a live handoff file (`reports/story02-attempt<N>.md`) from the start and update it
  whenever you learn something a successor must know. Retire workers BEFORE auto-compaction.
  A compacted worker degrades and never reports (both workers 4 and 5 froze at ~70% context
  yet left usable reports).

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
  row loop inside the member index space (40x redundant). Fixed by the vmeta rewrite. The
  rank-2 cell loss (Open problems 1) is a SEPARATE, still-open bug in that rewrite.
- vmeta at prefill-chunk boundaries: fixed by span-overlap selection in ds41/mod.rs.
- vit_smask dropped the last key block when npad % 128 != 0: fixed by the geometry round-up.
- router_bias_vl missing on 37 of 80 layers (load crash at layer 0): fixed in weights.py.
- The MLP region at `n` columns read past tensor ends: fixed to npad (numerics match).
- Debug kernels vit_dump3/4/b and their glue entries: deleted (mac). `kernels/vit_dumpb.c` in
  the typhon deploy repo: deleted (attempt 5); no typhon-only kernel or glue edit remains.
- The 0.78 / 1.29 / 3.7e-7 contradiction: probe bugs, not device bugs. The 1.29 came from
  probe15 with `MODE="copy"` (identity weights), and the 0.78 from the transposed
  align-region read in vit_bisect (fixed: `ravel()`). prepare_vision/F-order byte-upload:
  disproven.
- The blocks-1 errors (0.100/0.141) and the blocks-2 NaN: the graph attended to padding
  tokens. The smask kernels fixed both. A saturating ~0.15 error remained after that. The
  rank-2 claim above explains it. No NaN in 32 blocks.
- The attempt-1 per-grid table (blocks-0 0.78/0.803 at 4x4/5x5, NaNs), the attempt-2
  4e-4..1.2e-3 table, and the attempt-3 ~0.15 table are all superseded: stale recipes for
  attempts 1-2, the rank-2 bug for attempt 3. The attempt-4 numbers above are the baseline
  (attempt 5 left the numerics unchanged), and the attempt-5 f32 compare adds the test bound.
  Do not reuse any earlier table.
- probe11 swapped the q/k/v labels. Trust the sdpa and batch_gemm layout lines.
- Vision weights on every rank are by design (replicated embedding graph), not a bug.
- The Gaudi test's failures were FIVE test-only bugs, not tower bugs (attempt 5,
  `models/gaudi/tests/test_ds41_vision.py`): (a) the fixture teardown called
  `opened.destroy()` — `Device` has `close()`; (b) `_Args` lacked `dim = 5120`, which
  `vref.Aligner` reads; (c) the reference state dict stripped the `vision.` prefix twice, so
  `strict=False` accepted loading an empty dict; (d) `torch.from_numpy(v.astype(np.float32))
  .to(torch.bfloat16)` turned bf16 bits into integers (reference ViT 1.8e19, aligner 5.9e12 —
  what the assert had been reporting) — fixed with the `.view(torch.bfloat16)` bit
  reinterpretation; (e) the align-region read passed a BYTE count to `d2h`, whose shape is an
  ELEMENT count (read 4x the region), and its reshape pair compared two layouts — the
  (5120, rows) dim0-fastest region reads back as `raw.reshape(rows, LLM)`.
- The test's 0.02-vs-bf16-reference bound was unreachable, and attempt 4's 0.1287 failure was
  that bound, not a tower bug (see Verified numerics). The test now asserts the f32 compare
  at 0.05 and passes on typhon.
- The last three server startup blockers (attempt 5): (a) `layers.py:543` packed
  `rg_moe_route_vl_f32` params `<iiif` — the float reached an int slot; fixed to `<iifi`
  (earlier attempts died in the weight load and never reached the line); (b) `tok` was never
  bound for the `ffn`/`dsp_ffn` ops, where `rg_moe_route_vl_f32` reads it ("unbound tok");
  fixed in `model.py` (all other vision-only node inputs audited: bound); (c) `config.py:116`
  `tuple(value) if name in arrays` was a `ty` diagnostic (`value` narrowed to `Any | bool`) —
  replaced by `isinstance(value, list)`, behaviour-identical, verified against the pinned
  checkpoint's config.json. The server path after these: ready with 318 compiled, 0 cached.
- The media-flag flip broke
  `tests/test_deploy_models.py::test_model_capabilities_come_from_the_preset_and_its_recipe`,
  which asserted `not spec.media` for every preset. It now takes the expected modalities from
  `spec.media` (33 passed). That flag is story 09's mechanism, and
  `/v1/models supports_vision: true` confirms it on the live server.
- The three typhon pytest failures other than the registry test are environment leftovers CI
  excludes: test_backend_plans (`dataclasses.replace` on an `init=False` field), test_demo_ui
  (node without `crypto`), test_recipe_media_preparation (imports the removed
  resin_models_cuda). Not story bugs; do not chase.
- Stray python pid 3931471 on typhon: gone (attempt 5 confirmed no such process).
- MODIFICATIONS.md needs no new story-02 entries (attempt 5 audit): only
  `deploy/models.py`, `docs/scripts.md` and `resin/models/deepseek_v41/config.py` came from
  upstream and all three are already listed. `crates/resin-gaudi/*` and
  `crates/resin-py/src/gaudi*.rs` are Wright-only files, absent at the fork commit.

### Typhon state

- Deploy: `~/inference/wright-vision/ds4.1/{serve.sh,serve-stop.sh}` (port 8093, host
  127.0.0.1, `-np 8 -b 2048 --spec-draft-n-max 0`, ctx 131072, alias `ds41-vision`,
  checkpoint `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`, private `cache/`,
  `serve.log`/`serve.pid`. `$HOME` resolves to `/mnt`). Bring-up: `rm -rf` a fresh
  `RESIN_GAUDI_CACHE` dir and run serve.sh, ~21 min to ready (~62 GiB per card, 52 MiB/s);
  `./serve-stop.sh` returns the cards to the 768 MiB baseline. At the attempt-5 freeze: no
  servers, no long jobs, 8 cards idle, no python processes (the stray pid 3931471 is gone).
- `repo/` is the mac tree copied with rsync, with its own `.venv`. The typhon-only probe
  kernel `kernels/vit_dumpb.c` is deleted; no typhon-only kernel or glue edit remains. After
  rust edits rebuild: `cd repo && PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
  .venv/bin/maturin develop --uv` (no rebuild is due; attempt 5 changed no Rust).
- Probe checkpoint: `~/models/DeepSeek-V4.1-Flash`, whose `inference/vision.py` is the torch
  reference. Server bring-up uses `~/inference/models/DeepSeek-V4.1-Flash-1017`.
- Probes: `~/vit_bisect.py` (multi-block numerics), `~/vd4.py` (dump bisect, NH/NW env,
  default 8x8), `~/cover_probe.py` (vqkv coverage), `~/sdpa_test.py`, `~/vit_cv.py` +
  `~/vit_cv_run.sh` (compile bisect), `~/ident.py`, `~/v5merge.py` (the Open-problem-1
  sentinel repro, one card, no weight load), `~/v5cmp.py` (device vs reference, f32 + bf16),
  `~/v5dbg.py`, `~/v5ref.py`. Obsolete: `~/vqkv_probe.py` (dbg-instrumented), `~/probe_cv.py`
  (artifact above), `~/vd.py`, probe4 to probe26, refcmp.py, dissect.py. `~/vit_vqkv.c.bak`
  is the PRE-FIX kernel. Never copy it over the fixed `kernels/vit_vqkv.c`. Caches: `/tmp/v3*`,
  `/tmp/v4*`, `/tmp/v5*`, `/tmp/vc*`, all suspect, so use a fresh dir per run.
  `$HOME/.cache/resin/gaudi` is the shared kernel cache. Logs: `/tmp/v4test.log`,
  `/tmp/v5test*.log`, `/tmp/n4*.log`, `/tmp/cvb*.log`, `/tmp/grid3.log`; evidence:
  `/tmp/evidence/`.
- A second server bring-up path, for evidence work: see problem 4 and
  `reports/story02-attempt5.md`.

### Standing facts

- Story #1 is done, committed `ba51e63`. Do not redo it. The story 09 `/v1/models` vision
  reporting rides on the `deploy/models.py` media flag flip, and is now verified live
  (`supports_vision: true`, `/tmp/evidence/models.json`). Build on typhon with
  `scripts/build_gaudi.sh --dev` (commit d434144). Pinned facts: `docs/deepseek-vision-build.md`.
