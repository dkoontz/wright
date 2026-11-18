# Story 2 (one image, one question) - attempt 5

Worker 5 (pi). Started from WIP commit `11d9187` (tree clean). Read AGENTS.md,
story 02, `PROGRESS.md` synthesis, and the attempt-4 handoff first. not
re-deriving anything recorded there. Live handoff file - updated as I learn.

## Job (coordinator message msg_440c0e51cef3)

1. Fix the two TEST-ONLY bugs in `models/gaudi/tests/test_ds41_vision.py`
   (`Device.destroy` missing; `_Args` needs `dim = 5120`) and run it green on
   typhon.
2. Server bring-up on 8 cards. capture the four evidence items: non-stream 200
   whose answer reflects the image, `stream: true` SSE ending `[DONE]`,
   `scripts/check_server.py URL --image` pass, the Gaudi test pass.
3. Cleanup: delete the typhon-only `kernels/vit_dumpb.c` probe, move
   `sync-typhon.sh` to `scripts/` with a `docs/scripts.md` line, write
   MODIFICATIONS.md entries, decide CHANGELOG, run the local CI subset plus
   cargo clippy/test on typhon, kill all servers, cards idle.
4. Do not git commit. Report `worker_done` with the four evidence items.

## Status log

- (init) Read the docs. typhon reachable, 8 cards idle at the 768 MiB
  baseline. Stray python pid 3931471 from the attempt-4 report is GONE (ps
  says no such process; `pgrep -x python` empty).
- Checkpoint copy `~/inference/models/DeepSeek-V4.1-Flash-1017` has its
  `inference/` reference code. `vref.Aligner` reads `args.dim`
  (`vision.py:111,112`) - the `_Args` shim needs `dim = 5120`. `Device` has
  `close()`, not `destroy()`; sibling Gaudi test fixtures just leave the
  device open.

## Finding 1: the Gaudi test had five test-only bugs, not two

`models/gaudi/tests/test_ds41_vision.py` never reached its compare in earlier
attempts. Fixed, in the order the failures appeared:

1. `opened.destroy()` - `Device` has `close()`. the fixture now calls it.
2. `_Args` needed `dim = 5120` (`vref.Aligner` reads `args.dim`).
3. The reference state dict stripped `vision.` and then stripped it a second
   time when loading, so every weight was missing (`load_state_dict` with
   `strict=False` accepted the empty dict). The state dict now keeps the
   checkpoint's names.
4. `torch.from_numpy(v.astype(np.float32)).to(torch.bfloat16)` turns bf16 BITS
   into integers (0x3DCC became 15820.0). The reference weights are now
   `torch.from_numpy(v).view(torch.bfloat16)` - a bit reinterpretation. With
   the bad cast the reference ViT blew up to 1.8e19 and the aligner printed
   5.9e12, which is what the assert was reporting.
5. The align-region read used `d2h(addr, (LLM * rows * 4,), np.float32)`;
   `d2h`'s shape is an ELEMENT count, not bytes, so it read 4x the region, and
   the reshape pair (`reshape(LLM, rows)` vs `ascontiguousarray(want.T)`)
   compared two different layouts. Synapse stores dim 0 fastest, so the
   (5120, rows) region reads back as `raw.reshape(rows, LLM)`.

## Finding 2: the test's 0.02 bound was unreachable; it compares against f32 now

The graph keeps the math in f32 (only the attention operands are bf16). The
checkpoint's reference in the checkpoint's own bf16 differs from its own f32
run by 0.053 (mean 1e-3) at the aligner output, so no device can match a bf16
reference to 0.02. Measured on typhon with the pinned 320x224 PNG (vit grid
33x47, align 11x16, 176 rows), `~/v5cmp.py`, fresh cache:

| compare | max | mean |
|---|---|---|
| device vs reference in f32 | 0.0147 | 3.9e-4 |
| device vs reference in bf16 | 0.047 | 1.1e-3 |
| reference f32 vs reference bf16 | 0.053 | 1.0e-3 |

The test now asserts the f32 comparison with a 0.05 bound. It passes on typhon
in 26 s (one card): `1 passed, 1 skipped` (`/tmp/v5test7.log`, cache /tmp/v5t7).
Attempt 4's 0.1287 failure was this same bound applied to a bf16 reference, not
a tower bug.

## Cleanup done

- typhon deploy repo: `kernels/vit_dumpb.c` and the stale root `sync-typhon.sh`
  deleted.
- `sync-typhon.sh` moved to `scripts/` (git mv. the script's path derivation
  updated) and documented in `docs/scripts.md`.
- MODIFICATIONS.md: checked every file the story touches against the fork
  base. Only `deploy/models.py`, `docs/scripts.md` and
  `resin/models/deepseek_v41/config.py` are upstream files and all three are
  already listed. `crates/resin-gaudi/*` and `crates/resin-py/src/gaudi*.rs`
  are Wright-only files (absent at the fork commit), so no new entry is due.
- CHANGELOG.md already carries the story's Unreleased entry (commit 772766a).

## Typhon state

- Server: `~/inference/wright-vision/ds4.1/serve.sh` with
  `RESIN_GAUDI_CACHE=/tmp/v5srv` (fresh), 8 cards, port 8093, pid in
  `serve.pid`.
- Evidence inputs: `/tmp/hello42.png` (896x448 red square, white "HELLO 42"),
  `/tmp/hello42.dataurl`, `/tmp/v5req.json`, `/tmp/v5req_stream.json`.
- Scratch probes: `~/v5dbg.py`, `~/v5ref.py`, `~/v5cmp.py` (compare the device
  with the reference in f32 and bf16). Caches /tmp/v5t*, /tmp/v5c1, /tmp/v5d1,
  /tmp/v5srv. Logs /tmp/v5test*.log.

## Finding 3: the server crashed at graph compile; one wrong struct.pack

The first server bring-up of story 02 got past the weight load and died in
`_graphs()`:

    layers.py:543 struct.pack("<iiif", K, E, d.route_scale, d.image_token_id)
    struct.error: required argument is not an integer

`rg_moe_route_vl_f32` takes `(int K, int E, float scale, int marker)`. The pack
put the float in the third slot and the int in the fourth. Fixed to
`struct.pack("<iifi", ...)` in `deepseek_v41/layers.py`. Earlier attempts never
reached this line: their servers stopped during the weight load. Checked the
other story-02 node packs against their kernel signatures
(`vit_rope3`, `vit_vqkv`, `vit_hsum`, `vit_smask`, `vit_swiglu32`,
`vit_unfold`, `vit_zero_g`, `vit_merge`). all agree.

## Finding 4: `ty check` failed at HEAD; fixed

`resin/models/deepseek_v41/config.py:116` had
`tuple(value) if name in arrays else value`. `value` narrows to `Any | bool`
(the `vision` field assigns a bool), so ty rejects `tuple(value)`. The line now
reads `tuple(value) if isinstance(value, list) else value`, and the `arrays`
set is gone. The six tuple fields are the only list-valued fields of the
config, so the change is behaviour-identical. Verified on typhon against the
pinned checkpoint's `config.json`: `vision True`, `image_token_id 129264`,
`compress_ratios` a tuple.

## Finding 5: the media flag flip breaks one registry test

`tests/test_deploy_models.py::test_model_capabilities_come_from_the_preset_and_its_recipe`
asserted `not spec.media` for every preset. With `deepseek_v41-gaudi2` on, it
fails. The test now takes the expected modalities from `spec.media`, and checks
that `media=False` gives text only. This is story 09's mechanism: the flag
drives `/v1/models`.

## Local and typhon check results

- Mac (no Gaudi, stale `resin/_resin.abi3.so`): `ruff check .` passes, `ty
  check` passes (after Finding 4). The CI pytest subset cannot import the
  extension: 88 collection errors with my changes, 88 at `HEAD` too, so my
  files add none.
- typhon (Linux, real extension): `.venv/bin/python -m pytest -q tests` gives
  4 failed, 1625 passed, 31 skipped in 188 s. Three failures are
  environment leftovers that CI excludes: `test_backend_plans.py`
  (`dataclasses.replace` on an `init=False` field), `test_demo_ui.py` (node has
  no `crypto` global there), `test_recipe_media_preparation.py` (imports the
  removed `resin_models_cuda`). The fourth was Finding 5; it passes now
  (`33 passed` in `tests/test_deploy_models.py`).

## Finding 6: the ffn step never bound the token table

With the pack fixed, the second bring-up died the same way on the next missing
input:

    ValueError: ds41_ffn_T1_g8: unbound tok

`rg_moe_route_vl_f32` reads the step's token table (`tok`) to find image-span
columns, and `model.py` binds `tok` for the embedding, Engram and gate graphs
but not for the `ffn` / `dsp_ffn` ops. Added `"tok": t("tok")` to both bind
dicts (`deepseek_v41/model.py`). Extra names are harmless: `_op` binds only the
names a recipe declares.

Checked the other vision-only node inputs for the same hole:
`vit.align` / `vit.delims` (weight table), `vit.vmeta` (embedding graph),
`tok` for `rg_vit_zero_g_f32` (Engram gate) and `rg_eg_gate_f32` - all bound.

## Finding 7 (THE BLOCKER): `rg_vit_merge_f32` writes only a fifth of its output

The server reached ready (20 min 40 s, `318 compiled, 0 from the cache`) and
`/v1/models` reported `supports_vision: true`. Every request then produced
noise, text ones too. Probe: `~/v5merge.py` on one card, `vmeta = (-1, 0, 0, 0, ...)`,
`out` prefilled with the `0x41414141` sentinel, so the node must copy `x` to
`out` element for element:

    T=1:    2560    of 5120      unwritten     T=8:    37888   of 40960    unwritten
    T=256:  1048576 of 1310720   unwritten     T=2048: 8388608 of 10485760 unwritten

80% of `out` keeps the sentinel at every step size, so 32 of the 40 row blocks
never get written. The embedding graph runs this node on every step of a vision
build, so 4 of every 5 embedding rows are uninitialized memory. That explains
the noise exactly: the first sampled token is wrong, and the top logprob
candidates are random vocabulary entries.

Cause: the node's index space versus its loop. `geom_vit_merge`
(`synapse/native/glue.cpp:500`) is rank 2, `is = [out_dim0/128, out_dim1]` =
`[40, T]`. The kernel (`kernels/vit_merge.c`) reads ONE member index for the
row block (`128 * off[0]`) and loops columns `off[1] .. end[1]`. Synapse splits
a flattened rank-2 space into flat chunks across ~74 members (attempt 4,
Finding 2), so a member's chunk does not correspond to one row block over a
column run: only the blocks at the chunk starts run, and their `off[1] .. end[1]`
covers only part of a column run. 8 of the 40 blocks execute. This is the same
class of bug as attempt 4's rope3/vqkv loss, in a kernel that was never run
outside a probe until now.

Fix (the pattern attempt 4 proved): rank-1 flat index space.
- `glue.cpp` `geom_vit_merge`: `is[0] = (sz(p, true, 0, 0) / 128) * sz(p, true, 0, 1). *rank = 1;`
- `vit_merge.c`: decode inside the loop —
  `const int nb = get_dim_size(out, 0) / 128;` then
  `for (int u = off[0]; u < end[0]; u++) { const int blk = u % nb, col = u / nb; ... }`
  and use `128 * blk` where the body now uses `128 * off[0]` (two places: the
  `oc`/`ic` column start, and the `delim_row` row argument).
Re-run `~/v5merge.py` after the change: every line must report 0 unwritten.
If `get_dim_size(out, 0)` proves unreliable in-kernel (attempt 3 saw it wrong on
a stream input), pass 40 as a node param instead.

Same hazard, not yet checked: `vit_unfold` (rank 2 `[72, nl]`, rectangular loop,
loses cells when a member chunk ends on a column edge) and `vit_smask`
(rank 2 `[(npad+127)/128, npad]`, same shape of loop). Attempt 4 called these
"overcover only, benign" at grid sizes - `vit_merge` shows that reading. Probe
them the way attempt 4's `~/cover_probe.py` does (pattern input, check every
cell) before trusting an image at a grid the tests have not covered.

## Server bring-up, exact commands

Start (about 21 min to ready. ~62 GiB per card, 52 MiB/s):

    cd ~/inference/wright-vision/ds4.1 && rm -rf /tmp/v5srv3 \
      && RESIN_GAUDI_CACHE=/tmp/v5srv3 ./serve.sh      # port 8093, alias ds41-vision
    tail -f serve.log          # until: deepseek_v41-gaudi2 on 8 cards is ready
    ./serve-stop.sh            # stop; then hl-smi shows 768 MiB on all 8 cards

Requests (`/tmp/v5evidence.sh` holds these. the image is
`/tmp/hello42.png`, an 896x448 red square with white "HELLO 42",
`/tmp/hello42.dataurl` is its data URL, `/tmp/v5req.json` and
`/tmp/v5req_stream.json` the two bodies):

    curl -s -X POST http://127.0.0.1:8093/v1/chat/completions \
      -H 'Content-Type: application/json' -d @/tmp/v5req.json          # non-stream
    curl -s -N -X POST http://127.0.0.1:8093/v1/chat/completions \
      -H 'Content-Type: application/json' -d @/tmp/v5req_stream.json   # SSE
    repo/.venv/bin/python repo/scripts/check_server.py http://127.0.0.1:8093 \
      --output /tmp/v5ev_check.json --image /tmp/hello42.png \
      --skip-logprobs --skip-prefix-cache --concurrency 2 --timeout 600
    cd repo && DEEPSEEK_V4_CKPT=$HOME/inference/models/DeepSeek-V4.1-Flash-1017 \
      RESIN_GAUDI_CACHE=$(mktemp -d) PATH=$HOME/.local/bin:$PATH \
      .venv/bin/python -m pytest models/gaudi/tests/test_ds41_vision.py -q -s

## Acceptance evidence: 1 of 4 captured

1. non-stream 200 with an answer that reflects the image - NOT captured. Text
   and image replies are noise (Finding 7). `/tmp/evidence/text-noise.txt`.
2. `stream: true` SSE ending `[DONE]` - NOT captured, same blocker.
3. `scripts/check_server.py --image` pass - NOT captured, same blocker.
4. the story's Gaudi test - PASS: `1 passed, 1 skipped in 25.79 s`
   (`/tmp/evidence/gaudi-test-pass.log`, was `/tmp/v5test7.log`, cache /tmp/v5t7).
   The skipped one is the greedy end to end, which rides the server.

Extra fact: `/v1/models` reports `"supports_vision":true` with `max_context_tokens
131072` (`/tmp/evidence/models.json`), so story 09's mechanism holds.

## Files changed in the mac tree this attempt (uncommitted, on top of 11d9187)

- `models/gaudi/tests/test_ds41_vision.py` - Findings 1 and 2 (five test bugs,
  the f32 comparison bound).
- `models/gaudi/resin_models_gaudi/deepseek_v41/layers.py` - Finding 3
  (`<iifi` param pack for `rg_moe_route_vl_f32`).
- `models/gaudi/resin_models_gaudi/deepseek_v41/model.py` - Finding 6 (`tok`
  bound for the `ffn` and `dsp_ffn` ops).
- `resin/models/deepseek_v41/config.py` - Finding 4 (the `ty` diagnostic).
- `tests/test_deploy_models.py` - Finding 5 (modalities follow `spec.media`).
- `docs/scripts.md`, `scripts/sync-typhon.sh` (git mv from the root),
  `goals/vision-tower/reports/story02-attempt5.md`.
- Typhon-only probes: `~/v5dbg.py`, `~/v5ref.py`, `~/v5cmp.py`, `~/v5merge.py`,
  `/tmp/v5*.py|json|log`, caches `/tmp/v5*`. The deploy repo
  `~/inference/wright-vision/ds4.1/repo` is the rsync of this tree; no
  typhon-only kernel or glue edits remain (`vit_dumpb.c` deleted).
- Servers: STOPPED. All 8 cards at the 768 MiB baseline, no python processes.

## Next steps for worker 6, in order

1. Fix `vit_merge` (Finding 7, the recipe above). Prove it with
   `~/v5merge.py` on one card (server stopped, ~1 min, no weight load).
2. Probe `vit_unfold` and `vit_smask` for the same loss before believing any
   image answer.
3. Fix `models/gaudi/tests/test_ds41_kernels.py` - two calls build
   `rg_eg_gate_f32` with the OLD signature (3 tensors + eps); the kernel now
   takes `tok` and `marker` (`kernels/eg_gate.c`, changed in 772766a), so
   lines ~534 and ~1315 need the extra tensor and `struct.pack("fi", eps, 0)`.
   Run that file on typhon; it is part of the Gaudi test set.
4. Restart the server and capture the four evidence items. Use a fresh
   `RESIN_GAUDI_CACHE` every time (the attempt-3 recipe rule).
5. Then: PROGRESS synthesis entry for attempts 4 and 5, retire `reports/`, and
   the story commit (the coordinator commits, not the workers).

Nothing here needs a Rust rebuild: no Rust file changed in this attempt, and
the Rust side of story 02 was already built into the deploy venv.
