# Story 2 (one image, one question) - attempt 6

Worker 6 (pi). Started from WIP commit `5b28e03` (tree clean). Read AGENTS.md,
story 02, PROGRESS.md synthesis, and the attempt-5 report first; not
re-deriving anything recorded there. Live handoff file - updated as I learn.

## Job (coordinator message msg_1efc062abef0)

1. Fix `rg_vit_merge_f32` (rank-1 geometry + u/nb decode), prove FULL coverage
   at the acceptance grid with a coverage probe.
2. Coverage-probe `vit_unfold` and `vit_smask` for the same index-space loss.
3. Fix the two `rg_eg_gate_f32` call sites in `models/gaudi/tests/
   test_ds41_kernels.py` (old kernel signature).
4. Server bring-up (fresh RESIN_GAUDI_CACHE), capture evidence items 1-3
   (non-stream 200 with a correct image answer, SSE `[DONE]`,
   `check_server.py --image` pass); keep item 4's pass log. Evidence under
   `/tmp/evidence/` on typhon, copied to the mac.
5. Final cleanup: MODIFICATIONS.md, CHANGELOG decision, servers killed.

## Status log

- (init) typhon reachable, 8 cards idle at the 768 MiB baseline, no python
  processes. `~/v5merge.py` and `~/cover_probe.py` probes present.
- (plan) Fix per attempt-5 Finding 7: `geom_vit_merge` -> rank 1
  `is[0] = (out_dim0/128) * out_dim1`; kernel decodes `blk = u % nb`,
  `col = u / nb` with `nb = get_dim_size(out, 0) / 128`.
- vit_merge fixed (rank-1 glue + kernel decode, `nb = 5120 / 128` constant —
  `get_dim_size` is unreliable on stream tensors). Probe `~/v6merge.py`
  (patterned x/align/delims, sentinel out, exact compare; T 256/2048, span
  mid/negative-start/base/past-live) ALL OK, 0 sentinel cells.
- FOUND + FIXED: the merge's delim read was wrong. `vit.delims` is uploaded as
  a (3, 5120) bf16 row-major stack but was declared (3, LLM) BF16; the
  kernel's `v_bf16_ld_tnsr_b({c & 128, row})` never matched that memory (the
  path never ran before, so nobody saw it). Now: `prepare_vision` stacks the
  delimiter rows as f32, layers.py declares `vit.delims` (LLM, 3) F32, and the
  kernel reads it with the same 64-lane pattern as x/align (element (m, d) at
  m + 5120*d). Files: vision.py, layers.py, vit_merge.c.
- FOUND + FIXED: vit_merge.c required `tok >= 0` for the span, but the Rust
  fill (ds41/mod.rs:836) writes a NEGATIVE start when a step begins mid-span
  (prefill-chunk crossing). Now the span keys on h/w only (tok < 0 with h > 0
  merges the tail). Covered by span_cross_start in ~/v6merge.py.
- vit_unfold, vit_smask, vit_copy converted to rank-1 (same loss class;
  vit_copy's [40, n] loses row blocks at n < 74, which includes small align
  grids). Glue geometries rank 1; kernels decode (jb, col) = (u % 72, u / 72),
  (b, q) = (u % nkb, u / nkb) (nkb derived in-kernel from nlive via the
  graph's npad rule), (b, col) = (u % 40, u / 40). Probe `~/v6cover.py`:
  unfold 33x47->11x16, 6x9->2x3, 32x32->4x4; smask nlive 128/129/192/200/256/
  1024; copy n 6/40/176/1024 — ALL OK (exact values, not just coverage).
- Gaudi pytest on typhon: `test_ds41_vision.py + test_ds41_kernels.py` = 74
  passed, 1 skipped (the skipped one is the greedy e2e riding the server).
- Server bring-up (fresh RESIN_GAUDI_CACHE=/tmp/v6srv, 8 cards, port 8093):
  ready after 25 min 17 s, 318 recipes compiled, 0 from cache. All four
  evidence items CAPTURED, under /tmp/evidence/v6/ on typhon and copied to
  `goals/vision-tower/evidence/story02-v6/` in the mac tree:
  1. non-stream 200: content "HELLO 42", finish_reason stop (01-nonstream.raw)
  2. stream:true: SSE chunks HE/LL/O/" 42", finish stop, ends [DONE]
     (02-stream.sse). Gotcha: piping curl -N into `head` truncates the
     capture (SIGPIPE); use -o.
  3. check_server.py --image: image check requests 1 passed 1, overall
     ok:true 6 passed 0 failed 7 skipped (03-check_server.*)
  4. Gaudi test: 1 passed, 1 skipped in 31.62 s, fresh cache (04-gaudi-test.log)
  Extra: /v1/models supports_vision true, max_context_tokens 131072
  (05-models.json) - story 09's mechanism holds.
- Cleanup + checks:
  - Server stopped via serve-stop.sh; 0 python/wright processes; 8 cards at
    the 768 MiB baseline; /tmp/v6srv deleted; no typhon-only kernels.
  - typhon `pytest -q tests`: 3 failed 1626 passed 31 skipped - the 3 are the
    attempt-5 environment leftovers (backend_plans dataclasses.replace,
    demo_ui node crypto, recipe_media_preparation resin_models_cuda import).
  - typhon `cargo clippy --locked --workspace --all-targets -- -D warnings`:
    clean. `cargo test --locked --workspace`: all pass with
    PYTHONPATH=$PWD/.venv/lib/python3.12/site-packages (the resin-py
    token_views test needs numpy importable from the harness interpreter;
    output.rs is untouched since 0.3.0 - environmental only).
  - mac: ruff and ty pass; the CI pytest subset gives 75 collection errors
    both at HEAD and with my changes (stale macOS extension) - my files add
    none.
  - MODIFICATIONS.md: no new entry due (attempt-5's analysis stands: every
    file THIS attempt touches - models/gaudi/**, goals/** - is a Wright-only
    file; the upstream ones were already listed).
  - CHANGELOG.md: the Unreleased story entry from 772766a already covers it.

## Findings, condensed (for the synthesis)

1. vit_merge rank-1 fix as prescribed, plus two silent bugs it exposed: the
   delims layout mismatch (now (LLM, 3) F32 end to end) and the `tok >= 0`
   guard that killed prefill-chunk-crossing spans (span now keys on h/w).
2. vit_unfold, vit_smask, vit_copy converted to rank 1 with in-kernel decode;
   ~/v6cover.py proves exact values (not just coverage) at grids where the
   rank-2 space provably lost cells (copy n=6, unfold 6x9->2x3, smask npad
   128..1024). ~/v6merge.py proves the merge elementwise: copy, span mid,
   span negative-start, span with align base, span past the live rows.
3. eg_gate test call sites fixed (tok + fi pack for the ungathered kernel).

## Typhon state at report

No servers, 0 python processes, 8 cards at 768 MiB. Probes: ~/v6merge.py,
~/v6cover.py (plus the attempt-5 ~/v5*.py). Deploy repo = rsync of this mac
tree (scripts/sync-typhon.sh). Caches /tmp/v6* deleted except mktemp dirs.

- eg_gate call sites in `models/gaudi/tests/test_ds41_kernels.py` fixed (two
  sites; the ungathered kernel now takes `tok` (T,) i32 + `struct.pack("fi",
  eps, 0)`, the gathered one keeps `(X, kv, w, out, eps)`). Gaudi pytest on
  typhon: `test_ds41_vision.py + test_ds41_kernels.py` = 74 passed, 1 skipped
  (the skipped one is the greedy e2e riding the server).
