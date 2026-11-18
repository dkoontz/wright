# Story 02, attempt 7: vision + DSpark drafting on cards — PASS

Date: 2026-11-18, typhon.lan, 8 Gaudi 2 cards, port 8083.
Config: `serve.sh` defaults — ctx 262144, `--spec-draft-n-max 3`, -np 8, -b 2048,
alias `ds41-vision`, fresh `RESIN_GAUDI_CACHE`.
Evidence: `goals/vision-tower/evidence/story02-v7-drafts/` (raw requests and responses).

## Result

The server boots and answers one image, one question, with drafting on. No
`unbound vit.vmeta` crash. The image answer named the red square and the words
HELLO 42 every time, four times, and the draft program ran during media decode.

## What ran

1. `scripts/sync-typhon.sh` from the mac. No maturin rebuild (no Rust in the patch).
2. Renamed the old cache away (`cache.old.1795028977`), so a fresh recipe cache
   existed, and ran `./serve.sh` at 19:09:37 UTC.
3. Watched `serve.log` until the listener answered on 8083.
4. Sent the request checks below with `temperature: 0`.
5. Read `/metrics` speculation counters before and after single requests.
6. Ran `python scripts/check_server.py http://127.0.0.1:8083 --image /tmp/hello42.png`.
7. Ran `./serve-stop.sh`. All 8 cards returned to the 768 MiB baseline. No process left.

## Boot

Ready after 18 min 24 s: kernels 20 s, weights 17 min 59 s (63.4 GiB per card,
60 MiB/s), recipes 4 s (352 compiled, 0 from the cache), warm-up under 1 s.
Compile line: "352 graphs in 2.3 s: 50 compiled (3 s of compile time on 50
threads), 302 compiled by another process, 0 from the cache". Fastest graphs
named `ds41_attn_T64_S64_C256_Q1_r1_B2080_A47295` variants. No error or warning
lines in the log (55.6 KB, `serve.log.txt`).

## Request checks

| Check | Result |
|---|---|
| a. text-only | 200, "The capital of France is Paris." (`a-text.json`) |
| b. HELLO 42 image | 200, finish_reason stop, correct answer, 58 tokens (`b-image.resp`) |
| c. repeat of b | 200, byte-identical to b (`c-image-repeat.resp`) |
| d. stream of b | 200, chunks then `[DONE]`, 188.8 tokens/s (`d-stream.resp`) |
| e. check_server --image | 8 passed, 0 failed, 5 skipped; the image stage passed (`e-check-server.json`) |
| further image runs g, i, j, k | all 200, same correct answer |

Raw image answer (b, and identical in c):

> The image shows a simple graphic with a solid, bright red background.
> Centered horizontally in the middle is the text "**HELLO 42**" written in a
> clean, white, sans-serif font. The text is all uppercase and stands out
> sharply against the red background.

## Drafting really ran on the media request

Knob: `/metrics` counters `resin:spec_draft_tokens_total`,
`resin:spec_accepted_tokens_total`, `resin:spec_verify_rows_total`. The server
prints the driver rank's value once per rank, so one number appears 8 times.

After a settled 40-token image request (k): drafts +39, verify rows +13,
accepted +28. Thirteen draft steps of 3 drafts each. The draft program ran, and
it read `vit.vmeta` through the fixed `_embed_names` bind. A text request of 30
tokens gave drafts +21, rows +7, in the same window. Cumulative accept rate held
near 0.60 and accept length near 2.81 throughout.

## Surprises

1. `/metrics` can show stale speculation counters for a few seconds. An
   immediately-after snapshot of an image request read flat, which first looked
   like "drafting off for media". Waiting 2 s, or sending the next request, made
   the counters move, and a 192-row jump arrived later in one test. Media
   drafting was on all along. Do not judge drafting from one immediate snapshot.
2. The first line of `serve.log` said "already running: pid 86471" — the pid of
   the boot itself. The detached child of `serve.sh` apparently ran the pidfile
   check before the write. It caused nothing here. Cause not chased.
3. Commit `3b17f3e` does not exist in the mac repo. The fix sits uncommitted in
   the working tree: `_embed_names` in `models/gaudi/resin_models_gaudi/deepseek_v41/model.py`,
   plus `tests/test_ds41_draft_binds.py`. rsync carried both to typhon, and the
   boot proves the code that ran is the fixed code.
4. Boot took 18 min 24 s, not the expected about 21 min.

## Left open

- Nothing from this task remains, for story 02 criterion 1 with drafting on.
- The working tree is still uncommitted, so tag or commit it before the next
  deployment re-syncs a different tree.
- The `serve.log` pidfile-check line from surprise 2 stays unexplained.
- Residual risks 2 to 4 of `spec-draft-vmeta.md` (draft-on versus draft-off
  equality, the vision router bias, engine tests on a host where `resin._resin`
  builds) still wait for their runs.
