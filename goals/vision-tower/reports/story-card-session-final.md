# Card session final report: stories 13, 10, 08, 12 (2026-11-20)

Repo 13d7def on typhon (8 Gaudi 2 cards), server `~/inference/wright-vision/ds4.1`,
port 8083, checkpoint /mnt/inference/models/DeepSeek-V4.1-Flash-1017, alias
ds41-vision. Every boot used ctx 131072 (see PREFLIGHT). All evidence under
`goals/vision-tower/evidence/card-session-1120/`. Cards are back to the 768 MiB baseline. No server is left running. The session touched
nothing in production.

## Story 13 boot matrix: PASS on three criteria, matrix run at {0, 3}

| Cell | Config (ctx 131072) | Result |
|---|---|---|
| a | drafts 3 + text | PASS. Ready clean (24 min 16 s, 352 recipes compiled, 0 from cache, 0 error lines in log). Drafting proof: accepted/drafts 288/288 = 1.000, accept length 4.000 > 1.0. |
| b | drafts 3 + image | PASS. red42.png (sha256 matches) -> 200 stop, "HELLO 42", 273 prompt tokens. |
| c | drafts 0 + text | PASS. Ready clean (24 min 07 s, 144 compiled, 174 from cache). Spec counters stay 0. |
| d | drafts 0 + image | PASS. Same answer as cell b: drafting does not change the answer. |

The story column labels say drafts {0, 5}. Cells a and b ran drafts 3, the serve.sh default, not 5. Drafts 3 stands in for 5. A drafts-5 boot was not run.

## Story 13 preflight LIVE verdict: PASS

Both runs exited 2 at 07:34, before any weight-load or card-claim line, and each
named the flag, the preset value, and the given value:

- `-c 300000` -> "deepseek_v41-gaudi2 builds its cache and step tables for a
  context of 131,072 tokens: --ctx-size is given 300,000."
- `--spec-draft-n-max 9` -> "deepseek_v41-gaudi2 takes --spec-draft-n-max 0, 1,
  2, 3, 4, 5, got 9".

FINDING for the user: the context check refuses `WRIGHT_CTX=262144`, which both
serve.sh scripts pass by default. It would break both deployments on the next
sync. The session booted at 131072. The check was not weakened.

## Story 10 text-only speed: PASS within 10%

`scripts/mixed_load_bench.py`, drafts 3, ctx 131072, ~4.5 min run. Decode c=4:
293.1 tok/s total. Prefill: 3,660 / 6,797 / 6,900 tok/s at 1.2k / 12.0k / 119k
prompt tokens (the 100k-word case trimmed to fit 131072). Baseline (production
serve.log, PRE-vision build, single-stream `finished (stop)` rates, n=1767):
median 145, p90 190 tok/s. This build's same-shape single-stream rates: 212-266
tok/s. At or above baseline. Caveats: server chunked its stream; mixed-section
decode streams d1/d2 ended early.

## Story 08 text-only refuses images: PASS (live)

Qwen3.8-Flash-Next-FP8 (preset qwen4_exp-gaudi2, ctx 2048, port 8085, ready
after 13 min 18 s). Image POST -> 400 "request admission failed: ValueError:
this model serves text only; remove image and video inputs". Text control served
normally. Note: `wright -m <path>` cannot detect this checkpoint (model_type
`qwen4_exp` missing from detect.py's table); `python -m deploy.serving --model
qwen4_exp-gaudi2 --checkpoint <path>` boots it. That detection gap is a separate
finding.

## Story 12 published examples: PASS, 4/4 verbatim

All four examples matched the published answers word for word, with matching
prompt_tokens (273 / 273 / 508 / 560) and sha256-verified images, at ctx 131072.

## Left open

- Story 13 drafts-5 column (NOT RUN). It costs one 24 min boot.
- The 262144-vs-131072 deploy finding above, for the user.
- The qwen4_exp detection gap (story 08 note).
