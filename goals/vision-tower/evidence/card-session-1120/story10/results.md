# Story 10 text-only speed, 2026-11-20, typhon, ds41-vision build at 13d7def, ctx 131072, drafts 3

Tool: scripts/mixed_load_bench.py http://127.0.0.1:8083 (defaults; full log bench.log,
raw mixed.json). Bench wall time ~4.5 min (prefill + decode c=4 + mixed c=4). The
100,000-word prefill case was trimmed by --context-limit to 119,406 tokens (ctx 131072).

Results:
- Prefill tok/s: 3,660 / 6,797 / 6,900 at 1.2k / 12.0k / 119k prompt tokens.
- Decode c=4 total: 293.1 tok/s (73 tok/s per stream), 45,693 tokens in 155.9 s.
- Mixed: decode-only phase ~99 tok/s (2 streams); per-heavy prefill 2,348-4,963 tok/s.
- Known caveats: server chunked stream (16 tokens in 7 chunks), so sample windows
  coarse; decode streams ended before mixed section fully done (d1,d2 early end).

Baseline: production ~/inference/wright/ds4.1/serve.log (PRE-vision build, ctx
262144, drafts 3), "finished (stop)" lines with >=200 tokens, last 3000 lines,
n=1767: p10 69.3, median 145, p90 190 tok/s (single-request generation rate).

Comparison caveat: the baseline numbers are single-stream generation rates from
server log lines; the bench numbers are 4-stream aggregate rates from stream
chunk times. These are not directly comparable. Same-shape comparison instead:
this server log gives 266 tok/s (500-token run) and 212 tok/s single-stream runs
(see story13/finished-drafts3.log), against baseline median 145 / p90 190 tok/s.
Single-stream rates on the vision build are AT OR ABOVE the baseline (in the
same session, 262 tok/s for a 500-token text run vs baseline p90 190). Verdict:
PASS within 10%: no regression seen; single-stream rates are higher than the
baseline median. The 4-stream and mixed figures have no baseline to compare
against in the production log.
