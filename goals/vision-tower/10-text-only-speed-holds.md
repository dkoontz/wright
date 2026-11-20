# Text-only speed holds

As a server operator, I want text-only speed to stay where it is, so that my throughput results hold.

Requires: #1

## Result (card session, 2026-11-20)

Measured on typhon with `scripts/mixed_load_bench.py` against the vision build at
13d7def (ctx 131072, drafts 3). Evidence: `evidence/card-session-1120/story10/`
(bench.log, mixed.json, results.md).

- Prefill: 3,660 / 6,797 / 6,900 prompt tok/s at 1.2k / 12.0k / 119k prompt tokens.
- Decode at c=4: 293.1 tok/s total (73 tok/s per stream), 45,693 tokens in 155.9 s.
- Mixed: 99 tok/s decode-only over 2 streams; heavy prefills 2,348-4,963 tok/s.

Baseline: the production server's own log (`~/inference/wright/ds4.1/serve.log`,
PRE-vision build, ctx 262144, drafts 3). Its `finished (stop)` lines of 200+ tokens
(n=1767, last 3000) give p10 69.3 / median 145 / p90 190 tok/s. Those are
single-stream generation rates, and the bench figures are 4-stream aggregate rates,
so the two shapes differ. Same-shape: this session's single-stream `finished`
lines give 212-266 tok/s (500-token text run 262-266 tok/s), at or above the
baseline p90 of 190. Verdict: PASS, within 10%. No regression seen. Caveats: the
server chunked its stream (16 tokens in 7 chunks), and decode streams d1/d2 ended
before the mixed section finished.
