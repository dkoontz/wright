# Image tokens count in the context limit

As an app developer, I want image tokens counted in the context limit, so that long requests fail like text ones.

Requires: #2

## Result (validation pass 1, 2026-11-19)

PASS on the live server. 261,757 text tokens plus one image (~1,012 tokens)
fails with 400 "request context length 262769 exceeds Engine context_length
262144"; text alone fits. No crash, no silent truncation.
