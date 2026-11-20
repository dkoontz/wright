# Preset context 262,144: the change and the boot proof

Date: 2026-11-20, typhon.lan, 8 Gaudi 2 cards. Repo at `e0cdd20` (the change) on
`aed31c5`. Runner: the coordinator directly (worker 25 stalled on a needless local
Rust build; its diff was kept, verified, and committed as `e0cdd20`).

## The change

`deploy/models.py`: `deepseek_v41-gaudi2` pins `context_length=262_144` (was 131,072).
`README.md`'s model table and `tests/test_startup_preflight.py` follow (pass at 262,144;
fail case moved to 300,000). No Rust change, so no rebuild beyond the normal sync.

Mac checks: ruff and ty clean; `check_context_length` passes at 262,144 and refuses
300,000 naming the new bound (direct call). The 10 `test_startup_preflight.py` failures
here are the known stale `resin/_resin.abi3.so` on macOS (CachePool import), identical
before the change; CI builds the extension and runs them.

## Why the preset, not a softer check

Story 13's `check_context_length` (commit `b16c22d`) refuses a context above the
preset's pinned one. The operator's serve.sh on both deployments runs `-c 262144`, a
geometry the 8-card pool serves in production (262,144 x 8 sequences keeps ~26.7 GiB of
pool per card, serve.sh's own note). The user chose to pin 262,144 in the preset.

## The boot proof (the test)

Server: `~/inference/wright-vision/ds4.1/serve.sh` at its DEFAULT `WRIGHT_CTX=262144` —
the exact command the preflight refused after `b16c22d`. Purge first
(`scripts/purge-typhon-deploy.sh` at 16:44 UTC: deploy cache, `~/.cache/resin/gaudi`,
synapse logs, all renamed with a manifest), `scripts/sync-typhon.sh`, start.

| Item | Result |
|---|---|
| Preflight | PASS — validation accepted 262,144; the process kept running (no exit 2) |
| Boot | ready after 27 min 36 s: 352 compiled, 0 from the cache (serve.log) |
| /v1/models | `max_context_tokens: 262144`, `supports_vision: true` |
| Text request | 200, "The capital of France is Paris." (`preset262_text.json`) |
| Image request (red42.png, sha256 6ea24969… verified both hosts) | 200, 'The background is red and the text shown in the image is "HELLO 42".' (`preset262_img.json`) |
| Stop | ./serve-stop.sh; 8 cards at the 768 MiB baseline |

## Consequences

- Both serve.sh files can sync this wright without the WRIGHT_CTX workaround.
- The preflight keeps its teeth: 300,000 still exits 2 before any weight load.
- The drafts-5 matrix cell of story 13 remains the one unmeasured cell.
