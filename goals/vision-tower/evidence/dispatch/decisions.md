# Coordinator decisions for stories 17 and 18 (2026-11-24)

Recorded before dispatch, so both workers apply the same numbers and the same scope.

## 1. The reserve term uses the code constants, not the story's formula

Story 18 gives two figures. `V = 103,219,200 + 204,800 * MAXLL` does not match its own
buffer table or `vision.py:275-282`. The constants are the source of truth:

| Buffer | Bytes at `MAXLL = 1024` | Scales with `MAXLL` |
|---|---|---|
| `vit.cs` | 2,359,296 | no |
| `vit.sn` | 2,359,296 | no |
| `vit.patches` | 21,676,032 | no |
| `vit.align` | 20,480 * `MAXLL` | yes |
| `vit.abuf` | 20,480 * (`MAXLL` + 1024) | yes, plus a fixed 20,971,520 |
| `vit.slots` (8 slots) | 163,840 * `MAXLL` | yes |
| **Total** | **257,081,344 (245.17 MiB)** | **204,800 * `MAXLL` + 47,366,144** |

So `V(MAXLL) = 47,366,144 + 204,800 * MAXLL`. The slope in the story is right; the constant is
53,304,448 bytes too high. Story 18's 298 MiB share, its `MAXLL = 16863` row, the "60 slabs"
figure and the `PROGRESS.md` entry must be corrected to 245.17 MiB, `MAXLL = 16461` and ~48
slabs. The hardware-free test reads the malloc sizes, so the term cannot drift from the buffers.

## 2. The admission limit comes from a recipe parameter (option b)

A new `resin-recipe` parameter, `align_rows`, defaults to `max_image_tokens` and is what the
admission check refuses against. `create_recipe` (`deploy/models.py:1094-1097`) passes
`vision_config.deepseek.Config::max_image_tokens`, so a new `MAXLL` in `vision.py` moves the
limit with it and the two literals cannot silently part. The Rust camera default stays 1024 so
`tests/test_deepseek_vision_pin.py` keeps passing.

## 3. A refused step becomes a 400 when its vote says "refused"

The vote machinery already exists (`resin/backend/distributed.py:40` `StepRefused`, the
`_resin_step_refused` mark, `runner_step_failure` in `crates/resin-py/src/lib.rs:1197` mapping it
to `ErrorKind::Rejected`). What is missing is the last hop: both isolation paths send
`GenerationEvent::Error` (HTTP 500), not `Rejected` (HTTP 400).

Both sites change:

- `crates/resin-py/src/http_session.rs:613` — `fail_requests` sends `Error` unconditionally.
- `resin/server/distributed.py:177` — `fail_requests(refused, "the runner refused this
  request: ...")` ends as a 500.

The rule: a step failure the Engine classified as a refusal (`ErrorKind::Rejected`, or
`StepRefused` on the coordinated path) is the client's error and becomes HTTP 400 with
`invalid_request_error`. A post-accept failure stays a 500 and still ends the actor. This must be
worded so the gated driving paths (`gaudi_ds41.rs` `check_plan` → `PyValueError` at the gate,
`RANK_FAILED`, `_resin_step_refused`) travel the refusal route and every other failure does not.

## 4. Scope of verification for this round

Implement, then run the checks that work on this host: `cargo test`/`clippy` for the crates that
build here (`resin-recipe`, `resin-gaudi`; `resin-py` does not compile on macOS), `ruff`, `ty`,
and the hardware-free pytest list. Live 8-card criteria stay unmeasured until the user reports a
window to stop the production `ds41-vision` service on typhon.
