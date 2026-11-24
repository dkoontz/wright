# Dispatch spec — a refused step reaches its client as HTTP 400

You are implementing coordinator decision 3 in `goals/vision-tower/evidence/dispatch/decisions.md`.
Read that file first, then the two stories it serves
(`goals/vision-tower/17-refuse-a-request-past-the-aligner-region.md`,
`goals/vision-tower/18-vision-memory-is-not-in-the-reserve.md`) for the context, and
`goals/vision-tower/15-refusal-ends-the-8-card-server.md` for the vote that decides a refusal.

## The defect

A runner that refuses a step without changing state is already distinguished from a failure all
the way down:

- The Engine classifies it `ErrorKind::Rejected` and restores its exact cohort
  (`crates/resin-core/src/engine.rs:1146`), recording the IDs for a frontend that wants them
  (`set_step_failures` / `take_step_failures`, `engine.rs:2010-2021`).
- `runner_step_failure` (`crates/resin-py/src/lib.rs:1197`) reaches `ErrorKind::Rejected` for an
  unmarked refusal and for a coordinated step whose vote says "refused" (`_resin_step_refused`,
  `resin/backend/distributed.py:40-63`).
- Both isolation paths then end those clients with `GenerationEvent::Error`, which the HTTP layer
  turns into **HTTP 500 `server_error`**.

So a client whose request was refused for its own content gets a 500, not a 400. That is wrong, and
it blocks story 18's sixth criterion (a batch row-sum over the region is only detectable at step
time).

The two sites:

- `crates/resin-py/src/http_session.rs:598-641` — `Session::fail_requests` sends `Error`
  unconditionally. Its callers are `fail_refused_requests` (line 645, used by the native HTTP
  actor at `crates/resin-py/src/http.rs:879`) and `SessionCore::fail_requests` (line 1255, used by
  the coordinated path).
- `resin/server/distributed.py:177` — the coordinated driver's
  `self.session.fail_requests(refused, f"the runner refused this request: {refusal}")`.

## What to build

Make the refusal travel as a refusal:

1. A step failure the Engine classified as `ErrorKind::Rejected` — or, on the coordinated path, a
   `StepRefused` — ends its client with `GenerationEvent::Rejected`, which
   `crates/resin-http/src/openai.rs:229,788` already maps to HTTP 400 `invalid_request_error`.
2. Every other step failure keeps `GenerationEvent::Error` (HTTP 500) and still ends the actor,
   exactly as today. Story 14's and story 15's guarantees must not weaken: one client's refusal
   must still fail only that client, and a post-accept failure must still stop the server.

So `fail_requests` gains a way to say which kind it is (a parameter, a small enum, or a second
method — your choice, but it must be obvious at both call sites which one is being used). The
native actor path must pass "rejected" only when `take_refused_requests` returned IDs, which by
construction means the Engine refused that step. Check how the native actor reaches
`fail_refused_requests` (`http.rs:855-900`) and make the classification follow from the Engine's
own record, not from string matching.

For the coordinated path, `StepRefused` is the only class that isolates requests
(`resin/server/distributed.py:155-166`), so it is the refusal case there; a
`DistributedExecutionError` never reaches `fail_requests` because it closes the group.

**Do not** match on message text, and do not classify by the Python exception type of the runner's
error at this layer: the Engine has already decided, and the vote has already been cast.

Also check the streaming path: `openai.rs:407` and `:717` currently fold `Rejected` into a
`server_error` SSE event. Decide whether a post-first-token refusal is even reachable (a refused
step is restored before any token of it is emitted, so it should not be), and if it is not, say
so in a comment rather than changing behaviour. If it is reachable, the Anthropic and OpenAI
stream shapes need the same treatment; report what you found either way.

## Evidence required

Hardware-free tests. The vote machinery is already covered — `tests/test_step_refusal.py`,
`tests/test_distributed_http_refusal.py` — so extend that style rather than inventing a new one.

1. A refused step's client gets `Rejected` (and therefore 400), on the native actor path and on
   the coordinated path.
2. A post-accept failure's client still gets `Error` (500), and the server still stops.
3. A refusal still fails only the refused client; a concurrent request completes. Stories 14 and
   15 already prove this for the isolation step, so this test pins that adding the 400 did not
   change it.

If a test can only be written against a live Gaudi report path (the `SynapseError` /
`gaudi_exec::post_accept` route that `PROGRESS.md` records as still open for story 15), say so
precisely and leave it for the card session; do not fake it.

## Checks you must run and report

- `cargo fmt --all --check`.
- `uv run --no-sync ruff check .` and `uv run --no-sync ty check`.
- `uv run --no-sync python -m pytest -q tests/test_step_refusal.py tests/test_distributed_http_refusal.py`
  and `tests/test_distributed_http.py` (the last is known to abort intermittently at the upstream
  commit; if it does, say so and rerun once).
- `cargo test --locked -p resin-core` (builds on this host).

Two environment facts on this host:

- `resin-py` does **not** compile on macOS, so your `crates/resin-py/src/http_session.rs` change
  cannot be compiled or tested here. Report that as a named gap, with the exact commands a Linux
  host should run.
- The venv's `resin/_resin.abi3.so` is stale, so any test that imports `resin` fails with
  `ImportError: cannot import name 'CachePool'`. Any test you add that needs the extension is
  therefore also a Linux-host gap; prefer a Python-level test of `resin/server/distributed.py`'s
  call, which does not need it, where you can.

## Constraints

- Do not run Gaudi tests, servers or benchmarks. No card work.
- Do not stop or touch the production server on typhon.
- **Do not edit** `crates/resin-py/src/recipe.rs`, `crates/resin-recipe/`,
  `models/gaudi/resin_models_gaudi/deepseek_v41/`, `crates/resin-py/src/gaudi_ds41.rs` or
  `crates/resin-gaudi/`: two other workers own those files in their own worktrees. If your change
  needs one of them, report it instead of editing it.
- Follow repository AGENTS.md conventions. Commit as the user
  (`David Koontz <david@koontzfamily.org>`), short imperative subject. No agent signature.
- `MODIFICATIONS.md` must list any upstream Resin file you change.

## Report back

State: the files changed; how a refusal is now distinguished from a failure, at each of the two
sites; whether the streaming path can see a refusal and what you did about it; the test names and
what each proves; every check you ran with its result; every check you could not run with the
exact reason and the command a Linux host should run.
