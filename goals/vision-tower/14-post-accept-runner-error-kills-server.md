# A runner error after accept kills the server

As a server operator, I want one bad request to fail only that request, so that other
clients keep their answers.

Found during story 04 work (2026-11-19). No other story owns it.

## The defect

If the runner raises from `forward` *after* the Engine accepted the request, the whole
server dies, not just the request. The chain, all verified in source:

1. The runner raises `PyNotImplementedError` / `PyValueError` from `forward` — for
   example `check_plan` in `crates/resin-py/src/gaudi_ds41.rs:795-808`.
2. `crates/resin-py/src/lib.rs:1448` routes it through `fail_output` (`lib.rs:1528-1547`).
   `runner_error_is_post_accept` (`crates/resin-py/src/runner.rs:203-211`) returns false,
   so the error becomes `core::Error::rejected`.
3. A rejected execution puts the rows back on the scheduler
   (`crates/resin-core/src/engine.rs:1129-1140`, `scheduler.rs:189-195`) and returns `Err`.
4. `engine.step` propagates the `Err` to the actor loop, which ends with `?`
   (`crates/resin-py/src/http.rs:856-870`). The thread prints
   `[resin-http] inference actor failed: ...` and the server returns from `run_server`.
   Every in-flight request dies with it.

Admission-time refusals are correct and different: they become HTTP 400
(`crates/resin-py/src/http_session.rs:1060-1073`,
`crates/resin-http/src/openai.rs:774-790`). The gap is only the post-accept path.

Why it matters now: story 04 makes the runner accept multi-image plans, so the known
post-accept raisers shrink. Any future runner-side refusal (a plan the runner cannot
serve, a device error mid-step) still takes the server down.

## Acceptance criteria

- [ ] Given a plan that makes the runner raise from `forward`, when I POST it, then that
      request gets an error response (any 4xx/5xx), the server stays up, and other
      in-flight and later requests complete. Measured 2026-11-20, hardware-free, on the local
      Engines actor, and confirmed on a Linux host: a `NotImplementedError` from `forward` gives
      the refusing client a 500, the actor, its listener, and a second streaming client all
      survive, and later requests complete (`tests/test_http_lifecycle.py`, 4 new tests; 28
      passed there, run twice). NOT true on the 8-card layout: `tests/
      test_distributed_http_refusal.py` measures 500 then ConnectionRefused with
      `server.running` False on the root rank — the refusal still ends that server, and
      `15-refusal-ends-the-8-card-server.md` owns the rest. Keep this box unchecked until
      story 15 lands or the layout is proven otherwise.
- [x] Given a hardware or device error inside a step, when it happens, then the server
      either exits loudly on purpose or isolates the failure; the log says which. Left loud on
      purpose, and now named in the log: an unmarked, post-accept, or poisoned failure ends the
      actor with "isolating no request, ending the actor and stopping the server"; a refusal names
      the requests it isolated instead. See `reports/story14-design.md`.
- [x] A hardware-free test drives the error path through the actor loop and asserts the
      actor survives. Both error classes now have one: the existing
      `test_actor_failure_stops_listener_and_propagates_from_serve` (fatal, with a new log
      assertion) and the four new isolation tests.

## Notes for whoever picks this up

- Decide first whether `Error::rejected` from a *step* should be distinguishable from a
  scheduler-time rejection; today one variant covers both. Answered 2026-11-20: no new variant,
  and the distinction lives in a per-request report instead. `reports/story14-design.md`.
- Do not fix this by making `check_plan` never raise; that only hides the class.
- Related but separate: the map report `reports/story-validation-map.md`, "The one
  finding that changes the plan", and story 04's fix report.

## Result (partly done, 2026-11-20)

A runner refusal that leaves the Engine intact is now reported as a value, not an exception type:
`EngineCore` keeps the refused step's request IDs in a `step_failures` mailbox, the HTTP actor
drains it, fails those clients with a 500, and keeps stepping. A failure that poisons the Engine
or quarantines its resources still ends the actor, now with a log line that names the choice.

Two things stay open on purpose. A refusal fails every request in its step's batch, not just the
offender; the Engine has no retry-cohort-minus-one policy, and a deterministic raiser would
otherwise refuse forever. And the 8-card server does not run the actor this story fixed. That path
is now `15-refusal-ends-the-8-card-server.md`.
