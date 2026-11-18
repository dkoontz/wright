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
      in-flight and later requests complete.
- [ ] Given a hardware or device error inside a step, when it happens, then the server
      either exits loudly on purpose or isolates the failure; the log says which.
- [ ] A hardware-free test drives the error path through the actor loop and asserts the
      actor survives.

## Notes for whoever picks this up

- Decide first whether `Error::rejected` from a *step* should be distinguishable from a
  scheduler-time rejection; today one variant covers both.
- Do not fix this by making `check_plan` never raise; that only hides the class.
- Related but separate: the map report `reports/story-validation-map.md`, "The one
  finding that changes the plan", and story 04's fix report.
