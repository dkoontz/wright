# A runner refusal ends the 8-card server

As a server operator, I want one bad image request to fail only that request on the serving
layout, so that the other clients of an 8-card server keep their answers.

Found while implementing story 14 (2026-11-20). Story 14 fixed the local Engines actor; this is
the path the shipped server takes.

## The defect

`wright -m <checkpoint> -np 8` with the default `--step-transport auto` builds a
`DistributedEngine`, so `resin/server/__init__.py` builds a `DistributedHttpCoordinator` and the
step runs in Python, not in the Rust actor story 14 fixed. There, a step failure is a collective
decision:

1. `resin/server/distributed.py:145-153` wraps `engine.step()` in `try`, then calls
   `_vote("step", error)`. Any non-`None` failure calls `_close(failure)`.
2. `_close` raises `DistributedExecutionError` on every rank, and
   `crates/resin-py/src/http_distributed.rs` gives every open client a terminal error and ends the
   actor. The listener stops.
3. The runner's refusal is not special there. `PythonRunner::forward`
   (`crates/resin-py/src/lib.rs:1228-1237`) maps an unmarked `NotImplementedError` to
   `ErrorKind::Rejected`, and the Engine restores its cohort, but the vote turns it into a plain
   error string and closes the group anyway.

So a text-only build asked for an image (`check_plan`, `crates/resin-py/src/gaudi_ds41.rs:795-801`)
still ends the whole server, and every other client loses its answer.

## Why story 14's fix cannot reach here

The ranks must agree on what each step was. A driver that hid its own refusal while a peer
reported a device fault at the same gate would leave the ranks disagreeing about the cohort, which
is worse than a clean shutdown. The fix has to carry the distinction across the gate.

## Acceptance criteria

- [ ] Given a plan the runner refuses from `forward` on an 8-card attention-DP server, when a
      client POSTs it, then that request gets a 4xx or 5xx, the server keeps listening, an
      in-flight second client completes, and a later request succeeds.
- [ ] A step failure that is not a refusal (a device fault, a post-accept error) still closes the
      group on every rank, and the log says so.
- [ ] A hardware-free test with real Gloo ranks proves both, the way
      `tests/test_distributed_http.py` does.

## Notes for whoever picks this up

- The native rank gate already has the shape to copy. `crates/resin-py/src/gaudi_ranks.rs:517-519`
  treats a peer's `ValueError` or `NotImplementedError`, or a gate report, as "a step all ranks
  refused", and the follower keeps going. Give the Python step transport's gate the same bit:
  `resin/backend/step_transport.py` and `resin/backend/socket_transport.py`, and the
  `prepared`/`finished` votes in `resin/server/distributed.py::_round`.
- Every rank reaches the same refusal verdict from the same plan, so the bit is a vote, not a
  per-rank opinion. Say that in the code.
- Then delete the temporary pinned-behaviour test that worker 28 adds (its name says
  `..._for_now`), and the last-line note in `check_plan` about ending the server.
- Related: story 14's per-batch consequence. A refusal fails its whole batch's requests; a retry
  policy that drops one row from a cohort is separate work.
