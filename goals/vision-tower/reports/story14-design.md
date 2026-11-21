# Story 14 design decision: is a step refusal a distinct error variant?

**Decision: no new `ErrorKind` variant. A step refusal becomes a per-request *report* at the
Python boundary, not a new core error kind.**

## Why

`ErrorKind::Rejected` already means one thing inside the Engine: "no persistent state changed;
the exact cohort is back on the scheduler and the Engine is healthy". `EngineCore` already
applies that rule to a refusal raised from `forward` (`complete_step_with`), and the rule is
right. A new variant would describe the same engine action twice, and it still would not tell
the frontend *which* requests to fail — the information the actor actually lacks.

The gap is at the `resin-py` boundary. `Engine.step` flattens every core error into one Python
exception, so the HTTP actor cannot tell "put these rows back and keep going" from "this engine
is finished". It ends the actor loop with `?` for both, and every in-flight request dies with it.

The distinction therefore belongs in the shape of the frontend result:

- A refusal that the Engine resolved by restoring its cohort is reported as a *value*: the core
  records the refused request IDs, and the actor fails those clients and keeps stepping.
- Any failure that quarantines or poisons the Engine (a device error, a `_resin_post_accept`
  failure, malformed output, a panic in native code) still raises from `Engine.step`, and the
  actor still stops the server loudly.

## The change

- `EngineCore` gains a `step_failures` mailbox, off by default and turned on by an HTTP session
  (the same pattern as `step_reports`). `complete_step_with` fills it in its existing `Rejected`
  branch; `take_step_failures` drains it. Poison clears it, so a report is never read beside a
  dead Engine.
- `Session::fail_refused_requests` drains the mailbox, sends each affected client a terminal
  `GenerationEvent::Error` (HTTP 500), and cancels that request's engine lease. The lease cancel
  matters: the Engine put the rows back on the scheduler, and a row the actor did not retire
  would be dispatched, and refuse, again forever.
- `engines_actor` catches the step error, drains the mailbox, and continues when it named
  requests. When it named none, the failure was fatal, and the actor ends as before — now with a
  log line that says which of the two it chose.

Engines with no session (a bench, a script, plain `Engine.step()` in tests) keep today's
contract: `step()` raises on a refused step. The mailbox is off there.

## Which serving path isolates

| Serving path | Refusal from `forward` | Where decided |
| --- | --- | --- |
| Local Engines actor (`http.rs`, one Engine per served model) | isolated per request | fixed here |
| Replicated model (`http_replicas.rs`, one replica per card, router on rank 0) | replica stops, router ends its requests and routes around it | unchanged by design |
| Coordinated `DistributedEngine` (`resin/server/distributed.py`, the 8-card `wright -np 8` layout) | exits loudly: the step's failure is voted by every rank | **not fixed; needs a card** |

The coordinated path cannot isolate with a local mailbox. Its ranks vote on each step at the
transport's `prepared`/`finished` gates (`resin/backend/step_transport.py`), and a follower
reports a string, so a driver that hid its own refusal would disagree with a peer that reported
a device fault at the same gate. Isolating there needs the gate to carry a "the runner refused
this plan" bit, the way the native executor's gate already does
(`gaudi_ranks.rs:494` treats a peer's `ValueError`/`NotImplementedError` as a step all ranks
refused, and keeps going). That protocol change is the follow-up card.

## Known consequence

A refusal fails every request in the refused step's batch, not just the one that caused it. The
Engine has no "retry this cohort minus one row" policy, and a deterministic raiser (a
`check_plan` refusal) would otherwise be retried forever. A per-request retry policy is a
separate card.

## Criterion 2 (hardware/device errors)

Left loud on purpose: a device failure still poisons the Engine, ends the actor, and exits
`serve()`. The actor now logs which choice it made before it stops, so the log separates an
isolated request failure from a deliberate fatal exit.
