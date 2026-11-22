# Story 15 design decision: what does a step gate's failure say about the step?

**Decision: the gate's failure carries a *vote*, not one rank's opinion. Every rank of the step
reports three things — its failure text, whether it ran any of the step's rows, and whether its own
runner said it may have changed state — and a step is a refusal only when every rank declined the
plan and no rank cast a fault.** The vote lives in one function,
`resin/backend/step_transport.py::all_ranks_refused`, which both step transports call.

Story 14 fixed the local Engines actor (`reports/story14-design.md`). This card is the coordinated
8-card path that card named as "not fixed; needs a card".

## Why a vote, and why three facts per rank

Story 14's mailbox cannot work here. Its ranks decide a step *together* at the transport gates, and
a driver that quietly kept serving while a peer reported a device fault at the same gate would
leave the ranks disagreeing about their cohort — cache pages owned by one rank and quarantined by
another. So the distinction has to cross the gate.

Reading only the failure *text* is the obvious rule, and it is the one the native rank gate already
uses (`crates/resin-py/src/gaudi_ranks.rs:517-519` treats a peer's `ValueError`/`NotImplementedError`
as a step all ranks refused). Text alone has two holes, and each needs one of the other two bits:

- **A rank that reported nothing.** With attention DP, the replica that owns the request can refuse
  it while the replica that owns none of its rows runs a placeholder step and reports nothing. Text
  alone reads that as a disagreement (fatal). The `idle` bit says what actually happened: that rank
  was never handed the plan, so it cannot vote against the refusal — and it also cannot be the
  reason a step looks unanimous when nothing ran at all.
- **A rank whose runner accepted the request and then raised a plain `ValueError`.** The report
  carries `type(exc).__name__`, so the text looks exactly like a refusal. The `fault` bit is read
  from the exception itself, on the rank that raised it, where a `_resin_post_accept` mark still
  exists — a mark set on an *instance* cannot survive being turned into text, and only the class
  mark travels in the text. `SynapseError` and `gaudi_exec::post_accept` mark by class, so both
  routes cover the same case.

A step where every rank was idle but something still failed is fatal: no rank declined a plan it
was given.

## Where the rule lives, and where it can misjudge

`all_ranks_refused` is the only place that decides. `RankReport` is the input;
`StepFailure(str)` is the output — a `str` subclass, so every caller that treated a gate's failure
as a string still reads it unchanged, plus one `refused` bit.

- A readiness gate (`prepared`, `acknowledge`) runs before the step's device collectives, where a
  runner's own preparation can fail after it changed state. It passes `refusable=False` and never
  votes a refusal; those gates stay fatal exactly as before.
- A `ValueError` *subclass* reports its own class name, so a marked subclass stays fatal even
  though its base is a refusing class. That is the intended reading of the class rule.
- A mark set on an instance of a builtin `ValueError` votes refused on its text alone; the fault
  bit is what covers it, and the bit is only trustworthy on the rank that raised. A backend that
  cannot say whether it changed state must mark its *class*.
- A rank that never reached the gate is absent from the table, which cannot make a step unanimous
  either way; the transport that lost the rank fails on its own timeout first.

## Where the consequence lives

The gate is a collective over the whole domain, so a rank votes the step it is actually in —
including an idle replica's ranks, which join a peer replica's step. Each driver therefore decides
a refusal from its own step, in one synchronous collective, and never by waiting for another
driver to report. Story 15's first draft did wait ("pending the other drivers' step votes"), and a
driver whose peers had no step of their own to run with waited forever: the vote must be the
step's, not the replica group's.

`DistributedEngine.step` then checks two promises and raises:

1. `_step_refused` — every rank of the step voted refused.
2. `not self.local.poisoned` — this rank's Engine really did restore its cohort (a runner that
   wrote something, or a `release` that failed, poisons it and keeps the step fatal).

It raises `StepRefused`, which carries the request IDs the Engine restored. The serving loop
(`resin/server/distributed.py`) fails exactly those requests through the session and votes no
error, so a driver whose step genuinely failed still closes everyone. A refused step sends no
`finish` command, because a follower reads one as a poison.

`StepRefused` is a `DistributedExecutionError` subclass with the two marks set as a pair, so a
reader that consults marks (`crates/resin-py/src/runner.rs::runner_step_failure`) learns the truth
rather than a stale default. No Engine ever sees it: this rank's Engine had already restored its
cohort before the step ended.

## The two paths, side by side

| Serving path | Refusal from `forward` | Where decided |
| --- | --- | --- |
| Local Engines actor (`http.rs`) | isolated per request | story 14 |
| Replicated model (`http_replicas.rs`) | replica stops, router routes around it | unchanged by design |
| Coordinated `DistributedEngine` (`resin/server/distributed.py`, `wright -np 8`) | **isolated per step: every rank votes, each driver fails its own share** | this card |

## What was found on the way

The coordinated path had never drained the Engine's refused-request record: only the Rust HTTP
session turned the record on. `DistributedEngine` now turns it on for its own Engine
(`track_request_failures`) and drains it in a `finally`, pass or fail, so a step that never started
cannot carry an older step's IDs into a later exception.

`Session::fail_requests(ids, message)` is the old `fail_refused_requests` split in two: the
coordinated loop already knows the IDs (it took them from the exception), while the Rust actor
still asks the Engine for them.

## Test evidence

| Suite | What it pins |
| --- | --- |
| `tests/test_step_refusal.py` (new) | the rule itself: refusal, disagreement, fault bit, idle vote, readiness gate, class-name edge cases |
| `tests/test_distributed_http_refusal.py` (rewritten) | the two acceptance criteria, on real Gloo ranks with `attn_dp=2`: isolated and still serving, and a mixed step that closes the group |
| `tests/test_distributed.py::test_real_tp_cp_ep_and_attn_dp_processes` `step_refusal` case | all eight ranks: no Engine poisoned, the owning driver isolated one request, the idle driver isolated none, followers decided nothing |
| `tests/test_step_transport.py` | both transports carry the same two bits, and the frame protocol still holds |
