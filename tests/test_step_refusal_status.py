"""Which step failure reaches its client as a 400, read off the source that decides it.

A step the runner refused is the client's error, and a step that failed is ours: 400
`invalid_request_error` against 500 `server_error`. Two callers make that choice, and the choice is
the whole change, so this guard reads the two call sites and the classification each one uses. The
behaviour behind them is measured elsewhere — `tests/test_http_lifecycle.py` for the native actor,
`tests/test_distributed_http_refusal.py` for the coordinated driver,
`crates/resin-http/tests/protocols.rs` for what each terminal event becomes at the wire, and
`tests/test_step_refusal.py` for the vote that decides a refusal. This file needs no extension, no
Gloo and no card, so it runs anywhere: it is the check that survives a host where the suites above
cannot be collected.

The rule the guard holds: the kind comes from a decision already taken upstream — the Engine's
refused-request record on the native path, the gate's `StepRefused` on the coordinated one. It must
never come from the text of a message or the class of the runner's exception, because by the time
`fail_requests` runs, the Engine has chosen and the vote has been cast.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DRIVER = (ROOT / "resin/server/distributed.py").read_text()
SESSION = (ROOT / "crates/resin-py/src/http_session.rs").read_text()
ACTOR = (ROOT / "crates/resin-py/src/http.rs").read_text()
STUB = (ROOT / "resin/_resin.pyi").read_text()
OPENAI_STREAM = (ROOT / "crates/resin-http/src/openai.rs").read_text()
ANTHROPIC_STREAM = (ROOT / "crates/resin-http/src/anthropic.rs").read_text()

# The sentence each streaming site carries, so the guard can tell a reasoned decision about the
# stream shape from a line someone left behind.
STREAM_FINDING = "A refusal cannot reach a stream after its first token"


def _call_in(text: str, attribute: str) -> ast.Call:
    """The one call to `.{attribute}(...)` in `text`, of which there must be exactly one."""

    found = [
        node
        for node in ast.walk(ast.parse(text))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == attribute
    ]
    assert len(found) == 1, [ast.unparse(node) for node in found]
    return found[0]


def test_the_coordinated_driver_names_its_step_a_refusal():
    # `StepRefused` is the only class that reaches the driver's isolation: a
    # `DistributedExecutionError` closes the group in the vote above, and no other exception from
    # `engine.step()` fills `refused`. So the one `fail_requests` call in the driver must say
    # "refused" out loud, and nothing else in the file may call it quietly.
    call = _call_in(DRIVER, "fail_requests")
    assert [(keyword.arg, ast.unparse(keyword.value)) for keyword in call.keywords] == [
        ("refused_step", "True")
    ], ast.unparse(call)
    handled = re.search(
        r"except StepRefused as step:\n[\s\S]*?refused, refusal = step\.refused_requests",
        DRIVER,
    )
    assert handled, "the driver must take the IDs from the StepRefused it caught"
    # The message the driver sends is built from that exception, and only from it: it is what the
    # client reads, and it must not be what decides the status.
    assert "the runner refused this request" in DRIVER


def test_the_native_actor_asks_the_engine_and_never_guesses():
    # The actor's only route to `fail_requests` is `fail_refused_requests`, and that route's only
    # evidence is the Engine's own record. `refused == 0` back means the Engine named no refused
    # request, which is the actor's word to end itself; the classification itself is not in the
    # actor's hands at all.
    assert "fail_refused_requests" in ACTOR
    assert "fail_requests(" not in ACTOR, "the actor must not pick a kind itself"
    refused = SESSION[SESSION.index("pub fn fail_refused_requests") :]
    refused = refused[: refused.index("\n    }")]
    assert "take_refused_requests" in refused, refused
    assert "StepFailureKind::Refused" in refused, refused
    # The pyo3 boundary that the coordinated driver calls maps its one flag onto the two kinds,
    # and nothing else in the crate sends a step failure to a client.
    assert re.search(
        r"if refused_step \{[\s\S]*?StepFailureKind::Refused[\s\S]*?StepFailureKind::Fault",
        SESSION,
    ), "the pyo3 boundary maps its one flag onto the two kinds"
    assert "fail_requests" not in (
        ROOT / "resin/backend/distributed.py"
    ).read_text(), "only the driver that caught a StepRefused ends requests this way"


def test_a_refusal_is_terminal_everywhere_a_terminal_event_is_checked():
    # A 400 that a forwarder does not count as terminal is a 400 followed by a spurious 500: the
    # entry survives the round, the closed-receiver path reports the lost stream, and the router
    # keeps counting a request whose lease is gone or cancels it. `Rejected` ends a request exactly
    # as `Error` does, so the three builders must agree about that.
    forwarders = {
        "SessionCore::process": SESSION,
        "http_distributed": (ROOT / "crates/resin-py/src/http_distributed.rs").read_text(),
        "http_replicas": (ROOT / "crates/resin-py/src/http_replicas.rs").read_text(),
    }
    for name, text in forwarders.items():
        for match in re.finditer(
            r"GenerationEvent::Finished \{ \.\. \}\s*\|[\s\S]{0,400}?\)", text
        ):
            block = match.group()
            assert "GenerationEvent::Error { .. }" in block, (name, block)
            assert "GenerationEvent::Rejected { .. }" in block, (name, block)


def test_a_refused_step_is_a_refusal_and_nothing_else_is():
    # The classification itself, which both callers read: the Engine records the refused step's
    # requests on the branch that restored its cohort, and clears the record on every other branch.
    core = (ROOT / "crates/resin-core/src/engine.rs").read_text()
    refused_branch = re.search(
        r"Err\(error\)\s*\n\s*if error\.kind == ErrorKind::Rejected[\s\S]*?refuse_step",
        core,
    )
    assert refused_branch, "only a Rejected step may record a refusal"
    quarantine = re.search(
        r"Err\(error\) => \{\s*\n\s*return self\.quarantine\(", core
    )
    assert quarantine, "the fault branch must stay the other arm"
    # `refuse_step` records only when a frontend asked for the report, and `quarantine` reaches
    # `poison`, which clears it: an isolated request never comes from a poisoned Engine.
    assert re.search(r"fn refuse_step[\s\S]*?if self\.report_step_failures", core)
    assert re.search(r"fn poison[\s\S]*?self\.step_failures\.clear\(\)", core)


def test_the_stream_shapes_keep_one_error_kind_because_a_refusal_cannot_reach_them():
    # A refused step is restored before any token of it is emitted, so a stream that is already
    # sending cannot be looking at a refusal: only a mid-stream fault can. Both stream shapes fold
    # the two events into one error frame, and this guard pins that the fold is a reasoned decision
    # rather than an oversight. A change here needs a reason, not a rebase.
    assert OPENAI_STREAM.count(STREAM_FINDING) == 2, "chat_stream and the responses stream"
    assert ANTHROPIC_STREAM.count(STREAM_FINDING) == 1
    for text in (OPENAI_STREAM, ANTHROPIC_STREAM):
        folds = re.findall(
            r"GenerationEvent::Error \{ message \} \| GenerationEvent::Rejected \{ message \} =>",
            text,
        )
        assert folds, text
    # The non-streaming path is where the status lives, and it already separates the two.
    protocols = (ROOT / "crates/resin-http/src/protocol.rs").read_text()
    assert re.search(
        r"GenerationEvent::Rejected \{ message \} => \{\s*\n\s*return Err\(RequestFailure::Rejected\(message\)\);",
        protocols,
    )


def test_the_boundary_still_defaults_to_the_server_its_own_error():
    # The pyo3 method's default is the 500: a caller that forgets to say "refused" keeps today's
    # behaviour rather than quietly blaming a client for the server's failure.
    found = re.search(r"def fail_requests\([\s\S]*?\) -> int:", STUB)
    assert found, STUB
    assert "refused_step: bool = False" in found.group(), found.group()
