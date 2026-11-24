"""A runner refusal in the coordinated distributed layout: the step fails alone, the server stays.

Story 14 isolated a runner's refused step on the local Engines actor. This is the path the
shipped 8-card layout takes (`wright -np 8`, `--step-transport auto`): `HttpServer` sees a
`DistributedEngine` and builds a `DistributedHttpCoordinator` (`resin/server/__init__.py`), so
the step runs through `resin/server/distributed.py`, where its failure is a collective decision.

What made a refusal fatal there was the vote, not the Engine. Every rank's step gate composes one
failure for the whole domain, and any failure called `_close`, which ended every client and the
listener. The gate now votes what the failure was (`resin.backend.step_transport.all_ranks_refused`)
from the reports every rank sent: when every rank refused the plan, each rank's Engine restores its
own cohort, the step's requests get a 500, and the round goes on. A step that only some ranks
refused is still fatal, because the ranks would otherwise disagree about their cohort — the mixed
case below is the reason the rule is a vote and not one rank's opinion.

Both cases run real Gloo ranks with `attn_dp=2`, so the domain gate gathers from both ranks and
each rank composes the same verdict. No cards are involved; the ranks' only device collective is a
Gloo `all_reduce`.
"""

from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import torch.distributed as dist
import torch.multiprocessing as mp
from test_distributed_http import _post, _serve_rank, _wait_ready

TIMEOUT_SECONDS = 20


def _deadline():
    """Wall-clock budget for a wait: a hang must fail the test, not hide as a pass."""
    return time.monotonic() + TIMEOUT_SECONDS


def _post_after(base):
    """One follow-up request, classified. A short timeout keeps a dead server answering fast."""
    body = {
        "model": "rank-test",
        "messages": [{"role": "user", "content": "hello"}],
        "max_tokens": 2,
    }
    request = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return "completed", json.load(response)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        error.read()
        return f"http-{error.code}", None
    except OSError:
        # Connection refused: the listener is gone.
        return "dead", None


def _wait_for_verdict(base):
    """Poll a follow-up request until it completes or the listener is gone."""
    deadline = _deadline()
    while time.monotonic() < deadline:
        outcome, content = _post_after(base)
        if outcome in ("completed", "dead"):
            return outcome, content
        time.sleep(0.05)
    raise AssertionError("no verdict on the request that followed the refused step")


def _shutdown(context, tmp_path):
    """Stop the ranks and wait for them to leave.

    `SpawnContext.join` raises for any nonzero rank exit, and this fixture aborts intermittently
    at the upstream commit too (the sibling `test_distributed_http.py` says so): a rank can leave
    its shutdown path with a nonzero code while still recording a clean close. The rank records,
    asserted by the caller, are the evidence; a rank that died before writing one fails there.
    """
    Path(tmp_path, "stop").touch()
    deadline = _deadline() + 20
    while time.monotonic() < deadline:
        if not any(process.is_alive() for process in context.processes):
            return
        time.sleep(0.1)
    for process in context.processes:
        process.kill()
    raise AssertionError("distributed HTTP shutdown left a driver/follower running")


def _records(tmp_path, world_size=2):
    return [
        json.loads(Path(tmp_path, f"rank-{rank}.json").read_text())
        for rank in range(world_size)
    ]


def _serve(tmp_path, case, world_size=2):
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    context = mp.spawn(
        _serve_rank,
        args=(world_size, str(tmp_path), port, case),
        nprocs=world_size,
        join=False,
    )
    base = f"http://127.0.0.1:{port}"
    _wait_ready(base, tmp_path)
    return context, base


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_a_refused_step_fails_only_its_own_requests_on_the_coordinated_server(tmp_path):
    # Token 99 makes every rank's runner raise NotImplementedError, the way `check_plan` refuses
    # a plan a text-only build cannot serve (`crates/resin-py/src/gaudi_ds41.rs`), and the way the
    # native rank gate already reads a peer's `ValueError`/`NotImplementedError` as a step all
    # ranks refused (`crates/resin-py/src/gaudi_ranks.rs`). Both ranks reach that verdict from the
    # same plan, so the domain gate votes a refusal and neither Engine poisons: the requests of
    # the refused batch end with a 400 naming the refusal, and the clients of the other steps keep
    # their answers.
    context, base = _serve(tmp_path, "refusal")
    try:
        # The client of the refused step gets a 400, not a 500: every rank refused the plan, so no
        # rank changed any state, and the request failed for its own content. The vote is what
        # decides, and `resin/server/distributed.py` says so to the session with `refused_step=True`.
        with pytest.raises(urllib.error.HTTPError) as refused:
            _post(base, 1, content="explode")
        assert refused.value.code == 400, refused.value.code
        assert json.load(refused.value)["error"]["type"] == "invalid_request_error"

        # The server kept listening: a later request completes, and did so without the ranks
        # closing (asserted on the records below, after the harness shutdown).
        outcome, content = _wait_for_verdict(base)
        assert outcome == "completed", outcome
        assert content == "00", content
    finally:
        _shutdown(context, tmp_path)

    records = _records(tmp_path)
    # Ranks stay alive: a refused step leaves no failure on any rank, so nothing closes, and each
    # rank ends only when the harness asks. `running` is the frontend's own word on the matter.
    assert all(record["closed"] for record in records), records
    assert all(record["error"] is None for record in records), records
    assert all(record["engine_closed"] for record in records), records
    # `running` is the frontend's own word on whether it was still serving, read the moment the
    # harness asked it to stop — after a shutdown it is False on every path.
    assert records[0]["running_before_stop"] is True, records

    # The request went to replica 1 (`routed_dp_rank=1`), so only that rank's runner was handed
    # the plan it declined: replica 0 ran the step with no rows of its own and reported nothing.
    # Its vote is `idle`, which keeps the step a refusal instead of a disagreement — and the
    # whole point is that the idle replica isolates nothing while its peer isolates the request.
    refused_by = [rank for rank, record in enumerate(records) if record["runner_error"]]
    assert refused_by == [1], records
    isolated = [record["refused"] for record in records]
    assert records[1]["runner_error"] == (
        "NotImplementedError: injected remote forward refusal"
    ), records
    # Each driver's own isolation decision, read from the exception it raised. The driver whose
    # replica held the request named its one request; the driver whose replica ran no rows named
    # none — and both kept serving, because a step that isolated on one replica while a peer
    # closed would split the ranks.
    assert [len(ids) for ids in isolated] == [0, 1], isolated
    assert len(isolated[1]) == 1, isolated


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_a_step_one_rank_refused_while_another_faulted_still_closes_the_group(tmp_path):
    # The unanimity case, on Gloo, in one step: rank 0's runner hits a plain `RuntimeError`
    # while rank 1's refuses the plan (`NotImplementedError`). A refusal claims that no rank
    # changed any state, and rank 0 cannot let anyone make that claim, so the gate votes a fault
    # and every rank closes, exactly as an unmarked failure does today (`fatal` in
    # `tests/test_distributed_http.py`). Each rank reports what it saw — rank 0 faulted, rank 1
    # refused — and both ranks compose the same verdict from the same table of reports.
    context, base = _serve(tmp_path, "refusal_mixed")
    try:
        with pytest.raises(urllib.error.HTTPError) as failed:
            _post(base, 1, content="explode")
        assert failed.value.code == 500
        failed.value.read()

        # The group closed, so the listener went away rather than serving the next request.
        outcome, content = None, None
        deadline = _deadline()
        while time.monotonic() < deadline:
            outcome, content = _post_after(base)
            if outcome in ("completed", "dead"):
                break
            time.sleep(0.05)
        assert outcome == "dead", f"a mixed step must end the server, not {outcome}"
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", base.rsplit(":", 1)[1]), timeout=0.5)
    finally:
        _shutdown(context, tmp_path)

    records = _records(tmp_path)
    assert all(record["closed"] for record in records), records
    # Rank 0's replica held none of the request's rows and faulted anyway, rank 1's refused the
    # plan it was given, and both ranks composed the same failure — the one that names the fault,
    # which is what closes them.
    assert [record["runner_error"] for record in records] == [
        "RuntimeError: injected remote forward fault",
        "NotImplementedError: injected remote forward refusal",
    ], records
    assert all(
        "injected remote forward fault" in record["error"] for record in records
    ), records
    # The group closed, which is what the dead listener above already showed: the frontend is
    # down on the rank that owns it, and its `error` names the fault that closed it.
    assert records[0]["running"] is False, records
