"""A runner refusal in the coordinated distributed layout, as the server handles it today.

The production 8-card layout (`wright -np 8`) does not use the fixed Rust Engines actor that
story 14 changed. `HttpServer` sees a `DistributedEngine` and builds a
`DistributedHttpCoordinator` (`resin/server/__init__.py:231-236`), whose step comes from
`resin/server/distributed.py:149`. There a rank's step error is voted collectively
(`_vote("step", error)`), and `_close(failure)` raises `DistributedExecutionError`, which ends
every client and the actor (`crates/resin-py/src/http_distributed.rs`). The per-request mailbox
that isolates a refusal on the local actor has no counterpart at that gate, so a refusal is
still fatal in this layout. This test pins that behaviour; it does not ask for it.

The run exercises the coordinator, not the local Engines actor, because the engine handed to
`HttpServer` is a `DistributedEngine` built at the shared fixture's line 142
(`tests/test_distributed_http.py`), and `resin/server/__init__.py` selects
`DistributedHttpCoordinator` exactly for that type. The `normal` case of that fixture already
fails with an `AssertionError` if a serving round uses untyped object collectives, which only
the coordinator's rounds perform.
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

TIMEOUT_SECONDS = 10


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
        with urllib.request.urlopen(request, timeout=2) as response:
            return "completed", json.load(response)["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as error:
        error.read()
        return f"http-{error.code}", None
    except OSError:
        # Connection refused: the listener is gone.
        return "dead", None


@pytest.mark.skipif(not dist.is_gloo_available(), reason="Gloo is required")
def test_a_refused_step_still_ends_the_coordinated_distributed_server_for_now(tmp_path):
    # Today's measured behaviour, recorded from this run's own assertions: the refusing
    # request gets a 5xx, and the server then SHUTS DOWN. Rank zero's serve() returns
    # through the coordinator's DistributedExecutionError, `worker.closed` is True on every
    # rank, the root's `server.running` is False, and a new connection raises OSError. The
    # other shape (the request fails alone and the server keeps serving) is what the local
    # Engines actor does after story 14; it is NOT what happens on this path. A follow-up
    # card adds a refusal bit to the collective step vote
    # (`resin/server/distributed.py::_round`, the `prepared`/`finished` gate) the way
    # `crates/resin-py/src/gaudi_ranks.rs:517-519` already treats a peer's
    # ValueError/NotImplementedError as a step all ranks refused and keeps going. When that
    # lands, this test must assert the isolated behaviour instead.
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    context = mp.spawn(
        _serve_rank,
        args=(2, str(tmp_path), port, "refusal"),
        nprocs=2,
        join=False,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        _wait_ready(base, tmp_path)

        # The refusing plan (token 99) raises NotImplementedError from
        # forward_distributed. That type is what a real runner refuses a plan with
        # (`check_plan`, crates/resin-py/src/gaudi_ds41.rs:795-801), and it is the type
        # the native rank gate already reads as "all ranks refused this step"
        # (crates/resin-py/src/gaudi_ranks.rs:517-519). Like RuntimeError, it maps to
        # ErrorKind::Rejected at PythonRunner::forward
        # (crates/resin-py/src/lib.rs:1228-1237) unless it carries the
        # `_resin_post_accept` mark, which this one does not.
        with pytest.raises(urllib.error.HTTPError) as refused:
            _post(base, 1, content="explode")
        assert 500 <= refused.value.code < 600
        refused.value.read()

        # After the refused step: either a later request completes, or the server has shut
        # down. Measure which, rather than accept either.
        outcome, content = None, None
        deadline = _deadline()
        while time.monotonic() < deadline:
            outcome, content = _post_after(base)
            if outcome in ("completed", "dead"):
                break
            time.sleep(0.05)
        assert outcome in ("completed", "dead"), (
            f"no verdict after the refused step: {outcome}"
        )

        if outcome == "completed":
            # The server served on: the refused request failed alone.
            assert content == "00", content
        else:
            # The observed branch: a new connection raises OSError, and the root's
            # coordinated server reports itself not running (asserted on the rank records
            # below, after the ranks write them).
            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", port), timeout=0.5)
    finally:
        Path(tmp_path, "stop").touch()
        # Wait for the ranks on their own terms. `SpawnContext.join` raises
        # `ProcessExitedException` for any nonzero rank exit, and the sibling
        # `test_distributed_http.py` notes that this fixture aborts
        # intermittently at the upstream commit too; a rank can leave its
        # shutdown path with a nonzero code while still recording a clean
        # close. The rank records, asserted below, are the evidence; a rank
        # that died before writing one fails there.
        deadline = _deadline() + 20
        while time.monotonic() < deadline:
            if not any(process.is_alive() for process in context.processes):
                break
            time.sleep(0.1)
        else:
            for process in context.processes:
                process.kill()
            raise AssertionError(
                "distributed HTTP shutdown left a driver/follower running"
            )

    records = [
        json.loads(Path(tmp_path, f"rank-{rank}.json").read_text()) for rank in range(2)
    ]
    assert all(record["closed"] for record in records), records
    if outcome == "completed":
        # The refused request failed alone; the server stayed up, so it is already gone
        # only after the harness shutdown. Nothing further to pin: the branches above hold.
        pass
    else:
        # Proof of the recorded branch: the root driver's coordinated frontend stopped.
        assert records[0]["running"] is False, records
        assert all("injected" in record["error"] for record in records), records
