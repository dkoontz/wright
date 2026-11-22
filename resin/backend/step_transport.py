"""Rank traffic of serving steps inside one request replica, behind one interface.

A DistributedWorker sends replica commands, gates execution on every rank's
readiness, and checks execution status through a StepTransport. Startup
configuration and driver votes do not use it.

A gate's failure carries a verdict as well as text: `StepFailure.refused` says every rank of the
step's cohort voted that its runner declined the plan and that no rank accepted anything, so the
step changed no state and can be isolated instead of being fatal. `all_ranks_refused` is the one
place that decides it and both transports call it, so every rank of a cohort composes one verdict
from one table of votes. `RankReport` is what each rank contributes: its failure text, whether it
ran any of the step's rows, and whether its own runner said it may have changed state.
"""

from __future__ import annotations

import logging
import os
import secrets
import shutil
import socket
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import torch

from resin.backend.command_transport import CommandTransport
from resin.backend.control_plane import ControlOperation, ControlPlane
from resin.backend.topology import ParallelGroups, RankGroup

logger = logging.getLogger(__name__)


def first_error(group: RankGroup, errors) -> str | None:
    """The first rank's failure as "rank N: error", or None if all ranks agree."""

    return next(
        (
            f"rank {rank}: {error}"
            for rank, error in zip(group.ranks, errors, strict=True)
            if error
        ),
        None,
    )


class StepFailure(str):
    """One coordinated step's failure, as every rank of the domain composes it identically.

    The value is the plain text a step gate always returned — "rank N: <report>", naming the
    lowest failing rank — so everything that treated a gate's failure as a string still reads it
    unchanged. The one addition is `refused`: every rank that ran any of the step's rows refused
    the plan and no rank accepted anything, so the step changed no state anywhere and each rank's
    Engine restored its cohort. See `all_ranks_refused` for the vote and the contract below.
    """

    # Declared, not assigned: a class default would be shadowed by the instance attribute below
    # and would leave the annotation of the attribute unset for a type checker.
    refused: bool

    def __new__(cls, message: str, refused: bool = False) -> "StepFailure":
        failure = super().__new__(cls, message)
        failure.refused = bool(refused)
        return failure


@dataclass(frozen=True, slots=True)
class RankReport:
    """What one rank says about one step, as that rank's worker fills it in.

    `text` is the rank's failure as `resin.backend.distributed._message` renders an exception
    ("NotImplementedError: this build has no vision tower"), or None when the rank's runner
    returned. `idle` says the rank ran none of the step's rows — an attention replica whose
    batch is empty still joins every step of its domain and reports a placeholder run. `fault`
    says this rank's own runner may have changed state: its exception was marked
    `_resin_post_accept`, as `SynapseError` is and as `gaudi_exec::post_accept` marks a device
    fault. See `all_ranks_refused` for how the three fields are read.
    """

    rank: int
    text: str | None = None
    idle: bool = False
    fault: bool = False


def all_ranks_refused(
    reports: Sequence[RankReport], *, refusable: bool = True
) -> StepFailure | None:
    """One coordinated step's failure from the reports its gate gathered, or None if all passed.

    The composed text names the lowest failing rank, as `first_error` composes it, so a fatal
    failure reads exactly as it did before this function existed.

    `refused` — the step is a refusal, not a fault — needs every rank's vote:

    - A rank that reported a failure votes refused only when its report names a plan refusal: a
      plain `ValueError` or `NotImplementedError`. This is the rule the native rank gate already
      applies to a peer's error (`crates/resin-py/src/gaudi_ranks.rs`), so both distributed paths
      give one step one verdict.
    - A rank that reported nothing votes refused only when it ran none of the step's rows. A rank
      that ran rows and returned is a rank whose runner *served* the plan the others declined:
      the ranks would then disagree about their cohort, which no step may do. At least one rank
      must have run rows for the step to count as a refusal at all.
    - Any rank whose report carries a fault (`fault`, or a marked class name in its text) makes
      the step fatal, because a refusal claims that no rank's runner changed any state.

    A step that failed with only idle ranks reporting — nothing ran, and something still went
    wrong — is fatal too: no rank can claim to have declined a plan it was never given.

    `refusable=False` is a step's readiness gate (`prepared`, `acknowledge`), which runs before
    the step's device collectives. There the vote can say nothing about state — a runner's own
    preparation can fail after it changed state — so the verdict is never a refusal and the step
    stays fatal, as it was before this function.

    What a refusal claims, and what the ranks must therefore agree on: no rank's runner changed
    any state, every rank reached the same verdict from the same plan, and each rank's Engine
    restored its own cohort. The gate is the vote of the whole domain — every rank that takes part
    in the step, from whichever request replica its rows came from — so every rank of the step
    casts its bit into one table and every rank reads the same verdict back, which is what decides
    whether a rank keeps its cohort or quarantines it. A driver therefore decides a refusal from
    the step itself, in one synchronous collective, and never by waiting for another driver to
    report: an attention replica with no work of its own joins the step of a peer replica, so a
    step always has its ranks present at its own gate.

    Where the rule can misjudge, and what covers it:

    - The report carries the exception's CLASS NAME, so a runner that marks its class
      `_resin_post_accept` is fatal even when that class derives from `ValueError`: a
      `ValueError` subclass reports its own name, not "ValueError".
    - A mark set on an *instance* of the builtin `ValueError` or `NotImplementedError` cannot
      reach a vote carried as text. The bit covers it: `RankReport.fault` is read from the
      exception itself, on the rank that raised it, and travels beside the text.
    - A rank that never reached the gate is absent from `reports`. That cannot make a step
      unanimous either way, and the transport that lost the rank fails on its own timeout first.
    """

    reports = sorted(reports, key=lambda report: report.rank)
    failed = [report for report in reports if report.text is not None]
    if not failed:
        return None
    rank, report = failed[0].rank, failed[0].text
    refused = (
        refusable
        and any(not rank_report.idle for rank_report in reports)
        and all(_vote_is_refusal(rank_report) for rank_report in reports)
    )
    return StepFailure(f"rank {rank}: {report}", refused=refused)


def _vote_is_refusal(report: RankReport) -> bool:
    """One rank's vote in `all_ranks_refused`; see the rule there."""

    if report.fault:
        return False
    if report.text is None:
        return report.idle
    return _is_plan_refusal(report.text)


def _is_plan_refusal(message: str) -> bool:
    """Whether one rank's report names a runner declining a plan it cannot serve.

    The text after the colon is `str(exc)`, so a plain `ValueError` reports "ValueError: ..."
    and a subclass reports its own class name — which keeps a marked subclass of `ValueError`
    out of the refusal class, as its mark requires.
    """

    return message.startswith(("ValueError:", "NotImplementedError:"))


class StepTransport(Protocol):
    """Commands from a replica driver to its followers, and the step gates.

    Every method that returns a `StepFailure` returns the failure that stops the step, or
    None. A method raises only when the transport itself fails; the worker then treats the
    step as failed on every rank. Commands keep the dictionary layout of CommandTransport.
    """

    def send(self, command: dict) -> None:
        """Driver: send one command to every follower in the replica."""
        ...

    def receive(self) -> dict:
        """Follower: block until the next command from the driver."""
        ...

    def prepared(self, step_id: int, report: RankReport) -> StepFailure | None:
        """Every rank of the domain: the gate before the first device collective."""
        ...

    def finished(self, step_id: int, report: RankReport) -> StepFailure | None:
        """Every rank of the domain: the step's execution status.

        For an enqueued step, the status covers the enqueue and the harvest of
        the previous completion.
        """
        ...

    def acknowledge(self, report: RankReport) -> StepFailure | None:
        """Every rank of the replica: the status of bind, release or metrics."""
        ...

    def gather_bytes(self, payload: bytes) -> list[bytes] | None:
        """Every rank of the replica: gather one bounded byte record per rank.

        Returns every rank's record in rank order, or None on a rank that does not
        receive them (a follower of the socket transport).
        """
        ...

    def finish(self, error: str | None) -> None:
        """Driver: end the engine step; an error poisons every follower."""
        ...

    def close(self) -> None:
        """Release the transport's resources after the close command."""
        ...


class GlooStepTransport:
    """Typed Gloo broadcasts for commands and VALIDATE votes for the gates."""

    def __init__(self, groups: ParallelGroups):
        self.groups = groups
        self._control = ControlPlane(groups.distributed)
        self._wire = CommandTransport(
            groups.distributed, groups.replica.handle, source=groups.replica.source
        )

    def send(self, command: dict) -> None:
        self._wire.send(command)

    def receive(self) -> dict:
        return self._wire.receive()

    def _validate(
        self, group: RankGroup, report: RankReport, *, refusable: bool = True
    ) -> StepFailure | None:
        # The vote carries two bits per rank beside the error text: whether that rank ran any of
        # the step's rows, and whether its own runner said it may have changed state. They travel
        # in the vote's fixed integer record, so a gate of a healthy step still pickles no object.
        votes, errors = self._control.gather(
            group,
            ControlOperation.VALIDATE,
            (int(report.idle), int(report.fault)),
            error=report.text,
        )
        if report.text is None and not any(errors):
            return None
        # The gather returns every rank's own report, in rank order, this rank's included.
        return all_ranks_refused(
            [
                RankReport(rank, error, idle=bool(bits[0]), fault=bool(bits[1]))
                for rank, bits, error in zip(group.ranks, votes, errors, strict=True)
            ],
            refusable=refusable,
        )

    def prepared(self, step_id: int, report: RankReport) -> StepFailure | None:
        return self._validate(self.groups.domain, report, refusable=False)

    def finished(self, step_id: int, report: RankReport) -> StepFailure | None:
        return self._validate(self.groups.domain, report)

    def acknowledge(self, report: RankReport) -> StepFailure | None:
        return self._validate(self.groups.replica, report, refusable=False)

    def gather_bytes(self, payload: bytes) -> list[bytes]:
        group = self.groups.replica
        distributed = self.groups.distributed
        # Snapshot transport is intentionally separate from step packets:
        # bounded, infrequent records without Python object pickling.
        with torch.inference_mode(False):
            size = torch.tensor([len(payload)], dtype=torch.int64)
            sizes = [torch.empty_like(size) for _ in group.ranks]
            distributed.all_gather(sizes, size, group=group.handle)
            capacity = max(int(item.item()) for item in sizes)
            source = torch.zeros(capacity, dtype=torch.uint8)
            source[: len(payload)] = torch.frombuffer(
                bytearray(payload), dtype=torch.uint8
            )
            records = [torch.empty_like(source) for _ in group.ranks]
            distributed.all_gather(records, source, group=group.handle)
        return [
            record[: int(size.item())].numpy().tobytes()
            for record, size in zip(records, sizes, strict=True)
        ]

    def finish(self, error: str | None) -> None:
        self._wire.send({"operation": "finish", "error": error})

    def close(self) -> None:
        pass


StepTransportMode = Literal["auto", "gloo", "socket"]
STEP_TRANSPORTS = ("auto", "gloo", "socket")


def _message(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}"


def create_step_transport(
    groups: ParallelGroups, mode: StepTransportMode = "auto", *, timeout: float
) -> StepTransport:
    """The step transport of this rank's replica; a collective over the replica.

    ``socket`` needs every rank of the replica on one Linux host and one replica per
    communication domain (attention DP 1); ``auto`` uses it when those hold, else Gloo.
    ``timeout`` bounds each wait for another rank, in seconds. Every rank returns the
    same kind of transport, or every rank raises.
    """

    if mode not in STEP_TRANSPORTS:
        raise ValueError(f"step transport must be one of {', '.join(STEP_TRANSPORTS)}")
    replica = groups.replica
    if mode == "gloo" or replica.size == 1:
        return GlooStepTransport(groups)
    facts: list = [None] * replica.size
    groups.distributed.all_gather_object(
        facts,
        (
            socket.gethostname(),
            sys.platform == "linux",
            groups.domain.ranks == replica.ranks,
        ),
        group=replica.handle,
    )
    if not (
        len({host for host, _, _ in facts}) == 1
        and all(linux and alone for _, linux, alone in facts)
    ):
        if mode == "socket":
            raise ValueError(
                "the socket step transport needs every rank of a replica on one Linux "
                "host and attention DP 1"
            )
        return GlooStepTransport(groups)
    try:
        return _connect(groups, timeout)
    except _SetupError as error:
        if mode == "socket":
            raise
        # Every rank saw the same failure, so every rank falls back together.
        logger.warning(f"{error}; the ranks use Gloo")
        return GlooStepTransport(groups)


class _SetupError(RuntimeError):
    pass


def socket_directory(prefix: str = "wright-step-", name: str = "channel") -> str:
    """A new private directory in which a socket path for ``name`` fits the 108-byte limit of
    Unix sockets: in the temporary directory, else in /tmp. The caller removes it."""
    directory = tempfile.mkdtemp(prefix=prefix)
    if len(os.path.join(directory, name).encode()) < 100:
        return directory
    os.rmdir(directory)
    return tempfile.mkdtemp(prefix=prefix, dir="/tmp")


def _connect(groups: ParallelGroups, timeout: float) -> StepTransport:
    from resin._resin import (
        StepChannelDriver,
        StepChannelFollower,
    )
    from resin.backend.socket_transport import SocketStepTransport

    replica = groups.replica
    distributed = groups.distributed
    channel, directory, error = None, None, None
    offer: list = [None]
    if groups.is_driver:
        try:
            directory = socket_directory()
            path = os.path.join(directory, "channel")
            token = secrets.token_bytes(16)
            channel = StepChannelDriver(path, token, list(range(1, replica.size)))
            offer = [(path, token, None)]
        except BaseException as exc:
            error = _message(exc)
            offer = [(None, None, error)]
    try:
        distributed.broadcast_object_list(
            offer, src=replica.source, group=replica.handle
        )
        path, token, failure = offer[0]
        if not groups.is_driver and failure is None:
            try:
                channel = StepChannelFollower(path, token, replica.local_rank, timeout)
            except BaseException as exc:
                error = _message(exc)
        # Every rank learns every setup failure, so that all of them stop together.
        for stage in ("connect", "accept"):
            if stage == "accept" and isinstance(channel, StepChannelDriver):
                try:
                    channel.accept(timeout)
                except BaseException as exc:
                    error = _message(exc)
            errors = [None] * replica.size
            distributed.all_gather_object(errors, error, group=replica.handle)
            failure = first_error(replica, errors)
            if failure:
                raise _SetupError(f"the step channel did not start: {failure}")
    except BaseException:
        if channel is not None:
            channel.close()
        raise
    finally:
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
    return SocketStepTransport(groups, channel, timeout=timeout)


__all__ = [
    "STEP_TRANSPORTS",
    "GlooStepTransport",
    "RankReport",
    "StepFailure",
    "StepTransport",
    "StepTransportMode",
    "all_ranks_refused",
    "create_step_transport",
    "first_error",
]
