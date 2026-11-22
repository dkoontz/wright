"""The Unix-socket StepTransport: replica commands and step gates without Gloo.

The driver of a request replica holds one socket per follower (resin._resin.StepChannelDriver).
Each step is a few small frames in a fixed order:

- CMD(seq): a command in the layout of encode_command, one frame per follower.
- For a forward: PREPARED(seq) from every follower, then GO(seq) from the driver. GO carries the
  group's verdict on the step's readiness — its status names a refusal (story 15) apart from any
  other failure — so that no rank enters a device collective alone. Every report frame (PREPARED,
  ACCEPTED, DONE) leads with the two vote bytes of `step_transport.RankReport` and carries its
  text behind them, which is where a follower's own vote reaches the driver's verdict. After the
  step, ACCEPTED(seq) from every follower. The driver waits for every ACCEPTED before its
  enqueue returns; followers do not wait for the driver.
- For bind, release and metrics: DONE(seq) from every follower.
- For a metrics snapshot: BYTES(seq) with each follower's record.

A successful engine step sends nothing more; a failed one sends a finish command with the
error. Each side checks the kind and sequence of every frame. A follower or driver that exits
closes its sockets, and the other side's next read or write fails.
"""

from __future__ import annotations

import math

import numpy as np

from resin.backend.command_transport import decode_command, encode_command
from resin.backend.step_transport import RankReport, StepFailure, all_ranks_refused
from resin.backend.topology import ParallelGroups

_CMD = 2
_PREPARED = 3
_GO = 4
_ACCEPTED = 5
_DONE = 6
_BYTES = 7


def _bytes(array: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(array).reshape(-1).view(np.dtype(np.uint8))


def _text(text: str | None) -> list[np.ndarray]:
    return [] if not text else [np.frombuffer(text.encode(), np.uint8)]


# The status of the driver's GO frame: a step that stopped, and one that stopped because every
# rank refused it. A follower reads the refusal there, since the GO is the one frame whose payload
# is the group's verdict instead of one rank's report.
_FAILED = 1
_REFUSED = 2


def _status(failure: StepFailure | None) -> int:
    return 0 if failure is None else (_REFUSED if failure.refused else _FAILED)


# The two bytes every report carries before its text: `idle`, then `fault`. They fill in
# `step_transport.RankReport`, whose fields decide the vote; a frame's status only says whether
# the rank failed at all, so a healthy gate stays a fixed-size header and no object pickling.
_REPORT_HEADER = 2


def _report_pieces(report: RankReport) -> list[np.ndarray]:
    return [
        np.array([int(report.idle), int(report.fault)], dtype=np.uint8),
        *_text(report.text),
    ]


def _report_from(status: int, payload: np.ndarray, rank: int) -> RankReport:
    if payload.size < _REPORT_HEADER:
        raise ValueError("a step report frame ended before its vote")
    return RankReport(
        rank,
        payload[_REPORT_HEADER:].tobytes().decode() if status else None,
        idle=bool(payload[0]),
        fault=bool(payload[1]),
    )


class _Frame:
    """Reads encode_command's arrays back from one received payload."""

    def __init__(self, payload: np.ndarray):
        self.payload, self.offset = payload, 0

    def take(self, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
        size = math.prod(shape) * dtype.itemsize
        if size == 0:
            return np.empty(shape, dtype)
        end = self.offset + size
        if end > self.payload.size:
            raise ValueError("a replica command frame ended early")
        piece = self.payload[self.offset : end]
        self.offset = end
        if dtype == np.uint8:
            # A view: each received frame owns new storage.
            return piece.reshape(shape)
        return piece.view(dtype).reshape(shape).copy()

    def finish(self) -> None:
        if self.offset != self.payload.size:
            raise ValueError("a replica command frame has trailing bytes")


class SocketStepTransport:
    """StepTransport over a connected step channel; see the module docstring."""

    def __init__(self, groups: ParallelGroups, channel, *, timeout: float):
        if groups.domain.ranks != groups.replica.ranks:
            raise ValueError("the socket step transport serves one replica per domain")
        self.groups, self.timeout = groups, timeout
        self._channel = channel
        self._driver = groups.is_driver
        self._local = groups.replica.local_rank
        self._seq = 0
        # A command that arrived while a follower waited for GO: the driver stopped the step.
        self._held = None

    def _send(self, kind, seq, status, pieces, what) -> None:
        try:
            self._channel.send(kind, seq, status, pieces, self.timeout, what)
        except BaseException:
            # A failed write can leave part of a frame in a socket: nothing may follow it.
            self._channel.close()
            raise

    def send(self, command: dict) -> None:
        self._seq += 1
        arrays = [_bytes(array) for array in encode_command(command)]
        self._send(_CMD, self._seq, 0, arrays, f"the {command['operation']} command")

    def receive(self) -> dict:
        if self._held is not None:
            (kind, seq, _, payload), self._held = self._held, None
        else:
            kind, seq, _, payload = self._channel.receive(None, "the next command")
        if kind != _CMD or seq != self._seq + 1:
            raise RuntimeError(
                f"step channel protocol error: wanted command {self._seq + 1}, "
                f"got kind {kind} with sequence {seq}"
            )
        self._seq = seq
        frame = _Frame(payload)
        command = decode_command(frame.take)
        frame.finish()
        return command

    def _collect(
        self, kind: int, report: RankReport, what: str, *, refusable=True
    ) -> StepFailure | None:
        """The driver's verdict of one gate: its own report and every follower's."""

        replies = self._channel.gather(kind, self._seq, self.timeout, what)
        return all_ranks_refused(
            [report]
            + [
                _report_from(status, payload, rank) for rank, status, payload in replies
            ],
            refusable=refusable,
        )

    def _reply(
        self, kind: int, report: RankReport, what: str, *, refusable=True
    ) -> StepFailure | None:
        """A follower's report of one gate: its text and its two bits, sent to the driver.

        The reply returns this rank's own verdict, which is all a follower of one rank can vote:
        what its runner reported, whether it ran any of the step's rows, and whether it said it
        may have changed state. The driver composes the group's verdict from every one of these
        votes, and a follower that is wrong about its peers is corrected by the driver's `finish`
        command, which poisons it. A follower owns no Engine and no requests, so its own verdict
        decides only whether this rank keeps its cohort.
        """

        self._send(
            kind, self._seq, 1 if report.text else 0, _report_pieces(report), what
        )
        return all_ranks_refused([report], refusable=refusable)

    def prepared(self, step_id: int, report: RankReport) -> StepFailure | None:
        what = f"GO of step {step_id}"
        if self._driver:
            try:
                failure = self._collect(
                    _PREPARED, report, f"PREPARED of step {step_id}", refusable=False
                )
            except BaseException as exc:
                # Stop the followers that are still there before raising.
                text = f"rank {self.groups.rank}: {type(exc).__name__}: {exc}"
                try:
                    self._send(_GO, self._seq, _FAILED, _text(text), what)
                except BaseException:
                    pass
                raise
            self._send(
                _GO,
                self._seq,
                _status(failure),
                _text(failure),
                what,
            )
            return failure
        self._reply(_PREPARED, report, f"PREPARED of step {step_id}")
        frame = self._channel.receive(self.timeout, what)
        kind, seq, status, payload = frame
        if kind == _CMD and seq == self._seq + 1:
            # The driver ended the step without GO; its command (a finish with the error) is next.
            self._held = frame
            return StepFailure(f"the driver stopped step {step_id} before it began")
        if kind != _GO or seq != self._seq:
            raise RuntimeError(
                f"step channel protocol error: wanted {what} (sequence {self._seq}), "
                f"got kind {kind} with sequence {seq}"
            )
        if not status:
            return None
        message = payload.tobytes().decode() or "failed"
        return StepFailure(message, refused=status == _REFUSED)

    def finished(self, step_id: int, report: RankReport) -> StepFailure | None:
        """Driver: the verdict of the completion gate. Follower: its own report of it.

        A follower votes alone here, so its verdict is local: what its runner reported, whether it
        ran rows, whether it said it may have changed state. The group's verdict still decides what
        the rank does with it, because a follower cannot start a step the driver has not commanded,
        and the driver's next frames carry that verdict: a refused step ends with no `finish` (a
        refusal, story 15), any other failure sends a `finish` with the error, which poisons this
        rank like every other. A rank whose own report cast a fault could not have made a group
        refusal anyway: `all_ranks_refused` reads that bit as fatal on the driver's table.
        """

        what = f"ACCEPTED of step {step_id}"
        if self._driver:
            return self._collect(_ACCEPTED, report, what)
        return self._reply(_ACCEPTED, report, what)

    def acknowledge(self, report: RankReport) -> StepFailure | None:
        if self._driver:
            return self._collect(_DONE, report, "DONE", refusable=False)
        return self._reply(_DONE, report, "DONE", refusable=False)

    def gather_bytes(self, payload: bytes) -> list[bytes] | None:
        if self._driver:
            replies = self._channel.gather(_BYTES, self._seq, self.timeout, "BYTES")
            return [payload, *(record.tobytes() for _, _, record in replies)]
        self._send(_BYTES, self._seq, 0, [np.frombuffer(payload, np.uint8)], "BYTES")
        return None

    def finish(self, error: str | None) -> None:
        if error:
            self.send({"operation": "finish", "error": error})

    def close(self) -> None:
        self._channel.close()


__all__ = ["SocketStepTransport"]
