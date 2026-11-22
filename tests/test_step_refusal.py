"""The step gate's vote: when does a coordinated step count as a refusal, and when a fault?

`resin.backend.step_transport.all_ranks_refused` is the single place that decides it, and both
step transports call it, so every rank of a step composes the same verdict. Each rank votes with
its own `RankReport`: the text of its failure, whether it ran any of the step's rows, and whether
its own runner said it may have changed state. These are the votes themselves; the two distributed
suites (`tests/test_distributed_http.py`, `tests/test_distributed_http_refusal.py`) run the paths.
"""

from resin.backend.step_transport import RankReport, StepFailure, all_ranks_refused

REFUSAL = "NotImplementedError: this build has no vision tower"


def verdict(*reports: RankReport, **vote) -> bool:
    """Whether the gate voted one step a refusal. A step that failed always gives a verdict."""

    failure = all_ranks_refused(list(reports), **vote)
    assert failure is not None, reports
    return failure.refused


def test_a_step_every_rank_refused_is_a_refusal():
    assert verdict(
        RankReport(0, REFUSAL, idle=False), RankReport(1, REFUSAL, idle=False)
    )
    # The text is what a gate always returned: the lowest failing rank, unchanged.
    failure = all_ranks_refused(
        [RankReport(0, REFUSAL, idle=False), RankReport(1, REFUSAL, idle=False)]
    )
    assert failure == f"rank 0: {REFUSAL}"


def test_a_rank_that_served_the_plan_the_others_declined_votes_fatal():
    # Rank 1 returned from the same plan: the ranks disagree about whether it ran, so the step
    # cannot be a refusal — the very disagreement the vote exists to catch.
    assert not verdict(RankReport(3, REFUSAL, idle=False), RankReport(4, None))
    failure = all_ranks_refused(
        [RankReport(3, REFUSAL, idle=False), RankReport(4, None)]
    )
    assert failure is not None and "rank 3:" in failure


def test_a_rank_whose_rows_ran_and_reported_nothing_votes_fatal_even_beside_refusals():
    assert not verdict(
        RankReport(0, REFUSAL, idle=False),
        RankReport(1, REFUSAL, idle=False),
        RankReport(2, None, idle=False),
    )


def test_a_fault_beside_refusals_votes_fatal_and_names_the_lowest_rank():
    for report in (
        "RuntimeError: device hang",
        "AssertionError: shape",
        "SynapseError: card fault",  # marked by class, so its name keeps it fatal
    ):
        assert not verdict(
            RankReport(0, REFUSAL, idle=False), RankReport(1, report, idle=False)
        )
        composed = all_ranks_refused([RankReport(1, report), RankReport(0, REFUSAL)])
        assert composed is not None and composed == f"rank 0: {REFUSAL}"


def test_a_mark_on_an_instance_of_a_builtin_reaches_the_vote_as_a_bit():
    # A plain `ValueError` whose text says the rank accepted the batch first still reads as a
    # refusal in its report: the text carries no mark. `fault` is the bit that decides, read from
    # the exception on the rank that raised it.
    accepted = "ValueError: accepted the batch, then failed"
    assert verdict(
        RankReport(0, REFUSAL, idle=False), RankReport(1, accepted, idle=False)
    )
    assert not verdict(
        RankReport(0, REFUSAL, idle=False),
        RankReport(1, accepted, idle=False, fault=True),
    )


def test_the_rank_that_ran_no_rows_of_a_refused_step_votes_refused():
    # An attention replica whose batch is empty joins every step of its domain with a placeholder
    # run; its runner was never handed the plan, so it cannot vote fatal on that alone.
    assert verdict(RankReport(0, REFUSAL, idle=False), RankReport(1, None, idle=True))


def test_a_step_where_only_idle_ranks_failed_is_fatal():
    # Nothing ran, and something still went wrong: no rank declined a plan it was given.
    assert not verdict(RankReport(0, REFUSAL, idle=True))


def test_a_step_with_no_failure_at_all_has_no_verdict():
    assert all_ranks_refused([]) is None
    assert all_ranks_refused([RankReport(0), RankReport(1, None, idle=True)]) is None


def test_a_readiness_gate_never_votes_a_refusal():
    # `prepared` and `acknowledge` run before the step's collectives, where a runner's own
    # preparation can fail after it changed state.
    assert not verdict(
        RankReport(0, REFUSAL, idle=False),
        RankReport(1, REFUSAL, idle=False),
        refusable=False,
    )


def test_a_report_of_a_class_named_value_error_is_not_a_refusal():
    # `type(exc).__name__` is what the text starts with, so a marked ValueError subclass reports
    # its own name and stays fatal, as its mark requires.
    assert not verdict(RankReport(0, "MyValueError: something"), RankReport(1, REFUSAL))
    assert verdict(RankReport(0, "ValueError: no vision tower"), RankReport(1, REFUSAL))


def test_a_failure_is_a_string_to_everything_that_read_one_before():
    assert bool(StepFailure("rank 0: RuntimeError: x")) is True
    assert StepFailure("rank 0: x", refused=True).refused is True
    assert StepFailure("rank 0: x").refused is False
