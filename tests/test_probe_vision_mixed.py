"""The mixed image-and-text probe: what each shape asks, and what its grading accepts.

Hardware-free. The probe talks to a live vision server, so these tests cover the part
that decides what a run means: a clean shape passes, the corruption this probe exists
for fails, and each control shape fails on its own check rather than on another shape's.
"""

from __future__ import annotations

import pytest

from scripts import probe_vision_mixed as probe

PRIMES = "2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71"
# The measured corruption: the image's own label `55` inside the text answer, and a
# garbled tail. `171717` must not pass as the whole word `71`.
CORRUPT = (
    "2, 3, 5, 55, 7, 11, 13,  171717,, 19, 23, 0, 23, 23, 23, 2319, 237\n, "
    "0130 0, 0, 0, 0, 0, 0"
)


def answer(text: str, status: int = 200) -> dict[str, object]:
    return {"status": status, "answer": text, "seconds": 0.1}


def test_a_clean_mixed_pair_passes() -> None:
    clean, problems = probe.assess(
        "mixed",
        {"image": answer("55"), "text": answer(PRIMES)},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert clean, problems


def test_the_measured_corruption_fails_both_checks() -> None:
    """The text answer lost `71` and carries the other request's label, which is the defect."""
    clean, problems = probe.assess(
        "mixed",
        {"image": answer("55"), "text": answer(CORRUPT)},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert not clean
    assert any(probe.LAST_PRIME in problem for problem in problems)
    assert any(probe.LABEL in problem for problem in problems)


def test_a_garbled_seventy_one_does_not_pass_as_the_word() -> None:
    """`171717` holds `71` as a substring, so the grading has to compare whole words."""
    clean, _ = probe.assess(
        "mixed",
        {"image": answer("55"), "text": answer("2, 3, 171717")},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert not clean


def test_a_wrong_image_answer_fails() -> None:
    clean, problems = probe.assess(
        "mixed",
        {"image": answer("42"), "text": answer(PRIMES)},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert not clean
    assert any("wants 55" in problem for problem in problems)


def test_an_http_error_is_a_failed_trial_not_a_crash() -> None:
    clean, _ = probe.assess(
        "mixed",
        {"image": answer("55", 400), "text": answer(PRIMES)},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert not clean


def test_the_text_control_grades_the_primes_alone() -> None:
    """The text shape has no image, so a clean answer is only the primes."""
    clean, problems = probe.assess(
        "text", {"text": answer(PRIMES)}, probe.LABEL, probe.SECOND_LABEL
    )
    assert clean, problems


def test_the_text_text_control_cannot_be_graded_on_labels() -> None:
    """`55` is the eleventh Fibonacci number, so this control asks a different question."""
    clean, problems = probe.assess(
        "text-text",
        {"text": answer(PRIMES), "second": answer("0, 1, 1, 2, 3, 5, 610, 987")},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert clean, problems
    clean, _ = probe.assess(
        "text-text",
        {"text": answer(PRIMES), "second": answer("55")},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert not clean


def test_the_image_image_control_wants_each_image_s_own_label() -> None:
    clean, problems = probe.assess(
        "image-image",
        {"image": answer(probe.LABEL), "second": answer(probe.SECOND_LABEL)},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert clean, problems
    clean, _ = probe.assess(
        "image-image",
        {"image": answer(probe.LABEL), "second": answer(probe.LABEL)},
        probe.LABEL,
        probe.SECOND_LABEL,
    )
    assert not clean


def test_every_shape_asks_the_model_for_something_it_can_grade() -> None:
    """The two labels are not primes, so a text answer that holds one read the image."""
    assert probe.LABEL.isdigit() and probe.LABEL not in PRIMES.split(", ")
    assert probe.SECOND_LABEL.isdigit() and probe.SECOND_LABEL not in PRIMES.split(", ")
    assert probe.LAST_PRIME == PRIMES.split(", ")[-1]


@pytest.mark.parametrize("shape", ["mixed", "text", "text-text", "image-image"])
def test_each_shape_assesses_a_trial_without_raising(shape: str) -> None:
    """`main` calls `assess` with the shape argparse gave it, so each shape must be handled."""
    results = {
        "mixed": {"image": answer(probe.LABEL), "text": answer(PRIMES)},
        "text": {"text": answer(PRIMES)},
        "text-text": {"text": answer(PRIMES), "second": answer("610, 987")},
        "image-image": {
            "image": answer(probe.LABEL),
            "second": answer(probe.SECOND_LABEL),
        },
    }[shape]
    clean, problems = probe.assess(shape, results, probe.LABEL, probe.SECOND_LABEL)
    assert clean, problems
