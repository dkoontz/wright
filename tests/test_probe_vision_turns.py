"""The vision turn probe: its images, its grading, and its report shape.

Hardware-free. The probe talks to a live vision server, so these tests cover the
parts that decide what the report means: the PNG carries the number that the
grading expects, the colour grading accepts a synonym, and a turn body grows the
conversation with one image per turn.
"""

from __future__ import annotations

import json
import struct
import zlib

import pytest

from scripts import probe_vision_turns as probe


def decode_png(data: bytes) -> tuple[int, int, list[bytes]]:
    """Width, height and the raw, still-filtered rows of an RGB PNG."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    width = height = 0
    idat = b""
    pos = 8
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        tag = data[pos + 4 : pos + 8]
        payload = data[pos + 8 : pos + 8 + length]
        if tag == b"IHDR":
            width, height, depth, colour = struct.unpack(">IIBB", payload[:10])
            assert (depth, colour) == (8, 2), "the probe writes 8-bit RGB"
        elif tag == b"IDAT":
            idat += payload
        elif tag == b"IEND":
            break
        pos += 12 + length
    raw = zlib.decompress(idat)
    stride = width * 3 + 1
    return width, height, [raw[y * stride : (y + 1) * stride] for y in range(height)]


def white_pixels(data: bytes) -> int:
    _, _, rows = decode_png(data)
    return sum(row.count(255) for row in rows)


@pytest.mark.parametrize("label", ["1", "5", "12"])
def test_the_image_carries_the_number_the_grading_expects(label):
    width, height, rows = decode_png(
        probe.labeled_png(100, background=(200, 30, 30), label=label)
    )
    assert (width, height) == (100, 100)
    assert len(rows) == 100
    # The filter byte is 0 (none), so a white glyph pixel is three 255 bytes.
    assert (
        white_pixels(probe.labeled_png(100, background=(200, 30, 30), label=label)) > 0
    )
    assert (
        white_pixels(probe.labeled_png(100, background=(200, 30, 30), label=label)) % 3
        == 0
    )


def test_two_labels_differ_so_a_stale_image_shows():
    one = probe.labeled_png(100, background=(200, 30, 30), label="1")
    two = probe.labeled_png(100, background=(30, 60, 200), label="2")
    assert one != two
    # Same background, different number: the difference is the glyph, not the colour.
    assert probe.labeled_png(100, background=(200, 30, 30), label="1") != (
        probe.labeled_png(100, background=(200, 30, 30), label="2")
    )
    # Rectangular images are supported, because real screenshots are not square.
    width, height, _ = decode_png(probe.labeled_png(160, 90, (0, 0, 255), "7"))
    assert (width, height) == (160, 90)


def test_number_grading_separates_correct_wrong_ambiguous_and_empty():
    assert probe.grade("4", "4") == "correct"
    assert probe.grade("The number is 4.", "4") == "correct"
    assert probe.grade("5", "4") == "wrong"
    assert probe.grade("4 or maybe 5", "4") == "ambiguous"
    assert probe.grade("", "4") == "empty"
    assert probe.grade(None, "4") == "empty"
    assert probe.grade("red", "4") == "empty"
    # A digit inside a longer number is not the number asked for.
    assert probe.grade("14", "4") == "wrong"


def test_colour_grading_accepts_a_synonym_and_refuses_another_colour():
    assert probe.grade_colour("Magenta", "magenta") == "correct"
    assert probe.grade_colour("pink", "magenta") == "correct"
    assert probe.grade_colour("grey", "grey") == "correct"
    assert probe.grade_colour("Blue", "cyan") == "wrong"
    assert probe.grade_colour("I cannot tell", "cyan") == "empty"
    assert probe.grade_colour(None, "cyan") == "empty"


def test_every_palette_colour_is_named_by_its_own_answer():
    """A wrong colour answer must mean the wrong image, so no colours may collide."""
    names = [name for name, _ in probe.PALETTE]
    assert len(names) == len(set(names))
    for name in names:
        assert probe.grade_colour(name.capitalize(), name) == "correct"


def test_a_metrics_scrape_sums_the_vision_counters_over_ranks():
    text = "\n".join(
        [
            "# HELP resin:vision_images_total Images run through a vision tower.",
            'resin:vision_images_total{rank="0"} 3.0',
            'resin:vision_images_total{rank="1"} 3.0',
            'resin:vision_cache_hits_total{rank="0"} 1.0',
            'resin:vision_cache_hits_total{rank="1"} 1.0',
            'resin:unrelated_total{rank="0"} 99.0',
        ]
    )
    totals = probe.parse_metrics(text)
    assert totals["resin:vision_images_total"] == 6.0
    assert totals["resin:vision_cache_hits_total"] == 2.0
    assert totals["resin:vision_seconds_total"] == 0.0
    assert "resin:unrelated_total" not in totals


def test_the_chat_url_accepts_a_server_or_a_full_path():
    assert probe.chat_url("http://h:1/v1") == "http://h:1/v1/chat/completions"
    assert (
        probe.chat_url("http://h:1/v1/chat/completions")
        == "http://h:1/v1/chat/completions"
    )
    assert probe.chat_url("http://h:1") == "http://h:1/v1/chat/completions"
    assert probe.origin("http://h:1/v1/chat/completions") == "http://h:1"


def test_argument_checks_refuse_a_negative_run():
    args = probe.parse_args(["http://h:1/v1", "--turns", "3"])
    assert (args.turns, args.question, args.stream) == (3, ["number"], False)
    both = probe.parse_args(["http://h:1/v1", "--question", "number", "colour"])
    assert both.question == ["number", "colour"]
    with pytest.raises(SystemExit):
        probe.parse_args(["http://h:1/v1", "--turns", "0"])
    with pytest.raises(SystemExit):
        probe.parse_args(["http://h:1/v1", "--question", "shape"])
    with pytest.raises(SystemExit):
        probe.parse_args(["http://h:1/v1", "--question", "number", "number"])


def test_labels_are_shuffled_so_a_sequence_cannot_be_guessed():
    """Two ways a label lets a model answer without reading the image.

    A label equal to its position can be copied from the question, and labels that
    form an arithmetic sequence can be guessed by continuing it. Either one makes a
    conversation that has stopped reading new images look correct.
    """
    numbers = [int(label) for label in probe.LABELS]
    assert len(set(numbers)) == len(numbers)
    for position, label in enumerate(numbers, 1):
        assert label != position, "a label equals its own position"
    steps = [b - a for a, b in zip(numbers, numbers[1:])]
    assert len(set(steps)) > 1, "the labels form a regular sequence"
    for kind, (question, _) in probe.QUESTIONS.items():
        assert "{" not in question, f"the {kind} question must not repeat the answer"
        assert "this message" in question


def run_probe(monkeypatch, *extra, reply=None):
    """Run a probe against a stub server, returning the bodies it was sent."""
    sent = []

    def fake_post(url, body, timeout):
        sent.append(json.loads(json.dumps(body)))
        number = len(sent)
        content = reply(number) if reply else "x"
        value = {
            "choices": [{"message": {"role": "assistant", "content": content}}],
            "usage": {"prompt_tokens": 200 * number, "completion_tokens": 1},
        }
        return 200, json.dumps(value).encode(), 0.25

    monkeypatch.setattr(probe, "post_chat", fake_post)
    monkeypatch.setattr(probe, "get_text", lambda url, timeout: None)
    args = probe.parse_args(["http://h:1/v1", *extra])
    report = probe.probe(args, "http://h:1/v1/chat/completions", "model")
    return sent, report


def test_a_growing_run_adds_one_image_per_turn(monkeypatch):
    """Turn k sends k images, and its question is the last message in the request."""
    sent, report = run_probe(
        monkeypatch,
        "--turns",
        "3",
        reply=lambda number: probe.LABELS[number - 1],
    )

    # One image message plus one question message, growing by a pair each turn.
    assert [len(body["messages"]) for body in sent] == [2, 4, 6]
    for body in sent:
        parts = [
            part
            for message in body["messages"]
            for part in message["content"]
            if isinstance(part, dict)
        ]
        images = [part for part in parts if part["type"] == "image_url"]
        assert len(images) == (len(body["messages"]) // 2)
        assert body["messages"][-1]["role"] == "user"
        assert body["messages"][-1]["content"] == probe.QUESTIONS["number"][0]
    assert [turn["number"]["grade"] for turn in report["turns"]] == ["correct"] * 3
    assert [turn["label"] for turn in report["turns"]] == ["14", "3", "27"]
    assert [turn["number"]["expected"] for turn in report["turns"]] == ["14", "3", "27"]
    assert report["turns"][2]["number"]["usage"]["prompt_tokens"] == 600


def test_the_answer_is_graded_against_the_image_it_names(monkeypatch):
    """A model that repeats the previous image's number is wrong, not correct."""
    sent, report = run_probe(
        monkeypatch, "--turns", "3", reply=lambda number: probe.LABELS[0]
    )
    grades = [turn["number"]["grade"] for turn in report["turns"]]
    assert grades == ["correct", "wrong", "wrong"]
    assert [turn["number"]["expected"] for turn in report["turns"]] == ["14", "3", "27"]


def test_both_questions_share_one_turn_and_one_conversation_growth(monkeypatch):
    sent, report = run_probe(
        monkeypatch,
        "--turns",
        "2",
        "--question",
        "number",
        "colour",
        reply=lambda number: "14" if number == 1 else "red",
    )
    # Two questions per turn, so four requests in two turns. Both questions of a turn
    # see the same conversation, which grows by one image message between turns only.
    assert len(sent) == 4
    assert [len(body["messages"]) for body in sent] == [2, 2, 4, 4]
    first, second = report["turns"]
    assert first["number"]["grade"] == "correct"
    assert first["colour"]["grade"] == "correct"
    assert second["number"]["expected"] == "3"
    assert second["background"] == "green"


def test_a_failed_turn_stops_the_run_and_records_the_error(monkeypatch):
    calls = []

    def fake_post(url, body, timeout):
        calls.append(json.loads(json.dumps(body)))
        if len(calls) == 2:
            return 500, b'{"error": {"message": "runner failed"}}', 0.1
        value = {"choices": [{"message": {"content": "7"}}], "usage": {}}
        return 200, json.dumps(value).encode(), 0.1

    monkeypatch.setattr(probe, "post_chat", fake_post)
    monkeypatch.setattr(probe, "get_text", lambda url, timeout: None)
    args = probe.parse_args(["http://h:1/v1", "--turns", "5"])
    report = probe.probe(args, "http://h:1/v1/chat/completions", "model")

    assert len(calls) == 2
    assert len(report["turns"]) == 2
    failed = report["turns"][1]["number"]
    assert failed["status"] == 500
    assert "runner failed" in failed["error"]
    assert report["turns"][1]["server_alive"] is False


def test_an_independent_run_sends_one_image_every_turn(monkeypatch):
    sent, report = run_probe(monkeypatch, "--turns", "3", "--independent")

    assert [len(body["messages"]) for body in sent] == [2, 2, 2]
    assert report["mode"] == "independent"
    assert report["by_index"] == []


def test_the_ask_index_backlog_names_the_image_behind_a_wrong_answer(monkeypatch):
    """The end-of-run questions report which image an answer actually described."""
    sent, report = run_probe(
        monkeypatch,
        "--turns",
        "3",
        "--ask-index",
        reply=lambda number: probe.LABELS[0],
    )
    # Three turn requests, then three by-position requests.
    assert len(sent) == 6
    assert [body["messages"][-1]["content"] for body in sent[3:]] == [
        probe.INDEX_QUESTION["number"].format(image=n) for n in (1, 2, 3)
    ]
    grades = [row["grade"] for row in report["by_index"]]
    assert grades == ["correct", "wrong", "wrong"]
    assert [row["image"] for row in report["by_index"]] == [1, 2, 3]
