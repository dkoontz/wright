"""The server's start-up checks, all of them provable with no card, no checkpoint volume and no
weight read (story 13, criterion 4). Each rule gets a pass case and a fail case, and each fail
case names the flag, the preset's value and the value the operator gave.

The rules live in `deploy/models.py` (`validate_gaudi_options` and its two helpers) and run from
`deploy/serving.py`'s `_validate`, which every start-up path calls before it claims a card. The
third rule, the step-table naming, is `models/gaudi/resin_models_gaudi/deepseek_v41/model.py`'s
`_check_step_tables`; `tests/test_ds41_draft_binds.py` guards its naming from the source, and
this file checks the message it produces.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from deploy.models import (
    check_context_length,
    get_model,
    validate_gaudi_options,
)

DS41 = "deepseek_v41-gaudi2"


def options(spec, **overrides):
    """`validate_gaudi_options`' keyword arguments for a preset, with overrides."""
    settings = {
        "max_batch_size": spec.max_batch_size,
        "prefill_chunk_size": spec.prefill_chunk_size,
        "draft_tokens": spec.draft_tokens,
    }
    return {**settings, **overrides}


# ---------------------------------------------------------------- rule: context length


def test_the_preset_context_needs_no_higher_preset() -> None:
    """A preset serving the context it pins passes: no run is asked to fit a bigger one."""
    for name in ("deepseek_v41-gaudi2", "glm5_3_flash-gaudi2", "glm5_3_flash-gaudi2-256k"):
        spec = get_model(name)
        check_context_length(spec, spec.context_length)
        validate_gaudi_options(spec, context_length=spec.context_length, **options(spec))


def test_a_context_above_the_preset_names_the_flag_and_both_values() -> None:
    """Nothing in a runner caps a context with a number of its own, so the preset's pinned
    context is the bound: a longer one is a different preset (`choose_preset` picks
    `glm5_3_flash-gaudi2-256k` for a long GLM context today). DeepSeek-V4.1 has two such
    bounds, one per card count, because the memory a long context needs is a rank-count
    question (see `deploy/models.py`)."""
    for preset, given in ((DS41, 1_200_000), (f"{DS41}-tp4", 600_000)):
        spec = get_model(preset)
        with pytest.raises(ValueError, match=f"--context-length is given {given:,}") as raised:
            check_context_length(spec, given)
        assert f"{spec.context_length:,}" in str(raised.value)  # the preset's value
        assert "preset" in str(raised.value)  # and what to do instead
        with pytest.raises(ValueError, match="--context-length"):
            validate_gaudi_options(spec, context_length=given, **options(spec))


def test_a_context_below_the_preset_stays_the_preset_sliding_window() -> None:
    """A shorter context builds the same geometry (the tables grow with the context, and a
    shorter one costs nothing), so it is not this check's business."""
    spec = get_model(DS41)
    validate_gaudi_options(spec, context_length=8192, **options(spec))


# ------------------------------------------------- rule: a draft count the weights reject


def ds41_checkpoint(tmp_path: Path, block: int) -> Path:
    """A DeepSeek-V4.1 checkpoint directory whose ``config.json`` holds only the field this
    check reads (``detect.py`` accepts a directory by that name; the extra keys a runner wants
    would need the full pinned config)."""
    path = tmp_path / "ds41"
    path.mkdir()
    (path / "config.json").write_text(
        json.dumps({"text_config": {"dspark_block_size": block}})
    )
    return path


def test_drafts_within_the_checkpoint_block_pass(tmp_path) -> None:
    """``--spec-draft-n-max 1..5`` of a block-5 checkpoint is what the preset's own range
    allows, so the check accepts it before the weights are read."""
    checkpoint = ds41_checkpoint(tmp_path, 5)
    spec = get_model(DS41)
    for drafts in range(6):
        validate_gaudi_options(
            spec, checkpoint=checkpoint, **options(spec, draft_tokens=drafts)
        )


def test_drafts_above_the_checkpoint_block_name_the_block(tmp_path) -> None:
    """The preset accepts drafts 0..5 without reading anything; the checkpoint's own block size
    is the further bound, and the message names the flag and both values."""
    checkpoint = ds41_checkpoint(tmp_path, 2)
    spec = get_model(DS41)
    with pytest.raises(ValueError, match="dspark_block_size") as raised:
        validate_gaudi_options(
            spec, checkpoint=checkpoint, **options(spec, draft_tokens=5)
        )
    assert "--draft-tokens is given 5" in str(raised.value)
    assert "blocks of 2" in str(raised.value)


def test_drafts_beyond_the_preset_range_need_no_checkpoint() -> None:
    """The family's own range (DSpark drafts blocks of 5, so 0..5) rejects 6 whatever the
    checkpoint says; this is the check the CLI's ``--spec-draft-n-max`` reaches."""
    spec = get_model(DS41)
    with pytest.raises(ValueError, match="--draft-tokens"):
        validate_gaudi_options(spec, **options(spec, draft_tokens=6))


def test_an_unreadable_checkpoint_is_left_to_its_runner(tmp_path) -> None:
    """A start-up reads a checkpoint's ``config.json`` here only to be earlier than the runner.
    A directory it cannot parse is the runner's to report, after the card opens."""
    empty = tmp_path / "not-a-checkpoint"
    empty.mkdir()
    spec = get_model(DS41)
    validate_gaudi_options(spec, checkpoint=empty, **options(spec, draft_tokens=5))


# ------------------------------------- rule: the flags a preset rejects, checked before a card


def test_a_flag_the_runner_rejects_is_refused_without_a_card() -> None:
    """The combinations `validate_gaudi_options` already owned stay refused here, and this is
    the same call every start-up path makes before it claims a card."""
    for name, overrides, match in (
        ("deepseek_v41-gaudi2", {"draft_tokens": 6}, "--draft-tokens"),
        ("deepseek_v41-gaudi2", {"prefill_chunk_size": 1024}, "--prefill-chunk-size"),
        ("deepseek_v41-gaudi2", {"max_batch_size": 65}, "max-batch-size of 64"),
        ("glm5_3_flash-gaudi2", {"draft_tokens": 9}, "--draft-tokens"),
        ("qwen3_5-gaudi2", {"draft_tokens": 4}, "--draft-tokens"),
    ):
        spec = get_model(name)
        with pytest.raises(ValueError, match=match):
            validate_gaudi_options(spec, **options(spec, **overrides))


# ------------------------------------------- the server's own entry point into those checks


class Parser:
    """`argparse.ArgumentParser.error` as a start-up calls it: report the usage error, then stop."""

    def __init__(self) -> None:
        self.messages: list[str] = []

    def __call__(self, message: str):
        self.messages.append(message)
        raise SystemExit(2)


def served(tmp_path: Path, *extra: str, model: str = DS41):
    """Run the checks every `deploy.serving` start-up runs, for a pinned DeepSeek preset, with
    no card and no weight. Returns the message list and the exit of `_validate`, whose parser
    error is recorded instead of printed. The checkpoint holds the one config field the draft
    check reads."""
    from deploy import serving

    checkpoint = ds41_checkpoint(tmp_path, 5)
    return started(serving, checkpoint, *extra, model=model)


def started(serving, checkpoint: Path, *extra: str, model: str = DS41):
    parser = serving.argument_parser()
    kept = Parser()
    parser.error = kept  # type: ignore[method-assign]
    args = parser.parse_args(
        ["--model", model, "--checkpoint", str(checkpoint), *extra]
    )
    try:
        serving._validate(parser, args, serving.get_model(args.model))
    except SystemExit:
        pass
    return kept.messages, args


def test_the_server_refuses_a_context_above_the_preset_without_a_card(tmp_path) -> None:
    """A `--ctx-size 600000` start-up of the 4-card preset (524,288 tokens) exits non-zero at the
    check, and its message names the flag and both values (the CLI passes `-c` as
    `--context-length`). The 4-card preset is the preset that bound can bind: the 8-card one serves
    the model's own `max_position_embeddings`, which is twice as long again."""
    messages, _ = served(tmp_path, "--context-length", "600000", model=f"{DS41}-tp4")
    assert messages, "the start-up reached its load"
    assert "--context-length" in messages[0]
    assert "524,288" in messages[0] and "600,000" in messages[0]


def test_the_server_refuses_a_flag_the_runner_rejects_without_a_card(tmp_path) -> None:
    """`--spec-draft-n-max 6` of the same preset: refused at the same point, before any card."""
    messages, _ = served(tmp_path, "--draft-tokens", "6")
    assert messages and "--draft-tokens" in messages[0]


def test_the_server_refuses_drafts_the_checkpoint_rejects_without_a_card(tmp_path) -> None:
    from deploy import serving

    messages, _ = started(serving, ds41_checkpoint(tmp_path, 2), "--draft-tokens", "5")
    assert messages and "dspark_block_size" in messages[0]


def test_the_server_accepts_the_preset_configuration(tmp_path) -> None:
    """The preset's own settings, drafts 5 included, pass the checks: the boot matrix cells of
    story 13 reach their weight load, not a refusal here."""
    messages, args = served(tmp_path, "--draft-tokens", "5")
    assert messages == []
    assert args.draft_tokens == 5


# ------------------------------------------------- rule: a step table a build forgets to bind


def test_a_forgotten_step_table_aborts_before_the_weights() -> None:
    """`DeepSeekV41Gaudi._check_step_tables` is the build-time guard of story 13's crash: a
    table the programs name and `_Tables` does not lay out, or one that takes a weight's name,
    raises where the model would otherwise first notice at a step, after a 21 minute upload
    (`ds41_embed_T8_g8: unbound vit.vmeta`). Called on a model of tables only, no card."""
    ds41 = pytest.importorskip("resin_models_gaudi.deepseek_v41.model")
    check = ds41.DeepSeekV41Gaudi._check_step_tables
    shape = ds41.Shape(1, False)

    class Config:
        vision = False

    def model(tables: dict, weights: dict[str, int]):
        return SimpleNamespace(
            cfg=Config(),
            shapes=list(tables),
            tables=tables,
            w=weights,
            n_layers=2,  # the guard wants rows.N and lat.N of each (no DSpark stage)
            stages=0,
        )

    def shape_table(off: dict[str, int]):
        return {shape: SimpleNamespace(off=off)}

    base = {
        "tok": 0,
        "meta": 8,
        "rows.0": 16,
        "rows.1": 24,
        "lat.0": 32,
        "lat.1": 40,
    }
    check(model(shape_table(base), {}))  # the naming both programs share, no vision build
    Config.vision = True
    with pytest.raises(ValueError, match="binds no step table for vit.vmeta"):
        check(model(shape_table(base), {}))  # a vision build whose _Tables has no vit.vmeta
    Config.vision = False
    with pytest.raises(ValueError, match="binds no step table for rows.1"):
        del base["rows.1"]  # a layer the backbone runs, with no row table
        check(model(shape_table(base), {}))
    base["rows.1"] = 24
    with pytest.raises(ValueError, match="takes a weight's name: tok"):
        check(model(shape_table(base), {"tok": 4096}))  # _op would bind the weight's region
    # a shape whose table lacks a name the others have is the same failure
    wide = ds41.Shape(2, False)
    tables = {
        **shape_table(base),
        wide: SimpleNamespace(off={k: v for k, v in base.items() if k != "tok"}),
    }
    with pytest.raises(ValueError, match="binds no step table for tok"):
        check(model(tables, {}))
