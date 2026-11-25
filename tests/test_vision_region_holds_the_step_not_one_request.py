"""Story 18's sixth criterion: the row count a step's images are checked against the aligner region
with is the sum over every image of every request of the step, not one request's rows. Hardware-free
— no card, no checkpoint, no built Rust extension.

The region is one buffer of `MAXLL` rows that a step's images stack into (`VisionTower.meta`,
models/gaudi/resin_models_gaudi/deepseek_v41/vision.py). One request cannot pass its own
`max_image_tokens` (admission refuses that, story 17), so a bound taken per request looked
sufficient. It is not: `build_step` pushes one payload per selected request and `_forward_vision`
packs **every** image of **every** one of them into the one region, at every step of a vision
request. Two requests of 600 rows each overflow a 1024-row region together while neither is over on
its own, and the second's span then merges another image's rows (story 17's defect).

Admission sees one request at a time, so the only place that sees the batch is the step. The guard
sits in the runner's `_forward_vision`, before the tower runs, and raises a plain `ValueError`: a
step refusal, which the step gate votes across the ranks and the Engine restores (stories 14 and
15), changing nothing. It stays after `check_plan`, the executor's "last line", because the driver
of a native-ranks replica sends the step to its followers before it runs its own plan, so a refusal
raised only inside the executor would let rank 0 decline a step the others had already entered.

`resin._resin` is not importable where ``resin-py`` does not build, so the guard runs from its own
source over stand-ins, the way `tests/test_ds41_multimage_vision.py` reads the vision step.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
DS41 = ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41"
RUNNER = (DS41 / "runner.py").read_text()
VISION = (DS41 / "vision.py").read_text()


class Image:
    """A `DeepSeekV41Image` as far as the row count is concerned: its ViT grid."""

    def __init__(self, n_vit_h: int, n_vit_w: int, start: int = 0) -> None:
        self.n_vit_h, self.n_vit_w, self.start = n_vit_h, n_vit_w, start


class Media:
    """A row's `DeepSeekV41Media`: the images one request carries."""

    def __init__(self, *images: Image) -> None:
        self.images = images


def _source(text: str, *names: str) -> str:
    node: ast.AST = ast.parse(text)
    for name in names:
        found = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        ]
        assert found, f"{name} is gone"
        node = found[0]
    return ast.get_source_segment(text, node) or ""


def _constants(text: str) -> dict[str, int]:
    """The module's integer constants, so the region's size and the alignment ratio are read from
    ``vision.py`` rather than repeated here."""
    out: dict = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, int):
                    out[target.id] = node.value.value
            elif isinstance(target, ast.Tuple) and isinstance(node.value, ast.Tuple):
                out.update(
                    {
                        e.id: v.value
                        for e, v in zip(target.elts, node.value.elts, strict=True)
                        if isinstance(e, ast.Name)
                        and isinstance(v, ast.Constant)
                        and isinstance(v.value, int)
                    }
                )
    return out


RATIO = _constants(VISION)["RATIO"]
MAXLL = _constants(VISION)["MAXLL"]


class BatchPhase:
    """`resin._resin.BatchPhase`, as far as the guard is concerned: two distinct values, named as the
    extension names them. The guard reads the phase, because a decode plan carries its request's media
    and must not be refused on it (`tests/test_vision_region_guard_covers_every_step_path.py`)."""

    PREFILL = "PREFILL"
    DECODE = "DECODE"


def _forward_vision(tower):
    """A step of the runner: `_forward_vision` and the `_check_region` it calls, exec'd from their own
    source, over the module's own `region_rows`, `MAXLL` and `BatchPhase`, a recording tower and an
    executor that only reports the step."""
    namespace: dict[str, object] = {
        "region_rows": _region_rows(),
        "MAXLL": MAXLL,
        "BatchPhase": BatchPhase,
    }
    for name in ("_check_region", "_forward_vision"):
        exec(_source(RUNNER, "DeepSeekV41GaudiRunner", name), namespace)  # noqa: S102
    check = namespace["_check_region"]
    assert callable(check)
    runner = SimpleNamespace(
        model=SimpleNamespace(vision=tower, cfg=SimpleNamespace(vision=True)),
        executor=SimpleNamespace(
            set_media=lambda meta, align=None: None,
            forward=lambda plan: "stepped",
        ),
    )
    runner._check_region = lambda plan: check(runner, plan)
    step = namespace["_forward_vision"]
    assert callable(step)
    return lambda plan: step(runner, plan)  # noqa: E731


def _region_rows():
    """``vision.region_rows``, run from its own source over ``vision.align_grid`` and
    ``vision.media_images``."""
    namespace: dict[str, object] = {"RATIO": RATIO}
    for name in ("align_grid", "media_images", "region_rows"):
        exec(_source(VISION, name), namespace)  # noqa: S102
    return namespace["region_rows"]  # type: ignore[operator]


class Tower:
    """The recording stand-in: it counts what the step would have launched."""

    def __init__(self) -> None:
        self.ran = []

    def run(self, media):
        self.ran.append(media)
        return []

    def snapshot(self, meta):
        return None


def _step(*requests: list[Image]):
    """A plan, as far as the step looks at one: ``media``, one entry per row, None where that row
    carries no image (`plan.media` is one Option per row, gaudi_ds41.rs), in the prefill phase, which
    is the phase that reaches an image's rows."""
    return SimpleNamespace(
        media=[Media(*images) if images else None for images in requests],
        phase=BatchPhase.PREFILL,
    )


def test_the_rows_checked_are_the_sum_over_the_step() -> None:
    """The count is a sum over every image of every row: 3 x 300 ViT patches make 100 aligner rows
    each, so two requests of six images need 1200 rows and one of six needs 600."""
    region_rows = _region_rows()
    assert region_rows(_step([Image(30, 30)] * 6).media) == 6 * 100 == 600
    assert region_rows(_step([Image(30, 30)] * 6, [Image(30, 30)] * 6).media) == 1200
    assert region_rows(_step([Image(30, 30)] * 6, [Image(15, 15)]).media) == 600 + 25
    assert region_rows(_step([Image(30, 30)] * 6, []).media) == 600, "a text row adds no rows"
    assert region_rows([None, None]) == 0


def test_two_requests_whose_rows_add_past_the_region_are_refused() -> None:
    """The fact this pins: neither request is over the region on its own, and the step is refused
    because the region holds their sum. The message names both counts, and no image launches."""
    tower = Tower()
    plan = _step([Image(30, 30)] * 6, [Image(30, 30)] * 6)  # 600 + 600 rows
    assert _region_rows()(plan.media) > MAXLL >= 600, "each request alone must fit the region"
    try:
        _forward_vision(tower)(plan)
    except ValueError as error:
        message = str(error)
    else:
        raise AssertionError(f"a step of {6 * 100 * 2} rows passed a region of {MAXLL}")
    assert "1200" in message and str(MAXLL) in message, message
    assert tower.ran == [], "the tower ran, so the refused step changed device state"
    for bad in ("http", "400", "500", "status", "rejected"):
        assert bad not in message.lower(), f"{bad} does not belong in {message!r}"


def test_a_step_whose_rows_fit_the_region_is_not_refused() -> None:
    """One request that fits runs; so does a batch whose images add up to less than the region. The
    guard refuses the sum, never the count of a single request."""
    for plan in (
        _step([Image(30, 30)] * 6),  # one request, 600 of 1024 rows
        _step([Image(30, 30)] * 3, [Image(30, 30)] * 3),  # two requests, 300 + 300
        _step([Image(30, 30), Image(15, 15), Image(6, 6)], []),  # mixed rows
    ):
        tower = Tower()
        assert _forward_vision(tower)(plan) == "stepped", plan
        assert tower.ran == [plan.media], "the step's images did not reach the tower"


def test_the_sum_is_taken_before_the_tower_runs_and_is_a_step_refusal() -> None:
    """Where the guard sits, and what it raises: a plain `ValueError` from the runner, before
    `VisionTower.run`, so nothing launched and the step gate can vote it a refusal (story 15). Not
    `NotImplementedError`, which would say "this build has no tower" (story 08), and not a
    `SynapseError`, whose mark makes any failure fatal. The check is its own method now, so the
    runner's `enqueue` reaches it too (story 18's fix); what this pins is that `forward` still runs it
    ahead of the tower."""
    body = _source(RUNNER, "DeepSeekV41GaudiRunner", "_forward_vision")
    check = _source(RUNNER, "DeepSeekV41GaudiRunner", "_check_region")
    assert body and check, "the runner's vision step or its region check is gone"
    assert "_check_region(plan)" in body, "the forward path no longer checks the region"
    assert body.index("_check_region") < body.index("vision.run"), (
        "the check moved after the tower: a refused step would have run the images it refuses"
    )
    assert "region_rows(plan.media)" in check, "the guard no longer counts the step's images"
    assert "raise ValueError(" in check, "the refusal is not a plain ValueError"
    assert "NotImplementedError" not in body + check
    assert "SynapseError" not in body + check
    assert "plan.media" in check
    guard = check[: check.index("raise")] if "raise" in check else check
    assert "self.meta" not in guard and "vision.meta" not in guard, (
        "the guard reads meta, which VisionTower.run computes: it would need to run the tower first"
    )


def test_the_region_s_bound_is_a_sum_because_a_step_batches_requests() -> None:
    """Why the per-request bound is insufficient, recorded where the code can be read: the runner's
    step packs every image of every selected request into one region, and `meta` stacks them."""
    meta = _source(VISION, "VisionTower", "meta")
    assert "base += h * w" in meta, "meta no longer stacks the step's images"
    plan = _source(RUNNER, "DeepSeekV41GaudiRunner", "_forward_vision")
    assert "for image in plan.media" in plan or "any(" in plan, (
        "the step no longer looks at every row's media"
    )
    rows = _region_rows()
    # a batch of 64 (the shipped max_batch_size), one 400-row image each: each request is inside the
    # region on its own, and the step wants 25 times it
    step = _step(*([[Image(60, 60)]] * 64))
    assert rows(step.media) == 64 * 400 > MAXLL
    assert rows(_step([Image(60, 60)]).media) == 400 <= MAXLL


def test_the_guard_s_text_names_the_two_counts_and_nothing_else() -> None:
    """An operator and a client see this text. It names the rows the step wants and the rows the
    region holds, which is what story 17 asks the refusal to say, and it says nothing about
    protocols, so the HTTP mapping of decision 3 applies unchanged."""
    for plan in (
        _step([Image(30, 30)] * 6, [Image(30, 30)] * 6),
        _step(*([[Image(60, 60)]] * 4)),
    ):
        try:
            _forward_vision(Tower())(plan)
        except ValueError as error:
            message = str(error)
        else:
            raise AssertionError("the step passed")
        want = _region_rows()(plan.media)
        assert str(want) in message and str(MAXLL) in message, message
        assert "row" in message.lower() and "region" in message.lower(), message
        assert not message.startswith(("ValueError", "None"))
        assert len(message) < 200, message
