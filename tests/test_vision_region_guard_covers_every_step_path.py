"""Story 18, the coordinator's fix: the aligner-region guard stands on BOTH runner calls the Engine
can make — `forward` and `enqueue` — not on `forward` alone. Hardware-free: no card, no checkpoint,
no built Rust extension.

The Engine picks between the two per step. `deploy/serving.py:1845` turns overlap on for a vision
model whenever the runner has a callable `enqueue`, and the Engine then calls `runner_enqueue`
(`crates/resin-py/src/lib.rs:1446-1456`) or, for a decode continuation, calls it again (`:1367-1371`).
Binding `self.enqueue` to the executor's own method, as this runner did, leaves that whole path
outside the guard.

Three things are pinned here:

* Both bound attributes run `_check_region`, so neither can step past the region's row count. The
  wiring is read from the source, because `resin-py` does not build on this host.
* The check reaches the path, not just the attribute: `enqueue_distributed`, which
  `resin/backend/distributed.py:194-197` prefers over `enqueue` for a coordinated replica, goes
  through the bound `enqueue`.
* A decode step is not refused, and the phase is what decides. A request's image stays in its later
  plans (`build_plan` clones the request's payload per row, whatever the phase,
  `crates/resin-core/src/engine.rs:2742`; `from_core` puts it in the plan,
  `crates/resin-py/src/planning.rs:8-12`), so a guard keyed on the media alone would refuse the decode
  steps of a batch of image requests whose rows add up past the region. A decode step merges no image:
  `media_table` lists one only where its span overlaps the step's positions
  (`start < pos0 + real && start + span > pos0`, `pos0` the row's context length,
  `crates/resin-gaudi/src/ds41/mod.rs:854-861`), so what a decode step restacks goes unread.

`resin._resin` is unimportable where `resin-py` does not build, so the guard runs from its own source
over stand-ins, the way `tests/test_vision_region_holds_the_step_not_one_request.py` does.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Callable
from math import isqrt
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
DS41 = ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41"
RUNNER = (DS41 / "runner.py").read_text()
VISION = (DS41 / "vision.py").read_text()
ENGINE = (ROOT / "crates/resin-py/src/lib.rs").read_text()
EXECUTOR = (ROOT / "crates/resin-py/src/gaudi_ds41.rs").read_text()
CORE = (ROOT / "crates/resin-core/src/engine.rs").read_text()
PLANNING = (ROOT / "crates/resin-py/src/planning.rs").read_text()
FILL = (ROOT / "crates/resin-gaudi/src/ds41/mod.rs").read_text()
SERVING = (ROOT / "deploy/serving.py").read_text()


class Phase:
    """`BatchPhase`, as far as the guard is concerned: two distinct values, named as the extension
    names them (`rename_all = "SCREAMING_SNAKE_CASE"`, gaudi_ds41.rs:184)."""

    PREFILL = "PREFILL"
    DECODE = "DECODE"


class Image:
    """A `DeepSeekV41Image` as far as the row count is concerned: its ViT grid."""

    def __init__(self, n_vit_h: int, n_vit_w: int, start: int = 0) -> None:
        self.n_vit_h, self.n_vit_w, self.start = n_vit_h, n_vit_w, start


class Media:
    """A row's `DeepSeekV41Media`: the images one request carries."""

    def __init__(self, *images: Image) -> None:
        self.images = images


def _number(text: str, name: str) -> int:
    """One of the module's integer constants, read rather than repeated. The module writes some of
    them one to a line and the checkpoint's geometry several to one."""
    for node in ast.parse(text).body:
        if not isinstance(node, ast.Assign):
            continue
        targets = node.targets[0] if len(node.targets) == 1 else None
        if isinstance(node.value, ast.Tuple) and isinstance(targets, ast.Tuple):
            for target, value in zip(targets.elts, node.value.elts, strict=True):
                if (
                    isinstance(target, ast.Name)
                    and target.id == name
                    and isinstance(value, ast.Constant)
                    and isinstance(value.value, int)
                ):
                    return value.value
        elif isinstance(node.value, ast.Constant) and isinstance(node.value.value, int):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value.value
    raise AssertionError(f"{name} is gone")


MAXLL = _number(VISION, "MAXLL")
RATIO = _number(VISION, "RATIO")
# An image's aligner rows are its ViT patches over RATIO**2, and the tower caps the patches at
# MAXN = 9 * 1024, so one image cannot pass MAXLL rows. Every refused step below is a step of
# several images, which is the case story 17's defect is about.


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


def _region_rows():
    """``vision.region_rows``, run from its own source over ``vision.align_grid`` and
    ``vision.media_images``."""
    namespace: dict[str, object] = {"RATIO": RATIO}
    for name in ("align_grid", "media_images", "region_rows"):
        exec(_source(VISION, name), namespace)  # noqa: S102
    return namespace["region_rows"]  # type: ignore[operator]


def _image(rows: int) -> Image:
    """One image of exactly `rows` aligner rows, on a grid the tower accepts (the nearest-to-square
    factor pair, so the patch count stays inside `MAXN`)."""
    a = isqrt(rows)
    while rows % a:
        a -= 1
    assert (RATIO * a) * (RATIO * (rows // a)) <= 9 * 1024, f"{rows} rows need too many patches"
    return Image(RATIO * a, RATIO * (rows // a))


def _plan(*requests: list[Image], decode: bool = False) -> SimpleNamespace:
    """A plan, as far as a runner call sees one: `media`, one entry per row, None where that row
    carries no image, and the phase the Engine put on it."""
    return SimpleNamespace(
        media=[Media(*images) if images else None for images in requests],
        phase=Phase.DECODE if decode else Phase.PREFILL,
    )


def _batch(count: int, rows: int, **phase: bool) -> SimpleNamespace:
    """A step of `count` requests of one `rows`-row image each: `count * rows` rows in all."""
    return _plan(*([[_image(rows)]] * count), **phase)


def _runner() -> tuple[SimpleNamespace, list]:
    """A stand-in `self` with the runner's three methods exec'd from their own source over the
    module's own `region_rows`, `MAXLL` and `BatchPhase`, and its `forward` and `enqueue` bound
    exactly as `attach` binds them. The stand-in tower and executor record every call, so a step that
    reached either one ran."""
    namespace: dict[str, object] = {
        "region_rows": _region_rows(),
        "MAXLL": MAXLL,
        "BatchPhase": Phase,
    }
    for name in ("_check_region", "_forward_vision", "_enqueue_vision", "enqueue_distributed"):
        exec(_source(RUNNER, "DeepSeekV41GaudiRunner", name), namespace)  # noqa: S102
    def fn(name: str) -> Callable[..., object]:
        found = namespace[name]
        assert callable(found)
        return found
    calls: list = []
    runner: SimpleNamespace = SimpleNamespace(
        model=SimpleNamespace(
            vision=SimpleNamespace(
                run=lambda media: calls.append("tower") or [],
                snapshot=lambda meta: None,
            ),
            cfg=SimpleNamespace(vision=True),
        ),
        executor=SimpleNamespace(
            set_media=lambda meta, align=None: calls.append("set_media"),
            forward=lambda plan: calls.append("forward") or "forwarded",
            enqueue=lambda plan, *, feedback=None: calls.append("enqueue") or "enqueued",
        ),
    )
    for name in ("_check_region", "_forward_vision", "_enqueue_vision"):
        setattr(runner, name, (lambda _n: lambda *a, **kw: fn(_n)(runner, *a, **kw))(name))
    # what the Engine takes, from the bindings in `attach` rather than from the stand-in's own
    runner.forward, runner.enqueue = _engine_calls(runner)

    def distributed(plan, context, *, prepared=None, feedback=None):
        return fn("enqueue_distributed")(
            runner, plan, context, prepared=prepared, feedback=feedback
        )

    runner.enqueue_distributed = distributed
    return runner, calls


def _bound_calls() -> tuple[str, str]:
    """The right-hand sides `attach` binds to `self.forward` and `self.enqueue`."""
    init = _source(RUNNER, "DeepSeekV41GaudiRunner", "attach")
    out = []
    for attribute in ("forward", "enqueue"):
        bound = re.search(rf"self\.{attribute} = (\([^)]*\)|[^\n]+)", init, re.S)
        assert bound, f"`self.{attribute}` is no longer bound in `attach`"
        out.append(" ".join(bound.group(1).split()))
    return out[0], out[1]


def _vision_bound(attribute: str, wrapper: str) -> str:
    """The right-hand side `attach` binds to one step call, checked to run `wrapper` for a vision
    build. Names the line that would put a step path outside the region check."""
    right = _bound_calls()[0 if attribute == "forward" else 1]
    own = f"self.executor.{attribute}"
    if right.strip() == own:
        raise AssertionError(
            f"`self.{attribute} = {own}`: a step the Engine sends by `{attribute}` never reaches "
            "the aligner-region check"
        )
    assert wrapper in right and "cfg.vision" in right, (
        f"`self.{attribute}` no longer runs `{wrapper}` for a vision build: {right}"
    )
    assert own in right, f"the text build's `self.{attribute}` lost the executor's own: {right}"
    return right


def _engine_calls(runner: SimpleNamespace) -> tuple[Callable[..., object], Callable[..., object]]:
    """The two callables the Engine would take from this runner, evaluated from the bindings in
    `attach` (`lib.rs:1630-1631` reads them off the runner object). Deliberately unevaluated-but-
    unvalidated: a binding that points at the executor must show up as a step that was not refused,
    not as a broken fixture. `test_both_bound_step_calls_check_the_region` names that line."""
    forward, enqueue = _bound_calls()
    calls = (eval(forward, {"self": runner}), eval(enqueue, {"self": runner}))  # noqa: S307
    assert all(callable(c) for c in calls), "a step binding is not callable"
    return calls[0], calls[1]


def _refusal(thunk, plan=None) -> str:
    """Run one runner call and hand back the refusal's text. Fail if it stepped instead."""
    try:
        thunk()
    except ValueError as error:
        return str(error)
    want = "?" if plan is None else _region_rows()(plan.media)
    raise AssertionError(f"a step of {want} rows passed a region of {MAXLL}")


def test_the_bindings_the_engine_takes_refuse_a_step_past_the_region() -> None:
    """The hole, closed where it was: step through the bound attributes themselves, as
    `lib.rs:1456` and `:1485` do. An `enqueue` bound to `self.executor.enqueue` passes images to the
    executor unchecked, so the refusal never happens, the step runs, and the failure says how many
    rows passed a region of how many."""
    runner, calls = _runner()
    forward, enqueue = _engine_calls(runner)
    plan = _batch(2, 600)
    assert _region_rows()(plan.media) == 1200 > MAXLL, "the sum must pass the region"
    for name, call in (("forward", forward), ("enqueue", enqueue)):
        message = _refusal(lambda: call(plan), plan)  # type: ignore[operator]
        assert "1200" in message and str(MAXLL) in message, f"{name}: {message}"
        assert calls == [], f"{name} ran device work it should have refused: {calls}"


def test_both_bound_step_calls_check_the_region() -> None:
    """The wiring, named for the path that was open: `self.enqueue = self.executor.enqueue`. The
    Engine calls one attribute or the other per step and overlap defaults on, so every step it
    enqueued skipped the aligner-region check."""
    init = _source(RUNNER, "DeepSeekV41GaudiRunner", "attach")
    assert init, "the runner no longer binds its step calls in `attach`"
    assert "self.enqueue = self.executor.enqueue" not in init, (
        "`enqueue` is the executor's own again: a step the Engine enqueues never reaches the "
        "aligner-region check"
    )
    assert "self._enqueue_vision" in init, (
        "a vision build no longer routes `enqueue` through the region check"
    )
    assert "self._forward_vision" in init, (
        "a vision build no longer routes `forward` through the region check"
    )
    for attribute, wrapper in (("forward", "_forward_vision"), ("enqueue", "_enqueue_vision")):
        _vision_bound(attribute, wrapper)


def test_the_enqueue_call_refuses_a_step_past_the_region_before_running_it() -> None:
    """The enqueue path, run rather than read: the step is refused, the executor's `enqueue` is never
    called and the tower launched nothing, so the refused step changed no device state."""
    runner, calls = _runner()
    plan = _batch(2, 600)  # 600 rows each, 1200 together, past a region of 1024
    assert _region_rows()(plan.media) == 1200 > MAXLL
    message = _refusal(lambda: runner.enqueue(plan, feedback=None), plan)
    assert "1200" in message and str(MAXLL) in message, message
    assert calls == [], f"the refused enqueue still ran device work: {calls}"
    for bad in ("http", "400", "500", "status", "rejected"):
        assert bad not in message.lower(), f"{bad} does not belong in {message!r}"


def test_the_enqueue_call_still_enqueues_every_step_it_should() -> None:
    """What the guard must not do: hold a step it has no business refusing. A prefill that fits, a
    text step and a step with no images all reach the executor's `enqueue`, and the call keeps the
    keyword argument the Engine and `enqueue_distributed` pass."""
    runner, calls = _runner()
    feedback = object()
    assert runner.enqueue(_plan([_image(300)], []), feedback=feedback) == "enqueued"
    assert runner.enqueue(_plan([], []), feedback=feedback) == "enqueued"
    assert runner.enqueue(_batch(2, 400)) == "enqueued", "800 of 1024 rows were refused"
    assert calls == ["enqueue"] * 3, calls


def test_a_decode_step_that_carries_its_request_s_image_is_not_refused() -> None:
    """The phase rule, and the reason for it. A request's image stays in its later plans, so a guard
    keyed on the media alone would refuse the decode steps of a batch of image requests whose rows add
    up past the region — every turn of story 05's conversation. A decode step merges no image, so what
    it restacks into the region goes unread."""
    assert "start < pos0 + real && start + span > pos0" in _rust_fn(FILL, "media_table"), (
        "`media_table` no longer gates an image on its span reaching the step: a decode step may "
        "merge images again, and `_check_region` must stop skipping the decode phase"
    )
    plan = _batch(2, 600)
    assert _region_rows()(plan.media) == 1200 > MAXLL, "the sum must pass the region"
    decode = _batch(2, 600, decode=True)
    runner, calls = _runner()
    assert runner.enqueue(decode, feedback=object()) == "enqueued", (
        "a decode step whose rows add past the region was refused by `enqueue`"
    )
    assert runner.forward(decode) == "forwarded", (
        "a decode step whose rows add past the region was refused by `forward`"
    )
    assert calls == ["enqueue", "tower", "set_media", "forward"], calls


def test_the_forward_path_still_refuses_before_it_packs() -> None:
    """The forward path keeps what story 18 already pinned after the check moved into its own method:
    the refusal is a plain `ValueError`, it comes before the tower, and it names both counts."""
    body = _source(RUNNER, "DeepSeekV41GaudiRunner", "_forward_vision")
    assert "_check_region(plan)" in body, "the forward path no longer checks the region"
    assert body.index("_check_region") < body.index("vision.run"), (
        "the check moved after the tower: a refused step would have packed the images it refuses"
    )
    check = _source(RUNNER, "DeepSeekV41GaudiRunner", "_check_region")
    assert "region_rows(plan.media)" in check and "rows > MAXLL" in check
    assert "raise ValueError(" in check, "the refusal is not a plain ValueError"
    assert "NotImplementedError" not in check and "SynapseError" not in check
    runner, calls = _runner()
    two = _batch(2, 600)
    message = _refusal(lambda: runner.forward(two), two)
    assert "1200" in message and str(MAXLL) in message, message
    assert calls == [], "the refused step reached the tower"
    fits = _batch(2, 400)
    assert runner.forward(fits) == "forwarded"
    assert calls == ["tower", "set_media", "forward"], calls


def test_the_replica_s_enqueue_reaches_the_check_too() -> None:
    """A coordinated replica prefers `enqueue_distributed` over `enqueue`
    (`resin/backend/distributed.py:194-197`), and that method calls `self.enqueue`, so the check on the
    bound attribute covers it. It must not check twice in there."""
    distributed = _source(RUNNER, "DeepSeekV41GaudiRunner", "enqueue_distributed")
    assert "self.enqueue(plan" in distributed, (
        "`enqueue_distributed` no longer routes through the bound `enqueue`, so a coordinated "
        "replica's enqueue skips the aligner-region check"
    )
    assert "self._check_region" not in distributed, (
        "`enqueue_distributed` checks the region itself: the bound `enqueue` owns the check"
    )
    runner, calls = _runner()
    plan = _batch(2, 600)
    message = _refusal(lambda: runner.enqueue_distributed(plan, None), plan)
    assert "1200" in message and str(MAXLL) in message, message
    assert calls == [], calls
    assert runner.enqueue_distributed(None, None) is None, "a None plan must step nothing"


def test_the_code_that_decides_still_routes_the_step_through_the_two_attributes() -> None:
    """Proof, from the code that decides, that the two bound attributes are the whole surface a step
    enters by. If one of these lines changes, the guard's placement must be reconsidered."""
    # the Engine takes both calls from the runner object and makes one of them per step
    assert 'optional_runner_callable(py, runner.bind(py), "enqueue")' in ENGINE, (
        "the Engine no longer takes `enqueue` from the runner object"
    )
    assert "self.runner_enqueue.as_ref().expect" in ENGINE, "the Engine no longer calls `enqueue`"
    assert "self.runner_forward.bind(py).call1" in ENGINE, "the Engine no longer calls `forward`"
    # overlap is on for a model whose runner has an enqueue, so the enqueue path is the common one
    assert 'enable_overlap=options["overlap"]' in SERVING
    assert 'callable(getattr(runner, "enqueue", None))' in SERVING
    assert "default=True" in SERVING[SERVING.index('"--overlap"') :][:200], (
        "overlap no longer defaults on, and the enqueue path is no longer the common one"
    )
    # the executor's own `enqueue` runs a plan that carries media synchronously, never asynchronously
    assert "p.media.iter().any(Option::is_some)" in _rust_fn(EXECUTOR, "enqueue_call"), (
        "`enqueue` no longer treats a plan that carries media as a synchronous step: such a plan "
        "could be enqueued, and only `_forward_vision` packs the region"
    )
    # the driver's `enqueue` checks the cache, not the plan, so a row-sum guard could not live there
    lead = _rust_fn(EXECUTOR, "lead")
    assert "if op == OP_FORWARD" in lead and "self.check_plan(plan)" in lead
    assert "self.check_cache(plan)" in lead, "`lead` no longer takes the enqueue branch to check_cache"
    # a continuation is kept only over rows of the batch already in flight, none terminal, and only in
    # the decode phase: an enqueued plan introduces no row whose image still needs packing
    retain = _rust_fn(CORE, "retain_continuation")
    assert "plan.phase == Phase::Decode" in retain
    assert "!row.terminal" in retain
    # a plan of either phase carries its request's media, which is why the phase decides, not the media
    assert "payloads.push(request.payload.clone())" in CORE
    assert "media.push(payload.media)" in PLANNING
    # nothing else in the repository packs the region: the tower's only Python writer of it is the
    # `d2d` at the end of `VisionTower.forward`, reached only from `run`, whose only caller is here
    assert "vision.run(plan.media)" in _source(
        RUNNER, "DeepSeekV41GaudiRunner", "_forward_vision"
    )
    assert "d2d(self.align" in _source(VISION, "VisionTower", "forward")


def _rust_fn(text: str, name: str) -> str:
    """One Rust `fn` by name, braces balanced from its signature."""
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(
            (f"fn {name}(", f"pub fn {name}(", f"pub(crate) fn {name}(")
        ):
            start = text.index(line)
            depth = 0
            for i in range(start, len(text)):
                if text[i] == "{":
                    depth += 1
                elif text[i] == "}":
                    depth -= 1
                    if depth == 0:
                        return text[start : i + 1]
            break
    raise AssertionError(f"{name} is gone")
