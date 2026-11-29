"""Story 18 guard: the vision tower's device buffers are counted in `workspace_reserve`, and a
region too large for the memory they share with the workspaces is refused before the weight upload.
Hardware-free — no card, no checkpoint, no built Rust extension.

The reserve (`DeepSeekV41Gaudi.workspace_reserve`) is the bytes a build keeps out of the KV arena,
and it is what every fit path subtracts: `model.attach` (one model, one card), `plan_shared_arena`'s
`reserve=` (several models, one card) and `safe_shared_handoff`'s summed reserves. Before this story
it had no vision term, although `VisionTower.__init__` mallocs a quarter of a gibibyte per rank from
the same device pool the arena came from — so the memory the operator believes is held back for
workspaces was short by exactly that much, and nothing checked that the buffers fit at all.

Three pieces, all run from source rather than copied into this file:

- `vision.vision_bytes(maxll)` — the tower's buffers, each term written as its own `malloc` writes
  it, added into the reserve when the config has a vision tower;
- `DeepSeekV41Gaudi.text_workspace_reserve` — the reserve before that term: the memory the buffers
  and the workspaces share, and therefore what the cost is measured against;
- `vision.fits_reserve(maxll, held)` — the refusal (`MemoryError`) that
  `DeepSeekV41Gaudi.__init__` raises before `self._load` uploads the weights, where a failed
  `rg_malloc` used to arrive about twenty minutes later as a `SynapseError`.

`resin._resin` is not importable on a machine without a built extension, so the pieces run from
their own source, the way `tests/test_ds41_multimage_vision.py` and
`tests/test_ds41_draft_binds.py` do.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
DS41 = ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41"
VISION = (DS41 / "vision.py").read_text()
MODEL = (DS41 / "model.py").read_text()

# the shipped preset's context (262144 tokens), whose context term beats the 3 GiB floor
KMAX, KB = 266240, 36864


def _source(text: str, *names: str) -> str:
    """The source of a top-level or nested definition named by ``names`` (a module, a class, then
    its methods). A missing name fails the assertion, so a check that outlives its code names the
    piece that went rather than passing quietly."""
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


def _number(node: ast.AST, seen: dict[str, int]) -> int | None:
    """The integer a literal or an arithmetic expression denotes, over the constants seen so far."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return node.value
    if isinstance(node, ast.Name):
        return seen.get(node.id)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -v if (v := _number(node.operand, seen)) is not None else None
    if isinstance(node, ast.Subscript):
        # TMAX = PREFILL_BUCKETS[-1]
        base, index = _tuple(node.value, seen), _number(node.slice, seen)
        if base and index is not None:
            return base[index]
    if isinstance(node, ast.BinOp):
        left, right = _number(node.left, seen), _number(node.right, seen)
        if left is None or right is None:
            return None
        for op, make in (
            (ast.Add, lambda: left + right),
            (ast.Sub, lambda: left - right),
            (ast.Mult, lambda: left * right),
            (ast.FloorDiv, lambda: left // right),
            (ast.LShift, lambda: left << right),
        ):
            if isinstance(node.op, op):
                return make()
    return None


def _tuple(node: ast.AST, seen: dict) -> tuple | None:
    """The items of a tuple expression: a literal, or a name the module assigned one to
    (``TMAX = PREFILL_BUCKETS[-1]``). A name inside a literal may be a float or a string, which
    ``_constants`` records as nothing rather than losing the tuple's other names
    (``PATCH, THETA, RATIO = 14, 10000.0, 3``)."""
    if isinstance(node, ast.Name):
        value = seen.get(node.id)
        return value if isinstance(value, tuple) else None
    if isinstance(node, ast.Tuple):
        return tuple(_number(e, seen) for e in node.elts)
    return None


def _constants(text: str) -> dict:
    """A module's integer constants in source order, so a name may be built from an earlier one.
    A tuple assignment records both forms: ``DIM`` from ``DIM, HEADS, ... = 1024, 16, ...`` and
    ``PREFILL_BUCKETS`` from ``PREFILL_BUCKETS = (32, 128, ...)``. Names of non-integer values are
    left out, so a name a check asks for that is not a number fails as a missing piece."""
    out: dict = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.Assign):
            continue
        items = _tuple(node.value, out)
        if items is None:  # a scalar: a literal, arithmetic, or a name built from them
            value = _number(node.value, out)
            if value is None:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    out[target.id] = value
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and all(v is not None for v in items):
                out[target.id] = items  # PREFILL_BUCKETS = (32, 128, 512, 1024, 2048)
            elif isinstance(target, ast.Tuple):
                out.update(
                    {
                        e.id: v
                        for e, v in zip(target.elts, items, strict=True)
                        if isinstance(e, ast.Name) and v is not None
                    }
                )
    return out


V, M = _constants(VISION), _constants(MODEL)
MAXLL, LLM = V["MAXLL"], V["LLM"]
WORKSPACE_RESERVE, TMAX = M["WORKSPACE_RESERVE"], M["TMAX"]
assert isinstance(TMAX, int), "TMAX is no longer a plain integer the reserve can use"


def _vision(*names: str) -> dict:
    """The named module-level functions of ``vision.py``, exec'd over the module's own constants.
    ``vision_bytes`` goes first, since ``fits_reserve`` calls it."""
    namespace: dict[str, object] = dict(V)
    for name in dict.fromkeys(("vision_bytes",) + names):
        source = _source(VISION, name)
        assert source, f"{name} is gone"
        exec(source, namespace)  # noqa: S102
        assert callable(namespace[name]), f"{name} is not a function"
    return {name: namespace[name] for name in names}


class Model:
    """The two reserve properties of a built ``DeepSeekV41Gaudi``, run from their own source:
    ``vision`` for whether the config has the tower, ``maxll`` standing in for a different
    ``MAXLL``, which a real change to the constant would apply to the buffers and the term alike."""

    def __init__(self, *, vision: bool, maxll: int | None = None, kmax: int = KMAX, kb: int = KB):
        cost = _vision("vision_bytes")["vision_bytes"](MAXLL if maxll is None else maxll)
        self.cfg = type("Cfg", (), {"vision": vision})
        self.kmax, self.kb = kmax, kb
        # The reserve's third term: what the recipe preflight measured. Zero is what a real build
        # holds when `_check_vision_reserve` runs, since that check precedes the preflight: no
        # recipe is compiled yet, so an aligner region fits the floor and the context term alone.
        self._recipe_workspace = 0
        namespace: dict[str, object] = {
            "WORKSPACE_RESERVE": WORKSPACE_RESERVE,
            "TMAX": TMAX,
            "vision_bytes": lambda: cost,
        }
        for property_name in ("text_workspace_reserve", "workspace_reserve"):
            source = _source(MODEL, "DeepSeekV41Gaudi", property_name)
            assert source, f"{property_name} is gone"
            exec(source, namespace)  # noqa: S102
        self._namespace = namespace

    @property
    def text_workspace_reserve(self) -> int:
        return self._evaluate("text_workspace_reserve")

    @property
    def workspace_reserve(self) -> int:
        return self._evaluate("workspace_reserve")

    def _evaluate(self, name: str) -> int:
        """One of the two reserve properties, run from its own source against this stand-in."""
        property_ = self._namespace[name]
        assert callable(property_), f"{name} is not callable"
        result = property_(self)
        assert isinstance(result, int), f"{name} returned {result!r}"
        return result


def _malloc_bytes() -> int:
    """The bytes ``VisionTower.__init__`` asks the device for, read out of its own ``_malloc``
    calls: the buffers the reserve term must stand for."""
    body = _source(VISION, "VisionTower", "__init__")
    calls = [
        size
        for node in ast.walk(ast.parse(body))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_malloc"
        and isinstance(size := ast.get_source_segment(body, node.args[0]), str)
    ]
    assert len(calls) == 6, f"the tower mallocs {len(calls)} buffers, not 6"
    total = 0
    for call in calls:
        size = _number(ast.parse(call, mode="eval").body, V)
        assert size is not None, call
        total += size
    return total


def test_the_reserve_term_is_the_buffers_the_tower_mallocs() -> None:
    """V(MAXLL) equals the tower's `malloc` arguments added up, so the term cannot drift from the
    buffers it stands for (decision 1). The buffers, not the number, are the source of truth."""
    cost = _vision("vision_bytes")["vision_bytes"](MAXLL)
    assert cost == _malloc_bytes()
    assert cost == 257_081_344, "the shipped region's cost moved off the buffer table"
    # the same cost from the buffer table: three buffers scale with the region, three do not
    fixed = 2 * (V["HDIM"] * V["MAXN"] * 4) + V["KPATCH"] * 4 * V["MAXN"] + LLM * 4 * V["ABUF_PAD"]
    assert cost == fixed + LLM * 4 * (2 + V["ALIGN_SLOTS"]) * MAXLL
    assert _vision("vision_bytes")["vision_bytes"](0) == fixed, (
        "a region of no rows still costs the fixed buffers"
    )


def test_the_reserve_grows_by_the_region_cost_per_aligner_row() -> None:
    """204,800 bytes per added aligner row, per rank: the region (20,480), the aligner GEMM's
    staging buffer (20,480) and the 8-slot align cache (163,840)."""
    cost = _vision("vision_bytes")["vision_bytes"]
    per_row = LLM * 4 * (2 + V["ALIGN_SLOTS"])
    assert per_row == 204_800
    for rows in (0, 512, MAXLL, 4096, 20_000):
        assert cost(rows + 1024) - cost(rows) == 1024 * per_row
    assert cost(2 * MAXLL) - cost(MAXLL) == 1024 * per_row == 200 * 1024 * 1024, (
        "doubling the region costs the 1024 added rows at 200 KiB each"
    )


def test_a_vision_reserve_is_the_text_reserve_plus_the_vision_bytes() -> None:
    """The same build with a vision tower reserves exactly the vision bytes more, so a card's KV
    capacity shrinks by a number the reserve states rather than by one nothing computes."""
    for maxll in (MAXLL, 2048, 4096):
        with_vision, without = Model(vision=True, maxll=maxll), Model(vision=False)
        gap = with_vision.workspace_reserve - without.workspace_reserve
        assert gap == _vision("vision_bytes")["vision_bytes"](maxll)
        assert with_vision.text_workspace_reserve == without.text_workspace_reserve


def test_the_vision_term_joins_the_reserve_after_its_maximum() -> None:
    """The context term and the 3 GiB floor still decide the text part, and the vision bytes join
    after it, so a narrow context cannot hide them and a wide one cannot spend them twice."""
    body = _source(MODEL, "DeepSeekV41Gaudi", "workspace_reserve")
    assert "vision_bytes" in body, "the reserve no longer mentions the vision buffers"
    assert "self.cfg.vision" in body, "the term is no longer conditional on a vision build"
    assert "(1 << 30)" not in body, (
        "the context maximum moved back into workspace_reserve; it belongs in text_workspace_reserve"
    )
    floor = max(WORKSPACE_RESERVE, 1 << 30)
    narrow = Model(vision=True, kmax=0, kb=0)
    assert narrow.workspace_reserve == floor + _vision("vision_bytes")["vision_bytes"](MAXLL), (
        "a context at the floor hid the vision bytes"
    )
    assert Model(vision=False).workspace_reserve == max(
        WORKSPACE_RESERVE, 4 * TMAX * (KMAX + KB) + (1 << 30)
    ), "a text-only build's reserve must not change"


def test_a_region_too_large_for_the_reserve_is_refused_by_name() -> None:
    """The message names both figures and the row count that decides them, so an operator can act:
    the cost follows MAXLL, the held memory follows the context. No protocol wording, no path, no
    traceback fragment."""
    fns = _vision("vision_bytes", "fits_reserve")
    cost, fits = fns["vision_bytes"], fns["fits_reserve"]
    assert fits(MAXLL, cost(MAXLL)) is None, "buffers that exactly fit must start"
    assert fits(MAXLL, cost(MAXLL) - 1) is not None, "one byte short must refuse"
    rows, held = 20_000, 3 << 30
    message = fits(rows, held) or ""
    assert str(cost(rows)) in message and str(held) in message, message
    assert str(rows) in message and "MAXLL" in message and "reserve" in message, message
    for bad in ("malloc", "synapse", "attach", ".py:", "line ", "/", "http", "400", "500"):
        assert bad not in message.lower(), f"{bad} does not belong in {message!r}"


def test_the_reserve_refusal_is_a_memory_error_of_the_shared_memory() -> None:
    """``MemoryError``, as ``qwen3_5``'s equivalent is: not a ``SynapseError`` from ``rg_malloc``,
    and not the ``ValueError`` a step refusal raises. This one ends the start. It measures the cost
    against the reserve WITHOUT the vision term, because that figure is the memory the buffers and
    the workspaces share; against the whole reserve, which now contains the cost, it could never
    fire."""
    body = _source(MODEL, "DeepSeekV41Gaudi", "_check_vision_reserve")
    assert body, "the start-up vision check is gone"
    assert "raise MemoryError(" in body, "the refusal is not a MemoryError"
    assert "fits_reserve" in body and "MAXLL" in body
    assert "text_workspace_reserve" in body, (
        "the cost is not measured against the memory the buffers share with the workspaces"
    )
    assert "workspace_reserve" in body and body.count("text_workspace_reserve") == 1
    code = body[body.index('"""', body.index('"""') + 3) + 3 :]  # past the docstring
    assert "SynapseError" not in code and "rg_malloc" not in code, (
        "the check must raise, not report a device malloc failure"
    )
    init = _source(MODEL, "DeepSeekV41Gaudi", "__init__")
    assert init.count("self._check_vision_reserve()") == 1


def test_the_check_raises_the_memory_error_that_names_both_figures() -> None:
    """The check itself, run: a vision build whose region fits starts, and one whose region passes
    the memory the buffers share with the workspaces raises ``MemoryError`` whose text carries the
    cost, the figure, and the row count. A text-only build never raises it."""
    body = _source(MODEL, "DeepSeekV41Gaudi", "_check_vision_reserve")
    assert body, "the start-up vision check is gone"
    namespace: dict[str, object] = {
        "fits_reserve": _vision("fits_reserve")["fits_reserve"],
        "MAXLL": MAXLL,
    }
    exec(body, namespace)  # noqa: S102
    check = namespace["_check_vision_reserve"]
    assert callable(check)

    held = 3 << 30  # the 3 GiB floor: the narrowest reserve a vision build can have
    cost = _vision("vision_bytes")["vision_bytes"](MAXLL)

    def model(vision: bool, reserve: int):
        return SimpleNamespace(cfg=SimpleNamespace(vision=vision), text_workspace_reserve=reserve)

    check(model(True, held))  # the shipped region inside the floor
    check(model(True, cost))  # exactly enough
    check(model(False, 1))  # a text-only build, whatever its memory
    for reserve in (cost - 1, 1):
        with pytest.raises(MemoryError) as refused:
            check(model(True, reserve))
        message = str(refused.value)
        assert str(cost) in message and str(reserve) in message, message
        assert str(MAXLL) in message, message
        for bad in ("synapse", "malloc", "rg_"):
            assert bad not in message.lower(), message


def test_the_vision_check_precedes_the_weight_upload() -> None:
    """Structurally before ``_load``: a full construction needs a checkpoint, so the order is the
    proof that an operator does not wait out a twenty minute upload to learn the region is too big.
    ``_check_step_tables`` is the precedent for a check that runs there."""
    body = _source(MODEL, "DeepSeekV41Gaudi", "__init__")
    assert body.count("_load(") == 1, "the weight upload moved; find it before trusting this"
    assert body.index("self._check_vision_reserve()") < body.index("_load("), (
        "the vision reserve check runs after the weight upload"
    )
    assert body.index("self._check_step_tables()") < body.index(
        "self._check_vision_reserve()"
    ), "the check no longer follows the step tables' own"


def test_the_shipped_region_fits_and_rows_added_past_the_floor_are_refused() -> None:
    """End to end on the pieces a start runs: the reserve that counts the buffers is the number the
    check refuses against, so a region grown past the memory it shares with the workspaces raises
    instead of overspending. At the 3 GiB floor the shipped region fits and each added row costs
    204,800 bytes, so the first refusal is arithmetic, not luck."""
    fns = _vision("vision_bytes", "fits_reserve")
    cost, fits = fns["vision_bytes"], fns["fits_reserve"]
    assert fits(MAXLL, Model(vision=True).text_workspace_reserve) is None, (
        "the shipped configuration must start"
    )
    held = Model(vision=True, kmax=0, kb=0).text_workspace_reserve
    assert held == 3 << 30
    rows = MAXLL
    while fits(rows, held) is None:
        rows += 1
    assert rows == MAXLL + 1 + (held - cost(MAXLL)) // 204_800, (
        "the first refusal is the first row count whose cost passes the held memory"
    )
    message = fits(rows, held) or ""
    assert cost(rows) > held >= cost(rows - 1)
    assert str(cost(rows)) in message and str(held) in message, message
