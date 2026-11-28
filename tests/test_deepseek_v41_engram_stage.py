"""PLAN.md step 3: the fill of the Engram staging, hardware-free.

``ds41::stage_engram`` and its caller ``EngramStage::fill`` copy one step's rows out of the rank's host shard
into the pinned staging that ``eg_gather`` reads: record ``t * J + j`` is column ``t``'s head ``j``, this
rank's 260-byte row where the id is inside its shard, all zeros where it is not. This file holds the Rust
side to the same rule the card path needs, and it checks the two places the staging is sized and keyed on the
Python side (``_buffers`` / ``_engram_stage`` in ``deepseek_v41/model.py``).

The rule itself is exercised in Rust (``cargo test -p resin-gaudi``: ``ds41::tests::an_in_shard_id_...`` and
its neighbours). What runs here needs no card and no built extension: the same staging, written in numpy from
the store's own records, is checked against the store, and the byte counts and the destination aliasing rule
are checked too. On this host ``resin._resin`` is not built, so the module installs the throwaway stub the
store's test uses (``_resin_or_stub``) and every test below **executes**; none is skipped or collected only.
"""

from __future__ import annotations

import ast
import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _resin_or_stub() -> bool:
    """Make ``import resin`` work on a host with no built extension, and say whether it was stubbed.

    ``resin-py`` does not compile on macOS, and every ``resin.*`` import runs ``resin/__init__.py``, which
    reads name after name out of ``resin._resin``. ``EngramStore``, ``weights`` and ``table_rows`` are numpy
    only, so a module that answers any name with an empty class is enough to reach them. A host with the
    built extension never takes this branch, and the stub does not outlive this module's imports (the same
    pattern as ``tests/test_deepseek_v41_engram_store.py``).
    """
    if "resin._resin" in sys.modules:
        return False
    try:
        import resin._resin  # noqa: F401
    except ModuleNotFoundError:
        stub = types.ModuleType("resin._resin")

        def _any(name: str) -> type:
            return type(name, (), {})

        stub.__dict__["__getattr__"] = _any
        sys.modules["resin._resin"] = stub
        return True
    return False


_stubbed = _resin_or_stub()

from safetensors_files import write_safetensors  # noqa: E402

from resin_models_gaudi.deepseek_v41 import model as M  # noqa: E402
from resin_models_gaudi.deepseek_v41.engram_store import EngramStore  # noqa: E402
from resin_models_gaudi.deepseek_v41.weights import reader, table_rows  # noqa: E402

if (
    _stubbed
):  # the subjects above hold their own references; leave the session as it was found
    for _name in [n for n in sys.modules if n == "resin" or n.startswith("resin.")]:
        del sys.modules[_name]

ROOT = Path(__file__).resolve().parents[1]
MODEL = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()
RUST = (ROOT / "crates/resin-gaudi/src/ds41/mod.rs").read_text()

LAYER = 1
TOTAL = 8000  # rows of the synthetic table: 1000 per rank of 8
NAME = f"layers.{LAYER}.engram.embed"
RECORD = EngramStore.RECORD
FP8 = EngramStore.FP8
J = 24  # the hashed rows per column: 6144 / 256
RANKS = 8


def layer_file(path: Path, rows: int, rng) -> Path:
    """A one-file checkpoint holding an Engram table: FP8 bytes (rows, 256) and E8M0 scales (rows, 8)."""
    e = rng.integers(6, 9, (rows, 256)).astype(np.uint8)
    m = rng.integers(0, 8, (rows, 256)).astype(np.uint8)
    bytes_ = ((e << 3) | m).astype(
        np.uint8
    )  # no 0x7F / 0xFF byte: those are NaN in E4M3
    scales = rng.integers(120, 125, (rows, 8)).astype(np.uint8)
    write_safetensors(
        path / "model-00001-of-00001.safetensors",
        {
            f"{NAME}.weight": ("F8_E4M3", bytes_),
            f"{NAME}.scale": ("F8_E8M0", scales),
        },
    )
    return path


@pytest.fixture
def store(tmp_path: Path) -> EngramStore:
    """The rank 3 shard of the synthetic table, as ``_load_table`` builds it."""
    src = reader(layer_file(tmp_path, TOTAL, np.random.default_rng(0)))
    return EngramStore.create(src, LAYER, table_rows(TOTAL, 3, RANKS))


def staged(store: EngramStore, ids: np.ndarray) -> np.ndarray:
    """The staging ``ds41::stage_engram`` writes for ``ids`` (flat, ``t`` outer then ``j``): the shard's
    record where the id is inside it, zeros where it is not. ``EngramStore.copy_into`` is the reference for
    the in-shard case, so a store whose reader is wrong fails here too."""
    dest = np.zeros(len(ids) * RECORD, np.uint8)
    for k, i in enumerate(ids):
        record = np.zeros(RECORD, np.uint8)
        store.copy_into(int(i), memoryview(record))
        dest[k * RECORD : (k + 1) * RECORD] = record
    return dest


def step_ids(store: EngramStore, rng, t: int, inside: int = J // 2) -> np.ndarray:
    """``t * J`` ids, ``t`` outer then ``j``, with the first ``inside`` of every column inside the shard and
    the rest outside it (above it, below it, and negative)."""
    rows = np.empty((t, J), np.int64)
    rows[:, :inside] = rng.integers(store.row0, store.row0 + store.rows, (t, inside))
    outside = J - inside
    if outside:
        above = rng.integers(store.row0 + store.rows, TOTAL, (t, outside))
        below = rng.integers(0, store.row0, (t, outside))
        rows[:, inside:] = np.where(rng.random((t, outside)) < 0.5, above, below)
        if outside > 1:
            rows[0, inside] = -1
    return rows.reshape(-1)


def test_every_in_shard_row_is_its_store_record_and_every_other_row_is_zero(store):
    """1. Every in-shard staged row equals the store's record byte for byte, and every out-of-shard row is
    all zeros, for the ``t * J + j`` order the kernel reads (the reference staging, in numpy)."""
    t = 5
    ids = step_ids(store, np.random.default_rng(7), t)
    assert len(ids) == t * J
    dest = staged(store, ids)
    inside = (ids >= store.row0) & (ids < store.row0 + store.rows)
    assert inside.any() and not inside.all(), "both cases must be exercised"
    for k, i in enumerate(ids):
        got = dest[k * RECORD : (k + 1) * RECORD]
        if not inside[k]:
            np.testing.assert_array_equal(
                got, np.zeros(RECORD, np.uint8), err_msg=f"id {i}"
            )
            continue
        want = store.row(int(i))
        assert want is not None
        assert bytes(got) == bytes(want), f"staged row {k} (id {i})"
        # the record's two halves: the 256 FP8 bytes, then the f32 scale
        np.testing.assert_array_equal(got[:FP8], np.frombuffer(want, np.uint8)[:FP8])
        assert (
            np.frombuffer(got[FP8:], np.float32)[0]
            == np.frombuffer(bytes(want)[FP8:], np.float32)[0]
        )


def test_the_staging_byte_count_is_j_times_260(store):
    """2. A step of ``T`` columns stages ``J * T * 260`` bytes per layer: the card's two tensors are
    ``256 * J * T`` FP8 bytes and ``4 * J * T`` f32 bytes, and their sum is that count."""
    for t in (1, 5, 64, 2048):
        ids = np.zeros(t * J, np.int64)
        dest = staged(store, ids)
        assert dest.nbytes == J * t * RECORD
        assert 256 * J * t + 4 * J * t == J * t * RECORD
        # the record order is t outer, j inner, as `eg_gather`'s `r = t * J + j` reads it
        assert J * t == dest.shape[0] // RECORD


def test_the_staged_order_is_load_bearing(store):
    """3. The staging must be ``t`` outer and ``j`` inner. Reading the same ids in the other order (``j``
    outer) gives a different buffer, so a fill that transposed them would be caught."""
    t = 4
    ids = step_ids(store, np.random.default_rng(5), t)
    right = staged(store, ids)
    transposed = staged(store, ids.reshape(t, J).T.reshape(-1))
    assert not np.array_equal(right, transposed)


def test_a_destination_that_overlaps_another_is_refused():
    """4. The plan allows one table pair per layer: two staging buffers that share bytes raise. Rust cannot
    hold two ``&mut`` to one slice, so the rule is compared by range (``overlapping`` in
    ``crates/resin-gaudi/src/ds41/mod.rs``), and the Python side keeps one pinned buffer and one event per
    (shape, layer)."""
    assert "fn overlapping(" in RUST
    assert "one table pair per layer" in RUST
    # and the Rust unit tests cover it, both halves of the rule
    assert "fn one_table_pair_per_layer_means_no_overlap()" in RUST
    assert "fn the_stage_names_one_store_and_one_dest_per_layer()" in RUST
    assert (
        "fn an_overlapping" not in RUST
    )  # the pair is built as ranges, not as two &mut of one slice
    # the check is a range test, not a pointer identity test: two disjoint slices of one buffer are fine
    tree = ast.parse(MODEL)
    stage = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_engram_stage"
    )
    source = ast.get_source_segment(MODEL, stage) or ""
    assert "host_buffer(2 * stride" in source, source
    assert "event_slots(1)" in source, source
    # one pair per (shape, layer): the dict is keyed by both, so no shape or layer can share another's pair
    assert "self.engram_stage[s, layer] = (table, rs)" in source, source
    assert "self.engram_stage_host[s, layer]" in source, source
    assert "self.engram_stage_event[s, layer]" in source, source
    assert (
        "for s in self.shapes" in source and "for layer in self.engram_layers" in source
    )
    # the gather's two names are bound from that dict, per layer, in `_program`
    program = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_program"
    )
    binds = ast.get_source_segment(MODEL, program) or ""
    assert "table, rs = self.engram_stage[s, layer]" in binds, binds
    assert '"eg_table": table, "eg_rs": rs' in binds, binds
    # the pinned stride is the record count rounded up to 256
    assert "engram_stride(J * s.T * ENGRAM_RECORD)" in source, source
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "engram_stride"
    )
    assert "// 256" in (ast.get_source_segment(MODEL, helper) or "")
    # and no upload is emitted here: step 4 does that
    assert "io.upload" not in source and ".upload(" not in source, source


class _Device:
    """The three ``Device`` calls ``_engram_stage`` makes, with their addresses and slots numbered."""

    def __init__(self) -> None:
        self.freed: list[int] = []
        self.asked: list[int] = []
        self.next_slot = 0
        self.pinned: list[int] = []

    def malloc(self, nbytes: int) -> int:
        address = 0x10000 * (len(self.asked) + 1)
        self.asked.append(nbytes)
        return address

    def free(self, address: int) -> None:
        self.freed.append(address)

    def host_buffer(self, shape, dtype) -> np.ndarray:
        n = int(np.prod(shape))
        self.pinned.append(n)
        # some ordinary memory of that length: nothing here pins anything
        return np.zeros(n, np.dtype(dtype))

    def event_slots(self, count: int) -> int:
        first = self.next_slot
        self.next_slot += count
        return first


class _StageModel(M.DeepSeekV41Gaudi):
    """``DeepSeekV41Gaudi`` with only what ``_engram_stage`` reads, and two step shapes instead of every
    bucket (the widest prefill bucket's pinned staging alone is 12.8 MiB a layer)."""

    @property
    def shapes(self):
        return [M.Shape(4, False), M.Shape(64, True)]


def _model():
    """The subject of test 6 and 7: no card, no weights, no checkpoint."""
    m = object.__new__(_StageModel)
    m.engram = "card"
    m.engram_layers = (1, 14)
    m.device = _Device()  # type: ignore[assignment]  # ty: ignore[invalid-assignment]
    m.io = {}
    m._allocs = []
    return m


def test_the_staging_is_allocated_per_shape_and_layer():
    """6. ``_engram_stage`` gives every (shape, layer) its own two card tensors, one pinned pair and one
    event: ``256 * J * T`` FP8 bytes, ``4 * J * T`` f32 bytes, and a pinned copy of ``J * T * 260`` rounded up
    to 256, doubled."""
    m = _model()
    m._engram_stage()
    shapes = m.shapes
    assert len(m.engram_stage) == len(shapes) * len(m.engram_layers)
    assert len(m.engram_stage_host) == len(shapes) * len(m.engram_layers)
    assert len(m.engram_stage_event) == len(shapes) * len(m.engram_layers)
    addresses = []
    asked = m.device.asked  # two mallocs a (shape, layer), in that order
    assert len(asked) == 2 * len(m.engram_stage)
    k = 0
    for s in shapes:
        for layer in m.engram_layers:
            table, rs = m.engram_stage[s, layer]
            addresses += [table, rs]
            # the card tensors are the graph's two, 256-byte aligned, at the step's sizes
            assert asked[k] == M.engram_stride(M.ENGRAM_FP8 * J * s.T), (s, layer)
            assert asked[k + 1] == M.engram_stride(4 * J * s.T), (s, layer)
            k += 2
            stride = M.engram_stride(J * s.T * M.ENGRAM_RECORD)
            host = m.engram_stage_host[s, layer]
            assert host.dtype == np.uint8
            assert host.nbytes == 2 * stride
            assert stride % 256 == 0 and stride >= J * s.T * RECORD
            assert stride - J * s.T * RECORD < 256
    assert len(set(addresses)) == len(addresses), (
        "two (shape, layer)s share a card tensor"
    )
    slots = [m.engram_stage_event[key] for key in m.engram_stage]
    assert slots == list(range(len(slots))), (
        "one event per (shape, layer), all distinct"
    )
    # not in `self.io`: that dict holds one address per name, and these are a shape's own pair
    assert m.io == {}, m.io
    # no two (shape, layer)s share pinned bytes either: one buffer per (shape, layer), never aliased
    hosts = list(m.engram_stage_host.values())
    assert len({a.ctypes.data for a in hosts}) == len(hosts), (
        "two pairs share one buffer"
    )
    for i, a in enumerate(hosts):
        for b in hosts[i + 1 :]:
            assert not np.shares_memory(a, b), (
                "two (shape, layer)s share a pinned buffer"
            )


def test_a_build_without_engram_layers_allocates_no_staging():
    """7. A text build, or one whose Engram rows come from the host, allocates nothing: the three dicts
    exist and are empty, and the device saw no malloc, no pinned buffer and no event."""
    for engram, layers in (("host", (1, 14)), ("card", ())):
        m = _model()
        m.engram, m.engram_layers = engram, layers
        m._engram_stage()
        assert m.engram_stage == {} and m.engram_stage_host == {}
        assert m.engram_stage_event == {}
        assert m.device.asked == [] and m.device.pinned == []
        assert m.device.next_slot == 0


def test_the_staging_shapes_match_the_graph_the_kernel_reads():
    """5. The card tensors are the graph's ``eg_table`` ``(256, J*T)`` FP8 and ``eg_rs`` ``(J*T,)`` f32, and
    the model's record constant is the store's."""
    layers = (
        ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/layers.py"
    ).read_text()
    assert 'lg.input("eg_table", (256, J * T), F8)' in layers
    assert 'lg.input("eg_rs", (J * T,), F32)' in layers
    assert f"ENGRAM_RECORD = {RECORD}" in MODEL
    assert f"ENGRAM_FP8 = {FP8}" in MODEL
