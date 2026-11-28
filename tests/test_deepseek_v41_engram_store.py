"""The Engram host store: one rank's eighth of a layer as 260-byte records in system RAM, against
``engram_table`` (what fills it) and ``engram_rows`` (the development reference that dequantizes a row).

Hardware-free: a small synthetic safetensors checkpoint serves the two tensors and a slice of each, so no
card, no Rust extension and no real checkpoint are needed.

Test 3's tolerance, measured rather than assumed. ``engram_table`` writes bias-7 FP8 bytes with one
power-of-two scale per row (``mx8_rows``). A value at or above ``2**-6 * row_scale`` — bias-7's smallest
normal, kept there because a row of 240 at the top of its range leaves the block's other values at most
``2**13`` lower — converts exactly, so it compares to ``engram_rows`` with zero tolerance. A value below
that grid point lands on bias-7's subnormal steps of ``2**-9 * row_scale`` and can move by half a step,
``2**-10 * row_scale``. ``engram_rows`` keeps the checkpoint byte and scale in f64, so it never rounds.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest


def _resin_or_stub() -> bool:
    """Make ``import resin`` work on a host with no built extension, and say whether it was stubbed.

    ``resin-py`` does not compile on macOS, and every ``resin.*`` import runs ``resin/__init__.py``, which
    reads name after name out of ``resin._resin``. This file's subjects — ``engram_table``,
    ``engram_rows`` and ``table_rows`` — are numpy only, so a module that answers any name with an empty
    class is enough to reach them. A host with the built extension never takes this branch.

    The stub must not outlive this module's own imports: other test modules expect the extension or fail
    to collect, and a stub left in ``sys.modules`` would let them run against made-up classes.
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

from resin_models_gaudi.deepseek_v41.engram_store import EngramStore  # noqa: E402
from resin_models_gaudi.deepseek_v41.weights import (  # noqa: E402
    OCP,
    engram_rows,
    engram_table,
    reader,
    table_rows,
)

if (
    _stubbed
):  # the subjects above hold their own references; leave the session as it was found
    for _name in [n for n in sys.modules if n == "resin" or n.startswith("resin.")]:
        del sys.modules[_name]

LAYER = 1
TOTAL = 8000  # rows of the synthetic table: 1000 per rank of 8
NAME = f"layers.{LAYER}.engram.embed"


def layer_file(path: Path, rows: int, rng, lo: int = 6, hi: int = 8) -> Path:
    """A one-file checkpoint holding an Engram table: FP8 bytes (rows, 256) and E8M0 scales (rows, 8).

    Every magnitude byte's exponent stays in ``lo .. hi``, so one block's values span at most ``2**13``
    and ``mx8_rows``'s row scale keeps them all normal in bias-7.
    """
    e = rng.integers(lo, hi + 1, (rows, 256)).astype(np.uint8)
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
def src(tmp_path: Path):
    """The default table: 8000 rows, every block's values normal in bias-7."""
    return reader(layer_file(tmp_path, TOTAL, np.random.default_rng(0)))


def expected(src, rows: slice) -> dict[int, bytes]:
    """The store's record for every row of ``rows``, built from ``engram_table``'s own yields."""
    out: dict[int, bytes] = {}
    for first, data, rs in engram_table(src, LAYER, rows):
        for i in range(len(data)):
            out[rows.start + first + i] = data[i].tobytes() + rs[i].tobytes()
    return out


def records(store: EngramStore, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The store's own FP8 half and scale for global rows ``ids``."""
    fp8 = np.empty((len(ids), 256), np.uint8)
    scales = np.empty(len(ids), np.float32)
    for k, i in enumerate(ids):
        view = store.row(int(i))
        assert view is not None
        record = np.frombuffer(view, np.uint8)
        fp8[k] = record[:256]
        scales[k] = np.frombuffer(record[256:], np.float32)[0]
    return fp8, scales


@pytest.mark.parametrize(
    ("total", "rank", "nranks"),
    [
        (TOTAL, 0, 1),
        (TOTAL, 1, 8),
        (TOTAL, 7, 8),
        (TOTAL + 3, 0, 8),  # 8003 rows over 8 ranks: the last rank's shard is short
        (TOTAL + 3, 7, 8),
        (10, 3, 8),  # fewer rows than ranks: ranks 3 .. 7 hold nothing
    ],
)
def test_byte_count_and_shard(tmp_path, total, rank, nranks):
    """1. ``nbytes`` and ``rows`` are the rank's shard of the table, in 260-byte records."""
    src = reader(layer_file(tmp_path, total, np.random.default_rng(total)))
    rows = table_rows(total, rank, nranks)
    store = EngramStore.create(src, LAYER, rows)
    n = rows.stop - rows.start
    assert store.rows == n
    assert store.nbytes == EngramStore.RECORD * n
    assert store.row0 == rows.start
    assert store.total == total
    assert store.array.nbytes == store.nbytes
    assert store.array.flags.c_contiguous
    assert store.array.dtype == np.uint8
    store.close()


@pytest.mark.parametrize(("rank", "nranks"), [(1, 8), (7, 8)])
def test_records_match_engram_table(src, rank, nranks):
    """2. 1000 random in-shard rows are ``engram_table``'s FP8 bytes then its scale, byte for byte."""
    rows = table_rows(TOTAL, rank, nranks)
    store = EngramStore.create(src, LAYER, rows)
    want = expected(src, rows)
    ids = np.random.default_rng(7).choice(
        np.arange(store.row0, store.row0 + store.rows), 1000, replace=False
    )
    assert len(want) == store.rows == 1000
    for i in ids:
        got = store.row(int(i))
        assert got is not None
        assert bytes(got) == want[int(i)], f"row {i}"
    store.close()


def test_nranks_hint_checks_the_shard(src):
    """``nranks_hint`` says how many shards the table has, and refuses a range that is not one of them."""
    rows = table_rows(TOTAL, 3, 8)
    store = EngramStore.create(src, LAYER, rows, nranks_hint=8)
    assert store.rows == rows.stop - rows.start
    store.close()
    with pytest.raises(ValueError, match="no shard"):
        EngramStore.create(src, LAYER, slice(0, 7), nranks_hint=8)


def test_scale_dequantizes_to_engram_rows(src):
    """3. The store's scale reproduces ``engram_rows`` exactly where the row is normal in bias-7."""
    rows = table_rows(TOTAL, 3, 8)
    store = EngramStore.create(src, LAYER, rows)
    ids = np.arange(store.row0, store.row0 + store.rows)
    fp8, scales = records(store, ids)
    got = OCP[fp8] * scales[:, None]
    want = engram_rows(src, LAYER, ids)
    normal = np.abs(want) >= scales[:, None] * 2.0**-6
    assert normal.all()  # this table's blocks are all normal after the conversion
    np.testing.assert_array_equal(got, want)  # 0 tolerance
    store.close()


def test_the_subnormal_bound_holds_across_the_whole_exponent_range(tmp_path):
    """3b. A table with every exponent: exact at and above ``2**-6 * row_scale``, and never more than
    ``2**-10 * row_scale`` (half of bias-7's smallest step at that scale) below it."""
    src = reader(layer_file(tmp_path, TOTAL, np.random.default_rng(11), 0, 15))
    rows = table_rows(TOTAL, 0, 1)
    store = EngramStore.create(src, LAYER, rows)
    ids = np.arange(store.row0, store.row0 + store.rows)
    fp8, scales = records(store, ids)
    got = OCP[fp8] * scales[:, None]
    want = engram_rows(src, LAYER, ids)
    normal = np.abs(want) >= scales[:, None] * 2.0**-6
    assert normal.any() and not normal.all()  # values on both grids
    np.testing.assert_array_equal(got[normal], want[normal])
    assert np.all(np.abs(got - want) <= scales[:, None] * 2.0**-10)
    store.close()


def test_out_of_shard_rows_are_refused(src):
    """4. A row outside the shard is ``None``, and ``copy_into`` writes nothing."""
    rows = table_rows(TOTAL, 3, 8)
    store = EngramStore.create(src, LAYER, rows)
    dest = np.full(EngramStore.RECORD, 0xAA, np.uint8)
    before = dest.copy()
    for i in (0, store.row0 - 1, store.row0 + store.rows, TOTAL - 1, TOTAL, -1):
        if store.row0 <= i < store.row0 + store.rows:
            continue  # in the shard: the record test covers it
        assert store.row(i) is None, i
        assert store.copy_into(i, memoryview(dest)) is False, i
        np.testing.assert_array_equal(dest, before)
    assert store.copy_into(store.row0, memoryview(dest)) is True
    first = store.row(store.row0)
    assert first is not None
    assert bytes(memoryview(dest)) == bytes(first)
    store.close()


def test_close_waits_for_a_reader_that_still_holds_a_row(src):
    """``close`` releases the mapping, and defers when a memoryview of a row still points into it."""
    store = EngramStore.create(src, LAYER, table_rows(TOTAL, 3, 8))
    view = store.row(store.row0)
    assert view is not None
    store.close()
    assert bytes(view)  # the record is still readable: the mapping is still there
    del view
    store.close()  # now it goes
    store.close()  # and a second close is a no-op


def test_record_reads_cross_a_page_boundary(src):
    """5. Rows 0, 1 and n - 1 of a shard whose 260-byte records are not page aligned."""
    first = table_rows(TOTAL, 0, 8).start
    rows = slice(
        first, first + 100
    )  # 26000 bytes: six pages, and no record after the first starts on one
    store = EngramStore.create(src, LAYER, rows)
    want = expected(src, rows)
    n = store.rows
    assert n == 100 and store.nbytes > 4096
    assert [k for k in range(n) if 260 * k % 4096 == 0] == [0]
    for k in (0, 1, n - 1):
        i = store.row0 + k
        view = store.row(i)
        assert view is not None
        assert bytes(view) == want[i], k
        dest = np.zeros(EngramStore.RECORD, np.uint8)
        assert store.copy_into(i, memoryview(dest)) is True
        assert dest.tobytes() == want[i], k
    store.close()
