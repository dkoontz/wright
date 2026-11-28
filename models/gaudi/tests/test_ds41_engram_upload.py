"""The step program's two Engram uploads onto a card: PLAN.md step 3 leaves the pinned copy in two contiguous runs
(``ds41::engram_uploads``), and step 4's step program moves them to the gather's ``eg_table`` then its ``eg_rs``
with two ``Op::Upload`` calls from that pinned copy.

**This test did not run where it was written: that host has no Gaudi card, no Synapse SDK and no tpc-clang.**
It is written to be the card's check of step 4:

1. the two runs tile the pinned copy exactly: ``256 * J * T`` bytes then ``4 * J * T``, no gap and no overlap,
   and ``J * T * 260`` in total, which is step 3's staged byte count (``ds41::stage_engram``'s destination);
2. the two non-blocking uploads of those runs from the pinned copy land the staged rows, so the gather's output
   is the pre-change path's output bit for bit: the old kernel's ``idx - row0`` lookup of this rank's rows, and
   zeros where the id is outside its shard (the reference ``test_engram_gather_and_gate`` in
   ``test_ds41_kernels.py`` asserts against).

What it does not prove: that ``GaudiProgram.upload`` emits the same two runs. It drives them through the
runtime's own ``h2d_async``, because a step program needs a whole runner to build. The byte layout is
checked against the step program's own emitter, without a card, in
``tests/test_deepseek_v41_engram_upload.py``.

Run it on a Gaudi 2 host with:

    uv run --no-sync python -m pytest -q models/gaudi/tests/test_ds41_engram_upload.py
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

ENGRAM_RECORD = 260  # one table row: 256 bias-7 FP8 bytes, then its f32 scale
ENGRAM_FP8 = 256  # the FP8 bytes of that record
J = 24  # Engram rows per column


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened


@pytest.fixture(scope="module")
def recipes(device, tmp_path_factory):
    from resin_models_gaudi.synapse.graph import RecipeCache

    return RecipeCache(device, tmp_path_factory.mktemp("recipes"))


def engram_uploads(rows: int) -> list[tuple[int, int]]:
    """``ds41::engram_uploads``: a staged copy's two runs, as (offset, bytes) in the pinned copy."""
    return [(0, rows * ENGRAM_FP8), (rows * ENGRAM_FP8, rows * 4)]


def engram_stride(record_bytes: int) -> int:
    """``model.engram_stride``: the pinned copy size, ``record_bytes`` rounded up to 256."""
    return -(-record_bytes // 256) * 256


def stage(store: np.ndarray, row0: int, ids: np.ndarray) -> np.ndarray:
    """``ds41::stage_engram``: one step's rows in the pinned copy's layout.

    A record is 260 bytes, so a copy of ``n`` records is ``n * 256`` bytes of FP8 rows and then ``n * 4`` bytes
    of f32 scales. An id outside this rank's shard stages zeros, so the sum over the ranks is the lookup.

    ``store`` is this rank's table, either as its ``(rows, 260)`` records or as the flat ``uint8`` array
    ``EngramStore.array`` hands Rust. Rust sees bytes and addresses a record at ``at * 260``, so flatten
    first: ``len(store)`` of a ``(1024, 260)`` array counts 1,024 records, not 1,024 * 260 bytes, and the
    shard test below would then pass for three rows and skip every other one in silence.
    """
    store = np.ascontiguousarray(store).reshape(-1)
    n = len(ids)
    dest = np.zeros(n * ENGRAM_RECORD, np.uint8)
    (t0, tb), (s0, _) = engram_uploads(n)
    assert len(dest) == t0 + tb + n * 4
    for k, idx in enumerate(ids):
        at = int(idx) - row0
        if not 0 <= at < len(store) // ENGRAM_RECORD:
            continue
        record = store[at * ENGRAM_RECORD : (at + 1) * ENGRAM_RECORD]
        dest[t0 + k * ENGRAM_FP8 : t0 + (k + 1) * ENGRAM_FP8] = record[:ENGRAM_FP8]
        dest[s0 + k * 4 : s0 + (k + 1) * 4] = record[ENGRAM_FP8:]
    return dest


def test_two_uploads_land_the_staging_and_the_gather_is_unchanged(device, recipes):
    """Step 4 on a card: two contiguous uploads from the pinned copy, the gather's output as before."""
    from resin_models_gaudi.deepseek_v41.weights import OCP, inc_values, mx8_rows
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F8, F32, NUMPY_DTYPE

    rng = np.random.default_rng(41)
    T, R, row0 = 5, 1024, 3000
    # the rank's shard of the checkpoint's table, converted to bias-7 FP8 with one scale per row
    raw = rng.integers(0, 256, (R, 256), dtype=np.uint8)
    raw = np.where((raw & 0x7F) == 0x7F, raw - 1, raw).astype(np.uint8)
    rscale = rng.integers(120, 124, (R, 8), dtype=np.uint8)
    conv = mx8_rows(raw, rscale, tau=False)
    store = np.ascontiguousarray(
        np.concatenate(
            [conv.bytes, conv.row_scales.astype(np.float32).view(np.uint8).reshape(R, 4)], axis=1
        )
    )
    assert store.shape == (R, ENGRAM_RECORD)

    # the step's ids, column-major (t outer then j): some inside this rank's shard, some outside it both ways
    ids = rng.integers(row0 - 500, row0 + R + 500, (T, J)).astype(np.int64)
    local = ids - row0
    have = (local >= 0) & (local < R)
    assert have.any() and not have.all(), "the shard guard must be exercised"

    # 1. the two runs tile the staged copy, and their total is step 3's staged byte count
    packed = stage(store, row0, ids.reshape(-1))
    (t0, tb), (s0, sb) = engram_uploads(T * J)
    assert (t0, tb, s0, sb) == (0, ENGRAM_FP8 * J * T, ENGRAM_FP8 * J * T, 4 * J * T)
    assert t0 + tb == s0, "the second run starts where the first ends: no gap, no overlap"
    assert s0 + sb == len(packed) == J * T * ENGRAM_RECORD

    # the pinned copy: two halves, the double buffer `_engram_stage` allocates
    stride = engram_stride(len(packed))
    pinned = device.host_buffer(2 * stride, np.uint8)
    half = pinned[t0 : t0 + stride]  # half 0: what `R_IMAGE` = 0 names
    half[: len(packed)] = packed[None, :]

    table, rs = device.malloc(tb), device.malloc(sb)
    emb = device.malloc(4 * 256 * J * T)
    g = Graph(device, "t_ds41_engram_upload")
    g.node(
        "rg_eg_gather_f32",
        [g.input("table", (256, J * T), F8), g.input("rs", (J * T,), F32)],
        [g.input("emb", (256 * J, T), F32)],
    )
    recipe = recipes.compile(g)
    try:
        # step 4's two `Op::Upload`s: the FP8 rows first, then the scales, from the one pinned half
        device.h2d_async(table, half[t0 : t0 + tb])
        device.h2d_async(rs, half[s0 : s0 + sb])
        recipe.bind("table", table)
        recipe.bind("rs", rs)
        recipe.bind("emb", emb)
        recipe.launch()
        device.sync()
        got = device.d2h(emb, (256 * J, T), NUMPY_DTYPE[F32])
    finally:
        device.free(table)
        device.free(rs)
        device.free(emb)

    # 2. the pre-change path's output: the old kernel's `idx - row0` lookup, zeros outside this rank's shard
    rows = inc_values(conv.bytes) * conv.row_scales[:, None]
    want = np.zeros((T, J, 256))
    want[have] = rows[local[have]]
    assert (
        np.count_nonzero(
            rows != OCP[raw] * np.exp2(rscale.astype(np.float64) - 127).repeat(32, 1)
        )
        == conv.inexact
    )
    np.testing.assert_array_equal(got.reshape(T, J, 256), want.astype(np.float32))


def test_a_decode_step_stages_its_own_rows_and_the_gather_matches_the_pre_change_path(
    device, recipes
):
    """Step 5 on a card: a **decode** step's staging now holds real rows, and the gather's output is
    what the pre-change `idx - row0` path gave for the same ids.

    **This test did not run where it was written** (no Gaudi card, no Synapse SDK, no tpc-clang), so it
    is pending like the prefill case above. It is the decode half of step 5's card check.

    Before step 5, a decode shape's tables carried no host Engram ids (`hashed()` was true for every
    decode shape), so the executor staged nothing, the two uploads moved zeros and `eg_gather`
    contributed nothing. The point here is that a one-token-per-row step's ids, hashed on the host,
    stage the same rows a prefill chunk's do: `T = 1` is the shape a plain decode step fills, and its
    24 staged rows per layer are that column's heads.
    """
    from resin_models_gaudi.deepseek_v41.weights import OCP, inc_values, mx8_rows
    from resin_models_gaudi.synapse.graph import Graph
    from resin_models_gaudi.synapse.runtime import F8, F32, NUMPY_DTYPE

    rng = np.random.default_rng(59)
    T, R, row0 = 1, 1024, 3000  # one column: the decode bucket a plain step fills
    raw = rng.integers(0, 256, (R, 256), dtype=np.uint8)
    raw = np.where((raw & 0x7F) == 0x7F, raw - 1, raw).astype(np.uint8)
    rscale = rng.integers(120, 124, (R, 8), dtype=np.uint8)
    conv = mx8_rows(raw, rscale, tau=False)
    store = np.ascontiguousarray(
        np.concatenate(
            [conv.bytes, conv.row_scales.astype(np.float32).view(np.uint8).reshape(R, 4)], axis=1
        )
    )
    assert store.shape == (R, ENGRAM_RECORD)

    # the step's ids (`t * J + j`: one column, 24 heads), some in this rank's shard and some outside it
    ids = rng.integers(row0 - 500, row0 + R + 500, (T, J)).astype(np.int64)
    local = ids - row0
    have = (local >= 0) & (local < R)
    assert have.any() and not have.all(), "the shard guard must be exercised"

    # `ds41::stage_engram`'s destination for a one-column step: the two contiguous runs, J * 260 bytes
    packed = stage(store, row0, ids.reshape(-1))
    (t0, tb), (s0, sb) = engram_uploads(T * J)
    assert s0 + sb == len(packed) == J * ENGRAM_RECORD

    stride = engram_stride(len(packed))
    pinned = device.host_buffer(2 * stride, np.uint8)
    half = pinned[t0 : t0 + stride]
    half[: len(packed)] = packed[None, :]

    table, rs = device.malloc(tb), device.malloc(sb)
    emb = device.malloc(4 * 256 * J * T)
    g = Graph(device, "t_ds41_engram_decode_upload")
    g.node(
        "rg_eg_gather_f32",
        [g.input("table", (256, J * T), F8), g.input("rs", (J * T,), F32)],
        [g.input("emb", (256 * J, T), F32)],
    )
    recipe = recipes.compile(g)
    try:
        device.h2d_async(table, half[t0 : t0 + tb])
        device.h2d_async(rs, half[s0 : s0 + sb])
        recipe.bind("table", table)
        recipe.bind("rs", rs)
        recipe.bind("emb", emb)
        recipe.launch()
        device.sync()
        got = device.d2h(emb, (256 * J, T), NUMPY_DTYPE[F32])
    finally:
        device.free(table)
        device.free(rs)
        device.free(emb)

    # the pre-change path: the old kernel's `idx - row0` lookup, zeros outside this rank's shard
    rows = inc_values(conv.bytes) * conv.row_scales[:, None]
    want = np.zeros((T, J, 256))
    want[have] = rows[local[have]]
    assert (
        np.count_nonzero(
            rows != OCP[raw] * np.exp2(rscale.astype(np.float64) - 127).repeat(32, 1)
        )
        == conv.inexact
    )
    np.testing.assert_array_equal(got.reshape(T, J, 256), want.astype(np.float32))


def test_the_host_hash_is_the_one_place_a_step_gets_its_ids():
    """Step 5, structurally: the model no longer has a device hash to fall back to.

    A card test cannot call the model's fill here, but it can prove the wiring that led to the zeros is
    gone: no `hashed()`, no device hash kernel, and the staging is filled for every shape whose tables
    carry host ids. Checked from the source, so it runs with the card fixtures above and passes on a host
    without one when this file is skipped.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    model = (root / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()
    assert "def hashed(" not in model
    assert "_hash_tables" not in model
    assert not (root / "models/gaudi/resin_models_gaudi/kernels/eg_hash.c").exists()
    executor = (root / "crates/resin-py/src/gaudi_ds41.rs").read_text()
    assert "with_tokens && !tables.engram_ids.is_empty() && self.engram.contains_key(&shape)" in (
        executor
    ), "the fill's staging gate changed shape"
