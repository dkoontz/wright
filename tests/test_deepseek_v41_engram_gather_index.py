"""The ``eg_gather`` index change, proved without a card: the same lookup, one buffer apart.

Before PLAN.md step 2, the kernel read the hashed row of the rank's own table shard,
``r = idx[j, t] - row0``, and wrote zeros when ``r`` was outside ``0 <= r < R``. After it, the kernel reads
``r = t * J + j`` of a ``J * T`` row staging buffer, and the host fills that buffer with the shard's rows and
zeros outside it (step 3). This file models both mappings over the same ids and shows that they agree bit for
bit once the host has staged the rows that way, and that the rows outside the shard contribute zeros.

It also checks the three places a card host would otherwise be the first to notice: the graph's tensor shapes,
the member split that ``glue.cpp`` derives from them, and the kernel's signature and index line. Nothing here
needs a card, a checkpoint or the Rust extension.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np

GAUDI = Path(__file__).resolve().parents[1] / "models/gaudi/resin_models_gaudi"
LAYERS = (GAUDI / "deepseek_v41/layers.py").read_text()
GLUE = (GAUDI / "synapse/native/glue.cpp").read_text()
KERNEL = (GAUDI / "kernels/eg_gather.c").read_text()

J = 24  # hashed rows per token: 6144 / 256
RANKS = 8
WIDTH = 256


def _function(module: str, name: str) -> str:
    """The source of the top-level Python function ``name`` of ``module`` (empty when it is gone)."""
    for node in ast.parse(module).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(module, node) or ""
    return ""


def _c_function(text: str, name: str) -> str:
    """The source of the C function ``name``: from its signature line to the first line that is only
    ``}`` (empty when it is gone). ``glue.cpp`` is not Python, so this is not ``_function``."""
    match = re.search(rf"^[a-z ]*\b{name}\(.*?^\}}", text, re.MULTILINE | re.DOTALL)
    return match.group(0) if match else ""


def shard(total: int, rank: int, ranks: int = RANKS) -> slice:
    """This rank's contiguous share of ``total`` rows, as ``weights.table_rows`` splits it."""
    per = -(-total // ranks)
    return slice(min(per * rank, total), min(per * (rank + 1), total))


def fp8_value(b: np.ndarray) -> np.ndarray:
    """E4M3 bias 7 bytes -> values (subnormals to 2^-9, exponent 15 unused by the conversion)."""
    b = b.astype(np.int64)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e > 0, (8 + m) * np.exp2(e - 10.0), m * np.exp2(-9.0))
    return np.where(b & 0x80, -v, v)


def old_lookup(
    table: np.ndarray, scales: np.ndarray, idx: np.ndarray, row0: int
) -> np.ndarray:
    """The pre-step-2 kernel over one rank's shard: ``out[t, j] = table[i, idx[j, t] - row0] *
    scales[idx[j, t] - row0]`` when the row is inside the shard, and zeros when it is not.

    ``table`` is the shard's raw bytes (R, 256) and ``scales`` its (R,) f32, as ``_load_table`` allocated
    them; ``idx`` is (J, T)."""
    R = table.shape[0]
    out = np.zeros((idx.shape[1], idx.shape[0], WIDTH), np.float32)
    for t in range(idx.shape[1]):
        for j in range(idx.shape[0]):
            r = int(idx[j, t]) - row0
            if 0 <= r < R:
                out[t, j] = fp8_value(table[r]) * scales[r]
    return out


def stage(
    table: np.ndarray, scales: np.ndarray, idx: np.ndarray, row0: int
) -> tuple[np.ndarray, np.ndarray]:
    """The host fill of PLAN.md step 3, at ``t * J + j``: this rank's row where the id is inside its shard,
    zeros where it is not. Returns the staged ``(J * T, 256)`` bytes and their ``(J * T,)`` scales; an
    all-zero byte row with a zero scale is the value zero, which is what the old kernel's guard wrote."""
    R, T = table.shape[0], idx.shape[1]
    staged = np.zeros((J * T, WIDTH), np.uint8)
    staged_rs = np.zeros((J * T,), np.float32)
    for t in range(T):
        for j in range(J):
            r = int(idx[j, t]) - row0
            if 0 <= r < R:
                staged[t * J + j] = table[r]
                staged_rs[t * J + j] = scales[r]
    return staged, staged_rs


def new_lookup(staged: np.ndarray, staged_rs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """The post-step-2 kernel: ``out[t, j] = table[i, t * J + j] * rs[t * J + j]``, the bounds guard
    modelled too. The (J, T) split is the output's, so ``r`` is inside ``J * T`` by construction."""
    T, R = idx.shape[1], staged.shape[0]
    out = np.zeros((T, J, WIDTH), np.float32)
    for t in range(T):
        for j in range(J):
            r = t * J + j
            if r < R:
                out[t, j] = fp8_value(staged[r]) * staged_rs[r]
    return out


def rank_inputs(rng, total: int, rank: int, T: int):
    """One rank's shard of a random table, and (J, T) ids that hit both inside and outside the shard."""
    rows = shard(total, rank)
    n = rows.stop - rows.start
    table = rng.integers(0, 256, (n, WIDTH), dtype=np.uint8)
    table = np.where((table & 0x7F) == 0x7F, table - 1, table)  # no NaN byte
    scales = np.exp2(rng.integers(-8, 8, (n,))).astype(np.float32)
    inside = rng.integers(rows.start, rows.start + n, (J, T))
    outside = rng.integers(0, total, (J, T))
    outside = np.where(
        (outside >= rows.start) & (outside < rows.start + n),
        (outside + n) % total,  # (still outside the shard: it moved a whole shard on)
        outside,
    )
    idx = np.where(rng.random((J, T)) < 0.5, inside, outside).astype(np.int32)
    return table, scales, idx, rows.start, n


def test_staged_mapping_reproduces_the_old_lookup():
    """Every rank: the staged rows give the same values bit for bit, and the other rows give zeros."""
    rng = np.random.default_rng(11)
    total = 4003  # not a multiple of RANKS, so the last rank's share is short
    for rank in range(RANKS):
        table, scales, idx, row0, n = rank_inputs(rng, total, rank, T=5)
        before = old_lookup(table, scales, idx, row0)
        staged, staged_rs = stage(table, scales, idx, row0)
        after = new_lookup(staged, staged_rs, idx)
        np.testing.assert_array_equal(after, before, err_msg=f"rank {rank}")
        local = idx - row0  # (J, T)
        inside = (local >= 0) & (local < n)
        assert inside.any() and not inside.all(), f"rank {rank}: both cases must be exercised"
        for t in range(idx.shape[1]):
            for j in range(J):
                if not inside[j, t]:
                    np.testing.assert_array_equal(after[t, j], np.zeros(WIDTH, np.float32))
                else:
                    np.testing.assert_array_equal(
                        after[t, j], fp8_value(table[local[j, t]]) * scales[local[j, t]]
                    )


def test_the_rank_sum_is_the_full_lookup():
    """For an id inside some rank's shard, exactly that rank contributes the row and the others contribute
    zeros, so the all-reduce over the ranks is the unsharded lookup: the old kernel's semantics, kept."""
    rng = np.random.default_rng(13)
    total = 4003
    T = 3
    ids = rng.integers(0, total, (J, T)).astype(np.int32)  # every id is in exactly one shard
    whole = rng.integers(0, 256, (total, WIDTH), dtype=np.uint8)
    whole = np.where((whole & 0x7F) == 0x7F, whole - 1, whole)
    wscale = np.exp2(rng.integers(-8, 8, (total,))).astype(np.float32)
    staged_ranks = []
    for rank in range(RANKS):
        rows = shard(total, rank)
        table, scales = whole[rows], wscale[rows]
        staged, staged_rs = stage(table, scales, ids, rows.start)
        staged_ranks.append(new_lookup(staged, staged_rs, ids))
    summed = np.sum(staged_ranks, axis=0)
    want = np.zeros((T, J, WIDTH), np.float32)
    for t in range(T):
        for j in range(J):
            want[t, j] = fp8_value(whole[ids[j, t]]) * wscale[ids[j, t]]
    np.testing.assert_array_equal(summed, want)


def test_the_staging_order_is_load_bearing():
    """The old ``idx - row0`` applied to the staging buffer would read the wrong rows, which is why the
    kernel had to change and the rows had to be staged ``t`` outer, ``j`` inner."""
    rng = np.random.default_rng(12)
    table, scales, idx, row0, _n = rank_inputs(rng, 4003, rank=3, T=5)
    staged, staged_rs = stage(table, scales, idx, row0)
    after = new_lookup(staged, staged_rs, idx)
    wrong = np.zeros_like(after)
    for t in range(idx.shape[1]):
        for j in range(J):
            r = int(idx[j, t]) - row0  # what the kernel would compute if idx had stayed
            if 0 <= r < staged.shape[0]:
                wrong[t, j] = fp8_value(staged[r]) * staged_rs[r]
    assert not np.array_equal(wrong, after), "the staging layout must be load-bearing"


def test_the_graph_takes_the_staging_buffer_and_names_only_T():
    """``engram_gather_graph`` binds the staging tensors, keeps ``eg_emb``'s shape, and drops ``rows``,
    ``row0`` and ``vocab`` from itself and from the recipe name."""
    graph = _function(LAYERS, "engram_gather_graph")
    assert graph, "engram_gather_graph is gone"
    assert "def engram_gather_graph(device: Device, dims: Dims, tokens: int) -> Graph" in graph, graph
    assert 'lg.input("eg_table", (256, J * T), F8)' in graph, graph
    assert 'lg.input("eg_rs", (J * T,), F32)' in graph, graph
    assert 'lg.input("eg_emb", (256 * J, T), F32)' in graph, graph
    assert 'f"engram_gather_T{T}"' in graph, graph
    for gone in ('"eg_idx"', '"eg_xh"', '"eg_xl"', '"eg_a0"', '"eg_hp"', "row0", "vocab"):
        assert gone not in graph, f"{gone} survived in engram_gather_graph"


def test_the_geometry_derives_the_split_from_the_output():
    """``geom_eg_gather`` takes [J, T] from ``eg_emb`` (256 J, T): J = dim 0 / 256, T = dim 1.

    The old function read input index 2 (``idx``), which this graph no longer has. The staged tensors alone
    give the product ``J * T`` and cannot split it, so the output, whose dim 0 is 256 J and dim 1 is T, is
    what the member space comes from."""
    geometry = _c_function(GLUE, "geom_eg_gather")
    assert geometry, "geom_eg_gather is gone"
    assert "sz(p, true, 0, 0) / 256" in geometry, geometry
    assert "sz(p, true, 0, 1)" in geometry, geometry
    assert "sz(p, false," not in geometry, geometry  # no input index left to read
    for T in (1, 5, 64, 2048):
        memb = (256 * J // 256, T)  # [J, T] as the glue fills is[0], is[1]
        assert memb == (J, T), (T, memb)
        assert memb[0] * memb[1] == J * T  # one member per staged row per launch
        assert 256 * memb[0] == 256 * J  # the output rows the kernel writes per column


def test_the_kernel_no_longer_reads_idx_or_row0():
    """The kernel's signature, its index line and its header comment, as the staging change leaves them."""
    signature = re.search(r"^void main\(([^)]*)\)", KERNEL, re.MULTILINE)
    assert signature, "the kernel's main is gone"
    assert signature.group(1) == "tensor table, tensor rs, tensor out", signature.group(1)
    assert "const int r = t * J + j;" in KERNEL, KERNEL
    for gone in ("row0", "idx", "s_i32_ld_g"):
        assert gone not in KERNEL, f"{gone} survived in eg_gather.c"
    assert "t * J + j" in KERNEL  # the header comment states the staged row
