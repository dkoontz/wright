"""PLAN.md step 5: every step hashes its Engram ids on the host, and this model never overlaps.

Three subjects, all hardware-free (no card, no real checkpoint, no built extension).

1. **The device hash is gone.** ``kernels/eg_hash.c`` is deleted and nothing registers it: the kernel
   listing is a glob over ``kernels/*.c`` and the glue dispatches by kernel-file prefix, so a leftover
   file would be compiled and served. ``eg_hash`` / ``eg_xh`` / ``eg_xl`` / ``eg_a0`` / ``eg_hp`` /
   ``eg_vocab`` / ``engram_hash_tables`` appear nowhere outside this plan's documentation and the
   changelog. A dangling registration is a bug, not dead weight, so the check is a whole-tree grep.
2. **A decode shape's tables carry host hash ids.** ``_Tables`` lays out ``eg.<layer>`` for every
   shape with Engram layers, and ``_native_fill`` gives every shape its ``engram_ids`` entry. A decode
   step's id table is the Engram hash of the step's own tokens, for a plain decode shape (one column a
   row) and for a multi-column one (``real > 1``), and its ids name the same table rows ``engram_rows``
   reads (the development reference, which step 1's store test holds to the checkpoint's bytes).
3. **No path runs this model with overlap on.** ``enqueue_call``'s ``sync`` decision gained a last
   term, ``|| NO_OVERLAP``, with ``NO_OVERLAP`` a ``true`` constant, so every call takes the ``sync``
   branch (``forward_native``). That matters because the overlapped path is the continuation that
   fills no tokens: its tables would be the previous step's.

``resin-py`` does not build on this host, so nothing here imports the extension: the Python side runs
``ds41_reference.ReferenceModel`` (whose ``_fill_tokens`` the native fill is held to byte for byte by
``tests/test_deepseek_v41_native_fill.py``), and the Rust side is read from its own source. The Rust
fill's own refusal of a multi-column step without tokens is covered by ``cargo test -p resin-gaudi``
(``ds41::tests``), not here.
"""

from __future__ import annotations

import ast
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


def _resin_or_stub() -> bool:
    """Make ``import resin`` work on a host with no built extension, and say whether it was stubbed.

    ``resin/__init__.py`` reads name after name out of ``resin._resin``, so an empty module that
    answers any name is enough to reach the numpy-only code. A host with the built extension never
    takes this branch, and the stub does not outlive this module's imports.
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

import ds41_reference as R  # noqa: E402
from safetensors_files import write_safetensors  # noqa: E402

from resin.models.deepseek_v41.engram import EngramHash, next_prime  # noqa: E402
from resin_models_gaudi.deepseek_v41 import model as M  # noqa: E402
from resin_models_gaudi.deepseek_v41.weights import engram_rows, reader  # noqa: E402

if _stubbed:  # the subjects above hold their own references; leave the session as it was found
    for _name in [n for n in sys.modules if n == "resin" or n.startswith("resin.")]:
        del sys.modules[_name]

ROOT = Path(__file__).resolve().parents[1]
MODEL = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()
NATIVE = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/native.py").read_text()
WEIGHTS = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/weights.py").read_text()
EXECUTOR = (ROOT / "crates/resin-py/src/gaudi_ds41.rs").read_text()
RUST = (ROOT / "crates/resin-gaudi/src/ds41/mod.rs").read_text()
BUILD = (ROOT / "models/gaudi/resin_models_gaudi/synapse/build.py").read_text()
GLUE = (ROOT / "models/gaudi/resin_models_gaudi/synapse/native/glue.cpp").read_text()
KERNELS = ROOT / "models/gaudi/resin_models_gaudi/kernels"

DEVICE_HASH_NAMES = (
    "eg_hash",
    "eg_xh",
    "eg_xl",
    "eg_a0",
    "eg_hp",
    "eg_vocab",
    "engram_hash_tables",
    "split64",
)
# what may still name a retired thing: the plan, the changelog, and the goals reports
DOCUMENTATION = ("goals/", "CHANGELOG.md", "MODIFICATIONS.md")
# tests that name a retired thing only to assert it is absent from a graph or a kernel signature
ABSENCE_CHECKS = (
    "tests/test_deepseek_v41_engram_gather_index.py",
    "tests/test_deepseek_v41_engram_host_ids.py",
    "models/gaudi/tests/test_ds41_engram_upload.py",
)

LAYERS_ENG = (1, 3)  # two Engram layers, so the flat ids layout cannot pass for a one-layer one
NGRAM = 4
HEADS = 8  # the checkpoint's engram_n_heads, which fixes J = 24
J = (NGRAM - 1) * HEADS
VOCAB = 500
CAP = 64  # the widest decode bucket these steps fit
LAYER = LAYERS_ENG[0]  # the synthetic checkpoint's Engram layer
TOTAL = 8000  # rows of its table: it holds every id the small primes below can name


# ---------------------------------------------------------------- 1. no dangling device hash


def test_the_device_hash_kernel_is_deleted_and_nothing_registers_it():
    """``kernels/eg_hash.c`` is gone, and no listing, recipe name or glue entry names it.

    ``synapse/build.py`` compiles every ``kernels/*.c`` and the glue builds one kernel node per file,
    so deleting the file is the whole registration; this pins that the file is gone and that nothing
    kept its name.
    """
    assert not (KERNELS / "eg_hash.c").exists(), "kernels/eg_hash.c is back"
    assert 'KERNELS.glob("*.c")' in BUILD, BUILD
    # the glue dispatches by kernel-file prefix, and the graph's recipe was `rg_eg_hash_f32`
    assert "eg_hash" not in GLUE
    assert "eg_hash" not in MODEL
    assert "eg_hash" not in WEIGHTS
    assert "eg_hash" not in EXECUTOR
    assert "eg_hash" not in RUST


def test_the_retired_names_appear_only_in_documentation():
    """A whole-tree grep: every retired name is gone from the code, the tables and the tests.

    ``split64`` retires with ``engram_hash_tables``: its only callers were the device hash's two
    tables. ``eg_vocab`` was the hash's vocabulary size, read by the retired gather graph.
    """
    offenders = []
    suffixes = {".py", ".rs", ".c", ".h", ".cpp", ".json", ".toml", ".txt", ".pyi"}
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT).as_posix()
        if not path.is_file() or rel.startswith(DOCUMENTATION):
            continue
        if any(part.startswith(".") for part in rel.split("/")):
            continue
        if path.suffix not in suffixes:
            continue
        if rel in ABSENCE_CHECKS:
            continue  # these name the retired names only to assert that they are gone
        text = path.read_text(errors="ignore")
        offenders.extend(f"{rel}: {name}" for name in DEVICE_HASH_NAMES if name in text)
    assert offenders == [], offenders


def test_the_model_lays_out_no_device_hash_table_and_no_device_hash_path():
    """``_Tables`` writes ``eg.<layer>`` for every shape, ``hashed`` and ``_hash_tables`` are gone, and
    the Rust step tables have no device-hash entry."""
    module = ast.parse(MODEL)
    names = {node.name for node in ast.walk(module) if isinstance(node, ast.FunctionDef)}
    assert "hashed" not in names
    assert "_hash_tables" not in names
    tables = _function(MODEL, "_Tables", "__init__")
    assert 'add(f"eg.{layer}", i32, T, J)' in tables, tables
    assert "hashed" not in tables and "eg_xh" not in tables and "eg_xl" not in tables
    # the Rust `Tables` field the device path filled
    assert "pub engram: Vec<(usize, usize, usize)>" not in RUST
    assert "pub engram_ids: Vec<(usize, usize)>" in RUST


def test_weights_no_longer_builds_the_device_hash_tables():
    module = ast.parse(WEIGHTS)
    names = {node.name for node in ast.walk(module) if isinstance(node, ast.FunctionDef)}
    assert "engram_hash_tables" not in names
    assert "split64" not in names
    assert "engram_rows" in names, "the development reference must stay"


# ---------------------------------------------------------------- 2. decode shapes hash on the host


def _function(text: str, *names: str) -> str:
    """The source of a Python function or method, by the names on its path (``_Tables``, ``__init__``)."""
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


def _method(text: str, name: str) -> str:
    """A Rust method's whole body, ``fn name(`` through its matching closing brace.

    ``resin-py`` does not build on this host, so the executor's decisions are read from their source
    (the pattern of ``tests/test_deepseek_v41_engram_upload.py``'s ``_rust_fn``, with brace matching
    rather than the first closing line, because these functions nest).
    """
    match = re.search(rf"^\s*fn {name}\(", text, re.MULTILINE)
    assert match, f"no Rust fn {name}"
    depth, at = 0, text.index("{", text.index(")", match.start()))
    for i in range(at, len(text)):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        if depth == 0:
            return text[match.start() : i + 1]
    raise AssertionError(f"{name}'s braces do not close")


def _layout() -> Any:
    """The model fields ``_Tables`` reads for a text model with no compressed owner and no DSpark.

    ``Any`` because it is a stand-in, not a ``DeepSeekV41Gaudi``: a test model built this way is the
    idiom of ``tests/test_deepseek_v41_step_program.py``."""
    return SimpleNamespace(
        cfg=SimpleNamespace(
            vision=False, compress_ratios=(0, 1, 1, 1, 1), candidate_source_layer=-1
        ),
        geo=SimpleNamespace(owners=(), pending_owners=()),
        engram_layers=LAYERS_ENG,
        engram="card",
        n_layers=len(LAYERS_ENG),
        stages=0,
        block=5,
        pages=1,
        dense=lambda s: False,
        ixc_launches=lambda s: 0,
        ix_launches=lambda s, r: 0,
    )


def _shape_model() -> Any:
    """``object.__new__(ReferenceModel)`` with what ``_fill_tokens`` / ``_engram_ids`` read (``Any``, as
    the other test models of this package are)."""
    m: Any = object.__new__(R.ReferenceModel)
    m.cfg = SimpleNamespace(
        engram_layer_ids=LAYERS_ENG,
        engram_max_ngram_size=NGRAM,
        engram_n_heads=HEADS,
    )
    m.engram_layers = LAYERS_ENG
    m.engram = "card"
    m._hash = _hash()
    return m


def _hash():
    """Deterministic hash tables of the checkpoint's geometry (no tokenizer, no checkpoint)."""
    rng = np.random.default_rng(11)
    layers = len(LAYERS_ENG)
    primes, seen = np.empty((layers, NGRAM - 1, HEADS), np.int64), set()
    for k in range(layers):
        for g in range(NGRAM - 1):
            current = 101  # small primes, so every id is a row of the synthetic table below
            for h in range(HEADS):
                current = next_prime(current, seen)
                seen.add(current)
                primes[k, g, h] = current
    flat = primes.reshape(layers, -1)
    offsets = np.concatenate(
        [np.zeros((layers, 1), np.int64), np.cumsum(flat, 1)[:, :-1]], 1
    )
    bound = (np.iinfo(np.int64).max // VOCAB) // 2
    multipliers = np.stack(
        [rng.integers(1, bound, NGRAM, dtype=np.int64) * 2 + 1 for _ in range(layers)]
    )
    token_map = rng.integers(0, VOCAB, VOCAB).astype(np.int64)
    return EngramHash(token_map, 7, multipliers, primes, offsets)


def _step(t: int, plain: bool, seed: int = 3):
    """A decode step of ``t`` columns: one column a row (``plain``) or one to four a row, and its tokens.

    Columns run left to right, so every row after the first has columns behind its own: that is what
    makes the ``real > 1`` case read ``tokens[column + j - 1]`` and not just ``Row.before``.
    """
    rng = np.random.default_rng(seed)
    rows, column = [], 0
    while column < t:
        real = 1 if plain else min(int(rng.integers(1, 5)), t - column)
        rows.append(
            M.Row(
                column,
                int(column) * 7 + 11,  # past the start, so `before` is a real window
                real,
                rng.integers(0, 1 << 12, 2) * 2 + 1,
                rng.integers(0, 1 << 10, 2),
                0,
                rng.integers(0, 1 << 12, 2),
                rng.integers(0, VOCAB, NGRAM - 1),
            )
        )
        column += real
    return rows, rng.integers(0, VOCAB, column).astype(np.int64), column


def _expected_ids(rows, tokens, t: int, h) -> np.ndarray:
    """``(t, layers, J)``: ``EngramHash.ids`` of each column's window, which ``eg.<layer>`` must hold.

    ``EngramHash.ids`` is the model's public hash, held to the checkpoint's own ``inference/engram.py``
    by ``test_deepseek_v41_engram.py``. Each column's history is its row's ``before`` and then the
    step's tokens from the row's first column on, which is what ``enqueue``'s ``harvest`` records before
    it fills. The ids here are the rows ``engram_rows`` reads (test 1c).
    """
    out = np.zeros((t, len(LAYERS_ENG), J), np.int64)
    for r in rows:
        before = np.asarray(r.before, np.int64)
        history = np.concatenate([before, tokens[r.column :]])
        # the row's own columns' absolute positions; `before` sits `len(before)` before its first
        # column, so `offset` maps a position onto its history index
        positions = r.pos0 + np.arange(r.real, dtype=np.int64)
        out[r.column : r.column + r.real] = h.ids(
            h.compress(history), positions, offset=r.pos0 - len(before)
        )
    return out


def _fill(m, t: int, plain: bool, k: int = 0):
    """Fill decode shape ``t``'s tables from the reference's own ``_fill_tokens``; returns them."""
    tb = M._Tables(M.Shape(t, False), _layout())
    tb.bind(np.zeros(tb.nbytes, np.uint8))
    rows, tokens, n = _step(t, plain)
    m._fill_tokens(k, tb, tokens, n, rows)
    return tb, rows, tokens, n


def test_a_plain_decode_shape_hashes_its_ids_on_the_host():
    """1a. One column a row: ``eg.<layer>`` holds the Engram hash of the step's tokens, in the flat
    ``Tables.engram_ids`` layout (column ``c``'s ids of layer ``e`` at ``(c * layers + e) * J + j``)."""
    m = _shape_model()
    tb, rows, tokens, _ = _fill(m, CAP, plain=True)
    assert all(r.real == 1 for r in rows)
    want = _expected_ids(rows, tokens, CAP, m._hash)
    for layer in LAYERS_ENG:
        e = LAYERS_ENG.index(layer)
        got = tb.v[0][f"eg.{layer}"]
        assert got.shape == (CAP, J), (layer, got.shape)
        np.testing.assert_array_equal(got.reshape(-1), want[:, e].reshape(-1))
        assert got.min() >= 0, "every id is a table row, so none is negative"


def test_a_multi_column_decode_shape_hashes_every_columns_ids():
    """1b. Several columns a row (``real > 1``): each column hashes its own n-gram, so its ids differ
    from the column before it in the same row, and every column's ids are the host hash's."""
    m = _shape_model()
    tb, rows, tokens, _ = _fill(m, 8, plain=False)
    assert any(r.real > 1 for r in rows), "this step must carry a multi-column row"
    want = _expected_ids(rows, tokens, 8, m._hash)
    for layer in LAYERS_ENG:
        e = LAYERS_ENG.index(layer)
        got = tb.v[0][f"eg.{layer}"]
        np.testing.assert_array_equal(got.reshape(-1), want[:, e].reshape(-1))
    table = tb.v[0][f"eg.{LAYERS_ENG[0]}"]
    for r in rows:
        if r.real > 1:
            for j in range(1, r.real):
                assert not np.array_equal(table[r.column], table[r.column + j]), (
                    f"column {r.column + j} of a row hashes its own window"
                )


def test_the_ids_name_the_rows_engram_rows_reads(tmp_path: Path):
    """1c. The id table equals the ``engram_rows``-derived ids for the same tokens.

    ``engram_rows`` is the development reference that dequantizes a table row, and step 1's store test
    holds it to the checkpoint's bytes. Both a decode shape's own ids and the ids the test derives
    from its windows resolve to the same 256-value embedding, so a decode step reads the same rows the
    reference path would.
    """
    e = np.random.default_rng(0).integers(6, 9, (TOTAL, 256)).astype(np.uint8)
    m_ = np.random.default_rng(0).integers(0, 8, (TOTAL, 256)).astype(np.uint8)
    bytes_ = ((e << 3) | m_).astype(np.uint8)  # no 0x7F / 0xFF: those are NaN in E4M3
    scales = np.random.default_rng(0).integers(120, 125, (TOTAL, 8)).astype(np.uint8)
    write_safetensors(
        tmp_path / "model-00001-of-00001.safetensors",
        {
            f"layers.{LAYER}.engram.embed.weight": ("F8_E4M3", bytes_),
            f"layers.{LAYER}.engram.embed.scale": ("F8_E8M0", scales),
        },
    )
    src = reader(tmp_path)
    m = _shape_model()
    tb, rows, tokens, _ = _fill(m, 8, plain=False)
    got = tb.v[0][f"eg.{LAYER}"].reshape(-1).astype(np.int64)
    want = _expected_ids(rows, tokens, 8, m._hash)[:, LAYERS_ENG.index(LAYER)].reshape(-1)
    np.testing.assert_array_equal(got, want)
    assert got.max() < TOTAL, "the synthetic table must hold every row these ids name"
    np.testing.assert_array_equal(
        engram_rows(src, LAYER, got), engram_rows(src, LAYER, want)
    )


def test_every_shape_with_engram_layers_lays_out_an_ids_table():
    """``_Tables`` gives ``eg.<layer>`` to a decode shape and to a prefill shape alike, so the fill's
    ``Tables.engram_ids`` entry is not empty for a decode step any more."""
    for prefill in (False, True):
        off = M._Tables(M.Shape(CAP, prefill), _layout()).off
        for layer in LAYERS_ENG:
            assert f"eg.{layer}" in off, (prefill, layer)
            assert f"eg_xh.{layer}" not in off and f"eg_xl.{layer}" not in off


def test_the_native_fill_gives_every_shape_the_ids_table():
    """``_native_fill`` writes ``engram_ids`` for every shape that has Engram layers, with no shape
    condition, and no longer hands the device hash's two tables to the fill."""
    fill = _function(MODEL, "_native_fill")
    assert "hashed" not in fill, fill
    assert '"engram": [' not in fill, "the device hash's step tables are still passed to the fill"
    entry = re.search(r'"engram_ids": (\[.*?\n                    \]),', fill, re.S)
    assert entry, "the engram_ids entry is gone"
    assert entry.group(1).lstrip().startswith("["), entry.group(1)
    # an unconditional list comprehension: no `if` between the key and its value
    assert "if " not in entry.group(1).split("for ")[0], entry.group(1)
    assert "for layer in self.engram_layers" in entry.group(1), entry.group(1)


# ---------------------------------------------------------------- 3. no path runs with overlap


def test_enqueue_call_takes_the_sync_branch_for_every_plan():
    """2. ``enqueue_call``'s sync decision ends in ``|| NO_OVERLAP``, with ``NO_OVERLAP`` a ``true``
    constant, so no plan of this model reaches the pipelined path, decode included.

    ``resin-py`` does not build on this host, so the decision is asserted on its own source rather than
    by running it. The proof is structural and complete: the ``sync`` expression is a disjunction whose
    last term is a ``true`` constant, so it is true for every plan and every ``decode_buckets``. The
    decision stays inline in ``enqueue_call`` rather than moving into a helper, because
    ``tests/test_vision_region_guard_covers_every_step_path.py`` reads this function for the media term.
    """
    call = _method(EXECUTOR, "enqueue_call")
    assert "pub(crate) const NO_OVERLAP: bool = true;" in EXECUTOR
    decided = re.search(r"let sync = \{(.*?)\n        \};", call, re.S)
    assert decided, "the sync decision is gone from enqueue_call"
    body = decided.group(1)
    # the four plan terms the pipelined path cannot serve, then the model's own unconditional one
    for term in (
        "p.phase != BatchPhase::Decode",
        "p.needs_prompt_logprobs()",
        "n > *this.decode_buckets.last().unwrap_or(&0)",
        "p.media.iter().any(Option::is_some)",
    ):
        assert term in body, term
    assert body.rstrip().endswith("|| NO_OVERLAP"), body
    # the sync branch runs before anything of the step, and it is the only branch this model takes
    sync_at = call.index("if sync {")
    assert sync_at < call.index("Ds41Completion {"), (
        "the completion is built before the sync branch decides"
    )
    assert "forward_native" in call[sync_at : call.index("Ds41Completion {")]
    # no flag reaches it: `NO_OVERLAP` is not read from Python, so `--overlap` cannot turn it back on
    assert "NO_OVERLAP" not in MODEL and "NO_OVERLAP" not in NATIVE
    assert "NO_OVERLAP" not in (ROOT / "deploy/models.py").read_text()



def test_a_continuation_cannot_be_the_one_that_hashes():
    """The overlapped step is the continuation, which fills no tokens (``feedback``), so it has no host
    ids to hash. That is why the model may not overlap: its ids would be the previous step's."""
    call = _method(EXECUTOR, "enqueue_call")
    # the continuation's tokens are None (`native_feedback` names positions only)
    assert "Some(positions) => (positions.clone(), None)" in call, call
    # and its fill is the one with no tokens
    decode = _method(EXECUTOR, "decode_pass")
    assert "let device = if tokens.is_none() { n } else { 0 };" in decode, decode
    # a decode step of this model is filled, not copied from the device: it is the sync branch
    assert "self.decode_pass(py, plan, &positions, Some(&tokens))" in (
        _method(EXECUTOR, "forward_native")
    )
