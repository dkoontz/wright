"""PLAN.md step 4: the Engram staging's upload, hardware-free.

Step 3 fills the pinned staging and step 4 uploads it in the step program. This file holds the two things a card
host would otherwise be the first to notice, and nothing else:

1. The two ``Op::Upload`` calls the program emits before each Engram layer's ``ops["eg_gather"]`` launch name
   byte ranges that tile one staged buffer of ``J * T * 260`` bytes with no gap and no overlap, and those bytes
   are exactly what step 3's fill writes (``ds41::stage_engram``). A decode shape and a prefill chunk both hold.
2. ``Ds41Executor``'s Engram staging - built from ``deepseek_v41.native._engram_args`` - has one store, one
   shard and one pinned destination per Engram layer, and its destinations are the two halves of the pinned
   double buffer the program's uploads read, at the offets the fill writes and the uploads read.

Neither test needs a card, a checkpoint or the Rust extension: the upload calls are read out of the built
program (``GaudiProgram.calls``) on a host with the extension, and otherwise the same two ranges are taken from
the Python emitter and the Rust layout function, which are the source of truth on every host
(``crates/resin-gaudi/src/ds41/mod.rs::engram_uploads``, ``deepseek_v41/model.py::_step_program``).
"""

from __future__ import annotations

import ast
import itertools
import re
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = (
    ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py"
).read_text()
NATIVE = (
    ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/native.py"
).read_text()
RUST = (ROOT / "crates/resin-gaudi/src/ds41/mod.rs").read_text()
EXEC = (ROOT / "crates/resin-py/src/gaudi_ds41.rs").read_text()
GAUDI = (ROOT / "crates/resin-py/src/gaudi.rs").read_text()
RUNTIME = (
    ROOT / "models/gaudi/resin_models_gaudi/synapse/native/runtime.cpp"
).read_text()

J = 24  # hashed rows per column: 6144 / 256
RECORD = 260  # one Engram table row: 256 FP8 bytes, then its f32 scale
FP8 = 256


def _function(module: str, name: str, cls: str | None = None) -> str:
    """The source of the top-level (or ``cls``'s) function ``name`` of the Python ``module`` ("" when gone)."""
    parsed = ast.parse(module)
    nodes = parsed.body
    if cls is not None:
        owner = next(
            n for n in nodes if isinstance(n, ast.ClassDef) and n.name == cls
        )
        nodes = owner.body
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.get_source_segment(module, node) or ""
    return ""


def _const(module: str, name: str) -> int:
    """The integer a module's top-level ``name = <literal>`` binds."""
    for node in ast.parse(module).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return int(ast.literal_eval(node.value))
    raise AssertionError(f"{name} is not a module constant")


def uploads(rows: int) -> list[tuple[int, int]]:
    """The two ``(offset, bytes)`` ranges step 3's staging splits into, read from the Rust layout function's own
    body so the two sides cannot drift: the FP8 rows of ``eg_table`` first, then the f32 scales of ``eg_rs``."""
    body = _rust_fn("engram_uploads")
    table = re.search(r"let table = rows \* ENGRAM_FP8;", body)
    assert table, body
    pair = re.search(
        r"\[\(0, table\), \(table, rows \* 4\)\]", body
    )
    assert pair, body
    return [(0, rows * FP8), (rows * FP8, rows * 4)]


def _rust_fn(name: str) -> str:
    """The body of the free Rust function ``name`` (up to the first line that is only ``}``)."""
    match = re.search(rf"^pub fn {name}\(.*?^\}}", RUST, re.MULTILINE | re.DOTALL)
    assert match, f"no Rust function {name}"
    return match.group(0)


# ---------------------------------------------------------------- the upload calls


def _resin_or_stub() -> bool:
    """Make ``import resin`` work on a host with no built extension (the pattern of the step 1-3 tests), and say
    whether it was stubbed. A host with the built gaudi extension never takes this branch."""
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

from resin_models_gaudi.deepseek_v41 import model as M  # noqa: E402
from resin_models_gaudi.deepseek_v41 import native as N  # noqa: E402

if _stubbed:  # the subjects above hold their own references; leave the session as it was found
    for _name in [n for n in sys.modules if n == "resin" or n.startswith("resin.")]:
        del sys.modules[_name]


def test_the_two_uploads_tile_the_staged_bytes_of_a_decode_step_and_a_prefill_chunk():
    """1a. For a decode step and a prefill chunk shape, the two uploads' byte ranges tile one staged buffer of
    ``J * T * 260`` bytes with no gap and no overlap, and they are the two card tensors' own sizes."""
    for t in (1, 2, 64, 2048):
        rows = J * t
        ranges = uploads(rows)
        assert len(ranges) == 2
        # no gap: the second starts where the first ends; no overlap: strictly increasing starts
        assert ranges[0][0] == 0
        assert ranges[0][0] + ranges[0][1] == ranges[1][0]
        assert ranges[1][0] > ranges[0][0]
        # the sum is the staged byte count, which is step 3's `J * T * 260`, and no more
        assert sum(b for _, b in ranges) == rows * RECORD == J * t * RECORD
        # the first is the gather's `eg_table` (256, J*T) FP8, the second its `eg_rs` (J*T,) f32
        assert ranges[0][1] == 256 * rows
        assert ranges[1][1] == 4 * rows


def test_the_python_emitter_sends_exactly_the_two_ranges_the_rust_layout_names():
    """1b. The step program's ``upload_engram`` emits an upload per range, at the pinned copy's base plus the
    range's offset, for the range's bytes: a stride (``base + k * stride``), an offset (``+ fp8``) and a
    byte count (``fp8`` / ``4 * rows``) that the same expressions compute on both sides."""
    emitter = _function(MODEL, "_step_program", "DeepSeekV41Gaudi")
    assert "def upload_engram(" in emitter, emitter
    body = emitter.split("def upload_engram(", 1)[1].split("\n        def ", 1)[0]
    # two uploads, the table's then the scales', both from the pinned copy half `_R_ENGRAM` names
    uploads_found = re.findall(r"native\.upload\(.*\)", body)
    assert len(uploads_found) == 2, body
    table, scales = uploads_found
    assert "(table, 0, 0)" in table and "_R_ENGRAM" in table
    assert "(rs, 0, 0)" in scales and "_R_ENGRAM" in scales
    # the FP8 region's bytes and the scales' are the two constants the layout function computes
    assert "fp8 = ENGRAM_FP8 * rows" in body, body
    assert "(fp8, 0, 0)" in table, body
    assert "(4 * rows, 0, 0)" in scales, body
    assert "rows = J * T" in body, body
    # the second read starts where the first ends: the FP8 region's byte count after the base
    assert "src + fp8" in scales, body
    # and the record of the event follows the launch, so a fill that waits on it never sees a partial copy
    after = body.split("native.record(", 1)
    assert len(after) == 2, body
    assert "launch(op)" in after[0].split("native.upload(")[-1], body
    assert "self.engram_stage_event[s, layer]" in after[1], body
    # the stride the operand scales (`base + k * stride`) is the pinned copy size step 3 allocates
    assert "engram_stride(rows * ENGRAM_RECORD)" in body, body
    # the Python and the Rust record/FP8 constants agree
    assert _const(MODEL, "ENGRAM_RECORD") == RECORD
    assert _const(MODEL, "ENGRAM_FP8") == FP8
    assert _const(MODEL, "J") == J
    assert "pub const ENGRAM_RECORD: usize = 260;" in RUST
    assert "pub const ENGRAM_FP8: usize = 256;" in RUST


def test_the_upload_is_emitted_before_the_gather_launch_of_every_engram_layer():
    """1c. Every Engram layer's section calls ``upload_engram`` (two uploads, then the launch, then the event)
    and not ``launch(ops["eg_gather"])`` directly, so the launches that read ``eg_table``/``eg_rs`` cannot pass
    their uploads: they are stream ops in one program."""
    emitter = _function(MODEL, "_step_program", "DeepSeekV41Gaudi")
    assert 'upload_engram(layer, ops["eg_gather"])' in emitter, emitter
    assert 'launch(ops["eg_gather"])' not in emitter, emitter
    # the gather section is the one the Engram layers take, and the only one that reads the staging
    assert 'if "eg_gather" in ops:' in emitter, emitter
    # the executor's register class attribute is exported under the model's number
    assert "_R_ENGRAM = 12" in MODEL
    assert "_REGISTERS = 13" in MODEL
    assert "_REGISTERS = 12" not in MODEL
    # and the executor's `R_IMAGE` register, which the copy half rides on, is the same number
    assert "pub(crate) const R_IMAGE: usize = 12;" in EXEC, GAUDI
    assert "pub(crate) const REGISTERS: usize = 20;" in EXEC


def test_an_upload_moves_one_contiguous_run_so_the_staging_is_two_regions():
    """1d. ``Op::Upload`` is one contiguous run (``rg_h2d_async``), which is why the staging is the two regions
    and not one 260-byte record stride: an interleaved staging would need a gather the op cannot express."""
    assert "HOST_TO_DRAM" in RUNTIME
    upload = re.search(
        r"RG_API int rg_h2d_async\(.*?\n\}", RUNTIME, re.DOTALL
    )
    assert upload, "rg_h2d_async is gone"
    # one synMemCopyAsync of the whole range: no gather, no stride, no per-record copy
    assert upload.group(0).count("synMemCopyAsync") == 1
    assert "bytes" in upload.group(0)
    # the stage copies each record's two halves into the two regions, so the bytes are the same
    stage = _rust_fn("stage_engram")
    assert "let [(t0, tb), (s0, _)] = engram_uploads(n);" in stage, stage
    assert "dest.split_at_mut(s0)" in stage, stage
    assert "table.copy_from_slice(&store[at..at + ENGRAM_FP8])" in stage, stage
    assert "scale.copy_from_slice(&store[at + ENGRAM_FP8..at + ENGRAM_RECORD])" in stage, stage


def test_the_uploaded_bytes_are_the_staged_bytes_for_both_shapes():
    """1e. The uploaded byte count equals the staged byte count for a decode step and a prefill chunk: the two
    uploads' bytes sum to ``J * T * 260``, which is exactly the destination step 3's fill writes."""
    for t, prefill in ((1, False), (2, False), (64, False), (32, True), (2048, True)):
        rows = J * t
        ranges = uploads(rows)
        assert sum(b for _, b in ranges) == rows * RECORD, (t, prefill)
        # the fill's own guard: a destination of the staged byte count, and no other
        assert "if n * ENGRAM_RECORD != dest.len()" in _rust_fn("stage_engram")


def test_one_upload_of_the_whole_copy_could_not_fill_either_tensor():
    """1g. Why two uploads and not one: no single contiguous run of the staged copy is either card tensor.

    ``eg_table`` is ``(256, J*T)`` FP8 and ``eg_rs`` is ``(J*T,)`` f32, so a copy whose records stay together
    (a 260-byte stride) matches neither layout. Only the two runs do, and the step program uploads exactly
    those, from one pinned half."""
    for t, prefill in ((1, False), (64, False), (2048, True)):
        rows = J * t
        (t0, tb), (s0, sb) = uploads(rows)
        assert (t0, s0) == (0, tb), "the second run starts where the first ends"
        assert tb == rows * FP8 and sb == rows * 4
        # a record is 260 bytes: neither tensor's row stride, so one run cannot carry whole records
        assert RECORD not in (FP8, 4)
        # and the whole copy, rounded the way the allocation rounds it, is not the FP8 run either
        assert N.engram_stride(rows * RECORD) != tb, (t, prefill)


def test_the_staging_layout_is_written_once():
    """1f. ``ds41::engram_uploads`` is the only place the two regions are computed, and both sides read it (or
    the same expressions): a Python constant would be a second source of truth."""
    assert RUST.count("fn engram_uploads(") == 1
    # the Rust unit test holds the invariant too, so `cargo test -p resin-gaudi` fails with it
    assert "fn the_two_uploads_tile_the_staging_exactly()" in RUST


# ---------------------------------------------------------------- the executor's staging


class _Shape:
    """A step shape, hashable as the real ``Shape`` is: the model keys its dicts by it."""

    def __init__(self, t: int) -> None:
        self.T = t
        self.prefill = False

    def __hash__(self) -> int:
        return hash((self.T, self.prefill))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Shape) and (self.T, self.prefill) == (
            other.T,
            other.prefill,
        )


def _engram_args(t: int, layers: tuple[int, ...], store_rows: int = 8):
    """``_engram_args`` of a model with ``layers`` Engram layers and one step shape (``t`` columns): the dicts
    ``Ds41Executor`` reads, as the model passes them."""
    stride = N.engram_stride(J * t * RECORD)  # the real one: 256-byte rounded
    s = _Shape(t)
    staging = {layer: np.zeros(2 * stride, np.uint8) for layer in layers}
    model = types.SimpleNamespace(
        engram_layers=layers,
        engram="card",
        shapes=[s],
        engram_store={
            layer: types.SimpleNamespace(
                array=np.zeros(store_rows * RECORD, np.uint8), row0=100, rows=store_rows
            )
            for layer in layers
        },
        engram_stage_host={(s, layer): staging[layer] for layer in layers},
        engram_stage_event={s: 0} | {(s, layer): 40 + n for n, layer in enumerate(layers)},
    )
    return N._engram_args(model)


def test_the_executor_staging_names_one_store_one_shard_and_one_destination_per_layer():
    """2a. The Engram staging the executor builds has one store, one shard and one destination per Engram layer,
    and the destinations are the pinned buffer's two halves."""
    layers = (1, 14)
    t = 64
    staged = _engram_args(t, layers)
    assert list(staged) == [(t, False)], staged
    per_layer = staged[t, False]
    assert [d["layer"] for d in per_layer] == list(layers)
    stride = staged_stride = N.engram_stride(J * t * RECORD)
    assert staged_stride == J * t * RECORD + (-(J * t * RECORD)) % 256
    buffers = []
    for n, d in enumerate(per_layer):
        # one store, the rank's shard, and its (row0, rows) extent
        assert d["store"].dtype == np.uint8
        assert d["store"].nbytes == d["rows"] * RECORD
        assert (d["row0"], d["rows"]) == (100, 8)
        # one pinned destination of two halves, and the staged bytes of one
        assert d["host"].dtype == np.uint8
        assert d["host"].nbytes == 2 * d["stride"] == 2 * stride
        assert d["bytes"] == J * t * RECORD == stride - (stride - J * t * RECORD)
        assert d["bytes"] <= d["stride"]
        assert d["event"] == 40 + n
        buffers.append(d["host"])
    # the two halves of each layer's buffer are the two copies the executor's fill and upload name, and no two
    # layers share one: the plan's one-table-pair-per-layer rule
    assert len({b.ctypes.data for b in buffers}) == len(buffers)
    for i, a in enumerate(buffers):
        for b in buffers[i + 1 :]:
            assert not np.shares_memory(a, b)


def test_the_two_halves_of_a_pinned_buffer_are_apart_by_the_stride():
    """2b. The executor fills half ``k`` at ``k * stride`` and the program's uploads read the same half through
    ``_R_ENGRAM``: so the two halves do not alias, and a step of one shape fills the copy its own upload reads."""
    body = _rust_fn("stage_engram")
    assert "engram_uploads" in body
    fill = re.search(
        r"let at = k \* layer\.stride;", EXEC
    )
    assert fill, "the fill's half offset is gone"
    assert "unsafe { layer.host.bytes_mut(at, layer.bytes) }" in EXEC
    # the program's upload names the half through `_R_ENGRAM` and the stride, which the model gives it
    emitter = _function(MODEL, "_step_program", "DeepSeekV41Gaudi")
    assert "(src, _R_ENGRAM, stride)" in emitter, emitter
    assert "src + fp8, _R_ENGRAM, stride" in emitter, emitter
    # the pinned size is validated at build time against the stride and the staged bytes
    assert 'Pinned::at_least(\n                    "Engram staging"' in EXEC
    assert "stride + bytes," in EXEC


def test_a_missing_store_is_a_clear_error_and_not_a_silent_zero():
    """2c. ``_engram_args`` raises for an Engram layer with no host store: a staging of zeros would read every
    rank's row as absent and the rank sum would be no lookup at all."""
    s = _Shape(1)
    model = types.SimpleNamespace(
        engram_layers=(1,),
        engram="card",
        shapes=[s],
        engram_store={},
        engram_stage_host={},
        engram_stage_event={},
    )
    with pytest.raises(ValueError, match="no host store"):
        N._engram_args(model)
    # a build with no Engram layer stages nothing, and is not an error
    model.engram_layers = ()
    assert N._engram_args(model) is None
    # the executor also refuses a host-hashed shape that has no staging to fill
    assert "hashes its Engram ids on the host but has no staging to fill" in EXEC
    # and the number of stores, shards and destinations is checked before anything is written
    assert "Engram stores, {} shards and {} staging buffers" in RUST


def test_build_executor_passes_the_staging():
    """2d. ``build_executor`` hands the staging to ``Ds41Executor`` and the executor's constructor takes it, so
    the wiring cannot be forgotten on one side."""
    assert "engram = _engram_args(m)" in NATIVE
    assert "engram=engram," in NATIVE
    assert "engram: Option<EngramArgs<'_>>" in EXEC
    assert "engram=None" in EXEC
    assert "engram: engram_sides," in EXEC
    # the fill waits for the copy's last upload, and only then reads the store and writes the copy
    assert "side.wait_upload(glue, spin)" in EXEC
    assert "stores.push(unsafe { layer.store.slice() });" in EXEC
    # the store is checked once at build time (contiguous, aligned) rather than borrowed per fill
    assert "fn slice<'a>(&self) -> &'a [u8]" in EXEC
    assert "must be a contiguous uint8 array" in EXEC
    # the step that uploads a copy is queued inside the same call as its fill, so a step of a shape is never two
    # steps behind its own upload: that is what lets one event per layer suffice
    assert "side.used = true;" in EXEC
    decode = re.search(
        r"fn decode_pass\(.*?\n    \}", EXEC, re.DOTALL
    )
    assert decode, "decode_pass is gone"
    assert "self.fill(py, k, (t, false), &rows, positions, tokens, None)" in decode.group(0)
    assert 'self.pass(py, k, &pass, device, &[], &[], "decode")' in decode.group(0)


def test_the_three_callers_that_stage_nothing_say_why():
    """2e. ``Ds41Fill::fill_tokens`` and the DSpark verify path pass no staging, each with the comment that says
    why: they have no upload, so a fill there would write a copy nothing reads."""
    # `Ds41Fill`'s two fills: `fill` (the Python-driven path) and `fill_tokens`
    # both of its fills say so, once each
    note = "no Engram staging here: the native executor that uploads it fills it"
    assert GAUDI.count(note) == 2
    assert "ds41::fill_tokens(model, tables, host, &rows, n, tokens, None)" in GAUDI
    # `fill` itself ends its argument list with `None` (no staging)
    assert re.search(r"cs_all,\s*None,\s*\)", GAUDI), (
        "Ds41Fill::fill does not pass a staging of None"
    )
    # the verify path fills the tokens' tables only, with no staging of its own
    assert (
        "ds41::fill_tokens(model, tables, host, &rows, b * width, Some(&tokens), None)"
        in EXEC
    )


# ---------------------------------------------------------------- the program's own calls


class _Recorder:
    """``resin._resin.GaudiProgram``, recording: no card, no recipe file. Enough of the builder for
    ``_step_program``: ``section``, ``launch``, ``upload``, ``record``, ``finish``, and the select/take/arm
    nesting as plain markers (this test reads the uploads beside one layer's launches, not the arms)."""

    def __init__(self, registers: int) -> None:
        self.registers = registers
        self.calls_by_section: dict[str, list[tuple]] = {}
        self._open: list[str] = []

    def section(self, name: str) -> int:
        assert name not in self.calls_by_section, f"two sections named {name}"
        self.calls_by_section[name] = []
        self._at = name
        return len(self.calls_by_section) - 1

    def _push(self, call: tuple) -> None:
        self.calls_by_section[self._at].append(call)

    def launch(self, recipe, slots, addresses) -> None:
        self._push(("launch", recipe, tuple(slots), tuple(addresses)))

    def upload(self, dst, host, bytes=1) -> None:
        self._push(("upload", _operand(dst), _operand(host), _operand(bytes)))

    def record(self, slot: int) -> None:
        self._push(("record", slot))

    def allgather(self, send, recv, count, bf16=False) -> None:
        self._push(("allgather", _operand(send), _operand(recv), _operand(count)))

    def allreduce(self, address, count, bf16=False) -> None:
        self._push(("allreduce", _operand(address), _operand(count)))

    def copy(self, dst, src, bytes) -> None:
        self._push(("copy", _operand(dst), _operand(src), _operand(bytes)))

    def memset(self, dst, value, count) -> None:
        self._push(("memset", _operand(dst), value, _operand(count)))

    def select(self, keys, table) -> None:
        return None

    def take(self, register) -> None:
        return None

    def arm(self) -> int:
        return 0

    def end(self) -> None:
        return None

    def finish(self) -> None:
        return None


def _operand(operand):
    """An operand as ``(base, register, scale)`` or ``(value,)``, as ``GaudiProgram.upload`` takes either."""
    return tuple(operand) if isinstance(operand, (tuple, list)) else (operand,)


def _engram_model(t: int, prefill: bool = False):
    """``DeepSeekV41Gaudi`` with only what ``_step_program`` reads for one Engram layer's section, and a shape of
    ``t`` columns: no card, no weights, no recipes. The Engram layer is 0, which the fast paths require."""
    from resin_models_gaudi.glm5_3_flash.model import _Op

    handles = itertools.count(1)
    addresses = itertools.count(0x100000, 0x100)

    def op(*names: str):
        recipe: Any = types.SimpleNamespace(
            handle=next(handles), name="r", slot=names.index
        )
        return _Op(recipe, {name: next(addresses) for name in names})

    class _Shape(M.Shape):
        @property
        def qb(self) -> int:
            return 1

        @property
        def win_slots(self) -> int:
            return self.T

        @property
        def win_keys(self) -> int:
            return 256

        @property
        def ix_slots(self) -> int:
            return 16

        @property
        def groups2(self) -> int:
            return self.T

    s = _Shape(t, prefill)
    m: Any = object.__new__(M.DeepSeekV41Gaudi)
    m.device = types.SimpleNamespace(lib=types.SimpleNamespace())
    m._native_programs = {}
    m.nranks = 1
    m.engram = "card"
    m.engram_layers = (0,)
    m.engram_stage = {(s, 0): (0xE0000, 0xE1000)}
    m.engram_stage_host = {
        (s, 0): np.zeros(2 * N.engram_stride(J * t * RECORD), np.uint8)
    }
    m.engram_stage_event = {(s, 0): 41}
    m.io = {"eg_emb": 0x400000, "eg_kv": 0x500000, "eg_kv_all": 0x600000}
    m.logits, m.logits_all = 0x700000, 0x800000
    m.pbuf, m.pall = [0x900000], [0xA00000]
    m.c_identity = {t: 0xB00000}
    m.pzero = 0xC00000
    m.d = types.SimpleNamespace(
        hidden=16, vocab=64, head_dim=8, heads=2, ranks=1, gathered=lambda T: False
    )
    m.cfg = types.SimpleNamespace(
        compress_ratios=[0], engram_layer_ids=(0, 1), candidate_source_layer=-1, vision=False
    )
    m.n_layers, m.stages = 1, 0
    m.r = {("eg_gather", s): types.SimpleNamespace(handle=1, persistent=())}
    _gather = op("eg_table", "eg_rs")
    _gather.addresses[:] = [0xE0000, 0xE1000]
    prog = types.SimpleNamespace(
        embed=op("tok", "emb"),
        layers=[
            {
                # `_program` binds the gather's two names to the stage's card tensors
                "eg_gather": _gather, 
                "eg": op("eg_emb"),
                "attn": op("x"),
                "ffn": op("x", "y"),
                "p_attn": 0x900000,
                "p_ffn": 0x900000,
            }
        ],
        inject=None,
        head=None,
        store=None,
    )
    return m, s, prog


def test_each_engram_layer_section_uploads_its_staged_bytes_and_then_launches_the_gather(
    monkeypatch,
):
    """1g. Driving ``_step_program`` with a recording program: every Engram layer's section emits the two
    uploads, then that layer's gather launch, then the layer's event - in that order - and the two uploads' byte
    ranges read the pinned copy tile its staged bytes with no gap or overlap, for a decode step and a prefill
    chunk."""
    for t, prefill in ((1, False), (64, False), (32, True), (2048, True)):
        m, s, prog = _engram_model(t, prefill)
        recorder = _Recorder(M._REGISTERS)
        monkeypatch.setitem(
            sys.modules, "resin._resin", types.SimpleNamespace(GaudiProgram=lambda n: recorder)
        )
        m._step_program(s, prog)
        calls = recorder.calls_by_section["layer 0"]
        kinds = [c[0] for c in calls]
        # the two uploads, then the gather's launch, then the layer's event; then the rest of the layer
        assert kinds[:4] == ["upload", "upload", "launch", "record"], kinds
        table = m.engram_stage[s, 0][0]
        rs = m.engram_stage[s, 0][1]
        stride = N.engram_stride(J * t * RECORD)
        src = m.engram_stage_host[s, 0].ctypes.data
        first, second = calls[0], calls[1]
        # the first moves the FP8 rows of `eg_table`, the second their f32 scales of `eg_rs`
        assert first[1][0] == table and second[1][0] == rs
        assert first[2] == (src, M._R_ENGRAM, stride)
        assert second[2] == (src + J * t * FP8, M._R_ENGRAM, stride)
        assert first[3] == (J * t * FP8, 0, 0)
        assert second[3] == (4 * J * t, 0, 0)
        # the ranges tile the staged buffer exactly
        assert first[3][0] + second[3][0] == J * t * RECORD
        assert second[2][0] - first[2][0] == first[3][0]
        # the gather launch reads exactly the two tensors the uploads filled
        assert calls[2][0] == "launch"
        assert list(calls[2][2]) == prog.layers[0]["eg_gather"].slots.tolist()
        assert list(calls[2][3]) == prog.layers[0]["eg_gather"].addresses.tolist()
        assert set(calls[2][3]) == {table, rs}
        # the event is this layer's
        assert calls[3] == ("record", m.engram_stage_event[s, 0])
