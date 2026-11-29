"""DeepSeek-V4.1-Flash forward steps on one Gaudi card: one tensor-parallel rank of ``nranks``.

A step runs T columns: one sequence's prefill chunk, or one decode token for each of up to MAX_T sequences. The
host fills the step's tables and uploads them in one copy, then launches the embedding, every layer, and the
head. A layer is an Engram lookup (layers in ``engram_layer_ids``), the attention launches, and the MoE. Each
sub-layer's partial is summed over the ranks between launches, as are the Engram rows; the logits slices are
all-gathered.

Attention stores the step's keys before it reads them:

- every layer stores each column's key in its WINDOW page and attends over the 128 positions up to the
  column's own, in slots of ``query_block`` columns (decode: one column per slot);
- a KV owner (ratio r) also compresses: each group of r tokens that the step completes becomes one entry of
  the owner's HISTORY pages, with its index key. A ratio-2 group whose first token ran in an earlier step reads
  that token from the pending state, and a step that ends inside a group leaves its token there;
- an index source scores the owner's index keys for every column (launches of up to 2048 keys per slot) and
  lists the column's top 512 entries; a compressed layer attends over its window and the listed entries of its
  owner in one softmax with the attention sink.

Engram hash ids are computed on the host from each row's last tokens (``Row.before``).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from resin.models.deepseek_v41 import DeepSeekV41Config
from resin_models_gaudi.common.sampling import PARAMS, TOP_MAX
from resin_models_gaudi.deepseek_v41 import layers as L
from resin_models_gaudi.deepseek_v41.cache import (
    HISTORY_TOKENS,
    INDEX_ROWS,
    PAGE_ROWS,
    PAGE_TOKENS,
    PENDING_SLOTS,
    STATE_FLOATS,
    CacheGeometry,
)
from resin_models_gaudi.deepseek_v41.engram_store import EngramStore
from resin_models_gaudi.deepseek_v41.rope import cs_table, layer_frequencies
from resin_models_gaudi.deepseek_v41.vision import (
    MAXLL,
    VMETA_WORDS,
    VisionTower,
    fits_reserve,
    prepare_vision,
    vision_bytes,
)
from resin_models_gaudi.deepseek_v41.weights import (
    RankSlices,
    prepare_compressed,
    prepare_draft_stage,
    prepare_engram,
    prepare_layer,
    reader,
    table_rows,
)
from resin_models_gaudi.glm5_3_flash.layers import sample_graph
from resin_models_gaudi.glm5_3_flash.model import (
    _Op,
)
from resin_models_gaudi.glm5_3_flash.weights import NS
from resin_models_gaudi.loading.convert import kperm
from resin_models_gaudi.loading.progress import info, progress, weight_file_bytes
from resin_models_gaudi.loading.upload import WeightLoader
from resin_models_gaudi.synapse.graph import Recipe, RecipeCache
from resin_models_gaudi.synapse.runtime import Device

DECODE_BUCKETS = (1, 2, 4, 8, 16, 32, 64)
PREFILL_BUCKETS = (32, 128, 512, 1024, 2048)
PAGED_T = 128  # prefill launches this wide decode each routed expert once per page of its rows
MAX_T = DECODE_BUCKETS[-1]
# steps of up to GATHER_T columns all-gather the ranks' partials and sum them in the next graph (one collective
# that moves T x nranks columns); wider steps all-reduce them
GATHER_T = 16
TMAX = PREFILL_BUCKETS[-1]
QUERY_BLOCK = 128  # prefill columns per window slot
INDEX_KEYS = 2048  # index keys per index slot
PREFILL_IX_SLOTS = 16
PREFILL_IX_PARTS = 4  # a prefill index launch's slots in parts (index_score_graph)
# a prefill step whose every column sees more than PREFILTER_MIN entries picks each column's top 512 from the
# entries of its PREFILTER_BLOCKS blocks of 8 with the largest maxima (index_select_graph)
PREFILTER_BLOCKS = (
    576  # 512, the newest block (ix_bmax keeps it), in whole groups of 64
)
PREFILTER_MIN = 10240
# a prefill step whose columns see at most DENSE_KEYS compressed entries attends over every visible entry of each
# query block, with the lists as masks (attention_out_graph's dense part), instead of gathering each column's list
DENSE_KEYS = 2048
DSPARK_ROWS = (
    2  # rows per speculative step: (block + 1) columns each fit the decode buckets
)
RADIX_MIN = 20480  # decode steps whose columns see more index keys pick their top 512 by radix passes (ix_thr counts up to 20480 keys)

HEAD_TABLES = ("tok", "meta")
"""The step tables of every shape's step program, named once by ``_table_head``: both program
builders take them from there, so a target step and a draft step cannot diverge (story 13)."""

VIT_TABLES = ("vit.vmeta",)
"""The step tables a vision build adds to the embedding's binds, named once by ``_embed_names``
(``_Tables`` lays them out only when the config has the tower)."""

LAYER_TABLES = ("rows", "lat")
"""The per-layer step tables, one per backbone layer and per DSpark stage: the two program
builders take them by layer index, and ``_check_step_tables`` builds that naming for every
layer the step runs."""
J = 24  # Engram rows per column: (max n-gram - 1) x heads
ENGRAM_RECORD = 260  # one Engram table row: 256 bias-7 FP8 bytes, then its f32 scale
ENGRAM_FP8 = 256  # the FP8 bytes of that record (the gather's eg_table row)
# the registers of a decode step's native program: sparse, cand, candidate launches, and per index ratio
# (1, 2) the radix selection and the index launches
_R_SPARSE, _R_CAND, _R_IXC = 0, 1, 2
_R_RADIX = {1: 3, 2: 4}
_R_IX = {1: 5, 2: 6}
_R_COLUMN = 7  # the column whose logits a one-column head gathers
# per index ratio, a prefill step's dense attention and its prefiltered selection
_R_DENSE = {1: 8, 2: 9}
_R_PF = {1: 10, 2: 11}
# which half of the pinned Engram staging a step's uploads and its fill read (`Ds41Executor.R_IMAGE`, the
# table image's own half, so one index names one copy of both)
_R_ENGRAM = 12
_REGISTERS = 13
WORKSPACE_RESERVE = 3 << 30
RECIPE_DATA_RESERVE = 850 << 20
"""What the recipe LOADS put on a card besides the workspace, per recipe set: ``text_workspace_reserve``
keeps this much of the held-back memory back for them, on top of the largest workspace. The loads
malloc it themselves, after ``attach`` cuts the arena, so nothing else counted it and 4 cards died in
``load recipe ds41_ffn_paged_T1024: synDeviceMalloc ... status=26`` for want of it.

It is a measurement, not a formula, and it is the same at both card counts that serve. Measured on a
200-slab arena, so the arena is out of the way (``/tmp/preflight.py <ranks> 23.0``), as the whole
build's loads less the largest workspace they asked for: 4,283.8 - 3,433.9 = 849.9 MiB at 4 ranks,
3,231.1 - 2,381.2 = 849.9 MiB at 8. A property of the recipe set, so it stays flat with the rank
count.

Keep it at or below ~970 MiB. At 8 ranks the measured term must stay under the 3,392 MiB context term
so that build's arena keeps its 17,005 slabs, and its ask plus the step table plus this is 2,381 + 42
+ RECIPE_DATA_RESERVE. Note also that an 8-card build ends its recipe loads with 15.9 MiB free of a
95 GiB card (``/tmp/wstest.py 8 38442334489 17005 49.07 0 dspark``): what this constant adds to the
held-back memory at 4 ranks, 8 ranks already spends, so any graph that grows its recipe data there
fails at the load, not at the arena."""
# the sampler's outputs for up to MAX_T columns: tokens, logprobs, top ids, top logprobs (256-byte aligned)
_SAMPLED = {
    "tok_out": 0,
    "lp_out": 4 * MAX_T,
    "top_idx": 8 * MAX_T,
    "top_lp": 8 * MAX_T + 4 * TOP_MAX * MAX_T,
}
_SAMPLED_BYTES = 8 * MAX_T + 8 * TOP_MAX * MAX_T
_SAMPLE_TABLE = 4 * PARAMS * MAX_T + 256  # the rows' parameters, then ``last``
_SAMPLE_LAST = 4 * PARAMS * MAX_T


def engram_stride(record_bytes: int) -> int:
    """The pinned copy size of one Engram staging buffer: ``record_bytes`` rounded up to 256."""
    return -(-record_bytes // 256) * 256


def bucket(n: int, prefill: bool) -> int:
    for b in PREFILL_BUCKETS if prefill else DECODE_BUCKETS:
        if n <= b:
            return b
    raise ValueError(
        f"{n} columns exceed the {'prefill' if prefill else 'decode'} buckets"
    )


def _native_rows(rows) -> tuple[np.ndarray, ...]:
    """``Ds41Fill``'s row arguments: per row its column, pos0, real tokens and first window block, then the
    WINDOW rows and ids, the HISTORY rows and the tokens before pos0 of every row, flat with their offsets."""

    def flat(parts):
        lens = [len(p) for p in parts]
        indptr = np.zeros(len(parts) + 1, np.int64)
        np.cumsum(lens, out=indptr[1:])
        values = (
            np.concatenate([np.asarray(p, np.int64) for p in parts])
            if indptr[-1]
            else np.zeros(0, np.int64)
        )
        return indptr, values

    window_indptr, window = flat([r.window for r in rows])
    _, window_ids = flat([r.window_ids for r in rows])
    history_indptr, history = flat([r.history for r in rows])
    before_indptr, before = flat([r.before for r in rows])
    return (
        np.array([r.column for r in rows], np.int64),
        np.array([r.pos0 for r in rows], np.int64),
        np.array([r.real for r in rows], np.int64),
        np.array([r.window_first for r in rows], np.int64),
        window_indptr, window, window_ids, history_indptr, history, before_indptr, before,
    )  # fmt: skip


@dataclass(frozen=True, slots=True)
class Shape:
    """A step's graph shape: T columns, prefill (one row) or decode (one column per row)."""

    T: int
    prefill: bool

    @property
    def qb(self) -> int:
        """columns per window and index slot"""
        return min(self.T, QUERY_BLOCK) if self.prefill else 1

    @property
    def win_slots(self) -> int:
        return self.T // self.qb

    @property
    def win_keys(self) -> int:
        """a slot's window keys: up to qb + 127 positions from a page start"""
        return 384 if self.prefill else 256

    @property
    def ix_slots(self) -> int:
        """index slots per launch (decode: fewer launches for wider steps)"""
        return PREFILL_IX_SLOTS if self.prefill else 32 if self.T >= 4 else 16

    @property
    def groups2(self) -> int:
        """ratio-2 groups a step can complete"""
        return self.T // 2 + 1 if self.prefill else self.T


@dataclass(frozen=True, slots=True)
class Row:
    """One sequence of a step: its first column, first position, real tokens, and its cache blocks: WINDOW block
    rows and ids from logical block ``window_first``, HISTORY block rows from block 0; ``before`` holds the
    sequence's token ids at the (Engram max n-gram - 1) positions before pos0 (those that exist) and ``tokens`` the step's."""

    column: int
    pos0: int
    real: int
    window: np.ndarray
    window_ids: np.ndarray
    window_first: int
    history: np.ndarray
    before: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    def window_row(self, position):
        return self.window[np.asarray(position) // PAGE_TOKENS - self.window_first]

    def window_id(self, position):
        return self.window_ids[np.asarray(position) // PAGE_TOKENS - self.window_first]


class _Tables:
    """Byte offsets of a step's tables (one shape) in the device table buffer, and views of each in the pinned
    host copies (``v[k]``; ``rows`` and ``lat`` stack every layer's table)."""

    def __init__(self, shape: Shape, model: DeepSeekV41Gaudi) -> None:
        T, geo, i32, f32 = shape.T, model.geo, np.int32, np.float32
        self.shape = shape
        self.off: dict[str, int] = {}
        self.spec: dict[str, tuple] = {}
        self.nbytes = 0

        def add(name: str, dtype, *dims: int) -> None:
            self.off[name], self.spec[name] = self.nbytes, (dtype, dims)
            self.nbytes += -(-4 * int(np.prod(dims)) // 256) * 256

        add("tok", i32, T)
        add("meta", i32, 4)
        if model.cfg.vision:
            # the merge's per-image (span start, grid, aligner row base) groups and the end marker
            add("vit.vmeta", i32, VMETA_WORDS)
        for k in ("cs0", "cs0_inv", "cs1", "cs1_inv"):
            add(k, f32, T, 128)
        add("cs_g2", f32, shape.groups2, 128)
        add("cs_g1", f32, T, 128)
        for o in geo.owners:
            G = shape.groups2 if model.cfg.compress_ratios[o] > 1 else T
            add(f"cmp_store.{o}", i32, G, 8)
        for o in geo.pending_owners:
            add(f"cmp_groups.{o}", i32, shape.groups2, 4)
            add(f"cmp_rows.{o}", i32, T)
        add("slots", i32, shape.win_slots, 8)
        layers = model.n_layers + model.stages  # (DSpark stages: their window pages)
        for layer in range(layers):
            add(f"rows.{layer}", i32, T, 8)
        for layer in range(layers):
            add(f"lat.{layer}", i32, shape.win_slots, shape.win_keys // PAGE_TOKENS)
        if (
            model.stages and not shape.prefill
        ):  # a draft step's block keys, their slots, the anchors
            add("dsp_bidx", i32, model.block * T)
            add("dsp_lslots", i32, T, 8)
            add("dsp_anchor", i32, 16)
        if model.dense(
            shape
        ):  # the dense compressed attention's slots and each owner's latent pages
            for r in (1, 2):
                add(f"cslots{r}", i32, shape.win_slots, 8)
            for o in geo.owners:
                add(f"cmp_lat.{o}", i32, shape.win_slots, DENSE_KEYS // PAGE_TOKENS)
        add("ix_visb", i32, T)
        add("ix_visb2", i32, T)
        add("ix_visc", i32, T)
        for j in range(model.ixc_launches(shape)):
            add(f"ixc.{j}", i32, shape.ix_slots, 8)
        for r in (1, 2):
            add(f"ix_vis{r}", i32, T)
            add(f"cmp_blocks{r}", i32, T, model.pages)
            for j in range(model.ix_launches(shape, r)):
                add(f"ix{r}.{j}", i32, shape.ix_slots, 8)
                for o in geo.owners:
                    if model.cfg.compress_ratios[o] == r:
                        add(
                            f"ix{r}.{j}.{o}",
                            i32,
                            shape.ix_slots,
                            INDEX_KEYS // PAGE_TOKENS,
                        )
        for layer in model.engram_layers:
            if model.engram == "host":
                add(f"eg.{layer}", f32, T, 256 * J)
            else:  # every step hashes its Engram ids on the host (`Tables.engram_ids`)
                add(f"eg.{layer}", i32, T, J)
        self.layers = layers
        self.v: list[dict[str, np.ndarray]] = []
        # byte ranges _fill zeroes: all but the tables it writes whole
        whole = sorted(
            (self.off[n], self.off[n] + 4 * int(np.prod(self.spec[n][1])))
            for n in ("cmp_blocks1", "cmp_blocks2")
        )
        self.zero, a = [], 0
        for lo, hi in whole:
            self.zero.append((a, lo))
            a = hi
        self.zero.append((a, self.nbytes))

    def bind(self, host: np.ndarray) -> None:
        """Add views of every table in ``host`` (a host copy, at least ``nbytes``)."""
        v: dict[str, np.ndarray] = {}
        self.v.append(v)
        for name, (dtype, dims) in self.spec.items():
            a = self.off[name]
            v[name] = host[a : a + 4 * int(np.prod(dims))].view(dtype).reshape(dims)
        for kind in ("rows", "lat"):
            first, (_, dims) = self.off[f"{kind}.0"], self.spec[f"{kind}.0"]
            stride = (
                (self.off[f"{kind}.1"] - first) // 4
                if self.layers > 1
                else int(np.prod(dims))
            )
            block = (
                host[first : first + 4 * stride * self.layers]
                .view(np.int32)
                .reshape(self.layers, stride)
            )
            v[kind] = block[:, : int(np.prod(dims))].reshape(self.layers, *dims)


class _Program:
    """Every launch of one step shape, bound once."""

    def __init__(self) -> None:
        self.embed: _Op | None = None
        self.layers: list[dict] = []
        self.head: _Op | None = None
        self.inject: _Op | None = None
        # bounded replay (prefill shapes): the cut owner's store-only launch and the buffers of its inputs
        self.store: _Op | None = None
        self.cut: tuple[int, int, int] | None = None  # (X, c, p)


class DeepSeekV41Gaudi:
    def __init__(
        self,
        device: Device,
        checkpoint: str | Path,
        cfg: DeepSeekV41Config,
        *,
        capacity: int | Callable[[int], int],
        max_seq_len: int,
        rank: int = 0,
        nranks: int = 1,
        layers: int | None = None,
        recipes: RecipeCache | None = None,
        engram: str = "card",
        gather: bool = True,
        weights: dict[str, int] | None = None,
        barrier: Callable[[], None] | None = None,
        log: Callable[[str], None] = info,
        dspark: bool = False,
        replay: int = 0,
        defer_cache: bool = False,
    ) -> None:
        """``defer_cache``: stop after the weights and the buffers; :meth:`attach` then makes the cache arena,
        the step tables and the recipes, which depend on its capacity.

        ``replay``: bounded replay's kept span (0: off). A prefill chunk then runs the layers after the cut
        (the first ratio-1 layer, the KV owner of every layer after it) only on its columns among the prompt's last
        ``replay`` positions; see ``launch_replay``."""
        if engram not in ("card", "host"):
            raise ValueError(f"engram {engram!r}: 'card' or 'host'")
        self.device, self.cfg, self.log = device, cfg, log
        self.rank, self.nranks = rank, nranks
        self.n_layers = cfg.num_hidden_layers if layers is None else layers
        self.engram = engram
        self.checkpoint = Path(checkpoint)
        self.sl = RankSlices.of(cfg, rank, nranks)
        # DSpark: its stages after the full backbone, drafting blocks of ``block`` tokens
        self.stages = (
            cfg.num_nextn_predict_layers
            if dspark
            and cfg.dspark_block_size
            and self.n_layers == cfg.num_hidden_layers
            else 0
        )
        self.block = cfg.dspark_block_size
        self.geo = CacheGeometry.from_config(
            cfg, layers=self.n_layers, max_write=TMAX, draft_layers=self.stages
        )
        # narrow decode steps all-gather the ranks' partials and sum them in the next graph
        self.d = replace(
            L.Dims.of(cfg, nranks, self.sl.vocab.stop - self.sl.vocab.start),
            gather_tokens=GATHER_T if nranks > 1 and gather else 0,
        )
        self.d_draft = replace(
            self.d,
            experts=cfg.dspark_n_routed_experts,
            top=cfg.dspark_num_experts_per_tok,
        )
        self.max_seq_len = max_seq_len
        self.recipes = recipes or RecipeCache(device)
        self.src = reader(checkpoint)
        self.engram_layers = tuple(e for e in cfg.engram_layer_ids if e < self.n_layers)
        self.engram_store: dict[int, EngramStore] = {}
        self.replay = replay
        self.cut = self._replay_cut() if replay else None
        self.freqs = {r: layer_frequencies(cfg, r) for r in (0, 1)}
        # index score rows: every compressed entry a ratio-1 owner can hold, in whole 4096-key groups
        self.kmax = -(-(max_seq_len + TMAX) // 4096) * 4096
        # every position's rotation table (cs_table), read by prefill steps
        self._cs_all = {
            r: cs_table(np.arange(self.kmax), self.freqs[r]) for r in (0, 1)
        }
        self.pages = self.kmax // PAGE_TOKENS  # latent pages per column (ratio 1)
        # candidate blocks: block maxima rows (whole 4096-row groups), and the entries of a column's blocks
        self.kb = -(-self.kmax // 8 // 4096) * 4096
        self.kc = (
            cfg.candidate_topk_blocks * 8 if cfg.candidate_source_layer >= 0 else 0
        )
        self._hash = None
        # the largest recipe workspace this build's preflight measured (``_check_recipe_workspace``),
        # which with the step table and ``RECIPE_DATA_RESERVE`` makes one term of what the reserve
        # keeps back; 0 until that check has compiled a recipe
        self._recipe_workspace = 0
        self._allocs: list[int] = []
        self.loader: WeightLoader | None = None  # None: ``weights`` given
        # The step tables need the config and the geometry only, so build them (and check the
        # programs' naming against them) before the weights: see ``_check_step_tables``.
        self.tables = {s: _Tables(s, self) for s in self.shapes}
        self._check_step_tables()
        self._check_vision_reserve()
        self._check_recipe_workspace()
        t0 = time.time()
        self.w = weights if weights is not None else self._load(barrier)
        self._check_step_tables()  # now the weight names are known too
        log(f"ds41 rank {rank}/{nranks}: weights in {time.time() - t0:.0f} s")
        if self.engram_layers and engram == "card":
            for layer in (
                self.engram_layers
            ):  # this rank's rows of wkv: offsets into the whole weight
                key = f"l{layer}.eg_wkv"
                if key in self.w and f"{key}_r" not in self.w:
                    rows = self.eg_rows_r
                    self.w[f"{key}_r"] = self.w[key] + rank * rows * 6144
                    self.w[f"{key}_r.s"] = self.w[f"{key}.s"] + 4 * rank * rows
        self._buffers()
        self.capacity: int | None = None
        if not defer_cache:
            self.attach(capacity)

    def attach(
        self,
        capacity: int | Callable[[int], int],
        *,
        slab_rows: int | None = None,
        arena: int | None = None,
    ) -> None:
        """The cache arena of ``capacity`` slabs (a callable gets the free card memory less the workspace
        reserve), its pending state, the step tables and the recipes: every part that depends on the capacity.
        ``slab_rows``: slabs of that many rows (another model's slab size), each with as many blocks as fit.
        ``arena``: the address of a cleared arena of ``capacity`` such slabs plus the null slab, which other
        models of the card share (the caller allocates and frees it); else the model allocates its own."""
        if self.capacity is not None:
            raise RuntimeError("the cache arena is attached already")
        if slab_rows is not None:
            self.geo = self.geo.with_slab_rows(slab_rows)
        device, log = self.device, self.log
        if callable(capacity):
            capacity = capacity(device.memory_info()[0] - self.workspace_reserve)
        self.capacity = capacity
        self.arena_blocks = self.geo.arena_blocks(capacity)
        if arena is None:
            self.arena = self._malloc(self.arena_blocks * 1024 * 512)
            device.memset32(self.arena, 0, self.arena_blocks * 1024 * 128)
        else:
            self.arena = arena
        state = self.geo.state_bytes(capacity)
        self.state = self._malloc(state)
        device.memset32(self.state, 0, state // 4)
        self.state_rows = state // (4 * STATE_FLOATS)
        log(
            f"ds41: cache {capacity} slabs, {self.arena_blocks / 1024 * 0.5:.1f} GiB per card"
        )
        # ``tables`` came from ``__init__``: ``_Tables`` names depend on the config and the shapes,
        # not on the slab rows that ``with_slab_rows`` changes.
        self.vision = VisionTower(self) if self.cfg.vision else None
        self.table = self._malloc(self._step_table_bytes)
        self._layer_rows = np.array(
            [self.geo.layer_offset(k) for k in range(self.n_layers + self.stages)],
            np.int64,
        )
        # the native executor (deepseek_v41.native) fills every step's tables and runs its programs
        self._native = self._native_fill()
        self._glue = device.glue
        if self._glue is None:
            raise RuntimeError(
                "DeepSeek-V4.1 steps run in the native executor: it needs the runtime library's glue (Device.glue)"
            )
        self._native_programs: dict[Shape, object] = {}
        self._programs: dict[Shape, _Program] = {}
        self._draft_programs: dict[Shape, dict] = {}
        self._draft_natives: dict[Shape, object] = {}  # the draft programs as native programs (_draft_native)
        self._sample_ops: dict[tuple, _Op] = {}
        # device event slots: the sampler's staging copies, and the pinned tables' uploads
        self._stage_event, self._host_event = device.event_slots(2), device.event_slots(2)
        self._compile()

    def _replay_cut(self) -> int:
        """The first ratio-1 layer, when every later layer reads its compressed KV and index keys: the layers
        after it keep nothing of a prompt's earlier positions but their windows."""
        cfg, n = self.cfg, self.n_layers
        ratios = cfg.compress_ratios[:n]
        cut = next((i for i, r in enumerate(ratios) if r == 1), None)
        if cut is None or cut not in cfg.kv_source_layers:
            raise ValueError("bounded replay needs a ratio-1 KV owner")
        if any(ratios[i] != 1 or cfg.kv_owner(i) != cut for i in range(cut, n)):
            raise ValueError(
                f"bounded replay: a layer after {cut} keeps its own compressed KV"
            )
        if any(e >= cut for e in self.engram_layers):
            raise ValueError(f"bounded replay: an Engram layer after {cut}")
        if self.stages and any(t < cut for t in cfg.dspark_target_layer_ids):
            raise ValueError(f"bounded replay: a DSpark target layer before {cut}")
        if not cfg.sliding_window <= self.replay <= TMAX:
            raise ValueError(
                f"bounded replay keeps {self.replay} positions: {cfg.sliding_window} to {TMAX}"
            )
        return cut

    @property
    def _step_table_bytes(self) -> int:
        """The step table buffer ``attach`` mallocs: the widest of this build's shapes' tables, so the
        one buffer can hold any step's tables. Both ``attach`` and ``text_workspace_reserve`` read it, so
        the reserve's term cannot drift from the malloc."""
        return max(t.nbytes for t in self.tables.values())

    @property
    def text_workspace_reserve(self) -> int:
        """Bytes kept out of the arena for the step tables and the shared workspace, before a vision tower's
        buffers. The larger of two figures. ``WORKSPACE_RESERVE`` is the floor of the first: the context
        term covers a prefill index selection over candidate blocks (index_select_graph, cand "user"), which
        holds the masked scores (kmax, TMAX) and the block maxima (kb, TMAX) as f32, and it decides the
        figure at 8 ranks (3,392 MiB at the shipped context).

        The second figure is what this build's recipes hold of that held-back memory once the arena is cut,
        in the order they take it: the step table buffer, the data the recipe loads malloc per recipe
        (``RECIPE_DATA_RESERVE``), and one workspace, which serves every recipe. Only the workspace follows
        the rank count, and nothing else in the reserve does, because Synapse decides a recipe's workspace
        as it compiles and no product of the shapes predicts it. Measured over all 301 recipes of this
        checkpoint at 262,144 tokens: 8 ranks ask 2,381 MiB (``index_select_T2048_user_pf576``), inside the
        context term, and 4 ranks ask 3,434 MiB (``ds41_ffn_paged_T1024``), 42 over it, because half the
        ranks leave each expert twice as wide on every rank. Added to the step table and the loads' data
        that is 3,273 MiB at 8 ranks, which the context term still beats, and 4,326 MiB at 4, which it does
        not.

        A build that measured nothing keeps the figure the floor and the context give, byte for byte, so
        this term cannot move a build the preflight has not compiled. ``_check_vision_reserve`` runs before
        that measurement, which is what lets it judge an aligner region against the room that holds only its
        buffers and the workspaces, not what a build goes on to ask for."""
        room = max(WORKSPACE_RESERVE, 4 * TMAX * (self.kmax + self.kb) + (1 << 30))
        if not self._recipe_workspace:
            return room
        return max(
            room,
            self._recipe_workspace
            + self._step_table_bytes
            + RECIPE_DATA_RESERVE,
        )

    @property
    def workspace_reserve(self) -> int:
        """Bytes kept out of the arena: ``text_workspace_reserve``, plus what a vision build's tower mallocs
        (`vision.vision_bytes`). The tower takes its buffers from the same device pool the arena came from, so
        every fit path that reads this property keeps them out of the cache: `attach` (one model, one card),
        `plan_shared_arena`'s `reserve=` (several models, one card) and `safe_shared_handoff`'s summed reserves
        (story 18)."""
        return self.text_workspace_reserve + (vision_bytes() if self.cfg.vision else 0)

    def _check_vision_reserve(self) -> None:
        """Refuse a vision build whose tower's buffers cannot fit the memory this model keeps back for its
        workspaces, before the weight upload that ``_load`` starts (story 18).

        ``VisionTower`` mallocs those buffers in ``attach``, so a region too large used to surface as a
        ``SynapseError`` from ``rg_malloc`` some twenty minutes into the start, on the one path that got that
        far, naming neither number. ``qwen3_5`` checks the same thing for its recipes (``qwen3_5/model.py``);
        this is DeepSeek-V4.1's equivalent, and it needs only the config, the geometry and the region's row
        count. The figure the cost is measured against is the reserve without the vision term: the buffers and
        the workspaces share that held-back memory, so buffers larger than all of it cannot fit whatever the
        arena leaves. It is the room before the measured recipe term too, since ``_check_recipe_workspace``
        runs after it: no recipe is compiled yet, so the floor and the context term are what an aligner
        region has to fit, whatever the build's recipes go on to ask. See ``vision.fits_reserve`` and
        ``vision.vision_bytes``."""
        if self.cfg.vision:
            problem = fits_reserve(MAXLL, self.text_workspace_reserve)
            if problem is not None:
                raise MemoryError(problem)

    def _malloc(self, nbytes: int) -> int:
        address = self.device.malloc(nbytes)
        self._allocs.append(address)
        return address

    def release(self) -> None:
        """Free the cache and buffers (not the weights)."""
        for address in self._allocs:
            self.device.free(address)
        self._allocs = []

    @property
    def shapes(self) -> list[Shape]:
        return [Shape(t, False) for t in DECODE_BUCKETS] + [
            Shape(t, True) for t in PREFILL_BUCKETS
        ]

    def _check_step_tables(self) -> None:
        """Check the step tables before the weights, so a naming gap aborts start-up instead of the
        first step after a 21 minute upload (story 13's ``unbound vit.vmeta``).

        A step program names a table in one of two places only, never by hand per shape: the
        shared ``HEAD_TABLES`` (``_table_head``, which ``_program`` and ``_draft_program`` build
        their ``head`` from), the per-layer ``LAYER_TABLES`` both builders take by layer index,
        and the vision build's ``VIT_TABLES`` (``_embed_names``;
        ``tests/test_ds41_draft_binds.py`` fails if a builder names a table elsewhere). ``want``
        is that naming, so a build that forgets a table for a shape raises here. With the weights
        in, a table that shares a weight's name is refused too: ``_op`` asks the program's names
        first, and a clash would silently read the wrong region."""
        want = set(HEAD_TABLES) | (set(VIT_TABLES) if self.cfg.vision else set())
        want |= {
            f"{kind}.{layer}"
            for kind in LAYER_TABLES
            for layer in range(self.n_layers + self.stages)
        }
        names: set[str] = set()
        for s in self.shapes:
            off = self.tables[s].off
            names |= set(off)
            if missing := sorted(want - set(off)):
                raise ValueError(
                    f"step {s} binds no step table for {', '.join(missing)}: _Tables lays out "
                    f"{sorted(want & set(off))}"
                )
        if clash := names & set(getattr(self, "w", ())):
            raise ValueError(
                f"a step table takes a weight's name: {', '.join(sorted(clash))}"
            )

    def ixc_launches(self, shape: Shape) -> int:
        """index launches over candidate entries a decode step of ``shape`` may need (none for prefill)"""
        if shape.prefill or not self.kc:
            return 0
        return -(-shape.T * (self.kc // INDEX_KEYS) // shape.ix_slots)

    def dense(self, s: Shape) -> bool:
        """whether prefill steps of ``s`` have the dense compressed attention (query blocks of 128)"""
        return bool(DENSE_KEYS) and s.prefill and s.qb == L.QUERY_BLOCK_DENSE

    def _visb(self, ratio: int) -> str:
        """the table of padded block counts for ``ratio``: ix_visb is the candidate source's ratio"""
        cs = self.cfg.candidate_source_layer
        cand = cs < 0 or ratio == self.cfg.compress_ratios[cs]
        return "ix_visb" if cand else "ix_visb2"

    def _ix_names(
        self, s: Shape, ratio: int, j: int, owner: int, head: dict
    ) -> dict[str, int]:
        """an index launch's tables: its slots and pages, or each part's rows of them"""
        base = self.table + self.tables[s].off[f"ix{ratio}.{j}"]
        pages = self.table + self.tables[s].off[f"ix{ratio}.{j}.{owner}"]
        recipe = self.r["ix", s]
        if "ix_slots" in recipe.persistent:
            return {**head, "ix_slots": base, "ix_pages": pages}
        names = dict(head)
        P = sum(n.startswith("ix_slots.p") for n in recipe.persistent)
        Sp = s.ix_slots // P
        for p in range(P):
            names[f"ix_slots.p{p}"] = base + 4 * 8 * Sp * p
            names[f"ix_pages.p{p}"] = pages + 4 * (INDEX_KEYS // PAGE_TOKENS) * Sp * p
            names[f"ix_sink.p{p}"] = self.io["ix_sink"] + 256 * p
        return names

    def ix_launches(self, shape: Shape, ratio: int) -> int:
        """index launches a step of ``shape`` may need for ratio-``ratio`` keys"""
        chunks = -(-self.kmax // ratio // INDEX_KEYS)
        blocks = shape.T // shape.qb
        return -(-blocks * chunks // shape.ix_slots)

    # ------------------------------------------------------------------ weights
    def _load(self, barrier) -> dict[str, int]:
        cfg, src, sl = self.cfg, self.src, self.sl
        self.loader = loader = WeightLoader(self.device, self.recipes)
        files = weight_file_bytes(self.checkpoint, "*.safetensors")
        self.device.begin_load(files // self.nranks)

        def put(prefix: str, parts: dict[str, np.ndarray]) -> None:
            loader.load((prefix + name, a, "plain") for name, a in parts.items())

        if cfg.vision:
            put("vit.", prepare_vision(src))
        put(
            "",
            {
                "emb": src.read("embed.weight"),
                "head": kperm(src.read("head.weight", sl.vocab)),
                "norm": (src.read("norm.weight").astype(np.uint32) << 16).view(
                    np.float32
                ),
            },
        )
        for layer in range(self.n_layers):
            if barrier is not None:
                barrier()  # the ranks read each layer's shards together
            t0 = time.time()
            progress.note(f"layer {layer + 1} of {self.n_layers}")
            parts = prepare_layer(src, cfg, layer, sl)
            if cfg.compress_ratios[layer]:
                parts.update(prepare_compressed(src, cfg, layer))
            if layer in self.engram_layers:
                parts.update(prepare_engram(src, layer))
            put(f"l{layer}.", parts)
            del parts
            if layer in self.engram_layers and self.engram == "card":
                self._load_table(loader, layer)
            self.log(f"layer {layer} in {time.time() - t0:.0f} s")
        for k in range(self.stages):
            t0 = time.time()
            put(f"l{self.n_layers + k}.", prepare_draft_stage(src, cfg, k, sl))
            self.log(f"DSpark stage {k} in {time.time() - t0:.0f} s")
        self.device.end_load()
        self._draft_names(loader.w)
        return loader.w

    def _draft_names(self, w: dict[str, int]) -> None:
        """The DSpark tensors the inject and Markov graphs read by plain names (their stage's copies)."""
        if not self.stages:
            return
        first, last = self.n_layers, self.n_layers + self.stages - 1
        for name in ("main_proj", "main_proj.s", "main_norm"):
            w[name] = w[f"l{first}.{name}"]
        for name in ("mk_embed", "mk_head"):
            w[name] = w[f"l{last}.{name}"]
        for k in range(self.stages):
            for name in ("wkv", "wkv.s", "kv_norm"):
                w[name.replace("wkv", f"wkv{k}").replace("kv_norm", f"kv_norm{k}")] = w[
                    f"l{self.n_layers + k}.{name}"
                ]

    @property
    def eg_rows_r(self) -> int:
        """rows of the Engram wkv product each rank computes in a sharded decode step"""
        return (L.NS + 1) * self.d.hidden // self.d.ranks

    def eg_sharded(self, s: Shape) -> bool:
        """whether a step of shape ``s`` computes the Engram wkv product in rank slices and all-gathers it"""
        return self.engram == "card" and self.d.ranks > 1 and self.d.gathered(s.T)

    def _engram_hash(self):
        if self._hash is None:
            from tokenizers import Tokenizer

            from resin.models.deepseek_v41.engram import EngramHash

            self._hash = EngramHash.build(
                self.cfg, Tokenizer.from_file(str(self.checkpoint / "tokenizer.json"))
            )
        return self._hash

    def _load_table(self, loader: WeightLoader, layer: int) -> None:
        """This rank's rows of an Engram table, converted in chunks into a system-RAM store.

        No device table is allocated: the store holds the bytes, ``eg_row0`` / ``eg_rows`` keep the rank's
        shard extent, and ``_engram_stage`` allocates the per-step staging that ``eg_gather`` reads
        (``eg_table`` (256, J*T) FP8 / ``eg_rs`` (J*T,) f32) with the pinned copy the fill writes. The
        staged rows themselves are written by the native executor's fill (``ds41::stage_engram``) and
        uploaded by the step program's two ``Op::Upload`` calls; see goals/engram-host-offload/PLAN.md
        steps 3 and 4."""
        w = loader.w
        total = self.src.info(f"layers.{layer}.engram.embed.weight")[1][0]
        rows = table_rows(total, self.rank, self.nranks)
        n = rows.stop - rows.start
        self.engram_store[layer] = EngramStore.create(self.src, layer, rows)
        w[f"l{layer}.eg_row0"] = rows.start
        w[f"l{layer}.eg_rows"] = n

    # ------------------------------------------------------------------ buffers and graphs
    def _buffers(self) -> None:
        d, dev, T = self.d, self.device, TMAX
        H, D, nh = d.hidden, d.head_dim, d.heads

        def buf(nbytes: int) -> int:
            return self._malloc(max(256, -(-nbytes // 256) * 256))

        def const(array: np.ndarray) -> int:
            a = np.ascontiguousarray(array)
            address = buf(a.nbytes)
            dev.h2d(address, a)
            return address

        f = np.float32
        self.pzero = const(np.zeros((max(TMAX, GATHER_T * self.nranks), H), f))

        def identity(t: int) -> np.ndarray:
            """(24, t) in numpy: pre one-hot(0), post 0, comb I"""
            c = np.zeros((24, t), f)
            c[0] = 1.0
            c[8 + np.arange(4) * 5] = 1.0
            return c

        self.c_identity = {
            t: const(identity(t)) for t in (*DECODE_BUCKETS, *PREFILL_BUCKETS)
        }
        self.loff = {
            o: const(np.array([self.geo.owner_offset(o), -1] + [0] * 62, np.int32))
            for o in self.geo.owners
        }
        self.x = [buf(4 * 4 * H * T) for _ in range(3)]
        self.cbuf = [buf(4 * 24 * T), buf(4 * 24 * T)]
        self.pbuf = [buf(4 * H * T), buf(4 * H * T)]
        self.pall = [
            buf(4 * H * GATHER_T * self.nranks) for _ in range(2)
        ]  # the partials all-gathered
        W = nh * T
        self.io = {
            "q_all": buf(2 * D * W),
            "o1": buf(4 * D * W),
            "m1": buf(4 * W),
            "l1": buf(4 * W),
            "ix_q8": buf(L.INDEX_DIM * L.INDEX_HEADS * T),
            "ix_qs": buf(4 * L.INDEX_HEADS * T),
            "ix_w": buf(4 * L.INDEX_HEADS * T),
            "ix_score": buf(4 * self.kmax * T),
            "ix_list": buf(4 * L.INDEX_TOP * T),
            "ix_lslots": buf(4 * 8 * T),
            "cand_bmax": buf(4 * self.kb * T),
            "cand_thr": buf(4 * 64 * T),
            "cand_list": buf(4 * max(1, self.cfg.candidate_topk_blocks) * T),
            "cand_slots": buf(4 * 8 * T),
            "ix_cpos": buf(4 * max(1, self.kc) * T),
            "cmp_sink": buf(256),
            "cmp_stored": buf(256),
            "ix_sink": buf(256 * 8),  # (a part's sink each, prefill index launches)
            "ix_thr": buf(4 * 64 * T),
            "eg_emb": buf(4 * 256 * J * T),
            # decode: each rank's rows of the Engram wkv product, and all of them gathered
            "eg_kv": buf(4 * self.eg_rows_r * MAX_T),
            "eg_kv_all": buf(4 * self.eg_rows_r * MAX_T * d.ranks),
        }
        if self.stages:  # DSpark: the target layers' stream means, the draft tokens, the inject stores' sinks
            for k in range(len(self.cfg.dspark_target_layer_ids)):
                self.io[f"dsp_main{k}"] = buf(4 * H * TMAX)
            self.io["dsp_out"] = buf(4 * self.block * MAX_T)
            for k in range(self.stages):
                self.io[f"dsp_sink{k}"] = buf(256)
        self.logits = buf(4 * d.vocab * TMAX)
        self.logits_all = (
            buf(4 * d.vocab * TMAX * self.nranks) if self.nranks > 1 else self.logits
        )
        self.sampled_buf = buf(_SAMPLED_BYTES)
        self.sampled = {n: self.sampled_buf + off for n, off in _SAMPLED.items()}
        self.sample_table = buf(_SAMPLE_TABLE)
        if self.cut is not None:
            # bounded replay: the kept columns' streams, partial and coefficients pass through here
            self.replay_scratch = buf(4 * (NS * H + H + 24) * bucket(self.replay, True))
        self._engram_stage()

    def _engram_stage(self) -> None:
        """The Engram staging a step's gather reads: the card tensors, the pinned host copies and the events.

        Card, per step shape and Engram layer: ``eg_table`` ``(256, J * T)`` FP8 and ``eg_rs`` ``(J * T,)``
        f32, the pair the gather binds under those two names. They are keyed per shape in
        ``self.engram_stage[(shape, layer)]`` and not in ``self.io``, because ``self.io`` holds one address
        per name while these are a shape's own: a name-keyed entry would bind another shape's buffers.
        ``_program`` binds them from the dict.

        Host, per (shape, layer): the pinned double-buffered copy the fill writes and the event its upload
        records, as ``Images`` does in ``crates/resin-py/src/gaudi_exec.rs`` (``host_buffer(2 * stride)``,
        ``stride`` rounded up to 256, one event per pair). A record is 260 bytes (256 FP8 then the f32 row
        scale), so a copy holds ``J * T * 260`` bytes and the upload splits it into the two tensors.

        Step 4 (PLAN.md) emits the uploads from these copies, before each layer's gather; this only
        allocates what they need.
        """
        self.engram_stage: dict[tuple[Shape, int], tuple[int, int]] = {}
        self.engram_stage_host: dict[tuple[Shape, int], np.ndarray] = {}
        self.engram_stage_event: dict[tuple[Shape, int], int] = {}
        if not (self.engram_layers and self.engram == "card"):
            return
        for s in self.shapes:
            for layer in self.engram_layers:
                table = self._malloc(engram_stride(ENGRAM_FP8 * J * s.T))
                rs = self._malloc(engram_stride(4 * J * s.T))
                self.engram_stage[s, layer] = (table, rs)
                stride = engram_stride(J * s.T * ENGRAM_RECORD)
                self.engram_stage_host[s, layer] = self.device.host_buffer(
                    2 * stride, np.uint8
                )
                self.engram_stage_event[s, layer] = self.device.event_slots(1)

    def _graphs(self) -> dict[tuple, object]:
        dev, d, cfg, nb = self.device, self.d, self.cfg, self.arena_blocks
        graphs: dict[tuple, object] = {}
        R = self.state_rows
        for s in self.shapes:
            T, qb = s.T, s.qb
            graphs["embed", s] = L.embed_graph(dev, d, T, cfg.vocab_size)
            graphs["head", s] = L.head_graph(dev, d, T)
            if self.cut is not None and s.prefill:
                graphs["store", s] = L.owner_store_graph(
                    dev, d, T, nb, ratio=1, groups=T, state_rows=R
                )
            if self.stages:
                taps = len(cfg.dspark_target_layer_ids)
                graphs["inject", s] = L.inject_graph(dev, d, T, self.stages, nb, taps)
                rows = [
                    b
                    for b in range(1, DSPARK_ROWS + 1)
                    if not s.prefill and bucket(b * self.block, False) == T
                ]
                if rows:  # a draft step's shape
                    graphs["dsp_attn", s] = L.draft_attention_graph(
                        dev, d, T, s.win_slots, s.win_keys, nb, self.block
                    )
                    graphs["dsp_ffn", s] = L.ffn_graph(dev, self.d_draft, T)
                    for b in rows:
                        graphs["dsp_markov", s, b] = L.markov_graph(
                            dev, d, T, b, self.block, self.nranks, cfg.vocab_size
                        )
            for layer in range(self.n_layers):
                key = self._attention_key(layer, s)
                if key in graphs:
                    continue
                kind, ratio, owner, source, residual, capture = (
                    key[0],
                    key[2],
                    key[3],
                    key[4],
                    key[5],
                    key[6],
                )
                if capture and kind == "win":
                    raise NotImplementedError(
                        "a DSpark target layer without compression"
                    )
                if kind == "win":
                    graphs[key] = L.attention_window_graph(
                        dev,
                        d,
                        T,
                        s.win_slots,
                        s.win_keys,
                        nb,
                        residual=residual,
                        query_block=qb,
                    )
                elif kind == "attn":
                    graphs[key] = L.attention_graph(
                        dev, d, T, s.win_slots, s.win_keys, nb, self.pages, ratio=ratio, residual=residual,
                        query_block=qb, capture=capture,
                    )  # fmt: skip
                    if self.dense(s):
                        graphs[key + ("dense",)] = L.attention_graph(
                            dev, d, T, s.win_slots, s.win_keys, nb, self.pages, ratio=ratio, residual=residual,
                            query_block=qb, capture=capture, dense=DENSE_KEYS, scores=self.kmax,
                        )  # fmt: skip
                else:
                    graphs[key] = L.attention_pre_graph(
                        dev, d, T, s.win_slots, s.win_keys, nb, ratio=ratio, owner=owner, source=source,
                        groups=s.groups2 if ratio > 1 else T, state_rows=R, residual=residual, query_block=qb,
                        capture=capture,
                    )  # fmt: skip
            if any(cfg.compress_ratios[i] for i in range(self.n_layers)):
                graphs["ix", s] = L.index_score_graph(
                    dev, d, T, s.ix_slots, INDEX_KEYS, nb, self.kmax, query_block=qb,
                    parts=PREFILL_IX_PARTS if s.prefill else 1,
                )  # fmt: skip
                top = cfg.candidate_topk_blocks
                if self.ixc_launches(s):
                    graphs["ixc", s] = L.index_score_graph(
                        dev, d, T, s.ix_slots, INDEX_KEYS, nb, self.kc, query_block=qb,
                        cand_top=top, pages=self.pages,
                    )  # fmt: skip
                    graphs["sel", s, "user", "sparse"] = L.index_select_graph(
                        dev, d, T, self.kc, "user", top, sparse=True
                    )
                graphs["out", s] = L.attention_out_graph(dev, d, T, nb, self.pages)
                if self.dense(s):
                    graphs["out", s, "dense"] = L.attention_out_graph(
                        dev, d, T, nb, self.pages, dense=DENSE_KEYS, scores=self.kmax
                    )
            for layer in self.engram_layers:
                if self.eg_sharded(s):
                    graphs["eg", s] = L.engram_graph(dev, d, T, part="kv")
                    graphs["eg_gate", s] = L.engram_graph(dev, d, T, part="gate")
                else:
                    graphs["eg", s] = L.engram_graph(dev, d, T)
            if self.engram_layers and self.engram == "card":
                # one graph for every Engram layer: it reads the step's staging buffer by position only
                graphs["eg_gather", s] = L.engram_gather_graph(dev, d, T)
            for R_ in (
                (1,) if s.prefill else (1, T)
            ):  # a prefill chunk samples its last column
                graphs["sample", s, R_] = sample_graph(dev, d, T, R_, self.nranks)  # type: ignore[arg-type]
        graphs.update(self._moe_and_select_graphs())
        return graphs

    def _moe_and_select_graphs(self) -> dict[tuple, object]:
        """The MoE FFN and the index selection graphs: the two families whose workspaces are the
        largest in a build, and so the ones the held-back memory has to cover.

        Neither takes the arena's geometry, so this runs before the arena exists, which is what
        lets ``_check_recipe_workspace`` refuse an impossible rank count before the weight upload
        rather than twenty minutes after it. ``_graphs`` merges what this returns, so the two
        cannot disagree about which shapes and candidates a build has.
        """
        dev, d, cfg = self.device, self.d, self.cfg
        graphs: dict[tuple, object] = {}
        for s in self.shapes:
            T = s.T
            graphs["ffn", s] = L.ffn_graph(dev, d, T, paged=s.prefill and T >= PAGED_T)
            if not any(cfg.compress_ratios[i] for i in range(self.n_layers)):
                continue
            cands = ("", "source", "user") if cfg.candidate_source_layer >= 0 else ("",)
            top = cfg.candidate_topk_blocks
            for cand in cands:
                for radix in (False,) if s.prefill else (False, True):
                    graphs["sel", s, cand, radix] = L.index_select_graph(
                        dev, d, T, self.kmax, cand, top, radix,
                        sparse=cand == "source" and not s.prefill, cand_blocks=self.kb,
                    )  # fmt: skip
                if s.prefill and PREFILTER_BLOCKS:
                    graphs["sel", s, cand, "pf"] = L.index_select_graph(
                        dev, d, T, self.kmax, cand, top, cand_blocks=self.kb,
                        prefilter=PREFILTER_BLOCKS,
                    )  # fmt: skip
        return graphs

    def _attention_key(self, layer: int, s: Shape) -> tuple:
        cfg = self.cfg
        ratio = cfg.compress_ratios[layer]
        residual = layer not in self.engram_layers
        capture = (
            bool(self.stages) and layer in cfg.dspark_target_layer_ids
        )  # (a DSpark input)
        if not ratio:
            return ("win", s, 0, False, False, residual, capture)
        owner = layer in cfg.kv_source_layers
        source = layer in cfg.index_source_layers
        if (
            not owner and not source
        ):  # one launch: no index launches between its two parts
            return ("attn", s, ratio, owner, source, residual, capture)
        return ("pre", s, ratio, owner, source, residual, capture)

    def _check_recipe_workspace(self) -> None:
        """Measure what this build's recipes ask for in workspace, before the weight upload rather than
        35 minutes into it, and keep the largest ask as a term of the held-back memory.

        Compiles the two families that ask the most (``_moe_and_select_graphs``) and keeps the largest
        workspace they asked for in ``_recipe_workspace``, which ``text_workspace_reserve`` adds to this
        build's step table and ``RECIPE_DATA_RESERVE``, so the arena is sized around what this build's
        rank count actually needs. Those two families decided the answer at both 4 and 8 ranks, and
        nothing else in the build needs the arena, so this reaches the number at the cost of a warm
        cache's few compiles.

        It measures and does not refuse. What its own recipes hold is now inside the room it would have
        measured against, so a refusal here could only fire on a term it had just added, and a build that
        records nothing keeps the context term instead. ``_check_recipe_reserve`` is the refusal: it runs once
        every recipe is compiled, so the families left out here cannot slip through (an arena-dependent
        graph cannot be compiled before the arena exists). Without it such a family would fail in a
        ``synDeviceMalloc`` that names no numbers.

        Compiling a recipe grows the context's workspace to fit it, and that memory comes from the same
        pool the arena is later cut from, so the workspace is given back once the asks are all recorded.
        Left allocated it was charged twice, once by the reserve and once off the free memory ``attach``
        measures, and on one card it cost the arena 913 slabs. The next recipe that needs a workspace grows
        it back, and by then the reserve is what covers it.
        """
        try:
            for graph in self._moe_and_select_graphs().values():
                try:
                    recipe = self.recipes.compile(graph)
                    ask = recipe.workspace
                finally:
                    graph.destroy()
                # every compiled recipe's ask, and before the release below, so the number is kept even
                # when a later recipe's compile is what ends the start
                self._recipe_workspace = max(ask, self._recipe_workspace)
        finally:
            self.device.check(self.device.lib.rg_workspace_release(), "release the workspace")
        if self.rank == 0:
            self.log(
                f"ds41 rank {self.rank}/{self.nranks}: recipes ask a "
                f"{self._recipe_workspace / 2**20:,.0f} MiB workspace, so "
                f"{self.text_workspace_reserve / 2**20:,.0f} MiB is kept out of the cache"
            )

    def _check_recipe_reserve(self) -> None:
        """Refuse a build whose recipes need more workspace than this model keeps out of the KV
        arena, and name both numbers.

        The arena and a recipe's workspace come from the same device pool, and the arena is sized
        from the free memory less ``workspace_reserve``, so a workspace larger than what the
        reserve leaves fails later as a ``synDeviceMalloc`` status 26 that names neither figure.
        Found that way at 4 ranks, 35 minutes into the start: the MoE FFN of a 1024-token
        prefill asks 3,434 MiB at 4 ranks against 381 MiB at 8, where the reserve is the same
        3,392 MiB at 4 ranks as at 8 (it grows with the context, never with the rank count).
        Halving the ranks is what grew the ask, and the reason is Synapse's, not readable off
        the shapes: a 2048-token prefill asks 763 MiB at both. ``qwen3_5`` checks the same thing
        for its recipes.

        The room is ``text_workspace_reserve``, not ``workspace_reserve``: a vision build's tower
        mallocs its buffers out of the same held-back memory (``_check_vision_reserve`` checks its
        share the same way).

        One part of that room is what ``_check_recipe_workspace`` measured of the two families it could
        compile before the arena existed, plus this build's step table and ``RECIPE_DATA_RESERVE``, so the
        families it could not (``attention_out`` and ``index_score`` take the arena's geometry) are still
        measured here, against the whole build.
        """
        worst = max(self.r.values(), key=lambda recipe: recipe.workspace)
        room = self.text_workspace_reserve
        if worst.workspace > room:
            raise MemoryError(
                f"{worst.name} needs a {worst.workspace / 2**20:,.0f} MiB workspace, and this "
                f"build keeps {room / 2**20:,.0f} MiB out of the cache for the recipe workspaces"
                f". {self.nranks} ranks leave each expert {self.d.expert} wide; the same build on "
                f"more ranks needs a smaller workspace than this"
            )

    def _compile(self) -> None:
        progress.building_graphs()
        graphs = self._graphs()
        recipes = self.recipes.compile_many(list(graphs.values()))
        self.r: dict[tuple, Recipe] = dict(zip(graphs.keys(), recipes, strict=True))
        self._check_recipe_reserve()
        for g in graphs.values():
            g.destroy()
        self.compiles_at_start = self.device.compile_count
        # constant inputs, one buffer per name: ones for rope_b* and one, zeros for the rest, each as large as
        # its largest use
        sizes: dict[str, int] = {}
        for recipe in self.r.values():
            for n, t in recipe.persistent.items():
                if n.startswith(("rope_b", "rope_s", "rope_lp")) or n in (
                    "one",
                    "dep",
                    "ix_none",
                    "rope_pages",
                ):
                    sizes[n] = max(sizes.get(n, 0), t.nbytes)
        self.consts = {}
        for n, nbytes in sizes.items():
            a = np.ones if n.startswith("rope_b") or n == "one" else np.zeros
            self.consts[n] = self._malloc(max(256, nbytes))
            self.device.h2d(self.consts[n], a(max(256, nbytes) // 4, np.float32))

    @property
    def compiles_after_start(self) -> int:
        return self.device.compile_count - self.compiles_at_start

    # ------------------------------------------------------------------ programs
    def _op(self, recipe: Recipe, layer: int | None, names: dict[str, int]) -> _Op:
        bound: dict[str, int] = {}
        for n in recipe.persistent:
            if n in names:
                bound[n] = names[n]
            elif layer is not None and f"l{layer}.{n}" in self.w:
                bound[n] = self.w[f"l{layer}.{n}"]
            elif n in self.w:
                bound[n] = self.w[n]
            elif n in self.io:
                bound[n] = self.io[n]
            elif n in self.consts:
                bound[n] = self.consts[n]
            else:
                table = any(n in t.off for t in self.tables.values())
                raise ValueError(
                    f"{recipe.name}: unbound {n}"
                    + (
                        " (a step table: this program does not name it; see _embed_names"
                        " and _table_head)"
                        if table
                        else ""
                    )
                )
        return _Op(recipe, bound)

    def _table_head(self, s: Shape) -> dict[str, int]:
        """The step tables both program builders share (``HEAD_TABLES``): the naming ``_program``
        and ``_draft_program`` build their ``head`` from."""
        off, base = self.tables[s].off, self.table
        return {n: base + off[n] for n in HEAD_TABLES}

    def _embed_names(self, s: Shape, head: dict[str, int]) -> dict[str, int]:
        """The embedding op's binds for a step of ``s``: the target program and the draft program take
        them from here, so a vision build's step tables cannot bind in one and be missing in the other."""
        names = {**head, "X": self.x[1], "c": self.cbuf[1], "X_out": self.x[0]}
        if self.cfg.vision:  # the merge's span start, grid and aligner row base: step tables
            base = self.table
            off = self.tables[s].off
            names |= {n: base + off[n] for n in VIT_TABLES}
        return names

    def _program(self, s: Shape) -> _Program:
        if (prog := self._programs.get(s)) is not None:
            return prog
        cfg, tb, base = self.cfg, self.tables[s], self.table
        gathered = self.d.gathered(s.T)

        def t(name: str) -> int:
            return base + tb.off[name]

        def rd(partial: int) -> int:
            """where a graph reads a partial: its all-gathered copy in a gathered step"""
            return (
                self.pall[self.pbuf.index(partial)]
                if gathered and partial in self.pbuf
                else partial
            )

        prog = _Program()
        x, c, p = self.x, self.cbuf, self.pbuf
        head = {"arena": self.arena, "cmp_state": self.state, **self._table_head(s)}
        prog.embed = self._op(self.r["embed", s], None, self._embed_names(s, head))
        cur, cin, pin = (
            0,
            self.c_identity[s.T],
            self.pzero,
        )  # the streams, the incoming coefficients and partial
        cnext, pnext = 0, 0
        for layer in range(self.n_layers):
            ratio = cfg.compress_ratios[layer]
            cs = "cs1" if ratio else "cs0"
            ops: dict = {}
            common = {
                **head,
                "cs": t(cs),
                "cs_inv": t(cs + "_inv"),
                "rows": t(f"rows.{layer}"),
                "slots": t("slots"),
                "lat_pages": t(f"lat.{layer}"),
            }
            if layer in self.engram_layers:
                other = next(k for k in (0, 1) if k != cur)
                eg = {
                    "eg_emb": self.io["eg_emb"]
                    if self.engram == "card"
                    else t(f"eg.{layer}")
                }
                if self.engram == "card":
                    table, rs = self.engram_stage[s, layer]
                    ops["eg_gather"] = self._op(
                        self.r["eg_gather", s],
                        layer,
                        {**eg, "eg_table": table, "eg_rs": rs},
                    )
                ops["eg"] = self._op(
                    self.r["eg", s],
                    layer,
                    {
                        **eg,
                        "X": x[cur],
                        "c": cin,
                        "p": rd(pin),
                        "X_out": x[other],
                        "X_eg": x[2],
                        "eg_kv": self.io["eg_kv"],
                        "tok": t("tok"),
                    },
                )
                if self.eg_sharded(s):
                    ops["eg_gate"] = self._op(
                        self.r["eg_gate", s], layer,
                        {"X": x[other], "X_eg": x[2], "eg_kv_all": self.io["eg_kv_all"],
                         **({"tok": t("tok")} if cfg.vision else {})},
                    )  # fmt: skip
                cur = 2
                attn_io = {"X": x[cur], "c": cin}
            else:
                other = next(k for k in (0, 1) if k != cur)
                attn_io = {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[other]}
                cur = other
            attn_io.update(c_out=c[cnext], p_out=p[pnext])
            key = self._attention_key(layer, s)
            if key[6]:  # a DSpark target layer: its stream mean
                tap = cfg.dspark_target_layer_ids.index(layer)
                common["dsp_main"] = self.io[f"dsp_main{tap}"]
            if not ratio:
                ops["attn"] = self._op(self.r[key], layer, {**common, **attn_io})
            else:
                owner = cfg.kv_owner(layer)
                if layer in cfg.kv_source_layers:
                    common.update(
                        {
                            "cs_g": t("cs_g2" if ratio > 1 else "cs_g1"),
                            "cmp_store": t(f"cmp_store.{layer}"),
                        }
                    )
                    if ratio > 1:
                        common.update(
                            cmp_groups=t(f"cmp_groups.{layer}"),
                            cmp_rows=t(f"cmp_rows.{layer}"),
                        )
                tail = {
                    "cmp_blocks": t(f"cmp_blocks{ratio}"),
                    "cmp_loff": self.loff[owner],
                }
                dense = (
                    {"cslots": t(f"cslots{ratio}"), "cmp_lat": t(f"cmp_lat.{owner}")}
                    if self.dense(s)
                    else {}
                )
                if key[0] == "attn":  # both parts in one launch
                    ops["attn"] = self._op(
                        self.r[key], layer, {**common, **attn_io, **tail}
                    )
                    if (*key, "dense") in self.r:
                        ops["attn_dense"] = self._op(
                            self.r[(*key, "dense")],
                            layer,
                            {**common, **attn_io, **dense},
                        )
                else:
                    ops["attn"] = self._op(self.r[key], layer, {**common, **attn_io})
                    if layer in cfg.index_source_layers:
                        ops["ix"] = [
                            self._op(self.r["ix", s], layer, self._ix_names(s, ratio, j, owner, head))
                            for j in range(self.ix_launches(s, ratio))
                        ]  # fmt: skip
                        cs = cfg.candidate_source_layer
                        cand = (
                            ""
                            if cs < 0 or layer < cs
                            else "source"
                            if layer == cs
                            else "user"
                        )
                        names = {"ix_vis": t(f"ix_vis{ratio}"), "ix_visb": t("ix_visb")}
                        ops["sel"] = {
                            radix: self._op(self.r["sel", s, cand, radix], layer, names)
                            for radix in ((False,) if s.prefill else (False, True))
                        }
                        if cand:  # steps where every column's blocks are all candidates
                            ops["sel"]["all"] = self._op(
                                self.r["sel", s, "", False], layer, names
                            )
                        if ("sel", s, cand, "pf") in self.r:
                            pf = {
                                **names,
                                "ix_visb": t(self._visb(ratio)),
                                "ix_visc": t("ix_visc"),
                            }
                            ops["sel"]["pf"] = self._op(
                                self.r["sel", s, cand, "pf"], layer, pf
                            )
                            if cand:
                                ops["sel"]["pf_all"] = self._op(
                                    self.r["sel", s, "", "pf"], layer, pf
                                )
                        if cand == "user" and self.ixc_launches(s):
                            ops["ixc"] = [
                                self._op(self.r["ixc", s], layer, {**head, **tail, "ix_slots": t(f"ixc.{j}")})
                                for j in range(self.ixc_launches(s))
                            ]  # fmt: skip
                            ops["sel"]["sparse"] = self._op(
                                self.r["sel", s, "user", "sparse"], layer,
                                {"ix_vis": t(f"ix_vis{ratio}"), "ix_visc": t("ix_visc")},
                            )  # fmt: skip
                    ops["out"] = self._op(
                        self.r["out", s], layer, {**common, **tail, "p_out": p[pnext]}
                    )
                    if ("out", s, "dense") in self.r:
                        ops["out_dense"] = self._op(
                            self.r["out", s, "dense"],
                            layer,
                            {**common, **dense, "p_out": p[pnext]},
                        )
            if layer == self.cut and s.prefill:
                prog.store = self._op(self.r["store", s], layer, {**common, **attn_io})
                prog.cut = (attn_io["X"], attn_io["c"], attn_io["p"])
            cin, pin = c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            other = next(k for k in (0, 1) if k != cur)
            ops["ffn"] = self._op(
                self.r["ffn", s], layer,
                {"meta": t("meta"), "tok": t("tok"), "X": x[cur], "c": cin, "p": rd(pin), "X_out": x[other], "c_out": c[cnext],
                 "p_out": p[pnext]},
            )  # fmt: skip
            ops["p_attn"], ops["p_ffn"], ops["x_ffn"] = pin, p[pnext], x[other]
            cur = other
            cin, pin = c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            prog.layers.append(ops)
        prog.head = self._op(
            self.r["head", s], None,
            {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[next(k for k in (0, 1) if k != cur)], "logits": self.logits},
        )  # fmt: skip
        if self.stages:
            prog.inject = self._op(
                self.r["inject", s], None,
                {"cs": t("cs0"), "arena": self.arena,
                 **{f"rows{k}": t(f"rows.{self.n_layers + k}") for k in range(self.stages)}},
            )  # fmt: skip
        self._programs[s] = prog
        return prog

    # ------------------------------------------------------------------ the step

    # ------------------------------------------------------------------ DSpark

    def _draft_native(self, s: Shape, prog: dict):
        """``_draft_launches`` as one native program: the Markov launch of ``registers[0]`` rows a select."""
        from resin._resin import GaudiProgram

        T, ccl = s.T, self.nranks > 1
        native = GaudiProgram(1)
        native.section("draft")

        def launch(op) -> None:
            native.launch(op.recipe.handle, op.slots.tolist(), op.addresses.tolist())

        def reduce(partial: int) -> None:
            count = self.d.hidden * T
            if self.d.gathered(T):
                native.allgather(partial, self.pall[self.pbuf.index(partial)], count)
            else:
                native.allreduce(partial, count)

        launch(prog["embed"])
        for ops in prog["stages"]:
            launch(ops["attn"])
            if ccl:
                reduce(ops["p_attn"])
            launch(ops["ffn"])
            if ccl:
                reduce(ops["p_ffn"])
        launch(prog["head"])
        if ccl:
            native.allgather(self.logits, self.logits_all, self.d.vocab * T)
        rows = sorted(prog["markov"])  # the Markov launch of each row count, the arms in this order
        table = [rows.index(b) if b in prog["markov"] else -1 for b in range(rows[-1] + 1)]
        native.select([(0, rows[-1] + 1)], table)
        for b in rows:
            native.arm()
            launch(prog["markov"][b])
        native.end()
        native.finish()
        self._draft_natives[s] = native
        return native

    def _draft_program(self, s: Shape) -> dict:
        if (prog := self._draft_programs.get(s)) is not None:
            return prog
        tb, base = self.tables[s], self.table
        gathered = self.d.gathered(s.T)

        def t(name: str) -> int:
            return base + tb.off[name]

        def rd(partial: int) -> int:
            return (
                self.pall[self.pbuf.index(partial)]
                if gathered and partial in self.pbuf
                else partial
            )

        x, c, p = self.x, self.cbuf, self.pbuf
        head = {"arena": self.arena, "cmp_state": self.state, **self._table_head(s)}
        prog: dict = {
            "embed": self._op(self.r["embed", s], None, self._embed_names(s, head)),
            "stages": [],
        }
        # the first stage starts as layer 0 does: identity coefficients, a zero partial
        cur, cin, pin, cnext, pnext = 0, self.c_identity[s.T], self.pzero, 0, 0
        for k in range(self.stages):
            layer = self.n_layers + k
            io = {
                **head, "cs": t("cs0"), "cs_inv": t("cs0_inv"), "rows": t(f"rows.{layer}"), "slots": t("slots"),
                "lat_pages": t(f"lat.{layer}"), "ix_lslots": t("dsp_lslots"), "dsp_bidx": t("dsp_bidx"),
                "X": x[cur], "c": cin, "p": rd(pin), "X_out": x[1 - cur], "c_out": c[cnext], "p_out": p[pnext],
            }  # fmt: skip
            ops = {"attn": self._op(self.r["dsp_attn", s], layer, io)}
            cur, cin, pin = 1 - cur, c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            ops["ffn"] = self._op(
                self.r["dsp_ffn", s], layer,
                {"meta": t("meta"), "tok": t("tok"), "X": x[cur], "c": cin, "p": rd(pin), "X_out": x[1 - cur], "c_out": c[cnext],
                 "p_out": p[pnext]},
            )  # fmt: skip
            ops["p_attn"], ops["p_ffn"] = pin, p[pnext]
            cur, cin, pin = 1 - cur, c[cnext], p[pnext]
            cnext, pnext = 1 - cnext, 1 - pnext
            prog["stages"].append(ops)
        prog["head"] = self._op(
            self.r["head", s], self.n_layers + self.stages - 1,
            {"X": x[cur], "c": cin, "p": rd(pin), "X_out": x[1 - cur], "logits": self.logits},
        )  # fmt: skip
        prog["markov"] = {
            b: self._op(
                self.r["dsp_markov", s, b],
                None,
                {
                    "logits_all": self.logits_all,
                    "dsp_anchor": t("dsp_anchor"),
                    "dsp_out": self.io["dsp_out"],
                },
            )  # fmt: skip
            for b in range(1, DSPARK_ROWS + 1)
            if ("dsp_markov", s, b) in self.r
        }
        self._draft_programs[s] = prog
        return prog

    # ------------------------------------------------------------------ tables

    def _step_program(self, s: Shape, prog: _Program):
        """``_step_launches``' calls of a step of ``s`` as one native program (``resin._resin.GaudiProgram``) with
        a section per part (``_sections``): the embedding, each layer (in ``_run_layer``'s order: the dense or
        plain attention and output launches, and a compressed layer's index launches and selection, chosen by the
        step's counts, ``_step_registers``), the DSpark injection, the head for every column's logits and for
        column ``registers[_R_COLUMN]`` (``_head``), and a prefill step's owner store (bounded replay)."""
        native = self._native_programs.get(s)
        if native is not None:
            return native
        from resin._resin import GaudiProgram

        native = GaudiProgram(_REGISTERS)
        T, ccl = s.T, self.nranks > 1

        def launch(op) -> None:
            native.launch(op.recipe.handle, op.slots.tolist(), op.addresses.tolist())

        def upload_engram(layer: int, op) -> None:
            """The step's Engram staging to the card, then ``op``'s launch and its upload's event: the two
            contiguous runs of the pinned copy half ``_R_IMAGE`` names (``ds41::engram_uploads``), as the same
            ``Op::Upload`` the table image uses. All three are stream ops, so the launch that reads
            ``eg_table`` / ``eg_rs`` cannot pass the uploads, and a fill that waits on the event knows the copy
            is free again.

            Two uploads and not one: a record is 260 bytes, and a 260-byte stride is the layout of neither card
            tensor. The staged buffer is one record stride - each 256-byte FP8 row then its f32 scale - so
            ``Op::Upload``, which moves one contiguous run, can only move the two halves apart: the ``J * T``
            FP8 rows first, then their ``J * T`` scales, which is exactly ``eg_table`` then ``eg_rs``.
            """
            table, rs = self.engram_stage[s, layer]
            rows = J * T
            fp8 = ENGRAM_FP8 * rows
            stride = engram_stride(rows * ENGRAM_RECORD)
            src = self.engram_stage_host[s, layer].ctypes.data
            native.upload((table, 0, 0), (src, _R_ENGRAM, stride), (fp8, 0, 0))
            native.upload((rs, 0, 0), (src + fp8, _R_ENGRAM, stride), (4 * rows, 0, 0))
            launch(op)
            # after both uploads, so the event says the pinned copy's bytes are on the card
            native.record(self.engram_stage_event[s, layer])

        def reduce(partial: int) -> None:
            count = self.d.hidden * T
            if self.d.gathered(T):
                native.allgather(partial, self.pall[self.pbuf.index(partial)], count)
            else:
                native.allreduce(partial, count)

        def dense_or(ops: dict, name: str, ratio: int) -> None:
            """``name``'s launch, or its dense form in a step whose counts say dense for ``ratio``"""
            if ratio in _R_DENSE and f"{name}_dense" in ops:
                native.select([(_R_DENSE[ratio], 2)], [0, 1])
                native.arm()
                launch(ops[name])
                native.arm()
                launch(ops[f"{name}_dense"])
                native.end()
            else:
                launch(ops[name])

        def index(ratio: int, ops: dict) -> None:
            """``_run_layer``'s index launches and selection: by candidates in a sparse step, else the first
            counts[ratio] index launches and the prefiltered, all, or radix selection"""
            sel, arms = ops["sel"], []

            def arm(register: int, launches: list, select) -> int:
                arms.append((register, launches, select))
                return len(arms) - 1

            sparse = arm(_R_IXC, ops["ixc"], sel["sparse"]) if "ixc" in ops and "sparse" in sel else -1
            every = arm(_R_IX[ratio], ops["ix"], sel["all"]) if "all" in sel else -1
            radix = [arm(_R_IX[ratio], ops["ix"], sel[r]) if r in sel else -1 for r in (False, True)]
            pf = arm(_R_IX[ratio], ops["ix"], sel["pf"]) if "pf" in sel else -1
            pf_all = arm(_R_IX[ratio], ops["ix"], sel["pf_all"]) if "pf_all" in sel else -1

            def chosen(is_sparse: int, cand: int, by_radix: int, prefiltered: int) -> int:
                if is_sparse and "ixc" in ops:
                    return sparse
                if prefiltered and "pf" in sel:
                    return pf_all if not cand and "pf_all" in sel else pf
                if not cand and "all" in sel:
                    return every
                return radix[by_radix]

            # keys (sparse, cand, radix, prefiltered), the first the most significant; -1: a step _run_layer
            # cannot make
            table = [chosen(*key) for key in np.ndindex(2, 2, 2, 2)]
            keys = [(_R_SPARSE, 2), (_R_CAND, 2), (_R_RADIX[ratio], 2), (_R_PF[ratio], 2)]
            native.select(keys, table)
            for register, launches, select in arms:
                native.arm()
                native.take(register)
                for op in launches:
                    launch(op)
                native.end()
                launch(select)
            native.end()

        native.section("embed")
        launch(prog.embed)
        for layer, ops in enumerate(prog.layers):
            native.section(f"layer {layer}")
            ratio = self.cfg.compress_ratios[layer]
            if "eg" in ops:
                if "eg_gather" in ops:
                    upload_engram(layer, ops["eg_gather"])
                    if ccl:
                        native.allreduce(self.io["eg_emb"], 256 * J * T)
                launch(ops["eg"])
                if "eg_gate" in ops:
                    if ccl:
                        native.allgather(self.io["eg_kv"], self.io["eg_kv_all"], self.eg_rows_r * T)
                    launch(ops["eg_gate"])
            dense_or(ops, "attn", ratio)
            if "ix" in ops:
                index(ratio, ops)
            if "out" in ops:
                dense_or(ops, "out", ratio)
            if ccl:
                reduce(ops["p_attn"])
            launch(ops["ffn"])
            if ccl:
                reduce(ops["p_ffn"])
        native.section("inject")
        if prog.inject is not None:
            launch(prog.inject)
        # the head (``_head``): every column's logits, or one column's (gathered as a one-column step's)
        native.section("head")
        if prog.head is not None:
            launch(prog.head)
            if ccl:
                native.allgather(self.logits, self.logits_all, self.d.vocab * T)
        native.section("head_column")
        if prog.head is not None:
            launch(prog.head)
            if ccl:
                native.allgather((self.logits, _R_COLUMN, 4 * self.d.vocab), self.logits_all, self.d.vocab)
        native.section("store")
        if prog.store is not None:
            launch(prog.store)
        native.finish()  # the program holds copies of the ops' bindings
        self._native_programs[s] = native
        return native

    def _native_fill(self):
        """The native step fill (``resin._resin.Ds41Fill``, built with the ``gaudi`` feature) of every shape's tables
        (the CPU tests keep a numpy fill of the same tables)."""
        try:
            from resin._resin import Ds41Fill
        except ImportError as error:
            raise RuntimeError(
                "DeepSeek-V4.1 steps run in the native executor: resin must be built with the gaudi feature"
            ) from error
        cfg, geo = self.cfg, self.geo
        if self.engram == "host" and self.engram_layers:
            raise ValueError("the native fill hashes the Engram rows on the cards (engram='card')")
        engram = None
        if self.engram_layers:
            h = self._engram_hash()
            engram = (
                np.asarray(h.token_map, np.int64).tolist(),
                int(h.pad_id),
                np.asarray(h.multipliers, np.int64).ravel().tolist(),
                cfg.engram_max_ngram_size,
                cfg.engram_n_heads,
                len(cfg.engram_layer_ids),
                np.asarray(h.primes, np.int64).ravel().tolist(),
                np.asarray(h.offsets, np.int64).ravel().tolist(),
            )
        cs = cfg.candidate_source_layer
        native = Ds41Fill(
            heads=self.d.heads,
            index_heads=L.INDEX_HEADS,
            sliding_window=cfg.sliding_window,
            layer_rows=self._layer_rows.tolist(),
            owners=[
                (cfg.compress_ratios[o], geo.owner_pages(o), geo.owner_offset(o))
                for o in geo.owners
            ],
            pending=[geo.owners.index(o) for o in geo.pending_owners],
            pages=self.pages,
            kmax=self.kmax,
            kc=self.kc,
            candidate=(cfg.compress_ratios[cs], cfg.candidate_topk_blocks)
            if cs >= 0
            else None,
            engram=engram,
            cs0=np.ascontiguousarray(self._cs_all[0], np.float32),
            cs1=np.ascontiguousarray(self._cs_all[1], np.float32),
            radix_min=RADIX_MIN,
            prefilter=(PREFILTER_BLOCKS, PREFILTER_MIN),
            dense_keys=DENSE_KEYS,
            geometry=(PAGE_TOKENS, HISTORY_TOKENS, PAGE_ROWS, INDEX_ROWS, INDEX_KEYS, PENDING_SLOTS),
            marker=cfg.image_token_id if cfg.vision else 0,
        )
        for s, tb in self.tables.items():
            off = tb.off
            layers = range(self.n_layers + self.stages)
            dense = self.dense(s)
            native.add_shape(
                {
                    "t": s.T,
                    "prefill": s.prefill,
                    "qb": s.qb,
                    "win_slots": s.win_slots,
                    "win_pages": s.win_keys // PAGE_TOKENS,
                    "groups2": s.groups2,
                    "ix_visb2": off["ix_visb2"],
                    "cslots": (off["cslots1"], off["cslots2"]) if dense else None,
                    "cmp_lat": [off[f"cmp_lat.{o}"] for o in geo.owners] if dense else [],
                    "draft": (off["dsp_bidx"], off["dsp_lslots"], off["dsp_anchor"])
                    if "dsp_bidx" in off
                    else None,
                    # every shape with Engram layers hashes its ids on the host (no shape hashes on the card)
                    "engram_ids": [
                        (off[f"eg.{layer}"], cfg.engram_layer_ids.index(layer))
                        for layer in self.engram_layers
                    ],
                    "ix_slots": s.ix_slots,
                    "nbytes": tb.nbytes,
                    "zero": [(int(a), int(b)) for a, b in tb.zero],
                    "tok": off["tok"],
                    "vmeta": off.get("vit.vmeta"),
                    "meta": off["meta"],
                    "cs": (off["cs0"], off["cs1"]),
                    "cs_inv": (off["cs0_inv"], off["cs1_inv"]),
                    "cs_g2": off["cs_g2"],
                    "cs_g1": off["cs_g1"],
                    "cmp_store": [off[f"cmp_store.{o}"] for o in geo.owners],
                    "cmp_groups": [off[f"cmp_groups.{o}"] for o in geo.pending_owners],
                    "cmp_rows": [off[f"cmp_rows.{o}"] for o in geo.pending_owners],
                    "slots": off["slots"],
                    "rows": [off[f"rows.{layer}"] for layer in layers],
                    "lat": [off[f"lat.{layer}"] for layer in layers],
                    "ix_visb": off["ix_visb"],
                    "ix_visc": off["ix_visc"],
                    "ixc": [off[f"ixc.{j}"] for j in range(self.ixc_launches(s))],
                    "ix_vis": (off["ix_vis1"], off["ix_vis2"]),
                    "cmp_blocks": (off["cmp_blocks1"], off["cmp_blocks2"]),
                    "ix": tuple(
                        [off[f"ix{r}.{j}"] for j in range(self.ix_launches(s, r))]
                        for r in (1, 2)
                    ),
                    "ix_owner": tuple(
                        [
                            [
                                off[f"ix{r}.{j}.{o}"]
                                for o in geo.owners
                                if cfg.compress_ratios[o] == r
                            ]
                            for j in range(self.ix_launches(s, r))
                        ]
                        for r in (1, 2)
                    ),
                }
            )
        return native
