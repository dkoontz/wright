"""DeepSeek-V4.1's vision tower on Gaudi: the 32-block ViT and the aligner MLP.

One program per image grid (n_h, n_w). It reads the patches uploaded as (588, n) f32 (the payload's
[n, 3, 14, 14] array's rows), the grid's 2D RoPE tables cs and sn as (64, n) f32, and writes the
aligner's (5120, nllm_h * nllm_w) f32 rows into a fixed device region; the language model's embedding
graph merges those rows into the token embeddings (``rg_vit_merge_f32``). The reference is
inference/vision.py in the checkpoint; this port keeps the math in f32 throughout (the reference's
bf16 casts only round what these kernels compute exactly).

Synapse tensors are declared fastest-dimension-first, so a Linear's device array is the checkpoint's
own array (the graph declares it transposed), except aligner w1, whose columns follow the merge
kernel's row order (see ``prepare_vision``)."""

from __future__ import annotations

import struct
import time
from collections import OrderedDict

import numpy as np

from resin_models_gaudi.synapse.graph import Graph
from resin_models_gaudi.synapse.runtime import BF16, F32, I32

# the checkpoint's vision_config, checked by the loader
DIM, HEADS, HDIM, INTER, BLOCKS = 1024, 16, 64, 2816, 32
PATCH, THETA, RATIO = 14, 10000.0, 3
KPATCH = 3 * PATCH * PATCH  # 588
LLM = DIM * 5  # the language model's hidden size, 5120
MAXN = 9216  # 9 * the 1024 language tokens one image takes
MAXLL = 1024  # max_image_tokens: one image's rows; a request's images stack after each other
MAX_ALIGN_ROWS = 8 * MAXLL  # the align cache's rows: 8 images' rows staged aside (story 07)
ALIGN_SLOTS = MAX_ALIGN_ROWS // MAXLL  # the align cache's images, named for the cost below
TMAX = 2048  # the language model's prefill chunk (the merge's column bound)
ALIGN_BYTES = LLM * MAXLL * 4  # the aligner region, bytes
# The aligner's last GEMM writes this persistent staging buffer instead of a graph tensor, and the
# tower graph binds nothing else of the aligner region: Synapse plans a graph tensor's address onto
# whatever the recipe binds, and its plan for the aligner tail landed ON the front of the bound
# align region, so one launch rewrote region columns 0..~407 (a 6x9 grid) before anything else read
# them (story 04's second writer; reports/story04-card-verify4.md). ``VisionTower.forward`` copies
# the rows into the region after the launch. The buffer carries headroom columns past the program's
# ``nl`` because Synapse reports a PADDED maxSizes for a GEMM output, so the GEMM's stores run past
# the declared columns.
ABUF_PAD = 1024  # the padding rows a GEMM's stores can reach past the declared rows
ABUF_COLS = MAXLL + ABUF_PAD  # declared rows, plus the padding a GEMM's stores can reach
ABUF_BYTES = LLM * ABUF_COLS * 4
EPS = 1e-6

GEMM_NT = struct.pack("??", False, True)  # y(M, N) = x(K, N) . w(K, M)^T

# The images one step's media table (``vit.vmeta``) can carry, and its word count: `VMETA_IMAGES`
# (start, height, width, base) groups plus the (0, -1, 0, 0) end marker group. These mirror
# `VMETA_MAX` and `VMETA_WORDS` in crates/resin-gaudi/src/ds41/mod.rs, which the step fill writes.
VMETA_IMAGES = 32
VMETA_WORDS = 4 * (VMETA_IMAGES + 1)
MEDIA_ROW_NONE = 2**64 - 1
"""The media row of an image a fill may not list: every row of a step but the one it is filling.
Mirrors `MEDIA_ROW_NONE` in crates/resin-gaudi/src/ds41/mod.rs (story 19)."""


def vmeta_groups(meta, rows) -> list[tuple[int, int, int, int]]:
    """The media table of one step, as the Rust fill writes it (``ds41::fill``): the groups of the
    images whose span reaches the step, each with its span start as a step column, then the (0, -1,
    0, 0) marker group the merge stops at. ``meta``: ``VisionTower.meta`` rows (prompt position,
    aligned height and width, region row, plan row); ``rows``: (first column, first position, real
    token count) per step row. The whole span decides a hit, so a span that crosses a chunk boundary
    merges from the chunk it started in too. A step's live images are capped at the table's room, as
    the fill caps them: an error there would end the server (vit_copy.c's note; story 14), so the cap
    belongs at admission.

    The plan row decides which rows may list an image at all (story 19): a prefill step runs its
    rows one at a time and gives each fill one row's columns, and two requests of the same prompt
    length start at the same position, so without the row every fill lists every image of the step
    and the merge takes the first one whose span holds a column."""
    live = []
    for start, h, w, base, own in meta:
        span = h * (w + 1) + 2
        for column, pos0, real in rows:
            if own != column:
                continue
            if start < pos0 + real and start + span > pos0:
                live.append((column + start - pos0, h, w, base))
                break
    live = live[:VMETA_IMAGES]
    return live + [(0, -1, 0, 0)]


def sdpa_stats(scale: float = HDIM**-0.5, mode: int = 0) -> bytes:
    """The ``sdpa_recomp_fwd_bf16`` params: recomputed statistics, no mask, no cache."""
    return struct.pack("<f?3xfI?3x?3xi", scale, False, 0.0, 0, True, False, mode)


def align_grid(n: int) -> int:
    return -(-n // RATIO)


def vision_bytes(maxll: int = MAXLL) -> int:
    """The bytes one rank's vision tower keeps out of the KV arena, for a region of ``maxll``
    aligner rows: every buffer ``VisionTower.__init__`` mallocs, each term written as the malloc
    itself writes it. ``DeepSeekV41Gaudi.workspace_reserve`` adds it, so the reserve and the
    buffers cannot disagree (story 18): only the region's row count appears twice, and a test
    names it.

    Three of the six buffers scale with the region (the aligner region, the aligner GEMM's staging
    buffer, the align cache) and three do not (the two rope tables and the patch scratch), so the
    cost is ``LLM * 4 * (2 + ALIGN_SLOTS) * maxll`` plus a fixed part."""
    return (
        2 * (HDIM * MAXN * 4)  # cs, sn: the grid's 2D rope tables
        + KPATCH * 4 * MAXN  # patches: the uploaded patches
        + LLM * 4 * maxll  # align: the aligner region
        + LLM * 4 * (maxll + ABUF_PAD)  # abuf: the final aligner GEMM's staging buffer
        + ALIGN_SLOTS * LLM * 4 * maxll  # slots: the align cache
    )  # fmt: skip


def fits_reserve(maxll: int, reserve: int) -> str | None:
    """Why a region of ``maxll`` aligner rows does not fit a ``workspace_reserve`` of ``reserve``
    bytes, or None when it does (story 18). The tower needs its buffers to be inside the memory the
    model holds back from the arena: when they are not, the reserve no longer means what it says and
    nothing else checks the fit, so ``DeepSeekV41Gaudi.__init__`` refuses the configuration before it
    uploads the weights. The text names the two numbers and the row count that decides them.

    A free function of two integers, so the check that raises it can run before the model has any
    buffers of its own."""
    cost = vision_bytes(maxll)
    if cost <= reserve:
        return None
    return (
        f"the vision tower's {cost} bytes per rank (MAXLL = {maxll} aligner rows) "
        f"exceed the workspace reserve of {reserve} bytes that its buffers share "
        f"with the step tables: lower MAXLL in vision.py, or raise context_length, "
        f"which grows the reserve"
    )


def region_rows(media) -> int:
    """The aligner rows a step's images need, summed over every image of every row of ``plan.media``
    (``meta`` stacks them the same way). One request's images stack, and a step batches several
    requests, so the region's bound is this sum and never one request's rows (story 18)."""
    return sum(align_grid(image.n_vit_h) * align_grid(image.n_vit_w) for image in media_images(media))


def cos_sin(n_h: int, n_w: int) -> np.ndarray:
    """The (n, 128) sin/cos table the rope kernel reads: ``cs`` is [c32, c32] and ``sn`` is
    [-s32, s32], where the 32 values per half are the height's 16 frequencies followed by the
    width's 16 (the reference's get_vision_cos_sin with rope_dim = 32; the negated first half turns
    the kernel's x * cos + swap(x) * sin into the reference's x1 * cos - x2 * sin)."""
    inv = 1.0 / THETA ** (np.arange(0, HDIM // 2, 2, dtype=np.float32) / (HDIM // 2))
    h = np.repeat(np.arange(n_h, dtype=np.float32), n_w)
    w = np.tile(np.arange(n_w, dtype=np.float32), n_h)
    f = np.concatenate([h[:, None] * inv, w[:, None] * inv], 1)  # (n, 32)
    c, s = np.cos(f), np.sin(f)
    return np.ascontiguousarray(
        np.concatenate([np.concatenate([c, c], 1), np.concatenate([-s, s], 1)], 1)
    )


def program_name(n_h: int, n_w: int) -> str:
    return f"ds41_vit_{n_h}_{n_w}_v2"


def build_graph(device, n_h: int, n_w: int) -> Graph:
    """One image's whole tower: the patch GEMM, 32 blocks, the final RMSNorm, the 3 x 3 merge and
    the aligner's two GEMMs. The graph does NOT bind ``vit.align``: Synapse plans graph tensors
    onto the addresses the recipe binds, and a launch then trampled the bound region's front columns
    (story 04, reports/story04-card-verify4.md). It ends at the a2 GEMM writing ``vit.abuf``, and
    ``VisionTower.forward`` copies those rows into the region afterwards with ``d2d``."""
    n, nl = n_h * n_w, align_grid(n_h) * align_grid(n_w)
    # sdpa, the batch GEMM and the pair stores all want whole 64-column blocks; the padding
    # columns carry the patch bias (a finite qkv with cos 1, sin 0) and their results go unread.
    npad = -(-n // 64) * 64
    g = Graph(device, program_name(n_h, n_w))
    w: dict[str, object] = {}  # the graph's persistent inputs, by short name

    def weight(name: str, shape: tuple[int, ...]):
        if name not in w:
            w[name] = g.input(f"vit.{name}", shape, F32)
        return w[name]

    def gemm(x, k: int, name: str, m: int, bias: str | None = None, out=None):
        y = out if out is not None else g.tensor((m, x.shape[1]), F32)
        ins = [x, weight(name, (k, m))]
        if bias is not None:
            ins.append(weight(f"{name}.b", (m,)))
        g.node("gemm", ins, [y], GEMM_NT)
        return y

    def norm(t, name: str):
        y = g.tensor((DIM, t.shape[1]), F32)
        g.node(
            "rg_ml4_norm_f32",
            [t, weight(name, (DIM,)), weight("norm", (DIM,))],
            [y],
            struct.pack("fi", EPS, 0),
        )  # fmt: skip
        return y

    patches = g.input("vit.patches", (KPATCH, npad), F32)
    cs, sn = g.input("vit.cs", (HDIM, npad), F32), g.input("vit.sn", (HDIM, npad), F32)
    x = gemm(patches, KPATCH, "wpe", DIM, "wpe")
    heads = (HDIM, npad, HEADS, 1)
    for i in range(BLOCKS):
        p = f"b{i}."
        h = norm(x, p + "n1")
        qkv = gemm(h, DIM, p + "wqkv", 3 * DIM, f"{p}wqkv")
        q, k, v = (g.tensor(heads, BF16) for _ in range(3))
        # one kernel per operand (a TPC kernel cannot pick an output tensor by a runtime value),
        # each writing (128, npad * HEADS / 2) bf16 (a 128-lane store cannot span dim 0 = 64)
        t3 = (g.tensor((128, npad * HEADS // 2), BF16) for _ in range(3))
        tq, tk, tv = t3
        g.node("rg_vit_rope3_f32", [qkv, cs, sn], [tq], struct.pack("ii", 0, npad // 2))
        g.node("rg_vit_rope3_f32", [qkv, cs, sn], [tk], struct.pack("ii", DIM, npad // 2))
        g.node("rg_vit_vqkv_f32", [qkv], [tv], struct.pack("i", npad // 2))
        for src, dst in ((tq, q), (tk, k), (tv, v)):
            g.node("reshape", [src], [dst])
        o4 = g.tensor((HDIM, npad, HEADS, 1), F32)
        mx, li = g.tensor((1, npad, HEADS, 1), F32), g.tensor((1, npad, HEADS, 1), I32)
        # attention sees the real patches only: the additive mask hides the padding keys
        mask = g.tensor((npad, npad, 1, 1), BF16)
        if npad == 64:  # 64 keys do not fill a 128-lane store; see vit_smask64.c
            m2 = g.tensor((128, npad // 2), BF16)
            g.node("rg_vit_smask64_f32", [], [m2], struct.pack("i", n))
            g.node("reshape", [m2], [mask])
        else:
            g.node("rg_vit_smask_f32", [], [mask], struct.pack("i", n))
        g.node("sdpa_recomp_fwd_bf16", [q, k, v, mask], [o4, mx, li], sdpa_stats())
        # sdpa's output is slot-major (dim, token, head), so wo runs per head: one batch GEMM
        # over the head slots (the weight's columns permuted at load) and a sum over them.
        o3 = g.tensor((HDIM, npad, HEADS), F32)
        g.node("reshape", [o4], [o3])
        c4 = g.tensor((DIM, npad, HEADS), F32)
        g.node("batch_gemm", [o3, weight(p + "wo4", (HDIM, DIM, HEADS))], [c4], GEMM_NT)
        att = g.tensor((DIM, npad), F32)
        g.node("rg_vit_hsum_f32", [c4, weight(p + "wo.b", (DIM,))], [att], struct.pack("ii", HEADS, npad))  # fmt: skip
        x1 = g.tensor((DIM, npad), F32)
        g.node(
            "rg_add_rms_f32",
            [x, att, weight(p + "n1", (DIM,))],
            [x1, g.tensor((DIM, npad), BF16)],
            struct.pack("fi", EPS, 1),
        )  # fmt: skip
        mlp = gemm(norm(x1, p + "n2"), DIM, p + "w1", 2 * INTER)
        u = g.tensor((INTER, npad), F32)
        g.node("rg_vit_swiglu32_f32", [mlp], [u], struct.pack("i", INTER))
        mlp_out = gemm(u, INTER, p + "w2", DIM)
        x = g.tensor((DIM, npad), F32)
        g.node(
            "rg_add_rms_f32",
            [x1, mlp_out, weight(p + "n1", (DIM,))],
            [x, g.tensor((DIM, npad), BF16)],
            struct.pack("fi", EPS, 1),
        )  # fmt: skip
    h = norm(x, "norm")
    merged = g.tensor((9 * DIM, nl), F32)
    g.node("rg_vit_unfold_f32", [h], [merged], struct.pack("iii", n_h, n_w, align_grid(n_w)))  # fmt: skip
    a = gemm(merged, 9 * DIM, "al.w1", LLM, "al.w1")
    a1 = g.tensor((LLM, nl), F32)
    g.node("rg_vit_gelu_f32", [a], [a1])
    # The final GEMM writes a BOUND staging buffer, and the graph ENDS here. Synapse places a bound
    # graph tensor by address at compile time, and its plan put such an output (and the a1 GEMM's
    # intermediates) ONTO the front of a bound ``vit.align``: every launch rewrote the earlier
    # images' region rows before the copy node ran (story 04's second writer;
    # evidence/story04/verify4/abuf_witness.log). With no align bind, the plan cannot alias it,
    # and ``VisionTower.forward`` moves the rows into the region itself, after the launch.
    a2 = g.input("vit.abuf", (LLM, nl), F32)
    g.node("gemm", [a1, weight("al.w2", (LLM, LLM)), weight("al.w2.b", (LLM,))], [a2], GEMM_NT)
    return g


def prepare_vision(src) -> dict[str, np.ndarray]:
    """The tower's device tensors by the graphs' input names (the ``vit.`` prefix added by the
    loader), all f32. Aligner w1's columns move to the merge kernel's row order: slot c + 1024 * e
    of a block holds channel c of its grid position e, the reference's f = 9 * c + e."""
    from resin_models_gaudi.loading.convert import bf16_to_f32

    out: dict[str, np.ndarray] = {}

    def f32(name: str) -> np.ndarray:
        return bf16_to_f32(src.read(name))

    out["wpe"] = f32("vision.patch_embed.proj.weight")
    out["wpe.b"] = f32("vision.patch_embed.proj.bias")
    for i in range(BLOCKS):
        p = f"vision.blocks.{i}."
        for name, key in (
            ("wqkv", "attn.wqkv.weight"),
            ("wqkv.b", "attn.wqkv.bias"),
            ("wo.b", "attn.wo.bias"),
            ("n1", "norm1.weight"),
            ("n2", "norm2.weight"),
            ("w1", "mlp.w1.weight"),
            ("w2", "mlp.w2.weight"),
        ):
            out[f"b{i}.{name}"] = f32(p + key)
        # wo's columns go to the batch GEMM's slot order: element (e, m, h) at e + 64 * (m + 1024 * h)
        wo = f32(p + "attn.wo.weight")
        out[f"b{i}.wo4"] = np.ascontiguousarray(wo.reshape(DIM, HEADS, HDIM).transpose(1, 0, 2))
    w1 = f32("aligner.w1.weight").reshape(-1, DIM, 9)  # (M, c, e) with f = 9 * c + e
    out["al.w1"] = np.ascontiguousarray(w1.transpose(0, 2, 1)).reshape(w1.shape[0], 9 * DIM)
    out["al.w1.b"] = f32("aligner.w1.bias")
    out["al.w2"] = f32("aligner.w2.weight")
    out["al.w2.b"] = f32("aligner.w2.bias")
    out["norm"] = f32("vision.norm.weight")
    out["delims"] = np.stack(
        [bf16_to_f32(src.read(f"image_{k}")) for k in ("start", "newline", "end")]
    )  # (3, 5120) f32: the merge's delimiter slots (device view (5120, 3), dim 0 = the hidden rows)
    return out


def media_images(media) -> list:
    """A plan's images in prompt order (``media``: a plan's ``media`` list); the order ``meta`` numbers."""
    return [image for item in media if item is not None for image in item.images]


def image_key(image) -> str:
    """The align cache's content key for one ``DeepSeekV41Image``: its content digest
    (``resin.deepseek.image.v1`` over the grid and every patch value, media_payload.rs).

    A tower pass reads nothing else (the weights are constant), so equal keys mean identical tower
    input — never another image's rows. The patches are non-writable (``media_payload::array``), so
    a key cannot fall behind the image it came from."""
    return image.digest


class VisionTower:
    """The compiled vision programs of one rank. ``forward`` runs one image and leaves its aligner
    rows in the device region the embedding graph merges."""

    def __init__(self, model) -> None:
        self.model = model
        self.programs: dict[tuple[int, int], object] = {}
        d = model.device
        self.cs = model._malloc(HDIM * MAXN * 4)
        self.sn = model._malloc(HDIM * MAXN * 4)
        self.patches = model._malloc(KPATCH * 4 * MAXN)
        self.align = model._malloc(LLM * 4 * MAXLL)
        d.memset32(self.align, 0, LLM * MAXLL)
        self.abuf = model._malloc(ABUF_BYTES)  # the final aligner GEMM's staging buffer (ABUF_COLS)
        # the align cache: MAX_ALIGN_ROWS staged rows (160 MiB) and its content keys, row 1024 * slot
        self.slots = model._malloc(MAX_ALIGN_ROWS * LLM * 4)
        # content key -> slot, in least- to most-recently-used order (OrderedDict: the hit path
        # calls move_to_end, which a plain dict lacks; story 07)
        self._lru: OrderedDict[str, int] = OrderedDict()
        # cumulative: repeats served from the cache, tower launches, and the seconds in those
        # launches (the cache's copies are not tower work, so they are not in the seconds)
        self._cache_hits, self._tower_launches, self._tower_seconds = 0, 0, 0.0
        model.w.update(
            {"vit.cs": self.cs, "vit.sn": self.sn, "vit.patches": self.patches, "vit.align": self.align,
             "vit.abuf": self.abuf}
        )  # fmt: skip

    def _program(self, n_h: int, n_w: int):
        key = (n_h, n_w)
        prog = self.programs.get(key)
        if prog is None:
            self.model.log(f"ds41 vision: compiling the {n_h}x{n_w} tower")
            prog = self.model.recipes.compile(build_graph(self.model.device, n_h, n_w))
            prog.bind_all({k: self.model.w[k] for k in prog.persistent})
            self.programs[key] = prog
        return prog

    def run(self, media) -> list[tuple[int, int, int, int, int]]:
        """Put every image of a plan's media into its own region rows, and return the fill's media
        rows (story 04: one request's images stay distinct; the launches are serial, so the shared
        patch and rope scratch needs no per-image copy). A repeat of an earlier image reuses its
        staged rows and skips the tower (story 07); ``cache_counts`` shows the hits.

        Each row also names the plan row that carries the image (``meta``'s last word), which is
        what keeps two requests of one step apart (story 19).

        Story 18: this is the only Python that writes the aligner region, and
        ``DeepSeekV41GaudiRunner._forward_vision`` is this file's only caller, so the step that
        reaches an image's rows is the step that can pass the region's end. It checks that first
        (``_check_region``, which also covers the runner's ``enqueue``); a step whose rows add up
        past ``MAXLL`` is refused, never clamped."""
        meta = self.meta(media)
        images = media_images(media)
        for image, (_, _, _, base, _) in zip(images, meta, strict=True):
            self.forward(image, base)
        return meta

    def counts(self) -> tuple[int, int, float]:
        """Cumulative since the start: (repeats served from the align cache, images launched through
        the tower, the seconds those launches took). The align cache answers a repeat with one
        device copy, so a hit adds to neither the launches nor the seconds (story 07)."""
        return self._cache_hits, self._tower_launches, self._tower_seconds

    def forward(self, image, base: int = 0) -> None:
        """Run one ``DeepSeekV41Image`` into the aligner region, at region row ``base``.

        The launch writes the aligner rows into ``vit.abuf`` (the graph never binds the region); the
        ``d2d`` then moves them to the region's columns ``base .. base + nl``. Synapse tensor memory
        is fastest-dimension-first, so abuf's rows and the region's columns are both runs of ``LLM``
        consecutive f32, and one contiguous copy lands them at the right place."""
        d = self.model.device
        n_h, n_w = image.n_vit_h, image.n_vit_w
        n = n_h * n_w
        if n > MAXN:
            raise ValueError(f"an {n_h}x{n_w} grid takes more than {MAXN} vision tokens")
        if base < 0 or base >= MAXLL:
            # Nothing of this image can land in the region. Raise nothing: an error from a step's
            # forward ends the inference actor and the server (story 14), and the merge leaves such
            # rows as raw embeddings anyway.
            return
        # the align cache (story 07): a repeat of an earlier image copies its staged rows into the
        # region and skips the uploads, the launch, and the first sync
        key = image_key(image)
        slot = self._lru.get(key)
        if slot is not None:
            self._lru.move_to_end(key)
            self._cache_hits += 1
            rows = min(align_grid(n_h) * align_grid(n_w), MAXLL - base)
            d.d2d(self.align + base * LLM * 4, self.slots + slot * MAXLL * LLM * 4, rows * LLM * 4)
            d.sync()
            return
        started = time.perf_counter()
        self._program(n_h, n_w)
        npad = -(-n // 64) * 64
        tab = cos_sin(n_h, n_w)
        # the uploads are the numpy views of the region memory: (n, 64) is the (64, n) column-major
        cbuf = np.ones((npad, HDIM), np.float32)
        sbuf = np.zeros((npad, HDIM), np.float32)
        cbuf[:n], sbuf[:n] = tab[:, :HDIM], tab[:, HDIM:]
        pbuf = np.zeros((npad, KPATCH), np.float32)
        pbuf[:n] = image.patches.reshape(n, KPATCH)
        d.h2d(self.cs, cbuf)
        d.h2d(self.sn, sbuf)
        d.h2d(self.patches, pbuf)
        self.programs[(n_h, n_w)].launch()
        d.sync()
        # stage the rows into the region, clamped to its end (a row past MAXLL is dropped, as
        # vit_copy.c did; the merge reads raw embeddings there)
        rows = min(align_grid(n_h) * align_grid(n_w), MAXLL - base)
        d.d2d(self.align + base * LLM * 4, self.abuf, rows * LLM * 4)
        if rows == align_grid(n_h) * align_grid(n_w):
            # the whole image fits the region, so its rows are worth keeping (a span clamped by the
            # region's end would stage fewer rows than a later hit asks for)
            self._stage(key, rows)
        d.sync()
        self._tower_launches += 1
        self._tower_seconds += time.perf_counter() - started

    def _stage(self, key, rows: int) -> None:
        """Keep the launch's rows in the align cache. Rows live at row ``1024 * slot``; a full cache
        evicts its least-recently-used image and reuses that slot (8 slots, 160 MiB per rank). A new
        key always takes a FREE slot: reusing slot 0 while an old key still maps there made a
        repeat return the other image's rows (story 07, reports/story07-align-cache.md round 2)."""
        if key in self._lru:
            self._lru.move_to_end(key)
            return
        if len(self._lru) == MAX_ALIGN_ROWS // MAXLL:
            _, slot = self._lru.popitem(last=False)
        else:
            slot = next(i for i in range(MAX_ALIGN_ROWS // MAXLL) if i not in self._lru.values())
        self._lru[key] = slot
        self.model.device.d2d(
            self.slots + slot * MAXLL * LLM * 4, self.abuf, rows * LLM * 4
        )  # fmt: skip

    def snapshot(self, meta) -> np.ndarray | None:
        """The aligner rows the images of ``meta`` fill, raw bytes (for the step frame)."""
        rows = min(max((base + h * w for _, h, w, base, _ in meta), default=0), MAXLL)
        return (
            self.model.device.d2h(self.align, (LLM * rows * 4,), np.uint8)
            if rows
            else None
        )  # fmt: skip

    def meta(self, media) -> list[tuple[int, int, int, int, int]]:
        """The fill's media rows: each image's prompt position, aligned height and width, first
        aligner row and the plan row that carries it, in prompt order (``media``: a plan's ``media``
        list). The region rows stack, so they match what ``run`` writes; a request whose images need
        more than ``MAXLL`` rows in total overflows the region, and those spans keep their raw
        embedding (vit_copy.c, vit_merge.c clamp to the region).

        The plan row is the step's row number, and a plan's ``media`` is one item per row
        (``BatchPlan.media``, gaudi_ds41.rs), so it is the index of the item an image came from. The
        step fill compares it with the step column of the row it is filling: ``prefill_row`` pushes
        that column as 0, so each fill reduces the row to whether it matches (``media_row``, story
        19), and an image of another row of the step is never listed."""
        base, out = 0, []
        for row, item in enumerate(media):
            if item is None:
                continue
            for image in item.images:
                h, w = align_grid(image.n_vit_h), align_grid(image.n_vit_w)
                out.append((image.start, h, w, base, row))
                base += h * w
        return out
