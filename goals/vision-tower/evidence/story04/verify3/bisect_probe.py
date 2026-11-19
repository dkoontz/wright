# Story 04 round 3: bisect the tower graph for the region writer. One card.
# Rebuilds vision.build_graph with a chosen number of transformer blocks
# (tail = unfold/gelu/gemm/copy always present). Sentinel region, ONE launch
# at base 6; trampling = columns outside [6, 12) lost the sentinel.
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from resin_models_gaudi.deepseek_v41 import vision as V  # noqa: E402
from resin_models_gaudi.deepseek_v41.vision import (  # noqa: E402
    BLOCKS,
    DIM,
    EPS,
    GEMM_NT,
    HDIM,
    HEADS,
    INTER,
    KPATCH,
    LLM,
    MAXLL,
    align_grid,
    cos_sin,
    prepare_vision,
)
from resin_models_gaudi.synapse.graph import Graph, RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import BF16, F32, I32, open_device  # noqa: E402

d = open_device(0)
recipes = RecipeCache(d)
CK = Path.home() / "models/DeepSeek-V4.1-Flash"


class Src:
    def __init__(self):
        self.w = {}
        for s in sorted(CK.glob("model-*.safetensors")):
            with safe_open(str(s), framework="pt") as f:
                for k in (k for k in f.keys()
                          if k.startswith(("vision.", "aligner.", "image_"))):
                    t = f.get_tensor(k)
                    self.w[k] = (t.view(torch.uint16).numpy()
                                 if t.dtype == torch.bfloat16 else t.numpy())

    def read(self, name, rows=None):
        return self.w[name]


tensors = prepare_vision(Src())
waddrs = {}
for name, arr in tensors.items():
    if name == "delims":
        continue
    t = d.malloc(max(np.ascontiguousarray(arr).nbytes, 256))
    d.h2d(t, np.ascontiguousarray(arr))
    waddrs[f"vit.{name}"] = t
SENT = np.float32(1234.5)
align = d.malloc(LLM * 4 * MAXLL)
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
vb = d.malloc(256)
patches = d.malloc(KPATCH * 4 * 9216)
cs = d.malloc(HDIM * 4 * 9216)
sn = d.malloc(HDIM * 4 * 9216)
w = dict(waddrs, **{"vit.align": align, "vit.vbase": vb, "vit.patches": patches,
                    "vit.cs": cs, "vit.sn": sn})


def build(n_h, n_w, blocks):
    n, nl = n_h * n_w, align_grid(n_h) * align_grid(n_w)
    npad = -(-n // 64) * 64
    g = Graph(d, f"r3_bip_{n_h}_{n_w}_{blocks}")
    wt: dict[str, object] = {}

    def weight(name, shape):
        if name not in wt:
            wt[name] = g.input(f"vit.{name}", shape, F32)
        return wt[name]

    def gemm(x, k, name, m, bias=None, out=None):
        y = out if out is not None else g.tensor((m, x.shape[1]), F32)
        ins = [x, weight(name, (k, m))]
        if bias is not None:
            ins.append(weight(f"{name}.b", (m,)))
        g.node("gemm", ins, [y], GEMM_NT)
        return y

    def norm(t, name):
        y = g.tensor((DIM, t.shape[1]), F32)
        g.node("rg_ml4_norm_f32", [t, weight(name, (DIM,)), weight("norm", (DIM,))],
               [y], struct.pack("fi", EPS, 0))
        return y

    patches_ = g.input("vit.patches", (KPATCH, npad), F32)
    cs_, sn_ = g.input("vit.cs", (HDIM, npad), F32), g.input("vit.sn", (HDIM, npad), F32)
    align_ = g.input("vit.align", (LLM, MAXLL), F32)
    x = gemm(patches_, KPATCH, "wpe", DIM, "wpe")
    heads = (HDIM, npad, HEADS, 1)
    for i in range(blocks):
        p = f"b{i}."
        h = norm(x, p + "n1")
        qkv = gemm(h, DIM, p + "wqkv", 3 * DIM, f"{p}wqkv")
        q, k, v = (g.tensor(heads, BF16) for _ in range(3))
        tq, tk, tv = (g.tensor((128, npad * HEADS // 2), BF16) for _ in range(3))
        g.node("rg_vit_rope3_f32", [qkv, cs_, sn_], [tq], struct.pack("ii", 0, npad // 2))
        g.node("rg_vit_rope3_f32", [qkv, cs_, sn_], [tk], struct.pack("ii", DIM, npad // 2))
        g.node("rg_vit_vqkv_f32", [qkv], [tv], struct.pack("i", npad // 2))
        for src, dst in ((tq, q), (tk, k), (tv, v)):
            g.node("reshape", [src], [dst])
        o4 = g.tensor((HDIM, npad, HEADS, 1), F32)
        mx, li = g.tensor((1, npad, HEADS, 1), F32), g.tensor((1, npad, HEADS, 1), I32)
        mask = g.tensor((npad, npad, 1, 1), BF16)
        if npad == 64:
            m2 = g.tensor((128, npad // 2), BF16)
            g.node("rg_vit_smask64_f32", [], [m2], struct.pack("i", n))
            g.node("reshape", [m2], [mask])
        else:
            g.node("rg_vit_smask_f32", [], [mask], struct.pack("i", n))
        g.node("sdpa_recomp_fwd_bf16", [q, k, v, mask], [o4, mx, li], V.sdpa_stats())
        o3 = g.tensor((HDIM, npad, HEADS), F32)
        g.node("reshape", [o4], [o3])
        c4 = g.tensor((DIM, npad, HEADS), F32)
        g.node("batch_gemm", [o3, weight(p + "wo4", (HDIM, DIM, HEADS))], [c4], GEMM_NT)
        att = g.tensor((DIM, npad), F32)
        g.node("rg_vit_hsum_f32", [c4, weight(p + "wo.b", (DIM,))], [att],
               struct.pack("ii", HEADS, npad))
        x1 = g.tensor((DIM, npad), F32)
        g.node("rg_add_rms_f32", [x, att, weight(p + "n1", (DIM,))],
               [x1, g.tensor((DIM, npad), BF16)], struct.pack("fi", EPS, 1))
        mlp = gemm(norm(x1, p + "n2"), DIM, p + "w1", 2 * INTER)
        u = g.tensor((INTER, npad), F32)
        g.node("rg_vit_swiglu32_f32", [mlp], [u], struct.pack("i", INTER))
        mlp_out = gemm(u, INTER, p + "w2", DIM)
        x = g.tensor((DIM, npad), F32)
        g.node("rg_add_rms_f32", [x1, mlp_out, weight(p + "n1", (DIM,))],
               [x, g.tensor((DIM, npad), BF16)], struct.pack("fi", EPS, 1))
    h = norm(x, "norm")
    merged = g.tensor((9 * DIM, nl), F32)
    g.node("rg_vit_unfold_f32", [h], [merged], struct.pack("iii", n_h, n_w, align_grid(n_w)))
    a = gemm(merged, 9 * DIM, "al.w1", LLM, "al.w1")
    a1 = g.tensor((LLM, nl), F32)
    g.node("rg_vit_gelu_f32", [a], [a1])
    a2 = g.tensor((LLM, nl), F32)
    g.node("gemm", [a1, weight("al.w2", (LLM, LLM)), weight("al.w2.b", (LLM,))],
           [a2], GEMM_NT)
    vbase = g.input("vit.vbase", (1,), I32)
    g.node("rg_vit_copy_f32", [a2, vbase], [align_], struct.pack("i", nl))
    return g, nl


tab69 = cos_sin(6, 9)
cbuf = np.ones((64, HDIM), np.float32)
sbuf = np.zeros((64, HDIM), np.float32)
cbuf[:54] = tab69[:54, :HDIM]
sbuf[:54] = tab69[:54, HDIM:]
pbuf = np.zeros((64, KPATCH), np.float32)
pbuf[:54] = np.random.default_rng(5).standard_normal((54, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)
d.sync()

for blocks in [int(x) for x in (sys.argv[1:] or [0, 1, 2, 4, 8, 16, BLOCKS])]:
    g, nl = build(6, 9, blocks)
    try:
        prog = recipes.compile(g)
    except Exception as e:  # noqa: BLE001
        print(f"blocks={blocks}: COMPILE FAILED {e}", flush=True)
        continue
    prog.bind_all({k: w[k] for k in prog.persistent})
    d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
    d.h2d(vb, np.array([6], np.int32))
    d.sync()
    prog.launch()
    d.sync()
    E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
    lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
    print(f"blocks={blocks}: {len(lost)} columns lost the sentinel first={lost[:6]} "
          f"last={lost[-3:] if lost else []}", flush=True)
    g.destroy()
    prog = None
