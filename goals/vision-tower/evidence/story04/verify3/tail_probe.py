# Story 04 round 3, step 2: WHICH tower node writes the align region?
# Sentinel the region, launch a graph that does NOT contain the copy node at
# all: any lost column is that graph's own nodes writing align's memory.
# Tail variants, 6x9 shapes (n=54, npad=64, nl=6):
#   N0 wpe gemm            N1 + norm
#   N2 + unfold            N3 + al.w1 gemm + gelu
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from resin_models_gaudi.deepseek_v41.vision import (  # noqa: E402
    DIM,
    EPS,
    GEMM_NT,
    HDIM,
    KPATCH,
    LLM,
    MAXLL,
    align_grid,
    cos_sin,
    prepare_vision,
)
from resin_models_gaudi.synapse.graph import Graph, RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import F32, open_device  # noqa: E402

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
patches = d.malloc(KPATCH * 4 * 9216)
cs = d.malloc(HDIM * 4 * 9216)
sn = d.malloc(HDIM * 4 * 9216)
vb = d.malloc(256)
w = dict(waddrs, **{"vit.align": align, "vit.vbase": vb, "vit.patches": patches,
                    "vit.cs": cs, "vit.sn": sn})
tab = cos_sin(6, 9)
cbuf = np.ones((64, HDIM), np.float32)
sbuf = np.zeros((64, HDIM), np.float32)
cbuf[:54] = tab[:54, :HDIM]
sbuf[:54] = tab[:54, HDIM:]
pbuf = np.zeros((64, KPATCH), np.float32)
pbuf[:54] = np.random.default_rng(5).standard_normal((54, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)
d.sync()

N_H, N_W = 6, 9
n, nl = 54, align_grid(N_H) * align_grid(N_W)


def tail(upto):
    """upto: wpe | norm | unfold | aligner"""
    g = Graph(d, f"r3_tail_{upto}")
    wt: dict[str, object] = {}

    def weight(name, shape):
        if name not in wt:
            wt[name] = g.input(f"vit.{name}", shape, F32)
        return wt[name]

    patches_ = g.input("vit.patches", (KPATCH, 64), F32)
    g.input("vit.align", (LLM, MAXLL), F32)  # bound, no node touches it
    x = g.tensor((DIM, 64), F32)
    g.node("gemm", [patches_, weight("wpe", (KPATCH, DIM)), weight("wpe.b", (DIM,))],
           [x], GEMM_NT)
    if upto == "wpe":
        return g
    h = g.tensor((DIM, 64), F32)
    g.node("rg_ml4_norm_f32", [x, weight("norm", (DIM,)), weight("norm", (DIM,))],
           [h], struct.pack("fi", EPS, 0))
    if upto == "norm":
        return g
    merged = g.tensor((9 * DIM, nl), F32)
    g.node("rg_vit_unfold_f32", [h], [merged], struct.pack("iii", N_H, N_W, align_grid(N_W)))
    if upto == "unfold":
        return g
    a = g.tensor((LLM, nl), F32)
    g.node("gemm", [merged, weight("al.w1", (9 * DIM, LLM)), weight("al.w1.b", (LLM,))],
           [a], GEMM_NT)
    a1 = g.tensor((LLM, nl), F32)
    g.node("rg_vit_gelu_f32", [a], [a1])
    return g


for upto in sys.argv[1:] or ["wpe", "norm", "unfold", "aligner"]:
    g = tail(upto)
    try:
        prog = recipes.compile(g)
    except Exception as e:  # noqa: BLE001
        print(f"{upto}: COMPILE FAILED {e}", flush=True)
        continue
    prog.bind_all({k: w[k] for k in prog.persistent})
    d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
    d.sync()
    prog.launch()
    d.sync()
    E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
    lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
    print(f"{upto}: {len(lost)} columns lost, first={lost[:8]} last={lost[-3:]}", flush=True)
    g.destroy()
