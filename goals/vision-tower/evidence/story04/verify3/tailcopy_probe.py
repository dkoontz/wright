# Story 04 round 3, step 3: the tail's nodes never touch the region without
# the copy node (tail_probe: 0 lost). WITH the copy, 49 are lost. So some
# node's write depends on the compile-time memory plan the copy joins. Here:
# the tail WITH the copy, minus one node at a time (6x9: n=54, npad=64,
# nl=6; base 6, so columns 6..11 are the copy's own legitimate write).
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
from resin_models_gaudi.synapse.runtime import F32, I32, open_device  # noqa: E402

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
nl = align_grid(N_H) * align_grid(N_W)


def tail_copy(keep):
    """keep: which tail nodes to build. wpe/norm/unfold/a1gemm/gelu/a2gemm."""
    g = Graph(d, f"r3_tc_{'_'.join(keep)}_{len(keep)}")
    wt: dict[str, object] = {}

    def weight(name, shape):
        if name not in wt:
            wt[name] = g.input(f"vit.{name}", shape, F32)
        return wt[name]

    def gemm(x, k, name, m, bias):
        y = g.tensor((m, x.shape[1]), F32)
        g.node("gemm", [x, weight(name, (k, m)), weight(f"{name}.b", (m,))], [y], GEMM_NT)
        return y

    patches_ = g.input("vit.patches", (KPATCH, 64), F32)
    align_ = g.input("vit.align", (LLM, MAXLL), F32)
    vbase = g.input("vit.vbase", (1,), I32)
    x = gemm(patches_, KPATCH, "wpe", DIM, "wpe")
    h = g.tensor((DIM, 64), F32)
    g.node("rg_ml4_norm_f32", [x, weight("norm", (DIM,)), weight("norm", (DIM,))],
           [h], struct.pack("fi", EPS, 0))
    if "unfold" in keep:
        merged = g.tensor((9 * DIM, nl), F32)
        g.node("rg_vit_unfold_f32", [h], [merged],
               struct.pack("iii", N_H, N_W, align_grid(N_W)))
        src, k = merged, 9 * DIM
    else:  # a same-shape (9*DIM, nl) stand-in: an INPUT, so the node graph differs
        merged = g.input("mergedin", (9 * DIM, nl), F32)
        src, k = merged, 9 * DIM
    if "a1gemm" in keep:
        a = gemm(src, k, "al.w1", LLM, "al.w1")
    else:
        a = g.input("a1in", (LLM, nl), F32)
    if "gelu" in keep:
        a1 = g.tensor((LLM, nl), F32)
        g.node("rg_vit_gelu_f32", [a], [a1])
    elif "a1gemm" in keep:
        a1 = a
    else:
        a1 = g.input("a1in", (LLM, nl), F32)
    a2 = gemm(a1, LLM, "al.w2", LLM, "al.w2") if "a2gemm" in keep else a1
    g.node("rg_vit_copy_f32", [a2, vbase], [align_], struct.pack("i", nl))
    return g, merged


FULL = ["unfold", "a1gemm", "gelu", "a2gemm"]
cases = [FULL[:3], FULL[:4], ["a1gemm", "a2gemm"], ["a1gemm", "gelu"]]
for keep in cases:
    g, merged = tail_copy(keep)
    try:
        prog = recipes.compile(g)
    except Exception as e:  # noqa: BLE001
        print(f"{'+'.join(keep) or 'bare'}: COMPILE FAILED {e}", flush=True)
        continue
    addrs = dict(w)
    if "mergedin" in prog.persistent:
        buf = d.malloc(9 * DIM * nl * 4)
        d.h2d(buf, np.full((nl, 9 * DIM), 0.1, np.float32).T.reshape(-1))
        addrs["mergedin"] = buf
    if "a1in" in prog.persistent:
        buf = d.malloc(LLM * nl * 4)
        d.h2d(buf, np.full((nl, LLM), 0.1, np.float32).T.reshape(-1))
        addrs["a1in"] = buf
    prog.bind_all({k: addrs[k] for k in prog.persistent})
    print(f"  (ws={d.lib.rg_recipe_workspace(prog.handle)} align={align:#x})", flush=True)
    d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
    d.h2d(vb, np.array([6], np.int32))
    d.sync()
    prog.launch()
    d.sync()
    E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
    lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
    extra = [j for j in lost if not 6 <= j < 12]
    print(f"{'+'.join(keep) or 'bare'}: {len(lost)} lost, {len(extra)} OUTSIDE the copy's"
          f" own 6..11 first={extra[:6]}", flush=True)
    g.destroy()
