# Story 04 debug2 probe 4: is the tower copy's index space the defect?
# Hypothesis: geom_vit_copy computes cells from input 0's maxSizes[1], and
# for the tower's src (an intermediate GEMM output) Synapse reports a PADDED
# maxSizes[1], so the copy runs far more cells than nl and overwrites the
# whole region every launch (a store past the tensor's dim wraps). The base
# may reach fine and still everything breaks.
# Test: the tower graph with the last GEMM replaced by a bound input of the
# SAME declared shape (LLM, nl). If the copy then writes exactly nl columns
# at the uploaded base, the intermediate tensor's geometry is the defect.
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
    HDIM,
    KPATCH,
    LLM,
    MAXLL,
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
align = d.malloc(LLM * 4 * MAXLL)
vbase = d.malloc(256)
patches = d.malloc(KPATCH * 4 * 9216)
cs = d.malloc(HDIM * 4 * 9216)
sn = d.malloc(HDIM * 4 * 9216)
waddrs = {"vit.align": align, "vit.vbase": vbase, "vit.patches": patches,
          "vit.cs": cs, "vit.sn": sn}
for name, arr in tensors.items():
    if name == "delims":
        continue
    t = d.malloc(max(np.ascontiguousarray(arr).nbytes, 256))
    d.h2d(t, np.ascontiguousarray(arr))
    waddrs[f"vit.{name}"] = t

N_H, N_W = 6, 9
n, nl = N_H * N_W, V.align_grid(N_H) * V.align_grid(N_W)

# --- graph 1: the real tower (copy reads the intermediate a2) -------------
g1 = V.build_graph(d, N_H, N_W)
prog1 = recipes.compile(g1)
prog1.bind_all({k: waddrs[k] for k in prog1.persistent})

# --- graph 2: identical, but the copy reads a bound INPUT (LLM, nl) -------
# Cheap clone: same tower, final gemm kept, but the copy node gets a SECOND
# src path we do not need. Simplest correct clone: copy the tail by hand.


npad = -(-n // 64) * 64
g2 = Graph(d, "witness_tower_a2input")
w: dict[str, object] = {}


def weight(name, shape):
    if name not in w:
        w[name] = g2.input(f"vit.{name}", shape, F32)
    return w[name]


a2 = g2.input("a2in", (LLM, nl), F32)  # <-- the ONLY change from vision.py
ialign = g2.input("vit.align", (LLM, MAXLL), F32)
ivbase = g2.input("vit.vbase", (1,), I32)
g2.node("rg_vit_copy_f32", [a2, ivbase], [ialign])
prog2 = recipes.compile(g2)
a2buf = d.malloc(LLM * 4 * nl)
ab = np.zeros((LLM, nl), np.float32)
ab[:, :] = 3.5
d.h2d(a2buf, np.ascontiguousarray(ab.T).reshape(-1))
prog2.bind_all({k: (a2buf if k == "a2in" else waddrs[k]) for k in prog2.persistent})


def region_written():
    cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
    nz = [c for c in range(MAXLL) if abs(float(cols[c])) > 1e-12]
    return nz


pat = ((np.arange(MAXLL, dtype=np.float64) + 1) / 1000.0).astype(np.float32)


def reset_region():
    d.h2d(align, np.tile(pat[:, None], (1, LLM)).reshape(-1))


npad_ = npad
tab = cos_sin(N_H, N_W)
cbuf = np.ones((npad_, HDIM), np.float32)
sbuf = np.zeros((npad_, HDIM), np.float32)
cbuf[:n], sbuf[:n] = tab[:, :HDIM], tab[:, HDIM:]
pbuf = np.zeros((npad_, KPATCH), np.float32)
pbuf[:n] = np.random.default_rng(5).standard_normal((n, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)

print(f"n={n} nl={nl}; a correct launch writes {nl} columns at [base, base+{nl})",
      flush=True)
for base in (0, 6, 64):
    d.memset32(align, 0, LLM * MAXLL)
    d.h2d(vbase, np.array([base], np.int32))
    d.sync()
    prog1.launch()
    d.sync()
    nz = region_written()
    print(f"tower (intermediate src) base {base}: {len(nz)} nonzero columns, "
          f"first={nz[:4]} last={nz[-4:]}", flush=True)

# --- graph 3: two nodes: gemm -> copy. The minimal "intermediate src". ----
K, N3 = 128, 64  # gemm wants whole blocks; the copy then covers 64 rows
nl3 = N3
g3 = Graph(d, "witness_gemm_copy")
ix = g3.input("gin", (K, N3), F32)
iwt = g3.tensor((K, LLM), F32, "gw")
iy = g3.tensor((LLM, N3), F32)
g3.node("gemm", [ix, iwt], [iy], V.GEMM_NT)
ivb = g3.input("vit.vbase", (1,), I32)
ial = g3.input("vit.align", (LLM, MAXLL), F32)
g3.node("rg_vit_copy_f32", [iy, ivb], [ial])
prog3 = recipes.compile(g3)
wt = d.malloc(K * LLM * 4)
wv = np.zeros((K, LLM), np.float32)
wv[0, :] = 3.5  # row value 3.5
d.h2d(wt, np.ascontiguousarray(wv.T).reshape(-1))
xin = d.malloc(K * N3 * 4)
xv = np.zeros((K, N3), np.float32)
xv[0, :] = 1.0
d.h2d(xin, np.ascontiguousarray(xv.T).reshape(-1))
prog3.bind_all({"gin": xin, "vit.align": align, "vit.vbase": vbase})
for base in (0, 6):
    d.memset32(align, 0, LLM * MAXLL)
    d.h2d(vbase, np.array([base], np.int32))
    d.sync()
    prog3.launch()
    d.sync()
    nz = region_written()
    print(f"gemm->copy (intermediate src, 2 nodes) base {base} (expect {nl3} at base): {len(nz)} nonzero, "
          f"first={nz[:4]} last={nz[-4:]}", flush=True)
for base in (0, 6, 64):
    d.memset32(align, 0, LLM * MAXLL)
    d.h2d(vbase, np.array([base], np.int32))
    d.sync()
    prog2.launch()
    d.sync()
    nz = region_written()
    print(f"clone (bound-input src) base {base}: {len(nz)} columns at 3.5, "
          f"first={nz[:4]} last={nz[-4:]}", flush=True)
