# Story 04 round 3: find the second aligner-region writer. One card, no boot.
#
# A (the assertion that matters): after TWO stacked launches of the 6x9 tower
#   (base 0, then base 6), region columns [0, 6) still hold launch 1's values.
#   Procedure: run launch 1 clean, remember its rows, re-fill the region with
#   the sentinel, run launch 2, and see whether launch 2 wrote into 0..5.
# B: mini graphs with the tower's aligner-tail shapes, each ending in the
#   copy: B3 = gemm(a1, w2) -> a2 -> copy (a 2-node graph), B2 = gelu -> copy.
#   A trampled span says the node's write geometry is padded wide.
import json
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
waddrs = {}
for name, arr in tensors.items():
    if name == "delims":
        continue
    t = d.malloc(max(np.ascontiguousarray(arr).nbytes, 256))
    d.h2d(t, np.ascontiguousarray(arr))
    waddrs[f"vit.{name}"] = t

SENT = np.float32(1234.5)
vb = d.malloc(256)


def sentinel_region():
    a = d.malloc(LLM * 4 * MAXLL)
    d.h2d(a, np.full(MAXLL * LLM, SENT, np.float32))
    return a


def dump(a):
    return d.d2h(a, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)


def kept(a):
    E = dump(a)
    return [j for j in range(MAXLL) if np.all(E[j] == SENT)]


def set_base(x):
    d.h2d(vb, np.array([x], np.int32))
    d.sync()


NL = 6
print("stage A: two stacked launches of the 6x9 tower (nl=6)", flush=True)
align = sentinel_region()
patches = d.malloc(KPATCH * 4 * 9216)
cs = d.malloc(HDIM * 4 * 9216)
sn = d.malloc(HDIM * 4 * 9216)
w = dict(waddrs, **{"vit.align": align, "vit.vbase": vb, "vit.patches": patches,
                    "vit.cs": cs, "vit.sn": sn,
                    # story 04 round 4: the fixed tree's graph takes the GEMM staging buffer too
                    "vit.abuf": d.malloc(V.ABUF_BYTES)})
RMW = "--rmw" in sys.argv


def graph_for(rmw):
    g = V.build_graph(d, 6, 9)
    if rmw:
        g.section_rmw(next(t for t in g.tensors.values() if t.name == "vit.align"))
    return g


prog = recipes.compile(graph_for(RMW))
prog.bind_all({k: w[k] for k in prog.persistent})
tab = cos_sin(6, 9)


def inputs(seed):
    cbuf = np.ones((64, HDIM), np.float32)
    sbuf = np.zeros((64, HDIM), np.float32)
    cbuf[:54] = tab[:54, :HDIM]
    sbuf[:54] = tab[:54, HDIM:]
    pbuf = np.zeros((64, KPATCH), np.float32)
    pbuf[:54] = np.random.default_rng(seed).standard_normal((54, KPATCH), dtype=np.float32)
    d.h2d(cs, cbuf)
    d.h2d(sn, sbuf)
    d.h2d(patches, pbuf)
    d.sync()


# one sentinel fill, then the two launches a two-image request makes
inputs(11)
set_base(0)
prog.launch()
d.sync()
launch1 = dump(align)[0:NL].copy()  # launch 1's rows, where its copy put them
inputs(22)
set_base(6)
prog.launch()
d.sync()
E = dump(align)
trampled = [j for j in range(NL) if not np.array_equal(E[j], launch1[j])]
k2 = kept(align)
print(f"  A: columns 0..5 after launch 2: {len(trampled)} trampled {trampled}; sentinel"
      f" kept in {len(k2)} cols first={k2[:6]}", flush=True)
json.dump([[[float(x) for x in launch1[j][:5]] for j in range(NL)],
           [[float(x) for x in E[j][:5]] for j in range(NL)],
           [[float(x) for x in E[6+j][:5]] for j in range(NL)]],
          open("/tmp/stageA.json", "w"))
print("  launched col0 vs col0 of: launch1 / align[0] / align[6] =",
      all(np.allclose(E[0], launch1[j]) for j in [0]), flush=True)

# ------------------------------------------------------------------ stage B
a1buf = d.malloc(LLM * 64 * 4)
d.h2d(a1buf, np.ascontiguousarray(np.full((LLM, 64), 0.5, np.float32)).T.reshape(-1))
d.sync()

g = Graph(d, "r3_gemm_copy")
ia1 = g.input("a1in", (LLM, 64), F32)
iw2 = g.input("vit.al.w2", (LLM, LLM), F32)
ib2 = g.input("vit.al.w2.b", (LLM,), F32)
ia2 = g.tensor((LLM, 64), F32)
g.node("gemm", [ia1, iw2, ib2], [ia2], V.GEMM_NT)
ivb = g.input("vit.vbase", (1,), I32)
ial = g.input("vit.align", (LLM, MAXLL), F32)
g.node("rg_vit_copy_f32", [ia2, ivb], [ial], struct.pack("i", NL))
p = recipes.compile(g)
a = sentinel_region()
p.bind_all({"a1in": a1buf, "vit.align": a, "vit.vbase": vb,
            "vit.al.w2": waddrs["vit.al.w2"], "vit.al.w2.b": waddrs["vit.al.w2.b"]})
set_base(0)
p.launch()
d.sync()
k = kept(a)
print(f"  B3 gemm(64 cols)->copy(nl=6): sentinel kept in {len(k)} cols first={k[:6]}",
      flush=True)

g = Graph(d, "r3_gelu_copy")
ix = g.input("gin", (LLM, 64), F32)
iy = g.tensor((LLM, 64), F32)
g.node("rg_vit_gelu_f32", [ix], [iy])
ivb = g.input("vit.vbase", (1,), I32)
ial = g.input("vit.align", (LLM, MAXLL), F32)
g.node("rg_vit_copy_f32", [iy, ivb], [ial], struct.pack("i", NL))
p = recipes.compile(g)
a = sentinel_region()
p.bind_all({"gin": a1buf, "vit.align": a, "vit.vbase": vb})
set_base(0)
p.launch()
d.sync()
k = kept(a)
print(f"  B2 gelu(64 cols)->copy(nl=6): sentinel kept in {len(k)} cols first={k[:6]}",
      flush=True)
