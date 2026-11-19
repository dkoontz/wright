# Story 04 round 3, step 7: a2 as a BOUND (persistent) output.
# gemm(a1in, w2) -> a2buf (persistent), copy(a2buf -> align, base 6).
# If align 0..5 stays sentinel, the GEMM writes where it is bound and the
# trampling elsewhere is a planning artifact of graph-tensor a2.
# If align 0..5 STILL takes a2's values, the GEMM writes both its bind and
# align (double write / address mix-up).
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
    GEMM_NT,
    LLM,
    MAXLL,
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
NL = 6
align = d.malloc(LLM * 4 * MAXLL)
a1buf = d.malloc(LLM * NL * 4)
a2buf = d.malloc(LLM * NL * 4)
vb = d.malloc(256)
mbuf = d.malloc(9 * 1024 * NL * 4)
g = Graph(d, "r3_a2bound2")
ia1 = g.input("a1in", (LLM, NL), F32)
iw1 = g.input("vit.al.w1", (9 * 1024, LLM), F32)
ib1 = g.input("vit.al.w1.b", (LLM,), F32)
iw2 = g.input("vit.al.w2", (LLM, LLM), F32)
ib2 = g.input("vit.al.w2.b", (LLM,), F32)
m = g.input("mergedin", (9 * 1024, NL), F32)
a = g.tensor((LLM, NL), F32)
g.node("gemm", [m, iw1, ib1], [a], GEMM_NT)  # chain: graph tensor -> graph tensor
a2 = g.input("a2buf", (LLM, NL), F32)  # persistent output
g.node("gemm", [a, iw2, ib2], [a2], GEMM_NT)
ivb = g.input("vit.vbase", (1,), I32)
ial = g.input("vit.align", (LLM, MAXLL), F32)
g.node("rg_vit_copy_f32", [a2, ivb], [ial], struct.pack("i", NL))
prog = recipes.compile(g)
prog.bind_all({"a1in": a1buf, "a2buf": a2buf, "vit.align": align, "vit.vbase": vb,
               "mergedin": mbuf,
               "vit.al.w2": waddrs["vit.al.w2"], "vit.al.w2.b": waddrs["vit.al.w2.b"],
               "vit.al.w1": waddrs["vit.al.w1"], "vit.al.w1.b": waddrs["vit.al.w1.b"]})
d.h2d(a1buf, np.full((NL, LLM), 0.1, np.float32).T.reshape(-1))
d.h2d(mbuf, np.full((NL, 9 * 1024), 0.1, np.float32).T.reshape(-1))
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
print(f"lost={len(lost)} {lost[:14]}", flush=True)
A2 = d.d2h(a2buf, (NL * LLM,), np.float32).reshape(NL, LLM)
print("a2buf row0 cols0..2:", [round(float(v), 5) for v in A2[0, :3]], flush=True)
print("align col6 rows0..2:", [round(float(E[6][r]), 5) for r in range(3)], flush=True)
print("workspace:", d.lib.rg_recipe_workspace(prog.handle), flush=True)
