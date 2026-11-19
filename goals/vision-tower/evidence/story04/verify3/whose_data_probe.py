# Story 04 round 3, step 5: name the writer by its DATA.
# Graph: a1in (persistent, 0.1 constant) -> al.w1 gemm -> gelu -> al.w2 gemm
# -> copy(align, base 6). If align columns 0..5 hold a2's computed values
# (a2 = 0.1 * colsum(w2) + w2.b, a per-row constant), then the a2 GEMM wrote
# align's memory: a graph tensor's planned memory overlaps the persistent
# align region.
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from resin_models_gaudi.deepseek_v41.vision import GEMM_NT, LLM, MAXLL  # noqa: E402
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


from resin_models_gaudi.deepseek_v41.vision import prepare_vision  # noqa: E402

tensors = prepare_vision(Src())
waddrs = {}
for name, arr in tensors.items():
    if name == "delims":
        continue
    t = d.malloc(max(np.ascontiguousarray(arr).nbytes, 256))
    d.h2d(t, np.ascontiguousarray(arr))
    waddrs[f"vit.{name}"] = t

# host-side a2 for a constant 0.1 a1: a2[r, c] = 0.1 * sum_k w2[k, r] + b2[r]
w2 = np.ascontiguousarray(tensors["al.w2"])  # (LLM, LLM)? prepare_vision keeps (M, K)
b2 = tensors["al.w2.b"]
a2_row = 0.1 * w2.sum(axis=1) + b2  # per-row constant, if a1 is all 0.1
print("expected a2 row values (first 3):", [round(float(v), 5) for v in a2_row[:3]],
      flush=True)

SENT = np.float32(1234.5)
NL = 6
align = d.malloc(LLM * 4 * MAXLL)
a1buf = d.malloc(LLM * NL * 4)
vb = d.malloc(256)
g = Graph(d, "r3_writer")
ia1 = g.input("a1in", (LLM, NL), F32)
iw2 = g.input("vit.al.w2", (LLM, LLM), F32)
ib2 = g.input("vit.al.w2.b", (LLM,), F32)
a2 = g.tensor((LLM, NL), F32)
g.node("gemm", [ia1, iw2, ib2], [a2], GEMM_NT)
ivb = g.input("vit.vbase", (1,), I32)
ial = g.input("vit.align", (LLM, MAXLL), F32)
g.node("rg_vit_copy_f32", [a2, ivb], [ial], struct.pack("i", NL))
prog = recipes.compile(g)
prog.bind_all({"a1in": a1buf, "vit.align": align, "vit.vbase": vb,
               "vit.al.w2": waddrs["vit.al.w2"], "vit.al.w2.b": waddrs["vit.al.w2.b"]})
d.h2d(a1buf, np.full((NL, LLM), 0.1, np.float32).T.reshape(-1))
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
print(f"lost={len(lost)} cols {lost[:14]}", flush=True)


def is_a2(vec):
    v = vec.astype(np.float32)
    return bool(np.allclose(v, a2_row.astype(np.float32), rtol=2e-2, atol=2e-3))


for j in lost[:8]:
    print(f"col {j:2d}: rows0..2={[round(float(E[j][r]), 5) for r in range(3)]} "
          f"== a2's row values? {is_a2(E[j])}", flush=True)
print("workspace bytes:", d.lib.rg_recipe_workspace(prog.handle),
      "6 columns =", LLM * NL * 4, flush=True)
