# Story 04 verify2: do the trampled columns (6..405) depend on THIS launch?
# Fresh process, weights uploaded, patches/cs/sn left ZERO (never uploaded),
# region memset to 0, ONE launch at base 0. A launch's own writes must be
# bias-only constants; compare the value sets of columns 0..5 (my copy) and
# 6+ (the trampler), and dump whether column 6 equals column 0 shifted.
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
    LLM,
    MAXLL,
    prepare_vision,
)
from resin_models_gaudi.synapse.graph import RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import open_device  # noqa: E402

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
patches = d.malloc(V.KPATCH * 4 * 9216)
cs = d.malloc(V.HDIM * 4 * 9216)
sn = d.malloc(V.HDIM * 4 * 9216)
waddrs = {"vit.align": align, "vit.vbase": vbase, "vit.patches": patches,
          "vit.cs": cs, "vit.sn": sn}
for name, arr in tensors.items():
    if name == "delims":
        continue
    t = d.malloc(max(np.ascontiguousarray(arr).nbytes, 256))
    d.h2d(t, np.ascontiguousarray(arr))
    waddrs[f"vit.{name}"] = t

prog = recipes.compile(V.build_graph(d, 6, 9))
prog.bind_all({k: waddrs[k] for k in prog.persistent})
d.memset32(align, 0, LLM * MAXLL)
d.memset32(patches, 0, V.KPATCH * 4 * 9216)  # zero input: launch = a fixed function of weights
d.memset32(vbase, 0, 64)  # base 0
d.sync()
prog.launch()
d.sync()
# device view of (LLM, MAXLL): element (row i, col j) sits at flat[i + LLM*j]
flat = d.d2h(align, (LLM * MAXLL,), np.float32)
np.save("/tmp/region_zero.npy", flat.reshape(MAXLL, LLM))  # [j, i] = column j, its rows
E = flat.reshape(MAXLL, LLM)
nz = [j for j in range(MAXLL) if np.any(E[j] != 0)]
const = [j for j in nz if float(E[j].max() - E[j].min()) == 0]
print(f"zero-input launch: {len(nz)} nonzero columns first={nz[:8]} last={nz[-4:]} "
      f"({len(const)} of them constant along rows)", flush=True)
for j in (0, 1, 5, 6, 7, 12, 400, 406, 600, 1023):
    print(f"col {j:4d}: rows0..3 = {[round(float(E[j][r]), 5) for r in range(4)]} "
          f"min={float(E[j].min()):.5f} max={float(E[j].max()):.5f}", flush=True)
print("col6 == col0?", np.array_equal(E[6], E[0]), "col12 == col6?",
      np.array_equal(E[12], E[6]), flush=True)

E = np.load("/tmp/region_zero.npy")
def col(j): return E[j]
print("col6==col7?", np.array_equal(col(6), col(7)), "col6==col12?", np.array_equal(col(6), col(12)), flush=True)
base = col(0)
for d in (6, 12, 242, 226, 248, 407):
    m = all(np.array_equal(col(j), col(j - d)) for j in range(d + 1, min(d + 40, 407)))
    print(f"period {d}: matches cols {d+1}..{min(d+40,406)}? {m}", flush=True)
# where does col0's vector appear in the trampled zone?
hits = [j for j in range(407) if np.array_equal(col(j), base)]
print("columns equal to col0's vector:", hits[:20], len(hits), flush=True)
