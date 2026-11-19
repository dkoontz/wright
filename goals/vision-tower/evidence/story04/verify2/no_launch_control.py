# Story 04 verify2 control: fresh process, compile + bind, NO launch.
# After memset, does the region stay zero? Does d2h alone disturb it?
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
from resin_models_gaudi.deepseek_v41 import vision as V  # noqa: E402
from resin_models_gaudi.deepseek_v41.vision import LLM, MAXLL  # noqa: E402
from resin_models_gaudi.synapse.graph import RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import open_device  # noqa: E402

d = open_device(0)
recipes = RecipeCache(d)
align = d.malloc(LLM * 4 * MAXLL)


def count(tag):
    E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
    nz = [j for j in range(MAXLL) if np.any(E[j] != 0)]
    print(f"{tag}: {len(nz)} nonzero columns first={nz[:6]} last={nz[-4:]}", flush=True)


count("fresh malloc (no memset)")
d.memset32(align, 0, LLM * MAXLL)
d.sync()
count("after memset")

vbase = d.malloc(256)
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402


class Src:  # the checkpoint's tensors; the DATA IS NEVER UPLOADED (fresh mallocs are zero)
    def __init__(self):
        self.w = {}
        for shard in sorted((Path.home() / "models/DeepSeek-V4.1-Flash").glob("model-*.safetensors")):
            with safe_open(str(shard), framework="pt") as f:
                for k in (k for k in f.keys()
                          if k.startswith(("vision.", "aligner.", "image_"))):
                    t = f.get_tensor(k)
                    self.w[k] = (t.view(torch.uint16).numpy()
                                 if t.dtype == torch.bfloat16 else t.numpy())

    def read(self, name, rows=None):
        return self.w[name]


tensors = V.prepare_vision(Src())
prog = recipes.compile(V.build_graph(d, 6, 9))  # every weight binds to a FRESH zero malloc
w = {}
for name, arr in tensors.items():
    if name == "delims":
        continue
    w[f"vit.{name}"] = d.malloc(max(int(np.ascontiguousarray(arr).nbytes), 256))
for extra in ("vit.patches", "vit.cs", "vit.sn"):
    w[extra] = d.malloc(V.KPATCH * 4 * 9216 if extra.endswith("patches") else V.HDIM * 4 * 9216)
prog.bind_all({k: (align if k == "vit.align" else (vbase if k == "vit.vbase" else w[k]))
               for k in prog.persistent})
count("after compile + bind, still no launch")
d.memset32(align, 0, LLM * MAXLL)
d.sync()
count("after memset #2")
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
nz = [j for j in range(MAXLL) if np.any(E[j] != 0)]
print(f"after ZERO-WEIGHTS launch: {len(nz)} nonzero columns first={nz[:6]} last={nz[-4:]}",
      flush=True)
const = [j for j in nz if float(E[j].max() - E[j].min()) == 0]
print(f"{len(const)} of them constant along rows", flush=True)
for j in nz[:6] + nz[-3:]:
    print(f"col {j}: rows0..2 = {[round(float(E[j][r]), 4) for r in range(3)]}", flush=True)
