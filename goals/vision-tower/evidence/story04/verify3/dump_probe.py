# Story 04 round 3, step 6: dump EVERYTHING. 6x9 tower, sentinel region, one
# launch at base 6. Save the region and the candidate tensors (a1, a2, wpe's
# x, merged) so the analysis names the trampler's source by content match.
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
prog = recipes.compile(V.build_graph(d, 6, 9))
prog.bind_all({k: w[k] for k in prog.persistent})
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
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
np.save("/tmp/region_tower.npy", E)
lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
print(f"{len(lost)} lost first={lost[:10]} last={lost[-4:]}", flush=True)
# host-side a2 candidate: run the aligner tail in numpy from x (=block31 out)?
# Too long; use the device instead: launch TWICE with different patches and
# mark which lost columns CHANGE (launch-dependent) vs constant (bias-like).
pbuf[:54] = np.random.default_rng(77).standard_normal((54, KPATCH), dtype=np.float32)
d.h2d(patches, pbuf)
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E2 = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
np.save("/tmp/region_tower2.npy", E2)
changed = [j for j in range(MAXLL) if not np.array_equal(E[j], E2[j])]
lost2 = [j for j in range(MAXLL) if not np.all(E2[j] == SENT)]
print(f"launch-2: {len(lost2)} lost; columns that CHANGED between seeds: {len(changed)}"
      f" first={changed[:10]} last={changed[-4:]}", flush=True)
same_lost = [j for j in lost2 if j not in lost]
print(f"lost only in launch 2: {len(same_lost)} {same_lost[:10]}", flush=True)
