# Story 04 debug2 probe 2: is vit.vbase bound to the address the h2d writes?
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
from safetensors import safe_open  # noqa: E402

from resin_models_gaudi.deepseek_v41.vision import (  # noqa: E402
    HDIM,
    KPATCH,
    LLM,
    MAXLL,
    build_graph,
    cos_sin,
    prepare_vision,
)
from resin_models_gaudi.synapse.runtime import open_device  # noqa: E402

d = open_device(0)
from resin_models_gaudi.synapse.graph import RecipeCache  # noqa: E402

recipes = RecipeCache(d)
CK = Path.home() / "models/DeepSeek-V4.1-Flash"
import torch  # noqa: E402


class Src:
    def __init__(self):
        self.w = {}
        for s in sorted(CK.glob("model-*.safetensors")):
            with safe_open(str(s), framework="pt") as f:
                keys = [k for k in f.keys()
                        if k.startswith(("vision.", "aligner.", "image_"))]
                for k in keys:
                    t = f.get_tensor(k)
                    self.w[k] = (t.view(torch.uint16).numpy()
                                 if t.dtype == torch.bfloat16 else t.numpy())
        print("tensors:", len(self.w), flush=True)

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

print(f"alloc vbase={vbase:#x} align={align:#x}", flush=True)
one = np.array([64], np.int32)
d.h2d(vbase, one)
d.sync()
print("roundtrip after h2d([64]):", d.d2h(vbase, (1,), np.int32), flush=True)
print("read 8 words at vbase:", d.d2h(vbase, (8,), np.int32), flush=True)

prog = recipes.compile(build_graph(d, 6, 9))
want = sorted(prog.persistent)
print("persistent:", want, flush=True)
for k in want:
    print(f"  bind {k} -> {waddrs[k]:#x}", flush=True)
prog.bind_all({k: waddrs[k] for k in want})

# zero the region, upload base=64, launch, and see WHICH columns are nonzero
d.memset32(align, 0, LLM * MAXLL)
d.h2d(vbase, np.array([64], np.int32))
d.sync()
n = 54
npad = 64
tab = cos_sin(6, 9)
cbuf = np.ones((npad, HDIM), np.float32)
sbuf = np.zeros((npad, HDIM), np.float32)
cbuf[:n], sbuf[:n] = tab[:, :HDIM], tab[:, HDIM:]
pbuf = np.zeros((npad, KPATCH), np.float32)
pbuf[:n] = np.random.default_rng(9).standard_normal((n, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)
prog.launch()
d.sync()
cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
nz = [c for c in range(MAXLL) if abs(float(cols[c])) > 1e-12]
print(f"nonzero columns: {len(nz)}, first={nz[:5]}, last={nz[-5:]}", flush=True)
print("vbase read again after launch:", d.d2h(vbase, (1,), np.int32), flush=True)

# also dump the first launch's pattern: base=1
d.memset32(align, 0, LLM * MAXLL)
d.h2d(vbase, np.array([1], np.int32))
d.sync()
prog.launch()
d.sync()
cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
nz = [c for c in range(MAXLL) if abs(float(cols[c])) > 1e-12]
print(f"base=1 run -> nonzero columns: {len(nz)}, first={nz[:8]}", flush=True)
