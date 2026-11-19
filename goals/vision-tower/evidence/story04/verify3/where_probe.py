# Story 04 round 3, step 8: WHERE do the trampled columns live?
# Sentinel the region; record every malloc's address/size after compiling;
# test the theory that a LATER small allocation (or Synapse's internal block)
# sits inside align's 21 MB and takes the writes. Also check whether align is
# actually 21 MB apart from the next allocation, and the column range vs the
# size of each later allocation.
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


allocs = []


def mal(nbytes):
    a = d.malloc(max(int(nbytes), 256))
    allocs.append((a, max(int(nbytes), 256)))
    return a


tensors = prepare_vision(Src())
waddrs = {f"vit.{name}": mal(np.ascontiguousarray(arr).nbytes)
          for name, arr in tensors.items() if name != "delims"}
for name, arr in tensors.items():
    if name == "delims":
        continue
    d.h2d(waddrs[f"vit.{name}"], np.ascontiguousarray(arr))

align = d.malloc(LLM * 4 * MAXLL)  # the region FIRST, like the model builds it
allocs.append((align, LLM * 4 * MAXLL))
patches = d.malloc(KPATCH * 4 * 9216)
cs = d.malloc(HDIM * 4 * 9216)
sn = d.malloc(HDIM * 4 * 9216)
vb = d.malloc(256)
for a in (patches, cs, sn, vb):
    allocs.append((a, 0))
w = dict(waddrs, **{"vit.align": align, "vit.vbase": vb, "vit.patches": patches,
                    "vit.cs": cs, "vit.sn": sn})
if "--dummy" in sys.argv:
    g = V.build_graph(d, 6, 9)
    dummy = g.tensor((64, 64), 0, "dummy_p", persistent=True)  # FIRST persistent? no: LAST
    w["dummy_p"] = d.malloc(64 * 64 * 4)
    prog = recipes.compile(g)
elif "--late" in sys.argv:
    for a, n in allocs:  # free everything, then allocate align AFTER the compile
        d.free(a) if a != align else None
    raise SystemExit("late mode needs restructure; skipped")
else:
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
SENT = np.float32(1234.5)
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
print(f"lost={len(lost)} first={lost[:4]} last={lost[-4:]}", flush=True)
span_lo, span_hi = (lost[0], lost[-1]) if lost else (0, 0)
print(f"trampled span: {span_lo*LLM*4}..{(span_hi+1)*LLM*4-1} bytes"
      f"  ({(span_hi+1-span_lo)*LLM*4/1e6:.2f} MB)", flush=True)
print("align =", f"{align:#x}", f".. {align + LLM*4*MAXLL:#x}", flush=True)
near = sorted(a for a, _ in allocs if abs(int(a) - int(align)) < (1 << 30))
print("allocations in ascending order near align:",
      [f"{a:#x}:{n}" for a, n in allocs if min(int(align), int(a)) - 1 << 28 <= max(int(align), int(a)) >> 28 <= 0 or True][:1], flush=True)
rows = sorted(allocs, key=lambda t: int(t[0]))
for i, (a, n) in enumerate(rows):
    if int(a) - int(align) > -(1 << 28) and int(a) - int(align) < (1 << 28):
        gap = int(a) - int(align)
        print(f"  {a:#x} size {n}  (align + {gap} = column {gap // (LLM*4)})"
              if 0 <= gap < LLM * 4 * MAXLL else f"  {a:#x} size {n}  gap {gap}", flush=True)
