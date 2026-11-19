# Story 04 round 4 witness: after the abuf fix, WHERE does launch 2's data land?
# Stage A of acceptance_probe.py failed: columns 0..5 do not hold launch 1's rows after
# launch 2. This probe answers one question: does launch 2's final GEMM write vit.abuf
# (so a DIFFERENT node still tramples align 0..406), or does it write the front of align
# even while bound (so the bind is not honored)?
# Procedure: sentinel-fill align, zero abuf, launch at base 6, and compare align[0..5],
# align[6..11], and abuf's rows.
import struct  # noqa: F401  (kept for the copy param pattern)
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
NL = 6
align = d.malloc(LLM * 4 * MAXLL)
abuf = d.malloc(V.ABUF_BYTES)
patches = d.malloc(KPATCH * 4 * 9216)
cs = d.malloc(HDIM * 4 * 9216)
sn = d.malloc(HDIM * 4 * 9216)
vb = d.malloc(256)
w = dict(waddrs, **{"vit.align": align, "vit.abuf": abuf, "vit.vbase": vb,
                    "vit.patches": patches, "vit.cs": cs, "vit.sn": sn})
prog = recipes.compile(V.build_graph(d, 6, 9))
prog.bind_all({k: w[k] for k in prog.persistent})
tab = cos_sin(6, 9)
rng = np.random.default_rng(22)
cbuf = np.ones((64, HDIM), np.float32)
sbuf = np.zeros((64, HDIM), np.float32)
cbuf[:54] = tab[:54, :HDIM]
sbuf[:54] = tab[:54, HDIM:]
pbuf = np.zeros((64, KPATCH), np.float32)
pbuf[:54] = rng.standard_normal((54, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(abuf, np.zeros(V.ABUF_BYTES // 4, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
A = d.d2h(abuf, (V.ABUF_BYTES // 4,), np.float32).reshape(V.ABUF_COLS, LLM)
lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
print(f"align: lost={len(lost)} first={lost[:8]}", flush=True)
print("abuf rows0..2 cols0..2:", [[round(float(v), 5) for v in A[r, :3]] for r in range(3)],
      flush=True)
print("align[6] rows0..2:", [round(float(E[6][r]), 5) for r in range(3)], flush=True)
print("align[0] rows0..2:", [round(float(E[0][r]), 5) for r in range(3)], flush=True)
print("align[6]==abuf[0]:", bool(np.allclose(E[6], A[0])), flush=True)
print("align[0]==abuf[0]:", bool(np.allclose(E[0], A[0])), flush=True)
print("abuf nonzero cols:", int(np.count_nonzero(np.any(A != 0, axis=1))), flush=True)
