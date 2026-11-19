# Story 04 verify2: with the param fix, one tower launch must write exactly
# nl region columns at the uploaded base. Region zeroed with memset32, so a
# nonzero column == a written column (no float-compare artifacts).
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
prog = recipes.compile(V.build_graph(d, N_H, N_W))
prog.bind_all({k: waddrs[k] for k in prog.persistent})
tab = cos_sin(N_H, N_W)
npad = 64
cbuf = np.ones((npad, HDIM), np.float32)
sbuf = np.zeros((npad, HDIM), np.float32)
cbuf[:n], sbuf[:n] = tab[:, :HDIM], tab[:, HDIM:]
pbuf = np.zeros((npad, KPATCH), np.float32)
pbuf[:n] = np.random.default_rng(5).standard_normal((n, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)

d.memset32(align, 0, LLM * MAXLL)
d.sync()
cc = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
nz = [c for c in range(MAXLL) if abs(float(cc[c])) > 0]
print(f"CONTROL memset only: {len(nz)} nonzero columns first={nz[:8]} last={nz[-4:]}",
      flush=True)
print(f"6x9: n={n} nl={nl}; expect exactly {nl} nonzero columns at [base, base+{nl})",
      flush=True)
for base in (0, 6, 64):
    d.memset32(align, 0, LLM * MAXLL)
    d.h2d(vbase, np.array([base], np.int32))
    d.sync()
    prog.launch()
    d.sync()
    cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)
    col0 = cols[:, 0]
    nz = [c for c in range(1000) if abs(float(col0[c])) > 0]
    ok = nz == list(range(base, base + nl))
    tele = [float(col0[c]) - 0.5 for c in range(1000, 1004)]
    if base == 6:
        print("col12 rows 0..7 :", [round(float(cols[r, 12]), 4) for r in range(8)], flush=True)
        print("col12 rows 100..107:", [round(float(cols[r, 12]), 4) for r in range(100, 108)], flush=True)
        print("col13 rows 0..7 :", [round(float(cols[r, 13]), 4) for r in range(8)], flush=True)
    print(f"base {base}: {len(nz)} nonzero columns (of 0..999) first={nz[:8]} "
          f"last={nz[-4:]} {'PASS' if ok else 'FAIL'}; "
          f"kernel sees base={tele[0]:.0f} nl={tele[1]:.0f} stop={tele[2]:.0f} "
          f"src_dim1={tele[3]:.0f}", flush=True)
