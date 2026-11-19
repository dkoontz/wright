# Story 04 round 5 witness: with the tower graph NOT binding vit.align, does a LAUNCH still touch
# the region, or is the round-5 trampling in the runner-side d2d path?
# Stage 1: sentinel align, launch the 6x9 tower at base 6 WITHOUT the d2d, and see what is lost.
# Stage 2: with the graph-tensor a1 (the a1 GEMM output) instead of a persistent, same question.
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
w = dict(waddrs, **{"vit.align": align, "vit.abuf": abuf,
                    "vit.patches": patches, "vit.cs": cs, "vit.sn": sn})

tab = cos_sin(6, 9)


def load_inputs(seed):
    rng = np.random.default_rng(seed)
    cbuf = np.ones((64, HDIM), np.float32)
    sbuf = np.zeros((64, HDIM), np.float32)
    cbuf[:54] = tab[:54, :HDIM]
    sbuf[:54] = tab[:54, HDIM:]
    pbuf = np.zeros((64, KPATCH), np.float32)
    pbuf[:54] = rng.standard_normal((54, KPATCH), dtype=np.float32)
    d.h2d(cs, cbuf)
    d.h2d(sn, sbuf)
    d.h2d(patches, pbuf)
    d.sync()


def sentinel():
    d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
    d.sync()


def lost_cols():
    E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
    return E, [j for j in range(MAXLL) if not np.all(E[j] == SENT)]


prog = recipes.compile(V.build_graph(d, 6, 9))
prog.bind_all({k: w[k] for k in prog.persistent})
print("persistent:", sorted(k for k in prog.persistent if not k.startswith("vit.b")), flush=True)

sentinel()
load_inputs(22)
prog.launch()
d.sync()
E, lost = lost_cols()
print(f"stage 1 (no align bind, no d2d): lost={len(lost)} first={lost[:8]}", flush=True)

# stage 2: the SAME graph but a1 (the a1 GEMM's output) as a graph tensor again is already the
# design (a1 IS a graph tensor); instead test: does the d2d path write 0..5? do the exact
# two-launch runner sequence, reading align before/after each d2d.
sentinel()
load_inputs(11)
prog.launch()
d.sync()
d.d2d(align + 0 * LLM * 4, abuf, NL * LLM * 4)
d.sync()
E, lost = lost_cols()
print(f"stage 2a (launch 1 + d2d base 0): lost={len(lost)} first={lost[:8]}", flush=True)
l1 = E[0:NL].copy()
load_inputs(22)
prog.launch()
d.sync()
E, lost = lost_cols()
print(f"stage 2b (launch 2, BEFORE its d2d): lost={len(lost)} first={lost[:8]}", flush=True)
bad = [j for j in range(NL) if not np.array_equal(E[j], l1[j])]
print(f"  launch-1 rows before d2d 2: trampled={bad}", flush=True)
d.d2d(align + 6 * LLM * 4, abuf, NL * LLM * 4)
d.sync()
E, lost = lost_cols()
bad = [j for j in range(NL) if not np.array_equal(E[j], l1[j])]
print(f"stage 2c (after d2d 2): lost={len(lost)} first={lost[:8]}; launch-1 trampled={bad}",
      flush=True)
A = d.d2h(abuf, (V.ABUF_BYTES // 4,), np.float32).reshape(V.ABUF_COLS, LLM)
print(f"  abuf nonzero cols={int(np.count_nonzero(np.any(A != 0, axis=1)))},"
      f" align[6]==abuf[0]: {bool(np.allclose(E[6], A[0]))},"
      f" align[0]==abuf[0]: {bool(np.allclose(E[0], A[0]))}", flush=True)
