# Story 04 round 3, step 4: bare copy graph — WHO writes columns 0..5?
# One graph: a1in (persistent input) -> rg_vit_copy_f32(align), base 6.
# Print addresses (aliasing?), the kernel's own stop, and the lost columns'
# values (a1's 0.1? the sentinel's neighbour? a2-like data?).
import struct
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
from resin_models_gaudi.deepseek_v41.vision import LLM, MAXLL  # noqa: E402
from resin_models_gaudi.synapse.graph import Graph, RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import F32, I32, open_device  # noqa: E402

d = open_device(0)
recipes = RecipeCache(d)
SENT = np.float32(1234.5)
NL = 6
align = d.malloc(LLM * 4 * MAXLL)
a1 = d.malloc(LLM * NL * 4)
vb = d.malloc(256)
print(f"align={align:#x} a1={a1:#x} vb={vb:#x} align_bytes={LLM*4*MAXLL:#x}"
      f" align_end={align + LLM * 4 * MAXLL:#x}", flush=True)
g = Graph(d, "r3_bare2")
ia = g.input("a1in", (LLM, NL), F32)
ivb = g.input("vit.vbase", (1,), I32)
ial = g.input("vit.align", (LLM, MAXLL), F32)
g.node("rg_vit_copy_f32", [ia, ivb], [ial], struct.pack("i", NL))
prog = recipes.compile(g)
prog.bind_all({"a1in": a1, "vit.align": align, "vit.vbase": vb})
d.h2d(a1, np.full((NL, LLM), 0.1, np.float32).T.reshape(-1))
d.h2d(align, np.full(MAXLL * LLM, SENT, np.float32))
d.h2d(vb, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
lost = [j for j in range(MAXLL) if not np.all(E[j] == SENT)]
print(f"lost={len(lost)} cols {lost[:14]}", flush=True)
for j in lost[:8]:
    vals = [round(float(E[j][r]), 4) for r in range(3)]
    n_distinct = len(np.unique(E[j].astype(np.float32)))
    print(f"col {j:2d}: rows0..2={vals} distinct_values={n_distinct} "
          f"all_0.1? {bool(np.all(E[j] == 0.1))}", flush=True)
print("a1 col0 row0 (0.1):", float(d.d2h(a1, (4,), np.float32)[0]), flush=True)
vbv = d.d2h(vb, (1,), np.int32)
print("vbase now:", vbv, flush=True)
