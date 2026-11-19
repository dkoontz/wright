# Story 04 verify2: does the launch WORKSPACE alias the aligner region?
# rg_launch passes c->ws to synLaunch...Ext; Synapse may reuse that block for
# graph-tensor traffic. Print ws (rg_recipe_workspace cannot name the address,
# so read the pattern: allocate, compile, and see whether the region takes
# another recipe's intermediates). Direct test: malloc align AFTER compiling
# a big recipe, and launch the tower twice with a sentinel memset in between.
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


class Src:
    def __init__(self):
        self.w = {}
        for s in sorted((Path.home() / "models/DeepSeek-V4.1-Flash").glob("model-*.safetensors")):
            with safe_open(str(s), framework="pt") as f:
                for k in (k for k in f.keys()
                          if k.startswith(("vision.", "aligner.", "image_"))):
                    t = f.get_tensor(k)
                    self.w[k] = (t.view(torch.uint16).numpy()
                                 if t.dtype == torch.bfloat16 else t.numpy())

    def read(self, name, rows=None):
        return self.w[name]


tensors = prepare_vision(Src())
# The ORDER matters: workspace grows during the FIRST compile; a later
# malloc cannot collide with it. The server's align malloc happens at model
# build, BEFORE any tower compile. Reproduce that order, then compare.
align = d.malloc(LLM * 4 * MAXLL)  # allocated BEFORE compile, like the server does
GUARD = d.malloc(128 * 1024 * 1024)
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
# NEW: a SECOND graph whose align is allocated AFTER its compile, so compile's
# internal memory plan comes first. If the trampler stops, the fix is the
# allocation order (or a re-bind of the section AFTER compile).
prog = recipes.compile(V.build_graph(d, 6, 9))
prog.bind_all({k: waddrs[k] for k in prog.persistent})
g3 = V.build_graph(d, 6, 9)
align2 = d.malloc(LLM * 4 * MAXLL)  # AFTER the first compile; before g3's compile
waddrs2 = dict(waddrs, **{"vit.align": align2})
prog3 = recipes.compile(g3)
prog3.bind_all({k: waddrs2[k] for k in prog3.persistent})
print(f"align={align:#x} guard={GUARD:#x} ws_size={d.lib.rg_recipe_workspace(prog.handle)}",
      flush=True)

tab = cos_sin(6, 9)
cbuf = np.ones((64, HDIM), np.float32)
sbuf = np.zeros((64, HDIM), np.float32)
cbuf[:54], sbuf[:54] = tab[:, :HDIM], tab[:, HDIM:]
pbuf = np.zeros((64, KPATCH), np.float32)
pbuf[:54] = np.random.default_rng(5).standard_normal((54, KPATCH), dtype=np.float32)
d.h2d(cs, cbuf)
d.h2d(sn, sbuf)
d.h2d(patches, pbuf)

# sentinel: 1234.5 in the whole region, then ONE launch, then dump rows 0..1
# of columns 0..20 (row 0 is enough to see the shift)
sent = np.full((MAXLL, LLM), np.float32(1234.5))
d.h2d(align, sent.reshape(-1))
d.h2d(GUARD, np.full(4 * 1024 * 1024, np.float32(999.5)))  # first 16 MB of the guard
d.h2d(vbase, np.array([6], np.int32))
d.sync()
prog.launch()
d.sync()
E = d.d2h(align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
kept = [j for j in range(MAXLL) if float(E[j][0]) == 1234.5]
print(f"sentinel KEPT in {len(kept)} columns first={kept[:6]} last={kept[-4:]}", flush=True)
print("col0 r0", round(float(E[0][0]), 4), "col6 r0", round(float(E[6][0]), 4),
      "col406 r0", round(float(E[406][0]), 4), flush=True)
g = d.d2h(GUARD, (4 * 1024 * 1024,), np.float32)
ng = [k for k in range(0, 4 * 1024 * 1024, 64) if float(g[k]) != 999.5]
print(f"guard words disturbed (stride 64): {len(ng)}, first={ng[:4]} last={ng[-4:]}", flush=True)
# where is the trampled data relative to align? dump align's END vs a2-like vector
print("align last column nonzero row0:", round(float(E[1023][0]), 4), flush=True)
sent = np.full((MAXLL, LLM), np.float32(1234.5))
d.h2d(align2, sent.reshape(-1))
d.h2d(vbase, np.array([6], np.int32))
d.sync()
prog3.launch()
d.sync()
E = d.d2h(align2, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)
kept = [j for j in range(MAXLL) if float(E[j][0]) == 1234.5]
print(f"align allocated AFTER a compile: sentinel KEPT in {len(kept)} columns "
      f"first={kept[:6]} last={kept[-4:]}", flush=True)
