# Story 04 debug2 probe 3: is the (1,) i32 tensor the problem?
# Hand-built graphs that run rg_vit_copy directly: src (5120, 6) f32,
# vbase i32 of shape P, align (5120, MAXLL) output. If the copy respects the
# uploaded base when vbase is (128,) but not when it is (1,), the graph's
# (1,) declaration is the defect.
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
NL = 6
align = d.malloc(LLM * 4 * MAXLL)
src = d.malloc(LLM * 4 * NL)
sb = np.zeros((LLM, NL), np.float32)
sb[:, :] = np.arange(NL)[None, :] + 7.0  # row value 7..12 identifies the SOURCE
d.h2d(src, np.ascontiguousarray(sb.T).reshape(-1))


def trial(vbase_shape, base):
    vb = d.malloc(max(4 * vbase_shape[0], 256))
    g = Graph(d, f"witness_copy_{vbase_shape[0]}")
    isrc = g.input("wsrc", (LLM, NL), F32)
    ivb = g.input("wvbase", vbase_shape, I32)
    ial = g.input("valign", (LLM, MAXLL), F32)
    g.node("rg_vit_copy_f32", [isrc, ivb], [ial])
    prog = recipes.compile(g)
    prog.bind_all({"wsrc": src, "wvbase": vb, "valign": align})
    d.memset32(align, 0, LLM * MAXLL)
    d.h2d(vb, np.array([base] + [0] * (vbase_shape[0] - 1), np.int32))
    d.sync()
    prog.launch()
    d.sync()
    cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
    hit = [c for c in range(MAXLL) if abs(float(cols[c]) - 7.0) < 1e-6]
    print(f"vbase shape {vbase_shape} base {base}: {len(hit)} columns match the "
          f"source, first={hit[:4]} last={hit[-4:]}", flush=True)
    d.free(vb)


for shape, base in [((1,), 0), ((1,), 5), ((1,), 64), ((128,), 0), ((128,), 5), ((128,), 64)]:
    trial(shape, base)


def trial_double(vbase_shape, b1, b2):
    """The tower's real pattern: ONE program, launched twice, base uploaded again between."""
    vb = d.malloc(256)
    g = Graph(d, f"witness_copy2_{vbase_shape[0]}_{b1}_{b2}")
    isrc = g.input("wsrc", (LLM, NL), F32)
    ivb = g.input("wvbase", vbase_shape, I32)
    ial = g.input("valign", (LLM, MAXLL), F32)
    g.node("rg_vit_copy_f32", [isrc, ivb], [ial])
    prog = recipes.compile(g)
    prog.bind_all({"wsrc": src, "wvbase": vb, "valign": align})
    for base in (b1, b2):
        d.memset32(align, 0, LLM * MAXLL)
        d.h2d(vb, np.array([base], np.int32))
        d.sync()
        prog.launch()
        d.sync()
        cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
        hit = [c for c in range(MAXLL) if abs(float(cols[c]) - 7.0) < 1e-6]
        print(f"double-launch upload {base}: {len(hit)} cols, first={hit[:4]} last={hit[-4:]}",
              flush=True)


trial_double((1,), 0, 5)
trial_double((1,), 5, 64)
