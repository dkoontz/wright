# Story 04 round 5 acceptance probe (one card, no boot): the tower graph no longer binds
# vit.align at all; VisionTower.forward stages abuf into the region with d2d after the launch.
#
# The assertion: after TWO stacked launches of the 6x9 tower through VisionTower.forward
# (launch 1 at base 0, launch 2 at base 6), region columns [0, 6) still hold launch 1's rows.
# The probe drives forward() itself, since the region copy is runner-side code now.
import sys
from pathlib import Path

import numpy as np

REPO = Path.home() / "inference/wright-vision/ds4.1/repo"
sys.path.insert(0, str(REPO / "models/gaudi"))
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
from safetensors import safe_open  # noqa: E402

from resin_models_gaudi.deepseek_v41.vision import (  # noqa: E402
    KPATCH,
    LLM,
    MAXLL,
    VisionTower,
)
from resin_models_gaudi.synapse.graph import RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import open_device  # noqa: E402

d = open_device(0)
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


class StubModel:
    """What VisionTower needs of a loaded model: a device, a recipe cache, a names dict."""

    def __init__(self):
        self.device = d
        self.recipes = RecipeCache(d)
        self.w = {}
        self._allocs = []
        from resin_models_gaudi.deepseek_v41.vision import prepare_vision

        for name, arr in prepare_vision(Src()).items():
            if name == "delims":
                continue
            t = d.malloc(max(np.ascontiguousarray(arr).nbytes, 256))
            d.h2d(t, np.ascontiguousarray(arr))
            self.w[f"vit.{name}"] = t

    def _malloc(self, nbytes: int) -> int:
        a = d.malloc(nbytes)
        self._allocs.append(a)
        return a

    def log(self, msg: str) -> None:
        print(f"  [{msg}]", flush=True)


class StubImage:
    def __init__(self, seed: int):
        self.n_vit_h, self.n_vit_w, self.start = 6, 9, 0
        self.patches = np.random.default_rng(seed).standard_normal(
            (54, KPATCH), dtype=np.float32
        )


SENT = np.float32(1234.5)
NL = 6  # align_grid(6) * align_grid(9) = 2 * 3
model = StubModel()
tower = VisionTower(model)


def sentinel():
    d.h2d(tower.align, np.full(MAXLL * LLM, SENT, np.float32))
    d.sync()


def dump():
    return d.d2h(tower.align, (LLM * MAXLL,), np.float32).reshape(MAXLL, LLM)


sentinel()
tower.forward(StubImage(11), 0)
l1 = dump()
left = [j for j in range(NL) if np.all(l1[j] == SENT)]
print(f"launch 1 wrote rows 0..5: sentinel left in {len(left)} of them", flush=True)
launch1 = l1[0:NL].copy()
# NO refill here: a second sentinel fill would erase launch 1's rows themselves (writer_probe.py
# fills ONCE and then does the two launches a two-image request does).
tower.forward(StubImage(22), 6)
E = dump()
trampled = [j for j in range(NL) if not np.array_equal(E[j], launch1[j])]
kept2 = [j for j in range(NL, MAXLL) if np.all(E[j] == SENT)]
l2 = [j for j in range(6, 6 + NL) if np.all(E[j] == SENT)]
print(f"ASSERT launch-1 rows survive launch 2: {len(trampled)} trampled {trampled}", flush=True)
print(f"launch 2's own rows 6..11: sentinel left in {len(l2)} of them", flush=True)
print(f"sentinel kept elsewhere in {len(kept2)} cols, first={kept2[:6]}", flush=True)
print("VERDICT:", "PASS" if not trampled and len(l2) < NL else "FAIL", flush=True)
