# Story 04 debug round 2 device witness (one card, zero weights, no server).
# A. Does the per-launch vit.vbase upload reach rg_vit_copy? Pre-fill
#    vit.align with a column-counter pattern, launch the 6x9 tower twice
#    (base 0, then base 6) with different patches, dump. Where the fresh
#    (non-pattern) values land IS the destination base. Weights are zeros:
#    a finite value still lands in the region; only the ADDRESS matters.
# B. Does vit_merge read the group list + marker? Hand-built merge graph,
#    two groups + marker, dumps decide which align rows each column reads.
# Run on typhon: .venv/bin/python ~/story04/witness_probe.py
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
    VMETA_WORDS,
    build_graph,
    cos_sin,
    prepare_vision,
)
from resin_models_gaudi.synapse.graph import Graph, RecipeCache  # noqa: E402
from resin_models_gaudi.synapse.runtime import F32, I32, open_device  # noqa: E402

d = open_device(0)
recipes = RecipeCache(d)
CK = Path.home() / "models/DeepSeek-V4.1-Flash"
SHARDS = sorted(CK.glob("model-*.safetensors"))


class Src:
    """The checkpoint's vision + aligner tensors (bits as prepare_vision wants)."""

    def __init__(self):
        import torch

        self.w = {}
        for s in SHARDS:
            with safe_open(str(s), framework="pt") as f:
                keys = [k for k in f.keys()
                        if k.startswith(("vision.", "aligner.", "image_"))]
                if not keys:
                    continue
                for k in keys:
                    t = f.get_tensor(k)
                    self.w[k] = (t.view(torch.uint16).numpy()
                                 if t.dtype == torch.bfloat16 else t.numpy())
        print("vision tensors:", len(self.w), flush=True)

    def read(self, name, rows=None):
        return self.w[name]


tensors = prepare_vision(Src())
for k in ("cs", "sn", "patches", "align", "vbase"):
    tensors.pop(f"{k}", None)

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

pat = ((np.arange(MAXLL, dtype=np.float64) + 1) / 1000.0).astype(np.float32)


def reset_region():
    # device view of (5120, MAXLL) is dim0-fastest: column c's LLM values are
    # contiguous at c*LLM, so the host upload is (MAXLL, LLM) row-major.
    d.h2d(align, np.tile(pat[:, None], (1, LLM)).reshape(-1))


def launch_tower(n_h, n_w, base, seed):
    prog = recipes.compile(build_graph(d, n_h, n_w))
    prog.bind_all({k: waddrs[k] for k in prog.persistent})
    n = n_h * n_w
    npad = -(-n // 64) * 64
    tab = cos_sin(n_h, n_w)
    cbuf = np.ones((npad, HDIM), np.float32)
    sbuf = np.zeros((npad, HDIM), np.float32)
    cbuf[:n], sbuf[:n] = tab[:, :HDIM], tab[:, HDIM:]
    pbuf = np.zeros((npad, KPATCH), np.float32)
    pbuf[:n] = np.random.default_rng(seed).standard_normal((n, KPATCH), dtype=np.float32)
    d.h2d(cs, cbuf)
    d.h2d(sn, sbuf)
    d.h2d(patches, pbuf)
    d.h2d(vbase, np.array([base], np.int32))
    prog.launch()
    d.sync()


print("=== A. vit_copy destination vs the uploaded base (6x9: n=54 vit tokens, nl=6 rows) ===", flush=True)


def report(tag):
    cols = d.d2h(align, (MAXLL * LLM,), np.float32).reshape(MAXLL, LLM)[:, 0]
    written = [c for c in range(MAXLL) if abs(float(cols[c]) - (c + 1) / 1000) >= 1e-9]
    print(f"{tag}: {len(written)} columns written, first={written[:3]} last={written[-3:]} "
          f"contiguous={written == list(range(written[0], written[0] + len(written)))}", flush=True)
    return cols


reset_region()
launch_tower(6, 9, 0, 11)
report("launch(base=0)  ")
vb = d.d2h(vbase, (1,), np.int32)
print("vbase on device after that upload:", vb, flush=True)
reset_region()
launch_tower(6, 9, 6, 22)
report("launch(base=6)  ")
vb = d.d2h(vbase, (1,), np.int32)
print("vbase on device after that upload:", vb, flush=True)
reset_region()
launch_tower(6, 9, 64, 33)
report("launch(base=64) ")
vb = d.d2h(vbase, (1,), np.int32)
print("vbase on device after that upload:", vb, flush=True)
print("nl for 6x9 =", 2 * 3, "-> a correct launch writes exactly 6 columns at [base, base+6)", flush=True)

print("=== B. vit_merge group scan (T=64) ===", flush=True)
reset_region()  # align rows = the pattern, so each row reads (row+1)/1000
T = 64
xbuf = d.malloc(LLM * 4 * T)
d.h2d(xbuf, np.tile(np.float32(0.25), (T, LLM)).reshape(-1))
delims = d.malloc(LLM * 3 * 4)
dh = np.zeros((3, LLM), np.float32)
dh[0], dh[1], dh[2] = 0.1, 0.2, 0.3
d.h2d(delims, dh.reshape(-1))  # the (3, 5120) host stack, flat, seen dim 0 fastest
vm = d.malloc(VMETA_WORDS * 4)
table = np.zeros(VMETA_WORDS, np.int32)
for i, grp in enumerate([[2, 2, 3, 0], [12, 2, 3, 6], [0, -1, 0, 0]]):
    table[4 * i: 4 * i + 4] = grp
d.h2d(vm, table)
out = d.malloc(LLM * 4 * T)
g = Graph(d, "witness_merge_T64b")
ix = g.input("wx", (LLM, T), F32)
ia = g.input("vit.align", (LLM, MAXLL), F32)
idl = g.input("vit.delims", (LLM, 3), F32)
im = g.input("vit.vmeta", (VMETA_WORDS,), I32)
o = g.input("vout", (LLM, T), F32)  # persistent, so bind_all can aim it
g.node("rg_vit_merge_f32", [ix, ia, idl, im], [o])
prog = recipes.compile(g)
prog.bind_all({"wx": xbuf, "vit.align": align, "vit.delims": delims, "vit.vmeta": vm, "vout": out})
prog.launch()
d.sync()
oc = d.d2h(out, (T * LLM,), np.float32).reshape(T, LLM)[:, 0]
for c in range(24):
    print(f"col {c:2d}: {oc[c]:.3f}", flush=True)
print("expect: 2=0.100 START, 3/4/5=0.001/0.002/0.003 (rows 0..2), 6=0.200 NL,"
      " 7/8/9=0.004/0.005/0.006, 10=0.200, 11=0.300 END, 12=0.100,"
      " 13/14/15=0.007/0.008/0.009 (rows 6..8), 16=0.200, 17/18/19=0.010/0.011/0.012,"
      " 20=0.200, 21=0.300; x=0.25 elsewhere")
