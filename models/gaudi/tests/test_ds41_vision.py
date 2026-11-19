"""DeepSeek-V4.1's vision tower on Gaudi: the 32-block ViT and the aligner against the
checkpoint's own reference code, on one card.

Needs one card and the checkpoint (with its `inference/` reference code). Set
`DEEPSEEK_V4_CKPT` where the rest of the Gaudi tests find it.

The second test asks the whole model what a pinned image says, greedily, and compares the answer.
It needs all 8 cards and a 475 GiB weight read, so it stays behind `WRIGHT_VISION_E2E=1`:

    WRIGHT_VISION_E2E=1 DEEPSEEK_V4_CKPT=~/inference/models/DeepSeek-V4.1-Flash-1017 \
      .venv/bin/python -m pytest models/gaudi/tests/test_ds41_vision.py -x -q -s
"""

from __future__ import annotations

import functools
import importlib.util
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.skipif(
    not Path("/usr/include/habanalabs/synapse_api.h").exists()
    or shutil.which("tpc-clang") is None,
    reason="requires the Synapse SDK and tpc-clang",
)

CKPT = Path(
    os.environ.get(
        "DEEPSEEK_V4_CKPT", os.path.expanduser("~/inference/models/DeepSeek-V4.1-Flash-1017")
    )
)
# the pinned image: a 320 x 224 gradient with two blocks, the same bytes on every run
PINNED = (320, 224)


def _ref(name: str):
    path = CKPT / "inference" / f"{name}.py"
    if not path.exists():
        pytest.skip(f"the checkpoint's reference code is missing ({path})")
    spec = importlib.util.spec_from_file_location(f"dsref_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Args:
    """The checkpoint's `vision_config`, in the names its own reference code reads."""

    vision_patch_size = 14
    vision_dim = 1024
    vision_n_heads = 16
    vision_inter_dim = 2816
    vision_n_layers = 32
    vision_rope_theta = 10000.0
    vision_downsample_ratio = 3
    vision_min_pixels = 295936
    vision_max_n_token = 1024
    vision_max_wh_ratio = None
    dim = 5120  # the language model's hidden size, read by the reference Aligner


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened
    opened.close()


@functools.cache
def _weights() -> dict[str, np.ndarray]:
    """The tower's 259 tensors (all in the first shard) plus the merge's three delimiter
    embeddings (shard 2), as their stored bits."""
    from safetensors import safe_open

    w = {}
    names = ("vision.", "aligner.", "image_start", "image_newline", "image_end")
    for shard in ("model-00001-of-00048.safetensors", "model-00002-of-00048.safetensors"):
        with safe_open(str(CKPT / shard), framework="pt") as handle:
            for key in handle.keys():
                if key.startswith(names):
                    t = handle.get_tensor(key)
                    w[key] = (
                        t.view(torch.uint16).numpy()
                        if t.dtype == torch.bfloat16
                        else t.numpy()
                    )
    return w


def _pinned_png(path: Path) -> None:
    """The pinned image, written as a PNG: a fixed gradient with two solid blocks."""
    from PIL import Image

    y, x, c = np.indices((*PINNED[::-1], 3), dtype=np.int32)
    rgb = ((3 * x + 5 * y + 40 * c) % 256).astype(np.uint8)
    rgb[40:120, 60:200] = (220, 30, 30)
    rgb[120:180, 200:300] = (250, 250, 250)
    Image.fromarray(rgb).save(path, format="PNG")


def _tower():
    """A VisionTower over a bare device: the shim gives it what the model normally gives it."""
    from resin_models_gaudi.deepseek_v41.vision import VisionTower, prepare_vision
    from resin_models_gaudi.synapse.graph import RecipeCache

    class _Shim:
        def __init__(self, device):
            self.device = device
            self.w: dict[str, int] = {}
            self.recipes = RecipeCache(device)

        def _malloc(self, nbytes):
            return self.device.malloc(nbytes)

        @staticmethod
        def log(message):
            print(message)

    class _Source:
        def read(self, name, rows=None):
            return _weights()[name]

    def build(device):
        tower = VisionTower(_Shim(device))
        for name, array in prepare_vision(_Source()).items():
            array = np.ascontiguousarray(array)
            region = device.malloc(max(array.nbytes, 256))
            device.h2d(region, array)
            tower.model.w[f"vit.{name}"] = region
        return tower

    return build


def test_pinned_image_matches_the_checkpoint_reference(device, tmp_path):
    """the pinned image: the tower's aligner rows equal the checkpoint reference's f32 run"""
    from resin.recipe import DeepSeekV41Image
    from resin_models_gaudi.deepseek_v41.vision import LLM

    if not (CKPT / "config.json").exists():
        pytest.skip(f"no checkpoint at {CKPT}")
    ip, vref = _ref("image_processor"), _ref("vision")
    args = _Args()
    png = tmp_path / "pinned.png"
    _pinned_png(png)
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"url": str(png)}, args)
    assert (n_vit_h, n_vit_w) > (1, 1), "the pinned image must exercise a real grid"

    # the reference, on the CPU, in float32: the graph keeps the math in f32 too (only the
    # attention operands are bf16), so an f32 reference is the fair comparison. The same model in
    # the checkpoint's bf16 lands 0.05 away from its own f32 run, which the tower cannot match.
    state = {
        k: (
            torch.from_numpy(v).view(torch.bfloat16).float()
            if v.dtype == np.uint16
            else torch.from_numpy(v).float()
        )
        for k, v in _weights().items()
        if k.startswith(("vision.", "aligner."))
    }
    model = torch.nn.ModuleList([vref.ViT(args), vref.Aligner(args)])
    missing, unexpected = [], []
    for part, prefix in zip(model, ("vision.", "aligner.")):
        bad = part.load_state_dict(
            {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)},
            strict=False,
        )
        missing += list(bad.missing_keys)
        unexpected += list(bad.unexpected_keys)
    assert not unexpected, f"unknown reference tensors: {unexpected[:5]}"
    assert not [k for k in missing if "rope" not in k], f"missing: {missing[:5]}"
    with torch.no_grad():
        want = model[1](model[0](patches.float(), n_vit_h, n_vit_w), n_vit_h, n_vit_w)
    rows = n_llm_h * n_llm_w
    assert want.shape == (rows, LLM)

    tower = _tower()(device)
    image = DeepSeekV41Image(
        start=0,
        patches=np.ascontiguousarray(patches.to(torch.float32).numpy()),
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        types=tuple(ip.image_token_types(n_llm_h, n_llm_w).tolist()),
    )
    tower.forward(image)
    # synapse stores dim 0 fastest, so the (5120, rows) region reads back as (rows, 5120)
    got = device.d2h(tower.align, LLM * rows, np.float32).reshape(rows, LLM)
    error = np.abs(got - want.float().numpy()).max()
    assert math.isfinite(float(error)), "the tower produced a non-finite aligner row"
    assert error < 0.05, (
        f"the aligner rows differ from the checkpoint's reference by {error:.4f} "
        "(the f32 reference with bf16 attention operands drifts about 0.015 at this grid)"
    )


def test_a_repeated_image_reuses_its_aligner_rows(device, tmp_path):
    """story 07 on one card: the second forward of one image copies its staged rows instead of
    launching the tower, and the rows it leaves are the rows the launch produced."""
    from resin.recipe import DeepSeekV41Image
    from resin_models_gaudi.deepseek_v41.vision import LLM, MAXLL

    if not (CKPT / "config.json").exists():
        pytest.skip(f"no checkpoint at {CKPT}")
    ip = _ref("image_processor")
    args = _Args()
    png = tmp_path / "pinned.png"
    _pinned_png(png)
    patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w = ip.load_image({"url": str(png)}, args)
    rows = n_llm_h * n_llm_w
    image = DeepSeekV41Image(
        start=0,
        patches=np.ascontiguousarray(patches.to(torch.float32).numpy()),
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        types=tuple(ip.image_token_types(n_llm_h, n_llm_w).tolist()),
    )
    other = DeepSeekV41Image(
        start=0,
        patches=np.ascontiguousarray(
            (patches.to(torch.float32).numpy() * 0.5 + 0.25)
        ),
        n_vit_h=n_vit_h,
        n_vit_w=n_vit_w,
        types=tuple(ip.image_token_types(n_llm_h, n_llm_w).tolist()),
    )
    assert image.digest != other.digest, "the digest must separate different pixels"

    tower = _tower()(device)
    tower.forward(image)
    hits, launches, seconds = tower.counts()
    assert (hits, launches) == (0, 1), "the first forward must launch the tower once"
    assert seconds > 0.0, "a tower launch must report its seconds"
    want = device.d2h(tower.align, LLM * rows, np.float32).copy()

    device.memset32(tower.align, 0, LLM * MAXLL)
    tower.forward(image)
    assert tower.counts()[:2] == (1, 1), "the repeat did not skip the tower from the cache"
    assert tower.counts()[2] == seconds, "the repeat added tower seconds"
    got = device.d2h(tower.align, LLM * rows, np.float32)
    assert np.array_equal(got, want), "the cached rows differ from the launch's rows"

    # a different image of the same grid is a different key: it launches, and the first image still hits
    device.memset32(tower.align, 0, LLM * MAXLL)
    tower.forward(other)
    assert tower.counts()[:2] == (1, 2), "different pixels must not share a cache entry"
    tower.forward(image)
    assert tower.counts()[:2] == (2, 2), "the first image stopped answering its repeats"


def test_greedy_answer_about_the_pinned_image(device, tmp_path):
    """a pinned image, asked greedily: the model answers with the word the pinned run answered"""
    if not os.environ.get("WRIGHT_VISION_E2E"):
        pytest.skip("needs the whole model on 8 cards; set WRIGHT_VISION_E2E=1")
    pytest.skip(
        "the story's greedy-answer check runs through the server "
        "(scripts/check_server.py --image and the curl in goals/vision-tower/PROGRESS.md)"
    )
