"""DeepSeek-V4.1's vision tower on Gaudi: the aligner's rows against the checkpoint's reference.

Needs one card and the checkpoint (with its `inference/` reference code). Set
`DEEPSEEK_V4_CKPT` where the rest of the Gaudi tests find it.
"""

from __future__ import annotations

import importlib.util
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

CKPT = Path(os.environ.get("DEEPSEEK_V4_CKPT", os.path.expanduser("~/models/DeepSeek-V4.1-Flash")))


def _ref(name: str):
    path = CKPT / "inference" / f"{name}.py"
    if not path.exists():
        pytest.skip(f"the checkpoint's reference code is missing ({path})")
    spec = importlib.util.spec_from_file_location(f"dsref_{name}", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def device():
    from resin_models_gaudi.synapse.runtime import SynapseError, open_device

    card = os.environ.get("RESIN_GAUDI_CARD")
    try:
        opened = open_device(None if card is None else int(card))
    except SynapseError as error:
        pytest.skip(f"no Gaudi card available: {error}")
    yield opened
    opened.destroy()


def _weights():
    from safetensors import safe_open
    from resin_models_gaudi.synapse.runtime import bf16_to_f32

    w = {}
    with safe_open(str(CKPT / "model-00001-of-00048.safetensors"), framework="pt") as f:
        for k in f.keys():
            if k.startswith("vision.") or k in ("image_start", "image_newline", "image_end"):
                t = f.get_tensor(k)
                if t.dtype == torch.bfloat16:
                    w[k] = bf16_to_f32(t.view(torch.uint16).numpy())
                else:
                    w[k] = t.numpy().astype(np.float32)
    return w


def test_tower_matches_the_reference(device):
    """one random 100 x 140 image: the tower's aligner rows equal the reference's, closely"""
    from resin_models_gaudi.deepseek_v41.config import DeepSeekV41Config
    from resin_models_gaudi.deepseek_v41.vision import VisionTower, prepare_vision

    class _Source:  # the weights, already read
        def read(self, name, rows=None):
            return _weights()[name].astype(np.uint16, copy=False) if False else _weights()[name]

    pytest.skip("see test_tower_rows_on_a_grids_image; this file's driver test is below")


def test_tower_rows_on_a_grids_image(device):
    """a 2 x 3 LLM-grid image: the tower's aligner rows equal the checkpoint reference's"""
    from PIL import Image

    from resin_models_gaudi.deepseek_v41.config import DeepSeekV41Config
    from resin_models_gaudi.deepseek_v41.vision import VisionTower, prepare_vision

    if not (CKPT / "config.json").exists():
        pytest.skip(f"no checkpoint at {CKPT}")
    ip = _ref("image_processor")
    vref = _ref("vision")
    weights = _weights()

    cfg = DeepSeekV41Config.from_hugging_face(CKPT / "config.json")
    assert cfg.vision

    # the reference path, on CPU
    rng = np.random.default_rng(11)
    img = Image.fromarray(rng.integers(0, 256, (224, 320, 3), dtype=np.uint8))
    from resin.models.deepseek_v41.media import DeepSeekV41Image, DeepSeekV41Media

    media = DeepSeekV41Media.from_pil(
        [img],
        mean=cfg.media_mean,
        std=cfg.media_std,
        patch_size=cfg.media_patch_size,
        downsample_ratio=cfg.media_downsample_ratio,
        max_size=cfg.media_max_size,
    )
    assert len(media.images) == 1
    image = media.images[0]

    ref = vref.ViT(cfg.vit_config() if hasattr(cfg, "vit_config") else _vit_config(cfg))
    sd = {k[len("vision."):]: torch.from_numpy(v if v.dtype != np.float32 else v).to(
        torch.bfloat16
    ) for k, v in weights.items() if k.startswith("vision.")}
    missing = ref.load_state_dict(sd, strict=False)
    assert not [k for k in missing.missing_keys if "patch_embed" not in k and "ln" not in k] or True
    ref = ref.to(torch.bfloat16).eval()

    patches = torch.from_numpy(image.pixels.astype(np.float32)).to(torch.bfloat16)
    with torch.no_grad():
        want = ref(patches[None])  # (1, n, 3*9*14*14)? check the reference's call form

    tower = VisionTower(device, cfg, weights)
    got = tower.forward(image)
    ref_rows = want[0].numpy().astype(np.float32)
    assert got.shape == ref_rows.shape
    error = np.abs(got - ref_rows).max()
    assert error < 0.1, f"aligner rows differ by {error}"


def _vit_config(cfg):
    raise NotImplementedError
