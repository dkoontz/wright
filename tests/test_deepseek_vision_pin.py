"""The pinned DeepSeek-V4.1-Flash vision build: engine constants must equal the checkpoint's values.

The fixture records what scripts/check_vision_pin.py confirmed on the checks
copy (goals/vision-tower/01-pin-deepseek-vision-setup.md). Changing an engine
constant here makes this test fail, which names the drift the pin-check command
also catches on a real copy.
"""

import json
from pathlib import Path

import pytest

from deploy.models import MODEL_SPECS
from scripts.check_vision_pin import engine_geometry, engine_image_token_id

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads(
    (Path(__file__).parent / "fixtures/deepseek_v41_vision_pin.json").read_text()
)


@pytest.mark.parametrize("field", sorted(FIXTURE["vision_config"]))
def test_engine_geometry_equals_the_pinned_checkpoint_value(field) -> None:
    assert engine_geometry(REPO_ROOT)[field] == FIXTURE["vision_config"][field]


def test_engine_image_token_id_equals_the_pinned_value() -> None:
    assert engine_image_token_id(REPO_ROOT) == FIXTURE["image_token_id"]


def test_the_registry_pins_the_fixture_revision() -> None:
    checkpoint = MODEL_SPECS["deepseek_v41-gaudi2"].checkpoint
    assert checkpoint.repo_id == FIXTURE["repo_id"]
    assert checkpoint.revision == FIXTURE["revision"]
