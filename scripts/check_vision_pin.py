# /// script
# requires-python = ">=3.13"
# ///
"""Check a DeepSeek-V4.1-Flash checkpoint copy against the pinned vision build.

uv run scripts/check_vision_pin.py CHECKPOINT_DIR
Add --repo-root PATH when the script runs outside the Wright checkout.

The command confirms the checkpoint revision, the 259 vision.* tensors and the
shard that holds them, every vision geometry value in config.json against the
engine's own geometry source, and the two reference files that story 02 ports.
It prints one "ok:" line per confirmed item and exits 0. It prints a "FAIL:"
line for every mismatch and exits 1. The pinned values come from
deploy/models.py and tests/fixtures/deepseek_v41_vision_pin.json, never from
this file. The engine's geometry values are read from the Rust source.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

GEOMETRY_SOURCE = "crates/resin-recipe/src/media/deepseek.rs"
IMAGE_TOKEN_SOURCE = "crates/resin-py/src/media_payload.rs"
FIXTURE = "tests/fixtures/deepseek_v41_vision_pin.json"
REGISTRY_KEY = "deepseek_v41-gaudi2"
# The config.json fields the Rust media::deepseek::Config default already holds.
ENGINE_FIELDS = (
    "patch_size",
    "downsample_ratio",
    "max_image_tokens",
    "min_pixels",
    "max_wh_ratio",
)


class PinCheckError(Exception):
    """A pin check could not run: a needed file is missing or unreadable."""


def _eval_rust_number(text: str) -> int:
    """Evaluate a Rust integer expression, such as 544 * 544, as a Python int."""
    node = ast.parse(text, mode="eval")

    def value_of(item):
        if isinstance(item, ast.Expression):
            return value_of(item.body)
        if isinstance(item, ast.Constant) and isinstance(item.value, int):
            return item.value
        if isinstance(item, ast.UnaryOp) and isinstance(item.op, ast.USub):
            return -value_of(item.operand)
        if isinstance(item, ast.BinOp) and isinstance(
            item.op, (ast.Add, ast.Sub, ast.Mult)
        ):
            left, right = value_of(item.left), value_of(item.right)
            if isinstance(item.op, ast.Add):
                return left + right
            if isinstance(item.op, ast.Sub):
                return left - right
            return left * right
        raise PinCheckError(f"cannot read the Rust number {text!r}")

    return value_of(node)


def _load_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise PinCheckError(f"{path} is missing or unreadable: {error}") from error
    if not isinstance(value, dict):
        raise PinCheckError(f"{path} does not hold a JSON object")
    return value


def engine_geometry(repo_root: Path) -> dict:
    """Return the Rust media::deepseek::Config default as a dict of Python values."""
    source = (repo_root / GEOMETRY_SOURCE).read_text()
    block = re.search(r"impl Default for Config \{(.*?)\n\}", source, re.DOTALL)
    if block is None:
        raise PinCheckError(
            f"{GEOMETRY_SOURCE} has no 'impl Default for Config' to read"
        )
    geometry: dict = {}
    for field in ENGINE_FIELDS:
        value = re.search(rf"{field}: ([^,\n]+),", block.group(1))
        if value is None:
            raise PinCheckError(
                f"{GEOMETRY_SOURCE} default does not set {field}"
            )
        text = value.group(1).strip()
        geometry[field] = None if text == "None" else _eval_rust_number(text)
    return geometry


def engine_image_token_id(repo_root: Path) -> int:
    """Return the image token id default the engine's own bindings carry."""
    source = (repo_root / IMAGE_TOKEN_SOURCE).read_text()
    found = re.findall(r"image_token_id=(\d+)", source)
    if len(found) != 1:
        raise PinCheckError(
            f"{IMAGE_TOKEN_SOURCE} must hold exactly one image_token_id default, "
            f"found {len(found)}"
        )
    return int(found[0])


def pinned_revision(repo_root: Path) -> tuple[str, str]:
    """Return the repo id and revision the model registry pins for this build."""
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from deploy.models import MODEL_SPECS

    checkpoint = MODEL_SPECS[REGISTRY_KEY].checkpoint
    return checkpoint.repo_id, checkpoint.revision


def checkpoint_revision(root: Path) -> tuple[str, str, str]:
    """Return repo id, revision, and the file that records them for one copy.

    A published copy names both in its .resin-checkpoint.json marker. A plain
    Hugging Face download names the commit hash in each file's .metadata.
    """
    marker = root / ".resin-checkpoint.json"
    if marker.is_file():
        value = _load_json(marker)
        return str(value["repo_id"]), str(value["revision"]), marker.name
    metadata = root / ".cache" / "huggingface" / "download" / "config.json.metadata"
    if metadata.is_file():
        commit = metadata.read_text().splitlines()[0].strip()
        return "", commit, metadata.relative_to(root).as_posix()
    raise PinCheckError(
        f"{root} records its revision in neither {marker} nor {metadata}"
    )


def vision_shards(index: dict) -> tuple[int, list[str]]:
    """Return the vision.* tensor count and the sorted shards the index lists."""
    weight_map = index["weight_map"]
    shards = sorted(
        {
            shard
            for name, shard in weight_map.items()
            if isinstance(name, str) and name.startswith("vision.")
        }
    )
    count = sum(
        1 for name in weight_map if isinstance(name, str) and name.startswith("vision.")
    )
    return count, shards


def check(root: Path, repo_root: Path) -> tuple[list[str], list[str]]:
    """Return the confirmed lines and the mismatch lines for one checkpoint copy."""
    fixture = _load_json(repo_root / FIXTURE)
    confirmations: list[str] = []
    failures: list[str] = []

    def confirm(line: str) -> None:
        confirmations.append(line)

    def mismatch(line: str) -> None:
        failures.append(line)

    def equal(what: str, actual, expected, source: str) -> None:
        if actual == expected:
            confirm(f"{what} {actual!r} equals {source}")
        else:
            mismatch(f"{what} {actual!r} does not equal {expected!r} from {source}")

    pinned_repo, pinned = pinned_revision(repo_root)
    try:
        repo_id, revision, where = checkpoint_revision(root)
    except (PinCheckError, KeyError, IndexError) as error:
        mismatch(f"revision: {error}")
    else:
        equal(f"revision (from {where})", revision, pinned, f"the pin in {REGISTRY_KEY}")
        if repo_id:
            equal("repo id", repo_id, pinned_repo, f"the pin in {REGISTRY_KEY}")

    config = _load_json(root / "config.json")
    index_path = root / "model.safetensors.index.json"
    index = _load_json(index_path)
    count, shards = vision_shards(index)
    equal(
        f"{index_path.name} lists this many vision.* tensors",
        count,
        fixture["vision_tensor_count"],
        "the count pinned in the vision pin fixture",
    )
    equal(
        "the shards holding every vision.* tensor",
        shards,
        [fixture["vision_shard"]],
        "the shard pinned in the vision pin fixture",
    )

    geometry = engine_geometry(repo_root)
    vision = config.get("vision_config")
    if not isinstance(vision, dict):
        mismatch("config.json has no vision_config object")
        vision = {}
    for field, expected in vision.items():
        if field not in ENGINE_FIELDS:
            continue
        if field not in geometry:
            mismatch(
                f"vision_config.{field} has no engine value in {GEOMETRY_SOURCE}"
            )
            continue
        equal(
            f"vision_config.{field}",
            expected,
            geometry[field],
            f"the engine geometry in {GEOMETRY_SOURCE}",
        )
    for field in geometry:
        if field not in vision:
            mismatch(
                f"config.json vision_config omits {field}, which the engine reads "
                f"from {GEOMETRY_SOURCE}"
            )
    tower = fixture["pinned_tower_values"]
    for field, expected in tower.items():
        equal(
            f"vision_config.{field}",
            vision.get(field),
            expected,
            "the pinned checkpoint value (no engine constant yet)",
        )

    equal(
        "image_token_id",
        config.get("image_token_id"),
        engine_image_token_id(repo_root),
        f"the engine default in {IMAGE_TOKEN_SOURCE}",
    )
    for name in fixture["reference_files"]:
        if (root / name).is_file():
            confirm(f"reference file {name} is present")
        else:
            mismatch(f"reference file {name} is missing")
    return confirmations, failures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check a DeepSeek-V4.1-Flash checkpoint copy against the pinned vision build."
    )
    parser.add_argument(
        "checkpoint", type=Path, help="the checkpoint directory to check"
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="the Wright checkout that holds the engine sources (default: this script's repo)",
    )
    args = parser.parse_args(argv)
    try:
        confirmations, failures = check(args.checkpoint, args.repo_root.resolve())
    except (PinCheckError, KeyError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    for line in confirmations:
        print(f"ok: {line}")
    for line in failures:
        print(f"FAIL: {line}")
    if failures:
        print(f"{len(failures)} mismatch(es); the copy drifted from the pinned build")
        return 1
    print(f"all {len(confirmations)} pinned vision facts confirmed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
