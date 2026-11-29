"""A DeepSeek-V4.1 build whose recipe workspace does not fit the reserve it keeps back is refused,
and the refusal names both numbers. Hardware-free — no card, no checkpoint, no built extension.

Found on Typhon at 4 cards: the start ran 35 minutes, made its 3,981-slab arena, and died in

    compile ds41_ffn_paged_T1024: synDeviceMalloc(g_dev, size, 0, 0, &c->ws)
    failed: status=26 (Generic failure)

naming neither the size it wanted nor the room that was left. The arena and a recipe's workspace
come from one device pool, and the arena is sized from the free memory less `workspace_reserve`,
so a workspace larger than the reserve can only fail like that.

Two measurements settled the design (both from `/tmp/wsx.py` on the serving host, which builds
every graph with an empty weight dict, so no checkpoint is read):

- 8 ranks, 301 recipes: the largest workspace is 2,325 MiB, inside the 3,392 MiB the reserve
  leaves for workspaces. The check therefore cannot refuse the layout that serves today.
- 4 ranks, same 301 graphs: `ds41_ffn_paged_T1024` asks 3,434 MiB, 42 MiB over. Half the ranks
  double each rank's expert width, and the reserve grows with the context but never with the
  rank count, so the ask doubles while the room does not move.

The room is `text_workspace_reserve`, not `workspace_reserve`: a vision build's tower mallocs its
buffers from the same held-back memory, which story 18 (`vision.py`, and
`test_vision_memory_in_the_workspace_reserve.py`) already counts and checks.

`resin._resin` needs a built extension, so the pieces run from their own source, the way
`test_vision_memory_in_the_workspace_reserve.py` does.
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
MODEL = (
    ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py"
).read_text()

# the shipped preset's context (262,144 tokens), whose context term beats the 3 GiB floor
KMAX, KB, TMAX = 266_240, 36_864, 2_048
ROOM = max(3 << 30, 4 * TMAX * (KMAX + KB) + (1 << 30))  # 3,392 MiB
MIB = 2**20


def _source(*names: str) -> str:
    """The source of a definition named by ``names`` (a class, then its method). A missing name
    fails the assertion, so a check that outlives its code names the piece that went."""
    node: ast.AST = ast.parse(MODEL)
    for name in names:
        found = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        ]
        assert found, f"{name} is gone from model.py"
        node = found[0]
    return ast.get_source_segment(MODEL, node) or ""


def _check():
    """`_check_recipe_reserve` bound to a stand-in self."""
    def _workspace(self) -> int:  # type: ignore[no-untyped-def]
        return self.workspace

    namespace: dict = {"_workspace": property(_workspace)}
    exec(_source("_check_recipe_reserve"), namespace)
    return namespace["_check_recipe_reserve"]


def _model(
    workspaces: dict[str, int], ranks: int = 4, expert: int = 576
) -> SimpleNamespace:
    """Enough of a `DeepSeekV41Gaudi` for the check: its recipes, and the three numbers the
    refusal names."""
    return SimpleNamespace(
        r={n: SimpleNamespace(name=n, workspace=w) for n, w in workspaces.items()},
        text_workspace_reserve=ROOM,
        nranks=ranks,
        d=SimpleNamespace(expert=expert),
    )


def test_the_reserve_that_leaves_room_for_a_workspace_is_the_one_without_the_tower() -> None:
    """`attach` subtracts `workspace_reserve` from the free memory, and that total includes the
    vision tower's buffers, which `attach` then mallocs. The workspace can only use what is left
    of the total once the tower has its share, so the check measures against the term before it."""
    assert "self.text_workspace_reserve" in _source("_check_recipe_reserve")
    assert "workspace_reserve" in _source("workspace_reserve")


def test_a_build_whose_recipe_outgrows_the_room_is_refused_with_both_numbers() -> None:
    """What 4 cards measured: 3,434 MiB asked against 3,392 MiB kept. A message with no numbers
    is what made that start-up take 35 minutes to say nothing."""
    over = 3_434 * MIB
    with pytest.raises(MemoryError) as raised:
        _check()(_model({"ds41_ffn_paged_T1024": over}))
    text = str(raised.value)
    assert "3,434 MiB" in text, text
    assert "3,392 MiB" in text, text
    assert "ds41_ffn_paged_T1024" in text, text  # which recipe


def test_the_refusal_says_what_would_change_the_ask() -> None:
    """The rank count is the knob: halving it doubles the expert width and so the workspace."""
    with pytest.raises(MemoryError) as raised:
        _check()(_model({"ffn": 4_500 * MIB}, ranks=4, expert=576))
    text = str(raised.value)
    assert "4 ranks" in text and "576" in text, text


def test_a_build_inside_the_room_passes() -> None:
    """8 cards serves today: its 301 recipes ask at most 2,325 MiB, so the check must stay quiet.
    A check that refused a working layout would be worse than the silent failure it replaced."""
    _check()(
        _model(
            {
                "ds41_index_select_T2048_K266240_user_pf576": 2_325 * MIB,
                "ds41_ffn_paged_T1024": 381 * MIB,
                "glm_sample_T2048_R1_n8": 1_011 * MIB,
            },
            ranks=8,
            expert=288,
        )
    )


def test_the_widest_recipe_decides_not_the_first_one() -> None:
    """The reserve covers the largest workspace, since one workspace serves every recipe."""
    with pytest.raises(MemoryError) as raised:
        _check()(_model({"small": 10 * MIB, "big": 9_000 * MIB}))
    assert "big" in str(raised.value)


def test_the_check_runs_after_the_recipes_exist() -> None:
    """It reads `self.r`, so a call moved before `_compile` fills it would raise on an empty dict
    rather than refuse anything. `_compile` checks as soon as the recipes are in hand."""
    body = _source("_compile")
    assert "_check_recipe_reserve" in body
    assert body.index("self.r: dict") < body.index("self._check_recipe_reserve()")
