"""Story 18's shared-arena criteria: a card that hosts a vision build plans a smaller cache than the
same card without the vision term, by at least the vision cost, and the vision bytes reach the card
through the reserve alone. Hardware-free — a dry device, no card, no checkpoint.

`plan_shared_arena` (models/gaudi/resin_models_gaudi/arena.py) takes one `reserve` for the models of
the card — the largest of their `workspace_reserve`s, which is what `serve_card_models` passes
(deploy/serving.py) — and subtracts it before it sizes the slabs. `safe_shared_handoff` sums the two
runners' reserves into the same figure, and `model.attach` subtracts one model's reserve from the
free memory. None of the three reads a vision buffer, so the vision bytes reach a card's capacity
only through that one number, which is why the story wants the term on the property and not inside
`attach`.

The dry-device half is the style of `tests/test_gaudi_arena.py`: a bump allocator, two models' slab
sizes, and the plan compared against the memory that is left. `plan_shared_arena` reads nothing of a
model but its `workspace_reserve`, so a number stands in for a built one. That half needs the Rust
extension (arena.py imports `resin.backend.capacity`), so a host where ``resin-py`` does not build
skips it and still runs the source-reading half, as the other card-free tests do.
"""

from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

GiB = 1 << 30
DS41_SLAB_ROWS = 5_248  # DeepSeek-V4.1-Flash's own slab (tests/test_deepseek_v41_shared_slabs.py)
TEXT_RESERVE = 3 * GiB  # a text-only build's reserve, at the 3 GiB floor
MEMORY, USED = 64 * GiB, 20 * GiB  # the card, and what its weights already hold


def test_the_shared_arena_subtracts_the_vision_cost_from_the_card() -> None:
    """The same card, the same weights, two plans: adding the vision term to one model's reserve
    takes at least that many bytes off the slabs, so a vision build's KV capacity is short by a
    number the reserve states rather than by whatever the tower happened to leave."""
    pytest.importorskip(
        "resin_models_gaudi.arena",
        reason="arena.py needs a built resin._resin; resin-py does not build on a non-Linux host",
    )
    from resin_models_gaudi.arena import ROW_BYTES, plan_shared_arena
    from resin_models_gaudi.deepseek_v41.vision import MAXLL, vision_bytes
    from resin_models_gaudi.synapse.dry import dry_device

    def plan(vision: bool):
        """Two models of one card, one a DeepSeek-V4.1 build with or without the tower, at the
        `reserve` `serve_card_models` computes for them: the largest of their reserves. One such
        model's own `workspace_reserve` is its text term plus the tower's bytes (story 18), which
        is the figure that reaches `plan_shared_arena` — a per-model sum, not a maximum of the two
        terms; `workspace_reserve` composes them, and the check below reads the source of the path
        that picks the largest of the models' reserves."""
        device = dry_device(total_bytes=MEMORY)
        device.malloc(USED)
        return plan_shared_arena(
            device,
            [DS41_SLAB_ROWS, DS41_SLAB_ROWS],
            [0, 0],
            memory_utilization=0.9,
            reserve=TEXT_RESERVE + (vision_bytes(MAXLL) if vision else 0),
        )

    text, with_vision = plan(False), plan(True)
    cost = vision_bytes(MAXLL)
    assert with_vision.parent_capacity < text.parent_capacity
    lost = (
        (text.parent_capacity - with_vision.parent_capacity)
        * with_vision.slab_rows
        * ROW_BYTES
    )
    assert lost >= cost, f"the card gave up {lost} bytes, less than the {cost} the tower costs"
    # the capacity moves in quantum-sized slabs, so the loss is near the cost, not many times it
    assert lost < 2 * cost, f"{lost} bytes is more than twice the {cost} the tower costs"
    left = MEMORY - USED - int(MEMORY * 0.1) - cost
    assert with_vision.nbytes <= left, "the arena plus the tower does not fit what left over"


def test_the_vision_cost_reaches_the_card_through_the_reserve_alone() -> None:
    """All three fit paths read `workspace_reserve` and nothing vision-specific, which is why one
    term on the property covers all three. If a path starts computing its own number, the vision
    bytes stop reaching it and this names the path."""
    serving = (ROOT / "deploy/serving.py").read_text()
    assert "reserve=max(runner.model.workspace_reserve for runner in runners)" in serving, (
        "plan_shared_arena no longer takes the largest of the models' reserves"
    )
    assert "reserve += replica.runner.model.workspace_reserve" in serving, (
        "safe_shared_handoff no longer sums the second runner's reserve"
    )
    assert "0, runner.workspace_reserve" in serving, (
        "safe_shared_handoff's first reserve is no longer the runner's"
    )
    model = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/model.py").read_text()
    attach = model[model.index("    def attach(") : model.index("    def _replay_cut(")]
    assert "self.workspace_reserve" in attach, "the standalone fit stopped reading the reserve"
    assert "vision_bytes" not in attach, (
        "the vision term moved into attach: only the standalone fit would see it"
    )
