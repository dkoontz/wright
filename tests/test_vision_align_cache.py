"""Story 07 guard: a repeated image reuses its aligner rows instead of rerunning the tower.
Hardware-free, source-reading, in the style of tests/test_vision_metrics.py.

The cache lives in ``VisionTower`` (models/gaudi/resin_models_gaudi/deepseek_v41/vision.py):

- ``image_key`` keys an image by its content digest (``DeepSeekV41Image.digest``,
  crates/resin-py/src/media_payload.rs), so equal keys cannot come from different pixels;
- ``forward`` answers a hit with one device copy into the align region and skips the uploads and
  the launch;
- ``_stage`` keeps a launch's rows after the copy, in a bounded LRU of ``MAX_ALIGN_ROWS`` rows.

The step-side call chain is story 04's (tests/test_ds41_multimage_vision.py): the runner calls
``VisionTower.run``, which calls ``forward`` per image at that image's region row."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VISION = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/vision.py").read_text()
PAYLOAD = (ROOT / "crates/resin-py/src/media_payload.rs").read_text()
STUB = (ROOT / "resin/_resin.pyi").read_text()


def _source(text: str, *names: str) -> str:
    """The source of a top-level or nested Python definition named by ``names`` (a module, a
    class, then its methods), so the guard reads the right ``forward`` and not another one."""
    node: ast.AST = ast.parse(text)
    for name in names:
        found = [
            n
            for n in ast.walk(node)
            if isinstance(n, ast.FunctionDef | ast.ClassDef) and n.name == name
        ]
        assert found, f"{name} is gone"
        node = found[0]
    return ast.get_source_segment(text, node) or ""


def test_the_image_key_is_the_image_content_digest() -> None:
    body = _source(VISION, "image_key")
    assert "return image.digest" in body, "the key is not the image's content digest"


def test_the_lru_container_supports_the_calls_the_paths_make() -> None:
    # the first cache hit called dict.move_to_end on a plain dict and aborted the step
    # (story 07, fix1 V2; reports/story07-align-cache.md)
    assert "OrderedDict" in VISION.split("class VisionTower")[0], "OrderedDict is not imported"
    init = _source(VISION, "VisionTower", "__init__")
    assert "self._lru: OrderedDict[str, int] = OrderedDict()" in init


def test_the_rust_image_exposes_a_digest_of_its_pixels_and_grid() -> None:
    assert "digest: String" in PAYLOAD
    assert "fn digest(&self) -> &str" in PAYLOAD
    assert "resin.deepseek.image.v1" in PAYLOAD
    # the digest covers the grid and every patch value, not just the object identity
    assert "(width as u64).to_le_bytes()" in PAYLOAD
    assert "cast_slice(&patches.data)" in PAYLOAD
    assert "def digest(self, /) -> str" in STUB


def test_a_hit_copies_the_staged_rows_and_skips_the_launch() -> None:
    body = _source(VISION, "VisionTower", "forward")
    assert "image_key(image)" in body
    assert "self._cache_hits += 1" in body
    hit = body[: body.index("started = time.perf_counter()")]
    assert "self._lru.move_to_end(key)" in hit
    assert "d.d2d(self.align + base * LLM * 4, self.slots" in hit
    assert "return" in hit, "the hit path falls through into the launch"
    # the launch path uploads and launches after the cache check
    miss = body[body.index("started = time.perf_counter()") :]
    assert "d.h2d(self.patches, pbuf)" in miss
    assert "launch()" in miss


def test_a_miss_stages_its_rows_in_a_bounded_lru() -> None:
    body = _source(VISION, "VisionTower", "_stage")
    assert "self._lru.move_to_end(key)" in body
    assert "popitem(last=False)" in body, "the eviction is not least-recently-used"
    assert "MAX_ALIGN_ROWS // MAXLL" in body, "the cache has no row bound"
    assert "self.slots + slot * MAXLL * LLM * 4, self.abuf" in body
    const = next(
        line for line in VISION.splitlines() if line.startswith("MAX_ALIGN_ROWS")
    )
    assert "8 * MAXLL" in const, "the cache is not 8 images' rows"


def test_two_images_stage_in_two_different_slots() -> None:
    """Run the real `_stage` with a fake device: each new key must own its slot. Giving every
    new key slot 0 until the cache filled made a repeat answer from another image's rows
    (story 07, reports/story07-align-cache.md round 2, V4 and V6)."""
    import ast as _ast
    import textwrap
    from collections import OrderedDict

    fn = _ast.get_source_segment(
        VISION,
        [n for n in _ast.walk(_ast.parse(VISION)) if isinstance(n, _ast.FunctionDef) and n.name == "_stage"][0],
    )
    assert fn
    ns: dict = {"MAX_ALIGN_ROWS": 8 * 1024, "MAXLL": 1024, "LLM": 5120}
    exec(textwrap.dedent(fn.replace("self.model.device", "self.device")), ns)

    class Tower:  # the smallest object _stage touches
        def __init__(self) -> None:
            self._lru = OrderedDict()
            self.device = self
            self.slots = 0
            self.abuf = 1
            self.writes: list[tuple[int, int]] = []

        def d2d(self, dst, src, nbytes):
            self.writes.append((dst, nbytes))

    tower = Tower()
    for key in ("a", "b", "c"):
        ns["_stage"](tower, key, 10)
    slots = [dst // (1024 * 5120 * 4) for dst, _ in tower.writes]
    assert slots == sorted(set(slots)) == [0, 1, 2], f"keys did not get distinct slots: {slots}"
    for key in "defghij":  # fill to the bound, then evict
        ns["_stage"](tower, key, 10)
    assert len(tower._lru) == 8
    ns["_stage"](tower, "k", 10)
    assert "a" not in tower._lru and len(set(tower._lru.values())) == 8, "eviction reused a live slot"


def test_the_cache_region_is_freed_with_the_model() -> None:
    """``model._malloc`` records each address for ``Model.release``; the cache's 160 MiB must be
    among them, or a deferred-cache restart leaks it."""
    body = _source(VISION, "VisionTower", "__init__")
    assert "self.slots = model._malloc(MAX_ALIGN_ROWS * LLM * 4)" in body
