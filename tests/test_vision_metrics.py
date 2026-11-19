"""Story 11 guard: image work reaches /metrics. Hardware-free — no card, no checkpoint, no Rust
extension (``resin._resin`` is not importable on a machine without a built extension), so this
reads the source of each site the metric passes, the way tests/test_ds41_multimage_vision.py does.

The chain (goals/vision-tower/reports/story-validation-map.md, story 11 section):

1. the tower times each launch and counts each image, and the runner reports those totals from
   ``metrics_snapshot`` (models/gaudi/resin_models_gaudi/deepseek_v41/runner.py, deepseek_v41/vision.py);
2. the snapshot record carries the fields (crates/resin-core/src/metrics.rs);
3. the PyO3 constructor and getters carry them (crates/resin-py/src/metrics.rs), so the
   distributed gather's ``RunnerMetrics(**as_dict())`` round-trip keeps them;
4. the encoder writes ``resin:vision_images_total``, ``resin:vision_seconds_total`` and
   ``resin:vision_cache_hits_total`` (crates/resin-http/src/metrics_encoder.rs).

Story 07 moved the counters from the runner's step wrapper into the tower, because the tower is
where the align cache answers: a repeat that skips the launch must add no image and no second."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/runner.py").read_text()
VISION = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/vision.py").read_text()
CORE = (ROOT / "crates/resin-core/src/metrics.rs").read_text()
PY = (ROOT / "crates/resin-py/src/metrics.rs").read_text()
ENCODER = (ROOT / "crates/resin-http/src/metrics_encoder.rs").read_text()
STUB = (ROOT / "resin/_resin.pyi").read_text()


def _block(text: str, start: str, end: str) -> str:
    """The part of ``text`` from the first line containing ``start`` up to and
    including the first later line containing ``end``; empty when ``start`` is gone."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if start in line:
            for j in range(i + 1, len(lines)):
                if end in lines[j]:
                    return "\n".join(lines[i : j + 1])
            return "\n".join(lines[i:])
    return ""


def test_the_tower_times_its_launches_and_counts_its_images() -> None:
    body = _block(VISION, "def forward", "def _stage")
    assert body, "VisionTower.forward is gone"
    assert "time.perf_counter()" in body
    assert "self._tower_launches += 1" in body
    assert "self._tower_seconds += time.perf_counter() - started" in body
    # the clock wraps the tower: the cache-hit branch returns before it starts
    assert (
        body.index("self._cache_hits += 1")
        < body.index("started = time.perf_counter()")
        < body.index("self._tower_launches +=")
    ), "a cache hit would add tower seconds"


def test_metrics_snapshot_reports_the_vision_totals() -> None:
    body = _block(RUNNER, "def metrics_snapshot", "def bind_resources")
    assert "vision_images=images" in body
    assert "vision_seconds=seconds" in body
    assert "vision_cache_hits=hits" in body
    assert "tower.counts()" in body
    # the executor's native fields still ride along (the wrapper must not drop them)
    assert "native.forward_execution_seconds" in body
    assert "native.dp_attention_sync_wait_seconds" in body


def test_snapshot_record_and_python_boundary_carry_the_fields() -> None:
    record = _block(CORE, "pub struct RunnerMetricsSnapshot", "}")
    assert "pub vision_images: u64" in record
    assert "pub vision_seconds: f64" in record
    assert "pub vision_cache_hits: u64" in record
    # serde gives the distributed gather's dict round-trip its names; `as_dict`
    # must produce exactly what RunnerMetrics(**...) accepts
    assert "#[serde(default)]" in record
    assert "vision_images = 0, vision_seconds = 0.0," in PY
    assert "vision_cache_hits = 0" in PY
    assert "fn vision_images(&self) -> u64" in PY
    assert "fn vision_seconds(&self) -> f64" in PY
    assert "fn vision_cache_hits(&self) -> u64" in PY
    assert "vision_images: int = 0" in STUB
    assert "vision_seconds: float = 0.0" in STUB
    assert "vision_cache_hits: int = 0" in STUB


def test_encoder_emits_the_counters() -> None:
    runner_fn = _block(ENCODER, "pub fn runner(", "fn label(")
    assert '"vision_images_total"' in runner_fn
    assert '"vision_seconds_total"' in runner_fn
    assert '"vision_cache_hits_total"' in runner_fn
    assert "r.vision_images as f64" in runner_fn
    assert "r.vision_seconds," in runner_fn
    assert "r.vision_cache_hits as f64" in runner_fn
