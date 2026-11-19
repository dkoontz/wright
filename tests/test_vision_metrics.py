"""Story 11 guard: image work reaches /metrics. Hardware-free — no card, no checkpoint, no Rust
extension (``resin._resin`` is not importable on a machine without a built extension), so this
reads the source of each site the metric passes, the way tests/test_ds41_multimage_vision.py does.

The chain (goals/vision-tower/reports/story-validation-map.md, story 11 section):

1. the runner counts each tower pass in ``_forward_vision`` and reports the
   totals from ``metrics_snapshot`` (models/gaudi/resin_models_gaudi/deepseek_v41/runner.py);
2. the snapshot record carries the fields (crates/resin-core/src/metrics.rs);
3. the PyO3 constructor and getters carry them (crates/resin-py/src/metrics.rs), so the
   distributed gather's ``RunnerMetrics(**as_dict())`` round-trip keeps them;
4. the encoder writes ``resin:vision_images_total`` and ``resin:vision_seconds_total``
   (crates/resin-http/src/metrics_encoder.rs)."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNNER = (ROOT / "models/gaudi/resin_models_gaudi/deepseek_v41/runner.py").read_text()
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


def test_forward_vision_counts_images_and_seconds_around_the_tower() -> None:
    body = _block(RUNNER, "def _forward_vision", "return self.executor.forward")
    assert body, "_forward_vision is gone"
    assert "self._vision_images += len(meta)" in body
    assert "time.perf_counter()" in body
    assert "self._vision_seconds += time.perf_counter() - started" in body
    # the counters wrap the tower itself, not the whole step
    assert (
        body.index("started = time.perf_counter()")
        < body.index("self.model.vision.run")
        < body.index("self._vision_seconds +=")
    )


def test_metrics_snapshot_reports_the_vision_totals() -> None:
    body = _block(RUNNER, "def metrics_snapshot", "def bind_resources")
    assert "vision_images=self._vision_images" in body
    assert "vision_seconds=self._vision_seconds" in body
    # the executor's native fields still ride along (the wrapper must not drop them)
    assert "native.forward_execution_seconds" in body
    assert "native.dp_attention_sync_wait_seconds" in body


def test_snapshot_record_and_python_boundary_carry_the_fields() -> None:
    record = _block(CORE, "pub struct RunnerMetricsSnapshot", "}")
    assert "pub vision_images: u64" in record
    assert "pub vision_seconds: f64" in record
    # serde gives the distributed gather's dict round-trip its names; `as_dict`
    # must produce exactly what RunnerMetrics(**...) accepts
    assert "#[serde(default)]" in record
    assert "vision_images = 0, vision_seconds = 0.0" in PY
    assert "fn vision_images(&self) -> u64" in PY
    assert "fn vision_seconds(&self) -> f64" in PY
    assert "vision_images: int = 0" in STUB
    assert "vision_seconds: float = 0.0" in STUB


def test_encoder_emits_both_counters() -> None:
    runner_fn = _block(ENCODER, "pub fn runner(", "fn label(")
    assert '"vision_images_total"' in runner_fn
    assert '"vision_seconds_total"' in runner_fn
    assert "r.vision_images as f64" in runner_fn
    assert "r.vision_seconds," in runner_fn
