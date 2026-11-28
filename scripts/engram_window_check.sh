#!/bin/sh
# Gaudi 2 host, which is also a Linux host: one pass gives the compile checks and the card checks.
# Run from the root of the wright checkout, on branch engram-offload at 3af27f9.
set -e
cd "$(dirname "$0")/.."

echo "=== 1. build the Rust extension (compiles resin-py for the first time)"
uv run python scripts/rust_build_and_types.py

echo "=== 2. workspace clippy and tests (resin-py does not build on macOS; this is its first compile)"
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace

echo "=== 3. Python checks"
uv run --no-sync ruff check .
uv run --no-sync ty check
uv run --no-sync python -m pytest -q tests/test_deepseek_v41_engram_store.py \
    tests/test_deepseek_v41_engram_stage.py tests/test_deepseek_v41_engram_gather_index.py \
    tests/test_deepseek_v41_engram_upload.py tests/test_deepseek_v41_engram_host_ids.py

echo "=== 4. kernel compile and the card checks (needs tpc-clang and the Synapse SDK)"
uv run --no-sync python -m pytest -q models/gaudi/tests/test_ds41_engram_upload.py \
    "models/gaudi/tests/test_ds41_kernels.py::test_engram_gather_and_gate"

echo "=== done: compare any failure against the same command at 7dcfa10"
