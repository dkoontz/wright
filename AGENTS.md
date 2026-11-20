# AGENTS.md — Wright

Wright is an inference engine for Intel Gaudi 2. It serves LLMs over an
OpenAI-compatible HTTP server. Supported models include Qwen3.8-27B,
GLM-5.3-Flash, DeepSeek-V4.1-Flash, Mistral-Large-4 (GGUF), and Qwen3.5
dense models.

Wright is a fork of [Resin](https://github.com/ekzhang/resin) at commit
`2638d85`. Wright keeps the Rust Engine, cache, scheduler, recipes, and HTTP
server. Wright removes the CUDA backend, its models, and its deployment. Every
change to an upstream Resin file must be listed in `MODIFICATIONS.md`.

License: AGPL-3.0-only, or a commercial license (see `COMMERCIAL.md`).

## Architecture in brief

The Rust Engine owns scheduling and memory. The Python runner owns the model
weights and the kernels. The Engine gives each forward pass a frozen
`BatchPlan` with token IDs and page indices. The boundary is asymmetric on
purpose: keep scheduling complexity in Rust, keep the runner simple.

Read `docs/architecture.md` first, then `RESIN.md`, then the topic docs
(`scheduler.md`, `cache-pool.md`, `kernel-boundary.md`, `distributed.md`,
`logprobs.md`, `metrics.md`, `numa.md`).

## Layout

| Path | Contents |
|---|---|
| `crates/resin-core/` | Headless `EngineCore<P>`: scheduler, paged cache pool, prefix reuse, metrics. No Python. |
| `crates/resin-gaudi/` | Native Gaudi step code: TPC kernel glue, sampling, speculative decode, per-model step programs (qwen, glm, ds41). |
| `crates/resin-http/` | Native HTTP server: OpenAI and Anthropic protocols, streaming. |
| `crates/resin-recipe/` | Native conversation rendering, incremental parsing, media preparation. |
| `crates/resin-py/` | PyO3 bindings for the core. Built into `resin._resin`. |
| `resin/` | Python package: engine backend (`backend/`), distributed transport (`server/`), model-agnostic model code (`models/`), `bench.py`, `protocols.py`. |
| `models/gaudi/` | The `resin-models-gaudi` package: Gaudi 2 runners, arenas, Synapse runtime, TPC-C kernels, GGUF reader, per-model dirs (`qwen3_5`, `glm5_3_flash`, `deepseek_v41`, `mistral_large4`, `qwen4_exp`). Provides the `wright` command. |
| `models/torch/` | CPU reference models (`resin-models-torch`), used by tests. |
| `deploy/` | `models.py` (the model registry: pinned checkpoints, card counts, presets), `serving.py` (the server), `gaudi_cli.py` (shared flags), `systemd/`. |
| `scripts/` | `bench.py` (Engine throughput), `check_server.py` (endpoint qualification), `sweep.py`, `plot_bench.py`, and other tools. See `docs/scripts.md`. |
| `tests/` | Hardware-free Python tests plus fixtures. `models/gaudi/tests/` needs Gaudi cards, except a few CPU-only files. |
| `docs/` | Design and operations docs. |
| `goals/` | Numbered task lists for in-flight work (for example `goals/vision-tower/`). |
| `CHANGELOG.md` | Per-version changes. Update it with user-visible changes. |

## Commands

Set up the environment (uses `uv`, Python >= 3.11):

```bash
uv sync --locked --no-default-groups --group gaudi-dev   # development
```

Build the Rust extension into the virtual environment:

```bash
uv run python scripts/rust_build_and_types.py   # maturin develop + stub refresh
```

Run checks that work without Gaudi hardware (this is what CI runs). The workspace-wide
Rust checks need a Linux host: `resin-py` does not compile on macOS, because parts of it
are gated to Linux (`target_os = "linux"`) while some of their dependencies are
referenced on every platform (`resin-gaudi` alone is portable and builds on a mac). A
stale `resin/_resin.abi3.so` from an older build makes some tests in `tests/` fail to
import on a mac; that is a missing build, not a code defect. On a non-Linux host, run
`cargo clippy --locked -p resin-gaudi` and `cargo test --locked -p resin-gaudi`, plus the
ruff and ty checks below.

```bash
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
uv run --no-sync python -m pytest -q tests \
    models/gaudi/tests/test_gguf.py models/gaudi/tests/test_ml4_cache.py \
    models/gaudi/tests/test_qwen_checkpoint.py \
    models/gaudi/tests/test_sampling_plan.py models/gaudi/tests/test_trace.py \
    --ignore=tests/recipe_fuzz --ignore=tests/test_backend_plans.py ...
uv run --no-sync ruff check .
uv run --no-sync ty check
```

See `.github/workflows/python-checks.yml` for the exact list. Many `tests/`
files import packages outside the `gaudi-dev` group (transformers, torch) and
need the full `dev` group: `uv sync --locked`.

Serve a model (on a Gaudi 2 host):

```bash
uv run wright --model <checkpoint-directory>   # or: uv run python scripts/serve_local.py --model KEY
```

## Conventions

- Python: ruff (rules E4, E7, E9, F, I, TID252), no relative imports,
  absolute imports everywhere. Type-check with `ty`, not mypy. Python 3.11
  target.
- Rust: pinned toolchain in `rust-toolchain.toml` (1.99.1). Clippy must pass
  with `-D warnings`. Format with rustfmt.
- Tests: name files `test_*.py`. Put hardware-free tests in `tests/`, Gaudi
  kernel tests in `models/gaudi/tests/`. Use the torch models in
  `models/torch/` for tests that must run without cards.
- Model-specific configuration belongs in `deploy/models.py`, not in scripts.
- Do not run Gaudi tests, servers, or benchmarks unless the machine has Gaudi
  cards. This repository is often edited on machines without the hardware.
- Commit and changelog style: short imperative subject lines, plain English
  prose throughout the repository.

## Hardware notes

Gaudi 2 serving needs the HabanaSynapse stack (`habanalabs-graph`,
`habanalabs-tools` for `tpc-clang`), not Habana's PyTorch. Torch is installed
CPU-only and runs only the Gloo control plane. See `docs/install.md`.
