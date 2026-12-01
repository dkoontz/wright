# Scripts and deployment modules

Run commands from the repository root. The shared entry points are the `wright` command for
serving, `scripts/bench.py` for Engine performance, and `scripts/check_server.py` for endpoint
qualification. Model-specific configuration belongs in `deploy/models.py`.

## Scripts

| File | Purpose |
| --- | --- |
| [bench.py](../scripts/bench.py) | Construct a registered runner on this host's cards; sweep prefill contexts and decode batches through `resin.bench`; save JSONL, plots and Perfetto traces. `--grid cross` measures the cross grid of contexts and stream counts in one load and reuses its prompts; `--draft-tokens 0,K` measures DeepSeek-V4.1-Flash with DSpark off and on in one load. Refer to [The cross grid](performance.md#the-cross-grid). |
| [sweep.py](../scripts/sweep.py) | Measure prefill and decode by context length with llama-benchy against a real server, and run GPQA Diamond. `--url` measures a server that already runs and starts none, which needs one `--only` configuration and a tokenizer. |
| [batch_sweep.py](../scripts/batch_sweep.py) | Run `bench.py` on real text across batch sizes and draft settings. |
| [fetch_bench_corpus.py](../scripts/fetch_bench_corpus.py) | Fetch the pinned English and code passages for the real-text benchmarks. |
| [plot_bench.py](../scripts/plot_bench.py) | Plot prefill latency versus input throughput and decode interactivity versus output throughput. Actual committed output is the default; acceptance projections are explicit. |
| [merge_bench_traces.py](../scripts/merge_bench_traces.py) | Merge per-rank prefill/decode traces, align timestamp bases and isolate process/flow IDs for Perfetto. |
| [serve_local.py](../scripts/serve_local.py) | Serve one registry model by preset name (`--model KEY`) through the native HTTP server. The `wright` command finds the preset from the checkpoint instead. |
| [check_server.py](../scripts/check_server.py) | Qualify an existing HTTP endpoint: JSON/SSE, logprobs, concurrency, prefix hits, context/TTFT, optional media/reasoning, MMLU subset and stress/recovery. Writes a pass/fail/skip report. |
| [check_dsml.py](../scripts/check_dsml.py) | Ask a served DeepSeek-V4.1 model for tool markup that must not fail the request: a parameter tag with a space before its closing bracket, and a turn whose call has no parameter tag, which the parser must end instead of refusing. |
| [check_vision_pin.py](../scripts/check_vision_pin.py) | Check a DeepSeek-V4.1-Flash checkpoint copy against the pinned vision build: revision, the 259 `vision.*` tensors and their shard, and every `config.json` vision value against the engine's geometry source. See [the pinned DeepSeek vision build](deepseek-vision-build.md). |
| [probe_vision_turns.py](../scripts/probe_vision_turns.py) | Probe a running vision server with one small generated image per turn, then ask about each image by position (`--ask-index`). Reports the status, the graded answer, the token usage and the vision counters of every turn, which shows the first image a conversation or a request stops reading. See [the aligner region cap](../goals/vision-tower/reports/aligner-region-cap.md). |
| [build_gaudi.sh](../scripts/build_gaudi.sh) | Build the checkout on a Gaudi 2 host: tool checks, `uv sync --locked`, and the native extension. `--dev` picks the `gaudi-dev` group and refreshes the type stubs. |
| [sync-typhon.sh](../scripts/sync-typhon.sh) | Development sync: publish this checkout's *committed* code to the Typhon vision deployment at `~/inference/wright-vision/ds4.1/repo` through git, then rebuild there. The deploy ends equal to one commit, file for file, so a deleted source file and a server-side hand edit cannot survive. Refuses while a `wright` server runs and refuses an unpushed or uncommitted edit. Names every file it changes, compares contents (not timestamps), and moves the recipe cache aside, since git cannot reach it outside the repo. Build state survives: `.venv`, `target/`, `artifacts/`, `resin/_resin.abi3.so` and the 3.12 venv backup. `--report` and `-n` write nothing. `--branch NAME` publishes NAME into that checkout from any other branch, and `--deploy DIR` names another deployment root, so one host can hold a deploy per branch. Tested by `tests/test_sync_typhon_script.py`. |
| [purge-typhon-deploy.sh](../scripts/purge-typhon-deploy.sh) | Rename aside every cache and residual a test deploy can replay (the deploy's `RESIN_GAUDI_CACHE`, the shared `~/.cache/resin/gaudi`, the dev-tool recipe root, Synapse logs, a stale `serve.pid`), so a boot provably compiles everything instead of loading old recipes. Refuses while a server runs; `--list` shows the manifest. Tested by `tests/test_purge_typhon_deploy_script.py`. |
| [gap_bench.py](../scripts/gap_bench.py) | Start streams that decode on a real server. Send one long prompt. Record the longest gap of each stream and the TTFT of the prompt, for each `--decode-share` and `-b` setting. |
| [mixed_load_bench.py](../scripts/mixed_load_bench.py) | Attach to a real server and measure prefill at one request, decode at four requests, and the decode rate of two long streams while one and then two large prompts prefill. One sampler records the rate each interval for the whole mixed section, so the windows during prompt processing are part of the result. |
| [stress_http.py](../scripts/stress_http.py) | Standalone bounded HTTP load/protocol/disconnect/recovery checks, plus the reusable client/parser/reporting machinery used by `check_server.py`. |
| [qwen35_mtp_fp8.py](../scripts/qwen35_mtp_fp8.py) | Add the MTP weights of a dense Qwen3.5 checkpoint to its FP8 directory. |
| [bench_startup.py](../scripts/bench_startup.py) | Measure cold `resin` and Torch backend imports in separate fresh processes. This measures Python startup, not model loading or inference. |
| [lfm2_chat.py](../scripts/lfm2_chat.py) | Minimal CPU example: render a fixed LFM2 conversation with the native recipe and stream one Engine completion. |
| [lfm2_serve.py](../scripts/lfm2_serve.py) | Minimal CPU example: serve the Torch LFM2 runner through the native HTTP server on localhost. |
| [rust_build_and_types.py](../scripts/rust_build_and_types.py) | Development build: build the Rust extension with generated stubs, normalize stubs and format them. |
| [normalize_stubs.py](../scripts/normalize_stubs.py) | Add property types, protocol bases and imports missing from generated native bindings. Called by the build script. |
| [cloc.py](../scripts/cloc.py) | Count production Rust/Python code using Tokei, excluding tests and grouping the report by package. |

## Deployment modules

| File | Purpose |
| --- | --- |
| [models.py](../deploy/models.py) | Shared checkpoint revisions/inventories, card and topology defaults, runner and recipe factories, and engine warmup. |
| [serving.py](../deploy/serving.py) | The server: settings, checks before the load, card selection, and one process per card for multi-card presets. |
| [gaudi_cli.py](../deploy/gaudi_cli.py) | The command-line settings that the server and the benchmark share. |
| [logs.py](../deploy/logs.py) | Log setup for the server and its ranks. |
| [checkpoint_cache.py](../deploy/checkpoint_cache.py) | Validate checkpoint file inventories and atomically publish/require completion markers. |
| [systemd/wright.service](../deploy/systemd/wright.service) | A systemd unit for the server. |
| [__init__.py](../deploy/__init__.py) | Package marker for shared deployment imports. |

Reusable numerical tests are in `tests/`, `models/gaudi/tests/` and `models/torch/tests/`.
Performance measurement lives in `resin.bench`, with command-line orchestration in `scripts/`.
