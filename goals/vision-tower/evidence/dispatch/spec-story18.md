# Dispatch spec — story 18: vision memory is not in the reserve

You are implementing `goals/vision-tower/18-vision-memory-is-not-in-the-reserve.md` in a Wright
worktree. Read that story first, then the coordinator decisions in
`goals/vision-tower/evidence/dispatch/decisions.md`; decisions 1, 3 and 4 bind you. Decision 2
(the admission limit) belongs to the other worker: do not implement or change it.

## Target, part A: the reserve carries the vision cost

`workspace_reserve` (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:533`) is the bytes kept
out of the KV arena. It has no vision term. Add one, owned by `VisionTower`, which knows `MAXLL`:

```python
V(MAXLL) = 47,366,144 + 204,800 * MAXLL      bytes per rank
```

Use decision 1 for the derivation. **Do not** copy the story's `103,219,200 + 204,800 * MAXLL`:
that constant is 53,304,448 bytes too high against the code's own malloc arguments. The slope
(204,800 = 8-slot cache 163,840 + region 20,480 + abuf padding 20,480) is correct.

The term must be computed from the constants the buffers are actually allocated from
(`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py:275-282`), not from a second copy of the
literals, so the number cannot drift from the mallocs. `workspace_reserve` adds it when
`self.cfg.vision` is set. Do not subtract it inside `attach`: that would cover only one of the
three fit paths.

The three paths then see the same number with no further change, because each already reads the
property: `model.attach` (`model.py:470`), `plan_shared_arena`'s
`reserve=max(runner.model.workspace_reserve ...)` (`deploy/serving.py:1008`), and
`safe_shared_handoff`'s summed reserves (`deploy/serving.py:1598-1605`). Verify that by reading
them; report if any path needs a change.

## Target, part B: refuse at start-up, before the weight upload

Add the check `qwen3_5` already has (`models/gaudi/resin_models_gaudi/qwen3_5/model.py:617-619`):
when the vision cost alone exceeds the reserve, raise `MemoryError` naming both numbers.

- It must run in `DeepSeekV41Model.__init__` **before** `self.w = ... self._load(barrier)`
  (`model.py:433`), so an operator does not wait out the weight upload (the file calls it 21
  minutes). `_check_step_tables` at `model.py:428` is the existing precedent for a check that runs
  before the weights.
- It must not be a `SynapseError` from `rg_malloc`.
- Message shape: name the vision bytes, the reserve, and the aligner rows, so the operator can act.

## Target, part C: the per-step sum, over the batch (decision 3, second half)

Story 18's sixth acceptance criterion asks that the row count checked against the region be the
sum over the selected requests, not one request's rows. Admission cannot see more than one
request, so the only place that sees the batch is the runner's `check_plan`
(`crates/resin-py/src/gaudi_ds41.rs:795`), which already refuses a text-only build's image plan
with `PyNotImplementedError` as "the last line".

Add a guard there that sums `h * w` over every image of every `plan.media` entry and refuses with
`PyValueError` when the sum exceeds the region's rows. Two details that matter:

- `plan.media` is one `Option` per row (see the comment at `gaudi_ds41.rs:807`), and each media
  object carries a list of images. You cannot read `n_vit_h`/`n_vit_w` from Rust directly; the
  values the step uses are the tower's own `meta` rows (`VisionTower.meta`, `vision.py:430`),
  which are already computed by `_forward_vision` (`deepseek_v41/runner.py:313`) before
  `set_media` is called. Choose the narrowest correct seam and say in your report which you chose
  and why: either pass the summed rows to the executor alongside `set_media`, or check in
  `_forward_vision` before the tower runs. **Do not** make it a `SynapseError`, and do not raise
  from the tower's `forward`.
- A refusal here is a step refusal, not an admission refusal. With decision 3's change (the other
  worker's), a step the Engine classified as refused reaches the client as HTTP 400. Without it,
  it is a 500. Coordinate by keeping your message text free of HTTP/protocol wording so the
  other worker's mapping applies unchanged.

If you conclude the guard cannot be placed correctly without the other worker's change landing
first, say so and stop rather than guessing.

## Evidence required

Hardware-free tests (no card, no checkpoint, no decode):

1. `workspace_reserve` with vision is larger than the same build without vision by exactly the
   vision bytes, and grows by exactly 204,800 bytes per added aligner row. Derive both from the
   constants; a test that hardcodes 298 MiB or 103,219,200 is wrong.
2. The shared-arena path: a two-model card plan with a vision build produces a smaller capacity
   than the same plan without vision, by at least the vision cost. `tests/test_gaudi_arena.py` is
   the existing style (dry device, no card).
3. `MAXLL` set so large that `V(MAXLL)` exceeds `workspace_reserve` raises `MemoryError` naming
   both numbers, and does so before the weight upload. Prove "before the upload" structurally
   (the check precedes the `_load` call) because a full construction needs a checkpoint.
4. The batch sum: a two-request step whose images together exceed the region is refused, and a
   one-request step that fits is not. Name the test after the fact it pins.

## Documentation

- `CHANGELOG.md`: replace the "Known limit: the vision buffers are not counted in the KV reserve"
  entry with the fixed behaviour. Short imperative prose.
- Correct the story file `goals/vision-tower/18-vision-memory-is-not-in-the-reserve.md` where its
  numbers disagree with the code: the `V` formula and constant, the 298 MiB share, the
  `MAXLL = 16863` row, the "60 slabs", and the "200 MiB" figure for 1024 -> 2048 rows (it is
  204,800 * 1024 = 200 MiB, which is right; keep it but state it from the corrected formula).
  Add a short "Correction" note explaining that the coordinator's decision 1 fixed the constant.
- Leave `goals/vision-tower/PROGRESS.md` to the coordinator; do not edit it.

## Checks you must run and report

- `cargo test --locked -p resin-gaudi` and `cargo clippy --locked -p resin-gaudi --all-targets -- -D warnings`.
- `cargo fmt --all --check`.
- `uv run --no-sync ruff check .` and `uv run --no-sync ty check`.
- `uv run --no-sync python -m pytest -q` on the card-free tests you can run.

Two environment facts on this host:

- `resin-py` does **not** compile on macOS, so `cargo test -p resin-py` is unavailable and any
  change you make in `crates/resin-py/src/gaudi_ds41.rs` cannot be compiled here. Say so plainly
  and mark that verification as pending on a Linux host.
- The venv's `resin/_resin.abi3.so` is stale, so tests that import `resin` fail with
  `ImportError: cannot import name 'CachePool'`. `tests/test_gaudi_arena.py` is in that group.
  Report it as a named gap; do not fake it and do not touch the installed `.so`.

A check you cannot run for one of those reasons is a reportable gap, not a task failure. A check
that runs and fails is your change's problem.

## Constraints

- Do not run Gaudi tests, servers or benchmarks. No card work.
- Do not stop or touch the production server on typhon.
- Do not edit `goals/vision-tower/PROGRESS.md`, story 17's admission check, or
  `crates/resin-py/src/recipe.rs` (worker A owns those).
- Follow repository AGENTS.md conventions. Commit as the user
  (`David Koontz <david@koontzfamily.org>`), short imperative subject. No agent signature.
- Files you may edit: `models/gaudi/resin_models_gaudi/deepseek_v41/model.py`,
  `models/gaudi/resin_models_gaudi/deepseek_v41/vision.py`,
  `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py`, `crates/resin-py/src/gaudi_ds41.rs`,
  `crates/resin-gaudi/src/ds41/mod.rs` if a Rust-side change is needed, `tests/`, `deploy/serving.py`
  only if a path genuinely needs it, `CHANGELOG.md`, `MODIFICATIONS.md` for any upstream file.

## Report back

State: the files changed, the exact `V(MAXLL)` expression and its value at `MAXLL = 1024` and
2048, the start-up `MemoryError` text, where the batch-sum guard lives and why there, the test
names and what each proves, every check you ran with its result, and every check you could not
run with the reason.
