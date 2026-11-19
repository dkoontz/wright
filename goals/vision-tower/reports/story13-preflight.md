# Story 13 fail-fast start-up checks (card-free)

Worker 22 (task_93e203bbdc99). Repo b6ce5ec. Card-free: no ssh, no server, no
card. Everything here is provable from the source or from a test that needs no
card, and this report says which is which. No commit.

## Read this first

1. **A card-free test proves the checks; the checks themselves were not proven
   against a live boot.** A true end-to-end proof needs the card window that
   criterion 5 needs too. Criterion 4 is therefore marked from the tests, and
   criterion 5 is not run. See "What is left".
2. **This machine's prebuilt Rust extension is stale, and the Rust build fails
   on macOS.** `resin/_resin.abi3.so` (Nov 17) does not export `CachePool`, so
   `import resin` raises `ImportError`, and `cargo build -p resin-py` fails on
   any target: `slab_table.rs` and `logging.rs` call `libc`, which
   `crates/resin-py/Cargo.toml` declares only under
   `[target.'cfg(target_os = "linux")'.dependencies]`, and `http_replicas` is
   `cfg(target_os = "linux")` while `gaudi_gate.rs` needs it under
   `feature = "gaudi"`. That is pre-existing and not mine (both files come from
   953a08b). Consequence for the guard: a test that imports
   `resin_models_gaudi.deepseek_v41.model` cannot run here. See "Step-table
   guard" for how the guard is tested instead, and "Blocker" for the env.

## What a card-free start-up can prove, and where the hook is

`deploy/serving.py`'s `_validate` (line 419 before this change) is the earliest
hook on every start-up path: `main`, `main_models`, `main_layout` and
`serve_gaudi_ranks` all call it before a card is claimed, before
`require_checkpoint`, and long before the upload. It already called
`deploy/models.py`'s `validate_gaudi_options`, which knows batch size, drafts,
prefill chunk and cache types. A context-length check belongs exactly there; a
second one deeper in the model catches the name-set class. So the work is two
hooks, not one:

| Check | Hook | When |
|---|---|---|
| context above the preset; drafts above the checkpoint's block; the combos `validate_gaudi_options` owns | `serving._validate` → `models.validate_gaudi_options` | before `claim_card`, so with no card claimed and no weight read |
| a step table the programs name and `_Tables` does not lay out; a table that takes a weight's name | `DeepSeekV41Gaudi._check_step_tables` | in `__init__`, **before** `self._load(barrier)`; the weight-name half runs again after it |

## The context bound: what is provable, and what is not

I checked the predecessor's lead first: **no rope or graph cap exists in code.**
[`resin/models/deepseek_v41/config.py`] reads
`rope_original_max_position` from the checkpoint's YaRN scaling and
[`deepseek_v41/rope.py`] uses it only to shape the frequency curve — no
comparison to the serving context appears anywhere in the family. A search for
`original_max_position` finds one hit, in the research report itself. So a rope
cap would be an invented number, and I did not use one. The same is true of the
graphs: `kmax`, `pages` and `kb` (`model.py:401-408`) scale with
`max_seq_len` and no builder rejects a large one.

What *is* pinned is one context per preset. `ModelSpec.context_length`
(`deploy/models.py:66`) is the only context a preset has, `choose_preset`
(`detect.py:113-121`) selects a long-context preset for a long GLM context
(`glm5_3_flash-gaudi2-256k`), and nothing else consumes a longer one. Story 13
also puts "contexts above the preset's pinned context length" out of scope.
So the bound I validate is **the preset's pinned context**: `check_context_length`
refuses a `--context-length` above it and says to serve a preset that pins the
longer context. No new number enters the repository.

Two honest limits of that bound:

- A shorter context is accepted, as it should be: the tables grow with the
  context, and a smaller one is the same geometry, smaller.
- The bound says "the preset was built for this size", not "this size fits the
  cards". Fitting stays where it is (row 25 of the research report): free
  memory measured after the weights.

Criterion 4 also names "a cache capacity check". That one cannot move earlier,
and I did not pretend otherwise: the arena's capacity *is* the memory the
weights leave free (`model.py:438-441`, `runner.py:158-166`), so no card-free
check can compute it. What can be checked before the upload is the geometry the
capacity feeds — the context bound above — plus the KV-pool and fit reports
that already exist (`estimate_kv_pool`, `_startup_problem`), which stay where
they are.

## Step-table guard

`540e88b` made `_embed_names` shared. It left each program builder naming
`tok` and `meta` by hand in its own `head` dict, which is why the shared
builder fixed one gap and not the class. This change makes the naming a
declaration:

- `HEAD_TABLES = ("tok", "meta")`, `LAYER_TABLES = ("rows", "lat")` and
  `VIT_TABLES = ("vit.vmeta",)` are the one naming; `_table_head(s)` builds the
  shared head from the first, both builders take the second by layer index, and
  `_embed_names` adds the third for a vision build.
- `_check_step_tables()` runs in `__init__` before the load: every shape's
  `_Tables` must contain that naming — the head tables, `rows.N` and `lat.N`
  for every backbone layer and DSpark stage, and the vision tables — and with
  the weights in no table may take a weight's name (`_op` asks the program's
  names first, so a clash reads the wrong region with no error — the research
  report's Risk 1). I checked the current weight names against the current
  table names: no clash today.
- The `unbound X` message now says when the name is a step table, so the next
  one points at the fix.

`_Tables` construction moved from `attach()` to `__init__`, after `geo`,
`stages`, `pages`, `engram_layers` and the Engram mode are set. I checked that
nothing it reads changes in between: `geo.with_slab_rows` (`cache.py:111-118`)
changes only the slab rows, and `geo` enters `_Tables` through `owners`,
`ratios` and `pending_owners`, none of which depend on the slab rows. The
table buffer itself stays in `attach`. Card-free tests of the model's programs
build their own `tables` dicts, so the move does not reach them.

## How each rule is tested

`tests/test_startup_preflight.py` (new, 13 tests) — a pass case and a fail case
per rule, matching `tests/test_deploy_models.py` and `tests/test_gaudi_cli.py`:
direct calls on the validator, plus tests that run
`serving._validate(parser, args, spec)` with a recorded `parser.error`. Rules:
context above/below/at the preset, drafts within/above the checkpoint's
`dspark_block_size`, drafts beyond the preset's own range, an unreadable
checkpoint left to the runner, four combos the runner rejects, and the server's
own entry point for each.

The step-table half is tested twice, because of the import problem:
`tests/test_ds41_draft_binds.py` (5 tests, source-level, runs everywhere) checks
that one declaration feeds the helpers and the guard and that every name is one
`_Tables` lays out; `test_startup_preflight.py` also calls
`_check_step_tables` on a fake model and asserts its messages. That last test
imports `resin_models_gaudi.deepseek_v41.model`, so it skips on this machine
(see "Read this first") and runs on CI, where the extension builds.

Results on this machine: `tests/test_ds41_draft_binds.py` 5 passed;
`tests/test_startup_preflight.py` 13 passed with the local shim in place of the
stale extension, and 10 failed / 2 passed / 1 skipped without it (the 10 are
`import resin` failures, not mine: the same 10 tests of
`tests/test_deploy_models.py` fail the same way on a stashed baseline). `ruff
check` and `ty check` pass. `tests/test_deploy_models.py`,
`tests/test_wright_cli.py` and `tests/test_lazy_imports.py` fail identically
before and after my change (the stale extension; I compared against a stashed
baseline).

## Where in the start-up order

`wright -m CKPT -c 262144` on the 8-card preset: detect → preset →
`server_arguments` → `serving.main`/`serve_gaudi_ranks` → **`_validate`
(refused here, exit 2, no card claimed)** → `require_checkpoint` →
`visible_cards` → `check_gaudi_ranks` → rank spawn → device open → `_load`
(the 21 minutes) → `attach` → recipes → `_program`/`_draft_program` →
`build_executor`. The model's own `_check_step_tables` sits just before
`_load`, so the naming class is caught even by a caller that skips the
server's checks (a bench, a direct runner use).

## Blocker (for the coordinator, not blocking this task)

The Rust extension cannot be built or imported on this macOS host. Card-free
work that imports `resin` is limited to what a MagicMock of `resin._resin`
lets through, and I used such a shim in `/tmp` only to run tests here; nothing
in the repository depends on it. CI builds the extension on Linux and macOS,
so CI is unaffected. Fixing the build (`libc` under the right targets,
`http_replicas`' gate) is a separate change.

## Files, and one MODIFICATIONS.md line

`deploy/models.py`, `deploy/serving.py`,
`models/gaudi/resin_models_gaudi/deepseek_v41/model.py`,
`tests/test_ds41_draft_binds.py`, `tests/test_startup_preflight.py` (new),
`CHANGELOG.md`, `MODIFICATIONS.md`, the story file, and this report.
`MODIFICATIONS.md` gains one line: `deploy/serving.py` is an upstream Resin
file (`git show e5e5754:deploy/serving.py`) that Wright had already changed
without recording it; `deploy/models.py` was already listed. My own edits to
both are inside existing functions plus new functions, but the notice's
duty (section 4(b) of Apache-2.0) is owed for the file as a whole, so the
listing is corrected here.

## What is left

- Criterion 5, the boot matrix {drafts 0, 5} x {text, image} on typhon, with
  each cell's run time in `goals/vision-tower/evidence/`: pending the card
  window. That run also gives criterion 4 its live proof, and it must say
  whether the refused start-ups really exit before the upload.
- Criterion 1 and 2 (drafts 1..5 reaches ready; an image answers the same with
  drafting on): pending the same window.
- The Rust build on macOS, if card-free work is to keep happening here.
