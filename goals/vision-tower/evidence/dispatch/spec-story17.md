# Dispatch spec — story 17: refuse a request past the aligner region

You are implementing `goals/vision-tower/17-refuse-a-request-past-the-aligner-region.md` in a
Wright worktree. Read that story first, then the coordinator decisions in
`goals/vision-tower/evidence/dispatch/decisions.md` (sections 1, 2 and 4 bind you).

## Target

Add an admission-time refusal, in front of any card work, for a request whose images need more
aligner rows in one step than the region holds.

The site is `render_request` in `crates/resin-py/src/recipe.rs` (around line 529), right after the
prepared media is in hand. `Prepared.images` already carries `n_vit_h` and `n_vit_w`
(`crates/resin-recipe/src/media/deepseek.rs:37-38`), so no decode, resize or second `token_count`
call is needed.

The row count per image is `ceil(n_vit_h / 3) * ceil(n_vit_w / 3)`; sum it over the request and
refuse when the sum exceeds the limit. Note that `render_request` has two paths to the prepared
value (the media preparation cache and a fresh `media_preprocess::process`); the check must run
for both, so put it where the `Arc<Prepared>` is in hand, not inside the uncached branch only.

## The limit is a recipe parameter (decision 2)

`DeepSeekV41RecipeParams` (`crates/resin-recipe/src/deepseek.rs:280`) gains
`align_rows: Option<usize>`, defaulting to the media config's `max_image_tokens` (1024 today).
Put the resolution and the check next to the media config so the DeepSeek recipe owns it; other
recipes are out of scope and must not gain the check.

Also add a hardware-free test that pins `MAXLL` in
`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py` to the default `max_image_tokens` of
`media::deepseek::Config`, so the engine constant and the recipe limit cannot drift apart without
a failing test. There is an existing pattern for reading Rust constants from Python in
`scripts/check_vision_pin.py` (`engine_geometry`) and `tests/test_deepseek_vision_pin.py`; a
simple source-level assertion is fine, but it must break if either number moves alone.

## The refusal message

One sentence, plain English, that an app developer can act on in one pass. It must carry:

- the rows the request needs,
- the limit that applies,
- that the limit is per step (the aligner region is rewritten every step), and that it comes from
  `max_image_tokens`, so one image always fits and the overflow is a sum over the request's
  images.

It must not say only "too many images". Follow `qwen3_5/model.py:617-619` for tone: number first,
limit second. Suggested shape (adjust wording, keep the facts):

    the request's images need 1183 aligner rows in one step, and one step's aligner region holds
    1024 (max_image_tokens): one image always fits, several images stack, so send fewer images per
    request

Raise it as `PyValueError` via the existing error path so it becomes
`GenerationEvent::Rejected`, HTTP 400 `invalid_request_error`, with the server intact. Do not add
new plumbing for that mapping. Do **not** add the check to `VisionTower.forward`, and do not
change `MAXLL`.

## Evidence required

Hardware-free tests, in the existing style (`tests/test_ds41_multimage_vision.py` is card-free and
loads source with `ast`; `crates/resin-recipe` unit tests are Rust):

1. A row sum past the limit is refused, and the message carries both numbers.
2. A sum equal to the limit exactly (4 x 672 x 672 = 1024 rows) is accepted. Pick the case from
   the story's acceptance criteria and keep it as a table of grids, so no card, checkpoint or
   decode is needed.
3. A single maximum image (1024 rows) is accepted: the check must never reject one image.
4. The `MAXLL` / `max_image_tokens` pin test.
5. If you touch the DeepSeek recipe params, the existing serde/deny_unknown_fields tests must
   still pass, and `align_rows` must be documented where the other params are.

## Documentation

- `docs/vision-examples.md` currently states the limit as a known defect ("is not merged at all").
  Rewrite that section to state the rule from the client's side: how to size a request, that the
  limit is rows in one step, and that exceeding it is now a 400 with numbers. Keep the worked
  examples and their evidence table valid; state the limit next to them.
- `CHANGELOG.md`: replace the "Known limit: images past one step's aligner region are dropped"
  entry with the fixed behaviour (a refusal at admission, HTTP 400). Short imperative prose.
- Leave `goals/vision-tower/PROGRESS.md` to the coordinator; do not edit it.

## Checks you must run and report

- `cargo test --locked -p resin-recipe` (this host builds it).
- `cargo clippy --locked -p resin-recipe --all-targets -- -D warnings`.
- `cargo fmt --all --check`.
- `uv run --no-sync ruff check .` and `uv run --no-sync ty check`.
- `uv run --no-sync python -m pytest -q` on the card-free tests you can run.

`resin-py` does **not** compile on macOS and the venv's `resin/_resin.abi3.so` is stale, so any
test that imports `resin` fails here with `ImportError: cannot import name 'CachePool'`. That is
the environment, not your change. If a test you need falls in that group, say so explicitly,
state which test it is, and mark that verification as pending on a Linux host. Do not fake it and
do not edit the installed `.so`.

A non-zero exit from a check you cannot run for that reason is not a task failure, but it must be
reported as a specific, named gap.

## Constraints

- Do not run Gaudi tests, servers or benchmarks. No card work.
- Do not stop or touch the production server on typhon.
- Do not edit `goals/vision-tower/PROGRESS.md`, story 18's files, or
  `models/gaudi/resin_models_gaudi/deepseek_v41/model.py` (worker B owns those).
- Follow the repository AGENTS.md conventions: absolute imports, ruff rules, `ty` not mypy,
  plain English commits. Commit as the user (`David Koontz <david@koontzfamily.org>`), short
  imperative subject. Do not add an agent signature or "Generated with" footer.
- Files you may edit: `crates/resin-recipe/src/media/deepseek.rs`, `crates/resin-recipe/src/deepseek.rs`,
  `crates/resin-py/src/recipe.rs`, `tests/` (new and existing card-free tests),
  `docs/vision-examples.md`, `CHANGELOG.md`, and `MODIFICATIONS.md` if you change an upstream
  Resin file.

## Report back

State: the files changed, the exact refusal message text, the test names and what each proves,
every check you ran with its result, and every check you could not run with the reason. Name any
place where the story's text and the code disagreed.
