# Vision tower work log

In-progress work on goals/vision-tower, newest first, each entry naming its author. Raw
reports live in `reports/`. A synthesis entry collapses them when more than two pile up.

## 2026-11-28 — The typhon sync went through git (pi worker)

The rsync path on `vision-tower` was eight lines: one `rsync -a`, no guard, no report, no
`--delete`. Four gaps could leave typhon built from a tree nobody reviewed, and none printed
anything. `scripts/sync-typhon.sh` now uses git, which closes three by construction.

- **No deleted file survives.** The deploy ends equal to one commit, file for file. rsync without
  `--delete` left `reports/story07-align-cache.md` on typhon, a 162-line prefix of the tracked
  215-line report under `goals/`.
- **No server edit rides along.** `git reset --hard` writes committed bytes over tracked and
  untracked paths alike, so an untracked path is no longer a place a hand edit can hide.
- **No stale-by-timestamp skip.** rsync `-a` decides on size and mtime. Git compares contents.
- **No unreviewed commit.** A boot traces to one hash, because git publishes commits, not a working
  tree. The script refuses an uncommitted or unpushed edit, and refuses while a `wright` server
  runs. rsync did neither, and syncing during a boot moved `runner.py` under a live step.

The fourth gap is outside git's reach: `cache/` sits beside `repo/`, so a boot replays a recipe
built from a source file the commit deleted. The script renames it aside, and `--keep-cache` opts
out. The price came from the boot reports, not a guess: `352 compiled, 0 from the cache` in 2 to
4 s, kernels 20 s either way, against a weight load of 18 to 25 min. The deploy held 111 MB across
704 recipes. Clearing it is cheap, and it is the only way to make a boot prove it read this source.

Three mechanics took measurement to get right, each tested in a scratch repo:

- `checkout -B`, `pull` and `stash push -u` all **stop** at an untracked file the target tracks.
  `reset --hard` does not, so the script moves the true extras aside first and resets second.
  Order matters. Stash is not a way to clear the path, and it leaves ignored state in place.
- Never `git clean -fdx`. It would delete `.venv.pre313.nov28`, the 1.3 GB 3.12 backup that `uv`
  cannot rebuild: the interpreter is gone from the cache and `requires-python` is now `>=3.13`.
  `reset --hard` plus a `--exclude-standard` listing never touches it. The pattern `.venv-*/` does
  not match `.venv.pre313.nov28` — a dot, not a hyphen — and the directory survives because `uv`
  writes a `.gitignore` holding `*` inside every venv. Verified with `git check-ignore -v`.
- Proof of equality needs a content comparison. `git diff` can lean on cached stat data, so the
  script builds a throwaway index with `GIT_INDEX_FILE` and `git read-tree $TARGET`. Costs 0.1 s
  for 1,406 files. Do not hold the NUL-separated path list in a shell variable: bash drops NUL
  bytes from `$(...)` output and glues every path into one entry. Keep it in a file.

Two host notes. The deploy `origin` now names `dkoontz/wright`, so a bare `git fetch` reads the
right history; the script sets it again each run. `uv` lives at `~/.local/bin/uv` and is absent
from a non-login PATH, which the script's `PATH` export covers.

Measured drift on the deploy before the first run: 17 files changed, 1 file no commit holds. Ask
the same question of the deploy's own stale index and the answer for extras is 593. That number
misleads: 592 of those paths the commit holds, and `reset --hard` writes them. Ask an index built
from the target instead, which is what the script does. `tests/test_sync_typhon_script.py` holds
9 tests, no card and no host, through `WRIGHT_SYNC_HOST=""`, `WRIGHT_SYNC_REPO`,
`WRIGHT_SYNC_FORK`, `WRIGHT_DEPLOY` and `WRIGHT_SYNC_SKIP_BUILD=1`.

Running it for real found one thing the tests could not. `resin/_resin.pyi` is tracked yet
`maturin` rewrites it on every build, and what it emits depends on the host Python. On 3.15 it
writes 73 `Incomplete` markers that `scripts/normalize_stubs.py` cannot map, so that script aborts
before writing and the raw stub stays: `ValueError: generated stub contains an unhandled incomplete
type`. `rust_build_and_types.py` then exits 1 after the extension installed, which is the failure
PROGRESS recorded on 2026-11-19. The sync now restores the committed stub after the build, because
that one passed the normalizer and nothing imports a `.pyi` at runtime. Fixing the normalizer for
3.15 is the real repair, and it is not done. And a stale `.so` left in `target/` still
outlives the source that produced it; the sync clears the recipe cache, not cargo's.

## 2026-11-28 — Story 20 verified on 8 cards; story 21 opened (coordinator, card window)

**Story 20's rule works on the card.** Two 1280 x 800 requests posted at once read 2/2 with each
answer naming its own image, where the same tree with the rule disabled returns two 400 `the step's
images need 1240 aligner rows`. Four read 4/4. `the step's images need` appears 0 times in the whole
session log, so `_check_region` never fired — the behaviour a backstop should have.

Deploy was `9f1eb78` on typhon's 8 cards (`~/inference/wright-vision/ds4.1`), ready after 35 min 17 s,
352 recipes from the cache and 0 compiled. Full numbers, both the cost and the new gap, in
`reports/image-step-serialisation-card.md`.

### The first attempt did nothing, and the story's own pointer was the reason

The first deploy of story 20 returned two 400s on the very burst the story names. The scheduler rule
was right and never fired, because the signal it read was wrong. The story pointed at
`atomic_prefill_spans` as "non-empty exactly when the prompt carries media spans". It is not: that
field comes from a media object's `token_spans`, which `resin/protocols.py:40` defines as the ranges
that must not be split across prefill chunks, and DeepSeek-V4.1 media returns an empty tuple there
(`crates/resin-py/src/media_payload.rs:628`) because its image tokens may be split. So every image
request this model makes looks like text to that field. `cargo test -p resin-core` stayed green
throughout, because the tests set the field by hand.

The fix is `Submission::carries_media`, set from `media.is_some()` in `crates/resin-py/src/lib.rs`, and
`prefill_alone` answers that. The Rust tests now leave `atomic_prefill_spans` empty and set the new
flag, which is what the model really sends, and
`tests/test_scheduler.py::test_media_and_text_prefills_never_share_a_step` covers the Python boundary
the Rust tests cannot see — that test fails on the first attempt's code. `git log` keeps both steps:
`0bf98ad` is the scheduler rule, `9f1eb78` is the signal.

### Story 21: a text row beside a media row answers with the image

Story 20's third criterion asks what an app sees when an image request and a text request are in
flight together. The image answer is right; **the text answer comes back garbled and names the
image's own number**, with HTTP 200.

| shape | corrupted |
|---|---|
| image + text, text held back 0.4 s | 12/12 |
| image + text, text held back 1.0 s | 12/12 |
| image + text, text held back 3.0 s | 0/12 |
| same, with ~1800 filler words on the text prompt | 0/18 |
| text alone | 0/8 |
| text + text | 0/10 |
| image + image, shared decode step | 0/12 |

The log of a failing trial shows one shared two-row decode step and clean single-row steps after
it. So the trigger is a text row decoding beside a media row, which is a decode shape, and story 20
changed only prefill cohorting — a mixed decode step is what this server has always built. That is
why twenty stories missed it: every earlier probe put the image and the text in the same request, so
the row owned an image and compared cleanly.

The mechanism is **not** settled, and the entry here must say so plainly, because I was wrong twice
about it. The obvious reading was story 19's moved one row type over: a row that owns no media has no
row word to compare, so it matches every image in the step by position. It does not survive the code.
In a decode fill, `decode_pass` pushes each row's real step column and its one position past the
prompt, so the span test `start < pos0 + real && start + span > pos0` is false for every decode row
and nothing should be listed or merged — which is what `_check_region`'s docstring claims. And the
filler row contradicts the positional reading outright: a long text prompt shares the same two-row
decode step and is clean every time, while the short one fails every time. Both step shapes are the
same; the text row's own token positions differ. Story 21 records both readings and makes a device
witness of the blended columns its second criterion, because nothing short of reading the card
settles it.

What is ruled out, each by measurement: an overflow (`the step's images need`, 0 occurrences),
story 17's ceiling having moved (`cases.py --status` 8/8), media rows colliding with media rows
(0/12), the text prompt being answered badly alone (8/8 exact), and the step shape (see the filler
row). Not yet done: the same probe on the pre-story-20 tree, which is story 21's first criterion and
settles whether this is a regression or an old gap. It needs a real build, not a file sync: the rule
is compiled into `resin/_resin.abi3.so`, so base Python beside the current extension still schedules
like story 20 and would prove nothing either way.

### State

- Story 20: criteria 1, 2, 4 and 5 pass. Criterion 3 is marked superseded by 21, not failed-on-20's-
  own-terms. Not merged; `dkoontz/story20-image-per-step`. Criterion 4 needed story 04 and story 07
  re-run, and they were, on the same boot rather than a new one: `positions.py --size 672x672 --count
  4` tracks every position at the size's own 6/8 baseline, and one image posted three times gives
  launches +0, cache hits +8 and tower seconds +0.000. The align cache holds up under this story.
- Story 21 opened, with `evidence/aligner-region-1125/mixed_step.py` as its probe, `text_pair.py` as
  its text-only control and `story07_cache.py` as the repeat-image counter check. All three are new
  files in this branch, and were also rsynced into the typhon dev tree so the probes that ran came
  from reviewed source. `mixed_step.py` and `text_pair.py` grade the text answer by whole words, so a
  garbled `171717` cannot pass as `71` — my first version graded by substring and reported a false
  pass on the very trial that proved the defect.
- The server is stopped and the cards are back to 768 MiB. The deploy tree is story 20's code at
  `9f1eb78`, and its `.venv` is now Python 3.15.2 (the old 3.12 venv is `.venv.pre313.nov28`), from
  the `requires-python` bump in `c5b5ec9`. `build_gaudi.sh --dev` exits 1 on typhon after installing
  the extension: `normalize_stubs.py` cannot normalise a `pyo3` stub form it has never seen. Runtime
  is unaffected — the `.pyi` is a type stub — but the deploy's `resin/_resin.pyi` is now the raw
  generated one, and it should not be rsynced back to a checkout.
- Two typhon hazards worth keeping: `sync-typhon.sh` excludes `.git/`, which matches a directory only,
  and a git worktree's `.git` is a **file** — the script would have replaced the deploy's history with
  a 70-byte pointer. And rsync into that tree has no `--delete`, so a deleted source file survives
  there and still gets built.

## 2026-11-26 — One image request per prefill step (pi worker)

**A prefill step carries one media-carrying request's rows and no other request's rows.** Two image
requests in flight no longer refuse each other, so story 17's admission check is the only bound that
can refuse a client. The card criteria were unrun when this was written; the 2026-11-28 entry above
records them, and the signal this entry names as the input was wrong — see there.

- `Schedulable` gained `prefill_alone`, a defaulted method that answers `false`, so every other
  implementor keeps compiling. `Request::prefill_alone` answers
  `!self.atomic_prefill_spans.is_empty()`, which is non-empty exactly when the prompt carries media
  spans, so the rule is model-agnostic and keys off the request rather than off `plan.media`.
- `crates/resin-core/src/scheduler.rs` gained the private `CohortIdentity`, with two variants: `Key`
  for the `(phase, batch_key)` pair the scheduler has always grouped on, and `Alone(turn)` for a
  `prefill_alone` item in prefill. The helper `cohort_identity(item, phase)` answers the one
  question every cohort filter asks. It returns `Alone` only when the selected phase is prefill and
  the item is prefilling, so decode keeps cohorting on `batch_key` and two 600-image conversations
  still decode in one step. `prefill_alone` is read in that helper and nowhere else. The four
  filters that compare against an anchor, in `selected_identities` (the running-prefill fill branch,
  the fresh-prefill branch, and the waiting/decode branch), plus `running_identities` and
  `running_phase_identities`, all compare identities now, so no site can miss the rule.
- `build_plan` in `crates/resin-core/src/engine.rs` checks the matching invariant: a plan whose phase
  is prefill and that holds more than one request with a non-empty `atomic_prefill_spans` is an
  internal error. The rule is thus a checked plan invariant, and the check should never fire.
- `_check_region` in `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py` keeps its phase test,
  its `ValueError`, and its message. Only its docstring changed: it is a backstop assertion now,
  because a prefill step's row sum is one request's row sum after this change, and it remains the
  one guard that survives a bug in the new rule.

Tests, all without a card. `crates/resin-core/src/scheduler.rs` has seven new tests:
`two_media_prefills_are_not_one_cohort` (the first runs alone and the second is still ready),
`two_text_prefills_share_a_cohort`, `media_and_text_prefills_never_share_a_cohort_in_either_order`,
`an_admitted_text_prefill_picks_up_no_media_row`, `an_admitted_media_prefill_picks_up_nothing`,
`media_decode_rows_share_a_cohort`, and `a_sole_media_prefill_runs_alone`.
`crates/resin-core/tests/engine.rs` has `a_media_carrying_prefill_runs_in_a_plan_of_its_own` (a
submission with a non-empty `atomic_prefill_spans` beside a plain one takes two prefill plans, and
the two still decode in one), `two_media_carrying_prefills_never_share_a_plan` (two such submissions
take two one-row prefill plans and one shared decode plan, which is the 2 x 1280 x 800 case the story
exists for), and `two_plain_prefills_still_share_a_plan`. All three were checked against the unfixed
code: with `prefill_alone` answering `false` the first two fail on `left: [1, 2], right: [1]`, and
with the scheduler rule bypassed the two-media test fails on `build_plan`'s invariant
(`scheduler selected more than one media-carrying request into a prefill step`), so the assertion is
reachable rather than decoration.

Exact check results on this machine (macOS, no Gaudi cards):

- `cargo fmt --all -- --check`: exit 0, no diff.
- `cargo clippy --locked -p resin-core --all-targets -- -D warnings`: clean.
- `cargo test --locked -p resin-core`: 131 passed in the library target, then 5, 34, 4, 7, 2 and 7
  passed in the integration targets, and 0 doc-tests. 0 failed anywhere.
- `cargo clippy --locked -p resin-gaudi --all-targets -- -D warnings`: clean.
- `cargo test --locked -p resin-gaudi`: 50 passed, 0 failed.
- `uv run --no-sync ruff check .`: `All checks passed!`
- `uv run --no-sync ty check`: `All checks passed!` after the project root was added to the
  environment's path, because `.venv` had no editable install of this checkout. At the base commit
  the same environment reports the same two `unresolved-import` diagnostics, so the difference is
  the environment and not this change.

No Python test encoded the old behavior. The listed files that submit `media=` and assert one
prefill plan (`tests/test_scheduler.py`, `tests/test_flat_cache.py`,
`tests/test_recipe_media_preparation.py`, `tests/test_distributed.py`,
`tests/test_distributed_transport.py`) submit media whose `token_spans` is empty, and an empty span
list is text: those rows still batch. `tests/test_flat_cache.py` does submit one
`MediaTokenSpan`, but only one request, so its plan is a cohort of one either way.

**Still open**: every card criterion of story 20. They are the four burst and regression cases in
`20-one-image-request-per-step.md`, and the file now carries the exact command block a Typhon window
runs, including `time` on each `burst.py` so the N-concurrent case records its wall time. Nothing
here touched `MAXLL`, admission, story 17's per-request ceiling, the aligner region, the vision
tower, or the media table.

### One correction recorded in story 20

Story 20's dated "Correction (2026-11-26)" paragraph infers from `ds41::fill`'s refusal of a
`Rows` of more than one row (`crates/resin-gaudi/src/ds41/mod.rs:289`) that "a prefill step carries
one request's chunk in any case". That inference is wrong. The executor's `prefill_row`
(`crates/resin-py/src/gaudi_ds41.rs:1241`) loops the plan's rows and builds one one-row `Rows` per
row, so a plan carries several requests. The measured 1240-row step is the proof. A note under the
paragraph now says this, and the paragraph itself is unchanged.

## 2026-11-26 — Story 19 fixed without a card (coordinator)

**The media table has a row now**, and the two-requests-one-step wrong answer is closed in code.
The card criteria are the only thing left; they wait for a Typhon window.

- `ds41::Model.media` grew a fifth word per image: the plan row that carries it. `prefill_row`
  already knew `r`; `Ds41Executor::fill_row` binds the media list for the row it is about to fill
  while that fill runs, and `media_table` lists an image only where its row is that fill's row.
- `ds41::media_row(own, r)` is the reduction that makes one row's fill comparable to the others:
  `0` for the row's own images and `MEDIA_ROW_NONE` (`usize::MAX`) for the rest. A prefill chunk
  says which row it is by its one row's step column, which `prefill_row` pushes as `0`; a decode
  fill hands its rows' real columns, so the same test covers both.
- `VisionTower.meta` numbers the row from `enumerate(media)`: `plan.media` is one item per row, so
  the row is the index of the item an image came from. `run`, `snapshot` and `vmeta_groups` take
  the extra word, and the step frame grew from 32 to 40 bytes per media entry so a follower merges
  from the driver's row-scoped listing.
- No kernel change and no region change. `meta`'s stacking and `run`'s per-image base are untouched,
  so stories 04 and 07 travel the same path they did.

Tests, all without a card: `a_row_of_a_multi_row_prefill_lists_its_own_image_only` inverts the old
probe (filling row 1 now lists row 1's image alone, and row 0's fill lists row 0's),
`the_row_word_reduces_a_step_to_the_row_being_filled` pins the mapping,
`a_row_whose_column_is_not_zero_still_lists_its_own_images` pins the decode path where a row's
column is its real step column, and `a_vision_step_frame_carries_each_images_plan_row` pins the
frame. On the Python side `test_a_rows_fill_lists_only_that_rows_image`,
`test_a_meta_row_carries_the_plan_row_its_image_came_from` and
`test_the_media_row_of_no_row_is_the_same_on_both_sides` run `vision.vmeta_groups` from its own
source and check the two constants agree.

`cargo test -p resin-gaudi` 50 passed; `cargo clippy --workspace --all-targets -D warnings` clean for
the Linux target CI uses; ruff and ty clean; the vision test files are 14 and 38 passed. `resin-py`
still does not build on a mac, so the Linux-target cross-check is what covers the executor: it
compiles clean, and `clippy --target x86_64-unknown-linux-gnu --features resin-py/gaudi` reports
only the three `gaudi`-feature lints that were there before this change.

**Still open**: story 19's four card criteria (the label-swap burst at 2/2, eight at once at 8/8,
the mixed-size cases, and stories 04 and 07 re-run), and the "what a client may send" decision, which
this change deliberately does not touch — a step's rows still stack in one 1024-row region, so two
620-row requests in flight are still refused together.

### The whole suite on Linux: three failures, all older than this window

The CI pytest list on typhon, one process, no cards: **1762 passed, 31 skipped, 3 failed**. None is
a vision failure and none is new here — all three files were last touched at `e5e5754`, and CI has
been red since `v0.3.0`.

- `test_gemma_text_only_skips_media_embeddings_and_custom_attention_mask` imports
  `resin_models_cuda.gemma4.cuda`. Wright deleted `models/cuda/` (the first commit's own change, and
  `MODIFICATIONS.md:122` lists it), so nothing can satisfy it, and CI skips the file by `--ignore`
  rather than by a guard. Its two other CUDA-flavored tests pass, because theirs are local imports
  inside tests that stay meaningful headless.
- `test_demo_request_error_recovery` runs `tests/demo_ui.test.cjs`, whose `vm` sandbox stubs
  `document`, `window`, `fetch`, `TextDecoder` and `performance` but not `crypto`. The demo's script
  (unchanged since `e5e5754`, so browser-fine) reaches for `crypto.getRandomValues`, and the
  ReferenceError kills all three Node subtests. My mac hits the same wall on node v26, and typhon on
  v22, so no CI runner is green there.
- `test_batch_view_derives_canonical_row_geometry` asserts that `replace(batch, positions=…)` raises
  `TypeError`. Python 3.11 and 3.12 raise `ValueError` — both call `_FIELDS`, and
  `if f.name in changes` reads the mapping before reading the descriptor — and the repo's own
  `requires-python` is `>=3.11`, so that assertion never held below 3.13.

The last one matters beyond a test: `docs/install.md` tells a user to run
`uv sync --locked --group gaudi` on an Ubuntu 24.04 card, which has system Python 3.12, and CI only
ever sees the 3.13 `uv` picks for itself.

Two of the three want a decision I did not make (drop the CUDA test or guard it; and whether
`BatchView.replace` should take derived fields on 3.11 and 3.12, which needs a different way of
expressing the test, and may want `requires-python` raised to match what CI proves). The sandbox's
missing `crypto` is a plain one-line test-harness bug, but it still changes what "the demo's request
lifecycle is tested" means, so it is listed rather than quietly patched.

## 2026-11-26 — Story 19's cause, found without a card (coordinator)

The leading suspicion in the entry below was right in its direction and wrong in its detail. It is
not the aligner region and not the align cache. **A prefill step runs its rows one at a time, and
each row's fill is handed the whole step's image list.**

- `crates/resin-py/src/gaudi_ds41.rs:1132` loops `for r in 0..plan.sequence_ids.len()` calling
  `prefill_row`, which builds a **one-row** `Rows` (`rows.push(0, p, n, …)`, `:1236`). The fill
  cannot see which plan row it is filling.
- `ds41::media_table` then lists every image of `model.media` — the whole step — whose span overlaps
  that one row's positions. Two requests of the same prompt length share `pos0`, so each row matches
  the other's image: filling **row 1** of a two-row step writes `[[1, 2, 3, 0], [5, 2, 3, 6]]` — row
  0's image, at row 1's own step column.
- `vit_merge.c` takes the first group whose span holds a column and `break`s, because "the spans do
  not overlap". Within one request they cannot (`media_payload.rs:657`); nothing across the rows of a
  batch ever claimed otherwise.

The probe is `a_row_of_a_multi_row_prefill_lists_another_rows_image` in `ds41/mod.rs`: two
rows, one image each, no card. It asserts today's output, so it inverts when the bug is fixed.

The region is innocent. `VisionTower.meta` stacks the bases across the step's images and `run`
writes each at its own base, so both images' rows are sitting in the region correctly — the merge is
just never told the second image owns those columns. That retires the 100 x 100 versus 300 x 300
puzzle too: no geometry is involved, only how often the arrival race puts two requests into one
plan, which is the same reason a 0.1 s delay fixes it and a 256-row image (~190 ms of tower) usually
dodges it where a 169-row one (~30 ms) does not.

It also explains the uneven guard noted below. `_check_region` sums one **plan**'s rows, and how many
requests land in one plan is that same race. Two 1280 x 800 requests are slow enough to be planned
together, so the sum shows and the guard fires; nine 100 x 100 requests are planned in several small
plans that never pass 1024, so the guard sees a small sum each time. Not two rules — one plan
boundary, seen from two sides.

The fix is a row index. `prefill_row` knows `r`; pass it down and give `Model.media` a row per image
(or a `media_indptr` beside `Rows`), and `media_table` lists that row's images alone. No kernel
change, no region change; `vmeta_groups` mirrors it. **The fix is not written here.** A card-less
green on a multi-row prefill would mean little: the region's rows arrive from the side arena and
cannot be checked without hardware.

## 2026-11-26 — Stories 17 and 18 verified on Typhon; story 19 opened (card window)

The Typhon window opened. Deployed `0e863b8` to `~/inference/wright-vision/ds4.1/repo`
(`scripts/sync-typhon.sh`, then `scripts/build_gaudi.sh --dev`) and ran both stories' card
criteria. Results: [evidence/aligner-region-1125/results.md](evidence/aligner-region-1125/results.md).

**Story 17 is done.** Every image count that fits one step's 1024-row region is served and every
count past it is refused with HTTP 400 and both numbers — at 100 x 100, 672 x 672, 700 x 700 and
1280 x 800. A refusal sent beside a live request leaves the live one, the next one and `/health`
alone. One image per request is served at all five sizes. The fitting requests still read: 6 x 100
x 100 follows its label 8/8 at *every* position, and 4 x 672 x 672 6/8 at every position, which is
672 x 672's own baseline in the 11-22 sweep (a blocky glyph misread, not a dropped image — a
dropped image reads 0/8 whatever its label). `evidence/aligner-region-1125/positions.py` asks each
position, which the last-image-only probe never did; that is why the 6/8 could be missed.

**Story 18's KV criterion is measured.** Same cards, same checkpoint, same flags: 8598 slabs before,
8510 after. 88 slabs x `5632 x 512` = 242.0 MiB against the 245.17 MiB the tower costs, 98.7% of it,
the remainder `capacity_for`'s two-slab slack. The step guard also fires live and the server
survives 37 refusals with no poisoned Engine — but see story 19 for what the batch case exposed.

### Three Linux-only test bugs, all found and fixed

The merge's own note said the 26 skipped tests need the built extension. Running them on Linux
found three that do not pass there, none of them a story 17 or 18 defect:

- `tests/test_distributed_http.py::_post` read an `HTTPError`'s body to build a diagnostic note.
  `HTTPError.fp` and the wrapper's `file` are one stream, and the first `read` caches a bound
  method on the error, so setting `.fp` alone is not enough: the later `json.load(error)` in
  `test_distributed_http_refusal.py` saw an empty body and died in the JSON decoder. **The server
  was never wrong** — a raw socket shows the 183-byte `invalid_request_error` body, header and all.
  The helper now replaces the stream and drops the cached methods.
- `test_a_repeated_request_is_refused_from_the_preparation_cache_too` asserted cache counters on a
  recipe built with the file's fallback Python tokenizer. `media_preprocess::cache_key` returns no
  key for a Python tokenizer, so there is no cache to count and the counters are zero. It now builds
  a real `tokenizers` BPE, which is the same trick `test_recipe_media_cache.py` uses.
- `test_one_image_of_any_shape_is_never_refused[1-65536]` expected a 1 x 65536 image to reach the row
  check. It cannot: `pad` rounds its content to zero pixels across and media preparation has refused
  that since before story 17. Its 511 rows are under the limit, so the refusal is the
  preprocessor's, not the row check's, and it is now pinned as its own case.

Two more were environment, not code: the shared-arena test composed the reserve with `max` where
`workspace_reserve` composes it with `+` (the vision term is 245 MiB against a 3 GiB floor, so `max`
dropped it and the check could not fire), and the purge script's happy-path test refuses to run on a
host that is serving, which is the guard working. It skips with a probe now.

Linux checks, all on typhon: `cargo clippy --locked --workspace --all-targets -- -D warnings` clean;
`cargo test --locked --workspace` passes except one pre-existing `resin-py` test; the four test
fixes above land in the full CI pytest list, which on Linux is 1762 passed, 31 skipped and 3 failed —
those three are pre-existing and are the subject of the entry two above. The story suites are 63
passed, 1 skipped. The
`resin-py` failure is `output::tests::token_views_keep_numpy_storage_borrowed_until_completion_finishes`,
which never calls `Python::initialize()` while every other test in the crate that touches Python
does (six call sites across `lib.rs`, `cache.rs`, `gaudi_exec.rs` and `numa.rs`), so it panics with
"the Python interpreter is not initialized". Two of those files are `cfg`-gated to Linux or to the
`gaudi` feature, which is how this survived: on a mac the crate does not build at all. It is upstream Resin (`e5e5754`), untouched since. CI does not
catch it: the `clippy` job's `Tests` step passed at `v0.3.0` (`PYO3_PYTHON=/usr/bin/python3`), where
the interpreter comes from a different build.
Not fixed here: pyo3's `auto-initialize` feature is the clean fix and it must not reach the shipped
extension, so the choice needs an owner.

### Story 19: two image requests in one step answer one image

Two one-image requests posted at the same instant both answer **one** of the two images, and both
return HTTP 200. The control is timing, not payload: sent together, 0/8 trials fully right; 0.1 s
apart, 8/8. `serve.log` shows why — sent together the two prefills report one identical duration
and their decode step names both IDs.

Nothing in stories 17 or 18 caused it: `crates/resin-gaudi/`, the step fill, the media table and the
merge glue, is byte-identical between `588ac09` and `0e863b8`, and `VisionTower.run`, `meta` and
`set_media` differ only in comments. Ruled out by measurement: the region's rows (100 x 100 and 300
x 300 upscale to the same 39 x 39 grid and the same 169 rows, and one fails 8/8 while the other
fails 1/8 — the size pattern is a red herring that fooled this investigation twice), the align cache
(digests differ; labels the server had never seen fail the same way, with 2 tower launches), the
prefix cache (`cached_tokens` 0), identical prompt text, and same-size batching. Unbisected on
purpose: a `588ac09` boot (~25 min) would prove it predates the stories.

The leading suspicion, in
[reports/step-batch-image-cross-talk.md](reports/step-batch-image-cross-talk.md): the step's media
table is one flat list of `(start column, H, W, base)` with no row index, the merge scans it by step
column and takes the first group whose span holds the column, and `media_table`'s own comment asserts
"spans cannot overlap" — true inside one request, unproven across the rows of a batch. **Resolved
since, and the entry above supersedes the detail: the region is innocent, and the listing is the
bug.** The first thing to read is `crates/resin-gaudi/src/ds41/mod.rs::media_table`, and a
hardware-free test of two rows with one image each can show the answer without a card.

The same runs show the batch sum reaching a client for the first time: two requests of 620 rows
each, every one of them legal alone, are refused together with "send fewer images per request" —
advice a client that sent one image cannot act on, while `docs/vision-examples.md` promises "one
image always fits". Story 18's rule, working as designed, and the docs have not caught up. Story 19
carries both halves.

## 2026-11-24 — Stories 17 and 18 merged, plus the refusal status they needed (coordinator)

Three workers ran in separate worktrees on `vision-tower` at `588ac09` and I reviewed and merged
each one. Stories 17 and 18 are implemented; their card criteria wait for a Typhon window.

**Story 17, the aligner-region refusal.** A request whose images need more rows in one step than
the region holds is refused at admission with HTTP 400 `invalid_request_error`, before any card
work. The row count is `ceil(n_vit_h / 3) * ceil(n_vit_w / 3)` per image, summed, taken from the
prepared media, so the cached-preparation path and a fresh decode are both covered. The limit is
the recipe's `align_rows` parameter, defaulting to the media config's `max_image_tokens`.

**Story 18, vision memory in the reserve.** `workspace_reserve` gained the tower's cost,
`47,366,144 + 204,800 * MAXLL` bytes per rank, computed term by term from the tower's own malloc
arguments rather than from a second copy of the constants. A build whose region passes the memory
the workspaces hold back raises `MemoryError` naming both figures before the weight upload.

### The story's own numbers were wrong, twice

Story 18 gave `V = 103,219,200 + 204,800 * MAXLL`. The constants `vision.py` actually allocates
give `47,366,144 + 204,800 * MAXLL`: the constant was 53,304,448 bytes too high, which inflated
the 298 MiB share, the `MAXLL = 16863` row and the "60 slabs" figure. The slope was right. The
shipped cost is 245.17 MiB, not 298. I settled this before dispatch (`evidence/dispatch/decisions.md`)
and the shipped implementation cannot drift: a test adds the six `_malloc` arguments.

Story 17's third acceptance criterion required 4 x 700 x 700 and 2 x 1280 x 800 to keep being
served. Those need 1156 and 1240 rows, past the 1024 the fix refuses against, so serving them was
the defect. The report's "Largest n read" column counted them because a partially-inside image
still answers *sometimes*, which the story's own prose calls unpredictable. Both workers found
this independently; the owner chose to keep `MAXLL = 1024` rather than grow the region, and the
criterion is amended to the requests that fit (6 x 100 x 100, 4 x 672 x 672 = the limit exactly).

### Two of my dispatch decisions were wrong, and workers corrected them

I told worker A that `create_recipe` passes `max_image_tokens` into the recipe. It does not: the
`deepseek_v41` arm passes only the tokenizer, so `vision_config` is `None` and the limit falls
back to the Rust default. A pinned the Rust default to `vision.py`'s `MAXLL` instead and said so.
A wrong spec claim, closed by a stronger test than the one I asked for.

I told worker B to put the batch row-sum guard in `check_plan` (`gaudi_ds41.rs`). Wrong seam:
`lead` runs `check_plan` only for `OP_FORWARD`, `enqueue` goes to `check_cache`, and overlap is on
by default. B moved it to the runner. My first fix then missed that `self.enqueue` was bound to
the *executor's* enqueue, so the guard was bypassable; B closed it with `_enqueue_vision` after
verifying why the check must key on the phase and not on the media: a decode plan still carries
its request's media (`engine.rs:2742`), so a media-keyed guard would refuse an ordinary decode of
two image conversations and break story 05.

### A skip marker that hid a failure, found at merge

Worker A's `needs_native` marker tested `"resin._resin" in sys.modules`. A stale
`resin/_resin.abi3.so` registers that module and then fails to expose a name the tree needs, so on
this host the tests ran and 25 of them failed where the worker saw 25 skips. The marker now keys
on a usable import, so a broken extension skips rather than reports failures that are not the
code's. Worth remembering: the worker's worktree had no `.so` at all, which is why it never saw
this.

### Also merged: a refused step reaches its client as a 400

Neither story could land its later criteria without this. A step the Engine restored after a
runner refusal, and a step every rank's vote refused, ended clients with a 500: our status for a
request we ran and lost. It is now 400 `invalid_request_error`, because no rank ran the request.
`Session::fail_requests` takes a `StepFailureKind` and only the callers decide it: the native path
is a refusal exactly when `take_refused_requests` returned IDs, the coordinated path only when it
caught `StepRefused`. No site reads a message or an exception class.

Found on the way: three event forwarders counted `Finished` and `Error` as terminal but not
`Rejected` (`SessionCore::process`, `http_distributed.rs`, `http_replicas.rs`), so a lone 400 was
followed by a spurious 500, or a router kept and cancelled a request whose lease was retired.

### Checks on this host

`cargo test --locked` for `resin-recipe`, `resin-core`, `resin-gaudi` and `resin-http` pass, as do
clippy with `-D warnings`, `cargo fmt --all --check`, `ruff` and `ty` (both clean).
`tests/test_step_refusal_status.py`, `test_vision_memory_*`, `test_vision_region_*`,
`test_aligner_region_admission.py` and `test_deepseek_vision_pin.py`: 42 passed, 26 skipped. The
skips need the built extension.

Gaps, unchanged and named: `resin-py` does not compile on macOS, so `crates/resin-py/src/*` is
uncompiled here; on Linux run `cargo clippy --locked --workspace --all-targets -- -D warnings`
and `cargo test --locked --workspace`, then `uv run python scripts/rust_build_and_types.py` and
the full pytest list. The 74 collection errors in the whole `tests/` tree are identical at
`588ac09` on this host and come from the stale `.so`, not from these changes.

Waiting on the Typhon window: the shipped-config KV shrink, `MAXLL = 2048` (not chosen, so not
run), the probe sweep for each story's live criteria, and story 15's card-session refusal, whose
expected status is now a 400.

## 2026-11-24 — Decision 3 done: a refused step reaches its client as a 400 (worker, task_e38b662c8e1c)

A step the Engine refused, or one every rank's vote refused, ended its client with
`GenerationEvent::Error`: HTTP 500, our status for a request we ran and lost. It is now
`GenerationEvent::Rejected`, the 400 `invalid_request_error` an admission refusal already sends,
because no rank ran the request. Nothing else changed status: a fault still poisons, still closes
the group or ends the actor, and still ends its clients with a 500.

`Session::fail_requests` takes a `StepFailureKind` (`crates/resin-py/src/http_session.rs`) instead
of deciding, and only the two callers know which they saw: the native actor through
`fail_refused_requests`, which is a refusal exactly when the Engine's `take_refused_requests`
returned IDs, and the coordinated driver, which is in that branch only because it caught a
`StepRefused` (`resin/server/distributed.py`). No site reads a message text or a runner exception
class. `crates/resin-core/tests/engine.rs::a_failure_after_a_refused_step_names_no_refused_request`
pins the invariant the native path rests on: a step that poisoned the Engine names nothing, even
one whose error was classified `Rejected`.

Found on the way: three event forwarders counted `Finished` and `Error` as terminal and not
`Rejected` (`SessionCore::process`, `http_distributed.rs`, `http_replicas.rs`). `Rejected` is a
Wright event — upstream's protocol has no such variant — so the sets were right for upstream and
drifted when Wright added it. No client status was wrong: every receiver stops at its first terminal
event. What went wrong is behind that — the driver's packet carried a second, spurious terminal 500
for the same request, and a router kept the client counted, and cancelled it next round, after its
lease was retired. All three now treat a refusal as terminal.

Streaming: a refusal cannot reach a stream after its first token, because the Engine restores a
refused step before emitting any token of it. The three SSE sites keep their single error frame,
with that reason written at each (`openai.rs`, `anthropic.rs`).

Checks: `cargo fmt --all --check`, `cargo test --locked -p resin-core` (180), and the resin-http
protocol suite pass here. `tests/test_step_refusal_status.py` is new, hardware-free, and reads the
two call sites, so it runs on a host that cannot build the extension. `resin-py` does not compile
on macOS, so `crates/resin-py/src/*` and the two suites that import `resin`
(`tests/test_http_lifecycle.py`, `tests/test_distributed_http_refusal.py`) are Linux-host gaps,
along with story 15's card-session check, whose expectation is now a 400.

## 2026-11-22 — Story 18 opened: vision memory is not in the reserve (cos)

Story 17's other option is to grow the aligner region. Working out what that costs found a second
defect with no story: `workspace_reserve` (`deepseek_v41/model.py:533`) is `max(3 GiB, a
context-scaled term)` and has no vision term, while `VisionTower` allocates its buffers *after* the
KV arena has been sized from that reserve (`model.py:474` then `model.py:487`). Both come from the
same pool (`synDeviceMalloc`), so the region's memory is taken from the KV cache by luck rather
than by accounting.

The vision cost is `V(MAXLL) = 103,219,200 + 204,800 * MAXLL` bytes per rank. At the shipped
context (262144, so `kmax = 266240`) the reserve is 3.3125 GiB, and vision is 298 MiB of it (8.8%),
498 MiB at 2048 rows (14.7%), and 3298 MiB at 16384 (97.2%). The reserve is subtracted before the
arena in every fit path, so the defect is not that vision steals the cache; it is that the budget
the operator believes in is short by 298 MiB, and that nothing checks vision against the reserve.
The failure when it does not fit is a `SynapseError` from `rg_malloc` raised after the weight
upload, which this file itself calls 21 minutes (`model.py:558`).

Three facts came out of the analysis and are recorded in the story. `MAXLL = TMAX = 2048` is the
most **one request** can need, because its image tokens are capped at `max_batch_tokens` and an
image's columns always exceed its rows. That bound does not generalise to a batch, and the first
draft of the story wrongly said it did: `build_step` carries one payload per selected request
(`engine.rs:2741`) and `_forward_vision` packs all of their images into the one region, so per-step
demand is a sum over concurrent requests — 64 concurrent 1280 x 800 screenshots want 39680 rows
(7.8 GiB per rank). So 2048 is a defensible starting value rather than a proof of safety, and the
sum is what `V(MAXLL)` has to cover.

Second, a bigger region does **not** fix story 17: `meta()` restacks every image of the request each
step, decode included, so 2048 rows buys 12 images at 100 x 100 or 3 at 1280 x 800, then the same
defect returns. The two stories are independent and both needed.

Third, growing the region on demand is not a straightforward follow-up, so the approach is under
research and story 18 does not choose one. The constraints any approach inherits are recorded there:
the region is one permanent malloc whose size is also pinned on the followers' host copies on 8
ranks, and the size reaches `Graph.identity()`, so each size needs its own recipe set against a
20-30 minute boot of 352 recipes. Separately, the tower degrades as one grid grows (672 x 672 reads
6/8 where 700 x 700 reads 8/8, both single-image), which bounds the goal itself rather than any
implementation.

Story 18 takes the reserve term plus the start-up check `qwen3_5/model.py:617-619` already has.
Story 17 was updated to own the half that belongs at admission: its refusal message must name the
rows needed, the limit, and that the limit is per step.

## 2026-11-22 — Story 17 opened: a request past the aligner region drops image rows (cos)

Testing the running Typhon vision server with one 100 x 100 image per turn found a silent wrong
answer rather than a failure. A step's aligner region holds 1024 rows (`MAXLL`); a request's images
stack into it. The rows past 1024 never reach the merge kernel, so those images answer from the rows
already in the region, which are an earlier image's. Every request is HTTP 200, so nothing but the
answer shows it.

Measured with a new probe, `scripts/probe_vision_turns.py` (tests in
`tests/test_probe_vision_turns.py`), against `http://192.168.50.25:8083/v1`:

- Six 100 x 100 images read correctly in one request and the seventh reads about half the time; the
  eighth's content never arrives. Two 1280 x 800 screenshots fit and the third does not. The limit
  is a row count, not an image count: 1024 rows of aligner output per step, and 100 x 100 takes 169
  rows while 1280 x 800 takes 620.
- One image per request (`--independent`) passes at every size, so the defect needs a request whose
  images together exceed the region. Turn boundaries and the align cache are not involved.

Three measurement traps produced wrong limits first. The first probe gave image k the number k and
asked "what number is in image k", so a conversation that had stopped reading images graded itself
correct by copying the digit from the question. Then a cycle of labels (2, 3, 4, ...) was guessable
for the same reason; the probe now uses shuffled, non-monotonic labels with no label equal to its
own position. The second trap: one wrong answer cannot separate "image dropped" from "digit
misread" (a blocky 3 came back as 37), so the decisive test varies only one image's number and
checks that the answer follows it. The third: each image size needs its own `n = 1` baseline, because
672 x 672 reads 6/8 even with one image, so 6/8 there is normal rather than a partial failure.

The first two traps inflated the limit: the corrected sweep gives 2 x 1280 x 800 rather than 4, and
6 x 100 x 100 rather than 7. The edge is not a cliff either — an image just inside the region reads
exactly as well as one with its own region (700 x 700, 157 of 289 rows inside, 8/8), one that barely
reaches reads about half as often, and one with no rows inside reads nothing.

Story 17 asks for the cap to move to admission, where the row count is known before planning and a
refusal costs only that request. The story carries the problem, the testing method and the
acceptance criteria; diagnosis is in [reports/aligner-region-cap.md](reports/aligner-region-cap.md)
and the evidence in `evidence/aligner-region-1122/`.

## 2026-11-22 — Story 15 merged after review; all 15 stories done (coordinator)

The coordinator merged worker 29's diff byte for byte (19 files + 2 new). The review read every
hunk, and the design holds up: the vote table is composed identically on every rank because a gate
is one synchronous collective over the domain; the driver decides from its own step, never from
another driver's report; a refused step sends no `finish`, which a follower would read as poison;
and the mailbox drain in the `finally` means a step that never started cannot carry an older
step's IDs into a later exception. Two fixes on top of the merge: the socket follower's
`finished` docstring claimed it "returns no failure" when `_reply` returns its own local verdict
(the surrounding safety argument was already right, so only the sentence changed), and
`docs/distributed.md` said "replica" at two points where the gate is domain-wide.

A ledger check worth recording: this branch changes 91 upstream Resin files, and MODIFICATIONS.md
lists them all. The check needs the real baseline — Resin at `2638d85`, fetched to /tmp — because
comparing against `953a08b` alone mislabels Wright-authored files (`step_transport.py`,
`gaudi_ds41.rs`, `resin-gaudi/`, `models/gaudi/`) as upstream. Verified with blob hashes both
ways.

Story 14's first criterion is now checked: the coordinated layout measures isolated behavior in
`tests/test_distributed_http_refusal.py`, so both serving paths are proven. What waits for a card
session, recorded in story 15: one refusal through a real Gaudi report path (`SynapseError`,
`gaudi_exec::post_accept`), where the class-marked fault path matters most.

All 15 stories are done. Open threads outside the stories: the image size cap nobody owns, and
`scripts/normalize_stubs.py` refusing the Linux stub.

## 2026-11-22 — Story 15: the step gate votes, in the tree, verified on Linux (worker 29)

The coordinated 8-card path now isolates a refusal. A step gate's failure carries a *vote*: each
rank reports its failure text, whether it ran any of the step's rows, and whether its own runner
said it may have changed state. A step is a refusal only when every rank of its domain declined the
plan with a plain `ValueError`/`NotImplementedError` and no rank cast a fault. One function decides
it, `resin/backend/step_transport.py::all_ranks_refused`, and both step transports call it, so a
step has one verdict whichever transport a deployment chose. Design and the two holes the extra
bits close: `reports/story15-design.md`.

Each driver then decides from its own step, in the gate's own collective — no driver waits for
another driver's vote. Story 15's first draft did wait, and a driver whose peers had no step of
their own to run with hung at that wait; the idle-vote bit is what made waiting unnecessary.
`DistributedEngine.step` raises `StepRefused` with the request IDs its Engine restored; the serving
loop fails exactly those and votes no error, so a driver whose step really failed still closes
everyone. A refused step sends no `finish`, which a follower would read as a poison.

Found on the way: the coordinated path never drained the Engine's refused-request record at all —
only the Rust HTTP session turned it on. `DistributedEngine` now turns it on and drains it in a
`finally`, so a step that never started cannot carry an older step's IDs into a later exception.

Verification (typhon, `~/s15-verify`, tree of commit `6bf02c1` plus this change; no card touched,
the live 8-card service untouched):

| Check | Result |
| --- | --- |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | clean |
| `cargo test --locked --workspace` | 29 suites pass, 0 failures |
| `cargo fmt --all --check` | clean |
| the five distributed/step suites, twice | 88 passed, twice |
| the full hardware-free list, once | 1345 passed, 12 skipped, 1 pre-existing env failure |
| `ruff check .` | clean |
| `ty check` | 11 diagnostics, the same 11 at the base commit |

The one failure, `test_purge_typhon_deploy_script.py::test_purge_renames_and_recreates_cache`,
fails identically at `6bf02c1` on the same host: the script refuses to purge while a wright server
runs, and one is running. It is an environment fact, not a regression.

Evidence: `tests/test_step_refusal.py` (the rule, new), `tests/test_distributed_http_refusal.py`
(both acceptance criteria, real Gloo ranks, `attn_dp=2`), a `step_refusal` case added to the 8-rank
`test_real_tp_cp_ep_and_attn_dp_processes`, and two transport tests that the Gloo vote record and
the socket frame carry the same two bits.

Left for a card session, since no card was touched here: the same refusal on a real Gaudi build
(`check_plan`, `gaudi_ds41.rs`), where the report path runs through `SynapseError` and
`gaudi_exec::post_accept` rather than a bare `ValueError`.

The coordinator merged the worktree diff byte for byte (commits below this entry).

## 2026-11-20 — Story 14 verified on Linux; the 8-card gap is now story 15 (coordinator)

Worker 28 (ctx_1b16c63de1e7) finished the Linux verification of story 14. Its result stands:
the local Engines actor isolates a runner refusal, and the coordinated 8-card path does not.

Worker 28 measured the coordinated layout with real Gloo ranks, no cards. `NotImplementedError`
from `forward_distributed` gives the refusing client a 500, then the server is gone: the next
request gets ConnectionRefused, the root rank records `running` False, and every rank records a
clean close carrying the refusal. That is `tests/test_distributed_http_refusal.py`, 12/12 on
typhon, added as a `refusal` case to the existing `tests/test_distributed_http.py` Gloo fixture.
It pins today's behaviour and says so in its name (`..._for_now`). Story 14's first criterion
therefore stays unchecked: the behaviour it asks for is proven on one serving path and measured
absent on the other.

Two side findings, both pre-existing and neither caused by story 14:

- **CI's clippy step would fail on this branch.** `RunnerMetrics::new`
  (`crates/resin-py/src/metrics.rs:132`) took its eighth argument when story 07 added
  `vision_cache_hits` (`8eb80db`), which trips `clippy::too_many_arguments`. It builds clean on a
  mac because `resin-py` does not compile here, so nothing local noticed. Fixed with the
  `#[allow]` the repository already uses for named-field constructors (`cache.rs:539`).
- **Rustfmt had drifted on eight files** of vision work (`gaudi_ds41.rs`, `gaudi_exec.rs`,
  `gaudi_glm.rs`, `gaudi_qwen.rs`, `gaudi.rs`, `media_payload.rs`, `resin-core/metrics.rs`,
  `resin-gaudi/ds41/mod.rs`). The tree was clean at `953a08b`, and no CI step runs `cargo fmt`,
  which is why it went unnoticed. `cargo fmt --all` now brings it back to the rustfmt AGENTS.md
  asks for. Formatting only.

`scripts/rust_build_and_types.py` also fails its `scripts/normalize_stubs.py` step on Linux: the
generated stub carries `Incomplete` in Linux-only classes (`Ds41Fill.fill` and friends), all added
by vision work, and the script refuses a stub with any `Incomplete` left. CI never runs that
script, so this hits a developer setup, not the pipeline. Left alone; it needs its own fix.

Story 14's remaining work is `goals/vision-tower/15-refusal-ends-the-8-card-server.md`: put a
"the runner refused this plan" bit on the collective step gate, the way the native rank gate
already reads a peer's `ValueError` or `NotImplementedError` (`gaudi_ranks.rs:517-519`). Stories
done: 01-13. Story 15 is the open one, plus story 14's first criterion.

## 2026-11-20 — Story 14: fix applied, verification running (coordinator)

Worker 27 finished. Its change sits in the working tree, uncommitted: a runner refusal that
leaves the Engine intact now names its requests to the HTTP actor, which fails those clients and
keeps serving (`step_failures` mailbox in `crates/resin-core/src/engine.rs`, drained by
`Session::fail_refused_requests`, handled in `engines_actor`). No new `ErrorKind` variant, and the
design record explains why: the actor's missing piece was which requests to fail, not which error
kind it was (`reports/story14-design.md`). Six new tests, four of them on the actor path; the
coordinator confirmed the merged files match the worker's tree byte for byte, and the
`resin-core` tests pass on a mac.

Worker 27 found the limit that matters, and the coordinator confirmed it in source: the shipped
8-card layout does not run that actor. `resin/server/distributed.py:149` takes its step through a
collective vote, so a refusal there still ends every rank. Worker 28 is verifying the whole thing
on a Linux host and pinning that coordinated-path behaviour with a new card-free Gloo test.
Story 14 stays open until worker 28 reports. Stories done: 01-13.

## 2026-11-20 — Story 13 CLOSED; the counter gap was a metrics-timing artifact (coordinator)

The vision service on typhon came up at drafts 5 on its own. That let one card-free session
close item 1 and settle item 3. Worker 26 (ctx_634c0a6d4c05) ran both checks on the live
server, read-only, with no restart and no purge.

**Story 13 is closed.** All four matrix cells are MEASURED and PASS
(`evidence/story13-drafts5/cells.md`). Boot C is a real drafts-5 boot: `-c 262144 -np 8
--spec-draft-n-max 5`. It reached ready after 32 min 02 s with 352 recipes compiled, no bind
abort, one `ready` line, and no restart. Text cell: accept length is 1 + 395/207 = 2.908, and
one verify row takes 5.000 draft tokens, which matches the flag. Image cell: red42 answers at
273 prompt tokens, word for word the same as at drafts 0.

The cold image path at drafts 5 is step S1 of the counter-gap run, so both image paths are
covered. One honest limit, recorded in the criterion: boot C ran ctx 262144 and the drafts-0
boots ran 131072, so those rows differ in context size too. Both answer the same.

**Item 3 is closed as "not a defect".** Five repeats of a cached image, three with new prompt
text and two byte-identical to the first request, each added 1 hit per rank with 0 images and 0
seconds (`reports/counter-gap-1120.md`). `vision_cache_hits_total` counts every align-cache
repeat. `prefix_cache_entries` was 0 in all 29 snapshots, and `prefix_cache_misses_total` moved
once per request. That LRU stored nothing, so it resolved nothing. `publish_prefix`
(`crates/resin-core/src/resources/paged_kv.rs:1115-1127`) refuses a resident length that is not
a whole block, and a 273-token image prompt never reaches one.

The V4b reading of "no counter moves" came from a `/metrics` fetch that predated its own
request. The actor republishes the metrics snapshot at most once a second
(`crates/resin-py/src/http.rs:798`), and the runner counters arrive with that refresh. In this
run, a fetch 0.07 s after a response still showed values from before it, and a fetch 2.1 s later
had them. Harness rule for later card runs: fetch twice or wait, and check that two snapshot
files differ before you trust a delta. That one mistake produced a wrong story-07 finding that
survived a day.

Story 14 stays open. Worker 27 (ctx_56a5e2ae2325, worktree `story14-runner-errors`) is
implementing it now. Stories done: 01-13.

## 2026-11-20 — Story 08 CLOSED on the Qwen3.5-0.8B preset (coordinator)

All three criteria measured on typhon with `qwen3_5-0.8b-gaudi2`: one card (module 0), port
8085, tree 953a08b (the production Wright 0.3.0 checkout), ready after 22 s. Image POST →
400 `invalid_request_error` "this model serves text only; remove image and video inputs"
(twice, server alive, no traceback); text control → 200 stop ("Paris" before, "Berlin"
after); `/v1/models` → `supports_vision: false`, `input_modalities: ["text"]`. Server
stopped 18:17:44 UTC; eight cards at the 768 MiB baseline; production not touched.
Evidence `evidence/story08-qwen35-08b/`. Boot needs no purge and no maturin: Python only,
86 recipes compiled in 5 s. Stories now done: 01-12. Open: 13 (drafts-5 cell), 14.

## 2026-11-20 — Story 08 reworded to text-only presets; Qwen3.5-0.8B staged (coordinator)

Story 08 now asks that a **preset** with `media=False` refuse images, not that a model be
natively text-only. No supported checkpoint is text-only: Qwen3.8-27B, the Qwen3.5 dense
sizes, GLM-5.3-Flash, Qwen3.8-Flash-Next-FP8 and DeepSeek-V4.1-Flash all declare a
`vision_config`. The story file records that table, names `qwen3_5-0.8b-gaudi2` as the
test preset, and keeps the 2026-11-20 `qwen4_exp-gaudi2` run as PASS for the refusal path
with its three Qwen3.5 cells marked NOT RUN. The file name stays for stable links.
Weights downloaded on typhon to `/mnt/inference/models/Qwen3.5-0.8B-FP8` (revision
`1423a80`, 1.2 GB, 11 files), enough for one card. The refusal run still needs a free card.
## 2026-11-20 — Card session closed; production restarted (coordinator)

Worker 24's session (ctx_8c7ddfccbc7a) passed all four queued checks (report
`reports/story-card-session-final.md`, evidence `evidence/card-session-1120/`, commit
3bb636e): story 13 matrix PASS at drafts {0,3} (drafts 5 not run — logged), preflight
transcripts exit 2 before any weight load, story 10 PASS (decode 293 tok/s vs production
baseline median 145), story 08 live 400 PASS, story 12 4/4 verbatim PASS. Stories 01-06,
08-12 closed; 13 open only on the drafts-5 cell; 14 parked. Production
~/inference/wright/ds4.1 restarted on its 0.3.0 tree, ready 09:25 UTC, port 8083.
Two decisions for the user: (1) check_context_length refuses both serve.sh files'
WRIGHT_CTX=262144 — change the preset to pin 262,144 for the 8-card deployment or soften
the check, before either deployment syncs wright; (2) detect.py misses qwen4_exp
architecture, so `wright -m` cannot boot Qwen3.8-Flash-Next-FP8.

## 2026-11-20 — Card session done: stories 08/10/12 PASS live, 13 matrix {0,3} PASS (worker 24)

All four queued checks ran on typhon at ctx 131072, repo 13d7def. Story 13: matrix cells
(a) drafts 3 + text, (b) drafts 3 + image, (c) drafts 0 + text, (d) drafts 0 + image all
reached ready and answered right; accept length 4.000 proves the drafter live; drafts 5
NOT RUN (3 stands in). Preflight LIVE: both refused boots exit 2 before the weight load.
Story 10: decode c=4 293 tok/s, single-stream 212-266 tok/s vs baseline median 145 /
p90 190, PASS within 10%. Story 08: live 400 "this model serves text only..." from a
qwen4_exp-gaudi2 boot on port 8085, PASS. Story 12: 4/4 published examples verbatim,
prompt_tokens match, criterion closed. FINDINGS: serve.sh's default WRIGHT_CTX=262144
now exits 2 at once (both deployments need the default changed or a 256k preset); and
`wright -m <path>` cannot detect Qwen3.8-Flash-Next-FP8 (qwen4_exp missing from
detect.py), so story 08 booted via `python -m deploy.serving`. Cards free at 768 MiB.
Evidence: evidence/card-session-1120/. Report: reports/story-card-session-final.md.

## 2026-11-20 — Card session running (worker 24); worker 23 died on its own model (coordinator)

User rule: dispatch workers with --model flourite/qwen3.8-flash-next — a model that stays
up independent of typhon. Worker 23 ran on typhon/ds41-flash and died looping 500s the
moment the coordinator stopped that server for the session. Worker 24 (ctx_8c7ddfccbc7a)
carries the same S1-S7 checklist on the flourite model. Coordinator pre-staged: rsync
done, recipe cache renamed. Production ~/inference/wright/ds4.1 is STOPPED; the
coordinator restarts it via its serve.sh when the session ends.

FINDING for the user (worker will capture transcripts): check_context_length (b16c22d)
refuses --context-length above the preset's pinned 131,072, and BOTH serve.sh scripts
pass -c 262144 — the preflight would break both deployments on the next sync. Session
boots at WRIGHT_CTX=131072. Worker 23's story-10 bench script (scripts/
mixed_load_bench.py + tests) committed as 13d7def.

## 2026-11-19 — Story 13 preflight implemented card-free, committed b16c22d (worker 22)

Three rules, tests in tests/test_startup_preflight.py (13): (1) check_context_length —
--context-length above the preset's pinned context is refused (no rope/graph cap exists
in code; the preset's own value is the bound, nothing invented); (2) --spec-draft-n-max
range checked early, now also against the checkpoint's dspark_block_size, with every
combo validate_gaudi_options already rejected; (3) model.py _check_step_tables() runs
before the weight upload, the one shared VIT/LAYER/HEAD_TABLES naming aborts a bind gap
at build (the vit.vmeta class). All flag checks exit 2 before any card claim. Criterion
4 [x]; criterion 5 (boot matrix) queued for the card window. Coordinator note: the
stale-resin macOS failures (tests/test_deploy_models.py 12, CachePool import) are
PRE-EXISTING (verified against the stash) — run the hardware-free suite from a built
.venv or CI, per AGENTS.md.

## 2026-11-19 — Story 12 published (docs/vision-examples.md), committed 49c3af9 (worker 21)

Three images in docs/images/ (sha256-verified), one full curl example, the story 04
two-image example, verbatim answers cited to validation-pass1, story 04 verify5, and
story 07 fix3 (build b8c4813), and a re-run-and-judge note. One criterion stays open by
design: a developer runs it on their own server (needs a card window). Done: 01-07, 09,
11, 12. Open: 08, 10, 13 (preflight in progress, matrix queued), 14 (parked).

## 2026-11-19 — Story 13 preflight attempt 2 (worker 22); worker 20 stalled clean (coordinator)

Worker 20 stalled mid-read with the tree clean (policy: stopped, fresh worker). Worker 22
(ctx_c5b8d01057e7), short ordered spec: provable ctx-size bound from geometry (do not
invent a rope cap), early validate_gaudi_options combos, spec-draft-n-max range early,
and a build-time assertion that both programs' step-table binds come from the shared
_embed_names (the vit.vmeta class, 540e88b follow-through), with
tests/test_startup_preflight.py. Predecessor lead still open: whether rope tables cap
context in code; if not provable, validate against graph shape caps / page math only.

## 2026-11-19 — Story 07 closed; card-free round running; card work queued (coordinator)

Story 07 PASS on cards (round 3, b8c4813), committed b6ce5ec: digest-keyed align cache,
8 images / 160 MiB per rank; repeats answer in 0.6 s with zero tower launches. Known
metrics gap (recorded, unfixed): a byte-identical full-prompt repeat shows no
vision_cache_hits increment — the KV prefix cache answers before the tower is consulted.
Done so far: 01-07, 09, 11. All worker sessions closed per the user.

Card-free round dispatched: worker 20 (ctx_9bd11d420e1a) implements story 13's fail-fast
preflight (ctx-size validation, unsupported flag combos, bind-gap check at build time);
worker 21 (ctx_157f2054995b) publishes docs/vision-examples.md with the three images and
card-verified answers (story 12, user chose docs/ as the home).

QUEUED CARD WORK (user: develop what we can, do card work later — needs an exclusive
window, one session fits it): (1) story 13 boot matrix {drafts 0,5} x {text,image} + the
preflight's live proof; (2) story 10 text-only speed vs the pre-vision baseline; (3)
story 08 live check on a text-only preset boot. Server on typhon is DOWN since the story
07 run; the user's other traffic resumes whenever they restart it.

## 2026-11-19 — Story 07 round 3 on cards: PASS, the align cache reuses correctly (worker, task_502d7372d2bb)

Repo b8c4813, purge boot (ready 24 min 53 s, 352 compiled / 0 cached, no maturin
— Python only). `_stage` now gives each new key a FREE slot; eviction reuses the
freed slot. All checks pass: V2 hit 0.6 s with images +0 / seconds +0 / hits +1
per rank; V4 (red42 with blue99 resident, round 2's collision) answers red /
HELLO 42; V6 ([red42, blue99]) answers both correctly and distinctly on hits;
V8 (one pixel changed) is a cold pass, not a hit. One loose end: V4b, a
byte-identical repeat, answers correctly but moves no counter, so
`vision_cache_hits_total` under-reads on that path — a metrics story, not a
correctness one. CHANGELOG reuse claim restored. Cards freed at 768 MiB.
`evidence/story07/fix3/`, `reports/story07-align-cache.md` round 3.
## 2026-11-19 — Story 07 round 2 on cards: crash fixed, a hit returns the wrong image's rows (worker, task_9b06ced4a4ee)

Repo 581c124, purge boot (ready ~22 min 58 s, 352 compiled / 0 cached, no maturin
— Python only). V2 PASS: the OrderedDict fix ends the crash, a repeat answers in
0.60 s with images +0, seconds +0, hits +1 per rank. V4, V5, V6 FAIL: a cached
repeat returns another image's aligner rows. V4 (red42 after blue99) answered
blue / HELLO 99, and V6 answered blue for both images — the story 04 x 07 check,
the decisive one. Cause: `_stage` (vision.py:382) gives every new key slot 0
until the cache holds 8 keys, so a cold image overwrites the previous image's
rows while the old key still maps to slot 0. The metrics report a clean hit, so
the wrong answer is silent. V1, V3, V8 PASS (no digest collision). V7: a 28k
prompt earns `cached_tokens: 27904` and one prefix hit on its repeat, so
radix_min 20480 explains why short prompts never hit. Round 3: allocate a free
slot per key, plus a CPU guard that stages two images and asserts two slots.
The crash this round fixed was the story 14 class — story 14's priority stands.
CHANGELOG reuse claim rewritten to the truth. Cards freed. `evidence/story07/fix2/`.
## 2026-11-19 — Story 07 align cache FAILS on cards: first hit crashes (worker, task_8d838e2a5cbd)

Repo 8eb80db, purge boot on typhon (352 compiled / 0 cached, ready 20 min 30 s,
maturin rebuilt in 12 s). V1 cold PASS: red42 +1 image per rank, +6.50 s
seconds (incl. the one-time 32x64 tower compile), answer right. V2, the first
cache hit, returned HTTP 500 and killed the server: `AttributeError: 'dict'
object has no attribute 'move_to_end'`. `VisionTower._lru` is a plain `dict`
(vision.py:283); the hit path calls `move_to_end`, which only
`collections.OrderedDict` has. The CPU guards read the source and never run
the cache, so they missed it. V3-V8 not run. Fix: import OrderedDict, one
line; then re-verify the full V table. Cards freed at 768 MiB. The pre-written
CHANGELOG claim is reverted. `reports/story07-align-cache.md`,
`evidence/story07/fix1/`.
## 2026-11-19 — Story 07 verify attempt 2: worker 20, short ordered spec (coordinator)

Worker 19 stalled before touching typhon (policy: stopped; cards confirmed free by the
coordinator). RPLAN: the long specs correlate with early stalls, so worker 20
(ctx_bdd6dfabcb48) got a SHORT numbered checklist (purge, sync, maturin, boot, V1-V8,
stop, paperwork). Same task, fewer words.

## 2026-11-19 — Story 07 implementation committed as WIP; card verify dispatched (coordinator)

Worker 18 stalled after writing the whole story 07 fix (policy: stopped, replaced). Its
implementation, committed as WIP 8eb80db after the coordinator re-ran the CPU checks
(24 tests, ruff, ty clean): `DeepSeekV41Image.digest` exposed in media_payload.rs (SHA-256
over grid+patches, domain resin.deepseek.image.v1); VisionTower keeps an 8-slot / 160 MiB
per-rank align cache keyed by that digest (d2d stage from abuf; a hit is one d2d, no
launch); counts moved into the tower so a hit adds no image/second; new metric
vision_cache_hits plumbed core -> PyO3 -> HTTP. Worker 19 (ctx_7c7f5da9565e) verifies on
cards: maturin rebuild (Rust changed), purge boot, V1-V8 (cold/hit alternation, the
story-04 x 07 two-image interaction V6, a modified-pixel digest-collision guard V8, and
the 25k-token radix_min observation V7). radix_min 20480 gate (ds41/mod.rs:522) stays the
lead for why short prompts never prefix-hit; V7 just reports.

## 2026-11-19 — Story 11 committed; story 07 fix round dispatched (coordinator)

Story 11 PASS on cards, committed 63305cf: `resin:vision_images_total` /
`resin:vision_seconds_total` (runner -> core snapshot -> PyO3 -> HTTP encoder), docs and a
CPU guard included. Story 07 NEEDS-CHANGE: every repeat reruns the tower (~0.219 s), and
an identical prompt never scores a prefix hit — coordinator's lead: ds41 gates radix
reuse at `most > radix_min` (ds41/mod.rs:522, 20480), so a ~500-token prompt can never
hit; likely by design, not a bug. Worker 18 (ctx_00d97243907e) fact-checks that from
code FIRST, then implements a digest-keyed align-rows LRU in the runner with a
cache-hits counter, verifies on one purge boot (4 checks), or stops with evidence.


## 2026-11-19 — Story 11 PASS on cards; story 07 re-measured NEEDS-CHANGE (worker, task_7d742d9c8af8)

`/metrics` gained `resin:vision_images_total` / `resin:vision_seconds_total`, emitted where
the tower runs (`_forward_vision`, ds41 runner) and carried through the four Rust sites
(core record, resin-py boundary, http encoder, runner). Purge boot 352 compiled / 0 cached,
ready 22 min 06 s. Story 11 PASS: one image request +1 image / +2.12 s (incl. the one-time
55x74 compile); a text request +0 exactly. Story 07 NEEDS-CHANGE: the tower reruns on every
repeat — +1 image and ~+0.219 s for a same-image/different-question call AND for four
back-to-back identical requests, where prefix hits stayed 0 and `cached_tokens` 0 (nothing
was resident to reuse; `prefix_cache_entries` 0 throughout). The align-cache fix was NOT
implemented, per the run plan; it sizes at ~0.22 s device time per repeat call. Open
question for that fix round: why an identical prompt never registers a prefix-cache hit.
CPU prep time is a recorded gap. Cards freed. `reports/story11-metrics-07.md`.

## 2026-11-19 — Story 04 PASS on cards (verify 5): the tower graph no longer binds the align region

The second writer was Synapse's memory plan, not a kernel: a recipe plans its graph tensors into
the ranges it binds, and the bound 20 MiB `vit.align` was the only one — the a1 GEMM's output was
PLANNED onto the region's front. The cure removes the bind: the tower ends at the a2 GEMM writing
persistent `vit.abuf`, and `forward` copies the rows into the region with one stream-ordered `d2d`
(`vit.vbase` and the copy node are gone). Acceptance probe PASS (round 4's probe FAIL was our own
sentinel refill between the launches); purge boot 352 compiled / 0 cached; checklist steps 2-12
all PASS, drafting on and off. Story 04 criteria checked. Committed as 18dc2fe.
`reports/story04-card-verify5.md`. Dead code left behind (recorded follow-up): the
`rg_vit_copy_f32` kernel and `geom_vit_copy` are no longer referenced; `vbase` in the glue is
unused by the tower.

## 2026-11-19 — Story 04 verify 2: FAIL; second writer confirmed, boot 2 unused (worker 14)

The server run of the purge boot (352 compiled, 0 from cache, ready 06:06 UTC) still
fails step 3 with the exact round-1 answer; step 2 passes. The sentinel witness says
why: within a launch the copy now writes exactly its rows at the right base, but
another tower node writes columns 0..406 (6x9) / 0..889 (12x18) BEFORE it — so a
second image's launch tramples the first's rows. Single images never read the
trampled rows, which is why story 02 and step 2 pass. Next lead: `vit_gelu`'s
`geom_elem` or the final aligner GEMM (the span scales with the grid's vit tokens,
not nl); the witness needs no server. Fix KEPT, story OPEN, boot 2 of 2 unused.
`reports/story04-card-verify2.md`.

## 2026-11-19 — Round 5 design change: align leaves the tower graph entirely (coordinator)

Worker 16 (ctx_2a12aa6ad071) round 4 failed the one-card acceptance probe and stopped per
rule (0 boots used). Evidence kills round 3's diagnosis: with `vit.abuf` staging, the GEMM
and copy behave (align[6]==abuf[0]) but columns 0..406 are STILL trampled — the writer is
the unfold+a1gemm pair's compile-time placement (verify3/tailcopy2.log localizes it: the
pair alone writes 31 columns beyond the copy's; neither node alone). Chasing Synapse's
graph-tensor placement node-by-node has failed three rounds.

Round 5 removes the hazard: the tower graph no longer binds vit.align at all. Graph ends
at the a2 GEMM writing abuf (persistent); VisionTower.forward copies abuf's nl columns
into align at column base with device.d2d after each launch. No graph tensor in the
tower graph can alias a region the recipe never binds. abuf staging committed as
6625fed. Worker 16 re-tasked (ctx_8e051f9a38b2): guards -> one-card two-stacked-launches
probe -> ONE purge boot -> steps 2-12 -> close-out or stop-with-evidence. If THIS fails
at the probe, we stop card whack-a-mole and take the report to the user for a design
review (possibly upstream Synapse geometry behavior).

## 2026-11-19 — Diagnosis CLOSED (staging-buffer fix in tree); worker 16 verifies (coordinator)

Worker 15 stalled once (policy: stopped it) but closed the diagnosis first. The second
writer is named: the aligner's LAST GEMM writes a graph tensor (a2), and Synapse places
that graph-tensor output BY ADDRESS into the recipe at compile time — onto the front of
the bound `vit.align` region. Every launch then writes the GEMM's padded output extent
into region columns 0..~407 before the copy runs. Witness: `verify3/a2bound.log` — with
the GEMM output bound to a persistent buffer instead, a launch touches ONLY the copy's
own 6 columns. Fix already drafted in the working tree (uncommitted): `vit.abuf`
persistent staging buffer (ABUF_COLS = MAXLL + 1024 headroom for the padded stores),
GEMM writes it, copy into align kept.

Worker 16 (ctx_2a12aa6ad071, kept open) round 4: CPU guards -> one-card acceptance probe
(two stacked launches, launch-1 rows survive; verify4) -> ONE purge boot -> checklist
steps 2-12 -> paperwork or stop-with-evidence. Cards free; boot budget 1.

## 2026-11-19 — Worker 14 stopped; round 3 continues with worker 15 (coordinator)

Worker 14 stalled a 6th time (mid probe-iteration, after tail/tailcopy/whose_data
bisection). Stopped per policy. Round 3 continues with worker 15 (ctx_f31464a52a32, kept
open), spec self-contained from verify2 report + verify3 probes: rerun a2bound/where
probes, name the writer (leading theory: the copy node's presence changes Synapse's
memory plan so the aligner GEMM's padded-extent graph output aliases align's first ~400
columns), smallest fix consistent with how other ds41 graphs place persistent regions,
ONE purge boot, steps 2-12, close or stop-with-evidence. Turn-discipline rules
repeated in the spec (<=110 s commands, nohup+pidfile, never end turn mid-boot).

## 2026-11-19 — Worker stall policy: regroup on the next stall (user instruction)

User rule, effective now: if a worker stalls (ends a turn without worker_done) again, do
not re-steer it — regroup, replan, and continue with a NEW worker. Worker 14
(ctx_73c1e5dab658) stalled 5 times total across the story 04 rounds; it is on its final
resume. If it stalls again, stop it, and dispatch a fresh worker whose spec carries the
state from `reports/story04-card-verify2.md`, the verify3 probe set
(`evidence/story04/verify3/`), and this file's typhon-state notes.

## 2026-11-19 — Story 04 verify2: copy node innocent; second writer under probe (worker 14 + coordinator)

Worker 14 (ctx_50a8db90d43e): the node-param fix is deployed and proven — `rg_vit_copy_f32`
now takes `nl`, `geom_vit_copy` sizes from nodeParams, telemetry shows it writes exactly
its cells at the requested base. Step 3 still FAILs byte-identically, because a SECOND
writer in the tower tramples region columns 0..406 (6x9) / 0..889 (12x18) on every
launch — before the copy runs. Step 2 (single image) passes because the copy rewrites
the same range at base 0 afterward. Suspects named in `reports/story04-card-verify2.md`:
the aligner's final GEMM geometry, vit_gelu's geom, then vit_hsum/vit_smask64 from the
audit. The repro is now a 2-minute one-card sentinel probe — no boot needed. WIP fix
committed as b0a06a7. Boot budget 1 left.

Final round dispatched (ctx_73c1e5dab658): probe-first loop, name the writer and its
geom line, fix at the true writer (not by moving the region), then ONE purge boot for
steps 2-12 and close or stop-with-evidence. Follow-up story candidates accumulating:
padded-maxSizes geom audit (vit_hsum, vit_smask64), negative-pos0 fill arithmetic,
>1024-row admission cap.

## 2026-11-19 — Story 04 debug 3: param fix proven; second trampler found (worker 14, in progress)

Mid-run status (dispatch ctx_50a8db90d43e): the `geom_vit_copy` node-param fix is proven
correct on-device by kernel telemetry (base and nl arrive right). It exposed a SECOND
writer: with a sentinel-filled align region, one 6x9 launch still overwrites columns
0..406; columns 407+ and nearby guards are untouched. Diagnosis: a graph tensor's
workspace ALIASES the persistent align region's first ~8 MB — the same padded-maxSizes
class, likely an aligner GEMM sized for a far larger token count. The server run is the
only faithful witness, so boot 1 of 2 (purge + full compile) started 05:44:33 UTC. If
step 3 still shows the last-image signature, the worker reports with the sentinel
witness rather than burning boot 2. The geom_* audit found 15 kernels reading an
INPUT maxSizes; `vit_hsum` and `vit_smask64` read one where the operand is a graph
intermediate in the tower — same class as vit_copy was, candidates for a follow-up
story. CPU checks green (pytest 14, ruff, ty, clippy; no
Rust touched). The purge script ran for real: cache + ~/.cache/resin/gaudi renamed with
a manifest.

## 2026-11-19 — Story 04 card verification FAILS; suspect stale recipe replay (worker 14 + coordinator)

Worker 14 (ctx_e0963238b0df) verified on cards: step 1 rebuild proof PASS (maturin
exit 0, `_resin.abi3.so` 02:44:25, fixed tree confirmed), step 2 single image PASS,
step 3 two-image FAIL — 'blue, HELLO 99' twice, pass 1's bug verbatim; step 4 shows
answers track the request's LAST image (no caching); step 5 three-image garble
identical to pass 1. Report `reports/story04-card-verify.md`, evidence
`evidence/story04/`. Server stopped clean; cards free. NOT committed as a story pass.

Coordinator's diagnosis from the raw log: the boot said '12 compiled, 340 FROM THE
CACHE' despite a fresh `$HERE/cache` — 340 hits cannot come from a renamed-away dir.
PROGRESS's typhon notes say `~/.cache/resin/gaudi` is a SHARED kernel cache that
serve.sh's cache rename does not touch. The wrong answers exactly reproduce the OLD
kernel signature (every span shows the last image: old vit_copy always writes row 0;
old vit_merge reads only words 0..3). A NEW-kernel failure where vbase reads 0 would
instead show later spans as zero rows, not as the last image's content. Hypothesis:
the recipe/kernel cache key ignores kernel .c source, so stale compiled graphs
replayed and the new code never ran on device.

Worker 14 re-tasked (follow-up ctx_b76aa321d05b): inventory the cache paths and the
recipe identity's key inputs; discriminator boot with ALL caches purged (boot must
show a real full compile); rerun steps 2-3; PASS means the cache key is the real bug
(propose fix, don't implement) and story 04 closes in that boot; FAIL means a
device-side vit.align witness to separate vbase-not-reaching from merge-not-decoding.
Budget 3 boots.

## 2026-11-19 — Cards freed; worker 14 verifies story 04 on 8 cards (coordinator)

The user stopped the other inference traffic; typhon's 8 cards are free and the server is
down. Worker 14 (dispatch ctx_e0963238b0df, kept open) runs the story 04 card checklist:
rsync + maturin rebuild first (both crates changed), steps 1-12, evidence to
`evidence/story04/`, report to `reports/story04-card-verify.md`, stops the server clean.
Story 11's metric change waits behind it in queue: an edit to `runner.py` mid-run would
ride the worker's rsync to typhon half-reviewed. After story 04 verifies: commit, then
story 11 (implement + verify + story 07 re-measure on the still-running server), then
stories 13 and 10 need restarts and benchmarks while the cards are still free — tell the
user before long jobs that outlast the story 04 window.

## 2026-11-19 — Story 04 fixed in code; card verification pending deploy (worker 12 + coordinator)

Worker 12 (dispatch ctx_88d59a8905ae) fixed all three story-04 sites; report
`reports/story04-multimage-fix.md`. The mechanism for a per-launch value: node params are
hashed into the recipe cache key and `rg_launch` takes no arguments, so a persistent
(1,) i32 staging tensor (`vit.vbase`, h2d'd before each launch) is the only way to tell
the kernel its destination row without bloating the compile cache. The step media table
grew from 4 words to `VMETA_WORDS = 132` (32 (start,H,W,base) groups + a (0,-1,0,0) end
marker); the Rust fill (`media_table()` in ds41/mod.rs) lists every image whose span
reaches the step, and `vit_merge.c` scans the groups and stops at the marker — a text or
draft step reads one word, so story 10's speed path is untouched. check_plan's dead
`images > 1` refusal is removed (it counted slots, not images). Beyond 32 images or 1024
stacked region rows, extra images merge from raw marker embeddings: clamped, not raised,
because a post-accept raise kills the server (story 14). A cap at admission is a known
gap, unowned.

Changed files: `kernels/vit_copy.c` (reads `vbase`, writes column `base + u / nb`, drops
rows past the region), `kernels/vit_merge.c` (group scan), `deepseek_v41/{vision.py,
layers.py,model.py,runner.py}`, `crates/resin-gaudi/src/ds41/mod.rs` (+4 unit tests),
`crates/resin-py/src/gaudi_ds41.rs`, and the new hardware-free
`tests/test_ds41_multimage_vision.py` (10 tests, all 10 fail against the pre-fix tree).
`CHANGELOG.md` is NOT updated — the worker's edit set excluded it, and its Unreleased
entry still says several images come with a later story. Update it when the card run passes.

Checks on the mac: `cargo clippy -p resin-gaudi` clean, `cargo test -p resin-gaudi` 47
passed, `pytest tests/test_ds41_multimage_vision.py tests/test_ds41_draft_binds.py` 14
passed, ruff clean, ty clean. `resin-py` cannot compile on macOS (Linux-only `libc` and
`http_replicas` cfgs), so workspace-wide clippy was not run there; that was already true
pre-change. CI runs it on Linux.

**Deploy note: BOTH Rust crates changed (`resin-gaudi`, `resin-py`), so the typhon deploy
needs the maturin rebuild after rsync — `scripts/sync-typhon.sh` then
`scripts/build_gaudi.sh --dev` (or `cd repo && .venv/bin/maturin develop --uv`), or the
bug reproduces.** Kernel edits alone would have needed no rebuild (they key on digest).

The report carries a 14-step card checklist; steps 1-8 are the core, 9-14 are the edges
(token budget, text-only speed, drafts on/off, the >32-image gap, tensor parallel). The
deploy directory on typhon IS the live server, so card verification needs the server
exclusively (~20 min restart). Paused for the user to clear the traffic. Save raw answers
to `goals/vision-tower/evidence/story04/`; the images from
`evidence/validation-pass1/` (`red42.png`, `blue99.png`, `page.png`) are the inputs.

## 2026-11-19 — Story 04 scope: three sites, not one; story 14, the server-kill hazard (coordinator)

Worker 10's map report (`reports/story-validation-map.md`, commit `e323a6e`) arrived late
and independently confirms the `vit_copy` row-0 bug and adds two sites story 04 needs:
the vmeta fill and `vit_merge.c` merge ONE image per step (ds41/mod.rs, the `break 'image`
at the first overlapping span), and `check_plan` (`crates/resin-py/src/gaudi_ds41.rs`)
counts media SLOTS not images, so its multi-image refusal is dead code — a request's whole
payload sits in one slot (`crates/resin-py/src/planning.rs`). That is why pass 1 got a
silent wrong answer, not an error.

**Story 14 (file `14-post-accept-runner-error-kills-server.md`, commit `1337596`), the
hazard found in that read:** a runner error raised AFTER the Engine accepts a request ends
the inference actor — the whole server dies, not just the request. Chain, all verified in
source: the runner raises from `forward` (`gaudi_ds41.rs` `check_plan`) →
`crates/resin-py/src/lib.rs:1448` → `fail_output`; `runner_error_is_post_accept`
(`runner.rs:203-211`) returns false, so the error is `core::Error::rejected` →
`resin-core/src/engine.rs:1129-1140` puts the rows back and returns `Err` → the actor loop
ends with `?` (`http.rs:856-870`) and `run_server` returns. Admission-time refusals are
fine (HTTP 400, `http_session.rs:1060-1073`). Consequence for every story: a check that
makes the RUNNER refuse a plan must run on a test server, never on 8083. The story-04 fix
adds no new post-accept raise; the remaining `this runner has no vision tower` raise is
pre-existing and belongs to stories 08 and 14. Do not "fix" it by making `check_plan`
never raise; that hides the class.

## 2026-11-19 — Validation pass 1 on the live server; the remaining backlog (coordinator + worker 11)

**Live server state on typhon (unchanged through pass 1):** the vision build is LIVE at
`http://127.0.0.1:8083`, alias `ds41-vision`, ctx 262144, `--spec-draft-n-max 3`, pid in
`serve.pid`, up since the attempt-7 verification. The deploy directory
`~/inference/wright-vision/ds4.1` IS that server, so a deploy restarts it. It serves other
people's traffic; any story needing it exclusively (a restart with other flags, a
throughput test) pauses for the user to clear the traffic.

Worker 11 (dispatch ctx_335a60a7b67e) verified stories 03-09, 11, 12 with 21 sequential
requests, no restart. Report `reports/validation-pass1.md`, evidence
`evidence/validation-pass1/`, commit `0cc7c40`; each story file carries its result. Worker
10's first three dispatches produced no output and were closed; its scope is covered by
`reports/story-validation-map.md` and coordinator code reads.

| Story | Verdict | Note |
|---|---|---|
| 03 bad image input | PASS | All 7 cases 400 with a specific `invalid_request_error` message; no crash. No input pixel/dimension cap exists (a 19.8 MB, 3000x2200 PNG is accepted and served) |
| 04 several images | FAIL → fixed in code, cards pending | 200 with the right token budget (two 896x448 images = 533 prompt tokens), but the model saw one image: `rg_vit_copy_f32` wrote aligner row 0 for every image while `Vision.meta` assigns stacked rows |
| 05 images stay | PASS | Follow-up turns re-read the earlier image |
| 06 image tokens in the limit | PASS | 261,757 text + ~1012 image tokens → 400 "context length 262769 exceeds Engine context_length 262144"; `max_image_tokens 1024` confirmed |
| 07 repeat without repeat work | PARTIAL | Second call 2.2x faster, but no metric proves the tower was skipped; the prefix cache only hit the differing text. Needs story 11's counter, then re-measure |
| 08 text-only refuses images | NOT RUNNABLE HERE | Only ds41-vision served. Code path verified: `TextOnlyRecipe.render` raises, HTTP 400, before the Engine |
| 09 /v1/models reports vision | PASS | `supports_vision: true`, `input_modalities ["text","image"]` |
| 11 image work in metrics | FAIL | No image/vision/media metric exists at all; the speculation counters are present and move during image generation (story 13 evidence) |
| 12 published examples | PASS as a draft | `evidence/validation-pass1/examples-draft.md` + 3 images; nothing published |

Still to schedule, in order after the story 04 fix verifies on cards: story 11 (metric
emit; four sites named in `reports/story-validation-map.md` — `RunnerMetricsSnapshot` in
`resin-core/src/metrics.rs`, `resin-py/src/metrics.rs`, the encoder's `runner()`, the ds41
runner around the tower call, plus `docs/metrics.md`), story 07 re-measure, story 13 (boot
matrix + the `--ctx-size` fail-fast check, needs the server exclusively for four boots),
story 10 (text-only speed, needs the server exclusively), story 12 publication (ask the
user where), story 08 live check (needs a text-only preset booted somewhere), story 14.
Story 03's missing input-size cap is a gap nobody owns.

## 2026-11-18 — Story 02 done, with drafting on: synthesis of attempts 1-7 (synthesis worker + coordinator)

Story 02 is DONE and confirmed by the user: the server answers the content of a live input
image, with and without drafting. Lands in commits `bf3210c` (the story) and `540e88b`
(the draft-program bind fix); evidence `evidence/story02-v6/` (8 cards, drafts 0) and
`evidence/story02-v7-drafts/` (8 cards, ctx 262144, drafts 3). Raw history:
`reports/story02-attempt{1..7}.md` and `reports/spec-draft-vmeta.md`. Do not redo the
attempts; the WIP commits `772766a 4a36f71 eb24ed9 11d9187 5b28e03` are folded here.

### What ships

- The vision graph runs per image before language prefill (`deepseek_v41/vision.py`): one
  Synapse program per (n_h, n_w), compiled on first use, npad = ceil(n/64)*64 columns
  everywhere including the MLP region. The tower runs on every rank (the replicated
  embedding graph needs all 5120 aligner rows); `_load` uploads the 259 `vision.*` /
  `aligner.*` tensors under `vit.`. The follower path in `native.build_executor` takes a
  `vision=` argument and the align-region transport (`ALIGN_BYTES`, filled from
  `snapshot`), but the follower does not run the tower.
- Kernels in `models/gaudi/resin_models_gaudi/kernels/`: vit_unfold, vit_rope3, vit_vqkv,
  vit_smask, vit_smask64, vit_gelu, vit_swiglu32, vit_norm, vit_copy, vit_hsum, vit_merge,
  vit_zero(_g), moe_route_vl. All the vit geometries in `synapse/native/glue.cpp` are
  rank 1 with the kernel decoding the cell (attempt 6 converted merge, unfold, smask and
  copy; `~/v6cover.py` / `~/v6merge.py` prove exact values, not just coverage). The two
  exceptions are `geom_vit_zero` and the debug-only `geom_vit_dump`, which stay rank 2.
- Rust: `check_plan` media, `set_media`/`lead()` vision side, step-frame transport,
  follower `apply_vision`, the Ds41Fill marker + media table, `moe_route_vl` bias
  selection. Spans stay intact across prefill chunks: the fill writes a negative start and
  the merge span keys on h/w, so a chunk-crossing span merges column by column.
- Align-region rebinding for multi-image was NOT built (that is story 04, above).
- Server startup end to end: weight load → graph compile → ready, 8 cards, 18-25 min
  (63 GiB per card at 60 MiB/s), all graphs compiled with a fresh `RESIN_GAUDI_CACHE`.
- Drafting: `_embed_names` (`model.py`) is the single source of the embedding op's binds,
  used by both `_program` and `_draft_program`, so a per-shape step table cannot bind in
  one program and go missing in the other. Guard: `tests/test_ds41_draft_binds.py` (4
  CPU-only tests over the two modules' source; two fail pre-fix). A draft step merges
  nothing: `fill_draft` zeroes the whole host table image and the merge node needs h > 0
  and wd > 0, so it copies x to out. Verified on cards at drafts 3: `/metrics`
  `resin:spec_*` counters move during an image request.
- Story 09's mechanism is the `deploy/models.py` `media` flag, live-verified.
- `reports/failfast-startup-checks.md` (code reading, no card runs) lists 35 startup
  failure points; a card-free preflight can prove 20 fully and 5 partly. It measures
  nothing, so there is still no measured boot matrix — story 13 owns that. Two useful
  findings: `--context-length` is validated by type only (`serving.py:318-322`) and
  `validate_gaudi_options` never receives `context_length` (`models.py:839-893`); and the
  `unbound vit.vmeta` class is provable with no card.

### Numerics baseline (attempt 4 numbers, unchanged since; production graph, fresh cache)

Tower vs the torch reference in f32: `~/vit_bisect.py` 8x8 through 32 blocks max 2.3e-3,
6x9 1.3e-2, no NaN; `~/vd4.py` says every stage is bf16 noise. The story's Gaudi test is
green on typhon (one card, `1 passed 1 skipped`): device aligner rows vs the f32
reference, pinned 320x224 PNG, max 0.0147 against a 0.05 bound. Always compare in f32
(`~/v5cmp.py`): a bf16 reference differs from its own f32 run by 0.053 max, so a 0.02
bound is unreachable — that bound, not a tower bug, caused attempt 4's 0.1287 failure.
All 264 production weight regions are byte-equal to the host tensors.

### Rules learned (do not re-derive)

- **Rank-2 TPC index spaces can LOSE cells.** Synapse splits a flattened rank-2 space
  across ~74 members; when a member's flat chunk ends on a dim0 column edge, its
  rectangular loop never runs. Cells vanish when cells/74 is below the column length; a
  chunk at least that long merely overcovers (benign). Prefer rank 1 with the kernel
  decoding the cell from u. Never infer "overcover only" from the sizes — probe coverage
  (`~/cover_probe.py NPAD` at 64/128/192/256, or a sentinel-prefill copy probe like
  `~/v6merge.py`).
- Coverage probing beats in-kernel debugging: in-graph off/end dbg stores reported
  off = end = 0 while cells ran. A probe graph with an unused OUTPUT lets the compiler DCE
  the kernel — always dump the output. `~/probe_cv.py` always fails for this reason.
- `struct.pack` for node params must match the kernel signature in type AND order. A
  `<iiif` pack for `rg_moe_route_vl_f32` (int K, int E, float scale, int marker) put a
  float in an int slot and killed the server at graph compile — after the weight load,
  where earlier attempts never reached. Audit each pack before a run.
- Any kernel reading the step's token table needs `"tok"` in the bind dicts of the ops that
  run it (`rg_moe_route_vl_f32` lives in `ffn` and `dsp_ffn`). Extra bind names are
  harmless; missing ones die with `unbound tok`.
- A custom AP entry for rope3/vqkv in `glue.cpp`'s `ap_for` fails `synGraphCompile`
  (status=26) in any graph with those nodes, at any size. Keep them out; the nullptr
  fall-through compiles and is numerically fine.
- `RESIN_GAUDI_CACHE` keys a recipe file on `{graph.name}-{identity[:32]}`, so a reused
  dir replays an EARLIER graph's recipe under the current name. Fresh dir per run; never
  reuse `/tmp/vc*`. Compare `graph.identity()[:32]` (`~/ident.py`) with
  `<cache>/recipes-*/<name>-<hash>.recipe` to see whether a graph ever compiled. "Only 4x4
  compiles fresh" was this artifact — 4x4 never compiled fresh.
- `get_dim_size` of a stream input is unreliable in-kernel (rope3 read dim1 = 1). Pass
  sizes as node params or a table. A 128-lane store into a 64-wide dim 0 silently clamps
  its second half. A tensor handle cannot be selected by a runtime value.
- Synapse tensor memory is dim0-fastest and h2d uploads numpy bytes as-is: pass arrays in
  device order (`loading/upload.py::_plain` does not transpose). Host views of dumps:
  element (i, j) with i = dim0 sits at flat i + X*j, so a token-major dump is
  `f.reshape(Y, X)`, NOT `reshape(X, Y).T`; sdpa o4 is `f.reshape(HEADS, npad, 64)[h,t,d]`;
  the c4 region is `f.reshape(16, npad, 1024)[h,t,i]`. `d2h`'s shape is an ELEMENT count,
  not bytes.
- bf16 numpy bits: `torch.from_numpy(v).view(torch.bfloat16)`, never
  `.astype(np.float32).to(torch.bfloat16)` — the cast reads bf16 bit patterns as integers
  (the reference ViT reached 1.8e19, and the Gaudi test's "failure" was that).
- sdpa_recomp_fwd_bf16: q,k,v,o dims (64, tokens, heads, 1),
  linear(d,t,h,s) = d + 64(t + Tq(h + H s)); it NEEDS its 4th (mask) input, additive bf16,
  0 visible / −30000 hidden. Attending to padding caused the old block≥1 error and the
  block-2 NaN. batch_gemm (params False, True): A(K,M,S) B(K,N,S) → C(N,M,S); the
  flattened-1024 order for wo4 is `o.transpose(1, 2, 0).reshape(n, DIM)`.
- gelu/softmax/silu/rms_norm builtins fail (status 26) — write kernels. No RMW: a node may
  write a persistent tensor only as its sole output. `half` is reserved in the TPC C
  dialect. Kernel GUIDs are `rg_<file-stem>_f32`; kernels auto-glob `kernels/*.c`; geometry
  dispatch is by prefix in `glue.cpp`'s `geom_for`.
- Probes need `PATH=$HOME/.local/bin:$PATH` (tpc-clang) and a fresh cache dir; card 0
  suffices. `pkill -f vit_...` from an ssh command line kills your own shell.
- A kernel writing a PERSISTENT tensor may not read a GEMM output in small graphs (status
  26); production graphs compile fine. Dump only kernel-produced tensors.
- `/metrics` can show stale speculation counters for a few seconds after a request. Do not
  conclude "drafting off for media" from one immediate snapshot.
- Keep a live handoff file (`reports/story02-attempt<N>.md`) from the start and update it
  whenever you learn something a successor must know. Retire workers BEFORE
  auto-compaction: workers 4 and 5 both froze at ~70% context yet left usable reports.

### Dead ends (do not repeat)

- `vit_merge` and the other rank-2 vit geometries losing cells: fixed in `bf3210c`. The
  merge also had a wrong delim read (`vit.delims` was uploaded as a (3, 5120) bf16 stack
  but declared (3, LLM) BF16; now an (LLM, 3) F32 tensor end to end) and a `tok >= 0` span
  guard that killed chunk-crossing spans.
- The one-block ~15% error was the rank-2 cell loss in rope3/vqkv (head slots 1..5 lost at
  every npad), not the wo4 batch_gemm slot order or the `apply_rotary` layout, and not
  sdpa — `~/sdpa_test.py` shows every head at bf16 noise when fed the right layout.
- The attempt-1/2/3 numerics tables are all superseded (stale recipes for 1-2, the rank-2
  bug for 3). Use the baseline above. The 0.78 / 1.29 / 3.7e-7 contradictions were probe
  bugs (identity weights in `MODE="copy"`, a transposed align-region read).
- The Gaudi test's failures were FIVE test-only bugs, not tower bugs: `opened.destroy()`
  (Device has `close()`), `_Args` missing `dim = 5120`, the reference state dict stripping
  `vision.` twice under `strict=False`, the bf16-bit cast above, and a `d2h` byte-vs-element
  count that read 4x the region.
- `router_bias_vl` exists on 43 of 80 checkpoint layers (Optional per layer); an
  unconditional read crashes the load at layer 0. `weights.py` falls back to `router_bias`.
- The media-flag flip broke `tests/test_deploy_models.py`, which asserted `not spec.media`
  for every preset; it now derives the expectation from `spec.media`.
- The three typhon pytest failures are environment leftovers CI excludes
  (test_backend_plans `dataclasses.replace` on an `init=False` field, test_demo_ui's node
  without `crypto`, test_recipe_media_preparation importing the removed
  resin_models_cuda). Not story bugs. On the mac, the extension build is Linux-only, so
  workspace clippy and part of the pytest subset cannot run there.
- MODIFICATIONS.md needs no vision entries: only `deploy/models.py`, `docs/scripts.md` and
  `resin/models/deepseek_v41/config.py` came from upstream and all three are listed;
  `crates/resin-gaudi/*` and `crates/resin-py/src/gaudi*.rs` are Wright-only files (added
  in `953a08b`).
- `reports/story02-attempt7.md` mentions commit `3b17f3e`; that hash does not exist. The
  draft-bind fix was uncommitted in the working tree at that moment and landed later as
  `540e88b`. `bf3210c` does not touch `model.py`.
- Still unexplained: `serve.log`'s first line "already running: pid N" naming the boot's
  own pid, from `serve.sh`'s detached child running the pidfile check before the write.
  Harmless in attempt 7; not chased.

### Typhon state

- Deploy: `~/inference/wright-vision/ds4.1/{serve.sh,serve-stop.sh}` — now port 8083, host
  0.0.0.0, ctx 262144, `--spec-draft-n-max 3`, `-np 8 -b 2048`, alias `ds41-vision`,
  checkpoint `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`, private `cache/`,
  `serve.log`/`serve.pid` (`$HOME` is `/mnt`). `./serve-stop.sh` returns the cards to the
  768 MiB baseline. The mac tree syncs with `scripts/sync-typhon.sh`, which excludes
  `.git .venv target *.so` — keep the `*.so` exclusion or the mac extension clobbers the
  Linux one. Build on typhon with `scripts/build_gaudi.sh --dev`.
- Probe checkpoint `~/models/DeepSeek-V4.1-Flash` holds the torch reference
  (`inference/vision.py`); the server uses `~/inference/models/DeepSeek-V4.1-Flash-1017`.
- Probes on typhon: `~/vit_bisect.py` (multi-block numerics), `~/vd4.py` (dump bisect),
  `~/cover_probe.py` (vqkv coverage), `~/sdpa_test.py`, `~/v6merge.py` (merge elementwise,
  sentinel), `~/v6cover.py` (unfold/smask/copy exact values), `~/v5cmp.py` (device vs
  reference, f32 + bf16), `~/vit_cv.py` + `~/vit_cv_run.sh` (compile bisect, refresh them
  from the current `build_graph` first), `~/ident.py`. Obsolete: `~/vqkv_probe.py`,
  `~/probe_cv.py`, `~/vd.py`, probe4-26, refcmp.py, dissect.py, `~/v5merge.py` (superseded
  by v6merge). `~/vit_vqkv.c.bak` is the PRE-FIX kernel; never copy it over
  `kernels/vit_vqkv.c`. Caches `/tmp/v3*` `/tmp/v4*` `/tmp/v5*` `/tmp/vc*` are all suspect;
  use a fresh dir. Evidence inputs `/tmp/hello42.png` (896x448 red, "HELLO 42") +
  `.dataurl`, `/tmp/v5req.json`, `/tmp/v5req_stream.json`.

### Standing facts

- Story 01 is done, committed `ba51e63`. Do not redo it. Pinned facts live in
  `docs/deepseek-vision-build.md`.
- Story 10 (text-only speed) is a stub with no criteria written yet; story 13 owns the
  drafting boot matrix, because a drafts-0 run never builds a draft program.
- Residual risks 2-4 of `reports/spec-draft-vmeta.md` still wait for a run: draft-on vs
  draft-off answer equality, the vision router bias, and the engine tests on a host where
  `resin._resin` builds.
