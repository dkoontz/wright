# Story 04 — several images in one request: the fix

Worker: story04-multimage-fix (task_d2042b8b82f8). Code only. No ssh to
`typhon.lan`, no request to port 8083, no card run, no deploy, no commit.
`goals/vision-tower/PROGRESS.md` untouched.

Three sites decide this story (validation-pass1.md and
reports/story-validation-map.md, story 04 section). All three are fixed. A
hardware-free guard is `tests/test_ds41_multimage_vision.py`; the Rust fill has
four unit tests of its own.

## Mechanism 1 — a per-image destination row for the aligner copy

The bug: `VisionTower.forward` launches the tower once per image, and the graph's
last node `rg_vit_copy_f32 [a2] -> [vit.align]` wrote region columns `0 .. nl`
every time, so image *i + 1* overwrote image *i*. `VisionTower.meta` already gave
each image its own first region row, so the fill and the merge expected rows the
graph never wrote.

**Chosen mechanism: a small persistent staging tensor, `vit.vbase`, uploaded
before each launch and read by `vit_copy` as an extra tensor input** (option (a)
in the task).

Evidence that a per-launch value reaches the kernel this way:

- `Device.h2d` is `rg_h2d`
  (`models/gaudi/resin_models_gaudi/synapse/runtime.py:262-267`), which copies
  through the context's pinned staging buffer with events on the context stream
  (`models/gaudi/resin_models_gaudi/synapse/native/runtime.cpp:256-270`).
  `rg_launch` launches with the recipe's current bindings and takes no per-launch
  arguments (`native/runtime.cpp:456-467`). The upload is ordered ahead of the
  launch on that stream. `vision.py` has relied on exactly this for the patch and
  rope scratch since story 02 (`d.h2d(self.patches, pbuf)` then `launch()` then
  `d.sync()`), and `vit_copy` already reads `vit.patches`. The new scalar travels
  the same, already-proven path.
- A kernel reads a tiny i32 tensor word by word with `meta_i32`
  (`models/gaudi/resin_models_gaudi/kernels/common.h:289-292`). That is the
  established pattern: `vit_merge.c` reads its `vmeta` table with it, as do
  `moe_route.c`, `qsa_keys.c`, `ple_hash.c` and others. Rank-1 single-word inputs
  are normal: `glm5_3_flash/layers.py:1062` (`self.input("last", (1,), I32)`),
  `mistral_large4/layers.py:296` (`self.input("zero1", (1,), F32)`), read with
  `s_i32_ld_g(gen_addr(...))` in `kernels/vit_zero_g.c:20`.
- The tensor must resolve through `DeepSeekV41Gaudi._op`
  (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py`, `_op`: names dict,
  then layer weights, then all weights, then `self.io`, then `self.consts`), so
  `vit.vbase` is registered with the other `VisionTower` buffers in `model.w`
  (vision.py, `VisionTower.__init__`). Its `_malloc` is 256 bytes, not 4: Synapse
  sections are page-granular, which is why every tiny table here is rounded up
  (`model.py:691`).

Rejected options, with the file:line that rules them out:

- **Node param (`struct.pack`).** A param is folded into the graph definition
  (`synapse/graph.py:105-107` `_record`, called from `Graph.node` at
  graph.py:189-191), which is hashed into `Graph.identity()` (graph.py:214-226)
  and used as the recipe cache filename (`RecipeCache._artifact`). A per-request
  param would key the compile cache per request, on top of the grid shape, while
  `VisionTower._program` caches by `(n_h, n_w)` alone.
- **An index-space offset.** A custom node's index space comes from a glue
  geometry function reading `geometry.maxSizes` —
  `geom_vit_copy` (`synapse/native/glue.cpp:488-492`) with `sz()` at glue.cpp:12-14
  — that is, compile-time tensor sizes. There is no per-launch index-space offset.
- **A per-launch bind patch.** `Recipe.bind` / `bind_slots` exist
  (graph.py:252-270) and `LaunchPlan.patch` makes a binding come from a register
  (graph.py:320-337), but only the native step programs use `LaunchPlan`; the
  tower launches through `prog.launch()` (graph.py:276-277). Rebinding per image
  would add a Python `rg_bind_slots` call and a new code path for one integer.

Kernel side (`kernels/vit_copy.c`): tensors are now `src, vbase, align` (reads
first, the written tensor last, matching `vit_merge.c`'s convention),
`base = meta_i32(vbase, 0)`, destination column `base + u / nb`, and a row at or
past the region's `MAXLL` columns is dropped rather than written past the
allocation. The index space is unchanged (rank 1, `(5120 / 128) * n`, kernel
decodes `(block, column) = (u % 40, u / 40)`).

Python side: `VisionTower.run(media)` walks a plan's images in `meta` order and
calls `forward(image, base)` for each (the launches are serial, so the shared
patch and rope scratch needs no per-image copy). `runner.py`'s `_forward_vision`
calls `run` instead of looping over `forward`.

## Mechanism 2 — a multi-image media table, and a merge that scans it

The fill (`crates/resin-gaudi/src/ds41/mod.rs`, was 825-847) stopped at the first
image whose span overlapped the step and wrote four words into an 8-word table.

**Chosen mechanism (option (a) in the task, the smaller variant): the table
becomes a list of groups.** `VMETA_WORDS = 132` words = `VMETA_MAX = 32` groups
of `(start column, H, W, base)` plus one marker group. The fill lists every image
of the request whose span reaches the step, in prompt order, then writes the
marker `(0, -1, 0, 0)`. `vit_merge.c` scans the groups per column and stops at the
first group whose height is <= 0.

Why this shape:

- The scan cost, not the table size, is what matters. The merge runs over
  `(5120 / 128) * T` cells; the loop breaks at the marker, so a text step reads
  one word and a step of *k* images reads *k*. 32 groups cost nothing on the
  steps story 10 measures. The table is 528 bytes in a step-image that is already
  tens of KiB.
- The marker uses the *height*, not the start column, because a live group's
  start column is legitimately negative when a chunk starts mid-span. `h = -1`
  cannot be a real grid. A DSpark draft step zeroes its whole host image
  (`fill_draft`, mod.rs:930), so its table is all zeros and the scan stops at
  once: the story 02 conclusion in reports/spec-draft-vmeta.md ("a draft step
  merges nothing") still holds.
- One `media_table()` helper in `fill` writes it, so every fill that runs
  (`fill` with `with_tokens`, which is what the executor calls
  (`crates/resin-py/src/gaudi_ds41.rs:542`)) gets the table. `fill_draft` keeps
  its zeroed table.
- The Rust `VMETA_MAX` / `VMETA_WORDS`, the Python `VMETA_IMAGES` /
  `VMETA_WORDS` in `vision.py`, the kernel's `#define VMETA_MAX`, the `_Tables`
  reservation and the embed graph's input shape are all pinned equal by the new
  test.

Overflow, handled without raising. A refusal from a fill is a post-accept runner
error, which ends the inference actor and the server (story 14,
reports/story-validation-map.md, "The one finding"). So:

- More than 32 images in one step: the fill truncates the list. The extra spans
  keep their raw marker embedding.
- More than `MAXLL = 1024` stacked aligner rows: `snapshot` clamps its read to the
  region's bytes, `forward` skips an image whose `base` is already past the
  region, and both kernels clamp per row. Nothing reads or writes past the
  allocation.
- A cap at admission (a 400 with a clear message) is the right long-term fix. No
  story asks for it, and this task's scope forbids redesigning that path. It is
  recorded as a known gap below.

## Mechanism 3 — `check_plan`'s dead refusal

`crates/resin-py/src/gaudi_ds41.rs`, `check_plan`: the `images > 1` branch counted
`plan.media` slots — one per *row*, not per image (`crates/resin-py/src/planning.rs:7-12`
puts a request's payload in one slot) — so two images inside one
`DeepSeekV41Media` never triggered it. That is why pass 1 got a silent wrong
answer instead of an error. The branch is removed, so nothing in the multi-image
path raises post-accept. The `marker <= 0` ("this runner has no vision tower")
branch stays as the last line, now with a comment saying that a runner-time
refusal is the wrong place for it and that the qualified check is the
admission-time one; story 08 owns that path.

## Files changed

| File | Change |
|---|---|
| `models/gaudi/resin_models_gaudi/kernels/vit_copy.c` | reads `vbase`, writes column `base + u / nb`, drops rows past the region |
| `models/gaudi/resin_models_gaudi/kernels/vit_merge.c` | `vmeta` is a group list; per-column scan, stop at the marker, per-row clamp kept |
| `models/gaudi/resin_models_gaudi/deepseek_v41/vision.py` | `vit.vbase` on the copy node; `VMETA_IMAGES` / `VMETA_WORDS`; `vmeta_groups` (the fill's geometry, in Python, for the guard); `media_images`; the `vbase` buffer; `run(media)`; `forward(image, base)`; `snapshot` clamp |
| `models/gaudi/resin_models_gaudi/deepseek_v41/layers.py` | the embed graph reads `vit.vmeta` as `(VMETA_WORDS,)` |
| `models/gaudi/resin_models_gaudi/deepseek_v41/model.py` | `_Tables` reserves `VMETA_WORDS` words for `vit.vmeta` |
| `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py` | `_forward_vision` calls `vision.run(plan.media)` |
| `crates/resin-gaudi/src/ds41/mod.rs` | `VMETA_MAX` / `VMETA_WORDS`; the media table moved into `media_table()` and lists every reaching image plus the marker; 4 new unit tests |
| `crates/resin-py/src/gaudi_ds41.rs` | `check_plan`: the dead several-image refusal removed (comment only otherwise) |
| `tests/test_ds41_multimage_vision.py` | new, 10 hardware-free tests |
| `goals/vision-tower/04-several-images-in-one-request.md` | criteria: the card-free one checked, three left unchecked, "card verification pending" |

`CHANGELOG.md` is **not** changed: it is outside this task's editable set. Its
Unreleased entry still ends "Several images in one request come with a later
story", which the coordinator may want updated once the card run passes.

`MODIFICATIONS.md` needs no entry. `crates/resin-gaudi/src/ds41/mod.rs` and
`crates/resin-py/src/gaudi_ds41.rs` were both added by Wright's own commit
`953a08b` ("Wright 0.3.0"), do not exist in upstream Resin at the fork commit, and
are not in `NOTICE` or in MODIFICATIONS.md's upstream list. The Python files and
the kernels are Wright-authored new files as well.

## What the new test proves

`tests/test_ds41_multimage_vision.py` — no card, no checkpoint, no Rust
extension, following `tests/test_ds41_draft_binds.py` (source read with `ast`,
plus one executed geometry function loaded from its own source, because
`resin._resin` is not importable on this machine).

1. The table's room agrees in all five places: `vision.py`, Rust `VMETA_MAX` and
   `VMETA_WORDS`, the kernel's `#define VMETA_MAX`, the `_Tables` reservation, and
   the embed graph's input shape.
2. The copy takes a tensor, not a param, and the kernel offsets and clamps its
   column; `vit.vbase` is a `VisionTower` buffer, so `_op` can bind it.
3. `forward` uploads the region row before the launch.
4. `run` launches every image of a plan, each at its `meta` row (`strict=True`),
   and the runner calls `run` rather than a per-image `forward`.
5. `meta` stacks the images' region rows (the overwrite bug's root).
6. The media table's geometry, computed: two spans in one step, a span that
   starts before the step (negative start), a step reaching one span, a step
   reaching none, a step of two rows, and the cap of an oversized request.
7. The merge scans the groups and stops at the marker.
8. The Rust fill writes the marker the kernel reads, caps the list, and is reached
   from `fill`.
9. `check_plan` no longer refuses a several-image plan, and still refuses image
   plans on a text-only build.
10. An overflowing request is clamped in `snapshot` and skipped in `forward`, not
    raised.

Guard against the pre-fix tree (fix stashed, test kept): all 10 fail with named
assertions. With the fix: all 10 pass.

## Checks run on this mac

| Check | Result |
|---|---|
| `cargo clippy --locked -p resin-gaudi --all-targets -- -D warnings` | clean |
| `cargo test --locked -p resin-gaudi` | 47 passed (43 before, +4 new media-table tests: two spans in one step, one span, a text step, the cap) |
| `cargo clippy --locked --workspace --all-targets -- -D warnings` | **fails in `resin-py`, pre-existing and unrelated**: 12 `cannot find module or crate libc`, 1 `cannot find http_replicas in the crate root`. `libc` is a Linux-only dependency (`crates/resin-py/Cargo.toml:27`) and `http_replicas` is `#[cfg(target_os = "linux")]`. Same failure with my changes stashed; the same one reports/spec-draft-vmeta.md recorded. CI runs it on Linux. |
| `cargo test --locked --workspace` | same pre-existing `resin-py` block; everything that compiles passes |
| `rustfmt --edition 2024 --check` on the touched files | my hunks are clean. Two pre-existing deviations remain untouched: `crates/resin-gaudi/src/ds41/mod.rs` (a `media: Vec::new(),        };` line of an older test) and `crates/resin-py/src/gaudi_ds41.rs` (two lines in `lead`, from earlier work). Clippy does not run rustfmt. |
| `uv run --no-sync python -m pytest -q tests/test_ds41_multimage_vision.py tests/test_ds41_draft_binds.py` | 14 passed (10 new, plus the 4 story 02 guards) |
| `uv run --no-sync python -m pytest -q tests/test_recipe_media_cache.py` | **collection error, pre-existing**: `ImportError: cannot import name 'CachePool' from 'resin._resin'` — `resin/_resin.abi3.so` is dated Nov 17, older than HEAD. Confirmed identical with my changes stashed. Rebuilding it needs `cargo build` of `resin-py`, which is the Linux-only failure above; the mac cannot produce it. |
| `uv run --no-sync ruff check .` | All checks passed |
| `uv run --no-sync ty check` | All checks passed |

## Rust rebuild before deploy: YES

Two Rust crates changed (`resin-gaudi`, `resin-py`), so a sync alone deploys the
old fill and the old `check_plan` and reproduces the bug. The verification worker
must rebuild the extension on typhon:

```bash
scripts/sync-typhon.sh
scripts/build_gaudi.sh --dev     # maturin rebuild on typhon (docs/scripts.md)
```

The kernel and recipe caches key on the kernel digest, so the kernel edits alone
would only need a kernel rebuild; the Rust edits raise that to a full maturin
rebuild.

## Known hazards this leaves in place

- **Story 14, unchanged.** A runner error raised after the Engine accepted a
  request ends the inference actor and the server
  (reports/story-validation-map.md, "The one finding";
  crates/resin-py/src/lib.rs:1448 -> runner.rs:203-211 ->
  resin-core/src/engine.rs:1129 -> http.rs:856). This fix adds no new post-accept
  raise: the fill truncates instead of erroring, `forward` skips an image with no
  room, and the dead `check_plan` refusal is gone. The remaining
  `no vision tower` raise in `check_plan` is pre-existing and belongs to story 08
  and story 14.
- **No admission cap** on images per request (32 in the table) or on total
  aligner rows (1024). Beyond either, the extra images merge from their raw
  marker embedding with no error and no log line. The coordinator should surface
  this: a 400 at admission is the right shape.
- **Tensor-parallel followers.** The aligner-region transport is unchanged
  (`ALIGN_BYTES = LLM * MAXLL * 4`, vision.py:31; allocated and uploaded whole for
  a follower in `deepseek_v41/native.py:147-152`, filled from `snapshot`, now
  clamped). Because the rows stack instead of overwriting, a follower receives the
  same bytes the driver computed. Untested without cards.

## Card verification checklist (for the LATER verification worker)

Restart the vision deployment from this tree. Use the exclusive dev deployment,
not port 8083 while it serves live traffic. Serving flags per the pin:
`temperature 0`, `--spec-draft-n-max 3`. Save every raw answer under
`goals/vision-tower/evidence/story04/`, with `timings.txt`.

Images: reuse `goals/vision-tower/evidence/validation-pass1/` — `red42.png`
(896x448, red, "HELLO 42"), `blue99.png` (896x448, blue, "HELLO 99"), `page.png`
(1024x768, dark navy, "INVOICE 7 / TOTAL 148 / PAGE 3").

1. **Rebuild proof.** Record the maturin build line and the server's start time
   first. A sync without the Rust rebuild reproduces the bug.
2. **No single-image regression.** One image, `red42.png`, "what colour is the
   background and what text does it show?" Expect red / HELLO 42. If this
   regresses, stop: the base offset is wrong.
3. **Two distinct images.** `red42.png` then `blue99.png`, "for each image, give
   its background colour and its text." Expect red/HELLO 42 then blue/HELLO 99.
   This is pass 1's 04c, which answered "blue, HELLO 99" twice.
4. **Order matters.** Same request with `blue99.png` first. The answers must
   swap, which proves the offset comes from the request and not a cache.
5. **Three images.** `red42.png`, `blue99.png`, `page.png` in one request. Pass
   1's 04b answered the third image three times. Expect three distinct answers.
6. **Different grid shapes in one request.** `red42.png` (896x448) and
   `page.png` (1024x768). Two different `(n_h, n_w)` programs launch in one step,
   so this checks the base upload between launches of *different* programs. Expect
   both correct, including "INVOICE 7 / TOTAL 148 / PAGE 3".
7. **The same image twice.** Expect two identical, correct answers and no crash.
8. **Images split across turns.** Turn 1 with `red42.png`; turn 2 with
   `blue99.png`, asking "what was in the first image?" This exercises story 05's
   re-expansion with stacked bases (the older span sits at a lower prompt
   position, so it takes the lower region rows).
9. **A span that crosses a prefill chunk boundary.** A several-thousand-token
   text prompt with two images placed so a 2048-token chunk splits between them.
   Both must stay correct — this is the negative-start group path.
10. **Token budget.** The two-image request's prompt token count should be the sum
    of both spans (pass 1 measured 533 for two 896x448 images).
11. **Text-only sanity (story 10).** A text-only run against the previous build's
    numbers. The merge now reads one extra word per column on a text step; any
    movement in text throughput means something is wrong.
12. **Drafting on and off.** Repeat 3 and 5 with `--spec-draft-n-max 3` and with
    `0`. Same answers either way (a draft step's table stays zeroed).
13. **More than 32 images, or >1024 stacked rows (optional, documents the known
    gap).** Expect 200 with the extra images merged from raw embeddings, and the
    server still alive afterwards. Report it as a gap, not a crash.
14. **Tensor parallel, if the deployment uses more than one rank.** Repeat 5 and
    compare with the driver's answer. The aligner-region transport is unchanged
    and needs a witness.
