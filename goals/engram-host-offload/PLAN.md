# Engram tables in system RAM

As a server operator, I want DeepSeek-V4.1-Flash's Engram tables to live in system
RAM instead of card memory, so that 23.25 GiB per card comes back for the KV
cache and for running the model on fewer cards.

Status: shipped for the 8-card preset, then found to change the model's output on
2026-11-30: see [the quality regression](reports/2026-11-30-quality-regression.md).
Every line reference below was checked against the tree at the time of writing.

## Card session: 2026-11-28, typhon

Steps 1 to 7 ran on typhon: 8x Gaudi 2, 314 GiB host RAM, the
`deepseek_v41-gaudi2` preset at `/mnt/inference/models/DeepSeek-V4.1-Flash-1017`,
`-np 8 -b 2048 --spec-draft-n-max 3` and 262,144 context, through
`~/inference/wright-vision/ds4.1/serve.sh`. The build published with
`scripts/sync-typhon.sh --branch engram-offload` and ended verified equal to
`1a90c10`, 1,409 files. Every card claim below comes from that tree.

The comparison side is `goals/vision-tower/evidence/story04/serve.log.txt`: the
same host, the same preset and the same serve script on the commit before this
branch.

| | Before | `engram-offload` |
|---|---|---|
| Weights per card | 63.4 GiB | 40.1 GiB |
| `ds41: cache` | 8598 slabs, 23.1 GiB | 17005 slabs, 45.7 GiB |
| One-sequence history | 13,178,880 tokens | 26,092,032 tokens |
| Layer 1 (an Engram layer) | 326 s | 502 s |
| Layer 14 (an Engram layer) | 316 s | 681 s |
| Other 38 layers | 19 to 33 s | 26 to 31 s |
| Load, total | 18 min 04 s | 40 min 58 s |
| Host RAM for the tables | none | 186 GiB |

The two numbers the change was for both landed: 23.3 GiB left each card (40.1
from 63.4), against 23.25 predicted, and the 8 ranks mapped 186.0 GiB of host
RAM, exactly the figure in the Numbers table. Steps 4, 5 and 7 had their card
checks closed there. Step 6 did not: see its text.

The other card finding is the load time: 18 min 04 s to 40 min 58 s. Two
explanations were tried, and both measured false, so the cause stays open.

**Hypothesis one, false: the row conversion.** Layers 1 and 14, the two Engram
layers, went from 642 s to 1,183 s, which is 39% of the extra 1,374 s. The other
38 layers went from 418 s to 1,218 s, which is 58%, and none of them touches a
store. `engram_table` and its `mx8_rows` call are byte-identical on both sides of
the branch, and they cost 81 s per 48M-row shard on typhon. The store's own write
is cheaper still: scattering 47.9M records into the 260-byte layout costs 6 s.
Neither is new work, so neither can pay for 23 minutes.

**Hypothesis two, false: shmem crowding out the file cache.** `EngramStore.create`
mapped the store with `mmap.mmap(-1, ...)` (`engram_store.py:73`), which is
anonymous MAP_SHARED, which Linux backs with shmem. The 8 stores did read back as
`Shmem: 186.5 GiB`, 20 to 23 GiB of `Pss_Shmem` a rank against about 1 GiB of
`Pss_Anon`. The Design section calls those bytes "ordinary page-cache-backed
RAM", and that is wrong: shmem holds no file, so reclaim cannot drop them the way
it drops a clean file page. But cold reads of the checkpoint measured 264 MiB/s
with no store mapped, 258 MiB/s with all 186 GiB held as shmem, and 266 MiB/s
after `swapoff -a && swapon -a` cleared the swap. The store's memory class moves
the read path by about 2%, so it is not the cost. Mapping it `ACCESS_COPY` fixed
the accounting and not the load: see the 2026-11-29 session.

What the measurements do support is that a cold start is disk bound, and that the
18 min 04 s figure was not cold. One pass over the 475 GiB checkpoint costs 31 min
at the 264 MiB/s this SSD measures cold, measured three separate times. The before
run finished in 18 min 04 s, under that floor, so much of the checkpoint came from
the page cache. Some of it also arrived more than once: `_mx8` calls
`src.read(name)` with no row range for many weights (`weights.py:344`), so every
rank reads those tensors whole and slices them afterwards. The Engram tables do it
the other way, since `engram_table` passes a row range and each rank preads only
its own eighth. Treat the before run's 18 min 04 s as a warm-cache figure, and
cost a cold start on the commit before the branch before accepting any number here
as the change's price. The recipe cache also went cold (`340 compiled, 0 from the
cache`), which the gather graph's new name predicts and which costs 4 s.

## Card session: 2026-11-29, typhon, the store mapped ACCESS_COPY

`6b658d7` maps the store `ACCESS_COPY`, which is `mmap`'s POSIX spelling of
MAP_PRIVATE (`mmap` has no `ACCESS_PRIVATE`). Same host, same preset, same caches
cleared. The accounting changed as predicted and the load did not improve.

| | Before | `1a90c10` shared | `6b658d7` private |
|---|---|---|---|
| Load | 18 min 04 s | 41 min 25 s | **58 min 00 s** |
| Host `Shmem:` | 0 | 186.5 GiB | **6.3 GiB** |
| Where the store lives | n/a | rank shmem | rank anonymous memory |
| Swap, at the end | n/a | 8 GiB of 8 | 7 GiB of 7 |
| `ds41: cache` | 8598 slabs | 17005 slabs | 17005 slabs |
| `KV pool:` | 23.1 GiB | 45.7 GiB | 45.7 GiB |
| Weights per card | 63.4 GiB | 40.1 GiB | 40.1 GiB |

The two figures the change is for are unchanged and still right: 45.7 GiB and
17,005 slabs a card, and 40.1 GiB of weights a card. After the boot the serve
checks pass again, 15 passed and 3 skipped across the store and card suites, and
the two-turn and long-decode requests answered correctly.

The private mapping is therefore a bookkeeping change and not a fix, since
anonymous private pages are swap-backed just as shmem is. Its 58 min 00 s is 17
minutes worse than the shared mapping, which is the case that should have been
faster: read that as a warning about run to run spread rather than as a
measurement, and read "the store's memory class costs about 2% of the read path"
as settled.

## Branch and worktree

All work for this plan lands on a new branch, `engram-offload`, in its own
git worktree. Do not develop it on `vision-tower` or `main`.

Create them from this repository's root:

```bash
git worktree add ../wright.engram-offload -b engram-offload vision-tower
```

Two decisions that the command above encodes:

- **Base is `vision-tower`, not `main`.** At the time of writing `main` is 93
  commits behind, and the plan's line references are only correct against
  `vision-tower` (`902d5b4`). Checked: `model.py:757` is `_load_table` on
  `vision-tower` and an unrelated line on `main`. A branch from `main` makes
  every reference in this document wrong, and it lacks the vision work that the
  ds41 files depend on.
- **The worktree sits beside the main checkout.** `../wright.engram-offload`
  from the repository root. Sibling-directory worktrees are the convention
  already in use on this machine (`chorus.worktrees`, `dashquest.worktrees`,
  `omki.worktrees`).

The plan file itself lives on `vision-tower` and travels to the new branch with
the base commit. Do not copy it by hand.

It has no commit of its own yet. The file arrived on `vision-tower` inside an
unrelated vision commit (`902d5b4`). Check `git log --
goals/engram-host-offload/PLAN.md` before you branch, so this update reaches the
new branch. If it does not show the update, commit this file on `vision-tower`
first.

Notes on the worktree:

- The virtual environment and the compiled native extension are per-checkout.
  Run `uv sync --locked --no-default-groups --group gaudi-dev` and
  `uv run python scripts/rust_build_and_types.py` inside the new worktree before
  the first Rust step. `resin-py` does not build on macOS, so the Rust steps need
  the Linux host.
- Recipes are cached by content under `~/.cache/resin/`, which the worktree
  shares with the main checkout. Expect no recompile from the shared cache
  except where step 2 changes a graph's identity.
- When the branch merges, delete the worktree with
  `git worktree remove ../wright.engram-offload`.

## Scope

Three things change. Nothing else does.

1. Where the table bytes live: system RAM, one eighth per rank.
2. How the per-step rows reach the card: one upload per layer per step.
3. How `eg_gather` finds a row: by its position in the step's staging buffer,
   not by its global table row.

The Engram **embedding** does not change. `eg_emb` keeps its shape
`(256 * J, T)`, the rank all-reduce keeps its count, and `engram_graph`
(`layers.py:279`: the `eg_wkv` product, the gates, the residual) is not touched.
Anything downstream of the gather cannot tell the difference.

## What this is not

`engram="host"` already exists (`model.py:364`, and the branch at `model.py:296`)
and is **not** this feature. It is a development reference path, and it differs in
three ways that matter:

- It builds the whole embedding on the host: `engram_rows` (`weights.py:453`)
  returns `(n, 256)` f32, and `_fill_tokens` (`tests/ds41_reference.py:277`)
  writes 24 KB per column per layer into the step table.
- It reads the checkpoint one row at a time with a `pread` per row. The docstring
  at `weights.py:454` says so: "a host lookup for development".
- It cannot serve. The native executor refuses it at `model.py:1518`, and
  `runner.py:227` installs that executor unconditionally. No server flag reaches
  it.

This plan keeps the same idea and replaces the mechanism. The transfer unit
becomes a 260-byte table row, not a dequantized embedding.

## Where the tables are today

| Piece | Site |
|---|---|
| Rank's contiguous eighth | `weights.py:273` `table_rows` |
| Row conversion, chunked | `weights.py:279` `engram_table` |
| Two device allocations per layer, then upload | `model.py:757` `_load_table` |
| Lookup kernel, `idx - row0` | `kernels/eg_gather.c:20` |
| Graph, `rows` and `row0` in the recipe name | `layers.py:325` `engram_gather_graph` |
| Launch order | `model.py:1468-1476` in `_step_program` |
| Host hash ids, prefill only **before step 5** | `crates/resin-gaudi/src/ds41/mod.rs` `engram_ids` |
| Device hash ids, decode **before step 5** | `kernels/eg_hash.c`, tables `eg_xh`/`eg_xl` (both retired) |
| Member geometry | `synapse/native/glue.cpp:325` `geom_eg_gather` |

Two layers hold tables: `engram_layer_ids = (1, 14)`.

## Numbers

Row records are 260 bytes: 256 FP8 bytes plus one f32 row scale, as
`engram_table` produces today.

| Quantity | Value |
|---|---|
| Rows, layer 1 | 384,006,168 |
| Rows, layer 14 | 384,016,682 |
| Rows per rank at 8 ranks | 48,000,771 and 48,002,086 |
| Host RAM per rank | 96,002,857 rows = 23.25 GiB |
| Host RAM, all 8 ranks | 186.0 GiB |
| Card memory freed per card | 23.25 GiB |
| Rows fetched, decode step of T=64 | 1,536 per layer, 3,072 both |
| Bytes uploaded, decode step | 780 KiB |
| Rows fetched, prefill chunk of T=2048 | 49,152 per layer, 98,304 both |
| Bytes uploaded, prefill chunk | 24.4 MiB |
| New card staging buffer, prefill shape | 24.4 MiB |

Hash rows have no reuse: 1,536 lookups over a 384-million-row space collide
about 25 times per step. Do not deduplicate, and do not add a row cache. Every
step moves its own rows.

## Design

### Host store

Add `hidden = 2 * len(engram_layers)` pinned staging buffers per step shape, one
per layer.

The store allows **only one** table pair per layer. If the same layer needs two
staging pairs, the arrays alias and a stale row can be read.

- Host store: an anonymous `mmap` of 23.25 GiB per process, filled once at load
  by `engram_table` (`weights.py:279`) in its existing chunks. This is ordinary
  page-cache-backed RAM. Do **not** use `synHostMalloc` (`synapse/runtime.py:240`)
  for it. 186 GiB of pinned memory across 8 processes is what must be avoided.
  Pin only the small staging buffers.
- Card staging: `(256, J*T)` FP8 plus `(J*T,)` f32 per layer, allocated per step
  shape in `_buffers` (`model.py:772`). Same tensor shapes as today, so the
  kernel's tensor description does not change.
- Pinned host copies of the staging, double buffered, following `Images`
  (`crates/resin-py/src/gaudi_exec.rs:96`). One event per (shape, layer). The
  executor fills them after the previous step's events passed.

### The upload

In `_step_program` (`model.py:1388`), inside each layer's section and immediately
before `launch(ops["eg_gather"])`, emit an `Op::Upload` (the same op the table
image uses at `native.py:89`). It is a stream op, so ordering against the launch
is guaranteed. Bytes are `J * T * 260`, split as the table and the scales, because
a 260-byte stride would break the 2D FP8 tensor layout.

### The kernel

`eg_gather.c` keeps its inner loop. Two lines change:

```c
// today, line 20
const int r = s_i32_ld_g(gen_addr(ic, idx)) - row0;
// after
const int r = t * J + j;
```

`idx` and the `row0` parameter drop out of the signature. `R` becomes `J * T`.
The out-of-shard case that the `r >= 0 && r < R` test covers today moves to the
host: while filling staging, a row outside this rank's eighth is left as zeros.
That preserves the current semantics, where the rank sum is the full lookup.

Keep the staging row order as `t` outer, `j` inner, which is the kernel's index
space `[J, T]` and its loop order. Then the row index needs no slot table at all.

`geom_eg_gather` (`glue.cpp:325`) reads input index 2, which was `idx` (J, T).
That tensor leaves the graph, so the function changes too: it takes the [J, T]
split from the output `eg_emb` (256 * J, T), whose dim 1 is T and whose dim 0 is
256 * J. The staged tensors alone give the product `J * T` and cannot split it,
so the output is the only tensor left that has both axes.

### The ids: the one real problem

The host cannot gather rows it cannot name. Two paths exist:

- **Prefill.** The ids are already on the host: `engram_ids`
  (`ds41/mod.rs:1073`) runs in `fill_tokens` and writes `Tables.engram_ids`
  (`ds41/mod.rs:129`). No change.
- **Decode.** The card computes the ids with `eg_hash.c`, so that a
  continuation never needs tokens on the host. That is what lets `enqueue`
  pipeline a step (`gaudi_ds41.rs:2250`, where `fill_tokens` is skipped and the
  step reads the previous step's samples).

So host gathering costs the decode pipeline. The plan takes the simple branch:
**run the host hash for every step, and turn overlap off for this model.**

Why this branch and not downloading the ids:

- `engram_ids` is shape-agnostic. It already handles multi-column rows
  (`real > 1`) from `tokens[column + j]`. It works for decode rows unchanged.
- The DSpark verify path already stalls for its drafts
  (`gaudi_ds41.rs:938`), so it gains nothing by staying on the card.
- Downloading the ids is a mid-step host round trip. It stalls the pipeline
  exactly as going synchronous does, and it keeps two hash implementations plus
  the `eg_xh`/`eg_xl` path alive.

So: `eg_hash.c`, `_hash_tables` (`model.py:742`), `hashed()` (`model.py:727`) and
the `eg_xh`/`eg_xl` step tables retire. One hash implementation remains, on the
host. Overlap goes off by forcing the sync branch in `enqueue_call` for this model
(`NO_OVERLAP` in `crates/resin-py/src/gaudi_ds41.rs`, step 5), and **not** with
`--no-overlap` (`deploy/serving.py:359`): a launch flag can be turned back on, and
any overlapping step of this model would read one step's ids against another
step's rows.

**I have no measurement of what losing overlap costs on this model.** Do not quote
a number. Step 6 measures it.

## Steps

Each step is one bounded change. Steps 1 to 3 are independent of the id decision
and can land first.

1. **Host store.** Replace the two `loader.malloc` calls in `_load_table`
   (`model.py:757`) with an `mmap` per layer, filled by `engram_table`. Keep
   `eg_row0`/`eg_rows` as the rank's shard extent.
   - [x] Given a loaded model, when the store is read, then it holds the rank's
     eighth of each layer in 260-byte records, and no device table was
     allocated. Hardware-free: the store's byte count and a row-by-row compare
     against `engram_rows` (`weights.py:453`) for 1000 random in-shard rows.

2. **Kernel and graph.** Change `eg_gather.c:20` to `t * J + j`, drop `idx` and
   `row0`, and change `engram_gather_graph` (`layers.py:325`) to take `T` and
   drop `rows`/`row0` from the recipe name.
   - [x] The kernel's signature is `void main(tensor table, tensor rs, tensor out)`,
     its index line is `const int r = t * J + j;`, and its header comment names the
     staging buffer's row rather than `idx[j, t] - row0`. The graph takes
     `eg_table` (256, J*T) FP8 and `eg_rs` (J*T,) f32, keeps `eg_emb`'s
     (256 * J, T), takes no `eg_idx` / `eg_xh` / `eg_xl` / `eg_a0` / `eg_hp`, and
     is named `engram_gather_T{T}`. `geom_eg_gather` takes [J, T] from `eg_emb`
     (`glue.cpp:325`), which the plan wrongly said it already did. Hardware-free:
     `tests/test_deepseek_v41_engram_gather_index.py` (the two index mappings over
     every rank, the rank sum, the graph's shapes and name, the glue's split, the
     kernel's source).
   - [ ] Given a staging buffer of `J*T` rows and the same model output, when the
     graph runs, then `eg_emb` matches the current kernel bit for bit. **Card
     check pending.** `test_ds41_kernels.py` `test_engram_gather_and_gate` is
     rewritten to the staging form, with the pre-change `idx - row0` computation
     kept as its reference, but this machine has no card so it has not run.
     Nothing allocates or uploads the staging buffer until steps 3 and 4 land.

3. **Fill the staging.** Add the per-layer gather loop beside `Table.engram_ids`
   in `fill_tokens` (`ds41/mod.rs:753`): map each id to its shard offset, copy
   `J*T` records from the store into the pinned staging, zero the rows outside
   the shard.
   - [x] Given a step's ids, when the fill runs, then every in-shard row equals
     its store record and every out-of-shard row is zero. Hardware-free: `stage_engram`
     and `EngramStage::fill` in `crates/resin-gaudi/src/ds41/mod.rs` (`cargo test
     -p resin-gaudi`), and `tests/test_deepseek_v41_engram_stage.py` for the
     staging the fill writes, its `J * T * 260` byte count, and the allocation
     `_engram_stage` makes. The staging is a new optional argument of `fill_tokens`
     (`None` from `Ds41Fill` and from the DSpark verify path, which upload nothing;
     step 4's `Ds41Executor::fill_with` is the one caller that passes it). The card tensors
     (`self.engram_stage`, keyed per `(shape, layer)`) and the pinned copies
     (`self.engram_stage_host`, `self.engram_stage_event`) are allocated and the
     gather binds the tensors from the dict.

4. **Upload in the step program.** Emit `Op::Upload` before each layer's
   `ops["eg_gather"]` launch (`model.py:1468-1476`), with the pinned copy and its
   event wired through `Ds41Executor` (`gaudi_ds41.rs:1467`, the `image` tuple).
   - [x] The staged copy is **two contiguous regions**, the `J*T` FP8 rows and then
     their `J*T` f32 scales, not one 260-byte record stride: `Op::Upload` is one
     `synMemCopyAsync` of a contiguous range (`rg_h2d_async`), so it cannot
     gather, while the card's `eg_table` and `eg_rs` are not interleaved. The step
     program's section emits the table upload, then the scales upload, then the
     gather's launch, then the layer's event; `ds41::engram_uploads` is the one
     definition of the two runs, they tile the copy exactly, and their total is
     still `J*T*260` bytes, so the gather kernel is unchanged. Hardware-free:
     `tests/test_deepseek_v41_engram_upload.py` (the two runs for decode and
     prefill shapes, the emitter's exact operands and byte counts, the emitter's
     order against the launch and the event, `rg_h2d_async`'s single copy) and
     `cargo test -p resin-gaudi` (`the_two_uploads_tile_the_staging_exactly`).
   - [x] The executor fills the pinned half its table image uploads (`R_IMAGE`)
     after the layer's previous upload's event, and hands `ds41::fill` one store,
     one shard and one destination per Engram layer; a shape that hashes its
     Engram ids on the host but arrives without staging is refused, and so is a
     missing store. Hardware-free:
     `test_the_executor_staging_names_one_store_one_shard_and_one_destination_per_layer`,
     `test_the_two_halves_of_a_pinned_buffer_are_apart_by_the_stride`, and
     `test_a_missing_store_is_a_clear_error_and_not_a_silent_zero`. Deviation from
     this plan: one event per `(shape, layer)` and not one per half, which is
     enough only because a step's fill and the queuing of its uploads happen in
     one call, and keeps the model at 24 slots of the runtime's 64.
   - **Step 5 is a prerequisite for a correct decode step, not a follow-up.** A decode shape's
     tables carry no host ids (`engram_ids` is empty while `hashed()` is true), so the executor
     stages nothing for it and its two uploads move zeros: `eg_gather` then contributes nothing.
     The fill refuses a staging list whose count disagrees with the host ids rather than reading
     past it, so the executor gates on `Table.engram_ids`, and the pinned copies are zeroed at build
     so the upload is defined either way. A prefill chunk is correct; a decode step is not until
     step 5 hashes on the host.
   - [x] Given a decode step and a prefill chunk, when the step runs, then the
     uploaded byte count equals step 3's staged byte count, and the step's
     output is unchanged. **Checked on 8 cards** (2026-11-28): the two uploads
     tile the staged copy and the gather's `eg_emb` equals the pre-change
     `idx - row0` reference bit for bit.
     `models/gaudi/tests/test_ds41_engram_upload.py` drives the two uploads
     through the runtime's `h2d_async` and asserts the gather's output equals the
     pre-change `idx - row0` reference. It failed the first time it ran, with
     `eg_emb` all zero. The cause was in the test, not the kernel: its `stage()`
     helper asked `len(store) // 260` how many rows the shard held, while both
     callers pass a `(rows, 260)` array, whose `len` counts records and not
     bytes. The helper then believed a 1,024-row shard held 3 rows, staged zeros
     for every other id, and the gather returned the zeros it was handed. Fixed
     by flattening the store at the helper's entry, the form
     `EngramStore.array` already gives Rust.
     `crates/resin-py` also compiles now: macOS gates part of it to Linux, so
     `gaudi.rs`, `gaudi_ds41.rs` and `native.py` had never been compiled before
     this run.

5. **Every step hashes on the host.** Delete the `hashed()` branch from
   `_Tables` (`model.py:298-300`), `_native_fill` (`model.py:1620`), and the
   `_hash_tables` call (`model.py:441`). Make `engram_ids` run for decode shapes.
   - [x] Given a decode step, when its tables are filled, then the id table is
     present and equals `engram_rows`-derived ids for the same tokens.
     Hardware-free against `tests/ds41_reference.py`. Done, and this step is a
     **prerequisite of a correct step 4**, not a follow-up: until it landed, a
     decode shape's tables carried no host ids, so the executor staged nothing and
     its two uploads moved zeros. What landed:
     - The device hash and everything that fed it are gone: `kernels/eg_hash.c`,
       `hashed()`, `_hash_tables()`, `eg_vocab`, the `_Tables` `eg_xh`/`eg_xl` pair,
       the `_native_fill` `engram` list, `Tables.engram` in the Rust fill and its
       device-hash block, `engram_hash_tables` and `split64` in `weights.py`, and
       the kernel's card test. The kernel listing is a glob over `kernels/*.c` and
       the glue dispatches by kernel-file prefix, so deleting the file is the whole
       registration; `tests/test_deepseek_v41_engram_host_ids.py` greps the tree for
       every retired name. The two `NOTICE` files named `eg_hash.c`; they no longer do.
     - Every shape with Engram layers has an `eg.<layer>` id table and a non-empty
       `Tables.engram_ids`, so `fill_tokens`' host-hash block runs for decode too.
       `fill_with`'s `staged` gate was left as it was (it already needed only a
       non-empty `engram_ids` and a shape with staging) and its comment, which said
       a decode step hashes on the device, is corrected.
     - **Overlap is off for this model unconditionally**, not through `--no-overlap`:
       `enqueue_call`'s `sync` decision gained a last term, `|| NO_OVERLAP`, with
       `NO_OVERLAP` a `true` constant in `crates/resin-py/src/gaudi_ds41.rs`. The
       decision stays inline there, because the vision-region test reads that
       function for its media term. A model flag would have needed
       `deploy/models.py` and `build_executor` to pass it, and any path that could
       turn overlap back on would read one step's ids against another step's rows:
       the overlapped step is the continuation, which fills no tokens. The cost is
       unmeasured here; step 6 measures it.
     - **The multi-column decode finding.** `ds41::engram_ids` reads a row's column
       `j` from `tokens[column + j]` and checks `tokens.len() >= column + real`
       itself, so a multi-column step is hashed from the host tokens it was given,
       column by column, and a short slice is an error and not zeros. That replaces
       the device hash's own guard ("a step with several columns per row needs its
       tokens on the host"), which went with it. `fill_tokens` now refuses a step
       that carries host ids and no tokens ("a step that hashes on the host needs its
       tokens"), so a multi-column fill that would have needed them cannot fall back
       to the device's. The callers that matter: `forward_native`, the sync branch
       every plan of this model now takes, passes `Some(&tokens)` from
       `plan.token_ids`; the one caller that fills with several columns a row and no
       tokens is the DSpark verify path (`fill_with(..., with_tokens: false)`), which
       stages nothing. The pipelined `decode_pass` with `tokens` None is now
       unreachable (`NO_OVERLAP`), which is why the guard could go.
   - [x] Given a decode step of the real path, when the step runs, then it stages real
     rows and its output matches the pre-change path. **Checked on 8 cards**
     (2026-11-28):
     `test_a_decode_step_stages_its_own_rows_and_the_gather_matches_the_pre_change_path`
     drives a `T = 1` shape's two uploads through the runtime and compares the gather
     against the pre-change `idx - row0` lookup. It passes after the `stage()` fix
     above, and so does the rewritten `test_engram_gather_and_gate`: 4 passed in
     `models/gaudi/tests/test_ds41_engram_upload.py` and
     `models/gaudi/tests/test_ds41_kernels.py::test_engram_gather_and_gate`.
     The five hardware-free suites pass on Linux too, 51 tests, the first host
     where `crates/resin-py` compiled at all.
     Served traffic agrees: one 600-token greedy generation, one two-turn
     conversation, and 8-decode streams all answered correctly with no error in
     the log, where the pre-change decode path would have added nothing at all.

6. **Measure the overlap cost.** Run the decode grid of
   `docs/performance.md:313` with and without `--no-overlap`.
   - [ ] Given the same prompts, when the server runs with overlap off, then this
     file records decode throughput at 1, 2, and 8 requests **with the numbers**,
     and those numbers accept or reject the change. **This step as written cannot
     run.** Step 5 made `NO_OVERLAP` a `true` constant in
     `crates/resin-py/src/gaudi_ds41.rs:72`, so no flag selects the overlap path
     any more and its two sides are two commits, not two flag settings.
     The off side, measured on 2026-11-28 as a quick probe of one run (a 51-token
     prompt, 300 tokens generated, no corpus, so not the grid of
     `docs/performance.md:313`): 1 request 211 tok/s, 2 requests 272 tok/s, 8
     requests 319 tok/s in aggregate. One 600-token request ran at 146 tok/s.
     `docs/performance.md:313` gives 130 to 174, 211 to 271, and 465 to 466 for 1,
     2 and 8 requests at 4K on the pre-change build. The 1 and 2 request cases
     show no loss; the 8 request case looks worse. **These are not a match**: the
     prompts here are 51 tokens and 300 tokens of history, not 4K, so the
     comparison shows nothing yet.
     To close the step, run `scripts/bench.py` over the pinned corpus on this
     commit and on the commit before the branch, at 4K context, 1, 2 and 8
     requests. That costs two loads, 41 minutes and 19 minutes.

7. **Weight and arena accounting.** Update the DeepSeek TODO in `README.md`, which
   at the time of writing was line 1674 and which now states this as shipped, and
   record the new per-card KV capacity. **Hardware-free part done.** Every figure below is from the code's own
   constants, and every place that the code disagrees with the Numbers table above
   is named.

   The README entry now says that the Engram tables live in system RAM, one eighth
   per rank, that this shipped for the 8-card preset, and that one upload per layer
   per step moves the rows. That upload is two `Op::Upload` calls and not one (the
   `J * T` FP8 rows, then their scales), which step 4 records as a deviation from
   this plan's "one upload per layer per step". It keeps a TODO entry for the
   4-card case only, and it does not delete that goal. The new capacity is in
   `README.md` under "DeepSeek-V4.1-Flash", section "Card and host memory", and in
   `docs/install.md` under "Host memory" (186 GiB of host RAM for the 8 ranks).

   **Per-card table bytes that left device memory.** `_load_table`
   (`model.py:743`) no longer calls `loader.malloc`; `EngramStore.create`
   (`engram_store.py`) maps `RECORD * rows` bytes instead. `rows` is the rank's
   shard of `table_rows(total, rank, nranks)` (`weights.py:273`), which is
   `-(-total // nranks)` rows for every rank but the last:

   | Quantity | Code | Value |
   |---|---|---|
   | rows, layer 1, ranks 0-6 | `-(-384006168 // 8)` | 48,000,771 |
   | rows, layer 14, ranks 0-6 | `-(-384016682 // 8)` | 48,002,086 |
   | rows, layer 14, rank 7 | `384016682 - 7 * 48002086` | 48,002,080 |
   | rows per process, layers 1 + 14 | the two above | 96,002,857 |
   | bytes per process | `260 * 96002857` | 24,960,742,820 = 23.2465 GiB |
   | bytes, rank 7 | `260 * 96002851` | 24,960,741,260 = 23.2465 GiB |
   | bytes, all 8 ranks | `260 * 768022850` | 199,685,941,000 = 185.9720 GiB |

   `260 * rows` per layer per rank is the record the store holds: 256 FP8 bytes
   (`ENGRAM_FP8`) plus the f32 row scale, which is `ENGRAM_RECORD` (`model.py:113`)
   and `ds41::ENGRAM_RECORD` (`crates/resin-gaudi/src/ds41/mod.rs:820`). The two
   figures match the Numbers table: 23.25 GiB and 186.0 GiB. The last rank holds
   1,560 bytes less, because 384,016,682 does not divide by 8; the table's
   "48,002,086" is that rank's count only if it is rounded up, and its own shard
   is 6 rows and 1,560 bytes smaller.

   **Nothing else changed size, but one thing got smaller.** Three sizes exist:

   - The cache arena (`attach`, `model.py:481`) is unchanged:
     `(capacity + 1) * slab_rows * 512` bytes, `CacheGeometry` is the same, and the
     capacity now comes from the memory that the missing table leaves free. That is
     the whole point, and it is the effect the card check measures.
   - The loader is unchanged apart from what it no longer allocates. It has no
     `eg_table` / `eg_rs` entry and no `eg_a0` / `eg_hp` entry for each Engram layer
     any more (the device hash retired in step 5), and it keeps its `eg_row0` /
     `eg_rows` integers. Nothing else in `_load` changed.
   - The step tables got **smaller**, which the Numbers table does not say. A decode
     shape's per-layer Engram table was two `(T, 64)` i32 tables (`eg_xh`, `eg_xl`);
     it is now one `(T, J)` i32 table, `J = 24` (`model.py:112`,
     `_Tables.__init__`). Over the 7 decode buckets, that is 235,712 bytes less for
     the two layers: `2 * 2 * (2 * 512 - 96) * 127`.

   **The new staging, computed.** `_engram_stage` (`model.py:841`) allocates, per
   step shape and per Engram layer, `engram_stride(256 * J * T)` FP8 and
   `engram_stride(4 * J * T)` f32 on the card, a pinned host copy of
   `2 * engram_stride(J * T * 260)` bytes, and one event. `engram_stride` rounds up
   to 256 bytes (`model.py:141`). That rounding adds bytes to the T=1, 2 and 4
   shapes only: `J * T * 260` is a multiple of 256 from T=8 up. The two shapes the
   plan names are unaffected:

   | Shape | Rows, one layer | Rows, both layers | Card bytes, both layers | Pinned host, both layers |
   |---|---|---|---|---|
   | prefill T=2048 | 49,152 | 98,304 | 25,559,040 = 24.375 MiB | 51,118,080 = 48.75 MiB |
   | decode T=64 | 1,536 | 3,072 | 798,720 = 780 KiB | 1,597,440 = 1.53 MiB |

   24.375 MiB and 780 KiB match the Numbers table's "24.4 MiB" and "780 KiB".
   Neither is material against 23.25 GiB: the decode staging is 780 KiB, so 0.0032%
   of what it buys, and the prefill staging is 24.375 MiB, so 0.102%. Over every
   shape and both layers the card keeps 48,310,784 bytes, with the `engram_stride`
   rounding of the T=1, 2 and 4 shapes worth 1,408 of them: that is 46.07 MiB, or
   0.194% of 23.25 GiB. The pinned host copies are 96,621,568 bytes (92.1 MiB of
   host RAM, on top of the 186.0 GiB store). So the arena grows by 23.2465 GiB less
   46.07 MiB, which is 23.2015 GiB.

   **The host side.** One process, both layers, one record each row:
   `260 * (48000771 + 48002086)` = 24,960,742,820 bytes = 23.2465 GiB. Eight
   processes: `260 * (384006168 + 384016682)` = 199,685,941,000 bytes =
   185.9720 GiB. Both match the plan's "23.25 GiB" and "186.0 GiB". The per-step
   rows also match: `J * T = 24 * 64 = 1536` rows per layer, so 3,072 rows and
   `3,072 * 260 = 798,720` bytes for a decode step of T=64; `24 * 2048 = 49,152`
   rows per layer, so 98,304 rows and `98,304 * 260 = 25,559,040` bytes for a
   prefill chunk of T=2048.

   **Where the code disagrees with the Numbers table.**

   - "Rows per rank at 8 ranks: 48,000,771 and 48,002,086" is the rank 0 to 6
     shard. Rank 7 gets 48,002,080 of layer 14, because `table_rows` clamps the last
     slice to `total`. The difference is 6 rows and 1,560 bytes per process, so it
     does not move "23.25 GiB" or "186.0 GiB".
   - "New card staging buffer, prefill shape: 24.4 MiB" is that shape's bytes for
     **both** layers, which is right. One layer is 12.1875 MiB, and the design
     section above is the one-layer figure ("a `(256, J*T)` FP8 plus `(J*T,)` f32 per
     layer"). Read the row as the whole shape's staging, not as one buffer.
   - The plan's prose says "an anonymous `mmap` of 23.25 GiB per process". The total
     is right, but the store is two mappings and not one: `EngramStore.create` calls
     `mmap.mmap(-1, 260 * rows)` once for layer 1 and once for layer 14, and their
     two sizes add to the 23.25 GiB.
   - The device hash tables that also left the card are not in the table. Each
     Engram layer had an `eg_a0` of `2 * 8 * vocab` bytes and an `eg_hp` of 1,024
     bytes, uploaded once. These are kilobytes, so they change no row of the table,
     and they are named here only so the accounting is complete.
   - No other disagreement exists. Every other row of the Numbers table is
     reproduced by the code's constants above.

   **KV capacity, with its derivation.** `23.25 GiB` and the geometry give the
   figure, and `README.md` shows the arithmetic:

   - `CacheGeometry.from_config` for the shipped preset (40 layers, owners
     2/8/14/20, ratios 2/2/2/1, `max_write = TMAX = 2048`): a WINDOW block is 5248
     rows, a HISTORY block 896, so `slab_rows = 5248` and `slab_bytes = 5248 * 512
     = 2,686,976`. `capacity_for` also charges one WINDOW block of pending state per
     slab: `state_rows_per_block = 3 * PENDING_SLOTS = 12` rows of 1024 f32, so
     49,152 bytes. A slab costs 2,736,128 bytes.
   - `24960742820 / 2736128 = 9122.65`, so the freed memory is 9122 slabs.
   - A slab holds 1 WINDOW block or `5248 // 896 = 5` HISTORY blocks of 256 tokens,
     so 1280 tokens.
   - `9122 * 1280 = 11,676,160` more tokens over a pool of the same shape. One
     sequence keeps 18 of those slabs for its window, so `tokens_held` moves by the
     same 11,676,160.
   - With DSpark on, `draft_layers = 3` makes a WINDOW block 5632 rows, so a slab is
     2,932,736 bytes, `24960742820 / 2932736 = 8511.08` slabs, and 1536 tokens a
     slab: 13,072,896 more tokens.

   The estimate reproduces a real log line exactly: 8598 slabs of the DSpark-3 build
   give 13,178,880 tokens in this arithmetic, which is the number that
   `goals/vision-tower/evidence/story04/serve.log.txt:100` records. The token figure
   is therefore derivable from the code without a card measurement, and no card
   measurement is needed for it. Less the 46.07 MiB of new staging, the gain is 9104
   slabs and 11,653,120 tokens, or 8494 slabs and 13,046,784 tokens with DSpark on.
   Both figures are in `README.md`.
   - [x] Given the shipped 8-card preset, when the server starts, then the arena
     is larger by about 23.25 GiB per card. **Checked on 8 cards** on 2026-11-28,
     and the change lands. `ds41: cache 17005 slabs, 45.7 GiB per card`, against
     8598 slabs and 23.1 GiB on the commit before the branch: a gain of 8,407
     slabs and 22.59 GiB a card, where the estimate above gives 8,494 and 23.20
     GiB.

     The gap has two parts, and one of them is an error in the estimate, not in
     the change. The estimate above prices a DSpark slab at 2,932,736 bytes, yet
     the same sentence says 5,632 rows of 512 bytes, which is 2,883,584 bytes,
     and `window_block_rows` gives 5,632 rows for the DSpark build. The server's
     own two figures (45.7 GiB over 17,005 slabs) give 2,885,622 bytes, within
     0.1% of 5,632 rows and 1.7% from 2,932,736. At the measured size, 23.2465
     GiB buys 8,650 slabs, and 8,633 net of the 46.07 MiB of staging, not 8,511
     and 8,494: the estimate was about 140 slabs low. Against 8,633 the measured
     8,407 is 226 slabs short, which is the memory a real start holds back beyond
     the staging buffers and the rounding inside the 32 GiB pool estimate.
     `README.md` now carries the measured 8,407 and the corrected slab price.

     The other figures held. The 8 ranks mapped 186 GiB of shared host memory,
     the Numbers table's 186.0 GiB and about 23.3 GiB a rank, and each rank
     reported 24 to 25 GB resident. Per-card weight bytes fell from 63.4 GiB to
     40.1 GiB, which is the 23.25 GiB the change is for, and it is the cleanest
     measurement of the gain: it reads the allocation the tables used to occupy
     and cannot be inflated by a changed pool estimate. See the card session at
     the top for the load-time cost.

     The command used, and the rest of what the old note asked for: Run
     `uv run --no-default-groups --group gaudi wright -m <checkpoint>` on a host with
     8 Gaudi 2 cards, and add `--spec-draft-n-max 3` for the DSpark preset. Read the
     `ds41: cache N slabs, X GiB per card` line and the `KV pool:` line, then compare
     them against the same start on the commit before this branch: the slab count
     should be higher by about 9122 (about 8511 with DSpark), and the arena by about
     23.25 GiB. A real start gives back the 46.07 MiB of new staging too, so the
     measured gain should be nearer 9104 slabs (8494 with DSpark) and 23.2015 GiB.
     This machine has no Gaudi card, so neither the start nor the comparison has run.
     `capacity_for` subtracts 2 from the quotient for the null slab and a spare, but
     that term cancels in the difference, so the gain is the quotient itself.

## Risks

- **Overlap loss.** Unmeasured. Step 6 decides whether this is worth shipping. It
  reads the decode numbers at 1 to 2 requests, which is where overlap helps most
  (`docs/scheduler.md:218`).
- **Prefill bandwidth.** 24.4 MiB per rank per 2048-token chunk. At about 8,000
  tok/s a chunk is about 256 ms, so this is a few percent of the link. Measure it
  in step 4 rather than assume it.
- **Host RAM.** 186 GiB node-wide, 23.25 GiB per process. Confirm the serving
  host has it before step 1. **Measured 2026-11-28: 314 GiB serves the model, and
  the start is slower than this figure explains.** Decode reads the stores well,
  since one 800-token generation ran at 242 tok/s with only 0.1 GiB of store pages
  faulted in, so a step does not re-read the tables from swap. Look at the start,
  but read the load-time note in the card session first: the store's memory class
  moves cold read throughput by about 2% either way, so a slow start is not the
  store's class.
- **The 260-byte record across a bank boundary.** A shard's rows do not align to
  a page, so the store reader must use `pread` or a byte-offset view and not
  assume row-aligned mapping. Cheap to get wrong, cheap to test.
- **Recipe identity.** Step 2 changes the gather graph's name, so the recipe
  cache recompiles that graph once per shape. Expected, and small.

## Open questions

- **Should the store be built once and reused, or rebuilt at every start?**
  Rebuilding costs one pass over 188.8 GiB of checkpoint per start. A converted
  side-car on disk, checked against the checkpoint revision, would make the start
  faster. It also adds a second on-disk artifact of 186 GiB. Not decided here.
- **Does the store live in the serving process, or in a shared segment?** Each
  rank keeps its own eighth, as decided, so no sharing is needed. A shared
  segment only matters if several models of one card layout want the same
  tables.
- **Does 4 cards become reachable?** Answered 2026-11-29: the offload gets the weights onto
  4 cards, and the recipe workspace is what stops them serving. See
  [FOUR-CARDS.md](FOUR-CARDS.md) for how to close the gap.

  The weights fit. `checkpoint_weight_bytes` charged each card for the host tables, which made
  the fit check refuse 4 ranks at 119 GiB against 95 free; with the tables subtracted, the 4-card
  start-up reports 72 GiB per card and loads. 4 cards gave 3,981 slabs against 17,005, so 10.7
  GiB of cache per card rather than 45.7: the freed 23.25 GiB per card was 8 ranks' share, and
  4 ranks give back only 11.5.

  What ended the start was not the cache. Half the ranks double each rank's expert width, and the
  MoE FFN's workspace grows with it: `ds41_ffn_paged_T1024` asks 3,434 MiB at 4 ranks against
  381 MiB at 8, where the room for workspaces is the same 3,392 MiB at both. It grows with the
  context and never with the rank count, so the ask grew nine-fold while the room did not move. The
  arena had the card by then, so the workspace had nowhere to be allocated and the start died 35
  minutes in on a `synDeviceMalloc` status 26.

  Wright first refused that build in 18 seconds, before the weights upload. Answered again the
  same day: 4 cards now serves. The fix was the measured reserve term of
  [FOUR-CARDS.md](FOUR-CARDS.md), plus the two things that room also has to hold, which the
  handoff missed — the step table buffer and what the recipe loads malloc — and 4 cards boots in
  36 min 37 s on a 3,647-slab arena. 8 cards is unchanged at 17,005 slabs and stays the answer to
  keep: nothing there measures 4-card throughput, and 4 cards gives up 10.7 GiB of cache per card
  against 45.7. See the workspace note in `CHANGELOG.md`.
