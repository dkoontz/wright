# Vision memory is not counted in the reserve

As a server operator, I want the vision buffers counted in the reserve they draw
on, so that raising the aligner region cannot quietly spend memory the rest of the
runtime was promised, and fails with a message that names the numbers.

Requires: #2

**Correction (2026-11-24), before you use any number here.** The `V` formula and every figure
derived from it were wrong by a constant: the story wrote `103,219,200 + 204,800 * MAXLL`, and the
`malloc` arguments in `vision.py:275-282` give `47,366,144 + 204,800 * MAXLL`. The old constant is
53,304,448 bytes (50.8 MiB) too high, which inflated the 298 MiB share, the `MAXLL = 16863` row and
the "60 slabs" figure below. The slope was right. Coordinator decision 1
(`evidence/dispatch/decisions.md`) fixed the constant, and the implementation computes the term from
the buffer constants rather than from either formula, so it cannot drift again. The tables below say
what they now mean; the shipped `MAXLL = 1024` cost is 245.17 MiB, not 298 MiB.

Found 2026-11-22, working through what story 17's alternative fix would cost.
Story 17 refuses a request that needs more aligner rows than one step's region
holds. The other way to fix that defect is to make the region bigger, and the
first question about making it bigger is where the extra bytes come from.

Story 17 also owns the other half of the same rule: its refusal message must name
the rows needed and the limit that applies. This story owns the start-up half, so
the two must not disagree about the wording.

## The problem

`workspace_reserve` (`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:533`)
is the bytes the model keeps out of the KV arena:

```python
def workspace_reserve(self) -> int:
    return max(WORKSPACE_RESERVE, 4 * TMAX * (self.kmax + self.kb) + (1 << 30))
```

It is `max(3 GiB, a term that grows with the context)`. It has no vision term.
The vision buffers are allocated after the arena is already sized
(`model.py:474` for the arena, `model.py:487` for `VisionTower`), so they always
draw on the reserve — but only by luck. Nothing computes them, and nothing checks
that they fit.

Both the arena and the vision buffers come from the same device pool
(`synDeviceMalloc`, `synapse/native/runtime.cpp:215`). There is no separate
vision heap. So the reserve is what decides how much of the card the KV cache may
take, and vision draws from whatever the reserve left over.

At `MAXLL = 1024` the vision buffers cost 245.17 MiB per rank:

| Buffer | Size at 1024 rows | Site |
|---|---|---|
| `vit.slots` (8-slot align cache) | 160.00 MiB | `vision.py:282` |
| `vit.abuf` (`MAXLL + 1024` columns) | 40.00 MiB | `vision.py:280` |
| `vit.align` (the region) | 20.00 MiB | `vision.py:278` |
| `vit.patches` | 20.67 MiB | `vision.py:277` |
| `vit.cs` + `vit.sn` | 2.25 + 2.25 MiB | `vision.py:275-276` |
| **Total** | **245.17 MiB** | |

Three of those scale with `MAXLL` and three do not. The cost is therefore

```
V(MAXLL) = 47,366,144 + 204,800 * MAXLL   bytes
```

(the three fixed buffers, `2 * HDIM * MAXN * 4 + KPATCH * 4 * MAXN + LLM * 4 * 1024`, plus the
region, the staging buffer's declared rows and the 8 cache slots at `LLM * 4` per row each). The
code computes it as `vision.vision_bytes`, term by term from the `malloc` calls above. So a bigger
region buys rows at 200 KiB per row per rank. The shipped
configuration is 8 cards at `context_length = 262144` (`deploy/models.py:294`),
which puts `workspace_reserve` at 3.3125 GiB (`kmax = 266240`, `kb = 36864`, so
the context term beats the 3 GiB floor by 320 MiB):

| `MAXLL` | Vision per rank | Share of the 3.3125 GiB reserve |
|---|---|---|
| 1024 (today) | 245.17 MiB | 7.2% |
| 2048 | 445.17 MiB | 13.1% |
| 4096 | 845.17 MiB | 24.9% |
| 8192 | 1645.17 MiB | 48.5% |
| 16384 | 3245.17 MiB | 95.7% |
| 17135 | 3.3124 GiB | 100% — the largest region that still fits |

`MAXLL = 2048` is what one request can need (see below), and it sits at 13.1%. The
useful range is wider than that once a batch is in flight, but nothing stops a
reader from setting 16384, and the first symptom would be a malloc failure after
the weights are resident.

## What bounds a step

Two different bounds get confused here, and only the weaker one holds.

**One request.** A single request's image tokens are capped at
`max_batch_tokens = prefill_chunk_size = TMAX = 2048`
(`deepseek_v41/runner.py:208`), and each image's span is an atomic prefill range
bounded by the same number (`crates/resin-core/src/engine.rs:922-935`).

An image's columns always exceed its aligner rows. Its token types build
`ceil(H/3) * (ceil(W/3) + 1) + 2` columns from `ceil(H/3) * ceil(W/3)` aligner
rows: one newline column per row plus two delimiters
(`crates/resin-recipe/src/media/deepseek.rs`, `token_count` and
`image_token_types`). So columns `= rows + ceil(H/3) + 2 > rows`.

Chaining those: **one request's** image tokens are at most `TMAX`, each image's
columns exceed its rows, so one request cannot ask for more than `TMAX = 2048`
rows. `MAXLL = TMAX` removes overflow for a single request by construction.

**A batch.** That bound does not generalise, and an earlier draft of this story
wrongly said it did. `build_step` pushes one payload per selected request
(`crates/resin-core/src/engine.rs:2741`), and `_forward_vision`
(`deepseek_v41/runner.py`) packs **every** image of **every** selected request
into the one region. Per-step demand is therefore a sum over concurrent requests,
at most `B * TMAX` rows for batch size `B` (a loose ceiling: it holds when every
request of the batch is an image request that fills its whole budget):

| Concurrent requests | Rows wanted | `V(MAXLL)` per rank |
|---|---|---|
| 1 x 1280 x 800 | 620 | 0.16 GiB |
| 8 mixed (one 1280 x 800, seven 672 x 672) | 2412 | 0.50 GiB |
| 32 x 1280 x 800 | 19840 | 3.83 GiB |
| 64 x 1280 x 800 (`max_batch_size`) | 39680 | 7.61 GiB |

So `MAXLL = 2048` is a defensible starting value, not a proof of safety. It
covers one request of any size and a batch only while the batch is small. Sizing
the region for the shipped `max_batch_size` of 64 is not affordable on any
reading, which the reserve term makes visible instead of latent: the table above
is the number that has to enter `V(MAXLL)`.

**Every decode step, too.** `_forward_vision` runs for every step of a vision
request, decode included, and `meta()` (`VisionTower.meta`) restacks all of the
request's images each time. A decode step emits one token and still copies N
images' rows into the region. So the demand is "all images of all live vision
requests", at every step, not the images a step happens to introduce. Worth
confirming on hardware: `resin:vision_cache_hits_total` should advance during
decode while `resin:vision_images_total` does not.

**What a batch sum is worth to a client, measured.** The shipped 8-card layout runs
`attn_dp_rank = 0` on all eight ranks (`attn_dp = 1`, one replica), so every admitted
image request is a candidate for the same step. DP does not help a client, and a step
of just **two** image requests already misreads: each answers the other's image
(story 19). Refusing on a batch sum does fire for a pair that would otherwise be served,
at two 620-row images (`400 ... the step's images need 1240 aligner rows`), while
two 256-row and two 475-row images in one step pass the check and answer correctly.
Measured 2026-11-26 with `evidence/aligner-region-1125/burst.py`; the wrong answers
and what they rule out are
[reports/step-batch-image-cross-talk.md](reports/step-batch-image-cross-talk.md),
which is its own story (#19) and not a gap in the accounting here. The step sum is
still the right bound for the region; it just is not the bound that keeps a batch
correct.

What that restack costs is bytes, not an answer: a decode step merges none of it.
`media_table` lists an image only where the image's span overlaps the step's own
positions (`start < pos0 + real && start + span > pos0`, `pos0` the row's context
length, `crates/resin-gaudi/src/ds41/mod.rs:854-861`), and a decode row's one token
sits past the prompt that holds the spans. So the rows a decode step restacks,
clamped at the region's end like any other, are never read back. That is what lets
the step guard key on the phase; see "Where the step's guard stands".

None of this makes the conversation case work. Demand grows with the number of
images in a conversation rather than with the step's own, so story 17's refusal is
still needed at any fixed `MAXLL`. See "What this does not fix".

## How it fails today

The arena is sized first, from free memory minus the reserve (`model.py:470`),
so the reserve is subtracted in every path — the vision bytes are simply not part
of the number being subtracted. Whether the model still starts depends on how
much of the card is left after the arena, the state and the weights:

1. `attach()` computes `capacity`, allocates the arena, clears it, allocates the
   cache state, and only then builds `VisionTower` (`model.py:487`).
2. If the vision buffers no longer fit, `rg_malloc` raises
   `SynapseError: malloc(N)`, which surfaces as an ordinary Python exception from
   `attach()`.
3. That happens after `_load()` (`model.py:433`) has finished the weight upload,
   which this file itself calls a 21 minute upload (`model.py:558`). An operator
   gets a failed start with no message that names the vision buffers or the
   reserve.
4. If they *do* fit, they fit by taking what the reserve guarded for everything
   else, so the budget the operator believes in — "3.3 GiB is held back for
   workspaces" — is short by 245.17 MiB. Nothing reports that.

The reserve is not a hard ceiling in either sense: it is not checked against
vision, and it does not by itself produce a clean error.

Two paths are affected, and they differ in what is left over:

- **Standalone** (`runner.attach` → `model.attach` → `capacity_for`,
  `cache.py:170`). `capacity_for` returns `free // per - 2`: two slabs of slack,
  a slab being `own_slab_rows * 512` bytes. That is a few MiB
  (`window_block_rows` is `layers * 129` rounded up to 128, so ~8 KiB per layer),
  against a vision cost of 245.17 MiB. The slack does not cover vision at all; the
  fit survives only because the workspace buffers do not consume their whole
  3.3 GiB reserve.
- **Shared arena** (`deploy/serving.py:1598-1612`, and `plan_shared_arena`'s own
  path at `deploy/serving.py:1004-1009` and `arena.py:70-79`). There,
  `free = memory_info() - reserve - scratch_bytes` and `plan_cache_capacity`
  applies `memory_utilization = 0.9` on top, which protects 10% of *total*
  memory — the larger figure, so this path has more room, not less. The missing
  term still understates the reserve by the same 245.17 MiB.

## What to change

Give `workspace_reserve` the vision cost, so every fit path sees the same
number:

- `model.attach` (`model.py:470`) — the standalone fit.
- `plan_shared_arena`'s `reserve=max(runner.model.workspace_reserve ...)`
  (`deploy/serving.py:1008`) — the multi-model fit.
- `safe_shared_handoff`'s `reserve` (`deploy/serving.py:1598-1605`), which sums
  both runners' reserves; a per-runner property composes there already.

The term belongs to `VisionTower`, which knows `MAXLL`, and `workspace_reserve`
adds it when `self.cfg.vision` is set. Do not subtract it inside `attach`: that
would cover only the third path above.

Then add the check `qwen3_5` already has
(`models/gaudi/resin_models_gaudi/qwen3_5/model.py:617-619`):

```python
if workspace > self.workspace_reserve:
    raise MemoryError(
        f"recipe workspace {workspace} exceeds the reserve {self.workspace_reserve}"
    )
```

DeepSeek V4.1 has no equivalent, so its two failure modes are unguarded malls.
The half of that check that belongs here: refuse at start-up, before the weight
upload, when the vision cost exceeds the memory the buffers share with the
workspaces. Measure it against the reserve *without* the vision term: once the
term is part of `workspace_reserve`, comparing the cost with the whole reserve
compares it with a figure that already contains it, and the check can never
fire. `model.text_workspace_reserve` is that figure.

## Acceptance criteria

Implemented 2026-11-24. The first three and the last are done hardware-free; the
two that need a card wait for a window on typhon, and say so.

- [x] Given a vision build, when `workspace_reserve` is read, then it is larger
      than the same build without vision by exactly the vision buffers'
      bytes, and it grows by 204,800 bytes per added aligner row. A hardware-free
      test asserts both, so the term cannot drift from the constants.
      (`tests/test_vision_memory_in_the_workspace_reserve.py`; the term is
      `vision.vision_bytes`, and one check adds the tower's own `malloc`
      arguments and requires the two to agree)
- [x] Given the shared-arena path with two models on a card, when the arena is
      planned, then the vision bytes are subtracted before the capacity is
      chosen. A test asserts that the planned capacity for a vision build is
      smaller than for the same build without vision, by at least the vision
      cost.
      (`tests/test_vision_memory_in_the_shared_arena.py`, on the dry device of
      `tests/test_gaudi_arena.py`. The other check there pins that all three fit
      paths read the reserve and nothing vision-specific, which is why one term
      covers all three. The dry-device check skips on a host where `resin-py`
      does not build, so it is unverified here and pending on Linux)
- [x] Given `MAXLL` set so large that `V(MAXLL)` exceeds the memory the buffers
      share with the workspaces (`text_workspace_reserve`, not the whole
      `workspace_reserve` — see "What to change"), when the runner starts, then
      it raises `MemoryError` naming both numbers **before** the weight upload,
      mirroring `qwen3_5/model.py:617-619`. It must not be a `SynapseError` from
      `rg_malloc`.
      (`DeepSeekV41Gaudi._check_vision_reserve`, called from `__init__` beside
      `_check_step_tables`. A full construction needs a checkpoint, so the test
      pins the order structurally: the check precedes the only `_load` call)
- [ ] Given the shipped configuration (`MAXLL = 1024`), when the server starts and
      serves, then the KV capacity shrinks by at most the vision cost (245.17 MiB,
      95.7 slabs of DeepSeek-V4.1's 2.5625 MiB slab), and story 17's probes still
      give the same answers. **Unmeasured**: no card was touched. Expect ~95
      fewer slabs than the same build before this change.
- [ ] Given `MAXLL` raised to `TMAX = 2048`, when a vision request runs, then the
      reserve grows by 200 MiB (204,800 bytes per added row, 1024 rows added, from
      the corrected formula above) and a single request of up to 2048 aligner rows
      in one step is served. **Unmeasured**, and it needs `MAXLL` raised first,
      which recompiles the vision recipes (see "Cost of a bigger region").
- [x] Given a batch of vision requests, when the step is planned, then the row
      count checked against the region is the sum over the selected requests, not
      one request's rows. A hardware-free test builds a two-request step and
      asserts that the refusal uses the sum; the earlier single-request bound is
      recorded as insufficient in "What bounds a step".
      (`_check_region` in `deepseek_v41/runner.py`, called by both `forward` and
      `enqueue`, and `tests/test_vision_region_holds_the_step_not_one_request.py`
      with `tests/test_vision_region_guard_covers_every_step_path.py`. The guard
      is a step refusal, a plain `ValueError` before the tower runs, so the step
      gate votes it and the Engine restores its cohort; a client sees a 500
      until decision 3's mapping lands, and a 400 after)

## Where the step's guard stands

The guard is one method, `_check_region`, and the runner's two bound step calls each
run it first:

```python
self.forward = self._forward_vision if self.model.cfg.vision else self.executor.forward
self.enqueue = self._enqueue_vision if self.model.cfg.vision else self.executor.enqueue
```

**Why both.** The Engine makes one of the two calls per step and takes both off the
runner object (`lib.rs:1630-1631`, called at `:1456` and `:1485`, and again at
`:1367-1371` for a decode continuation). Overlap defaults on (`--overlap`,
`deploy/serving.py:353-361`) and is enabled whenever the runner has an `enqueue`
(`:1845`), so an `enqueue` bound straight to the executor — as commit `0c32c75` left
it — left every step the Engine enqueued outside the guard. The coordinator found it.

**Why the enqueue call cannot bring an image that needs packing.** Three lines of
Rust, each pinned by a test:

1. The Engine enqueues a plan only when it kept it as a continuation
   (`lib.rs:1446-1451`), and `retain_continuation` keeps one only in the decode
   phase and only over the rows of the batch already in flight, none of them
   terminal (`engine.rs:1185-1199`) — rows whose prefill this Engine already ran.
2. A plan that carries media is not one the executor will enqueue: `sync` in
   `enqueue_call` includes `p.media.iter().any(Option::is_some)` and runs such a
   plan through `forward_native` instead (`gaudi_ds41.rs:2211-2221`), the executor's
   own synchronous step, which answers to `_forward_vision` whenever Python drives
   the step.
3. A continuation restacks the same images into the same rows, because `meta` is a
   pure function of the plan's media. It adds no rows, so it cannot pass what the
   step before it passed.

So the check on `enqueue` guards a path that is safe today. It costs a phase test on
a decode step, and it stops being dead the moment (1) or (2) changes — which is what
`tests/test_vision_region_guard_covers_every_step_path.py` pins from the Rust.
**Why the check keys on the phase and not on the media.** `plan.media` carries a
request's image in its decode plans as well as in its prefill: `build_plan` clones
the request's payload per row whatever the phase (`engine.rs:2742`) and `from_core`
puts each payload's media in the plan (`planning.rs:8-12`). A guard keyed on the
media would refuse the decode steps of a batch of image requests whose rows add up
past the region — every turn of story 05's conversation — for rows no step reads. So
a decode step is never refused, and the prefill step, which is the step that
introduces an image's rows, always is.

**Why not `check_plan`.** The executor's `check_plan` is the natural place by role — it
is the "last line" that already refuses a text-only build's image plan — and it is the
wrong place for a batch fact. A driver's synchronous forward checks it in `lead`,
*before* the step frame goes to the followers, which is where a refusal belongs. An
enqueue never reaches it: `lead` sends `OP_FORWARD` to `check_plan` and every other
operation to `check_cache` (`gaudi_ds41.rs:2286-2290`). Rust cannot read `n_vit_h` and
`n_vit_w` off a media object either, so `check_plan` would have to call back into
Python for the sum. The Python side already has the rows, in the order the region will
hold them, on every rank, before anything of the step launches: each rank computes the
same sum from the same plan and raises the same `ValueError`, which is what story 15's
vote needs to see a refusal rather than a fault.

## What was built

Three pieces, all hardware-free to check.

- **The term.** `vision.vision_bytes(maxll)` states the tower's buffers, each term written as the
  `malloc` above writes it, so the number and the buffers cannot part. `workspace_reserve` adds it
  when the config has the tower, and `text_workspace_reserve` keeps the old figure for the check
  below. The three fit paths needed no change: each already reads the property.
- **The start-up refusal.** `DeepSeekV41Gaudi._check_vision_reserve`, called from `__init__` beside
  `_check_step_tables` and so before `_load`. It raises `MemoryError` from
  `vision.fits_reserve(MAXLL, text_workspace_reserve)`.
- **The step's sum.** `vision.region_rows(plan.media)` adds `align_grid(n_vit_h) *
  align_grid(n_vit_w)` over every image of every row, and `_check_region` refuses a
  prefill step whose total passes `MAXLL`, before the tower runs. Both bound runner
  calls, `forward` and `enqueue`, run it.

**Where the sum is taken.** `_forward_vision` is the one place that already has the
rows, in the order the region will hold them, on every rank, before anything of the
step launches: each rank computes the same sum from the same plan and raises the same
`ValueError`, which is what story 15's vote needs to see a refusal rather than a fault.
`_enqueue_vision` runs the same `_check_region` before it delegates, so the path
`check_plan` never sees is covered there. See "Where the step's guard stands" for both
placements and for why a decode step is not refused.

`check_plan` keeps its text-only-build refusal. That one states a fact about the build, is the same
for every plan of a runner, and never depended on what a step happens to batch.

## What this does not fix

The reserve term makes a bigger region *accounted*, not *sufficient*. Story 17's
defect survives at any `MAXLL`, because `meta()` restacks the whole request at each
prefill step: a conversation's second image starts at a region row past the first,
and past `MAXLL` its span merges another image's rows. The decode steps between turns
are not part of it — they merge nothing (see "What bounds a step") — so the ceiling is
reached once per added image, at that image's prefill, not once per token.

| `MAXLL` | Largest conversation at 100 x 100 | Largest at 1280 x 800 |
|---|---|---|
| 1024 (today) | 6 images | 2 images |
| 2048 | 12 images | 3 images |
| 4096 | 24 images | 6 images |

So this story and story 17 are independent and both needed. This one makes the
region size honest; story 17 refuses what the region cannot hold. Neither removes
the ceiling, and raising `MAXLL` alone does not either — it moves it.

## Open questions

- **What the region is sized for, and how.** This is under research; this story
does not choose an approach. The accounting here is what any answer needs: the
value that enters `V(MAXLL)` must be the demand the region actually sees, and the
"What bounds a step" table shows that is a sum over concurrent requests, not one
request's cap. Whatever is chosen — a larger fixed `MAXLL`, releasing installed
rows, or something else — has to be true against that sum. Two constraints that
any approach inherits, recorded so they are not rediscovered:
  - **One allocation, with bars that must move together.** The region is one
    permanent `malloc` (`vision.py:278`) and the followers' host copy is pinned at
    `ALIGN_BYTES` (`deepseek_v41/native.py:149-152`), on 8 ranks. Growing it is not
    a realloc, and `rg_malloc` offers no contiguous extension.
  - **The size is in the recipe identity.** `MAXLL` reaches `Graph.identity()`
    (`synapse/graph.py:213`) through the graph definition, so each size gets its
    own recipe set. `PROGRESS.md` puts a full boot at 352 recipes and 20-30
    minutes, so a scheme that ratchets through several sizes multiplies that,
    both in wall time and in the recipe store.

  Also noted, because it bounds the goal rather than any implementation: the tower
degrades as one grid grows (672 x 672 reads 6/8 where 700 x 700 reads 8/8, both
single-image), so no amount of region reaches "a session is never limited" on
answer quality alone.

- **One number or two?** The region can be raised without the align cache
  following it (`MAX_ALIGN_ROWS = 8 * MAXLL` multiplies the cost by 8). Decide
  whether the cache stays at 8 slots or becomes a fixed row count. Eight slots are
  what story 07 measured, and 8 slots at 2048 rows hold 16 images.
- **Should the check be a `MemoryError` or a warning plus a smaller region?**
  Refusing is simpler and matches `qwen3_5`. Shrinking `MAXLL` to fit the reserve
  would keep the server up but silently change the request limit, which reads
  worse.
- **Cost of a bigger region beyond memory.** `MAXLL` reaches the engineer cache
  through the graph's definition (`lg.input("vit.align", (LLM, MAXLL), F32)`,
  `layers.py:263`) and `Graph.identity()` (`synapse/graph.py:213`), so a change
  recompiles the vision recipes rather than reusing them. The cache is content
  addressed (`synapse/graph.py:396-413`), so an old set of recipes stays valid for
  the old size. The measured compile cost belongs in this story when someone does
  it.

## Also worth telling users

If `MAXLL` is ever raised, `docs/vision-examples.md` and the story 17 refusal
message both name a limit, and both must carry the new number.
