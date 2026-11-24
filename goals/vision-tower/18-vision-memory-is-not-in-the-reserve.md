# Vision memory is not counted in the reserve

As a server operator, I want the vision buffers counted in the reserve they draw
on, so that raising the aligner region cannot quietly spend memory the rest of the
runtime was promised, and fails with a message that names the numbers.

Requires: #2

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
V(MAXLL) = 103,219,200 + 204,800 * MAXLL   bytes
```

so a bigger region buys rows at 200 KiB per row per rank. The shipped
configuration is 8 cards at `context_length = 262144` (`deploy/models.py:294`),
which puts `workspace_reserve` at 3.3125 GiB (`kmax = 266240`, `kb = 36864`, so
the context term beats the 3 GiB floor by 320 MiB):

| `MAXLL` | Vision per rank | Share of the 3.3125 GiB reserve |
|---|---|---|
| 1024 (today) | 298 MiB | 8.8% |
| 2048 | 498 MiB | 14.7% |
| 4096 | 898 MiB | 26.5% |
| 8192 | 1698 MiB | 50.1% |
| 16384 | 3298 MiB | 97.2% |
| 16863 | 3.3125 GiB | 100% — the reserve exactly consumed |

`MAXLL = 2048` is what one request can need (see below), and it sits at 14.7%. The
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
(`deepseek_v41/runner.py:313`) packs **every** image of **every** selected request
into the one region. Per-step demand is therefore a sum over concurrent requests,
at most `B * TMAX` rows for batch size `B` (a loose ceiling: it holds when every
request of the batch is an image request that fills its whole budget):

| Concurrent requests | Rows wanted | `V(MAXLL)` per rank |
|---|---|---|
| 1 x 1280 x 800 | 620 | 0.21 GiB |
| 8 mixed (one 1280 x 800, seven 672 x 672) | 2412 | 0.56 GiB |
| 32 x 1280 x 800 | 19840 | 3.88 GiB |
| 64 x 1280 x 800 (`max_batch_size`) | 39680 | 7.66 GiB |

So `MAXLL = 2048` is a defensible starting value, not a proof of safety. It
covers one request of any size and a batch only while the batch is small. Sizing
the region for the shipped `max_batch_size` of 64 is not affordable on any
reading, which the reserve term makes visible instead of latent: the table above
is the number that has to enter `V(MAXLL)`.

**Every decode step, too.** `_forward_vision` runs for every step of a vision
request, decode included, and `meta()` (`vision.py:402`) restacks all of the
request's images each time. A decode step emits one token and still copies N
images' rows into the region. So the demand is "all images of all live vision
requests", at every step, not the images a step happens to introduce. Worth
confirming on hardware: `resin:vision_cache_hits_total` should advance during
decode while `resin:vision_images_total` does not.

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
   workspaces" — is short by 298 MiB. Nothing reports that.

The reserve is not a hard ceiling in either sense: it is not checked against
vision, and it does not by itself produce a clean error.

Two paths are affected, and they differ in what is left over:

- **Standalone** (`runner.attach` → `model.attach` → `capacity_for`,
  `cache.py:170`). `capacity_for` returns `free // per - 2`: two slabs of slack,
  a slab being `own_slab_rows * 512` bytes. That is a few MiB
  (`window_block_rows` is `layers * 129` rounded up to 128, so ~8 KiB per layer),
  against a vision cost of 298 MiB. The slack does not cover vision at all; the
  fit survives only because the workspace buffers do not consume their whole
  3.3 GiB reserve.
- **Shared arena** (`deploy/serving.py:1598-1612`, and `plan_shared_arena`'s own
  path at `deploy/serving.py:1004-1009` and `arena.py:70-79`). There,
  `free = memory_info() - reserve - scratch_bytes` and `plan_cache_capacity`
  applies `memory_utilization = 0.9` on top, which protects 10% of *total*
  memory — the larger figure, so this path has more room, not less. The missing
  term still understates the reserve by the same 298 MiB.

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
upload, when the vision cost exceeds the reserve.

## Acceptance criteria

- [ ] Given a vision build, when `workspace_reserve` is read, then it is larger
      than the same build without vision by exactly the vision buffers'
      bytes, and it grows by 204,800 bytes per added aligner row. A hardware-free
      test asserts both, so the term cannot drift from the constants.
- [ ] Given the shared-arena path with two models on a card, when the arena is
      planned, then the vision bytes are subtracted before the capacity is
      chosen. A test asserts that the planned capacity for a vision build is
      smaller than for the same build without vision, by at least the vision
      cost.
- [ ] Given `MAXLL` set so large that `V(MAXLL)` exceeds `workspace_reserve`,
      when the runner starts, then it raises `MemoryError` naming both numbers
      **before** the weight upload, mirroring
      `qwen3_5/model.py:617-619`. It must not be a `SynapseError` from
      `rg_malloc`.
- [ ] Given the shipped configuration (`MAXLL = 1024`), when the server starts and
      serves, then the KV capacity shrinks by at most the vision cost (298 MiB,
      around 60 slabs), and story 17's probes still give the same answers.
- [ ] Given `MAXLL` raised to `TMAX = 2048`, when a vision request runs, then the
      reserve grows by 200 MiB (200 KiB per added row, 1024 rows added) and a
      single request of up to 2048 aligner rows in one step is served.
- [ ] Given a batch of vision requests, when the step is planned, then the row
      count checked against the region is the sum over the selected requests, not
      one request's rows. A hardware-free test builds a two-request step and
      asserts that the refusal uses the sum; the earlier single-request bound is
      recorded as insufficient in "What bounds a step".

## What this does not fix

The reserve term makes a bigger region *accounted*, not *sufficient*. Story 17's
defect survives at any `MAXLL`, because `meta()` restacks the whole request each
step:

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
