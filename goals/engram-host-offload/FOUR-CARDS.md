# DeepSeek-V4.1-Flash on 4 Gaudi 2 cards

Handoff for one change: make the memory held back for recipe workspaces cover what the
recipes actually ask for. That change is the only thing between Typhon and a working
4-card DeepSeek-V4.1-Flash server.

Status: done, and it took two terms rather than the one specced here. 4 cards serves.

## Result (2026-11-29)

`31b9e12` added the measured term this document speccs. It removed the 18-second refusal
and the arena appeared at the predicted 3,966 slabs, and the start then died one phase
later, in the recipe loads:

```
load recipe ds41_ffn_paged_T1024: synDeviceMalloc(g_dev, size, 0, 0, &c->ws) failed: status=26
```

The reserve's room has to hold four things after `attach` cuts the arena, in this order:
the step table buffer (41.8 MiB, the same at both card counts), the vision tower's buffers
(245.2 MiB, already a term), what each recipe's load mallocs, and one workspace. This
document counted the last one only. At 8 ranks the context term happens to exceed the
largest ask by 1,011 MiB, and that accident is where the step table and the loads' data
have been living. At 4 ranks the measured term equals the ask exactly, so those two had
nothing: the 3,434 MiB workspace met 1,678 MiB of free card.

What the loads take is 849.9 MiB at 4 ranks and 849.9 MiB at 8 — a property of the recipe
set, not of the rank count — so `RECIPE_DATA_RESERVE` states it flat and the term became
`ask + step table + RECIPE_DATA_RESERVE`. `31b9e12` and `e7772b0`.

| Card count | Held back | Arena | Result |
|---|---|---|---|
| 8 | 3,392 MiB (context term still wins; the measured one is 3,273) | 17,005 slabs, unchanged | serves, ready in 31 min 57 s |
| 4 | 4,326 MiB (measured term wins) | 3,647 slabs, 319 fewer than 3,966 | serves, ready in 36 min 37 s |

Both answered a chat completion; `scripts/check_server.py` passed 7 and failed 0 against 4
cards; a two-turn recall and a 600-token decode both worked. 2 cards still refuses before
the loader on the weights, 143 GiB per card against 95 free.

Three arena sizes for one build, which is the arithmetic of the two terms: 3,981 slabs as
it was before this work, 3,966 with the ask alone as the term (15 fewer, as this document
predicted), 3,647 with the step table and the loads' data added (319 fewer).

One figure here was wrong: the 8-card "largest ask 2,325 MiB" is 2,381 MiB. The probe that
reported 2,325 charged the card too little, the fault this whole investigation kept hitting
— a probe that does not charge the card the way a boot does reports slack a boot does not
have.
`/tmp/wstest.py` on Typhon is the probe that agrees with the boot: it mallocs the weight
bytes and a filler to the free memory the boot had, and reports `FITS: N slabs, M recipes,
X MiB free at the end` in about a minute. Use that, not `full4.py`, for any question about
whether a build fits.

Open risk this leaves: an 8-card build ends its recipe loads with 15.9 MiB free of a 95
GiB card. It has no margin of the kind 4 cards just got, so the next graph that grows its
recipe data there fails at the load, not at the arena.

## The finding in one paragraph

The Engram offload moved 189 GiB of n-gram tables from the cards to host RAM. That
freed 23.3 GiB per card, which makes 4 cards enough for the weights: 72 GiB per card
against 95 GiB free. It also gives enough KV cache — 3,981 slabs, which holds 19
sequences at 262,144 tokens, and this server runs 8. The start-up then dies on
workspace for one compiled recipe. Halving the card count doubles each rank's share of
an expert's width, and `ds41_ffn_paged_T1024` needs 3,434 MiB of workspace at 4 ranks
against 381 MiB at 8. The memory kept back for workspaces is the same 3,392 MiB at
both, because it grows with the context and never with the card count. The build is
42 MiB short. That is 0.04% of a card, and 15 of the 3,981 slabs its cache holds.

## State before the change (historical; see Result above)

| Card count | Result |
|---|---|
| 8 | Serves. 17,005 slabs, 45.7 GiB of KV per card, 40.1 GiB of weights, 8 of 8 sequences at 262,144 tokens |
| 4 | Refused in 18 s, before the weights load, with both numbers named |

The refusal, from a real 4-card boot on Typhon on 2026-11-29:

```
MemoryError: ds41_ffn_paged_T1024 needs a 3,434 MiB workspace, and 4 ranks of
this build leave only 3,392 MiB kept out of the cache for the recipe workspaces.
Each rank holds 576 of each expert's width; more ranks make that workspace smaller
```

Before 2026-11-29 the same build ran 35 min 36 s, built its arena, and died in
`compile ds41_ffn_paged_T1024: synDeviceMalloc(g_dev, size, 0, 0, &c->ws) failed:
status=26 (Generic failure)`, which named neither size.

Work already merged, on `engram-offload` at `e2170e1`, pushed to the `dkoontz` fork:

- `a0d54dc` — refuse a build whose recipe workspace exceeds the held-back memory, and
  name both numbers (`_check_recipe_reserve`, after all recipes compile)
- `be84b58` — run that check before the weights, not 35 minutes into the start
  (`_check_recipe_workspace`, and `_moe_and_select_graphs`)
- `885fb10` — give the workspace back after measuring, so the arena keeps its memory
  (`rg_workspace_release`), which protects the 8-card pool's 17,005 slabs
- `6d9034e` — stop charging a card for the Engram tables, which is what let 4 ranks
  reach the loader at all (`checkpoint_device_weight_bytes`)
- `3bd499c` — make `--ranks 4` pick the 4-card preset (`choose_preset`, `_FOUR_CARDS`)

`deploy/models.py` holds the `deepseek_v41-gaudi2-tp4` preset. Typhon's `serve.sh`
takes `WRIGHT_RANKS=4`. The 8-card path is unchanged and is what serves today.

## What to change

Add a measured term to `text_workspace_reserve` in
`models/gaudi/resin_models_gaudi/deepseek_v41/model.py:543`. Today it is:

```python
return max(WORKSPACE_RESERVE, 4 * TMAX * (self.kmax + self.kb) + (1 << 30))
```

Make the largest term also cover the largest workspace the build asks for. The
preflight `_check_recipe_workspace` (model.py:1030) already compiles the two families
that decide that number, so store what it measured and add it to the `max`:

```python
return max(WORKSPACE_RESERVE, 4 * TMAX * (self.kmax + self.kb) + (1 << 30),
           self._recipe_workspace or 0)
```

Predicted effect, from the measured asks:

| Card count | Held back for workspaces | Arena | Verdict |
|---|---|---|---|
| 8 | 3,392 MiB, the context term still wins | 17,005 slabs, unchanged | serves |
| 4 | 3,434 MiB, the measured term wins | 3,981 slabs, 15 fewer | should serve |

Why the reserve misses is visible in its own source: no term in it contains the rank
count. `self.kmax` is `ceil((max_seq_len + TMAX) / 4096) × 4096` (model.py:424) and
`self.kb` follows from it (model.py:431). Both come from the context length alone. So
the reserve cannot follow a build whose needs change with the card count — whatever the
cause. A term that measures the build is the only way to close that.

Nor should you raise `WORKSPACE_RESERVE` (model.py:128) flat. It applies to every build,
not only this one, so 4 GiB would take 704 MiB, about 256 slabs, from 8-card DeepSeek,
for memory its recipes never ask for.

Three notes on the shape of the change:

1. `text_workspace_reserve` is a property, and `_check_recipe_workspace` runs at
   model.py:443, inside `__init__`. Every reader of `workspace_reserve` runs later:
   `attach` (model.py:480), `deploy/serving.py:1010`, `deploy/serving.py:1600` and
   `:1607`, and `deepseek_v41/runner.py:165`. So the measured term is set before any
   of them reads it. Confirm this still holds after your edits.
2. Keep the measured number out of `_check_vision_reserve` (model.py:559), which
   measures the aligner region against the same property. Story 18 owns that check.
   A larger term only ever gives it more room, so it cannot start refusing. Make sure
   it still passes.
3. `_check_recipe_workspace` must release the workspace it allocates, as it does now
   through `rg_workspace_release`. Do the release after you record the measured size,
   not instead of it. Leaving it allocated charges the workspace twice, and on one
   card that cost the arena 913 slabs.

## Why no formula

Do not write a closed form for the workspace. One candidate was tried, and it fails.

`2 × 384 experts × (moe_intermediate_size / ranks) × T` uses quantities that are all
real. `Dims.expert` is documented as "each expert's intermediate width on this rank"
(`deepseek_v41/layers.py:47`), and the FFN graph takes `dims`. The form says: double the
width, double the workspace. It gives 432 MiB for 4 ranks at T=1024, where that build
asks 3,434 MiB — 8x low, so it would wave the 4-card start through and fail 35 minutes
later.

The measured behaviour also breaks the form's assumption that workspace moves with
width:

| Build | Expert width per rank | Measured workspace |
|---|---|---|
| 8 ranks, T1024 | 288 | 381 MiB |
| 4 ranks, T1024 | 576 | **3,434 MiB** |
| 8 ranks, T2048 | 288 | 763 MiB |
| 4 ranks, T2048 | 576 | 763 MiB |

Doubling the width multiplies the workspace 9x at T=1024 and changes nothing at T=2048.
No product of these widths does that. Synapse decides the workspace while it compiles
the graph, so compile the graph, or do not predict it. Goal 18 found the same thing for
the vision aligner and left its sizes as measurements for the same reason.

## Facts, all measured on Typhon

Every figure below came from an 8-card HL-225 host, the checkpoint at
`/mnt/inference/models/DeepSeek-V4.1-Flash-1017`, the 262,144-token preset, and 95 GiB
of free card memory at start.

How each 4-card number was obtained matters. Each recipe workspace came from compiling
rank 0 of a 4-rank build on one card, which gives that build's shapes exactly. Each boot
figure came from a real `WRIGHT_RANKS=4` start. No 4-card server has served yet, because
the start refuses before its arena is built, so treat 4-card serving behaviour as
predicted and not confirmed.

### Workspaces, over all 301 recipes of a build, at each count's real arena size

| Build | Largest | Runner-up | Third | Kept | Result |
|---|---|---|---|---|---|
| 8 ranks, 17,005 slabs | 2,381 MiB `index_select_T2048_user_pf576` | 2,114 `index_select_T2048_user` | 1,191 `index_select_T1024_user_pf576` | 3,392 MiB | fits |
| 4 ranks, 3,981 slabs | **3,434 MiB `ffn_paged_T1024`** | 2,381 `index_select_T2048_user_pf576` | 2,114 `index_select_T2048_user` | 3,392 MiB | 42 MiB over |

The arena size barely moves these numbers. `attention_out_T2048` asks 1,041 MiB with
an 8-card arena (87,156 blocks) and 1,089 MiB with a 4-card one (20,408 blocks). That
matters, because `attention_graph` and `index_score_graph` take the arena's geometry
and so cannot be compiled in the preflight. The worst ask came from `ffn` or
`index_select` at both card counts, and the preflight compiles both. Re-check this if
a change makes an arena-dependent graph the largest ask, since the preflight would
then understate the build.

### The failing recipe, across shapes

| Prefill width | 8 ranks (expert 288) | 4 ranks (expert 576) |
|---|---|---|
| T128 | 107 MiB | 1,390 MiB |
| T256 | 133 MiB | 1,668 MiB |
| T512 | 266 MiB | 1,719 MiB |
| **T1024** | **381 MiB** | **3,434 MiB** |
| T2048 | 763 MiB | 763 MiB |

T2048 is the only paged shape measured here whose ask does not move with the card count.
It is also why `PAGED_T = 128` is right and needs no change. The unpaged path asks far
more at both widths measured, 20,462 MiB at T1024 and 34,976 MiB at T2048. Paging above
128 tokens is what keeps the build off that path.

The tables in this section came from compiling each shape directly (`/tmp/ws2.py` on
Typhon). `_moe_and_select_graphs` takes no arena arguments, so the FFN and selection
asks do not move with the arena's size, which is what lets them be measured offline.

### Card memory

| Per card | 8 cards | 4 cards |
|---|---|---|
| Weights | 40.1 GiB | 72 GiB |
| KV pool | 45.7 GiB, 17,005 slabs | 10.7 GiB, 3,981 slabs |
| Held back for workspaces | 3,392 MiB | 3,392 MiB |
| Sequences at 262,144 tokens | 81 possible, 8 run | 19 possible, 8 run |
| Load | 36 min 36 s | 35 min 11 s |

The KV cache is not the limit for 4 cards. 8 sequences at full context need 1,663 of
the 3,981 slabs. Host RAM is 189 GiB at either count, against 302 GiB on the host,
because each rank keeps a wider slice of the same table.

Two figures from earlier in this investigation were wrong and are corrected above:
4 cards hold 19 sequences, not 4, and the pool is 3,981 slabs, not the 979 an early
offline estimate gave.

## How to build and run it

```bash
cd /Users/david/orca/workspaces/wright/engram-offload
git checkout -b ds41-four-cards engram-offload
./scripts/sync-typhon.sh --branch ds41-four-cards
```

The sync stops a running server, publishes the branch, rebuilds the native extension,
and moves the recipe caches aside by default, so each boot compiles cold. It refuses
to run against a live server. Add `--keep-cache` only if you mean it: a cached recipe
can hide a stale graph behind its name.

Boots take 30 to 40 minutes. Watch one:

```bash
ssh dkoontz@typhon.lan 'tail -f /mnt/inference/wright-vision/ds4.1/serve.log'
```

Start it. `serve-tp4.sh` is `serve.sh` with `WRIGHT_RANKS=4` exported — 4 cards, a batch of 10,
524,288 tokens, the same port, weights and recipe cache — and `serve-stop.sh` stops either one.

```bash
ssh dkoontz@typhon.lan 'cd ~/inference/wright-vision/ds4.1 && ./serve-tp4.sh'
```

`WRIGHT_RANKS=4 ./serve.sh` is the same start; the wrapper only fixes the rank count so an
inherited value cannot change it. `--ranks` is not `-np`, which is the batch size.

## Tests to run

All six ran on 2026-11-29 and all passed; the notes below record what each produced, so
the next person can tell a re-run's result from a first run's.

Step 2 changed: `/tmp/full4.py` charges the card too little and reports slack a boot does
not have. Use `/tmp/wstest.py <ranks> <weight-bytes-per-card> <slabs|0> <free-GiB> [extra-MiB]
dspark`, which agrees with the boot: 4 ranks `FITS: 3,595 slabs, 335 recipes, 854.5 MiB free
at the end`, 8 ranks 17,005 slabs with 15.9 MiB free. Pass `0` for slabs to size the arena the
way `attach` does. Weights per card: 76,884,668,978 bytes at 4 ranks (`14.29` GiB free before
attach), 38,442,334,489 at 8 (`49.07`).

Run them in this order. Each one protects something different, and step 3 is the one
that can quietly damage the working deployment.

1. **Hardware-free checks, on the mac.** These need no card and no built extension.

   ```bash
   uv run --no-sync python -m pytest -q tests/test_ds41_recipe_workspace_reserve.py \
       tests/test_vision_memory_in_the_workspace_reserve.py
   uv run --no-sync ruff check .
   uv run --no-sync ty check
   ```

   The first file is the new behaviour. Add a case there for the measured term: a
   build that records a 3,434 MiB ask must reserve at least that, and one that records
   nothing must keep the context term. Add the 8-card case too, and assert it keeps
   exactly 3,392 MiB: that is what protects the working deployment. A vision build takes
   its aligner room from the same budget, and story 18 owns that — confirm
   `_check_vision_reserve` still passes.

   `test_vision_memory_in_the_workspace_reserve.py` reads the reserve's source by AST
   and will fail if your `max` drops its terms, which is what you want.

2. **Offline, before the boot.** Predict the 4-card verdict in seconds, on a free card,
   with no weights. `/tmp/full4.py` on Typhon does this; it takes a rank count and a
   slab count, and stubs both checks so a 4-rank build does not stop itself. Confirm it
   reports `ffn_paged_T1024` at 3,434 MiB, and that your change makes the reserve cover
   it. Expect the preflight to cost about 3 s, cold or warm.

3. **8 cards, first, before you spend 35 minutes on 4.** This is the regression test
   that matters. Boot 8 cards and confirm the arena is unchanged:

   ```
   ds41: cache 17005 slabs, 45.7 GiB per card
   ```

   A smaller number means the measured term took memory away from the arena at a card
   count whose recipes never needed it. At 8 ranks the largest ask is 2,381 MiB, so
   1,011 MiB of the kept-back memory is spare and the term must lose there. Confirm it
   does, then confirm the server answers:

   ```bash
   ssh dkoontz@typhon.lan 'curl -s -m 90 http://127.0.0.1:8083/v1/chat/completions \
     -H "content-type: application/json" -d "{\"model\":\"ds41-vision\",\"messages\":
     [{\"role\":\"user\",\"content\":\"Name three Gaudi 2 features.\"}],\"max_tokens\":40,
     \"temperature\":0}"'
   ```

4. **4 cards.** Expect a full boot: `ready after ...`, `cache NNN slabs`, and `holds 8
   of 8 sequences at 262,144 tokens`. Expect about 3,966 slabs: 15 fewer than 3,981, since
   the reserve grows by 42 MiB. Then
   `uv run scripts/check_server.py http://typhon.lan:8083/v1` for the served checks, and
   a two-turn conversation plus a long decode, as step 5 of `PLAN.md` did for 8 cards.

5. **Card tests** (`models/gaudi/tests/` needs cards, unlike `tests/`):

   ```bash
   .venv/bin/python -m pytest -q models/gaudi/tests/test_ds41_engram_upload.py \
       models/gaudi/tests/test_ds41_kernels.py::test_engram_gather_and_gate \
       models/gaudi/tests/test_ds41_weights.py
   ```

6. **Confirm 2 cards still refuses, and says why.** The device-resident weights need
   152 GiB per card against 95 free, so the fit check must refuse before the loader. Do
   not let the reserve change make room for 2 cards.

## Open risks

- **A second recipe family could overtake the measured term.** The preflight compiles
  only `ffn` and `sel`, which decided the maximum at both 4 and 8 cards. An
  arena-dependent graph cannot be compiled there. `_check_recipe_reserve` still runs
  after everything compiles, so the failure would be caught, but late, in the same
  status 26 that this work exists to prevent. Check the two tables above after any
  graph change.
- **The measured term is a rank-count artefact leaking into the reserve.** It is a
  device budget, not a context size, so it belongs in the reserve. It also makes the
  reserve depend on something other than the context, which the property's docstring
  says it does not. Update that docstring.
- **4 cards is slower, not just smaller.** Each rank holds twice the expert width, so
  its share of every step is bigger. Nothing here measures throughput. Run
  `scripts/bench.py` at both 4 and 8 cards before you sell 4 cards as a cheaper
  serving unit.
- **Run-to-run spread.** Boots on this host have ranged from 31 to 58 minutes for
  reasons nobody pinned down, so treat a single load time as one sample.
- **Do not trust the offline estimator in `deploy/serving.py`'s `estimate_kv_pool` for
  the sequence counts.** It gave a pool 4x smaller than the boot made. Use
  `CacheGeometry.layout(slabs).estimated_parent_count([...])` against a measured slab
  count, the way `/tmp/cap5.py` on Typhon does.

## Related records

- `goals/engram-host-offload/PLAN.md`, "Does 4 cards become reachable?" — the question
  this document answers, with the 2026-11-29 measurements
- `CHANGELOG.md`, the four entries under Unreleased for this work
- `tests/test_ds41_recipe_workspace_reserve.py` — the behaviour, with the measurements
  in its docstring
- `tests/test_vision_memory_in_the_workspace_reserve.py` — story 18, which owns the
  same held-back memory
- `models/gaudi/resin_models_gaudi/synapse/native/runtime.cpp`, `grow_workspace` and
  `rg_workspace_release` — where the workspace is allocated and freed
