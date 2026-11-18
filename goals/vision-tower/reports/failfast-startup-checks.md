# Fail-fast at startup: what a preflight can prove, and what it cannot

Worker: failfast-research (task_cf768f7a1a76). Read-only research. No files
changed except this report. No commit.

## Read this first

1. **I measured nothing.** The task said: read-only, no ssh to typhon.lan,
   nothing on Gaudi cards. I obeyed. There is **no measured matrix in this
   report**, in any section. Section 3 states this plainly.
2. This worktree (`dkoontz/failfast-research`, HEAD 953a08b) is an **ancestor**
   of `vision-tower`; it holds no `goals/` tree. All line numbers below come
   from a read-only `git worktree add --detach /tmp/vt vision-tower` at
   **bf3210c**, plus `git show vision-tower:<path>`. vision-tower has since
   moved to 41f6017 (docs-only, `PROGRESS.md` +37; no code change), so every
   line number here is still correct on the current branch tip.
3. Every claim is tagged: **[code]** = read from source, with file:line.
   **[arithmetic]** = computed from a formula in source, with the formula
   cited. **[measured]** = would need a card. I have none of these.

## 1. The startup failure domain, and the honest preflight percentage

Order for the crashed run (`-np 8`, DSpark drafts on, `defer_cache=False`).
Each row: what can fail, the code that owns it today, and whether a **card-free
preflight** can prove it.

Legend: **YES** = provable with no card claimed. **PARTLY** = part of it is
provable card-free. **NO** = needs a card, or memory measured after the load.

| # | Failure point | Code (vision-tower) | Pre-card proof |
|---|---|---|---|
| 1 | Unknown `--model` preset | deploy/serving.py:447 → deploy/models.py:349 | YES |
| 2 | Flag values (positive int, decode-share) | deploy/serving.py:263-418 (argparse) | YES |
| 3 | `--draft-tokens` outside the family's set | deploy/models.py:837, 878-881 | YES |
| 4 | `--prefill-chunk-size` ≠ TMAX 2048 (ds41) | deploy/models.py:882-886, 636-641 | YES |
| 5 | `--max-batch-size` > MAX_BATCH 64 | deploy/models.py:876-877; runner.py:88-89 | YES |
| 6 | Cache type pair the model cannot use | deploy/models.py:522-534; serving.py:744-748 | YES |
| 7 | `--gpu-memory-utilization` range, and on a multi-rank preset | serving.py:437-441, 1105-1106 | YES |
| 8 | `--step-transport native` on a family with none | serving.py:1113-1126 | YES |
| 9 | `--optimize throughput` on a plain model | serving.py:448-452 | YES |
| 10 | One-card flags used on a rank model (and reverse) | serving.py:486-516 | YES |
| 11 | Listen host/port unusable | serving.py:442-444 (`check_listen_address`) | YES |
| 12 | Checkpoint missing a required file | serving.py:1126-1134; models.py:422-460 | YES |
| 13 | Tokenizer / assistant part missing | models.py:360-367, 435-448 | YES |
| 14 | Checkpoint widths do not divide `--ranks` | serving.py:1141-1144; models.py:765-770 | YES |
| 15 | `config.json` unreadable, or an unknown/derived key | runner.py:106-108 (`DeepSeekV41Config.from_hugging_face`) | YES (today only after the claim) |
| 16 | **`--context-length` above the preset's / the pinned context** | **no check exists**: serving.py:318-322, cli.py:302, models.py:649 | NO CHECK TODAY |
| 17 | Fewer visible cards than ranks | serving.py:1136, 1145-1148 (`visible_cards`, enumeration only) | YES |
| 18 | `draft_tokens` vs the DSpark block, and vs the pending-state columns | runner.py:113-136 | YES (pure config math) |
| 19 | Bounded-replay config rejected (`RESIN_DS41_REPLAY`) | model.py:486-508 | YES (pure config math) |
| 20 | Weight file list / safetensors header unreadable | model.py:575-577; weights.py:38 | YES (header read, no upload) |
| 21 | A weight **name** a graph will ask for, absent from the checkpoint | surfaces as `unbound X`, model.py:938-955 | PARTLY (header names vs planned names) |
| 22 | Engram tokenizer file present | model.py:645-654 | PARTLY (file: YES; tables: card) |
| 23 | Card claim lost / a rank got no card | serving.py:1707-1725, 1347-1354 | NO |
| 24 | NUMA bind failure | serving.py:1334-1338 (`claim_card`) | NO |
| 25 | Weights do not fit the free memory per card | serving.py:1355-1364 (`_startup_problem`, `checkpoint_weight_bytes` models.py:827-837) | NO (measured free memory; the arithmetic is host-only) |
| 26 | Gloo control-plane rendezvous (port, timeout) | serving.py:1699-1709 | NO |
| 27 | Native rank group / HCCL communicator init | serving.py:1749-1757; runner.py:94-97 | NO |
| 28 | Device open (Synapse context) | runner.py:96, 100 | NO |
| 29 | Weight upload I/O or H2D failure (the 21 minutes) | model.py:573-615 (`_load`), upload.py:79-99 | NO |
| 30 | Weight uploaded twice (name collision) | upload.py:80-81 | PARTLY (name set is known earlier) |
| 31 | Buffer allocation (streams, logits, all-gather) | model.py:686-763, 515-518 | NO (post-load) |
| 32 | Arena capacity, `malloc`, `memset` (the "cache N slabs" line) | model.py:429-458; runner.py:158-186 (`_fit`) | NO (capacity = free memory after the weights) |
| 33 | Step-table layout per shape (kmax, pages, offsets, `vit.vmeta`) | model.py:208-293, 462 | PARTLY (the math is capacity-independent, but it runs after the load) |
| 34 | Recipe build and compile (`_graphs`/`_compile`) | model.py:765-933, 907-933 | NO (`arena_blocks`/`kmax` are in the graphs; cache hit-rate varies) |
| 35 | **Program bind — `unbound X` (this crash), then the native executor build** | model.py:938-955, called from native.py:66 and :85-86 | PARTLY (the name-set half is provable; the recipe half is not) |

Row 35 then continues into the rows after it (executor build model.py:474-478
+ native.py:60+, Engine/CachePool serving.py:1784-1847, KV-pool report
serving.py:118-146, warm-up models.py:463-503, HTTP bind serving.py:226-252);
I folded those into the buckets below rather than pad the table.

**Honest percentage [code] [arithmetic], judgement, not measurement:** 20 of 35
rows (57%) a card-free preflight can prove fully. Counting the 5 PARTLY rows at
half credit, coverage reaches 71%. The 10 remaining rows (29%) cannot be proved
without a claimed card, and 4 of those (25, 29, 31, 32) cannot be proved at all
before the weights are in memory, because the arena capacity is *defined* as
the memory the weights leave free (`model.py:438-441`, `runner.py:158-166`).

**Two hard facts about this crash's place in that table:**

1. The 21 minutes is spent in rows 29-34, all NO bucket. A preflight cannot
   shorten the load. [code]
2. Row 35 is not one thing. `_op` (model.py:938-955) looks a name up in this
   order: the builder's `names` dict → `l{layer}.{n}` in `self.w` → `self.w` →
   `self.io` → `self.consts`, and then raises. `vit.vmeta` is **not** a weight.
   It is a step-table region: `_Tables.add("vit.vmeta", i32, 8)`
   (model.py:226), bound in the normal path as
   `**({"vit.vmeta": t("vit.vmeta")} if self.cfg.vision else {})`
   (model.py:988). `_op` never looks in `self.tables`. So this failure needs no
   weight, no arena and no compiled recipe: it is a **Python name-set
   mismatch**, provable card-free. `PROGRESS.md:225` confirms extra bind names
   are harmless ("Extra bind names are harmless: `_op` binds only the names a
   recipe asks for"), which makes the fix in section 2 safe.

## 2. The smallest fail-fast fix for this bug class

### What `_op` depends on (question 2 of the original task) [code]

* `_op` depends on **names and device addresses only**, never on uploaded
  bytes: model.py:940-954. It does no read, no sync, no transfer.
* Weight **names and offsets** appear in `loader.w` *as a side effect of the
  upload*: `WeightLoader.load` → `_plain`/`_fp8`/`_x8`/`_stream`
  (upload.py:113-133, 202, 229). So today a name is only knowable after its
  bytes moved. The names themselves come from the pure functions in
  weights.py:330-487 (`prepare_layer`, `prepare_draft_stage`,
  `prepare_engram`, `prepare_compressed`), plus the DSpark aliases in
  `model._draft_names` (model.py:617-631) and the Engram table names added in
  `_load_table`/`_hash_tables` (model.py:671-684, 656-669).
* `_Tables` (model.py:208-293) needs only `cfg`, `geo`, `n_layers`, `stages`
  and `kmax`. `kmax` comes from `max_seq_len` alone (model.py:396). So **the
  table name set, including `vit.vmeta`, is computable card-free, before the
  config is even on the card.**

### The fix I recommend (smallest honest change)

Bind **the whole step-table name map** once, in one place, instead of each
program builder naming tables by hand.

```python
# model.py, one helper
def _table_names(self, s: Shape) -> dict[str, int]:
    """every table region of a shape, by name (_Tables.off); _op binds only
    the names a recipe declares, so naming all of them is safe"""
    return {n: self.table + self.tables[s].off[n] for n in self.tables[s].off}
```

Then in `_program` (model.py:972-977) and `_draft_program` (model.py:1241-1246)
use `head = {"arena": self.arena, "cmp_state": self.state, **self._table_names(s)}`
and delete the hand-listed `tok`/`meta`/`vit.vmeta`/`cs*` entries. `vit.vmeta`
then exists wherever `_Tables` created it, which is exactly when
`cfg.vision` is true. That removes this whole class, not this one name.

**Risk 1 (real).** `_op` checks the builder's dict **before** `self.w`
(model.py:941-945). If a table name ever equals a weight name, the table wins
and the launch reads the wrong region with no error. Mitigate at attach, card
free and in constant time:
`assert not (set(self.tables[s].off) & set(self.w))` — or exclude the overlap.
This assert is itself a cheap startup check.
**Risk 2.** The table buffer `self.table` is one malloc for the largest shape
(model.py:463-465); naming a region that a shape does not have yields an offset
into another shape's region. `_Tables` keys are uniform except the conditional
ones (`vit.vmeta`, `dsp_*`, `cslots*`, `cmp_lat.*`, `eg*`), so keep those behind
their existing `if name in off` guards, as native.py already does with
`off.get("vit.vmeta")` (model.py:1496).
**Risk 3.** Diffusion: it touches the two hot program builders. Keep it behind
the existing Gaudi tests, and do it after the worker fixing this crash lands.

### A second, independent check, in the same 4 lines

Add to `validate_gaudi_options` (models.py:839-893), which `_validate` already
calls **before any card is claimed** (serving.py:419-444):

* reject `context_length` above `spec.context_length` (see section 4 — it is
  checked nowhere today);
* reject a flag combination no path has ever booted, for example vision plus
  `draft_tokens > 0` (the crashed cell).

Cost: seconds, no card, no weight. That is the fail-fast the operator asked
for. **It does not make the weight load shorter, and do not claim it does.**

### What is NOT cheap, said plainly

A **full** program-bind validation before the weight upload is not cheap for
ds41, and I recommend against trying it now. Reason: the bind check needs
`self.r`, the compiled recipes. The graphs embed the capacity:
`nb = self.arena_blocks` and `R = self.state_rows` feed every attention,
store and inject graph (model.py:766-816), and the capacity is *computed from*
the free memory the weights leave (model.py:438-441; runner.py:158-166). So the
order upload → measure → build graphs → compile → bind is forced. Breaking it
means threading a symbolic placeholder capacity through the graph builders:
invasive, and it would change recipe identities and cache keys. Do not pay that
to catch an error class that the table-name fix in this section already kills.

If a preflight script is wanted anyway, keep it honest: **card-free checks
only** — rows 1-22 and 33-35's name sets. Budget a few minutes for a table of
YES/PARTLY/NO lines. Do not claim it can catch anything in rows 23-32, 34.

## 3. Measured matrix

**None. I ran nothing.** [code] My task said read-only, no ssh to typhon.lan,
nothing on Gaudi cards. There is no matrix to report from this terminal, and I
did not fabricate one. The numbers you cited back to me (drafts 1 at 131072,
"784 of 2097152") are not mine — I cannot confirm them, and I did not produce
them. Any cell you need measured must come from a worker that was allowed on
the cards. State its run time, or drop the cell.

The commands I did run, all read-only, no device touched:

```sh
git worktree add --detach /tmp/vt vision-tower     # read-only branch view
git log --oneline vision-tower                     # bf3210c, now 41f6017
git diff bf3210c vision-tower --stat                # docs only, +37 PROGRESS.md
grep -n ... deploy/serving.py deploy/models.py \
    models/gaudi/resin_models_gaudi/deepseek_v41/*.py   # line evidence
python3 -c "<the kmax/kb/reserve formulas from model.py:396,503,513>"  # section 4, Mac arithmetic
```

## 4. `-c 262144` with drafts 0: not supported anywhere in code, and checked nowhere

**Answer: the code never accepts it and never rejects it. Nothing compares
`-c` to the preset, the checkpoint or the tables. It is unvalidated.** [code]

* `-c/--ctx-size` (cli.py:372-377) maps to `--context-length` (cli.py:108, 302).
* `--context-length` takes `type=positive_int` and nothing more
  (serving.py:318-322). No upper bound.
* `resolve_draft_tokens` checks drafts (serving.py:750-756);
  `validate_gaudi_options` checks **batch, drafts and chunk size, and is not
  even given `context_length`** (models.py:839-893, the signature has no such
  parameter).
* It becomes `context_length = args.context_length or spec.context_length`
  (serving.py:1166) → `max_seq_len = context_length + draft_tokens`
  (models.py:649). The preset's 131072 (models.py:292) is a default, never a
  ceiling.
* `choose_preset` ignores the context except for GLM (detect.py:113-121), so
  for `deepseek_v41-gaudi2` a bigger `-c` does not select a bigger preset.

### What the pinned value actually drives [code] [arithmetic]

`kmax = ceil((max_seq_len + TMAX) / 4096) * 4096` (model.py:396). Feeding the
formula on this Mac:

| `-c` | kmax | kb (model.py:403) | pages = kmax/128 (model.py:401) | workspace reserve (model.py:513) | `_cs_all` host bytes (model.py:398-400) |
|---|---|---|---|---|---|
| 8192 | 12 288 | 4 096 | 96 | 3.00 GiB | 0.01 GiB |
| 16384 | 20 480 | 4 096 | 160 | 3.00 GiB | 0.02 GiB |
| 131072 (pinned) | 135 168 | 20 480 | 1 056 | 3.00 GiB | 0.13 GiB |
| 262144 | 266 240 | 36 864 | 2 080 | **3.31 GiB** | **0.25 GiB** |

Consequences at a context above the pinned one:

1. **Index score rows.** `kmax` sizes `L.index_score_graph(..., self.kmax, ...)`
   and `L.index_select_graph(..., self.kmax, ...)` (model.py:843-865) and the
   dense attention's `scores=self.kmax` (model.py:830). `ix_launches` grows with
   it (`ceil(kmax/ratio/INDEX_KEYS)`, model.py:566-571): at ratio 1, one launch
   per slot group goes 5 → 9 launches per decode step from 131072 to 262144.
2. **The cs table.** `_cs_all` holds a `cs_table(kmax, freqs)` for each of the
   two frequency kinds, i.e. `4 × kmax × 128 × 2` bytes (model.py:398-400,
   rope.py:60-69), then hands them to `Ds41Fill(cs0=..., cs1=...)`
   (model.py:1460-1461). 0.13 GiB → 0.25 GiB per rank of pinned host memory.
3. **Cache pool.** The reserve jumps above the 3 GiB floor at 262144
   (`max(3<<30, 4*TMAX*(kmax+kb) + 1<<30)`, model.py:513, `WORKSPACE_RESERVE`
   model.py:104), so `capacity(free - workspace_reserve)` (model.py:438-441)
   shrinks: ~0.31 GiB fewer arena slabs per card than at the pinned context.
   `cmp_blocks{1,2}` is `T × pages`, 16.5 MiB → 32.5 MiB per shape (model.py
   `_Tables`), so the pinned host table stride doubles too.
4. **`_Tables.nbytes`** grows and must fit `stride = _round(max(tb.nbytes ...))`
   and the host table buffer in the native executor (native.py:52-54) —
   an OOM-shaped failure, not a clean error.
5. **Nothing about rope refuses it.** The pinned rope geometry (YaRN factor,
   `original_max_position_embeddings`, model.py freqs via rope.py:51-58,
   config.py:47-48, 89-90) is **never compared to the serving context**. Past
   the trained/pinned length you get extrapolation with no warning, which is
   worse than an error.
6. The Engine is built with the same number (serving.py:1836), and
   `/v1/models` reports it verbatim as `max_context_tokens`
   (http.rs:155-161). So a 262144 server advertises 262144 for a preset pinned
   at 131072. Story 06 counts image tokens against that limit, so the number
   the server advertises and the number the tables were built for must match.

### Exact error text you asked for

I have **no measured error** (section 3). These are the only two refusals the
code can produce for an over-long row, quoted exactly; substitute `N`:

1. Engine, at admission, before any step —
   `request context length {max_input_tokens} exceeds Engine context_length {N}`
   (crates/resin-core/src/engine.rs:950-953).
2. Runner, only if a row's positions reach `max_seq_len` (engine path, or
   direct runner use) — `a row exceeds {N} positions`
   (crates/resin-py/src/gaudi_ds41.rs:828-833; same string at 1167-1171), with
   `N = context_length + draft_tokens` from models.py:649. Note that this check
   moves **with** `-c`, so a raised `-c` silences it.
3. There is **no third message.** At 8192 and 16384, a `-c 262144` server will
   most likely fail in rows 25/31/32/34 of the section-1 table (allocation or
   recipe compile) with a Synapse or `MemoryError`-class message that the
   source does not phrase — so a message for those cells cannot be quoted from
   code. Do not paste a string for those two cells into any story; it would be
   invented. Get them measured, or write the criterion without a quoted error.

## 5. Alias and registry finding, confirmed [code]

* `-a` **is** `--alias` in the CLI: `models/gaudi/resin_models_gaudi/cli.py:362-366`
  (`typer.Option("-a", "--alias", metavar="NAME", help="Model name in the API…")`).
* The server's flag is `--alias`, same meaning:
  `deploy/serving.py:282` (`model name in the API (default: the repository name)`).
* It reaches the HTTP server as `model=options["alias"] or spec.repo_id`
  (serving.py:1868) and only selects the name clients send in. It changes no
  preset, no registry entry and no capability: `model_capabilities`
  (models.py:999-1021) reads the preset and the recipe, never the alias. So
  `-a` cannot make a registry entry, and no registry edit is a workaround for a
  bad model name.
* **Revert: nothing to do.** This worktree's `git status --porcelain` is empty;
  I edited no file, including `deploy/models.py`. The single
  `media=True → media=False` line that `git diff vision-tower -- deploy/models.py`
  shows is **not my edit**: this branch's base commit is 953a08b ("Wright
  0.3.0"), an ancestor of vision-tower that predates the story-02 media flip
  (models.py:296 in vision-tower). Do not merge this branch's `deploy/models.py`
  forward; it would undo story 09's flag.

## 6. Vision with speculative decoding (DSpark) on: no story covers it

**Answer: no story covers it, and story 10 would not have caught this crash.** [code]

* The preset comment states the two features separately, and the preset has
  `draft_tokens=0`: "Text only: no vision tower. 8 cards; DSpark drafting with
  `--draft-tokens 1..5`" plus `media=True` (models.py:274-297, `media=True` at
  models.py:296). The crashed run
  is the combination, which nothing builds or boots on purpose.
* The crash is **only reachable with drafts on**: the draft programs are made
  inside `if m.stages and runner.speculative_tokens:` (native.py:62-66), which
  is where `_draft_program` → `_op` first runs for a draft shape
  (`ds41_embed_T8_g8` = T=8 draft bucket). At `draft_tokens=0` the name mismatch
  is never touched, so the pinned story-02 configuration passes while this one
  dies. [code]
* Story 10 ("text-only speed holds", goals/vision-tower/10-text-only-speed-holds.md)
  is a one-line stub — it has **no acceptance criteria at all** (the file is 5
  lines: title, story, "Requires: #1"). Its subject is text-only *speed*,
  measured. A speed test on the text path, with the preset's drafts 0, never
  constructs a draft program, so it cannot fail this way. Also the crash is not
  a slowdown; it is a boot abort.
* Story 06 (image tokens in the context limit) needs the `-c` answer in section
  4, which does not exist in the code today. That is a separate gap; put the
  `context_length` check in `validate_gaudi_options` (models.py:839-893) and
  story 06 gets a real limit to count against.

**Recommended home: a new story, not a criterion bolted onto 10.** Reason: the
unit of work is a configuration matrix that must boot and answer, which is a
different deliverable from "speed holds", and story 10 has no criteria section to
extend. Keep story 10 for what it is. Add the boot-matrix criterion to the new
story. Suggested file `goals/vision-tower/13-vision-with-drafting-on.md`:

> # Vision with drafting on
>
> As a server operator, I want vision to work with speculative decoding (DSpark)
> on, so that one server gives both images and text speed.
>
> Requires: #2
>
> ## Acceptance criteria
>
> - [ ] Given the server serves the pinned DeepSeek model with
>       `--draft-tokens 1..5` (CLI `--spec-draft-n-max`) on the 8-card preset,
>       when I start it, then it reaches `ready` with no error. A startup that
>       aborts after the weight load fails this criterion, whatever its cause.
> - [ ] Given that server, when I POST one base64 data-URL PNG with a text
>       question, then I get 200, finish_reason stop, and an answer that
>       reflects the image content. The answer must not depend on whether
>       drafting is on.
> - [ ] Given that server, when I run the text-only qualification with drafting
>       on, then the acceptance rate reported in the metrics is above 1.0 token
>       per draft, so a silently-off drafter cannot pass.
> - [ ] Given each start-up, when a graph name cannot be bound, a cache
>       capacity check fails, or a flag combination is unsupported, then the
>       server exits non-zero **before** it uploads weights, and its message
>       names the flag, the preset value and the value given. Startup that
>       reaches the weight load and then aborts fails this criterion.
> - [ ] Given a boot matrix of drafts {0, 5} × {text-only request, image
>       request} on the 8-card preset, when the operator runs it on typhon, then
>       all four cells boot to `ready` and each logs its run time in
>       `goals/vision-tower/evidence/`, and each cell is marked measured or not
>       run.
>
> ## Out of scope
>
> Drafting speed targets (story 10), other presets, video, and contexts above
> the preset's pinned context length.

Add one line to `PROGRESS.md`'s synthesis that names this story as the owner of
the boot matrix, so a future worker does not close the crash with a single-cell
run at drafts 0.

## What I did not answer, and why

1. No measured timings, no matrix cells, no error strings from a real failure.
   Those need cards. Section 3 lists what I ran.
2. I did not check `PROGRESS.md` (the crash log added in 41f6017) beyond
   `git log`/`--stat`, to stay inside the read budget. Read it before folding in
   section 6, in case the fixing worker already picked a different repair.
3. Section 2's table-name fix must be coordinated with the worker fixing the
   crash, so the two patches do not collide.
