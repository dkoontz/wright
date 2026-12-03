# Changelog

## Unreleased

- **New probe: `scripts/probe_vision_mixed.py` holds an image request and a text request in flight
  together.** That shape has a known gap, recorded lower in this section, and until now no reproducer
  lived in the repository. This probe posts one image request and one text request, grades both
  answers, and takes `--shape text`, `text-text` or `image-image` for the controls that must stay
  clean. `--stagger` holds the text request back, and `--text-words` moves the text row's own
  positions past the image's span. `tests/test_probe_vision_mixed.py` covers its grading without a
  server. The open report is [image_and_text_intermix.md](image_and_text_intermix.md).

- **Fixed: two image requests in flight no longer refuse each other.** One step's aligner region holds
  1024 rows and a step could carry several requests, so two requests whose images each fit were
  refused together: 2 x 1280 x 800 came back 400 with "the step's images need 1240 aligner rows"
  although either one alone was served. A prefill step now carries one media-carrying request's rows
  and no other request's rows, so a step's row sum is one request's row sum and only the request's
  own images can refuse it. The cost is image throughput under load: image prefills serialise, so a
  queue of N large screenshots waits N tower passes instead of sharing one. Text is unaffected, because
  text prefills still batch. A request whose own images overflow the region is still refused, with the
  same message. Measured on 8 cards: two 1280 x 800 requests posted at once read 2/2 with each answer
  tracking its own image, where they were two 400s; four read 4/4 in 9.2 s against 6.5 s for two, so
  a request after the first costs about 2.7 s.
- **Known gap: a text request answered beside an image request can come back garbled.** The image
  answer is right and the text answer names the image's own content — with HTTP 200, so nothing
  reports it. A text request held back 0.4 s behind an image request fails 12/12 trials; text alone
  and text with text are clean. A decode step that carries a media row beside a text row is the
  trigger, and that shape predates the change above; measuring it is what found it. No workaround is
  safe short of not sending the two kinds together.

- **`sweep.py --url` measures a server that already runs and starts none.** The sweep started its own
  server for each configuration, so it could not measure a deployment that carries settings the
  configurations do not: the DeepSeek-V4.1-Flash vision tower, a `--decode-share` value, or the draft
  tokens that the deployment chose. `--url` names that server and starts none. The mode measures one
  configuration, named by `--only`, and reads the model id, the context and the sampling defaults from
  `GET /v1/models`, so a short context reports the cells it cannot hold in place of failing them.
  `--tokenizer` names the tokenizer when the checkpoint is not on the same host as the sweep, and
  `--preset` names the preset of a server that no configuration matches. A sweep at `--url` also
  prints its tables at the end, as `--report` does. `--gpqa` still starts a server of its own.

- **DeepSeek-V4.1-Flash advertises the model's own 1,048,576-token context on 8 cards, and 524,288 on
  4.** `deepseek_v41-gaudi2` had `context_length` 262,144, which was a choice and not the model's
  limit: its checkpoint declares `max_position_embeddings` 1,048,576, and the YaRN scaling the runner
  already applies (factor 16 over 65,536) covers it. `GET /v1/models` reports the engine's context, so
  the preset is what the server advertises, and nothing else caps a context. A longer context is not
  free: `kmax` grows with it, and with it the context term of `text_workspace_reserve`, the
  index-selection workspaces, and the `ix_score` and `cand_bmax` step buffers. Measured on the serving
  host with a probe that charges the card the way a boot does, the 8-card build keeps 10,549 MiB and
  cuts 12,087 slabs (32.5 GiB a card, from 17,005 and 45.7), which holds 17 sequences of 1,048,576
  tokens. The tp4 preset moves to 524,288 tokens and a batch of 10. **At that context 4 cards keeps
  2,367 slabs and one sequence takes 345 of them, so 6 run at full length at once where 10 need
  3,444**: its pool is 3.1M tokens, not the 5.5M it gives at 262,144, because the reserve's context
  term grows with the context and takes what the arena had. The server states that at boot (`KV pool:
  holds 6 of 10 sequences at 524,288 tokens`, a warning) and queues the rest rather than failing.
  425,984 tokens is the longest 4-card context whose 10 all fit. Typhon's `serve.sh` no longer passes
  `-c 262144`, which overrode the preset, and takes `-np 10` for a 4-rank start and 8 otherwise. Its
  new `serve-tp4.sh` starts that build: the same port, weights, recipe cache and `serve-stop.sh`, with
  `WRIGHT_RANKS=4` exported so the detached re-exec and an inherited value both keep 4 cards.
  **No boot has run either preset yet**, and no run has measured whether a step is slower at the longer
  `kmax`: the index score launches scale with it, so time the 8-card deployment that serves today
  before and after.

- **A tool name the model invented never reaches the client, and never comes back as an example.** The
  session above showed a second-order effect: the model merged a parameter tag into an invoke tag and
  wrote `invoke name="command" string="true"`, the parser copied `command" string="true` into the call
  name, and the next request rendered that call back into the prompt as
  `<｜DSML｜ invoke name="command" string="true">` — the exact broken shape. The model then repeated it at
  19:04:02, 19:04:25 and 19:04:29. A name must now be writable in the tag: letters, digits, `_`, `-`,
  `.` or `:`, and not empty. Anything else ends the block before the call is announced, so the parse
  warning names the name and the client sees no call. The renderer writes a name or parameter key
  that holds any other character with `_` in place of that character, so a previous call can never
  break the tag it is written into; the official renderer writes the raw text and produces a tag no
  parser can read back, which is the one place this deliberately leaves the oracle. The fuzz prompt
  comparison is unaffected because its adapter renames parameter keys to `arg_N`.

- **The DeepSeek DSML parser accepts the tool markup the model actually writes.** A served request
  died with `DeepSeek emitted malformed DSML tool markup` and a 500 whenever the model deviated from
  the one spelling the grammar allowed. The official DeepSeek parser, the package this repository
  already uses as its oracle, accepts all four of these, and vLLM served them without a fault:
  a delimiter spelled as ordinary text, no space after it (`<｜DSML｜parameter`), a capitalised
  `string` attribute (`string="True"`), and a space before a tag's closing bracket
  (`string="true" >`). 32 of 1,903 chat requests on Typhon failed this way, at 18 to 30 generated
  tokens, so the client lost an otherwise good answer. Inside a tool block the parser now matches
  every delimiter by its spelling, takes an optional space after it, reads the `string` attribute
  without regard to case, and allows whitespace before the parameter tag's `>`. The block opener
  still needs a real control token, so ordinary text that prints the syntax stays content. The
  error now names the pending bytes, which is what the next failure needs. `scripts/check_dsml.py`
  asks a served model for the spaced tag: it fails against the old parser and passes against this
  one.

- **A tool call the model breaks no longer costs the whole answer.** The entry above removed the four
  spelling deviations, but a model can also drop a tag: on 2026-11-30 a 76-message request wrote
  `<｜DSML｜ calls>`, then the shell command `bd blocked …` with no `<｜DSML｜ invoke>` tag at all, and
  the parser failed the turn with `malformed DSML tool markup near "bd"`, four times in a row. The
  official parser never fails there: it ends the block and keeps what it parsed. DeepSeek's grammar
  now does the same. The open call keeps the parameters it already had, its arguments are closed so
  they stay valid JSON (a value inside a string is closed too), the unreadable bytes are dropped, and
  the rest of the turn is ignored, so the client gets a normal `stop` and the parser logs one warning
  that names what it dropped. Text after a complete calls block is dropped the same way, which the
  oracle also does. A turn that ends inside a tool block closes it instead of failing; ending inside
  reasoning is still an error, because nothing of the answer exists yet. `scripts/check_dsml.py`
  gained an `abandoned` case that shows the model a tagless call and must see no parser failure over
  twelve samples; it failed on the first sample before this change.

  **A second session showed that "valid JSON" was not yet true.** On 18:10 the model opened
  `<｜DSML｜ parameter name="command" string="false">`, wrote no value, and ended the turn, so the
  parser closed `{"command": }` — closed, but not JSON — and pi answered `Invalid arguments … not
  valid JSON`, which sent the model into a loop of empty `cd …; true` calls until the user aborted.
  A non-string value is now held until its tag closes, so an interrupted member never reaches the
  client: its key is written with its value, a value that does not parse is written as `null`, and
  a member whose tag never closed is not written at all. String arguments still stream as they
  arrive. The same `null` closes an open non-string tag at the end of a turn. The observable change
  for clients is that a non-string argument arrives when its tag closes rather than token by token,
  and that every `tool_calls[].function.arguments` string now parses as JSON, which the unit tests
  and `scripts/check_dsml.py` assert.

- **DeepSeek-V4.1-Flash keeps room for what its recipe LOADS take, not only the workspace.** The entry
  below said 4 cards "should serve" after its measured term. The boot went further than any build had
  got: it built its arena at 3,966 slabs, then died in
  `load recipe ds41_ffn_paged_T1024: synDeviceMalloc(g_dev, size, 0, 0, &c->ws) failed: status=26
  (Generic failure)`. The arena and the workspace come from one pool, and the held-back memory has to
  hold four things after `attach` cuts that arena: the step table buffer (`attach`'s `self.table`,
  41.8 MiB, the same at 4 and 8 ranks), the vision tower's buffers (already a term, 245.2 MiB), what
  each recipe's load mallocs, and one workspace. The reserve counted the second and the fourth. The
  loads' data is the whole build's load cost less the largest workspace they asked for, measured on a
  200-slab arena so the arena is out of the way (`/tmp/preflight.py <ranks> 23.0`): 4,283.8 - 3,433.9
  = 849.9 MiB at 4 ranks, 3,231.1 - 2,381.2 = 849.9 MiB at 8. It is a property of the recipe set, so
  `RECIPE_DATA_RESERVE` states it flat, and the term it joins adds the step table through
  `_step_table_bytes`, which `attach` now mallocs by the same figure. The whole term is 0 until the
  preflight records an ask, so a build that measured nothing keeps the figure the floor and the context
  give, byte for byte, and `_check_vision_reserve` — which runs before any recipe is compiled — is
  unaffected.

  **4 ranks: 3,434 + 42 + 850 = 4,326 MiB held back** (was 3,434), over the 3,392 MiB context term, so
  the arena gives up 892 MiB — 319 slabs of the 2.80 MiB each. In one and the same probe run, the same
  free memory with the ask alone as the term cuts 3,914 slabs and this cuts 3,595, and
  `FITS: 3,595 slabs, 335 recipes, 854.5 MiB free at the end`.
  **8 ranks: 2,381 + 42 + 850 = 3,273 MiB**, under the context term, so **8 cards cost nothing**.

  **Both card counts now boot and serve on Typhon** (`WRIGHT_RANKS=4 ./serve.sh`, then the 8-card
  `serve.sh`, cold recipe caches, 2026-11-29). 4 cards: `ds41 rank 0/4: recipes ask a 3,434 MiB
  workspace, so 4,326 MiB is kept out of the cache`, then `cache 3647 slabs, 9.8 GiB per card`, `holds
  8 of 8 sequences at 262,144 tokens`, `ready after 36 min 37 s` — the 3,647 the probe predicted, 319
  slabs fewer than the 3,966 the same build cut without the term. 8 cards: `recipes ask a 2,381 MiB
  workspace, so 3,392 MiB is kept out of the cache` — the term loses the `max` there — and
  `cache 17005 slabs, 45.7 GiB per card`, unchanged, `holds 8 of 8 sequences at 262,144 tokens`, ready
  after 31 min 57 s. Both answered a chat completion, and `scripts/check_server.py` passed 7 and failed
  0 against 4 cards. 2 cards still refuses before the loader, on the weights: 143 GiB per card against
  95 free. Nothing here measures throughput, so 4 cards is not yet a cheaper serving unit.
  Keep `RECIPE_DATA_RESERVE` at or below ~970 MiB or 8 ranks start paying for it. That 15.9 MiB is the
  finding of this work and not its subject: an 8-card build ends its recipe loads with 15.9 MiB free of
  a 95 GiB card, so it has no margin of the kind this adds, and the next graph that grows its recipe
  data there will fail at the load rather than at the arena. `WORKSPACE_RESERVE` is unchanged, and so is
  the 8-card path. Supersedes the 4-card verdict below. Tested by
  `tests/test_ds41_recipe_workspace_reserve.py`, no card: both card counts' figures, the recorded-zero
  build, and a check that refuses a `RECIPE_DATA_RESERVE` wide enough to reach 8 ranks.

- **DeepSeek-V4.1-Flash keeps room in its cache arena for what its recipes actually ask.**
  `text_workspace_reserve` had two terms — a 3 GiB floor and one that grows with the context — and
  neither contains the rank count, so the same 3,392 MiB was kept back at 8 cards and at 4. The
  memory a build needs does move with the card count. Measured over all 301 recipes of this
  checkpoint at 262,144 tokens: 8 ranks ask 2,381 MiB at most
  (`index_select_T2048_user_pf576`), and 4 ranks ask 3,434 MiB (`ds41_ffn_paged_T1024`) — 42 MiB
  over what was kept, which is why a 4-card start was refused in 18 seconds. The reserve now takes
  a third term: the largest workspace this build's recipes asked for while
  `_check_recipe_workspace` compiled them. It measures rather than predicts, because Synapse
  decides the ask while it compiles and no product of the shapes gives it — the candidate form
  `2 x 384 experts x (expert width / ranks) x T` says 432 MiB where 4 ranks ask 3,434, and doubling
  the width moves the ask 9x at T=1024 and not at all at T=2048. At 8 ranks the term loses the
  `max` by 1,011 MiB, so **8 cards cost nothing**: the context term still decides 3,392 MiB and the
  arena keeps all 17,005 slabs. At 4 ranks it wins, and the arena gives up 42 MiB — 15 of its 3,981
  slabs. `WORKSPACE_RESERVE` is unchanged: it applies to every build, and 4 GiB would take about 256
  slabs from 8-card DeepSeek for memory its recipes never ask for. That check now measures and no
  longer refuses — its own ask is inside the room it would have measured against — and
  `_check_recipe_reserve` remains the refusal once every recipe is compiled, so a family the
  preflight cannot compile before the arena exists (an arena-dependent graph) is still caught. Rank
  0 logs the ask and what the reserve keeps, before the weights upload. Supersedes the 4-card verdict
  below, and its 2,325 MiB figure for 8 ranks, which an earlier probe reported. Tested by
  `tests/test_ds41_recipe_workspace_reserve.py`, no card: the two measurements, the 8-card reserve
  unchanged at 3,392 MiB, the ask recorded before the workspace is given back and on the path that
  raises.

- **DeepSeek-V4.1-Flash now refuses a card count its recipes cannot fit, in seconds, with both
  numbers.** A start on 4 cards ran 35 minutes, built its cache arena, and died in
  `compile ds41_ffn_paged_T1024: synDeviceMalloc failed: status=26`, naming neither the size it
  wanted nor the room that was left. The arena and a recipe's workspace come from one device pool,
  and the arena is sized from the free memory less `workspace_reserve`, so a workspace larger than
  the reserve can only fail like that. Measured over all 301 recipes of a build: 8 ranks ask at
  most 2,325 MiB, inside the 3,392 MiB the reserve leaves for workspaces, and 4 ranks ask 3,434
  MiB, 42 over. Halving the ranks doubles each rank's share of an expert's width, and that one
  recipe's workspace went from 381 to 3,434 MiB with it. The room did not move:
  `workspace_reserve` grows with the context and never with the rank count. `deploy/models.py`'s new
  `deepseek_v41-gaudi2-tp4` preset and `--ranks 4` reached that verdict in 18 seconds instead of
  35 minutes, before the weights upload — superseded by the entry above, which lets that build boot
  instead. `runtime.cpp` gained `rg_workspace_release`, which gives
  the measured workspace back so the arena keeps its memory: 8 cards still get 17,005 slabs.
  Measured against `text_workspace_reserve`, the reserve before the vision tower's buffers, which
  share it (story 18). Tested by `tests/test_ds41_recipe_workspace_reserve.py`, no card.

- **`--ranks 4` now picks the 4-card preset for a DeepSeek-V4.1 checkpoint.** `choose_preset` knew
  that mapping for GLM-5.3-Flash only, so 4 ranks selected the 8-card preset. It reads a table of
  the presets that serve the same weights 4 ways.

- **The start-up fit check no longer charges a card for the Engram tables.**
  `checkpoint_weight_bytes` summed every safetensors file, tables included, so
  `serving._startup_problem` asked for 119 GiB per card at 4 ranks against 95 free and refused a
  layout the cards hold. The tables are converted straight into host stores by `_load_table`,
  whichever way the `engram` setting goes, so 189 of the checkpoint's 475 GiB never reach a card.
  The new `checkpoint_device_weight_bytes` subtracts them; 4 ranks now report 72 GiB per card.

- **A checkpoint read of more than 16 MiB is read by several threads at once.** `Safetensors._pread`
  was a serial `os.preadv` loop: one request in flight, then the whole round trip waited for. A
  quiet host answered one such reader at 231 MiB/s and eight at 339, so a rank spent the seconds it
  spent converting at the low rate. A large range is now cut into 16 MiB pieces read through a pool
  of eight, kept apart from `convert.POOL` because the conversions call these reads from inside
  their own workers and a nested task there can wait on a worker that never frees. Ranges under one
  piece keep the single `preadv`, which is most of a layer's tensors. **No load has measured the
  gain yet.** Expect little of it: eight ranks loading already reach about the eight-reader figure
  between them, so this fills only the gaps where a rank converts instead of reading.

- **`scripts/sync-typhon.sh` publishes any branch.** `--branch NAME` names the branch to publish
  rather than the one this checkout sits on, and `--deploy DIR` names another deployment root. The
  script now points the published branch at the commit and makes `HEAD` name it *before* it moves
  the tree: `git reset --hard` moves the ref `HEAD` points at, so publishing one branch into a
  checkout that sat on another rewrote that other branch's ref on the server, and the next
  `--report` for it measured drift against the wrong tree. Arguments now work in any order, a
  branch that exists only on the fork is read from the fork, and `--help` no longer needs its line
  numbers kept current. Tested by `tests/test_sync_typhon_script.py`, 12 tests, no card.

- **DeepSeek-V4.1-Flash keeps its Engram tables in system RAM, not on the cards.** Each rank
  converts its contiguous eighth of each Engram layer once, at load, into a 260-byte-per-row record
  (the 256 FP8 bytes then the f32 row scale) in an anonymous `mmap`, and no `eg_table` or `eg_rs`
  device allocation happens any more. The gather kernel now reads the step's staging buffer by the
  position of a row in it (`t * J + j`) instead of looking up a global table row (`idx - row0`), so
  the graph takes a `(256, J*T)` FP8 buffer and its `(J*T,)` scales, and the recipe is
  `engram_gather_T<T>` rather than one per rank shard and hash mode. The step programs bind that
  staging buffer, the host fill that writes it exists (`ds41::stage_engram`), and the step program
  now uploads it: each Engram layer's section emits two `Op::Upload` calls from the pinned copy, the
  `J * T` FP8 rows into `eg_table` and then their `J * T` f32 scales into `eg_rs`, both before the
  gather's launch, with the layer's event recorded after them. The native executor fills the copy,
  waits for that event before the next fill of it, and raises if a shape that hashes its Engram ids
  on the host has no staging. A prefill chunk stages its rows and is correct, and so does a decode step
  now that every step hashes on the host (below). **The card check of the upload has not run** (no Gaudi
  card on the machine where it was written), so serving this model is still untested end to end: see
  `goals/engram-host-offload/PLAN.md` steps 4 and 5.
  - The fill is `ds41::stage_engram`: a step's `J * T` rows copied from the rank's 260-byte-record host
    shard, zeros for every row outside it. Row `t * J + j` is column `t`'s head `j`, which is the same flat
    order the host hash writes into `Table.engram_ids`, so a layer's ids are taken from that vector
    and are not computed twice or reordered. A store whose byte count disagrees with its stated row count,
    a staging buffer of the wrong size, a count of stores, shards and buffers that disagree, and two
    destinations that overlap (the plan's one-table-pair-per-layer rule) are all refused with an error.
  - The pinned copies are double buffered with one event per (shape, layer), following the table image's
    `Images`: `256`-byte-rounded `J * T * 260`-byte strides, `2 * stride` bytes each. A step's two uploads
    read the half its table image's own upload reads (`R_IMAGE`), so one register names one copy of both.
    A fill waits on the layer's event before writing a copy and the step program records it after the
    uploads, which is enough because a step's fill and the queuing of its uploads happen in one call.
  - The staged copy is two contiguous regions, the FP8 rows first and then the f32 scales, and not one
    record stride: `rg_h2d_async` is a single `synMemCopyAsync` of a contiguous range, so it cannot
    gather, while the card's two tensors are not interleaved. `ds41::engram_uploads` is the one
    definition of the two runs, they tile the copy exactly, and their total is still `J * T * 260`
    bytes. The gather kernel is unchanged.
  - The embedding is unchanged: `eg_emb` keeps its `(256 * J, T)` shape, so the rank all-reduce and
    everything after the gather cannot tell the difference. A row outside this rank's shard is still
    zero, which the host writes while it fills the staging buffer, so the sum over the ranks is still
    the full lookup.
- **DeepSeek-V4.1-Flash hashes its Engram ids on the host for every step, and never overlaps its decode
  steps.** The device hash retired: `kernels/eg_hash.c`, `hashed()`, `_hash_tables()`, `eg_vocab`, the
  `eg_xh` / `eg_xl` step tables and the `engram_hash_tables` / `split64` weight helpers are deleted, and so
  are their registration (the kernel listing is a glob over `kernels/*.c`), the Rust step tables' device-hash
  entry, and the kernel's card test. Every shape with Engram layers now lays out an `eg.<layer>` id table, so
  `Tables.engram_ids` is non-empty for a decode shape and the staging fill runs for it; before this, a decode
  step staged nothing, its two uploads moved zeros, and the gather contributed nothing.
  - **Overlap is off for this model with no flag.** `Ds41Executor::enqueue_call`'s `sync` decision gained
    a last term, `|| NO_OVERLAP`, with `NO_OVERLAP` a `true` constant, so every call takes the synchronous
    branch (`forward_native`). `--no-overlap` would have been a launch flag somebody can turn
    back on, and an overlapped step is a continuation, which fills no tokens: its Engram tables would be the
    previous step's ids against its own rows. The decode throughput this costs is **not measured here**;
    `goals/engram-host-offload/PLAN.md` step 6 measures it on a card.
  - A decode step's ids are the same host hash a prefill chunk's are, and a step with several columns per
    row takes each later column's predecessors from the step's own tokens (`tokens[column + j]`). A fill of a
    step that carries host ids and no tokens is now an error, so no path stages zeros silently:
    `forward_native` always passes the plan's `token_ids`, and the DSpark verify path is the one caller that
    fills positions with no tokens, staging nothing.
  - **The card check has not run** (no Gaudi card, no Synapse SDK, no `tpc-clang` on the machine where this
    was written): `models/gaudi/tests/test_ds41_engram_upload.py` now also drives a `T = 1` decode step's two
    uploads and compares the gather against the pre-change `idx - row0` lookup. `crates/resin-py` does not
    compile on macOS, so `gaudi.rs`, `gaudi_ds41.rs` and `native.py` are uncompiled here.
- **DeepSeek-V4.1-Flash's freed card memory is now recorded as KV cache capacity.** The Engram tables
  moved to system RAM, so each card has 23.25 GiB more for the cache. That is 9122 more slabs of the
  shipped preset and 11,676,160 more tokens of history for one sequence; with DSpark on, 8511 slabs and
  13,072,896 tokens. The arithmetic is the pool's own (`CacheGeometry` in `deepseek_v41/cache.py`, then
  `tokens_held` in `deploy/serving.py`), and it reproduces the 13,178,880 tokens that the DSpark-3 build
  logged on 2026-11-15. The README's DeepSeek-V4.1-Flash section has the derivation and
  `README.md`'s TODO no longer calls the offload unstarted: it keeps only the 4-card goal, where the
  other weights are 71.6 GiB a card against 35.8 GiB on 8. `docs/install.md` now states the host memory
  the tables take (186 GiB over 8 ranks). **No card has measured this**: the arena's real growth per card
  is a card check, and `goals/engram-host-offload/PLAN.md` step 7 records what a Gaudi host must run.
  The same step's accounting also shows that a decode shape's Engram step tables got 235,712 bytes
  smaller, which the plan did not expect.
- **Wright now needs Python 3.13 or later.** `requires-python` was `>=3.11`, but `uv` picked the
  interpreter itself and every supported path landed on 3.13 except a card host whose system Python
  was 3.12 — Ubuntu 24.04, which `docs/install.md` recommends. On 3.11 and 3.12,
  `dataclasses.replace` raises `ValueError` for a field declared `init=False` where 3.13 and later
  raise `TypeError` (verified on 3.12, 3.13, 3.14, 3.15 and 3.16), and `BatchView` is built that way.
  `uv` fetches its own interpreter when the host has none that fits, and a checkout's existing `.venv`
  is rebuilt on a newer one by the next `uv sync` (measured: a card host's 3.12 venv became 3.15.2,
  with the locked packages reinstalled). Nothing needs deleting first. `deploy/systemd/wright.service`
  and the serve scripts run `.venv/bin/wright` directly, so they take the new interpreter with the
  rebuild and no change.
- **Fixed: a request whose images overflow one step's aligner region is now refused.** The region
  holds 1024 rows, and a request's images stack into it. Before, the server served the overflow
  with HTTP 200 and wrong content, because the rows past the region read an earlier image. Now the
  server refuses it at admission with HTTP 400 and `invalid_request_error`, before any card work,
  and the message names the rows the request needs and the limit. One image always fits, and the
  room for several images comes from their grids: 6 images of 100 x 100, 4 of 672 x 672, 1 of
  1280 x 800 (docs/vision-examples.md#how-many-images-one-request-can-carry,
  goals/vision-tower/17-refuse-a-request-past-the-aligner-region.md).
- **The vision buffers are counted in the KV reserve.** A vision build's `workspace_reserve` now
  carries the tower's device buffers — 257,081,344 bytes (245.17 MiB) per rank at 1024 aligner rows,
  204,800 more per added row — so a vision build serves about that much less KV cache, and the
  reserve states the figure. It is computed from the buffers the tower allocates, so it cannot drift
  from them. A region whose cost passes the memory the workspaces hold back is refused at start-up
  with a `MemoryError` naming both figures, before the weight upload rather than 20 minutes into it
  with a malloc error. A step's images are now checked against the region as a sum over every
  request of the step, which is what the region holds, so a step that overflows it together fails
  its own requests instead of merging an earlier image's rows. The check runs on the step that
  introduces the images — a prefill step, on both calls the engine can make — and never on a decode
  step, so the earlier turns of a conversation keep answering. That turns a wrong answer into a
  refusal for a request whose images need more than 1024 rows — the second 1280 x 800 image of a
  conversation, for two — and a request that fits is unchanged
  (goals/vision-tower/18-vision-memory-is-not-in-the-reserve.md).
- **Fixed: image requests the server runs together each answer from their own image.** The aligner
  region is bounded per step, and a step can carry several requests. Two one-image requests posted at
  the same instant land in one step, and both answers used to describe one of the two images — with
  HTTP 200, so nothing reported it. The cause was the step's media table: a prefill step runs its
  rows one at a time and gave each row's fill the whole step's image list, so a row that starts
  where another row starts merged that row's image. Each image now carries the step row that holds
  it, and a row's fill lists its own images alone, so concurrent image requests no longer need
  sending one at a time. Images inside one request, and images across the turns of one conversation,
  were never affected. The fix is checked without a card; the card measurement of it is open. The
  same per-step sum still makes two 1280 x 800 screenshots in flight together a 400 ("the step's
  images need 1240 aligner rows") that neither one alone would be — that is the region's size, not
  this defect. Measured on 8 cards and diagnosed and fixed without a card, in
  goals/vision-tower/reports/step-batch-image-cross-talk.md
  (goals/vision-tower/19-two-image-requests-in-one-step-answer-one-image.md).
- **DeepSeek-V4.1-Flash answers a question about one image.** The Gaudi runner runs the checkpoint's
  vision tower (the 32-block ViT and the 3 x 3 aligner) on the cards, and the embedding graph merges
  the aligner's rows into the prompt. The `deepseek_v41-gaudi2` preset now accepts images, and one
  `/v1/chat/completions` request can carry one image with its question.
- **DeepSeek-V4.1-Flash answers a question about several images in one request.** Each image of a
  request gets its own aligner rows, and the answers stay distinct in prompt order, across turns,
  and across a prefill chunk boundary (goals/vision-tower/04-several-images-in-one-request.md).
- **Image work shows up in the metrics.** `/metrics` now carries
  `resin:vision_images_total` and `resin:vision_seconds_total`, one series per rank. A
  tower pass adds its image and its seconds; a text-only request leaves both counters
  equal (goals/vision-tower/11-image-work-in-metrics.md).
- **A repeated image reuses its earlier vision work.** DeepSeek-V4.1's tower keeps each image's
  aligner rows in a cache of the last eight images per rank (160 MiB), keyed by the image's content
  digest. A repeat of a cached image copies those rows on the device instead of running the 32-block
  tower: `/metrics` shows `resin:vision_cache_hits_total` advance while `resin:vision_images_total`
  and `resin:vision_seconds_total` stay put. A repeat costs about 0.01 s of device time instead of
  0.22 s, and a repeated request answers in 0.6 s (goals/vision-tower/07-repeat-an-image-without-repeat-work.md).
  A re-measure on the drafts-5 server confirms the counter on every repeat path, including a
  byte-identical repeat of the whole request: each added one hit per rank with no tower launch
  (goals/vision-tower/reports/counter-gap-1120.md).
- **One bad request no longer ends a local server.** A runner that refuses a plan it already
  accepted (a text-only build asked for an image) now fails only that step's requests with a 400
  naming the refusal, and the server keeps listening: an in-flight client finishes and later
  requests succeed. The refusal travels as the request IDs the Engine put back, not as a new error
  kind, and the client is told it is the client's own error (`invalid_request_error`) because no
  rank ran the request. A failure that does poison the Engine still stops the server and still ends
  its clients with a 500, with a log line that says which happened.
  This covers a server that runs one local engine per model; the 8-card attention-DP layout is the
  next bullet (goals/vision-tower/14-post-accept-runner-error-kills-server.md).
- **A refused step ends only its own requests on the 8-card layout too.** `wright -np 8` runs its
  steps through the coordinated `DistributedEngine`, where a step failure used to be one
  collective verdict: `_close` raised on every rank, every client got a terminal error, and the
  listener stopped. The step gates of both step transports now vote what the failure was. Each
  rank reports its failure, whether it ran any of the step's rows, and whether its own runner said
  it may have changed state; when every rank of the step declined the plan with a `ValueError` or
  `NotImplementedError` and no rank cast a fault (the class rule the native rank gate already
  used), the step isolates — each rank's Engine restores its own cohort, the requests of the
  refused batch get a 400 that names the refusal, the ranks stay in step, and the server keeps
  listening for everyone else. A step that only some ranks refused, a device fault, and any
  post-accept failure still close the group on every rank, as before, and still end their
  clients with a 500 (`resin/backend/step_transport.py::all_ranks_refused`,
  `goals/vision-tower/15-refusal-ends-the-8-card-server.md`).
- **Published image examples.** `docs/vision-examples.md` publishes three example images with the
  exact request for each and the answer the pinned DeepSeek-V4.1-Flash vision build gave, plus a
  two-image request whose answer names both images. A developer can run them against a server and
  compare (goals/vision-tower/12-published-image-examples.md).
- **Bad start-up settings are refused before the weights.** A server that would abort after its
  21 minute weight load now refuses at its checks, with no card claimed: a `--ctx-size` above the
  context the preset pins (its step tables and index rows are built for that size), a flag
  combination the preset's runner rejects, a `--draft-tokens` beyond what the checkpoint's own
  DSpark block supports, and, in DeepSeek-V4.1's model, a step table a build forgets to bind —
  the class of the `unbound vit.vmeta` abort. Each message names the flag, the preset's value and
  the value given (goals/vision-tower/13-vision-with-drafting-on.md). A refusal is proved live on
  typhon: `-c 300000` and `--spec-draft-n-max 9` each exit 2 before the weight load
  (goals/vision-tower/evidence/card-session-1120/preflight/).
- **The DeepSeek-V4.1 preset now pins a 262,144-token context.** The start-up context check
  compares `--context-length` to the preset's own value, and the `ds4.1` serve scripts on typhon
  run `-c 262144`; the preset now matches, so those scripts keep working with the check in
  place (`goals/vision-tower/reports/preset-262k.md`).
- `scripts/purge-typhon-deploy.sh` renames aside every cache a test deploy on the Gaudi host can
  replay, so a boot provably compiles everything instead of loading old recipes.
- **A benchmark shows what prompt processing costs the streams that decode.**
  `scripts/mixed_load_bench.py` attaches to a running server and measures three things: prefill at
  one request, decode at four requests, and the decode rate of two long streams while one and then
  two large prompts prefill. One sampler records the rate each interval for the whole mixed
  section, so the windows during prompt processing are part of the result rather than a gap. The
  report groups the samples into five second windows and gives the decode rate before, during and
  after each prompt.

## 0.3.0 (2026-11-16)

The rates are tok/s. "1 stream" is one request at a time.

### License

- **AGPL-3.0-only, or a commercial license from the author.** This includes the TPC-C kernels, which were
  PolyForm Noncommercial 1.0.0. v0.1.0 and v0.2.0 keep their licenses. Refer to [License](README.md#license)
  and [`COMMERCIAL.md`](COMMERCIAL.md).

### Upgrade notes

- **Mistral-Large-4 moves to In Testing.** Wright 0.3.0 does not test it again. The next tests will use a
  checkpoint with MXFP4 experts.
- **The first start rebuilds all kernels and graph recipes, one time.**
- **A Gaudi error in a step stops the engine.** Before, the engine tried the step again.

### Qwen3.8-Flash-Next

- **New: early support for Qwen3.8-Flash-Next** (FP8 safetensors, 4 cards, 🔴 Bleeding Edge). It is text only,
  contexts go up to 2,048 tokens, and the server does not score prompt logprobs. It has no server check or
  throughput sweep yet.

### Qwen3.8-27B and Qwen3.5

- **A native executor runs every step.** Long contexts gain the most. Each value is one card, prose and code
  alike:
  - Qwen3.8-27B: prefill 32K 3,662 → 4,302, 128K 1,814 → 2,526 (+39%). Decode with no drafts: 32K x4 117 → 156,
    32K x8 176 → 219, 128K x1 31 → 41, 128K x4 51 → 76 (+49%). 2K and 8K: no change to +9%.
  - Qwen3.8-27B with drafts, code: MTP-2 32K x4 190 → 279, 128K x4 97 → 145. DFlash 2 32K x4 264 → 321,
    128K x4 161 → 219. DSpine 32K x8 324 → 387, 128K x1 164 → 203. With MTP-2 on prose: 32K x8 200 → 277.
  - On prose with 4 to 32 requests, DFlash 2 decodes up to 16% slower than no drafts, and DSpine up to 5% slower.
    MTP-2 is the best choice for prose.
  - Qwen3.5 0.8B to 9B: prefill 128K +45 to +51%. Decode 128K x4 +46 to +53%, 32K x4 +25 to +32%.
    Qwen3.5-0.8B also decodes 16 to 21% faster at 2K and 8K.
- **New: an FP8 KV cache, `-ctk fp8 -ctv fp8`.** The default stays bf16. On one card, Qwen3.8-27B holds
  1,629,184 tokens of KV cache with FP8, against 836,608 with bf16 (+95%), so 8 sequences of 128K fit
  (90.6 tok/s). `-ctk fp8` alone gives +32%. The costs:
  - Decode with 4 or 8 sequences is 2 to 4% slower up to 32K. At 128K it is 1 to 2% faster. Prefill does not
    change.
  - The logprobs change a little. Against bf16, the top token is the same at 94 to 99% of the positions, and a
    greedy output can split from the bf16 output after a few tokens. FP8 keys cause almost all of the change.
- **Fixed: MTP-2 at 8 sequences could give different tokens from run to run.** The same fault could also change
  plain decode at 11 or more sequences past 2,048 tokens of context. The attention kernels now give the same
  result each time.

### Speculative decoding

- **New: the DSpine drafter for Qwen3.8-27B** (up to 15 draft tokens, `-md`). 1 stream: edits 63 → 237,
  JSON 64 → 185, code 64 → 139. Its fp8_inc copy prepares in 38 s, against 132 s for bf16.
- **New: the DFlash 2 drafter for Qwen3.8-27B** (up to 7 draft tokens). 1 stream: edits 63 → 226, JSON
  64 → 213, code 64 → 168.
- **New: the DFlash 2 drafter for GLM-5.3-Flash** (4 cards). 1 stream: edits 99 → 283, JSON 99 → 224, code
  99 → 217.
- **Qwen3.8-27B uses drafts only where they give more tokens** (`RESIN_QWEN_DRAFT_POLICY=auto`, the
  default). DFlash 2 at 32 requests: 419 → 628. At 16 requests: 389 → 491.
- **GLM-5.3-Flash selects drafts for each step**, from the acceptance of each sequence
  (`RESIN_GLM_DRAFT_POLICY=auto`, the default). DFlash 2: 16 code streams 210 → 364, 8 mixed streams
  141 → 306, 1 story stream 80 → 97. With MTP, 16 streams 310 → 630, because wide steps now decode plainly.
- **GLM-5.3-Flash tries drafts again sooner after a run of plain steps.** Before, a sequence could stay on
  plain steps after its text changed to text that the drafter predicts well. On 4 cards, sampled, at 2K and 8K
  context:
  - Code: MTP-3 with 1 stream 102 → 122 and 116 → 120, with 4 streams +4 to +7%. DFlash 2 with 1 stream
    92 → 115 and 92 → 118, with 4 streams 2 to 6% slower.
  - English: MTP-3 with 1 stream at 8K 82 → 100, with 4 streams at 8K 6% slower (221 → 208). DFlash 2 is 1 to
    4% slower.
  - With 8 streams and in prefill, there is no change.
- **Decode continuations cross KV blocks.** Qwen3.8-27B at 8 requests: +7 to +10% with DFlash 2, +4 to +7%
  with MTP-2.
- **Faster verify steps with a drafter.** The card accepts the drafts without a host wait: DFlash 2 +7% at
  1 request. A faster softmax in the Qwen3.8-27B verify and drafter blocks: +2 to +3% at 1 request, +4.5 to
  +6.5% at 8.
- The greedy output can change when the server changes between verify and plain steps.

### Batch size

- **Qwen3.8-27B, GLM-5.3-Flash and DeepSeek-V4.1-Flash batch up to 64 sequences** (16 or 32 before).
  Qwen3.8-27B at 8K context: 635 at 32 rows → 791 at 64 (+25%). On 8 cards at 2K context: GLM-5.3-Flash 613 at
  16 rows → 874 at 64, DeepSeek-V4.1-Flash 615 → 851.

### GLM-5.3-Flash

- **A native executor runs every step.** Rust fills the step tables (dense slots, indexer slots, the sparse
  block list, the KDA records and the pool tails), runs the step programs, samples on the card, and accepts
  the drafts. MTP passes, the commit of the accepted tokens, and the DFlash 2 drafter's injections and block
  steps are native too. Python runs only at startup. The output is the same as the Python steps, bit for bit:
  tokens, logprobs, prompt logprobs and accepted drafts, with no drafts, MTP-3 and DFlash-7.
- On 4 cards (`bench.py`, draft policy `always`), against the Python steps with Gloo, the median decode step.
  The drafts and their acceptance are the same in both:
  - No drafts: no change (the card limits these steps).
  - MTP-3, 1 stream: 2K context 22.2 → 19.6 ms (-12%), 8K 22.8 → 20.5 ms (-10%), 32K 23.9 → 22.3 ms (-7%).
    4 streams: -6 to -9%. A batch of 8 decodes with no drafts.
  - DFlash-7, 1 stream: 2K 28.7 → 26.7 ms (-7%), 8K 29.7 → 27.4 ms (-8%), 32K 31.4 → 28.8 ms (-8%).
    4 streams: -8%. 8 streams: 2K 178.8 → 167.3 ms (-6%), 32K 214.2 → 184.8 ms (-14%).
  - Prefill: 2K 0.582 → 0.572 s (+1.8%), 8K 2.076 → 2.050 s (+1.3%).
  - Prompt logprobs are native. An A/B scenario with two scored prompts: 10.4 s → 4.3 s.
  - The executor gives the gain with any step transport. MTP-3 at 1 stream and 2K context takes the same time
    with Gloo and with native ranks (19.44 and 19.48 ms).
- With the default draft policy (`auto`) on prose, the server uses drafts in fewer steps, so the gain is
  smaller. In tok/s against the Python steps, with the old probe rule in both (a probe after 32 or more plain
  steps, with a back-off): MTP-3 +1 to +6% at 1 stream and no change at 8 and 16 streams. DFlash-7 +1 to +6% at
  1 stream and +2 to +3% at 4 to 16 streams.
- **Fixed: with `--step-transport native`, the draft policy did not use its measured step times.** The first
  card selected drafts or plain steps from fixed estimates of the step times for the whole run. Now it selects
  with the step times that it measures, as with the other transports. In the throughput sweep, the rates with
  drafts changed by -16 to +27% with 1 or 2 requests (median 0%), and by at most 5% with 4 or more requests.
- **256K context on 8 cards.** With `--step-transport native` and `-c 262144`, a prompt of 262,143 tokens
  prefills in 187 s.
- **A layout of GLM-5.3-Flash and Qwen replicas runs no Python for a step.** GLM-5.3-Flash on 4 cards with a
  Qwen3.5-0.8B replica on each card, in a 60 s window of 4 GLM streams: 13.9 million Python calls → 56 (the
  template render and the parser of each request), and GLM 220 → 235 tok/s. A Qwen3.5-9B replica does not fit
  beside GLM-5.3-Flash on 4 cards (76.8 GiB of weights a card).
- The Python step code of GLM-5.3-Flash is removed. The CPU tests keep a reference of the Python table fill
  (`tests/glm_reference.py`), and the native fill must give the same bytes.

### DeepSeek-V4.1-Flash

- **A native executor runs every step.** Rust fills the tables, runs the launches, waits for the card, and
  accepts the DSpark drafts. Python runs only at startup. The output is the same as the Python steps that
  it replaces, bit for bit. On 8 cards (`bench.py`, DSpark-3), against the Python steps with Gloo:
  - 1 stream: 2K context 125 → 134, 8K 132 → 143, 32K 123 → 132, 128K 118 → 127 (+7 to +8%).
  - 4 and 8 streams: no change (the card limits these steps).
  - Prefill: 2K 6,927 → 7,164 tok/s (+3.4%), 8K 8,562 → 8,659 (+1.1%).
  - Prompt logprobs are native. An A/B scenario with two scored prompts: 10.7 s → 3.6 s.
- **A layout of DeepSeek-V4.1-Flash and Qwen replicas runs no Python for a step.** The card gate is native.
  The log line of each step, the metrics snapshot and the parent process's wait are native too. In a layout
  of DeepSeek on 8 cards and a Qwen3.5-9B replica on each card, the Python calls in a 93 s window went from
  376,000 to 200 (a once-a-second timer).
- **Bounded replay: prefill 1.4 times as fast at 2K context and 2.2 times at 120K.** Layers 20 to 39 compute
  only the last 256 prompt positions. This is an approximation of the full model. `RESIN_DS41_REPLAY=0`
  turns it off. The prefix cache works with it: a repeated 1,054-token prompt gets 768 cached tokens, and its
  time to first token decreases from 300 ms to 178 ms.
- **Faster decode.** 8 streams with DSpark: step 20.4–21.8 → 19.0 ms. 1 stream with DSpark: two changes cut
  5 to 6% of the step each.
- **Fixed: Engram could hash the wrong previous tokens.** With overlap on (the default), this happened when a
  request arrived, finished or was cancelled, and after each 2,048 tokens. Then each running sequence used wrong
  n-grams at its next 3 positions, and a later prefix-cache hit could restore wrong tokens. Now the context
  records each token at its position. On 8 cards, all the test scenarios give the same tokens and logprobs with
  overlap on and off.
- **Fixed: a long prompt could get a wrong first token beside a request with prompt logprobs.** When a prompt
  longer than one prefill chunk shared a step with a request that asked for prompt logprobs, its next chunk ran
  all the layers and read windows that its replayed chunks did not write. Now each prompt makes its own replay
  choice.
- **Fixed: with sampling and DSpark drafts, the tokens of one step used the same random number.** Thus they were
  not independent, and a seeded request's output depended on the scheduling. Now each token uses the random
  number of its position, as without drafts.

### Several models in one server

- **New: give `-m` more than once.** One server serves all the models on one port. `/v1/models` lists them,
  and the `model` field of a request selects one. Refer to [Serve several models](README.md#serve-several-models).
  - Several Qwen models on one card, with one KV cache.
  - Models on cards of their own. GLM-5.3-Flash on 4 cards and 4 Qwen3.8-27B replicas on the other 4 did
    not slow each other down.
  - Qwen replicas on the cards of DeepSeek-V4.1-Flash or GLM-5.3-Flash. The replicas use the card time that
    the first model does not use, and they share the KV cache of each card with it. DeepSeek-V4.1-Flash
    decodes 0.5% slower while 8 replicas are busy.
- **New flags:** `--share` (the weight of a model in the card time), `--kv-floor`, `-o latency|throughput`.
- **The flags after an `-m` apply to that model.** The flags before the first `-m` apply to all models.

### Multi-card models

- **Ranks exchange each step over Unix sockets** (`--step-transport`, `auto` by default). This replaces 7
  collectives a step. GLM-5.3-Flash on a busy host: +11% at 1 stream. DeepSeek-V4.1-Flash: +4% at 1 stream.
- **New: `--step-transport native`** (Qwen3.5/3.8, DeepSeek-V4.1-Flash and GLM-5.3-Flash). Rank 0's native
  executor sends each step, and its draft decision, to the other ranks. No rank runs Python or Gloo for a
  step. `auto` stays sockets.
- **A cold start on several cards leaves recipes that the next start can use.**

### Server

- **Prompts render beside the engine's loop.** Before, a request's template and tokenization ran between two
  steps. A 113K-token prompt held every running stream for about 200 ms.
- `--request-queue-capacity` now counts the requests that wait for their render. Up to 4 more can render at
  the same time.
- **New: `-f` / `--features` turns on optional features.** Each feature is off unless you name it, and
  `-f help` lists them. `-f oldqwen` runs Qwen3.5 and Qwen3.8 on the Python executor, on one card only. Without
  it, the native executor runs them. `-f skipvalidation` skips the check of the tensor bindings of each
  launch. Use it only with a build that you trust.
- **A request with no sampling fields takes the values in the checkpoint's `generation_config.json`.**
- **The log shows the life of each request at the `info` level:** cached tokens, prefill rate, time to first
  token, each decode or verify step and the finish. The headers and the body are at the `debug` level.
- **New: `"return_progress": true` streams the progress of a long prompt** on `/v1/chat/completions`, as in
  llama.cpp. Before the first token, the stream gets a `prompt_progress` chunk when the engine admits the
  request and after each prefill chunk: the prompt tokens, the cached tokens, the processed tokens and the
  time. The decode rate does not change. Refer to [Show the prompt progress](README.md#show-the-prompt-progress).
- **Startup shows progress for every model, rank and step.** The kernels and recipes steps show what they
  do and the time that is left. With several cards, a graph that another card compiled counts as compiled.
  The ready line gives the time of each step. `systemctl status wright` shows the step during the load.
- **Fixed: the ready line came before the server listened.** Now the server logs the "is ready at" line and
  tells systemd that it is ready only when it accepts connections. Before, a client that started at that
  line could get "connection refused".
- **A waiting request releases the prefix pages that it restored** before a batch waits or fails. Before,
  this could fail with a `MemoryError`.
- `bench.py --step-transport native` measures a multi-card model with native rank dispatch, also with
  `--accepted-drafts`. `bench.py` now shows the acceptance rate of native executors.
- **New: `bench.py --grid cross` measures the grid of the 0.3.0 tables with one load of the model:** contexts
  2K to 64K at 1 and 8 streams, and 1 to 64 streams at 4K and 64K. The prompts of a sequence share their
  tokens, so each context prefills only its new tokens. With DeepSeek-V4.1-Flash, `--draft-tokens 0,3`
  measures no drafts and DSpark in the same load. Each result also gives the host load and the steps that
  the host stalled. Refer to [The cross grid](docs/performance.md#the-cross-grid).
