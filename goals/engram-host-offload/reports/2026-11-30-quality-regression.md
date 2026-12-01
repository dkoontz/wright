# The offload changed the model's output, 2026-11-30

The Engram host offload shipped with its card checks passing, and it still moved the
model into repetition loops. This report records the A/B that found it and what the
existing checks missed.

## Symptom

Three Pi sessions against the vision build wrote degenerate tool calls while their
text prompts answered normally:

- `01a22da6` (18:10): bash commands carrying 5 to 31 repeats of
  `cd /Users/david/dev/omki/compiler 2>/dev/null; `, and empty calls.
- `01a22dd6` (19:02): a call named `command" string="true`, the model's merged invoke
  and parameter tags.
- `01a22e11` (20:07): **48** repeats of that `cd` clause in the first turn of a fresh
  session, then four empty calls.

The pattern grew across sessions: the model copies its own degenerate call out of the
transcript and lengthens it. That made it look like a model habit; it is not.

## What is not the cause

- **Parsing.** At `temperature 0` the served build answers identically on repeat (5 of
  5). The repeated command arrives as ordinary, well-formed DSML, and no parser warning
  is logged for that turn. The retried shapes are reproduced exactly by feeding the
  inferred token stream to the deployed parser.
- **The prompt.** Rendering the same request (system text, user text, 11 tools) with the
  old build's native recipe and the current one gives the same 16,130 token ids
  (`f9d2fca3daa69fef`). Pi generates that text; Wright moves it unchanged.
- **Sampling.** The loop is deterministic at `temperature 0`. Temperature changes the
  sample, not the presence of the fault.
- **The vision tower.** The probe below at `7dcfa10`, which has the tower, is clean.

## The A/B

One request: the first turn of `01a22e11` (16,105 prompt tokens, 11 tools), greedy,
`thinking_mode=chat`, the same 8 cards, the same preset and flags
(`-c 262144 -np 8 -b 2048 --spec-draft-n-max 3`).

| Commit | What it is | Answer |
|---|---|---|
| `953a08b` | Wright 0.3.0, pre-vision, pre-offload | `"I'll check the bead queue."`, 2 calls, 118 and 209 chars, 0 repeats |
| `7dcfa10` | vision tower, Engram tables still on the cards | identical to `953a08b` |
| `941a5b8` | Keep the Engram tables in system RAM | 1 call, 982 chars, **20 repeats** |
| `9b5e247` | branch tip | 1 call, 982 chars, 20 repeats |

The causal commit is `941a5b8`. Its parent `7dcfa10` is clean, so the vision tower and
everything else that came before it is not responsible.

Simple prompts (arithmetic, a haiku, a list) answer correctly on every build, and a
12.6k-token system prompt followed by "Say hello." answers correctly on `941a5b8` too.
The fault needs a prompt that sits near a degenerate attractor; the corruption only has
to be large enough to tip it there.

## What the existing checks cover, and what they missed

`PLAN.md` records "15 passed and 3 skipped across the store and card suites, and the
two-turn and long-decode requests answered correctly" on the offload branch. Both
statements are true and neither would catch this:

- The card tests compare the two staged uploads and the gather against the **pre-change
  lookup** of this rank's rows. They check the byte layout and the `t*J+j` index, not the
  whole model's output.
- `test_ds41_engram_upload.py` drives the two runs through the runtime's own
  `h2d_async`, because "a step program needs a whole runner to build". It says so in its
  docstring: what it does not prove is that `GaudiProgram.upload` emits the same two
  runs.
- No test compares the **host hash ids** with the retired device kernel `eg_hash.c`. The
  hash is now on the host, so a mismatch there changes which table rows the model reads
  and leaves every layout check green.
- The per-rank shard split is checked against itself: the host store's `(row0, rows)`
  against the store, not against the device table the kernel used to read.
- "Answered correctly" was judged by eye on two requests, not compared against the
  pre-offload build.

## Cause

The DSpark verify step is the only step that learns its tokens late: the target's tokens (the row's
anchor and the drafts) are written by the draft program, so they are filled by `fill_tokens` after the
drafts come back, not by `fill`. `fill_tokens` was taught to stage the Engram rows in `941a5b8`, but the
verify call site in `crates/resin-py/src/gaudi_ds41.rs` still passed `stage: None`. The verify shape's
pinned staging halves therefore stayed **zeros**, while its step program still ran the two `Op::Upload`s
and the gather. Every verify step computed its Engram layer as "no row in any rank's shard", so its
logits carried no Engram memory at all.

That matters because the verify step is what accepts drafts and emits the sampled tokens: the model's
answer is decided by a pass whose Engram bias was missing. Prefill and plain decode steps stage
correctly, which is why only speculative serving changed.

The pre-offload build hashed on the device from the same tokens: `fill_tokens` wrote the `older`-token
XORs into `eg_xh` / `eg_xl` and `eg_hash.c` hashed in-graph, so a verify step was correct for free. The
offload moved the hash to `fill` (`engram_ids`), and the verify path kept using the token fill that no
longer hashed anything.

## Evidence

One request (the beads first turn, 16,105 prompt tokens), greedy, same 8 cards, same build
(`4f1ecea`, the offload plus every later fix):

| Speculative decoding | Answer |
|---|---|
| `--spec-draft-n-max 3` | 1 call, 982 chars, 20 `cd` repeats |
| `--spec-draft-n-max 0` | `"I'll check the bead queue."`, 2 calls, 118 and 105 chars, 0 repeats |

Same binary, one flag. That pins the fault to the verify step, not to the prompt, the hash, the shard
split or the layout.

With `76ce878` (the offload plus the fix below), `--spec-draft-n-max 3` answers correctly again:
`"I'll check the bead queue."`, 2 calls, 118 and 209 chars, 0 repeats, over 336 verify steps in the
same boot.

## Fix

Pass the staging at the verify call site, with the same bookkeeping `fill_with` uses: wait for the
shape's previous upload, hand `fill_tokens` the copy's half (`k2`), and mark the side used. A unit test
(`fill_tokens_stages_the_rows_a_verify_step_reads`) stages a verify-shaped row (one row, four columns,
its history before it) and compares each staged record with the store record of its hash id.

## Where to look next

1. Re-run the two card checks on `9b5e247` to confirm they still pass on the current
   tree: `models/gaudi/tests/test_ds41_engram_upload.py` and
   `test_ds41_kernels.py::test_engram_gather_and_gate`.
2. Compare the host ids with the device kernel. `eg_hash.c` is in git history
   (`git show 7dcfa10:models/gaudi/resin_models_gaudi/kernels/eg_hash.c`): lane `l`
   computes `(A0[tok] ^ X_l) mod p_l + offset_l` with `A0[v] = compressed(v) * m0` and
   `X_l` the XOR of the older tokens' products. `engram_ids` in
   `crates/resin-gaudi/src/ds41/mod.rs` reads the same formula, so dump both for a fixed
   history and compare rather than reading them again.
3. Check the staged rows and the shard split for the same history, on the old device
   path and the host path.
4. Acceptance is the beads prompt (no repeats) plus `scripts/check_dsml.py`, on a boot of
   the fixed commit.

The suite should gain one check: a fixed prompt answered greedily, compared against the
pre-change build. Every layout check passed while the model's output had changed, and
that output is what the change is for.

## State on 2026-11-30, after the fix

- `ds41-four-cards` at `76ce878` serves on typhon: 8 cards, `-np 8 -b 2048`, `--spec-draft-n-max 3`,
  262,144 context, published by `scripts/sync-typhon.sh` and verified equal to the commit. The beads
  prompt answers correctly and `scripts/check_dsml.py` passes all three cases.
- The interim `probe-pre-offload` branch (`7dcfa10` plus the response-parser commits) is no longer
  needed; it is kept only as the clean comparison point.
- `~/inference/wright/ds4.1` (953a08b) is stopped.

The suite now has the check this step lacked, and none of it needs a card:

- `ds41::EngramStaging` is the guard's state, kept in the portable crate instead of the Python glue.
  `a_pass_whose_shape_staged_nothing_is_refused` drives it: a fresh copy passes, a second pass without
  a fill is refused with the message a boot showed, a fill handed `None` is refused, and a shape with
  no staging is unaffected.
- `a_token_fill_that_hashes_ids_must_stage_them` puts the invariant where the bug started: `fill_tokens`
  refuses tokens to hash, tables that carry the ids, and no copy to stage the rows in. The
  positions-only fill never reaches that check.
- `fill_tokens_stages_the_rows_a_verify_step_reads` stages a verify-shaped row and compares each staged
  record with its hash id's record in the store.

The guard fires in a real boot too. With the verify fill put back to `None` on purpose, the warm-up
step — which runs a verify step — refused with
`ValueError: the verify step of shape (4, false) has Engram staging but staged nothing`, and the boot
failed instead of serving. A regression of this kind now fails at startup.
