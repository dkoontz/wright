# A text request answers with the image's content when it shares a step with an image request

Post one image request and one text request at the same time. The image answer is correct.
The text answer comes back garbled, and **the image's own label appears inside it**, at
HTTP 200. Nothing refuses, and nothing logs an error.

| | |
|---|---|
| Status | Open. Cause not identified. |
| Found | 2026-11-28, on 8 Gaudi 2 cards, server `ds41-vision` on `typhon`, port 8083 |
| Scope | Any vision deployment that holds an image request and a text request in flight together |
| Class | Wrong answer with HTTP 200. Same class as the multi-image cross-talk defect fixed in `18dc2fe` |
| Witness | `scripts/probe_vision_mixed.py` |
| Effect | An app that sends a screenshot and a question at once gets a corrupt question answer |

## What a user sees

```
image status 200 answer '55'
text  status 200 answer '2, 3, 5, 55, 7, 11, 13,  171717,, 19, 23, 0, 23, 23, 23, 2319, 237\n, 0130 0, 0, 0, 0, 0, 0'
```

The text prompt asks for the first twenty prime numbers. The correct answer is
`2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71`. `55` is the
number printed on the other request's image.

The defect outlived every earlier vision check, because each of those put the image and the
text in the **same** request. This is the ordinary shape of a mixed app: one screenshot
request beside one question request.

## Reproduce it

```sh
uv run --no-sync python scripts/probe_vision_mixed.py http://HOST:8083/v1 \
    --trials 12 --stagger 0.4        # text held back 0.4 s: 12/12 corrupted
```

`--stagger 0.4` holds the text request back by 0.4 s, so the image finishes its prefill
first and the two requests overlap in a decode step only. Without the flag the two also
overlap in prefill, and the corruption rate drops to about 1 in 4. Both shapes fail. The
staggered one is the reliable witness.

The controls are the same probe with `--shape`. Each must stay clean:

```sh
uv run --no-sync python scripts/probe_vision_mixed.py http://HOST:8083/v1 --shape text
uv run --no-sync python scripts/probe_vision_mixed.py http://HOST:8083/v1 --shape text-text
uv run --no-sync python scripts/probe_vision_mixed.py http://HOST:8083/v1 --shape image-image --stagger 0.1
```

## What decides it

Every figure below comes from the card server named above. `probe_vision_mixed.py`
builds a 1280 x 800 image with a number on a fixed background, asks for the first twenty
primes in text, and grades the text answer by whole words, so a garbled `171717` cannot pass
as `71`.

| Shape | Trials | Corrupted |
|---|---|---|
| image + text, posted at the same instant | 14 | 3 |
| image + text, text held back 0.4 s | 12 | **12** |
| image + text, text held back 1.0 s | 12 | **12** |
| image + text, text held back 3.0 s | 12 | 0 |
| the same with about 1800 filler words prepended to the text prompt | 18 | **0** |
| text alone | 8 | 0 |
| text + text, posted at the same instant | 10 | 0 |
| image + image, `--stagger 0.1` (two media rows in one decode step) | 12 | 0 |

Three results constrain the cause:

- A step of text rows alone is clean, and a decode step whose two rows both carry media is
  clean. Only a media row beside a text row breaks.
- At `--stagger 3.0` the image request has finished and nothing is shared. The corruption
  stays inside the steps the two requests share.
- The filler row was meant to confirm a positional reading, and it did the opposite. Both
  the short and the long prompt produce the same step structure, and the log shows exactly
  one shared two-row decode step either way. The short prompt corrupts every time and the
  long prompt never does.

  **The step shape is not the variable. What the text row's own token positions are is.**

The log of one failing trial. `a5` is the image request, `a6` the text request:

```
chatcmpl_...a5: prefill done: 402 tokens computed (256 cached) in 728.4 ms
chatcmpl_...a6: prefill done:  15 tokens computed (  0 cached) in  45.2 ms
step 2226 verify: 2 rows [chatcmpl_...a5, chatcmpl_...a6]: 3/6 drafts accepted, 5 tokens
chatcmpl_...a5: finished (stop):   2 tokens generated in 0.08 s
chatcmpl_...a6: finished (length): 120 tokens generated in 0.72 s
```

The text request's later steps are `1 rows` and are clean. The damage stays inside the steps
the two requests share.

## Where it is not

Each row here was a plausible cause, and each one measures false.

| Hypothesis | Test | Result |
|---|---|---|
| The scheduler's one-media-request-per-prefill-step rule caused it | Text-only 0/8, text+text 0/10, image+image 0/12. Only the mixed pair fails, and a mixed pair shared decode steps before that rule existed. | not by itself. The rule is a prefill rule and it leaves decode cohorting alone. **But the own-build control below has not run.** |
| The aligner region overflowed, so the text row read another request's rows | `the step's images need` appears 0 times in `serve.log` across the whole session | no |
| The admission ceiling on rows changed | `cargo test -p resin-recipe` and `tests/test_aligner_region_admission.py`: every measured grid still divides at the same row count | no |
| Two media rows in one step collide | `--shape image-image --stagger 0.1`: 0/12 | no |
| The text prompt simply gets a bad answer | `--shape text`: 8/8 exact | no |
| The garbling comes from the long-prompt control's timing | The long-prompt shape shows the same single shared two-row decode step in the log | no, the step shape is not the variable |

## What is not yet explained

The obvious reading was the multi-image fix, moved one row type over. `media_table`
(`crates/resin-gaudi/src/ds41/mod.rs:1006`) lists an image for a fill when the image's row
word matches the fill's column and the image's span overlaps the row's positions. `18dc2fe`
made that row test exact for rows that **own** an image. A row that owns none has nothing to
compare, so the theory went, it matches every image in the step by position alone.

That theory does not survive the numbers, and the honest state is that the mechanism is
unknown.

- In a **decode** fill, `decode_pass` (`crates/resin-py/src/gaudi_ds41.rs:1393`) pushes
  every row with its real step column and its one position past the row's prompt. The span
  test `start < pos0 + real && start + span > pos0`
  (`crates/resin-gaudi/src/ds41/mod.rs:1029`) is false for a decode row, because the decode
  position is past the prompt. So a decode fill lists nothing, and `vit_merge` merges
  nothing. `_check_region`'s docstring in
  `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py` states the same thing, and the
  code agrees.
- In a **prefill** fill, `prefill_row` (`crates/resin-py/src/gaudi_ds41.rs:1443`) pushes
  `column: 0`, so the image's own media matches, and a text row's chunk would be blended
  where it overlaps `[start, start + span)`. For this pair that span is token positions 61
  to roughly 703, and the short text row's positions are 0 to 15, which is no overlap. The
  short shape fails and the long shape, whose positions straddle the span, never does. That
  is the opposite of what the theory predicts.

So two readings survive: the span test is not the whole listing rule, or the corruption
does not come from `vit_merge` at all. A third shape is not yet ruled out. `speculate`
(`crates/resin-py/src/gaudi_ds41.rs:1077`) numbers its verify rows with `r * width` as the
step column and `width = draft_tokens + 1` as the real token count, so the verify step's
column numbering differs from `decode_pass`. The failing log shows a `verify` step.

Settling this needs a device witness: the text row's blended columns read back from the
card. That is how the multi-image defect was settled, by reading a sentinel region off the
device. Reading the fill again will not settle it.

The hardware-free listing-rule test in `tests/test_ds41_multimage_vision.py`
(`test_a_rows_fill_lists_only_that_rows_image`) is the cheapest place to state the rule once
the witness names it.

## Work plan

Do the criteria in this order. Each one is a bounded run, and the first two decide whether
the rest is a fix or a revert.

1. **Own-build control, on the current tree.** Run `probe_vision_mixed.py --stagger 0.4
   --trials 12` on a boot of `main` and record the corrupted count. This says whether the
   defect is present in the tree you ship, without a second build.
2. **Base-build control, on `0a005ac`.** That is `main` with the scheduler rule removed and nothing
   else changed, so it is the only build that isolates one variable. Run the same command and
   record the corrupted count. 12/12 means the defect predates the rule and the rule only made it
   visible. 0/12 means the rule caused it, and the mixed pair is a regression rather than an old
   gap.

   **This needs a build, not a sync.** The rule lives in `resin-core`, so it is compiled
   into `resin/_resin.abi3.so`. Syncing the probe into a base Python tree that still holds
   the current extension would run the base Python against the current scheduler, and it
   would prove nothing.

   Build the base tree in a second deploy directory, so the live tree does not move. Boot
   it, then run the probe. About 15 minutes to build and 35 to boot. The probe is Python
   only, so it runs against either build unchanged.

   `902d5b4` is the commit the defect was first described against. Do not use it for this
   control: 40 other commits sit between it and `main`, so a difference there names no single
   cause.
3. **Device witness.** Read one failing step's text row back from the card and name what
   writes its blended columns: the aligner region's rows, the delimiters, or the text row's
   own hidden states. Everything below waits on this. A witness of `speculate`'s verify
   shape is the cheapest first try, because the failing log shows a `verify` step and that
   shape numbers its columns differently from `decode_pass`.
4. **Fix the cause the witness names.** Prefer the listing rule. Keeping media rows and
   text rows out of the same **decode** step is the fallback, and it costs decode throughput
   on every deployment that serves vision.
5. **Re-run the clean shapes.** They must stay clean after the fix.

## Acceptance criteria

- [ ] Given a boot of `main` on 8 cards, when `probe_vision_mixed.py --stagger 0.4
  --trials 12` runs, then record the corrupted count.
- [ ] Given a boot of `0a005ac` on 8 cards, when the same command runs 12 trials, then
  record the corrupted count, and that count answers the ownership question.
- [ ] Given a device witness of one failing step, when the text row's blended columns are
  read back, then the witness names what writes them.
- [ ] Given an image request and a text request posted 0.4 s apart, when 20 trials run, then
  0 are corrupted and the text answer is the exact list of twenty primes, graded by whole
  words.
- [ ] Given an image request and a text request posted at the same instant, when 20 trials
  run, then 0 are corrupted, and neither answer names the other's content.
- [ ] Given the shapes that are clean today, when they re-run after the fix, then they stay
  clean: `--shape text`, `--shape text-text`, `--shape image-image --stagger 0.1`,
  `cargo test -p resin-recipe`, and `tests/test_aligner_region_admission.py`.
- [ ] Given a hardware-free test of the listing rule, when a step's rows are one
  media-carrying row and one text row, then the fill for the text row lists no image.
  Written against `media_table` in `crates/resin-gaudi`, so it needs no card.
- [ ] Given the fix, when `docs/vision-examples.md` is read, then its known-gap paragraph is
  removed. `_check_region`'s docstring in
  `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py` carries the same claim that a
  decode step merges nothing, and this defect is what happens when that claim is false.

## What this does not cover

- **The two-image refusal.** That is fixed and measured: two 1280 x 800 requests posted
  together read 2/2, each naming its own image, where they were two 400s.
- **Whether a mixed step should run at all.** Today it does, and decode throughput depends
  on it. A ban is the fallback, not the first choice.

## Files this touches

| File | Why |
|---|---|
| `crates/resin-gaudi/src/ds41/mod.rs` | `media_table` and the span test, the listing rule |
| `crates/resin-py/src/gaudi_ds41.rs` | `decode_pass`, `prefill_row`, `speculate`: the three shapes that number a step's columns |
| `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py` | `_check_region`'s docstring states the claim under test |
| `scripts/probe_vision_mixed.py` | The witness and its controls |
| `tests/test_ds41_multimage_vision.py` | Where the hardware-free listing-rule test belongs |
| `docs/vision-examples.md` | The known-gap paragraph, removed by the fix |
