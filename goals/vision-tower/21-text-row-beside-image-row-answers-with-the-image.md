# A text row beside an image row answers with the image

As an app developer, I want a text request to answer from its own prompt even while an image
request is being served, so that sending a screenshot and a question at once does not corrupt the
question's answer.

Found 2026-11-28 on the Typhon vision server (`ds41-vision`, 8 Gaudi 2 cards), while measuring
story 20's card criteria. Every measurement:
[reports/image-step-serialisation-card.md](reports/image-step-serialisation-card.md).

Requires: #19, #20

**This is a wrong answer with HTTP 200, the same class as story 19.** Nothing refuses, nothing logs
an error, and the image half of the pair is always right — which is why it survived twenty stories.
Every earlier probe put the image and the text in the *same* request. This is the first probe to hold
an image request and a text request in flight together, which is the ordinary shape of a mixed app.

**Ownership is not settled.** Story 20 changed which requests may share a prefill step and left
decode cohorting alone. A text row and an image row shared decode steps before story 20 too. The
first card criterion below settles it, and the answer decides whether this is a regression to fix
before shipping story 20 or an old defect that story 20 merely made visible.

## The defect

Post one image request and one text request together. The image answer is right. The text answer is
garbled, and **the image's own label appears inside it**.

```
image status 200 answer '55'
text  status 200 answer '2, 3, 5, 55, 7, 11, 13,  171717,, 19, 23, 0, 23, 23, 23, 2319, 237\n, 0130 0, 0, 0, 0, 0, 0'
```

The text prompt asks for the first twenty primes. The correct answer is
`2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71`. `55` is the number
printed on the other request's image.

Reproduce with `evidence/aligner-region-1125/mixed_step.py`:

```sh
.venv/bin/python goals/vision-tower/evidence/aligner-region-1125/mixed_step.py \
    http://HOST:8083/v1 --stagger 0.4        # 12/12 corrupted
```

`--stagger 0.4` holds the text request back 0.4 s, so the image prefills first and the two overlap
only in decode. Without the flag the two also overlap in prefill, and the rate drops to about 1 in
4. Both shapes fail; the staggered one is the reliable witness.

## What decides it

Probe: `mixed_step.py`. The image is 1280 x 800, labelled with a number that never equals its
position, on a fixed background. The text prompt asks for the first twenty primes. The text answer is
graded by whole words, so a garbled `171717` cannot pass as `71`.

| Shape | Trials | Corrupted |
|---|---|---|
| image + text, posted at the same instant | 14 | 3 |
| image + text, text held back 0.4 s | 12 | **12** |
| image + text, text held back 1.0 s | 12 | **12** |
| image + text, text held back 3.0 s | 12 | 0 |
| **the same, with ~1800 filler words prepended to the text prompt** | 18 | **0** |
| text alone | 8 | 0 |
| text + text, posted at the same instant | 10 | 0 |
| image + image, `--delay 0.1` (two media rows in one decode step) | 12 | 0 |

The last two rows matter: a step of text rows alone is fine, and a decode step whose two rows both
carry media is fine. Only the mixed pair breaks.

The filler row is the sharpest result and it is not the one I expected. Both shapes produce the same
step structure — the log shows exactly one shared two-row decode step either way — yet the short
prompt corrupts every time and the long prompt never does. The step shape is not the variable; what
the text row's own token positions are is.

The log of a failing trial (`a5` is the image, `a6` the text):

```
chatcmpl_...a5: prefill done: 402 tokens computed (256 cached) in 728.4 ms
chatcmpl_...a6: prefill done:  15 tokens computed (  0 cached) in  45.2 ms
step 2226 verify: 2 rows [chatcmpl_...a5, chatcmpl_...a6]: 3/6 drafts accepted, 5 tokens
chatcmpl_...a5: finished (stop):   2 tokens generated in 0.08 s
chatcmpl_...a6: finished (length): 120 tokens generated in 0.72 s
```

The text request's later steps are `1 rows` and are clean. The damage is confined to the steps the
two requests share.

## Where it is not

Each of these was a plausible cause and each is measured false.

| Hypothesis | Test | Result |
|---|---|---|
| Story 20's serialised prefill caused it | Text-only 0/8, text+text 0/10, image+image 0/12. Only the mixed pair fails, and a mixed pair shared decode steps before story 20 existed. | not by itself — **but see the bisect criterion** |
| The aligner region overflowed, so the text row read another request's rows | `the step's images need` appears 0 times in `serve.log` across the whole session | no |
| Story 17's admission ceiling moved | `cases.py --status`: 8/8, each boundary still 200 or 400 as the story states it | no |
| Two media rows in one step collide (story 19's shape, unfixed) | `burst.py --count 2 --size 100x100 --delay 0.1`: 0/12 | no |
| The text prompt is simply being answered badly | text alone: 8/8 exact | no |
| Garbling is a timing artifact of the long-prompt control | The log shows one shared two-row decode step in the long-prompt shape too, identical to the failing shape | the step shape is not the variable |

## What is not yet explained

The obvious reading was story 19's, moved one row type over: `media_table`
(`crates/resin-gaudi/src/ds41/mod.rs:867`) lists an image for a fill when the image's row word
matches the fill's column and the image's span overlaps the row's positions. Story 19 made the row
test exact for rows that *own* an image. A row that owns none has nothing to compare, so the theory
went, it matches every image in the step by position alone.

That theory does not survive the numbers, and the honest state is that the mechanism is unknown.

- In a **decode** fill, `decode_pass` pushes every row with its real step column and its one position
  past the row's prompt (`crates/resin-py/src/gaudi_ds41.rs::decode_pass`). The span test
  `start < pos0 + real && start + span > pos0` is false for a decode row, because the decode position
  is past the prompt. So a decode step lists nothing and `vit_merge` merges nothing. That is what
  `_check_region`'s docstring claims, and the code agrees.
- In a **prefill** fill, `prefill_row` pushes `column: 0`, so the image's own media matches and a text
  row's chunk would be blended where it overlaps `[start, start + span)`. For this pair that span is
  token positions 61 to roughly 703, and the short text row's positions are 0 to 15 — no overlap. The
  short shape fails and the long shape, whose positions straddle the span, never does. That is the
  opposite of what the theory predicts.

So the two candidate readings are: the span test is not the whole listing rule, or the corruption
does not come from `vit_merge` at all. Settling it needs a device witness — the text row's blended
columns read back from the card, the way story 04 settled its cause with the sentinel region
(`reports/story04-debug2-witness.md`) — not more reading of the fill.

## Acceptance criteria

- [ ] Given the pre-story-20 build (`902d5b4`) on 8 cards, when `mixed_step.py --stagger 0.4` runs 12

  trials, then record the corrupted count. This is the ownership question, and it comes first: 12/12
  means the defect predates story 20 and story 20 only made it visible; 0/12 means story 20 caused
  it and story 20's third criterion is a regression, not an old gap.

  **This needs a build, not just a sync.** The rule lives in `resin-core`, so it is compiled into
  `resin/_resin.abi3.so`. Syncing `mixed_step.py` into a base Python tree that still has the current
  extension would run the base Python against story 20's scheduler and prove nothing. Build the base
  tree (`scripts/build_gaudi.sh --dev` in a second deploy directory, so the live tree is not moved)
  and boot it: about 15 minutes to build and 35 to boot. `mixed_step.py` itself is Python only, so it
  needs no change to run against either build.
- [ ] Given a device witness of one failing step, when the text row's blended columns are read back,

  then the witness names what writes them: the aligner region's rows, the delimiters, or the text
  row's own hidden states. This is the criterion that turns a guess into a cause, and everything
  below waits on it.
- [ ] Given an image request and a text request posted 0.4 s apart, when 20 trials run, then 0 are

  corrupted and the text answer is the exact list of twenty primes, graded by whole words.
- [ ] Given an image request and a text request posted at the same instant, when 20 trials run, then 0

  are corrupted, and neither answer names the other's content.
- [ ] Given the shapes that are clean today, when they re-run after the fix, then they stay clean:

  text alone, `text_pair.py`, `burst.py --count 2 --size 100x100 --delay 0.1` (two media rows in one
  decode step), and `cases.py --status` (story 17's boundaries).
- [ ] Given a hardware-free test of the listing rule, when a step's rows are one media-carrying row

  and one text row, then the fill for the text row lists no image. Written against `media_table` in
  `crates/resin-gaudi`, so it needs no card.
- [ ] Given the fix, when `docs/vision-examples.md` is read, then it no longer claims a decode step

  merges nothing without also stating what that claim depends on. `_check_region`'s docstring in
  `models/gaudi/resin_models_gaudi/deepseek_v41/runner.py` carries the same claim, and this defect
  is what happens when it is false.

## What this does not fix

- **Story 20's refusal.** That is fixed and measured: 2 x 1280 x 800 posted together is 2/2 with each
  answer tracking its own image, where it was a 400.
- **Whether a mixed step should run at all.** Story 20's rule is a prefill rule. Keeping media rows
  and text rows out of the same *decode* step is the fallback if the cause turns out to be the
  listing rule, and it costs decode throughput on every deployment that serves vision. Prefer the
  listing rule.
