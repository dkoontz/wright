# Story 20 on 8 cards: the refusal is gone; a text row beside an image row is corrupted

Measured 2026-11-28 on typhon (`ds41-vision`, 8 Gaudi 2, port 8083), branch
`dkoontz/story20-image-per-step` at `9f1eb78`, built with `scripts/build_gaudi.sh --dev`.
Boot: ready after 35 min 17 s, 352 recipes from the cache, 0 compiled.

## Story 20's own criteria pass

| Check | Before | This build |
|---|---|---|
| 2 x 1280 x 800, `--delay 0` | two 400 `the step's images need 1240 aligner rows` | **2/2 read their own image**, 6.5 s |
| 2 x 100 x 100, `--delay 0` | 2/2 (never tripped the sum) | **2/2**, 1.5 s |
| 4 x 1280 x 800, `--delay 0` | (not run before) | **4/4**, 9.2 s |
| 2 x 1280 x 800, `--delay 0.1` | 2/2 | **2/2**, 2.9 s |
| `the step's images need` in `serve.log` | present | **0 occurrences** |

The first row is the story: the same two requests that were refused together are served,
each from its own image. `_check_region` never fired, which is what a backstop should do.

**The serialisation cost, measured.** Two 620-row requests: 6.5 s. Four: 9.2 s. So a
request after the first costs about 2.7 s of wall time, which is the tower pass plus its
prefill, and matches the ~190 ms tower figure in story 19 multiplied out with the prefill.
Text is unaffected (see the control below).

The first deployed attempt returned two 400s on this same burst. The cause was the signal,
not the scheduler: `atomic_prefill_spans` is derived from a media object's `token_spans`,
which means "do not split these ranges across chunks" and is empty for DeepSeek-V4.1 media
(`crates/resin-py/src/media_payload.rs:628`). Story 20 records that under "Where the rule
belongs" with the 2026-11-28 correction. The fix is `Submission::carries_media`, set from
`media.is_some()`.

## A separate defect, found by criterion 3

`evidence/aligner-region-1125/mixed_step.py` posts one image request and one text request
together. The image answer is always right. **The text answer comes back garbled, and the
image's own label appears inside it.**

```
image status 200 answer '55'
text  status 200 answer '2, 3, 5, 55, 7, 11, 13,  171717,, 19, 23, 0, 23, 23, 23, 2319, 237\n, 0130 0, 0, 0, 0, 0, 0'
```

`55` is the number written on the image. The text model is reading the other request's
image.

| Shape | Trials | Corrupted |
|---|---|---|
| image + text, same instant | 14 | 3 |
| image + text, text held back 0.4 s | 12 | **12** |
| image + text, text held back 1.0 s | 12 | **12** |
| image + text, text held back 3.0 s | 12 | 0 |
| **the same, with ~1800 filler words prepended to the text prompt** | 18 | **0** |
| text alone | 8 | 0 |
| text + text, same instant | 10 | 0 |
| image + image, `--delay 0.1` | 12 | 0 |

The trigger is a text row **decoding in the same step as a media-carrying row**. The
0.4 s and 1.0 s rows fail every time because the image's 0.8 s lifetime straddles the
text request's whole decode; at 3.0 s the image is finished and nothing is shared. The log
of a failing trial shows exactly one shared decode step, which is where the damage lands:

```
step 2226 verify: 2 rows [chatcmpl_...a5, chatcmpl_...a6]: 3/6 drafts accepted, 5 tokens
```

`a5` is the image (2 tokens, `finished (stop)`), `a6` the text (120 tokens, `finished
(length)`). Its later steps are `1 rows` and are fine. The corruption is confined to the
steps the two share.

The filler row was meant to confirm a positional reading and did the opposite. Prepending
~1800 filler words moves the text row's decode positions past the image's token span, and
the log shows the same single shared two-row decode step as the failing shape — so the
step shape is not the variable, and the corruption is not a simple "a text row's columns
land inside an image span" story. Reading the fill agrees: `decode_pass` pushes each row's
real step column and its one position past the prompt, which makes the span test
(`start < pos0 + real && start + span > pos0`) false for a decode row, so a decode step
should list nothing at all. The mechanism is therefore unresolved, and settling it needs a
device witness of the blended columns rather than more reading. Story 21 states both
candidate readings and the witness criterion.

## Is it story 20's?

No, by mechanism: story 20 changes which requests share a **prefill** step and leaves
decode cohorting alone, and a text row and an image row shared decode steps before this
branch too. Image + image sharing a decode step is clean (0/12), which is the shape the
earlier card sessions actually exercised — stories 04, 05, 07, 17, 18 and 19 all sent
image traffic, and no probe in `goals/vision-tower/evidence/` posts an image and a text
request together. That is the gap this shape walked into.

Not yet bisected on a pre-story-20 build: confirming it costs a 35-minute boot, and the
deploy directory is the live server. The check would be `mixed_step.py --stagger 0.4` on
`902d5b4`, which needs no rebuild (Python and evidence files only, if the current
extension is kept).

## What this leaves open

- Story 20's criterion 3 ("both served and neither loses content") cannot be ticked. Its
  criteria 1, 2 and 4 can, and 5 is green without a card.
- The garble needs its own story. It is a wrong answer with HTTP 200, which is the same
  class as story 19's, and it survives this story's change.
- Criterion 4's positive side is visible in the log: `verify: 2 rows` steps carrying two
  media-carrying requests appear throughout, which is decode staying batched.
