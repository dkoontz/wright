# One image request per step

As an app developer, I want concurrent image requests never to be refused for each other's sake, so
that the only limit I can hit is the size of my own request.

Requires: #17, #18, #19

This is option 1 of the three that
[story 19](19-two-image-requests-in-one-step-answer-one-image.md#also-decide-what-a-client-may-send)
left open. Story 19 fixed the wrong answer for concurrent image requests; this story owns the refusal
that remains, and the misleading message that comes with it.

## The problem

One step's aligner region holds `MAXLL = 1024` rows
(`models/gaudi/resin_models_gaudi/deepseek_v41/vision.py:31`). A step can carry more than one
request, and every image of every row of the step stacks into that one region. So two requests whose
images each fit are refused together, while the message blames the client's own payload:

```
2 x 1280 x 800 (620 rows each, 1240 in the step)
  400  "the step's images need 1240 aligner rows, past the 1024 the vision region holds"

either one, sent alone
  200  served
```

Admission cannot catch this. Story 17 checks one request's images against `align_rows`
(`crates/resin-recipe/src/media/deepseek.rs:75`), and admission sees one request at a time, so the
sum over a step is invisible to it (story 18 puts the guard at the step instead:
`DeepSeekV41GaudiRunner._check_region`,
`models/gaudi/resin_models_gaudi/deepseek_v41/runner.py:322`).

The refusal is honest — the region really is too small — but it is also unactionable, and it
contradicts `docs/vision-examples.md`, which promises "one image always fits, at any shape"
(`docs/vision-examples.md:114`) while a concurrent pair disproves it (`:152`).

## What this story decides

**A step runs one request's images and no other row's image.** Put differently: no prefill step
carries an image-carrying row beside any other image-carrying row.

Then a step's row sum is one request's row sum, and story 17's admission check is the only bound
that can fire. A request is refused only for its own images, and only when its own images exceed what
one image is capped at — a request whose every image is individually legal is never refused.

### The bound is rows, not chunk width

**Correction (2026-11-26), before anything below is used.** An earlier draft of this story said a
wide text chunk beside one image request sums past the region, and that the rule therefore had to
cover text rows. **That is wrong.** `region_rows` counts only images: a text row is a `None` item of
`plan.media`, so it contributes nothing to the sum at any chunk width.

```
one 100 x 100 image row alone        169 aligner rows
that image + 1 text row             169
that image + 5 text rows            169
10 text rows, 2048-column chunks      0
```

A text row's chunks are 2048 *columns* (`prefill_chunk_size = TMAX`), which is the language model's
column budget, not aligner rows. The aligner region is indexed by image rows and has nothing to do
with how wide a text chunk is. So a text request can never consume region space, and no guard is
needed for it.

Two facts make the mixed case unreachable anyway, for completeness: a step never mixes phases
(`planning.rs:62`, `MixedPhases`), and the Gaudi runner fills a prefill step one row at a time and
refuses a prefill `Rows` of more than one row (`ds41/mod.rs:289`), so a prefill step carries one
request's chunk in any case.

**Note (2026-11-26), on the second fact.** The `Rows` bound is real, but it bounds a *fill*, not a
*plan*. The executor's `prefill_row` (`crates/resin-py/src/gaudi_ds41.rs:1241`) takes one plan row
index and builds one one-row `Rows` for that row. The executor calls it once per plan row, so one
prefill plan can carry several requests. The earlier sentence's "in any case" does not hold.

The measured step is the proof. `the step's images need 1240 aligner rows` is two 1280 x 800
requests' 620 rows each in one prefill step, which is how `_check_region` came to see a sum over two
requests. The rule below is thus needed. The exemption for text rows stands on the paragraph above
it, where a text row adds no aligner rows, and not on this fact.

So the rule is exactly what its title says: **a step runs one image request's images and no other
row's image.** It needs no text-row clause, and adding one would have been a guard against a sum
that cannot occur.

Decode steps are untouched. A decode step of 1200 image-carrying rows is ordinary (a batch of two
600-row image requests decoding) and must pass; `_check_region` already returns early on
`BatchPhase.DECODE` for the same reason.

**The reason to state the bound in rows rather than in requests survives** — `region_rows` truly is a
sum over every image of every row — but the rows it can sum over are only ever one request's, because
of the two facts above. The second fact is the one to keep in mind: it means a future change that
lets a prefill step carry two rows would need this rule revisited, not that the rule must cover text
today.

## Why not just keep the refusal and fix the message

Story 19's option 2. It is cheaper, and story 19 notes it is the option that matches what the server
does now. It is still worth rejecting here for one reason: it makes a client's success depend on who
else is calling. Two 620-row requests are fine a minute apart and a 400 together, and the client
cannot see the other caller to plan around it. Retry-on-400 makes that workable but leaves image
throughput unpredictable under load, which is the thing an app developer cannot test.

Option 3 (grow the region to `MAXLL = 2048`) is rejected for story 18's reasons: +200 MiB per rank,
recipe recompilation under a new graph identity, and the sum is unbounded in batch size anyway.

## What it costs


| Cost                        | Where                                                                                                                                                                                                                                                                                                                        |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Image throughput under load | Concurrent image requests serialise into separate steps. A large image's tower pass is \~190 ms against \~30 ms for a small one ([story 19](19-two-image-requests-in-one-step-answer-one-image.md#the-cause)), so a queue of N large screenshots waits N tower passes instead of sharing one. Text throughput is unaffected. |
| One more scheduling input   | `resin-core` learns that a request's rows straddle the region. That is upstream Resin, so it is a `MODIFICATIONS.md` entry.                                                                                                                                                                                                  |
| `_check_region` demoted     | It stops being a user-facing refusal and becomes a backstop assertion. Keep it: it is the only guard that survives a bug in the new rule.                                                                                                                                                                                    |
| A doc cleanup               | `docs/vision-examples.md`'s "Requests that run together share a step" section (`:147-155`) goes away, and "one image always fits" becomes true as written again. Story 19's option-2 rewording is not needed.                                                                                                                |


## Where the rule belongs

In `crates/resin-core`, at scheduling, not in the Gaudi runner. The runner sees a plan that is
already chosen, and refusing a step there is a post-accept error — the thing story 14 and story 15
spent two stories removing.

Two places fit, and they are not equally good:

- **`Schedulable::batch_key`** (`crates/resin-core/src/scheduler.rs:17`, used at `:256`, `:270`,
`:288`). The scheduler already forms cohorts by `(batch_key, phase)`, and it is already plumbed:
`Submission::batch_key` (`engine.rs:283`) through `Request::batch_key` (`:467`) to the Python
binding (`crates/resin-py/src/lib.rs:726`, `:1706`). Giving an image-carrying request a batch key
no other request shares gets the rule for free, in the phase it names, and mixes nothing else: a
row with a unique key is its own cohort. **This is the one to try first.**
- **`planning.rs::schedule_ready_prefix`** (`:60`), at selection. Less plumbing, but it is the
token-budget stage rather than the cohort stage, and it would have to re-derive a boundary the
scheduler already owns.

Either way the input is one fact per request: **this request's step wants aligner rows.** App-side
it exists already as `atomic_prefill_spans` (`engine.rs:287`), which is non-empty exactly when the
prompt carries media spans; the plumbing only has to turn that into a scheduling fact.

**Correction (2026-11-28), measured on the card before this shipped.** That sentence is wrong, and
the paragraph above it about the input being available is the reason the first attempt did not work.
`atomic_prefill_spans` is derived from a media object's `token_spans`, and `token_spans` does not
mean "carries media". `resin/protocols.py:40` defines it as the ranges that "must remain intact in
one prefill row when a model uses bidirectional attention within media", and says to "use an empty
tuple for spans when all prompt positions may be split across prefill chunks". DeepSeek-V4.1 media
reports exactly that empty tuple (`crates/resin-py/src/media_payload.rs:628`, `DeepSeekV41Media`),
because its image tokens may be split. So the field the plan named is empty for every image request
this model makes, and a rule built on it never fires: 2 x 1280 x 800 posted together still came back
400 `the step's images need 1240 aligner rows` with the scheduler change in place.

The implemented rule therefore reads a new, explicit fact instead: `Submission::carries_media`, set
by the frontend from `media.is_some()` (`crates/resin-py/src/lib.rs`), which is the request's own
statement that its step stages device rows. It costs one bool and no plumbing beyond what was
already there. The story's phrase "this request's step wants aligner rows" is the fact; the spans
were only ever one model's way of saying something narrower.

## Acceptance criteria

**Measured on 8 cards 2026-11-28** (`ds41-vision`, branch at `9f1eb78`). The numbers and the
method: [reports/image-step-serialisation-card.md](reports/image-step-serialisation-card.md).
Four criteria pass. The third does not, and belongs to
[story 21](21-text-row-beside-image-row-answers-with-the-image.md).

- [x] Given two one-image requests in flight together with the fix, when each is posted so that one

  arrives while the other is prefilling, then both return HTTP 200 and each answer tracks its own
  image: `evidence/aligner-region-1125/burst.py --count 2 --size 1280x800 --delay 0` reads 2/2,
  where today it is 400. The two sizes that matter are the one that trips the sum today
  (2 x 1280 x 800) and one well under it (2 x 100 x 100), so a pass cannot come from the sum
  never having been reached.

  **PASS.** 2 x 1280 x 800 at `--delay 0` reads 2/2 in 6.5 s, each answer naming its own number,
  where the same build with the rule disabled returns two 400 `the step's images need 1240 aligner
  rows`. 2 x 100 x 100 reads 2/2 in 1.5 s. `the step's images need` appears 0 times in the whole
  session log, so `_check_region` never fired — which is what a backstop should do.
- [x] Given N concurrent 1280 x 800 requests, when they are posted at once, then every one that is

  served returns 200 with its own image, and none is refused. `burst.py --count 4 --size 1280x800 --delay 0` must not report a `400` and must not report a label swap. **Record the
  wall time** as well as the answers: this is the throughput cost above, measured for the first
  time, and the number belongs in the report either way.

  **PASS.** 4/4, no 400, no swap, **9.2 s** wall against 6.5 s for two. A request after the first
  costs about 2.7 s of wall time, which is the cost this story accepts: a queue of N large
  screenshots waits N tower passes.
- [ ] Given a text request in flight beside an image request, when both are posted together, then

  both are served and neither loses content. A step of text rows alone is unchanged, so a long
  text-only prefill must show no regression against its own baseline.

  **SUPERSEDED by [story 21](21-text-row-beside-image-row-answers-with-the-image.md).** Both are
  served with HTTP 200, and the image answer is always right, but the text answer is garbled and
  names the image's own label: 12/12 when the text is held back 0.4 s, 3/14 when posted at the same
  instant, 0/8 text-only and 0/10 text-plus-text. The text prefill itself shows no regression. The
  defect is a text row decoding beside a media row, which story 20 does not touch — its rule is a
  prefill rule — so it is a separate cause, not a half-done version of this one.
- [x] Given a decode step carrying several requests' image rows, when it runs, then it is untouched:

  story 04 and story 07 re-run green on the card, and a two-request decode batch of image
  conversations keeps its answers.

  **PASS, all three parts.** `burst.py --count 2 --size 100x100 --delay 0.1`, which overlaps two
  requests into shared decode steps, reads 0/12 corrupted, and the log shows two-row `verify` steps
  carrying media rows throughout. Story 04's shape re-ran through the sharper probe: `positions.py
  --size 672x672 --count 4` (1024 rows, the ceiling), which varies one position's label at a time and
  asks that position. Each of the four positions tracks its own label, 6/8 trials — the documented
  baseline for 672 x 672 at n = 4 (`reports/aligner-region-cap.md`, "6/8 is that size's normal, not a
  failure"), so every position arrives and none is another's. The two misses per position are misread
  digits (`27` answered `35`), not another image's content. Story 07 re-ran: `story07_cache.py` posts
  one image three times and reads the counters — **launches +0, cache hits +8, tower seconds
  +0.000**, with the number answered `42` both times that asked it. The align cache is serving
  repeats. The colour question in that probe came back truncated by its own 8-token budget, so it is
  not evidence either way about content.
- [x] Given a hardware-free test of the rule, when two image-carrying requests are ready at once,

  then they are not selected into one prefill cohort, and two text requests still are. Written
  against `Scheduler` directly, so it needs no card. The text-plus-image case is not a criterion:
  a text row costs the region nothing and a prefill step carries one row, so there is no cohort
  to forbid.

The hardware-free criterion is green: `cargo test --locked -p resin-core` runs the seven
`prefill_alone` tests in `crates/resin-core/src/scheduler.rs`, plus
`a_media_carrying_prefill_runs_in_a_plan_of_its_own`, `two_media_carrying_prefills_never_share_a_plan`
and `two_plain_prefills_still_share_a_plan` in `crates/resin-core/tests/engine.rs`.

### Card window: the commands to run

Nothing below has run. Paste this block into a Typhon window that serves `ds41-vision` from this
branch on 8 cards. `burst.py` is `goals/vision-tower/evidence/aligner-region-1125/burst.py` and
takes the server URL, so start it at `http://typhon.lan:8083/v1` and change the host if the window
serves elsewhere.

```sh
# 0. The server answers before anything else is measured.
uv run --no-sync python scripts/check_server.py http://typhon.lan:8083/v1 \
    --image docs/images/red42.png --output artifacts/story20-start.json

# 1. Two 1280 x 800 requests at once: the case that reads 400 today must read 2/2 with no swap.
time uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
    http://typhon.lan:8083/v1 --count 2 --size 1280x800 --delay 0

# 2. Two 100 x 100 requests at once: well under the old sum, so step 1 really reached it.
time uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
    http://typhon.lan:8083/v1 --count 2 --size 100x100 --delay 0

# 3. N concurrent large screenshots, timed: the serialisation cost, recorded either way.
time uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
    http://typhon.lan:8083/v1 --count 4 --size 1280x800 --delay 0

# 4. Text beside an image (staggered so both phases are live), and a text-only prefill
#    against this build's own baseline. mixed_load_bench.py attaches to the running
#    server and needs nothing from the checkout's native build, so it runs on the card
#    host as it is. Its prefill section is the text-only number: story 10's baseline was
#    3,660 / 6,797 / 6,900 prompt tok/s at 1.2k / 12.0k / 119k prompt tokens, and a step
#    of text rows alone must still land within 10% of that.
time uv run --no-sync python goals/vision-tower/evidence/aligner-region-1125/burst.py \
    http://typhon.lan:8083/v1 --count 2 --size 1280x800 --delay 0.1
time uv run scripts/mixed_load_bench.py http://typhon.lan:8083 \
    --sections prefill --output artifacts/story20-text-prefill.json

# 5. Decode is untouched: stories 04 and 07 again, and a decode batch of two image
#    conversations. The pytest run needs the card, so it runs on the server host.
uv run --no-sync python scripts/check_server.py http://typhon.lan:8083/v1 \
    --image docs/images/red42.png --output artifacts/story20-end.json
uv run --no-sync python -m pytest -q models/gaudi/tests
```

Read the server log after runs 1 through 4 too. The message `the step's images need ... past the
1024 the vision region holds` must not appear for a request whose own images fit, because after this
story `_check_region` is a backstop only.

Four things to record in the report, not only pass or fail:

1. The wall time of runs 1 through 4. Run 3 is the serialisation cost of this story, and its number
   belongs in the report whether it looks good or not.
2. Whether a decode step still names both requests. Two image conversations decoding together
   appear as one `verify: 2 rows` line, and that is the evidence story 20 left decode alone.
3. The text-only prefill rate from run 4 beside story 10's baseline.
4. Whether `_check_region`'s message appears anywhere in the log.

## What this does not fix

- **Story 17's per-request refusal.** A request whose own images exceed the region is still refused,
correctly. This story does not raise that ceiling.
- **Story 19's wrong answer.** Already fixed, and this story does not depend on it: with one image
request per step the merge could not cross the rows anyway, but `_check_region` stays as the
backstop precisely so the two fixes are independent.
- **The message's wording.** Story 17's `check_align_rows` text says "Send fewer images per
request", which stays correct once the sum is one request's own. It says nothing about other
callers, which is right, because the new rule makes other callers irrelevant.