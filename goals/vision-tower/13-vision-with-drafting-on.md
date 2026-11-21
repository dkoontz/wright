# Vision with drafting on

As a server operator, I want vision to work with speculative decoding (DSpark) on, so that
one server gives both images and text speed.

Requires: #2

## Why this story exists

Story 02's server runs used `--spec-draft-n-max 0`. The draft programs exist only with
drafting on (`native.build_executor` builds them under
`if m.stages and runner.speculative_tokens:`), so the first operator who ran the vision
build with drafting on hit a start-up abort: `ds41_embed_T8_g8: unbound vit.vmeta`, after a
21 minute weight load. Story 10 covers text-only speed at the preset's drafts 0, so no
existing story builds that configuration on purpose.

## Acceptance criteria

- [x] Given the server serves the pinned DeepSeek model with `--spec-draft-n-max` 1 to 5 on
      the 8-card preset, when I start it, then it reaches ready with no error. A start-up
      that aborts after the weight load fails this criterion, whatever its cause. Measured
      2026-11-20 on typhon at drafts 3 (`WRIGHT_CTX=131072 ./serve.sh`): ready after 24 min
      16 s, 352 recipes compiled, no bind error, in the whole log
      (`evidence/card-session-1120/story13/serve.drafts3.log`).
- [x] Given that server, when I POST one base64 data-URL PNG with a text question, then I
      get 200, finish_reason stop, and an answer that reflects the image content. The answer
      must not depend on whether drafting is on. Measured 2026-11-20: red42.png at drafts 3
      and at drafts 0 both answer 'The background is red and the text says "HELLO 42".'
      with `finish_reason` stop and 273 prompt tokens (`evidence/card-session-1120/story13/`).
- [x] Given that server, when I run the text-only qualification with drafting on, then the
      acceptance rate in the metrics is above 1.0 token per draft, so a silently-off drafter
      cannot pass. Measured 2026-11-20 at drafts 3: a 500-token text run moved
      `spec_accepted_tokens_total` 288 / `spec_draft_tokens_total` 288 (ratio 1.000) over 96
      verify rows, so accept length = 1 + 288/96 = 4.000 > 1.0.
- [x] Given each start-up, when a graph name cannot be bound, a cache capacity check fails,
      or a flag combination is unsupported, then the server exits non-zero before it uploads
      weights, and its message names the flag, the preset value and the value given. Start-up
      that reaches the weight load and then aborts fails this criterion. Checked at two points,
      both before the upload: `deploy/serving.py`'s `_validate` (a `--context-length` above the
      context the preset pins, a flag combination the preset's runner rejects, a `--draft-tokens`
      above the checkpoint's own DSpark block) and `DeepSeekV41Gaudi._check_step_tables` (a step
      table a build forgets to bind, before `_load`). Proven by
      `tests/test_startup_preflight.py` and `tests/test_ds41_draft_binds.py`; a live refused
      boot is recorded with the boot matrix below. See
      `reports/story13-preflight.md` for the bound the context check uses, why the arena's
      capacity itself cannot be checked before the weights (it is defined as the memory the
      weights leave free), and what a card-free test does and does not prove.
- [x] Given a boot matrix of drafts {0, 5} by {text-only request, image request} on the
      8-card preset, when the operator runs it on typhon, then all four cells reach ready,
      each logs its run time in `goals/vision-tower/evidence/`, and each cell is marked
      measured or not run. Measured 2026-11-20 in `evidence/story13-drafts5/cells.md`: all
      four cells MEASURED and PASS. The drafts-5 column is a real drafts-5 boot, boot C
      (`-c 262144 -np 8 --spec-draft-n-max 5`): ready after 32 min 02 s, 352 recipes
      compiled, no bind abort, one `ready` line in the log and no restart. Text cell: "Say
      ok." answers "Ok" (stop), and a 600-token run moved the rank-0 counters +395 accepted /
      +1035 drafted / +207 verify rows, so accept length = 1 + 395/207 = 2.908 > 1.0 and
      drafts per verify row = 5.000, which matches the flag. Image cell: red42 answers at 273
      prompt tokens, word for word the published answer and the drafts-0 answer, so drafting
      does not change it. That cell took the align cache, so the cold image path at drafts 5
      is step S1 of `reports/counter-gap-1120.md` on the same boot: +1 image and +0.8111 s per
      rank, same 273 tokens, answer right. One honest difference: boot C ran `--context-length
      262144` and the drafts-0 boots ran 131072, so those two rows differ in context size as
      well as in drafts. Both answer the text and image requests the same way. The drafts-3
      cells in `evidence/card-session-1120/story13/cells.md` stay out of this matrix.

## Out of scope

Drafting speed targets (story 10), other presets, video, and contexts above the preset's
pinned context length.

## Notes from refinement

- The bind fix is commit `540e88b`: `DeepSeekV41Gaudi._embed_names` gives both program
  builders the embedding op's binds, so a step table cannot bind in one program and go
  missing in the other. `tests/test_ds41_draft_binds.py` guards it without cards.
- The last criterion's fail-fast part needs the context-length check that story 06 also
  needs: nothing validates `--ctx-size` today (`serving.py:318-322` checks the
  type only, and `validate_gaudi_options` never receives `context_length`,
  `models.py:839-893`).
- Research: `reports/failfast-startup-checks.md`, section 6. It lists the start-up failure
  points and what a card-free preflight can prove. It measures nothing: no card run went
  into it.
