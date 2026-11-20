# Repeat an image without repeat work

As an app developer, I want a repeated image to reuse its earlier work, so that repeat calls stay fast.

Requires: #2

## Result (validation pass 1, 2026-11-19)

PARTIAL. The second call with the same image is 2.2x faster, but no metric
proves the tower was skipped: the prefix cache only hit the differing text, and
no vision-work counter exists (story 11). Re-measure after story 11 lands.

## Result (re-measure with the vision counters, 2026-11-19): NEEDS-CHANGE

The tower reruns on every repeat. Same image (page.png, sha256 verified),
temperature 0, purge boot (`evidence/story07/`, `reports/story11-metrics-07.md`):

- Same image, different question: `vision_images_total` +1,
  `vision_seconds_total` +0.2187 s. The 2.2x speedup pass 1 saw was the
  one-time 55x74 tower compile leaving the first call, not reuse.
- Identical prompt repeated four times: +1 image and ~+0.219 s every call.
  `prefix_cache_hits_total` stayed 0 and every usage record reported
  `cached_tokens: 0`, so the repeat skipped neither the tower nor prefill;
  `prefix_cache_entries` was 0 throughout, so nothing of the earlier call was
  resident to reuse.

The align-cache fix (key align rows by `media.digest()` in `_forward_vision`,
or skip the tower when the span is fully resident) was NOT implemented, per
the run plan. It sizes at ~0.22 s of device time per repeat call, ~25% of a
repeat's wall time. Why an identical prompt never registers a prefix-cache hit
at all is an open question for the same fix round.

## Result (align cache on cards, 2026-11-19): FAIL — crashes on the first hit

Repo 8eb80db, purge boot (`reports/story07-align-cache.md`,
`evidence/story07/fix1/`). The cold path works (V1: +1 image per rank, answer
right). The first cache hit (V2) raises `AttributeError: 'dict' object has no
attribute 'move_to_end'` and kills the server: `VisionTower._lru` is a plain
`dict` (vision.py:283), but the hit path calls `move_to_end`, which only
`collections.OrderedDict` has. The CPU guards read the source instead of
running the cache, so they stayed green. One import fixes it; V3-V8 never ran.

## Result (round 2, the OrderedDict fix on cards, 2026-11-19): FAIL — a hit can return another image's rows

Repo 581c124, purge boot, no 500 anywhere (`reports/story07-align-cache.md`
round 2, `evidence/story07/fix2/`). The crash fix works: V2 returns in 0.60 s
with images +0, seconds +0 and hits +1 per rank. The counters are right, but
the content is wrong. V4 (red42 again, after blue99 was cached) answered blue /
HELLO 99, and V6 ([red42, blue99]) answered blue for both images. Cause:
`_stage` gives every new key `slot = 0` until the cache holds 8 keys, so each
cold image overwrites the previous image's staged rows while the old key still
maps to slot 0. The metrics call it a hit, so the wrong answer is silent. V8
(no digest collision) and V7 (a 28k-token prompt earns `cached_tokens: 27904`
and one prefix hit on its repeat; short prompts never do) pass. Round 3 must
allocate a free slot per key, plus a CPU guard that stages two images and
asserts different slots. The crash this round fixes was the story 14 class, so
story 14's priority stands.

## Result (round 3, free-slot allocation on cards, 2026-11-19): PASS

Repo b8c4813, purge boot, all checks pass (`reports/story07-align-cache.md`
round 3, `evidence/story07/fix3/`). A repeat now reuses the earlier image's
rows and answers from them:

- Same image, different question: `vision_cache_hits_total` +1 per rank,
  `vision_images_total` and `vision_seconds_total` +0, answer still correct,
  0.6 s wall.
- The round 2 collision is gone: red42 answered after blue99 was cached
  returns red / HELLO 42, not blue99's content.
- Two images in one request: both answered correctly and distinctly (the
  story 04 x 07 check), on cache hits with no tower launches.
- One pixel changed: a cold pass, +1 image per rank, not a hit.

One gap for a later round: a byte-identical repeat of an image request
(V4b) can reuse the earlier answer without moving any counter, so the
hit counter under-reads on that path. The story's goal holds; the
counter is the loose end.

## Result (counter gap re-measured, 2026-11-20): the gap does not exist

`reports/counter-gap-1120.md` re-ran the check with fresh snapshots on the
drafts-5 server. Five repeats of a cached image — three with new prompt text,
two byte-identical to the original request — each added 1 hit per rank and 0
images and 0 seconds. The counter is right on every path, so this story has no
loose end. V4b's "moves no counter" came from a metrics fetch that predated its
own request: `evidence/story07/fix3/m_after_v4b.txt` and `m_after_v6.txt` share
one md5, and a `/metrics` fetch within about 2 s of a response can still return
the values from before it. The explanation V4b named (the KV prefix cache
resolved the prompt first) is also wrong: `prefix_cache_entries` was 0 in all 29
snapshots, so that LRU stored nothing and resolved nothing.
