# Align-cache counter gap, measured clean (2026-11-20)

Question: does a byte-identical repeat of an image request run the vision
tower, and does it count itself? Story 07's V4b section says a repeat answers
correctly and moves no counter, because the KV prefix cache resolves the
prompt before the tower is consulted. This run tests that with fresh
snapshots.

## Server under test

Verified, not assumed:

| Item | Value |
|---|---|
| Host | typhon.lan, 8 Gaudi 2 cards |
| URL | `http://localhost:8083` on typhon |
| Model | `ds41-vision`, `max_context_tokens` 262144, `supports_vision` true |
| Process | pid 1133288, started 2026-11-20 18:28:16 UTC |
| Command | `wright -m DeepSeek-V4.1-Flash-1017 -c 262144 -np 8 -b 2048 --spec-draft-n-max 5 --port 8083 -a ds41-vision` |
| Build | repo `/mnt/inference/wright-vision/ds4.1/repo`, git `ba51e63`, branch `vision-tower` |
| Images | `/tmp/red42.png` sha256 `6ea249695e982eae31bb980b98ef51aab8f60578c720ea701d8339fbff9d832b`, `/tmp/blue99.png` sha256 `3670826ab4d0a011985a45a78b90af16005ecaf8859ed2af824f300609ec89e0`. Both checked with `sha256sum` first. |

The server was already up. Nothing was restarted, stopped, or signalled, and
no cache was purged.

## What each column holds

Every counter is a per-rank gauge. `r0` is the `rank="0"` series. `sum` is the
sum over ranks 0-7. The three `vision_*` counters have 8 series, so their sum
is 8 times what one rank saw. The `prefix_cache_*` counters have exactly 1
series (`rank="0"`) in `/metrics`, so their `sum` equals their `r0`. The
request body's `cached_tokens` comes from `usage.prompt_tokens_details.cached_tokens`.

A caution about the harness. The server publishes a finished request's counters
a short time after it sends the response, and a `/metrics` fetch taken within
that window can still show the old values. In this run the first fetch 0.07 s
after a response missed that response's counters; a fetch 2.1 s later had them.
The table below therefore uses, for each request, the pair of snapshots that
brackets exactly that one request and whose counters had settled. The `window`
column is the gap between the two snapshot timestamps; a longer window holds one
request plus idle time, never a second request.
`deltas-per-request.txt` names the pair per step, and
`deltas-all-snapshots.txt` prints the absolute value at all 29 snapshots.

## The table

One request per row. S1 is cold; S2-S6 are repeats; S7 is a cold control.

| step | request | Δ images r0 | Δ images sum | Δ seconds r0 | Δ seconds sum | Δ vision hits r0 | Δ vision hits sum | Δ pfx entries | Δ pfx hits | Δ pfx misses | Δ pfx evict | cached_tokens | window s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | body A: red42, cold | 1 | 8 | 0.8111 | 6.4489 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 1.737 |
| S2 | body B: red42 again, new prompt text | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 1 | 0 | 0 | 87.570 |
| S3 | body B repeat of S2 | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 1 | 0 | 0 | 0.658 |
| S4 | body B repeat of S3 | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 1 | 0 | 0 | 4.693 |
| S5 | body A repeat, byte-identical to S1 | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 1 | 0 | 0 | 0.731 |
| S6 | body A repeat, byte-identical to S5 | 0 | 0 | 0 | 0 | 1 | 8 | 0 | 0 | 1 | 0 | 0 | 4.770 |
| S7 | body A question with blue99, cold control | 1 | 8 | 0.0891 | 0.7283 | 0 | 0 | 0 | 0 | 1 | 0 | 0 | 0.920 |

Absolute values, rank "0", start to finish (`m-01` before S1, `m-27` after
everything settled):

| counter | m-01 | m-27 |
|---|---|---|
| `vision_images_total` | 0 (sum 0) | 2 (sum 16) |
| `vision_seconds_total` | 0 (sum 0) | 0.9002 (sum 7.1772) |
| `vision_cache_hits_total` | 0 (sum 0) | 5 (sum 40) |
| `prefix_cache_entries` | 0 | 0 |
| `prefix_cache_hits_total` | 0 | 0 |
| `prefix_cache_misses_total` | 1 | 8 |
| `prefix_cache_evictions_total` | 0 | 0 |

Seven requests ran: 2 cold images and 5 align-cache hits. `prefix_cache_misses_total`
went 1 to 8, one miss per request (the value of 1 at `m-00` came from a request
that predates this run). The counters match that exactly.

## The answers

**1. Does a byte-identical full-prompt repeat run the vision tower at all?**
No. Rows S5 and S6 decide it. Both are byte-identical to S1, both answer
correctly, and each adds 0 images and 0.0000 seconds to
`vision_images_total` and `vision_seconds_total`. The tower launches only on
S1 and S7, the two cold images. A repeat copies the staged rows and skips the
launch, which is the behavior story 07 intends.

**2. Does it add to `vision_cache_hits_total`?**
Yes. Rows S5 and S6 each add 1 on rank 0 and 8 over ranks 0-7, the same as the
image-hit rows S2, S3, and S4. The align cache counts every repeat it
serves — new prompt text or identical prompt text makes no difference. Over
the whole run, `vision_cache_hits_total` went 0 to 5 on rank 0, which is the
5 repeats (S2-S6). Every request is accounted for, so there is no undercount.

**3. Does `prefix_cache_entries` ever rise above 0 here?**
No. It reads 0.0 in all 29 snapshots, and `prefix_cache_hits_total` stays 0
while `prefix_cache_misses_total` goes 1 to 8 — one miss per request. The
prefix LRU never stored an entry. A cache that never stores cannot resolve anything, so "the KV prefix
cache resolved the prompt before the vision tower was consulted" cannot
explain any observation on this server. The code agrees: for an image request,
the cache identity is the media's digest-derived `cache_key`
(`crates/resin-py/src/lib.rs:1693-1697`, `crates/resin-core/src/engine.rs:986-996`),
and `publish_prefix` refuses to store unless the resident length is a multiple
of the prefix alignment (`crates/resin-core/src/resources/paged_kv.rs:1115-1127`).
A 273-token image prompt does not reach that boundary, so nothing is stored.

**4. Was the V4b gap a real behavior or a stale metrics file?**
A stale, or rather a mistimed, metrics file. The behavior V4b describes —
a correct repeat that moves no counter — does not reproduce. Every repeat in
this run moved `vision_cache_hits_total`. Two facts support this reading:

- The V4b evidence is invalid on its face.
  `goals/vision-tower/evidence/story07/fix3/m_after_v4b.txt` and
  `m_after_v6.txt` have the same md5
  (`2641369750d4c7b97fe19bed5277f882`), so one fetch returned the other's
  snapshot. Nothing was measured there.
- The mechanism V4b names does not exist here (answer 3), and the counters
  count the repeat path correctly (answer 2).

The likely fault is the one this run had to design around: a `/metrics`
fetch taken within about 2 s of a response can return values that predate the
request. V4b's "no counter moves" is what such a fetch returns. Fix: re-fetch
after the counters settle, as this run did.

## Answers produced

| step | answer text | prompt_tokens |
|---|---|---|
| S1 | The background is red and the text says "HELLO 42". | 273 |
| S2 | HELLO 42 | 266 |
| S3 | HELLO 42 | 266 |
| S4 | HELLO 42 | 266 |
| S5 | The background is red and the text says "HELLO 42". | 273 |
| S6 | The background is red and the text says "HELLO 42". | 273 |
| S7 | The background is blue and the text says "HELLO 99". | 273 |

All seven returned HTTP 200 with `finish_reason` stop. S7 matches published
example 2 of `docs/vision-examples.md`.

## Artifacts

`goals/vision-tower/evidence/counter-gap-1120/`

| File | Contents |
|---|---|
| `deltas-per-request.txt` | The table above, plus the snapshot pair used per step |
| `deltas-all-snapshots.txt` | Absolute counter values at all 29 snapshots, with probe timestamps |
| `m-00.txt` … `m-28.txt` | One summary per snapshot: probe line, `rank="0"` lines, per-counter sums |
| `full-00.txt` … `full-28.txt` | The complete `/metrics` body for each snapshot |
| `S1.resp` … `S7.resp` | One per request: status, answer, `usage`, wall seconds, raw JSON |
| `md5.log` | Server-side md5 of every snapshot file, with its label |
| `harness/` | Copies of the server-side scripts: `snap.sh`, `req.py`, `run.sh`, `run2.sh`, `mkbody.py`, `body-md5s.txt` |
| `MANIFEST.txt` | md5 and size of every file in this directory |

`m-00` is the initial state. `m-01`/`m-02` bracket S1 (the harness freshness
check: `prefix_cache_misses_total` 1 → 2, and the two files differ in md5).
`m-03` … `m-16` are the snapshots from the first, mis-scripted run of S2-S7,
which posted no requests; they are kept as the record that those steps did not
run. `m-17` … `m-27` cover S2 … S7 and the settled reading. `m-28` is a late
re-check (about 13 minutes later) that confirms the totals did not drift.

Two notes on provenance. Server-side files live in `/tmp/cg1120/` on typhon;
each was pulled with `ssh dkoontz@typhon.lan 'cat <path>'` and its md5
compared against the server's — all matched. The `m-*.txt` files here were
regenerated locally from the saved `full-*.txt` bodies, because the
server-side rank filter first matched `attn_dp_rank="0"` as well as
`rank="0"`. The counter values are unchanged; `harness/snap.sh` is the
corrected script.
