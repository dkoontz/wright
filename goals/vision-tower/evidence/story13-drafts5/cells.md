# Story 13 criterion 5: the boot matrix, drafts {0, 5} (2026-11-20)

The four cells are drafts {0, 5} × {text-only request, image request} on the
8-card preset. Two rows were measured earlier today; two are new. Each row says
measured or NOT RUN, and names the boot it belongs to. Nothing here was
extrapolated.

Cells a and b are this run's, on the drafts-5 boot. The two drafts-0 rows were
measured earlier today and keep that run's own cell names (its c and d).

| Cell | Config | Boot | Ready | Result | Files |
|---|---|---|---|---|---|
| a (this run) | drafts 5 × text | boot C, the running server: `wright … -c 262144 -np 8 -b 2048 --spec-draft-n-max 5 …`, pid 1133288 | 19:00:19, after 32 min 02 s (kernels 20 s, weights 31 min 38 s, recipes 3 s: 352 compiled, 0 from the cache) | MEASURED. PASS. "Say ok." → "Ok", `finish_reason` stop, HTTP 200. Drafter proof: the 600-token run moved `spec_accepted_tokens_total` +395, `spec_draft_tokens_total` +1035, `spec_verify_rows_total` +207 on rank 0. Accept length = 1 + 395/207 = **2.908** > 1.0, so the drafter ran. | `boot-drafts5.txt`, `a.json`, `a.resp`, `a-long.json`, `a-long.txt`, `m-before.txt`, `m-after-text.txt`, `spec-deltas-text.txt` |
| b (this run) | drafts 5 × image | boot C, same boot as cell a | same | MEASURED. PASS. red42, HTTP 200, `finish_reason` stop, `prompt_tokens` 273: The background is red and the text says "HELLO 42". Answer is identical word for word to the drafts-0 and drafts-3 answers, so drafting does not change it. | `b.json`, `b.resp`, `m-before-b.txt`, `m-after-image.txt`, `vision-deltas-image.txt` |
| earlier c | drafts 0 × text | boot B, `WRIGHT_CTX=131072 WRIGHT_DRAFTS=0 ./serve.sh` | 08:32:32, after 24 min 07 s, recipes 144 compiled / 174 from the cache | MEASURED. PASS. "Say ok." → "Ok", `finish_reason` stop. Spec counters stay 0, so drafting is off. | `../card-session-1120/story13/` (`c.json`, `c.resp`, `boot-drafts0.txt`) |
| earlier d | drafts 0 × image | boot B, same boot as cell earlier c | same | MEASURED. PASS. red42, 200, stop, `prompt_tokens` 273: The background is red and the text says "HELLO 42". | `../card-session-1120/story13/` (`d.json`, `d.resp`) |

The drafts-0 rows come from
`goals/vision-tower/evidence/card-session-1120/story13/cells.md`. Those boots
were not re-run. That file also measured drafts 3 (its cells a and b); drafts 3
is not part of this matrix and is not counted as a drafts-5 result.

Cell b took the align-cache path, not a cold tower launch. The cold image
request on this same drafts-5 boot is step S1 of the counter-gap run
(`../counter-gap-1120/`, reported in `reports/counter-gap-1120.md`): the same
red42, `finish_reason` stop, `prompt_tokens` 273, and rank 0 moved
`vision_images_total` +1 with `vision_seconds_total` +0.8111. Both paths
therefore answer the same at drafts 5. Cite that row with this cell.

The counter-gap run also found a harness hazard worth keeping here: a
`/metrics` fetch within roughly 2 s of a response can return values that predate
the request. Any later matrix run should wait for the counters to settle, or
fetch twice.

## Boot C, the drafts-5 boot

Details and the raw captures are in `boot-drafts5.txt` and `boot-ps.txt`.

- Command: `wright -m /mnt/inference/models/DeepSeek-V4.1-Flash-1017 -c 262144
  -np 8 -b 2048 --spec-draft-n-max 5 --port 8083 -a ds41-vision`, pid 1133288,
  started 18:28:16 UTC. Build `ba51e63`, branch `vision-tower`.
- `ready after 32 min 02 s: kernels 20 s, weights 31 min 38 s (63.4 GiB per
  card, 34 MiB/s), recipes 3 s (352 compiled, 0 from the cache), warm-up <1 s`,
  at 19:00:19 UTC.
- No `unbound` line and no bind abort in `serve.log` (the grep returned
  nothing, rc=1).
- DSpark stage lines: stage 0 in 10 s, stage 1 in 9 s, stage 2 in 10 s.
- `serve.log` has exactly one `ready` line, and no Wright process has a pid
  above 1133288. The process reached ready without a restart.
- `/v1/models`: `max_context_tokens` 262144, `supports_vision` true,
  `input_modalities` `["text","image"]`.

One difference from the drafts-0 rows: boot C runs `-c 262144`, the preset's
own value, while the earlier boots ran `-c 131072` —
`../card-session-1120/story13/cells.md` notes that 262144 was refused at the
time of its preflight. Boot C shows 262144 now reaches ready. The two rows
therefore differ in context size as well as in drafting; both answer the text
and image requests the same way, so the criterion holds either way.

## Cell a, the drafter proof

Window `m-before.txt` → `m-after-text.txt`, rank "0". It holds the short "Say
ok." request and the 600-token generation, and nothing else
(`num_requests_total` +2, `generation_tokens_total` +602).

| counter (rank 0) | before | after | delta |
|---|---|---|---|
| `spec_accepted_tokens_total` | 116 | 511 | +395 |
| `spec_draft_tokens_total` | 195 | 1230 | +1035 |
| `spec_verify_rows_total` | 39 | 246 | +207 |

Accept length = 1 + 395/207 = **2.908**. Above 1.0, so the drafter ran.
Two more numbers confirm the drafts-5 setting: `spec_draft_tokens_total /
spec_verify_rows_total` = 1035/207 = 5.000, exactly five draft tokens per
verify row, and `spec_accept_rate` = 395/1035 = 0.382. The `--spec-draft-n-max
5` in the command line and the 5.000 ratio agree.

## Cell b, which path the image took

Window `m-before-b.txt` → `m-after-image.txt`, rank "0", one request:

| counter (rank 0) | before | after | delta |
|---|---|---|---|
| `vision_images_total` | 2 | 2 | 0 |
| `vision_seconds_total` | 0.900198 | 0.900198 | 0.000000 |
| `vision_cache_hits_total` | 6 | 7 | +1 |

The request answered from the align cache: no tower launch, no tower seconds,
one cache hit. Phase 1's step S1 had already staged red42, so this is a repeat,
not a cold image. The same request at cold cost 1 image and 0.811 s on rank 0
(see `../counter-gap-1120/` S1). The speculation counters also moved here
(+30 draft tokens, +6 verify rows, +11 accepted): the answer text was drafted
too, which is the point of the cell.

## Answer comparison, cell b against the published example

Published, `docs/vision-examples.md` example 1, produced by this checkpoint at
drafts 0 and drafts 3:

> The background is red and the text says "HELLO 42".

Cell d, drafts 5: `The background is red and the text says "HELLO 42".`

The strings are identical (Python `==` on the answer text), and
`prompt_tokens` is 273 in all three, so drafting does not change the answer or
the image geometry.

## Image identity

`/tmp/red42.png` sha256
`6ea249695e982eae31bb980b98ef51aab8f60578c720ea701d8339fbff9d832b`, checked
with `sha256sum` on typhon before use. It is the file `docs/images/red42.png`
documents.

## Files in this directory

| File | Contents |
|---|---|
| `cells.md` | This file |
| `boot-drafts5.txt` | cmdline, ready line, build, DSpark stages, recipe counts, no-bind-abort check, `/v1/models` |
| `boot-ps.txt` | One `ready` line in `serve.log`, and no Wright pid above 1133288 |
| `m-before.txt` | `/metrics` before cell a's requests |
| `a.json`, `a.resp` | Cell a: the "Say ok." body, and the full response with `usage` |
| `a-long.json`, `a-long.txt` | Cell a's drafter proof: the 600-token body, and the full response |
| `m-after-text.txt` | `/metrics` after cell a's requests |
| `spec-deltas-text.txt` | The rank "0" spec deltas and the accept-length arithmetic |
| `b.json` | Cell b's body, with the base64 replaced by an `<omitted, N bytes>` marker and the sha256 note |
| `b.resp` | Cell b's full response, `max_tokens` 64, with `usage.prompt_tokens` |
| `m-before-b.txt`, `m-after-image.txt` | `/metrics` before and after cell b's request |
| `m-final.txt` | `/metrics` taken between the two cell-b attempts; kept for completeness |
| `vision-deltas-image.txt` | The rank "0" vision deltas for cell b |
| `MANIFEST.txt` | md5 and size of every file here |

Server-side scratch lives in `/tmp/cg1120/` on typhon. Files came back with
`ssh dkoontz@typhon.lan 'cat <path>'` and their md5s were compared with the
server's.
