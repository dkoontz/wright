# Story 04 card verification: the fix does NOT take effect on the cards — FAIL

Worker: story04-card-verify (task_c74bedb7f4c0), typhon.lan, 8 Gaudi 2 cards,
port 8083, tree at `30a9b43` (plus docs-only `8bfc701`), 2026-11-19
02:44–03:10 UTC. Evidence: `goals/vision-tower/evidence/story04/`.

**Verdict: FAIL.** The single-image path is intact (step 2 passes). The
multi-image overwrite bug is unchanged on the cards: every image in a request
reports the LAST image's content. The stop rule fired at step 3 and steps 4–12
were not run. The rebuild happened and completed with exit 0; the fix still
did not appear. See "Diagnosis" for where the evidence points.

## Step 1 — Rebuild proof: PASS (rebuild done; fix still absent)

| Item | Value |
|---|---|
| Sync | `scripts/sync-typhon.sh`, exit 0, before the build |
| Build line | `cd ~/inference/wright-vision/ds4.1/repo && PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH .venv/bin/maturin develop --uv` |
| Build result | `Finished dev profile in 16.25s`, `Installed resin-0.1.0`, exit 0 (`maturin-develop.log`) |
| Extension before | `resin/_resin.abi3.so` dated 2026-11-18 08:38 UTC (predates 30a9b43) |
| Extension after | dated 2026-11-19 02:44:25 UTC, 230,652,000 bytes — before any request |
| Server start | 02:44:56 UTC, pid 244939; ready 03:03:24 UTC ("ready after 18 min 27 s: kernels 20 s, weights 18 min 04 s, recipes 2 s (12 compiled, 340 from the cache)") (`serve.log.txt`) |
| Server stop | `./serve-stop.sh`; all 8 cards back to 768 MiB; no `bin/wright` process |

The build tree was the fixed tree: `crates/resin-gaudi/src/ds41/mod.rs` carries
`media_table`/`VMETA_MAX = 32`, and `vit_copy.c` reads `vbase`.

Cache choice: the deployment's own `$HERE/cache`, which the coordinator had
renamed the old copy out of (`cache.old.1795028977`) so `cache/` was created
fresh for this run. This follows the attempt-3 rule (fresh dir per run) and
attempt 7's precedent. Caveat: at boot 340 of 352 recipes came "from the
cache" — see Diagnosis.

Images: copied to typhon `/tmp/`; sha256s verified on both hosts equal the
first 16 hex chars in `png-sha256.txt` (`red42 6ea249695e982eae`,
`blue99 3670826ab4d0a011`, `page ecf673b956a0ff57`) (`png-sha256.txt`,
`*.png` in this directory).

All requests: `model ds41-vision`, `temperature 0`, `max_tokens` 128–250. The
`.json` files here have their base64 payloads redacted (`<REDACTED len=…>`);
the unredacted requests sat in `~/story04/reqs/` on typhon.

## Step 2 — Single-image regression: PASS

`02-single-red.json` → `02-single-red.resp`, 200, 1.46 s, 272 prompt / 18
completion tokens:

> The background is **red** and the text shows **HELLO 42**.

Per the stop rule this was the gate; it passed, so step 3 ran.

## Step 3 — Two distinct images: FAIL (stop rule fired)

`03-red-blue.json` (red42 then blue99) → `03-red-blue.resp`, 200, 1.46 s, 560
prompt / 24 completion tokens. Verbatim answer:

> Image 1: blue, HELLO 99
> Image 2: blue, HELLO 99

Expected "red, HELLO 42" then "blue, HELLO 99". This is pass 1's 04c verbatim:
the last image answers twice. The bug is not fixed on the cards.

## Step 4 — Order matters: FAIL (diagnostic only, past the stop rule)

Run to distinguish "last image wins" from a fixed-per-request mapping.
`04-blue-red.json` (blue99 first) → `04-blue-red.resp`, 200, 1.43 s:

> Image 1: red, HELLO 42
> Image 2: red, HELLO 42

The answers track the request's last image, so the wrongness comes from the
live copy/merge path, not a stale cache of an earlier answer.

## Step 5 — Three images: FAIL (diagnostic only)

`05-three.json` (red42, blue99, page) → `05-three.resp`, 200, 5.41 s, 1073
prompt / 39 completion tokens:

> Image 1: dark blue, ivia
> Image 2: dark blue, ivia
> Image 3: dark blue, INVOICE 7 TOTAL 148 PAGE 3

"dark blue" is the model's reading of `page.png` (navy). Images 1 and 2 answer
with garbage from the third image's aligner rows — consistent with all three
images writing the same region rows and the merge reading a shifted slice.
Pass 1's 04b answered "the third image three times"; this run answers "the
third image's rows" three times, in different words.

## Steps 6–12: NOT RUN (stop rule)

`06-red-page.json` … `11-text.json` were generated and staged on typhon but
never sent. The task forbids continuing past a step 3 failure and forbids
product-code edits; no further card traffic was sent after the step 5
diagnostic. `timings.txt` covers only steps 2–5.

## Diagnosis (evidence only; no product code touched)

The deploy provably ran the new code paths, so the bug survives them:

1. The `.so` was rebuilt at 02:44:25 UTC from the fixed tree; the server
   started 31 s later and every request went through the new Rust
   `media_table` fill.
2. The Python is editable-installed from the synced repo
   (`resin_models_gaudi.pth` → `models/gaudi/resin_models_gaudi/`), and
   `runner.py:303` calls `vision.run(plan.media)`, and `vision.py` contains
   `vbase`. So `run` looped the launches and uploaded a per-image base.
3. The kernel is new too: `vit_copy.c` on typhon reads `vbase` via `meta_i32`
   (checked with grep), and the kernel cache was rebuilt during the 20 s
   kernels phase (the cache tree's `native/` is dated 02:44:57–02:45:09, this
   boot).
4. Behavior is identical to pre-fix. That matches "the new code runs but a
   value it depends on never reaches the kernel or the merge", not "an old
   recipe replayed" — an old recipe is impossible for `vit_copy`: its graph
   identity changed (the copy node gained the `vit.vbase` tensor input) and
   the cache keys on `{name}-{identity[:32]}`.

The prime suspect is the `vit.vbase` h2d-then-launch channel that
`reports/story04-multimage-fix.md` chose (Mechanism 1): the kernel reads
`vbase`, and every symptom is exactly "the kernel sees base = 0 for every
image". Either the upload is not ordered before the launch on the stream the
launch runs on, or the `vbase` tensor bound by the recipe is not the buffer
the runner's `h2d` writes. A secondary suspect is the merge's group scan
never receiving the multi-group table (Rust `media_table` → `vit.vmeta`): the
step-5 garbage (not merely "row 0 twice") is consistent with the merge reading
groups with wrong starts. A device-side witness (dump `vit.align` after a
two-image step and check rows `[base, base+nl)`) would separate the two. That
is a follow-up investigation task, not this checklist.

## Hardware state at finish

`./serve-stop.sh` at ~03:10 UTC: all 8 cards report 768 MiB; `pgrep -f
'bin/wright'` returns nothing; `serve.pid` gone.
