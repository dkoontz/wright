# Story 04 debug round 2, step 1 — cache inventory and key analysis (no boot)

Date 2026-11-19, typhon.lan, tree at 30a9b43 (synced 02:39 UTC). Server down,
cards at baseline.

## The claim under test

Round 1 wrote "an old recipe replayed is impossible". That claim was WRONG in
general (right for this boot, for a different reason than round 1 gave). The
boot line said `recipes 2 s (12 compiled, 340 from the cache)` although
`cache/` was supposedly new. This step finds where the 340 came from, and
whether a kernel `.c` edit changes the recipe key.

## Cache paths a recipe or kernel object can come from

1. `RESIN_GAUDI_CACHE`, set by serve.sh to `$HERE/cache`
   (= `/mnt/inference/wright-vision/ds4.1/cache`). Under it:
   - `recipes-habanalabs-graph-1.24.2-481/` — the compiled recipes, file
     `{name}-{identity[:32]}.recipe` (`graph.py:384,394-395`,
     `RecipeCache(root or default_cache_root())` — one root, used for BOTH
     namespaces).
   - `gaudi2-habanalabs-graph-1.24.2-481-TPC-C-C-compiler-version-2.7.33/native/<identity[:32]>/`
     — `libresin_gaudi_rt.so`, `libresin_gaudi_tpc.so` (the TPC-C kernel
     objects are EMBEDDED into `libresin_gaudi_tpc.so` by `_embed`,
     `build.py:176-192`), plus `kernels.json` (per-kernel source digests).
     There are no per-kernel `.o` files in any cache.
   - `load-totals/`.
2. `Path.home()/.cache/resin/gaudi` — the DEFAULT root
   (`build.py:68-70`: `RESIN_GAUDI_CACHE` if set, else this). Same two
   namespaces. It holds recipes from many models and older trees
   (`ds41_v_*`, `glm_*`, `ds41_vit_*_v1`…), last touched 2026-11-18. Because
   serve.sh always exports RESIN_GAUDI_CACHE, this boot did NOT read it — but
   any probe run without the env var does. Round 1's PROGRESS.md note is about
   this path, and the coordinator is right that renaming `cache/` alone would
   not touch it.
3. `~/.cache/resin/ds41-recipes` — a THIRD root, used only by
   `models/gaudi/tools/ds41_dev.py:85` (`RecipeCache(device, ~/.cache/resin/ds41-recipes)`).
   The server never reads it. 37 MB, exists.

The deploy's `cache/` was NOT new at round 1's boot: it was created 19:43 UTC
Nov 18 (attempt 7 renamed `cache.old.1795028977` away at 19:09 but
`cache/` accumulated all of attempts 7's and pass 1's requests; 1032 recipe
files dated Nov 18, 24 dated Nov 19). That is where round 1's 340 cache hits
came from. No hidden path; `RESIN_GAUDI_CACHE` redirects BOTH namespaces
(recipes and native), so no third server-visible cache exists. Confirmed
`rg ds41-recipes` → only ds41_dev.py.

## Do kernel sources key the recipe? YES. Plain reading:

- `build.py:141-147 kernel_digests()`: digest per kernel = blake3(tpc-clang
  version, TPCFLAGS, kernel NAME, all quoted-include sources' BYTES) — via
  `_digest(Path)` which hashes file content, never mtime.
- `build.py:153-167 _identity`: the native-library identity, and
  `graph.py:213-220 Graph.identity()` adds to each recipe's key: the
  definition digest, `f"{kernel}={libraries.kernel_digests[kernel]};"` for
  every custom kernel the graph uses, plus glue/graph digests and the
  Synapse build. So changing `vit_copy.c` (or even its filename-ordered set)
  changes every recipe identity that embeds `vit_copy`, in the recipe
  FILENAME. `kernel_cache.ArtifactCache` validates by content hash and never
  consults mtimes (`resin/kernel_cache.py:1-6`).

Verdict: a `.c` edit DOES change the recipe key. A stale-key replay is not a
mechanism this codebase has. This was checked against the on-disk state too:
the current tree's native identity `785b3e5f…` exists ONLY in the deploy
cache (`native/785b3e5f…/`, mtime 2026-11-19 02:45 = round 1's build) with
`vit_copy ed3930363f7c…`, `vit_merge f9aa5dbca095…` — matching the synced
sources (computed by `kernel_digests()` on typhon). Older native dirs (in
`~/.cache`, 11 dirs, and attempt 7's `7a1ea649…` in the deploy cache) carry
different vit_copy digests. The 340 hits were all non-vision graphs (attn,
mlp, engram…), whose recipes legitimately match; the two `ds41_vit_32_64_v2`
identities in the deploy cache (`1a07a39c…` old, `89d6d4a1…` new) prove a
changed vit kernel really does produce a new recipe name, and only the NEW
identity has a file. So round 1's boot loaded the fixed recipe. The 340 hits
do NOT indict the fix; they were other graphs.

The round-2 purge boot below is still the discriminator, and its boot line
must show the full compile count.

## Boot 2 (purge boot) — commands

    mv ~/.cache/resin/gaudi ~/.cache/resin/gaudi.old.1795058606   (shared cache aside)
    RESIN_GAUDI_CACHE=/mnt/inference/wright-vision/ds4.1/cache04d2 ./serve.sh   (fresh root)

Start 03:23:28 UTC, pid 263435. (`~/.cache/resin/ds41-recipes` left in place:
proven server-invisible, ds41_dev.py only.)
