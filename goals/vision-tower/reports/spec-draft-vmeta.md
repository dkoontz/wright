# DSpark draft program: unbound `vit.vmeta` (story 02, DS4.1 vision)

## What changed

`models/gaudi/resin_models_gaudi/deepseek_v41/model.py` (+11, -13):

- New `DeepSeekV41Gaudi._embed_names(s, head)` (after `_op`): the embedding op's binds for a step of
  shape `s` — `head` (`tok`, `meta`, `arena`, `cmp_state`), `X`, `c`, `X_out`, and `vit.vmeta` when
  `cfg.vision`.
- `_program` (line ~988) and `_draft_program` (line ~1250) each call it for their embed op. The
  target program's inline dict, which was the only place that named `vit.vmeta`, is gone.
- New `tests/test_ds41_draft_binds.py`: 4 hardware-free tests over the two modules' source.

Nothing was committed. `goals/vision-tower/PROGRESS.md` untouched. No card, no `typhon.lan`, no
deploy touched. No `CHANGELOG.md` entry: the crash sat in unreleased code (vision support landed in
this same unreleased cycle), so no reader has a version where it worked. There is also no
`/tmp/option-a-vmeta-order.patch`: the table-reorder idea was raised in this task, rejected on the
arithmetic above, and never entered the working tree, so there was nothing to revert.

## Why the fix is correct

`_op` resolves a recipe's persistent inputs in this order: the names dict, `self.w[f"l{layer}.{n}"]`,
`self.w[n]`, `self.io`, `self.consts`; anything else raises `unbound`. `vit.vmeta` is a step table
(`_Tables.add`, model.py:225) and appears in none of those dicts, so it reaches a launch only
through the names dict. `embed_graph` (layers.py:259-266) declares it whenever `dims.vision`, and
`Dims.of` copies `vision` from the config, so the draft shapes declare it too. `vit.align` and
`vit.delims` do resolve without a name: `VisionTower` registers the aligner region as a model buffer
(vision.py:221) and `prepare_vision` returns `delims`, which the loader stores as `vit.delims`
(model.py:583). One builder for both programs is what keeps the two from diverging again.

## Draft-op audit

Inputs below are the literals each graph builder reads, through its callees in `layers.py`.

| Draft op | Graph | `vit.*` inputs | Reads `tok`? | Bound in `_draft_program`? |
|---|---|---|---|---|
| embed | `embed_graph` | `vit.align`, `vit.delims`, `vit.vmeta` | yes | was: no `vit.vmeta`. Now yes, via `_embed_names` |
| attn | `draft_attention_graph` | none | no | yes (all names already passed) |
| ffn | `ffn_graph(self.d_draft, T)` | none | yes (`rg_moe_route_vl_f32`, layers.py:537-544) | yes: `"tok": t("tok")` |
| head | `head_graph` | none | no | yes |
| markov | `markov_graph` | none | no | yes |
| inject | `inject_graph` | none | no | not a draft op: the target program runs it (model.py:1175) |

Notes:

- `self.d_draft = replace(self.d, experts=..., top=...)` keeps `vision`, so the draft FFN does build
  the `router_bias_vl` node, and it does bind `tok`. Its `l{n_layers+k}.router_bias_vl` weight comes
  from `prepare_layer`, which falls back to the plain `ffn.gate.bias` when the checkpoint has no
  `bias_vl` for that stage (weights.py:363-372).
- `engram_graph` also has a vision branch (layers.py:290, `rg_vit_zero_g_f32` reads `tok`). Draft
  stages run no Engram graph, so it stays a target-only bind, and `_program` names `tok` for it.
- No other graph with a `vision` branch is reachable from `_draft_program`. `embed_graph` was the
  only missing bind: nothing else should raise `unbound` at the next vision+DSpark build.

## Can a stale `vit.vmeta` reach a draft step? No

Four places decide it:

1. `vit.vmeta` is the third table `_Tables` lays out (model.py:222-225), after `tok` and `meta`. Its
   offset is `round_up(4T, 256) + 256`: 512 for every shape with T ≤ 64.
2. The two tables `_fill` writes whole, `cmp_blocks1` and `cmp_blocks2`, are added far later
   (model.py:263), after four 512·T-byte rope tables and the store, slot, row and page tables. Their
   lowest byte is ≥ 16 KiB for T = 8, so `vit.vmeta` never sits past the mark.
3. The loop at model.py:289-293 builds the complement of those two whole ranges, not a prefix, so
   the first zero range runs from 0 to `off[cmp_blocks1]` and covers `vit.vmeta`. `fill` zeroes every
   zero range at the top of each call (mod.rs:273-275) and then writes all 8 entries of `vit.vmeta`
   unconditionally — 4 from the step's media, 4 zeros (mod.rs:841-846, tables.rs:16-18).
4. `fill_draft` zeroes the whole host image before it writes its own tables (mod.rs:911), and the
   upload takes that shape's `nbytes` (gaudi_ds41.rs:924). A draft step's `vit.vmeta` is therefore
   (0,0,0,0), `vit_merge.c:32` gives `span = 0`, and the merge node is a plain x-to-out copy.

`fill` also picks `vit.vmeta` from `model.media` and the step's positions (mod.rs:825-841), never
from the token table, so a marker token in `tok` — a stray 129264, or a draft block padded with the
noise token — cannot start a merge. No change to the table order or the zero-range rule was needed,
and none is in this diff.

About the earlier card probe: it built the table image by hand, so neither `fill` nor `fill_draft`
ran, and it left `vit.vmeta` unset. That state cannot be produced by the fills. Its failure mode is
a probe artifact, not production staleness. The probe's `0x13200` is a device address, not an offset:
0x13000 + 512 = 0x13200, which is item 1's 512.

## Checks run on this mac

| Check | Result |
|---|---|
| `uv run --no-sync ruff check .` | `All checks passed!` |
| `uv run --no-sync ty check` | `All checks passed!` |
| `pytest -q tests/test_ds41_draft_binds.py` | 4 passed |
| The guard against the pre-fix code (fix stashed, guard kept) | 2 failed, 2 passed. `test_every_vision_graph_input_resolves` names `vit.vmeta`; `test_a_step_table_input_is_bound_in_the_shared_builder` reports "the programs have no shared embed builder" |
| CI hardware-free subset, `--continue-on-collection-errors` | 69 failed, 234 passed, 10 skipped, 75 errors. With the fix reverted: 71 failed, 232 passed, 10 skipped, 75 errors — the only difference is the 2 guard tests |
| The subset without `--continue-on-collection-errors` | did not run: 75 collection errors abort the session |

**The hardware-free subset did not really run here.** 133 collection errors are all one line:
`ImportError: cannot import name 'CachePool' from 'resin._resin'` — `resin/_resin.abi3.so` is from
Nov 17, older than HEAD (41f6017). `uv run python scripts/rust_build_and_types.py` did not fix it:
the build stops in cargo with 14 errors in `resin-py` — an unresolved `crate::http_replicas` import,
one `cannot find http_replicas in the crate root`, and 12 `cannot find module or crate libc` — under
`--features gaudi`. I left that alone: fixing the host build is outside this task. Every failing
test traces to that import (or to `crypto is not defined` in a node test). So
`test_deepseek_v41_drafting.py`, `test_deepseek_v41_native_fill.py`, `test_gaudi_step_program.py`
and the other engine tests never ran; CI or a card host must. `cargo clippy` and `cargo test` were
not run either.

## What the guard covers

`tests/test_ds41_draft_binds.py` reads `model.py`, `layers.py` and `vision.py` as text, so it needs
no card, no checkpoint and no Rust extension — the one hardware-free form available, since listing
a recipe's persistent inputs needs a Synapse build.

- Every `vit.*` input the language-model graphs declare is a weight, a VisionTower buffer, or a
  table named in `_embed_names`.
- The table-backed ones (`vit.vmeta`) are exactly the ones `_embed_names` names, both programs call
  `_embed_names(s, head)`, and neither program names a `vit.*` itself.
- Every table `_embed_names` names is one `_Tables` lays out.
- The vision router's `tok` read (`ffn_graph`) is bound by every program that runs it, the draft
  program included.

Limits: the check reads source text, so it cannot see a name built at runtime, and a graph reached
through a computed recipe key (the target program's attention launches) is outside its view.

## Residual risk for the card run

1. The build has never run. Relaunch with `--spec-draft-n-max 3 -c 262144` and confirm the T=8 draft
   program compiles and `vit.vmeta` binds for every draft shape (T = 8, 16, 32, 64).
2. Nothing yet proves a draft step merges nothing. One check would: ask about an image, then compare
   a draft-on run against `--spec-draft-n-max 0` for the same seed and prompt.
3. The draft FFN routes an image-span anchor with `router_bias_vl` when the anchor token is the
   marker (draft `tok` holds anchors plus noise tokens, mod.rs:905-910). Text-only runs cannot show
   a difference. The reference drafts from a text position, so matching it needs a card comparison.
4. The engine tests still have to run where `resin._resin` builds.
