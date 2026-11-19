# Story 04 verify 4: the abuf fix does NOT stop the second writer — FAIL at the
# acceptance probe; no boot used

Worker: story 04 round 4 verify (task_2fbc14aaff33), typhon.lan, tree at a271854
plus the uncommitted `vit.abuf` fix in `deepseek_v41/vision.py`. Evidence:
`goals/vision-tower/evidence/story04/verify4/` (and `verify3/acceptance.log`).
Server NOT booted (the probe rule). Cards at 8 x 768 MiB, no processes. Nothing
committed.

## 1. CPU guards (mac)

| Check | Result |
|---|---|
| `pytest tests/test_ds41_multimage_vision.py tests/test_ds41_draft_binds.py tests/test_purge_typhon_deploy_script.py` | 18 passed |
| `ruff check .`, `ty check` | clean |

One guard added, in the test's source-reading style:
`test_the_final_aligner_gemm_writes_a_persistent_staging_buffer` pins the fix shape
(`a2 = g.input("vit.abuf", ...)`, the GEMM writes it, the copy stays, `ABUF_COLS =
MAXLL + 1024`). The verify3 probe scripts needed ruff import fixes to make
`ruff check .` pass; no other file touched.

## 2. Acceptance probe (one card, no boot): FAIL

`verify4/acceptance_probe.py` (writer_probe.py stage A, adapted to bind
`vit.abuf`). The assertion: after TWO stacked 6x9 launches (base 0, then base 6),
columns 0..5 still hold launch 1's rows. Result (`verify3/acceptance.log`):

```
A: columns 0..5 after launch 2: 6 trampled [0, 1, 2, 3, 4, 5]; sentinel kept in
   617 cols first=[407, ...]
```

Byte-identical signature to the UNFIXED tree's `verify3/writer.log`: launch 2
tramples columns 0..406, keeps the sentinel only from 407.

## 3. Witness: what still happens (`verify4/abuf_witness.log`)

One launch at base 6, align sentinel-filled, abuf zeroed:

- `vit.abuf` holds launch 2's GEMM rows exactly (6 nonzero columns), and
  `align[6] == abuf[0]` — the staged GEMM and the copy are both CORRECT.
- `align` STILL loses 407 columns (0..406) to the launch. `align[0] != abuf[0]`:
  the trampler is NOT the final GEMM writing through its bind.

So the diagnosis's premise was wrong: binding `a2` removes the copy-source path
but NOT the trampling. The a2bound.log witness mini-graph (gemm->gemm->copy only)
was clean; the FULL tower still tramples, so the writer is another node. Round 3's
`tailcopy*.log` bisect already localized it: `unfold + a1gemm` together lose 31
columns outside the copy's own (neither alone does), and gelu on the a1 output
extends the span. That, plus the span scaling with the grid's VIT-token count,
points at the a1 GEMM / gelu region (or their workspace), not at a2.

## 4. State at hand-off

- Zero boots used. Server never started; `hl-smi` 8 x 768 MiB; no wright/python.
- The abuf fix: kept in the tree, uncommitted. It is provably harmless (copy and
  staging are correct) but does NOT fix the story. Keeping it is the coordinator's
  call; reverting it is one `git checkout` of vision.py.
- Story 04 stays OPEN. Next lead: bisect inside the a1-GEMM/gelu span of the real
  tower graph (tailcopy2 shows `unfold+a1gemm` alone tramples 31 columns beyond
  the copy's); check `rg_gemm`'s workspace/store geometry against the bound
  align section, and whether making `a` (the a1 GEMM output) a bound buffer with
  headroom — the same treatment as a2 — moves the trampling with it.

## 5. Retro (5 lines)

1. The second writer was never the a2 GEMM alone: binding it fixed its own output
   (abuf holds the rows, the copy lands them at base) and the trampling stayed.
2. a2bound.log misled round 3: its mini-graph dropped the nodes (unfold, a1 GEMM,
   gelu) that actually produce the trampling.
3. The span 0..406 with the sentinel surviving from 407 is bit-identical to the
   pre-fix runs, so no code path of the fix is on the failure's path.
4. tailcopy2's `unfold+a1gemm` = 31 trampled columns (neither node alone: 0) is
   the strongest untouched lead in the evidence set.
5. Zero boots spent: the probe rule did its job in ~40 minutes of card time.
