# Story 2 (one image, one question) — attempt 1 handoff

Date: run on typhon, repo `~/inference/wright-vision/ds4.1/repo` (rsync'd from mac
`~/dev/wright`). All code below is committed in the mac working tree and copied to
typhon (verified byte-identical via rsync staging `/tmp/wsync`).

## Implemented and believed working

- **Flags/config**: `deploy/models.py` media=True for deepseek_v41; `config.py`
  vision/image_token_id detection; `weights.py` router_bias_vl.
- **Rust (built into the venv on typhon OK)**: `check_plan` media (≤1 image),
  `set_media`/`lead()` vision side, step-frame transport (STEP_HEAD 20, aligner
  bytes), follower `apply_vision`, Ds41Fill marker + vmeta table + engram masking,
  `moe_route_vl` bias selection. `cargo build` clean on typhon.
- **LM-side kernels**: `vit_merge.c` (span merge into embeddings), `vit_zero(_g).c`
  (engram value masking), `moe_route_vl.c`, eg_gate marker support. Geometry
  dispatches in `glue.cpp`. Written, NOT yet numerically tested.
- **Vision tower** `deepseek_v41/vision.py`: graph per (n_h, n_w),
  npad = ceil(n/64)*64 columns everywhere (padding carries patch bias, cos 1,
  sin 0; unread results). Blocks: ml4_norm → wqkv gemm → `vit_rope3` (2D rope,
  bf16 q/k/v (64, npad, 16, 1)) → `sdpa_recomp_fwd_bf16` → reshape →
  **batch_gemm** with `wo4` (64, 1024, 16) (wo columns permuted at load:
  `wo.reshape(1024,16,64).transpose(1,0,2)` — F-order upload) → `vit_hsum`
  (+ wo.b) → att. Aligner: `vit_unfold` → w1 gemm (columns reordered at load so
  rows are f' = c + 1024·e) → `vit_gelu` → w2 gemm → `vit_copy` → `vit.align`.
  `VisionTower.forward` uploads padded patches/cs/sn (row-major numpy:
  (npad, 588) and (npad, 64) — the synapse memory is dim0-fastest).
- Debug kernels `vit_dump.c` (+ generic geometry) exist for probes.

## Verified numerics (typhon, `vit_bisect.py` = tower path, fresh RESIN_GAUDI_CACHE)

| grid (nl) | blocks 0 | blocks 1 | blocks 2 |
|---|---|---|---|
| 2x2 (nl=1) | 3.9e-7 | 0.100 | NaN |
| 3x3 (nl=1) | 3.9e-7 | 0.141 | NaN |
| 4x4 (nl=4) | **0.780** | 0.850 | NaN |
| 5x5 (nl=4) | **0.803** | 0.840 | NaN |

- blocks-1 error is finite and small on nl=1 grids (missing/extra per-head
  projection error scale); blocks-2 NaN — unexplained, may follow from blocks-1.
- **Device chain itself is PROVEN correct at 4x4 nl=4** by identity probes
  (`~/probe13.py`, direct `build_graph` + manual bind, weights converted with
  `t.to(torch.float32).numpy()`): full blocks-0 aligner err **3.7e-7**;
  copy-only 0.0; unfold-only 1.3e-7; real w1 gemm (w2=I) 2.4e-7; real w2 gemm
  (w1=select) 2.5e-7.

## The open contradiction (start here)

`~/probe14.py` (probe13 + VisionTower/Shim + `prepare_vision` weights) and
`~/probe15.py` (manual bind, but weights from `prepare_vision`) BOTH give err
**1.29** at 4x4 blocks-0, while probe13 (identical graph/buffers, weights
converted via torch `.to(float32)`) gives **3.7e-7**. Elementwise
`np.abs(tensors[k] - prepped[k]).max() == 0.0` for all 7 blocks-0 weight keys;
dtypes (float32) and shapes match; `prog.persistent` is the expected 11 names.
`vit_bisect.py` (tower + prepare) gives yet another deterministic value, 0.78.
So THREE deterministic results (0.78 / 1.29 / 3.7e-7) from supposedly identical
device work. Suspects ranked:
1. `prepare_vision`/`bf16_to_f32` producing arrays whose *memory bytes* differ
   from the logical values compared (e.g. an F-order/non-contiguous array that
   `h2d` uploads differently — check `np.ascontiguousarray` coverage inside
   `prepare_vision`, esp. `w1.transpose(0,2,1)` and `out["delims"]` uint16).
2. Region upload ordering/size in the tower loop (`dev.malloc(arr.nbytes)` with
   no 256-byte minimum in vit_bisect/probe14; compare `upload._plain`'s
   `max(a.nbytes, min_alloc)`).
3. Something in `VisionTower.__init__` (memset32 word-vs-byte semantics of
   `align`) — probe15 still failed with tower removed, so this is LOW.

## Exact commands (on typhon)

```bash
cd ~/inference/wright-vision/ds4.1/repo
# bisect (grid via env; args = BLOCKS values; prints per-block nan/err):
NH=4 NW=4 RESIN_GAUDI_CACHE=/tmp/vcX PATH=$HOME/.local/bin:$PATH \
  .venv/bin/python ~/vit_bisect.py 0 1 2
# identity probes (MODE=copy|unfold|w1real|w2real|real, SRC=prep optional):
MODE=real RESIN_GAUDI_CACHE=/tmp/vcX PATH=$HOME/.local/bin:$PATH .venv/bin/python ~/probe13.py
RESIN_GAUDI_CACHE=/tmp/vcX PATH=$HOME/.local/bin:$PATH .venv/bin/python ~/probe14.py  # tower path, prepped weights
RESIN_GAUDI_CACHE=/tmp/vcX PATH=$HOME/.local/bin:$PATH .venv/bin/python ~/probe15.py  # manual bind, prepped weights
# after python edits, rsync from mac:
rsync -a models/gaudi/resin_models_gaudi/deepseek_v41/vision.py \
  models/gaudi/resin_models_gaudi/kernels/*.c \
  models/gaudi/resin_models_gaudi/synapse/native/glue.cpp \
  dkoontz@typhon.lan:/tmp/wsync/ && ssh dkoontz@typhon.lan 'R=~/inference/wright-vision/ds4.1/repo;
  cp /tmp/wsync/vision.py $R/models/gaudi/resin_models_gaudi/deepseek_v41/
  cp /tmp/wsync/*.c $R/models/gaudi/resin_models_gaudi/kernels/
  cp /tmp/wsync/glue.cpp $R/models/gaudi/resin_models_gaudi/synapse/native/'
# rebuild the rust ext only when rust changes:
PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH .venv/bin/maturin develop --uv --generate-stubs
```

## State of typhon

- Repo files current (vision.py incl. npad + wo4 transpose(1,0,2) + fixed
  uploads; vit_hsum.c, vit_dump.c, glue.cpp geometries). Rust extension built
  earlier (marker/vmeta/step-frame code) — rebuild after any rust edit.
- No servers running; cards idle. Junk recipe caches `/tmp/vc[a-l]`; use a fresh
  dir per run (kernel/glue digests auto-rebuild the native lib).
- Scripts: `~/vit_bisect.py` (grid env NH/NW), `~/probe{4..15}.py`.
- `~/vit_bisect.py` still has a debug `_Graph._record` print hook (harmless).

## Rules learned (do not re-derive)

- sdpa_recomp_fwd_bf16: q,k,v,o dims (64, tokens, heads, 1); token-major memory
  linear(d,t,h,s)=d+64(t+Tq(h+H s)); out same (probe11 labels were swapped —
  trust this line).
- batch_gemm (params `??`=False,True): A(K,M,S) B(K,N,S) → C(N,M,S),
  C[n,m,s]=Σ_k A[k,m,s]B[k,n,s], declared-dim memory; OK with small dims (probe9).
- gelu/softmax/silu/rms_norm builtins fail (status 26); custom kernels required.
- No RMW: a node may write a persistent tensor only as its sole output; dead
  nodes are eliminated.
- Debug-graph quirk: a kernel writing a PERSISTENT tensor may not read a GEMM
  output in small graphs (status 26) — an artifact; production graphs compile
  fine. Do not chase; dump only kernel-produced tensors.
- h2d uploads the numpy array bytes as-is: pass arrays in device memory order
  (dim0-fastest = numpy F-order; `loading/upload.py::_plain` does NOT transpose).
- Kernel GUIDs are `rg_<file-stem>_f32`; kernels auto-globbed from kernels/*.c;
  geometry dispatch by prefix in `glue.cpp` `geom_for`.

## Recommended next steps (in order)

1. Resolve the 0.78/1.29/3.7e-7 contradiction: in probe13-style and
   probe15-style scripts, d2h each bound weight region and hash the bytes; the
   first mismatching region names the bug (compare with `np.frombuffer` of the
   source arrays; check `prepare_vision` `ascontiguousarray` coverage). Fix
   `prepare_vision` to emit C-contiguous device-order arrays.
2. Re-run the bisect table; expect 4x4/5x5 blocks-0 ≈ 4e-7. Then fix blocks≥1:
   verify wo4 bytes the same way, then rope3 cs/sn signs, then sdpa scale.
   Blocks-2 NaN probably dies with blocks-1.
3. Verify the LM merge side: run one prefill with a 3x3 image via the real
   runner and check merged embeddings at image_token_id positions (or extend
   `test_ds41_vision.py`), then vit_zero/moe_route_vl via engram-gate equality.
4. Bring up the server (`scripts/serve_local.py --model deepseek_v41-gaudi2` or
   `uv run wright --model <ckpt>`), curl a base64 PNG + question, run
   `scripts/check_server.py --image`; capture the story's four evidence items.
5. Write `MODIFICATIONS.md` entries for the upstream Rust files touched, update
   CHANGELOG, commit as the user, `worker_done`.
