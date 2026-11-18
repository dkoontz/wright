// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: one quarter (q or k) of the QKV GEMM's output (3072, n) f32 into the
// attention's operand. The consumer wants (64, n, H, 1) bf16, element d + 64*(c + n*h), but a bf16
// tensor store moves 128 lanes along dim 0, so the operand is written as (128, n*H/2) bf16, whose
// element e + 128*y holds dims d of token c = 2t, 2t + 1 of head h at y = t + (n/2)*h (the reshape
// into (64, n, H, 1) is linear and leaves the memory as is). Row 64*h + e of qkv's quarter is head
// h's dim e; `base` selects the quarter (0 for q's 1024 rows, 1024 for k's).
// The reference (inference/vision.py apply_rotary) rotates head dim e by the pair (e, e + 32):
// out[e] = x[e] cos_e - x[e+32] sin_e and out[e+32] = x[e+32] cos_e + x[e] sin_e, in f32. One 64-lane
// vector holds a whole head, so the pair is the two 32-lane halves: out = x*cs + swap_halves(x)*sn,
// with cs the 32 cosines twice and sn the sines negated for dims 0..31.
// tensors: 0 qkv (3072, n) f32  1 cs (64, n) f32  2 sn (64, n) f32 | 3 out (128, n*H/2) bf16
// params: base (0 or 1024), n / 2 (a stream tensor's dims are not readable in-kernel)
// The index space is rank 1 (H * n / 2 cells, flat) and the kernel decodes (h, t) itself. A
// rank-2 space here loses cells: synapse splits the flattened space into ~74 member chunks and
// a chunk whose end lands on a column edge decodes with end[0] <= off[0], so a rectangular loop
// skips its cells (observed: head rows 1..5 never written, any npad).
#include "common.h"

static inline float64 rot64(float64 x, float64 co, float64 si)
{
    return v_f32_mac_b(SWAP_HALVES(x), si, x * co);
}

void main(tensor qkv, tensor cs, tensor sn, tensor out, int base, int nhalf)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    for (int u = start; u < stop; u++) {
        const int h = u / nhalf, t = u - h * nhalf;
        int5 ac = {base + 64 * h, 2 * t, 0, 0, 0};
        float128 p;
        int5 cc = {0, 2 * t, 0, 0, 0};
        p.v1 = rot64(v_f32_ld_tnsr_b(ac, qkv), v_f32_ld_tnsr_b(cc, cs),
                     v_f32_ld_tnsr_b(cc, sn));
        ac[1]++;
        cc[1]++;
        p.v2 = rot64(v_f32_ld_tnsr_b(ac, qkv), v_f32_ld_tnsr_b(cc, cs),
                     v_f32_ld_tnsr_b(cc, sn));
        v_bf16_st_tnsr((int5){0, t + nhalf * h, 0, 0, 0}, out,
                       v_convert_f32_to_bf16_all_b(p, SW_RHNE | SW_LINEAR));
    }
}
