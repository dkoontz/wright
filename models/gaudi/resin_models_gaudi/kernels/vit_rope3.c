// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: the QKV GEMM's output (3072, n) f32 (q's 1024 rows, then k's, then v's;
// row 64*h + e is head h's dim e) into the attention's operands q, k and v as (64, n, 16) bf16, whose
// memory is what sdpa_recomp_fwd_bf16 reads as dims (64, n, 16, 1): element d + 64*(c + n*h). Stock
// bf16 tensors are linear, so a 128-element store covers one head's two consecutive tokens.
// q and k take the tower's 2D RoPE: the reference (inference/vision.py apply_rotary) rotates head dim e
// by the pair (e, e + 32): out[e] = x[e] cos_e - x[e+32] sin_e and out[e+32] = x[e+32] cos_e + x[e] sin_e,
// in f32. One 64-lane vector holds a whole head, so the pair is the two 32-lane halves: out = x*cs +
// swap_halves(x)*sn, with cs the 32 cosines twice and sn the sines negated for dims 0..31.
// An odd last column's pair store writes 64 elements of its own allocation's tail, which sdpa never reads.
// tensors: 0 qkv (3072, n) f32  1 cs (64, n) f32  2 sn (64, n) f32
//        | 3 q (64, n, 16) bf16  4 k (64, n, 16) bf16  5 v (64, n, 16) bf16
// params: H (heads). index space: [ceil(n / 2), 3H] (token pair, head of q|k|v rows / 64)
#include "common.h"

static inline float64 rot64(float64 x, float64 co, float64 si)
{
    return v_f32_mac_b(SWAP_HALVES(x), si, x * co);
}

static inline void store_pair(tensor out, int c, int h, float64 a, float64 b)
{
    float128 p;
    p.v1 = a;
    p.v2 = b;
    const int5 oc = {0, c, h, 0, 0};
    v_bf16_st_tnsr(oc, out, v_convert_f32_to_bf16_all_b(p, SW_RHNE | SW_LINEAR));
}

void main(tensor qkv, tensor cs, tensor sn, tensor q, tensor k, tensor v, int H)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int n = get_dim_size(q, 1);
    for (int p = off[0]; p < end[0]; p++) {
        const int c = 2 * p, c1 = c + 1 < n ? c + 1 : c;
        int5 cc = {0, c, 0, 0, 0};
        const float64 co0 = v_f32_ld_tnsr_b(cc, cs), si0 = v_f32_ld_tnsr_b(cc, sn);
        cc[1] = c1;
        const float64 co1 = v_f32_ld_tnsr_b(cc, cs), si1 = v_f32_ld_tnsr_b(cc, sn);
        for (int h = off[1]; h < end[1]; h++) {
            const int which = h / H, head = h % H;
            const tensor out = which == 0 ? q : which == 1 ? k : v;
            int5 ac = {1024 * which + 64 * head, c, 0, 0, 0};
            const float64 a = v_f32_ld_tnsr_b(ac, qkv);
            ac[1] = c1;
            const float64 b = v_f32_ld_tnsr_b(ac, qkv);
            if (which < 2) {
                store_pair(out, c, head, rot64(a, co0, si0), rot64(b, co1, si1));
            } else {
                store_pair(out, c, head, a, b);
            }
        }
    }
}
