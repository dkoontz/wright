// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: RMSNorm over the rows of a column (the tower uses it with 1024 rows), kept
// in f32 for the next GEMM but rounded through bf16 like the reference (inference/vision.py RMSNorm:
// x.float() * rsqrt(mean + eps) times the weight, cast back to bf16).
// tensors: 0 x (H, n) f32  1 w (H) f32 | 2 out (H, n) f32
// params: eps. index space: [n]
#include "common.h"

void main(tensor x, tensor w, tensor out, float eps)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int H = get_dim_size(x, 0);
    const float ih = 1.0f / (float)H;
    DECL_IDX(IDX)
    for (int c = off[0]; c < end[0]; c++) {
        float64 acc = 0.0f;
        int5 cc = {0, c, 0, 0, 0};
        for (int i = 0; i < H; i += 64) {
            cc[0] = i;
            const float64 v = v_f32_ld_tnsr_b(cc, x);
            acc = v_f32_mac_b(v, v, acc);
        }
        float64 ss;
        NL_REDUCE_ADD(acc, IDX, ss);
        const float64 r = nl_rsqrt(ss * ih + eps);
        for (int i = 0; i < H; i += 128) {
            float128 p;
            cc[0] = i;
            p.v1 = v_f32_ld_tnsr_b(cc, x) * r * v_f32_ld_tnsr_b((int5){i, 0, 0, 0, 0}, w);
            cc[0] = i + 64;
            p.v2 = v_f32_ld_tnsr_b(cc, x) * r * v_f32_ld_tnsr_b(cc, w);
            const float128 back = convert_bfloat128_to_float128(
                v_convert_f32_to_bf16_all_b(p, SW_RHNE | SW_LINEAR), SW_LINEAR);
            cc[0] = i;
            v_f32_st_tnsr(cc, out, back.v1);
            cc[0] = i + 64;
            v_f32_st_tnsr(cc, out, back.v2);
        }
    }
}
