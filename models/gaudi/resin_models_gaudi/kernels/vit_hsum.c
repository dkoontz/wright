// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: sum the head slots of the batched output projection.
// sdpa's output is (dim, token, head) slot-major, so wo runs as one batch_gemm per head
// (each head's 64 dims against wo4's slice, the weight's columns permuted at load into the
// slot order e + 64 * (m + M * h)). This kernel adds the head partials and the bias:
// out(m, t) = bias(m) + sum_h x(m, t, h). A 64-lane vector covers the hidden block.
// tensors: 0 x (M, n, H) f32  1 bias (M) f32 | 2 out (M, n) f32
// params: H (a stream tensor's dims are not readable in-kernel). index space: [M / 64, n]
#include "common.h"

void main(tensor x, tensor bias, tensor out, int H)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int b = off[0]; b < end[0]; b++) {
        const float64 bv = v_f32_ld_tnsr_b((int5){64 * b, 0, 0, 0, 0}, bias);
        for (int t = off[1]; t < end[1]; t++) {
            float64 a = bv;
            for (int h = 0; h < H; h++) {
                a += v_f32_ld_tnsr_b((int5){64 * b, t, h, 0, 0}, x);
            }
            v_f32_st_tnsr((int5){64 * b, t, 0, 0, 0}, out, a);
        }
    }
}
