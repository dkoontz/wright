// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: sum the head slots of the batched output projection.
// sdpa's output is (dim, token, head) slot-major, so wo runs as one batch_gemm per head
// (each head's 64 dims against wo4's slice, the weight's columns permuted at load into the
// slot order e + 64 * (m + M * h)). This kernel adds the head partials and the bias:
// out(m, t) = bias(m) + sum_h x(m, t, h). A 64-lane vector covers the hidden block.
// tensors: 0 x (M, n, H) f32  1 bias (M) f32 | 2 out (M, n) f32
// params: H and n (a stream tensor's dims are not readable in-kernel). The index space is rank 1,
// M / 64 * n cells (a rank-2 space loses cells at member chunk boundaries; see vit_rope3.c).
#include "common.h"

void main(tensor x, tensor bias, tensor out, int H, int ntok)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    for (int u = start; u < stop; u++) {
        const int b = u / ntok, t = u - b * ntok;
        float64 a = v_f32_ld_tnsr_b((int5){64 * b, 0, 0, 0, 0}, bias);
        for (int h = 0; h < H; h++) a += v_f32_ld_tnsr_b((int5){64 * b, t, h, 0, 0}, x);
        v_f32_st_tnsr((int5){64 * b, t, 0, 0, 0}, out, a);
    }
}
