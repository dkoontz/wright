// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// SwiGLU kept in f32 (the DeepSeek-V4.1 vision MLP feeds an f32 GEMM): out = silu(g) * u,
// with gu = [g (F) | u (F)] rows. See swiglu.c, whose bf16 sigma-order output this mirrors in f32.
// tensors: 0 gu (2F, T) f32 | 1 out (F, T) f32. index space: [F/64, T]
#include "common.h"

void main(tensor gu, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int F = get_dim_size(out, 0);
    for (int t = off[1]; t < end[1]; t++)
        for (int i = off[0]; i < end[0]; i++) {
            const int r = 64 * i;
            const float64 g = v_f32_ld_tnsr_b((int5){r, t, 0, 0, 0}, gu);
            const float64 u = v_f32_ld_tnsr_b((int5){r + F, t, 0, 0, 0}, gu);
            v_f32_st_tnsr((int5){r, t, 0, 0, 0}, out, nl_silu(g) * u);
        }
}
