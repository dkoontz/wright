// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: zero an image column's Engram value rows in the all-gathered kv, so an image
// takes no Engram part. The gate needs no mask: eg_gate_g's out = h + gate * value, so a zero value
// erases the contribution whatever the gate computes (the reference masks the gate itself,
// inference/engram.py:364). kv is (5H / R, T, R), the ranks' slices of kv's rows as an all-gather
// leaves them (row j of token t at (j % C, t, j / C), C = 5H / R a multiple of 64). The gate graph's
// node owns the kv as its output (a node cannot also read it), so the all-gather's work of the same
// step stands before this kernel as written memory. A 64-lane store covers 64 whole rows, and the
// value rows begin at 4H, a multiple of the gathered row block.
// tensors: 0 tok (T,) i32 | 1 kv (the output, layout above)
// params: marker (the image token id). index space: [T, 1]
#include "common.h"

void main(tensor tok, tensor kv, int marker)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    if (marker <= 0)
        return;
    const int C = get_dim_size(kv, 0);
    const int H = get_dim_size(kv, 0) * get_dim_size(kv, 2) / 5;
    for (int t = off[0]; t < end[0]; t++) {
        if (s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, tok)) != marker)
            continue;
        for (int j = 4 * H; j < 5 * H; j += 64) {
            const int5 c = {j % C, t, j / C, 0, 0};
            v_f32_st_tnsr(c, kv, (float64)0.0f);
        }
    }
}
