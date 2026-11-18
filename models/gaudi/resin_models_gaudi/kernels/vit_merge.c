// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: the embedding graph's cast embeddings with one image's token span merged in.
// The span is the reference's layout (inference/image_processor.py image_token_types): a start slot,
// then nllm_h rows of nllm_w IMAGE slots and a newline slot, and an end slot; IMAGE slots take
// aligner rows in reading order and the other slots take the three learned delimiter embeddings.
// meta[0] is the span's chunk-relative first column (-1: no image in this step, so every column is a
// plain copy); every other column copies through (the fill guarantees the span lies inside the
// chunk, so only the bound check remains).
// tensors: 0 e (5120, T) f32  1 align (5120, L) f32  2 delimiters (3, 5120) bf16 [start, newline,
//          end]  3 meta (8,) i32 [column, nllm_h, nllm_w, aligner row base, ..] | 4 out (5120, T) f32
// index space: [40, T]
#include "common.h"

void main(tensor e, tensor align, tensor delims, tensor meta, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int H = get_dim_size(e, 0), T = get_dim_size(e, 1);
    int5 mc = {0, 0, 0, 0, 0};
    const int start = s_i32_ld_g(gen_addr(mc, meta));
    int h = 0, w = 0, base = 0, span = 0;
    if (start >= 0) {
        mc[0] = 1;
        h = s_i32_ld_g(gen_addr(mc, meta));
        mc[0] = 2;
        w = s_i32_ld_g(gen_addr(mc, meta));
        mc[0] = 3;
        base = s_i32_ld_g(gen_addr(mc, meta));
        span = h * (w + 1) + 2;
    }
    for (int col = off[1]; col < end[1]; col++) {
        const int j = start >= 0 ? col - start : -1;
        int d = -1, row = -1;
        if (j >= 0 && j < span && col < T) {
            d = 0;
            if (j == span - 1)
                d = 2;
            else if (j > 0) {
                const int r = (j - 1) / (w + 1), c = (j - 1) % (w + 1);
                if (c == w)
                    d = 1;  // the newline slot
                else
                    row = base + r * w + c;
            }
        }
        for (int i = 128 * off[0]; i < end[0] * 128; i += 128) {
            if (row >= 0) {
                int5 c = {i, row, 0, 0, 0};
                v_f32_st_tnsr((int5){i, col, 0, 0, 0}, out, v_f32_ld_tnsr_b(c, align));
                c[0] += 64;
                v_f32_st_tnsr((int5){i + 64, col, 0, 0, 0}, out, v_f32_ld_tnsr_b(c, align));
            } else if (d >= 0) {
                const bfloat128 q = v_bf16_ld_tnsr_b((int5){i, d, 0, 0, 0}, delims);
                const float128 v = convert_bfloat128_to_float128(q, SW_LINEAR);
                v_f32_st_tnsr((int5){i, col, 0, 0, 0}, out, v.v1);
                v_f32_st_tnsr((int5){i + 64, col, 0, 0, 0}, out, v.v2);
            } else {
                int5 c = {i, col, 0, 0, 0};
                v_f32_st_tnsr(c, out, v_f32_ld_tnsr_b(c, e));
                c[0] += 64;
                v_f32_st_tnsr(c, out, v_f32_ld_tnsr_b(c, e));
            }
        }
    }
}
