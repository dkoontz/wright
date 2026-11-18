// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision debug: dump one head slot (dim 2 index) of a (rows >= 128, columns, slots)
// tensor into a (rows, columns) f32 region. See vit_dump.c.
// tensors: 0 src (rows, cols, slots) f32 | 1 out (rows, cols) f32
// params: slot. index space: [rows / 128, cols]
#include "common.h"

void main(tensor src, tensor out, int slot)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int b = off[0]; b < end[0]; b++) {
        for (int col = off[1]; col < end[1]; col++) {
            const int5 c = {128 * b, col, slot, 0, 0};
            v_f32_st_tnsr((int5){128 * b, col, 0, 0, 0}, out, v_f32_ld_tnsr_b(c, src));
            v_f32_st_tnsr((int5){128 * b + 64, col, 0, 0, 0}, out,
                          v_f32_ld_tnsr_b((int5){128 * b + 64, col, slot, 0, 0}, src));
        }
    }
}
