// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision debug: dump one slot (dim 2 index) of a (64, columns, slots, 1) f32 tensor
// into a (64, columns) region, one column per member. See vit_dump.c.
// tensors: 0 src (64, cols, slots, 1) f32 | 1 out (64, cols) f32
// params: slot. index space: [cols]
#include "common.h"

void main(tensor src, tensor out, int slot)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int c = off[0]; c < end[0]; c++)
        v_f32_st_tnsr((int5){0, c, 0, 0, 0}, out,
                      v_f32_ld_tnsr_b((int5){0, c, slot, 0, 0}, src));
}
