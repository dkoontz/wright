// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision debug: the vit_dump of a bf16 tensor (the rope kernel's q, k, v).
// tensors: 0 src (rows, n) bf16 | 1 out (rows, n) f32 (the output: this kernel writes its columns)
// index space: [rows / 128, n]
#include "common.h"

void main(tensor src, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int b = off[0]; b < end[0]; b++) {
        for (int col = off[1]; col < end[1]; col++) {
            const float128 p =
                convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){128 * b, col, 0, 0, 0}, src),
                                              SW_LINEAR);
            int5 c = {128 * b, col, 0, 0, 0};
            v_f32_st_tnsr(c, out, p.v1);
            c[0] += 64;
            v_f32_st_tnsr(c, out, p.v2);
        }
    }
}
