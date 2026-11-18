// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: move the aligner's finished rows into the device region the language model's
// embedding graph reads. A GEMM cannot write a persistent tensor and a node cannot read and write the
// same one, so the aligner's last GEMM writes a graph tensor and this writes the region (the
// reference's Aligner output, inference/vision.py:106).
// tensors: 0 src (5120, n) f32 | 1 align (5120, L) f32 (the output: this kernel writes its columns)
// index space: [40, n]
#include "common.h"

void main(tensor src, tensor align)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int b = off[0]; b < end[0]; b++) {
        for (int col = off[1]; col < end[1]; col++) {
            int5 c = {128 * b, col, 0, 0, 0};
            v_f32_st_tnsr(c, align, v_f32_ld_tnsr_b(c, src));
            c[0] += 64;
            v_f32_st_tnsr(c, align, v_f32_ld_tnsr_b(c, src));
        }
    }
}
