// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: move the aligner's finished rows into the device region the language model's
// embedding graph reads. A GEMM cannot write a persistent tensor and a node cannot read and write the
// same one, so the aligner's last GEMM writes a graph tensor and this writes the region (the
// reference's Aligner output, inference/vision.py:106).
// tensors: 0 src (5120, n) f32 | 1 align (5120, L) f32 (the output: this kernel writes its columns)
// index space: rank 1, (5120 / 128) * n cells; the kernel decodes (block, column) =
// (u % 40, u / 40) (rank 2 loses cells; see vit_rope3.c).
#include "common.h"

void main(tensor src, tensor align)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    const int nb = 5120 / 128;
    for (int u = start; u < stop; u++) {
        const int b = u % nb, col = u / nb;
        int5 c = {128 * b, col, 0, 0, 0};
        v_f32_st_tnsr(c, align, v_f32_ld_tnsr_b(c, src));
        c[0] += 64;
        v_f32_st_tnsr(c, align, v_f32_ld_tnsr_b(c, src));
    }
}
