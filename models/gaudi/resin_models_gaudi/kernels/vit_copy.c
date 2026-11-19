// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: move one image's finished aligner rows into the device region the language
// model's embedding graph reads. A GEMM cannot write a persistent tensor and a node cannot read and
// write the same one, so the aligner's last GEMM writes a graph tensor and this writes the region
// (the reference's Aligner output, inference/vision.py:106).
// The tower program is compiled once per image grid and re-launched per image, while a request's
// images stack in the region (story 04 keeps them distinct): the launch's destination column offset
// is therefore a runtime value, read from `vbase`, a persistent (1,) i32 tensor the runner uploads
// before each launch. A node's params cannot do this job — they are part of the graph definition and
// so of the recipe cache key, and the compile cache is keyed by grid shape only.
// A row past the region (a request whose images together exceed max_image_tokens rows) is dropped,
// not written past it: the same guard the merge reads with (vit_merge.c), because a fill that lets a
// row through would otherwise write outside the malloc'd region.
// tensors: 0 src (5120, nl) f32 | 1 vbase (1,) i32 (this image's first aligner row)
//          | 2 align (5120, MAXLL) f32 (the output: this kernel writes its columns)
// params: nl (the aligner's row count, from the grid shape).
// index space: rank 1, (5120 / 128) * nl cells; the kernel decodes (block, column) =
// (u % 40, u / 40) (rank 2 loses cells; see vit_rope3.c). The column is base + u / 40. The row
// count comes from the param, not from src's geometry: Synapse reports a PADDED maxSizes[1] for a
// GEMM-produced intermediate, and cells past the real rows store past the tensor's dim 1 and wrap
// across the region (the story 04 device witness, reports/story04-debug2-witness.md).
#include "common.h"

void main(tensor src, tensor vbase, tensor align, int nl)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    const int nb = 5120 / 128;
    const int base = meta_i32(vbase, 0), live = get_dim_size(align, 1);
    for (int u = start; u < stop; u++) {
        const int b = u % nb, c0 = u / nb, col = base + c0;
        if (c0 >= nl || col >= live)
            continue;  // past this image's rows, or past the region: go unread
        int5 o = {128 * b, col, 0, 0, 0}, s = {128 * b, c0, 0, 0, 0};
        v_f32_st_tnsr(o, align, v_f32_ld_tnsr_b(s, src));
        o[0] += 64, s[0] += 64;
        v_f32_st_tnsr(o, align, v_f32_ld_tnsr_b(s, src));
    }
}
