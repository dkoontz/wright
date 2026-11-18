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
// tensors: 0 src (5120, n) f32 | 1 vbase (1,) i32 (this image's first aligner row)
//          | 2 align (5120, MAXLL) f32 (the output: this kernel writes its columns)
// index space: rank 1, (5120 / 128) * n cells; the kernel decodes (block, column) =
// (u % 40, u / 40) (rank 2 loses cells; see vit_rope3.c). The column is base + u / 40.
#include "common.h"

void main(tensor src, tensor vbase, tensor align)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    const int nb = 5120 / 128;
    const int base = meta_i32(vbase, 0), live = get_dim_size(align, 1);
    for (int u = start; u < stop; u++) {
        const int b = u % nb, c0 = u / nb, col = base + c0;
        if (col >= live)
            continue;  // past the region: this image's extra rows go unread
        int5 o = {128 * b, col, 0, 0, 0}, s = {128 * b, c0, 0, 0, 0};
        v_f32_st_tnsr(o, align, v_f32_ld_tnsr_b(s, src));
        o[0] += 64, s[0] += 64;
        v_f32_st_tnsr(o, align, v_f32_ld_tnsr_b(s, src));
    }
}
