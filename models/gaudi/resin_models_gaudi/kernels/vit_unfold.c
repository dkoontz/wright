// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision aligner: the 3 x 3 merge as one GEMM operand. The aligner's GEMM weight is stored
// column-permuted (at load time) so its x operand can be U[f' = c + 1024*e][block]: channel c of the
// ViT column at grid position (3*by + dy, 3*bx + dx), where e = 3*dy + dx indexes the nine positions of
// a block. Positions outside the grid (the reference's F.pad of the aligned grid) are zeros, and the
// whole store is uniform per (e, block), so this is a plain vector copy.
// tensors: 0 x (1024, n_h * n_w) f32 | 1 out (9216, nllm_h * nllm_w) f32
// params: n_h, n_w, w3 (= nllm_w). index space: rank 1, (9216 / 128) * nllm_h * nllm_w cells;
// the kernel decodes (jb, col) = (u % 72, u / 72) (rank 2 loses cells; see vit_rope3.c).
#include "common.h"

void main(tensor x, tensor out, int n_h, int n_w, int w3)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    const int nb = 9216 / 128;  // 9 merge positions * 1024 channels / 128
    for (int u = start; u < stop; u++) {
        const int jb = u % nb, col = u / nb;
        const int by = col / w3, bx = col % w3;
        const int e = jb >> 3, c0 = 128 * (jb & 7);
        const int py = 3 * by + e / 3, px = 3 * bx + e % 3;
        int5 oc = {128 * jb, col, 0, 0, 0};
        if (py < n_h && px < n_w) {
            int5 ic = {c0, py * n_w + px, 0, 0, 0};
            v_f32_st_tnsr(oc, out, v_f32_ld_tnsr_b(ic, x));
            oc[0] += 64;
            ic[0] += 64;
            v_f32_st_tnsr(oc, out, v_f32_ld_tnsr_b(ic, x));
        } else {
            const float64 zero = 0.0f;
            v_f32_st_tnsr(oc, out, zero);
            oc[0] += 64;
            v_f32_st_tnsr(oc, out, zero);
        }
    }
}
