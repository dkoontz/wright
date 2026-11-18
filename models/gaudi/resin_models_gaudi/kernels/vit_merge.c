// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: merge one image's aligner rows into the token embeddings (the reference's
// merge_image_embeddings, inference/model.py:1231). The step's token table carries the image marker
// at every span column; the span's layout is the reference's image_token_types (inference/
// image_processor.py:132), and it is the token TYPES, not the marker, that picks a column's vector:
//
//   [IMAGE_START] + ([IMAGE] * W + [IMAGE_NEW_LINE]) * H + [IMAGE_END]
//
// so a span is H * (W + 1) + 2 columns: column 0 the image_start vector, the last column the
// image_end vector, one image_newline vector at the end of each of the H rows, and the rest the
// aligner's rows in reading order (row r, column c of the aligned grid at align row base + r * W + c).
// vmeta = (start column, H, W, base) comes from the step fill (start < 0: no image in this step).
// `start` is a step column and can be negative or past the step, so a span that crosses a prefill
// chunk boundary still merges column by column. An aligner row past the region (a fill bug) leaves
// that column's token embedding alone rather than reading past the region.
// tensors: 0 x (5120, T) f32 (the token embeddings)  1 align (5120, MAXLL) f32  2 delims (5120, 3)
//          f32 (the host (3, 5120) stack of image_start, image_newline, image_end seen dim 0
//          fastest: element (m, d) at m + 5120 * d)  3 vmeta i32 [8] | 4 out (5120, T) f32
// index space: rank 1, (5120 / 128) * T cells; the kernel decodes the (block, column)
// pair from the flat cell (a rank-2 space loses row blocks at member chunk boundaries;
// see the rank-2 rule in vit_rope3.c). 40 = 5120 / 128 row blocks, the DS4.1 constant
// (get_dim_size is unreliable on stream tensors; see vit_hsum.c).
#include "common.h"

void main(tensor x, tensor align, tensor delims, tensor vmeta, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int tok = meta_i32(vmeta, 0), h = meta_i32(vmeta, 1);
    const int wd = meta_i32(vmeta, 2), base = meta_i32(vmeta, 3);
    const int span = (h > 0 && wd > 0) ? h * (wd + 1) + 2 : 0;  // tok < 0: the step starts mid-span
    const int last = base + h * wd;
    const int live = get_dim_size(align, 1);
    const int nb = 5120 / 128;
    for (int u = off[0]; u < end[0]; u++) {
        const int blk = u % nb, col = u / nb;
        int src = col, delim = -1;
        if (span && col >= tok && col < tok + span) {
            const int t = col - tok;
            if (t == 0)
                delim = 0;
            else if (t == span - 1)
                delim = 2;
            else {
                const int q = t - 1, r = q / (wd + 1), c = q % (wd + 1);
                if (c >= wd)
                    delim = 1;
                else if (base + r * wd + c < last && last <= live)
                    src = base + r * wd + c;
            }
        }
        const int acol = src != col ? src : col;  // the column to read (align, or x when src == col)
        int5 oc = {128 * blk, col, 0, 0, 0};
        int5 ic = {128 * blk, acol, 0, 0, 0};
        for (int part = 0; part < 2; part++) {
            if (delim >= 0)
                ic = (int5){128 * blk + 64 * part, delim, 0, 0, 0};  // delims row `delim`
            v_f32_st_tnsr(oc, out, delim >= 0 ? v_f32_ld_tnsr_b(ic, delims)
                          : src != col ? v_f32_ld_tnsr_b(ic, align)  // fmt: skip
                                       : v_f32_ld_tnsr_b(ic, x));    // fmt: skip
            oc[0] += 64, ic[0] += 64;
        }
    }
}
