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
// tensors: 0 x (5120, T) f32 (the token embeddings)  1 align (5120, MAXLL) f32  2 delims (3, 5120)
//          bf16 (image_start, image_newline, image_end)  3 vmeta i32 [8] | 4 out (5120, T) f32
// index space: [40, T]: one 128-row block of one column per member.
#include "common.h"

static inline float64 delim_row(tensor delims, int row, int c)
{
    const int5 cc = {(c & 128), row, 0, 0, 0};
    const float128 v =
        convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(cc, delims), SW_LINEAR);
    return c & 64 ? v.v2 : v.v1;  // fmt: skip
}

void main(tensor x, tensor align, tensor delims, tensor vmeta, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int tok = meta_i32(vmeta, 0), h = meta_i32(vmeta, 1);
    const int wd = meta_i32(vmeta, 2), base = meta_i32(vmeta, 3);
    const int span = (tok >= 0 && h > 0 && wd > 0) ? h * (wd + 1) + 2 : 0;
    const int last = base + h * wd;
    const int live = get_dim_size(align, 1);
    for (int col = off[1]; col < end[1]; col++) {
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
        int5 oc = {128 * off[0], col, 0, 0, 0};
        int5 ic = {128 * off[0], acol, 0, 0, 0};
        for (int part = 0; part < 2; part++) {
            if (delim >= 0)
                v_f32_st_tnsr(oc, out, delim_row(delims, delim, 128 * off[0] + 64 * part));
            else if (src != col)
                v_f32_st_tnsr(oc, out, v_f32_ld_tnsr_b(ic, align));
            else
                v_f32_st_tnsr(oc, out, v_f32_ld_tnsr_b(ic, x));
            oc[0] += 64, ic[0] += 64;
        }
    }
}
