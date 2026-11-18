// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision: merge the request's images into the token embeddings (the reference's
// merge_image_embeddings, inference/model.py:1231). The step's token table carries the image marker
// at every span column; each image's span layout is the reference's image_token_types (inference/
// image_processor.py:132), and it is the token TYPES, not the marker, that picks a column's vector:
//
//   [IMAGE_START] + ([IMAGE] * W + [IMAGE_NEW_LINE]) * H + [IMAGE_END]
//
// so a span is H * (W + 1) + 2 columns: column 0 the image_start vector, the last column the
// image_end vector, one image_newline vector at the end of each of the H rows, and the rest the
// aligner's rows in reading order (row r, column c of the aligned grid at align row base + r * W + c).
//
// vmeta = one (start column, H, W, base) group per image of the request, then the fill's end marker
// (0, -1, 0, 0); the step fill writes it. A group is an image only while H > 0: the scan stops at the
// first group whose H is <= 0, so a text step (the marker first) and a draft step (a zeroed table)
// cost one word read and merge nothing. The start column is a step column: a span that crosses a
// prefill chunk boundary keeps merging from the chunk it started in, because the fill lists every
// image whose span overlaps the step, and a chunk that starts mid-span takes a negative start. The
// fill lists one group per image (story 04: several images in one request stay distinct), so a step
// that carries two image spans merges both; spans cannot overlap — the payload's checks order and
// separate them (crates/resin-py/src/media_payload.rs) — so the first group whose span holds a
// column owns it. An aligner row past the region (a request whose images need more rows than the
// region holds) leaves that column's token embedding alone rather than reading past the region.
// The per-column scan is over the table's groups, at most VMETA_MAX of them, but it stops at the end
// marker: a text step reads one word and a step of k images reads k, so the table's room costs
// nothing on the steps that matter (story 10, text-only speed holds).
// tensors: 0 x (5120, T) f32 (the token embeddings)  1 align (5120, MAXLL) f32  2 delims (5120, 3)
//          f32 (the host (3, 5120) stack of image_start, image_newline, image_end seen dim 0
//          fastest: element (m, d) at m + 5120 * d)  3 vmeta i32 [VMETA_WORDS] | 4 out (5120, T) f32
// index space: rank 1, (5120 / 128) * T cells; the kernel decodes the (block, column)
// pair from the flat cell (a rank-2 space loses row blocks at member chunk boundaries;
// see the rank-2 rule in vit_rope3.c). 40 = 5120 / 128 row blocks, the DS4.1 constant
// (get_dim_size is unreliable on stream tensors; see vit_hsum.c).
#include "common.h"

// The groups one table holds; VMETA_WORDS = 4 * (VMETA_MAX + 1), and both must equal the engine's
// constants of the same name (crates/resin-gaudi/src/ds41/mod.rs, deepseek_v41/vision.py).
#define VMETA_MAX 32

void main(tensor x, tensor align, tensor delims, tensor vmeta, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int live = get_dim_size(align, 1);
    const int nb = 5120 / 128;
    for (int u = off[0]; u < end[0]; u++) {
        const int blk = u % nb, col = u / nb;
        int src = col, delim = -1;
        for (int g = 0; g < VMETA_MAX; g++) {
            const int h = meta_i32(vmeta, 4 * g + 1);
            if (h <= 0)
                break;  // the end marker, or a zeroed table: no image from here on
            const int tok = meta_i32(vmeta, 4 * g), wd = meta_i32(vmeta, 4 * g + 2);
            const int base = meta_i32(vmeta, 4 * g + 3), span = h * (wd + 1) + 2;
            if (col < tok || col >= tok + span)
                continue;
            const int t = col - tok;
            if (t == 0)
                delim = 0;
            else if (t == span - 1)
                delim = 2;
            else {
                const int q = t - 1, r = q / (wd + 1), c = q % (wd + 1);
                const int row = base + r * wd + c;
                if (c >= wd)
                    delim = 1;
                else if (row < base + h * wd && row < live)
                    src = row;
            }
            break;  // the spans do not overlap: this image owns the column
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
