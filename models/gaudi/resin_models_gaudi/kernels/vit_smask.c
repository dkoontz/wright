// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: the sdpa_recomp_fwd_bf16 additive mask of a padded image, in the
// spirit of attn_slot_mask: key j is visible to every query when j < nlive, the real patch count,
// and the padding keys beyond it are not. Visible keys get 0, the rest -30000. One key block of a
// query column per member (the mask's dim 0 is at least 128 keys wide).
// tensors: 0 mask (n, n, 1, 1) bf16
// params: nlive. index space: rank 1, nkb * n cells with nkb = ceil(npad / 128),
// npad = ceil(nlive / 64) * 64 (the graph's padding, vision.py); the kernel decodes
// (block, query) = (u % nkb, u / nkb) (rank 2 loses cells; see vit_rope3.c).
#include "common.h"

void main(tensor mask, int nlive)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    const float64 even = 2.0f * v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    const int npad = ((nlive + 63) / 64) * 64, nkb = (npad + 127) / 128;
    for (int u = start; u < stop; u++) {
        const int b = u % nkb, q = u / nkb;
        const float64 k = even + (float)(128 * b);
        v_bf16_st_tnsr((int5){128 * b, q, 0, 0, 0}, mask,
                       pack_sigma(v_f32_sel_less_f32_b(k, (float)nlive, 0.0f, -30000.0f),
                                  v_f32_sel_less_f32_b(k + 1.0f, (float)nlive, 0.0f,
                                                      -30000.0f)));
    }
}
