// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: the sdpa_recomp_fwd_bf16 additive mask of a padded image, in the
// spirit of attn_slot_mask: key j is visible to every query when j < nlive, the real patch count,
// and the padding keys beyond it are not. Visible keys get 0, the rest -30000. One key block of a
// query column per member (the mask's dim 0 is at least 128 keys wide).
// tensors: 0 mask (n, n, 1, 1) bf16
// params: nlive. index space: [n / 128, n] (key block, query)
#include "common.h"

void main(tensor mask, int nlive)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const float64 even = 2.0f * v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    for (int b = off[0]; b < end[0]; b++) {
        for (int q = off[1]; q < end[1]; q++) {
            const float64 k = even + (float)(128 * b);
            v_bf16_st_tnsr((int5){128 * b, q, 0, 0, 0}, mask,
                           pack_sigma(v_f32_sel_less_f32_b(k, (float)nlive, 0.0f, -30000.0f),
                                      v_f32_sel_less_f32_b(k + 1.0f, (float)nlive, 0.0f,
                                                          -30000.0f)));
        }
    }
}
