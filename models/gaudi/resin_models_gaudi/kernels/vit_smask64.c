// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// vit_smask for a 64-key mask (a padded npad = 64 image): dim 0 is only 64 lanes, so a 128-lane
// store cannot be placed on it — one member writes the same 64 key values for a pair of query
// columns. Element e + 128*y of (128, n / 2) is key e % 64 of query 2y + e / 64, which the graph
// reshapes to (64, n, 1, 1). See vit_smask.c for the general case.
// tensors: 0 mask (128, n / 2) bf16
// params: nlive. index space: [n / 2] (query pair)
#include "common.h"

void main(tensor mask, int nlive)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const float64 k = v_convert_i32_to_f32_b((int64)read_lane_id_4b_b(), SW_RHNE, 0, 1, 0);
    const float64 a = v_f32_sel_less_f32_b(k, (float)nlive, 0.0f, -30000.0f);
    float128 p;
    p.v1 = a;
    p.v2 = a;
    const bfloat128 v = v_convert_f32_to_bf16_all_b(p, SW_RHNE | SW_LINEAR);
    for (int t = off[0]; t < end[0]; t++)
        v_bf16_st_tnsr((int5){0, t, 0, 0, 0}, mask, v);
}
