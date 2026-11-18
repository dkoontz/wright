// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision tower: v's quarter of the QKV GEMM's output (3072, n) f32 (rows 2048..3071)
// into v. Like vit_rope3 the operand is (128, n*H/2) bf16 (no rotary): element e + 128*y holds dims
// d of token 2t, 2t + 1 of head h at y = t + (n/2)*h; row 2048 + 64*h + e of qkv is head h's dim e.
// tensors: 0 qkv (3072, n) f32 | 1 out (128, n*H/2) bf16
// params: n / 2 (a stream tensor's dims are not readable in-kernel)
// The index space is rank 1 (H * n / 2 cells) for the reason given in vit_rope3.c.
#include "common.h"

void main(tensor qkv, tensor out, int nhalf)
{
    const int start = get_index_space_offset()[0];
    const int stop = start + get_index_space_size()[0];
    for (int u = start; u < stop; u++) {
        const int h = u / nhalf, t = u - h * nhalf;
        int5 ac = {2048 + 64 * h, 2 * t, 0, 0, 0};
        float128 p;
        p.v1 = v_f32_ld_tnsr_b(ac, qkv);
        ac[1]++;
        p.v2 = v_f32_ld_tnsr_b(ac, qkv);
        v_bf16_st_tnsr((int5){0, t + nhalf * h, 0, 0, 0}, out,
                       v_convert_f32_to_bf16_all_b(p, SW_RHNE | SW_LINEAR));
    }
}
