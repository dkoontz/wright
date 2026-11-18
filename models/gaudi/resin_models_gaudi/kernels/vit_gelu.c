// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 vision aligner: the exact-erf GELU of the reference (F.gelu's default) on the aligner's
// (5120, nllm) f32 activation. erf is the Abramowitz-Stegun 7.1.26 rational (1.5e-7 worst error, far
// under bf16): erf(x) = sign(x) (1 - poly(t) e^{-x^2}), t = 1 / (1 + 0.3275911 |x|).
// tensors: 0 x (F, T) f32 | 1 y (F, T) f32
// index space: [F/128, T]
#include "common.h"

static inline float64 gelu(float64 x)
{
    const float64 u = x * 0.7071067811865476f;      // x / sqrt(2)
    const float64 z = v_f32_abs_b(u);
    const float64 t = nl_recip(1.0f + 0.3275911f * z);
    float64 p = 1.061405429f;
    p = v_f32_mac_b(p, t, -1.453152027f);
    p = v_f32_mac_b(p, t, 1.421413741f);
    p = v_f32_mac_b(p, t, -0.284496736f);
    p = v_f32_mac_b(p, t, 0.254829592f);
    const float64 e = 1.0f - p * t * nl_exp(-z * z);
    const float64 erf = v_f32_sel_less_f32_b(u, 0.0f, -e, e);
    return x * (0.5f + 0.5f * erf);
}

void main(tensor x, tensor y)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    for (int t = off[1]; t < end[1]; t++)
        for (int b = off[0]; b < end[0]; b++) {
            int5 c = {128 * b, t, 0, 0, 0};
            float128 p;
            p.v1 = gelu(v_f32_ld_tnsr_b(c, x));
            c[0] += 64;
            p.v2 = gelu(v_f32_ld_tnsr_b(c, x));
            c[0] -= 64;
            v_f32_st_tnsr(c, y, p.v1);
            c[0] += 64;
            v_f32_st_tnsr(c, y, p.v2);
        }
}
