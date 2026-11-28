// SPDX-License-Identifier: AGPL-3.0-only
// Copyright Aaron Botsis
// DeepSeek-V4.1 Engram gather, one rank's share, from the step's staging buffer. Staged row t * J + j holds
// column t's hashed row j when this rank's shard holds it, and zeros when it does not (the host decides that
// while it fills the buffer), so the sum over the ranks is the full lookup.
// Row r of the staging buffer is 256 FP8 (E4M3 bias 7) values times rs[r].
//   out[256 j + i, t] = table[i, t * J + j] * rs[t * J + j]
// tensors: 0 table (256, J*T) fp8  1 rs (J*T,) f32  | 2 out (256 J, T) f32
// index space: [J, T]
#include "common.h"

void main(tensor table, tensor rs, tensor out)
{
    const int5 off = get_index_space_offset();
    const int5 end = off + get_index_space_size();
    const int J = get_dim_size(out, 0) / 256;  // the index space's J: out is (256 J, T)
    const int R = get_dim_size(table, 1);      // the staged rows, J * T
    scalar_cache_reset();
    for (int t = off[1]; t < end[1]; t++) {
        for (int j = off[0]; j < end[0]; j++) {
            const int r = t * J + j;
            float64 v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            // The (J, T) split comes from the output, so r = t * J + j is always below R = J * T and r >= 0
            // by construction. The guard stays as a bound on the staging buffer, not on the id: a graph whose
            // split disagrees with the buffer's row count then reads zeros instead of outside the tensor.
            if (r < R) {
                int5 sc = {r, 0, 0, 0, 0};
                const float s = s_f32_ld_g(gen_addr(sc, rs));
                int5 tc = {0, r, 0, 0, 0};
                const float256 f = convert_minifloat256_to_float256(v_f8_ld_tnsr_b(tc, table), SW_LINEAR);
                v[0] = f.v1 * s;
                v[1] = f.v2 * s;
                v[2] = f.v3 * s;
                v[3] = f.v4 * s;
            }
            #pragma unroll
            for (int q = 0; q < 4; q++) {
                int5 oc = {256 * j + 64 * q, t, 0, 0, 0};
                v_f32_st_tnsr(oc, out, v[q]);
            }
        }
    }
}
