// GatedDeltaNet's recurrence over a forward's rows a token at a time: gdn_scan's work on a GPU that cannot run
// gdn_scan's threadgroup of 1,024 threads (an M1 Max runs that kernel with at most 384, and Metal drops a larger
// dispatch without an error). Per token, with S the head's [value dim][key dim] state and gdn_prep's q, k, v, log
// decay g and strength b, in llama.cpp's tiled head order (value head t pairs with key head t % NK):
//   S *= exp(g);  u = b (v - S k);  S += u k^T;  o = S q
// A simdgroup is one value dim of one value head: its row of S stays in registers from the first token to the
// last, 4 key dims a lane, and the two dot products are sums over the simdgroup. Floats throughout, where gdn_scan
// carries S and u between its products as halfs. `gin`, `gb`, `state`, `out` and `kept` are gdn_scan's.
// Macros: NK, NV, DK (128), CH.
#include "model.h"

#if DK != 128
#error a simdgroup holds a row of 128 key dims, 4 a lane
#endif

kernel void gdn_walk(const device half *gin [[buffer(0)]], const device float *gb [[buffer(1)]],
                     device float *state [[buffer(2)]], device float *out [[buffer(3)]],
                     const device Ctl *ctl [[buffer(4)]], device float *kept [[buffer(5)]],
                     uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint d = group.x;
    const uint t = group.y;
    const uint n = ctl->n;
    const uint keep = ctl->keep;
    const size_t at = (size_t(t) * DK + d) * DK + 4 * lane;
    const uint qcol = (t % NK) * DK + 4 * lane, kcol = (NK + t % NK) * DK + 4 * lane, vcol = (2 * NK + t) * DK + d;
    float4 s = *(const device float4 *)(state + at);
    for (uint m = 0; m < n; m++) {
        if (m == keep) *(device float4 *)(kept + at) = s;
        const device half *row = gin + size_t(m) * CH;
        const device float *gate = gb + size_t(m) * 2 * NV;
        const float4 q = float4(*(const device half4 *)(row + qcol));
        const float4 k = float4(*(const device half4 *)(row + kcol));
        s *= exp(gate[t]);
        const float u = gate[NV + t] * (float(row[vcol]) - simd_sum(dot(s, k)));
        s += u * k;
        const float o = simd_sum(dot(s, q));
        if (lane == 0) out[(size_t(m) * NV + t) * DK + d] = o;
    }
    *(device float4 *)(state + at) = s;
}
