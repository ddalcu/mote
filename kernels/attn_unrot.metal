// Undo the Hadamard rotation on one head's attention output: H/sqrt(HD) per [row][head][HD] vector.
// The attention kernels write the output in the rotated basis (values were rotated on write);
// this returns it to the basis the output projection expects. Macros: HD, OUT_HALF.
#include "model.h"

#if OUT_HALF
kernel void attn_unrot(device half *y [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                       uint d [[thread_index_in_threadgroup]]) {
#else
kernel void attn_unrot(device float *y [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                       uint d [[thread_index_in_threadgroup]]) {
#endif
    const uint idx = group.x;
    threadgroup float vec[HD];
#if OUT_HALF
    vec[d] = float(y[idx * HD + d]);
#else
    vec[d] = y[idx * HD + d];
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint len = 2; len <= HD; len <<= 1) {
        const uint halfw = len >> 1;
        if ((d & (len - 1)) < halfw) {
            const float a = vec[d], b = vec[d ^ halfw];
            vec[d] = a + b;
            vec[d ^ halfw] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float v = vec[d] / sqrt(float(HD));
#if OUT_HALF
    y[idx * HD + d] = half(v);
#else
    y[idx * HD + d] = v;
#endif
}