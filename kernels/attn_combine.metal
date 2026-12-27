// The SPLITS partial softmaxes of a query head (kernels/attn_decode.metal) merged: out = sum_w acc_w 2^(m_w - m) / sum_w
// l_w 2^(m_w - m), times sigmoid(the head's gate). A thread a float4 of the head. Macros: HEADS, HD, SPLITS, KVTQ_V
// (the values are rotated: attn_unrot applies the gate).
#include "model.h"

#define PS (HD + 4)

kernel void attn_combine(const device float *part [[buffer(0)]], const device float *qg [[buffer(1)]],
                         device float *out [[buffer(2)]], const device Ctl *ctl [[buffer(3)]],
                         uint3 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint h = group.x;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const device float *base = part + size_t(m * HEADS + h) * SPLITS * PS;
    float m_all = -INFINITY;
    for (uint w = 0; w < SPLITS; w++) m_all = max(m_all, base[w * PS]);
    float l_all = 0.0f;
    float4 sum = float4(0.0f);
    for (uint w = 0; w < SPLITS; w++) {
        const device float *p = base + w * PS;
        if (p[1] == 0.0f) continue;
        const float f = exp2(p[0] - m_all);
        l_all += p[1] * f;
        sum += *(const device float4 *)(p + 4 + 4 * tid) * f;
    }
#if KVTQ_V
    *(device float4 *)(out + size_t(m * HEADS + h) * HD + 4 * tid) = sum / l_all;
#else
    const float4 gv = *(const device float4 *)(qg + (size_t(m * HEADS + h) * 2 + 1) * HD + 4 * tid);
    *(device float4 *)(out + size_t(m * HEADS + h) * HD + 4 * tid) = (sum / l_all) * sigmoid(gv);
#endif
}
