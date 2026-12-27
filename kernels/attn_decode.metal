// Single-pass FlashDecoding attention for the row family (M <= max_rows), the query heads of a KV head together: its
// keys and values are read from memory once for all SHARE of its query heads, not once a head. A threadgroup is one
// (KV head, row, split): a simdgroup per query head, taking SHARE keys a step cooperatively (each loads one key's K
// and V into threadgroup tiles, which all of them read) and keeping an online softmax of its own (q pre-scaled by
// log2(e)/sqrt(HD) so it uses single-instruction exp2). SPLITS threadgroups take every SPLITS-th step of the visible
// keys and leave their partials (max, sum, accumulator) in `part`; kernels/attn_combine.metal merges them.
// The next step's loads are issued before the current one is computed. Macros: HEADS, KV, HD, KVS_K, KVS_V, BUDGET, RATIO, SPLITS, KVTQ_K, KVTQ_V, KV6_K, KV6_V, KV8_K, KV8_V, VECBYTES_K, VECBYTES_V.
#include "model.h"
#include "tq.h"

#if KVTQ_K
typedef uchar kv_k_t;
#else
typedef half kv_k_t;
#endif

#if KVTQ_V
typedef uchar kv_v_t;
#else
typedef half kv_v_t;
#endif

#define SHARE (HEADS / KV)
#define VPL (HD / 128)
#define PS (HD + 4)

kernel void attn_decode(const device float *q [[buffer(0)]], const device kv_k_t *kc [[buffer(1)]],
                        const device kv_v_t *vc [[buffer(2)]], device float *part [[buffer(3)]],
                        const device Ctl *ctl [[buffer(4)]], const device uint *sel [[buffer(5)]],
                        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint g = group.x;
    const uint m = group.y;
    const uint split = group.z;
    if (m >= ctl->n) return;
    const uint h = g * SHARE + sg;
    const Visible keys = visible(ctl, m, sel);
    const float scale = rsqrt(float(HD)) * M_LOG2E_F;

    float4 qr[VPL];
    for (uint v = 0; v < VPL; v++) qr[v] = *(const device float4 *)(q + size_t(m * HEADS + h) * HD + (v * 32 + lane) * 4) * scale;
    #if KVTQ_K
    const device uchar *kbase = kc + g * VECBYTES_K;
#else
    const device half *kb = kc + g * HD;
#endif
    #if KVTQ_V
    const device uchar *vbase = vc + g * VECBYTES_V;
#else
    const device half *vb = vc + g * HD;
#endif

    // [buffer][K or V][key of the step][half4 of the key]
    threadgroup half4 tile[2][2][SHARE][VPL * 32];

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc[VPL];
    for (uint v = 0; v < VPL; v++) acc[v] = float4(0.0f);

    // This simdgroup's key of a step (one past the end loads the step's first, which scores nothing).
    half4 kr[VPL];
    half4 vr[VPL];
    uint i = split * SHARE;
    auto fetch = [&](uint first) {
        const uint at = first + sg;
        const size_t offK = size_t(keys.token(at < keys.count ? at : first)) * KVS_K;
        const size_t offV = size_t(keys.token(at < keys.count ? at : first)) * KVS_V;
        for (uint v = 0; v < VPL; v++) {
#if KV6_K
            const half4 kh = tq_load6(kbase, offK, (v * 32 + lane) * 4, HD);
#elif KV8_K
            const half4 kh = tq_load8(kbase, offK, (v * 32 + lane) * 4, HD);
#else
            const half4 kh = *(const device half4 *)(kb + offK + (v * 32 + lane) * 4);
#endif
#if KV6_V
            const half4 vh = tq_load6(vbase, offV, (v * 32 + lane) * 4, HD);
#elif KV8_V
            const half4 vh = tq_load8(vbase, offV, (v * 32 + lane) * 4, HD);
#else
            const half4 vh = *(const device half4 *)(vb + offV + (v * 32 + lane) * 4);
#endif
            kr[v] = kh;
            vr[v] = vh;
        }
    };
    if (i < keys.count) fetch(i);
    for (uint b = 0; i < keys.count; i += SPLITS * SHARE, b ^= 1) {
        for (uint v = 0; v < VPL; v++) {
            tile[b][0][sg][v * 32 + lane] = kr[v];
            tile[b][1][sg][v * 32 + lane] = vr[v];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i + SPLITS * SHARE < keys.count) fetch(i + SPLITS * SHARE);
        float score[SHARE];
        float top = m_i;
        for (uint u = 0; u < SHARE; u++) {
            float dot_s = 0.0f;
            for (uint v = 0; v < VPL; v++) dot_s += dot(qr[v], float4(tile[b][0][u][v * 32 + lane]));
            score[u] = i + u < keys.count ? simd_sum(dot_s) : -INFINITY;
            top = max(top, score[u]);
        }
        const float alpha = m_i == -INFINITY ? 0.0f : exp2(m_i - top);
        l_i *= alpha;
        for (uint v = 0; v < VPL; v++) acc[v] *= alpha;
        for (uint u = 0; u < SHARE; u++) {
            const float p = exp2(score[u] - top);
            l_i += p;
            for (uint v = 0; v < VPL; v++) acc[v] = fma(float4(p), float4(tile[b][1][u][v * 32 + lane]), acc[v]);
        }
        m_i = top;
    }

    device float *out = part + (size_t(m * HEADS + h) * SPLITS + split) * PS;
    if (lane == 0) *(device float2 *)out = float2(m_i, l_i);
    for (uint v = 0; v < VPL; v++) *(device float4 *)(out + 4 + (v * 32 + lane) * 4) = acc[v];
}
