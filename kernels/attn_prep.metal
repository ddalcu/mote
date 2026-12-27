// Attention's inputs, one head of one row per threadgroup of HD threads. Groups 0..HEADS are the query heads:
// RMS norm times w, rope, into `q` (halfs under HALF, for the chunk family's tile). The next KV are the key heads: the same, appended to the key cache at the
// row's position. The last KV are the value heads, appended as they are. A row of `qg` is per head the query then
// its output gate; the caches are [token][KVS halfs/bytes] with this layer's KV * HD at the bound offset.
// Rope turns dims (i, i + ROPE / 2) of the first ROPE by the row's angle i. KEYS: the grid starts at the key
// heads, for a history nothing queries yet. Macros: HEADS, KV, HD, ROPE, KVS_K, KVS_V, HALF, KEYS,
// KVTQ_K, KVTQ_V, KV6_K, KV6_V, KV8_K, KV8_V, VECBYTES_K, VECBYTES_V.
//
// KVTQ_K / KVTQ_V: that side's cache holds TurboQuant codes instead of halfs -- (KV6_*) HD*6/8 code
// bytes (4 codes per 3 bytes, 64-level table) or (KV8_*) HD byte codes (256-level table), each followed by an
// f16 norm, in the rotated basis (see tq.h). The two sides are independent: a side left fp16 stores halfs. The
// query is rotated when the keys are (KVTQ_K), so the dot products are unchanged; the values are rotated when
// they are quantized (KVTQ_V), which is what attn_unrot undoes on the output.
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

#if HALF
#define QT half
#else
#define QT float
#endif

kernel void attn_prep(const device float *qg [[buffer(0)]], const device float *kraw [[buffer(1)]],
                      const device float *vraw [[buffer(2)]], const device float *qw [[buffer(3)]],
                      const device float *kw [[buffer(4)]], device QT *q [[buffer(5)]],
                      device kv_k_t *kc [[buffer(6)]], device kv_v_t *vc [[buffer(7)]],
                      const device Ctl *ctl [[buffer(8)]],
                      uint3 group [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint u = group.x + KEYS * HEADS;
    const uint m = group.y;
    if (m >= ctl->n) return;
    const size_t atK = size_t(ctl->pos + m) * KVS_K;
    const size_t atV = size_t(ctl->pos + m) * KVS_V;
#if KVTQ_K || KVTQ_V
    threadgroup float vec[HD];
    threadgroup uchar codes[HD];
    threadgroup float part2[HD / 32];
#endif
    threadgroup float part[HD / 32];

    // Values are not normed or rotated by the head's weights; they go straight to the cache.
    if (u >= HEADS + KV) {
        const uint h = u - HEADS - KV;
        const float v = vraw[(m * KV + h) * HD + d];
#if KVTQ_V
        const float vv = simd_sum(v * v);
        if (lane == 0) part2[sg] = vv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vn = 0;
        for (uint g = 0; g < HD / 32; g++) vn += part2[g];
        const float inv = 1.0 / sqrt(max(vn, 1e-12f));
        vec[d] = v * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_hadamard(vec, d, HD);
#if KV6_V
        codes[d] = tq_lq64(vec[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_store6(vc + atV + h * VECBYTES_V, codes, sqrt(vn), d, HD);
#elif KV8_V
        codes[d] = tq_lq256(vec[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_store8(vc + atV + h * VECBYTES_V, codes, sqrt(vn), d, HD);
#endif
#else
        vc[atV + h * HD + d] = half(v);
#endif
        return;
    }

    const bool query = u < HEADS;
    const device float *x = query ? qg + (m * HEADS + u) * 2 * HD : kraw + (m * KV + u - HEADS) * HD;
    const device float *w = query ? qw : kw;
    const float sq = simd_sum(x[d] * x[d]);
    if (lane == 0) part[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint g = 0; g < HD / 32; g++) total += part[g];
    const float scale = rsqrt(total / HD + EPS);
    float v = x[d] * scale * w[d];
    if (d < ROPE) {
        const bool hi = d >= ROPE / 2;
        const uint pair = hi ? d - ROPE / 2 : d + ROPE / 2;
        const float other = x[pair] * scale * w[pair];
        const float c = ctl->cos[m][d % (ROPE / 2)];
        const float s = ctl->sin[m][d % (ROPE / 2)];
        v = hi ? v * c + other * s : v * c - other * s;
    }
    if (query) {
#if KVTQ_K
        // The query is rotated but not normalized: the key norms carry the scale.
        vec[d] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_hadamard(vec, d, HD);
        q[(m * HEADS + u) * HD + d] = QT(vec[d]);
#else
        q[(m * HEADS + u) * HD + d] = QT(v);
#endif
    } else {
        const uint h = u - HEADS;
#if KVTQ_K
        const float vv = simd_sum(v * v);
        if (lane == 0) part2[sg] = vv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float vn = 0;
        for (uint g = 0; g < HD / 32; g++) vn += part2[g];
        const float inv = 1.0 / sqrt(max(vn, 1e-12f));
        vec[d] = v * inv;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_hadamard(vec, d, HD);
#if KV6_K
        codes[d] = tq_lq64(vec[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_store6(kc + atK + h * VECBYTES_K, codes, sqrt(vn), d, HD);
#elif KV8_K
        codes[d] = tq_lq256(vec[d]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tq_store8(kc + atK + h * VECBYTES_K, codes, sqrt(vn), d, HD);
#endif
#else
        kc[atK + h * HD + d] = half(v);
#endif
    }
}