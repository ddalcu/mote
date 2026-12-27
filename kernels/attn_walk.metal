// Attention over a chunk where there are no matrix units (M1 to M4): attn_tile's sum, two simdgroups per row and
// key-value head, each with half of its query heads (the sums of more do not fit a lane's registers: all eight in
// one simdgroup took twice as long on an M4 Max). A lane holds HD / 32 dims of its heads' queries and outputs; the
// keys go by a block at a time, the softmax carried along as in attn_tile.
// q and out are halfs [row][head][HD], the gate the second half of a head's `qg` row.
// Macros: HEADS, KV, HD, KVS_K, KVS_V, BUDGET, RATIO, KVTQ_K, KVTQ_V, KV6_K, KV6_V,
// KV8_K, KV8_V, VECBYTES_K, VECBYTES_V.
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

#define UNROLL _Pragma("clang loop unroll(full)")
// A simdgroup's query heads.
#define SHARE (HEADS / KV / 2)
#define PICKS (BUDGET / RATIO)
// A lane's dims, in fours.
#define W (HD / 128)

kernel void attn_walk(const device half *q [[buffer(0)]], const device kv_k_t *kc [[buffer(1)]],
                      const device kv_v_t *vc [[buffer(2)]], const device float *qg [[buffer(3)]],
                      device half *out [[buffer(4)]], const device Ctl *ctl [[buffer(5)]],
                      const device uint *sel [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]],
                      ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    static_assert(RATIO == 4 && HD % 128 == 0, "a block is four keys, a lane's dims come in fours");
    const uint m = group.x;
    if (m >= ctl->n) return;
    const int last = int(ctl->pos + m);
    const int complete = (last + 1) / RATIO;
    const int nsel = min(PICKS, complete);
    const int ntail = last + 1 - complete * RATIO;
    // The blocks to walk: the row's picks (every block while they fit the budget), then the unfinished one.
    const int walk = nsel + (ntail > 0 ? 1 : 0);
    const device uint *blk = sel + m * PICKS;
    const uint head = m * HEADS + (group.y * 2 + sg) * SHARE;
    const uint dim = lane * 4 * W;
#if KVTQ_K
    const device uchar *kbase = kc + group.y * VECBYTES_K;
#else
    const device half *kb = kc + group.y * HD + dim;
#endif
#if KVTQ_V
    const device uchar *vbase = vc + group.y * VECBYTES_V;
#else
    const device half *vb = vc + group.y * HD + dim;
#endif
    // exp2 below: the scores in bits.
    const float scale = rsqrt(float(HD)) * 1.44269504089f;

    half4 qa[SHARE][W];
    float4 o[SHARE][W];
    float best[SHARE], total[SHARE];
    UNROLL for (uint h = 0; h < SHARE; h++) {
        UNROLL for (uint w = 0; w < W; w++) {
            qa[h][w] = *(const device half4 *)(q + size_t(head + h) * HD + dim + 4 * w);
            o[h][w] = 0.0f;
        }
        best[h] = -FLT_MAX;
        total[h] = 0.0f;
    }
    for (int u = 0; u < walk; u++) {
        const int block = u >= nsel ? complete : complete > PICKS ? int(blk[u]) : u;
        const int seen = u < nsel ? RATIO : ntail;
        // Keys past the row's own are masked, but a weight of 0 must not meet a value never written.
        float4 k[RATIO][W], v[RATIO][W];
        UNROLL for (int j = 0; j < RATIO; j++) {
            const size_t rowK = size_t(min(block * RATIO + j, last)) * KVS_K;
            const size_t rowV = size_t(min(block * RATIO + j, last)) * KVS_V;
            UNROLL for (uint w = 0; w < W; w++) {
#if KV6_K
                const half4 kh = tq_load6(kbase, rowK, dim + 4 * w, HD);
#elif KV8_K
                const half4 kh = tq_load8(kbase, rowK, dim + 4 * w, HD);
#else
                const half4 kh = *(const device half4 *)(kb + rowK + 4 * w);
#endif
#if KV6_V
                const half4 vh = tq_load6(vbase, rowV, dim + 4 * w, HD);
#elif KV8_V
                const half4 vh = tq_load8(vbase, rowV, dim + 4 * w, HD);
#else
                const half4 vh = *(const device half4 *)(vb + rowV + 4 * w);
#endif
                k[j][w] = float4(kh.x, kh.y, kh.z, kh.w);
                v[j][w] = float4(vh.x, vh.y, vh.z, vh.w);
            }
        }
        UNROLL for (uint h = 0; h < SHARE; h++) {
            float4 s;
            UNROLL for (int j = 0; j < RATIO; j++) {
                float4 d = 0.0f;
                UNROLL for (uint w = 0; w < W; w++) d += float4(qa[h][w]) * k[j][w];
                s[j] = j < seen ? simd_sum(d.x + d.y + d.z + d.w) * scale : -INFINITY;
            }
            const float now = max(best[h], max(max(s.x, s.y), max(s.z, s.w)));
            if (now != best[h]) {
                const float fade = fast::exp2(best[h] - now);
                total[h] *= fade;
                UNROLL for (uint w = 0; w < W; w++) o[h][w] *= fade;
                best[h] = now;
            }
            s = fast::exp2(s - now);
            total[h] += s.x + s.y + s.z + s.w;
            UNROLL for (int j = 0; j < RATIO; j++) {
                UNROLL for (uint w = 0; w < W; w++) o[h][w] += s[j] * v[j][w];
            }
        }
    }
    UNROLL for (uint h = 0; h < SHARE; h++) {
#if !KVTQ_V
        const device float *gate = qg + size_t(head + h) * 2 * HD + HD + dim;
#endif
        device half *to = out + size_t(head + h) * HD + dim;
        UNROLL for (uint w = 0; w < W; w++) {
#if KVTQ_V
            // Still rotated: attn_unrot applies the gate.
            *(device half4 *)(to + 4 * w) = half4(o[h][w] / total[h]);
#else
            *(device half4 *)(to + 4 * w) = half4(o[h][w] / total[h] * sigmoid(*(const device float4 *)(gate + 4 * w)));
#endif
        }
    }
}
