// The streams between two blocks, one stream of one row per block (kernels/hc.metal). ADD: h += y * inj, the block's
// output into every stream by its injection weight (`low` rows hold them after the LOW low-rank values). NORM: hn = h
// RMS-normed over the stream, times w: as halfs under HALF. MOE (the row family's MoE block, PICKS experts a row): y is
// summed here as kernels/moe_sum.cu does, from the expert outputs at `y`, the shared expert's and its gate.
// Macros: DIM, HC, ADD, NORM, HALF, XS (the row stride of `low`), LOW, THREADS, MOE, PICKS.
#include "cuda/model.cuh"
#if PACK_X
#include "cuda/pack_x.cuh"
#endif

#if HALF
typedef half HNT;
#else
typedef float HNT;
#endif

#define VECS (DIM / 4)
#define PER_THREAD ((VECS + THREADS - 1) / THREADS)

extern "C" __global__ void hc(float *h
#if ADD
                              , const float *y, const float *low
#endif
#if NORM
                              , const float *w, HNT *hn
#endif
#if MOE
                              , const float4 *shared, const float *shared_gate
#endif
#if PACK_X
                              , uint8_t *xq
#endif
) {
    GG_BUILTINS
    const uint s = blockIdx.x;
    const uint m = blockIdx.y;
    const uint tid = threadIdx.x;
    float4 *hs = (float4 *)(h + (size_t(m) * HC + s) * DIM);
#if MOE
    const float4 *ym = (const float4 *)(y + size_t(m) * PICKS * DIM);
#elif ADD
    const float4 *ym = (const float4 *)(y + size_t(m) * DIM);
#endif
#if ADD
    const float inj = low[size_t(m) * XS + LOW + s];
#endif
    float4 reg[PER_THREAD];
    float sq = 0;
#pragma unroll
    for (uint k = 0; k < PER_THREAD; k++) {
        const uint i = k * THREADS + tid;
        if (i >= VECS) break;
        float4 v = hs[i];
#if MOE
        float4 yi = shared_gate[m] * shared[size_t(m) * VECS + i];
        for (uint e = 0; e < PICKS; e++) yi += ym[e * VECS + i];
        v += yi * inj;
        hs[i] = v;
#elif ADD
        v += ym[i] * inj;
        hs[i] = v;
#endif
#if NORM
        reg[k] = v;
        sq += dot4(v, v);
#endif
    }
#if NORM
    __shared__ float part[32];
    const float total = group_sum(sq, part, thread_index_in_simdgroup, simdgroup_index_in_threadgroup, simdgroups_per_threadgroup);
    const float scale = rsqrtf(total / DIM + EPS);
    const float4 *ws = (const float4 *)(w + s * DIM);
    HNT *hns = hn + (size_t(m) * HC + s) * DIM;
#pragma unroll
    for (uint k = 0; k < PER_THREAD; k++) {
        const uint i = k * THREADS + tid;
        if (i >= VECS) break;
        const float4 v = reg[k] * (scale * ws[i]);
        store4(hns + 4 * i, v);
#if PACK_X
        // One whole stream per block, in the matvec's quant_x layout.
        pack_x(v, xq, (m * HC + s) * (DIM / 32) + i / 8, i % 8, true);
#endif
    }
#endif
}
