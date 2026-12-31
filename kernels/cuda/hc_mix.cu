// A hyper-connection's read: out[m][i] = mean over the HC streams s of sigmoid(a[m] . up[s * DIM + i]) * hn[m][s * DIM +
// i], with `a` the low-rank activations (rows XS apart) and `hn` the normed streams (kernels/hc_mix.metal). A
// simdgroup packs 32 / (HC * (K / UNIT)) outputs in parallel: a lane a unit of one stream's row.
// Macros: TY, K (the low rank), N (HC * DIM), M, XS, HC, DIM.
#include "cuda/quant.cuh"
#include "cuda/model.cuh"

#define MV_UNITS (K / UNIT)
#define GROUP_LANES (HC * MV_UNITS)
#if GROUP_LANES > 32 || (32 % GROUP_LANES) != 0 || (MV_UNITS & (MV_UNITS - 1)) != 0 || (HC & (HC - 1)) != 0
#error "hc_mix: the low rank's units and the streams must pack a warp"
#endif
#define PER_SG (32 / GROUP_LANES)

extern "C" __global__ void hc_mix(const uint8_t *w, const float *a, const float *hn, float *out) {
    GG_BUILTINS
#if defined(HC_INT8) && (XS % 4 == 0) && TY == 8 && K == 256 && HC == 4 && M <= 4
    // Four warps share the low-rank input. Each warp builds one
    // activation row, scaled independently in groups of 32.
    __shared__ int qa[M][64];
    __shared__ float da[M][8];
    const uint lane = threadIdx.x;
    const uint warp = threadIdx.y;
    if (warp < M) {
#pragma unroll
        for (uint pass = 0; pass < 2; pass++) {
            uint t = pass * 32 + lane;
            float4 v = *(const float4 *)(a + warp * XS + 4 * t);
            float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
            for (uint delta = 1; delta < 8; delta *= 2)
                peak = fmaxf(peak, __shfl_xor_sync(FULL_MASK, peak, delta));
            float id = peak > 0 ? 127.f / peak : 0;
            if (!(lane % 8))
                da[warp][t / 8] = peak * (1.f / 127);
            qa[warp][t] = (__float2int_rn(v.x * id) & 255) | ((__float2int_rn(v.y * id) & 255) << 8) |
                          ((__float2int_rn(v.z * id) & 255) << 16) | (uint(__float2int_rn(v.w * id)) << 24);
        }
    }
    __syncthreads();
    const uint col = blockIdx.y * 4 + warp;
    if (col >= DIM)
        return;
    const uint stream = lane / 8, block = lane % 8;
    const ushort *q = (const ushort *)w + ((stream * DIM + col) * 8 + block) * 17;
    const float wd = __half2float(__ushort_as_half(q[0]));
    int sums[M] = {};
#pragma unroll
    for (uint k = 0; k < 8; ++k) {
        int packed = int(uint(q[1 + 2 * k]) | (uint(q[2 + 2 * k]) << 16));
#pragma unroll
        for (uint m = 0; m < M; ++m)
            sums[m] = __dp4a(packed, qa[m][block * 8 + k], sums[m]);
    }
#pragma unroll
    for (uint m = 0; m < M; ++m) {
        float sum = wd * da[m][block] * float(sums[m]);
#pragma unroll
        for (uint h = 1; h < 8; h *= 2)
            sum += __shfl_xor_sync(FULL_MASK, sum, h);
        float v = block == 0 ? sigmoid(sum) * hn[(m * HC + stream) * DIM + col] : 0;
        v += __shfl_xor_sync(FULL_MASK, v, 8);
        v += __shfl_xor_sync(FULL_MASK, v, 16);
        if (!lane)
            out[m * DIM + col] = v * 0.25f;
    }
    return;
#endif
    GG_STAGE
    const uint lid = thread_index_in_simdgroup;
    const uint slot = lid / GROUP_LANES;
    const uint rem = lid % GROUP_LANES;
    const uint s = rem / MV_UNITS;
    const uint u = rem % MV_UNITS;
    const uint i = (blockIdx.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * PER_SG + slot;
    const bool live = i < DIM;
    GgDot<float, M, XS> o(a + u * UNIT);
    if (live) DEQ_AT(w, i + s * DIM, u / UPB, u % UPB, o);
#pragma unroll
    for (uint m = 0; m < M; m++) {
        float dot = o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
        for (uint off = 1; off < MV_UNITS; off <<= 1) dot += __shfl_xor_sync(FULL_MASK, dot, off);
        float v = live && u == 0 ? sigmoid(dot) * hn[(m * HC + s) * DIM + i] : 0.0f;
        for (uint off = MV_UNITS; off < GROUP_LANES; off <<= 1) v += __shfl_xor_sync(FULL_MASK, v, off);
        if (rem == 0 && live) out[m * DIM + i] = v / HC;
    }
}
