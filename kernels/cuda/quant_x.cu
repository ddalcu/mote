// Quantizes the activation rows an integer matvec or MoE bank reads (kernels/cuda/dp4a.cuh) into records (dp_quant.cuh):
// XR rows of K values, XS apart (a multiple of 4), floats or, XH, halfs. 8 lanes to a slice, 4 values each, so a warp takes
// 4 slices in a load that is whole cache lines. Macros: K, XS, XR, XH. Buffers: 0 the values, 1 the records.
#include "cuda/common.cuh"
#include "cuda/pack_x.cuh"

extern "C" __global__ void __launch_bounds__(128) quant_x(const
#if XH
                                                          half
#else
                                                          float
#endif
                                                              *x, uint8_t *out) {
    const uint lane = threadIdx.x & 31, part = lane & 7;
    const uint g = blockIdx.x * 16 + (threadIdx.x >> 5) * 4 + (lane >> 3);
    const bool live = g < XR * DP_SLICES;
    const uint r = g / DP_SLICES, s = g % DP_SLICES;
    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (live) {
#if XH
        const uint2 u = *(const uint2 *)(x + size_t(r) * XS + 32 * s + 4 * part);
        const float2 lo = __half22float2(*(const __half2 *)&u.x), hi = __half22float2(*(const __half2 *)&u.y);
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
#else
        v = *(const float4 *)(x + size_t(r) * XS + 32 * s + 4 * part);
#endif
    }
    pack_x(v, out, g, part, live);
}
