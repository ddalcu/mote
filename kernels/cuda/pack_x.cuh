// Eight lanes share a 32-value activation slice. Every lane in the
// warp must participate even when its slice is past the last row.
#include "cuda/dp_quant.cuh"

__device__ __forceinline__ void pack_x(float4 v, uint8_t *out, uint g, uint part, bool live) {
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (uint o = 1; o < 8; o <<= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, o));
    const float d = amax * (1.0f / 127.0f), id = d > 0.0f ? 1.0f / d : 0.0f;
    const int a = __float2int_rn(v.x * id), b = __float2int_rn(v.y * id), c = __float2int_rn(v.z * id), e = __float2int_rn(v.w * id);
    int sum = a + b + c + e;
#pragma unroll
    for (uint o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(FULL_MASK, sum, o);
    if (!live) return;
    uint8_t *rec = out + size_t(g) * DP_REC;
    *(int *)(rec + 4 * part) = (a & 0xFF) | ((b & 0xFF) << 8) | ((c & 0xFF) << 16) | (uint(e) << 24);
    if (part == 0) *(float2 *)(rec + 32) = make_float2(d, d * float(sum));
}
