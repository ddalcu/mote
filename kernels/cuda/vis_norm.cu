// One 4-float vector per thread, one complete vision patch per block.
#include "cuda/model.cuh"

extern "C" __global__ void vis_norm(const float *x, const float *w, const float *bias, half *out) {
    static_assert(DIM % 128 == 0, "a whole number of warps per patch");
    const int i = 4 * threadIdx.x;
    const int at = blockIdx.x * DIM + i;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    __shared__ float partial[DIM / 128];
    const float4 v = *(const float4 *)(x + at);
    const float mu = group_sum(v.x + v.y + v.z + v.w, partial, lane, warp, DIM / 128) / DIM;
    const float a = v.x - mu, b = v.y - mu, c = v.z - mu, d = v.w - mu;
    const float inv = rsqrtf(group_sum(a*a + b*b + c*c + d*d, partial, lane, warp, DIM / 128) / DIM + EPS);
    const float4 s = *(const float4 *)(w + i), t = *(const float4 *)(bias + i);
    *(__half2 *)(out + at) = __floats2half2_rn(a * inv * s.x + t.x, b * inv * s.y + t.y);
    *(__half2 *)(out + at + 2) = __floats2half2_rn(c * inv * s.z + t.z, d * inv * s.w + t.w);
}
