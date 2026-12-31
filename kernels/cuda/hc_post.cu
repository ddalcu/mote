// Bring the fused down projection's low-rank activations and injection
// gates to the representation consumed by hc_tile and the next hc.
#include "cuda/model.cuh"
extern "C" __global__ void hc_post(float *values, half *a) {
    const int m = blockIdx.y, t = threadIdx.x;
    float *row = values + m * (LOW + HC);
    for (int i = t; i < LOW; i += blockDim.x)
        a[m * LOW + i] = __float2half(silu(row[i] / HC));
    if (t < HC)
        row[LOW + t] = 2.0f * sigmoid(row[LOW + t] / HC);
}
