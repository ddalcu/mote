// The logits a chunk at a time, one chunk per warp (kernels/logit_stats.metal): its maximum and the sum of exp(x -
// maximum). The host finds the top tokens from the maxima (reading only chunks that can hold one) and the log-sum-exp
// from the sums. Macros: VOCAB, CHUNK.
#include "cuda/model.cuh"

extern "C" __global__ void logit_stats(const float *logits, float2 *stats) {
    GG_BUILTINS
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const uint chunks = (VOCAB + CHUNK - 1) / CHUNK;
    const uint c = blockIdx.x * 2 + sg;
    const uint m = blockIdx.y;
    if (c >= chunks) return;
    const float *x = logits + size_t(m) * VOCAB + c * CHUNK;
    const uint n = min(uint(CHUNK), VOCAB - c * CHUNK);
    float best = NEG_INF;
    for (uint i = lane; i < n; i += 32) best = fmaxf(best, x[i]);
    best = warp_max(best);
    float total = 0;
    uint first = 0xffffffffu;
    for (uint i = lane; i < n; i += 32) {
        total += __expf(x[i] - best);
        if (x[i] == best) first = min(first, i);
    }
#ifdef TOP_ROWS
    // The first id wins ties. Keep the regular statistics intact for
    // sampled requests and requests that ask for log probabilities.
#pragma unroll
    for (int d = 16; d; d >>= 1) first = min(first, __shfl_xor_sync(FULL_MASK, first, d));
    if (lane == 0) stats[size_t(TOP_ROWS + m) * chunks + c] = make_float2(best, __uint_as_float(c * CHUNK + first));
#endif
    total = warp_sum(total);
    if (lane == 0) stats[size_t(m) * chunks + c] = make_float2(best, total);
}
