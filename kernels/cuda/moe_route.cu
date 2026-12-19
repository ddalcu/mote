// An MoE block's routing, one row per block (kernels/moe_route.metal): the PICKS largest of the N router logits (the lower
// index on a tie, as torch.topk) with their softmax weights among themselves, which is the reference's top-k of the full
// softmax renormalized; and the shared expert's gate, sigmoid(x . wg). For N == 256 and PICKS <= 8 (256 threads = 8
// warps): each warp extracts its local top-PICKS in registers, then after a single barrier warp 0 merges the candidates
// and computes the softmax in registers. Macros: N, PICKS, DIM, PARTS.
#include "cuda/model.cuh"

#if N != 256 || PICKS > 8 || PARTS != 1
#error "moe_route: 256 experts and at most 8 picks"
#endif

struct Pick {
    uint id;
    float weight;
};

extern "C" __global__ void moe_route(const float *logits, Pick *pick, const float *x, const float *wg, float *shared_gate) {
    GG_BUILTINS
    const uint m = blockIdx.x;
    const uint tid = threadIdx.x;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const float *l = logits + size_t(m) * N;
    __shared__ float sg_val[8 * PICKS];
    __shared__ uint sg_id[8 * PICKS];
    __shared__ float part[8];

    // A NaN logit never equals the warp max, so a warp with fewer than PICKS finite logits would leave a round with
    // no winner and its sg_val / sg_id slot unwritten. fmaxf counts a NaN as -inf; any other logit is unchanged.
    float v = fmaxf(l[tid], NEG_INF);
    for (uint k = 0; k < PICKS; k++) {
        const float mx = warp_max(v);
        const uint win = __reduce_min_sync(FULL_MASK, v == mx ? lane : 32u);
        if (lane == win) {
            sg_val[sg * PICKS + k] = mx;
            sg_id[sg * PICKS + k] = tid;
            v = NEG_INF;
        }
    }

    float dot_s = 0;
    const float4 *x4 = (const float4 *)(x + size_t(m) * DIM);
    const float4 *w4 = (const float4 *)wg;
    for (uint i = tid; i < DIM / 4; i += N) dot_s += dot4(x4[i], w4[i]);
    dot_s = warp_sum(dot_s);
    if (lane == 0) part[sg] = dot_s;

    __syncthreads();
    if (sg != 0) return;

    constexpr uint CANDS = 8 * PICKS;
    float v0 = lane < CANDS ? sg_val[lane] : NEG_INF;
    uint id0 = lane < CANDS ? sg_id[lane] : 0xFFFFFFFFu;
    float v1 = (lane + 32) < CANDS ? sg_val[lane + 32] : NEG_INF;
    uint id1 = (lane + 32) < CANDS ? sg_id[lane + 32] : 0xFFFFFFFFu;
    float my_top = NEG_INF;
    uint my_id = 0;
    for (uint k = 0; k < PICKS; k++) {
        const bool pick0 = (v0 > v1) || (v0 == v1 && id0 < id1);
        const float bv = pick0 ? v0 : v1;
        const uint bi = pick0 ? id0 : id1;
        const float mx = warp_max(bv);
        const uint win_id = __reduce_min_sync(FULL_MASK, bv == mx ? bi : 0xFFFFFFFFu);
        if (lane == k) {
            my_top = mx;
            my_id = win_id;
        }
        if (v0 == mx && id0 == win_id) v0 = NEG_INF;
        else if (v1 == mx && id1 == win_id) v1 = NEG_INF;
    }
    const float top0 = __shfl_sync(FULL_MASK, my_top, 0);
    const float w = lane < PICKS ? __expf(my_top - top0) : 0.0f;
    const float total = warp_sum(w);
    if (lane < PICKS) pick[size_t(m) * PICKS + lane] = Pick{my_id, w / total};
    if (lane == 0) {
        float d = 0;
        for (uint g = 0; g < 8; g++) d += part[g];
        shared_gate[m] = sigmoid(d);
    }
}
