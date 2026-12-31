// An MoE bank over a chunk on the tensor cores in integers (kernels/cuda/moe_gather.cu's job): out[i] = act(x[i]
// w[expert of i]^T) for the (token, expert) pairs sorted by expert (moe_sort). The activations are quantized (quant_x.cu):
// `x` is their records, a token's, or, XT 0, a sorted pair's own. An expert's run is cut into tiles of TR rows; block
// (g, t) is tile t times 64 of the expert's weight rows, the multiply imma.cuh's. Macros: TY, K, N (outputs an expert),
// EXPERTS, TR, XT (the picks a token has, or 0), and ACT: 0 the sums as floats, in sorted order; 2 SwiGLU's second half
// times the pair's routing weight, silu(gate) * v * weight, as halfs in sorted order; 3 the sums as halfs at the pair's
// own row (`order`'s). PAIR: w is a gate bank and `up` its up bank, of one type, and a block's weight rows 32 outputs of
// each: ACT 2 without the gate rows ever leaving the registers.
// Buffers: 0 x, 1 the bank, 2 out, 3 `up` (PAIR) or the gate rows (ACT 2), then the picks, the order and the runs.
#include "cuda/imma.cuh"
#include "cuda/model.cuh"

struct Pick {
    uint id;
    float weight;
};

#define COLS (WR / (1 + PAIR))

#if PAIR || ACT == 2 || ACT == 3
typedef half OT;
#else
typedef float OT;
#endif

#if TR >= 32 && SLICES == 4 && K % 256 == 0 && (TY == 16 || TY == 17 || TY == 18 || TY == 19 || TY == 21 || TY == 22 || TY == 29)
#define RAW_MOE 1
#include "cuda/moe_frag.cuh"
#endif

extern "C" __global__ void __launch_bounds__(128) moe_mma(const uint8_t *x, const uint8_t *w, OT *out
#if PAIR
                                                          , const uint8_t *up
#elif ACT == 2
                                                          , const float *gate
#endif
                                                          , const Pick *pick, const uint *order, const int *runs) {
    GG_BUILTINS
    const uint tid = threadIdx.x;
    const int t = blockIdx.y;
    const int *offs = runs;
    const int *tiles = runs + EXPERTS + 1;
    if (t >= tiles[EXPERTS]) return;
    DP_GRID_STAGE
    int lo = 0, hi = EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (tiles[mid] <= t) lo = mid; else hi = mid - 1;
    }
    const int m0 = offs[lo] + (t - tiles[lo]) * TR;
    const int live = min(TR, offs[lo + 1] - m0);
    const uint n0 = blockIdx.x * COLS;

    const uint8_t *src[CH];
#pragma unroll
    for (int i = 0; i < CH; i++) {
        const int c = tid + 128 * i, row = m0 + min(c / PPR, live - 1);
#if XT
        src[i] = x + size_t(order[row] / XT) * (DP_SLICES * DP_REC) + c % PPR * 16;
#else
        src[i] = x + size_t(row) * (DP_SLICES * DP_REC) + c % PPR * 16;
#endif
    }
    __syncthreads();

#if RAW_MOE
    direct_expert(src, [&](uint row) {
#if PAIR
        const uint8_t *we = (row < COLS ? w : up) + size_t(lo) * N * ROWB;
#else
        const uint8_t *we = w + size_t(lo) * N * ROWB;
#endif
        return we + size_t(n0 + row % COLS) * NB * BB;
    }, out,
#if ACT == 2 && !PAIR
        gate,
#else
        nullptr,
#endif
        pick, order, m0, n0, live);
#else
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tg = lane & 3;
    const int wt_slot = warp % WT, wi = warp / WT;
    float acc[NJ][4];
#pragma unroll
    for (int j = 0; j < NJ; j++) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
    imma_run(acc, src, [&](uint row) {
#if PAIR
        const uint8_t *we = (row < COLS ? w : up) + size_t(lo) * N * ROWB;
#else
        const uint8_t *we = w + size_t(lo) * N * ROWB;
#endif
        return we + size_t(n0 + row % COLS) * NB * BB;
    });
    // Each warp's 16 rows: the lane's and the 8 below.
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int r = wt_slot * 16 + gid + 8 * h;
        if (r >= live) continue;
        const uint pair_at = order[m0 + r];
        const float weight = pick[pair_at].weight;
#pragma unroll
        for (int j = 0; j < (PAIR ? NJ / 2 : NJ); j++) {
            const int c = (wi + WW * j) * 8 + tg * 2;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const float v = acc[j][2 * h + e];
                const size_t to = size_t(m0 + r) * N + n0 + c + e;
#if PAIR
                out[to] = __float2half(acc[j + NJ / 2][2 * h + e] * silu(v) * weight);
#elif ACT == 2
                out[to] = __float2half(v * silu(gate[to]) * weight);
#elif ACT == 3
                out[size_t(pair_at) * N + n0 + c + e] = __float2half(v);
#else
                out[to] = v;
#endif
            }
        }
    }
#endif
}
