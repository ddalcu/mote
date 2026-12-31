// out[M, N] = act(x[M, K] w^T) straight off the blocks: the row family's linear (kernels/matvec.metal). A warp takes
// output rows, its lanes the row's decode units in turn, each unit against all M activation rows. Macros: TY, K, N, M,
// XS (floats between activation rows, default K), OS (between rows of out, default N), and
//   ACT    0 nothing; 1 the hyper-connection's low-rank output: silu(v / HC) on rows below LOW, the stream injection
//          weights 2 sigmoid(v / HC) on the rest; 2 SwiGLU's second half: silu(gate) * v with `gate` the same rows of
//          another projection; 3 (picks only) times the pick's routing weight; 8 GatedDeltaNet's causal conv on the
//          CH rows below the gate's, over the ctl->n tokens, its state `cs` (TAPS - 1 inputs a channel, a slot SLOT
//          floats after another) carried in the lane
//   PICKS  0: one weight. Else the bank of an MoE: instance z is pick z % PICKS of token z / PICKS, its weight rows
//          start at expert pick[z].id; XDIV says how many picks share an activation row
//   PAIR   w is a SwiGLU's gate and `up` its other half: out = silu(x w^T) * (x up^T)
//   DP4A   1: integer arithmetic against the activations quantized to 8 bits (cuda/dp4a.cuh), which buffer 1 holds as
//          quant_x.cu's records; 0: the decoders' floats against the activations as they are
#include "cuda/quant.cuh"
#include "cuda/model.cuh"
#if DP4A
#include "cuda/dp4a.cuh"
#endif

struct Pick {
    uint id;
    float weight;
};

#ifndef XS
#define XS K
#endif
#ifndef OS
#define OS N
#endif

#if PICKS
#define MV_ROWS 1
#define MV_BANK (size_t(pick[z].id) * N * ROWB)
#define MV_X (x + size_t(z / XDIV) * XS)
#else
#define MV_ROWS M
#define MV_BANK 0
#define MV_X x
#endif
#define NR (1 + PAIR)
// Instances of the matvec: an MoE bank's picks of every token, else one.
#define Z (PICKS ? M * PICKS : 1)
#if DP4A
// The lanes a row takes (DP_SLICES a row, a power of two when under 32) and the rows a warp takes at once, and the
// weights' slices (32 weights) a block holds.
#define LANES (DP_SLICES >= 32 ? 32 : DP_SLICES)
#define RPW (32 / LANES)
#define SPB (BE / 32)
#endif

extern "C" __global__ void matvec(const uint8_t *w,
#if DP4A
                                  const uint8_t *x,
#else
                                  const float *x,
#endif
                                  float *out
#if PAIR
                                  , const uint8_t *up
#elif ACT == 2
                                  , const float *gate
#elif ACT == 8
                                  , const float *cw, float *cs, const Ctl *ctl
#endif
#if PICKS
                                  , const Pick *pick
#endif
) {
    GG_BUILTINS
    const uint lid = thread_index_in_simdgroup;
#ifdef SPLIT_FLOAT
    // Qwen4's F32 router and narrow BF16 projections. Four lanes
    // share each 32-value unit, one per component of GgDot's float4.
    // Add the components and then the two units per lane in precisely
    // the order of the usual single-warp dot.
    const uint row = blockIdx.y;
    const uint warp = threadIdx.y;
    const uint tid = warp * 32 + lid;
    const uint unit = tid / 4, component = tid % 4;
    const uint start = UNIT * unit + component;
    float v[M] = {};
#pragma unroll
    for (uint i = 0; i < UNIT; i += 4) {
#if TY == 0
        const float q = ((const float *)w)[row * K + start + i];
#else
        const float q = __uint_as_float(uint(((const ushort *)w)[row * K + start + i]) << 16);
#endif
#pragma unroll
        for (uint m = 0; m < M; m++) v[m] += q * x[m * XS + start + i];
    }
    __shared__ float terms[M][64];
#pragma unroll
    for (uint m = 0; m < M; m++) {
        float a = v[m];
#pragma unroll
        for (uint i = 1; i < 4; i++) a += __shfl_sync(FULL_MASK, v[m], i, 4);
        if (!component) terms[m][unit] = a;
    }
    __syncthreads();
    if (warp < M) {
        const uint m = warp;
        const float a = warp_sum(terms[m][lid] + terms[m][lid + 32]);
        if (!lid) out[m * OS + row] = a;
    }
#else
#if DP4A
#ifdef DP_GRID_T
    DP_GRID_STAGE
    __syncthreads();
#endif
    // A row's slices go to LANES lanes: a warp takes a few rows at once where a row has fewer than 32.
    const uint sub = lid % LANES, warps = gridDim.y * simdgroups_per_threadgroup;
    const uint first = (blockIdx.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup) * RPW + lid / LANES;
    const uint step = warps * RPW;
    // Every lane of a warp meets the shuffles: the warp's last pass runs the rows past the end as the last one.
    for (uint base = first - lid / LANES; base < Z * N; base += step) {
        const uint task = min(base + lid / LANES, Z * N - 1);
        const bool live = base + lid / LANES < Z * N && sub == 0;
#else
    GG_STAGE
    // A warp takes the tasks (instance, output row) a grid's warps apart: the codebook GG_STAGE copies is paid once a
    // block, which a few rows of a few bits a weight could not repay.
    const uint warps = gridDim.y * simdgroups_per_threadgroup;
    for (uint task = blockIdx.y * simdgroups_per_threadgroup + simdgroup_index_in_threadgroup; task < Z * N; task += warps) {
        const bool live = lid == 0;
#endif
        const uint z = task / N, row = task % N;
        const uint8_t *mv_w = w + MV_BANK;
#if PAIR
        const uint8_t *mv_up = up + MV_BANK;
#endif
        float sum[NR][MV_ROWS];
#pragma unroll
        for (uint r = 0; r < NR; r++) {
#pragma unroll
            for (uint m = 0; m < MV_ROWS; m++) sum[r][m] = 0.0f;
        }
#if DP4A
        for (uint sl = sub; sl < DP_SLICES; sl += LANES) {
#pragma unroll
            for (uint r = 0; r < NR; r++) {
#if PAIR
                const uint8_t *blk = (r == 0 ? mv_w : mv_up) + (size_t(row) * NB + sl / SPB) * BB;
#else
                const uint8_t *blk = mv_w + (size_t(row) * NB + sl / SPB) * BB;
#endif
#pragma unroll
                for (uint m = 0; m < MV_ROWS; m++) {
                    const DpSlice q = dp_load(x, (PICKS ? z / XDIV : m) * DP_SLICES + sl);
                    const int xq[8] = {q.q[0].x, q.q[0].y, q.q[0].z, q.q[0].w, q.q[1].x, q.q[1].y, q.q[1].z, q.q[1].w};
                    sum[r][m] += dp_slice(blk, sl % SPB, xq, q.d, q.s);
                }
            }
        }
#pragma unroll
        for (uint r = 0; r < NR; r++) {
#pragma unroll
            for (uint m = 0; m < MV_ROWS; m++) {
#pragma unroll
                for (uint o = LANES / 2; o > 0; o >>= 1) sum[r][m] += __shfl_xor_sync(FULL_MASK, sum[r][m], o);
            }
        }
#else
        const float *mv_x = MV_X;
        for (uint u = lid; u < K / UNIT; u += 32) {
#pragma unroll
            for (uint r = 0; r < NR; r++) {
                GgDot<float, MV_ROWS, XS> o(mv_x + u * UNIT);
#if PAIR
                DEQ_AT(r == 0 ? mv_w : mv_up, row, u / UPB, u % UPB, o);
#else
                DEQ_AT(mv_w, row, u / UPB, u % UPB, o);
#endif
#pragma unroll
                for (uint m = 0; m < MV_ROWS; m++) sum[r][m] += o.acc[m].x + o.acc[m].y + o.acc[m].z + o.acc[m].w;
            }
        }
#pragma unroll
        for (uint r = 0; r < NR; r++) {
#pragma unroll
            for (uint m = 0; m < MV_ROWS; m++) sum[r][m] = warp_sum(sum[r][m]);
        }
#endif
        if (!live) continue;
#if ACT == 8
        if (row < CH) {
            float s[TAPS];
            for (uint k = 0; k < TAPS - 1; k++) s[k] = cs[size_t(ctl->cur) * SLOT + row * (TAPS - 1) + k];
            for (uint m = 0; m < MV_ROWS; m++) {
                if (m >= ctl->n) break;
                s[TAPS - 1] = sum[0][m];
                float v = 0;
                for (uint k = 0; k < TAPS; k++) v += cw[row * TAPS + k] * s[k];
                out[size_t(m) * OS + row] = silu(v);
                for (uint k = 0; k < TAPS - 1; k++) {
                    s[k] = s[k + 1];
                    cs[size_t(min(m, uint(SLOTS - 1))) * SLOT + row * (TAPS - 1) + k] = s[k];
                }
            }
            continue;
        }
#endif
#pragma unroll
        for (uint m = 0; m < MV_ROWS; m++) {
            const size_t at = size_t(z * MV_ROWS + m) * OS + row;
            float v = sum[0][m];
#if PAIR
            v = silu(v) * sum[1][m];
#elif ACT == 1
            v = row < LOW ? silu(v / HC) : 2.0f * sigmoid(v / HC);
#elif ACT == 2
            v *= silu(gate[at]);
#elif ACT == 3
            v *= pick[z].weight;
#endif
            out[at] = v;
        }
    }
#endif
}
