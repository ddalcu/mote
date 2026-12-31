// The int8 tensor-core multiply the chunk family's quantized kernels share (moe_mma.cu, gemm_mma.cu), llama.cpp's mmq way:
// a block of 4 warps multiplies a tile of TR rows of activations (quant_x.cu's records) by 64 weight rows, each warp 16 rows
// of x and 64 / WW of the weight rows. Each K step every thread decodes slices of 32 weights to int8 (dp4a.cuh's `dp_unit`)
// into shared memory, the warps run int8 mma over them 16 values at a time and scale the integer sums into floats.
// Macros: TY, K (a multiple of 32 SLICES), TR (16, 32 or 64).
#define UNIT32 1
#include "cuda/mma.cuh"
#include "cuda/dp4a.cuh"

// A block's weight rows.
#define WR 64
#if TR != 16 && TR != 32 && TR != 64
#error "imma: a tile is 16, 32 or 64 rows, a piece of 16 for each warp over them"
#endif
// The warps over a tile's rows, those over its weight rows, and the 8-row pieces of weight rows a warp multiplies: piece
// p of warp `wi` is the tile's piece wi + WW p, so that a gate bank's pieces and its up bank's are NJ / 2 apart.
#define WT (TR / 16)
#define WW (4 / WT)
#define NJ (8 / WW)
// A record is 12 words: the 8 of a slice's int8, then two floats the scales (an activation's d and d sum; a weight's sc0,
// sc1 and mn). A step takes SLICES of them, which the SLICES lanes of a weight row decode a slice each, so that a warp's
// loads are a few rows' bytes in whole sectors; RPP is the rows a pass of the block's 128 threads decodes.
#define RW (DP_REC / 4)
#ifndef SLICES
#define SLICES 4
#endif
#define RPP (128 / SLICES)
// A shared row's words: a step's slices and 4 more, which puts the 8 rows a lane group reads in distinct banks.
#define WSTR (SLICES * RW + 4)
// The 16-byte pieces of a tile row's step, and a thread's share of the tile's.
#define PPR (SLICES * (DP_REC / 16))
#define PIECES (TR * PPR)
#define CH ((PIECES + 127) / 128)

// acc += the tile's x (`src`: for each of the thread's CH pieces, where the record bytes of step 0 are in global memory)
// times the block's weight rows over all of K; `wrow(r)` is where weight row r (0 to 63) starts.
template <class WRow>
__device__ __forceinline__ void imma_run(float (&acc)[NJ][4], const uint8_t *const (&src)[CH], WRow wrow) {
    __shared__ __align__(16) int wt[WR * WSTR];
    __shared__ __align__(16) int xs[2][TR * WSTR];
    const uint tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5, gid = lane >> 2, tg = lane & 3;
    const int wt_slot = warp % WT, wi = warp / WT;
    const uint part = tid % SLICES;
    constexpr int STEPS = K / (32 * SLICES);

    auto load = [&](int s, int step) {
#pragma unroll
        for (int i = 0; i < CH; i++) {
            const int c = tid + 128 * i;
            if (PIECES % 128 == 0 || c < PIECES) cp_async16(&xs[s][c / PPR * WSTR + c % PPR * 4], src[i] + step * (SLICES * DP_REC));
        }
    };
    load(0, 0);
    cp_async_commit();
#pragma unroll 2
    for (int step = 0; step < STEPS; step++) {
        if (step + 1 < STEPS) load((step + 1) & 1, step + 1);
        cp_async_commit();
#pragma unroll
        for (int i = 0; i < WR / RPP; i++) {
            const uint row = tid / SLICES + i * RPP, u = step * SLICES + part;
            DpUnit d;
            dp_unit(wrow(row) + size_t(u / UPB) * BB, u % UPB, d);
            int *rec = wt + row * WSTR + part * RW;
            ((int4 *)rec)[0] = make_int4(d.q[0], d.q[1], d.q[2], d.q[3]);
            ((int4 *)rec)[1] = make_int4(d.q[4], d.q[5], d.q[6], d.q[7]);
            ((float4 *)rec)[2] = make_float4(d.sc0, d.sc1, d.mn, 0.0f);
        }
        cp_async_wait<1>();
        __syncthreads();
        const int *xt = xs[step & 1];
#pragma unroll
        for (int sl = 0; sl < SLICES; sl++) {
            const int *x0 = xt + (wt_slot * 16 + gid) * WSTR + sl * RW, *x1 = x0 + 8 * WSTR;
            const float xd0 = __int_as_float(x0[8]), xs0 = __int_as_float(x0[9]), xd1 = __int_as_float(x1[8]), xs1 = __int_as_float(x1[9]);
#if TY == 10
            int low[2] = {};
#pragma unroll
            for (int i=0;i<4;i++) {
                low[0] = __dp4a(0x01010101, x0[i], low[0]);
                low[1] = __dp4a(0x01010101, x1[i], low[1]);
            }
#endif
            const uint a_lo[2] = {uint(x0[tg]), uint(x1[tg])}, a_hi[2] = {uint(x0[4 + tg]), uint(x1[4 + tg])};
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                const int *wb = wt + ((wi + WW * j) * 8) * WSTR + sl * RW;
                const int *wg = wb + gid * WSTR;
                int c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
#if DP_SPLIT
                mma_s8(c0, a_lo, uint(wg[tg]));
                mma_s8(c1, a_hi, uint(wg[4 + tg]));
#else
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0[0]), "+r"(c0[1]), "+r"(c0[2]), "+r"(c0[3])
                    : "r"(a_lo[0]), "r"(a_lo[1]), "r"(a_hi[0]), "r"(a_hi[1]), "r"(uint(wg[tg])), "r"(uint(wg[4+tg])));
#endif
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int *wc = wb + (2 * tg + (e & 1)) * WSTR;
                    const float sc0 = __int_as_float(wc[8]), sc1 = __int_as_float(wc[9]), mn = DP_OFFSET ? __int_as_float(wc[10]) : 0.0f;
                    const float xd = e >> 1 ? xd1 : xd0, xsum = e >> 1 ? xs1 : xs0;
#if TY == 10
                    acc[j][e] += xd * (sc0 * float(c0[e]) + sc1 * float(low[e>>1])) + mn * xsum;
#else
                    acc[j][e] += xd * (sc0 * float(c0[e]) + (DP_SPLIT ? sc1 * float(c1[e]) : 0.0f)) + (DP_OFFSET ? mn * xsum : 0.0f);
#endif
                }
            }
        }
        __syncthreads();
    }
}
