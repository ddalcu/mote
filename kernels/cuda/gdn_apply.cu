// The running matrix is held as 16x8 FP32 accumulator fragments.
// Eight columns per warp, four warps share the Q/K tile. The history
// at a mark, and the final history, use the original [value,key] order.
#include "cuda/gdn_block.cuh"
__device__ __forceinline__ uint transpose8(uint x) {
    uint y;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(y) : "r"(x));
    return y;
}
__device__ __forceinline__ void get_A(uint a[4], const half x[16][16], int g, int c) {
    a[0] = hword(&x[g][c]);
    a[1] = hword(&x[g + 8][c]);
    a[2] = hword(&x[g][8 + c]);
    a[3] = hword(&x[g + 8][8 + c]);
}
struct TileData {
    half q[16][136], k[16][136], v[16][32];
    DeltaPacket p;
};
__device__ __forceinline__ void stage_data(TileData &d, const half *x, const DeltaPacket *p, int h, int v, int live) {
    int tid = threadIdx.x;
#pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int r = tid / 16 + pass * 8, k = (tid % 16) * 8;
        const half *row = x + min(r, live - 1) * CH + (h % NK) * DK + k;
        cp_async16(d.q[r] + k, row);
        cp_async16(d.k[r] + k, row + NK * DK);
    }
    if (tid < 64) {
        int r = tid / 4, j = (tid % 4) * 8;
        cp_async16(d.v[r] + j, x + min(r, live - 1) * CH + (2 * NK + h) * DK + v + j);
    }
    if (tid < sizeof(DeltaPacket) / 16)
        cp_async16((uint4 *)&d.p + tid, (const uint4 *)p + tid);
    cp_async_commit();
}
extern "C" __global__ void __launch_bounds__(128)
    gdn_apply(const half *gin, const DeltaPacket *packets, float *state, float *out, const Ctl *ctl, float *kept) {
    __shared__ __align__(16) TileData buf[2];
    const int h = blockIdx.y, col = blockIdx.x * 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int g = lane / 4, c = 2 * (lane % 4), v = col + 8 * warp + c, n = ctl->n;
    const int arow = (lane % 16), acol = 8 * (lane / 16);
    const int off = (h * DK + v) * DK + g;
    stage_data(buf[0], gin, packets + h, h, col, n);
    float s[8][4];
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int e = 0; e < 4; e++)
            s[i][e] = state[off + 16 * i + (e % 2) * DK + 8 * (e / 2)];
    }
    for (int base = 0; base < n; base += 16) {
        const int step = base / 16;
        if (base + 16 < n)
            stage_data(buf[(step + 1) & 1], gin + (base + 16) * CH, packets + (step + 1) * NV + h, h, col, n - base - 16);
        else
            cp_async_commit();
        if (base == int(ctl->keep) && base) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
#pragma unroll
                for (int e = 0; e < 4; e++)
                    kept[off + 16 * i + (e % 2) * DK + 8 * (e / 2)] = s[i][e];
            }
        }
        cp_async_wait<1>();
        __syncthreads();
        TileData &b = buf[step & 1];
        float pred[4] = {}, hist[4] = {};
        uint keys[8][4];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            uint q[4];
            ldmatrix_x4(q, &b.q[arow][16 * i + acol]);
            ldmatrix_x4(keys[i], &b.k[arow][16 * i + acol]);
            const uint l = transpose8(hpair(s[i][0], s[i][1]));
            const uint r = transpose8(hpair(s[i][2], s[i][3]));
            mma16816(pred, keys[i], l, r);
            mma16816(hist, q, l, r);
        }
        float resid[4];
#pragma unroll
        for (int e = 0; e < 4; e++) {
            int t = g + 8 * (e / 2);
            float a = b.p.pre[t];
            resid[e] = __half2float(b.v[t][8 * warp + c + e % 2]) - a * pred[e];
            hist[e] *= a;
        }
        uint solve[4], read[4];
        get_A(solve, b.p.solve, g, c);
        get_A(read, b.p.read, g, c);
        float u[4] = {};
        mma16816(u, solve, transpose8(hpair(resid[0], resid[1])), transpose8(hpair(resid[2], resid[3])));
        mma16816(hist, read, transpose8(hpair(u[0], u[1])), transpose8(hpair(u[2], u[3])));
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int r = base + g + 8 * j;
            if (r < n)
                *(float2 *)(out + (r * NV + h) * DK + v) = make_float2(hist[2 * j], hist[2 * j + 1]);
        }
        const float a0 = b.p.post[g], a1 = b.p.post[g + 8], dec = b.p.pre[15];
        const uint ul = transpose8(hpair(u[0] * a0, u[1] * a0));
        const uint ur = transpose8(hpair(u[2] * a1, u[3] * a1));
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint kt[4] = {transpose8(keys[i][0]), transpose8(keys[i][2]), transpose8(keys[i][1]), transpose8(keys[i][3])};
#pragma unroll
            for (int e = 0; e < 4; e++)
                s[i][e] *= dec;
            mma16816(s[i], kt, ul, ur);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; i++) {
#pragma unroll
        for (int e = 0; e < 4; e++)
            state[off + 16 * i + (e % 2) * DK + 8 * (e / 2)] = s[i][e];
    }
}
