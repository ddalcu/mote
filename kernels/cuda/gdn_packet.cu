// Write U = solve * (V - diag(pre) K S), Y = diag(pre) Q S + read * U.
// solve = (I + diag(beta) tril(K K^T * decay, -1))^-1 diag(beta),
// read = tril(Q K^T * decay). S is the state at the start of this block.
#include "cuda/gdn_block.cuh"
extern "C" __global__ void gdn_packet(const half *gin, const float *gb, DeltaPacket *packets, const Ctl *ctl) {
    const int h = blockIdx.x, khead = h % NK, base = 16 * blockIdx.y;
    const int live = min(16, int(ctl->n) - base);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, c = 2 * (lane % 4);
    DeltaPacket &packet = packets[blockIdx.y * NV + h];
    __shared__ float kk[16][16], pref[16], beta[16];
    if (tid < 32) {
        const float *rates = gb + (base + min(tid, live - 1)) * 2 * NV + h;
        float x = tid < live ? rates[0] : 0.f;
#pragma unroll
        for (int i = 1; i < 16; i *= 2) {
            float t = __shfl_up_sync(FULL_MASK, x, i);
            if (tid >= i)
                x += t;
        }
        float last = __shfl_sync(FULL_MASK, x, 15);
        if (tid < 16) {
            pref[tid] = x;
            beta[tid] = tid < live ? rates[NV] : 0.f;
            packet.pre[tid] = __expf(x);
            packet.post[tid] = __expf(last - x);
        }
    }
    const half *a = gin + base * CH + ((warp >= 2 ? 0 : NK) + khead) * DK;
    const half *b = gin + base * CH + (NK + khead) * DK;
    const int col = 8 * (warp % 2);
    float acc[4] = {};
#pragma unroll
    for (int k = 0; k < DK; k += 16) {
        const half *aa = a + min(g, live - 1) * CH + k + c;
        const half *ab = a + min(g + 8, live - 1) * CH + k + c;
        const half *bb = b + min(g + col, live - 1) * CH + k + c;
        const uint frag[4] = {hword(aa), hword(ab), hword(aa + 8), hword(ab + 8)};
        mma16816(acc, frag, hword(bb), hword(bb + 8));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int r = g + 8 * (i / 2), j = col + c + i % 2;
        const float w = (j <= r && r < live) ? acc[i] * __expf(pref[r] - pref[j]) : 0.f;
        if (warp < 2)
            kk[r][j] = r > j ? -beta[r] * w : 0.f;
        else
            packet.read[r][j] = __float2half(w);
    }
    __syncthreads();
    // Invert I-L by pivoting columns left to right. Rows share a warp.
    if (tid < 16) {
        float v[16];
#pragma unroll
        for (int j = 0; j < 16; j++)
            v[j] = kk[tid][j];
#pragma unroll
        for (int p = 1; p < 15; p++) {
#pragma unroll
            for (int j = 0; j < p; j++) {
                float x = __shfl_sync(0xffffu, v[j], p);
                if (tid > p)
                    v[j] += v[p] * x;
            }
        }
#pragma unroll
        for (int j = 0; j < 16; j++)
            packet.solve[tid][j] = __float2half((tid == j ? 1.f : v[j]) * beta[j]);
    }
}
