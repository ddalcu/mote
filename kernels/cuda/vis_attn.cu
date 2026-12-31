// Bidirectional attention within one image. One block takes TM queries of a head,
// one warp per 16 queries. Keep Q and the online softmax in registers. A K/V
// tile costs O(TN * HD) shared memory regardless of the number of patches.
#include "cuda/mma.cuh"

struct Grid { uint rows, gw; };

__device__ __forceinline__ uint pack_pair(float a, float b) {
    const __half2 pair = __floats2half2_rn(a, b);
    return *(const uint *)&pair;
}

extern "C" __global__ void __launch_bounds__(SGS * 32) vis_attn(const half *heads, half *out, Grid grid) {
    static_assert(HD % 8 == 0 && TM == SGS * 16 && TN % 16 == 0, "mma tile");
    constexpr int LD = HD + (HD % 16 ? 0 : 8);
    constexpr int strips = (HD + 15) / 16;
    __shared__ __align__(16) half sk[TN * LD], sv[TN * LD];
    const int n = grid.rows, head = blockIdx.x;
    const int lane = threadIdx.x & 31, g = lane / 4, t = lane & 3;
    const int r = blockIdx.y * TM + threadIdx.x / 32 * 16 + g;
    const half *q = heads + head * n * HD;
    const half *k = q + HEADS * n * HD, *v = k + HEADS * n * HD;

    // The last strip of a 72-wide head has only eight elements.
    uint qf[strips][4];
#pragma unroll
    for (int s = 0; s < strips; ++s) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int m = r + (i & 1) * 8, d = s * 16 + (i / 2) * 8 + 2 * t;
            qf[s][i] = m < n && d < HD ? *(const uint *)(q + m * HD + d) : 0;
        }
    }
    float acc[HD / 8][4] = {};
    float best[2] = {-3.4e38f, -3.4e38f}, sum[2] = {};
    const float scale = 1.44269504f * rsqrtf(float(HD));
    for (int base = 0; base < n; base += TN) {
        for (int i = threadIdx.x; i < TN * HD / 8; i += SGS * 32) {
            const int row = i / (HD / 8), col = i % (HD / 8) * 8;
            const int x = row * LD + col, y = (base + row) * HD + col;
            if (base + row < n) {
                cp_async16(sk + x, k + y);
                cp_async16(sv + x, v + y);
            } else {
                *(uint4 *)(sk + x) = *(uint4 *)(sv + x) = make_uint4(0, 0, 0, 0);
            }
        }
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        float score[TN / 8][4] = {};
#pragma unroll
        for (int j = 0; j < TN / 8; ++j) {
#pragma unroll
            for (int s = 0; s < strips; ++s) {
                const half *b = sk + (8 * j + g) * LD + 16 * s + 2 * t;
                mma16816(score[j], qf[s], *(const uint *)b, 16 * s + 8 < HD ? *(const uint *)(b + 8) : 0);
            }
        }
        // Four adjacent lanes share each query. Rescale its previous output and
        // denominator by the same factor whenever a larger score arrives.
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float m = best[h];
#pragma unroll
            for (int j = 0; j < TN / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float &z = score[j][2 * h + i];
                    z = base + j * 8 + 2 * t + i < n ? z * scale : -3.4e38f;
                    m = fmaxf(m, z);
                }
            }
            m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 1));
            m = fmaxf(m, __shfl_xor_sync(FULL_MASK, m, 2));
            const float fade = exp2f(best[h] - m);
            float total = 0;
#pragma unroll
            for (int j = 0; j < TN / 8; ++j) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    float &z = score[j][2 * h + i];
                    z = exp2f(z - m);
                    total += z;
                }
            }
            total += __shfl_xor_sync(FULL_MASK, total, 1);
            total += __shfl_xor_sync(FULL_MASK, total, 2);
            best[h] = m;
            sum[h] = fade * sum[h] + total;
#pragma unroll
            for (int j = 0; j < HD / 8; ++j) {
                acc[j][2 * h] *= fade;
                acc[j][2 * h + 1] *= fade;
            }
        }

        // Two score fragments make the A operand. Transpose V on load.
#pragma unroll
        for (int j = 0; j < TN / 8; j += 2) {
            const uint a[4] = {pack_pair(score[j][0], score[j][1]), pack_pair(score[j][2], score[j][3]),
                               pack_pair(score[j + 1][0], score[j + 1][1]), pack_pair(score[j + 1][2], score[j + 1][3])};
#pragma unroll
            for (int d = 0; d < HD / 8; ++d) {
                uint lo, hi;
                const half *p = sv + (j * 8 + (lane & 15)) * LD + 8 * d;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                             : "=r"(lo), "=r"(hi) : "r"(smem_u32(p)));
                mma16816(acc[d], a, lo, hi);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int m = r + h * 8;
        if (m >= n) continue;
        const float inv = 1.0f / sum[h];
#pragma unroll
        for (int j = 0; j < HD / 8; ++j)
            *(__half2 *)(out + (m * HEADS + head) * HD + 8 * j + 2 * t) =
                __floats2half2_rn(acc[j][2 * h] * inv, acc[j][2 * h + 1] * inv);
    }
}
