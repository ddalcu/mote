// Tensor-core building blocks the chunk family's kernels share: asynchronous copies into shared memory, ldmatrix and
// mma.sync m16n8k16 (f16 in, f32 out) as inline PTX, and the tiled multiply of two K-contiguous half matrices.
#include "cuda/common.cuh"

__device__ __forceinline__ uint smem_u32(const void *p) { return (uint)__cvta_generic_to_shared(p); }

// 16 bytes from global to shared memory, past the register file.
__device__ __forceinline__ void cp_async16(void *smem, const void *gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int PENDING>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(PENDING)); }

// Four 8x8 matrices of halfs from shared memory, a row's address from each lane (lanes 8j..8j+7 give matrix j's rows).
__device__ __forceinline__ void ldmatrix_x4(uint r[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(smem_u32(p)));
}

// c += a b: a is 16 x 16 row-major, b 16 x 8 as 8 rows of 16 (K contiguous), c 16 x 8: lane l holds c[l / 4][2 (l % 4) + i]
// for i = 0, 1 in c[0], c[1] and the same of row l / 4 + 8 in c[2], c[3].
__device__ __forceinline__ void mma16816(float c[4], const uint a[4], uint b0, uint b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// c += a b on int8: a is 16 x 16 row-major, b 16 x 8 (8 columns of 16 values), c 16 x 8 as `mma16816`'s. Lane l holds
// a's row l / 4 and l / 4 + 8 in a[0] and a[1], values 4 (l % 4) to +3, and b's column l / 4, the same values.
__device__ __forceinline__ void mma_s8(int c[4], const uint a[2], uint b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(b));
}

// A K step of the tile multiplies, in halfs, and a row of a shared tile: the step then 8 halfs of padding that spread
// the rows over the banks (ldmatrix reads 8 rows of 16 bytes at a time).
#define MM_KS 32
#define MM_LD (MM_KS + 8)

// out[BM rows][BN cols] += a[BM][K] b[BN][K]^T for a block of WARPS_M x WARPS_N warps, each over its (BM / WARPS_M) x
// (BN / WARPS_N) part, in registers: acc[mi][ni] is the 16 x 8 piece mi, ni of the warp's part. Rows of `a` past
// `a_rows` and of `b` past `b_rows` read the last one that exists (their sums are not to be stored). Both are `ld` halfs
// a row, which is also the K the sums run over (a multiple of 8 for PAD_K, else of MM_KS). Two stages of
// `sa` [BM * MM_LD] and `sb` [BN * MM_LD] halfs a stage, copied asynchronously one K step ahead of the multiply.
template <int BM, int BN, int WARPS_M, int WARPS_N, bool PAD_K = false>
struct TileMul {
    static constexpr int THREADS = 32 * WARPS_M * WARPS_N;
    static constexpr int MI = BM / WARPS_M / 16;
    static constexpr int NI = BN / WARPS_N / 8;
    float acc[MI][NI][4];

    __device__ TileMul() {
#pragma unroll
        for (int i = 0; i < MI; i++) {
#pragma unroll
            for (int j = 0; j < NI; j++) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
        }
    }

    // Stage `s` takes K columns [k0, k0 + MM_KS) of both operands.
    __device__ static void load(half *sa, half *sb, const half *a, int a_rows, const half *b, int b_rows, int ld, int k0, int s) {
        const int t = threadIdx.x;
#pragma unroll
        for (int c = t; c < BM * MM_KS / 8; c += THREADS) {
            const int r = c / (MM_KS / 8), k = (c % (MM_KS / 8)) * 8;
            if (PAD_K && k0 + k >= ld) *(uint4 *)(sa + (s * BM + r) * MM_LD + k) = make_uint4(0, 0, 0, 0);
            else cp_async16(sa + (s * BM + r) * MM_LD + k, a + size_t(min(r, a_rows - 1)) * ld + k0 + k);
        }
#pragma unroll
        for (int c = t; c < BN * MM_KS / 8; c += THREADS) {
            const int r = c / (MM_KS / 8), k = (c % (MM_KS / 8)) * 8;
            if (PAD_K && k0 + k >= ld) *(uint4 *)(sb + (s * BN + r) * MM_LD + k) = make_uint4(0, 0, 0, 0);
            else cp_async16(sb + (s * BN + r) * MM_LD + k, b + size_t(min(r, b_rows - 1)) * ld + k0 + k);
        }
    }

    __device__ void run(half *sa, half *sb, const half *a, int a_rows, const half *b, int b_rows, int ld) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int wm = (warp / WARPS_N) * (BM / WARPS_M), wn = (warp % WARPS_N) * (BN / WARPS_N);
        const int steps = (ld + (PAD_K ? MM_KS - 1 : 0)) / MM_KS;
        load(sa, sb, a, a_rows, b, b_rows, ld, 0, 0);
        cp_async_commit();
        for (int kt = 0; kt < steps; kt++) {
            if (kt + 1 < steps) load(sa, sb, a, a_rows, b, b_rows, ld, (kt + 1) * MM_KS, (kt + 1) & 1);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();
            const half *ta = sa + (kt & 1) * BM * MM_LD, *tb = sb + (kt & 1) * BN * MM_LD;
#pragma unroll
            for (int kk = 0; kk < MM_KS; kk += 16) {
                uint fa[MI][4], fb[NI][2];
#pragma unroll
                for (int i = 0; i < MI; i++) {
                    const int r = wm + i * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                    ldmatrix_x4(fa[i], ta + r * MM_LD + kk + (lane >> 4) * 8);
                }
#pragma unroll
                for (int j = 0; j < NI; j += 2) {
                    uint r4[4];
                    const int r = wn + j * 8 + (lane & 7) + (lane >> 4) * 8;
                    ldmatrix_x4(r4, tb + r * MM_LD + kk + ((lane >> 3) & 1) * 8);
                    fb[j][0] = r4[0];
                    fb[j][1] = r4[1];
                    fb[j + 1][0] = r4[2];
                    fb[j + 1][1] = r4[3];
                }
#pragma unroll
                for (int i = 0; i < MI; i++) {
#pragma unroll
                    for (int j = 0; j < NI; j++) mma16816(acc[i][j], fa[i], fb[j][0], fb[j][1]);
                }
            }
            __syncthreads();
        }
    }

    // The row and column of the block's tile that element (e / 2 * 8 + gid, 2 tid4 + e % 2) of piece (i, j) is.
    __device__ static int row_of(int i, int e) { return (threadIdx.x >> 5) / WARPS_N * (BM / WARPS_M) + i * 16 + ((threadIdx.x & 31) >> 2) + (e >> 1) * 8; }
    __device__ static int col_of(int j) { return (threadIdx.x >> 5) % WARPS_N * (BN / WARPS_N) + j * 8 + (threadIdx.x & 3) * 2; }
};
