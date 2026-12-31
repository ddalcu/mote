// Attention over a chunk on the tensor cores (attn_walk.cu's job): a warp takes a key-value head and one or two rows. Each row uses the 8
// query heads as half of the 16 rows of m16n8k16, the keys of 4 blocks of RATIO as its 16 columns for q.k and
// as the k of p.v, 16 at a time with the softmax carried along. The keys and values go to registers as they are read:
// dims are numbered so that a lane's share of a 64-dim group is 16 in a row (the sums over a dot product do not care in
// what order they run), and a lane's 8 dims of v are 8 columns apart in the output. q and out are halfs [row][head][HD],
// the gate the second half of a head's `qg` row. Macros: HEADS (8 a key-value head), KV, HD (a multiple of 64), KVS,
// BUDGET, RATIO (4). Buffers: 0 q, 1 the key cache, 2 the value cache, 3 qg, 4 out, 5 the control block, 6 the picked blocks.
#include "cuda/mma.cuh"
#include "cuda/model.cuh"

#if HEADS / KV != 8 || RATIO != 4 || HD % 64 != 0
#error "attn_mma: 8 heads a key-value head, blocks of four keys, HD a multiple of 64"
#endif
#define PICKS (BUDGET / RATIO)
// 64-dim groups.
#define NG (HD / 64)

__device__ __forceinline__ uint pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const uint *)&h;
}

// Before sparse selection starts, adjacent queries attend to the same keys
// except for the last token. Fill both halves of the MMA and mask that
// token for the earlier query. Sparse rows retain independent block walks.
template <int R>
__device__ __forceinline__ void attend(uint m, const half *q, const half *kc, const half *vc, const float *qg, half *out, const Ctl *ctl, const uint *sel) {
    const int lane = threadIdx.x, gid = lane >> 2, tg = lane & 3;
    const int last = int(ctl->pos + m + R - 1);
    const int complete = (last + 1) / RATIO;
    const int nsel = min(PICKS, complete);
    const int ntail = last + 1 - complete * RATIO;
    // The blocks to walk: the row's picks (every block while they fit the budget), then the unfinished one.
    const int walk = nsel + (ntail > 0 ? 1 : 0);
    const uint *blk = sel + m * PICKS;
    const uint head0 = m * HEADS + blockIdx.y * 8;
    const half *kb = kc + blockIdx.y * HD, *vb = vc + blockIdx.y * HD;
    const float scale = rsqrtf(float(HD)) * LOG2E;
    auto block_of = [&](int u) { return u >= nsel ? complete : complete > PICKS ? int(blk[u]) : u; };

    // This lane's share of head gid's query: 16 dims of each group, as the A fragments of 4 steps.
    uint qa[R][NG][8];
#pragma unroll
    for (int r=0;r<R;r++)
#pragma unroll
    for (int g = 0; g < NG; g++) {
        const uint4 *p = (const uint4 *)(q + size_t(head0 + r * HEADS + gid) * HD + 64 * g + 16 * tg);
        const uint4 a = p[0], b = p[1];
        qa[r][g][0] = a.x, qa[r][g][1] = a.y, qa[r][g][2] = a.z, qa[r][g][3] = a.w, qa[r][g][4] = b.x, qa[r][g][5] = b.y, qa[r][g][6] = b.z, qa[r][g][7] = b.w;
    }
    float o[NG][8][4];
#pragma unroll
    for (int g = 0; g < NG; g++) {
#pragma unroll
        for (int j = 0; j < 8; j++) o[g][j][0] = o[g][j][1] = o[g][j][2] = o[g][j][3] = 0.0f;
    }
    float best[R], total[R];
#pragma unroll
    for (int r=0;r<R;r++) { best[r] = -3.0e38f; total[r] = 0.f; }

    for (int u0 = 0; u0 < walk; u0 += 4) {
        // Tile w is the keys of blocks u0 + 2w and +1: this lane reads the key row of column gid (for q.k), and holds the
        // scores of columns 2 tg and 2 tg + 1, whose rows are also the two of v it reads.
        size_t krow[2], vrow[2][2];
        bool live[2][2];
#pragma unroll
        for (int w = 0; w < 2; w++) {
            const int uk = u0 + 2 * w + (gid >> 2), uv = u0 + 2 * w + (tg >> 1);
            const int bk = uk < walk ? block_of(uk) : 0, bv = uv < walk ? block_of(uv) : 0;
            krow[w] = size_t(min(bk * RATIO + (gid & 3), last)) * KVS;
            const int seen = uv < nsel ? RATIO : ntail;
#pragma unroll
            for (int e = 0; e < 2; e++) {
                const int j = (tg & 1) * 2 + e;
                vrow[w][e] = size_t(min(bv * RATIO + j, last)) * KVS;
                live[w][e] = uv < walk && j < seen;
            }
        }
        float sc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int g = 0; g < NG; g++) {
#pragma unroll
            for (int w = 0; w < 2; w++) {
                const uint4 *p = (const uint4 *)(kb + krow[w] + 64 * g + 16 * tg);
                const uint4 a = p[0], b = p[1];
                const uint kk[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int s = 0; s < 4; s++) {
                    const uint fa[4] = {qa[0][g][2 * s], R==2 ? qa[R-1][g][2 * s] : 0, qa[0][g][2 * s + 1], R==2 ? qa[R-1][g][2 * s + 1] : 0};
                    mma16816(sc[w], fa, kk[2 * s], kk[2 * s + 1]);
                }
            }
        }
        // The softmax over these 16 keys, a head's row being the 4 lanes of a group.
        uint pa[4] = {};
#pragma unroll
        for (int r = 0; r < R; r++) {
            float x[4], cm = -3.0e38f;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int token = 4 * u0 + 8 * (i >> 1) + 2 * tg + (i & 1);
                const bool active = live[i >> 1][i & 1] && (R == 1 || r == 1 || token < last);
                x[i] = active ? sc[i >> 1][2*r + (i & 1)] * scale : -3.0e38f;
                cm = fmaxf(cm, x[i]);
            }
            cm = fmaxf(cm, __shfl_xor_sync(FULL_MASK, cm, 1));
            cm = fmaxf(cm, __shfl_xor_sync(FULL_MASK, cm, 2));
            const float now = fmaxf(best[r], cm), fade = exp2f(best[r] - now);
            best[r] = now;
            float p[4], psum = 0.f;
#pragma unroll
            for (int i=0;i<4;i++) {
                p[i] = exp2f(x[i] - now);
                psum += p[i];
            }
            total[r] = total[r] * fade + psum;
            pa[r] = pack_h2(p[0], p[1]);
            pa[2+r] = pack_h2(p[2], p[3]);
#pragma unroll
            for (int g = 0; g < NG; g++) {
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    o[g][j][2*r] *= fade;
                    o[g][j][2*r+1] *= fade;
                }
            }
        }
        // p.v: a lane reads 8 consecutive dims of the 4 key rows it holds, and a column j of the output tile is the dim
        // j of them: 64 g + 8 gid + j.
#pragma unroll
        for (int g = 0; g < NG; g++) {
            uint4 v[2][2];
#pragma unroll
            for (int w = 0; w < 2; w++) {
#pragma unroll
                for (int e = 0; e < 2; e++) v[w][e] = *(const uint4 *)(vb + vrow[w][e] + 64 * g + 8 * gid);
            }
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const uint sel_lo = (j & 1) ? 0x7632u : 0x5410u;
                const uint b0 = __byte_perm(((const uint *)&v[0][0])[j >> 1], ((const uint *)&v[0][1])[j >> 1], sel_lo);
                const uint b1 = __byte_perm(((const uint *)&v[1][0])[j >> 1], ((const uint *)&v[1][1])[j >> 1], sel_lo);
                mma16816(o[g][j], pa, b0, b1);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
        total[r] += __shfl_xor_sync(FULL_MASK, total[r], 1);
        total[r] += __shfl_xor_sync(FULL_MASK, total[r], 2);
        const float inv = 1.0f / total[r];
        const float *gate = qg + size_t(head0 + r * HEADS + gid) * 2 * HD + HD;
        half *to = out + size_t(head0 + r * HEADS + gid) * HD;
#pragma unroll
        for (int g = 0; g < NG; g++) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int dim = 64 * g + 16 * tg + 8 * e + j;
                    to[dim] = __float2half(o[g][j][2*r + e] * inv * sigmoid(gate[dim]));
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(32) attn_mma(const half *q, const half *kc, const half *vc, const float *qg, half *out, const Ctl *ctl, const uint *sel) {
    const uint pairs = min(int(ctl->n), max(0, int((PICKS+1)*RATIO-1) - int(ctl->pos))) / 2;
    const uint t = blockIdx.x;
    if (t < pairs) attend<2>(2*t, q,kc,vc,qg,out,ctl,sel);
    else if (t + pairs < ctl->n) attend<1>(t + pairs, q,kc,vc,qg,out,ctl,sel);
}
