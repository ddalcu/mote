// Raw GGUF bytes are staged with the activations. A warp owns 16 weight
// rows and decodes one pair of register fragments per lane. The second
// row belongs to the up bank for a paired projection. This orientation
// follows the design in Basalt's moe_fused_iq_v2.cuh (BASALT-LICENSE).
struct Frag32 {
    uint lo, hi;
    float s0, s1;
};

__device__ __forceinline__ Frag32 unpack32(const uint8_t *b, int u, int t) {
    const ushort *h = (const ushort *)b;
    const int i = t / 2, sh = 4 * (t & 1);
    uint part[2];
    float s0, s1 = 0.f;
#if TY == 19 || TY == 29
#if TY == 19
    const uint qh = h[17 + u];
    s0 = dp_half(h[0]) * float(2 * ((qh >> 12) & 7) + 1) * .125f;
#else
    const ushort *sc = h + 24;
    const float d = dp_half((sc[0] >> 12) | ((sc[1] >> 8) & 0xf0) | ((sc[2] >> 4) & 0xf00) | (sc[3] & 0xf000));
    const uint ss = sc[u / 2] >> (6 * (u % 2));
    s0 = d * float(2 * (ss & 7) + 1) * .125f;
    s1 = d * float(2 * ((ss >> 3) & 7) + 1) * .125f;
#endif
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int p = i + 2 * j;
#if TY == 19
        const uint idx = b[2 + 4 * u + p] | (((qh >> (3 * p)) & 7) << 8);
        const bool neg = (qh & 0x8000u) != 0;
#else
        const uint qh = b[32 + 2 * u + j] >> (4 * i);
        const uint idx = b[4 * u + p] | ((qh & 7) << 8);
        const bool neg = (qh & 8) != 0;
#endif
        const uint v = (dp_grid[idx] >> sh) & 0x0f0f0f0fu;
        part[j] = __vsub4(v << 3, neg ? 0x09090909u : 0x07070707u);
    }
#else
    const float d = dp_half(h[0]);
#if TY == 17 || TY == 22
    const uint scales = b[(TY == 17 ? 66 : 74) + u];
    s0 = d * .25f * (.5f + float(scales & 15));
    s1 = d * .25f * (.5f + float(scales >> 4));
#elif TY == 16 || TY == 18
    const uint off = TY == 16 ? 3 + 4 * u : 33 + 2 * u;
    const uint aux = uint(h[off]) | (uint(h[off + 1]) << 16);
    s0 = d * (.5f + float(aux >> 28)) * (TY == 16 ? .25f : .5f);
#elif TY == 21
    s0 = d * float(1 + 2 * ((b[106 + u / 2] >> (4 * (u % 2))) & 15));
#endif
#pragma unroll
    for (int j = 0; j < 2; j++) {
        const int p = i + 2 * j;
#if TY == 16
        const uint idx = b[2 + 8 * u + p];
        const uint signs = gg_ksigns((aux >> (7 * p)) & 127);
#elif TY == 17
        const uint code = h[1 + 4 * u + p];
        const uint idx = code & 511, signs = gg_ksigns(code >> 9);
#elif TY == 22
        const uint idx = b[2 + 4 * u + p] | (((b[66 + u] >> (2 * p)) & 3) << 8);
        const uint signs = b[34 + 4 * u + p];
#elif TY == 18
        const uint idx = b[2 + 8 * u + t + 4 * j], signs = gg_ksigns((aux >> (7 * p)) & 127);
#elif TY == 21
        const uint idx = b[2 + 8 * u + t + 4 * j] | (((b[66 + u] >> (t + 4 * j)) & 1) << 8);
        const uint signs = b[74 + 4 * u + p];
#endif
#if TY == 18 || TY == 21
        const uint word = dp_grid[idx];
#else
        const uint word = ((const uint *)dp_grid)[2 * idx + (t & 1)];
#endif
        part[j] = dp_negate(word, (signs >> sh) & 15);
    }
#endif
    return {part[0], part[1], s0, s1};
}

// A raw slot includes the leading and trailing bytes out to aligned
// 16-byte copies. GGUF banks start aligned and their lengths are whole
// sectors, so each copy stays within the bank.
#define RAW_STRIDE (((BB + 14 + 15) / 16) * 16)
template <class WRow>
__device__ __forceinline__ void direct_expert(const uint8_t *const (&src)[CH], WRow wrow, OT *out, const float *gate, const Pick *pick,
                                              const uint *order, int m0, int n0, int live) {
    __shared__ __align__(16) uint8_t raw[2][64][RAW_STRIDE];
    __shared__ __align__(16) int act[2][TR][WSTR];
    const int tid = threadIdx.x, warp = tid / 32, g = (tid & 31) / 4, t = tid % 4;
    constexpr int steps = K / 128;
    const int w0 = warp * (PAIR ? 8 : 16) + g;
    const int w1 = w0 + (PAIR ? 32 : 8);
    auto stage = [&](int step) {
#pragma unroll
        for (int i = 0; i < CH; i++) {
            int c = tid + i * 128;
            cp_async16(&act[step & 1][c / PPR][4 * (c % PPR)], src[i] + step * 4 * DP_REC);
        }
        if (!(step & 1)) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int r = tid / 8 + 16 * i, off = 16 * (tid % 8);
                const uint8_t *p = wrow(r) + (step / 2) * BB;
                const int pad = int(size_t(p) & 15);
                if (off < BB + pad)
                    cp_async16(raw[(step / 2) & 1][r] + off, p - pad + off);
            }
        }
    };
    float acc[TR / 8][4] = {};
    stage(0);
    cp_async_commit();
    for (int step = 0; step < steps; step++) {
        if (step + 1 < steps)
            stage(step + 1);
        cp_async_commit();
        cp_async_wait<1>();
        __syncthreads();
        const int s = (step / 2) & 1;
        const uint8_t *b0 = raw[s][w0] + (size_t(wrow(w0) + step / 2 * BB) & 15);
        const uint8_t *b1 = raw[s][w1] + (size_t(wrow(w1) + step / 2 * BB) & 15);
#pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            int u = sl + 4 * (step % 2);
            const Frag32 a = unpack32(b0, u, t), b = unpack32(b1, u, t);
            const uint lo[2] = {a.lo, b.lo}, hi[2] = {a.hi, b.hi};
#pragma unroll
            for (int j = 0; j < TR / 8; j++) {
                const int *x = &act[step & 1][8 * j + g][sl * RW];
                const int *sc = &act[step & 1][8 * j + 2 * t][sl * RW + 8];
                const float d0 = __int_as_float(sc[0]), d1 = __int_as_float(sc[WSTR]);
                int l[4] = {}, h[4] = {};
#if DP_SPLIT
                mma_s8(l, lo, x[t]);
                mma_s8(h, hi, x[t + 4]);
#else
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+r"(l[0]), "+r"(l[1]), "+r"(l[2]), "+r"(l[3])
                             : "r"(lo[0]), "r"(lo[1]), "r"(hi[0]), "r"(hi[1]), "r"(x[t]), "r"(x[t + 4]));
#endif
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const float s0 = e >= 2 ? b.s0 : a.s0, s1 = e >= 2 ? b.s1 : a.s1;
                    acc[j][e] += (e % 2 ? d1 : d0) * (s0 * float(l[e]) + (DP_SPLIT ? s1 * float(h[e]) : 0.f));
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < TR / 8; j++) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int i = j * 8 + 2 * t + e;
            if (i >= live)
                continue;
            const int r = m0 + i;
            const uint pair = order[r];
            const float weight = pick[pair].weight;
            const size_t to = size_t(r) * N + n0 + w0;
#if PAIR
            out[to] = __float2half(silu(acc[j][e]) * acc[j][e + 2] * weight);
#elif ACT == 2
            out[to] = __float2half(silu(gate[to]) * acc[j][e] * weight);
            out[to + 8] = __float2half(silu(gate[to + 8]) * acc[j][e + 2] * weight);
#elif ACT == 3
            const size_t at = size_t(pair) * N + n0 + w0;
            out[at] = __float2half(acc[j][e]);
            out[at + 8] = __float2half(acc[j][e + 2]);
#else
            out[to] = acc[j][e];
            out[to + 8] = acc[j][e + 2];
#endif
        }
    }
}
