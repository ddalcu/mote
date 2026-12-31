// The matvec's integer arithmetic, llama.cpp's way (mmvq): the activations are quantized to 8 bits per 32 values
// (quant_x.cu, once a launch, into the records of cuda/dp_quant.cuh) and a weight's decoded integers meet them in
// `dp4a`, four multiply-adds an instruction, the block scales applied once to a slice's sum. A slice is 32 weights, the
// unit of ggml's q8_1 and of every format here: `dp_slice` returns its part of a row's dot product. Layouts are those of
// the decoders (blocks/*.h), which this file is checked against. Macros: TY, K (a multiple of 32).
#include "cuda/quant.cuh"

#include "cuda/dp_quant.cuh"

// The codebooks, staged in shared memory, where the data-dependent reads of a decode run at the speed of its banks.
#if TY == 16 || TY == 17 || TY == 22
#define DP_GRID_T uint2
#define DP_GRID_LEN GG_GRID_LEN
#define DP_GRID_LOAD(i) { const uint64_t e_ = GG_GRID[i]; dp_grid[i] = make_uint2(uint32_t(e_), uint32_t(e_ >> 32)); }
#elif TY == 18 || TY == 21
#define DP_GRID_T uint32_t
#define DP_GRID_LEN GG_GRID_LEN
#define DP_GRID_LOAD(i) dp_grid[i] = GG_GRID[i];
#elif TY == 19 || TY == 29
#define DP_GRID_T uint32_t
#define DP_GRID_LEN 2048
#define DP_GRID_LOAD(i) dp_grid[i] = iq1s_grid_gpu[i];
#endif
#ifdef DP_GRID_T
#define DP_GRID_BYTES (DP_GRID_LEN * sizeof(DP_GRID_T))
__shared__ DP_GRID_T dp_grid[DP_GRID_LEN];
#define DP_GRID_STAGE for (uint i_ = GG_STAGE_LANE; i_ < DP_GRID_LEN; i_ += GG_STAGE_STEP) DP_GRID_LOAD(i_)
#else
#define DP_GRID_BYTES 0
#define DP_GRID_STAGE
#endif

// The four bytes of `grid` negated where the 4 bits `neg` say.
__device__ __forceinline__ int dp_negate(int grid, uint neg) {
    // Spread each bit to a byte sign, then replicate the signs with PRMT.
    // Adapted from Basalt v0.11.0 gu2.cuh (see BASALT-LICENSE).
    const uint signs = (neg & 15u) * 0x10204080u;
    int m;
    asm("prmt.b32 %0, %1, 0, 0xba98;" : "=r"(m) : "r"(signs));
    // IQ2 and IQ3 store strictly positive magnitudes. In each selected
    // byte, complementing a nonzero magnitude leaves room to add one
    // without a carry into the next byte.
    return int((uint(grid) ^ uint(m)) + (uint(m) & 0x01010101u));
}

__device__ __forceinline__ float dp_half(unsigned short h) { return __half2float(__ushort_as_half(h)); }

#if TY == 20 || TY == 23
// The 16 values of IQ4's codebook as bytes, and the 8 values of 4 packed nibbles: `lo` the low nibbles' of the bytes of
// `q`, `hi` the high ones'. Two byte permutes pick from each half of the table by the nibbles' low 3 bits, a third
// takes the half by their top bit.
__device__ __forceinline__ int2 dp_iq4(uint q) {
    const uint t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    const uint pick = 0x32103210u | ((q & 0x88888888u) >> 1);
    uint r[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const uint sel = (q >> (16 * i)) & 0x7777u;
        r[i] = __byte_perm(__byte_perm(t0, t1, sel), __byte_perm(t2, t3, sel), pick >> (16 * i));
    }
    return make_int2(__byte_perm(r[0], r[1], 0x6420), __byte_perm(r[0], r[1], 0x7531));
}
#endif

// Weights [32 u, 32 u + 32) of block `b` decoded to integers: 8 words of 4 int8, the order of the activations' words,
// and the scales that bring a slice's integer sums back to floats: the weights times the activations (scale xd, sum of
// the values xs) are xd (sc0 s0 + sc1 s1) + mn xs, s0 over the slice's first 16 values and s1 over its last 16 (DP_SPLIT,
// where a format scales the halves apart; else sc0 over all 32).
// Only affine blocks need the sum of the quantized activation slice.
#define DP_OFFSET (TY == 3 || TY == 7 || TY == 10 || TY == 12 || TY == 13)
#if TY == 11 || TY == 14 || TY == 17 || TY == 22 || TY == 29
#define DP_SPLIT 1
#else
#define DP_SPLIT 0
#endif
struct DpUnit {
    int q[8];
    float sc0, sc1, mn;
};

__device__ __forceinline__ void dp_unit(const uint8_t *b, uint u, DpUnit &r) {
    const ushort *h = (const ushort *)b;
    r.sc1 = 0.0f;
    r.mn = 0.0f;
#if TY == 2 || TY == 3 || TY == 6 || TY == 7 || TY == 20
    // Q4_0, Q4_1, Q5_0, Q5_1 and IQ4_NL have a single 32-value slice.
    // A block can start on a two-byte boundary, so form words from halves.
    constexpr int hdr = DP_OFFSET ? 2 : 1;
    constexpr bool q5 = TY == 6 || TY == 7;
    const uint high = q5 ? uint(h[hdr]) | (uint(h[hdr+1]) << 16) : 0;
    r.sc0 = dp_half(h[0]);
    if (DP_OFFSET) r.mn = dp_half(h[1]);
#pragma unroll
    for (int i=0;i<4;i++) {
        const int at = hdr + 2*q5 + 2*i;
        const uint q = uint(h[at]) | (uint(h[at+1]) << 16);
#if TY == 20
        const int2 v = dp_iq4(q);
        r.q[i] = v.x;
        r.q[i+4] = v.y;
#else
#pragma unroll
        for (int j=0;j<2;j++) {
            uint v = (q >> (4*j)) & 0x0f0f0f0fu;
            if (q5) {
                const uint bits = (high >> (16*j+4*i)) & 15;
                v |= ((bits * 0x00204081u) & 0x01010101u) << 4;
            }
            r.q[i+4*j] = int(DP_OFFSET ? v : __vsub4(v, q5 ? 0x10101010u : 0x08080808u));
        }
#endif
    }
#elif TY == 10
    // Q2_K has two scale/min pairs per slice. Fold the small integer
    // multipliers into the weights (at most 3*15). The affine correction
    // is min1 * sum32 + (min0 - min1) * sum16.
    const uint lo = b[2*u], hi = b[2*u+1];
    const uint *q = (const uint *)(b+16+32*(u/4));
#pragma unroll
    for (int i=0;i<8;i++)
        r.q[i] = int(((q[i] >> (2*(u%4))) & 0x03030303u) * ((i<4 ? lo : hi) & 15));
    const float m = -dp_half(h[41]);
    r.sc0 = dp_half(h[40]);
    r.mn = m * float(hi >> 4);
    r.sc1 = m * float(int(lo >> 4) - int(hi >> 4));
#elif TY == 11
    // Q3_K packs two signed six-bit multipliers for each 32 values.
    const float d = dp_half(h[54]);
#pragma unroll
    for (int i=0;i<2;i++) {
        const int idx = 2*u+i;
        const int l = (b[96 + idx%8] >> (4*(idx/8))) & 15;
        const int h2 = (b[104 + idx%4] >> (2*(idx/4))) & 3;
        const float sc = d * float(l + (h2 << 4) - 32);
        if (i == 0) r.sc0 = sc; else r.sc1 = sc;
    }
#pragma unroll
    for (int i=0;i<8;i++) {
        const int at = 16 + 16*(u/4) + 2*i;
        const uint q = uint(h[at]) | (uint(h[at+1]) << 16);
        const uint mask = uint(h[2*i]) | (uint(h[2*i+1]) << 16);
        const uint low = (q >> (2*(u%4))) & 0x03030303u;
        r.q[i] = int(__vsub4(low, ((~mask >> u) & 0x01010101u) << 2));
    }
#elif TY == 8
#pragma unroll
    for (uint i = 0; i < 8; i++) r.q[i] = int(h[1 + 2 * i]) | (int(h[2 + 2 * i]) << 16);
    r.sc0 = dp_half(h[0]);
#elif TY == 14
    // A Q6_K slice has two signed scales. Each group of four slices
    // shares a high-bit plane, and slices two apart share low nibbles.
    const uint lo = (u / 4) * 32 + (u % 2) * 16;
    const uint hi = 64 + (u / 4) * 16;
#pragma unroll
    for (uint i = 0; i < 8; ++i) {
        const uint l = uint(h[lo+2*i]) | (uint(h[lo+2*i+1]) << 16);
        const uint v = uint(h[hi+2*i]) | (uint(h[hi+2*i+1]) << 16);
        const uint q = ((l >> (u & 2) * 2) & 0x0f0f0f0fu) |
                       (((v >> (2 * (u & 3))) & 0x03030303u) << 4);
        r.q[i] = int(__vsub4(q, 0x20202020u));
    }
    const signed char *sc = (const signed char *)(b + 192 + 2*u);
    r.sc0 = dp_half(h[104]) * float(sc[0]);
    r.sc1 = dp_half(h[104]) * float(sc[1]);
#elif TY == 12 || TY == 13
    const uint j = u >> 1, hi = u & 1;
    const float d = dp_half(h[0]), mn = dp_half(h[1]);
    float sc, m;
    gg_scale_min_k4(u, b + 4, sc, m);
    const uint *qp = (const uint *)(b + (TY == 13 ? 48 : 16) + 32 * j);
    const uint *hp = (const uint *)(b + 16);
#pragma unroll
    for (uint c = 0; c < 8; c++) {
        uint v = (qp[c] >> (4 * hi)) & 0x0F0F0F0Fu;
#if TY == 13
        v |= ((hp[c] >> u) & 0x01010101u) << 4;
#endif
        r.q[c] = int(v);
    }
    r.sc0 = d * sc;
    r.mn = -(mn * m);
#elif TY == 19
    // The grid's 0, 1, 2 are -1, 0, 1 and a delta of -+1/8 away: eight times that, in bytes, is 8 g - 9 or 8 g - 7.
    const uint qs = uint(h[1 + 2 * u]) | (uint(h[2 + 2 * u]) << 16), qh = h[17 + u];
    const uint off = (qh & 0x8000) ? 0x09090909u : 0x07070707u;
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint g = dp_grid[((qs >> (8 * l)) & 0xFF) | (((qh >> (3 * l)) & 7) << 8)];
        r.q[2 * l] = int(__vsub4((g & 0x0F0F0F0Fu) << 3, off));
        r.q[2 * l + 1] = int(__vsub4(((g >> 4) & 0x0F0F0F0Fu) << 3, off));
    }
    r.sc0 = dp_half(h[0]) * float(2 * ((qh >> 12) & 7) + 1) * 0.125f;
#elif TY == 29
    const uint qs = *(const uint *)(b + 4 * u), qh2 = *(const ushort *)(b + 32 + 2 * u);
    const uint2 sw = *(const uint2 *)(b + 48);
    const uint sc[4] = {sw.x & 0xFFFF, sw.x >> 16, sw.y & 0xFFFF, sw.y >> 16};
    const float d = dp_half(ushort((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000)));
    const uint s16 = sc[u / 2] >> (6 * (u % 2));
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint qh = (qh2 >> (8 * (l / 2))) >> (4 * (l % 2));
        const uint off = (qh & 8) ? 0x09090909u : 0x07070707u;
        const uint g = dp_grid[((qs >> (8 * l)) & 0xFF) | ((qh & 7) << 8)];
        r.q[2 * l] = int(__vsub4((g & 0x0F0F0F0Fu) << 3, off));
        r.q[2 * l + 1] = int(__vsub4(((g >> 4) & 0x0F0F0F0Fu) << 3, off));
    }
    r.sc0 = d * float(2 * (s16 & 7) + 1) * 0.125f;
    r.sc1 = d * float(2 * ((s16 >> 3) & 7) + 1) * 0.125f;
#elif TY == 16
    const uint aux0 = uint(h[1 + 4 * u]) | (uint(h[2 + 4 * u]) << 16), aux1 = uint(h[3 + 4 * u]) | (uint(h[4 + 4 * u]) << 16);
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint2 g = dp_grid[(aux0 >> (8 * l)) & 0xFF];
        const uint sb = gg_ksigns((aux1 >> (7 * l)) & 127);
        r.q[2 * l] = dp_negate(int(g.x), sb & 15);
        r.q[2 * l + 1] = dp_negate(int(g.y), sb >> 4);
    }
    r.sc0 = dp_half(h[0]) * (0.5f + float(aux1 >> 28)) * 0.25f;
#elif TY == 17 || TY == 22
    // Two scales a slice, a nibble each, over its first two and last two groups of 8.
    const uint qs = TY == 22 ? uint(h[1 + 2 * u]) | (uint(h[2 + 2 * u]) << 16) : 0, sg = TY == 22 ? uint(h[17 + 2 * u]) | (uint(h[18 + 2 * u]) << 16) : 0;
    const uint scales = b[TY == 22 ? 74 + u : 66 + u], qh = TY == 22 ? b[66 + u] : 0;
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        uint2 g;
        uint sb;
        if (TY == 22) {
            g = dp_grid[((qs >> (8 * l)) & 0xFF) | ((qh << (8 - 2 * l)) & 0x300)];
            sb = (sg >> (8 * l)) & 0xFF;
        } else {
            const uint q = h[1 + 4 * u + l];
            g = dp_grid[q & 511];
            sb = gg_ksigns(q >> 9);
        }
        r.q[2 * l] = dp_negate(int(g.x), sb & 15);
        r.q[2 * l + 1] = dp_negate(int(g.y), sb >> 4);
    }
    r.sc0 = dp_half(h[0]) * 0.25f * (0.5f + float(scales & 15));
    r.sc1 = dp_half(h[0]) * 0.25f * (0.5f + float(scales >> 4));
#elif TY == 18
    const uint aux = uint(h[33 + 2 * u]) | (uint(h[34 + 2 * u]) << 16);
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint q2 = h[1 + 4 * u + l];
        const uint sb = gg_ksigns((aux >> (7 * l)) & 127);
        r.q[2 * l] = dp_negate(int(dp_grid[q2 & 0xFF]), sb & 15);
        r.q[2 * l + 1] = dp_negate(int(dp_grid[q2 >> 8]), sb >> 4);
    }
    r.sc0 = dp_half(h[0]) * (0.5f + float(aux >> 28)) * 0.5f;
#elif TY == 21
    const uint qh = b[66 + u], nib = (u & 1) ? (b[106 + u / 2] >> 4) : (b[106 + u / 2] & 0xF);
    const uint sg0 = h[37 + 2 * u], sg1 = h[38 + 2 * u];
    const uint sgn[4] = {sg0 & 0xFFu, sg0 >> 8, sg1 & 0xFFu, sg1 >> 8};
#pragma unroll
    for (uint l = 0; l < 4; l++) {
        const uint q2 = h[1 + 4 * u + l];
        r.q[2 * l] = dp_negate(int(dp_grid[(q2 & 0xFFu) | ((qh << (8 - 2 * l)) & 256u)]), sgn[l] & 15);
        r.q[2 * l + 1] = dp_negate(int(dp_grid[(q2 >> 8) | ((qh << (7 - 2 * l)) & 256u)]), sgn[l] >> 4);
    }
    r.sc0 = dp_half(h[0]) * float(1 + 2 * nib);
#elif TY == 23
    const uint hdr0 = *(const uint *)b, scales_l = *(const uint *)(b + 4);
    const uint ls = ((scales_l >> (4 * u)) & 0xFu) | ((((hdr0 >> 16) >> (2 * u)) & 3u) << 4);
    const uint *qp = (const uint *)(b + 8 + 16 * u);
#pragma unroll
    for (uint i = 0; i < 4; i++) {
        const int2 v = dp_iq4(qp[i]);
        r.q[i] = v.x;
        r.q[i + 4] = v.y;
    }
    r.sc0 = dp_half(ushort(hdr0)) * float(int(ls) - 32);
#else
#error "dp4a.cuh: no integer dot product for this TY"
#endif
}

// Weights [32 u, 32 u + 32) of block `b` against 8 words of activations `x`, scale xd and offset sum xs: their part of a
// row's dot product.
__device__ __forceinline__ float dp_slice(const uint8_t *b, uint u, const int *x, float xd, float xs) {
    DpUnit w;
    dp_unit(b, u, w);
    int s0 = 0, s1 = 0;
#pragma unroll
    for (uint i = 0; i < 4; i++) s0 = __dp4a(w.q[i], x[i], s0);
#pragma unroll
    for (uint i = 4; i < 8; i++) (DP_SPLIT ? s1 : s0) = __dp4a(w.q[i], x[i], DP_SPLIT ? s1 : s0);
    #if TY == 10
    int low = 0;
#pragma unroll
    for (int i=0;i<4;i++) low = __dp4a(0x01010101, x[i], low);
    return xd * (w.sc0 * float(s0) + w.sc1 * float(low)) + w.mn * xs;
#else
    return xd * (w.sc0 * float(s0) + (DP_SPLIT ? w.sc1 * float(s1) : 0.0f)) + w.mn * xs;
#endif
}
