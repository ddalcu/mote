// TurboQuant KV helpers: Hadamard rotation + Lloyd-Max codes for the KV cache, in two
// widths — 6-bit (four codes packed per three bytes against a 64-level table) and 8-bit
// (one byte per dim against a 256-level table) — each stored as [codes][f16 norm]. 6-bit
// is the compression/quality sweet spot; 8-bit is the near-lossless ceiling. Widths below
// 6 are deliberately not offered: measured on Qwen4-35B-A3B KV, 4-bit degrades deep-context
// attention badly (mean KL ~3.3, PPL ~21x fp16, top-1 36%) while 6-bit reaches ~90% of
// 8-bit's top-1 at 75% of its bytes, so there is no useful operating point below 6.
//
// Macros: KVTQ (codes instead of halfs), KV6 (6-bit packed codes), KV8 (8-bit byte codes).
// The two code paths are mutually exclusive per side; fp16 (neither macro) is the
// unquantized baseline.
//
// The rotation is the Sylvester Hadamard H (H*H = HD*I). It is orthogonal, so rotating
// the query and the key preserves their dot product, and rotating the value rotates the
// attention output by the same H; attn_unrot applies H/sqrt(HD) to the output to get it
// back. The codebook is for a unit-norm vector, so the kernel normalizes each vector,
// rotates, codes it, and stores the norm; dequantization is element-wise (level * norm),
// which is why the read path needs no inverse Hadamard per key. The rotation is also what
// makes the low width viable: it mixes each vector's coordinates, spreading a heavy-tailed
// vector's outliers across every dimension, so no single code has to cover the full dynamic
// range the way unrotated affine quantization must (the value cache here is extreme —
// max/median ~230x — and against an unrotated affine quantizer on the real value cache the
// rotation cut the attention-relevant dot error ~2.2x at 4-bit).
#pragma once

#include "tq_levels256.h"
#include "tq_levels64.h"

// In-place Sylvester Hadamard, one lane per dimension. The barrier per step is the cost.
static inline void tq_hadamard(threadgroup float *vec, uint d, uint hd) {
    for (uint len = 2; len <= hd; len <<= 1) {
        const uint halfw = len >> 1;
        if ((d & (len - 1)) < halfw) {
            const float a = vec[d], b = vec[d ^ halfw];
            vec[d] = a + b;
            vec[d ^ halfw] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // H is unnormalized (H*H = HD*I); the orthonormal rotation is H/sqrt(HD), and the
    // codebook is for a unit vector, so use that.
    vec[d] = vec[d] / sqrt(float(hd));
}

// Layout constants (must match model.zig kvTokenBytes / the attn_* macros):
//   mode 8 (8-bit):  offset 0: HD code bytes (1 code per byte, 256-level table)
//                    offset HD: f16 MSE norm          -> stride HD + 2
//   mode 6 (6-bit):  offset 0: HD*6/8 code bytes (4 codes per 3 bytes, 64-level table)
//                    offset HD*6/8: f16 MSE norm      -> stride HD*6/8 + 2
#define TQ6_CODES_OFF(hd) ((size_t)(hd) * 6 / 8)

// 8-bit (mode 8): one code per byte against the 256-level table, the f16 norm after the
// HD code bytes. Reads the four bytes of dims [dim, dim + 4); `dim` is a multiple of 4.
static inline half4 tq_load8(const device uchar *base, size_t off, uint dim, uint hd) {
    const device uchar *p = base + off + dim;
    const float n = (float)*(const device half *)(base + off + hd);
    return half4(tq_level256(p[0]) * n, tq_level256(p[1]) * n,
                 tq_level256(p[2]) * n, tq_level256(p[3]) * n);
}

// Store the threadgroup's codes as one byte per dim (every thread of the HD-thread
// threadgroup writes its own) and the f16 norm after them. Call with a barrier after
// codes[d] is written and before this.
static inline void tq_store8(device uchar *base, threadgroup uchar *codes, float norm, uint d, uint hd) {
    base[d] = codes[d];
    if (d == 0) *(device half *)(base + hd) = half(norm);
}

// 6-bit (mode 6): four codes packed per three bytes (little-endian bit order: code c0 in
// bits 0-5, c1 in 6-11, c2 in 12-17, c3 in 18-23 of the 24-bit group), against the
// 64-level table; the f16 norm follows the HD*6/8 code bytes. `dim` is a multiple of 4,
// so the group is dim/4 and its bytes start at (dim/4)*3. Reads the four codes of dims
// [dim, dim + 4).
static inline half4 tq_load6(const device uchar *base, size_t off, uint dim, uint hd) {
    const device uchar *p = base + off + (dim >> 2) * 3;
    const uchar b0 = p[0], b1 = p[1], b2 = p[2];
    const float n = (float)*(const device half *)(base + off + TQ6_CODES_OFF(hd));
    const uchar c0 = b0 & 0x3F;
    const uchar c1 = (uchar)((b0 >> 6) | ((b1 & 0x0F) << 2));
    const uchar c2 = (uchar)((b1 >> 4) | ((b2 & 0x03) << 4));
    const uchar c3 = b2 >> 2;
    return half4(tq_level64(c0) * n, tq_level64(c1) * n,
                 tq_level64(c2) * n, tq_level64(c3) * n);
}

// Pack the threadgroup's codes four-per-three-bytes and store the f16 norm. Threads
// 0 .. hd/4 each pack one group (codes[4d..4d+3] -> base[3d..3d+2]); thread 0 writes the
// norm. Call with a barrier after codes[d] is written and before this (the group reads
// cross-thread).
static inline void tq_store6(device uchar *base, threadgroup uchar *codes, float norm, uint d, uint hd) {
    if (d < hd / 4) {
        const uchar c0 = codes[4 * d], c1 = codes[4 * d + 1], c2 = codes[4 * d + 2], c3 = codes[4 * d + 3];
        base[3 * d + 0] = (uchar)(c0 | ((c1 & 0x03) << 6));
        base[3 * d + 1] = (uchar)((c1 >> 2) | ((c2 & 0x0F) << 4));
        base[3 * d + 2] = (uchar)((c2 >> 4) | (c3 << 2));
    }
    if (d == 0) *(device half *)(base + TQ6_CODES_OFF(hd)) = half(norm);
}