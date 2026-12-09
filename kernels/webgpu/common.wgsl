// Shared by every WebGPU kernel. The page prepends the macros (`const NAME: u32 = <value>u;`, one per macro the engine
// passes, plus the pipeline's WG_X/WG_Y/WG_Z overrides) and then this file and the kernel.
//
// Buffers follow the Metal kernels' buffer indices: binding i is buffer i. A kernel that reads raw GGUF weights (a
// row of tensor type TY is decoded by weight(w, ...); the ggml ids of src/quants.zig are the TY values). Binding 9
// holds the codebooks, packed by wasm.zig: 128 sign bytes, 16 kvalues (i32), 512 words for iq2_xxs (two per 64-bit
// grid entry, low word first), 1024 for iq2_xs, then 2048 iq1 grid words.
//
// A decoder mirrors src/quants.zig exactly: the CPU reference that the decoders are tested against (web/index.html).

const T_SIGNS: u32 = 0u;
const T_KVALUES: u32 = 128u;
const T_IQ2XXS: u32 = 144u;
const T_IQ2XS: u32 = 656u;
const T_IQ1S: u32 = 1680u;

override WG_X: u32 = 1u;
override WG_Y: u32 = 1u;
override WG_Z: u32 = 1u;

@group(0) @binding(9) var<storage, read_write> tbl: array<u32>;

// The control block the host fills per forward (src/model.zig `Ctl`, kernels/model.h), as u32 words: pos, n, keep,
// cur, then `ids` (MAX_ROWS words), then rope angles of 32 pairs per row: cos, sin, block_cos, block_sin (f32 bits).
// It is read as an array of words, so a binding's size is its own (a dummy buffer can stand in when unused).
const ROPE_PAIRS: u32 = 32u;
const EPS: f32 = 1e-6;
// Below every real score: the "no value yet" maximum (WGSL has no constant -inf).
const NEG: f32 = -3.0e38;
const CTL_POS: u32 = 0u;
const CTL_N: u32 = 1u;
const CTL_KEEP: u32 = 2u;
const CTL_CUR: u32 = 3u;
const CTL_IDS: u32 = 4u;
const CTL_COS: u32 = 8196u;
const CTL_SIN: u32 = 270340u;
const CTL_BLOCK_COS: u32 = 532484u;
const CTL_BLOCK_SIN: u32 = 794628u;

fn byte_at(w: ptr<storage, array<u32>, read_write>, o: u32) -> u32 {
    return ((*w)[o >> 2u] >> ((o & 3u) * 8u)) & 0xffu;
}

fn u16_at(w: ptr<storage, array<u32>, read_write>, o: u32) -> u32 {
    return byte_at(w, o) | (byte_at(w, o + 1u) << 8u);
}

fn u32_at(w: ptr<storage, array<u32>, read_write>, o: u32) -> u32 {
    return u16_at(w, o) | (u16_at(w, o + 2u) << 16u);
}

fn half_at(w: ptr<storage, array<u32>, read_write>, o: u32) -> f32 {
    return unpack2x16float(u16_at(w, o)).x;
}

fn i8_at(w: ptr<storage, array<u32>, read_write>, o: u32) -> f32 {
    return f32(bitcast<i32>(byte_at(w, o) << 24u) >> 24u);
}

// Weights per block and bytes per block of a tensor type (ty is a GGML type id, src/quants.zig).
fn block_elems(ty: u32) -> u32 {
    switch ty {
        case 0u, 1u, 30u: { return 1u; }
        case 8u, 20u: { return 32u; }
        default: { return 256u; }
    }
}

fn block_bytes(ty: u32) -> u32 {
    switch ty {
        case 0u: { return 4u; }
        case 1u, 30u: { return 2u; }
        case 8u: { return 34u; }
        case 12u: { return 144u; }
        case 13u: { return 176u; }
        case 16u: { return 66u; }
        case 17u: { return 74u; }
        case 19u: { return 50u; }
        case 20u: { return 18u; }
        case 29u: { return 56u; }
        default: { return 0u; }
    }
}

// Bytes of one row of k weights.
fn row_bytes(ty: u32, k: u32) -> u32 {
    return k / block_elems(ty) * block_bytes(ty);
}

fn sigmoid(x: f32) -> f32 {
    return 1.0 / (1.0 + exp(-x));
}

fn silu(x: f32) -> f32 {
    return x * sigmoid(x);
}

// The sign of byte j of a grid entry, from the sign byte s of the entry's sign set.
fn signed(s: u32, j: u32, v: f32) -> f32 {
    return select(v, -v, (s & (1u << j)) != 0u);
}

// One IQ1 value: nibble k of the 8-byte group `grid` (low nibble for k < 4), shifted by the group's delta.
fn iq1_value(grid: u32, k: u32, dl: f32, negative: bool) -> f32 {
    let delta = select(0.125, -0.125, negative);
    let b = (grid >> (8u * (k & 3u))) & 0xffu;
    let nib = select(b >> 4u, b & 15u, k < 4u);
    return dl * (f32(nib) - 1.0 + delta);
}

fn q8_0_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    let b = rb + (e / 32u) * 34u;
    return i8_at(w, b + 2u + (e % 32u)) * half_at(w, b);
}

// Q4_K (144 bytes: d, dmin, 12 scale bytes, 128 nibbles) and Q5_K (176: the same with 32 high-bit bytes before them).
fn kq_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32, five: bool) -> f32 {
    let b = rb + (e / 256u) * select(144u, 176u, five);
    let i = e % 256u;
    let j = i / 64u;
    let h = (i / 32u) % 2u;
    let l = i % 32u;
    let jj = 2u * j + h;
    var sc: u32;
    var mn: u32;
    if (jj < 4u) {
        sc = byte_at(w, b + 4u + jj) & 63u;
        mn = byte_at(w, b + 8u + jj) & 63u;
    } else {
        sc = (byte_at(w, b + 8u + jj) & 15u) | ((byte_at(w, b + jj) >> 6u) << 4u);
        mn = (byte_at(w, b + 8u + jj) >> 4u) | ((byte_at(w, b + 4u + jj) >> 6u) << 4u);
    }
    let v = byte_at(w, b + select(16u, 48u, five) + 32u * j + l);
    var q = select(v >> 4u, v & 15u, h == 0u);
    if (five && (byte_at(w, b + 16u + l) & (1u << jj)) != 0u) {
        q += 16u;
    }
    return half_at(w, b) * f32(sc) * f32(q) - half_at(w, b + 2u) * f32(mn);
}

// IQ4_NL: 18 bytes, a f16 scale and 16 bytes of codebook nibbles; the low nibbles are the first 16 weights.
fn iq4_nl_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    let b = rb + (e / 32u) * 18u;
    let i = e % 32u;
    let q = byte_at(w, b + 2u + (i & 15u));
    let nib = select(q >> 4u, q & 15u, i < 16u);
    return f32(bitcast<i32>(tbl[T_KVALUES + nib])) * half_at(w, b);
}

fn iq2_xxs_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    let b = rb + (e / 256u) * 66u;
    let i = e % 256u;
    let ib = i / 32u;
    let l = (i % 32u) / 8u;
    let j = i % 8u;
    let aux = b + 2u + 8u * ib;
    let aux1 = u32_at(w, aux + 4u);
    let db = half_at(w, b) * (0.5 + f32(aux1 >> 28u)) * 0.25;
    let entry = T_IQ2XXS + 2u * byte_at(w, aux + l) + select(0u, 1u, j >= 4u);
    let g = (tbl[entry] >> (8u * (j & 3u))) & 0xffu;
    return db * signed(tbl[T_SIGNS + ((aux1 >> (7u * l)) & 127u)], j, f32(g));
}

// IQ2_XS: 74 bytes, a f16 scale, 32 u16 (9-bit grid index, 7-bit sign set) and 8 scale bytes (two 4-bit scales each).
fn iq2_xs_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    let b = rb + (e / 256u) * 74u;
    let i = e % 256u;
    let ib = i / 32u;
    let l = (i % 32u) / 8u;
    let j = i % 8u;
    let sc = byte_at(w, b + 66u + ib);
    let nib = select(sc & 15u, sc >> 4u, (l >> 1u) == 1u);
    let db = half_at(w, b) * (0.5 + f32(nib)) * 0.25;
    let q = u16_at(w, b + 2u + 2u * (4u * ib + l));
    let entry = T_IQ2XS + 2u * (q & 511u) + select(0u, 1u, j >= 4u);
    let g = (tbl[entry] >> (8u * (j & 3u))) & 0xffu;
    return db * signed(tbl[T_SIGNS + (q >> 9u)], j, f32(g));
}

// IQ1_S: 50 bytes, a f16 scale, 32 bytes of grid indices, 8 u16 holding scales and the high index bits.
fn iq1_s_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    let b = rb + (e / 256u) * 50u;
    let i = e % 256u;
    let ib = i / 32u;
    let l = (i % 32u) / 8u;
    let qh = u16_at(w, b + 34u + 2u * ib);
    let dl = half_at(w, b) * f32(2u * ((qh >> 12u) & 7u) + 1u);
    let idx = byte_at(w, b + 2u + 4u * ib + l) | (((qh >> (3u * l)) & 7u) << 8u);
    return iq1_value(tbl[T_IQ1S + idx], i % 8u, dl, (qh & 0x8000u) != 0u);
}

// IQ1_M: 56 bytes, 32 bytes of grid indices, 16 bytes of high bits, and four u16 scales whose top nibbles hold the
// block's f16 scale, low nibble first.
fn iq1_m_weight(w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    let b = rb + (e / 256u) * 56u;
    let i = e % 256u;
    let ib = i / 32u;
    let l = (i % 32u) / 8u;
    let s0 = u16_at(w, b + 48u);
    let s1 = u16_at(w, b + 50u);
    let s2 = u16_at(w, b + 52u);
    let s3 = u16_at(w, b + 54u);
    let d = unpack2x16float((s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u)).x;
    let sw = u16_at(w, b + 48u + 2u * (ib / 2u));
    let dl = d * f32(2u * ((sw >> (6u * (ib % 2u) + 3u * (l / 2u))) & 7u) + 1u);
    let qh = byte_at(w, b + 32u + 2u * ib + l / 2u) >> (4u * (l % 2u));
    let idx = byte_at(w, b + 4u * ib + l) | ((qh & 7u) << 8u);
    return iq1_value(tbl[T_IQ1S + idx], i % 8u, dl, (qh & 8u) != 0u);
}

// Element e of the row of type ty that starts at byte rb of the buffer w.
fn weight(ty: u32, w: ptr<storage, array<u32>, read_write>, rb: u32, e: u32) -> f32 {
    var v = 0.0;
    switch ty {
        case 0u: { v = bitcast<f32>(u32_at(w, rb + 4u * e)); }
        case 1u: { v = half_at(w, rb + 2u * e); }
        case 30u: { v = bitcast<f32>(u16_at(w, rb + 2u * e) << 16u); }
        case 8u: { v = q8_0_weight(w, rb, e); }
        case 12u: { v = kq_weight(w, rb, e, false); }
        case 13u: { v = kq_weight(w, rb, e, true); }
        case 16u: { v = iq2_xxs_weight(w, rb, e); }
        case 17u: { v = iq2_xs_weight(w, rb, e); }
        case 19u: { v = iq1_s_weight(w, rb, e); }
        case 20u: { v = iq4_nl_weight(w, rb, e); }
        case 29u: { v = iq1_m_weight(w, rb, e); }
        default: { }
    }
    return v;
}

// Workgroup reductions through shared memory (no subgroup ops, which are an optional WebGPU feature). Every thread of
// the workgroup calls them, so the barriers are uniform. `n` is the workgroup size (at most 512).
var<workgroup> red: array<f32, 512>;

// The sum of v over the n threads of the workgroup (n at most 512, any size), on every thread.
fn wg_sum(tid: u32, n: u32, v: f32) -> f32 {
    red[tid] = v;
    workgroupBarrier();
    for (var s = 256u; s > 0u; s = s / 2u) {
        if (tid < s && tid + s < n) {
            red[tid] += red[tid + s];
        }
        workgroupBarrier();
    }
    let r = red[0];
    workgroupBarrier();
    return r;
}

// The sum of v over the `lanes` consecutive threads that share tid / lanes (lanes a power of two), on every one of them.
fn wg_lane_sum(tid: u32, lanes: u32, v: f32) -> f32 {
    red[tid] = v;
    workgroupBarrier();
    let lane = tid % lanes;
    for (var s = lanes / 2u; s > 0u; s = s / 2u) {
        if (lane < s) {
            red[tid] += red[tid + s];
        }
        workgroupBarrier();
    }
    let r = red[tid - lane];
    workgroupBarrier();
    return r;
}

var<workgroup> scanbuf: array<u32, 256>;

// The inclusive prefix sum of v over the 256 threads of the workgroup, and the total: (prefix(tid), total). Every thread
// calls it.
fn wg_prefix(tid: u32, v: u32) -> vec2<u32> {
    scanbuf[tid] = v;
    workgroupBarrier();
    for (var s = 1u; s < 256u; s = s * 2u) {
        var x = 0u;
        if (tid >= s) {
            x = scanbuf[tid - s];
        }
        workgroupBarrier();
        scanbuf[tid] += x;
        workgroupBarrier();
    }
    let r = vec2<u32>(scanbuf[tid], scanbuf[255]);
    workgroupBarrier();
    return r;
}

var<workgroup> wg_word: u32;

// `v` as a value every thread of the workgroup agrees on, so that barriers may follow the control flow it steers:
// WGSL treats storage reads (the control block's) as non-uniform. Every thread calls it (thread 0 writes the word).
fn uniform_word(tid: u32, v: u32) -> u32 {
    if (tid == 0u) {
        wg_word = v;
    }
    return workgroupUniformLoad(&wg_word);
}
