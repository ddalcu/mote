// Shared by the language, microphone, codebook and waveform networks.
// Layer weights and history are paged together. Scratch spans all layers.
// All offsets are in words, relative to the currently bound buffers.
@group(0) @binding(0) var<storage,read> w: array<u32>;
@group(0) @binding(1) var<storage,read_write> a: array<f32>;
struct Params { x: vec4u, y: vec4u, z: vec4u, t: vec4u }
@group(0) @binding(2) var<uniform> p: Params;
@group(0) @binding(3) var<storage,read_write> history: array<f32>;
@group(0) @binding(4) var<storage,read> tbl: array<u32>;

// Word offsets in src/wasm.zig's packed codebooks.
const IQ2XXS = 144u;
const IQ1S = 1680u;
const IQ2S = 3728u;
const IQ3S = 5776u;

fn weight(i: u32) -> f32 { return bitcast<f32>(w[i]); }
fn weight4(i: u32) -> vec4f { return vec4f(weight(i), weight(i+1), weight(i+2), weight(i+3)); }
fn four(i: u32) -> vec4f { return vec4f(a[i], a[i+1], a[i+2], a[i+3]); }

// Q4_0, Q8_0 and Q6_K blocks alternate alignment. h is a half-word offset.
fn word(base: u32, h: u32) -> u32 {
    let at = base + h/2;
    if ((h & 1) == 0) { return w[at]; }
    return (w[at] >> 16) | (w[at+1] << 16);
}

fn byteAt(i: u32) -> u32 { return (w[i/4] >> (8*(i%4))) & 255; }
fn signedGrid(grid: u32, signs: u32) -> vec4f {
    let v = vec4f(unpack4xU8(grid));
    return select(v, -v, (vec4u(signs) & vec4u(1,2,4,8)) != vec4u(0));
}

// Four consecutive values in a 256-weight block. IQ1_S and IQ2_M
// packs also use higher precision formats for selected layers.
fn iqWeights(base: u32, j: u32, ty: u32) -> vec4f {
    var bytes = 82u; // IQ2_S
    if (ty == 16) { bytes = 66; }
    if (ty == 19) { bytes = 50; }
    if (ty == 21) { bytes = 110; }
    let b = base*4 + (j/256)*bytes;
    let d = unpack2x16float(w[b/4])[(b/2)%2];
    let i = (j/32)%8;
    let l = (j/8)%4;
    let side = (j/4)%2;
    if (ty == 19) { // IQ1_S
        let h = b+34+2*i;
        let qh = w[h/4] >> (8*(h%4));
        let idx = byteAt(b+2+i*4+l) | (((qh >> (3*l)) & 7) << 8);
        let q = (tbl[IQ1S+idx] >> (side*4)) & 0x0f0f0f0f;
        let delta = select(-0.875,-1.125,(qh & 0x8000)!=0);
        return (vec4f(unpack4xU8(q)) + delta) * (d*f32(1+2*((qh>>12)&7)));
    }
    if (ty == 16) { // IQ2_XXS
        let aux = word(0,b/2+3+4*i);
        let grid = tbl[IQ2XXS+byteAt(b+2+8*i+l)*2+side];
        let signs = tbl[(aux >> (7*l)) & 127];
        return signedGrid(grid,signs>>(4*side)) * (d*(0.5+f32(aux>>28))*0.25);
    }
    let high = byteAt(b+66+i);
    if (ty == 21) { // IQ3_S
        let part = l*2+side;
        let idx = byteAt(b+2+8*i+part) | (((high >> part)&1)<<8);
        let signs = byteAt(b+74+i*4+l);
        let scale = (byteAt(b+106+i/2) >> ((i%2)*4)) & 15;
        return signedGrid(tbl[IQ3S+idx],signs>>(4*side)) * (d*f32(1+2*scale));
    }
    // IQ2_S
    let idx = byteAt(b+2+i*4+l) | (((high >> (l*2))&3)<<8);
    let signs = byteAt(b+34+i*4+l);
    let scale = (byteAt(b+74+i) >> ((l/2)*4)) & 15;
    return signedGrid(tbl[IQ2S+idx*2+side],signs>>(4*side)) * (d*(0.5+f32(scale))*0.25);
}

fn weights(base: u32, j: u32, ty: u32) -> vec4f {
    if (ty >= 16) { return iqWeights(base,j,ty); }
    if (ty == 2) { // Q4_0: the first 16 values occupy the low nibbles.
        let h = (j/32)*9;
        let d = unpack2x16float(w[base+h/2])[h&1];
        let q = word(base,h+1+(j%16)/2) >> (((j/16)%2)*4);
        return vec4f(vec4i(unpack4xU8(q & 0x0f0f0f0f)) - 8) * d;
    }
    if (ty == 8) {
        let h = (j/32)*17;
        let d = unpack2x16float(w[base+h/2])[h&1];
        return vec4f(unpack4xI8(word(base,h+1+(j%32)/2))) * d;
    }
    if (ty == 10) { // Q2_K
        let b = base + (j/256)*21;
        let sm = byteAt(b*4+(j/16)%16);
        let d = unpack2x16float(w[b+20]);
        let q = (w[b+4+((j/128)%2)*8+(j%32)/4] >> (((j/32)%4)*2)) & 0x03030303;
        return vec4f(unpack4xU8(q)) * (d.x*f32(sm&15)) - d.y*f32(sm>>4);
    }
    if (ty == 12 || ty == 13) { // Q4_K and Q5_K share scales and minima.
        let high = select(0u,8u,ty==13);
        let b = base + (j/256)*(36+high);
        let i = (j/32)%8;
        let d = unpack2x16float(w[b]);
        let shift = (i%4)*8;
        let s = (w[b+1] >> shift) & 255;
        let m = (w[b+2] >> shift) & 255;
        let hi = (w[b+3] >> shift) & 255;
        let sc = select(s&63, (hi&15) | ((s>>6)<<4), i>=4);
        let mn = select(m&63, (hi>>4) | ((m>>6)<<4), i>=4);
        var q = (w[b+4+high+(i/2)*8+(j%32)/4] >> ((i%2)*4)) & 0x0f0f0f0f;
        if (ty == 13) { q |= ((w[b+4+(j%32)/4] >> i) & 0x01010101) << 4; }
        return vec4f(unpack4xU8(q)) * (d.x*f32(sc)) - d.y*f32(mn);
    }
    if (ty == 14) { // Q6_K: 128 low bytes, 64 high, 16 signed scales, one half
        let h = (j/256)*105;
        let i = j%256;
        let part = i/128;
        let l = word(base,h+part*32+(i%64)/2) >> (((i/64)%2)*4);
        let r = word(base,h+64+part*16+(i%32)/2) >> (((i/32)%4)*2);
        let q = (l & 0x0f0f0f0f) | ((r & 0x03030303) << 4);
        let sc = unpack4xI8(word(base,h+96+(i/64)*2))[(i/16)%4];
        let d = unpack2x16float(w[base+h/2+52])[h&1];
        return vec4f(vec4i(unpack4xU8(q)) - 32) * (d*f32(sc));
    }
    return weight4(base+j);
}

// Reuse each weight across four rows for prompt chunks, encoder frames,
// MaskGIT slots and the codec. Short audio projections can also share
// each activation across two output channels.
override batch: u32 = 1;
override ty: u32 = 8;
override paired: bool = false;

fn rowDots(v: vec4f, src: u32, k: u32, row: u32) -> vec4f {
    var s = vec4f(dot(v, four(src)), 0, 0, 0);
    if (batch == 4) {
        if (row+1 < p.z.x) { s.y = dot(v, four(src + k)); }
        if (row+2 < p.z.x) { s.z = dot(v, four(src + 2*k)); }
        if (row+3 < p.z.x) { s.w = dot(v, four(src + 3*k)); }
    }
    return s;
}

fn writeLinear(sums: vec4f, lane: u32, dst: u32, n: u32, r: u32, row: u32) {
    let total = sum4(sums, lane);
    if (lane == 0) {
        var bias = 0.0;
        if (p.y.z != 0) { bias = weight(p.y.z + r); }
        for (var i = 0u; i < batch && row+i < p.z.x; i++) {
            a[dst + i*n + r] = total[i] + bias;
        }
    }
}

@compute @workgroup_size(32)
fn linear(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let r = p.x.w + g.x * select(1u,2u,paired) + 64000*g.z;
    let k = p.x.y;
    let n = p.x.z;
    if (r >= n) { return; }
    let row = g.y * batch;
    let src = p.y.x + row*k;
    let dst = p.y.y + row*n;
    // For tied audio heads the slot selects a separate matrix.
    let start = (r + p.y.w * row) * k;
    var sums = vec4f(0);
    var second = vec4f(0);
    for (var j = lane*4; j < k; j += 128) {
        sums += rowDots(weights(p.x.x, start+j, ty), src+j, k, row);
        if (paired && r+1 < n) {
            second += rowDots(weights(p.x.x, start+j+k, ty), src+j, k, row);
        }
    }
    writeLinear(sums, lane, dst, n, r, row);
    if (paired && r+1 < n) { writeLinear(second, lane, dst, n, r+1, row); }
}

// The same buffer as `a`, in fours. An entry point can use only one of the
// two. A thread must write whole vectors: writing one component may touch
// the others.
@group(0) @binding(1) var<storage,read_write> quads: array<vec4f>;

// Block i of a Q4_0 matrix, 18 bytes: a half float, then 32 nibbles. Every
// second block starts in the middle of a word.
fn q4Block(base: u32, i: u32) -> array<vec4f,8> {
    let at = base + i*9/2;
    let first = w[at];
    var q = vec4u(w[at+1], w[at+2], w[at+3], w[at+4]);
    var d = first >> 16;
    if ((i & 1) == 0) {
        d = first;
        q = (vec4u(first, q.xyz) >> vec4u(16)) | (q << vec4u(16));
    }
    let scale = unpack2x16float(d).x;
    var out: array<vec4f,8>;
    for (var j = 0u; j < 4; j++) {
        out[j] = (vec4f(unpack4xU8(q[j] & 0x0f0f0f0f)) - 8) * scale;
        out[j+4] = (vec4f(unpack4xU8((q[j] >> 4) & 0x0f0f0f0f)) - 8) * scale;
    }
    return out;
}

fn q4Bias(r: u32) -> vec4f {
    if (p.y.z == 0) { return vec4f(0); }
    return weight4(p.y.z + r);
}

// `linear` for Q4_0 with n divisible by four. A workgroup unpacks the
// weights of 32 outputs once for 16 rows, and each thread multiplies four
// outputs by four rows.
var<workgroup> tile: array<array<vec4f,8>,32>;
@compute @workgroup_size(8,4)
fn q4Rows(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_id) l: vec3u, @builtin(local_invocation_index) lane: u32) {
    let k = p.x.y;
    let n = p.x.z;
    let first = g.x*32;
    let row = g.y*16 + l.y*4;
    let src = (p.y.x + row*k)/4;
    let o = l.x*4;
    var sums: array<vec4f,4>;
    for (var b = 0u; b < k/32; b++) {
        if (first+lane < n) { tile[lane] = q4Block(p.x.x, (first+lane)*(k/32)+b); }
        workgroupBarrier();
        for (var j = 0u; j < 8; j++) {
            let m = mat4x4f(tile[o][j], tile[o+1][j], tile[o+2][j], tile[o+3][j]);
            for (var i = 0u; i < 4; i++) { sums[i] += quads[src + i*(k/4) + b*8 + j] * m; }
        }
        workgroupBarrier();
    }
    let r = first + o;
    if (r >= n) { return; }
    for (var i = 0u; i < 4 && row+i < p.z.x; i++) {
        quads[(p.y.y + (row+i)*n + r)/4] = sums[i] + q4Bias(r);
    }
}

// The same for up to three rows, where reading the weights takes longest.
@compute @workgroup_size(32)
fn q4Row(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let k = p.x.y;
    let r = g.x*4;
    let src = (p.y.x + g.y*k)/4;
    var sums = vec4f(0);
    for (var b = lane; b < k/32; b += 32) {
        for (var o = 0u; o < 4; o++) {
            let q = q4Block(p.x.x, (r+o)*(k/32)+b);
            for (var j = 0u; j < 8; j++) { sums[o] += dot(q[j], quads[src + b*8 + j]); }
        }
    }
    let total = sum4(sums, lane);
    if (lane == 0) { quads[(p.y.y + g.y*p.x.z + r)/4] = total + q4Bias(r); }
}

// Text or speech input: one tied embedding, or the sum over 12 codebooks.
@compute @workgroup_size(128)
fn embed(@builtin(global_invocation_id) g: vec3u) {
    let j = 4*g.x;
    var v = vec4f(0);
    for (var b = 0u; b < p.x.w; b++) {
        let token = u32(a[p.x.y + g.y*p.x.w + b]);
        // Only the vocabulary page containing this token writes its row.
        if (token < p.y.y || token >= p.y.y+p.y.z) { return; }
        v += weights(p.x.x, (token-p.y.y + b*2017)*2048 + j, p.y.x);
    }
    let at = p.x.z + g.y*2048 + j;
    for (var i = 0u; i < 4; i++) { a[at+i] = v[i]; }
}

// RMS norm, optional sandwich residual, or the encoder's layer norm.
// A zero width of the norm weights denotes a plain residual add.
@compute @workgroup_size(32)
fn norm(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let d = p.x.w;
    let src = (p.x.y + g.x*d)/4;
    let dst = (p.x.z + g.x*d)/4;
    var mean = 0.0;
    if (p.y.z != 0) {
        for (var j = lane; j < d/4; j += 32) { mean += dot(quads[src+j], vec4f(1)); }
        mean = sum32(mean, lane) / f32(d);
    }
    var ss = 0.0;
    for (var j = lane; j < d/4; j += 32) {
        let v = quads[src+j] - mean;
        ss += dot(v,v);
    }
    let inv = inverseSqrt(sum32(ss, lane)/f32(d) + 1e-5);
    for (var j = lane; j < d/4; j += 32) {
        var v = quads[src+j] - mean;
        if (p.y.y != 0) { v *= inv * weight4(p.x.x + g.x*p.y.w + 4*j); }
        if (p.y.z != 0) { v += weight4(p.y.z + 4*j); }
        if (p.y.x != 0) { v += quads[dst+j]; }
        quads[dst+j] = v;
    }
}

@compute @workgroup_size(128)
fn swiglu(@builtin(global_invocation_id) g: vec3u) {
    let v = a[p.x.x+g.x];
    a[p.x.x+g.x] = v * a[p.x.y+g.x] / (1.0 + exp(-v));
}

// Each channel owns its causal ring, including across chunk boundaries.
@compute @workgroup_size(128)
fn conv(@builtin(global_invocation_id) g: vec3u) {
    let d = p.y.x;
    let taps = p.y.y;
    let capacity = p.z.x;
    let i = g.x;
    for (var row = 0u; row < p.y.z; row++) {
        let pos = p.y.w + row;
        let src = p.x.y + row*3*d + i;
        history[p.x.w + (pos%capacity)*d+i] = a[src] * a[src+2*d];
        var v = 0.0;
        for (var j = 0u; j < taps && j <= pos; j++) {
            v += history[p.x.w + ((pos-j)%capacity)*d+i] * weight(p.x.x+i*taps+taps-1-j);
        }
        a[p.x.z+row*d+i] = v * a[src+d];
    }
}

// Q/K normalization and split-half RoPE. Only the first half of the
// frequency pairs rotate in the language model's global layers.
@compute @workgroup_size(32)
fn rope(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let d = p.y.x;
    let heads = p.y.y;
    let kv = p.y.z;
    let pos = p.y.w + g.y;
    let key = g.x >= heads;
    let h = select(g.x, g.x-heads, key);
    let src = select(p.x.x + g.y*heads*d, p.x.y + g.y*kv*d, key) + h*d;
    let dst = select(src, p.x.w + ((pos%p.t.x)*2*kv+h)*d, key);
    let scale = select(p.z.x, p.z.y, key);
    var ss = 0.0;
    for (var i = lane; i < d; i += 32) { ss += a[src+i]*a[src+i]; }
    let inv = inverseSqrt(sum32(ss, lane)/f32(d)+1e-5);
    for (var i = lane; i < d/2; i += 32) {
        let x = a[src+i]*inv*weight(scale+i);
        let y = a[src+i+d/2]*inv*weight(scale+i+d/2);
        let angle = select(0.0, f32(pos)*pow(f32(p.z.z), -2.0*f32(i)/f32(d)), i < p.z.w);
        let c = cos(angle);
        let s = sin(angle);
        if (key) {
            history[dst+i] = c*x-s*y;
            history[dst+i+d/2] = s*x+c*y;
        } else {
            a[dst+i] = c*x-s*y;
            a[dst+i+d/2] = s*x+c*y;
        }
    }
    if (key) {
        for (var i = lane; i < d; i += 32) {
            history[dst+kv*d+i] = a[p.x.z + (g.y*kv+h)*d+i];
        }
    }
}

@compute @workgroup_size(32)
fn attend(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    let d = p.y.x;
    let heads = p.y.y;
    let kv = p.y.z;
    let pos = p.y.w + g.y;
    let end = select(pos+1, p.z.y, p.z.x == 0);
    let begin = end - min(end, select(p.z.x, end, p.z.x == 0));
    let row = (g.y*heads+g.x)*d;
    let width = d/32;
    var q = vec4f(0);
    for (var i = 0u; i < width; i++) { q[i] = a[p.x.x + row + lane + 32*i]; }
    var high = -1e30;
    var sum = 0.0;
    var acc = vec4f(0);
    for (var j = begin; j < end; j++) {
        let at = p.x.y + ((j%p.z.z)*2*kv + g.x/(heads/kv))*d + lane;
        var k = vec4f(0);
        var v = vec4f(0);
        for (var i = 0u; i < width; i++) {
            k[i] = history[at+i*32];
            v[i] = history[at+kv*d+i*32];
        }
        let score = sum32(dot(q,k), lane)*inverseSqrt(f32(d));
        let mx = max(high,score);
        let old = exp(high-mx);
        let coef = exp(score-mx);
        acc = acc*old + coef*v;
        sum = sum*old + coef;
        high = mx;
    }
    if (p.x.z != 0) { sum *= 1.0 + exp(-a[p.x.z+g.y*heads+g.x]); }
    for (var i = 0u; i < width; i++) { a[p.x.w+row+lane+i*32] = acc[i]/sum; }
}

@compute @workgroup_size(32)
fn best(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) lane: u32) {
    var top = -1e30;
    var id = 0u;
    for (var i = lane; i < p.x.y; i += 32) {
        let j = g.x*p.x.y+i;
        let v = a[p.x.x+j];
        if (v > top) { top = v; id = j; }
    }
    let winner = argmax32(top, id, lane);
    if (lane == 0) {
        a[p.x.z+g.x] = winner.x;
        a[p.x.w+g.x] = select(winner.y, a[p.y.x+u32(winner.y)], p.y.x != 0);
    }
}

// MaskGIT fills four of twelve slots on each pass. The remaining slots
// get the learned mask vector, added to the language projection.
@compute @workgroup_size(128)
fn slots(@builtin(global_invocation_id) g: vec3u) {
    let j = g.x*4;
    let id = a[p.x.z+g.y];
    let at = g.y*1024+j;
    var v = four(p.x.y+at);
    if (id < 0) {
        for (var i = 0u; i < 4; i++) { v[i] += weight(p.y.x+j+i); }
    } else {
        v += weights(p.x.x, (g.y*2017+u32(id))*1024+j, p.y.y);
    }
    for (var i = 0u; i < 4; i++) { a[p.x.w+at+i] = v[i]; }
}

// Codec lookup, followed by 6x repetition after the two projections.
@compute @workgroup_size(48)
fn fsq(@builtin(workgroup_id) g: vec3u, @builtin(local_invocation_index) j: u32) {
    let code = u32(a[p.x.y+g.x*12+j/4]);
    a[p.x.z+g.x*48+j] = weight(p.x.x+code*4+j%4);
}

@compute @workgroup_size(128)
fn upsample(@builtin(global_invocation_id) g: vec3u) {
    a[p.x.y+g.y*512+g.x] = a[p.x.x+(g.y/6)*512+g.x];
}

fn silu(x: f32) -> f32 { return x/(1.0+exp(-x)); }

// Stride-2 3x3 on (mel,time). After the first convolution all channels
// are independent until the 1x1 mix. Input and output are time-major.
@compute @workgroup_size(128)
fn downsample(@builtin(global_invocation_id) g: vec3u) {
    let c = g.x;
    let m = p.y.x;
    let channels = p.y.z;
    var v = weight(p.x.y+c);
    for (var i = 0u; i < 3; i++) {
        let f = g.y*2+i-1;
        if (f >= m) { continue; }
        for (var j = 0u; j < 3; j++) {
            let t = g.z*2+j-1;
            if (t >= p.y.y) { continue; }
            v += weight(p.x.x+c*9+i*3+j)*a[p.x.z+(t*m+f)*channels+c%channels];
        }
    }
    a[p.x.w+(g.z*(m/2)+g.y)*256+c] = select(v, silu(v), channels == 1);
}

@compute @workgroup_size(128)
fn mixChannels(@builtin(global_invocation_id) g: vec3u) {
    let c = g.x;
    let m = p.y.x;
    let src = p.x.z + (g.z*m+g.y)*256;
    var v = weight(p.x.y+c);
    for (var i = 0u; i < 256; i++) { v += weight(p.x.x+c*256+i)*a[src+i]; }
    // Flatten in channel-major order before the final projection.
    let off = select(g.y*256+c, c*m+g.y, m == 16);
    a[p.x.w+g.z*m*256+off] = silu(v);
}

@compute @workgroup_size(128)
fn gelu(@builtin(global_invocation_id) g: vec3u) {
    let i = p.x.x+g.x;
    let x = a[i];
    // erf(x/sqrt(2)), Abramowitz and Stegun 7.1.26.
    let t = 1.0/(1.0+0.2316419*abs(x));
    let poly = t*(0.319381530+t*(-0.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));
    let cdf = poly*0.3989422804*exp(-0.5*x*x);
    a[i] = x*select(cdf,1.0-cdf,x>=0);
}
