// attn_prep (kernels/attn_prep.metal): attention's inputs, one head of one row per workgroup of HD threads (a thread a
// dim). Groups 0..HEADS are the query heads: RMS norm times w, rope, into q. The next KV are the key heads: the same,
// appended to the key cache at the row's position. The last KV are the value heads, appended as they are. A row of qg
// is per head the query then its output gate. Rope turns dims (i, i + ROPE / 2) of the first ROPE by the row's angle.
// KEYS: the grid starts at the key heads. Macros: HEADS, KV, HD, ROPE, KVS, KEYS.
// Buffers: 0 qg, 1 kraw, 2 vraw, 3 the query norm, 4 the key norm, 5 q, 6 kc (f16), 7 vc (f16), 8 the control block.

@group(0) @binding(0) var<storage, read_write> qg: array<f32>;
@group(0) @binding(1) var<storage, read_write> kraw: array<f32>;
@group(0) @binding(2) var<storage, read_write> vraw: array<f32>;
@group(0) @binding(3) var<storage, read_write> qw: array<f32>;
@group(0) @binding(4) var<storage, read_write> kw: array<f32>;
@group(0) @binding(5) var<storage, read_write> q: array<f32>;
@group(0) @binding(6) var<storage, read_write> kc: array<f16>;
@group(0) @binding(7) var<storage, read_write> vc: array<f16>;
@group(0) @binding(8) var<storage, read_write> ctl: array<u32>;

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let u = grp.x + KEYS * HEADS;
    let m = grp.y;
    if (m >= uniform_word(d, ctl[CTL_N])) {
        return;
    }
    let at = (ctl[CTL_POS] + m) * KVS;
    if (u >= HEADS + KV) {
        let h = u - HEADS - KV;
        vc[at + h * HD + d] = f16(vraw[(m * KV + h) * HD + d]);
        return;
    }
    let query = u < HEADS;
    var xb = (m * KV + u - HEADS) * HD;
    if (query) {
        xb = (m * HEADS + u) * 2u * HD;
    }
    // The head's raw vector, and its norm weights.
    var xd: f32;
    var wd: f32;
    if (query) {
        xd = qg[xb + d];
        wd = qw[d];
    } else {
        xd = kraw[xb + d];
        wd = kw[d];
    }
    let total = wg_sum(d, HD, xd * xd);
    let scale = inverseSqrt(total / f32(HD) + EPS);
    var v = xd * scale * wd;
    if (d < ROPE) {
        let hi = d >= ROPE / 2u;
        let pair = select(d + ROPE / 2u, d - ROPE / 2u, hi);
        var xp: f32;
        var wp: f32;
        if (query) {
            xp = qg[xb + pair];
            wp = qw[pair];
        } else {
            xp = kraw[xb + pair];
            wp = kw[pair];
        }
        let other = xp * scale * wp;
        let i = m * ROPE_PAIRS + d % (ROPE / 2u);
        let c = bitcast<f32>(ctl[CTL_COS + i]);
        let s = bitcast<f32>(ctl[CTL_SIN + i]);
        v = select(v * c - other * s, v * c + other * s, hi);
    }
    if (query) {
        q[(m * HEADS + u) * HD + d] = v;
    } else {
        kc[at + (u - HEADS) * HD + d] = f16(v);
    }
}
