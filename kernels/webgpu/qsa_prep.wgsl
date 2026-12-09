// qsa_prep (kernels/qsa_prep.metal): QSA's indexer inputs, one vector of one row per workgroup of ID threads (a thread
// a dim). Groups 0..IH are the query heads: RMS norm times qw, rope at the row's position, into q (only for a row that
// has blocks to pick). Group IH is the row's key: stored raw in keys (a token's row is IKS halves, this layer's ID at
// the bound offset), and when the row completes a block of RATIO tokens, the block's key into blocks: the mean of its
// raw keys, RMS norm times kw, rope at the block's first position. KEYS: the grid is the keys' groups alone.
// Macros: IH, ID, ROPE, RATIO, IKS, BUDGET, KEYS.
// Buffers: 0 iq, 1 ik, 2 qw, 3 kw, 4 q, 5 keys (f16), 6 blocks (f16), 7 the control block.

@group(0) @binding(0) var<storage, read_write> iq: array<f32>;
@group(0) @binding(1) var<storage, read_write> ik: array<f32>;
@group(0) @binding(2) var<storage, read_write> qw: array<f32>;
@group(0) @binding(3) var<storage, read_write> kw: array<f32>;
@group(0) @binding(4) var<storage, read_write> q: array<f32>;
@group(0) @binding(5) var<storage, read_write> keys: array<f16>;
@group(0) @binding(6) var<storage, read_write> blocks: array<f16>;
@group(0) @binding(7) var<storage, read_write> ctl: array<u32>;

// The rope partner of dim d.
fn partner(d: u32) -> u32 {
    if (d >= ROPE / 2u) {
        return d - ROPE / 2u;
    }
    return d + ROPE / 2u;
}

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) d: u32) {
    let u = grp.x + KEYS * IH;
    let m = grp.y;
    if (m >= uniform_word(d, ctl[CTL_N])) {
        return;
    }
    let pos = ctl[CTL_POS] + m;
    if (u < IH) {
        if (uniform_word(d, (pos + 1u) / RATIO) <= BUDGET / RATIO) {
            return;
        }
        let x = (m * IH + u) * ID;
        let scale = inverseSqrt(wg_sum(d, ID, iq[x + d] * iq[x + d]) / f32(ID) + EPS);
        var v = iq[x + d] * scale * qw[d];
        if (d < ROPE) {
            let i = m * ROPE_PAIRS + d % (ROPE / 2u);
            let c = bitcast<f32>(ctl[CTL_COS + i]);
            let s = bitcast<f32>(ctl[CTL_SIN + i]);
            let other = iq[x + partner(d)] * scale * qw[partner(d)];
            v = select(v * c - other * s, v * c + other * s, d >= ROPE / 2u);
        }
        q[(m * IH + u) * ID + d] = v;
        return;
    }
    keys[pos * IKS + d] = f16(ik[m * ID + d]);
    if (uniform_word(d, pos % RATIO) != RATIO - 1u) {
        return;
    }
    // Every key as the history rounds it, whether this forward or an earlier one stored it. mean0 is the key's dim d,
    // mean1 its rope partner's (of d % ROPE).
    let at1 = partner(d % ROPE);
    var mean0 = 0.0;
    var mean1 = 0.0;
    for (var j = 0u; j < RATIO; j++) {
        let token = pos + 1u - RATIO + j;
        if (token >= ctl[CTL_POS]) {
            let r = (token - ctl[CTL_POS]) * ID;
            mean0 += f32(f16(ik[r + d]));
            mean1 += f32(f16(ik[r + at1]));
        } else {
            let r = token * IKS;
            mean0 += f32(keys[r + d]);
            mean1 += f32(keys[r + at1]);
        }
    }
    mean0 = mean0 / f32(RATIO);
    mean1 = mean1 / f32(RATIO);
    let scale = inverseSqrt(wg_sum(d, ID, mean0 * mean0) / f32(ID) + EPS);
    var v = mean0 * scale * kw[d];
    if (d < ROPE) {
        let i = m * ROPE_PAIRS + d % (ROPE / 2u);
        let c = bitcast<f32>(ctl[CTL_BLOCK_COS + i]);
        let s = bitcast<f32>(ctl[CTL_BLOCK_SIN + i]);
        let other = mean1 * scale * kw[partner(d)];
        v = select(v * c - other * s, v * c + other * s, d >= ROPE / 2u);
    }
    blocks[(pos / RATIO) * IKS + d] = f16(v);
}
