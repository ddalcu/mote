// ple_gate (kernels/ple_gate.metal): the n-gram embedding's gate, one stream of one row per workgroup. With key the
// stream's slice of the key projection and value the shared value projection:
//   g = (rms(key) wk) . (rms(h) wq) / sqrt(DIM);  g = sign(g) sqrt(max(|g|, 1e-6));  gv = sigmoid(g) value
// gv gets the gated value, gn (what the conv reads) its RMS norm times wc. Macros: DIM, HC.
// Buffers: 0 key, 1 value, 2 h, 3 wk, 4 wq, 5 wc, 6 gv, 7 gn, 8 the control block.

@group(0) @binding(0) var<storage, read_write> key: array<f32>;
@group(0) @binding(1) var<storage, read_write> value: array<f32>;
@group(0) @binding(2) var<storage, read_write> h: array<f32>;
@group(0) @binding(3) var<storage, read_write> wk: array<f32>;
@group(0) @binding(4) var<storage, read_write> wq: array<f32>;
@group(0) @binding(5) var<storage, read_write> wc: array<f32>;
@group(0) @binding(6) var<storage, read_write> gv: array<f32>;
@group(0) @binding(7) var<storage, read_write> gn: array<f32>;
@group(0) @binding(8) var<storage, read_write> ctl: array<u32>;

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let s = grp.x;
    let m = grp.y;
    if (m >= uniform_word(tid, ctl[CTL_N])) {
        return;
    }
    let threads = WG_X;
    let ks = (m * HC + s) * DIM;
    let hs = (m * HC + s) * DIM;
    let vm = m * DIM;
    var kk = 0.0;
    var hh = 0.0;
    var vv = 0.0;
    for (var i = tid; i < DIM; i += threads) {
        kk += key[ks + i] * key[ks + i];
        hh += h[hs + i] * h[hs + i];
        vv += value[vm + i] * value[vm + i];
    }
    kk = wg_sum(tid, threads, kk);
    hh = wg_sum(tid, threads, hh);
    vv = wg_sum(tid, threads, vv);
    var dot = 0.0;
    for (var i = tid; i < DIM; i += threads) {
        dot += key[ks + i] * wk[s * DIM + i] * h[hs + i] * wq[s * DIM + i];
    }
    dot = wg_sum(tid, threads, dot);
    var gate = dot * inverseSqrt(kk / f32(DIM) + EPS) * inverseSqrt(hh / f32(DIM) + EPS) * inverseSqrt(f32(DIM));
    gate = sign(gate) * sqrt(max(abs(gate), 1e-6));
    let open = 1.0 / (1.0 + exp(-gate));
    let scale = inverseSqrt(open * open * vv / f32(DIM) + EPS);
    for (var i = tid; i < DIM; i += threads) {
        let v = open * value[vm + i];
        gv[(m * HC + s) * DIM + i] = v;
        gn[(m * HC + s) * DIM + i] = v * scale * wc[s * DIM + i];
    }
}
