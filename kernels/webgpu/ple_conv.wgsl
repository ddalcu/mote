// ple_conv (kernels/ple_conv.metal): the n-gram embedding into the streams, one channel of one row per thread:
// h += gv + silu(conv), a causal depthwise conv over the normed gated values gn with taps DIL tokens apart (tap k reads
// (TAPS - 1 - k) * DIL back; zeros before the sequence starts). A tap reaching before this forward reads the state's
// history `hist` in slot cur: REACH = (TAPS - 1) * DIL rows, then the forward's rows. Macros: DIM, HC, TAPS, DIL.
// Buffers: 0 h (in and out), 1 gv, 2 gn, 3 hist, 4 the conv weights, 5 the control block.

@group(0) @binding(0) var<storage, read_write> h: array<f32>;
@group(0) @binding(1) var<storage, read_write> gv: array<f32>;
@group(0) @binding(2) var<storage, read_write> gn: array<f32>;
@group(0) @binding(3) var<storage, read_write> hist: array<f32>;
@group(0) @binding(4) var<storage, read_write> cw: array<f32>;
@group(0) @binding(5) var<storage, read_write> ctl: array<u32>;

const REACH: u32 = (TAPS - 1u) * DIL;
const CH: u32 = HC * DIM;

@compute @workgroup_size(WG_X)
fn main(@builtin(global_invocation_id) t: vec3<u32>) {
    let c = t.x;
    let m = t.y;
    if (m >= ctl[CTL_N] || c >= CH) {
        return;
    }
    let hbase = ctl[CTL_CUR] * (REACH + 1u) * CH;
    var v = 0.0;
    for (var k = 0u; k < TAPS; k++) {
        let back = (TAPS - 1u - k) * DIL;
        if (back > ctl[CTL_POS] + m) {
            continue;
        }
        var tap: f32;
        if (back <= m) {
            tap = gn[(m - back) * CH + c];
        } else {
            tap = hist[hbase + (REACH + m - back) * CH + c];
        }
        v += cw[c * TAPS + k] * tap;
    }
    h[m * CH + c] += gv[m * CH + c] + silu(v);
}
