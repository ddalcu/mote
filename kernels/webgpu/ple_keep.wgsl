// ple_keep (kernels/ple_keep.metal): the n-gram conv's history after a forward: the REACH = (TAPS - 1) * DIL rows of
// normed gated values ahead of the next token, what was kept sliding down under this forward's rows gn. hist holds it
// by slot (cur is the slot this forward started from): slot q gets the history after row q, the last slot after the
// last row. kept gets the history ahead of row keep. One channel per thread. Macros: DIM, HC, TAPS, DIL, SLOTS.
// Buffers: 0 gn, 1 hist (in and out), 2 the control block, 3 kept.

@group(0) @binding(0) var<storage, read_write> gn: array<f32>;
@group(0) @binding(1) var<storage, read_write> hist: array<f32>;
@group(0) @binding(2) var<storage, read_write> ctl: array<u32>;
@group(0) @binding(3) var<storage, read_write> kept: array<f32>;

const REACH: u32 = (TAPS - 1u) * DIL;
const CH: u32 = HC * DIM;

// The history after n rows, for channel c: the old rows shifted, then the forward's.
fn slid(old: array<f32, 16>, i: u32, n: u32, c: u32) -> f32 {
    if (i + n < REACH) {
        return old[i + n];
    }
    return gn[(i + n - REACH) * CH + c];
}

@compute @workgroup_size(WG_X)
fn main(@builtin(global_invocation_id) t: vec3<u32>) {
    let c = t.x;
    if (c >= CH) {
        return;
    }
    var old: array<f32, 16>;
    for (var i = 0u; i < REACH; i++) {
        old[i] = hist[(ctl[CTL_CUR] * (REACH + 1u) + i) * CH + c];
    }
    if (ctl[CTL_KEEP] < ctl[CTL_N]) {
        for (var i = 0u; i < REACH; i++) {
            kept[i * CH + c] = slid(old, i, ctl[CTL_KEEP], c);
        }
    }
    let rows = min(ctl[CTL_N], SLOTS);
    for (var q = 0u; q < rows; q++) {
        var n = q + 1u;
        if (q == SLOTS - 1u) {
            n = ctl[CTL_N];
        }
        for (var i = 0u; i < REACH; i++) {
            hist[q * (REACH + 1u) * CH + i * CH + c] = slid(old, i, n, c);
        }
    }
}
