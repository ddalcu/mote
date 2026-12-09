// hc (kernels/hc.metal): the streams between two blocks, one stream of one row per workgroup (groups: streams x
// rows). ADD: h += y * inj, the block's output into every stream by its injection weight (low rows hold them after
// the LOW low-rank values). NORM: hn = h RMS-normed over the stream, times the norm weight. MOE: y is the MoE block's
// expert outputs (PICKS per row) plus the shared expert's, gated, summed here. Macros: DIM, HC, ADD, NORM, HALF, XS,
// LOW, THREADS, MOE, PICKS (HALF is always 0 on the web: the row family takes floats).
// Buffers: 0 h (in and out), 1 y, 2 low, 3 the norm weight, 4 hn, 5 the shared expert's out, 6 its gate.
// THREADS is the workgroup's size (a power of two) and sums the stream's squares in workgroup memory.

@group(0) @binding(0) var<storage, read_write> h: array<f32>;
@group(0) @binding(1) var<storage, read_write> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> low: array<f32>;
@group(0) @binding(3) var<storage, read_write> norm_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> hn: array<f32>;
@group(0) @binding(5) var<storage, read_write> shared_out: array<f32>;
@group(0) @binding(6) var<storage, read_write> shared_gate: array<f32>;

// Elements per thread: a stream's DIM elements over THREADS threads, at most 64 of them.
const PER: u32 = (DIM + THREADS - 1u) / THREADS;

var<workgroup> part: array<f32, 1024>;

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let s = grp.x;
    let m = grp.y;
    var inj = 0.0;
    if (ADD != 0u) {
        inj = low[m * XS + LOW + s];
    }
    var reg: array<f32, 64>;
    var sq = 0.0;
    for (var k = 0u; k < PER; k++) {
        let j = k * THREADS + tid;
        if (j >= DIM) {
            break;
        }
        let at = (m * HC + s) * DIM + j;
        var v = h[at];
        if (MOE != 0u) {
            var yi = shared_gate[m] * shared_out[m * DIM + j];
            for (var e = 0u; e < PICKS; e++) {
                yi += y[(m * PICKS + e) * DIM + j];
            }
            v += yi * inj;
            h[at] = v;
        } else if (ADD != 0u) {
            v += y[m * DIM + j] * inj;
            h[at] = v;
        }
        reg[k] = v;
        sq += v * v;
    }
    if (NORM != 0u) {
        part[tid] = sq;
        workgroupBarrier();
        for (var st = THREADS / 2u; st > 0u; st = st >> 1u) {
            if (tid < st) {
                part[tid] += part[tid + st];
            }
            workgroupBarrier();
        }
        let scale = inverseSqrt(part[0] / f32(DIM) + EPS);
        for (var k = 0u; k < PER; k++) {
            let j = k * THREADS + tid;
            if (j >= DIM) {
                break;
            }
            hn[(m * HC + s) * DIM + j] = reg[k] * scale * norm_w[s * DIM + j];
        }
    }
}
