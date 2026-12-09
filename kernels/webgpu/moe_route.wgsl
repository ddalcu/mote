// moe_route (kernels/moe_route.metal), the general branch (PARTS == 1: one thread per expert, N threads): one row per
// workgroup. The PICKS largest of the N router logits (the lower index on a tie, as torch.topk) with their softmax
// weights among themselves; and the shared expert's gate, sigmoid(x . wg). A thread ranks its expert by counting the
// logits above it. Macros: N, PICKS, DIM, PARTS (PARTS must be 1).
// Buffers: 0 logits, 1 pick (id, weight bits: two words an entry), 2 x, 3 the shared gate's weights, 4 shared_gate.

@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> pick: array<u32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> wg: array<f32>;
@group(0) @binding(4) var<storage, read_write> shared_gate: array<f32>;

var<workgroup> top: array<f32, 8>;
var<workgroup> ids: array<u32, 8>;

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let m = grp.x;
    let base = m * N;
    let mine = logits[base + tid];
    var rank = 0u;
    for (var j = 0u; j < N; j++) {
        let v = logits[base + j];
        if (v > mine || (v == mine && j < tid)) {
            rank++;
        }
    }

    var d = 0.0;
    for (var i = tid; i < DIM; i += N) {
        d += x[m * DIM + i] * wg[i];
    }
    d = wg_sum(tid, N, d);
    if (tid == 0u) {
        shared_gate[m] = 1.0 / (1.0 + exp(-d));
    }

    if (rank < PICKS) {
        top[rank] = mine;
        ids[rank] = tid;
    }
    workgroupBarrier();
    if (tid < PICKS) {
        var total = 0.0;
        for (var k = 0u; k < PICKS; k++) {
            total += exp(top[k] - top[0]);
        }
        let w = exp(top[tid] - top[0]) / total;
        pick[2u * (m * PICKS + tid)] = ids[tid];
        pick[2u * (m * PICKS + tid) + 1u] = bitcast<u32>(w);
    }
}
