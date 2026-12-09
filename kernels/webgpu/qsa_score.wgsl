// qsa_score (kernels/qsa_score.metal): QSA's score of one block for one row per SGS * 32-thread workgroup (a simdgroup
// of 32 lanes a block at a time, BPS blocks a simdgroup in turn). The score is the sum over the indexer's heads of
// relu(q . key) / sqrt(ID). A lane holds its slice of every head's q in registers. scores rows are SCAP wide.
// Macros: IH, ID, RATIO, IKS, SCAP, SGS, BPS.
// Buffers: 0 q, 1 blocks (f16), 2 scores, 3 the control block.

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read_write> blocks: array<f16>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<storage, read_write> ctl: array<u32>;

const C: u32 = (ID / 4u + 31u) / 32u;

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let m = grp.y;
    if (m >= uniform_word(tid, ctl[CTL_N])) {
        return;
    }
    let lane = tid % 32u;
    let sg = tid / 32u;
    let count = (ctl[CTL_POS] + m + 1u) / RATIO;
    var qv: array<array<vec4<f32>, C>, IH>;
    for (var h = 0u; h < IH; h++) {
        for (var c = 0u; c < C; c++) {
            let d4 = c * 32u + lane;
            if (d4 * 4u < ID) {
                let at = (m * IH + h) * ID + 4u * d4;
                qv[h][c] = vec4<f32>(q[at], q[at + 1u], q[at + 2u], q[at + 3u]);
            }
        }
    }
    // Every simdgroup runs all its blocks' steps (the reductions are workgroup-wide), a block past the count idle.
    for (var j = 0u; j < BPS; j++) {
        let b = (grp.x * SGS + sg) * BPS + j;
        let valid = b < count;
        var acc: array<vec4<f32>, IH>;
        if (valid) {
            for (var c = 0u; c < C; c++) {
                let d4 = c * 32u + lane;
                if (d4 * 4u < ID) {
                    let at = b * IKS + 4u * d4;
                    let kv = vec4<f32>(f32(blocks[at]), f32(blocks[at + 1u]), f32(blocks[at + 2u]), f32(blocks[at + 3u]));
                    for (var h = 0u; h < IH; h++) {
                        acc[h] += kv * qv[h][c];
                    }
                }
            }
        }
        var total = 0.0;
        for (var h = 0u; h < IH; h++) {
            let s = acc[h].x + acc[h].y + acc[h].z + acc[h].w;
            total += max(wg_lane_sum(tid, 32u, s), 0.0);
        }
        // abs: a sum of relus is never below zero, and qsa_select orders scores by their bits, where -0 would lead.
        if (valid && lane == 0u) {
            scores[m * SCAP + b] = abs(total) * inverseSqrt(f32(ID));
        }
    }
}
