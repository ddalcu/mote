// logit_stats (kernels/logit_stats.metal): per chunk of CHUNK logits, its maximum and the sum of exp(x - maximum). The
// host finds the top tokens from the maxima and the log-sum-exp from the sums. Two chunks a workgroup: 32 threads each,
// reduced in workgroup memory. Macros: VOCAB, CHUNK.
// Buffers: 0 logits (f32, a row of VOCAB per token), 1 stats (a (max, sum) pair per chunk).

@group(0) @binding(0) var<storage, read_write> logits: array<f32>;
@group(0) @binding(1) var<storage, read_write> stats: array<f32>;

const CHUNKS: u32 = (VOCAB + CHUNK - 1u) / CHUNK;
var<workgroup> part: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) t: u32) {
    let half = t / 32u;
    let lane = t % 32u;
    let c = wg.x * 2u + half;
    let m = wg.y;
    let valid = c < CHUNKS;
    var n = 0u;
    var base = 0u;
    if (valid) {
        base = m * VOCAB + c * CHUNK;
        n = min(CHUNK, VOCAB - c * CHUNK);
    }

    // The chunk's maximum: each half reduces its own 32 threads.
    var best = NEG;
    for (var i = lane; i < n; i += 32u) {
        best = max(best, logits[base + i]);
    }
    part[t] = best;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            part[t] = max(part[t], part[t + s]);
        }
        workgroupBarrier();
    }
    let chunk_max = part[half * 32u];
    workgroupBarrier();

    var total = 0.0;
    for (var i = lane; i < n; i += 32u) {
        total += exp(logits[base + i] - chunk_max);
    }
    part[t] = total;
    workgroupBarrier();
    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (lane < s) {
            part[t] += part[t + s];
        }
        workgroupBarrier();
    }
    if (valid && lane == 0u) {
        let at = (m * CHUNKS + c) * 2u;
        stats[at] = chunk_max;
        stats[at + 1u] = part[t];
    }
}
