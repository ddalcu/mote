// attn_decode (kernels/attn_decode.metal): single-pass FlashDecoding attention for the row family (M <= max_rows).
// A workgroup is one (KV head, row, split): a simdgroup (32 threads, a lane a dim slice) per query head of the KV head,
// and SPLITS workgroups take every SPLITS-th step of the visible keys, leaving their partials (max, sum, accumulator)
// in `part` for attn_combine. q is pre-scaled by log2(e) / sqrt(HD), so the softmax uses exp2. Each step scores SHARE
// keys: every thread dots its slice of its head's q with each key (per-lane partials in workgroup memory, then one
// thread a head sums its lanes). The keys a row attends (Visible in model.h): every earlier token while they make up
// at most BUDGET / RATIO blocks, then QSA's picks. Macros: HEADS, KV, HD, KVS, BUDGET, RATIO, SPLITS.
// Buffers: 0 q (f32), 1 kc (f16), 2 vc (f16), 3 part, 4 the control block, 5 sel (the QSA picks, when any).

@group(0) @binding(0) var<storage, read_write> q: array<f32>;
@group(0) @binding(1) var<storage, read_write> kc: array<f16>;
@group(0) @binding(2) var<storage, read_write> vc: array<f16>;
@group(0) @binding(3) var<storage, read_write> part: array<f32>;
@group(0) @binding(4) var<storage, read_write> ctl: array<u32>;
@group(0) @binding(5) var<storage, read_write> sel: array<u32>;

const SHARE: u32 = HEADS / KV;
const VPL: u32 = HD / 128u;
const PS: u32 = HD + 4u;

// Per lane and key of a step: a partial dot, then the scores; SHARE <= 8 and a simdgroup a head, so 8 x 8 x 32.
var<workgroup> partial: array<f32, 2048>;
var<workgroup> score: array<f32, 64>;

// The token at visible index i (model.h `Visible::token`).
fn visible_token(i: u32, blocks: u32, picked: u32, sel_base: u32) -> u32 {
    if (picked == blocks) {
        return i;
    }
    if (i < picked * RATIO) {
        return sel[sel_base + i / RATIO] * RATIO + i % RATIO;
    }
    return blocks * RATIO + i - picked * RATIO;
}

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let g = grp.x;
    let m = grp.y;
    let split = grp.z;
    if (m >= uniform_word(tid, ctl[CTL_N])) {
        return;
    }
    let lane = tid % 32u;
    let sg = tid / 32u;
    let h = g * SHARE + sg;

    // The visible keys of row m (the loop over them takes barriers, so its bound is uniform).
    let seen = ctl[CTL_POS] + m + 1u;
    let blocks = seen / RATIO;
    let picked = min(blocks, BUDGET / RATIO);
    let count = uniform_word(tid, picked * RATIO + seen - blocks * RATIO);
    let sel_base = m * (BUDGET / RATIO);

    let scale = inverseSqrt(f32(HD)) * 1.44269504088896340736;
    var qr: array<vec4<f32>, VPL>;
    for (var v = 0u; v < VPL; v++) {
        let at = (m * HEADS + h) * HD + (v * 32u + lane) * 4u;
        qr[v] = vec4<f32>(q[at], q[at + 1u], q[at + 2u], q[at + 3u]) * scale;
    }

    var m_i = NEG;
    var l_i = 0.0;
    var acc: array<vec4<f32>, VPL>;

    var i = split * SHARE;
    loop {
        if (i >= count) {
            break;
        }
        // Each lane's partial dot of its head's q with every key of the step.
        for (var u = 0u; u < SHARE; u++) {
            var dot_s = 0.0;
            if (i + u < count) {
                let off = visible_token(i + u, blocks, picked, sel_base) * KVS + g * HD;
                for (var v = 0u; v < VPL; v++) {
                    let at = off + (v * 32u + lane) * 4u;
                    let k4 = vec4<f32>(f32(kc[at]), f32(kc[at + 1u]), f32(kc[at + 2u]), f32(kc[at + 3u]));
                    dot_s += dot(qr[v], k4);
                }
            }
            partial[(sg * SHARE + u) * 32u + lane] = dot_s;
        }
        workgroupBarrier();
        if (lane == 0u) {
            for (var u = 0u; u < SHARE; u++) {
                var s = 0.0;
                for (var l = 0u; l < 32u; l++) {
                    s += partial[(sg * SHARE + u) * 32u + l];
                }
                score[sg * SHARE + u] = select(NEG, s, i + u < count);
            }
        }
        workgroupBarrier();

        var top = m_i;
        for (var u = 0u; u < SHARE; u++) {
            top = max(top, score[sg * SHARE + u]);
        }
        var alpha = 0.0;
        if (m_i > NEG) {
            alpha = exp2(m_i - top);
        }
        l_i *= alpha;
        for (var v = 0u; v < VPL; v++) {
            acc[v] *= alpha;
        }
        for (var u = 0u; u < SHARE; u++) {
            let s = score[sg * SHARE + u];
            if (i + u >= count) {
                continue;
            }
            let p = exp2(s - top);
            l_i += p;
            let off = visible_token(i + u, blocks, picked, sel_base) * KVS + g * HD;
            for (var v = 0u; v < VPL; v++) {
                let at = off + (v * 32u + lane) * 4u;
                let v4 = vec4<f32>(f32(vc[at]), f32(vc[at + 1u]), f32(vc[at + 2u]), f32(vc[at + 3u]));
                acc[v] += p * v4;
            }
        }
        m_i = top;
        i += SPLITS * SHARE;
        workgroupBarrier();
    }

    let out = (((m * HEADS + h) * SPLITS) + split) * PS;
    if (lane == 0u) {
        part[out] = m_i;
        part[out + 1u] = l_i;
    }
    for (var v = 0u; v < VPL; v++) {
        let at = out + 4u + (v * 32u + lane) * 4u;
        part[at] = acc[v].x;
        part[at + 1u] = acc[v].y;
        part[at + 2u] = acc[v].z;
        part[at + 3u] = acc[v].w;
    }
}
