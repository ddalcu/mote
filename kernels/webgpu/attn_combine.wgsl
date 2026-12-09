// attn_combine (kernels/attn_combine.metal): the SPLITS partial softmaxes of a query head (attn_decode) merged:
// out = sum_w acc_w 2^(m_w - m) / sum_w l_w 2^(m_w - m), times sigmoid(the head's gate). A thread a float4 of the head.
// Groups: heads x rows. Macros: HEADS, HD, SPLITS.
// Buffers: 0 part, 1 qg, 2 out, 3 the control block.

@group(0) @binding(0) var<storage, read_write> part: array<f32>;
@group(0) @binding(1) var<storage, read_write> qg: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read_write> ctl: array<u32>;

const PS: u32 = HD + 4u;

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let h = grp.x;
    let m = grp.y;
    if (m >= ctl[CTL_N]) {
        return;
    }
    let base = (m * HEADS + h) * SPLITS * PS;
    var m_all = NEG;
    for (var w = 0u; w < SPLITS; w++) {
        m_all = max(m_all, part[base + w * PS]);
    }
    var l_all = 0.0;
    var sum = vec4<f32>(0.0);
    for (var w = 0u; w < SPLITS; w++) {
        let p = base + w * PS;
        if (part[p + 1u] == 0.0) {
            continue;
        }
        let f = exp2(part[p] - m_all);
        l_all += part[p + 1u] * f;
        let a = p + 4u + 4u * tid;
        sum += vec4<f32>(part[a], part[a + 1u], part[a + 2u], part[a + 3u]) * f;
    }
    let g = ((m * HEADS + h) * 2u + 1u) * HD + 4u * tid;
    let gv = vec4<f32>(qg[g], qg[g + 1u], qg[g + 2u], qg[g + 3u]);
    let o = (m * HEADS + h) * HD + 4u * tid;
    let r = (sum / l_all) * (vec4<f32>(1.0) / (vec4<f32>(1.0) + exp(-gv)));
    out[o] = r.x;
    out[o + 1u] = r.y;
    out[o + 2u] = r.z;
    out[o + 3u] = r.w;
}
