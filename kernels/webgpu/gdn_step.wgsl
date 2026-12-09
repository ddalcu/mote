// gdn_step (kernels/gdn_step.metal): GatedDeltaNet's recurrence and output gate, one value head per workgroup of
// DK * LANES threads, in llama.cpp's tiled head order: value head t pairs with key head t % NK. Per token, with S the
// head's [key dim, value dim] state: q, k l2-normed (q also / sqrt(DK)); S *= exp(a softplus(alpha + dt)); delta =
// (v - S^T k) sigmoid(beta); S += k delta^T; o = S^T q; out = w o / rms(o) * sigmoid(z). LANES consecutive threads own
// a value dim j, each holding its share of S's column in registers across all tokens. Macros: NK, NV, DK, XS, SLOTS,
// SLOT, LANES.
// Buffers: 0 qkvz (XS floats a row), 1 ba, 2 a, 3 dt, 4 the norm weight, 5 state, 6 out, 7 the control block.

@group(0) @binding(0) var<storage, read_write> qkvz: array<f32>;
@group(0) @binding(1) var<storage, read_write> ba: array<f32>;
@group(0) @binding(2) var<storage, read_write> a: array<f32>;
@group(0) @binding(3) var<storage, read_write> dt: array<f32>;
@group(0) @binding(4) var<storage, read_write> norm_w: array<f32>;
@group(0) @binding(5) var<storage, read_write> state: array<f32>;
@group(0) @binding(6) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read_write> ctl: array<u32>;

const VECS: u32 = DK / (4u * LANES);

var<workgroup> qsh: array<vec4<f32>, DK / 4u>;
var<workgroup> ksh: array<vec4<f32>, DK / 4u>;

fn load4(o: u32) -> vec4<f32> {
    return vec4<f32>(state[o], state[o + 1u], state[o + 2u], state[o + 3u]);
}

fn store4(o: u32, v: vec4<f32>) {
    state[o] = v.x;
    state[o + 1u] = v.y;
    state[o + 2u] = v.z;
    state[o + 3u] = v.w;
}

@compute @workgroup_size(WG_X)
fn main(@builtin(workgroup_id) grp: vec3<u32>, @builtin(local_invocation_index) tid: u32) {
    let t = grp.x;
    let j = tid / LANES;
    let p = tid % LANES;
    let threads = DK * LANES;
    // The head's state for value dim j: DK floats, its VECS float4s here, slot by slot (floats, from `state`).
    let col = (t * DK + j) * DK;

    var sv: array<vec4<f32>, VECS>;
    for (var i = 0u; i < VECS; i++) {
        sv[i] = load4(col + ctl[CTL_CUR] * SLOT + 4u * (i * LANES + p));
    }

    let rows = uniform_word(tid, ctl[CTL_N]);
    for (var m = 0u; m < rows; m++) {
        let next = col + min(m, SLOTS - 1u) * SLOT;
        let row = m * XS;
        let q = row + (t % NK) * DK;
        let k = row + (NK + t % NK) * DK;
        if (tid < DK / 4u) {
            qsh[tid] = vec4<f32>(qkvz[q + 4u * tid], qkvz[q + 4u * tid + 1u], qkvz[q + 4u * tid + 2u], qkvz[q + 4u * tid + 3u]);
            ksh[tid] = vec4<f32>(qkvz[k + 4u * tid], qkvz[k + 4u * tid + 1u], qkvz[k + 4u * tid + 2u], qkvz[k + 4u * tid + 3u]);
        }
        var qj = 0.0;
        var kj = 0.0;
        if (p == 0u) {
            qj = qkvz[q + j];
            kj = qkvz[k + j];
        }
        let qq = wg_sum(tid, threads, qj * qj);
        let kk = wg_sum(tid, threads, kj * kj);
        let qs = inverseSqrt(qq + 1e-6) * inverseSqrt(f32(DK));
        let ks = inverseSqrt(kk + 1e-6);
        let beta = sigmoid(ba[m * 2u * NV + t]);
        let rate = ba[m * 2u * NV + NV + t] + dt[t];
        var sp = rate;
        if (rate <= 20.0) {
            sp = log(1.0 + exp(rate));
        }
        let decay = exp(a[t] * sp);

        var mem4 = vec4<f32>(0.0);
        for (var i = 0u; i < VECS; i++) {
            mem4 += sv[i] * ksh[i * LANES + p];
        }
        let mem = wg_lane_sum(tid, LANES, mem4.x + mem4.y + mem4.z + mem4.w);

        let v = qkvz[row + (2u * NK + t) * DK + j];
        let delta = (v - decay * ks * mem) * beta;
        let kd = ks * delta;

        var o4 = vec4<f32>(0.0);
        for (var i = 0u; i < VECS; i++) {
            let idx = i * LANES + p;
            let s = sv[i] * decay + ksh[idx] * kd;
            sv[i] = s;
            store4(next + 4u * idx, s);
            o4 += s * qsh[idx];
        }
        let o = wg_lane_sum(tid, LANES, o4.x + o4.y + o4.z + o4.w) * qs;

        var oo = 0.0;
        if (p == 0u) {
            oo = o * o;
        }
        let total = wg_sum(tid, threads, oo);
        if (p == 0u) {
            let z = qkvz[row + (2u * NK + NV + t) * DK + j];
            out[(m * NV + t) * DK + j] = norm_w[j] * o * inverseSqrt(total / f32(DK) + 1e-6) * sigmoid(z);
        }
    }
}
