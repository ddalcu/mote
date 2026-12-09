// gdn_conv (kernels/gdn_conv.metal): GatedDeltaNet's causal depthwise conv over the q | k | v projections, in place, one
// channel per thread: tap k of a channel reads its input TAPS - 1 - k tokens back; state keeps the last TAPS - 1 inputs,
// a slot (cur) SLOT floats after another. Rows are XS floats apart. Macros: CH, TAPS, XS, SLOTS, SLOT.
// Buffers: 0 qkv (in and out), 1 the conv weights, 2 state, 3 the control block.

@group(0) @binding(0) var<storage, read_write> qkv: array<f32>;
@group(0) @binding(1) var<storage, read_write> cw: array<f32>;
@group(0) @binding(2) var<storage, read_write> state: array<f32>;
@group(0) @binding(3) var<storage, read_write> ctl: array<u32>;

@compute @workgroup_size(WG_X)
fn main(@builtin(global_invocation_id) t: vec3<u32>) {
    let c = t.x;
    if (c >= CH) {
        return;
    }
    var s: array<f32, TAPS>;
    for (var k = 0u; k < TAPS - 1u; k++) {
        s[k] = state[ctl[CTL_CUR] * SLOT + c * (TAPS - 1u) + k];
    }
    for (var m = 0u; m < ctl[CTL_N]; m++) {
        s[TAPS - 1u] = qkv[m * XS + c];
        var v = 0.0;
        for (var k = 0u; k < TAPS; k++) {
            v += cw[c * TAPS + k] * s[k];
        }
        qkv[m * XS + c] = silu(v);
        for (var k = 0u; k < TAPS - 1u; k++) {
            s[k] = s[k + 1u];
            state[min(m, SLOTS - 1u) * SLOT + c * (TAPS - 1u) + k] = s[k];
        }
    }
}
