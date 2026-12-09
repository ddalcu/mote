// out[m, row] = act(x[m] . w[row]) for the row family's linears (kernels/matvec.metal, semantics identical; here one
// thread per output row, so each weight is decoded once and multiplies every activation row it serves).
//
// Macros (the web matvec always passes all of them; unused ones are inert):
//   TY, K, N           weight type, weights per row, output rows
//   M                  activation rows of x (what `MR` means on a plain weight)
//   MR                 activation rows one instance takes: M, or 1 for a bank (PICKS > 0)
//   XS, OS             floats between activation rows of x and between rows of out
//   ACT                0 none; 1 hyper-connection low-rank: silu(v / HC) on rows below LOW, else 2 sigmoid(v / HC);
//                      2 out *= silu(gate); 3 out *= the pick's weight; 8 GatedDeltaNet's causal conv on rows below CH
//   PICKS, XDIV        an MoE bank: instance z = token * PICKS + pick, its weights are expert pick[z].id, its
//                      activation row is z / XDIV
//   PAIR               w is a SwiGLU's gate; buffer 3 is its up projection: out = silu(gate) * up
//   CH, TAPS, SLOTS, SLOT   the conv (ACT 8): channels, taps, state slots and floats a slot
//
// Buffers: 0 the weights (common.wgsl), 1 x, 2 out, 3 the gate / up weights / conv weights, 4 the picks / conv state,
// 5 the control block. Buffers 3 and 4 hold f32 as bits where they are f32.

@group(0) @binding(0) var<storage, read_write> wbuf: array<u32>;
@group(0) @binding(1) var<storage, read_write> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<storage, read_write> b3: array<u32>;
@group(0) @binding(4) var<storage, read_write> b4: array<u32>;
@group(0) @binding(5) var<storage, read_write> ctl: array<u32>;

@compute @workgroup_size(WG_X)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let row = g.x;
    let z = g.z;
    if (row >= N) {
        return;
    }
    let rb = row_bytes(TY, K);
    // The weight row (of the expert, for a bank) and the activation row (for a bank: z / XDIV).
    var base = row * rb;
    var xo = 0u;
    if (PICKS > 0u) {
        base = (b4[2u * z] * N + row) * rb;
        xo = (z / XDIV) * XS;
    }
    var acc: array<f32, 8>;
    var up: array<f32, 8>;
    for (var e = 0u; e < K; e++) {
        let wv = weight(TY, &wbuf, base, e);
        for (var m = 0u; m < MR; m++) {
            acc[m] += wv * x[xo + m * XS + e];
        }
        if (PAIR != 0u) {
            let uv = weight(TY, &b3, base, e);
            for (var m = 0u; m < MR; m++) {
                up[m] += uv * x[xo + m * XS + e];
            }
        }
    }

    if (ACT == 8u && row < CH) {
        // The conv walks the rows in order: each sees the state the rows before it left.
        var s: array<f32, 8>;
        for (var k = 0u; k < TAPS - 1u; k++) {
            s[k] = bitcast<f32>(b4[ctl[CTL_CUR] * SLOT + row * (TAPS - 1u) + k]);
        }
        for (var m = 0u; m < MR; m++) {
            if (m >= ctl[CTL_N]) {
                break;
            }
            s[TAPS - 1u] = acc[m];
            var v = 0.0;
            for (var k = 0u; k < TAPS; k++) {
                v += bitcast<f32>(b3[row * TAPS + k]) * s[k];
            }
            out[m * OS + row] = silu(v);
            for (var k = 0u; k < TAPS - 1u; k++) {
                s[k] = s[k + 1u];
                b4[min(m, SLOTS - 1u) * SLOT + row * (TAPS - 1u) + k] = bitcast<u32>(s[k]);
            }
        }
        return;
    }

    for (var m = 0u; m < MR; m++) {
        let at = (z * MR + m) * OS + row;
        var v = acc[m];
        if (PAIR != 0u) {
            v = silu(v) * up[m];
        } else if (ACT == 1u) {
            v = select(2.0 * sigmoid(v / f32(HC)), silu(v / f32(HC)), row < LOW);
        } else if (ACT == 2u) {
            v *= silu(bitcast<f32>(b3[at]));
        } else if (ACT == 3u) {
            v *= bitcast<f32>(b4[2u * z + 1u]);
        }
        out[at] = v;
    }
}
