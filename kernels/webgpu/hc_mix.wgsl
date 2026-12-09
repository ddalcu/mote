// hc_mix (kernels/hc_mix.metal): a hyper-connection's read. out[m][i] = (1 / HC) sum over the streams s of
// sigmoid(a[m] . w[s * DIM + i]) * hn[m][s * DIM + i], with w the up projection (TY, rows of K low-rank weights), a the
// low-rank activations (rows XS apart) and hn the normed streams. A thread per output i. Macros: TY, K, M, XS, HC, DIM.
// Buffers: 0 the up projection, 1 a, 2 hn, 3 out.

@group(0) @binding(0) var<storage, read_write> wbuf: array<u32>;
@group(0) @binding(1) var<storage, read_write> a: array<f32>;
@group(0) @binding(2) var<storage, read_write> hn: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(WG_X)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let i = g.x;
    if (i >= DIM) {
        return;
    }
    // acc[s * 8 + m]: the projection of stream s's row i for activation row m.
    var acc: array<f32, 64>;
    let rb = row_bytes(TY, K);
    for (var s = 0u; s < HC; s++) {
        let base = (i + s * DIM) * rb;
        for (var k = 0u; k < K; k++) {
            let wv = weight(TY, &wbuf, base, k);
            for (var m = 0u; m < M; m++) {
                acc[s * 8u + m] += wv * a[m * XS + k];
            }
        }
    }
    for (var m = 0u; m < M; m++) {
        var v = 0.0;
        for (var s = 0u; s < HC; s++) {
            v += sigmoid(acc[s * 8u + m]) * hn[(m * HC + s) * DIM + i];
        }
        out[m * DIM + i] = v / f32(HC);
    }
}
