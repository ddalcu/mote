// rows (kernels/rows.metal): out[m, c * K + e] = element e of row m of the weights, for c < COPIES. A thread per decode
// unit u of row m, the unit's elements one after another. IDS: an id with the high bit set is an image's token, whose
// row the host has put in `out`. Macros: TY, K, COPIES, IDS.
// Buffers: 0 the weights (the rows as the host staged them), 1 out (f32), 2 the control block.

@group(0) @binding(0) var<storage, read_write> wbuf: array<u32>;
@group(0) @binding(1) var<storage, read_write> out: array<f32>;
@group(0) @binding(2) var<storage, read_write> ctl: array<u32>;

// Weights per decode unit (quants.zig GgmlType.unitElems; a float type's unit is 4).
fn unit_elems() -> u32 {
    switch TY {
        case 0u, 1u, 30u: { return 4u; }
        case 12u, 13u: { return 64u; }
        case 10u, 11u, 14u: { return 128u; }
        default: { return 32u; }
    }
}

@compute @workgroup_size(WG_X)
fn main(@builtin(global_invocation_id) t: vec3<u32>) {
    let unit = unit_elems();
    let u = t.x;
    let m = t.y;
    if (u >= K / unit) {
        return;
    }
    if (IDS != 0u && (ctl[CTL_IDS + m] >> 31u) != 0u) {
        return;
    }
    let rb = m * row_bytes(TY, K);
    for (var i = 0u; i < unit; i++) {
        let e = u * unit + i;
        let v = weight(TY, &wbuf, rb, e);
        for (var c = 0u; c < COPIES; c++) {
            out[m * COPIES * K + c * K + e] = v;
        }
    }
}
