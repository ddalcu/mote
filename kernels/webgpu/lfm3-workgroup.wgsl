// Portable 32-lane reductions. The final barrier protects the result
// when the next attention score immediately reuses the same scratch.
var<workgroup> partial: array<vec4f, 32>;

fn sum4(v: vec4f, lane: u32) -> vec4f {
    partial[lane] = v;
    for (var step = 16u; step > 1; step >>= 1) {
        workgroupBarrier();
        if (lane < step) { partial[lane] += partial[lane+step]; }
    }
    workgroupBarrier();
    let total = partial[0] + partial[1];
    workgroupBarrier();
    return total;
}

fn sum32(v: f32, lane: u32) -> f32 { return sum4(vec4f(v,0,0,0), lane).x; }

fn argmax32(v: f32, id: u32, lane: u32) -> vec2f {
    partial[lane] = vec4f(v,f32(id),0,0);
    for (var step = 16u; step > 0; step >>= 1) {
        workgroupBarrier();
        if (lane < step) {
            let left = partial[lane];
            let right = partial[lane+step];
            if (right.x > left.x || (right.x == left.x && right.y < left.y)) {
                partial[lane] = right;
            }
        }
    }
    workgroupBarrier();
    return partial[0].xy;
}
