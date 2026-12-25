enable subgroups;

fn sum4(v: vec4f, lane: u32) -> vec4f { return subgroupAdd(v); }
fn sum32(v: f32, lane: u32) -> f32 { return subgroupAdd(v); }
fn argmax32(v: f32, id: u32, lane: u32) -> vec2f {
    let mx = subgroupMax(v);
    return vec2f(mx, f32(subgroupMin(select(0xffffffffu, id, v == mx))));
}
