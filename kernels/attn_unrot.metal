// The attention output where the values are cached rotated (KVTQ_V): one head of one row per threadgroup of HD threads,
// H/sqrt(HD) of it, then times sigmoid(the head's gate), the second half of its `qg` row: the gate is per dim, so it
// only applies once the rotation is undone. Macros: HEADS, HD, OUT_HALF.
#include "model.h"
#include "tq.h"

#if OUT_HALF
typedef half out_t;
#else
typedef float out_t;
#endif

kernel void attn_unrot(device out_t *y [[buffer(0)]], const device float *qg [[buffer(1)]],
                       const device Ctl *ctl [[buffer(2)]], uint3 group [[threadgroup_position_in_grid]],
                       uint d [[thread_index_in_threadgroup]]) {
    if (group.y >= ctl->n) return;
    const size_t head = size_t(group.y) * HEADS + group.x;
    threadgroup float vec[HD];
    vec[d] = y[head * HD + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tq_hadamard(vec, d, HD);
    y[head * HD + d] = out_t(vec[d] * sigmoid(qg[(head * 2 + 1) * HD + d]));
}
