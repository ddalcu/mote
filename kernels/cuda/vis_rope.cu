// Per-patch QKV -> [3, HEADS, patches, HD]. The two halves of each Q/K head
// rotate together, using row and column coordinates in 2 x 2 merge order.
#include "cuda/common.cuh"

struct Grid { uint rows, gw; };

extern "C" __global__ void vis_rope(const half *qkv, half *out, Grid grid) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
    if (pair >= 3 * HEADS * HD / 2) return;
    const int head = pair / (HD / 2), i = pair % (HD / 2);
    const half *in = qkv + (m * 3 * HEADS + head) * HD + i;
    half *dst = out + (head * grid.rows + m) * HD + i;
    if (head >= 2 * HEADS) {
        dst[0] = in[0];
        dst[HD / 2] = in[HD / 2];
        return;
    }
    const int block = m / 4, bw = grid.gw / 2;
    const int pos = i < HD / 4 ? block / bw * 2 + m % 4 / 2 : block % bw * 2 + m % 2;
    const float angle = pos * powf(10000.0f, -4.0f * (i % (HD / 4)) / HD);
    float s, c;
    sincosf(angle, &s, &c);
    const float a = in[0], b = in[HD / 2];
    dst[0] = __float2half_rn(a * c - b * s);
    dst[HD / 2] = __float2half_rn(b * c + a * s);
}
