#include <cstdio>
#include <cmath>
#include <random>
#include <cuda_runtime.h>
#define HEADS 32
#define KV 4
#define HD 128
#define KVS 1024
#define RATIO 4
#define BUDGET 2048
// CUDA_SOURCES

extern "C" __global__ void single(const half *q, const half *kc, const half *vc, const float *qg, half *out, const Ctl *ctl,
                                  const uint *sel) {
    attend<1>(blockIdx.x, q, kc, vc, qg, out, ctl, sel);
}
#define CHECK(x)                                                                                                                      \
    do {                                                                                                                              \
        auto e = (x);                                                                                                                 \
        if (e != cudaSuccess) {                                                                                                       \
            printf("CUDA error at %d: %s\n", __LINE__, cudaGetErrorString(e));                                                        \
            exit(1);                                                                                                                  \
        }                                                                                                                             \
    } while (0)
template <typename T> T *mem(size_t n) {
    T *p;
    CHECK(cudaMallocManaged(&p, n * sizeof(T)));
    return p;
}
int main() {
    constexpr int rows = 3291, ctx = 8192, dim = HD * HEADS;
    half *q = mem<half>(rows * dim), *k = mem<half>(ctx * KVS), *v = mem<half>(ctx * KVS);
    half *out = mem<half>(rows * dim), *ref = mem<half>(rows * dim);
    float *gate = mem<float>(2 * rows * dim);
    uint *picks = mem<uint>(rows * PICKS);
    Ctl *ctl = mem<Ctl>(1);
    std::mt19937 rng(4231);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (int i = 0; i < rows * dim; i++) {
        q[i] = __float2half(normal(rng));
        gate[2 * i] = normal(rng);
        gate[2 * i + 1] = normal(rng);
    }
    for (int i = 0; i < ctx * KVS; i++) {
        k[i] = __float2half(normal(rng));
        v[i] = __float2half(normal(rng));
    }
    for (int i = 0; i < rows * PICKS; i++)
        picks[i] = (i + i / PICKS) % PICKS;
    for (int pos : {0, 1, 14, 63, 2029, 2047, 2048, 2049, 2050, 2051, 2067, 4096}) {
        for (int n : {1, 2, 3, 15, 16, 17, 35, 3291}) {
            if (n > 35 && pos > 1 && pos != 2049)
                continue;
            ctl->n = n;
            ctl->pos = pos;
            CHECK(cudaMemset(out, 0xff, n * dim * sizeof(half)));
            single<<<dim3(n, KV), 32>>>(q, k, v, gate, ref, ctl, picks);
            CHECK(cudaGetLastError());
            attn_mma<<<dim3(n, KV), 32>>>(q, k, v, gate, out, ctl, picks);
            CHECK(cudaGetLastError());
            CHECK(cudaDeviceSynchronize());
            int diff = 0;
            for (int i = 0; i < n * dim; i++)
                if (!std::isfinite(float(out[i])) || float(ref[i]) != float(out[i]))
                    diff++;
            if (diff) {
                printf("pos=%d rows=%d: %d differences\n", pos, n, diff);
                return 1;
            }
        }
        printf("pos=%d: all outputs identical\n", pos);
    }
}
