#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#define NK 16
#define NV 32
#define DK 128
#define CH ((2 * NK + NV) * DK)
// CUDA_SOURCES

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
double err(const float *ref, const float *got, size_t count) {
    double d = 0, f = 0;
    for (size_t i = 0; i < count; i++) {
        const double diff = ref[i] - got[i];
        d += diff * diff;
        f += double(ref[i]) * ref[i];
    }
    double r = sqrt(d / f);
    if (!std::isfinite(r) || r > 0.01) {
        printf("FAIL normalized RMS: %.6g\n", r);
        exit(2);
    }
    return r;
}
int main() {
    constexpr int rows = 3233, ss = NV * DK * DK;
    half *gin = mem<half>(rows * CH);
    float *gb = mem<float>(rows * 2 * NV), *ref = mem<float>(ss), *got = mem<float>(ss);
    float *out0 = mem<float>(rows * NV * DK), *out1 = mem<float>(rows * NV * DK), *k0 = mem<float>(ss), *k1 = mem<float>(ss);
    Ctl *ctl = mem<Ctl>(1);
    DeltaPacket *packets = mem<DeltaPacket>(((rows + 15) / 16) * NV);
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (int m = 0; m < rows; m++) {
        for (int h = 0; h < NV; h++) {
            gb[m * 2 * NV + h] = h % 4 == 0 ? 0.f : h % 4 == 1 ? -.001f : h % 4 == 2 ? -.25f : -3.f * std::abs(normal(rng));
            gb[m * 2 * NV + NV + h] = 1.f / (1.f + expf(-normal(rng)));
        }
        for (int h = 0; h < CH / DK; h++) {
            float tmp[DK], ssq = 0;
            for (float &x : tmp) {
                x = normal(rng);
                ssq += x * x;
            }
            float scale = h < 2 * NK ? 1.f / sqrtf(ssq * (h < NK ? DK : 1)) : 1.f;
            for (int j = 0; j < DK; j++)
                gin[m * CH + h * DK + j] = __float2half(scale * tmp[j]);
        }
    }
    for (int n : {1, 15, 16, 17, 31, 32, 63, 64, 65, 127, 128, 129, 257, 1024, 3233}) {
        for (int i = 0; i < ss; i++) {
            ref[i] = got[i] = normal(rng) * .125f;
            k0[i] = k1[i] = NAN;
        }
        ctl->n = n;
        ctl->keep = n > 64 ? (n - 1) / 64 * 64 : n;
        gdn_scan<<<dim3(DK / 32, NV), 256>>>(gin, gb, ref, out0, ctl, k0);
        CHECK(cudaGetLastError());
        gdn_packet<<<dim3(NV, (n + 15) / 16), 128>>>(gin, gb, packets, ctl);
        CHECK(cudaGetLastError());
        gdn_apply<<<dim3(DK / 32, NV), 128>>>(gin, packets, got, out1, ctl, k1);
        CHECK(cudaGetLastError());
        CHECK(cudaDeviceSynchronize());
        printf("rows %4d, normalized RMS differences: output %.6g state %.6g mark %.6g\n", n, err(out0, out1, n * NV * DK),
               err(ref, got, ss), ctl->keep < n ? err(k0, k1, ss) : 0.);
    }
}
