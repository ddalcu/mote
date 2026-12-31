// One lower triangular recurrence per 16 tokens and value head. Q and K
// are already normalized by gdn_prep, including Q's 1/sqrt(DK).
#include "cuda/model.cuh"
#include "cuda/mma.cuh"
struct __align__(16) DeltaPacket {
    half solve[16][16], read[16][16];
    float pre[16], post[16];
};
static_assert(sizeof(DeltaPacket) == 1152);
__device__ __forceinline__ uint hword(const half *x) {
    return *(const uint *)x;
}
__device__ __forceinline__ uint hpair(float x, float y) {
    __half2 a = __floats2half2_rn(x, y);
    return *(const uint *)&a;
}
