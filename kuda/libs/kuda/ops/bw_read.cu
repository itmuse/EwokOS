/* Read-only streaming bandwidth probe over a device buffer (uint4 loads). */
#ifdef KUDACC_AMDGPU
#ifdef __cplusplus
extern "C" {
#endif
__global__ void bw_read(const uint4 *p, long n4, int *out)
{
    long tid = (long)blockIdx.x * blockDim.x + threadIdx.x;
    long stride = (long)gridDim.x * blockDim.x;
    unsigned s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll 4
    for (long i = tid; i < n4; i += stride) {
        uint4 v = p[i];
        s0 ^= v.x; s1 ^= v.y; s2 ^= v.z; s3 ^= v.w;
    }
    unsigned s = s0 ^ s1 ^ s2 ^ s3;
    if (s == 0x12345678u && s0 == 0x9abcdef0u)
        out[0] = (int)s;
}
#ifdef __cplusplus
}
#endif
#endif
