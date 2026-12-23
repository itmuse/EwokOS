/* GQA decode head_dim=64 using all 32 lanes per warp (2 dims per lane). */
#ifdef KUDACC_AMDGPU
#include "quant.h"
#include <math.h>
#ifdef __cplusplus
extern "C" {
#endif

__global__ void attention_decode_gqa_h64_32(const float *q, const void *Kp,
                                            const void *Vp, float *out,
                                            int heads, int kv_heads, int hd,
                                            int plen, int maxpos, float scale,
                                            int kv_half)
{
    (void)maxpos;
    (void)hd;
    __shared__ __align__(16) float qh[64];
    __shared__ float pm[32], pl[32], pw[32];
    __shared__ float pa[32][64];
    const float *K = (const float *)Kp;
    const float *V = (const float *)Vp;
    int h = blockIdx.x;
    if (h >= heads) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarp = blockDim.x >> 5;
    int kvh = h * kv_heads / heads;
    if (tid < 64) qh[tid] = q[h * 64 + tid];
    __syncthreads();
    float q0 = qh[2 * lane], q1 = qh[2 * lane + 1];
    float m = -INFINITY, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    int first = 1;
    for (int p = wid; p < plen; p += nwarp) {
        size_t roff = ((size_t)p * kv_heads + kvh) * 64 + 2 * lane;
        float k0, k1, v0, v1;
        if (kv_half) {
            float2 kf = __half22float2(*(const __half2 *)((const __half *)K + roff));
            float2 vf = __half22float2(*(const __half2 *)((const __half *)V + roff));
            k0 = kf.x; k1 = kf.y; v0 = vf.x; v1 = vf.y;
        } else {
            float2 kf = *(const float2 *)(K + roff);
            float2 vf = *(const float2 *)(V + roff);
            k0 = kf.x; k1 = kf.y; v0 = vf.x; v1 = vf.y;
        }
        float s = k0 * q0 + k1 * q1;
        s += __shfl_xor_sync(0xffffffffu, s, 16);
        s += __shfl_xor_sync(0xffffffffu, s, 8);
        s += __shfl_xor_sync(0xffffffffu, s, 4);
        s += __shfl_xor_sync(0xffffffffu, s, 2);
        s += __shfl_xor_sync(0xffffffffu, s, 1);
        s *= scale;
        if (first) {
            m = s; l = 1.0f; a0 = v0; a1 = v1; first = 0;
        } else if (s > m) {
            float r = __expf(m - s);
            l = l * r + 1.0f;
            a0 = a0 * r + v0;
            a1 = a1 * r + v1;
            m = s;
        } else {
            float e = __expf(s - m);
            l += e;
            a0 += e * v0;
            a1 += e * v1;
        }
    }
    if (lane == 0) { pm[wid] = m; pl[wid] = l; }
    pa[wid][2 * lane] = a0;
    pa[wid][2 * lane + 1] = a1;
    __syncthreads();
    if (tid < 32) {
        float M = pm[0];
        for (int w = 1; w < nwarp; w++) M = fmaxf(M, pm[w]);
        pw[tid] = (tid < nwarp) ? __expf(pm[tid] - M) : 0.0f;
    }
    __syncthreads();
    if (tid < 64) {
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < nwarp; w++) {
            float r = pw[w];
            acc += r * pa[w][tid];
            L += r * pl[w];
        }
        out[h * 64 + tid] = acc / L;
    }
}
#ifdef __cplusplus
}
#endif
#endif
