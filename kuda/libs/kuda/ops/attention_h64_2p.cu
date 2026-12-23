/* GQA decode with head_dim=64: both half-warps evaluate two KV positions at
 * once, keeping separate online-softmax states per half and combining the
 * 2*warps partials after the loop. */
#ifdef KUDACC_AMDGPU
#ifdef __cplusplus
extern "C" {
#endif
__device__ static inline float4 h642p_ld4(const float *P, size_t off, int l16, int khalf)
{
    if (khalf) {
        const __half *hp = (const __half *)P + off + l16 * 4;
        float2 a = __half22float2(*(const __half2 *)hp);
        float2 b = __half22float2(*(const __half2 *)(hp + 2));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    return ((const float4 *)(P + off))[l16];
}

__global__ void attention_decode_gqa_h64_2p(const float *q, const float *K,
                                            const float *V, float *out,
                                            int heads, int kv_heads, int hd,
                                            int plen, int maxpos, float scale,
                                            int kv_half)
{
    (void)maxpos;
    (void)hd;
    __shared__ __align__(16) float qh[64];
    __shared__ float pm[64], pl[64];
    __shared__ float pa[64][64];
    int h = blockIdx.x;
    if (h >= heads) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int half = lane >> 4;
    int l16 = lane & 15;
    int nwarp = blockDim.x >> 5;
    int kvh = h * kv_heads / heads;
    if (tid < 64) qh[tid] = q[h * 64 + tid];
    __syncthreads();
    float4 q0 = ((const float4 *)qh)[l16];
    float m = -INFINITY, l = 0.0f;
    float a0x = 0.0f, a0y = 0.0f, a0z = 0.0f, a0w = 0.0f;
    unsigned hmask = half ? 0xffff0000u : 0x0000ffffu;
    for (int base = wid * 2; base < plen; base += nwarp * 2) {
        int p = base + half;
        if (p < plen) {
            size_t roff = ((size_t)p * kv_heads + kvh) * 64;
            float4 k0 = h642p_ld4(K, roff, l16, kv_half);
            float s = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
            s += __shfl_xor_sync(hmask, s, 8);
            s += __shfl_xor_sync(hmask, s, 4);
            s += __shfl_xor_sync(hmask, s, 2);
            s += __shfl_xor_sync(hmask, s, 1);
            s *= scale;
            float mn = fmaxf(m, s);
            float r = expf(m - mn), e = expf(s - mn);
            l = l * r + e;
            float4 v0 = h642p_ld4(V, roff, l16, kv_half);
            a0x = a0x * r + e * v0.x;
            a0y = a0y * r + e * v0.y;
            a0z = a0z * r + e * v0.z;
            a0w = a0w * r + e * v0.w;
            m = mn;
        }
    }
    int slot = wid * 2 + half;
    if (l16 == 0) {
        pm[slot] = m;
        pl[slot] = l;
    }
    pa[slot][l16 * 4 + 0] = a0x;
    pa[slot][l16 * 4 + 1] = a0y;
    pa[slot][l16 * 4 + 2] = a0z;
    pa[slot][l16 * 4 + 3] = a0w;
    __syncthreads();
    int npart = nwarp * 2;
    if (tid < 64) {
        float M = pm[0];
        for (int w = 1; w < npart; w++) M = fmaxf(M, pm[w]);
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < npart; w++) {
            float r = expf(pm[w] - M);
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
