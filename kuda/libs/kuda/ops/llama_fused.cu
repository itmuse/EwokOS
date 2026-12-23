/*
 * Fused single-layer kernels for the Llama dense decode path (gfx1151):
 *   llama_qkv_attn: RMSNorm + Q4_K Q/K + V(Q4_K/Q6_K) + GQA attention
 *   llama_back:     O residual + RMSNorm + Q4_K gate/up SwiGLU + down residual
 * Both use a grid barrier over the resident block set (padded per-block lines).
 */
#ifdef KUDACC_AMDGPU
#include "quant.h"
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

static inline __device__ void lf_scale_pair(uint32_t w0, uint32_t w1,
        uint32_t w2, int p, float *s0, float *m0, float *s1, float *m1)
{
    int sh = 8 * (2 * (p & 1));
    uint32_t ls0 = (w0 >> sh) & 63u, lm0 = (w1 >> sh) & 63u;
    uint32_t ls1 = (w0 >> (sh + 8)) & 63u, lm1 = (w1 >> (sh + 8)) & 63u;
    uint32_t b0 = (w2 >> sh) & 0xffu, bm0 = (w0 >> sh) & 0xffu;
    uint32_t bn0 = (w1 >> sh) & 0xffu;
    uint32_t hs0 = (b0 & 15u) | ((bm0 >> 6) << 4);
    uint32_t hm0 = (b0 >> 4) | ((bn0 >> 6) << 4);
    b0 = (w2 >> (sh + 8)) & 0xffu; bm0 = (w0 >> (sh + 8)) & 0xffu;
    bn0 = (w1 >> (sh + 8)) & 0xffu;
    uint32_t hs1 = (b0 & 15u) | ((bm0 >> 6) << 4);
    uint32_t hm1 = (b0 >> 4) | ((bn0 >> 6) << 4);
    uint32_t mask = -(uint32_t)(p >> 1);
    *s0 = (float)((ls0 & ~mask) | (hs0 & mask));
    *m0 = (float)((lm0 & ~mask) | (hm0 & mask));
    *s1 = (float)((ls1 & ~mask) | (hs1 & mask));
    *m1 = (float)((lm1 & ~mask) | (hm1 & mask));
}

#define LF_ACC8(acc, q, A, C, ds0, mm0, ds1, mm1) do { \
    (acc) += ((ds0) * (float)((q) & 0xFu) - (mm0)) * (A).x; \
    (acc) += ((ds1) * (float)(((q) >> 4) & 0xFu) - (mm1)) * (C).x; \
    (acc) += ((ds0) * (float)(((q) >> 8) & 0xFu) - (mm0)) * (A).y; \
    (acc) += ((ds1) * (float)(((q) >> 12) & 0xFu) - (mm1)) * (C).y; \
    (acc) += ((ds0) * (float)(((q) >> 16) & 0xFu) - (mm0)) * (A).z; \
    (acc) += ((ds1) * (float)(((q) >> 20) & 0xFu) - (mm1)) * (C).z; \
    (acc) += ((ds0) * (float)(((q) >> 24) & 0xFu) - (mm0)) * (A).w; \
    (acc) += ((ds1) * (float)((q) >> 28) - (mm1)) * (C).w; \
} while (0)

#define LF_Q4K_ROW(ACC, ROWP, NB, XEXPR) do { \
    float _acc = 0.0f; \
    const int _lane = threadIdx.x & 31; \
    const int _p = _lane >> 3; \
    const int _off = (_lane & 7) * 4; \
    for (int _b = 0; _b < (NB); ++_b) { \
        const uint8_t *_blk = (ROWP) + _b * 144; \
        uint4 _hd = *(const uint4 *)_blk; \
        float _d = qk_h2f((uint16_t)(_hd.x & 0xffffu)); \
        float _dm = qk_h2f((uint16_t)(_hd.x >> 16)); \
        uint32_t _q = *(const uint32_t *)(_blk + 16 + _lane * 4); \
        float _s0, _m0, _s1, _m1; \
        lf_scale_pair(_hd.y, _hd.z, _hd.w, _p, &_s0, &_m0, &_s1, &_m1); \
        const float *_xb = (XEXPR) + _b * 256 + 64 * _p + _off; \
        float4 _A = *(const float4 *)_xb; \
        float4 _C = *(const float4 *)(_xb + 32); \
        LF_ACC8(_acc, _q, _A, _C, _d * _s0, _dm * _m0, _d * _s1, _dm * _m1); \
    } \
    for (int _k = 16; _k > 0; _k >>= 1) \
        _acc += __shfl_down_sync(0xffffffffu, _acc, _k); \
    (ACC) = _acc; \
} while (0)

#define LF_Q4K_PAIR(A0, A1, P0, P1, NB, XEXPR) do { \
    float _a0 = 0.0f, _a1 = 0.0f; \
    const int _lane = threadIdx.x & 31; \
    const int _p = _lane >> 3; \
    const int _off = (_lane & 7) * 4; \
    for (int _b = 0; _b < (NB); ++_b) { \
        const float *_xb = (XEXPR) + _b * 256 + 64 * _p + _off; \
        float4 _A = *(const float4 *)_xb; \
        float4 _C = *(const float4 *)(_xb + 32); \
        const uint8_t *_b0 = (P0) + _b * 144; \
        uint4 _h0 = *(const uint4 *)_b0; \
        float _d0 = qk_h2f((uint16_t)(_h0.x & 0xffffu)); \
        float _dm0 = qk_h2f((uint16_t)(_h0.x >> 16)); \
        uint32_t _q0 = *(const uint32_t *)(_b0 + 16 + _lane * 4); \
        float _s00, _m00, _s01, _m01; \
        lf_scale_pair(_h0.y, _h0.z, _h0.w, _p, &_s00, &_m00, &_s01, &_m01); \
        LF_ACC8(_a0, _q0, _A, _C, _d0 * _s00, _dm0 * _m00, _d0 * _s01, _dm0 * _m01); \
        const uint8_t *_b1 = (P1) + _b * 144; \
        uint4 _h1 = *(const uint4 *)_b1; \
        float _d1 = qk_h2f((uint16_t)(_h1.x & 0xffffu)); \
        float _dm1 = qk_h2f((uint16_t)(_h1.x >> 16)); \
        uint32_t _q1 = *(const uint32_t *)(_b1 + 16 + _lane * 4); \
        float _s10, _m10, _s11, _m11; \
        lf_scale_pair(_h1.y, _h1.z, _h1.w, _p, &_s10, &_m10, &_s11, &_m11); \
        LF_ACC8(_a1, _q1, _A, _C, _d1 * _s10, _dm1 * _m10, _d1 * _s11, _dm1 * _m11); \
    } \
    for (int _k = 16; _k > 0; _k >>= 1) { \
        _a0 += __shfl_down_sync(0xffffffffu, _a0, _k); \
        _a1 += __shfl_down_sync(0xffffffffu, _a1, _k); \
    } \
    (A0) = _a0; (A1) = _a1; \
} while (0)

#define LF_Q6K_ROW(ACC, ROWP, NB, XEXPR) do { \
    float _acc = 0.0f; \
    const int _lane = threadIdx.x & 31; \
    int _c = _lane >> 4; \
    int _k = _lane & 15; \
    int _ck = _k >> 3; \
    int _kk = _k & 7; \
    int _fo = 2 * (_kk >> 2); \
    int _is = _ck * 8 + (_kk >> 1); \
    for (int _b = 0; _b < (NB); _b += 2) { \
        int _bb = _b + _c; \
        if (_bb >= (NB)) continue; \
        const uint8_t *_blk = (ROWP) + (size_t)_bb * 210; \
        float _d = qk_h2f(qk_rd16(_blk + 208)); \
        uint64_t _q64 = *(const uint64_t *)(_blk + _k * 8); \
        uint64_t _h64 = *(const uint64_t *)(_blk + 128 + _ck * 32 + ((_kk * 8) & 31)); \
        uint32_t _q0 = (uint32_t)_q64, _q1 = (uint32_t)(_q64 >> 32); \
        uint32_t _h0 = (uint32_t)_h64, _h1 = (uint32_t)(_h64 >> 32); \
        float _s0 = _d * (float)((const int8_t *)_blk)[192 + _is]; \
        float _s1 = _d * (float)((const int8_t *)_blk)[196 + _is]; \
        const float *_xb = (XEXPR) + (size_t)_bb * 256 + _ck * 128 + _kk * 8; \
        float4 _x0 = *(const float4 *)_xb; \
        float4 _x1 = *(const float4 *)(_xb + 4); \
        float4 _x2 = *(const float4 *)(_xb + 64); \
        float4 _x3 = *(const float4 *)(_xb + 68); \
        float _dl = 0.0f, _dh = 0.0f; \
        int _u; \
        _u = (int)((_q0 >> 0) & 15u) | ((int)((_h0 >> (_fo + 0)) & 3u) << 4); _dl += (float)(_u - 32) * _x0.x; \
        _u = (int)((_q0 >> 8) & 15u) | ((int)((_h0 >> (_fo + 8)) & 3u) << 4); _dl += (float)(_u - 32) * _x0.y; \
        _u = (int)((_q0 >> 16) & 15u) | ((int)((_h0 >> (_fo + 16)) & 3u) << 4); _dl += (float)(_u - 32) * _x0.z; \
        _u = (int)((_q0 >> 24) & 15u) | ((int)((_h0 >> (_fo + 24)) & 3u) << 4); _dl += (float)(_u - 32) * _x0.w; \
        _u = (int)((_q1 >> 0) & 15u) | ((int)((_h1 >> (_fo + 0)) & 3u) << 4); _dl += (float)(_u - 32) * _x1.x; \
        _u = (int)((_q1 >> 8) & 15u) | ((int)((_h1 >> (_fo + 8)) & 3u) << 4); _dl += (float)(_u - 32) * _x1.y; \
        _u = (int)((_q1 >> 16) & 15u) | ((int)((_h1 >> (_fo + 16)) & 3u) << 4); _dl += (float)(_u - 32) * _x1.z; \
        _u = (int)((_q1 >> 24) & 15u) | ((int)((_h1 >> (_fo + 24)) & 3u) << 4); _dl += (float)(_u - 32) * _x1.w; \
        _u = (int)((_q0 >> 4) & 15u) | ((int)((_h0 >> (_fo + 4)) & 3u) << 4); _dh += (float)(_u - 32) * _x2.x; \
        _u = (int)((_q0 >> 12) & 15u) | ((int)((_h0 >> (_fo + 12)) & 3u) << 4); _dh += (float)(_u - 32) * _x2.y; \
        _u = (int)((_q0 >> 20) & 15u) | ((int)((_h0 >> (_fo + 20)) & 3u) << 4); _dh += (float)(_u - 32) * _x2.z; \
        _u = (int)((_q0 >> 28) & 15u) | ((int)((_h0 >> (_fo + 28)) & 3u) << 4); _dh += (float)(_u - 32) * _x2.w; \
        _u = (int)((_q1 >> 4) & 15u) | ((int)((_h1 >> (_fo + 4)) & 3u) << 4); _dh += (float)(_u - 32) * _x3.x; \
        _u = (int)((_q1 >> 12) & 15u) | ((int)((_h1 >> (_fo + 12)) & 3u) << 4); _dh += (float)(_u - 32) * _x3.y; \
        _u = (int)((_q1 >> 20) & 15u) | ((int)((_h1 >> (_fo + 20)) & 3u) << 4); _dh += (float)(_u - 32) * _x3.z; \
        _u = (int)((_q1 >> 28) & 15u) | ((int)((_h1 >> (_fo + 28)) & 3u) << 4); _dh += (float)(_u - 32) * _x3.w; \
        _acc += _s0 * _dl + _s1 * _dh; \
    } \
    for (int _k2 = 16; _k2 > 0; _k2 >>= 1) \
        _acc += __shfl_down_sync(0xffffffffu, _acc, _k2); \
    (ACC) = _acc; \
} while (0)

__global__ void __attribute__((amdgpu_num_vgpr(64))) llama_qkv_attn(
    const uint8_t *Wq, float *q,
    const uint8_t *Wk, float *kc,
    const uint8_t *Wv, float *vc, int v_q6,
    const float *x, const float *gamma,
    float *attn, float eps, int pos0,
    float base, const float *ff,
    int *bar, int gen)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    __shared__ float qh[64];
    __shared__ float ctab[64], stab[64];
    __shared__ float pm[32], pl[32];
    __shared__ float pa[32][64];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gw = wid * gridDim.x + blockIdx.x;
    const int total_warps = nwarp * gridDim.x;

#define LF_SYNC(G) do { \
    __syncthreads(); \
    if (blockIdx.x == 0) { \
        if (tid == 0) { __threadfence(); ((volatile int *)bar)[0] = (G); } \
        for (int _i = tid; _i < (int)gridDim.x; _i += (int)blockDim.x) { \
            volatile int *_fl = (volatile int *)(bar + _i * 32); \
            while (*_fl < (G)) { } \
        } \
        __syncthreads(); \
        if (tid == 0) __threadfence(); \
        __syncthreads(); \
        for (int _i = tid; _i < (int)gridDim.x; _i += (int)blockDim.x) \
            ((volatile int *)(bar + _i * 32))[1] = (G); \
    } else if (tid == 0) { \
        __threadfence(); \
        ((volatile int *)(bar + blockIdx.x * 32))[0] = (G); \
        volatile int *_rl = (volatile int *)(bar + blockIdx.x * 32 + 1); \
        while (*_rl < (G)) { } \
        __threadfence(); \
    } \
    __syncthreads(); \
} while (0)

    {
        const float4 *x4 = (const float4 *)x;
        const float4 *g4 = (const float4 *)gamma;
        float4 *s4 = (float4 *)xs;
        float ss = 0.0f;
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nwarp; ++w) tot += red[w];
        float inv = rsqrtf(tot / 2048.0f + eps);
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = s4[j];
            float4 g = g4[j];
            s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
        if (tid < 32) {
            int jj = tid;
            float freq = powf(base, -(float)(2 * jj) / 64.0f);
            if (ff) freq /= ff[jj];
            float ang = (float)pos0 * freq;
            ctab[jj] = cosf(ang);
            stab[jj] = sinf(ang);
        }
        __syncthreads();
    }
    {
        const int P0 = 1024, P1 = 256;
        const int P2 = v_q6 ? 0 : 256;
        const int total = P0 + P1 + P2;
        const int u0 = (int)(((uint64_t)blockIdx.x * (unsigned)total) / gridDim.x);
        const int u1 = (int)(((uint64_t)(blockIdx.x + 1u) * (unsigned)total) / gridDim.x);
        for (int u = u0 + wid; u < u1; u += nwarp) {
            const uint8_t *W;
            float *Y;
            int local;
            if (u < P0) { W = Wq; Y = q; local = u; }
            else if (u < P0 + P1) { W = Wk; Y = kc + (size_t)pos0 * 512; local = u - P0; }
            else { W = Wv; Y = vc + (size_t)pos0 * 512; local = u - P0 - P1; }
            int r0 = local * 2, r1 = r0 + 1;
            const uint8_t *p0 = W + (size_t)r0 * 1152;
            const uint8_t *p1 = W + (size_t)r1 * 1152;
            float a0, a1;
            LF_Q4K_PAIR(a0, a1, p0, p1, 8, xs);
            if (lane == 0) {
                if (u < P0 + P1) {
                    int j = local & 31;
                    float c = ctab[j], s = stab[j];
                    Y[r0] = a0 * c - a1 * s;
                    Y[r1] = a0 * s + a1 * c;
                } else {
                    Y[r0] = a0;
                    Y[r1] = a1;
                }
            }
        }
        if (v_q6) {
            const int v0 = (int)(((uint64_t)blockIdx.x * 512u) / gridDim.x);
            const int v1 = (int)(((uint64_t)(blockIdx.x + 1u) * 512u) / gridDim.x);
            for (int vr = v0 + wid; vr < v1; vr += nwarp) {
                const uint8_t *rowp = Wv + (size_t)vr * 8 * 210;
                float a;
                LF_Q6K_ROW(a, rowp, 8, xs);
                if (lane == 0) vc[(size_t)pos0 * 512 + vr] = a;
            }
        }
    }
    LF_SYNC(gen);
    if (blockIdx.x < 32u) {
        int h = blockIdx.x;
        int kvh = h >> 2;
        for (int d = tid; d < 64; d += blockDim.x)
            qh[d] = q[h * 64 + d];
        __syncthreads();
        const float4 *qh4 = (const float4 *)qh;
        float4 q0 = qh4[lane < 16 ? lane : 0];
        float m = -INFINITY, l = 0.0f;
        float a0x = 0, a0y = 0, a0z = 0, a0w = 0;
        int plen = pos0 + 1;
        for (int p = wid; p < plen; p += nwarp) {
            const float4 *kp = (const float4 *)(kc + ((size_t)p * 8 + kvh) * 64);
            float4 k0 = lane < 16 ? kp[lane] : make_float4(0, 0, 0, 0);
            float s = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
            for (int o = 16; o; o >>= 1)
                s += __shfl_xor_sync(0xffffffffu, s, o);
            s *= 0.125f;
            float mn = fmaxf(m, s);
            float r = expf(m - mn), e = expf(s - mn);
            l = l * r + e;
            const float4 *vp = (const float4 *)(vc + ((size_t)p * 8 + kvh) * 64);
            float4 v0 = lane < 16 ? vp[lane] : make_float4(0, 0, 0, 0);
            a0x = a0x * r + e * v0.x; a0y = a0y * r + e * v0.y;
            a0z = a0z * r + e * v0.z; a0w = a0w * r + e * v0.w;
            m = mn;
        }
        if (lane == 0) {
            pm[wid] = m;
            pl[wid] = l;
        }
        if (lane < 16) {
            pa[wid][lane * 4 + 0] = a0x;
            pa[wid][lane * 4 + 1] = a0y;
            pa[wid][lane * 4 + 2] = a0z;
            pa[wid][lane * 4 + 3] = a0w;
        }
        __syncthreads();
        if (tid < 64) {
            float M = pm[0];
            for (int w = 1; w < nwarp; w++) M = fmaxf(M, pm[w]);
            float acc = 0.0f, L = 0.0f;
            for (int w = 0; w < nwarp; w++) {
                float r = expf(pm[w] - M);
                acc += r * pa[w][tid];
                L += r * pl[w];
            }
            attn[h * 64 + tid] = acc / L;
        }
    }
#undef LF_SYNC
}

__global__ void __attribute__((amdgpu_num_vgpr(64))) llama_back(
    const uint8_t *Wo, const float *attn, float *x,
    const float *ffn_gamma,
    const uint8_t *Wg, const uint8_t *Wu, float *h,
    const uint8_t *Wd, int down_q6, float eps,
    int *bar, int gen)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gw = wid * gridDim.x + blockIdx.x;
    const int total_warps = nwarp * gridDim.x;

#define LF_SYNC2(G) do { \
    __syncthreads(); \
    if (blockIdx.x == 0) { \
        if (tid == 0) { __threadfence(); ((volatile int *)bar)[0] = (G); } \
        for (int _i = tid; _i < (int)gridDim.x; _i += (int)blockDim.x) { \
            volatile int *_fl = (volatile int *)(bar + _i * 32); \
            while (*_fl < (G)) { } \
        } \
        __syncthreads(); \
        if (tid == 0) __threadfence(); \
        __syncthreads(); \
        for (int _i = tid; _i < (int)gridDim.x; _i += (int)blockDim.x) \
            ((volatile int *)(bar + _i * 32))[1] = (G); \
    } else if (tid == 0) { \
        __threadfence(); \
        ((volatile int *)(bar + blockIdx.x * 32))[0] = (G); \
        volatile int *_rl = (volatile int *)(bar + blockIdx.x * 32 + 1); \
        while (*_rl < (G)) { } \
        __threadfence(); \
    } \
    __syncthreads(); \
} while (0)

    {
        const int r0 = (int)(((uint64_t)blockIdx.x * 2048u) / gridDim.x);
        const int r1 = (int)(((uint64_t)(blockIdx.x + 1u) * 2048u) / gridDim.x);
        for (int row = r0 + wid; row < r1; row += nwarp) {
            const uint8_t *rowp = Wo + (size_t)row * 1152;
            float a;
            LF_Q4K_ROW(a, rowp, 8, attn);
            if (lane == 0) x[row] += a;
        }
    }
    LF_SYNC2(gen);
    {
        const float4 *x4 = (const float4 *)x;
        const float4 *g4 = (const float4 *)ffn_gamma;
        float4 *s4 = (float4 *)xs;
        float ss = 0.0f;
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nwarp; ++w) tot += red[w];
        float inv = rsqrtf(tot / 2048.0f + eps);
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = s4[j];
            float4 g = g4[j];
            s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
        __syncthreads();
    }
    {
        const int r0 = (int)(((uint64_t)blockIdx.x * 8192u) / gridDim.x);
        const int r1 = (int)(((uint64_t)(blockIdx.x + 1u) * 8192u) / gridDim.x);
        for (int row = r0 + wid; row < r1; row += nwarp) {
            const uint8_t *pg = Wg + (size_t)row * 1152;
            const uint8_t *pu = Wu + (size_t)row * 1152;
            float ag, au;
            LF_Q4K_PAIR(ag, au, pg, pu, 8, xs);
            if (lane == 0) {
                float v = ag;
                float d = 1.0f + expf(-v);
                h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
            }
        }
    }
    LF_SYNC2(gen + 1);
    {
        const int r0 = (int)(((uint64_t)blockIdx.x * 2048u) / gridDim.x);
        const int r1 = (int)(((uint64_t)(blockIdx.x + 1u) * 2048u) / gridDim.x);
        for (int row = r0 + wid; row < r1; row += nwarp) {
            if (down_q6) {
                const uint8_t *rowp = Wd + (size_t)row * 6720;
                float a;
                LF_Q6K_ROW(a, rowp, 32, h);
                if (lane == 0) x[row] += a;
            } else {
                const uint8_t *rowp = Wd + (size_t)row * 4608;
                float a;
                LF_Q4K_ROW(a, rowp, 32, h);
                if (lane == 0) x[row] += a;
            }
        }
    }
#undef LF_SYNC2
}


__global__ void llama_qkv_v(
    const uint8_t *Wq, float *q,
    const uint8_t *Wk, float *kc,
    const uint8_t *Wv, float *vc, int v_q6,
    const float *x, const float *gamma,
    float eps, int pos0, float base, const float *ff)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarp = blockDim.x >> 5;
    const int gw = wid * gridDim.x + blockIdx.x;
    const int total_warps = nwarp * gridDim.x;
    {
        const float4 *x4 = (const float4 *)x;
        const float4 *g4 = (const float4 *)gamma;
        float4 *s4 = (float4 *)xs;
        float ss = 0.0f;
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nwarp; ++w) tot += red[w];
        float inv = rsqrtf(tot / 2048.0f + eps);
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = s4[j];
            float4 g = g4[j];
            s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
        __syncthreads();
    }
    {
        const int P0 = 1024, P1 = 256;
        const int P2 = v_q6 ? 0 : 256;
        const int total = P0 + P1 + P2;
        for (int u = gw; u < total; u += total_warps) {
            const uint8_t *W;
            float *Y;
            int local;
            if (u < P0) { W = Wq; Y = q; local = u; }
            else if (u < P0 + P1) { W = Wk; Y = kc + (size_t)pos0 * 512; local = u - P0; }
            else { W = Wv; Y = vc + (size_t)pos0 * 512; local = u - P0 - P1; }
            int r0 = local * 2, r1 = r0 + 1;
            const uint8_t *p0 = W + (size_t)r0 * 1152;
            const uint8_t *p1 = W + (size_t)r1 * 1152;
            float a0, a1;
            LF_Q4K_PAIR(a0, a1, p0, p1, 8, xs);
            if (lane == 0) {
                if (u < P0 + P1) {
                    int j = local & 31;
                    float freq = powf(base, -(float)(2 * j) / 64.0f);
                    if (ff) freq /= ff[j];
                    float ang = (float)pos0 * freq;
                    float c = cosf(ang), s = sinf(ang);
                    Y[r0] = a0 * c - a1 * s;
                    Y[r1] = a0 * s + a1 * c;
                } else {
                    Y[r0] = a0;
                    Y[r1] = a1;
                }
            }
        }
        if (v_q6) {
            for (int vr = gw; vr < 512; vr += total_warps) {
                const uint8_t *rowp = Wv + (size_t)vr * 8 * 210;
                float a;
                LF_Q6K_ROW(a, rowp, 8, xs);
                if (lane == 0) vc[(size_t)pos0 * 512 + vr] = a;
            }
        }
    }
}


__global__ void __attribute__((amdgpu_num_vgpr(80))) llama_o_gate(
    const uint8_t *Wo, const float *attn, float *x,
    const float *ffn_gamma,
    const uint8_t *Wg, const uint8_t *Wu, float *h,
    float eps, int *bar, int gen)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nwarp = blockDim.x >> 5;
#define LF_SYNC3(G) do { \
    __syncthreads(); \
    if (blockIdx.x == 0) { \
        if (tid == 0) { __threadfence(); ((volatile int *)bar)[0] = (G); } \
        for (int _i = tid; _i < (int)gridDim.x; _i += (int)blockDim.x) { \
            volatile int *_fl = (volatile int *)(bar + _i * 32); \
            while (*_fl < (G)) { } \
        } \
        __syncthreads(); \
        if (tid == 0) __threadfence(); \
        __syncthreads(); \
        for (int _i = tid; _i < (int)gridDim.x; _i += (int)blockDim.x) \
            ((volatile int *)(bar + _i * 32))[1] = (G); \
    } else if (tid == 0) { \
        __threadfence(); \
        ((volatile int *)(bar + blockIdx.x * 32))[0] = (G); \
        volatile int *_rl = (volatile int *)(bar + blockIdx.x * 32 + 1); \
        while (*_rl < (G)) { } \
        __threadfence(); \
    } \
    __syncthreads(); \
} while (0)
    {
        const int gw = (int)blockIdx.x * nwarp + wid;
        const int tw = nwarp * (int)gridDim.x;
        for (int row = gw; row < 2048; row += tw) {
            const uint8_t *rowp = Wo + (size_t)row * 1152;
            float a;
            LF_Q4K_ROW(a, rowp, 8 * gridDim.y, attn);
            if (lane == 0) x[row] += a;
        }
    }
    LF_SYNC3(gen);
    {
        const float4 *x4 = (const float4 *)x;
        const float4 *g4 = (const float4 *)ffn_gamma;
        float4 *s4 = (float4 *)xs;
        float ss = 0.0f;
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = x4[j];
            s4[j] = w;
            ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
        }
        for (int o = 16; o; o >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid] = ss;
        __syncthreads();
        float tot = 0.0f;
        for (int w = 0; w < nwarp; ++w) tot += red[w];
        float inv = rsqrtf(tot / 2048.0f + eps);
        for (int j = tid; j < 512; j += blockDim.x) {
            float4 w = s4[j];
            float4 g = g4[j];
            s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                w.z * inv * g.z, w.w * inv * g.w);
        }
        __syncthreads();
    }
    {
        const int gw = (int)blockIdx.x * nwarp + wid;
        const int tw = nwarp * (int)gridDim.x;
        for (int row = gw; row < 8192; row += tw) {
            const uint8_t *pg = Wg + (size_t)row * 1152;
            const uint8_t *pu = Wu + (size_t)row * 1152;
            float ag, au;
            LF_Q4K_PAIR(ag, au, pg, pu, 8 * gridDim.y, xs);
            if (lane == 0) {
                float v = ag;
                float d = 1.0f + expf(-v);
                h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
            }
        }
    }
#undef LF_SYNC3
}


__device__ static inline float4 h64_ld4(const float *P, size_t off, int lane, int khalf)
{
    if (lane >= 16) return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (khalf) {
        const __half *hp = (const __half *)P + off + lane * 4;
        float2 a = __half22float2(*(const __half2 *)hp);
        float2 b = __half22float2(*(const __half2 *)(hp + 2));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    const float4 *fp = (const float4 *)(P + off);
    return fp[lane];
}

__global__ void attention_decode_gqa_h64(const float *q, const float *K,
                                         const float *V, float *out,
                                         int heads, int kv_heads, int hd,
                                         int plen, int maxpos, float scale,
                                         int kv_half)
{
    (void)maxpos;
    __shared__ __align__(16) float qh[64];
    __shared__ float pm[32], pl[32];
    __shared__ float pa[32][64];
    int h = blockIdx.x;
    if (h >= heads) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarp = blockDim.x >> 5;
    int kvh = h * kv_heads / heads;
    if (tid < 64) qh[tid] = q[h * 64 + tid];
    __syncthreads();
    const float4 *qh4 = (const float4 *)qh;
    float4 q0 = qh4[lane < 16 ? lane : 0];
    float m = -INFINITY, l = 0.0f;
    float a0x = 0, a0y = 0, a0z = 0, a0w = 0;
    for (int p = wid; p < plen; p += nwarp) {
        size_t roff = ((size_t)p * kv_heads + kvh) * 64;
        float4 k0 = h64_ld4(K, roff, lane, kv_half);
        float s = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
        for (int o = 16; o; o >>= 1)
            s += __shfl_xor_sync(0xffffffffu, s, o);
        s *= scale;
        float mn = fmaxf(m, s);
        float r = expf(m - mn), e = expf(s - mn);
        l = l * r + e;
        float4 v0 = h64_ld4(V, roff, lane, kv_half);
        a0x = a0x * r + e * v0.x; a0y = a0y * r + e * v0.y;
        a0z = a0z * r + e * v0.z; a0w = a0w * r + e * v0.w;
        m = mn;
    }
    if (lane == 0) { pm[wid] = m; pl[wid] = l; }
    if (lane < 16) {
        pa[wid][lane * 4 + 0] = a0x;
        pa[wid][lane * 4 + 1] = a0y;
        pa[wid][lane * 4 + 2] = a0z;
        pa[wid][lane * 4 + 3] = a0w;
    }
    __syncthreads();
    if (tid < 64) {
        float M = pm[0];
        for (int w = 1; w < nwarp; w++) M = fmaxf(M, pm[w]);
        float acc = 0.0f, L = 0.0f;
        for (int w = 0; w < nwarp; w++) {
            float r = expf(pm[w] - M);
            acc += r * pa[w][tid];
            L += r * pl[w];
        }
        out[h * 64 + tid] = acc / L;
    }
}


__global__ void q4k_qkv_rope_x(
    const uint8_t *W0, float *y0, int N0,
    const uint8_t *W1, float *y1, int N1,
    const uint8_t *W2, float *y2, int N2,
    const float *xn, int K, int pos0, float base,
    const float *ff, int hd)
{
    __shared__ float xs[2048];
    __shared__ float red[32];
    __shared__ float ctab[64], stab[64];
    (void)red;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const int nb = K >> 8;
    const int n4 = K >> 2;
    const int half = hd >> 1;
    {
        const float4 *x4 = (const float4 *)xn;
        float4 *s4 = (float4 *)xs;
        for (int j = tid; j < n4; j += blockDim.x)
            s4[j] = x4[j];
        int half_t = half > 64 ? 64 : half;
        if (tid < half_t) {
            float freq = powf(base, -(float)(2 * tid) / (float)hd);
            if (ff) freq /= ff[tid];
            float ang = (float)pos0 * freq;
            ctab[tid] = cosf(ang);
            stab[tid] = sinf(ang);
        }
        __syncthreads();
    }
    const int p = lane >> 3, off = (lane & 7) * 4;
    const int P0 = (N0 + 1) >> 1, P1 = (N1 + 1) >> 1;
    const int P2 = (N2 + 1) >> 1;
    const int total = P0 + P1 + P2;
    for (int u = (blockIdx.x * blockDim.x + tid) >> 5; u < total; u += nw) {
        const uint8_t *W; float *y; int n, r0, local;
        if (u < P0) { W = W0; y = y0; n = N0; local = u; r0 = u * 2; }
        else if (u < P0 + P1) {
            W = W1; y = y1; n = N1; local = u - P0; r0 = local * 2;
        } else {
            W = W2; y = y2; n = N2; local = u - P0 - P1; r0 = local * 2;
        }
        int r1 = r0 + 1;
        int has2 = r1 < n;
        const uint8_t *p0 = W + (size_t)r0 * nb * 144;
        const uint8_t *p1 = has2 ? W + (size_t)r1 * nb * 144 : p0;
        float a0, a1;
        LF_Q4K_PAIR(a0, a1, p0, p1, nb, xs);
        if (lane == 0) {
            if (u < P0 + P1 && has2) {
                int j = local % half;
                float c, s;
                if (half <= 64) { c = ctab[j]; s = stab[j]; }
                else {
                    float freq = powf(base, -(float)(2 * j) / (float)hd);
                    if (ff) freq /= ff[j];
                    float ang = (float)pos0 * freq;
                    c = cosf(ang); s = sinf(ang);
                }
                y[r0] = a0 * c - a1 * s;
                y[r1] = a0 * s + a1 * c;
            } else {
                y[r0] = a0;
                if (has2) y[r1] = a1;
            }
        }
    }
}

__global__ void q4k_gate_silu_x(const uint8_t *Wg, const uint8_t *Wu,
                                float *h, int N, const float *xn, int K)
{
    __shared__ float xs[2048];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int nb = K >> 8;
    const int n4 = K >> 2;
    {
        const float4 *x4 = (const float4 *)xn;
        float4 *s4 = (float4 *)xs;
        for (int j = tid; j < n4; j += blockDim.x)
            s4[j] = x4[j];
        __syncthreads();
    }
    const int nw = (gridDim.x * blockDim.x) >> 5;
    for (int row = (blockIdx.x * blockDim.x + tid) >> 5; row < N; row += nw) {
        const uint8_t *pg = Wg + (size_t)row * nb * 144;
        const uint8_t *pu = Wu + (size_t)row * nb * 144;
        float ag, au;
        LF_Q4K_PAIR(ag, au, pg, pu, nb, xs);
        if (lane == 0) {
            float v = ag;
            float d = 1.0f + expf(-v);
            h[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
        }
    }
}

#ifdef __cplusplus
}
#endif
#endif
