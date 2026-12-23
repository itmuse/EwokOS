/*
 * llama_forward - one persistent launch for all 16 Llama-3.2-1B Q4_K_M layers.
 * Grid must be 40 blocks x 1024 threads (one block per SM, 1280 warps).
 * Layer descriptors come from a device table built by DenseEngine::prepare().
 */
#ifdef KUDACC_AMDGPU
#include "quant.h"
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LP_GRID 40
#define LP_BLOCK 768
#define LP_NWARP 960
#define LP_WARPS 24
#define LP_STRIDE 16
#define LP_LAYER0 16

static inline __device__ void lp_q4k_scale_pair(uint32_t w0, uint32_t w1,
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

#define LP_ACC8(acc, q, A, C, ds0, mm0, ds1, mm1) do { \
    (acc) += ((ds0) * (float)((q) & 0xFu) - (mm0)) * (A).x; \
    (acc) += ((ds1) * (float)(((q) >> 4) & 0xFu) - (mm1)) * (C).x; \
    (acc) += ((ds0) * (float)(((q) >> 8) & 0xFu) - (mm0)) * (A).y; \
    (acc) += ((ds1) * (float)(((q) >> 12) & 0xFu) - (mm1)) * (C).y; \
    (acc) += ((ds0) * (float)(((q) >> 16) & 0xFu) - (mm0)) * (A).z; \
    (acc) += ((ds1) * (float)(((q) >> 20) & 0xFu) - (mm1)) * (C).z; \
    (acc) += ((ds0) * (float)(((q) >> 24) & 0xFu) - (mm0)) * (A).w; \
    (acc) += ((ds1) * (float)((q) >> 28) - (mm1)) * (C).w; \
} while (0)

/* Single Q4_K row dot; XEXPR is xs (shared) or a global float pointer. */
#define LP_Q4K_ROW(ACC, ROWP, NB, XEXPR) do { \
    float _acc = 0.0f; \
    _Pragma("clang loop unroll(disable)") \
    for (int _b = 0; _b < (NB); ++_b) { \
        const uint8_t *_blk = (ROWP) + _b * 144; \
        uint4 _hd = *(const uint4 *)_blk; \
        float _d = qk_h2f((uint16_t)(_hd.x & 0xffffu)); \
        float _dm = qk_h2f((uint16_t)(_hd.x >> 16)); \
        uint32_t _q = *(const uint32_t *)(_blk + 16 + lp_lane * 4); \
        float _s0, _m0, _s1, _m1; \
        lp_q4k_scale_pair(_hd.y, _hd.z, _hd.w, lp_p, &_s0, &_m0, &_s1, &_m1); \
        const float *_xb = (XEXPR) + _b * 256 + 64 * lp_p + lp_off; \
        float4 _A = *(const float4 *)_xb; \
        float4 _C = *(const float4 *)(_xb + 32); \
        LP_ACC8(_acc, _q, _A, _C, _d * _s0, _dm * _m0, _d * _s1, _dm * _m1); \
    } \
    for (int _k = 16; _k > 0; _k >>= 1) \
        _acc += __shfl_down_sync(0xffffffffu, _acc, _k); \
    (ACC) = _acc; \
} while (0)

/* Two Q4_K rows per warp sharing the activation loads. */
#define LP_Q4K_PAIR(A0, A1, P0, P1, NB, XEXPR) do { \
    float _a0 = 0.0f, _a1 = 0.0f; \
    _Pragma("clang loop unroll(disable)") \
    for (int _b = 0; _b < (NB); ++_b) { \
        const float *_xb = (XEXPR) + _b * 256 + 64 * lp_p + lp_off; \
        float4 _A = *(const float4 *)_xb; \
        float4 _C = *(const float4 *)(_xb + 32); \
        const uint8_t *_b0 = (P0) + _b * 144; \
        uint4 _h0 = *(const uint4 *)_b0; \
        float _d0 = qk_h2f((uint16_t)(_h0.x & 0xffffu)); \
        float _dm0 = qk_h2f((uint16_t)(_h0.x >> 16)); \
        uint32_t _q0 = *(const uint32_t *)(_b0 + 16 + lp_lane * 4); \
        float _s00, _m00, _s01, _m01; \
        lp_q4k_scale_pair(_h0.y, _h0.z, _h0.w, lp_p, &_s00, &_m00, &_s01, &_m01); \
        LP_ACC8(_a0, _q0, _A, _C, _d0 * _s00, _dm0 * _m00, _d0 * _s01, _dm0 * _m01); \
        const uint8_t *_b1 = (P1) + _b * 144; \
        uint4 _h1 = *(const uint4 *)_b1; \
        float _d1 = qk_h2f((uint16_t)(_h1.x & 0xffffu)); \
        float _dm1 = qk_h2f((uint16_t)(_h1.x >> 16)); \
        uint32_t _q1 = *(const uint32_t *)(_b1 + 16 + lp_lane * 4); \
        float _s10, _m10, _s11, _m11; \
        lp_q4k_scale_pair(_h1.y, _h1.z, _h1.w, lp_p, &_s10, &_m10, &_s11, &_m11); \
        LP_ACC8(_a1, _q1, _A, _C, _d1 * _s10, _dm1 * _m10, _d1 * _s11, _dm1 * _m11); \
    } \
    for (int _k = 16; _k > 0; _k >>= 1) { \
        _a0 += __shfl_down_sync(0xffffffffu, _a0, _k); \
        _a1 += __shfl_down_sync(0xffffffffu, _a1, _k); \
    } \
    (A0) = _a0; (A1) = _a1; \
} while (0)

/* Single Q6_K row dot (same lane mapping as q6k_gemv_v2). */
#define LP_Q6K_ROW(ACC, ROWP, NB, XEXPR) do { \
    float _acc = 0.0f; \
    int _c = lp_lane >> 4; \
    int _k = lp_lane & 15; \
    int _ck = _k >> 3; \
    int _kk = _k & 7; \
    int _fo = 2 * (_kk >> 2); \
    int _is = _ck * 8 + (_kk >> 1); \
    _Pragma("clang loop unroll(disable)") \
    for (int _b = 0; _b < (NB); _b += 2) { \
        int _bb = _b + _c; \
        if (_bb >= (NB)) continue; \
        const uint8_t *_blk = (ROWP) + (size_t)_bb * 210; \
        float _d = qk_h2f(qk_rd16(_blk + 208)); \
        uint64_t _q = *(const uint64_t *)(_blk + _k * 8); \
        uint64_t _h = *(const uint64_t *)(_blk + 128 + _ck * 32 + ((_kk * 8) & 31)); \
        float _s0 = _d * (float)((const int8_t *)_blk)[192 + _is]; \
        float _s1 = _d * (float)((const int8_t *)_blk)[196 + _is]; \
        const float *_xb = (XEXPR) + (size_t)_bb * 256 + _ck * 128 + _kk * 8; \
        float4 _x0 = *(const float4 *)_xb; \
        float4 _x1 = *(const float4 *)(_xb + 4); \
        float4 _x2 = *(const float4 *)(_xb + 64); \
        float4 _x3 = *(const float4 *)(_xb + 68); \
        float _dl = 0.0f, _dh = 0.0f; \
        int _u; \
        _u = (int)((_q >> 0) & 0xF) | ((int)((_h >> (_fo + 0)) & 3) << 4); _dl += (float)(_u - 32) * _x0.x; \
        _u = (int)((_q >> 8) & 0xF) | ((int)((_h >> (_fo + 8)) & 3) << 4); _dl += (float)(_u - 32) * _x0.y; \
        _u = (int)((_q >> 16) & 0xF) | ((int)((_h >> (_fo + 16)) & 3) << 4); _dl += (float)(_u - 32) * _x0.z; \
        _u = (int)((_q >> 24) & 0xF) | ((int)((_h >> (_fo + 24)) & 3) << 4); _dl += (float)(_u - 32) * _x0.w; \
        _u = (int)((_q >> 32) & 0xF) | ((int)((_h >> (_fo + 32)) & 3) << 4); _dl += (float)(_u - 32) * _x1.x; \
        _u = (int)((_q >> 40) & 0xF) | ((int)((_h >> (_fo + 40)) & 3) << 4); _dl += (float)(_u - 32) * _x1.y; \
        _u = (int)((_q >> 48) & 0xF) | ((int)((_h >> (_fo + 48)) & 3) << 4); _dl += (float)(_u - 32) * _x1.z; \
        _u = (int)((_q >> 56) & 0xF) | ((int)((_h >> (_fo + 56)) & 3) << 4); _dl += (float)(_u - 32) * _x1.w; \
        _u = (int)((_q >> 4) & 0xF) | ((int)((_h >> (_fo + 4)) & 3) << 4); _dh += (float)(_u - 32) * _x2.x; \
        _u = (int)((_q >> 12) & 0xF) | ((int)((_h >> (_fo + 12)) & 3) << 4); _dh += (float)(_u - 32) * _x2.y; \
        _u = (int)((_q >> 20) & 0xF) | ((int)((_h >> (_fo + 20)) & 3) << 4); _dh += (float)(_u - 32) * _x2.z; \
        _u = (int)((_q >> 28) & 0xF) | ((int)((_h >> (_fo + 28)) & 3) << 4); _dh += (float)(_u - 32) * _x2.w; \
        _u = (int)((_q >> 36) & 0xF) | ((int)((_h >> (_fo + 36)) & 3) << 4); _dh += (float)(_u - 32) * _x3.x; \
        _u = (int)((_q >> 44) & 0xF) | ((int)((_h >> (_fo + 44)) & 3) << 4); _dh += (float)(_u - 32) * _x3.y; \
        _u = (int)((_q >> 52) & 0xF) | ((int)((_h >> (_fo + 52)) & 3) << 4); _dh += (float)(_u - 32) * _x3.z; \
        _u = (int)((_q >> 60) & 0xF) | ((int)((_h >> (_fo + 60)) & 3) << 4); _dh += (float)(_u - 32) * _x3.w; \
        _acc += _s0 * _dl + _s1 * _dh; \
    } \
    for (int _k2 = 16; _k2 > 0; _k2 >>= 1) \
        _acc += __shfl_down_sync(0xffffffffu, _acc, _k2); \
    (ACC) = _acc; \
} while (0)

__global__ void __attribute__((amdgpu_num_vgpr(80))) llama_forward(const uint64_t *D, int pos0, float eps,
                              float rope_base, int gen0)
{
    __shared__ float xs[2048];
    __shared__ float red[LP_WARPS];
    const volatile uint64_t *VD = D;
    const int tid = threadIdx.x;
    const int lp_lane = tid & 31;
    const int wid = tid >> 5;
    const int lp_p = lp_lane >> 3;
    const int lp_off = (lp_lane & 7) * 4;
    const int gw = wid * LP_GRID + blockIdx.x;
    int bgen = gen0;
    int *bar = (int *)(uintptr_t)VD[5];
    const int n4 = 512;

#define LP_SYNC() do { \
    __syncthreads(); \
    ++bgen; \
    if (blockIdx.x == 0) { \
        if (tid == 0) { \
            __threadfence(); \
            ((volatile int *)bar)[0] = bgen; \
        } \
        if (tid < LP_GRID) { \
            volatile int *_fl = (volatile int *)(bar + tid * 32); \
            while (*_fl < bgen) { } \
        } \
        __syncthreads(); \
        if (tid == 0) __threadfence(); \
        __syncthreads(); \
        if (tid < LP_GRID) \
            ((volatile int *)(bar + tid * 32))[1] = bgen; \
    } else if (tid == 0) { \
        __threadfence(); \
        ((volatile int *)(bar + blockIdx.x * 32))[0] = bgen; \
        volatile int *_rl = (volatile int *)(bar + blockIdx.x * 32 + 1); \
        while (*_rl < bgen) { } \
        __threadfence(); \
    } \
    __syncthreads(); \
} while (0)

    for (int il = 0; il < 16; ++il) {
        const uint64_t *L = (const uint64_t *)VD + LP_LAYER0 + il * LP_STRIDE;
        {
            const float4 *x4 = (const float4 *)(uintptr_t)VD[0];
            const float4 *g4 = (const float4 *)(uintptr_t)L[0];
            float4 *s4 = (float4 *)xs;
            float ss = 0.0f;
            for (int j = tid; j < n4; j += LP_BLOCK) {
                float4 w = x4[j];
                s4[j] = w;
                ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
            }
            for (int o = 16; o; o >>= 1)
                ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lp_lane == 0) red[wid] = ss;
            __syncthreads();
            float tot = 0.0f;
            for (int w = 0; w < LP_WARPS; ++w) tot += red[w];
            float inv = rsqrtf(tot / 2048.0f + eps);
            for (int j = tid; j < n4; j += LP_BLOCK) {
                float4 w = s4[j];
                float4 g = g4[j];
                s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                    w.z * inv * g.z, w.w * inv * g.w);
            }
            __syncthreads();
        }
        {
            float *q = (float *)(uintptr_t)VD[1];
            float *kc = (float *)(uintptr_t)L[9];
            float *vc = (float *)(uintptr_t)L[10];
            const uint8_t *wq = (const uint8_t *)(uintptr_t)L[1];
            const uint8_t *wk = (const uint8_t *)(uintptr_t)L[2];
            const uint8_t *wv = (const uint8_t *)(uintptr_t)L[3];
            const float *ff = (const float *)(uintptr_t)VD[4];
            const uint64_t flags = L[11];
            for (int t = gw; t < 1280; t += LP_NWARP) {
                const uint8_t *W;
                float *Y;
                int local;
                if (t < 1024) { W = wq; Y = q; local = t; }
                else { W = wk; Y = kc + (size_t)pos0 * 512; local = t - 1024; }
                int r0 = local * 2, r1 = r0 + 1;
                const uint8_t *p0 = W + (size_t)r0 * 8 * 144;
                const uint8_t *p1 = W + (size_t)r1 * 8 * 144;
                float a0, a1;
                LP_Q4K_PAIR(a0, a1, p0, p1, 8, xs);
                if (lp_lane == 0) {
                    int j = local & 31;
                    float freq = powf(rope_base, -(float)(2 * j) / 64.0f);
                    if (ff) freq /= ff[j];
                    float ang = (float)pos0 * freq;
                    float c = cosf(ang), s = sinf(ang);
                    Y[r0] = a0 * c - a1 * s;
                    Y[r1] = a0 * s + a1 * c;
                }
            }
            for (int vr = gw; vr < 512; vr += LP_NWARP) {
                if (flags & 1u) {
                    const uint8_t *rowp = wv + (size_t)vr * 8 * 144;
                    float a;
                    LP_Q4K_ROW(a, rowp, 8, xs);
                    if (lp_lane == 0) vc[(size_t)pos0 * 512 + vr] = a;
                } else {
                    const uint8_t *rowp = wv + (size_t)vr * 8 * 210;
                    float a;
                    LP_Q6K_ROW(a, rowp, 8, xs);
                    if (lp_lane == 0) vc[(size_t)pos0 * 512 + vr] = a;
                }
            }
        }
        LP_SYNC();
        {
            if (gw < 32) {
                const float *q = (const float *)(uintptr_t)VD[1];
                const float *kc = (const float *)(uintptr_t)L[9];
                const float *vc = (const float *)(uintptr_t)L[10];
                float *attn = (float *)(uintptr_t)VD[2];
                int head = gw;
                int kvh = head / 4;
                float q0 = q[head * 64 + 2 * lp_lane];
                float q1 = q[head * 64 + 2 * lp_lane + 1];
                float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
                int plen = pos0 + 1;
                for (int pp = 0; pp < plen; ++pp) {
                    size_t koff = ((size_t)pp * 8 + kvh) * 64 + 2 * lp_lane;
                    float k0 = kc[koff], k1 = kc[koff + 1];
                    float dot = q0 * k0 + q1 * k1;
                    for (int o = 16; o; o >>= 1)
                        dot += __shfl_xor_sync(0xffffffffu, dot, o);
                    float sc = dot * 0.125f;
                    float mn = m > sc ? m : sc;
                    float r = expf(m - mn);
                    float e = expf(sc - mn);
                    l = l * r + e;
                    a0 = a0 * r + e * vc[koff];
                    a1 = a1 * r + e * vc[koff + 1];
                    m = mn;
                }
                float invl = 1.0f / l;
                attn[head * 64 + 2 * lp_lane] = a0 * invl;
                attn[head * 64 + 2 * lp_lane + 1] = a1 * invl;
            }
        }
        LP_SYNC();
        {
            const uint8_t *wo = (const uint8_t *)(uintptr_t)L[4];
            float *x = (float *)(uintptr_t)VD[0];
            const float *attn = (const float *)(uintptr_t)VD[2];
            for (int row = gw; row < 2048; row += LP_NWARP) {
                const uint8_t *rowp = wo + (size_t)row * 8 * 144;
                float a;
                LP_Q4K_ROW(a, rowp, 8, attn);
                if (lp_lane == 0) x[row] += a;
            }
        }
        LP_SYNC();
        {
            const float4 *x4 = (const float4 *)(uintptr_t)VD[0];
            const float4 *g4 = (const float4 *)(uintptr_t)L[5];
            float4 *s4 = (float4 *)xs;
            float ss = 0.0f;
            for (int j = tid; j < n4; j += LP_BLOCK) {
                float4 w = x4[j];
                s4[j] = w;
                ss += w.x * w.x + w.y * w.y + w.z * w.z + w.w * w.w;
            }
            for (int o = 16; o; o >>= 1)
                ss += __shfl_down_sync(0xffffffffu, ss, o);
            if (lp_lane == 0) red[wid] = ss;
            __syncthreads();
            float tot = 0.0f;
            for (int w = 0; w < LP_WARPS; ++w) tot += red[w];
            float inv = rsqrtf(tot / 2048.0f + eps);
            for (int j = tid; j < n4; j += LP_BLOCK) {
                float4 w = s4[j];
                float4 g = g4[j];
                s4[j] = make_float4(w.x * inv * g.x, w.y * inv * g.y,
                                    w.z * inv * g.z, w.w * inv * g.w);
            }
            __syncthreads();
        }
        {
            const uint8_t *wg = (const uint8_t *)(uintptr_t)L[6];
            const uint8_t *wu = (const uint8_t *)(uintptr_t)L[7];
            float *hh = (float *)(uintptr_t)VD[3];
            for (int row = gw; row < 8192; row += LP_NWARP) {
                const uint8_t *pg = wg + (size_t)row * 8 * 144;
                const uint8_t *pu = wu + (size_t)row * 8 * 144;
                float ag, au;
                LP_Q4K_PAIR(ag, au, pg, pu, 8, xs);
                if (lp_lane == 0) {
                    float v = ag;
                    float d = 1.0f + expf(-v);
                    hh[row] = (d == INFINITY ? v * 0.0f : v / d) * au;
                }
            }
        }
        LP_SYNC();
        {
            const uint8_t *wd = (const uint8_t *)(uintptr_t)L[8];
            float *x = (float *)(uintptr_t)VD[0];
            const float *hh = (const float *)(uintptr_t)VD[3];
            const uint64_t flags = L[11];
            for (int row = gw; row < 2048; row += LP_NWARP) {
                if (flags & 2u) {
                    const uint8_t *rowp = wd + (size_t)row * 32 * 144;
                    float a;
                    LP_Q4K_ROW(a, rowp, 32, hh);
                    if (lp_lane == 0) x[row] += a;
                } else {
                    const uint8_t *rowp = wd + (size_t)row * 32 * 210;
                    float a;
                    LP_Q6K_ROW(a, rowp, 32, hh);
                    if (lp_lane == 0) x[row] += a;
                }
            }
        }
        LP_SYNC();
    }
#undef LP_SYNC
}

#ifdef __cplusplus
}
#endif
#endif
