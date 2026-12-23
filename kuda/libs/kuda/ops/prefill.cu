/* Batched dense Llama prefill kernels for gfx1151:
 *   - q4k_gemm_bt / q6k_gemm_bt: quantized projection over a tile of N
 *     tokens per warp (N = 2, 4 or 16 chosen by the caller), reusing each
 *     weight load across the tile so a prompt reads the weights once.
 *   - prefill_rope_q / prefill_rope_kv: RoPE and fp16/fp32 KV row stores.
 *   - attention_prefill_gqa_h64: causal GQA attention over T query rows.
 */
#ifdef KUDACC_AMDGPU
#include "quant.h"
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 6-bit packed scale/min decode for the two sub-blocks lane p (0..3) owns,
 * from the 12 scale bytes in the 16-byte block header.  Lanes p<2 hold the
 * low-6-bit layout, lanes p>=2 the nibble/high-bit layout; both read one
 * 16-bit halfword per lane and merge with a predicated mask. */
static inline __device__ void pg_q4k_scales(uint32_t w0, uint32_t w1,
        uint32_t w2, uint32_t sh, uint32_t msk,
        float *s0, float *m0, float *s1, float *m1)
{
    uint32_t sy = w0 >> sh;
    uint32_t sz = w1 >> sh;
    uint32_t sw = w2 >> sh;
    uint32_t a0 = sy & 63u, a1 = (sy >> 8) & 63u;
    uint32_t b0 = sz & 63u, b1 = (sz >> 8) & 63u;
    uint32_t c0 = (sw & 15u) | ((sy >> 2) & 0x30u);
    uint32_t c1 = ((sw >> 8) & 15u) | ((sy >> 10) & 0x30u);
    uint32_t d0 = ((sw >> 4) & 15u) | ((sz >> 2) & 0x30u);
    uint32_t d1 = ((sw >> 12) & 15u) | ((sz >> 10) & 0x30u);
    *s0 = (float)((a0 & ~msk) | (c0 & msk));
    *m0 = (float)((b0 & ~msk) | (d0 & msk));
    *s1 = (float)((a1 & ~msk) | (c1 & msk));
    *m1 = (float)((b1 & ~msk) | (d1 & msk));
}

#define PG_Q4K_KERNEL(NAME, NT) \
__global__ void NAME(const uint8_t *W, const float *x, float *y, \
                     int N, int K, int T) \
{ \
    int warp = (blockIdx.y * blockDim.x + threadIdx.x) >> 5; \
    int row0 = warp * 2; \
    if (row0 >= N) return; \
    int row1 = (row0 + 1 < N) ? row0 + 1 : row0; \
    int has1 = (row0 + 1 < N); \
    int tt = blockIdx.x * NT; \
    int ntok = T - tt; \
    if (ntok > NT) ntok = NT; \
    if (ntok <= 0) return; \
    int lane = threadIdx.x & 31; \
    int nb = K / 256; \
    int p = lane >> 3, off = (lane & 7) * 4; \
    uint32_t sh = 16u * (uint32_t)(p & 1); \
    uint32_t msk = -(uint32_t)(p >> 1); \
    const uint8_t *rp0 = W + (size_t)row0 * nb * 144; \
    const uint8_t *rp1 = W + (size_t)row1 * nb * 144; \
    float a0[NT], a1[NT]; \
    _Pragma("unroll") \
    for (int t = 0; t < NT; t++) { a0[t] = 0.0f; a1[t] = 0.0f; } \
    for (int b = 0; b < nb; b++) { \
        const uint8_t *blk0 = rp0 + (size_t)b * 144; \
        const uint8_t *blk1 = rp1 + (size_t)b * 144; \
        uint4 hd0 = *(const uint4 *)blk0; \
        uint4 hd1 = *(const uint4 *)blk1; \
        uint32_t q0 = *(const uint32_t *)(blk0 + 16 + lane * 4); \
        uint32_t q1 = *(const uint32_t *)(blk1 + 16 + lane * 4); \
        float s00, m00, s01, m01, s10, m10, s11, m11; \
        pg_q4k_scales(hd0.y, hd0.z, hd0.w, sh, msk, &s00, &m00, &s01, &m01); \
        pg_q4k_scales(hd1.y, hd1.z, hd1.w, sh, msk, &s10, &m10, &s11, &m11); \
        float d0 = qk_h2f((uint16_t)(hd0.x & 0xffffu)); \
        float dm0 = qk_h2f((uint16_t)(hd0.x >> 16)); \
        float d1 = qk_h2f((uint16_t)(hd1.x & 0xffffu)); \
        float dm1 = qk_h2f((uint16_t)(hd1.x >> 16)); \
        float ds00 = d0 * s00, mm00 = dm0 * m00; \
        float ds01 = d0 * s01, mm01 = dm0 * m01; \
        float ds10 = d1 * s10, mm10 = dm1 * m10; \
        float ds11 = d1 * s11, mm11 = dm1 * m11; \
        float w00 = ds00 * (float)(q0 & 0xFu) - mm00; \
        float w01 = ds01 * (float)((q0 >> 4) & 0xFu) - mm01; \
        float w02 = ds00 * (float)((q0 >> 8) & 0xFu) - mm00; \
        float w03 = ds01 * (float)((q0 >> 12) & 0xFu) - mm01; \
        float w04 = ds00 * (float)((q0 >> 16) & 0xFu) - mm00; \
        float w05 = ds01 * (float)((q0 >> 20) & 0xFu) - mm01; \
        float w06 = ds00 * (float)((q0 >> 24) & 0xFu) - mm00; \
        float w07 = ds01 * (float)(q0 >> 28) - mm01; \
        float w10 = ds10 * (float)(q1 & 0xFu) - mm10; \
        float w11 = ds11 * (float)((q1 >> 4) & 0xFu) - mm11; \
        float w12 = ds10 * (float)((q1 >> 8) & 0xFu) - mm10; \
        float w13 = ds11 * (float)((q1 >> 12) & 0xFu) - mm11; \
        float w14 = ds10 * (float)((q1 >> 16) & 0xFu) - mm10; \
        float w15 = ds11 * (float)((q1 >> 20) & 0xFu) - mm11; \
        float w16 = ds10 * (float)((q1 >> 24) & 0xFu) - mm10; \
        float w17 = ds11 * (float)(q1 >> 28) - mm11; \
        _Pragma("unroll") \
        for (int t = 0; t < NT; t++) { \
            if (t < ntok) { \
                const float *_xb = x + (size_t)(tt + t) * K + b * 256 + 64 * p + off; \
                float4 A = *(const float4 *)_xb; \
                float4 C = *(const float4 *)(_xb + 32); \
                a0[t] += w00 * A.x; \
                a0[t] += w01 * C.x; \
                a0[t] += w02 * A.y; \
                a0[t] += w03 * C.y; \
                a0[t] += w04 * A.z; \
                a0[t] += w05 * C.z; \
                a0[t] += w06 * A.w; \
                a0[t] += w07 * C.w; \
                a1[t] += w10 * A.x; \
                a1[t] += w11 * C.x; \
                a1[t] += w12 * A.y; \
                a1[t] += w13 * C.y; \
                a1[t] += w14 * A.z; \
                a1[t] += w15 * C.z; \
                a1[t] += w16 * A.w; \
                a1[t] += w17 * C.w; \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (int t = 0; t < NT; t++) { \
        for (int k = 16; k > 0; k >>= 1) { \
            a0[t] += __shfl_down_sync(0xffffffffu, a0[t], k); \
            a1[t] += __shfl_down_sync(0xffffffffu, a1[t], k); \
        } \
    } \
    if (lane == 0) { \
        _Pragma("unroll") \
        for (int t = 0; t < NT; t++) { \
            if (t < ntok) { \
                y[(size_t)(tt + t) * N + row0] = a0[t]; \
                if (has1) y[(size_t)(tt + t) * N + row1] = a1[t]; \
            } \
        } \
    } \
}

PG_Q4K_KERNEL(q4k_gemm_bt2, 2)
PG_Q4K_KERNEL(q4k_gemm_bt, 4)
PG_Q4K_KERNEL(q4k_gemm_bt16, 16)

#define PG_Q6K_KERNEL(NAME, NT) \
__global__ void NAME(const uint8_t *W, const float *x, float *y, \
                     int N, int K, int T) \
{ \
    int row = (blockIdx.y * blockDim.x + threadIdx.x) >> 5; \
    if (row >= N) return; \
    int tt = blockIdx.x * NT; \
    int ntok = T - tt; \
    if (ntok > NT) ntok = NT; \
    if (ntok <= 0) return; \
    int lane = threadIdx.x & 31; \
    int c = lane >> 4; \
    int k = lane & 15; \
    int ck = k >> 3; \
    int kk = k & 7; \
    int fo = 2 * (kk >> 2); \
    int is = ck * 8 + (kk >> 1); \
    int nb = K / 256; \
    const uint8_t *rowp = W + (size_t)row * nb * 210; \
    float a[NT]; \
    _Pragma("unroll") \
    for (int t = 0; t < NT; t++) a[t] = 0.0f; \
    for (int b = 0; b < nb; b += 2) { \
        int bb = b + c; \
        if (bb >= nb) continue; \
        const uint8_t *blk = rowp + (size_t)bb * 210; \
        float d = qk_h2f(qk_rd16(blk + 208)); \
        uint64_t q64 = *(const uint64_t *)(blk + k * 8); \
        uint64_t h64 = *(const uint64_t *)(blk + 128 + ck * 32 + ((kk * 8) & 31)); \
        uint32_t q0 = (uint32_t)q64, q1 = (uint32_t)(q64 >> 32); \
        uint32_t h0 = (uint32_t)h64, h1 = (uint32_t)(h64 >> 32); \
        float s0 = d * (float)((const int8_t *)blk)[192 + is]; \
        float s1 = d * (float)((const int8_t *)blk)[196 + is]; \
        float w0 = s0 * (float)((int)((q0 & 15u) | ((int)(((h0 >> fo) & 3u) << 4))) - 32); \
        float w1 = s0 * (float)((int)(((q0 >> 8) & 15u) | ((int)(((h0 >> fo) >> 8) & 3u) << 4)) - 32); \
        float w2 = s0 * (float)((int)(((q0 >> 16) & 15u) | ((int)(((h0 >> fo) >> 16) & 3u) << 4)) - 32); \
        float w3 = s0 * (float)((int)(((q0 >> 24) & 15u) | ((int)(((h0 >> fo) >> 24) & 3u) << 4)) - 32); \
        float w4 = s0 * (float)((int)((q1 & 15u) | ((int)(((h1 >> fo) & 3u) << 4))) - 32); \
        float w5 = s0 * (float)((int)(((q1 >> 8) & 15u) | ((int)(((h1 >> fo) >> 8) & 3u) << 4)) - 32); \
        float w6 = s0 * (float)((int)(((q1 >> 16) & 15u) | ((int)(((h1 >> fo) >> 16) & 3u) << 4)) - 32); \
        float w7 = s0 * (float)((int)(((q1 >> 24) & 15u) | ((int)(((h1 >> fo) >> 24) & 3u) << 4)) - 32); \
        float w8 = s1 * (float)((int)(((q0 >> 4) & 15u) | ((int)(((h0 >> fo) >> 4) & 3u) << 4)) - 32); \
        float w9 = s1 * (float)((int)(((q0 >> 12) & 15u) | ((int)(((h0 >> fo) >> 12) & 3u) << 4)) - 32); \
        float w10 = s1 * (float)((int)(((q0 >> 20) & 15u) | ((int)(((h0 >> fo) >> 20) & 3u) << 4)) - 32); \
        float w11 = s1 * (float)((int)(((q0 >> 28) & 15u) | ((int)(((h0 >> fo) >> 28) & 3u) << 4)) - 32); \
        float w12 = s1 * (float)((int)(((q1 >> 4) & 15u) | ((int)(((h1 >> fo) >> 4) & 3u) << 4)) - 32); \
        float w13 = s1 * (float)((int)(((q1 >> 12) & 15u) | ((int)(((h1 >> fo) >> 12) & 3u) << 4)) - 32); \
        float w14 = s1 * (float)((int)(((q1 >> 20) & 15u) | ((int)(((h1 >> fo) >> 20) & 3u) << 4)) - 32); \
        float w15 = s1 * (float)((int)(((q1 >> 28) & 15u) | ((int)(((h1 >> fo) >> 28) & 3u) << 4)) - 32); \
        _Pragma("unroll") \
        for (int t = 0; t < NT; t++) { \
            if (t < ntok) { \
                const float *_xb = x + (size_t)(tt + t) * K + bb * 256 + ck * 128 + kk * 8; \
                float4 x0 = *(const float4 *)_xb; \
                float4 x1 = *(const float4 *)(_xb + 4); \
                float4 x2 = *(const float4 *)(_xb + 64); \
                float4 x3 = *(const float4 *)(_xb + 68); \
                a[t] += w0 * x0.x; \
                a[t] += w1 * x0.y; \
                a[t] += w2 * x0.z; \
                a[t] += w3 * x0.w; \
                a[t] += w4 * x1.x; \
                a[t] += w5 * x1.y; \
                a[t] += w6 * x1.z; \
                a[t] += w7 * x1.w; \
                a[t] += w8 * x2.x; \
                a[t] += w9 * x2.y; \
                a[t] += w10 * x2.z; \
                a[t] += w11 * x2.w; \
                a[t] += w12 * x3.x; \
                a[t] += w13 * x3.y; \
                a[t] += w14 * x3.z; \
                a[t] += w15 * x3.w; \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (int t = 0; t < NT; t++) { \
        for (int k2 = 16; k2 > 0; k2 >>= 1) \
            a[t] += __shfl_down_sync(0xffffffffu, a[t], k2); \
    } \
    if (lane == 0) { \
        _Pragma("unroll") \
        for (int t = 0; t < NT; t++) \
            if (t < ntok) y[(size_t)(tt + t) * N + row] = a[t]; \
    } \
}

PG_Q6K_KERNEL(q6k_gemm_bt2, 2)
PG_Q6K_KERNEL(q6k_gemm_bt, 4)
PG_Q6K_KERNEL(q6k_gemm_bt16, 16)

__global__ void prefill_copy_f32(float *dst, const float *src, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

__global__ void prefill_rope_q(const float *q, const float *ropecs,
                               int T, int pos0, int heads, int hd,
                               float base, const float *ff)
{
    int t = blockIdx.y;
    int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T || h >= heads) return;
    int lane = threadIdx.x & 31;
    int half = hd >> 1;
    if (lane >= half) return;
    float c, s;
    int pos = pos0 + t;
    if (ropecs) {
        c = ropecs[(size_t)pos * hd + lane];
        s = ropecs[(size_t)pos * hd + half + lane];
    } else {
        float freq = powf(base, -(float)(2 * lane) / (float)hd);
        if (ff) freq /= ff[lane];
        float ang = (float)pos * freq;
        c = cosf(ang); s = sinf(ang);
    }
    int qdim = heads * hd;
    float *row = (float *)q + (size_t)t * qdim + (size_t)h * hd;
    int i0 = 2 * lane, i1 = i0 + 1;
    float x0 = row[i0];
    float x1 = row[i1];
    row[i0] = x0 * c - x1 * s;
    row[i1] = x0 * s + x1 * c;
}

__global__ void prefill_rope_kv(const float *kt, const float *vt,
                                float *kcache, float *vcache,
                                const float *ropecs, int T, int pos0,
                                int kv_heads, int hd, float base, const float *ff,
                                int kv_half)
{
    int t = blockIdx.y;
    int h = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (t >= T || h >= kv_heads) return;
    int lane = threadIdx.x & 31;
    int half = hd >> 1;
    if (lane >= half) return;
    float c, s;
    int pos = pos0 + t;
    if (ropecs) {
        c = ropecs[(size_t)pos * hd + lane];
        s = ropecs[(size_t)pos * hd + half + lane];
    } else {
        float freq = powf(base, -(float)(2 * lane) / (float)hd);
        if (ff) freq /= ff[lane];
        float ang = (float)pos * freq;
        c = cosf(ang); s = sinf(ang);
    }
    int kv_dim = kv_heads * hd;
    const float *krow = kt + (size_t)t * kv_dim + (size_t)h * hd;
    const float *vrow = vt + (size_t)t * kv_dim + (size_t)h * hd;
    int i0 = 2 * lane, i1 = i0 + 1;
    float x0 = krow[i0], x1 = krow[i1];
    float r0 = x0 * c - x1 * s;
    float r1 = x0 * s + x1 * c;
    int kd = h * hd;
    int koff = (pos0 + t) * kv_dim + kd;
    qk_store_f16(kcache, koff + i0, r0, kv_half);
    qk_store_f16(kcache, koff + i1, r1, kv_half);
    qk_store_f16(vcache, koff + i0, vrow[i0], kv_half);
    qk_store_f16(vcache, koff + i1, vrow[i1], kv_half);
}

__global__ void attention_prefill_gqa_h64(const float *q, const void *Kp,
                                          const void *Vp, float *out,
                                          int T, int heads, int kv_heads,
                                          int hd, int pos0, float scale,
                                          int kv_half)
{
    (void)hd;
    int row = blockIdx.y;
    int h = blockIdx.x;
    if (row >= T || h >= heads) return;
    int pr = pos0 + row + 1;
    int lane = threadIdx.x & 31;
    int kvh = h * kv_heads / heads;
    int qdim = heads * 64;
    int kv_dim = kv_heads * 64;
    const float *qr = q + (size_t)row * qdim + h * 64;
    float q0 = qr[2 * lane], q1 = qr[2 * lane + 1];
    const float *K = (const float *)Kp;
    const __half *Kh = (const __half *)Kp;
    const float *V = (const float *)Vp;
    const __half *Vh = (const __half *)Vp;
    float m = -3.402823466e38f;
    float lsum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int p = 0; p < pr; p++) {
        size_t off = (size_t)p * kv_dim + kvh * 64 + 2 * lane;
        float k0, k1, v0, v1;
        if (kv_half) {
            float2 kk = __half22float2(*(const __half2 *)(Kh + off));
            float2 vv = __half22float2(*(const __half2 *)(Vh + off));
            k0 = kk.x; k1 = kk.y; v0 = vv.x; v1 = vv.y;
        } else {
            k0 = K[off]; k1 = K[off + 1];
            v0 = V[off]; v1 = V[off + 1];
        }
        float dot = k0 * q0 + k1 * q1;
        for (int o = 16; o > 0; o >>= 1)
            dot += __shfl_xor_sync(0xffffffffu, dot, o);
        float s = dot * scale;
        float m_new = fmaxf(m, s);
        float alpha = expf(m - m_new);
        float w = expf(s - m_new);
        lsum = lsum * alpha + w;
        acc0 = acc0 * alpha + w * v0;
        acc1 = acc1 * alpha + w * v1;
        m = m_new;
    }
    float inv = 1.0f / lsum;
    out[(size_t)row * qdim + h * 64 + 2 * lane] = acc0 * inv;
    out[(size_t)row * qdim + h * 64 + 2 * lane + 1] = acc1 * inv;
}

__global__ void q6k_row_batch16(const uint8_t *W, const int *rows, float *y,
                                int T, int K)
{
    int t = blockIdx.y;
    int b = blockIdx.x;
    int nb = K / 256;
    if (t >= T || b >= nb) return;
    int out = threadIdx.x;
    if (out >= 256) return;
    int row = rows[t];
    const uint8_t *blk = W + (((size_t)(row >> 4) * nb + b) * 16 + (row & 15)) * 210;
    float d = qk_h2f(qk_rd16(blk + 208));
    int half = out >> 7;
    int o = out & 127;
    int slot = o >> 5;
    int l = o & 31;
    int is = l >> 4;
    const uint8_t *ql = blk + half * 64;
    const uint8_t *qh = blk + 128 + half * 32;
    const int8_t *sc = (const int8_t *)(blk + 192) + half * 8;
    uint8_t byte = ql[l + (slot & 1) * 32];
    int v = (slot >> 1) ? (byte >> 4) : (byte & 15);
    v |= ((qh[l] >> (2 * slot)) & 3) << 4;
    y[(size_t)t * K + b * 256 + out] = d * (float)sc[is + 2 * slot] * (float)(v - 32);
}

#ifdef __cplusplus
}
#endif
#endif
