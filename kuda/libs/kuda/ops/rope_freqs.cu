/*
 * rope_freqs.cu - interleaved and NeoX rotary embedding with optional
 * rope_freqs scaling table (kllm dense path).  One thread per (row, pair).
 */
#ifdef KUDA_SIM
#include "kuda_sim_shim.h"
#endif
#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

__global__ void rope_freqs(float *x, int rows, int cols, int pos, float base,
                           const float *ff)
{
    int half = cols / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half)
        return;
    int row = idx / half;
    int j = idx % half;
    float freq = powf(base, -(float)(2 * j) / (float)cols);
    if (ff)
        freq /= ff[j];
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = sinf(ang);
    float *p = x + (size_t)row * cols + 2 * j;
    float x0 = p[0];
    float x1 = p[1];
    p[0] = x0 * c - x1 * s;
    p[1] = x0 * s + x1 * c;
}

__global__ void rope_neox_freqs(float *x, int rows, int cols, int n_rot, int pos,
                                float base, const float *ff)
{
    int half = n_rot / 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * half)
        return;
    int row = idx / half;
    int j = idx % half;
    float freq = powf(base, -(float)(2 * j) / (float)n_rot);
    if (ff)
        freq /= ff[j];
    float ang = (float)pos * freq;
    float c = cosf(ang);
    float s = sinf(ang);
    float *p = x + (size_t)row * cols;
    float x0 = p[j];
    float x1 = p[j + half];
    p[j] = x0 * c - x1 * s;
    p[j + half] = x0 * s + x1 * c;
}

#ifdef __cplusplus
}
#endif
