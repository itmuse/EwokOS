#pragma once

#include <cstdint>

namespace kllm {

// y[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]; `w` may be null.
void rms_norm(const float* x, const float* w, float* y, uint64_t n, float eps);

float silu(float v);
float sigmoid(float v);
float softplus(float v);

// In-place RoPE over the first `n_rot` values of every head, pairing value j
// with j + n_rot/2 (ggml's NeoX layout, which IMRoPE falls back to when every
// position component is the token position).
void rope_neox(float* x, uint64_t n_heads, uint64_t head_dim, uint64_t n_rot,
               float freq_base, float pos);

}  // namespace kllm
