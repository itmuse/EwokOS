#include "kllm/ops.hpp"

#include <cmath>

namespace kllm {

void rms_norm(const float* x, const float* w, float* y, uint64_t n, float eps) {
  double sum = 0.0;
  for (uint64_t i = 0; i < n; ++i) sum += static_cast<double>(x[i]) * x[i];
  const float inv = 1.0f / std::sqrt(static_cast<float>(sum / static_cast<double>(n)) + eps);
  if (w) {
    for (uint64_t i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
  } else {
    for (uint64_t i = 0; i < n; ++i) y[i] = x[i] * inv;
  }
}

float silu(float v) { return v / (1.0f + std::exp(-v)); }

float sigmoid(float v) { return 1.0f / (1.0f + std::exp(-v)); }

float softplus(float v) { return std::log1pf(std::exp(v)); }

void rope_neox(float* x, uint64_t n_heads, uint64_t head_dim, uint64_t n_rot,
               float freq_base, float pos) {
  const uint64_t half = n_rot / 2;
  const float theta_scale = std::pow(freq_base, -2.0f / static_cast<float>(n_rot));
  float theta = 1.0f;
  for (uint64_t j = 0; j < half; ++j) {
    const float c = std::cos(theta * pos);
    const float s = std::sin(theta * pos);
    for (uint64_t h = 0; h < n_heads; ++h) {
      float* v = x + h * head_dim;
      const float x0 = v[j];
      const float x1 = v[j + half];
      v[j] = x0 * c - x1 * s;
      v[j + half] = x0 * s + x1 * c;
    }
    theta *= theta_scale;
  }
}

}  // namespace kllm
