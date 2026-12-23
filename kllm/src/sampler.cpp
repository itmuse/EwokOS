#include "kllm/sampler.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kllm {

Sampler::Sampler(const SamplerConfig& cfg) : cfg_(cfg) {
  if (cfg_.temp < 0.0f) throw std::invalid_argument("temperature must not be negative");
  if (cfg_.top_p <= 0.0f || cfg_.top_p > 1.0f) {
    throw std::invalid_argument("top_p must be in (0, 1]");
  }
  if (cfg_.repeat_penalty <= 0.0f) {
    throw std::invalid_argument("repeat penalty must be positive");
  }
  if (cfg_.seed == 0) {
    std::random_device rd;
    rng_.seed((static_cast<uint64_t>(rd()) << 32) ^ rd());
  } else {
    rng_.seed(cfg_.seed);
  }
}

uint32_t Sampler::greedy(const float* logits, uint32_t n_vocab) const {
  uint32_t best = 0;
  for (uint32_t i = 1; i < n_vocab; ++i) {
    if (logits[i] > logits[best]) best = i;
  }
  return best;
}

uint32_t Sampler::sample(const float* logits, uint32_t n_vocab,
                         const std::vector<uint32_t>& history) {
  if (n_vocab == 0) throw std::invalid_argument("empty vocabulary");
  if (cfg_.temp == 0.0f) return greedy(logits, n_vocab);

  work_.assign(logits, logits + n_vocab);

  if (cfg_.repeat_penalty != 1.0f && cfg_.repeat_last_n > 0 && !history.empty()) {
    const size_t first = history.size() > cfg_.repeat_last_n
                             ? history.size() - cfg_.repeat_last_n
                             : 0;
    for (size_t i = first; i < history.size(); ++i) {
      const uint32_t t = history[i];
      if (t >= n_vocab) continue;
      work_[t] = work_[t] < 0.0f ? work_[t] * cfg_.repeat_penalty
                                 : work_[t] / cfg_.repeat_penalty;
    }
  }

  for (float& v : work_) v /= cfg_.temp;

  idx_.resize(n_vocab);
  for (uint32_t i = 0; i < n_vocab; ++i) idx_[i] = i;
  uint32_t keep = n_vocab;
  if (cfg_.top_k > 0 && cfg_.top_k < n_vocab) {
    keep = cfg_.top_k;
    std::partial_sort(idx_.begin(), idx_.begin() + keep, idx_.end(),
                      [&](uint32_t a, uint32_t b) { return work_[a] > work_[b]; });
  } else {
    std::sort(idx_.begin(), idx_.end(),
              [&](uint32_t a, uint32_t b) { return work_[a] > work_[b]; });
  }

  float max = work_[idx_[0]];
  double sum = 0.0;
  for (uint32_t i = 0; i < keep; ++i) sum += std::exp(static_cast<double>(work_[idx_[i]]) - max);

  if (cfg_.top_p < 1.0f) {
    double acc = 0.0;
    uint32_t cut = keep;
    for (uint32_t i = 0; i < keep; ++i) {
      acc += std::exp(static_cast<double>(work_[idx_[i]]) - max) / sum;
      if (acc >= cfg_.top_p) {
        cut = i + 1;
        break;
      }
    }
    keep = cut;
    sum = 0.0;
    for (uint32_t i = 0; i < keep; ++i) sum += std::exp(static_cast<double>(work_[idx_[i]]) - max);
  }

  std::uniform_real_distribution<double> u(0.0, sum);
  double r = u(rng_);
  for (uint32_t i = 0; i < keep; ++i) {
    r -= std::exp(static_cast<double>(work_[idx_[i]]) - max);
    if (r <= 0.0) return idx_[i];
  }
  return idx_[keep - 1];
}

}  // namespace kllm
