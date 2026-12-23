#pragma once

#include <cstdint>
#include <random>
#include <vector>

namespace kllm {

struct SamplerConfig {
  // 0 picks the argmax; anything else divides the logits first.
  float temp = 1.0f;
  // 0 keeps every token; otherwise only the top_k survive.
  uint32_t top_k = 0;
  // 1 keeps everything; otherwise the smallest set whose mass reaches top_p.
  float top_p = 1.0f;
  // 1 disables it; above 1 divides the logit of a token seen in the window.
  float repeat_penalty = 1.0f;
  uint32_t repeat_last_n = 64;
  // 0 seeds from the system random device.
  uint64_t seed = 0;
};

class Sampler {
 public:
  explicit Sampler(const SamplerConfig& cfg);

  // Picks one token from `logits`. `history` is the tail of the sequence, used
  // by the repeat penalty.
  uint32_t sample(const float* logits, uint32_t n_vocab,
                  const std::vector<uint32_t>& history);

  uint32_t greedy(const float* logits, uint32_t n_vocab) const;

 private:
  SamplerConfig cfg_;
  std::mt19937_64 rng_;
  std::vector<float> work_;
  std::vector<uint32_t> idx_;
};

}  // namespace kllm
