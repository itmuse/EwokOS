#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/hc.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

// One row of `token_embd.weight` per token. The table is resident, so this is
// a dequantise of n_embd elements, not a disk read.
class TokenEmbedding {
 public:
  TokenEmbedding(const GGUFSet& set, const WeightStore& store);

  uint32_t n_embd() const { return n_embd_; }
  uint32_t n_vocab() const { return n_vocab_; }
  GGMLType type() const { return type_; }
  uint64_t row_bytes() const { return row_bytes_; }

  // out[n_embd] for `token`.
  void lookup(uint32_t token, float* out) const;
  // Same, from an already-loaded copy of token_embd.weight when available.
  void lookup_preloaded(uint32_t token, const void* preloaded, float* out) const;

 private:
  const void* data_ = nullptr;
  const WeightStore* store_ = nullptr;
  const TensorInfo* tensor_ = nullptr;
  mutable std::vector<uint8_t> row_buf_;
  uint32_t n_embd_ = 0;
  uint32_t n_vocab_ = 0;
  GGMLType type_ = GGMLType::F32;
  uint64_t row_bytes_ = 0;
};

// The head: the final hyper-connection mixer doubles as the output norm, then
// `output.weight` projects to the vocabulary.
class OutputHead {
 public:
  OutputHead(const GGUFSet& set, const HcConfig& hc);

  uint32_t n_vocab() const { return n_vocab_; }
  uint32_t n_embd() const { return n_embd_; }
  GGMLType out_type() const { return out_type_; }
  const HcMix& mix() const { return mix_; }

  // `res_hc` holds hc streams of n_embd floats; logits gets n_vocab floats.
  void forward(Backend& be, TensorCache& cache, const float* res_hc, float* logits) const;

  // The same for n_tokens residuals in a row: `res_hc` holds n_tokens blocks of
  // hc * n_embd floats and logits n_tokens blocks of n_vocab. The output
  // projection is read once for the whole batch.
  void forward_batch(Backend& be, TensorCache& cache, const float* res_hc, uint32_t n_tokens,
                     float* logits) const;

 private:
  struct Scratch {
    const Backend* be = nullptr;
    uint32_t n_tokens = 0;
    std::unique_ptr<Buffer> mixed, logits;
  };

  HcMix mix_;
  const TensorInfo* out_ = nullptr;
  uint32_t n_embd_ = 0;
  uint32_t n_vocab_ = 0;
  uint32_t hc_ = 0;
  GGMLType out_type_ = GGMLType::F32;
  mutable Scratch scratch_;
};

}  // namespace kllm
