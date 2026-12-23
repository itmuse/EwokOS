#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/prefetch.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

// The per-layer embedding path: an n-gram hash picks a few rows out of a huge
// table, a gated projection mixes them into the wide residual, and a dilated
// depthwise convolution carries the n-gram context forward.
struct PleConfig {
  uint32_t n_embd = 0;           // embedding_length
  uint32_t hc = 0;               // hyper_connection.count
  uint32_t head_dim = 0;         // embedding_length_per_layer_input
  uint32_t ngram_size = 0;       // ple.ngram_size
  uint32_t heads_per_ngram = 0;  // ple.heads_per_ngram
  uint32_t conv_kernel = 0;      // ple.conv_kernel
  uint32_t eos_token_id = 0;
  uint32_t image_token_id = 0;
  float eps = 1e-6f;
  std::vector<uint64_t> multipliers;   // [ngram_size]
  std::vector<uint64_t> head_offsets;  // [n_heads]
  std::vector<uint64_t> head_vocab;    // [n_heads]
  std::vector<uint32_t> layers;        // ple.layers

  uint32_t n_heads() const { return (ngram_size - 1) * heads_per_ngram; }
  uint32_t hc_dim() const { return hc * n_embd; }
  // Convolution history columns: (kernel - 1) * dilation.
  uint32_t hist() const { return (conv_kernel - 1) * ngram_size; }
  bool is_ple(uint32_t layer) const;

  static PleConfig from_meta(const GGUFSet& set);
};

// Fills ctx[0..ngram_size) from the token history: ctx[0] is the token itself,
// ctx[s] the token s positions back. An EOS in the window, or a missing
// predecessor, cuts the context and reads as EOS from there on; the token's own
// EOS does not cut its context.
void ple_context(const PleConfig& cfg, const int32_t* hist, uint32_t* ctx);

// The table rows for one token: n_heads indices, bigram heads first.
void ple_rows(const PleConfig& cfg, const uint32_t* ctx, uint32_t* rows);

struct PleState {
  // [hc_dim][hist], oldest column first, like llama.cpp's recurrent cache row.
  std::vector<float> conv;
  // The device mirror is authoritative until sync_to_host().
  std::unique_ptr<Buffer> conv_dev;
  Backend* be = nullptr;
  void reset(const PleConfig& cfg);
  void sync_to_host();
};

class PleLayer {
 public:
  PleLayer(const GGUFSet& set, const WeightStore& store, uint32_t layer,
           const PleConfig& cfg);
  ~PleLayer();
  PleLayer(const PleLayer&) = delete;
  PleLayer& operator=(const PleLayer&) = delete;

  const PleConfig& config() const { return cfg_; }
  uint32_t layer() const { return layer_; }
  GGMLType key_type() const { return key_type_; }
  GGMLType value_type() const { return value_type_; }
  // Bytes of one table row.
  uint64_t row_bytes() const { return row_bytes_; }

  // `rows` holds n_heads table row indices. `hidden` is the hc-stream residual,
  // updated in place with the gated value and the convolution output.
  void forward(Backend& be, TensorCache& cache, Prefetcher& pre, const uint32_t* rows,
               float* hidden, PleState& st) const;
  void forward_batch(Backend& be, TensorCache& cache, Prefetcher& pre, const uint32_t* rows,
                     float* hidden, uint32_t n_tokens, PleState& st) const;
  bool forward_device(Backend& be, TensorCache& cache, Prefetcher& pre, const uint32_t* rows,
                      float* hidden, PleState& st) const;
  // Uploads the n-gram table to device memory when the backend and free memory
  // allow it, so the per-token row gather runs on the device.
  bool prepare_table_device(Backend& be) const;
  bool forward_batch_device(Backend& be, TensorCache& cache, Prefetcher& pre,
                            const uint32_t* rows, float* hidden, uint32_t n_tokens,
                            PleState& st) const;

 private:
  struct Scratch {
    const Backend* be = nullptr;
    std::unique_ptr<Buffer> key;
    std::unique_ptr<Buffer> value;
    std::unique_ptr<Buffer> dx;
    // the three grouped norms run on the device: their input and output planes
    std::unique_ptr<Buffer> nx;
    std::unique_ptr<Buffer> ny;
    std::unique_ptr<Buffer> batch_x;
    std::unique_ptr<Buffer> batch_key;
    std::unique_ptr<Buffer> batch_value;
    std::unique_ptr<Buffer> batch_nx;
    std::unique_ptr<Buffer> batch_ny;
    std::unique_ptr<Buffer> batch_gated;
    std::unique_ptr<Buffer> gated;
    std::unique_ptr<Buffer> normalized;
    std::unique_ptr<Buffer> conv_weights;
  };

  Scratch& scratch(Backend& be) const;
  void prepare_device_state(Backend& be, PleState& st) const;
  void forward_device_projected(Backend& be, TensorCache& cache, const float* key,
                                const float* value, float* hidden, PleState& st) const;
  void fetch_embedding(Prefetcher& pre, const uint32_t* rows, float* emb) const;
  void forward_projected(Backend& be, TensorCache& cache, const float* key,
                         const float* value, float* hidden, PleState& st) const;

  mutable std::vector<std::unique_ptr<Buffer>> table_dev_;
  mutable const Backend* table_be_ = nullptr;
  mutable bool table_tried_ = false;
  mutable uint64_t chunk_bytes_ = 0;

  PleConfig cfg_;
  uint32_t layer_ = 0;
  const WeightStore* store_;
  const TensorInfo* table_ = nullptr;
  const TensorInfo* key_ = nullptr;
  const TensorInfo* value_ = nullptr;
  GGMLType key_type_ = GGMLType::F32;
  GGMLType value_type_ = GGMLType::F32;
  uint64_t row_bytes_ = 0;

  const TensorInfo* norm_key_ = nullptr;
  const TensorInfo* norm_query_ = nullptr;
  const TensorInfo* norm_conv_ = nullptr;
  std::vector<float> conv1d_;  // [hc_dim][conv_kernel]

  mutable Scratch scratch_;
  mutable uint8_t* rowbuf_ = nullptr;
};

}  // namespace kllm
