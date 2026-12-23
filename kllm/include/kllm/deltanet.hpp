#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

struct DeltaNetConfig {
  uint32_t d_inner = 0;      // ssm.inner_size
  uint32_t d_state = 0;      // ssm.state_size, and both head dimensions
  uint32_t n_group = 0;      // ssm.group_count, the q/k heads
  uint32_t dt_rank = 0;      // ssm.time_step_rank, the v heads
  uint32_t conv_kernel = 0;  // ssm.conv_kernel
  float eps = 1e-6f;

  uint32_t n_k_heads() const { return n_group; }
  uint32_t n_v_heads() const { return dt_rank; }
  uint32_t head_dim() const { return d_state; }
  uint32_t n_z() const { return d_state * dt_rank; }
  uint32_t conv_channels() const { return d_state * n_group * 2 + d_state * dt_rank; }
  uint64_t state_floats() const {
    return static_cast<uint64_t>(d_state) * d_state * dt_rank;
  }

  static DeltaNetConfig from_meta(const GGUFSet& set);
};

// What one linear-attention layer carries between tokens: the causal
// convolution window and the per-head delta-rule state.
struct DeltaNetState {
  // [conv_channels][conv_kernel - 1], oldest column first, laid out exactly like
  // llama.cpp's recurrent cache row.
  std::vector<float> conv;
  // [n_v_heads][d_state][d_state] row-major: entry [h][i * d_state + j] is S[i][j].
  std::vector<float> ssm;
  // Device mirrors, uploaded the first time a device backend runs this layer.
  // The host vectors stay the source of truth so a backend swap loses nothing.
  std::unique_ptr<Buffer> conv_dev;
  std::unique_ptr<Buffer> ssm_dev;
  Backend* be = nullptr;
  bool need_zero = false;

  void reset(const DeltaNetConfig& cfg);
  void prepare_device(Backend& be, const DeltaNetConfig& cfg);
  // Pulls the device mirrors back into the host vectors.
  void sync_to_host();
};

// One gated DeltaNet layer: qkvz and beta/alpha projections, depthwise causal
// convolution, delta-rule recurrence, gated RMSNorm and the output projection.
class DeltaNetLayer {
 public:
  DeltaNetLayer(const GGUFSet& set, uint32_t layer, const DeltaNetConfig& cfg);

  const DeltaNetConfig& config() const { return cfg_; }
  uint32_t n_embd() const { return n_embd_; }
  GGMLType qkvz_type() const { return qkvz_type_; }
  GGMLType ba_type() const { return ba_type_; }
  GGMLType out_type() const { return out_type_; }

  // x: [n_embd]; out: [n_embd]. Advances `st` by one token. A null `out` leaves
  // the result on the device and does not wait, so a caller that keeps the
  // residual there can chain straight on; the returned pointer is the device
  // stream either way.
  const float* forward(Backend& be, TensorCache& cache, const float* x, float* out,
                       DeltaNetState& st) const;

  // The same layer over a window of n_tokens tokens. x is [n_tokens][n_embd] on
  // the device and the result is [n_tokens][n_embd] on the device; out, if given,
  // receives the whole window on the host. The three projections read their
  // weights once for the window, which is where the time goes; the convolution
  // and the delta-rule recurrence still advance one token at a time, because
  // the state is what carries across them.
  const float* forward_batch(Backend& be, TensorCache& cache, const float* x, uint32_t n_tokens,
                             float* out, DeltaNetState& st) const;
  void prepare_batch(Backend& be, uint32_t n_tokens) const;

 private:
  struct Scratch {
    const Backend* be = nullptr;
    uint32_t batch = 0;  // tokens the buffers below were sized for
    std::unique_ptr<Buffer> x;
    std::unique_ptr<Buffer> qkvz;
    std::unique_ptr<Buffer> ba;
    std::unique_ptr<Buffer> conv_out;
    std::unique_ptr<Buffer> normed;
    std::unique_ptr<Buffer> out;
  };

  DeltaNetConfig cfg_;
  uint32_t n_embd_ = 0;

  const TensorInfo* qkvz_ = nullptr;
  const TensorInfo* ba_ = nullptr;
  const TensorInfo* out_ = nullptr;
  const TensorInfo* conv1d_ = nullptr;  // [conv_channels][conv_kernel]
  const TensorInfo* dt_bias_ = nullptr;  // [n_v_heads]
  const TensorInfo* a_ = nullptr;        // [n_v_heads], already -exp(A_log)
  const TensorInfo* norm_ = nullptr;     // [d_state]
  GGMLType qkvz_type_ = GGMLType::F32;
  GGMLType ba_type_ = GGMLType::F32;
  GGMLType out_type_ = GGMLType::F32;

  mutable Scratch scratch_;
};

}  // namespace kllm
