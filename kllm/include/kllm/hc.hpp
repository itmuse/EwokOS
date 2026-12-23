#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

// The wide residual carries `hc` parallel streams of `n_embd` instead of one
// normalised stream; a mixer collapses them for the block and hands back one
// scatter weight per stream for the combine step.
struct HcConfig {
  uint32_t hc = 0;
  uint32_t n_embd = 0;
  uint32_t n_lo = 0;
  float eps = 1e-6f;

  static HcConfig from_meta(const GGUFSet& set);
};

// One hyper-connection mixer: `hc_*_norm`, `hc_*_down[_inject]` and `hc_*_up`.
class HcMix {
 public:
  // `prefix` is the tensor stem, e.g. "blk.3.hc_attn" or "output_hc".
  HcMix(const GGUFSet& set, const std::string& prefix, const HcConfig& cfg);

  const HcConfig& config() const { return cfg_; }
  bool has_inject() const { return down_inject_ != nullptr; }
  const TensorInfo* norm_tensor() const { return norm_; }
  GGMLType down_type() const { return down_type_; }
  GGMLType up_type() const { return up_type_; }

  // x holds hc streams of n_embd floats. Writes the mixed stream [n_embd] and,
  // when the mixer has one, the inject weights [hc]. `inject` must be null
  // exactly when has_inject() is false.
  void forward(Backend& be, TensorCache& cache, const float* x, float* mixed,
               float* inject, bool fused = true) const;

  // Queues the same chain but leaves the mixed stream on the device and does
  // not wait, so the caller can keep encoding into the same command buffer. The
  // inject weights come back on the host at the next synchronize() when
  // `inject` is given, and stay on the device when `inject_dev` is. Both
  // returned pointers stay valid for as long as the backend lives.
  const float* forward_queued(Backend& be, TensorCache& cache, const float* x, float* inject,
                              const float** inject_dev = nullptr, bool fused = true) const;

  // Same chain when the caller already has the RMS-normalized residual on the
  // device (for instance from a fused combine+norm kernel).
  const float* forward_queued_normed(Backend& be, TensorCache& cache, const float* xn_dev,
                                     float* inject, const float** inject_dev = nullptr,
                                     bool fused = true) const;

  // The same chain over a window of n_tokens tokens. x is [n_tokens][hc*n_embd]
  // on the device and the mixed streams come back as [n_tokens][n_embd] on the
  // device. The two projections read their weights once for the whole window;
  // the norm, the low-rank activation and the mix stay per token, because they
  // are elementwise and sit between the two projections.
  //
  // `inject_dev` receives the device base of the inject weights. Token t's are
  // at inject_dev + t * (n_lo + hc) rather than at t * hc, because they share
  // the low-rank buffer with the projection's own output; the returned pointer
  // stays valid for as long as the backend lives.
  const float* forward_batch(Backend& be, TensorCache& cache, const float* x, uint32_t n_tokens,
                             const float** inject_dev = nullptr) const;
  // Same batch chain when the caller already has the RMS-normalized residual
  // window on the device (from a fused combine+norm kernel).
  const float* forward_batch_normed(Backend& be, TensorCache& cache, const float* xn_dev,
                                    uint32_t n_tokens, const float** inject_dev = nullptr) const;
  void prepare_batch(Backend& be, uint32_t n_tokens) const;

 private:
  struct Scratch {
    const Backend* be = nullptr;
    uint32_t batch = 0;  // tokens the buffers below were sized for
    std::unique_ptr<Buffer> x;
    std::unique_ptr<Buffer> xn;
    std::unique_ptr<Buffer> lo;
    std::unique_ptr<Buffer> act;
    std::unique_ptr<Buffer> gate;
  };

  HcConfig cfg_;
  const TensorInfo* norm_ = nullptr;
  const TensorInfo* down_inject_ = nullptr;
  const TensorInfo* down_ = nullptr;
  const TensorInfo* up_ = nullptr;
  GGMLType down_type_ = GGMLType::F32;
  GGMLType up_type_ = GGMLType::F32;

  mutable Scratch scratch_;
};

// res[(t * hc + s) * n_embd + i] += block[t * n_embd + i] * 2 * sigmoid(inject[t * inj_stride + s]).
void hc_combine(float* res, const float* block, const float* inject, uint32_t hc,
                uint32_t n_embd, uint32_t n_tokens, uint32_t inj_stride);

}  // namespace kllm
