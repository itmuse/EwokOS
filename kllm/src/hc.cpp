#include "kllm/hc.hpp"

#include <stdexcept>

#include "kllm/ops.hpp"

namespace kllm {

HcConfig HcConfig::from_meta(const GGUFSet& set) {
  HcConfig cfg;
  cfg.hc = static_cast<uint32_t>(set.meta_u64_arch("hyper_connection.count", 0));
  cfg.n_lo = static_cast<uint32_t>(set.meta_u64_arch("hyper_connection.low_rank", 0));
  cfg.n_embd = static_cast<uint32_t>(set.meta_u64_arch("embedding_length", 0));
  const MetaValue* eps = set.meta_arch("attention.layer_norm_rms_epsilon");
  if (eps && (eps->type == MetaType::FLOAT32 || eps->type == MetaType::FLOAT64)) {
    cfg.eps = static_cast<float>(eps->f);
  }
  if (cfg.hc < 2 || cfg.n_embd == 0 || cfg.n_lo == 0) {
    throw std::runtime_error("hyper-connection metadata missing or implausible");
  }
  return cfg;
}

HcMix::HcMix(const GGUFSet& set, const std::string& prefix, const HcConfig& cfg)
    : cfg_(cfg) {
  const uint64_t hc_dim = static_cast<uint64_t>(cfg.hc) * cfg.n_embd;

  norm_ = set.find(prefix + "_norm.weight");
  up_ = set.find(prefix + "_up.weight");
  if (!norm_ || !up_) {
    throw std::runtime_error("hyper-connection tensors missing for " + prefix);
  }
  if (norm_->type != GGMLType::F32 || norm_->dims[0] != hc_dim) {
    throw std::runtime_error("unexpected hyper-connection norm for " + prefix);
  }
  if (up_->dims[0] != cfg.n_lo || up_->dims[1] != hc_dim) {
    throw std::runtime_error("unexpected hyper-connection up shape for " + prefix);
  }

  down_inject_ = set.find(prefix + "_down_inject.weight");
  if (down_inject_) {
    if (down_inject_->dims[0] != hc_dim || down_inject_->dims[1] != cfg.n_lo + cfg.hc) {
      throw std::runtime_error("unexpected hyper-connection down_inject shape for " + prefix);
    }
    down_ = nullptr;
    down_type_ = down_inject_->type;
  } else {
    down_ = set.find(prefix + "_down.weight");
    if (!down_) {
      throw std::runtime_error("hyper-connection mixer has no down projection: " + prefix);
    }
    if (down_->dims[0] != hc_dim || down_->dims[1] != cfg.n_lo) {
      throw std::runtime_error("unexpected hyper-connection down shape for " + prefix);
    }
    down_type_ = down_->type;
  }
  up_type_ = up_->type;
}

void HcMix::forward(Backend& be, TensorCache& cache, const float* x, float* mixed,
                    float* inject, bool fused) const {
  const float* dev = forward_queued(be, cache, x, inject, nullptr, fused);
  be.copy_to_host_async(mixed, dev, static_cast<size_t>(cfg_.n_embd) * sizeof(float));
  be.set_sync_tag("hc forward");
  be.synchronize();
}

const float* HcMix::forward_queued(Backend& be, TensorCache& cache, const float* x, float* inject,
                                   const float** inject_dev, bool fused) const {
  const uint32_t hc = cfg_.hc;
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_lo = cfg_.n_lo;
  const uint32_t hc_dim = hc * n_embd;
  const uint32_t n_rows = down_inject_ ? n_lo + hc : n_lo;

  if (((inject != nullptr) || (inject_dev != nullptr)) != (down_inject_ != nullptr)) {
    throw std::runtime_error("inject output does not match the mixer's tensors");
  }

  Scratch& s = scratch_;
  if (s.be != &be || s.batch > 1) {
    s = Scratch{};
    s.be = &be;
  }
  if (!s.lo) {
    s.x = be.alloc(static_cast<uint64_t>(hc_dim) * sizeof(float));
    s.xn = be.alloc(static_cast<uint64_t>(hc_dim) * sizeof(float));
    s.lo = be.alloc(static_cast<uint64_t>(n_rows) * sizeof(float));
    s.gate = be.alloc(static_cast<uint64_t>(hc_dim) * sizeof(float));
  }

  const TensorInfo* dt = down_inject_ ? down_inject_ : down_;
  const float inv_hc = 1.0f / static_cast<float>(hc);

  // The whole mixer is a device chain with a single sync at the end: the only
  // reason it was 0.3 ms was four round trips, not the arithmetic. A caller that
  // already has x on the device skips the upload.
  const float* xin = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.x->data(), x, static_cast<size_t>(hc_dim) * sizeof(float));
    xin = static_cast<const float*>(s.x->data());
  }
  be.rms_norm_grouped(xin, static_cast<const float*>(cache.get(be, *norm_)),
                      static_cast<float*>(s.xn->data()), hc, n_embd, cfg_.eps, hc);
  if (!be.hc_down_post(down_type_, cache.get(be, *dt), static_cast<const float*>(s.xn->data()),
                       static_cast<float*>(s.lo->data()), n_rows, hc_dim, n_lo, inv_hc)) {
    be.matvec_device(down_type_, cache.get(be, *dt), s.xn->data(), s.lo->data(), n_rows, hc_dim);
    be.hc_lo_post(static_cast<float*>(s.lo->data()), static_cast<float*>(s.lo->data()), n_lo,
                  down_inject_ ? hc : 0, inv_hc, 1);
  }
  // x is dead once the norm has read it, so the mix writes back over it.
  if (!fused || !be.hc_up_mix(up_type_, cache.get(be, *up_), s.lo->data(),
                              static_cast<const float*>(s.xn->data()),
                              static_cast<float*>(s.x->data()), hc_dim, n_lo, hc, n_embd,
                              inv_hc)) {
    be.matvec_device(up_type_, cache.get(be, *up_), s.lo->data(), s.gate->data(), hc_dim, n_lo);
    be.hc_mix(static_cast<const float*>(s.xn->data()), static_cast<const float*>(s.gate->data()),
              static_cast<float*>(s.x->data()), hc, n_embd, inv_hc, 1, fused);
  }
  if (inject) {
    be.copy_to_host_async(inject,
                          static_cast<const uint8_t*>(s.lo->data()) + n_lo * sizeof(float),
                          static_cast<size_t>(hc) * sizeof(float));
  }
  if (inject_dev) {
    *inject_dev = static_cast<const float*>(s.lo->data()) + n_lo;
  }
  return static_cast<const float*>(s.x->data());
}

const float* HcMix::forward_queued_normed(Backend& be, TensorCache& cache, const float* xn_dev,
                                         float* inject, const float** inject_dev,
                                         bool fused) const {
  const uint32_t hc = cfg_.hc;
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_lo = cfg_.n_lo;
  const uint32_t hc_dim = hc * n_embd;
  const uint32_t n_rows = down_inject_ ? n_lo + hc : n_lo;
  if (((inject != nullptr) || (inject_dev != nullptr)) != (down_inject_ != nullptr)) {
    throw std::runtime_error("inject output does not match the mixer's tensors");
  }
  Scratch& s = scratch_;
  if (s.be != &be || s.batch > 1) {
    s = Scratch{};
    s.be = &be;
  }
  if (!s.lo) {
    s.x = be.alloc(static_cast<uint64_t>(hc_dim) * sizeof(float));
    s.lo = be.alloc(static_cast<uint64_t>(n_rows) * sizeof(float));
    s.gate = be.alloc(static_cast<uint64_t>(hc_dim) * sizeof(float));
  }
  const TensorInfo* dt = down_inject_ ? down_inject_ : down_;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  if (!be.hc_down_post(down_type_, cache.get(be, *dt), xn_dev,
                       static_cast<float*>(s.lo->data()), n_rows, hc_dim, n_lo, inv_hc)) {
    be.matvec_device(down_type_, cache.get(be, *dt), xn_dev, s.lo->data(), n_rows, hc_dim);
    be.hc_lo_post(static_cast<float*>(s.lo->data()), static_cast<float*>(s.lo->data()), n_lo,
                  down_inject_ ? hc : 0, inv_hc, 1);
  }
  if (!fused || !be.hc_up_mix(up_type_, cache.get(be, *up_), s.lo->data(), xn_dev,
                              static_cast<float*>(s.x->data()), hc_dim, n_lo, hc, n_embd,
                              inv_hc)) {
    be.matvec_device(up_type_, cache.get(be, *up_), s.lo->data(), s.gate->data(), hc_dim, n_lo);
    be.hc_mix(xn_dev, static_cast<const float*>(s.gate->data()),
              static_cast<float*>(s.x->data()), hc, n_embd, inv_hc, 1, fused);
  }
  if (inject) {
    be.copy_to_host_async(inject,
                          static_cast<const uint8_t*>(s.lo->data()) + n_lo * sizeof(float),
                          static_cast<size_t>(hc) * sizeof(float));
  }
  if (inject_dev) {
    *inject_dev = static_cast<const float*>(s.lo->data()) + n_lo;
  }
  return static_cast<const float*>(s.x->data());
}

const float* HcMix::forward_batch_normed(Backend& be, TensorCache& cache, const float* xn_dev,
                                         uint32_t n_tokens, const float** inject_dev) const {
  const uint32_t hc = cfg_.hc;
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_lo = cfg_.n_lo;
  const uint32_t hc_dim = hc * n_embd;
  const uint32_t n_rows = down_inject_ ? n_lo + hc : n_lo;

  if (n_tokens == 0 || n_tokens > 64) {
    throw std::runtime_error("hyper-connection window must be 1..64 tokens");
  }
  if ((inject_dev != nullptr) != (down_inject_ != nullptr)) {
    throw std::runtime_error("inject output does not match the mixer's tensors");
  }
  if (!be.is_device_addressable(xn_dev)) {
    throw std::runtime_error("hyper-connection window input must be on the device");
  }

  Scratch& s = scratch_;
  if (s.be != &be || s.batch < n_tokens) {
    s = Scratch{};
    s.be = &be;
    s.batch = n_tokens;
    s.x = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
    s.xn = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
    s.lo = be.alloc(static_cast<uint64_t>(n_tokens) * n_rows * sizeof(float));
    s.act = be.alloc(static_cast<uint64_t>(n_tokens) * n_lo * sizeof(float));
    s.gate = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
  }

  const TensorInfo* dt = down_inject_ ? down_inject_ : down_;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  float* lo = static_cast<float*>(s.lo->data());
  float* act = static_cast<float*>(s.act->data());
  float* gate = static_cast<float*>(s.gate->data());
  float* out = static_cast<float*>(s.x->data());

  be.matvec_batch_device_queued(down_type_, cache.get(be, *dt), xn_dev, lo, n_rows, hc_dim,
                                n_tokens);
  be.hc_lo_post(lo, act, n_lo, down_inject_ ? hc : 0, inv_hc, n_tokens);
  if (!be.hc_up_mix_batch(up_type_, cache.get(be, *up_), act, xn_dev, out, hc, n_embd, n_lo,
                          n_tokens, inv_hc)) {
    be.matvec_batch_device_queued(up_type_, cache.get(be, *up_), act, gate, hc_dim, n_lo,
                                  n_tokens);
    // The normed window is also the scratch plane the caller handed in; when it is
    // not the mixer's own xn buffer, keep the mix output in s.x as usual.
    be.hc_mix(xn_dev, gate, out, hc, n_embd, inv_hc, n_tokens);
  }

  if (inject_dev) *inject_dev = lo + n_lo;
  return out;
}

void HcMix::prepare_batch(Backend& be, uint32_t n_tokens) const {
  const uint32_t hc = cfg_.hc;
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_lo = cfg_.n_lo;
  const uint32_t hc_dim = hc * n_embd;
  const uint32_t n_rows = down_inject_ ? n_lo + hc : n_lo;
  Scratch& s = scratch_;
  if (s.be == &be && s.batch >= n_tokens) return;
  s = Scratch{};
  s.be = &be;
  s.batch = n_tokens;
  s.x = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
  s.xn = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
  s.lo = be.alloc(static_cast<uint64_t>(n_tokens) * n_rows * sizeof(float));
  s.act = be.alloc(static_cast<uint64_t>(n_tokens) * n_lo * sizeof(float));
  s.gate = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
}

const float* HcMix::forward_batch(Backend& be, TensorCache& cache, const float* x,
                                  uint32_t n_tokens, const float** inject_dev) const {
  const uint32_t hc = cfg_.hc;
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t n_lo = cfg_.n_lo;
  const uint32_t hc_dim = hc * n_embd;
  const uint32_t n_rows = down_inject_ ? n_lo + hc : n_lo;

  if (n_tokens == 0 || n_tokens > 64) {
    throw std::runtime_error("hyper-connection window must be 1..64 tokens");
  }
  if ((inject_dev != nullptr) != (down_inject_ != nullptr)) {
    throw std::runtime_error("inject output does not match the mixer's tensors");
  }
  if (!be.is_device_addressable(x)) {
    throw std::runtime_error("hyper-connection window input must be on the device");
  }

  Scratch& s = scratch_;
  if (s.be != &be || s.batch < n_tokens) {
    s = Scratch{};
    s.be = &be;
    s.batch = n_tokens;
    s.x = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
    s.xn = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
    s.lo = be.alloc(static_cast<uint64_t>(n_tokens) * n_rows * sizeof(float));
    s.act = be.alloc(static_cast<uint64_t>(n_tokens) * n_lo * sizeof(float));
    s.gate = be.alloc(static_cast<uint64_t>(n_tokens) * hc_dim * sizeof(float));
  }

  const TensorInfo* dt = down_inject_ ? down_inject_ : down_;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  float* xn = static_cast<float*>(s.xn->data());
  float* lo = static_cast<float*>(s.lo->data());
  float* act = static_cast<float*>(s.act->data());
  float* gate = static_cast<float*>(s.gate->data());
  float* out = static_cast<float*>(s.x->data());

  // Every step below covers the whole window in one dispatch: the elementwise
  // kernels are pure overhead at these sizes, so 240 dispatches per token was
  // most of the mixer's cost once the projections were batched.
  be.rms_norm_grouped(x, static_cast<const float*>(cache.get(be, *norm_)), xn, n_tokens * hc,
                      n_embd, cfg_.eps, hc);
  be.matvec_batch_device_queued(down_type_, cache.get(be, *dt), xn, lo, n_rows, hc_dim, n_tokens);
  // The low-rank activation lands in its own contiguous plane: `lo` interleaves
  // it with the inject weights, and the next projection reads [n][n_lo].
  be.hc_lo_post(lo, act, n_lo, down_inject_ ? hc : 0, inv_hc, n_tokens);
  if (!be.hc_up_mix_batch(up_type_, cache.get(be, *up_), act, xn, out, hc, n_embd, n_lo,
                          n_tokens, inv_hc)) {
    be.matvec_batch_device_queued(up_type_, cache.get(be, *up_), act, gate, hc_dim, n_lo,
                                  n_tokens);
    be.hc_mix(xn, gate, out, hc, n_embd, inv_hc, n_tokens);
  }

  if (inject_dev) *inject_dev = lo + n_lo;
  return out;
}

void hc_combine(float* res, const float* block, const float* inject, uint32_t hc,
                uint32_t n_embd, uint32_t n_tokens, uint32_t inj_stride) {
  for (uint32_t t = 0; t < n_tokens; ++t) {
    const float* b = block + static_cast<uint64_t>(t) * n_embd;
    for (uint32_t c = 0; c < hc; ++c) {
      const float w = 2.0f * sigmoid(inject[static_cast<uint64_t>(t) * inj_stride + c]);
      float* r = res + (static_cast<uint64_t>(t) * hc + c) * n_embd;
      for (uint32_t i = 0; i < n_embd; ++i) r[i] += b[i] * w;
    }
  }
}

}  // namespace kllm
