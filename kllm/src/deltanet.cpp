#include "kllm/deltanet.hpp"

#include <cmath>
#include <stdexcept>
#include <string>
#include <cstdio>

#include "kllm/ops.hpp"

namespace kllm {

DeltaNetConfig DeltaNetConfig::from_meta(const GGUFSet& set) {
  DeltaNetConfig cfg;
  cfg.d_inner = static_cast<uint32_t>(set.meta_u64_arch("ssm.inner_size", 0));
  cfg.d_state = static_cast<uint32_t>(set.meta_u64_arch("ssm.state_size", 0));
  cfg.n_group = static_cast<uint32_t>(set.meta_u64_arch("ssm.group_count", 0));
  cfg.dt_rank = static_cast<uint32_t>(set.meta_u64_arch("ssm.time_step_rank", 0));
  cfg.conv_kernel = static_cast<uint32_t>(set.meta_u64_arch("ssm.conv_kernel", 0));
  const MetaValue* eps = set.meta_arch("attention.layer_norm_rms_epsilon");
  if (eps && (eps->type == MetaType::FLOAT32 || eps->type == MetaType::FLOAT64)) {
    cfg.eps = static_cast<float>(eps->f);
  }
  if (cfg.d_inner == 0 || cfg.d_state == 0 || cfg.n_group == 0 || cfg.dt_rank == 0 ||
      cfg.conv_kernel < 2 || cfg.d_state * cfg.dt_rank != cfg.d_inner) {
    throw std::runtime_error("DeltaNet metadata missing or inconsistent");
  }
  return cfg;
}

void DeltaNetState::reset(const DeltaNetConfig& cfg) {
  const size_t conv_n = static_cast<size_t>(cfg.conv_kernel - 1) * cfg.conv_channels();
  const size_t ssm_n = cfg.state_floats();
  std::vector<float>().swap(conv);
  std::vector<float>().swap(ssm);
  if (be && conv_dev && ssm_dev && conv_dev->size() == conv_n * sizeof(float) &&
      ssm_dev->size() == ssm_n * sizeof(float)) {
    need_zero = true;
    return;
  }
  conv_dev.reset();
  ssm_dev.reset();
  be = nullptr;
  need_zero = false;
}

void DeltaNetState::prepare_device(Backend& be, const DeltaNetConfig& cfg) {
  if (be.kind() == DeviceKind::Cpu) return;
  const size_t conv_n = static_cast<size_t>(cfg.conv_kernel - 1) * cfg.conv_channels();
  const size_t ssm_n = cfg.state_floats();
  if (&be == this->be && conv_dev && ssm_dev && conv_dev->size() == conv_n * sizeof(float) &&
      ssm_dev->size() == ssm_n * sizeof(float)) {
    return;
  }
  std::vector<float>().swap(conv);
  std::vector<float>().swap(ssm);
  conv_dev = be.alloc(conv_n * sizeof(float));
  ssm_dev = be.alloc(ssm_n * sizeof(float));
  be.fill_zero(conv_dev->data(), conv_n * sizeof(float));
  be.fill_zero(ssm_dev->data(), ssm_n * sizeof(float));
  this->be = &be;
  need_zero = false;
}

void DeltaNetState::sync_to_host() {
  if (!be || !conv_dev || !ssm_dev) return;
  if (need_zero) {
    conv.assign(conv_dev->size() / sizeof(float), 0.0f);
    ssm.assign(ssm_dev->size() / sizeof(float), 0.0f);
    return;
  }
  if (conv.empty()) {
    conv.assign(conv_dev->size() / sizeof(float), 0.0f);
    ssm.assign(ssm_dev->size() / sizeof(float), 0.0f);
  }
  be->copy_to_host(conv.data(), *conv_dev, conv_dev->size());
  be->copy_to_host(ssm.data(), *ssm_dev, ssm_dev->size());
}

namespace {
// The host vectors exist only while the host actually reads them: on a device
// backend the mirrors carry the state, and the ~2 MiB a layer of host copies
// would otherwise sit in RAM for nothing. A backend switch materialises them
// through sync_to_host() before the mirrors move.
void dn_host_live(DeltaNetState& st, size_t conv_n, size_t ssm_n) {
  if (st.conv.empty()) {
    st.conv.assign(conv_n, 0.0f);
    st.ssm.assign(ssm_n, 0.0f);
  }
}
void dn_host_free(DeltaNetState& st) {
  std::vector<float>().swap(st.conv);
  std::vector<float>().swap(st.ssm);
}
}  // namespace

DeltaNetLayer::DeltaNetLayer(const GGUFSet& set, uint32_t layer, const DeltaNetConfig& cfg)
    : cfg_(cfg) {
  const std::string p = "blk." + std::to_string(layer) + ".";
  qkvz_ = set.find(p + "attn_qkv_gate.weight");
  ba_ = set.find(p + "ssm_beta_alpha.weight");
  out_ = set.find(p + "ssm_out.weight");
  conv1d_ = set.find(p + "ssm_conv1d.weight");
  dt_bias_ = set.find(p + "ssm_dt.bias");
  a_ = set.find(p + "ssm_a");
  norm_ = set.find(p + "ssm_norm.weight");
  if (!qkvz_ || !ba_ || !out_ || !conv1d_ || !dt_bias_ || !a_ || !norm_) {
    throw std::runtime_error("layer " + std::to_string(layer) + " is not a DeltaNet layer");
  }

  n_embd_ = static_cast<uint32_t>(qkvz_->dims[0]);
  if (qkvz_->dims[1] != cfg.conv_channels() + cfg.n_z()) {
    throw std::runtime_error("unexpected qkvz shape in layer " + std::to_string(layer));
  }
  if (ba_->dims[0] != n_embd_ || ba_->dims[1] != 2 * cfg.dt_rank) {
    throw std::runtime_error("unexpected beta/alpha shape in layer " + std::to_string(layer));
  }
  if (out_->dims[0] != cfg.d_inner || out_->dims[1] != n_embd_) {
    throw std::runtime_error("unexpected ssm_out shape in layer " + std::to_string(layer));
  }
  if (conv1d_->type != GGMLType::F32 || conv1d_->dims[0] != cfg.conv_kernel ||
      conv1d_->dims[1] != cfg.conv_channels()) {
    throw std::runtime_error("unexpected conv1d shape in layer " + std::to_string(layer));
  }
  if (dt_bias_->type != GGMLType::F32 || dt_bias_->dims[0] != cfg.dt_rank ||
      a_->type != GGMLType::F32 || a_->dims[0] != cfg.dt_rank ||
      norm_->type != GGMLType::F32 || norm_->dims[0] != cfg.d_state) {
    throw std::runtime_error("unexpected DeltaNet vector shapes in layer " +
                             std::to_string(layer));
  }

  qkvz_type_ = qkvz_->type;
  ba_type_ = ba_->type;
  out_type_ = out_->type;
}

const float* DeltaNetLayer::forward(Backend& be, TensorCache& cache, const float* x, float* out,
                            DeltaNetState& st) const {
  const uint32_t S = cfg_.d_state;
  const uint32_t nk = cfg_.n_k_heads();
  const uint32_t nv = cfg_.n_v_heads();
  const uint32_t channels = cfg_.conv_channels();
  const uint32_t K = cfg_.conv_kernel;
  const uint32_t n_z = cfg_.n_z();
  const uint32_t n_qkv = channels;

  // Both empty is the lazy device-resident state; anything else must be sized.
  if (!(st.conv.empty() && st.ssm.empty()) &&
      (st.conv.size() != static_cast<size_t>(K - 1) * channels ||
       st.ssm.size() != cfg_.state_floats())) {
    throw std::runtime_error("DeltaNet state has the wrong size");
  }

  Scratch& s = scratch_;
  if (s.be != &be || s.batch > 1) {
    s = Scratch{};
    s.be = &be;
  }
  if (!s.qkvz) {
    s.x = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    s.qkvz = be.alloc(static_cast<uint64_t>(n_qkv + n_z) * sizeof(float));
    s.ba = be.alloc(static_cast<uint64_t>(2 * nv) * sizeof(float));
    s.conv_out = be.alloc(static_cast<uint64_t>(channels) * sizeof(float));
    s.normed = be.alloc(static_cast<uint64_t>(cfg_.d_inner) * sizeof(float));
    s.out = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
  }

  const size_t conv_n = static_cast<size_t>(K - 1) * channels;
  const size_t ssm_n = cfg_.state_floats();
  float* conv_state;
  float* ssm_state;
  if (st.be != &be) {
    if (!st.need_zero) st.sync_to_host();
    st.conv_dev.reset();
    st.ssm_dev.reset();
    st.be = &be;
    st.need_zero = false;
  }
  if (be.kind() == DeviceKind::Cpu) {
    if (st.need_zero) {
      std::vector<float>().swap(st.conv);
      std::vector<float>().swap(st.ssm);
      st.need_zero = false;
    }
    dn_host_live(st, conv_n, ssm_n);
    conv_state = st.conv.data();
    ssm_state = st.ssm.data();
  } else {
    if (!st.conv_dev) {
      dn_host_live(st, conv_n, ssm_n);
      st.conv_dev = be.alloc(conv_n * sizeof(float));
      st.ssm_dev = be.alloc(ssm_n * sizeof(float));
      be.copy_to_device(st.conv_dev->data(), st.conv.data(), conv_n * sizeof(float));
      be.copy_to_device(st.ssm_dev->data(), st.ssm.data(), ssm_n * sizeof(float));
      dn_host_free(st);
    } else if (st.need_zero) {
      be.fill_zero(st.conv_dev->data(), conv_n * sizeof(float));
      be.fill_zero(st.ssm_dev->data(), ssm_n * sizeof(float));
      st.need_zero = false;
    }
    conv_state = static_cast<float*>(st.conv_dev->data());
    ssm_state = static_cast<float*>(st.ssm_dev->data());
  }

  // The recurrence is a device chain with one sync at the end. Copying the
  // 2 MiB state back and forth every token would cost more than the maths.
  const void* dx = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.x->data(), x, static_cast<size_t>(n_embd_) * sizeof(float));
    dx = s.x->data();
  }
  const bool par = be.aux_fork();
  if (par) {
    be.matvec_device(ba_type_, cache.get(be, *ba_), dx, s.ba->data(), 2 * nv, n_embd_);
    be.aux_return();
  }
  bool fused_qkvz = false;
  if (!par) {
    fused_qkvz = be.deltanet_qkvz_conv(
        qkvz_type_, cache.get(be, *qkvz_), dx, static_cast<float*>(s.qkvz->data()),
        static_cast<float*>(s.conv_out->data()), static_cast<const float*>(cache.get(be, *conv1d_)),
        conv_state, n_qkv + n_z, n_embd_, channels, K);
  }
  if (!fused_qkvz) {
    be.matvec_device(qkvz_type_, cache.get(be, *qkvz_), dx, s.qkvz->data(),
                     n_qkv + n_z, n_embd_);
  }
  if (par) {
    be.aux_join();
  } else {
    be.matvec_device(ba_type_, cache.get(be, *ba_), dx, s.ba->data(), 2 * nv, n_embd_);
  }
  if (!fused_qkvz) {
    be.deltanet_conv(static_cast<const float*>(s.qkvz->data()),
                     static_cast<const float*>(cache.get(be, *conv1d_)), conv_state,
                     static_cast<float*>(s.conv_out->data()), channels, K);
  }
  be.deltanet_step(static_cast<const float*>(s.conv_out->data()),
                   static_cast<const float*>(s.qkvz->data()) + n_qkv,
                   static_cast<const float*>(s.ba->data()),
                   static_cast<const float*>(cache.get(be, *dt_bias_)),
                   static_cast<const float*>(cache.get(be, *a_)),
                   static_cast<const float*>(cache.get(be, *norm_)), ssm_state,
                   static_cast<float*>(s.normed->data()), nk, nv, S, cfg_.eps);
  be.matvec_device(out_type_, cache.get(be, *out_), s.normed->data(), s.out->data(), n_embd_,
                   cfg_.d_inner);
  if (out) {
    be.copy_to_host_async(out, s.out->data(), static_cast<size_t>(n_embd_) * sizeof(float));
    be.set_sync_tag("deltanet out");
    be.synchronize();
  }
  return static_cast<const float*>(s.out->data());
}

void DeltaNetLayer::prepare_batch(Backend& be, uint32_t n_tokens) const {
  const uint32_t S = cfg_.d_state;
  const uint32_t nv = cfg_.n_v_heads();
  const uint32_t channels = cfg_.conv_channels();
  const uint32_t n_z = cfg_.n_z();
  const uint32_t d_inner = cfg_.d_inner;
  Scratch& s = scratch_;
  if (s.be == &be && s.batch >= n_tokens) return;
  s = Scratch{};
  s.be = &be;
  s.batch = n_tokens;
  s.x = be.alloc(static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  s.qkvz = be.alloc(static_cast<uint64_t>(n_tokens) * (channels + n_z) * sizeof(float));
  s.ba = be.alloc(static_cast<uint64_t>(n_tokens) * 2 * nv * sizeof(float));
  s.conv_out = be.alloc(static_cast<uint64_t>(n_tokens) * channels * sizeof(float));
  s.normed = be.alloc(static_cast<uint64_t>(n_tokens) * d_inner * sizeof(float));
  s.out = be.alloc(static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  (void)S;
}

const float* DeltaNetLayer::forward_batch(Backend& be, TensorCache& cache, const float* x,
                                          uint32_t n_tokens, float* out,
                                          DeltaNetState& st) const {
  const uint32_t S = cfg_.d_state;
  const uint32_t nk = cfg_.n_k_heads();
  const uint32_t nv = cfg_.n_v_heads();
  const uint32_t channels = cfg_.conv_channels();
  const uint32_t K = cfg_.conv_kernel;
  const uint32_t n_z = cfg_.n_z();
  const uint32_t n_qkv = channels;
  const uint32_t d_inner = cfg_.d_inner;

  if (n_tokens == 0) return nullptr;
  if (n_tokens > 64) throw std::runtime_error("DeltaNet forward_batch takes at most 64 tokens");
  // Both empty is the lazy device-resident state; anything else must be sized.
  if (!(st.conv.empty() && st.ssm.empty()) &&
      (st.conv.size() != static_cast<size_t>(K - 1) * channels ||
       st.ssm.size() != cfg_.state_floats())) {
    throw std::runtime_error("DeltaNet state has the wrong size");
  }

  Scratch& s = scratch_;
  if (s.be != &be || s.batch < n_tokens) {
    s = Scratch{};
    s.be = &be;
    s.batch = n_tokens;
    s.x = be.alloc(static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
    s.qkvz = be.alloc(static_cast<uint64_t>(n_tokens) * (n_qkv + n_z) * sizeof(float));
    s.ba = be.alloc(static_cast<uint64_t>(n_tokens) * 2 * nv * sizeof(float));
    s.conv_out = be.alloc(static_cast<uint64_t>(n_tokens) * channels * sizeof(float));
    s.normed = be.alloc(static_cast<uint64_t>(n_tokens) * d_inner * sizeof(float));
    s.out = be.alloc(static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  }

  const size_t conv_n = static_cast<size_t>(K - 1) * channels;
  const size_t ssm_n = cfg_.state_floats();
  float* conv_state;
  float* ssm_state;
  if (st.be != &be) {
    if (!st.need_zero) st.sync_to_host();
    st.conv_dev.reset();
    st.ssm_dev.reset();
    st.be = &be;
    st.need_zero = false;
  }
  if (be.kind() == DeviceKind::Cpu) {
    if (st.need_zero) {
      std::vector<float>().swap(st.conv);
      std::vector<float>().swap(st.ssm);
      st.need_zero = false;
    }
    dn_host_live(st, conv_n, ssm_n);
    conv_state = st.conv.data();
    ssm_state = st.ssm.data();
  } else {
    if (!st.conv_dev) {
      dn_host_live(st, conv_n, ssm_n);
      st.conv_dev = be.alloc(conv_n * sizeof(float));
      st.ssm_dev = be.alloc(ssm_n * sizeof(float));
      be.copy_to_device(st.conv_dev->data(), st.conv.data(), conv_n * sizeof(float));
      be.copy_to_device(st.ssm_dev->data(), st.ssm.data(), ssm_n * sizeof(float));
      dn_host_free(st);
    } else if (st.need_zero) {
      be.fill_zero(st.conv_dev->data(), conv_n * sizeof(float));
      be.fill_zero(st.ssm_dev->data(), ssm_n * sizeof(float));
      st.need_zero = false;
    }
    conv_state = static_cast<float*>(st.conv_dev->data());
    ssm_state = static_cast<float*>(st.ssm_dev->data());
  }

  // The projections are what a window amortises: qkvz alone is 26.7 MB per
  // layer, read once here instead of once per token. The convolution and the
  // recurrence stay sequential, because they are what carries state forward.
  const void* dx = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.x->data(), x,
                            static_cast<size_t>(n_tokens) * n_embd_ * sizeof(float));
    dx = s.x->data();
  }
  be.matvec_batch_device_queued(qkvz_type_, cache.get(be, *qkvz_), dx, s.qkvz->data(),
                                n_qkv + n_z, n_embd_, n_tokens);
  be.matvec_batch_device_queued(ba_type_, cache.get(be, *ba_), dx, s.ba->data(), 2 * nv, n_embd_,
                                n_tokens);

  const float* qkvz = static_cast<const float*>(s.qkvz->data());
  const float* ba = static_cast<const float*>(s.ba->data());
  float* normed = static_cast<float*>(s.normed->data());
  const uint32_t qkvz_stride = n_qkv + n_z;
  if (!be.deltanet_conv_step_batch(
          qkvz, qkvz_stride, n_qkv, static_cast<const float*>(cache.get(be, *conv1d_)), conv_state,
          channels, K, ba, 2 * nv, static_cast<const float*>(cache.get(be, *dt_bias_)),
          static_cast<const float*>(cache.get(be, *a_)),
          static_cast<const float*>(cache.get(be, *norm_)), ssm_state,
          static_cast<float*>(s.conv_out->data()), normed, d_inner, nk, nv, S, cfg_.eps,
          cfg_.eps / static_cast<float>(S), 1.0f / std::sqrt(static_cast<float>(S)), n_tokens)) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float* q = qkvz + static_cast<size_t>(t) * qkvz_stride;
      be.deltanet_conv(q, static_cast<const float*>(cache.get(be, *conv1d_)), conv_state,
                       static_cast<float*>(s.conv_out->data()), channels, K);
      be.deltanet_step(static_cast<const float*>(s.conv_out->data()), q + n_qkv,
                       ba + static_cast<size_t>(t) * 2 * nv,
                       static_cast<const float*>(cache.get(be, *dt_bias_)),
                       static_cast<const float*>(cache.get(be, *a_)),
                       static_cast<const float*>(cache.get(be, *norm_)), ssm_state,
                       normed + static_cast<size_t>(t) * d_inner, nk, nv, S, cfg_.eps);
    }
  }
  be.matvec_batch_device_queued(out_type_, cache.get(be, *out_), normed, s.out->data(), n_embd_,
                                d_inner, n_tokens);
  if (out) {
    be.copy_to_host_async(out, s.out->data(),
                          static_cast<size_t>(n_tokens) * n_embd_ * sizeof(float));
    be.set_sync_tag("deltanet batch out");
    be.synchronize();
  }
  return static_cast<const float*>(s.out->data());
}
}  // namespace kllm
