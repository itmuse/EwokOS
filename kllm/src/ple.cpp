#include "kllm/ple.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kllm/ops.hpp"
#include "kllm/mufu.hpp"
#include "kllm/quant.hpp"

namespace kllm {

namespace {

constexpr int kWarp = 32;

// ggml-cuda reduce_rows_f32<norm=false>, the kernel ggml_sum_rows runs once the
// row is wider than CUDA_REDUCE_ROWS_SHORT_NCOLS (8) and nrows/nsm < 2: blockDim
// is 512, every thread folds its strided elements into an 8-slot accumulator,
// the slots are folded in order, and block_reduce<SUM> is a 32-lane XOR
// butterfly per warp plus a shared post and a second full-width butterfly over
// the posted partials. A double accumulation is not this sum.
constexpr int kReduceBlock = 512;

void warp_butterfly_sum(float* lane) {
  for (int off = kWarp / 2; off > 0; off >>= 1) {
    float snap[kWarp];
    std::memcpy(snap, lane, sizeof snap);
    for (int i = 0; i < kWarp; ++i) lane[i] = mufu::fadd(lane[i], snap[i ^ off]);
  }
}

// The depthwise conv is a ggml_mul_mat of the [kern, 1, hc_dim] weight against
// the im2col window, and with ne11 == 1 CUDA routes it to mmvf.cu's
// mul_mat_vec_f: every lane folds one float2 pair with two FMAs, and the lanes
// reduce with the same XOR butterfly. A left-to-right host sum rounds the
// products and the partials in a different order.
float mmvf_dot(const float* w, const float* y, uint32_t ncols) {
  if (ncols == 4) {
    const float lo = mufu::fma_f(w[1], y[1], mufu::fma_f(w[0], y[0], 0.0f));
    const float hi = mufu::fma_f(w[3], y[3], mufu::fma_f(w[2], y[2], 0.0f));
    // Empty reduction lanes canonicalize signed zero.
    return mufu::fadd(mufu::fadd(mufu::fadd(lo, 0.0f), mufu::fadd(hi, 0.0f)), 0.0f);
  }
  // launch_mul_mat_vec_f_cuda's block-size ladder.
  int block = kWarp;
  int niter_best = (static_cast<int>(ncols) + 2 * kWarp - 1) / (2 * kWarp);
  for (int bs = 2 * kWarp; bs <= 256; bs += kWarp) {
    const int niter = (static_cast<int>(ncols) + 2 * bs - 1) / (2 * bs);
    if (niter < niter_best) {
      niter_best = niter;
      block = bs;
    }
  }
  const int n2 = static_cast<int>(ncols) / 2;
  std::vector<float> lane(static_cast<size_t>(block));
  for (int t = 0; t < block; ++t) {
    float acc = 0.0f;
    for (int c2 = t; c2 < n2; c2 += block) {
      acc = mufu::fma_f(w[2 * c2], y[2 * c2], acc);
      acc = mufu::fma_f(w[2 * c2 + 1], y[2 * c2 + 1], acc);
    }
    lane[static_cast<size_t>(t)] = acc;
  }
  float posted[kWarp] = {0.0f};
  for (int wp = 0; wp < block / kWarp; ++wp) {
    float l[kWarp];
    for (int i = 0; i < kWarp; ++i) l[i] = lane[static_cast<size_t>(wp * kWarp + i)];
    warp_butterfly_sum(l);
    posted[wp] = l[0];
  }
  warp_butterfly_sum(posted);
  return posted[0];
}

float ggml_reduce_row(const float* x, uint32_t ncols) {
  float posted[kWarp] = {0.0f};
  const int n_warps = kReduceBlock / kWarp;
  for (int w = 0; w < n_warps; ++w) {
    float lane[kWarp];
    for (int l = 0; l < kWarp; ++l) {
      const int tid = w * kWarp + l;
      float sum_temp[8] = {0.0f};
      for (int i = tid; i < static_cast<int>(ncols);) {
        float temp[8];
        for (int j = 0; j < 8; ++j) {
          temp[j] = i < static_cast<int>(ncols) ? x[i] : 0.0f;
          i += kReduceBlock;
        }
        for (int j = 0; j < 8; ++j) sum_temp[j] = mufu::fadd(sum_temp[j], temp[j]);
      }
      float s = 0.0f;
      for (int j = 0; j < 8; ++j) s = mufu::fadd(s, sum_temp[j]);
      lane[l] = s;
    }
    warp_butterfly_sum(lane);
    posted[w] = lane[0];
  }
  float lane[kWarp];
  for (int l = 0; l < kWarp; ++l) lane[l] = l < n_warps ? posted[l] : 0.0f;
  warp_butterfly_sum(lane);
  return lane[0];
}

std::vector<uint64_t> u64_array(const GGUFSet& set, const std::string& key) {
  const MetaValue* v = set.meta_arch(key);
  std::vector<uint64_t> out;
  if (!v || !v->is_array) return out;
  out.reserve(v->arr.size());
  for (const MetaValue& e : v->arr) {
    if (e.type == MetaType::FLOAT32 || e.type == MetaType::FLOAT64) {
      out.push_back(static_cast<uint64_t>(e.f));
    } else if (e.type == MetaType::INT8 || e.type == MetaType::INT16 ||
               e.type == MetaType::INT32 || e.type == MetaType::INT64) {
      out.push_back(static_cast<uint64_t>(e.i));
    } else {
      out.push_back(e.u);
    }
  }
  return out;
}

}  // namespace

bool PleConfig::is_ple(uint32_t layer) const {
  return std::find(layers.begin(), layers.end(), layer) != layers.end();
}

PleConfig PleConfig::from_meta(const GGUFSet& set) {
  PleConfig cfg;
  cfg.n_embd = static_cast<uint32_t>(set.meta_u64_arch("embedding_length", 0));
  cfg.hc = static_cast<uint32_t>(set.meta_u64_arch("hyper_connection.count", 0));
  cfg.head_dim =
      static_cast<uint32_t>(set.meta_u64_arch("embedding_length_per_layer_input", 0));
  cfg.ngram_size = static_cast<uint32_t>(set.meta_u64_arch("ple.ngram_size", 0));
  cfg.heads_per_ngram =
      static_cast<uint32_t>(set.meta_u64_arch("ple.heads_per_ngram", 0));
  cfg.conv_kernel = static_cast<uint32_t>(set.meta_u64_arch("ple.conv_kernel", 0));
  cfg.eos_token_id = static_cast<uint32_t>(set.meta_u64_arch("ple.eos_token_id", 0));
  cfg.image_token_id = static_cast<uint32_t>(set.meta_u64_arch("ple.image_token_id", 0));
  const MetaValue* eps = set.meta_arch("attention.layer_norm_rms_epsilon");
  if (eps && (eps->type == MetaType::FLOAT32 || eps->type == MetaType::FLOAT64)) {
    cfg.eps = static_cast<float>(eps->f);
  }
  cfg.multipliers = u64_array(set, "ple.layer_multipliers");
  cfg.head_offsets = u64_array(set, "ple.head_offsets");
  cfg.head_vocab = u64_array(set, "ple.head_vocab_sizes");
  for (uint64_t l : u64_array(set, "ple.layers")) {
    cfg.layers.push_back(static_cast<uint32_t>(l));
  }

  const uint32_t n_heads = cfg.n_heads();
  if (cfg.n_embd == 0 || cfg.hc < 2 || cfg.head_dim == 0 || cfg.ngram_size < 2 ||
      cfg.heads_per_ngram == 0 || cfg.conv_kernel < 2 || cfg.layers.empty() ||
      cfg.multipliers.size() != cfg.ngram_size || cfg.head_offsets.size() != n_heads ||
      cfg.head_vocab.size() != n_heads) {
    throw std::runtime_error("PLE metadata missing or inconsistent");
  }
  if (cfg.head_dim * n_heads != cfg.n_embd) {
    throw std::runtime_error("PLE head layout does not fill the embedding width");
  }
  return cfg;
}

void ple_context(const PleConfig& cfg, const int32_t* hist, uint32_t* ctx) {
  const uint32_t n_gram = cfg.ngram_size;
  const uint32_t eos = cfg.eos_token_id;
  ctx[0] = static_cast<uint32_t>(hist[0]);
  bool cut = false;
  for (uint32_t s = 1; s < n_gram; ++s) {
    const int32_t t = cut ? -1 : hist[s];
    cut = cut || t < 0 || static_cast<uint32_t>(t) == eos;
    ctx[s] = cut ? eos : static_cast<uint32_t>(t);
  }
}

void ple_rows(const PleConfig& cfg, const uint32_t* ctx, uint32_t* rows) {
  const uint32_t n_gram = cfg.ngram_size;
  const uint32_t per_gram = cfg.heads_per_ngram;
  for (uint32_t n = 2; n <= n_gram; ++n) {
    uint64_t mixed = static_cast<uint64_t>(ctx[0]) * cfg.multipliers[0];
    for (uint32_t j = 1; j < n; ++j) {
      mixed ^= static_cast<uint64_t>(ctx[j]) * cfg.multipliers[j];
    }
    const uint32_t base = (n - 2) * per_gram;
    for (uint32_t g = 0; g < per_gram; ++g) {
      const uint32_t h = base + g;
      rows[h] = static_cast<uint32_t>(mixed % cfg.head_vocab[h] + cfg.head_offsets[h]);
    }
  }
}

void PleState::reset(const PleConfig& cfg) {
  conv_dev.reset();
  be = nullptr;
  conv.assign(static_cast<size_t>(cfg.hc_dim()) * cfg.hist(), 0.0f);
}

void PleState::sync_to_host() {
  if (!be || !conv_dev) return;
  conv.resize(conv_dev->size() / sizeof(float));
  be->copy_to_host(conv.data(), conv_dev->data(), conv_dev->size());
}

PleLayer::PleLayer(const GGUFSet& set, const WeightStore& store, uint32_t layer,
                   const PleConfig& cfg)
    : cfg_(cfg), layer_(layer), store_(&store) {
  if (!cfg.is_ple(layer)) {
    throw std::runtime_error("layer " + std::to_string(layer) + " has no PLE path");
  }
  const std::string p = "blk." + std::to_string(layer) + ".";
  table_ = set.find("per_layer_token_embd.weight");
  key_ = set.find(p + "ple_key.weight");
  value_ = set.find(p + "ple_value.weight");
  const TensorInfo* nk = set.find(p + "ple_norm_key.weight");
  const TensorInfo* nq = set.find(p + "ple_norm_query.weight");
  const TensorInfo* nc = set.find(p + "ple_norm_conv.weight");
  const TensorInfo* cv = set.find(p + "ple_conv1d.weight");
  if (!table_ || !key_ || !value_ || !nk || !nq || !nc || !cv) {
    throw std::runtime_error("PLE tensors missing in layer " + std::to_string(layer));
  }

  const uint32_t hc_dim = cfg.hc_dim();
  if (table_->dims[0] != cfg.head_dim) {
    throw std::runtime_error("PLE table row width does not match the head dimension");
  }
  if (key_->dims[0] != cfg.n_embd || key_->dims[1] != hc_dim ||
      value_->dims[0] != cfg.n_embd || value_->dims[1] != cfg.n_embd) {
    throw std::runtime_error("unexpected PLE key/value shape in layer " +
                             std::to_string(layer));
  }
  for (const TensorInfo* n : {nk, nq, nc}) {
    if (n->type != GGMLType::F32 || n->dims[0] != hc_dim) {
      throw std::runtime_error("unexpected PLE norm shape in layer " + std::to_string(layer));
    }
  }
  if (cv->dims[0] != cfg.conv_kernel || cv->dims[1] != hc_dim) {
    throw std::runtime_error("unexpected PLE conv shape in layer " + std::to_string(layer));
  }

  const BlockInfo bi = block_info(table_->type);
  if (cfg.head_dim % bi.block_size != 0) {
    throw std::runtime_error("PLE row width is not a whole number of blocks");
  }
  row_bytes_ = static_cast<uint64_t>(cfg.head_dim) / bi.block_size * bi.type_size;

  key_type_ = key_->type;
  value_type_ = value_->type;
  norm_key_ = nk;
  norm_query_ = nq;
  norm_conv_ = nc;

  conv1d_.resize(cv->nelements);
  if (store.mapped()) {
    dequantize(cv->type, store.tensor_data(*cv), conv1d_.data(), cv->nelements);
  } else {
    std::vector<uint8_t> raw(cv->nbytes);
    store.read(cv->shard, cv->file_offset, cv->nbytes, raw.data());
    dequantize(cv->type, raw.data(), conv1d_.data(), cv->nelements);
  }

  rowbuf_ = static_cast<uint8_t*>(WeightStore::alloc_aligned(row_bytes_ * cfg.n_heads()));
  if (!rowbuf_) throw std::bad_alloc();
}

PleLayer::~PleLayer() { WeightStore::free_aligned(rowbuf_); }

namespace {
// KLLM_PLE_TRACE=1 prints the first few values of every PLE stage, in the same
// order and with the same names ggml_ple_check's KLLM_CHECK_TRACE prints for the
// ggml graph, so a stage that diverges shows up as the first differing line.
void ple_trace(const char* name, const float* v, size_t n) {
  static const bool on = std::getenv("KLLM_PLE_TRACE") != nullptr;
  if (!on) return;
  std::printf("  kllm %-10s n=%zu", name, n);
  auto show = [&](size_t from) {
    for (size_t i = from; i < n && i < from + 4; ++i) {
      uint32_t u = 0;
      std::memcpy(&u, v + i, sizeof u);
      std::printf(" %.9g(0x%08x)", v[i], u);
    }
  };
  show(0);
  // the same window one channel in, which is where a per-channel difference
  // hides when the first channel happens to agree
  const size_t off = n >= 8192 ? 3 * 2048 : 0;
  if (off != 0) {
    std::printf(" |");
    show(off);
  }
  std::printf("\n");
}
}  // namespace

PleLayer::Scratch& PleLayer::scratch(Backend& be) const {
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (!s.key) {
    s.key = be.alloc(static_cast<uint64_t>(cfg_.hc_dim()) * sizeof(float));
    s.value = be.alloc(static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
    s.dx = be.alloc(static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
    s.nx = be.alloc(static_cast<uint64_t>(cfg_.hc_dim()) * sizeof(float));
    s.ny = be.alloc(static_cast<uint64_t>(cfg_.hc_dim()) * sizeof(float));
  }
  return s;
}

bool PleLayer::prepare_table_device(Backend& be) const {
  if (table_be_ == &be) return !table_dev_.empty();
  table_be_ = &be;
  table_tried_ = true;
  table_dev_.clear();
  chunk_bytes_ = 0;
  if (be.kind() != DeviceKind::Vulkan || table_ == nullptr || table_->type != GGMLType::IQ4_NL) {
    return false;
  }
  const uint64_t total = table_->nbytes;
  const uint64_t row_bytes = row_bytes_;
  uint64_t a = 4096, b = row_bytes == 0 ? 1 : row_bytes;
  while (b != 0) {
    const uint64_t t = a % b;
    a = b;
    b = t;
  }
  const uint64_t align = row_bytes == 0 ? 4096 : 4096 / a * row_bytes;
  uint64_t chunk = (total + 5u) / 6u;
  chunk = (chunk + align - 1u) / align * align;
  const uint32_t n_chunks = static_cast<uint32_t>((total + chunk - 1u) / chunk);
  if (n_chunks == 0 || n_chunks > 6 || row_bytes == 0 || chunk % row_bytes != 0) return false;
  const uint64_t kStageBytes = 64ull << 20;
  uint8_t* stage = static_cast<uint8_t*>(WeightStore::alloc_aligned(kStageBytes));
  if (stage == nullptr) return false;
  auto cleanup = [&]() {
    WeightStore::free_aligned(stage);
    stage = nullptr;
  };
  try {
    for (uint32_t i = 0; i < n_chunks; ++i) {
      auto buf = be.alloc(chunk);
      const uint64_t off = static_cast<uint64_t>(i) * chunk;
      const uint64_t len = std::min<uint64_t>(chunk, total - off);
      uint64_t done = 0;
      while (done < len) {
        const uint64_t n = std::min<uint64_t>(kStageBytes, len - done);
        store_->read(table_->shard, table_->file_offset + off + done, n, stage);
        be.copy_to_device_async(static_cast<uint8_t*>(buf->data()) + done, stage, n);
        be.synchronize();
        done += n;
      }
      table_dev_.push_back(std::move(buf));
    }
    chunk_bytes_ = chunk;
    cleanup();
    return true;
  } catch (...) {
    table_dev_.clear();
    chunk_bytes_ = 0;
    cleanup();
    return false;
  }
}

void PleLayer::fetch_embedding(Prefetcher& pre, const uint32_t* rows, float* emb) const {
  const uint32_t n_heads = cfg_.n_heads();
  std::vector<ExpertRange> ranges(n_heads);
  for (uint32_t h = 0; h < n_heads; ++h) {
    ExpertRange& r = ranges[h];
    r.shard = table_->shard;
    r.file_offset = table_->file_offset + rows[h] * row_bytes_;
    r.nbytes = row_bytes_;
  }
  pre.read_rows(ranges.data(), rowbuf_, row_bytes_, n_heads);
  for (uint32_t h = 0; h < cfg_.n_heads(); ++h) {
    dequantize(table_->type, rowbuf_ + h * row_bytes_, emb + h * cfg_.head_dim, cfg_.head_dim);
  }
}

void PleLayer::forward(Backend& be, TensorCache& cache, Prefetcher& pre, const uint32_t* rows,
                       float* hidden, PleState& st) const {
  Scratch& s = scratch(be);
  std::vector<float> emb(cfg_.n_embd);
  fetch_embedding(pre, rows, emb.data());
  ple_trace("emb", emb.data(), emb.size());
  be.copy_to_device_async(s.dx->data(), emb.data(), emb.size() * sizeof(float));
  const auto* dx = static_cast<const float*>(s.dx->data());
  be.matvec_device(key_type_, cache.get(be, *key_), dx, s.key->data(), cfg_.hc_dim(), cfg_.n_embd);
  be.matvec_device(value_type_, cache.get(be, *value_), dx, s.value->data(), cfg_.n_embd, cfg_.n_embd);
  forward_projected(be, cache, static_cast<const float*>(s.key->data()),
                    static_cast<const float*>(s.value->data()), hidden, st);
}

void PleLayer::forward_batch(Backend& be, TensorCache& cache, Prefetcher& pre,
                             const uint32_t* rows, float* hidden, uint32_t n_tokens,
                             PleState& st) const {
  Scratch& s = scratch(be);
  std::vector<float> emb(static_cast<size_t>(n_tokens) * cfg_.n_embd);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    fetch_embedding(pre, rows + static_cast<size_t>(t) * cfg_.n_heads(),
                    emb.data() + static_cast<size_t>(t) * cfg_.n_embd);
  }
  const uint64_t input_bytes = static_cast<uint64_t>(emb.size()) * sizeof(float);
  const uint64_t key_bytes = static_cast<uint64_t>(n_tokens) * cfg_.hc_dim() * sizeof(float);
  if (!s.batch_x || s.batch_x->size() < input_bytes) {
    s.batch_x = be.alloc(input_bytes);
    s.batch_value = be.alloc(input_bytes);
    s.batch_key = be.alloc(key_bytes);
  }
  be.copy_to_device_async(s.batch_x->data(), emb.data(), input_bytes);
  be.matvec_batch_device_queued(key_type_, cache.get(be, *key_), s.batch_x->data(),
                                s.batch_key->data(), cfg_.hc_dim(), cfg_.n_embd, n_tokens);
  be.matvec_batch_device_queued(value_type_, cache.get(be, *value_), s.batch_x->data(),
                                s.batch_value->data(), cfg_.n_embd, cfg_.n_embd, n_tokens);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    forward_projected(be, cache,
                      static_cast<const float*>(s.batch_key->data()) + static_cast<size_t>(t) * cfg_.hc_dim(),
                      static_cast<const float*>(s.batch_value->data()) + static_cast<size_t>(t) * cfg_.n_embd,
                      hidden + static_cast<size_t>(t) * cfg_.hc_dim(), st);
  }
}

void PleLayer::prepare_device_state(Backend& be, PleState& st) const {
  if (st.be && st.be != &be) {
    st.sync_to_host();
    st.conv_dev.reset();
    st.be = nullptr;
  }
  if (!st.conv_dev) {
    const size_t n = static_cast<size_t>(cfg_.hc_dim()) * cfg_.hist();
    if (st.conv.size() != n) throw std::runtime_error("PLE state has the wrong size");
    st.conv_dev = be.alloc(n * sizeof(float));
    be.copy_to_device(st.conv_dev->data(), st.conv.data(), n * sizeof(float));
    st.be = &be;
    std::vector<float>().swap(st.conv);
  }
}

bool PleLayer::forward_device(Backend& be, TensorCache& cache, Prefetcher& pre,
                              const uint32_t* rows, float* hidden, PleState& st) const {
  if (!be.has_ple_device() || cfg_.conv_kernel != 4) return false;
  prepare_device_state(be, st);
  Scratch& s = scratch(be);
  const bool table_ok = prepare_table_device(be);
  std::vector<float> emb;
  bool dev_emb = false;
  if (table_ok) {
    const void* tabs[6] = {};
    for (size_t i = 0; i < table_dev_.size() && i < 6; ++i) tabs[i] = table_dev_[i]->data();
    dev_emb = be.ple_gather_iq4nl(tabs, static_cast<uint32_t>(table_dev_.size()), chunk_bytes_,
                                  rows, cfg_.n_heads(), cfg_.head_dim,
                                  static_cast<float*>(s.dx->data()));
  }
  if (!dev_emb) {
    emb.resize(cfg_.n_embd);
    fetch_embedding(pre, rows, emb.data());
    be.copy_to_device_async(s.dx->data(), emb.data(), emb.size() * sizeof(float));
  }
  const bool par = be.aux_fork();
  if (par) {
    be.matvec_device(value_type_, cache.get(be, *value_), s.dx->data(), s.value->data(),
                     cfg_.n_embd, cfg_.n_embd);
    be.aux_return();
  }
  be.matvec_device(key_type_, cache.get(be, *key_), s.dx->data(), s.key->data(),
                   cfg_.hc_dim(), cfg_.n_embd);
  if (par) {
    be.aux_join();
  } else {
    be.matvec_device(value_type_, cache.get(be, *value_), s.dx->data(), s.value->data(),
                     cfg_.n_embd, cfg_.n_embd);
  }
  forward_device_projected(be, cache, static_cast<const float*>(s.key->data()),
                            static_cast<const float*>(s.value->data()), hidden, st);
  return true;
}

bool PleLayer::forward_batch_device(Backend& be, TensorCache& cache, Prefetcher& pre,
                                    const uint32_t* rows, float* hidden, uint32_t n_tokens,
                                    PleState& st) const {
  if (!be.has_ple_device() || cfg_.conv_kernel != 4) return false;
  prepare_device_state(be, st);
  Scratch& s = scratch(be);
  const size_t input_bytes = static_cast<size_t>(n_tokens) * cfg_.n_embd * sizeof(float);
  const size_t norm_bytes = static_cast<size_t>(n_tokens) * cfg_.hc_dim() * sizeof(float);
  if (!s.batch_x || s.batch_x->size() < input_bytes) {
    s.batch_x = be.alloc(input_bytes);
    s.batch_value = be.alloc(input_bytes);
    s.batch_key = be.alloc(norm_bytes);
  }
  if (!s.batch_nx || s.batch_nx->size() < norm_bytes) {
    s.batch_nx = be.alloc(norm_bytes);
    s.batch_ny = be.alloc(norm_bytes);
    s.batch_gated = be.alloc(norm_bytes);
  }
  bool dev_fetch = false;
  if (prepare_table_device(be)) {
    const void* tabs[6] = {};
    for (size_t i = 0; i < table_dev_.size() && i < 6; ++i) tabs[i] = table_dev_[i]->data();
    float* bx = static_cast<float*>(s.batch_x->data());
    dev_fetch = true;
    for (uint32_t t = 0; t < n_tokens && dev_fetch; ++t) {
      dev_fetch = be.ple_gather_iq4nl(tabs, static_cast<uint32_t>(table_dev_.size()), chunk_bytes_,
                                      rows + static_cast<size_t>(t) * cfg_.n_heads(),
                                      cfg_.n_heads(), cfg_.head_dim, bx + static_cast<size_t>(t) * cfg_.n_embd);
    }
  }
  if (!dev_fetch) {
    std::vector<float> emb(static_cast<size_t>(n_tokens) * cfg_.n_embd);
    for (uint32_t t = 0; t < n_tokens; ++t) {
      fetch_embedding(pre, rows + static_cast<size_t>(t) * cfg_.n_heads(),
                      emb.data() + static_cast<size_t>(t) * cfg_.n_embd);
    }
    be.copy_to_device_async(s.batch_x->data(), emb.data(), input_bytes);
  }
  const float* bkey = static_cast<const float*>(s.batch_key->data());
  be.matvec_batch_device_queued(key_type_, cache.get(be, *key_), s.batch_x->data(),
                                s.batch_key->data(), cfg_.hc_dim(), cfg_.n_embd, n_tokens);
  be.matvec_batch_device_queued(value_type_, cache.get(be, *value_), s.batch_x->data(),
                                s.batch_value->data(), cfg_.n_embd, cfg_.n_embd, n_tokens);
  float* bnx = static_cast<float*>(s.batch_nx->data());
  float* bny = static_cast<float*>(s.batch_ny->data());
  float* bgt = static_cast<float*>(s.batch_gated->data());
  const float* bval = static_cast<const float*>(s.batch_value->data());
  const uint32_t hc = cfg_.hc;
  const uint32_t n = cfg_.n_embd;
  const size_t hc_dim = cfg_.hc_dim();
  const uint32_t groups = n_tokens * hc;
  be.rms_norm_grouped(bkey, static_cast<const float*>(cache.get(be, *norm_key_)), bnx, groups, n,
                      cfg_.eps, hc);
  be.rms_norm_grouped(hidden, static_cast<const float*>(cache.get(be, *norm_query_)), bny, groups,
                      n, cfg_.eps, hc);
  be.ple_gated_value_batch(bnx, bny, bval, bgt, hc, n, n_tokens);
  if (!s.conv_weights) {
    s.normalized = be.alloc(static_cast<size_t>(hc_dim) * sizeof(float));
    s.conv_weights = be.alloc(conv1d_.size() * sizeof(float));
    be.copy_to_device(s.conv_weights->data(), conv1d_.data(), conv1d_.size() * sizeof(float));
  }
  // bnx is dead after the gated value step, so the normalized convolution
  // input reuses its plane for the whole window.
  be.rms_norm_grouped(bgt, static_cast<const float*>(cache.get(be, *norm_conv_)), bnx, groups, n,
                      cfg_.eps, hc);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    const float* g = bgt + static_cast<size_t>(t) * hc_dim;
    be.ple_conv_add(hidden + static_cast<size_t>(t) * hc_dim, g,
                    bnx + static_cast<size_t>(t) * hc_dim,
                    static_cast<const float*>(s.conv_weights->data()),
                    static_cast<float*>(st.conv_dev->data()), static_cast<uint32_t>(hc_dim),
                    cfg_.ngram_size, n_tokens);
  }
  return true;
}

void PleLayer::forward_device_projected(Backend& be, TensorCache& cache, const float* key,
                                        const float* value, float* hidden, PleState& st) const {
  Scratch& s = scratch_;
  const uint32_t n = cfg_.n_embd;
  const uint32_t hc = cfg_.hc;
  const size_t bytes = static_cast<size_t>(cfg_.hc_dim()) * sizeof(float);
  if (!s.gated) {
    s.gated = be.alloc(bytes);
    s.normalized = be.alloc(bytes);
    s.conv_weights = be.alloc(conv1d_.size() * sizeof(float));
    be.copy_to_device(s.conv_weights->data(), conv1d_.data(), conv1d_.size() * sizeof(float));
  }
  be.rms_norm_grouped(key, static_cast<const float*>(cache.get(be, *norm_key_)),
                      static_cast<float*>(s.nx->data()), hc, n, cfg_.eps, hc);
  be.rms_norm_grouped(hidden, static_cast<const float*>(cache.get(be, *norm_query_)),
                      static_cast<float*>(s.ny->data()), hc, n, cfg_.eps, hc);
  be.ple_gated_value(static_cast<const float*>(s.nx->data()),
                     static_cast<const float*>(s.ny->data()), value,
                     static_cast<float*>(s.gated->data()), hc, n);
  be.rms_norm_grouped(static_cast<const float*>(s.gated->data()),
                      static_cast<const float*>(cache.get(be, *norm_conv_)),
                      static_cast<float*>(s.normalized->data()), hc, n, cfg_.eps, hc);
  be.ple_conv_add(hidden, static_cast<const float*>(s.gated->data()),
                  static_cast<const float*>(s.normalized->data()),
                  static_cast<const float*>(s.conv_weights->data()),
                  static_cast<float*>(st.conv_dev->data()), cfg_.hc_dim(), cfg_.ngram_size, 1u);
}

void PleLayer::forward_projected(Backend& be, TensorCache& cache, const float* key,
                                 const float* projected_value, float* hidden, PleState& st) const {
  const uint32_t hc = cfg_.hc;
  const uint32_t n_embd = cfg_.n_embd;
  const uint32_t hc_dim = cfg_.hc_dim();
  const uint32_t K = cfg_.conv_kernel;
  const uint32_t dil = cfg_.ngram_size;
  const uint32_t hist = cfg_.hist();
  if (st.conv_dev) {
    st.sync_to_host();
    st.conv_dev.reset();
    st.be = nullptr;
  }
  if (st.conv.size() != static_cast<size_t>(hc_dim) * hist) {
    throw std::runtime_error("PLE state has the wrong size");
  }
  Scratch& s = scratch_;
  std::vector<float> value(n_embd);
  std::vector<float> kn(hc_dim), qn(hc_dim), gated(hc_dim), normed(hc_dim);
  be.copy_to_host_async(value.data(), projected_value, value.size() * sizeof(float));
  be.rms_norm_grouped(key, static_cast<const float*>(cache.get(be, *norm_key_)),
                      static_cast<float*>(s.ny->data()), hc, n_embd, cfg_.eps, hc);
  be.copy_to_host_async(kn.data(), s.ny->data(), kn.size() * sizeof(float));
  const float* hin = hidden;
  if (!be.is_device_addressable(hidden)) {
    be.copy_to_device_async(s.nx->data(), hidden, static_cast<size_t>(hc_dim) * sizeof(float));
    hin = static_cast<const float*>(s.nx->data());
  }
  be.rms_norm_grouped(hin, static_cast<const float*>(cache.get(be, *norm_query_)),
                      static_cast<float*>(s.ny->data()), hc, n_embd, cfg_.eps, hc);
  be.copy_to_host_async(qn.data(), s.ny->data(), qn.size() * sizeof(float));
  be.set_sync_tag("ple key/value");
  be.synchronize();
  ple_trace("key", kn.data(), kn.size());
  ple_trace("query", qn.data(), qn.size());

  const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n_embd));
  std::vector<float> sc_v(hc), g_v(hc), prod(n_embd);
  for (uint32_t c = 0; c < hc; ++c) {
    // ggml builds mul(key, query) as its own kernel, so every product is
    // rounded before sum_rows sees it; the reduction topology is the one above.
    for (uint32_t i = 0; i < n_embd; ++i) {
      prod[i] = mufu::fmul(kn[c * n_embd + i], qn[c * n_embd + i]);
    }
    if (c == 3) ple_trace("prod", prod.data(), prod.size());
    const float row = ggml_reduce_row(prod.data(), n_embd);
    if (c == 3) ple_trace("row", &row, 1);
    sc_v[c] = mufu::fmul(row, inv_sqrt);
  }
  if (!be.ple_gate(sc_v.data(), g_v.data(), hc)) {
    for (uint32_t c = 0; c < hc; ++c) {
      const float sc = sc_v[c];
      const float mag = std::sqrt(mufu::clamp_f(std::fabs(sc), 1e-6f, INFINITY));
      const float sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
      const float arg = mufu::fmul(sg, mag);
      g_v[c] = mufu::div_f(1.0f, mufu::fadd(1.0f, mufu::exp_f(mufu::fsub(0.0f, arg))));
    }
  }
  for (uint32_t c = 0; c < hc; ++c) {
    for (uint32_t i = 0; i < n_embd; ++i) {
      gated[c * n_embd + i] = mufu::fmul(value[i], g_v[c]);
    }
  }
  ple_trace("s", sc_v.data(), sc_v.size());
  ple_trace("gate", g_v.data(), g_v.size());
  ple_trace("value", value.data(), value.size());
  ple_trace("gated", gated.data(), gated.size());

  be.copy_to_device_async(s.nx->data(), gated.data(), static_cast<size_t>(hc_dim) * sizeof(float));
  be.rms_norm_grouped(static_cast<const float*>(s.nx->data()),
                      static_cast<const float*>(cache.get(be, *norm_conv_)),
                      static_cast<float*>(s.ny->data()), hc, n_embd, cfg_.eps, hc);
  be.copy_to_host_async(normed.data(), s.ny->data(), normed.size() * sizeof(float));
  be.set_sync_tag("ple norm conv");
  be.synchronize();
  ple_trace("normalized", normed.data(), normed.size());

  // out[c] = sum_k w[k, c] * x[c, t - (K - 1 - k) * dilation]
  std::vector<float> conv_out(hc_dim);
  std::vector<float> win_x(K);
  for (uint32_t c = 0; c < hc_dim; ++c) {
    const float* w = conv1d_.data() + static_cast<size_t>(c) * K;
    const float* win = st.conv.data() + static_cast<size_t>(c) * hist;
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t j = hist - (K - 1 - k) * dil;
      win_x[k] = (j == hist) ? normed[c] : win[j];
    }
    const float sum = mmvf_dot(w, win_x.data(), K);
    // ggml's silu_f32 is x / (1 + expf(-x)) under -use_fast_math, i.e. a
    // div.approx of a MUFU.EX2, not libm's expf.
    conv_out[c] = mufu::div_f(sum, mufu::fadd(1.0f, mufu::exp_f(-sum)));
  }
  for (uint32_t c = 0; c < hc_dim; ++c) {
    float* win = st.conv.data() + static_cast<size_t>(c) * hist;
    for (uint32_t j = 0; j + 1 < hist; ++j) win[j] = win[j + 1];
    win[hist - 1] = normed[c];
  }
  ple_trace("conv_out", conv_out.data(), conv_out.size());

  for (uint32_t i = 0; i < hc_dim; ++i) hidden[i] += gated[i] + conv_out[i];
}

}  // namespace kllm
