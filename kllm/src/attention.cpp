#include "kllm/attention.hpp"

#include <algorithm>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "kllm/ops.hpp"

namespace kllm {

// How many of the newest pooled blocks the selection always keeps, whatever
// the indexer scored them. An instruction at the end of a long prompt spans a
// handful of blocks, and a dropped one makes the instruction unreadable.

// A/B knob: restore the full-capacity idx_k cache to audit the ring change.
bool idx_ring_off() {
  static const bool off = std::getenv("KLLM_IDX_RING_OFF") != nullptr;
  return off;
}

// The bound llama.cpp passes as ggml_flash_attn_ext's n_kv_max for a QSA layer
// (models/qwen4exp.cpp, llama_memory_hybrid_idx): the pool count of the ubatch's
// sequences padded to a multiple of 64 and never below 64, times kpool, plus the
// incomplete tail. The kernel's stream-k split is derived from it, so it has to
// be the same number, not merely a bound on the real selection.
uint32_t qsa_n_sel_bound(uint32_t n_cells, uint32_t kpool, uint32_t idx_top_k) {
  const uint32_t n_pool_real = n_cells / kpool;
  const uint32_t n_pool = std::max<uint32_t>(64u, ((n_pool_real + 1 + 63) / 64) * 64);
  return kpool * std::min<uint32_t>(n_pool, idx_top_k / kpool) + kpool - 1;
}

// The reference runs with flash attention off: build_attn_mha's else branch,
// which is mul_mat(K,Q) + soft_max + mul_mat(V,P) over an F32 cache. The Metal
// port of that path is bit-exact, but only for the reference's own selection
// (the top blocks plus the incomplete tail, no recency padding) and only for the
// padded mask width llama_kv_cache::get_n_kv reports, which is what fixes the
// reduction topology.
bool attn_fa_off() {
  static const bool on = std::getenv("KLLM_ATTN_FA_OFF") != nullptr;
  return on;
}

// llama_kv_cache::get_n_kv: the mask width is padded to a multiple of 256 and
// never below 256, so the graph stays constant across batches.
uint32_t llama_n_kv(uint32_t n_cells, uint32_t capacity) {
  const uint32_t padded = ((n_cells + 255u) / 256u) * 256u;
  return std::min<uint32_t>(capacity, std::max<uint32_t>(256u, padded));
}

// Which halves of the dense flash-attn path run. KLLM_ATTN_DENSE_OFF turns both
// off (the historical switch); KLLM_ATTN_DENSE_MODE narrows it to one of them so
// the two instances can be judged apart:
//   "all" (default) | "batch" | "decode" | "off"
namespace {
bool dense_mode(const char* want) {
  static const bool off_env = std::getenv("KLLM_ATTN_DENSE_OFF") != nullptr;
  static const char* mode = std::getenv("KLLM_ATTN_DENSE_MODE");
  if (off_env) return false;
  if (!mode) return true;
  const std::string m = mode;
  if (m == "off") return false;
  if (m == "all") return true;
  return m == want;
}
}  // namespace

bool dense_decode_on() { return dense_mode("decode"); }
bool dense_batch_on() { return dense_mode("batch"); }

namespace {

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

// The dense flash-attn port reads the cache by context cell: it casts the first
// n_cells_read rows straight out of the cache and hides the rest behind the
// mask. A paged cache scatters blocks through the pool, so the two only agree
// while every block still sits in its own slot (slot[b] == b), which is the case
// until the pool starts evicting. `n_cells` is the cell count the caller is
// about to reach, so it also covers blocks the caller has not written yet:
// those are still unmapped (slot == -1), their pool rows are zeroed, and the
// selection mask never names them.
bool dense_pool_identity(const AttnState& st, uint32_t n_cells) {
  if (!st.paged()) return true;
  if (st.evictions != 0) return false;
  const uint32_t n_blocks = (n_cells + st.kpool - 1) / st.kpool;
  // Nothing may be evicted while the caller fills the cells it is counting.
  if (st.freelist.size() < n_blocks) return false;
  for (uint32_t b = 0; b < n_blocks; ++b) {
    if (b >= st.slot.size()) return false;
    const int32_t s = st.slot[b];
    if (s >= 0 && s != static_cast<int32_t>(b)) return false;
  }
  return true;
}

AttnConfig AttnConfig::from_meta(const GGUFSet& set) {
  AttnConfig cfg;
  cfg.n_embd = static_cast<uint32_t>(set.meta_u64_arch("embedding_length", 0));
  cfg.n_head = static_cast<uint32_t>(set.meta_u64_arch("attention.head_count", 0));
  cfg.n_head_kv = static_cast<uint32_t>(set.meta_u64_arch("attention.head_count_kv", 0));
  cfg.head_dim = static_cast<uint32_t>(set.meta_u64_arch("attention.key_length", 0));
  cfg.n_rot = static_cast<uint32_t>(set.meta_u64_arch("rope.dimension_count", 0));
  cfg.idx_dim = static_cast<uint32_t>(set.meta_u64_arch("attention.indexer.key_length", 0));
  cfg.idx_n_head = static_cast<uint32_t>(set.meta_u64_arch("attention.indexer.head_count", 0));
  cfg.idx_top_k = static_cast<uint32_t>(set.meta_u64_arch("attention.indexer.top_k", 0));
  const MetaValue* eps = set.meta_arch("attention.layer_norm_rms_epsilon");
  if (eps && (eps->type == MetaType::FLOAT32 || eps->type == MetaType::FLOAT64)) {
    cfg.eps = static_cast<float>(eps->f);
  }
  const MetaValue* fb = set.meta_arch("rope.freq_base");
  if (fb && (fb->type == MetaType::FLOAT32 || fb->type == MetaType::FLOAT64)) {
    cfg.freq_base = static_cast<float>(fb->f);
  }
  for (uint64_t r : u64_array(set, "attention.compress_ratios")) {
    cfg.compress_ratios.push_back(static_cast<uint32_t>(r));
  }

  if (cfg.n_embd == 0 || cfg.n_head == 0 || cfg.n_head_kv == 0 || cfg.head_dim == 0 ||
      cfg.n_rot > cfg.head_dim || cfg.n_rot % 2 != 0 || cfg.n_head % cfg.n_head_kv != 0 ||
      cfg.idx_dim == 0 || cfg.idx_n_head == 0 || cfg.idx_top_k == 0 ||
      cfg.compress_ratios.empty()) {
    throw std::runtime_error("attention metadata missing or inconsistent");
  }
  return cfg;
}

AttnState::Spill::~Spill() {
  if (fd >= 0) ::close(fd);
}

void AttnState::ensure_device(Backend& be) {
  if (pinned && pinned_be == &be) return;
  if (be.kind() == DeviceKind::Vulkan) {
    auto attach = [&be](KvRows& r, std::unique_ptr<Buffer>& slot) {
      if (r.bytes() == 0) {
        slot.reset();
        return;
      }
      auto buf = be.alloc(r.bytes());
      if (r.base() != nullptr) std::memcpy(buf->data(), r.base(), r.bytes());
      r.adopt(buf->data());
      slot = std::move(buf);
    };
    attach(k, k_dev);
    attach(v, v_dev);
    attach(idx_k, idx_k_dev);
    attach(pooled, pooled_dev);
    pinned = true;
    pinned_be = &be;
    return;
  }
  if (pinned && pinned_be) {
    pinned_be->synchronize();
    if (pinned_be->kind() == DeviceKind::Vulkan) {
      k_dev.reset();
      v_dev.reset();
      idx_k_dev.reset();
      pooled_dev.reset();
    } else {
      pinned_be->unregister_host(k.base());
      pinned_be->unregister_host(v.base());
      pinned_be->unregister_host(idx_k.base());
      pinned_be->unregister_host(pooled.base());
    }
  }
  be.register_host(k.base(), k.bytes());
  be.register_host(v.base(), v.bytes());
  be.register_host(idx_k.base(), idx_k.bytes());
  be.register_host(pooled.base(), pooled.bytes());
  pinned = true;
  pinned_be = &be;
}

void AttnState::reset(const AttnConfig& cfg, uint32_t kpool_, uint32_t cap,
                      uint32_t first_pos_, KvRows::Format fmt, uint32_t pool_blocks_) {
  if (kpool_ == 0) throw std::runtime_error("attention state needs a non-zero pool size");
  // Paging is F32-only, and the pool must cover the identity regime (every cell
  // up to idx_top_k is read every token there) plus the recency blocks and the
  // block being written, or eviction would have nothing evictable.
  const uint64_t need = std::min<uint64_t>(cap, cfg.idx_top_k) + 9 * kpool_;
  const uint32_t new_pool_blocks =
      (fmt == KvRows::Format::F32 && pool_blocks_ > 0 &&
       static_cast<uint64_t>(pool_blocks_) * kpool_ >= need)
          ? pool_blocks_
          : 0;
  const uint64_t rows = new_pool_blocks != 0
                            ? static_cast<uint64_t>(new_pool_blocks) * kpool_ * cfg.n_head_kv
                            : static_cast<uint64_t>(cap) * cfg.n_head_kv;
  const uint64_t idx_rows = idx_ring_off() ? cap : 2 * kpool_;
  const uint64_t pooled_rows = cap / kpool_ + 1;
  const bool same_shape =
      pool_blocks == new_pool_blocks && k.rows() == rows && k.width() == cfg.head_dim &&
      k.format() == fmt && v.rows() == rows && v.width() == cfg.head_dim && v.format() == fmt &&
      idx_k.rows() == idx_rows && idx_k.width() == cfg.idx_dim &&
      idx_k.format() == KvRows::Format::F32 && pooled.rows() == pooled_rows &&
      pooled.width() == cfg.idx_dim && pooled.format() == KvRows::Format::F32 &&
      k.base() != nullptr;
  if (same_shape) {
    // Reuse the allocations and their host registrations: a reset starts a new
    // sequence, it does not change the cache geometry, and pinning the fixed
    // paged pools again costs as much as a whole prompt prefill.
    capacity = cap;
    this->first_pos = first_pos_;
    n_kv = 0;
    kpool = kpool_;
    f16_rows = 0;
    scores.clear();
    cells.clear();
    if (paged()) {
      block_bytes = static_cast<uint64_t>(kpool_) * cfg.n_head_kv * cfg.head_dim * sizeof(float);
      if (!spill) {
        char path[] = "/tmp/kllm_kv_XXXXXX";
        spill = std::make_shared<Spill>();
        spill->fd = ::mkstemp(path);
        if (spill->fd < 0) throw std::runtime_error("cannot create KV spill file");
        ::unlink(path);
#ifdef F_NOCACHE
        ::fcntl(spill->fd, F_NOCACHE, 1);
#endif
      }
      spill->buffer.resize(2 * block_bytes);
      const size_t nb = cap / kpool_ + 2;
      slot.assign(nb, -1);
      dirty.assign(nb, false);
      tick.assign(nb, 0);
      freelist.resize(pool_blocks);
      for (uint32_t i = 0; i < pool_blocks; ++i) {
        freelist[i] = static_cast<int32_t>(pool_blocks - 1 - i);
      }
      page_tick = 0;
      written_blocks = 0;
      faults = 0;
      evictions = 0;
      block_lookups = 0;
      block_hits = 0;
    } else {
      spill.reset();
      slot.clear();
    }
    return;
  }
  if (pinned && pinned_be) {
    pinned_be->synchronize();
    pinned_be->unregister_host(k.base());
    pinned_be->unregister_host(v.base());
    pinned_be->unregister_host(idx_k.base());
    pinned_be->unregister_host(pooled.base());
  }
  pinned = false;
  pinned_be = nullptr;
  k_f16.reset();
  v_f16.reset();
  f16_be = nullptr;
  f16_rows = 0;
  capacity = cap;
  this->first_pos = first_pos_;
  n_kv = 0;
  kpool = kpool_;
  pool_blocks = new_pool_blocks;
  k.reset(rows, cfg.head_dim, fmt);
  v.reset(rows, cfg.head_dim, fmt);
  // The indexer caches stay F32: the pooled rows are read by the host scorer,
  // and the raw keys only live until their block pools, so a 2*kpool-row ring
  // holds them instead of one row per context position.
  idx_k.reset(idx_rows, cfg.idx_dim, KvRows::Format::F32);
  pooled.reset(pooled_rows, cfg.idx_dim, KvRows::Format::F32);
  scores.clear();
  cells.clear();
  if (paged()) {
    block_bytes = static_cast<uint64_t>(kpool_) * cfg.n_head_kv * cfg.head_dim * sizeof(float);
    char path[] = "/tmp/kllm_kv_XXXXXX";
    spill = std::make_shared<Spill>();
    spill->buffer.resize(2 * block_bytes);
    spill->fd = ::mkstemp(path);
    if (spill->fd < 0) throw std::runtime_error("cannot create KV spill file");
    ::unlink(path);
    // Bypass the page cache. At high fault churn the spill writes hundreds of
    // MB/s; cached dirty pages pile up between kernel flushes and balloon the
    // process footprint until jetsam kills it (observed on both M6 and M4).
#ifdef F_NOCACHE
    ::fcntl(spill->fd, F_NOCACHE, 1);
#endif
    const size_t nb = cap / kpool_ + 2;
    slot.assign(nb, -1);
    dirty.assign(nb, false);
    tick.assign(nb, 0);
    freelist.resize(pool_blocks);
    for (uint32_t i = 0; i < pool_blocks; ++i) {
      freelist[i] = static_cast<int32_t>(pool_blocks - 1 - i);
    }
    page_tick = 0;
    written_blocks = 0;
    faults = 0;
    evictions = 0;
    block_lookups = 0;
    block_hits = 0;
  } else {
    spill.reset();
    slot.clear();
  }
}

void AttnState::update_f16_views(Backend& be, uint32_t rows, uint32_t width) {
  if (f16_be != &be) {
    k_f16.reset();
    v_f16.reset();
    f16_rows = 0;
    f16_be = &be;
  }
  const size_t row_bytes = static_cast<size_t>(width) * sizeof(uint16_t);
  if (!k_f16 || k_f16->size() < static_cast<size_t>(rows) * row_bytes) {
    uint64_t cells = paged() ? static_cast<uint64_t>(pool_blocks) * kpool : capacity;
    if (be.kind() == DeviceKind::Metal) {
      const uint64_t previous = k_f16 ? k_f16->size() / row_bytes : 0;
      cells = std::min(cells, std::max<uint64_t>(256, std::max<uint64_t>(rows, 2 * previous)));
    }
    const size_t bytes = static_cast<size_t>(cells) * row_bytes;
    auto key = be.alloc(bytes);
    auto value = be.alloc(bytes);
    be.fill_zero(key->data(), bytes);
    be.fill_zero(value->data(), bytes);
    if (k_f16) {
      be.blit_device(key->data(), k_f16->data(), static_cast<size_t>(f16_rows) * row_bytes);
      be.blit_device(value->data(), v_f16->data(), static_cast<size_t>(f16_rows) * row_bytes);
    }
    k_f16 = std::move(key);
    v_f16 = std::move(value);
  }
  if (rows > f16_rows) {
    const size_t offset = static_cast<size_t>(f16_rows) * width;
    const uint32_t count = (rows - f16_rows) * width;
    be.kv_quant_row_f16(static_cast<const float*>(k.base()) + offset,
                         static_cast<uint8_t*>(k_f16->data()) + offset * sizeof(uint16_t), count);
    be.kv_quant_row_f16(static_cast<const float*>(v.base()) + offset,
                         static_cast<uint8_t*>(v_f16->data()) + offset * sizeof(uint16_t), count);
    f16_rows = rows;
  }
}

namespace {

// One pool slot per indexer block, shared by the k and v pools. The GQA kernels
// index rows by the "cell" numbers they are handed, so handing them pool-slot
// cells instead of context cells reads the pool with no kernel change at all.
struct Pager {
  static uint64_t map_cell(const AttnState& st, uint32_t cell) {
    const uint32_t b = cell / st.kpool;
    if (st.slot[b] < 0) {
      char msg[128];
      std::snprintf(msg, sizeof(msg), "map of absent block %u (cell %u, n_kv %u)", b, cell,
                    st.n_kv);
      throw std::runtime_error(msg);
    }
    return static_cast<uint64_t>(st.slot[b]) * st.kpool + cell % st.kpool;
  }

  static void write_exact(int fd, const uint8_t* src, uint64_t bytes, uint64_t off) {
    while (bytes > 0) {
      const ssize_t n = ::pwrite(fd, src, static_cast<size_t>(bytes), static_cast<off_t>(off));
      if (n <= 0) throw std::runtime_error("KV spill write failed");
      src += n;
      off += n;
      bytes -= n;
    }
  }
  static void read_exact(int fd, uint8_t* dst, uint64_t bytes, uint64_t off) {
    while (bytes > 0) {
      const ssize_t n = ::pread(fd, dst, static_cast<size_t>(bytes), static_cast<off_t>(off));
      if (n <= 0) throw std::runtime_error("KV spill read failed");
      dst += n;
      off += n;
      bytes -= n;
    }
  }

  static void spill_block(Backend& be, AttnState& st, uint32_t b) {
    if (!st.dirty[b]) return;
    // The block's device writes must be retired before the host reads them.
    // Eviction runs at the selection read-back, where the GPU is already idle;
    // this waits out the head-skipped prefill case.
    be.sync_accounting();
    const uint64_t soff = static_cast<uint64_t>(st.slot[b]) * st.block_bytes;
    const uint64_t boff = static_cast<uint64_t>(b) * 2 * st.block_bytes;
    uint8_t* buffer = st.spill->buffer.data();
    // Contiguous K/V records need only one uncached read per fault.
    std::memcpy(buffer, static_cast<const uint8_t*>(st.k.base()) + soff, st.block_bytes);
    std::memcpy(buffer + st.block_bytes, static_cast<const uint8_t*>(st.v.base()) + soff,
                st.block_bytes);
    write_exact(st.spill->fd, buffer, 2 * st.block_bytes, boff);
    st.dirty[b] = false;
  }

  // Frees the coldest resident block outside the protected range, which covers
  // the recency blocks and the one being written.
  static int32_t evict_one(Backend& be, AttnState& st, uint32_t protect_from) {
    uint32_t victim = UINT32_MAX;
    uint64_t coldest = UINT64_MAX;
    for (uint32_t b = 0; b < protect_from && b < st.slot.size(); ++b) {
      if (st.slot[b] >= 0 && st.tick[b] < coldest) {
        coldest = st.tick[b];
        victim = b;
      }
    }
    if (victim == UINT32_MAX) throw std::runtime_error("KV pool has no evictable block");
    spill_block(be, st, victim);
    const int32_t s = st.slot[victim];
    st.slot[victim] = -1;
    ++st.evictions;
    return s;
  }

  // `fresh` marks a block the write path is starting for the first time: it
  // gets a slot but no file read, because its bytes do not exist yet.
  static void ensure_block(Backend& be, AttnState& st, uint32_t b, uint32_t n_pool0,
                           bool fresh = false) {
    if (st.slot[b] >= 0) {
      st.tick[b] = std::max(st.tick[b], ++st.page_tick);
      return;
    }
    const uint32_t protect_from = n_pool0 > 8 ? n_pool0 - 8 : 0;
    int32_t s;
    if (!st.freelist.empty()) {
      s = st.freelist.back();
      st.freelist.pop_back();
    } else {
      s = evict_one(be, st, protect_from);
    }
    if (!fresh) {
      const uint64_t soff = static_cast<uint64_t>(s) * st.block_bytes;
      const uint64_t boff = static_cast<uint64_t>(b) * 2 * st.block_bytes;
      uint8_t* buffer = st.spill->buffer.data();
      read_exact(st.spill->fd, buffer, 2 * st.block_bytes, boff);
      std::memcpy(static_cast<uint8_t*>(st.k.base()) + soff, buffer, st.block_bytes);
      std::memcpy(static_cast<uint8_t*>(st.v.base()) + soff, buffer + st.block_bytes,
                  st.block_bytes);
      ++st.faults;
    }
    st.slot[b] = s;
    st.dirty[b] = fresh;
    st.tick[b] = std::max(st.tick[b], ++st.page_tick);
  }
};

}  // namespace

AttnLayer::AttnLayer(const GGUFSet& set, const WeightStore& store, uint32_t layer,
                     const AttnConfig& cfg)
    : cfg_(cfg), layer_(layer) {
  const std::string p = "blk." + std::to_string(layer) + ".";
  q_ = set.find(p + "attn_q.weight");
  k_ = set.find(p + "attn_k.weight");
  v_ = set.find(p + "attn_v.weight");
  o_ = set.find(p + "attn_output.weight");
  const TensorInfo* q_norm = set.find(p + "attn_q_norm.weight");
  const TensorInfo* k_norm = set.find(p + "attn_k_norm.weight");
  idx_q_proj_ = set.find(p + "indexer.q_proj.weight");
  idx_k_proj_ = set.find(p + "indexer.k_proj.weight");
  const TensorInfo* idx_q_norm = set.find(p + "indexer.q_norm.weight");
  const TensorInfo* idx_k_norm = set.find(p + "indexer.k_norm.weight");
  if (!q_ || !k_ || !v_ || !o_ || !q_norm || !k_norm) {
    throw std::runtime_error("layer " + std::to_string(layer) + " is not an attention layer");
  }
  if (!idx_q_proj_ || !idx_k_proj_ || !idx_q_norm || !idx_k_norm) {
    throw std::runtime_error("layer " + std::to_string(layer) + " has no QSA indexer");
  }
  if (layer >= cfg.compress_ratios.size() || cfg.compress_ratios[layer] < 2) {
    throw std::runtime_error("layer " + std::to_string(layer) +
                             " has no compress ratio in the metadata");
  }
  kpool_ = cfg.compress_ratios[layer];

  if (q_->dims[0] != cfg.n_embd || q_->dims[1] != 2 * cfg.q_dim()) {
    throw std::runtime_error("unexpected attn_q shape in layer " + std::to_string(layer));
  }
  if (k_->dims[0] != cfg.n_embd || k_->dims[1] != cfg.kv_dim() ||
      v_->dims[0] != cfg.n_embd || v_->dims[1] != cfg.kv_dim()) {
    throw std::runtime_error("unexpected attn_k/attn_v shape in layer " + std::to_string(layer));
  }
  if (o_->dims[0] != cfg.q_dim() || o_->dims[1] != cfg.n_embd) {
    throw std::runtime_error("unexpected attn_output shape in layer " + std::to_string(layer));
  }
  if (q_norm->type != GGMLType::F32 || q_norm->dims[0] != cfg.head_dim ||
      k_norm->type != GGMLType::F32 || k_norm->dims[0] != cfg.head_dim) {
    throw std::runtime_error("unexpected q/k norm shape in layer " + std::to_string(layer));
  }
  if (idx_k_proj_->dims[0] != cfg.n_embd || idx_k_proj_->dims[1] != cfg.idx_dim) {
    throw std::runtime_error("unexpected indexer.k_proj shape in layer " + std::to_string(layer));
  }
  if (idx_q_proj_->dims[0] != cfg.n_embd || idx_q_proj_->dims[1] != cfg.idx_dim * cfg.idx_n_head) {
    throw std::runtime_error("unexpected indexer.q_proj shape in layer " + std::to_string(layer));
  }
  if (idx_q_norm->type != GGMLType::F32 || idx_q_norm->dims[0] != cfg.idx_dim ||
      idx_k_norm->type != GGMLType::F32 || idx_k_norm->dims[0] != cfg.idx_dim) {
    throw std::runtime_error("unexpected indexer norm shape in layer " + std::to_string(layer));
  }

  if (store.mapped()) {
    q_norm_ = static_cast<const float*>(store.tensor_data(*q_norm));
    k_norm_ = static_cast<const float*>(store.tensor_data(*k_norm));
    idx_q_norm_ = static_cast<const float*>(store.tensor_data(*idx_q_norm));
    idx_k_norm_ = static_cast<const float*>(store.tensor_data(*idx_k_norm));
  } else {
    auto load = [&store](const TensorInfo& ti, std::vector<float>& buf) {
      buf.resize(ti.nbytes / sizeof(float));
      store.read(ti.shard, ti.file_offset, ti.nbytes, buf.data());
      return buf.data();
    };
    q_norm_ = load(*q_norm, q_norm_host_);
    k_norm_ = load(*k_norm, k_norm_host_);
    idx_q_norm_ = load(*idx_q_norm, idx_q_norm_host_);
    idx_k_norm_ = load(*idx_k_norm, idx_k_norm_host_);
  }
}

const uint32_t* AttnLayer::select_cells(Backend& be, const float* query, AttnState& st,
                                       uint32_t n_cells, uint32_t& n_sel,
                                       bool paged_device) const {
  Scratch& s = scratch_;
  const uint32_t n_pool = n_cells / kpool_;
  const bool identity = n_pool <= cfg_.idx_top_k / kpool_;
  const bool trace = std::getenv("KLLM_TRACE_SELECT") != nullptr;
  const bool fa_off = attn_fa_off();
  // The selection keeps exactly the top pools plus the incomplete tail, which is
  // what the reference's ggml_top_k + top_k_mask produces.
  constexpr uint32_t recent = 0;
  s.selection_device = false;
  st.n_kv = n_cells;
  st.scores.clear();
  if (identity) {
    st.cells.resize(n_cells);
    std::iota(st.cells.begin(), st.cells.end(), 0u);
  } else {
    const uint32_t n_top = std::min(n_pool, cfg_.idx_top_k / kpool_);
    const size_t bytes = static_cast<size_t>(n_pool) * sizeof(float);
    if (!s.scores || s.scores->size() < bytes) {
      s.scores = be.alloc(std::max<uint64_t>(bytes, s.scores ? 2 * s.scores->size() : bytes));
    }
    be.idx_scores_device(query, st.pooled.base(), n_pool, cfg_.idx_dim, cfg_.idx_n_head,
                          cfg_.idx_scale(), static_cast<float*>(s.scores->data()));
    n_sel = n_top * kpool_ + n_cells % kpool_;
    // Paging only changes where a cell lives, not which cells are selected;
    // while the pool still maps blocks identically the device selector can run
    // exactly as it does for a full cache (no block has to be faulted in).
    const bool select_on_device =
        be.has_idx_select() && !trace && !fa_off &&
        (!st.paged() || (paged_device && dense_pool_identity(st, n_cells)));
    if (select_on_device) {
      const size_t cell_bytes = static_cast<size_t>(n_sel) * sizeof(uint32_t);
      if (!s.cells || s.cells->size() < cell_bytes) s.cells = be.alloc(cell_bytes);
      be.idx_select_device(static_cast<const float*>(s.scores->data()), n_pool, n_top,
                            kpool_, n_cells, recent, static_cast<uint32_t*>(s.cells->data()));
      st.cells.clear();
      s.selection_device = true;
      return static_cast<const uint32_t*>(s.cells->data());
    }
    st.scores.resize(n_pool);
    be.copy_to_host(st.scores.data(), s.scores->data(), bytes);
    std::vector<uint32_t> order(n_pool);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + n_top, order.end(),
                      [&](uint32_t a, uint32_t b) {
                        if (st.scores[a] != st.scores[b]) return st.scores[a] > st.scores[b];
                        return a < b;
                      });
    st.cells.clear();
    st.cells.reserve(n_sel);
    for (uint32_t i = 0; i < n_top; ++i) {
      for (uint32_t j = 0; j < kpool_; ++j) st.cells.push_back(order[i] * kpool_ + j);
    }
    for (uint32_t j = 0; j < n_cells % kpool_; ++j) st.cells.push_back(n_cells - 1 - j);
    if (trace) {
      const auto found = std::find(order.begin(), order.begin() + n_top, n_pool - 1);
      const std::string rank = found == order.begin() + n_top
                                   ? "MISSING" : std::to_string(found - order.begin());
      std::fprintf(stderr, "select layer %u: n_pool %u n_top %u n_tail %u  rank %s\n",
                   layer_, n_pool, n_top, n_cells % kpool_, rank.c_str());
      const bool present = std::find(st.cells.begin(), st.cells.end(),
                                      (n_pool - 1) * kpool_) != st.cells.end();
      std::fprintf(stderr, "cells layer %u: newest block %s  n_sel %zu\n", layer_,
                   present ? "present" : "ABSENT", st.cells.size());
    }
  }
  n_sel = static_cast<uint32_t>(st.cells.size());
  if (!st.paged()) return st.cells.data();
  if (!identity) {
    for (uint32_t c : st.cells) {
      const uint32_t b = c / kpool_;
      if (st.tick[b] != UINT64_MAX) {
        ++st.block_lookups;
        if (st.slot[b] >= 0) ++st.block_hits;
        st.tick[b] = UINT64_MAX;
      }
    }
    for (uint32_t c : st.cells) Pager::ensure_block(be, st, c / kpool_, n_pool);
    for (uint32_t c : st.cells) st.tick[c / kpool_] = ++st.page_tick;
  }
  s.mapped_cells.resize(n_sel);
  for (uint32_t i = 0; i < n_sel; ++i) {
    s.mapped_cells[i] = static_cast<uint32_t>(Pager::map_cell(st, st.cells[i]));
  }
  return s.mapped_cells.data();
}

const float* AttnLayer::forward(Backend& be, TensorCache& cache, const float* x, float* out,
                        AttnState& st, uint32_t pos) const {
  const uint32_t hd = cfg_.head_dim;
  const uint32_t nh = cfg_.n_head;
  const uint32_t nkv = cfg_.n_head_kv;
  const uint32_t idx_dim = cfg_.idx_dim;
  const uint32_t idx_h = cfg_.idx_n_head;
  const uint32_t kpool = kpool_;

  auto t = std::chrono::steady_clock::now();
  auto since = [&t](double& into) {
    const auto n = std::chrono::steady_clock::now();
    into += std::chrono::duration<double>(n - t).count();
    t = n;
  };
  ++calls_;
  const AttnTimes before = times_;

  const uint64_t want_rows = st.paged() ? static_cast<uint64_t>(st.pool_blocks) * kpool * nkv
                                      : static_cast<uint64_t>(st.capacity) * nkv;
  if (st.k.rows() != want_rows || st.k.width() != hd ||
      st.v.rows() != want_rows || st.v.width() != hd ||
      st.idx_k.rows() != (idx_ring_off() ? st.capacity : 2 * kpool) ||
      st.idx_k.width() != idx_dim ||
      st.pooled.rows() != st.capacity / kpool + 1 || st.pooled.width() != idx_dim) {
    throw std::runtime_error("attention state has the wrong size");
  }
  if (st.n_kv >= st.capacity) throw std::runtime_error("attention cache is full");
  if (pos != st.first_pos + st.n_kv) {
    throw std::runtime_error("attention positions must be contiguous");
  }

  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.batch > 0) {
    // The prefill window is over; give the window planes back instead of
    // carrying them through every decode token.
    s.bx.reset(); s.bidx_q.reset(); s.bq.reset(); s.bqn.reset(); s.bgate.reset();
    s.bidx_qn.reset(); s.bax.reset(); s.bout.reset(); s.bidx_k.reset();
    s.bkrow.reset(); s.bvrow.reset();
    s.batch = 0;
  }
  if (!s.q) {
    s.idx_k = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
    s.idx_q = be.alloc(static_cast<uint64_t>(idx_dim) * idx_h * sizeof(float));
    s.q = be.alloc(2ull * cfg_.q_dim() * sizeof(float));
    s.k = be.alloc(static_cast<uint64_t>(cfg_.kv_dim()) * sizeof(float));
    s.v = be.alloc(static_cast<uint64_t>(cfg_.kv_dim()) * sizeof(float));
    s.attn = be.alloc(static_cast<uint64_t>(cfg_.q_dim()) * sizeof(float));
    s.dx = be.alloc(static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
    s.ax = be.alloc(static_cast<uint64_t>(cfg_.q_dim()) * sizeof(float));
  }

  // Every projection of this layer reads the same x, so x goes up once and all
  // five matvecs plus their read-backs ride in one command buffer. Running them
  // one at a time costs a device round trip per call, and 18 of those per layer
  // was most of the layer's time.
  const float* dx = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.dx->data(), x,
                            static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
    dx = static_cast<const float*>(s.dx->data());
  }

  // Up to idx_top_k cells the indexer keeps every block, so its selection is the
  // identity and its scores are never read. Then nothing in this layer needs the
  // host at all: the projections write straight into the caches, the norms and
  // the rope run on the device, and the layer's only wait is the router's.
  const uint32_t n_cells0 = st.n_kv + 1;
  const uint32_t n_pool0 = n_cells0 / kpool;
  const bool identity = n_pool0 <= cfg_.idx_top_k / kpool;
  const bool kv_q8 = st.k.format() == KvRows::Format::Q8_0;
  const bool kv_q4 = st.k.format() == KvRows::Format::Q4_0;
  const bool kv_f16 = st.k.format() == KvRows::Format::F16;
  const bool kv_quant = kv_q8 || kv_q4 || kv_f16;
  // A long context no longer selects every cell, so the layer also needs the
  // indexer's scores on the device; without them it falls back to the host loop.
  const bool fa_off = attn_fa_off();
  if (fa_off && (kv_quant || st.paged())) {
    throw std::runtime_error("the -fa off attention path needs an unpaged F32 KV cache");
  }
  const bool dense_pool_ok = !st.paged() || dense_pool_identity(st, n_cells0);
  const bool on_device = be.has_attn_prep() &&
                         (fa_off ? be.has_attn_nofa()
                                 : (be.has_gqa_attention() &&
                                    (!kv_quant || (kv_q8 && be.has_kv_quant_row()) ||
                                     (kv_q4 && be.has_kv_quant_row_q4()) ||
                                     (kv_f16 && be.has_kv_quant_row_f16())))) &&
                         (identity || ((be.kind() != DeviceKind::Cuda ||
                                        (!kv_quant && dense_pool_ok)) &&
                                       be.has_idx_scores(idx_dim, idx_h, 1)));
  if (fa_off && !on_device) {
    throw std::runtime_error("the -fa off attention path needs the Metal attn_nofa kernels");
  }
  if (on_device) {
    st.ensure_device(be);
    if (!s.qn) {
      s.qn = be.alloc(static_cast<uint64_t>(cfg_.q_dim()) * sizeof(float));
      s.gate = be.alloc(static_cast<uint64_t>(cfg_.q_dim()) * sizeof(float));
      s.idx_qn = be.alloc(static_cast<uint64_t>(idx_dim) * idx_h * sizeof(float));
      s.q_norm = be.alloc(static_cast<uint64_t>(hd) * sizeof(float));
      s.k_norm = be.alloc(static_cast<uint64_t>(hd) * sizeof(float));
      s.idx_q_norm = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
      s.idx_k_norm = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
      be.copy_to_device(s.q_norm->data(), q_norm_, static_cast<uint64_t>(hd) * sizeof(float));
      be.copy_to_device(s.k_norm->data(), k_norm_, static_cast<uint64_t>(hd) * sizeof(float));
      be.copy_to_device(s.idx_q_norm->data(), idx_q_norm_,
                        static_cast<uint64_t>(idx_dim) * sizeof(float));
      be.copy_to_device(s.idx_k_norm->data(), idx_k_norm_,
                        static_cast<uint64_t>(idx_dim) * sizeof(float));
    }

    // A quantised cache cannot be written as floats, so the row is built here
    // and packed into the cache's blocks once it is normed and rotated.
    if (st.paged()) {
      const uint32_t b = st.n_kv / kpool;
      const bool fresh = b >= st.written_blocks;
      if (st.slot[b] < 0 && st.freelist.empty()) be.synchronize();
      Pager::ensure_block(be, st, b, n_pool0, fresh);
      if (fresh) st.written_blocks = b + 1;
      st.dirty[b] = true;
    }
    const uint64_t krow_idx =
        (st.paged() ? Pager::map_cell(st, st.n_kv) : static_cast<uint64_t>(st.n_kv)) * nkv;
    if (kv_quant && !s.krow) {
      s.krow = be.alloc(static_cast<uint64_t>(cfg_.kv_dim()) * sizeof(float));
      s.vrow = be.alloc(static_cast<uint64_t>(cfg_.kv_dim()) * sizeof(float));
    }
    float* krow = kv_quant ? static_cast<float*>(s.krow->data()) : st.k.row_ptr(krow_idx);
    float* vrow = kv_quant ? static_cast<float*>(s.vrow->data()) : st.v.row_ptr(krow_idx);
    float* ikrow = st.idx_k.row_ptr(idx_ring_off() ? st.n_kv : st.n_kv % (2 * kpool));
    // All five projections read the same dx, so the four small ones run on
    // the auxiliary stream beside the wide q projection.
    const bool par = be.aux_fork();
    if (par) {
      be.matvec_device(idx_k_proj_->type, cache.get(be, *idx_k_proj_), dx, ikrow, idx_dim,
                       cfg_.n_embd);
      be.matvec_device(idx_q_proj_->type, cache.get(be, *idx_q_proj_), dx, s.idx_q->data(),
                       idx_dim * idx_h, cfg_.n_embd);
      be.matvec_device(k_->type, cache.get(be, *k_), dx, krow, cfg_.kv_dim(), cfg_.n_embd);
      be.matvec_device(v_->type, cache.get(be, *v_), dx, vrow, cfg_.kv_dim(), cfg_.n_embd);
      be.aux_return();
    }
    be.matvec_device(q_->type, cache.get(be, *q_), dx, s.q->data(), 2ull * cfg_.q_dim(),
                     cfg_.n_embd);
    if (par) {
      be.aux_join();
    } else {
      be.matvec_device(idx_k_proj_->type, cache.get(be, *idx_k_proj_), dx, ikrow, idx_dim,
                       cfg_.n_embd);
      be.matvec_device(idx_q_proj_->type, cache.get(be, *idx_q_proj_), dx, s.idx_q->data(),
                       idx_dim * idx_h, cfg_.n_embd);
      be.matvec_device(k_->type, cache.get(be, *k_), dx, krow, cfg_.kv_dim(), cfg_.n_embd);
      be.matvec_device(v_->type, cache.get(be, *v_), dx, vrow, cfg_.kv_dim(), cfg_.n_embd);
    }
    since(times_.proj_seconds);

    // q carries the output gate in its second half, so its rows are 2 * head_dim
    // apart; k and the indexer query are normed where they already are.
    if (!be.attn_norm_rope(static_cast<const float*>(s.q->data()),
                           static_cast<const float*>(s.q_norm->data()),
                           static_cast<float*>(s.qn->data()), static_cast<float*>(s.gate->data()),
                           nh, hd, 2 * hd, true, cfg_.eps, cfg_.n_rot, cfg_.freq_base,
                           static_cast<float>(pos), 1u)) {
      be.attn_head_norm(static_cast<const float*>(s.q->data()),
                        static_cast<const float*>(s.q_norm->data()),
                        static_cast<float*>(s.qn->data()), static_cast<float*>(s.gate->data()), nh,
                        hd, 2 * hd, true, cfg_.eps);
      be.attn_rope(static_cast<float*>(s.qn->data()), nh, hd, cfg_.n_rot, cfg_.freq_base,
                   static_cast<float>(pos));
    }
    if (!be.attn_norm_rope(krow, static_cast<const float*>(s.k_norm->data()), krow, nullptr, nkv,
                           hd, hd, false, cfg_.eps, cfg_.n_rot, cfg_.freq_base,
                           static_cast<float>(pos), 1u)) {
      be.attn_head_norm(krow, static_cast<const float*>(s.k_norm->data()), krow, nullptr, nkv, hd,
                        hd, false, cfg_.eps);
      be.attn_rope(krow, nkv, hd, cfg_.n_rot, cfg_.freq_base, static_cast<float>(pos));
    }
    if (kv_q8) {
      be.kv_quant_row(krow, st.k.row_raw(krow_idx), cfg_.kv_dim());
      be.kv_quant_row(vrow, st.v.row_raw(krow_idx), cfg_.kv_dim());
    } else if (kv_q4) {
      be.kv_quant_row_q4(krow, st.k.row_raw(krow_idx), cfg_.kv_dim());
      be.kv_quant_row_q4(vrow, st.v.row_raw(krow_idx), cfg_.kv_dim());
    } else if (kv_f16) {
      be.kv_quant_row_f16(krow, st.k.row_raw(krow_idx), cfg_.kv_dim());
      be.kv_quant_row_f16(vrow, st.v.row_raw(krow_idx), cfg_.kv_dim());
    }
    if (!be.attn_norm_rope(static_cast<const float*>(s.idx_q->data()),
                           static_cast<const float*>(s.idx_q_norm->data()),
                           static_cast<float*>(s.idx_qn->data()), nullptr, idx_h, idx_dim, idx_dim,
                           false, cfg_.eps, cfg_.n_rot, cfg_.freq_base,
                           static_cast<float>(pos), 1u)) {
      be.attn_head_norm(static_cast<const float*>(s.idx_q->data()),
                        static_cast<const float*>(s.idx_q_norm->data()),
                        static_cast<float*>(s.idx_qn->data()), nullptr, idx_h, idx_dim, idx_dim,
                        false, cfg_.eps);
      be.attn_rope(static_cast<float*>(s.idx_qn->data()), idx_h, idx_dim, cfg_.n_rot,
                   cfg_.freq_base, static_cast<float>(pos));
    }

    // The pooled key of a block is only read once the selection is real, but it
    // is cheap and has to exist for every block that ever completes.
    if (n_cells0 % kpool == 0) {
      const uint32_t p = n_pool0 - 1;
      be.idx_pool(static_cast<const float*>(
                      st.idx_k.row_raw(idx_ring_off() ? p * kpool : (p * kpool) % (2 * kpool))),
                  static_cast<const float*>(s.idx_k_norm->data()),
                  static_cast<float*>(st.pooled.base()), idx_dim, kpool, cfg_.n_rot, p,
                  cfg_.eps, cfg_.freq_base, static_cast<float>(st.first_pos + p * kpool));
    }

    uint32_t n_sel = 0;
    const uint32_t* cell_arg = select_cells(be, static_cast<const float*>(s.idx_qn->data()),
                                           st, n_cells0, n_sel, dense_pool_ok);
    since(times_.idx_seconds);
    const bool dense_one = dense_decode_on() && !fa_off && !kv_q8 && !kv_q4 && !kv_f16 &&
                           be.has_gqa_attention_dense() && dense_pool_identity(st, n_cells0);
    if (fa_off) {
      be.attn_nofa(static_cast<const float*>(s.qn->data()), st.k.base(), st.v.base(), cell_arg,
                   n_sel, llama_n_kv(n_cells0, st.capacity), nh, nkv, hd, cfg_.kq_scale(),
                   static_cast<const float*>(s.gate->data()), static_cast<float*>(s.ax->data()));
    } else if (dense_one) {
      // The reference's decode step: one query, n_kv padded to a multiple of 256
      // and a [n_kv][1] selection mask, i.e. flash_attn_ext_f16<256,256,1,8>.
      const uint32_t off[2] = {0u, n_sel};
      const bool f16_view = be.has_gqa_attention_dense_f16() && dense_pool_ok;
      const void* dense_k = st.k.base();
      const void* dense_v = st.v.base();
      if (f16_view) {
        st.update_f16_views(be, n_cells0, cfg_.kv_dim());
        dense_k = st.k_f16->data();
        dense_v = st.v_f16->data();
      }
      be.gqa_attention_dense(static_cast<const float*>(s.qn->data()), dense_k, dense_v,
                             cell_arg, off, 1, llama_n_kv(n_cells0, st.capacity), n_cells0, nh,
                             nkv, hd, cfg_.kq_scale(), static_cast<const float*>(s.gate->data()),
                             static_cast<float*>(s.ax->data()), f16_view,
                             qsa_n_sel_bound(n_cells0, kpool, cfg_.idx_top_k));
    } else {
      be.gqa_attention(static_cast<const float*>(s.qn->data()), st.k.base(), st.v.base(),
                       cell_arg, n_sel, nh, nkv, hd,
                       cfg_.kq_scale(), static_cast<const float*>(s.gate->data()),
                       static_cast<float*>(s.ax->data()), kv_q8, kv_q4, kv_f16);
    }
    since(times_.gqa_seconds);
    be.matvec_device(o_->type, cache.get(be, *o_), static_cast<const float*>(s.ax->data()),
                     s.attn->data(), cfg_.n_embd, cfg_.q_dim());
    if (out) {
      be.copy_to_host_async(out, s.attn->data(),
                            static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
      if (s.selection_device) {
        st.cells.resize(n_sel);
        st.scores.resize(n_pool0);
        be.copy_to_host_async(st.cells.data(), cell_arg, n_sel * sizeof(uint32_t));
        be.copy_to_host_async(st.scores.data(), s.scores->data(), n_pool0 * sizeof(float));
      }
      be.set_sync_tag("attn out a");
      be.synchronize();
      if (s.selection_device) {
        st.cells.erase(std::find(st.cells.begin(), st.cells.end(), UINT32_MAX), st.cells.end());
      }
    }
    since(times_.wait_seconds);
    const AttnTimes after = times_;
    last_ = AttnTimes{after.proj_seconds - before.proj_seconds,
                      after.wait_seconds - before.wait_seconds,
                      after.idx_seconds - before.idx_seconds,
                      after.gqa_seconds - before.gqa_seconds};
    return static_cast<const float*>(s.attn->data());
  }

  be.matvec_device(idx_k_proj_->type, cache.get(be, *idx_k_proj_), dx, s.idx_k->data(),
                   idx_dim, cfg_.n_embd);
  be.matvec_device(idx_q_proj_->type, cache.get(be, *idx_q_proj_), dx, s.idx_q->data(),
                   idx_dim * idx_h, cfg_.n_embd);
  be.matvec_device(q_->type, cache.get(be, *q_), dx, s.q->data(), 2ull * cfg_.q_dim(),
                   cfg_.n_embd);
  be.matvec_device(k_->type, cache.get(be, *k_), dx, s.k->data(), cfg_.kv_dim(), cfg_.n_embd);
  be.matvec_device(v_->type, cache.get(be, *v_), dx, s.v->data(), cfg_.kv_dim(), cfg_.n_embd);

  std::vector<float>& kraw = s.hkraw;
  std::vector<float>& qidx = s.hqidx;
  std::vector<float>& qfull = s.hqfull;
  std::vector<float>& kcur = s.hkcur;
  std::vector<float>& vcur = s.hvcur;
  kraw.resize(idx_dim);
  qidx.resize(static_cast<size_t>(idx_dim) * idx_h);
  qfull.resize(2ull * cfg_.q_dim());
  kcur.resize(cfg_.kv_dim());
  vcur.resize(cfg_.kv_dim());
  be.copy_to_host_async(kraw.data(), s.idx_k->data(), kraw.size() * sizeof(float));
  be.copy_to_host_async(qidx.data(), s.idx_q->data(), qidx.size() * sizeof(float));
  be.copy_to_host_async(qfull.data(), s.q->data(), qfull.size() * sizeof(float));
  be.copy_to_host_async(kcur.data(), s.k->data(), kcur.size() * sizeof(float));
  be.copy_to_host_async(vcur.data(), s.v->data(), vcur.size() * sizeof(float));
  since(times_.proj_seconds);
  be.set_sync_tag("attn readback");
  be.synchronize();
  since(times_.wait_seconds);

  // --- indexer key, cached raw: the pooling and the norm both happen later ---
  const uint32_t cell = st.n_kv;
  st.idx_k.store(idx_ring_off() ? cell : cell % (2 * kpool), kraw.data());

  const uint32_t n_cells = cell + 1;
  const uint32_t n_pool = n_cells / kpool;
  const uint32_t n_tail = n_cells % kpool;

  if (n_tail == 0) {
    // This token completes a block: mean of the block's raw keys, normed, then
    // rotated to the block's first cell.
    const uint32_t p = n_pool - 1;
    std::vector<float>& mean = s.hmean;
    std::vector<float>& row = s.hrow;
    mean.assign(idx_dim, 0.0f);
    row.resize(idx_dim);
    for (uint32_t j = 0; j < kpool; ++j) {
      st.idx_k.load(idx_ring_off() ? p * kpool + j : (p * kpool) % (2 * kpool) + j,
                    row.data());
      for (uint32_t i = 0; i < idx_dim; ++i) mean[i] += row[i];
    }
    for (uint32_t i = 0; i < idx_dim; ++i) mean[i] /= static_cast<float>(kpool);
    rms_norm(mean.data(), idx_k_norm_, mean.data(), idx_dim, cfg_.eps);
    rope_neox(mean.data(), 1, idx_dim, cfg_.n_rot, cfg_.freq_base,
              static_cast<float>(st.first_pos + p * kpool));
    st.pooled.store(p, mean.data());
  }

  // --- indexer query: per-head RMSNorm then rope at this token's position ---
  for (uint32_t h = 0; h < idx_h; ++h) {
    rms_norm(qidx.data() + static_cast<size_t>(h) * idx_dim, idx_q_norm_,
             qidx.data() + static_cast<size_t>(h) * idx_dim, idx_dim, cfg_.eps);
  }
  rope_neox(qidx.data(), idx_h, idx_dim, cfg_.n_rot, cfg_.freq_base, static_cast<float>(pos));

  // --- lightning indexer: sum over heads of relu(q . k) / sqrt(idx_dim) ---
  const float w_idx = cfg_.idx_scale();
  st.scores.assign(n_pool, 0.0f);
  for (uint32_t p = 0; p < n_pool; ++p) {
    float acc = 0.0f;
    for (uint32_t h = 0; h < idx_h; ++h) {
      const float* qh = qidx.data() + static_cast<size_t>(h) * idx_dim;
      acc += std::max(st.pooled.dot(p, qh), 0.0f) * w_idx;
    }
    st.scores[p] = acc;
  }

  // --- selection: the best blocks, then the incomplete tail ---
  const uint32_t n_top = std::min(n_pool, cfg_.idx_top_k / kpool);
  std::vector<uint32_t> order(n_pool);
  std::iota(order.begin(), order.end(), 0u);
  std::partial_sort(order.begin(), order.begin() + n_top, order.end(),
                    [&](uint32_t a, uint32_t b) {
                      if (st.scores[a] != st.scores[b]) return st.scores[a] > st.scores[b];
                      return a < b;
                    });
  st.cells.clear();
  st.cells.reserve(static_cast<size_t>(kpool) * n_top + n_tail);
  for (uint32_t i = 0; i < n_top; ++i) {
    const uint32_t p = order[i];
    for (uint32_t j = 0; j < kpool; ++j) st.cells.push_back(p * kpool + j);
  }
  for (uint32_t j = 0; j < n_tail; ++j) st.cells.push_back(cell - j);

  // --- q/k/v projections; q carries the output gate in its second half ---
  std::vector<float>& q = s.hq;
  std::vector<float>& gate = s.hgate;
  q.resize(cfg_.q_dim());
  gate.resize(cfg_.q_dim());
  for (uint32_t h = 0; h < nh; ++h) {
    const float* src = qfull.data() + static_cast<size_t>(h) * 2 * hd;
    rms_norm(src, q_norm_, q.data() + static_cast<size_t>(h) * hd, hd, cfg_.eps);
    std::memcpy(gate.data() + static_cast<size_t>(h) * hd, src + hd, hd * sizeof(float));
  }
  for (uint32_t h = 0; h < nkv; ++h) {
    rms_norm(kcur.data() + static_cast<size_t>(h) * hd, k_norm_,
             kcur.data() + static_cast<size_t>(h) * hd, hd, cfg_.eps);
  }
  rope_neox(q.data(), nh, hd, cfg_.n_rot, cfg_.freq_base, static_cast<float>(pos));
  rope_neox(kcur.data(), nkv, hd, cfg_.n_rot, cfg_.freq_base, static_cast<float>(pos));

  if (st.paged()) {
    const uint32_t b = cell / kpool;
    const bool fresh = b >= st.written_blocks;
    Pager::ensure_block(be, st, b, n_pool, fresh);
    if (fresh) st.written_blocks = b + 1;
    st.dirty[b] = true;
  }
  const uint64_t store_cell = st.paged() ? Pager::map_cell(st, cell) : static_cast<uint64_t>(cell);
  for (uint32_t h = 0; h < nkv; ++h) {
    st.k.store(store_cell * nkv + h, kcur.data() + static_cast<size_t>(h) * hd);
    st.v.store(store_cell * nkv + h, vcur.data() + static_cast<size_t>(h) * hd);
  }
  st.n_kv = n_cells;
  since(times_.idx_seconds);

  // --- GQA attention over the selected cells only ---
  const float kq_scale = cfg_.kq_scale();
  const uint32_t group = cfg_.group();
  const size_t n_sel = st.cells.size();

  std::vector<uint32_t> hcells;
  const uint32_t* hcell_arg = st.cells.data();
  if (st.paged()) {
    // Protect the whole selection while it faults in: a later ensure must not
    // evict a block an earlier ensure just brought back.
    for (uint32_t c : st.cells) st.tick[c / kpool] = UINT64_MAX;
    for (uint32_t c : st.cells) Pager::ensure_block(be, st, c / kpool, n_pool);
    for (uint32_t c : st.cells) st.tick[c / kpool] = ++st.page_tick;
    hcells.resize(st.cells.size());
    for (size_t i = 0; i < st.cells.size(); ++i) {
      hcells[i] = static_cast<uint32_t>(Pager::map_cell(st, st.cells[i]));
    }
    hcell_arg = hcells.data();
  }

  // The caches are wrapped in place once per allocation; reset() reallocates
  // them, which is why the flag lives on the state and not on the layer.
  const bool want_device = be.has_gqa_attention() && st.k.format() == KvRows::Format::F32;
  if (want_device) st.ensure_device(be);
  if (want_device && st.pinned) {
    be.gqa_attention(q.data(), st.k.base(), st.v.base(), hcell_arg,
                     static_cast<uint32_t>(n_sel), nh, nkv, hd, kq_scale, gate.data(),
                     static_cast<float*>(s.ax->data()), false, false);
    since(times_.gqa_seconds);
    be.matvec_device(o_->type, cache.get(be, *o_), static_cast<const float*>(s.ax->data()),
                     s.attn->data(), cfg_.n_embd, cfg_.q_dim());
    if (out) {
      be.copy_to_host_async(out, s.attn->data(),
                            static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
      be.set_sync_tag("attn out b");
      be.synchronize();
    }
    since(times_.wait_seconds);
    last_.proj_seconds = times_.proj_seconds - before.proj_seconds;
    last_.wait_seconds = times_.wait_seconds - before.wait_seconds;
    last_.idx_seconds = times_.idx_seconds - before.idx_seconds;
    last_.gqa_seconds = times_.gqa_seconds - before.gqa_seconds;
    return static_cast<const float*>(s.attn->data());
  }

  std::vector<float>& logits = s.hlogits;
  std::vector<float>& attn = s.hattn;
  logits.resize(n_sel);
  attn.resize(cfg_.q_dim());
  const bool kv_f32 = st.k.format() == KvRows::Format::F32 &&
                      st.v.format() == KvRows::Format::F32 &&
                      st.k.width() == hd && st.v.width() == hd;
  const float* kb = kv_f32 ? static_cast<const float*>(st.k.base()) : nullptr;
  const float* vb = kv_f32 ? static_cast<const float*>(st.v.base()) : nullptr;
  for (uint32_t h = 0; h < nh; ++h) {
    const uint32_t kvh = h / group;
    const float* qh = q.data() + static_cast<size_t>(h) * hd;
    float mx = -INFINITY;
    for (size_t i = 0; i < n_sel; ++i) {
      if (kv_f32) {
        const float* kr = kb + (static_cast<uint64_t>(hcell_arg[i]) * nkv + kvh) * hd;
        float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t d = 0;
        for (; d + 8 <= hd; d += 8)
          for (uint32_t k = 0; k < 8; ++k) a[k] += kr[d + k] * qh[d + k];
        float dot = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
        for (; d < hd; ++d) dot += kr[d] * qh[d];
        logits[i] = dot * kq_scale;
      } else {
        const uint64_t hc = st.paged() ? Pager::map_cell(st, st.cells[i])
                                       : static_cast<uint64_t>(st.cells[i]);
        logits[i] = st.k.dot(hc * nkv + kvh, qh) * kq_scale;
      }
      mx = std::max(mx, logits[i]);
    }
    double sum = 0.0;
    for (size_t i = 0; i < n_sel; ++i) {
      logits[i] = std::exp(logits[i] - mx);
      sum += logits[i];
    }
    float* o = attn.data() + static_cast<size_t>(h) * hd;
    std::fill(o, o + hd, 0.0f);
    for (size_t i = 0; i < n_sel; ++i) {
      const float wgt = static_cast<float>(logits[i] / sum);
      if (kv_f32) {
        const float* vr = vb + (static_cast<uint64_t>(hcell_arg[i]) * nkv + kvh) * hd;
        for (uint32_t d = 0; d < hd; ++d) o[d] += wgt * vr[d];
      } else {
        const uint64_t vc = st.paged() ? Pager::map_cell(st, st.cells[i])
                                       : static_cast<uint64_t>(st.cells[i]);
        st.v.axpy(vc * nkv + kvh, wgt, o);
      }
    }
  }
  for (size_t i = 0; i < attn.size(); ++i) attn[i] *= sigmoid(gate[i]);
  since(times_.gqa_seconds);

  be.copy_to_device_async(s.ax->data(), attn.data(), attn.size() * sizeof(float));
  be.matvec_device(o_->type, cache.get(be, *o_), static_cast<const float*>(s.ax->data()),
                   s.attn->data(), cfg_.n_embd, cfg_.q_dim());
  if (out) {
    be.copy_to_host_async(out, s.attn->data(), static_cast<uint64_t>(cfg_.n_embd) * sizeof(float));
    be.set_sync_tag("attn out c");
    be.synchronize();
  }
  since(times_.wait_seconds);
  last_.proj_seconds = times_.proj_seconds - before.proj_seconds;
  last_.wait_seconds = times_.wait_seconds - before.wait_seconds;
  last_.idx_seconds = times_.idx_seconds - before.idx_seconds;
  last_.gqa_seconds = times_.gqa_seconds - before.gqa_seconds;
  return static_cast<const float*>(s.attn->data());
}

void AttnLayer::prepare_batch(Backend& be, uint32_t n_tokens) const {
  const uint32_t hd = cfg_.head_dim;
  const uint32_t q_dim = cfg_.q_dim();
  const uint32_t idx_dim = cfg_.idx_dim;
  const uint32_t idx_h = cfg_.idx_n_head;
  Scratch& s = scratch_;
  if (s.be != &be || s.batch < n_tokens) {
    s = Scratch{};
    s.be = &be;
    s.batch = n_tokens;
    s.bx = be.alloc(static_cast<uint64_t>(n_tokens) * cfg_.n_embd * sizeof(float));
    s.bidx_q = be.alloc(static_cast<uint64_t>(n_tokens) * idx_dim * idx_h * sizeof(float));
    s.bq = be.alloc(static_cast<uint64_t>(n_tokens) * 2 * q_dim * sizeof(float));
    s.bqn = be.alloc(static_cast<uint64_t>(n_tokens) * q_dim * sizeof(float));
    s.bgate = be.alloc(static_cast<uint64_t>(n_tokens) * q_dim * sizeof(float));
    s.bidx_qn = be.alloc(static_cast<uint64_t>(n_tokens) * idx_dim * idx_h * sizeof(float));
    s.bax = be.alloc(static_cast<uint64_t>(n_tokens) * q_dim * sizeof(float));
    s.bout = be.alloc(static_cast<uint64_t>(n_tokens) * cfg_.n_embd * sizeof(float));
    s.bidx_k = be.alloc(static_cast<uint64_t>(n_tokens) * idx_dim * sizeof(float));
    const uint64_t kv_window_bytes = static_cast<uint64_t>(n_tokens) * cfg_.kv_dim() * sizeof(float);
    s.bkrow = be.alloc(kv_window_bytes);
    s.bvrow = be.alloc(kv_window_bytes);
  }
  if (!s.q_norm) {
    s.q_norm = be.alloc(static_cast<uint64_t>(hd) * sizeof(float));
    s.k_norm = be.alloc(static_cast<uint64_t>(hd) * sizeof(float));
    s.idx_q_norm = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
    s.idx_k_norm = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
    be.copy_to_device(s.q_norm->data(), q_norm_, static_cast<uint64_t>(hd) * sizeof(float));
    be.copy_to_device(s.k_norm->data(), k_norm_, static_cast<uint64_t>(hd) * sizeof(float));
    be.copy_to_device(s.idx_q_norm->data(), idx_q_norm_,
                      static_cast<uint64_t>(idx_dim) * sizeof(float));
    be.copy_to_device(s.idx_k_norm->data(), idx_k_norm_,
                      static_cast<uint64_t>(idx_dim) * sizeof(float));
  }
}

const float* AttnLayer::forward_batch(Backend& be, TensorCache& cache, const float* x,
                                      uint32_t n_tokens, AttnState& st, uint32_t pos) const {
  const bool trace = std::getenv("KLLM_TRACE_ATTN_BATCH") != nullptr;
  if (n_tokens == 0 || n_tokens > 64) return nullptr;
  // The windowed path is the flash-attention one; -fa off is a per-token path.
  if (attn_fa_off()) return nullptr;
  const uint32_t hd = cfg_.head_dim;
  const uint32_t nh = cfg_.n_head;
  const uint32_t nkv = cfg_.n_head_kv;
  const uint32_t idx_dim = cfg_.idx_dim;
  const uint32_t idx_h = cfg_.idx_n_head;
  const uint32_t kpool = kpool_;
  const uint32_t q_dim = cfg_.q_dim();

  const uint64_t want_rows = st.paged() ? static_cast<uint64_t>(st.pool_blocks) * kpool * nkv
                                      : static_cast<uint64_t>(st.capacity) * nkv;
  if (st.k.rows() != want_rows || st.k.width() != hd ||
      st.v.rows() != want_rows || st.v.width() != hd ||
      st.idx_k.rows() != (idx_ring_off() ? st.capacity : 2 * kpool) ||
      st.idx_k.width() != idx_dim ||
      st.pooled.rows() != st.capacity / kpool + 1 || st.pooled.width() != idx_dim) {
    throw std::runtime_error("attention state has the wrong size");
  }
  if (pos != st.first_pos + st.n_kv) {
    throw std::runtime_error("attention positions must be contiguous");
  }
  // Everything below writes to the caches and advances n_kv, so the checks that
  // can send the caller back to forward() all have to happen first.
  if (st.n_kv + n_tokens > st.capacity) {
    if (trace) std::fprintf(stderr, "attn_batch: capacity\n");
    return nullptr;
  }
  const bool kv_q8 = st.k.format() == KvRows::Format::Q8_0;
  const bool kv_q4 = st.k.format() == KvRows::Format::Q4_0;
  const bool kv_f16 = st.k.format() == KvRows::Format::F16;
  const bool kv_quant = kv_q8 || kv_q4 || kv_f16;
  // A quantised cache packs rows, and a paged cache scatters them through the
  // block table; both build the window in scratch and store row by row.
  const bool win_scratch = kv_quant || st.paged();
  if (!be.has_attn_prep() || !be.has_gqa_attention() ||
      (kv_q8 && !be.has_kv_quant_row()) || (kv_q4 && !be.has_kv_quant_row_q4()) ||
      (kv_f16 && !be.has_kv_quant_row_f16())) {
    if (trace) std::fprintf(stderr, "attn_batch: backend\n");
    return nullptr;
  }
  // CUDA learned selection is supported by the scalar attention chain only.
  if ((be.kind() == DeviceKind::Cuda || !be.has_idx_scores(idx_dim, idx_h, n_tokens)) &&
      (st.n_kv + n_tokens) / kpool > cfg_.idx_top_k / kpool) {
    if (trace) std::fprintf(stderr, "attn_batch: indexer backend\n");
    return nullptr;
  }

  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.batch < n_tokens) {
    s.batch = n_tokens;
    s.bx = be.alloc(static_cast<uint64_t>(n_tokens) * cfg_.n_embd * sizeof(float));
    s.bidx_q = be.alloc(static_cast<uint64_t>(n_tokens) * idx_dim * idx_h * sizeof(float));
    s.bq = be.alloc(static_cast<uint64_t>(n_tokens) * 2 * q_dim * sizeof(float));
    s.bqn = be.alloc(static_cast<uint64_t>(n_tokens) * q_dim * sizeof(float));
    s.bgate = be.alloc(static_cast<uint64_t>(n_tokens) * q_dim * sizeof(float));
    s.bidx_qn = be.alloc(static_cast<uint64_t>(n_tokens) * idx_dim * idx_h * sizeof(float));
    s.bax = be.alloc(static_cast<uint64_t>(n_tokens) * q_dim * sizeof(float));
    s.bout = be.alloc(static_cast<uint64_t>(n_tokens) * cfg_.n_embd * sizeof(float));
    s.bidx_k = be.alloc(static_cast<uint64_t>(n_tokens) * idx_dim * sizeof(float));
  }
  st.ensure_device(be);
  if (!s.q_norm) {
    s.q_norm = be.alloc(static_cast<uint64_t>(hd) * sizeof(float));
    s.k_norm = be.alloc(static_cast<uint64_t>(hd) * sizeof(float));
    s.idx_q_norm = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
    s.idx_k_norm = be.alloc(static_cast<uint64_t>(idx_dim) * sizeof(float));
    be.copy_to_device(s.q_norm->data(), q_norm_, static_cast<uint64_t>(hd) * sizeof(float));
    be.copy_to_device(s.k_norm->data(), k_norm_, static_cast<uint64_t>(hd) * sizeof(float));
    be.copy_to_device(s.idx_q_norm->data(), idx_q_norm_,
                      static_cast<uint64_t>(idx_dim) * sizeof(float));
    be.copy_to_device(s.idx_k_norm->data(), idx_k_norm_,
                      static_cast<uint64_t>(idx_dim) * sizeof(float));
  }

  const float* dx = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.bx->data(), x,
                            static_cast<uint64_t>(n_tokens) * cfg_.n_embd * sizeof(float));
    dx = static_cast<const float*>(s.bx->data());
  }

  // Raw indexer keys need a window plane because their cache is a ring.
  be.matvec_batch_device_queued(idx_k_proj_->type, cache.get(be, *idx_k_proj_), dx,
                                idx_ring_off() ? static_cast<void*>(st.idx_k.row_ptr(st.n_kv))
                                               : s.bidx_k->data(),
                                idx_dim, cfg_.n_embd, n_tokens);
  be.matvec_batch_device_queued(idx_q_proj_->type, cache.get(be, *idx_q_proj_), dx,
                                s.bidx_q->data(), idx_dim * idx_h, cfg_.n_embd, n_tokens);
  be.matvec_batch_device_queued(q_->type, cache.get(be, *q_), dx, s.bq->data(), 2 * q_dim,
                                cfg_.n_embd, n_tokens);
  // A quantised cache cannot take the projection's floats, so the window is
  // built beside it and packed row by row once each one is normed and rotated.
  const uint64_t kv_window_bytes = static_cast<uint64_t>(n_tokens) * cfg_.kv_dim() * sizeof(float);
  if (win_scratch && (!s.bkrow || s.bkrow->size() < kv_window_bytes)) {
    s.bkrow = be.alloc(kv_window_bytes);
    s.bvrow = be.alloc(kv_window_bytes);
  }
  float* kwin = win_scratch ? static_cast<float*>(s.bkrow->data())
                            : st.k.row_ptr(static_cast<uint64_t>(st.n_kv) * nkv);
  float* vwin = win_scratch ? static_cast<float*>(s.bvrow->data())
                            : st.v.row_ptr(static_cast<uint64_t>(st.n_kv) * nkv);
  if (kv_quant) {
    // KV packing amplifies rounding differences between batch and single projections.
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float* xt = dx + static_cast<size_t>(t) * cfg_.n_embd;
      be.matvec_device(k_->type, cache.get(be, *k_), xt,
                       kwin + static_cast<size_t>(t) * cfg_.kv_dim(), cfg_.kv_dim(), cfg_.n_embd);
      be.matvec_device(v_->type, cache.get(be, *v_), xt,
                       vwin + static_cast<size_t>(t) * cfg_.kv_dim(), cfg_.kv_dim(), cfg_.n_embd);
    }
  } else {
    be.matvec_batch_device_queued(k_->type, cache.get(be, *k_), dx, kwin, cfg_.kv_dim(),
                                  cfg_.n_embd, n_tokens);
    be.matvec_batch_device_queued(v_->type, cache.get(be, *v_), dx, vwin, cfg_.kv_dim(),
                                  cfg_.n_embd, n_tokens);
  }

  float* q = static_cast<float*>(s.bq->data());
  float* qn = static_cast<float*>(s.bqn->data());
  float* gate = static_cast<float*>(s.bgate->data());
  float* iq = static_cast<float*>(s.bidx_q->data());
  float* iqn = static_cast<float*>(s.bidx_qn->data());
  float* ax = static_cast<float*>(s.bax->data());
  const uint32_t n_kv0 = st.n_kv;

  // The norm/rope step per token writes only that token's rows, so run the
  // whole window as one kernel per operand (q, k, indexer query) instead of
  // three launches per token. The fallback below stays per token when a
  // backend does not implement the window form.
  const bool q_prep_done =
      n_tokens > 1 &&
      be.attn_norm_rope_batch(q, static_cast<const float*>(s.q_norm->data()), qn, gate, nh, hd,
                             2 * hd, true, cfg_.eps, cfg_.n_rot, cfg_.freq_base,
                             static_cast<float>(pos), n_tokens, 2 * q_dim, q_dim, q_dim);
  const bool k_prep_done =
      n_tokens > 1 &&
      be.attn_norm_rope_batch(kwin, static_cast<const float*>(s.k_norm->data()), kwin, nullptr,
                             nkv, hd, hd, false, cfg_.eps, cfg_.n_rot, cfg_.freq_base,
                             static_cast<float>(pos), n_tokens, cfg_.kv_dim(), cfg_.kv_dim(), 0);
  const bool iq_prep_done =
      n_tokens > 1 &&
      be.attn_norm_rope_batch(iq, static_cast<const float*>(s.idx_q_norm->data()), iqn, nullptr,
                             idx_h, idx_dim, idx_dim, false, cfg_.eps, cfg_.n_rot,
                             cfg_.freq_base, static_cast<float>(pos), n_tokens,
                             idx_dim * idx_h, idx_dim * idx_h, 0);

  // Paged F32 cache: map the window's blocks up front and copy K/V in runs of
  // contiguous pool slots. The norm/rope window kernel has already queued the
  // K rows into kwin, so the copies can run before the per-token loop and the
  // loop only does indexer/selection/attention work.
  bool kv_paged_batched = false;
  if (st.paged() && !kv_quant && k_prep_done) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const uint32_t n_cells = n_kv0 + t + 1;
      const uint32_t block = (n_kv0 + t) / kpool;
      if (st.slot[block] < 0 && st.freelist.empty()) be.synchronize();
      Pager::ensure_block(be, st, block, n_cells / kpool, block >= st.written_blocks);
      st.dirty[block] = true;
      st.written_blocks = std::max(st.written_blocks, block + 1);
    }
    const uint32_t kv_dim = cfg_.kv_dim();
    uint32_t t = 0;
    while (t < n_tokens) {
      const uint64_t map0 = Pager::map_cell(st, n_kv0 + t);
      uint32_t len = 1;
      while (t + len < n_tokens && Pager::map_cell(st, n_kv0 + t + len) == map0 + len) ++len;
      const size_t bytes = static_cast<size_t>(len) * kv_dim * sizeof(float);
      be.blit_device(st.k.row_raw(map0 * nkv), kwin + static_cast<size_t>(t) * kv_dim, bytes);
      be.blit_device(st.v.row_raw(map0 * nkv), vwin + static_cast<size_t>(t) * kv_dim, bytes);
      t += len;
    }
    kv_paged_batched = true;
  }

  // The reference feeds a whole prompt ubatch through
  // flash_attn_ext_f16<256, 256, 8, 8, sparse>, which only happens for more than
  // four queries; below that llama.cpp keeps the ncols1 = 1 gather. Everything
  // else here is the gate that path applies: a host-side selection, an f32
  // cache, and a cache long enough for the sparse gather to pay off.
  const uint32_t n_kv_cells = static_cast<uint32_t>(st.k.rows() / nkv);
  const uint32_t n_sel_query = qsa_n_sel_bound(n_kv0 + n_tokens, kpool, cfg_.idx_top_k);
  const bool identity_last = (n_kv0 + n_tokens) / kpool <= cfg_.idx_top_k / kpool;
  const bool sel_host = identity_last || !be.has_idx_select() || st.paged();
  const bool sparse_gate = n_kv_cells >= std::max<uint32_t>(4096u, 2u * 8u * n_sel_query);
  static const bool batch_off_env = std::getenv("KLLM_ATTN_BATCH_FA_OFF") != nullptr;
  // The reference's real forward: n_kv padded to a multiple of 256, a dense
  // [n_kv][n_tokens] selection mask and flash_attn_ext_f16<256,256,ncols1,8>.
  // KLLM_ATTN_DENSE_MINTOK / KLLM_ATTN_DENSE_MAXTOK narrow the dense window
  // path to a window size, so the two instances it can reach can be judged
  // apart without editing code.
  static const char* mintok_env = std::getenv("KLLM_ATTN_DENSE_MINTOK");
  static const char* maxtok_env = std::getenv("KLLM_ATTN_DENSE_MAXTOK");
  const uint32_t dense_mintok = mintok_env ? std::strtoul(mintok_env, nullptr, 10) : 0u;
  const uint32_t dense_maxtok = maxtok_env ? std::strtoul(maxtok_env, nullptr, 10) : UINT32_MAX;
  const bool dense_attn = dense_batch_on() && be.has_gqa_attention_dense() && !kv_quant && sel_host &&
                          n_tokens >= dense_mintok && n_tokens <= dense_maxtok &&
                          dense_pool_identity(st, n_kv0 + n_tokens);
  const bool batch_attn = !batch_off_env && !dense_attn && be.has_gqa_attention_batch() &&
                          n_tokens > 4 && !kv_quant && sel_host &&
                          (sparse_gate || be.kind() == DeviceKind::Vulkan);
  std::vector<uint32_t> batch_cells;
  std::vector<uint32_t> batch_off;
  if (batch_attn || dense_attn) {
    batch_cells.reserve(static_cast<size_t>(n_tokens) * (n_kv0 + n_tokens));
    batch_off.reserve(n_tokens + 1);
  }

  for (uint32_t t = 0; t < n_tokens; ++t) {
    const uint32_t n_cells = n_kv0 + t + 1;
    float* krow = win_scratch ? kwin + static_cast<size_t>(t) * cfg_.kv_dim()
                              : st.k.row_ptr(static_cast<uint64_t>(n_kv0 + t) * nkv);
    const float p = static_cast<float>(pos + t);

    // Raw indexer keys go into the ring a block at a time: all tokens of the
    // current block land in one half of the 2*kpool ring and are read only when
    // that block pools at its end, so one copy per block replaces one per token.
    if (!idx_ring_off() && (t == 0 || (n_kv0 + t) % kpool == 0)) {
      const uint32_t in_block = (n_kv0 + t) % kpool;
      const uint32_t len = std::min<uint32_t>(kpool - in_block, n_tokens - t);
      be.blit_device(st.idx_k.row_raw((n_kv0 + t) % (2 * kpool)),
                     static_cast<const uint8_t*>(s.bidx_k->data()) +
                         static_cast<size_t>(t) * idx_dim * sizeof(float),
                     static_cast<size_t>(len) * idx_dim * sizeof(float));
    }

    // q carries the output gate in its second half, so its rows are 2 * head_dim
    // apart; k and the indexer query are normed where they already are.
    if (!q_prep_done &&
        !be.attn_norm_rope(q + static_cast<size_t>(t) * 2 * q_dim,
                           static_cast<const float*>(s.q_norm->data()),
                           qn + static_cast<size_t>(t) * q_dim,
                           gate + static_cast<size_t>(t) * q_dim, nh, hd, 2 * hd, true, cfg_.eps,
                           cfg_.n_rot, cfg_.freq_base, p, n_tokens)) {
      be.attn_head_norm(q + static_cast<size_t>(t) * 2 * q_dim,
                        static_cast<const float*>(s.q_norm->data()),
                        qn + static_cast<size_t>(t) * q_dim,
                        gate + static_cast<size_t>(t) * q_dim, nh, hd, 2 * hd, true, cfg_.eps);
      be.attn_rope(qn + static_cast<size_t>(t) * q_dim, nh, hd, cfg_.n_rot, cfg_.freq_base, p);
    }
    if (!k_prep_done &&
        !be.attn_norm_rope(krow, static_cast<const float*>(s.k_norm->data()), krow, nullptr, nkv,
                           hd, hd, false, cfg_.eps, cfg_.n_rot, cfg_.freq_base, p, n_tokens)) {
      be.attn_head_norm(krow, static_cast<const float*>(s.k_norm->data()), krow, nullptr, nkv, hd,
                        hd, false, cfg_.eps);
      be.attn_rope(krow, nkv, hd, cfg_.n_rot, cfg_.freq_base, p);
    }
    if (kv_q8) {
      be.kv_quant_row(krow, st.k.row_raw(static_cast<uint64_t>(n_kv0 + t) * nkv), cfg_.kv_dim());
      be.kv_quant_row(vwin + static_cast<size_t>(t) * cfg_.kv_dim(),
                      st.v.row_raw(static_cast<uint64_t>(n_kv0 + t) * nkv), cfg_.kv_dim());
    } else if (kv_q4) {
      be.kv_quant_row_q4(krow, st.k.row_raw(static_cast<uint64_t>(n_kv0 + t) * nkv),
                         cfg_.kv_dim());
      be.kv_quant_row_q4(vwin + static_cast<size_t>(t) * cfg_.kv_dim(),
                         st.v.row_raw(static_cast<uint64_t>(n_kv0 + t) * nkv), cfg_.kv_dim());
    } else if (kv_f16) {
      be.kv_quant_row_f16(krow, st.k.row_raw(static_cast<uint64_t>(n_kv0 + t) * nkv),
                          cfg_.kv_dim());
      be.kv_quant_row_f16(vwin + static_cast<size_t>(t) * cfg_.kv_dim(),
                          st.v.row_raw(static_cast<uint64_t>(n_kv0 + t) * nkv), cfg_.kv_dim());
    } else if (st.paged() && !kv_paged_batched) {
      const uint32_t block = (n_kv0 + t) / kpool;
      if (st.slot[block] < 0 && st.freelist.empty()) be.synchronize();
      Pager::ensure_block(be, st, block, n_cells / kpool, block >= st.written_blocks);
      st.dirty[block] = true;
      st.written_blocks = std::max(st.written_blocks, block + 1);
      const uint64_t prow = Pager::map_cell(st, n_kv0 + t) * nkv;
      be.blit_device(st.k.row_raw(prow), krow,
                     static_cast<size_t>(cfg_.kv_dim()) * sizeof(float));
      be.blit_device(st.v.row_raw(prow), vwin + static_cast<size_t>(t) * cfg_.kv_dim(),
                     static_cast<size_t>(cfg_.kv_dim()) * sizeof(float));
    }
    if (!iq_prep_done &&
        !be.attn_norm_rope(iq + static_cast<size_t>(t) * idx_dim * idx_h,
                           static_cast<const float*>(s.idx_q_norm->data()),
                           iqn + static_cast<size_t>(t) * idx_dim * idx_h, nullptr, idx_h, idx_dim,
                           idx_dim, false, cfg_.eps, cfg_.n_rot, cfg_.freq_base, p, n_tokens)) {
      be.attn_head_norm(iq + static_cast<size_t>(t) * idx_dim * idx_h,
                        static_cast<const float*>(s.idx_q_norm->data()),
                        iqn + static_cast<size_t>(t) * idx_dim * idx_h, nullptr, idx_h, idx_dim,
                        idx_dim, false, cfg_.eps);
      be.attn_rope(iqn + static_cast<size_t>(t) * idx_dim * idx_h, idx_h, idx_dim, cfg_.n_rot,
                   cfg_.freq_base, p);
    }

    // The pooled key of a block is only read once the selection is real, but it
    // is cheap and has to exist for every block that ever completes.
    if (n_cells % kpool == 0) {
      const uint32_t blk = n_cells / kpool - 1;
      be.idx_pool(static_cast<const float*>(st.idx_k.row_raw(
                      idx_ring_off() ? blk * kpool : (blk * kpool) % (2 * kpool))),
                  static_cast<const float*>(s.idx_k_norm->data()),
                  static_cast<float*>(st.pooled.base()), idx_dim, kpool, cfg_.n_rot, blk,
                  cfg_.eps, cfg_.freq_base, static_cast<float>(st.first_pos + blk * kpool));
    }

    uint32_t n_sel = 0;
    const uint32_t* cell_arg = select_cells(be, iqn + static_cast<size_t>(t) * idx_dim * idx_h,
                                           st, n_cells, n_sel);
    if (batch_attn || dense_attn) {
      batch_off.push_back(static_cast<uint32_t>(batch_cells.size()));
      batch_cells.insert(batch_cells.end(), cell_arg, cell_arg + n_sel);
    } else {
      be.gqa_attention(qn + static_cast<size_t>(t) * q_dim, st.k.base(), st.v.base(),
                       cell_arg, n_sel, nh, nkv, hd, cfg_.kq_scale(),
                       gate + static_cast<size_t>(t) * q_dim, ax + static_cast<size_t>(t) * q_dim,
                       kv_q8, kv_q4, kv_f16);
    }
  }

  if (dense_attn) {
    batch_off.push_back(static_cast<uint32_t>(batch_cells.size()));
    // llama_kv_cache::get_n_kv: the mask width is padded to a multiple of 256
    // and never below 256, so the graph stays constant across batches.
    const bool f16_view =
        be.has_gqa_attention_dense_f16() && dense_pool_identity(st, n_kv0 + n_tokens);
    const void* dense_k = st.k.base();
    const void* dense_v = st.v.base();
    if (f16_view) {
      st.update_f16_views(be, n_kv0 + n_tokens, cfg_.kv_dim());
      dense_k = st.k_f16->data();
      dense_v = st.v_f16->data();
    }
    be.gqa_attention_dense(qn, dense_k, dense_v, batch_cells.data(), batch_off.data(),
                           n_tokens, llama_n_kv(n_kv0 + n_tokens, st.capacity), n_kv0 + n_tokens,
                           nh, nkv, hd, cfg_.kq_scale(), gate, ax, f16_view,
                           qsa_n_sel_bound(n_kv0 + n_tokens, kpool, cfg_.idx_top_k));
    // KLLM_ATTN_DENSE_DIFF: replay the window through the sparse ncols1 = 8 path
    // and report how far the gated window output actually moved. This is the
    // whole hand-off (mask, F16 cast, gate, layout), not just the kernel.
    static const bool diff = std::getenv("KLLM_ATTN_DENSE_DIFF") != nullptr;
    if (diff && be.has_gqa_attention_batch()) {
      const size_t bytes = static_cast<size_t>(n_tokens) * q_dim * sizeof(float);
      std::unique_ptr<Buffer> tmp = be.alloc(bytes);
      if (n_tokens > 4) {
        be.gqa_attention_batch(qn, st.k.base(), st.v.base(), batch_cells.data(), batch_off.data(),
                               static_cast<uint32_t>(batch_cells.size()), n_tokens,
                               n_kv0 + n_tokens, n_sel_query, nh, nkv, hd, cfg_.kq_scale(), gate,
                               static_cast<float*>(tmp->data()), kv_q8, kv_q4, kv_f16);
      } else {
        // the baseline replays this window one query at a time
        for (uint32_t t = 0; t < n_tokens; ++t) {
          const uint32_t begin = batch_off[t];
          be.gqa_attention(qn + static_cast<size_t>(t) * q_dim, st.k.base(), st.v.base(),
                           batch_cells.data() + begin, batch_off[t + 1] - begin, nh, nkv, hd,
                           cfg_.kq_scale(), gate + static_cast<size_t>(t) * q_dim,
                           static_cast<float*>(tmp->data()) + static_cast<size_t>(t) * q_dim,
                           kv_q8, kv_q4, kv_f16);
        }
      }
      be.synchronize();
      std::vector<float> a(static_cast<size_t>(n_tokens) * q_dim);
      std::vector<float> b(a.size());
      be.copy_to_host(a.data(), ax, bytes);
      be.copy_to_host(b.data(), tmp->data(), bytes);
      double maxabs = 0.0, sq = 0.0, na = 0.0;
      for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        maxabs = std::max(maxabs, std::fabs(d));
        sq += d * d;
        na += static_cast<double>(a[i]) * a[i];
      }
      std::fprintf(stderr,
                   "ADIFF layer %u n_tokens=%u maxabs=%.6g rms=%.6g |ax|=%.6g rel=%.3e\n", layer_,
                   n_tokens, maxabs, std::sqrt(sq / static_cast<double>(a.size())),
                   std::sqrt(na / static_cast<double>(a.size())),
                   std::sqrt(na) > 0 ? maxabs / std::sqrt(na) : 0.0);
    }
    if (trace) {
      std::fprintf(stderr, "attn_batch: dense attention over %u tokens, %zu cells, n_kv %u\n",
                   n_tokens, batch_cells.size(), llama_n_kv(n_kv0 + n_tokens, st.capacity));
    }
  } else if (batch_attn) {
    batch_off.push_back(static_cast<uint32_t>(batch_cells.size()));
    // The reference reads the whole window as one ubatch, so its QSA selection
    // bound and therefore the kernel's n_kv_max come from the last token's cell
    // count, not from any single token's selection.
    be.gqa_attention_batch(qn, st.k.base(), st.v.base(), batch_cells.data(), batch_off.data(),
                           static_cast<uint32_t>(batch_cells.size()), n_tokens, n_kv0 + n_tokens,
                           n_sel_query, nh, nkv, hd, cfg_.kq_scale(), gate, ax, kv_q8, kv_q4,
                           kv_f16);
    if (trace) {
      std::fprintf(stderr, "attn_batch: batched attention over %u tokens, %zu cells, n_sel_query %u\n",
                   n_tokens, batch_cells.size(), n_sel_query);
    }
  }

  // KLLM_AX_DUMP=<dir>: write this window's attention output (post gate, pre
  // o_proj) to <dir>/L<layer>_T<n_tokens>.bin. Two runs that differ only in
  // which attention path the window took can then be diffed element-wise, which
  // is how a dense-only divergence is told apart from a shared-input bug.
  static const char* axdump = std::getenv("KLLM_AX_DUMP");
  if (axdump) {
    const size_t n = static_cast<size_t>(n_tokens) * q_dim;
    std::vector<float> h(n);
    be.synchronize();
    be.copy_to_host(h.data(), ax, n * sizeof(float));
    char path[512];
    std::snprintf(path, sizeof(path), "%s/L%03u_T%03u.bin", axdump, layer_, n_tokens);
    std::FILE* f = std::fopen(path, "wb");
    if (f) {
      std::fwrite(h.data(), sizeof(float), n, f);
      std::fclose(f);
    }
  }

  be.matvec_batch_device_queued(o_->type, cache.get(be, *o_), ax, s.bout->data(), cfg_.n_embd,
                                q_dim, n_tokens);
  if (trace) std::fprintf(stderr, "attn_batch: ran %u tokens\n", n_tokens);
  return static_cast<const float*>(s.bout->data());
}
}  // namespace kllm
