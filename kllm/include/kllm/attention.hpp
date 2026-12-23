#pragma once

#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/kv_rows.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

// Dense GQA attention with the QSA lightning indexer: the indexer scores every
// block of `kpool` cached tokens with one pooled key, keeps the best blocks and
// the incomplete tail, and attention runs over just those cells.
struct AttnConfig {
  uint32_t n_embd = 0;       // embedding_length
  uint32_t n_head = 0;       // attention.head_count
  uint32_t n_head_kv = 0;    // attention.head_count_kv
  uint32_t head_dim = 0;     // attention.key_length
  uint32_t n_rot = 0;        // rope.dimension_count
  uint32_t idx_dim = 0;      // indexer.key_length
  uint32_t idx_n_head = 0;   // indexer.head_count
  uint32_t idx_top_k = 0;    // indexer.top_k, in cells
  float eps = 1e-6f;
  float freq_base = 1e4f;
  // attention.compress_ratios, one entry per layer; 0 means no indexer.
  std::vector<uint32_t> compress_ratios;

  uint32_t kv_dim() const { return n_head_kv * head_dim; }
  uint32_t q_dim() const { return n_head * head_dim; }
  uint32_t group() const { return n_head / n_head_kv; }
  float kq_scale() const { return 1.0f / std::sqrt(static_cast<float>(head_dim)); }
  float idx_scale() const { return 1.0f / std::sqrt(static_cast<float>(idx_dim)); }

  static AttnConfig from_meta(const GGUFSet& set);
};

// One layer's caches. Positions are contiguous from `first_pos`, which is what
// makes a block's members and the incomplete tail plain index arithmetic.
struct AttnState {
  KvRows k;       // [n_kv * n_head_kv] rows of head_dim, or the block pool when paged
  KvRows v;       // same
  // Ring of 2*kpool rows of idx_dim holding the raw indexer keys. A row is only
  // read while its block pools, so positions map to rows modulo 2*kpool: a
  // completed block fills one contiguous half and the token being written lands
  // in the other, which keeps the pooling read clear of the projection write.
  KvRows idx_k;
  KvRows pooled;  // [n_kv / kpool + 1] rows of idx_dim, normed and rotated
  // Host diagnostics; queued device selection leaves these empty until read-back.
  std::vector<float> scores;
  std::vector<uint32_t> cells;

  uint32_t n_kv = 0;
  uint32_t first_pos = 0;
  uint32_t capacity = 0;
  // The caches are wrapped in place by the backend, which reset() invalidates by
  // reallocating, so the registration follows the allocation rather than the
  // engine's lifetime.
  bool pinned = false;
  Backend* pinned_be = nullptr;
  std::unique_ptr<Buffer> k_f16, v_f16;
  Backend* f16_be = nullptr;
  uint32_t f16_rows = 0;
  // Vulkan submissions are much cheaper with backend-allocated buffers than
  // with imported host pointers, so on that backend the KV rows live in
  // mapped backend buffers and are adopted by KvRows.
  std::unique_ptr<Buffer> k_dev, v_dev, idx_k_dev, pooled_dev;
  void ensure_device(Backend& be);
  void update_f16_views(Backend& be, uint32_t rows, uint32_t width);

  // Block paging (F32 only): k/v hold a pool of pool_blocks indexer blocks
  // instead of the whole context. An evicted block is written bit-exact to a
  // sparse spill file and faults back in when the selection needs it, so the
  // values — and the generation trajectory — are identical to a full cache.
  uint32_t pool_blocks = 0;
  uint32_t kpool = 0;
  uint64_t block_bytes = 0;
  struct Spill {
    int fd = -1;
    std::vector<uint8_t> buffer;
    ~Spill();
  };
  std::shared_ptr<Spill> spill;
  // One table for k and v together: a block occupies the same slot in both
  // pools, so one mapped cell array feeds the GQA's two cache bindings.
  std::vector<int32_t> slot;   // block -> pool slot, -1 = not resident
  std::vector<int32_t> freelist;
  std::vector<bool> dirty;     // resident bytes not yet in the file
  std::vector<uint64_t> tick;
  uint64_t page_tick = 0;
  uint32_t written_blocks = 0;  // blocks started by the write path at least once
  uint64_t faults = 0, evictions = 0;
  uint64_t block_lookups = 0, block_hits = 0;
  bool paged() const { return pool_blocks != 0; }

  void reset(const AttnConfig& cfg, uint32_t kpool, uint32_t capacity,
             uint32_t first_pos = 0, KvRows::Format fmt = KvRows::Format::F32,
             uint32_t pool_blocks = 0);
};

// Where one attention layer's host time goes. The waits are separate because a
// device-side attention would remove them along with the loops.
struct AttnTimes {
  double proj_seconds = 0.0;  // issuing the projections and queueing the read-backs
  double wait_seconds = 0.0;  // the synchronize() calls
  double idx_seconds = 0.0;   // indexer keys, pooling, scores, selection, rope
  double gqa_seconds = 0.0;   // the k.dot / softmax / v.axpy loops
};

class AttnLayer {
 public:
  // `layer` must carry attn_q/k/v and the indexer tensors. Throws otherwise.
  AttnLayer(const GGUFSet& set, const WeightStore& store, uint32_t layer,
            const AttnConfig& cfg);

  uint32_t layer() const { return layer_; }
  uint32_t n_embd() const { return cfg_.n_embd; }
  uint32_t kpool() const { return kpool_; }
  void prepare_batch(Backend& be, uint32_t n_tokens) const;
  GGMLType q_type() const { return q_->type; }
  GGMLType k_type() const { return k_->type; }
  GGMLType v_type() const { return v_->type; }
  GGMLType o_type() const { return o_->type; }
  GGMLType idx_q_type() const { return idx_q_proj_->type; }
  GGMLType idx_k_type() const { return idx_k_proj_->type; }

  // Accumulated over every forward() since the last reset_times().
  // Accumulated over every forward() since the last reset_times(), and what the
  // most recent forward() added to it.
  AttnTimes& times() const { return times_; }
  const AttnTimes& last() const { return last_; }
  void reset_times() const { times_ = AttnTimes{}; last_ = AttnTimes{}; calls_ = 0; }
  uint64_t calls() const { return calls_; }

  // out = wo * (attention(x) * sigmoid(gate(x)))
  // `pos` must be `st.first_pos + st.n_kv`; the token is appended to the cache.
  // A null `out` leaves the projection on the device and does not wait.
  const float* forward(Backend& be, TensorCache& cache, const float* x, float* out,
                       AttnState& st, uint32_t pos) const;

  // Windowed projections; packed KV retains single-token K/V arithmetic.
  // Returns null when the layer cannot take the device path for every token in
  // the window, and then nothing has been written, so the caller has to fall
  // back to forward() per token.
  const float* forward_batch(Backend& be, TensorCache& cache, const float* x, uint32_t n_tokens,
                             AttnState& st, uint32_t pos) const;

 private:
  struct Scratch {
    const Backend* be = nullptr;
    std::unique_ptr<Buffer> idx_k, idx_q, q, k, v, attn;
    std::unique_ptr<Buffer> dx, ax;
    // Only the device path uses these: the normed q, its gate, the normed
    // indexer query, and the four norm vectors uploaded once.
    std::unique_ptr<Buffer> qn, gate, idx_qn;
    std::unique_ptr<Buffer> q_norm, k_norm, idx_q_norm, idx_k_norm;
    // Where a quantised cache's new k and v rows are built before they are
    // packed into the cache's Q8 blocks.
    std::unique_ptr<Buffer> krow, vrow;
    // The window-sized copies of the same, for a quantised cache.
    std::unique_ptr<Buffer> bkrow, bvrow;
    std::unique_ptr<Buffer> scores, cells;
    std::vector<uint32_t> mapped_cells;
    std::vector<float> hkraw, hqidx, hqfull, hkcur, hvcur;
    std::vector<float> hq, hgate, hmean, hrow, hlogits, hattn;
    bool selection_device = false;
    // The windowed path's copies of the same, one plane per token.
    uint32_t batch = 0;
    std::unique_ptr<Buffer> bx, bidx_q, bq, bqn, bgate, bidx_qn, bax, bout;
    // The window's raw indexer keys, blitted into the idx_k ring row by row.
    std::unique_ptr<Buffer> bidx_k;
  };

  const uint32_t* select_cells(Backend& be, const float* query, AttnState& st,
                               uint32_t n_cells, uint32_t& n_sel,
                               bool paged_device = false) const;

  AttnConfig cfg_;
  uint32_t layer_ = 0;
  uint32_t kpool_ = 0;
  const TensorInfo *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *o_ = nullptr;
  const TensorInfo *idx_q_proj_ = nullptr, *idx_k_proj_ = nullptr;
  const float *q_norm_ = nullptr, *k_norm_ = nullptr;
  const float *idx_q_norm_ = nullptr, *idx_k_norm_ = nullptr;
  std::vector<float> q_norm_host_, k_norm_host_, idx_q_norm_host_, idx_k_norm_host_;
  mutable Scratch scratch_;
  mutable AttnTimes times_, last_;
  mutable uint64_t calls_ = 0;
};

}  // namespace kllm
