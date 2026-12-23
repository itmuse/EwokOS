#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "kllm/arena.hpp"
#include "kllm/tensor_index.hpp"

namespace kllm {

// Everything the pool needs to size itself and decide what to keep. The file
// form is `key = value` with `#` comments; unknown keys are an error so a typo
// cannot silently fall back to a default.
struct PoolConfig {
  // Total bytes across every layer pool. 0 disables caching altogether. In a
  // file this accepts a k/m/g suffix, which is binary.
  uint64_t pool_bytes = 0;
  // Layers that get a pool; empty means every layer that carries experts.
  std::vector<uint32_t> layers;
  // Share of pool_bytes per layer. Layers without an entry split whatever is
  // left in proportion to their expert bytes.
  std::vector<std::pair<uint32_t, double>> layer_share;
  // Free bytes per layer that only speculative loads may take, so a pre-warm
  // never has to evict anything.
  double reserve_fraction = 0.10;
  // Weights of the two terms in an entry's score. `hot` is a use count that
  // saturates near hot_half_life / ln 2, while `spec` is a probability, so
  // spec_weight is the score of an expert the router gives probability 1.0: at
  // the default 4.0 a runner-up at p = 0.125 is worth about one token of use.
  double hot_weight = 1.0;
  double spec_weight = 4.0;
  // Tokens over which a use counts for half as much.
  double hot_half_life = 32.0;
  // Runner-up experts per layer offered for pre-warm, and the router probability
  // below which one is not worth reading ahead. Speculative pre-warm is off: this
  // router is flat, so almost every runner-up sits under the floor, and with a
  // conservative evict_margin a pre-warmed slot is one a hard insert cannot
  // reclaim. Over 256 tokens at 1024 ctx on an 8G pool it costs 4.9% — depth 0
  // decodes at 21.25 tok/s, depth 2 at 20.25, depth 4 at 20.63 — even though the
  // deeper offers do raise the hit rate, because the extra reads stall gather.
  uint32_t prewarm_depth = 0;
  double prewarm_min_prob = 0.01;
  // A newcomer must score this many times the coldest entry to evict it. The
  // pool is far smaller than the expert set, so an eviction that turns out to be
  // wrong costs a read and a stall; at 1.25 an 8G pool misses 4863 times over
  // 256 tokens and decodes at 20.3 tok/s, at 8.0 it misses 3115 and decodes at
  // 21.4. Past 8 the curve is flat, and by 64 the hit rate starts to fall again.
  double evict_margin = 8.0;
  // Evicted experts remembered for their hotness, so a returning one is not
  // treated as a stranger.
  uint32_t ghost_entries = 4096;
  // When nonzero, quantize every layer arena to this byte granularity (and
  // split pool_bytes exactly), so a backend can back each arena with fixed-size
  // shared mappings. 0 keeps page granularity.
  uint64_t slot_granularity = 0;

  static PoolConfig parse(const std::string& text);
  static PoolConfig from_file(const std::string& path);
};

struct LayerStats {
  uint64_t capacity = 0;
  uint64_t used = 0;
  uint64_t reserve = 0;
  uint64_t entries = 0;
  uint64_t hits = 0;
  uint64_t misses = 0;
};

struct PoolStats {
  uint64_t hits = 0;
  uint64_t misses = 0;
  uint64_t inserts = 0;
  uint64_t evictions = 0;
  // Inserts refused because the newcomer did not beat the coldest entry.
  uint64_t rejected = 0;
  uint64_t prewarm_inserts = 0;
  // Pre-warmed entries that were used before they were evicted.
  uint64_t prewarm_hits = 0;
  // Pre-warmed entries that were evicted without ever being used.
  uint64_t prewarm_wasted = 0;
  uint64_t bytes_used = 0;
  uint64_t bytes_capacity = 0;
  uint64_t entries = 0;
  uint64_t pinned = 0;

  double hit_rate() const {
    const uint64_t n = hits + misses;
    return n == 0 ? 0.0 : static_cast<double>(hits) / static_cast<double>(n);
  }
};

// Hot cache for routed experts, one fixed pool per layer.
//
// An entry's score combines how hot it has been (a use count that halves every
// `hot_half_life` tokens) with how likely the router says it is to be needed
// next (the probability it drew on the most recent token, including the
// runner-ups that lost the top-k cut). A full pool only swaps an entry out when
// the newcomer's score beats the coldest resident's by `evict_margin`, so a
// one-off expert cannot push a busy one off the pool, and an expert that is not
// worth the swap is simply not cached.
//
// The router also feeds the pool: the runner-ups of each layer are offered for
// pre-warm, and a speculative insert never evicts anything, so it can only fill
// free space or the reserve.
//
// TRANSPARENCY INVARIANT: the pool is a cache, and caching MUST be invisible to
// the computed result. An expert yields the same bytes whether it is resident,
// evicted-and-reloaded, or refused by evict_margin and gathered into the engine's
// scratch buffer; the routing ids and weights never depend on pool state. The
// compute path inherits this obligation: a kernel must not change its floating
// point summation order based on whether the selected experts happen to sit in
// one buffer (the `groupable` test in moe.cpp). When that test flips because the
// pool evicted an expert, the fused and per-member matvec kernels must still
// produce bitwise-identical FFN output — otherwise pool size would change the
// generated tokens. This is why matvec_group is required to match matvec_device
// bit for bit (see backend.hpp). Do not add layout-dependent rounding here or in
// the kernels it feeds.
class ExpertPool {
 public:
  ExpertPool(const TensorIndex& index, const PoolConfig& cfg);
  ~ExpertPool();
  ExpertPool(const ExpertPool&) = delete;
  ExpertPool& operator=(const ExpertPool&) = delete;

  // Pinned pointer to a resident expert, or nullptr on a miss. Every successful
  // acquire must be matched by release().
  const void* acquire(uint32_t layer, uint32_t expert);
  void release(uint32_t layer, uint32_t expert);

  // Reserves a slot for an expert that is not resident and returns a writable,
  // page-aligned pointer. With allow_evict the pool may swap out its coldest
  // entry, but only when the newcomer's score justifies it; without it only
  // free space is used. A reservation is never evicted, so the caller may read
  // into it for as long as it likes; commit() makes it resident and discard()
  // gives the space back. Returns nullptr when the pool cannot take the expert,
  // including when it is already resident: acquire() is the way to get that one.
  void* insert(uint32_t layer, uint32_t expert, bool allow_evict);
  void commit(uint32_t layer, uint32_t expert);
  void discard(uint32_t layer, uint32_t expert);

  bool contains(uint32_t layer, uint32_t expert) const;
  bool ready(uint32_t layer, uint32_t expert) const;

  // Records the router's choice for one layer of one token: the selected
  // experts get hotter, and the whole distribution becomes the speculation
  // signal for that layer.
  void observe(uint32_t layer, const uint32_t* ids, const float* weights, uint32_t n);
  // The runner-ups worth pre-warming for `layer`, best first. `probs` is the
  // router's full distribution over n_expert experts.
  std::vector<uint32_t> speculate(uint32_t layer, const float* probs, uint32_t n_expert,
                                  const uint32_t* chosen, uint32_t n_chosen);
  // Advances the hotness clock; call once per decoded token.
  void advance_token();

  // Bytes of pool `layer` was given, 0 when it has none.
  uint64_t layer_bytes(uint32_t layer) const;
  // Number of layers the index carries experts for; a layer may still have no
  // pool when the config left it out.
  uint32_t layers() const { return static_cast<uint32_t>(layers_.size()); }
  // Base of `layer`'s arena, nullptr when it has none. The arenas are fixed for
  // the lifetime of the pool, so this needs no lock.
  void* storage(uint32_t layer) const;
  // Swap a layer arena's backing memory for a backend-allocated region. Only
  // valid while the pool is empty or its contents are copied by the caller.
  void rebind_storage(uint32_t layer, void* base);
  // Move every layer arena off its host allocation (or back onto one). The
  // pool must be empty; capacities and offsets stay unchanged.
  void release_storage();
  void restore_host_storage();
  // Drop arena bases after the caller unmapped the backing memory.
  void forget_storage();
  // True once an eviction has recycled a slot that the device may have cached.
  bool take_storage_dirty();
  // Highest byte offset any live entry of `layer` reaches, 0 when it has none.
  // Page-locking only up to here keeps the untouched tail of the arena out of
  // RSS.
  uint64_t span(uint32_t layer) const;
  // Bytes one expert occupies in its layer pool, rounded up to the page size.
  uint64_t slot_bytes(uint32_t layer, uint32_t expert) const;
  // Score an expert would have if it were inserted right now.
  float score_of(uint32_t layer, uint32_t expert) const;
  // Score of the coldest evictable entry in `layer`, 0 when there is none.
  float coldest_score(uint32_t layer) const;

  void clear();
  PoolStats stats() const;
  // Per-layer detail, so a pool that is unevenly filled can be rebalanced with
  // layer_share instead of being sized blindly.
  std::vector<LayerStats> layer_stats() const;
  void reset_stats();

 private:
  struct Entry {
    uint64_t offset = 0;
    uint64_t bytes = 0;
    uint32_t pins = 0;
    bool ready = false;
    // True for an entry nobody asked for yet: a speculative pre-warm.
    bool speculative = false;
    // True once a speculative entry has actually been used.
    bool used = false;
    float hot = 0.0f;
    uint64_t hot_tick = 0;
  };
  struct Layer {
    std::unique_ptr<Arena> arena;
    uint64_t reserve = 0;
    std::unordered_map<uint32_t, Entry> entries;
    std::vector<float> spec;  // last router distribution, empty until first observe
    uint64_t hits = 0;
    uint64_t misses = 0;
  };

  static uint32_t make_key(uint32_t layer, uint32_t expert) {
    return (layer << 16) | expert;
  }
  float hot_of(float hot, uint64_t at_tick) const;
  float score_entry(const Entry& e, uint32_t layer, uint32_t expert) const;
  float newcomer_score(uint32_t layer, uint32_t expert) const;
  bool evict_for(uint32_t layer, uint64_t bytes, float wanted, uint64_t floor,
                 uint64_t* offset);

  const TensorIndex& index_;
  PoolConfig cfg_;
  double decay_ = 1.0;
  uint64_t tick_ = 0;
  std::vector<Layer> layers_;
  // Hotness of evicted experts, so one that comes back is not a stranger.
  std::unordered_map<uint32_t, std::pair<float, uint64_t>> ghost_;
  std::deque<uint32_t> ghost_order_;
  mutable std::mutex mu_;
  PoolStats stats_;
  std::atomic<bool> storage_dirty_{false};
};

}  // namespace kllm
