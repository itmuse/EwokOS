#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kllm/attention.hpp"
#include "kllm/backend.hpp"
#include "kllm/deltanet.hpp"
#include "kllm/embedding.hpp"
#include "kllm/expert_pack.hpp"
#include "kllm/expert_pool.hpp"
#include "kllm/gguf.hpp"
#include "kllm/hc.hpp"
#include "kllm/moe.hpp"
#include "kllm/ple.hpp"
#include "kllm/prefetch.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/tensor_index.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

// The window boundaries llama.cpp's server gives a prompt, in tokens.
//
// tools/server/server-context.cpp feeds a prompt one token at a time into a
// batch and breaks out of the loop as soon as the tokens left in the task hit
// one of its checkpoint offsets ({4 + n_ubatch, 4}, each clamped to n_batch);
// the batch it built is then one llama_decode() call, which llama.cpp splits
// into ubatches of n_ubatch. So a 34-token prompt with the reference's default
// -b 2048 -ub 512 arrives as two forwards of 30 and 4 tokens, and with -ub 8 as
// three of 22, 8 and 4. The first forward produces no logits; only the last
// token of the last one does.
std::vector<uint32_t> reference_prompt_windows(uint32_t n_tokens, uint32_t n_batch = 2048,
                                               uint32_t n_ubatch = 512);

struct EngineOptions {
  // Attention cache capacity in tokens; the QSA indexer never looks past it.
  uint32_t n_ctx = 2048;
  // KV cache storage. F32 is what the llama.cpp cross-check runs against; Q8_0
  // takes the cache from 46 KiB/token to 7 KiB/token.
  KvRows::Format kv_format = KvRows::Format::F32;
  // Block-paged F32 KV: pool of this many indexer blocks per attention layer,
  // cold blocks spilled bit-exact to a temp file. 0 keeps the full cache.
  uint32_t kv_pool_blocks = 0;
  // Expert pool config file. When empty, expert_cache_bytes sizes a pool with
  // the default scoring parameters.
  std::string pool_config_path;
  // Bytes of routed-expert hot cache. 0 keeps every expert on disk, which is
  // the honest cold-decode baseline. Ignored when pool_config_path is set.
  uint64_t expert_cache_bytes = 0;
  // Overrides the config's prewarm_depth; 0 turns speculative loading off.
  int prewarm_depth = -1;
  // Overrides the config's prewarm_min_prob; negative keeps the config's value.
  double prewarm_min_prob = -1.0;
  // Threads issuing expert reads. One layer asks for 8 experts spread over three
  // tensors, so 24 reads are outstanding at once and a depth below that leaves
  // the device idle; measured on NVMe, 4 reaches 38% of the device ceiling and
  // 32 reaches 90%+.
#if defined(__ewokos__)
  // EwokOS sdfsd serialises NVMe commands behind one BSP lock; a few workers
  // hide the VFS/ext3 round trip without piling up on that lock.
  int prefetch_depth = 4;
#else
  int prefetch_depth = 32;
#endif
  // Reads every expert of every pooled layer into the pool before the first
  // token, so decode never misses. The pool has to be large enough to hold them
  // all, otherwise the inserts that find no room are skipped.
  bool preload_experts = false;
  // experts.pack to read the routed experts from instead of the GGUF shards.
  // Empty keeps the GGUF layout. With a pack, preload_experts() also walks the
  // pack's slot order, so a pool too small for every expert fills with the ones
  // the router picks most.
  std::string expert_pack_path;
  // Nonzero quantizes every pool layer arena to this byte granularity so a
  // backend can map the arena at one shared CPU/device address.
  uint64_t pool_slot_bytes = 0;
  bool direct_io = true;
  bool prefault_resident = true;
  // Diagnostic: decode() waits for the device at every sub-step boundary and
  // records the elapsed time per phase. It costs a flush per step, so the
  // throughput it reports is not the engine's; the split is the point.
  bool profile = false;
  // Debug hook: decode() calls this after every sub-step with the layer, a tag
  // and the vector it just produced. Tags are "ple_res", "attn_mix",
  // "attn_inject", "attn", "attn_combine", "ffn_mix", "ffn_inject",
  // "ffn_route_logits", "ffn_route_ids", "ffn_out", "ffn_combine". The route
  // ids arrive as floats so the hook needs no second signature.
  std::function<void(uint32_t layer, const char* tag, const float* v, size_t n)> trace;
  // Host-side route sink: decode() calls this with the experts it selected for
  // each layer. Unlike `trace` it costs nothing, because the selection is
  // already on the host by the time the router's read-back returns.
  std::function<void(uint32_t layer, const uint32_t* ids, uint32_t n)> route_sink;
  // Keeps the host router even when the pool makes the device one possible, so
  // an A/B run can measure the two against each other in one process.
  bool device_route_off = false;
};

struct EngineStats {
  uint64_t tokens = 0;
  uint64_t expert_hits = 0;
  uint64_t expert_misses = 0;
  double decode_seconds = 0.0;
  // Where decode_seconds went, summed over every token.
  double ple_seconds = 0.0;
  double mix_seconds = 0.0;
  // mix_seconds split: the two mixers only encode, so their share is host time,
  // and everything the router's read-back waits for lands in route_seconds.
  double mixer_seconds = 0.0;
  double route_seconds = 0.0;
  double attn_seconds = 0.0;
  // attn_seconds split by which block produced it, and how much of each was the
  // device wait rather than host work.
  double dn_seconds = 0.0;
  double attn_layer_seconds = 0.0;
  // attn_layer_seconds split by what the attention layer did with it.
  double attn_proj_seconds = 0.0;
  double attn_wait_seconds = 0.0;
  double attn_idx_seconds = 0.0;
  double attn_gqa_seconds = 0.0;
  double gather_seconds = 0.0;
  double moe_seconds = 0.0;
  double graph_seconds = 0.0;
  double head_seconds = 0.0;
  // Only filled when EngineOptions::profile is set: the same phases measured
  // with the device waited for at each boundary, so the numbers are GPU time
  // plus one flush each rather than encode time.
  double prof_mix_seconds = 0.0;
  double prof_dn_seconds = 0.0;
  double prof_attn_seconds = 0.0;
  double prof_router_seconds = 0.0;
  double prof_moe_seconds = 0.0;
  double prof_head_seconds = 0.0;
  // The device-side execution time inside each profiled phase, so a phase can be
  // read as GPU work rather than as GPU work plus a round trip.
  double prof_mix_gpu_seconds = 0.0;
  double prof_dn_gpu_seconds = 0.0;
  double prof_attn_gpu_seconds = 0.0;
  double prof_router_gpu_seconds = 0.0;
  double prof_moe_gpu_seconds = 0.0;
  double prof_head_gpu_seconds = 0.0;
  PoolStats pool;
  PrefetchStats prefetch;
  // Paged-KV activity, summed over the attention layers.
  uint64_t kv_faults = 0;
  uint64_t kv_evictions = 0;
  uint64_t kv_block_lookups = 0;
  uint64_t kv_block_hits = 0;

  double tokens_per_second() const {
    return decode_seconds > 0.0 ? static_cast<double>(tokens) / decode_seconds : 0.0;
  }
};

// What the engine holds, split by where the bytes come from. The resident
// weights are file-backed and prefaulted; the pool, the staging buffer and the
// caches are anonymous. On a unified-memory part the device numbers overlap
// with host RSS, so this is read next to the backend's own accounting.
struct MemoryReport {
  // The model, by role. Only resident_bytes is mapped and touched into RAM.
  uint64_t resident_bytes = 0;
  uint64_t ple_bytes = 0;
  uint64_t expert_bytes = 0;
  uint64_t prefaulted_bytes = 0;

  // Anonymous host memory the engine owns.
  uint64_t pool_capacity_bytes = 0;
  uint64_t pool_used_bytes = 0;
  // Bytes of pool arena that have actually been page-locked, which follows the
  // pool's high-water mark rather than its capacity.
  uint64_t pool_pinned_bytes = 0;
  uint64_t scratch_bytes = 0;
  uint64_t kv_bytes = 0;
  uint64_t recurrent_bytes = 0;
  uint64_t work_bytes = 0;

  // Device memory this engine caused: resident tensors uploaded for the
  // kernels, plus whatever the layers allocated behind the seam.
  uint64_t uploaded_bytes = 0;
  uint64_t uploads = 0;
  uint64_t kv_view_bytes = 0;
  uint64_t expert_device_bytes = 0;

  // Process-wide Apple ledgers. NoCopy registration can wire memory outside RSS,
  // so these are not derivable from the engine-owned byte counts above.
  uint64_t process_wired_bytes = 0;
  uint64_t process_phys_footprint_bytes = 0;
  uint64_t process_phys_footprint_peak_bytes = 0;
  uint64_t process_graphics_footprint_bytes = 0;
  // System-wide wired bytes; useful for stage deltas, not process attribution.
  uint64_t system_wired_bytes = 0;

  uint64_t host_anonymous_bytes() const {
    return pool_capacity_bytes + scratch_bytes + kv_bytes + recurrent_bytes + work_bytes;
  }
};

// The whole decode path for one token: embedding, then per layer the optional
// PLE path, the hyper-connection mixer, DeltaNet or QSA attention, the mixture
// of experts, and the head that turns the wide residual into logits.
//
// `decode()` is the only entry point; the engine keeps every recurrent state,
// so tokens must arrive in order. Call reset() to start a new sequence.
class Engine {
 public:
  Engine(const std::vector<std::string>& shards, const EngineOptions& opt);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  uint32_t n_vocab() const { return head_->n_vocab(); }
  uint32_t n_embd() const { return hc_cfg_.n_embd; }
  uint32_t hc() const { return hc_cfg_.hc; }
  uint32_t n_layer() const { return n_layer_; }
  uint32_t n_ctx() const { return opt_.n_ctx; }
  uint32_t pos() const { return pos_; }
  // Bytes of one routed expert: gate + up + down.
  uint64_t expert_slot_bytes() const { return max_slot_; }
  bool layer_is_attention(uint32_t layer) const;
  bool layer_is_ple(uint32_t layer) const;

  // Starts a new sequence: every recurrent state goes back to its initial
  // value, and the counters in stats() restart from zero.
  void reset();
  // Exercises the prompt-window kernels once at startup so module loading and
  // first-use driver state do not land on the first real prompt.
  void warmup(Backend& be, uint32_t tokens = 56);
  // Runs `token` at the next position; `logits` must hold n_vocab floats.
  // `embedding` replaces the token table row when it is not null, which is how
  // a caller feeds a soft prompt or measures the pass's sensitivity.
  void decode(Backend& be, uint32_t token, float* logits, const float* embedding = nullptr);

  // Runs a window of tokens through the model together, advancing every
  // recurrent state exactly as decode() would. Only the last token's logits are
  // produced, because that is all a prompt needs.
  //
  // Each layer advances all n_tokens before moving on, so the DeltaNet block can
  // read its projections once for the window instead of once per token. The
  // mixers, the attention blocks and the mixture stay per token: they either
  // carry state that has to advance in order, or they are not where the time
  // goes. Must be called with tokens in order, like decode().
  void decode_batch(Backend& be, const uint32_t* tokens, uint32_t n_tokens, float* logits);

  // Leaves the output head out of decode(): the token still advances every
  // recurrent state, but no logits are produced. Prompt tokens use this,
  // because only the last one needs logits and the head is 333 MB of matvec
  // plus the one device wait that stops the next token's encode from queueing
  // behind it. Nothing else in the decode path waits, so with the head off the
  // caller must flush periodically or the command buffer grows without bound.
  void set_head_enabled(bool on) { head_enabled_ = on; }
  bool head_enabled() const { return head_enabled_; }

  // Page-locks the expert slot storage so a device backend can read the weights
  // in place instead of staging a copy of every slot. Optional: without it the
  // MoE copies each slot to the device first. Call unpin_expert_storage() before
  // the backend goes away; a range left registered is reclaimed at exit.
  //
  // The scratch buffer is pinned whole, but a pool arena is pinned in segments
  // that follow its high-water mark: registering a whole arena faults in every
  // page of it, so a 9 GiB pool would cost 9 GiB of RSS before the first expert
  // was read.
  void pin_expert_storage(Backend& be);
  void unpin_expert_storage(Backend& be);

  // Fills the pool with every expert of every pooled layer and pins the whole
  // arena, so decode never misses and no read is ever issued again. Returns the
  // number of experts that found a slot; a pool too small to hold them all
  // silently keeps the ones that fit. With an expert pack those are taken in
  // the pack's slot order, so the ones that fit are the ones the router picks
  // most rather than the lowest ids.
  uint64_t preload_experts();

  // The expert pack the routed weights come from, or nullptr when the engine
  // reads them out of the GGUF shards.
  const ExpertPack* pack() const { return pack_.get(); }

  // Records where every expert of every pooled layer ended up, as one arena
  // offset per expert, so the router can resolve its own selection on the
  // device and no logits come back. Only succeeds when every expert is
  // resident and stays resident, which is what preload_experts() is for;
  // otherwise the engine keeps reading logits back and selecting on the host.
  bool build_route_table(Backend& be);
  bool device_routed() const { return dev_route_; }

  // The expert pool, or nullptr when the engine runs without one.
  const ExpertPool* pool() const { return pool_.get(); }

  // The hc-wide residual after the last layer: hc streams of n_embd floats.
  // The MTP head reads exactly this.
  const std::vector<float>& residual() const;

  EngineStats stats() const;
  MemoryReport memory() const;

 private:
  struct Layer {
    std::unique_ptr<DeltaNetLayer> dn;
    std::unique_ptr<AttnLayer> attn;
    std::unique_ptr<HcMix> attn_mix, ffn_mix;
    std::unique_ptr<MoeLayer> moe;
    std::unique_ptr<PleLayer> ple;
  };

  // One layer's mixture, ordered so the experts already resident in the pool
  // come first: the caller can put the device to work on them while the cold
  // ones are still coming off the disk, because the mixture is a sum.
  struct Gather {
    ExpertSelection ordered;
    const void* slots[kMaxExpertsUsed] = {};
    bool pinned[kMaxExpertsUsed] = {};
    bool loading[kMaxExpertsUsed] = {};
    // Maps canonical routing position j to its slot in `ordered` (which is
    // staged resident-first). forward_reduce sums in this order so the FP
    // accumulation is independent of pool residency — the cache transparency
    // invariant. Without it, eviction would reorder the weighted sum.
    uint32_t reduce_order[kMaxExpertsUsed] = {};
    uint32_t n_ready = 0;
    uint32_t layer = 0;
    std::shared_ptr<ReadTicket> reads[kMaxExpertsUsed];
  };

  struct WeightFlight {
    std::unique_ptr<Buffer> weights;
    std::unique_ptr<Completion> completion;
    uint32_t layer = 0;
    uint32_t ids[kMaxExpertsUsed] = {};
    uint32_t n = 0;
  };

  struct PrefillTensors {
    DirectExpertTensors direct;
    uint32_t gate_shard = 0, up_shard = 0, down_shard = 0;
    uint64_t gate_off = 0, up_off = 0, down_off = 0;
    uint64_t gate_expert = 0, up_expert = 0, down_expert = 0;
    bool ok = false;
    bool pinned = false;
  };

  void build_prefill_tensors();
  void pin_prefill_tensors(Backend& be);
  void gather_begin(uint32_t layer, const MoeLayer& moe, const ExpertSelection& sel,
                    const std::vector<uint32_t>& prewarm, Gather& g, bool tracked = false);
  void gather_end(Gather& g);
  const float* forward_moe_pipeline(Backend& be, uint32_t layer, const ExpertSelection& sel,
                                    const std::vector<uint32_t>& prewarm, const float* x);
  void retire_weight_flight(WeightFlight& flight);
  void clear_layer_graphs();

  EngineOptions opt_;
  GGUFSet set_;
  TensorIndex index_;
  std::unique_ptr<ExpertPack> pack_;
  std::unique_ptr<WeightStore> store_;
  std::unique_ptr<TensorCache> cache_;
  // Declared before prefetch_ so a speculative read still in flight when the
  // engine dies finds the pool alive in its completion callback.
  std::unique_ptr<ExpertPool> pool_;
  // Vulkan keeps pool arenas in backend allocations so command submission does
  // not pay the imported-host-pointer penalty on this driver.
  std::vector<std::unique_ptr<Buffer>> pool_storage_;
  std::unique_ptr<Prefetcher> prefetch_;

  HcConfig hc_cfg_;
  AttnConfig attn_cfg_;
  DeltaNetConfig dn_cfg_;
  PleConfig ple_cfg_;
  std::unique_ptr<TokenEmbedding> emb_;
  std::unique_ptr<OutputHead> head_;
  uint32_t n_layer_ = 0;
  // Largest expert count any layer carries, which is the stride of route_table_.
  uint32_t n_expert_ = 0;

  std::vector<Layer> layers_;
  std::vector<PrefillTensors> prefill_tensors_;
  std::vector<DeltaNetState> dn_state_;
  std::vector<AttnState> attn_state_;
  PleState ple_state_;
  std::vector<int32_t> ple_hist_;
  uint32_t pos_ = 0;
  bool head_enabled_ = true;

  uint8_t* scratch_ = nullptr;
  uint64_t max_slot_ = 0;
  uint32_t max_used_ = 0;
  WeightFlight weight_flights_[2];
  uint32_t next_weight_flight_ = 0;
  std::map<std::pair<uint32_t, uint32_t>, std::shared_ptr<ReadTicket>> prewarm_reads_;
  std::vector<void*> pinned_;
  Backend* pinned_backend_ = nullptr;
  // One per pool layer; grows in segments as the pool's high-water mark rises.
  struct HostPin {
    Backend* be = nullptr;
    uint8_t* base = nullptr;
    uint64_t capacity = 0;
    uint64_t registered = 0;
    std::vector<void*> segments;
  };
  std::vector<HostPin> pool_pins_;
  void grow_pin(HostPin& pin, uint64_t bytes);
  bool shared_pool_ = false;
  struct SharedPoolLayer {
    void* base = nullptr;
    uint64_t bytes = 0;
  };
  std::vector<SharedPoolLayer> shared_pool_layers_;
  void sync_shared_if_dirty(Backend& be);
  mutable std::vector<float> res_hc_;
  std::vector<float> cur_, out_, inject_, embd_, route_logits_, route_ids_;
  std::vector<float> route_probs_;
  // The same wide residual as res_hc_, held on the device for the whole token.
  std::unique_ptr<Buffer> res_dev_;
  std::unique_ptr<Buffer> res_norm_dev_;
  Backend* res_be_ = nullptr;
  mutable bool residual_on_device_ = false;
  std::vector<std::unique_ptr<ExecutionGraph>> layer_graphs_;
  std::vector<bool> graph_ready_;
  std::vector<uint32_t> tail_run_len_;
  std::vector<uint8_t> graph_covered_;
  struct AttentionMixGraph {
    std::unique_ptr<ExecutionGraph> graph;
    const float* mixed = nullptr;
    const float* inject = nullptr;
    bool ready = false;
  };
  std::vector<AttentionMixGraph> attention_mix_graphs_;
  Backend* graph_be_ = nullptr;
  // decode_batch()'s wide residual, laid out token after token. The mixers keep
  // their own window-sized scratch, so nothing else needs a batch buffer here.
  std::unique_ptr<Buffer> res_batch_;
  const Backend* res_batch_be_ = nullptr;
  uint32_t res_batch_cap_ = 0;
  std::unique_ptr<Buffer> res_norm_batch_dev_;
  const Backend* res_norm_batch_be_ = nullptr;
  uint32_t res_norm_batch_cap_ = 0;
  // One arena offset per expert, layer after layer, for the device-side router.
  std::unique_ptr<Buffer> route_table_;
  // Per layer, the base the route table's offsets are relative to: the pack
  // window for that layer, or the layer's pool arena.
  std::vector<const void*> route_arena_;
  std::vector<std::unique_ptr<Buffer>> route_device_storage_;
  // Down-projection bytes of each layer's pack slot, which closes the extent
  // route_topk's offsets describe.
  std::vector<uint64_t> route_down_bytes_;
  void prefetch_routed_slots(Backend& be);
  bool dev_route_ = false;
  std::vector<uint32_t> rows_, ctx_;
  uint64_t hits_ = 0;
  uint64_t misses_ = 0;
  double seconds_ = 0.0;
  double ple_seconds_ = 0.0;
  double mix_seconds_ = 0.0;
  double mixer_seconds_ = 0.0;
  double route_seconds_ = 0.0;
  double attn_seconds_ = 0.0;
  double dn_seconds_ = 0.0;
  double attn_layer_seconds_ = 0.0;
  double attn_proj_seconds_ = 0.0;
  double attn_wait_seconds_ = 0.0;
  double attn_idx_seconds_ = 0.0;
  double attn_gqa_seconds_ = 0.0;
  double prof_mix_seconds_ = 0.0;
  double prof_dn_seconds_ = 0.0;
  double prof_attn_seconds_ = 0.0;
  double prof_router_seconds_ = 0.0;
  double prof_moe_seconds_ = 0.0;
  double prof_head_seconds_ = 0.0;
  double prof_mix_gpu_seconds_ = 0.0;
  double prof_dn_gpu_seconds_ = 0.0;
  double prof_attn_gpu_seconds_ = 0.0;
  double prof_router_gpu_seconds_ = 0.0;
  double prof_moe_gpu_seconds_ = 0.0;
  double prof_head_gpu_seconds_ = 0.0;
  double gather_seconds_ = 0.0;
  double moe_seconds_ = 0.0;
  double graph_seconds_ = 0.0;
  double head_seconds_ = 0.0;
};

}  // namespace kllm
