#include "kllm/engine.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cstdio>
#include <sys/mman.h>

#if defined(__APPLE__)
#include <libproc.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace kllm {

namespace {

// Granularity of the pool's page-locking. Each of the 40 layer arenas can
// overshoot its high-water mark by up to one segment, so the worst case is
// 2.5 GiB of pinned-but-untouched pages.
constexpr uint64_t kPinSegment = 64ull << 20;

std::vector<std::string> sorted_shards(const std::vector<std::string>& paths) {
  std::vector<std::string> out = paths;
  std::sort(out.begin(), out.end());
  return out;
}

// Router probabilities over every expert, which is what the pool speculates on:
// the runner-ups that lost the top-k cut are the next token's likeliest picks.
void softmax(const float* logits, uint32_t n, float* out) {
  float top = logits[0];
  for (uint32_t i = 1; i < n; ++i) top = std::max(top, logits[i]);
  double sum = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    out[i] = std::exp(logits[i] - top);
    sum += out[i];
  }
  const float inv = sum > 0.0 ? static_cast<float>(1.0 / sum) : 0.0f;
  for (uint32_t i = 0; i < n; ++i) out[i] *= inv;
}

}  // namespace

std::vector<uint32_t> reference_prompt_windows(uint32_t n_tokens, uint32_t n_batch,
                                               uint32_t n_ubatch) {
  std::vector<uint32_t> out;
  if (n_tokens == 0) return out;
  const uint32_t offsets[2] = {4 + n_ubatch, 4};
  uint32_t done = 0;
  while (done < n_tokens) {
    uint32_t n = 0;
    // The server's loop stops as soon as a batch holds n_batch tokens, or as
    // soon as the tokens left in the task equal one of the checkpoint offsets.
    while (done + n < n_tokens && n < n_batch) {
      ++n;
      bool brk = false;
      for (uint32_t off : offsets) {
        const uint32_t n_last = std::min(n_batch, off);
        if (n_tokens == done + n + n_last) {
          brk = true;
          break;
        }
      }
      if (brk) break;
    }
    if (n == 0) n = 1;
    // llama_decode() splits the batch into ubatches of n_ubatch, and each
    // ubatch is one forward with its own graph.
    for (uint32_t off = 0; off < n; off += n_ubatch) {
      out.push_back(std::min(n_ubatch, n - off));
    }
    done += n;
  }
  return out;
}

Engine::Engine(const std::vector<std::string>& shards, const EngineOptions& opt)
    : opt_(opt),
      set_(GGUFSet::open(sorted_shards(shards))),
      index_(TensorIndex::build(set_)),
      hc_cfg_(HcConfig::from_meta(set_)),
      attn_cfg_(AttnConfig::from_meta(set_)),
      dn_cfg_(DeltaNetConfig::from_meta(set_)),
      ple_cfg_(PleConfig::from_meta(set_)) {
  WeightStoreOptions wopt;
  wopt.mmap = true;
#ifdef EWOKOS_BUILD
  // EwokOS has no page-cache file mapping; emulate it with a heap copy is too
  // large for many shards, so read tensors directly from the shard fds.
  wopt.mmap = false;
#endif
  wopt.direct_io = opt.direct_io;
  wopt.prefault_resident = opt.prefault_resident;
  if (!opt.expert_pack_path.empty()) {
    pack_ = std::make_unique<ExpertPack>(ExpertPack::open(opt.expert_pack_path, index_));
    wopt.extra_file = opt.expert_pack_path;
  }
  store_ = WeightStore::open(set_, index_, wopt);
  if (pack_) index_.apply_pack(*pack_, store_->shard_count() - 1);
  cache_ = std::make_unique<TensorCache>(*store_);
  emb_ = std::make_unique<TokenEmbedding>(set_, *store_);
  head_ = std::make_unique<OutputHead>(set_, hc_cfg_);

  n_layer_ = index_.decode_layers();
  if (n_layer_ == 0) throw std::runtime_error("model has no decode layers");

  prefetch_ = std::make_unique<Prefetcher>(*store_, std::max(1, opt.prefetch_depth));

  uint64_t max_slot = 0;
  uint32_t n_used = 0;
  uint32_t n_expert = 0;
  layers_.resize(n_layer_);
  dn_state_.resize(n_layer_);
  attn_state_.resize(n_layer_);
  for (uint32_t il = 0; il < n_layer_; ++il) {
    Layer& l = layers_[il];
    const std::string p = "blk." + std::to_string(il) + ".";
    if (set_.find(p + "ssm_conv1d.weight")) {
      l.dn = std::make_unique<DeltaNetLayer>(set_, il, dn_cfg_);
      dn_state_[il].reset(dn_cfg_);
    } else {
      l.attn = std::make_unique<AttnLayer>(set_, *store_, il, attn_cfg_);
      attn_state_[il].reset(attn_cfg_, l.attn->kpool(), opt_.n_ctx, 0, opt_.kv_format,
                            opt_.kv_pool_blocks);
    }
    l.attn_mix = std::make_unique<HcMix>(set_, p + "hc_attn", hc_cfg_);
    l.ffn_mix = std::make_unique<HcMix>(set_, p + "hc_ffn", hc_cfg_);
    l.moe = std::make_unique<MoeLayer>(set_, index_, *store_, il);
    if (ple_cfg_.is_ple(il)) l.ple = std::make_unique<PleLayer>(set_, *store_, il, ple_cfg_);
    max_slot = std::max(max_slot, l.moe->slot_bytes());
    n_used = std::max(n_used, l.moe->n_expert_used());
    n_expert = std::max(n_expert, l.moe->n_expert());
  }
  ple_state_.reset(ple_cfg_);
  ple_hist_.assign(ple_cfg_.ngram_size, -1);

  scratch_ = static_cast<uint8_t*>(WeightStore::alloc_aligned(max_slot * n_used));
  max_slot_ = max_slot;
  max_used_ = n_used;

  PoolConfig pcfg;
  if (!opt_.pool_config_path.empty()) {
    pcfg = PoolConfig::from_file(opt_.pool_config_path);
  } else if (opt_.expert_cache_bytes > 0) {
    pcfg.pool_bytes = std::max(opt_.expert_cache_bytes, max_slot * n_used);
  }
  if (pcfg.pool_bytes > 0) {
    if (opt_.pool_slot_bytes != 0) pcfg.slot_granularity = opt_.pool_slot_bytes;
    if (opt_.prewarm_depth >= 0) pcfg.prewarm_depth = static_cast<uint32_t>(opt_.prewarm_depth);
    if (opt_.prewarm_min_prob >= 0.0) pcfg.prewarm_min_prob = opt_.prewarm_min_prob;
    // A pool for a layer decoding never reaches would only take memory away
    // from the ones it does.
    if (pcfg.layers.empty()) {
      pcfg.layers.resize(n_layer_);
      for (uint32_t il = 0; il < n_layer_; ++il) pcfg.layers[il] = il;
    }
    pool_ = std::make_unique<ExpertPool>(index_, pcfg);
  }

  res_hc_.assign(static_cast<size_t>(hc_cfg_.hc) * hc_cfg_.n_embd, 0.0f);
  cur_.assign(hc_cfg_.n_embd, 0.0f);
  out_.assign(hc_cfg_.n_embd, 0.0f);
  inject_.assign(hc_cfg_.hc, 0.0f);
  embd_.assign(hc_cfg_.n_embd, 0.0f);
  route_logits_.assign(n_expert, 0.0f);
  route_probs_.assign(n_expert, 0.0f);
  n_expert_ = n_expert;
  route_ids_.assign(kMaxExpertsUsed, 0.0f);
  rows_.assign(ple_cfg_.n_heads(), 0);
  ctx_.assign(ple_cfg_.ngram_size, 0);
  build_prefill_tensors();
}

Engine::~Engine() {
  clear_layer_graphs();
  // A speculative read still in flight reports back into the pool, so it has to
  // land before the pool goes away.
  if (prefetch_) prefetch_->wait_all();
  if (pinned_backend_) unpin_expert_storage(*pinned_backend_);
  WeightStore::free_aligned(scratch_);
}

void Engine::build_prefill_tensors() {
  prefill_tensors_.assign(n_layer_, PrefillTensors{});
  if (n_expert_ == 0) return;
  if (!store_->mapped()) return;  // EwokOS exception shim does not unwind
  for (uint32_t il = 0; il < n_layer_; ++il) {
    PrefillTensors pt;
    try {
      const ExpertEntry& e0 = index_.original_expert(il, 0);
      const uint64_t gb = e0.gate.nbytes;
      const uint64_t ub = e0.up.nbytes;
      const uint64_t db = e0.down.nbytes;
      bool ok = gb != 0 && ub != 0 && db != 0;
      for (uint32_t e = 1; ok && e < n_expert_; ++e) {
        const ExpertEntry& oe = index_.original_expert(il, e);
        ok = oe.gate.shard == e0.gate.shard && oe.gate.nbytes == gb &&
             oe.gate.file_offset == e0.gate.file_offset + static_cast<uint64_t>(e) * gb &&
             oe.up.shard == e0.up.shard && oe.up.nbytes == ub &&
             oe.up.file_offset == e0.up.file_offset + static_cast<uint64_t>(e) * ub &&
             oe.down.shard == e0.down.shard && oe.down.nbytes == db &&
             oe.down.file_offset == e0.down.file_offset + static_cast<uint64_t>(e) * db;
      }
      if (ok) {
        const uint64_t gspan = static_cast<uint64_t>(n_expert_) * gb;
        const uint64_t uspan = static_cast<uint64_t>(n_expert_) * ub;
        const uint64_t dspan = static_cast<uint64_t>(n_expert_) * db;
        ok = e0.gate.file_offset + gspan <= store_->shard_size(e0.gate.shard) &&
             e0.up.file_offset + uspan <= store_->shard_size(e0.up.shard) &&
             e0.down.file_offset + dspan <= store_->shard_size(e0.down.shard);
        if (ok) {
          pt.direct.gate = store_->map(e0.gate.shard, e0.gate.file_offset);
          pt.direct.up = store_->map(e0.up.shard, e0.up.file_offset);
          pt.direct.down = store_->map(e0.down.shard, e0.down.file_offset);
          pt.gate_shard = e0.gate.shard;
          pt.up_shard = e0.up.shard;
          pt.down_shard = e0.down.shard;
          pt.gate_off = e0.gate.file_offset;
          pt.up_off = e0.up.file_offset;
          pt.down_off = e0.down.file_offset;
          pt.gate_expert = gb;
          pt.up_expert = ub;
          pt.down_expert = db;
          pt.ok = true;
        }
      }
    } catch (const std::exception&) {
      pt.ok = false;
    }
    prefill_tensors_[il] = pt;
  }
}

void Engine::pin_prefill_tensors(Backend& be) {
  if (be.kind() != DeviceKind::Cuda) return;
  struct Range {
    uintptr_t lo, hi;
  };
  std::vector<Range> ranges;
  for (const PrefillTensors& pt : prefill_tensors_) {
    if (!pt.ok) continue;
    auto add = [&](uint32_t shard, uint64_t off, uint64_t bytes) {
      const uint8_t* map0 = static_cast<const uint8_t*>(store_->map(shard, 0));
      const uintptr_t map_lo = reinterpret_cast<uintptr_t>(map0);
      const uintptr_t map_hi =
          (map_lo + store_->shard_size(shard) + 4095u) & ~static_cast<uintptr_t>(4095u);
      const uint8_t* p = static_cast<const uint8_t*>(store_->map(shard, off));
      uintptr_t lo = reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(4095u);
      uintptr_t hi = (reinterpret_cast<uintptr_t>(p) + bytes + 4095u) &
                     ~static_cast<uintptr_t>(4095u);
      if (lo < map_lo) lo = map_lo;
      if (hi > map_hi) hi = map_hi;
      if (hi > lo) ranges.push_back(Range{lo, hi});
    };
    add(pt.gate_shard, pt.gate_off, pt.gate_expert * n_expert_);
    add(pt.up_shard, pt.up_off, pt.up_expert * n_expert_);
    add(pt.down_shard, pt.down_off, pt.down_expert * n_expert_);
  }
  if (ranges.empty()) return;
  std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
    return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
  });
  std::vector<Range> merged;
  for (const Range& r : ranges) {
    if (!merged.empty() && r.lo <= merged.back().hi) {
      merged.back().hi = std::max(merged.back().hi, r.hi);
    } else {
      merged.push_back(r);
    }
  }
  std::vector<void*> added;
  try {
    for (const Range& r : merged) {
      be.register_host(reinterpret_cast<void*>(r.lo), r.hi - r.lo);
      added.push_back(reinterpret_cast<void*>(r.lo));
    }
  } catch (const std::exception&) {
    for (void* p : added) be.unregister_host(p);
    for (PrefillTensors& pt : prefill_tensors_) pt.ok = false;
    return;
  }
  for (void* p : added) pinned_.push_back(p);
  for (PrefillTensors& pt : prefill_tensors_) pt.pinned = pt.ok;
}

void Engine::pin_expert_storage(Backend& be) {
  if (pinned_backend_) return;
  pinned_backend_ = &be;
  // What a backend's host import is allowed to start on: the Metal page size.
  constexpr uint64_t kPinAlign = 16384;
  auto pin = [this, &be](void* p, uint64_t bytes) {
    if (p == nullptr || bytes == 0) return;
    be.register_host(p, bytes);
    pinned_.push_back(p);
  };
  if (be.kind() == DeviceKind::Kuda && pool_ && be.supports_shared_pool()) {
    const uint32_t n = pool_->layers();
    shared_pool_layers_.assign(n, SharedPoolLayer{});
    pool_->release_storage();
    bool ok = true;
    for (uint32_t il = 0; il < n; ++il) {
      const uint64_t cap = pool_->layer_bytes(il);
      if (cap == 0) continue;
      void* p = be.alloc_shared(cap);
      if (p == nullptr) {
        ok = false;
        break;
      }
      pool_->rebind_storage(il, p);
      shared_pool_layers_[il] = SharedPoolLayer{p, cap};
    }
    if (ok) {
      be.finish_shared_pool();
      shared_pool_ = true;
    } else {
      for (const SharedPoolLayer& sp : shared_pool_layers_) {
        if (sp.base) be.free_shared(sp.base, sp.bytes);
      }
      shared_pool_layers_.clear();
      pool_->forget_storage();
      pool_->restore_host_storage();
      std::fprintf(stderr, "kllm: shared pool unavailable, host storage restored\n");
    }
    pin(scratch_, max_slot_ * max_used_);
  } else if (be.kind() == DeviceKind::Vulkan && pool_) {
    if (pool_storage_.empty()) {
      pool_storage_.resize(pool_->layers());
      for (uint32_t il = 0; il < pool_->layers(); ++il) {
        const uint64_t cap = pool_->layer_bytes(il);
        if (cap == 0) continue;
        auto buf = be.alloc(cap);
        pool_->rebind_storage(il, buf->data());
        pool_storage_[il] = std::move(buf);
      }
    }
  } else {
    pin(scratch_, max_slot_ * max_used_);
  }
  pin_prefill_tensors(be);
  if (be.kind() == DeviceKind::Vulkan) {
    for (const Layer& l : layers_) {
      if (l.ple) l.ple->prepare_table_device(be);
    }
    std::vector<const TensorInfo*> resident;
    for (const TensorInfo& t : set_.tensors()) {
      if (t.name == "token_embd.weight" || t.name == "per_layer_token_embd.weight") continue;
      if (t.name.find("_exps") != std::string::npos) continue;
      if (t.name.rfind("blk.", 0) == 0) {
        const char* p = t.name.c_str() + 4;
        uint32_t layer = 0;
        while (*p >= '0' && *p <= '9') {
          layer = layer * 10 + static_cast<uint32_t>(*p - '0');
          ++p;
        }
        if (layer >= n_layer_) continue;
      }
      resident.push_back(&t);
    }
    cache_->preload(be, resident);
  }
  if (be.kind() == DeviceKind::Metal) {
    for (const TensorInfo& t : index_.resident()) {
      if (t.name == "token_embd.weight") continue;
      if (t.name.find("ffn_gate_inp") != std::string::npos ||
          t.name.find("_shexp.") != std::string::npos) {
        continue;
      }
      if (t.name.rfind("blk.", 0) == 0) {
        const char* p = t.name.c_str() + 4;
        uint32_t layer = 0;
        while (*p >= '0' && *p <= '9') {
          layer = layer * 10 + static_cast<uint32_t>(*p - '0');
          ++p;
        }
        if (layer >= n_layer_) continue;
      }
      const TensorInfo* live = set_.find(t.name);
      if (live) cache_->get(be, *live);
    }
  }
  if (be.kind() == DeviceKind::Cuda) {
    for (AttnState& st : attn_state_) {
      if (st.pinned && st.pinned_be == &be) continue;
      if (st.k.base() == nullptr) continue;
      std::vector<void*> added;
      try {
        const void* bases[4] = {st.k.base(), st.v.base(), st.idx_k.base(), st.pooled.base()};
        const uint64_t bytes[4] = {st.k.bytes(), st.v.bytes(), st.idx_k.bytes(), st.pooled.bytes()};
        for (int i = 0; i < 4; ++i) {
          be.register_host(const_cast<void*>(bases[i]), static_cast<size_t>(bytes[i]));
          added.push_back(const_cast<void*>(bases[i]));
        }
      } catch (const std::exception&) {
        for (void* p : added) be.unregister_host(p);
        continue;
      }
      st.pinned = true;
      st.pinned_be = &be;
      st.update_f16_views(be, 0, attn_cfg_.kv_dim());
    }
    constexpr uint32_t kPrefillMax = 64;
    for (uint32_t il = 0; il < n_layer_; ++il) {
      const Layer& l = layers_[il];
      if (l.moe) l.moe->prepare_device(be);
      if (l.moe) l.moe->prepare_batch(be, kPrefillMax);
      if (l.attn_mix) l.attn_mix->prepare_batch(be, kPrefillMax);
      if (l.ffn_mix) l.ffn_mix->prepare_batch(be, kPrefillMax);
      if (l.attn) l.attn->prepare_batch(be, kPrefillMax);
      if (l.dn) {
        l.dn->prepare_batch(be, kPrefillMax);
        dn_state_[il].prepare_device(be, dn_cfg_);
      }
    }
    be.synchronize();
  }
  if (pool_ && !shared_pool_) {
    pool_pins_.resize(pool_->layers());
    for (uint32_t il = 0; il < pool_->layers(); ++il) {
      HostPin& hp = pool_pins_[il];
      hp.be = &be;
      hp.base = static_cast<uint8_t*>(pool_->storage(il));
      hp.capacity = pool_->layer_bytes(il);
      hp.registered = 0;
    }
  }
}

// cudaHostRegister faults in the whole range it is given, so a pool arena is
// registered a segment at a time and only as far as its entries actually reach.
void Engine::grow_pin(HostPin& pin, uint64_t bytes) {
  if (pin.base == nullptr || pin.capacity == 0) return;
  const uint64_t want = std::min((bytes + kPinSegment - 1) / kPinSegment * kPinSegment,
                                 pin.capacity);
  while (pin.registered < want) {
    const uint64_t seg = std::min(kPinSegment, pin.capacity - pin.registered);
    pin.be->register_host(pin.base + pin.registered, seg);
    pin.segments.push_back(pin.base + pin.registered);
    pin.registered += seg;
  }
}

uint64_t Engine::preload_experts() {
  if (!pool_) return 0;
  // Every slot is going to be touched, so each arena is registered in one call.
  // grow_pin() would do it a 64 MiB segment at a time, and register_host() folds
  // every segment into a buffer covering all of them, so a whole arena that way
  // costs a quadratic number of buffer objects. The pins only exist once
  // pin_expert_storage() has run, and preloading is useful without them.
  for (uint32_t il = 0; il < pool_pins_.size(); ++il) {
    HostPin& hp = pool_pins_[il];
    if (hp.base == nullptr || hp.capacity == 0 || hp.registered >= hp.capacity) continue;
    hp.be->register_host(hp.base, hp.capacity);
    hp.segments.push_back(hp.base);
    hp.registered = hp.capacity;
  }
  uint64_t placed = 0;
  for (uint32_t il = 0; il < n_layer_; ++il) {
    const MoeLayer& moe = *layers_[il].moe;
    // A pack ranks the slots by how often the router picks them, so walking slot
    // order is what makes a pool that cannot hold everything keep the hot ones.
    const std::vector<uint32_t>* order = pack_ ? &pack_->slot_order(il) : nullptr;
    for (uint32_t i = 0; i < moe.n_expert(); ++i) {
      const uint32_t id = order ? (*order)[i] : i;
      if (pool_->contains(il, id)) continue;
      void* dst = pool_->insert(il, id, /*allow_evict=*/false);
      if (dst == nullptr) continue;
      ++placed;
      prefetch_->submit_background(index_.expert(il, id), dst, [this, il, id](bool ok) {
        if (ok) {
          pool_->commit(il, id);
        } else {
          pool_->discard(il, id);
        }
      });
    }
  }
  prefetch_->wait_all();
  return placed;
}

bool Engine::build_route_table(Backend& be) {
  clear_layer_graphs();
  dev_route_ = false;
  route_table_.reset();
  route_device_storage_.clear();
  route_arena_.assign(n_layer_, nullptr);
  route_down_bytes_.assign(n_layer_, 0);
  if (!be.has_device_route()) return false;

  // A full pool routes from its own anonymous slots: a dispatch that binds the
  // pack's file-backed pages costs ~7 ms/token of extra CPU wait at every flush
  // even when every page is hot, so the pack branch is only for a pool that
  // cannot hold every expert.
  bool pack_route = pack_ != nullptr;
  if (pack_route && pool_) {
    uint32_t missing = 0;
    for (uint32_t il = 0; il < n_layer_; ++il) {
      for (uint32_t id = 0; id < n_expert_; ++id) {
        if (!pool_->contains(il, id)) ++missing;
      }
    }
    pack_route = missing != 0;
  }
  // Binding file-backed pack windows on Metal costs milliseconds per flush,
  // far more than the host router's read-back costs per token.
  if (pack_route && be.kind() == DeviceKind::Metal) return false;
  if (pack_route) {
    // A pack gives every expert a fixed slot, so the table does not depend on
    // what the pool happens to hold. The slots are mapped file pages: one the
    // OS has paged out is faulted back in by the device access itself, which is
    // what lets a pool smaller than the expert set still route on the device.
    // The group kernel binds one buffer per layer, so each layer gets its own
    // window and its offsets are relative to that window.
    constexpr uint64_t kPinAlign = 16384;
    const uint32_t shard = store_->shard_count() - 1;
    uint8_t* pack_base =
        const_cast<uint8_t*>(static_cast<const uint8_t*>(store_->map(shard, 0)));
    std::vector<uint64_t> begin(n_layer_, 0), end(n_layer_, 0);
    for (uint32_t il = 0; il < n_layer_; ++il) {
      if (!layers_[il].moe->can_route_device()) return false;
      begin[il] = UINT64_MAX;
      end[il] = 0;
      for (uint32_t id = 0; id < n_expert_; ++id) {
        const ExpertEntry e = pack_->entry(il, id, shard);
        begin[il] = std::min(begin[il], e.gate.file_offset);
        end[il] = std::max(end[il], e.down.file_offset + e.down.nbytes);
      }
      begin[il] -= begin[il] % kPinAlign;
      end[il] += (kPinAlign - end[il] % kPinAlign) % kPinAlign;
    }
    // Adjacent layers are contiguous in the pack, so rounding both sides to the
    // page gives the same boundary; clamping keeps a gap from overlapping.
    for (uint32_t il = 0; il + 1 < n_layer_; ++il) {
      end[il] = std::min(end[il], begin[il + 1]);
    }
    std::vector<uint32_t> table(static_cast<size_t>(n_layer_) * n_expert_, 0);
    for (uint32_t il = 0; il < n_layer_; ++il) {
      if (end[il] <= begin[il] || end[il] - begin[il] > be.max_host_window()) return false;
      try {
        be.register_host(pack_base + begin[il], end[il] - begin[il]);
      } catch (const std::exception&) {
        return false;
      }
      route_arena_[il] = pack_base + begin[il];
      route_down_bytes_[il] = pack_->entry(il, 0, shard).down.nbytes;
      for (uint32_t id = 0; id < n_expert_; ++id) {
        const ExpertEntry e = pack_->entry(il, id, shard);
        table[static_cast<size_t>(il) * n_expert_ + id] =
            static_cast<uint32_t>(e.gate.file_offset - begin[il]);
      }
    }
    route_table_ = be.alloc(table.size() * sizeof(uint32_t));
    be.copy_to_device(route_table_->data(), table.data(), table.size() * sizeof(uint32_t));
    dev_route_ = true;
    return true;
  }

  if (!pool_) return false;
  const bool device_weights = be.kind() == DeviceKind::Cuda && !opt_.device_route_off &&
                              !opt_.trace && !opt_.route_sink;
  std::vector<std::unique_ptr<Buffer>> device_storage;
  if (device_weights) device_storage.resize(n_layer_);
  std::vector<uint32_t> table(static_cast<size_t>(n_layer_) * n_expert_, 0);
  for (uint32_t il = 0; il < n_layer_; ++il) {
    const MoeLayer& moe = *layers_[il].moe;
    if (!moe.can_route_device()) return false;
    const uint8_t* base = static_cast<const uint8_t*>(pool_->storage(il));
    if (base == nullptr) return false;
    for (uint32_t id = 0; id < n_expert_; ++id) {
      const void* p = pool_->acquire(il, id);
      if (p == nullptr) return false;
      table[static_cast<size_t>(il) * n_expert_ + id] =
          static_cast<uint32_t>(static_cast<const uint8_t*>(p) - base);
      pool_->release(il, id);
    }
    if (device_weights) {
      const uint64_t bytes = pool_->span(il);
      device_storage[il] = be.alloc(bytes);
      be.copy_to_device(device_storage[il]->data(), base, bytes);
      route_arena_[il] = device_storage[il]->data();
    } else {
      route_arena_[il] = base;
    }
  }
  route_table_ = be.alloc(table.size() * sizeof(uint32_t));
  be.copy_to_device(route_table_->data(), table.data(), table.size() * sizeof(uint32_t));
  route_device_storage_ = std::move(device_storage);
  dev_route_ = true;
  return true;
}

void Engine::unpin_expert_storage(Backend& be) {
  clear_layer_graphs();
  std::exception_ptr error;
  if (be.kind() == DeviceKind::Metal || !route_device_storage_.empty() || shared_pool_) {
    try { be.synchronize(); } catch (...) { error = std::current_exception(); }
  }
  for (WeightFlight& flight : weight_flights_) {
    try { retire_weight_flight(flight); } catch (...) {
      if (!error) error = std::current_exception();
    }
    flight.weights.reset();
  }
  for (PrefillTensors& pt : prefill_tensors_) pt.pinned = false;
  dev_route_ = false;
  route_table_.reset();
  route_arena_.assign(n_layer_, nullptr);
  route_device_storage_.clear();
  for (void* p : pinned_) be.unregister_host(p);
  pinned_.clear();
  for (HostPin& hp : pool_pins_) {
    for (void* p : hp.segments) be.unregister_host(p);
    hp = HostPin{};
  }
  pool_pins_.clear();
  if (shared_pool_) {
    for (const SharedPoolLayer& sp : shared_pool_layers_) {
      if (sp.base) be.free_shared(sp.base, sp.bytes);
    }
    shared_pool_layers_.clear();
    if (pool_) pool_->forget_storage();
    shared_pool_ = false;
  }
  pinned_backend_ = nullptr;
  if (error) std::rethrow_exception(error);
}

void Engine::sync_shared_if_dirty(Backend& be) {
  if (!shared_pool_ || !pool_) return;
  if (pool_->take_storage_dirty()) be.sync_shared_writes();
}

bool Engine::layer_is_attention(uint32_t layer) const {
  return layer < layers_.size() && layers_[layer].attn != nullptr;
}

bool Engine::layer_is_ple(uint32_t layer) const {
  return layer < layers_.size() && layers_[layer].ple != nullptr;
}

void Engine::clear_layer_graphs() {
  if (graph_be_) graph_be_->synchronize();
  layer_graphs_.clear();
  graph_ready_.clear();
  tail_run_len_.clear();
  graph_covered_.clear();
  attention_mix_graphs_.clear();
  graph_be_ = nullptr;
}

void Engine::warmup(Backend& be, uint32_t tokens) {
  if (tokens == 0) return;
  tokens = std::min<uint32_t>(tokens, 56);
  const uint32_t vocab = std::max<uint32_t>(2, n_vocab());
  std::vector<uint32_t> ids(tokens);
  for (uint32_t i = 0; i < tokens; ++i) {
    ids[i] = 1 + (i * 37u) % (vocab - 1);
  }
  std::vector<float> logits(vocab);
  const std::vector<uint32_t> wins = reference_prompt_windows(tokens);
  size_t off = 0;
  for (size_t w = 0; w < wins.size(); ++w) {
    const uint32_t n = std::min<uint32_t>(wins[w], tokens - static_cast<uint32_t>(off));
    if (n == 0) break;
    const bool last = w + 1 == wins.size();
    set_head_enabled(last);
    decode_batch(be, ids.data() + off, n, last ? logits.data() : nullptr);
    off += n;
  }
  set_head_enabled(true);
  reset();
}

void Engine::reset() {
  clear_layer_graphs();
  for (WeightFlight& flight : weight_flights_) retire_weight_flight(flight);
  if (pinned_backend_ && pinned_backend_->kind() == DeviceKind::Metal)
    pinned_backend_->synchronize();
  next_weight_flight_ = 0;
  for (uint32_t il = 0; il < n_layer_; ++il) {
    if (layers_[il].dn) dn_state_[il].reset(dn_cfg_);
    if (layers_[il].attn) {
      attn_state_[il].reset(attn_cfg_, layers_[il].attn->kpool(), opt_.n_ctx, 0,
                            opt_.kv_format, opt_.kv_pool_blocks);
    }
  }
  ple_state_.reset(ple_cfg_);
  std::fill(ple_hist_.begin(), ple_hist_.end(), -1);
  if (pool_) pool_->reset_stats();
  residual_on_device_ = false;
  pos_ = 0;
  hits_ = 0;
  misses_ = 0;
  seconds_ = 0.0;
  ple_seconds_ = 0.0;
  mix_seconds_ = 0.0;
  mixer_seconds_ = 0.0;
  route_seconds_ = 0.0;
  attn_seconds_ = 0.0;
  dn_seconds_ = 0.0;
  attn_layer_seconds_ = 0.0;
  attn_proj_seconds_ = 0.0;
  attn_wait_seconds_ = 0.0;
  attn_idx_seconds_ = 0.0;
  attn_gqa_seconds_ = 0.0;
  for (auto& l : layers_) {
    if (l.attn) l.attn->reset_times();
  }
  prof_mix_seconds_ = 0.0;
  prof_dn_seconds_ = 0.0;
  prof_attn_seconds_ = 0.0;
  prof_router_seconds_ = 0.0;
  prof_moe_seconds_ = 0.0;
  prof_head_seconds_ = 0.0;
  prof_mix_gpu_seconds_ = 0.0;
  prof_dn_gpu_seconds_ = 0.0;
  prof_attn_gpu_seconds_ = 0.0;
  prof_router_gpu_seconds_ = 0.0;
  prof_moe_gpu_seconds_ = 0.0;
  prof_head_gpu_seconds_ = 0.0;
  attn_layer_seconds_ = 0.0;
  gather_seconds_ = 0.0;
  moe_seconds_ = 0.0;
  graph_seconds_ = 0.0;
  head_seconds_ = 0.0;
}

void Engine::gather_begin(uint32_t layer, const MoeLayer& moe, const ExpertSelection& sel,
                          const std::vector<uint32_t>& prewarm, Gather& g, bool tracked) {
  for (auto it = prewarm_reads_.begin(); it != prewarm_reads_.end();) {
    if (!it->second->ready()) { ++it; continue; }
    try {
      it->second->wait();
      pool_->commit(it->first.first, it->first.second);
    } catch (...) {
      pool_->discard(it->first.first, it->first.second);
    }
    it = prewarm_reads_.erase(it);
  }
  g.layer = layer;
  g.ordered = sel;
  bool hit[kMaxExpertsUsed] = {};
  bool loading[kMaxExpertsUsed] = {};
  std::shared_ptr<ReadTicket> reads[kMaxExpertsUsed];

  for (uint32_t i = 0; i < sel.n; ++i) {
    const uint32_t id = sel.ids[i];
    g.pinned[i] = false;
    g.slots[i] = nullptr;
    if (!pool_) continue;
    if (const void* p = pool_->acquire(layer, id)) {
      g.slots[i] = p;
      g.pinned[i] = true;
      hit[i] = true;
      ++hits_;
    }
  }

  for (uint32_t i = 0; i < sel.n; ++i) {
    if (hit[i]) continue;
    const uint32_t id = sel.ids[i];
    if (pool_) {
      if (pool_->contains(layer, id)) {
        const auto read = prewarm_reads_.find({layer, id});
        if (tracked && read != prewarm_reads_.end()) {
          reads[i] = read->second;
          loading[i] = true;
          ++misses_;
          continue;
        }
        // A speculative read for this expert is still in flight: let it land
        // rather than reading the same bytes twice.
        prefetch_->wait_all();
        if (const void* p = pool_->acquire(layer, id)) {
          g.slots[i] = p;
          g.pinned[i] = true;
          hit[i] = true;
          ++hits_;
          continue;
        }
      }
      if (void* dst = pool_->insert(layer, id, /*allow_evict=*/true)) {
        g.loading[i] = true;
        if (tracked) reads[i] = prefetch_->submit_tracked(index_.expert(layer, id), dst);
        else prefetch_->submit(index_.expert(layer, id), dst);
        loading[i] = true;
        ++misses_;
        continue;
      }
    }
    uint8_t* dst = scratch_ + static_cast<uint64_t>(i) * moe.slot_bytes();
    if (tracked) reads[i] = prefetch_->submit_tracked(index_.expert(layer, id), dst);
    else prefetch_->submit(index_.expert(layer, id), dst);
    g.slots[i] = dst;
    ++misses_;
  }

  // Queued behind the foreground reads, so a free worker picks it up without
  // ever delaying the ones this token is waiting on.
  if (pool_) {
    for (uint32_t id : prewarm) {
      if (tracked && (pool_->contains(layer, id) ||
                      prefetch_->background_pending() >= static_cast<size_t>(prefetch_->depth())))
        continue;
      void* dst = pool_->insert(layer, id, /*allow_evict=*/false);
      if (dst == nullptr) continue;
      if (tracked) {
        prewarm_reads_[{layer, id}] = prefetch_->submit_tracked(index_.expert(layer, id), dst, true);
        continue;
      }
      prefetch_->submit_background(index_.expert(layer, id), dst,
                                   [this, layer, id](bool ok) {
                                     if (ok) {
                                       pool_->commit(layer, id);
                                     } else {
                                       pool_->discard(layer, id);
                                     }
                                   });
    }
  }

  // Resident experts first: the mixture is a sum, so the device can start on
  // them while the cold ones are still coming off the disk.
  const void* slots[kMaxExpertsUsed] = {};
  bool pinned[kMaxExpertsUsed] = {};
  uint32_t at = 0;
  for (int pass = 0; pass < 2; ++pass) {
    for (uint32_t i = 0; i < sel.n; ++i) {
      if (hit[i] != (pass == 0)) continue;
      g.ordered.ids[at] = sel.ids[i];
      g.ordered.weights[at] = sel.weights[i];
      g.loading[at] = loading[i];
      g.reads[at] = std::move(reads[i]);
      slots[at] = g.slots[i];
      pinned[at] = g.pinned[i];
      g.reduce_order[i] = at;
      if (hit[i]) ++g.n_ready;
      ++at;
    }
  }
  g.ordered.n = at;
  for (uint32_t i = 0; i < at; ++i) {
    g.slots[i] = slots[i];
    g.pinned[i] = pinned[i];
  }
}

void Engine::gather_end(Gather& g) {
  prefetch_->wait_idle();
  for (uint32_t i = 0; i < g.ordered.n; ++i) {
    if (!g.loading[i]) continue;
    const uint32_t id = g.ordered.ids[i];
    pool_->commit(g.layer, id);
    g.slots[i] = pool_->acquire(g.layer, id);
    g.pinned[i] = true;
  }
}

void Engine::retire_weight_flight(WeightFlight& flight) {
  std::exception_ptr error;
  if (flight.completion) {
    try { flight.completion->wait(); } catch (...) { error = std::current_exception(); }
    flight.completion.reset();
  }
  for (uint32_t i = 0; i < flight.n; ++i) pool_->release(flight.layer, flight.ids[i]);
  flight.n = 0;
  if (error) std::rethrow_exception(error);
}

const float* Engine::forward_moe_pipeline(Backend& be, uint32_t layer,
                                          const ExpertSelection& sel,
                                          const std::vector<uint32_t>& prewarm,
                                          const float* x) {
  for (WeightFlight& flight : weight_flights_) {
    if (flight.completion && flight.completion->ready()) retire_weight_flight(flight);
  }
  const MoeLayer& moe = *layers_[layer].moe;
  Gather g;
  try {
    gather_begin(layer, moe, sel, prewarm, g, true);
    sync_shared_if_dirty(be);
    if (pool_ && layer < pool_pins_.size()) grow_pin(pool_pins_[layer], pool_->span(layer));
    if (g.n_ready == sel.n) {
      const float* result = moe.forward(be, g.slots, g.ordered, x, nullptr);
      for (uint32_t i = 0; i < sel.n; ++i) {
        if (g.pinned[i]) pool_->release(layer, g.ordered.ids[i]);
      }
      return result;
    }
    ExpertSelection scheduled = g.ordered;
    const void* slots[kMaxExpertsUsed] = {};
    uint32_t compute_order[kMaxExpertsUsed] = {};
    bool done[kMaxExpertsUsed] = {};
    uint32_t next = g.n_ready;
    auto begin_flight = [&]() -> WeightFlight& {
      WeightFlight& flight = weight_flights_[next_weight_flight_++ % 2];
      retire_weight_flight(flight);
      flight.layer = layer;
      return flight;
    };
    auto transfer_pin = [&](WeightFlight& flight, uint32_t i) {
      if (!g.pinned[i]) return;
      flight.ids[flight.n++] = g.ordered.ids[i];
      g.pinned[i] = false;
    };
    WeightFlight& resident = begin_flight();
    moe.forward_shared(be, x);
    for (uint32_t i = 0; i < g.n_ready; ++i) {
      slots[i] = g.slots[i];
      done[i] = true;
      compute_order[i] = i;
    }
    moe.forward_stage(be, slots, scheduled, 0, g.n_ready, x);
    for (uint32_t i = 0; i < g.n_ready; ++i) transfer_pin(resident, i);
    resident.completion = be.submit_completion();

    while (next < sel.n) {
      std::vector<std::shared_ptr<ReadTicket>> pending;
      uint32_t ready[kMaxExpertsUsed];
      uint32_t count = 0;
      for (uint32_t i = g.n_ready; i < sel.n; ++i) {
        if (done[i]) continue;
        if (g.reads[i]->ready()) ready[count++] = i;
        else pending.push_back(g.reads[i]);
      }
      if (count == 0) {
        prefetch_->wait_any(pending);
        continue;
      }
      WeightFlight& flight = begin_flight();
      const uint32_t begin = next;
      for (uint32_t at = 0; at < count; ++at) {
        const uint32_t i = ready[at];
        g.reads[i]->wait();
        if (g.loading[i]) {
          pool_->commit(layer, g.ordered.ids[i]);
          prewarm_reads_.erase({layer, g.ordered.ids[i]});
          g.slots[i] = pool_->acquire(layer, g.ordered.ids[i]);
          g.pinned[i] = true;
          g.loading[i] = false;
        }
        if (be.is_device_addressable(g.slots[i])) {
          slots[next] = g.slots[i];
        } else {
          if (!flight.weights) flight.weights = be.alloc(max_slot_ * max_used_);
          uint8_t* dst = static_cast<uint8_t*>(flight.weights->data()) + at * moe.slot_bytes();
          be.copy_host_visible(dst, g.slots[i], moe.slot_bytes());
          slots[next] = dst;
        }
        scheduled.ids[next] = g.ordered.ids[i];
        scheduled.weights[next] = g.ordered.weights[i];
        compute_order[i] = next++;
        done[i] = true;
        transfer_pin(flight, i);
      }
      moe.forward_stage(be, slots, scheduled, begin, next, x);
      flight.completion = be.submit_completion();
    }
    uint32_t order[kMaxExpertsUsed];
    for (uint32_t i = 0; i < sel.n; ++i) order[i] = compute_order[g.reduce_order[i]];
    return moe.forward_reduce(be, scheduled, x, nullptr, order, true);
  } catch (...) {
    const std::exception_ptr error = std::current_exception();
    try { prefetch_->wait_all(); } catch (...) {}
    try { be.synchronize(); } catch (...) {}
    for (WeightFlight& flight : weight_flights_) {
      try { retire_weight_flight(flight); } catch (...) {}
    }
    for (uint32_t i = 0; i < sel.n; ++i) {
      if (g.pinned[i]) pool_->release(layer, g.ordered.ids[i]);
      if (g.loading[i]) pool_->discard(layer, g.ordered.ids[i]);
    }
    std::rethrow_exception(error);
  }
}

void Engine::decode(Backend& be, uint32_t token, float* logits, const float* embedding) {
  auto t = std::chrono::steady_clock::now();
  const auto t0 = t;
  const uint32_t n_embd = hc_cfg_.n_embd;
  const uint32_t hc = hc_cfg_.hc;
  const size_t hc_bytes = static_cast<size_t>(hc) * n_embd * sizeof(float);

  // Every phase boundary goes through here, so the breakdown in stats() always
  // sums to decode_seconds.
  auto lap = [this, &t](double& acc) {
    const auto now = std::chrono::steady_clock::now();
    acc += std::chrono::duration<double>(now - t).count();
    t = now;
  };
  // The same interval credited to a total and to one of its parts.
  auto lap2 = [&t](double& total, double& part) {
    const auto now = std::chrono::steady_clock::now();
    const double d = std::chrono::duration<double>(now - t).count();
    total += d;
    part += d;
    t = now;
  };
  // Profiling waits for the device before it stops the clock, so a phase is
  // measured as the GPU time it actually costs plus one flush.
  be.sync_accounting();
  double gpu_mark = be.gpu_seconds();
  auto prof = [this, &be, &lap, &gpu_mark](double& acc, double& gpu_acc) {
    if (!opt_.profile) return;
    be.synchronize();
    be.sync_accounting();
    const double now = be.gpu_seconds();
    gpu_acc += now - gpu_mark;
    gpu_mark = now;
    lap(acc);
  };

  // The wide residual lives on the device for the whole token: a block, the
  // combine that folds it back in and the next mixer then share one command
  // buffer, and the only wait a layer forces is the router's read-back.
  if (!res_dev_ || res_be_ != &be) {
    clear_layer_graphs();
    res_dev_ = be.alloc(hc_bytes);
    res_norm_dev_ = be.alloc(hc_bytes);
    res_be_ = &be;
  }
  void* res_dev = res_dev_->data();
  float* res_norm = static_cast<float*>(res_norm_dev_->data());
  // A trace or a route sink needs the selection on the host, so those two turn
  // the device router off no matter what the pool holds.
  const bool dev_route =
      dev_route_ && !opt_.device_route_off && !opt_.trace && !opt_.route_sink;
  const bool use_graphs = dev_route && !opt_.profile && pinned_backend_ == &be &&
                          be.has_execution_graph();
  const bool norm_fuse = !use_graphs && be.kind() == DeviceKind::Vulkan;
  if (use_graphs && layer_graphs_.empty()) {
    layer_graphs_.resize(n_layer_);
    graph_ready_.assign(n_layer_, false);
    tail_run_len_.assign(n_layer_, 0);
    graph_covered_.assign(n_layer_, 0);
    attention_mix_graphs_.resize(n_layer_);
    graph_be_ = &be;
  }
  if (!graph_covered_.empty()) {
    std::fill(graph_covered_.begin(), graph_covered_.end(), 0);
  }
  if (embedding) {
    std::memcpy(embd_.data(), embedding, n_embd * sizeof(float));
  } else {
    emb_->lookup(token, embd_.data());
  }
  for (uint32_t c = 0; c < hc; ++c) {
    std::memcpy(res_hc_.data() + static_cast<size_t>(c) * n_embd, embd_.data(),
                n_embd * sizeof(float));
  }
  be.copy_to_device_async(res_dev, res_hc_.data(), hc_bytes);
  if (norm_fuse) {
    const HcMix& m0 = *layers_[0].attn_mix;
    be.rms_norm_grouped(static_cast<const float*>(res_dev),
                        static_cast<const float*>(cache_->get(be, *m0.norm_tensor())),
                        res_norm, hc, n_embd, m0.config().eps, hc);
  }

  for (uint32_t s = ple_hist_.size(); s-- > 1;) ple_hist_[s] = ple_hist_[s - 1];
  ple_hist_[0] = static_cast<int32_t>(token);

  // Tracing a device-resident value costs a wait, so the hook pays for one per
  // step only when it is installed.
  std::vector<float> trace_buf;
  auto emit = [this](uint32_t il, const char* tag, const float* v, size_t n) {
    if (opt_.trace) opt_.trace(il, tag, v, n);
  };
  auto emit_dev = [this, &be, &trace_buf](uint32_t il, const char* tag, const void* dev,
                                          size_t n) {
    if (!opt_.trace) return;
    trace_buf.resize(n);
    be.copy_to_host_async(trace_buf.data(), dev, n * sizeof(float));
    be.synchronize();
    opt_.trace(il, tag, trace_buf.data(), n);
  };

  for (uint32_t il = 0; il < n_layer_; ++il) {
    const Layer& l = layers_[il];
    if (!graph_covered_.empty() && graph_covered_[il]) {
      continue;
    }
    if (l.ple) {
      ple_context(ple_cfg_, ple_hist_.data(), ctx_.data());
      ple_rows(ple_cfg_, ctx_.data(), rows_.data());
      const bool device = l.ple->forward_device(be, *cache_, *prefetch_, rows_.data(),
                                                static_cast<float*>(res_dev), ple_state_);
      if (device) {
        emit_dev(il, "ple_res", res_dev, res_hc_.size());
      } else {
        be.copy_to_host_async(res_hc_.data(), res_dev, hc_bytes);
        be.synchronize();
        l.ple->forward(be, *cache_, *prefetch_, rows_.data(), res_hc_.data(), ple_state_);
        be.copy_to_device_async(res_dev, res_hc_.data(), hc_bytes);
        emit(il, "ple_res", res_hc_.data(), res_hc_.size());
      }
      lap(ple_seconds_);
      if (norm_fuse) {
        const HcMix& ma = *l.attn_mix;
        be.rms_norm_grouped(static_cast<const float*>(res_dev),
                            static_cast<const float*>(cache_->get(be, *ma.norm_tensor())),
                            res_norm, hc, n_embd, ma.config().eps, hc);
      }
    }

    const bool graph_eligible = use_graphs && l.dn;
    if (graph_eligible && (layer_graphs_[il] || graph_ready_[il])) {
      if (!layer_graphs_[il]) {
        layer_graphs_[il] = be.capture_graph([&] {
          const float* inj_attn = nullptr;
          const float* cur = l.attn_mix->forward_queued(
              be, *cache_, static_cast<const float*>(res_dev), nullptr, &inj_attn);
          const float* block = l.dn->forward(be, *cache_, cur, nullptr, dn_state_[il]);
          be.hc_combine(static_cast<float*>(res_dev), block, inj_attn, hc, n_embd, 1, hc);
          const float* inj_ffn = nullptr;
          const float* ffn = l.ffn_mix->forward_queued(
              be, *cache_, static_cast<const float*>(res_dev), nullptr, &inj_ffn);
          const float* router_logits = l.moe->route_logits_device(be, ffn);
          const float* mixture = l.moe->forward_device(
              be, router_logits, route_arena_[il], static_cast<const uint32_t*>(route_table_->data()),
              il * n_expert_, ffn, nullptr);
          be.hc_combine(static_cast<float*>(res_dev), mixture, inj_ffn, hc, n_embd, 1, hc);
        });
      }
      layer_graphs_[il]->replay();
      lap(graph_seconds_);
      continue;
    }
    const uint64_t capture_serial = graph_eligible ? be.graph_capture_serial() : 0;

    // The mixer output feeds the block directly, so it stays on the device and
    // the block's own wait is the only one this half of the layer pays.
    const float* inj_attn = nullptr;
    const float* cur_dev;
    be.set_sync_tag("S1 attn_mix");
    const bool mix_graph_eligible = use_graphs && l.attn;
    if (mix_graph_eligible &&
        (attention_mix_graphs_[il].graph || attention_mix_graphs_[il].ready)) {
      auto& mix = attention_mix_graphs_[il];
      if (!mix.graph) {
        mix.graph = be.capture_graph([&] {
          mix.mixed = l.attn_mix->forward_queued(
              be, *cache_, static_cast<const float*>(res_dev), nullptr, &mix.inject);
        });
      }
      mix.graph->replay();
      cur_dev = mix.mixed;
      inj_attn = mix.inject;
      lap(graph_seconds_);
    } else {
      const uint64_t mix_capture_serial = mix_graph_eligible ? be.graph_capture_serial() : 0;
      cur_dev = norm_fuse
                    ? l.attn_mix->forward_queued_normed(be, *cache_, res_norm, nullptr,
                                                        &inj_attn)
                    : l.attn_mix->forward_queued(be, *cache_, static_cast<const float*>(res_dev),
                                                 nullptr, &inj_attn);
      if (mix_graph_eligible) {
        auto& mix = attention_mix_graphs_[il];
        mix.mixed = cur_dev;
        mix.inject = inj_attn;
        mix.ready = mix_capture_serial == be.graph_capture_serial();
      }
      lap2(mix_seconds_, mixer_seconds_);
    }
    prof(prof_mix_seconds_, prof_mix_gpu_seconds_);
    const float* blk_dev;
    be.set_sync_tag("S2 block");
    if (l.dn) {
      blk_dev = l.dn->forward(be, *cache_, cur_dev, nullptr, dn_state_[il]);
      lap(dn_seconds_);
      prof(prof_dn_seconds_, prof_dn_gpu_seconds_);
    } else {
      blk_dev = l.attn->forward(be, *cache_, cur_dev, nullptr, attn_state_[il], pos_);
      lap(attn_layer_seconds_);
      {
        const AttnTimes& at = l.attn->last();
        attn_proj_seconds_ += at.proj_seconds;
        attn_wait_seconds_ += at.wait_seconds;
        attn_idx_seconds_ += at.idx_seconds;
        attn_gqa_seconds_ += at.gqa_seconds;
      }
      prof(prof_attn_seconds_, prof_attn_gpu_seconds_);
    }
    const bool tail_graph_eligible = use_graphs && l.attn;
    uint32_t tail_run = 0;
    bool tail_ready_to_capture = true;
    if (tail_graph_eligible && !layer_graphs_[il]) {
      for (uint32_t j = il + 1; j < n_layer_; ++j) {
        if (!layers_[j].dn || layer_is_ple(j)) break;
        if (!graph_ready_[j] || layer_graphs_[j]) {
          tail_ready_to_capture = false;
          break;
        }
        ++tail_run;
      }
    }
    if (tail_graph_eligible && tail_ready_to_capture &&
        (layer_graphs_[il] || graph_ready_[il])) {
      if (!layer_graphs_[il]) {
        tail_run_len_[il] = tail_run;
        layer_graphs_[il] = be.capture_graph([&, tail_run] {
          be.hc_combine(static_cast<float*>(res_dev), blk_dev, inj_attn, hc, n_embd, 1, hc);
          const float* inj_ffn = nullptr;
          const float* ffn = l.ffn_mix->forward_queued(
              be, *cache_, static_cast<const float*>(res_dev), nullptr, &inj_ffn);
          const float* router_logits = l.moe->route_logits_device(be, ffn);
          const float* mixture = l.moe->forward_device(
              be, router_logits, route_arena_[il], static_cast<const uint32_t*>(route_table_->data()),
              il * n_expert_, ffn, nullptr);
          be.hc_combine(static_cast<float*>(res_dev), mixture, inj_ffn, hc, n_embd, 1, hc);
          for (uint32_t r = 0; r < tail_run; ++r) {
            const uint32_t j = il + 1 + r;
            const Layer& dl = layers_[j];
            const float* dinj_attn = nullptr;
            const float* dcur = dl.attn_mix->forward_queued(
                be, *cache_, static_cast<const float*>(res_dev), nullptr, &dinj_attn);
            const float* dblock = dl.dn->forward(be, *cache_, dcur, nullptr, dn_state_[j]);
            be.hc_combine(static_cast<float*>(res_dev), dblock, dinj_attn, hc, n_embd, 1, hc);
            const float* dinj_ffn = nullptr;
            const float* dffn = dl.ffn_mix->forward_queued(
                be, *cache_, static_cast<const float*>(res_dev), nullptr, &dinj_ffn);
            const float* drlog = dl.moe->route_logits_device(be, dffn);
            const float* dmix = dl.moe->forward_device(
                be, drlog, route_arena_[j], static_cast<const uint32_t*>(route_table_->data()),
                j * n_expert_, dffn, nullptr);
            be.hc_combine(static_cast<float*>(res_dev), dmix, dinj_ffn, hc, n_embd, 1, hc);
          }
        });
      }
      layer_graphs_[il]->replay();
      const uint32_t covered = tail_run_len_[il];
      for (uint32_t r = 0; r < covered; ++r) {
        graph_covered_[il + 1 + r] = 1;
      }
      lap(graph_seconds_);
      continue;
    }
    const uint64_t tail_capture_serial = tail_graph_eligible ? be.graph_capture_serial() : 0;
    if (norm_fuse) {
      const HcMix& mf = *l.ffn_mix;
      be.hc_combine_norm(static_cast<float*>(res_dev), blk_dev, inj_attn, hc, n_embd,
                         static_cast<const float*>(cache_->get(be, *mf.norm_tensor())), hc,
                         mf.config().eps, res_norm, hc);
    } else {
      be.hc_combine(static_cast<float*>(res_dev), blk_dev, inj_attn, hc, n_embd, 1, hc);
    }
    be.set_sync_tag("S3 combine1");
    emit_dev(il, "attn_mix", cur_dev, n_embd);
    emit_dev(il, "attn_inject", inj_attn, hc);
    emit_dev(il, "attn", blk_dev, n_embd);
    emit_dev(il, "attn_combine", res_dev, static_cast<size_t>(hc) * n_embd);
    lap(attn_seconds_);

    // The mixer feeds the router, which feeds the selection, so the two share
    // one command buffer and the router's read-back is the only wait. When
    // every expert is resident the read-back goes away too: the device picks
    // its own experts and the whole mixture stays in one buffer.
    const float* inj_ffn = nullptr;
    be.set_sync_tag("S4 ffn_mix");
    const float* ffn_dev =
        norm_fuse ? l.ffn_mix->forward_queued_normed(be, *cache_, res_norm, nullptr, &inj_ffn)
                  : l.ffn_mix->forward_queued(be, *cache_, static_cast<const float*>(res_dev),
                                              nullptr, &inj_ffn);
    lap2(mix_seconds_, mixer_seconds_);
    prof(prof_mix_seconds_, prof_mix_gpu_seconds_);
    emit_dev(il, "ffn_mix", ffn_dev, n_embd);
    emit_dev(il, "ffn_inject", inj_ffn, hc);

    const float* moe_dev = nullptr;
    if (dev_route) {
      const float* rlog = l.moe->route_logits_device(be, ffn_dev);
      moe_dev = l.moe->forward_device(be, rlog, route_arena_[il],
                                      static_cast<const uint32_t*>(route_table_->data()),
                                      il * n_expert_, ffn_dev, nullptr);
      be.set_sync_tag("S6 mixture");
      lap2(mix_seconds_, route_seconds_);
      lap(gather_seconds_);
      prof(prof_moe_seconds_, prof_moe_gpu_seconds_);
    } else {
    l.moe->route_logits(be, ffn_dev, route_logits_.data());
    be.set_sync_tag("S5 router");
    emit(il, "ffn_route_logits", route_logits_.data(), l.moe->n_expert());
    const ExpertSelection sel = route_topk(route_logits_.data(), l.moe->n_expert(),
                                           l.moe->n_expert_used());
    for (uint32_t i = 0; i < sel.n; ++i) route_ids_[i] = static_cast<float>(sel.ids[i]);
    emit(il, "ffn_route_ids", route_ids_.data(), sel.n);
    if (opt_.route_sink) opt_.route_sink(il, sel.ids, sel.n);
    lap2(mix_seconds_, route_seconds_);
    prof(prof_router_seconds_, prof_router_gpu_seconds_);
    std::vector<uint32_t> prewarm;
    if (pool_) {
      softmax(route_logits_.data(), l.moe->n_expert(), route_probs_.data());
      pool_->observe(il, sel.ids, sel.weights, sel.n);
      prewarm = pool_->speculate(il, route_probs_.data(), l.moe->n_expert(), sel.ids, sel.n);
    }
    if (be.kind() == DeviceKind::Metal || be.kind() == DeviceKind::Kuda) {
      moe_dev = forward_moe_pipeline(be, il, sel, prewarm, ffn_dev);
      lap(gather_seconds_);
    } else {
    Gather g;
    be.set_sync_tag("S6 gather");
    gather_begin(il, *l.moe, sel, prewarm, g);
    lap(gather_seconds_);
    // The slots this layer is about to hand the device may sit above the span
    // registered so far, so extend the registration before the first use rather
    // than between the two halves of the mixture.
    if (pool_ && il < pool_pins_.size()) grow_pin(pool_pins_[il], pool_->span(il));
    if (g.n_ready < g.ordered.n) {
      // The experts already in the pool go to the device now, so the reads for
      // the cold ones overlap the mixture instead of stalling in front of it.
      l.moe->forward_stage(be, g.slots, g.ordered, 0, g.n_ready, ffn_dev);
      be.submit();
      gather_end(g);
      lap(gather_seconds_);
      l.moe->forward_stage(be, g.slots, g.ordered, g.n_ready, g.ordered.n, ffn_dev);
    } else {
      l.moe->forward_stage(be, g.slots, g.ordered, 0, g.ordered.n, ffn_dev);
    }
    moe_dev = l.moe->forward_reduce(be, g.ordered, ffn_dev, nullptr, g.reduce_order);
    be.set_sync_tag("S7 reduce");
    for (uint32_t i = 0; i < g.ordered.n; ++i) {
      if (g.pinned[i]) pool_->release(il, g.ordered.ids[i]);
    }
    }
    }
    if (norm_fuse && il + 1 < n_layer_ && !layers_[il + 1].ple) {
      const HcMix& mn = *layers_[il + 1].attn_mix;
      be.hc_combine_norm(static_cast<float*>(res_dev), moe_dev, inj_ffn, hc, n_embd,
                         static_cast<const float*>(cache_->get(be, *mn.norm_tensor())), hc,
                         mn.config().eps, res_norm, hc);
    } else {
      be.hc_combine(static_cast<float*>(res_dev), moe_dev, inj_ffn, hc, n_embd, 1, hc);
    }
    if (dev_route && be.kind() == DeviceKind::Vulkan && !opt_.profile &&
        (static_cast<int>(il) + 1) % 2 == 0) {
      be.submit();
    }
    be.set_sync_tag("S8 combine2");
    emit_dev(il, "ffn_out", moe_dev, n_embd);
    emit_dev(il, "ffn_combine", res_dev, static_cast<size_t>(hc) * n_embd);
    lap(moe_seconds_);
    prof(prof_moe_seconds_, prof_moe_gpu_seconds_);
    if (graph_eligible) graph_ready_[il] = capture_serial == be.graph_capture_serial();
    if (tail_graph_eligible) graph_ready_[il] = tail_capture_serial == be.graph_capture_serial();
  }

  if (pool_) pool_->advance_token();
  if (head_enabled_) {
    head_->forward(be, *cache_, static_cast<const float*>(res_dev), logits);
    for (WeightFlight& flight : weight_flights_) retire_weight_flight(flight);
    lap(head_seconds_);
    prof(prof_head_seconds_, prof_head_gpu_seconds_);
  }
  residual_on_device_ = true;
  ++pos_;
  prefetch_routed_slots(be);

  seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// The pack route reads its slots straight out of the mapping, so a slot the OS
// has paged out is faulted back in on the device's own timeline. The router
// picks almost the same experts token after token, so asking for this token's
// slots now lets those reads start before the next token needs them.
void Engine::prefetch_routed_slots(Backend& be) {
  if (be.kind() == DeviceKind::Cuda) return;
  static const bool off = std::getenv("KLLM_SLOT_PREFETCH") != nullptr &&
                            std::string(std::getenv("KLLM_SLOT_PREFETCH")) == "0";
  if (!dev_route_ || !pack_ || off) return;

  for (uint32_t il = 0; il < n_layer_; ++il) {
    const uint32_t* off = layers_[il].moe->route_offsets();
    if (off == nullptr || route_arena_[il] == nullptr) continue;
    const uint32_t k = layers_[il].moe->n_expert_used();
    uint8_t* base = const_cast<uint8_t*>(static_cast<const uint8_t*>(route_arena_[il]));
    for (uint32_t i = 0; i < k; ++i) {
      const uint64_t begin = off[i];
      const uint64_t end = off[2 * k + i] + route_down_bytes_[il];
      if (end > begin) ::madvise(base + begin, static_cast<size_t>(end - begin), MADV_WILLNEED);
    }
  }
}

void Engine::decode_batch(Backend& be, const uint32_t* tokens, uint32_t n_tokens,
                          float* logits) {
  if (n_tokens == 0) return;
  if (n_tokens > 64) throw std::runtime_error("decode_batch takes at most 64 tokens");
  clear_layer_graphs();

  const uint32_t hc = hc_cfg_.hc;
  const uint32_t n_embd = hc_cfg_.n_embd;
  const uint64_t hc_bytes = static_cast<uint64_t>(hc) * n_embd * sizeof(float);
  const uint64_t emb_bytes = static_cast<uint64_t>(n_embd) * sizeof(float);
  // The mixers keep the inject weights interleaved with the low-rank projection
  // output, so a window's inject vector t sits at base + t * inj_stride.
  const uint32_t inj_stride = hc_cfg_.n_lo + hc;
  const auto t0 = std::chrono::steady_clock::now();


  if (!res_batch_ || res_batch_be_ != &be || res_batch_cap_ < n_tokens) {
    res_batch_ = be.alloc(n_tokens * hc_bytes);
    res_batch_be_ = &be;
    res_batch_cap_ = n_tokens;
  }
  uint8_t* res = static_cast<uint8_t*>(res_batch_->data());
  if (!res_norm_batch_dev_ || res_norm_batch_be_ != &be || res_norm_batch_cap_ < n_tokens) {
    res_norm_batch_dev_ = be.alloc(n_tokens * hc_bytes);
    res_norm_batch_be_ = &be;
    res_norm_batch_cap_ = n_tokens;
  }
  float* res_norm_batch = static_cast<float*>(res_norm_batch_dev_->data());
  const bool norm_fuse_batch = be.kind() == DeviceKind::Vulkan;
  bool next_attn_normed = false;
  // A window keeps the mixture per token, so it needs the same device-side
  // router decode() uses; the host one would put a read-back per layer per
  // token back into a path whose whole point is to have none.
  // Prefill windows keep the host route: the reference 52+4 path was
  // validated there and the batched device router only handles up to 16
  // tokens anyway. Decode still takes the device route.
  const bool dev_route = dev_route_ && !opt_.device_route_off && !opt_.trace &&
                         !opt_.route_sink && be.kind() == DeviceKind::Vulkan &&
                         n_tokens <= 16u;
  // A window's cold experts: gather_begin() reads a miss into the engine's
  // n_expert_used-slot scratch, which the next token of the same window would
  // overwrite, so those slots are copied here and the copy is what the window's
  // MUL_MAT_ID reads. One allocation per window, reused by every layer.
  std::unique_ptr<Buffer> win_stage;
  uint64_t win_stage_bytes = 0;

  for (uint32_t t = 0; t < n_tokens; ++t) {
    emb_->lookup(tokens[t], embd_.data());
    for (uint32_t c = 0; c < hc; ++c) {
      std::memcpy(res_hc_.data() + static_cast<size_t>(c) * n_embd, embd_.data(), emb_bytes);
    }
    be.copy_to_device_async(res + t * hc_bytes, res_hc_.data(), hc_bytes);
  }

  auto btrace = [&](uint32_t il, const char* tag, const void* dev, size_t nbytes) {
    if (!opt_.trace) return;
    std::vector<float> tb(nbytes / sizeof(float));
    be.copy_to_host(tb.data(), dev, nbytes);
    opt_.trace(il, tag, tb.data(), tb.size());
  };
  if (opt_.trace) {
    std::vector<float> tb(static_cast<size_t>(n_tokens) * hc * n_embd);
    be.copy_to_host(tb.data(), res, tb.size() * sizeof(float));
    opt_.trace(0, "attn_mix", tb.data(), tb.size());
  }
  for (uint32_t il = 0; il < n_layer_; ++il) {
    const Layer& l = layers_[il];
    if (l.ple) {
      if (be.has_ple_device() && n_tokens > 1) {
        std::vector<uint32_t> batch_rows(static_cast<size_t>(n_tokens) * rows_.size());
        for (uint32_t t = 0; t < n_tokens; ++t) {
          for (uint32_t s = ple_hist_.size(); s-- > 1;) ple_hist_[s] = ple_hist_[s - 1];
          ple_hist_[0] = static_cast<int32_t>(tokens[t]);
          ple_context(ple_cfg_, ple_hist_.data(), ctx_.data());
          ple_rows(ple_cfg_, ctx_.data(), batch_rows.data() + static_cast<size_t>(t) * rows_.size());
        }
        if (!l.ple->forward_batch_device(be, *cache_, *prefetch_, batch_rows.data(),
                                         reinterpret_cast<float*>(res), n_tokens, ple_state_)) {
          std::vector<float> hidden(static_cast<size_t>(n_tokens) * hc * n_embd);
          be.copy_to_host(hidden.data(), res, n_tokens * hc_bytes);
          l.ple->forward_batch(be, *cache_, *prefetch_, batch_rows.data(), hidden.data(),
                               n_tokens, ple_state_);
          be.copy_to_device_async(res, hidden.data(), n_tokens * hc_bytes);
        }
      } else {
        for (uint32_t t = 0; t < n_tokens; ++t) {
          for (uint32_t s = ple_hist_.size(); s-- > 1;) ple_hist_[s] = ple_hist_[s - 1];
          ple_hist_[0] = static_cast<int32_t>(tokens[t]);
          ple_context(ple_cfg_, ple_hist_.data(), ctx_.data());
          ple_rows(ple_cfg_, ctx_.data(), rows_.data());
          if (!l.ple->forward_device(be, *cache_, *prefetch_, rows_.data(),
                                     reinterpret_cast<float*>(res + t * hc_bytes), ple_state_)) {
            be.copy_to_host_async(res_hc_.data(), res + t * hc_bytes, hc_bytes);
            be.synchronize();
            l.ple->forward(be, *cache_, *prefetch_, rows_.data(), res_hc_.data(), ple_state_);
            be.copy_to_device_async(res + t * hc_bytes, res_hc_.data(), hc_bytes);
          }
        }
      }
    }

    // The mixers hold a whole window in scratch, so one call replaces the
    // per-token chain and both projections read their weights once.
    be.set_sync_tag("B1 attn_mix");
    const float* inj_attn = nullptr;
    const bool attn_normed = next_attn_normed;
    next_attn_normed = false;
    const float* cur =
        attn_normed
            ? l.attn_mix->forward_batch_normed(be, *cache_, res_norm_batch, n_tokens, &inj_attn)
            : l.attn_mix->forward_batch(be, *cache_, reinterpret_cast<const float*>(res),
                                        n_tokens, &inj_attn);
    btrace(il, "T_mix1", cur, static_cast<size_t>(n_tokens) * n_embd * sizeof(float));

    be.set_sync_tag("B2 block");
    static const bool combine_off = std::getenv("KLLM_COMBINE_OFF") != nullptr;
    const float* blk_win = nullptr;
    if (l.dn) {
      blk_win = l.dn->forward_batch(be, *cache_, cur, n_tokens, nullptr, dn_state_[il]);
    } else {
      static const bool attn_batch_off = std::getenv("KLLM_ATTN_BATCH_OFF") != nullptr;
      const float* win =
          attn_batch_off ? nullptr
                         : l.attn->forward_batch(be, *cache_, cur, n_tokens, attn_state_[il],
                                                 pos_);
      if (win) {
        blk_win = win;
      } else {
        for (uint32_t t = 0; t < n_tokens; ++t) {
          const float* blk = l.attn->forward(be, *cache_, cur + static_cast<size_t>(t) * n_embd,
                                             nullptr, attn_state_[il], pos_ + t);
          be.hc_combine(reinterpret_cast<float*>(res + t * hc_bytes), blk,
                        inj_attn + static_cast<size_t>(t) * inj_stride, hc, n_embd, 1, hc);
        }
      }
    }
    bool ffn_normed = false;
    if (blk_win) {
      if (combine_off) {
        for (uint32_t t = 0; t < n_tokens; ++t) {
          be.hc_combine(reinterpret_cast<float*>(res + t * hc_bytes),
                        blk_win + static_cast<size_t>(t) * n_embd,
                        inj_attn + static_cast<size_t>(t) * inj_stride, hc, n_embd, 1, hc);
        }
      } else {
        const HcMix& mf = *l.ffn_mix;
        ffn_normed =
            norm_fuse_batch &&
            be.hc_combine_norm_batch(
                reinterpret_cast<float*>(res), blk_win, inj_attn, hc, n_embd, n_tokens,
                static_cast<const float*>(cache_->get(be, *mf.norm_tensor())), hc,
                mf.config().eps, res_norm_batch, inj_stride);
        if (!ffn_normed) {
          be.hc_combine(reinterpret_cast<float*>(res), blk_win, inj_attn, hc, n_embd, n_tokens,
                        inj_stride);
        }
      }
    }

    btrace(il, "T_comb1", res, n_tokens * hc_bytes);
    be.set_sync_tag("B3 ffn_mix");
    const float* inj_ffn = nullptr;
    // llama.cpp only asks for the last token's logits, and its graph reflects
    // that: the window stays whole through the last layer's attention (the KV
    // cache needs every position) and then narrows to a single column for the
    // FFN mixer, the MoE and the head.
    const bool tail_only = il + 1 == n_layer_;
    const uint32_t ffn_tokens = tail_only ? 1 : n_tokens;
    const uint32_t ffn_first = tail_only ? n_tokens - 1 : 0;
    uint8_t* res_ffn = tail_only ? res + static_cast<size_t>(ffn_first) * hc_bytes : res;
    const float* ffn =
        ffn_normed
            ? l.ffn_mix->forward_batch_normed(
                  be, *cache_, res_norm_batch + static_cast<size_t>(ffn_first) * hc * n_embd,
                  ffn_tokens, &inj_ffn)
            : l.ffn_mix->forward_batch(be, *cache_, reinterpret_cast<const float*>(res_ffn),
                                       ffn_tokens, &inj_ffn);
    btrace(il, "T_mix2", ffn, static_cast<size_t>(ffn_tokens) * n_embd * sizeof(float));

    // The whole window's mixture in one chain: the router, the device-side
    // top-k, both expert groups and the shared expert each become a single
    // dispatch over the window instead of a dozen a token.
    static const bool window_off = std::getenv("KLLM_MOE_WINDOW_OFF") != nullptr;
    if (dev_route && !window_off && l.moe->can_route_device()) {
      be.set_sync_tag("B4 moe window");
      const float* moe = nullptr;
      if (be.kind() == DeviceKind::Vulkan && ffn_tokens >= 2) {
        moe = l.moe->forward_batch_dedup(
            be, route_arena_[il], static_cast<const uint32_t*>(route_table_->data()),
            il * n_expert_, ffn, ffn_tokens, nullptr);
      }
      if (moe == nullptr) {
        moe = l.moe->forward_batch_device(
            be, route_arena_[il], static_cast<const uint32_t*>(route_table_->data()),
            il * n_expert_, ffn, ffn_tokens, nullptr);
      }
      if (moe) {
        if (combine_off) {
          for (uint32_t t = 0; t < ffn_tokens; ++t) {
            be.hc_combine(reinterpret_cast<float*>(res_ffn + static_cast<size_t>(t) * hc_bytes),
                          moe + static_cast<size_t>(t) * n_embd,
                          inj_ffn + static_cast<size_t>(t) * inj_stride, hc, n_embd, 1, hc);
          }
        } else {
          bool next_normed = false;
          if (norm_fuse_batch && il + 1 < n_layer_ && !layers_[il + 1].ple) {
            const HcMix& mn = *layers_[il + 1].attn_mix;
            next_normed = be.hc_combine_norm_batch(
                reinterpret_cast<float*>(res_ffn), moe, inj_ffn, hc, n_embd, ffn_tokens,
                static_cast<const float*>(cache_->get(be, *mn.norm_tensor())), hc,
                mn.config().eps, res_norm_batch, inj_stride);
          }
          if (next_normed) {
            next_attn_normed = true;
          } else {
            be.hc_combine(reinterpret_cast<float*>(res_ffn), moe, inj_ffn, hc, n_embd, ffn_tokens,
                          inj_stride);
          }
        }
        btrace(il, "T_end", res, n_tokens * hc_bytes);
        continue;
      }
    }

    // The mixture stays per token: gathering a union across the window would
    // mean reading a different expert set, and the MoE is not where the window
    // pays for itself.
    //
    // Unless the backend can run the window's MUL_MAT_ID: the routing still
    // happens here, eight experts per token, but the three routed projections
    // become one launch each over the whole window instead of one n == 1 matvec
    // per (token, expert) -- which is a different reduction, and for this model's
    // IQ1_M gate/up the one the reference actually runs. Every token keeps its
    // own ids: a window is not a union. Up to 8 tokens ggml runs
    // mul_mat_vec_q_moe; past that the node leaves mmvq and the backend has to
    // follow it to mul_mat_q or to the sorted per-expert fallback, so the bound
    // here is the reference's own 30-token ubatch rather than MMVQ_MAX_BATCH_SIZE.
    if (!dev_route && !window_off && ffn_tokens >= 2 && ffn_tokens <= kMaxWindowTokens &&
        be.has_moe_window()) {
      const uint32_t k = l.moe->n_expert_used();
      const uint64_t sb = l.moe->slot_bytes();
      const DirectExpertTensors* direct = nullptr;
      if (be.kind() == DeviceKind::Cuda && il < prefill_tensors_.size() &&
          prefill_tensors_[il].pinned && prefill_tensors_[il].direct.valid()) {
        direct = &prefill_tensors_[il].direct;
      }
      std::vector<ExpertSelection> sels(ffn_tokens);
      std::vector<const void*> slots(static_cast<size_t>(ffn_tokens) * k, nullptr);
      std::vector<uint32_t> pins;
      std::vector<float> win_logits;
      be.set_sync_tag("B4 router");
      const bool fast_topk = direct && l.moe->route_topk_batch(be, ffn, ffn_tokens, sels);
      if (!fast_topk) {
        win_logits.resize(static_cast<size_t>(ffn_tokens) * l.moe->n_expert());
        l.moe->route_logits_batch(be, ffn, ffn_tokens, win_logits.data());
        for (uint32_t s = 0; s < ffn_tokens; ++s) {
          const float* logits_t = win_logits.data() + static_cast<size_t>(s) * l.moe->n_expert();
          sels[s] = route_topk(logits_t, l.moe->n_expert(), k);
          if (opt_.route_sink) opt_.route_sink(il, sels[s].ids, sels[s].n);
        }
      } else if (opt_.route_sink) {
        for (uint32_t s = 0; s < ffn_tokens; ++s) {
          opt_.route_sink(il, sels[s].ids, sels[s].n);
        }
      }
      uint32_t staged = 0;
      for (uint32_t s = 0; s < ffn_tokens; ++s) {
        const float* logits_t =
            fast_topk ? nullptr : win_logits.data() + static_cast<size_t>(s) * l.moe->n_expert();
        if (direct) continue;
        std::vector<uint32_t> prewarm;
        if (pool_) {
          softmax(logits_t, l.moe->n_expert(), route_probs_.data());
          pool_->observe(il, sels[s].ids, sels[s].weights, sels[s].n);
          prewarm = pool_->speculate(il, route_probs_.data(), l.moe->n_expert(), sels[s].ids,
                                     sels[s].n);
        }
        Gather g;
        be.set_sync_tag("B5 gather");
        gather_begin(il, *l.moe, sels[s], prewarm, g);
        sync_shared_if_dirty(be);
        if (pool_ && il < pool_pins_.size()) grow_pin(pool_pins_[il], pool_->span(il));
        gather_end(g);
        sync_shared_if_dirty(be);
        for (uint32_t i = 0; i < k; ++i) {
          // gather_begin stages the resident experts first, so the canonical
          // (routing) order comes back through reduce_order.
          const uint32_t at = g.reduce_order[i];
          const uint8_t* p = static_cast<const uint8_t*>(g.slots[at]);
          const bool in_scratch =
              p >= scratch_ && p < scratch_ + static_cast<uint64_t>(max_slot_) * max_used_;
          if (in_scratch || !be.is_device_addressable(p)) {
            const uint64_t need = sb * static_cast<uint64_t>(ffn_tokens) * k;
            if (!win_stage || win_stage_bytes < need) {
              win_stage = be.alloc(need);
              win_stage_bytes = need;
            }
            uint8_t* dst = static_cast<uint8_t*>(win_stage->data()) + staged * sb;
            if (be.kind() == DeviceKind::Metal && be.is_device_addressable(dst) &&
                be.is_device_addressable(p)) {
              be.copy_host_visible(dst, p, sb);
            } else {
              be.copy_to_device(dst, p, sb);
            }
            slots[static_cast<size_t>(s) * k + i] = dst;
            ++staged;
          } else {
            slots[static_cast<size_t>(s) * k + i] = p;
          }
          if (g.pinned[at]) pins.push_back(sels[s].ids[i]);
        }
      }
      const float* moe = l.moe->forward_batch_host(
          be, sels.data(), direct ? nullptr : slots.data(), ffn, ffn_tokens, nullptr, direct);
      if (moe) btrace(il, "b_moe", moe, static_cast<size_t>(ffn_tokens) * n_embd * sizeof(float));
      if (pool_) {
        for (uint32_t id : pins) pool_->release(il, id);
      }
      if (moe) {
        if (combine_off) {
          for (uint32_t t = 0; t < ffn_tokens; ++t) {
            be.hc_combine(reinterpret_cast<float*>(res_ffn + static_cast<size_t>(t) * hc_bytes),
                          moe + static_cast<size_t>(t) * n_embd,
                          inj_ffn + static_cast<size_t>(t) * inj_stride, hc, n_embd, 1, hc);
          }
        } else {
          bool next_normed = false;
          if (norm_fuse_batch && il + 1 < n_layer_ && !layers_[il + 1].ple) {
            const HcMix& mn = *layers_[il + 1].attn_mix;
            next_normed = be.hc_combine_norm_batch(
                reinterpret_cast<float*>(res_ffn), moe, inj_ffn, hc, n_embd, ffn_tokens,
                static_cast<const float*>(cache_->get(be, *mn.norm_tensor())), hc,
                mn.config().eps, res_norm_batch, inj_stride);
          }
          if (next_normed) {
            next_attn_normed = true;
          } else {
            be.hc_combine(reinterpret_cast<float*>(res_ffn), moe, inj_ffn, hc, n_embd, ffn_tokens,
                          inj_stride);
          }
        }
        btrace(il, "T_end", res, n_tokens * hc_bytes);
        continue;
      }
      // No window kernel for this layer's shapes: fall through to the per-token
      // mixture, which re-routes and re-gathers.
    }

    for (uint32_t t = ffn_first; t < n_tokens; ++t) {
      const uint32_t s = t - ffn_first;
      const float* ffn_t = ffn + static_cast<size_t>(s) * n_embd;
      if (dev_route) {
        const float* rlog = l.moe->route_logits_device(be, ffn_t);
        const float* moe_dev = l.moe->forward_device(
            be, rlog, route_arena_[il], static_cast<const uint32_t*>(route_table_->data()),
            il * n_expert_, ffn_t, nullptr);
        be.hc_combine(reinterpret_cast<float*>(res + t * hc_bytes), moe_dev,
                      inj_ffn + static_cast<size_t>(s) * inj_stride, hc, n_embd, 1, hc);
        continue;
      }
      be.set_sync_tag("B4 router");
      l.moe->route_logits(be, ffn_t, route_logits_.data());
      const ExpertSelection sel =
          route_topk(route_logits_.data(), l.moe->n_expert(), l.moe->n_expert_used());
      if (opt_.route_sink) opt_.route_sink(il, sel.ids, sel.n);
      std::vector<uint32_t> prewarm;
      if (pool_) {
        softmax(route_logits_.data(), l.moe->n_expert(), route_probs_.data());
        pool_->observe(il, sel.ids, sel.weights, sel.n);
        prewarm = pool_->speculate(il, route_probs_.data(), l.moe->n_expert(), sel.ids, sel.n);
      }
      Gather g;
      be.set_sync_tag("B5 gather");
      gather_begin(il, *l.moe, sel, prewarm, g);
      sync_shared_if_dirty(be);
      if (pool_ && il < pool_pins_.size()) grow_pin(pool_pins_[il], pool_->span(il));
      if (g.n_ready < g.ordered.n) {
        l.moe->forward_stage(be, g.slots, g.ordered, 0, g.n_ready, ffn_t);
        be.submit();
        gather_end(g);
        sync_shared_if_dirty(be);
        l.moe->forward_stage(be, g.slots, g.ordered, g.n_ready, g.ordered.n, ffn_t);
      } else {
        l.moe->forward_stage(be, g.slots, g.ordered, 0, g.ordered.n, ffn_t);
      }
      const float* moe_dev = l.moe->forward_reduce(be, g.ordered, ffn_t, nullptr, g.reduce_order);
      for (uint32_t i = 0; i < g.ordered.n; ++i) {
        if (g.pinned[i]) pool_->release(il, g.ordered.ids[i]);
      }
      be.hc_combine(reinterpret_cast<float*>(res + t * hc_bytes), moe_dev,
                    inj_ffn + static_cast<size_t>(s) * inj_stride, hc, n_embd, 1, hc);
    }
    btrace(il, "T_end", res, n_tokens * hc_bytes);
  }

  pos_ += n_tokens;
  if (pool_) {
    for (uint32_t t = 0; t < n_tokens; ++t) pool_->advance_token();
  }
  // residual() reads res_hc_, so the last token's stream has to land there.
  be.copy_to_host(res_hc_.data(), res + (n_tokens - 1) * hc_bytes, hc_bytes);
  residual_on_device_ = false;
  if (head_enabled_ && logits) {
    head_->forward(be, *cache_, reinterpret_cast<const float*>(res + (n_tokens - 1) * hc_bytes),
                   logits);
  }
  seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const std::vector<float>& Engine::residual() const {
  if (residual_on_device_) {
    res_be_->copy_to_host(res_hc_.data(), res_dev_->data(), res_hc_.size() * sizeof(float));
    residual_on_device_ = false;
  }
  return res_hc_;
}

EngineStats Engine::stats() const {
  EngineStats s;
  s.tokens = pos_;
  s.expert_hits = hits_;
  s.expert_misses = misses_;
  s.decode_seconds = seconds_;
  s.ple_seconds = ple_seconds_;
  s.mix_seconds = mix_seconds_;
  s.mixer_seconds = mixer_seconds_;
  s.route_seconds = route_seconds_;
  s.attn_seconds = attn_seconds_;
  s.dn_seconds = dn_seconds_;
  s.attn_layer_seconds = attn_layer_seconds_;
  s.attn_proj_seconds = attn_proj_seconds_;
  s.attn_wait_seconds = attn_wait_seconds_;
  s.attn_idx_seconds = attn_idx_seconds_;
  s.attn_gqa_seconds = attn_gqa_seconds_;
  s.prof_mix_seconds = prof_mix_seconds_;
  s.prof_dn_seconds = prof_dn_seconds_;
  s.prof_attn_seconds = prof_attn_seconds_;
  s.prof_router_seconds = prof_router_seconds_;
  s.prof_moe_seconds = prof_moe_seconds_;
  s.prof_head_seconds = prof_head_seconds_;
  s.prof_mix_gpu_seconds = prof_mix_gpu_seconds_;
  s.prof_dn_gpu_seconds = prof_dn_gpu_seconds_;
  s.prof_attn_gpu_seconds = prof_attn_gpu_seconds_;
  s.prof_router_gpu_seconds = prof_router_gpu_seconds_;
  s.prof_moe_gpu_seconds = prof_moe_gpu_seconds_;
  s.prof_head_gpu_seconds = prof_head_gpu_seconds_;
  s.gather_seconds = gather_seconds_;
  s.moe_seconds = moe_seconds_;
  s.graph_seconds = graph_seconds_;
  s.head_seconds = head_seconds_;
  if (pool_) s.pool = pool_->stats();
  s.prefetch = prefetch_->stats();
  for (const AttnState& st : attn_state_) {
    s.kv_faults += st.faults;
    s.kv_evictions += st.evictions;
    s.kv_block_lookups += st.block_lookups;
    s.kv_block_hits += st.block_hits;
  }
  return s;
}

MemoryReport Engine::memory() const {
  MemoryReport m;
  m.resident_bytes = index_.resident_bytes();
  m.ple_bytes = index_.ple_bytes();
  m.expert_bytes = index_.expert_bytes();
  m.prefaulted_bytes = store_->prefaulted_bytes();
  m.uploaded_bytes = cache_->uploaded_bytes();
  m.uploads = cache_->uploads();
  for (const auto& storage : route_device_storage_) {
    if (storage) m.expert_device_bytes += storage->size();
  }
  m.scratch_bytes = max_slot_ * max_used_;
  if (pool_) {
    const PoolStats ps = pool_->stats();
    m.pool_capacity_bytes = ps.bytes_capacity;
    m.pool_used_bytes = ps.bytes_used;
    for (const HostPin& hp : pool_pins_) m.pool_pinned_bytes += hp.registered;
  }

  auto bytes_of = [](const auto& v) {
    return static_cast<uint64_t>(v.size()) * sizeof(v[0]);
  };
  for (const AttnState& st : attn_state_) {
    m.kv_bytes += st.k.bytes() + st.v.bytes() + st.idx_k.bytes() + st.pooled.bytes();
    if (st.k_f16) m.kv_view_bytes += st.k_f16->size() + st.v_f16->size();
    m.work_bytes += bytes_of(st.scores) + bytes_of(st.cells);
    if (st.spill) m.work_bytes += bytes_of(st.spill->buffer);
  }
  for (const DeltaNetState& st : dn_state_) {
    m.recurrent_bytes += bytes_of(st.conv) + bytes_of(st.ssm);
    // A device backend keeps its own copy of the recurrence.
    if (st.conv_dev) m.recurrent_bytes += st.conv_dev->size() + st.ssm_dev->size();
  }
  m.recurrent_bytes += bytes_of(ple_state_.conv);
  if (ple_state_.conv_dev) m.recurrent_bytes += ple_state_.conv_dev->size();
  m.work_bytes += bytes_of(res_hc_) + bytes_of(cur_) + bytes_of(out_) + bytes_of(inject_) +
                  bytes_of(embd_) + bytes_of(route_logits_) + bytes_of(route_probs_) +
                  bytes_of(route_ids_) + bytes_of(rows_) + bytes_of(ctx_) + bytes_of(ple_hist_);
#if defined(__APPLE__)
  task_vm_info_data_t vm{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) ==
      KERN_SUCCESS) {
    m.process_phys_footprint_bytes = vm.phys_footprint;
    m.process_phys_footprint_peak_bytes =
        vm.ledger_phys_footprint_peak > 0 ? static_cast<uint64_t>(vm.ledger_phys_footprint_peak) : 0;
    m.process_graphics_footprint_bytes = vm.ledger_tag_graphics_footprint;
  }
  vm_statistics64_data_t host{};
  mach_msg_type_number_t host_count = HOST_VM_INFO64_COUNT;
  if (host_statistics64(mach_host_self(), HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&host),
                        &host_count) == KERN_SUCCESS) {
    m.system_wired_bytes = static_cast<uint64_t>(host.wire_count) * vm_page_size;
  }
  rusage_info_v4 usage{};
  if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&usage)) == 0) {
    m.process_wired_bytes = usage.ri_wired_size;
  }
#endif
  return m;
}

}  // namespace kllm
