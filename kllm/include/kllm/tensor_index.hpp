#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kllm/gguf.hpp"

namespace kllm {

class ExpertPack;

// Where a tensor's bytes live and how it should be handled at runtime.
enum class TensorRole {
  Resident,  // small, read every token: attention, DeltaNet, embeddings, norms
  Expert,    // routed MoE weights: the disk-offload / hot-cache target
  PLE,       // n-gram embedding table: huge but only ~1 KB read per token
};

struct ExpertRange {
  uint64_t file_offset = 0;
  uint64_t nbytes = 0;
  GGMLType type = GGMLType::F32;
  uint32_t shard = 0;
  uint64_t nelements = 0;
};

// One routed expert of one layer: gate/up/down projections. The expert
// dimension is the outermost one in the GGUF tensor, so each expert is a
// single contiguous byte range and no repacking is needed.
struct ExpertEntry {
  uint32_t layer = 0;
  uint32_t expert = 0;
  ExpertRange gate;
  ExpertRange up;
  ExpertRange down;

  uint64_t total_bytes() const { return gate.nbytes + up.nbytes + down.nbytes; }

  // True when gate, up and down sit back to back in one shard, which is the
  // common case because the expert dimension is the outermost one.
  bool contiguous() const {
    return up.shard == gate.shard && down.shard == gate.shard &&
           up.file_offset == gate.file_offset + gate.nbytes &&
           down.file_offset == up.file_offset + up.nbytes;
  }
  // The whole expert as one range; only meaningful when contiguous().
  ExpertRange whole() const {
    ExpertRange r = gate;
    r.nbytes = total_bytes();
    r.nelements = gate.nelements + up.nelements + down.nelements;
    return r;
  }
};

class TensorIndex {
 public:
  static TensorIndex build(const GGUFSet& set);

  const std::vector<ExpertEntry>& experts() const { return experts_; }
  // Entry for (layer, expert); throws when out of range.
  const ExpertEntry& expert(uint32_t layer, uint32_t expert) const;
  // The GGUF (pre-pack) entry for (layer, expert).
  const ExpertEntry& original_expert(uint32_t layer, uint32_t expert) const;

  // Points every routed expert at the pack instead of the GGUF shards, so
  // gate/up/down come back to back and contiguous() holds. `shard` is the
  // store's index for the pack file. The pack is validated against this index
  // when it is opened, so the two cannot disagree here.
  void apply_pack(const ExpertPack& pack, uint32_t shard);

  uint32_t n_experts() const { return n_experts_; }
  // Layers that carry routed experts, including any MTP layer beyond the
  // ordinary decode depth.
  uint32_t moe_layers() const { return moe_layers_; }
  // Total blocks in the file (ordinary layers plus MTP layers).
  uint32_t block_count() const { return block_count_; }
  // Layers executed during ordinary decoding.
  uint32_t decode_layers() const { return block_count_ - nextn_layers_; }
  // Next-N prediction layers, used only for speculative decoding.
  uint32_t nextn_layers() const { return nextn_layers_; }
  // True when `layer` is an MTP layer.
  bool is_mtp_layer(uint32_t layer) const { return layer >= decode_layers(); }

  const std::vector<TensorInfo>& resident() const { return resident_; }
  const TensorInfo* ple_tensor() const { return has_ple_ ? &ple_ : nullptr; }

  uint64_t expert_bytes() const { return expert_bytes_; }
  uint64_t resident_bytes() const { return resident_bytes_; }
  uint64_t ple_bytes() const { return ple_bytes_; }
  uint64_t mean_expert_bytes() const;

 private:
  std::vector<ExpertEntry> experts_;
  std::vector<ExpertEntry> gguf_experts_;
  std::vector<TensorInfo> resident_;
  TensorInfo ple_;
  bool has_ple_ = false;
  uint32_t n_experts_ = 0;
  uint32_t moe_layers_ = 0;
  uint32_t block_count_ = 0;
  uint32_t nextn_layers_ = 0;
  uint64_t expert_bytes_ = 0;
  uint64_t resident_bytes_ = 0;
  uint64_t ple_bytes_ = 0;
};

}  // namespace kllm
