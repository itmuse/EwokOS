#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "kllm/tensor_index.hpp"

namespace kllm {

// experts.pack: the routed experts of every MoE layer rewritten as one slot per
// expert, gate|up|down back to back on a 4096-byte boundary. A slot is a single
// aligned read where the GGUF needs three ragged ones, and slot_of says which
// slot an expert landed in, so slots may be ordered by how often the router
// picks them rather than by expert id.
//
// open() validates the pack against the index's own view of the GGUF: layer
// count, expert count, and every gate/up/down byte count, element count and
// type. A pack from another model or another quantisation would otherwise
// decode into plausible noise, so a mismatch is an error rather than a warning.
class ExpertPack {
 public:
  static ExpertPack open(const std::string& path, const TensorIndex& index);

  uint32_t n_layers() const { return static_cast<uint32_t>(recs_.size()); }
  uint32_t n_experts() const { return n_experts_; }
  uint64_t file_size() const { return file_size_; }

  // Gate, up and down of one expert as ranges in the pack file. `shard` is the
  // store's index for the pack, so the result is directly readable.
  ExpertEntry entry(uint32_t layer, uint32_t expert, uint32_t shard) const;

  // Expert ids of `layer` in slot order: slot 0 is the expert the pack ranked
  // first, so walking this is how a preload takes the hottest ones.
  const std::vector<uint32_t>& slot_order(uint32_t layer) const;

 private:
  struct Rec {
    uint64_t slot_off = 0;
    uint64_t slot_bytes = 0;
    uint64_t gate_bytes = 0;
    uint64_t up_bytes = 0;
    uint64_t down_bytes = 0;
    uint64_t gate_nelem = 0;
    uint64_t up_nelem = 0;
    uint64_t down_nelem = 0;
    GGMLType gate_type = GGMLType::F32;
    GGMLType up_type = GGMLType::F32;
    GGMLType down_type = GGMLType::F32;
  };

  uint32_t dense(uint32_t layer) const;

  std::vector<Rec> recs_;
  std::vector<uint32_t> layer_ids_;           // dense position -> block index
  std::vector<uint16_t> slot_of_;             // dense * n_experts + expert -> slot
  std::vector<std::vector<uint32_t>> order_;  // per dense layer: slot -> expert
  uint32_t n_experts_ = 0;
  uint64_t file_size_ = 0;
};

}  // namespace kllm
