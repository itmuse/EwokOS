#include "kllm/tensor_index.hpp"

#include <algorithm>
#include <map>
#include <stdexcept>

#include "kllm/expert_pack.hpp"

namespace kllm {

namespace {

constexpr const char* kPleTensorName = "per_layer_token_embd.weight";

// Parses "blk.<N>.<suffix>" and returns N, or -1 when the name has another shape.
int parse_layer(const std::string& name) {
  if (name.compare(0, 4, "blk.") != 0) return -1;
  size_t i = 4;
  if (i >= name.size() || name[i] < '0' || name[i] > '9') return -1;
  int layer = 0;
  while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
    layer = layer * 10 + (name[i] - '0');
    ++i;
  }
  if (i >= name.size() || name[i] != '.') return -1;
  return layer;
}

ExpertRange make_range(const TensorInfo& t, uint32_t n_experts, uint32_t expert) {
  ExpertRange r;
  r.type = t.type;
  r.shard = t.shard;
  r.nelements = t.nelements / n_experts;
  r.nbytes = t.nbytes / n_experts;
  r.file_offset = t.file_offset + expert * r.nbytes;
  return r;
}

}  // namespace

TensorIndex TensorIndex::build(const GGUFSet& set) {
  TensorIndex idx;
  idx.block_count_ = static_cast<uint32_t>(set.meta_u64_arch("block_count", 0));
  idx.nextn_layers_ = static_cast<uint32_t>(set.meta_u64_arch("nextn_predict_layers", 0));
  idx.n_experts_ = static_cast<uint32_t>(set.meta_u64_arch("expert_count", 0));
  if (idx.nextn_layers_ > idx.block_count_) {
    throw std::runtime_error("nextn_predict_layers exceeds block_count");
  }

  // gate / up / down per layer
  std::map<uint32_t, const TensorInfo*> gate, up, down;
  for (const auto& t : set.tensors()) {
    if (t.name == kPleTensorName) {
      idx.ple_ = t;
      idx.has_ple_ = true;
      idx.ple_bytes_ += t.nbytes;
      continue;
    }
    if (t.name.find("_exps") == std::string::npos) {
      idx.resident_.push_back(t);
      idx.resident_bytes_ += t.nbytes;
      continue;
    }
    const int layer = parse_layer(t.name);
    if (layer < 0) throw std::runtime_error("expert tensor without layer index: " + t.name);
    if (t.dims.size() != 3) throw std::runtime_error("expert tensor is not 3-D: " + t.name);
    const uint32_t n_exp = static_cast<uint32_t>(t.dims[2]);
    if (idx.n_experts_ == 0) idx.n_experts_ = n_exp;
    if (n_exp != idx.n_experts_) {
      throw std::runtime_error("expert count mismatch in " + t.name);
    }

    const auto l = static_cast<uint32_t>(layer);
    if (t.name.find("ffn_gate_exps") != std::string::npos) gate[l] = &t;
    else if (t.name.find("ffn_up_exps") != std::string::npos) up[l] = &t;
    else if (t.name.find("ffn_down_exps") != std::string::npos) down[l] = &t;
    else throw std::runtime_error("unrecognised expert tensor: " + t.name);
  }

  // Dense checkpoints carry no routed experts at all; every tensor is resident
  // and the expert tables stay empty.
  if (idx.n_experts_ == 0) return idx;

  std::vector<uint32_t> layers;
  for (const auto& kv : gate) layers.push_back(kv.first);
  std::sort(layers.begin(), layers.end());
  idx.moe_layers_ = static_cast<uint32_t>(layers.size());

  idx.experts_.reserve(layers.size() * idx.n_experts_);
  for (uint32_t layer : layers) {
    auto g = gate.find(layer);
    auto u = up.find(layer);
    auto d = down.find(layer);
    if (g == gate.end() || u == up.end() || d == down.end()) {
      throw std::runtime_error("layer " + std::to_string(layer) + " is missing an expert tensor");
    }
    for (uint32_t e = 0; e < idx.n_experts_; ++e) {
      ExpertEntry entry;
      entry.layer = layer;
      entry.expert = e;
      entry.gate = make_range(*g->second, idx.n_experts_, e);
      entry.up = make_range(*u->second, idx.n_experts_, e);
      entry.down = make_range(*d->second, idx.n_experts_, e);
      idx.expert_bytes_ += entry.total_bytes();
      idx.experts_.push_back(entry);
    }
  }
  return idx;
}

const ExpertEntry& TensorIndex::expert(uint32_t layer, uint32_t expert) const {
  if (expert >= n_experts_) throw std::out_of_range("expert index out of range");
  const auto it = std::lower_bound(
      experts_.begin(), experts_.end(), layer,
      [](const ExpertEntry& e, uint32_t l) { return e.layer < l; });
  if (it == experts_.end() || it->layer != layer) {
    throw std::out_of_range("layer " + std::to_string(layer) + " has no experts");
  }
  return *(it + expert);
}

const ExpertEntry& TensorIndex::original_expert(uint32_t layer, uint32_t expert) const {
  if (expert >= n_experts_) throw std::out_of_range("expert index out of range");
  const auto& entries = gguf_experts_.empty() ? experts_ : gguf_experts_;
  const auto it = std::lower_bound(
      entries.begin(), entries.end(), layer,
      [](const ExpertEntry& e, uint32_t l) { return e.layer < l; });
  if (it == entries.end() || it->layer != layer) {
    throw std::out_of_range("layer " + std::to_string(layer) + " has no experts");
  }
  return *(it + expert);
}

uint64_t TensorIndex::mean_expert_bytes() const {
  return experts_.empty() ? 0 : expert_bytes_ / experts_.size();
}

void TensorIndex::apply_pack(const ExpertPack& pack, uint32_t shard) {
  if (gguf_experts_.empty()) gguf_experts_ = experts_;
  for (ExpertEntry& e : experts_) e = pack.entry(e.layer, e.expert, shard);
}

}  // namespace kllm
