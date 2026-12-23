#include "kllm/expert_pool.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace kllm {

namespace {

std::string trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  const size_t e = s.find_last_not_of(" \t\r\n");
  return s.substr(b, e - b + 1);
}

[[noreturn]] void bad(const std::string& what) {
  throw std::invalid_argument("expert pool config: " + what);
}

double to_double(const std::string& key, const std::string& v) {
  try {
    size_t used = 0;
    const double d = std::stod(v, &used);
    if (used != v.size()) bad(key + " is not a number: " + v);
    return d;
  } catch (const std::exception&) {
    bad(key + " is not a number: " + v);
  }
}

uint64_t to_u64(const std::string& key, const std::string& v) {
  if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos) {
    bad(key + " is not a whole number: " + v);
  }
  return std::stoull(v);
}

// A byte count, with an optional binary suffix so a config can say 9G instead
// of 9663676416.
uint64_t to_bytes(const std::string& key, const std::string& v) {
  size_t used = 0;
  uint64_t n = 0;
  try {
    n = std::stoull(v, &used);
  } catch (const std::exception&) {
    bad(key + " is not a byte count: " + v);
  }
  if (used == 0) bad(key + " is not a byte count: " + v);
  uint64_t mult = 1;
  if (used < v.size()) {
    const std::string suffix = v.substr(used);
    if (suffix == "k" || suffix == "K") {
      mult = 1ull << 10;
    } else if (suffix == "m" || suffix == "M") {
      mult = 1ull << 20;
    } else if (suffix == "g" || suffix == "G") {
      mult = 1ull << 30;
    } else {
      bad(key + " has an unknown suffix: " + suffix);
    }
  }
  return n * mult;
}

// "all", "0-39", "0,3,7" or any mix of the two.
std::vector<uint32_t> parse_layers(const std::string& v) {
  std::vector<uint32_t> out;
  if (v == "all") return out;
  std::stringstream ss(v);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const std::string t = trim(item);
    if (t.empty()) continue;
    const size_t dash = t.find('-');
    if (dash == std::string::npos) {
      out.push_back(static_cast<uint32_t>(to_u64("pool_layers", t)));
      continue;
    }
    const uint32_t lo = static_cast<uint32_t>(to_u64("pool_layers", t.substr(0, dash)));
    const uint32_t hi = static_cast<uint32_t>(to_u64("pool_layers", t.substr(dash + 1)));
    if (hi < lo) bad("pool_layers range is reversed: " + t);
    for (uint32_t l = lo; l <= hi; ++l) out.push_back(l);
  }
  if (out.empty()) bad("pool_layers is empty");
  return out;
}

std::vector<std::pair<uint32_t, double>> parse_shares(const std::string& v) {
  std::vector<std::pair<uint32_t, double>> out;
  std::stringstream ss(v);
  std::string item;
  while (std::getline(ss, item, ',')) {
    const std::string t = trim(item);
    if (t.empty()) continue;
    const size_t colon = t.find(':');
    if (colon == std::string::npos) bad("layer_share wants layer:share, got " + t);
    const uint32_t layer = static_cast<uint32_t>(to_u64("layer_share", t.substr(0, colon)));
    const double share = to_double("layer_share", trim(t.substr(colon + 1)));
    if (share < 0.0 || share > 1.0) bad("layer_share out of range: " + t);
    out.emplace_back(layer, share);
  }
  return out;
}

}  // namespace

PoolConfig PoolConfig::parse(const std::string& text) {
  PoolConfig cfg;
  std::istringstream in(text);
  std::string line;
  int lineno = 0;
  while (std::getline(in, line)) {
    ++lineno;
    const size_t hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    const std::string t = trim(line);
    if (t.empty()) continue;
    const size_t eq = t.find('=');
    if (eq == std::string::npos) {
      bad("line " + std::to_string(lineno) + " is not key = value: " + t);
    }
    const std::string key = trim(t.substr(0, eq));
    const std::string val = trim(t.substr(eq + 1));
    if (key == "pool_bytes") {
      cfg.pool_bytes = to_bytes(key, val);
    } else if (key == "pool_layers") {
      cfg.layers = parse_layers(val);
    } else if (key == "layer_share") {
      cfg.layer_share = parse_shares(val);
    } else if (key == "reserve_fraction") {
      cfg.reserve_fraction = to_double(key, val);
    } else if (key == "hot_weight") {
      cfg.hot_weight = to_double(key, val);
    } else if (key == "spec_weight") {
      cfg.spec_weight = to_double(key, val);
    } else if (key == "hot_half_life") {
      cfg.hot_half_life = to_double(key, val);
    } else if (key == "prewarm_depth") {
      cfg.prewarm_depth = static_cast<uint32_t>(to_u64(key, val));
    } else if (key == "prewarm_min_prob") {
      cfg.prewarm_min_prob = to_double(key, val);
    } else if (key == "evict_margin") {
      cfg.evict_margin = to_double(key, val);
    } else if (key == "ghost_entries") {
      cfg.ghost_entries = static_cast<uint32_t>(to_u64(key, val));
    } else {
      bad("unknown key on line " + std::to_string(lineno) + ": " + key);
    }
  }

  if (cfg.reserve_fraction < 0.0 || cfg.reserve_fraction >= 1.0) {
    bad("reserve_fraction must be in [0, 1)");
  }
  if (cfg.hot_weight < 0.0 || cfg.spec_weight < 0.0) bad("weights must not be negative");
  if (cfg.hot_weight == 0.0 && cfg.spec_weight == 0.0) bad("both weights are zero");
  if (cfg.hot_half_life <= 0.0) bad("hot_half_life must be positive");
  if (cfg.prewarm_min_prob < 0.0 || cfg.prewarm_min_prob > 1.0) {
    bad("prewarm_min_prob must be in [0, 1]");
  }
  if (cfg.evict_margin < 1.0) bad("evict_margin must be at least 1");
  return cfg;
}

PoolConfig PoolConfig::from_file(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open expert pool config " + path);
  std::string content;
  char c;
  while (f.get(c)) content.push_back(c);
  return parse(content);
}

ExpertPool::ExpertPool(const TensorIndex& index, const PoolConfig& cfg)
    : index_(index), cfg_(cfg) {
  decay_ = std::pow(0.5, 1.0 / cfg_.hot_half_life);
  layers_.resize(index_.moe_layers());
  if (cfg_.pool_bytes == 0) return;

  // Bytes each layer would need for all of its experts, used to split whatever
  // the explicit shares leave over.
  std::vector<uint64_t> want(layers_.size(), 0);
  for (const ExpertEntry& e : index_.experts()) {
    if (e.layer < want.size()) want[e.layer] += e.total_bytes();
  }

  std::vector<uint32_t> pool_layers = cfg_.layers;
  if (pool_layers.empty()) {
    for (uint32_t l = 0; l < layers_.size(); ++l) pool_layers.push_back(l);
  }
  std::vector<bool> in_pool(layers_.size(), false);
  for (uint32_t l : pool_layers) {
    if (l >= layers_.size()) throw std::invalid_argument("pool layer out of range");
    in_pool[l] = true;
  }

  std::vector<uint64_t> bytes(layers_.size(), 0);
  uint64_t fixed = 0;
  uint64_t auto_bytes = 0;
  std::vector<bool> explicit_share(layers_.size(), false);
  for (const auto& kv : cfg_.layer_share) {
    if (kv.first >= layers_.size()) throw std::invalid_argument("layer_share out of range");
    if (!in_pool[kv.first]) continue;
    const uint64_t b = static_cast<uint64_t>(static_cast<double>(cfg_.pool_bytes) * kv.second) /
                       Arena::kAlign * Arena::kAlign;
    bytes[kv.first] = b;
    fixed += b;
    explicit_share[kv.first] = true;
  }
  if (fixed > cfg_.pool_bytes) throw std::invalid_argument("layer_share exceeds pool_bytes");
  for (uint32_t l = 0; l < layers_.size(); ++l) {
    if (in_pool[l] && !explicit_share[l]) auto_bytes += want[l];
  }
  const uint64_t left = cfg_.pool_bytes - fixed;
  for (uint32_t l = 0; l < layers_.size(); ++l) {
    if (!in_pool[l] || explicit_share[l]) continue;
    bytes[l] = auto_bytes == 0
                   ? 0
                   : static_cast<uint64_t>(static_cast<double>(left) *
                                           static_cast<double>(want[l]) /
                                           static_cast<double>(auto_bytes)) /
                         Arena::kAlign * Arena::kAlign;
  }

  if (cfg_.slot_granularity > 0) {
    const uint64_t G = cfg_.slot_granularity;
    const uint64_t total_slots = cfg_.pool_bytes / G;
    std::vector<uint64_t> slots(layers_.size(), 0);
    uint64_t used = 0;
    for (uint32_t l = 0; l < layers_.size(); ++l) {
      if (bytes[l] == 0) continue;
      uint64_t q = bytes[l] / G;
      if (q == 0) q = 1;
      slots[l] = q;
      used += q;
    }
    while (used > total_slots) {
      uint32_t best = UINT32_MAX;
      for (uint32_t l = 0; l < layers_.size(); ++l)
        if (slots[l] > 1 && (best == UINT32_MAX || slots[l] > slots[best])) best = l;
      if (best != UINT32_MAX) {
        --slots[best];
        --used;
        continue;
      }
      uint32_t drop = UINT32_MAX;
      for (uint32_t l = 0; l < layers_.size(); ++l)
        if (slots[l] > 0 && (drop == UINT32_MAX || bytes[l] < bytes[drop])) drop = l;
      if (drop == UINT32_MAX) throw std::invalid_argument("pool slot_granularity exceeds pool_bytes");
      bytes[drop] = 0;
      slots[drop] = 0;
      --used;
    }
    while (used < total_slots) {
      uint32_t best = UINT32_MAX;
      double best_score = -1.0;
      for (uint32_t l = 0; l < layers_.size(); ++l) {
        if (bytes[l] == 0) continue;
        const double score = static_cast<double>(bytes[l]) / static_cast<double>(slots[l] + 1);
        if (best == UINT32_MAX || score > best_score) {
          best = l;
          best_score = score;
        }
      }
      if (best == UINT32_MAX) break;
      ++slots[best];
      ++used;
    }
    for (uint32_t l = 0; l < layers_.size(); ++l) {
      bytes[l] = slots[l] * G;
    }
  }

  for (uint32_t l = 0; l < layers_.size(); ++l) {
    if (bytes[l] == 0) continue;
    layers_[l].arena = std::make_unique<Arena>(bytes[l]);
    // The reserve only serves speculative pre-warm; with pre-warm off it would
    // sit idle while hard inserts are refused room.
    const double rf = cfg_.prewarm_depth == 0 ? 0.0 : cfg_.reserve_fraction;
    layers_[l].reserve = static_cast<uint64_t>(static_cast<double>(bytes[l]) * rf) /
                         Arena::kAlign * Arena::kAlign;
    layers_[l].spec.assign(index_.n_experts(), 0.0f);
  }
}

ExpertPool::~ExpertPool() = default;

uint64_t ExpertPool::layer_bytes(uint32_t layer) const {
  std::lock_guard<std::mutex> lock(mu_);
  return layer < layers_.size() && layers_[layer].arena ? layers_[layer].arena->capacity() : 0;
}

void* ExpertPool::storage(uint32_t layer) const {
  return layer < layers_.size() && layers_[layer].arena ? layers_[layer].arena->base()
                                                        : nullptr;
}

void ExpertPool::rebind_storage(uint32_t layer, void* base) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size() || !layers_[layer].arena) return;
  layers_[layer].arena->adopt(static_cast<uint8_t*>(base));
}

void ExpertPool::release_storage() {
  std::lock_guard<std::mutex> lock(mu_);
  for (Layer& L : layers_) {
    if (L.arena) L.arena->release_storage();
  }
}

void ExpertPool::restore_host_storage() {
  std::lock_guard<std::mutex> lock(mu_);
  for (Layer& L : layers_) {
    if (L.arena) L.arena->allocate_host();
  }
}

void ExpertPool::forget_storage() {
  std::lock_guard<std::mutex> lock(mu_);
  for (Layer& L : layers_) {
    if (L.arena) L.arena->forget_storage();
  }
}

bool ExpertPool::take_storage_dirty() {
  return storage_dirty_.exchange(false, std::memory_order_acq_rel);
}

uint64_t ExpertPool::span(uint32_t layer) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size() || !layers_[layer].arena) return 0;
  uint64_t top = 0;
  for (const auto& kv : layers_[layer].entries) {
    top = std::max(top, kv.second.offset + kv.second.bytes);
  }
  return top;
}

uint64_t ExpertPool::slot_bytes(uint32_t layer, uint32_t expert) const {
  const uint64_t n = index_.expert(layer, expert).total_bytes();
  return (n + Arena::kAlign - 1) / Arena::kAlign * Arena::kAlign;
}

float ExpertPool::hot_of(float hot, uint64_t at_tick) const {
  if (hot <= 0.0f) return 0.0f;
  const double d = std::pow(decay_, static_cast<double>(tick_ - at_tick));
  return static_cast<float>(static_cast<double>(hot) * d);
}

float ExpertPool::score_entry(const Entry& e, uint32_t layer, uint32_t expert) const {
  const float spec = layer < layers_.size() && expert < layers_[layer].spec.size()
                         ? layers_[layer].spec[expert]
                         : 0.0f;
  return static_cast<float>(cfg_.hot_weight) * hot_of(e.hot, e.hot_tick) +
         static_cast<float>(cfg_.spec_weight) * spec;
}

float ExpertPool::newcomer_score(uint32_t layer, uint32_t expert) const {
  const float spec = layer < layers_.size() && expert < layers_[layer].spec.size()
                         ? layers_[layer].spec[expert]
                         : 0.0f;
  float hot = 0.0f;
  const auto it = ghost_.find(make_key(layer, expert));
  if (it != ghost_.end()) hot = hot_of(it->second.first, it->second.second);
  return static_cast<float>(cfg_.hot_weight) * hot +
         static_cast<float>(cfg_.spec_weight) * spec;
}

float ExpertPool::score_of(uint32_t layer, uint32_t expert) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return 0.0f;
  const auto it = layers_[layer].entries.find(make_key(layer, expert));
  if (it == layers_[layer].entries.end()) return newcomer_score(layer, expert);
  return score_entry(it->second, layer, expert);
}

float ExpertPool::coldest_score(uint32_t layer) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return 0.0f;
  float best = -1.0f;
  for (const auto& kv : layers_[layer].entries) {
    if (kv.second.pins != 0 || !kv.second.ready) continue;
    const float s = score_entry(kv.second, layer, kv.first & 0xFFFFu);
    if (best < 0.0f || s < best) best = s;
  }
  return best < 0.0f ? 0.0f : best;
}

bool ExpertPool::evict_for(uint32_t layer, uint64_t bytes, float wanted, uint64_t floor,
                           uint64_t* offset) {
  Layer& L = layers_[layer];
  while (true) {
    const uint64_t free_bytes = L.arena->capacity() - L.arena->used();
    if (free_bytes >= bytes && free_bytes - bytes >= floor && L.arena->allocate(bytes, offset)) {
      return true;
    }

    auto victim = L.entries.end();
    float coldest = 0.0f;
    for (auto it = L.entries.begin(); it != L.entries.end(); ++it) {
      if (it->second.pins != 0 || !it->second.ready) continue;
      const float s = score_entry(it->second, layer, it->first & 0xFFFFu);
      if (victim == L.entries.end() || s < coldest) {
        victim = it;
        coldest = s;
      }
    }
    if (victim == L.entries.end()) return false;
    // The swap has to pay for itself: a newcomer that is not clearly hotter
    // than the coldest resident leaves the pool alone.
    if (static_cast<double>(wanted) < cfg_.evict_margin * static_cast<double>(coldest)) {
      return false;
    }

    const uint32_t key = victim->first;
    ghost_[key] = {victim->second.hot, victim->second.hot_tick};
    ghost_order_.push_back(key);
    while (ghost_order_.size() > cfg_.ghost_entries) {
      ghost_.erase(ghost_order_.front());
      ghost_order_.pop_front();
    }
    if (victim->second.speculative && !victim->second.used) ++stats_.prewarm_wasted;
    L.arena->release(victim->second.offset, victim->second.bytes);
    L.entries.erase(victim);
    ++stats_.evictions;
    storage_dirty_.store(true, std::memory_order_release);
  }
}

const void* ExpertPool::acquire(uint32_t layer, uint32_t expert) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return nullptr;
  Layer& L = layers_[layer];
  const auto it = L.entries.find(make_key(layer, expert));
  if (it == L.entries.end() || !it->second.ready) {
    ++stats_.misses;
    ++L.misses;
    return nullptr;
  }
  ++stats_.hits;
  ++L.hits;
  Entry& e = it->second;
  ++e.pins;
  if (e.speculative && !e.used) {
    e.used = true;
    ++stats_.prewarm_hits;
  }
  return L.arena->base() + e.offset;
}

void ExpertPool::release(uint32_t layer, uint32_t expert) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return;
  const auto it = layers_[layer].entries.find(make_key(layer, expert));
  if (it == layers_[layer].entries.end() || it->second.pins == 0) return;
  --it->second.pins;
}

void* ExpertPool::insert(uint32_t layer, uint32_t expert, bool allow_evict) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size() || !layers_[layer].arena) return nullptr;
  Layer& L = layers_[layer];
  const uint32_t key = make_key(layer, expert);

  const auto it = L.entries.find(key);
  if (it != L.entries.end()) {
    // An uncommitted reservation is still ours to write into; a resident entry
    // has to go through acquire() so the caller pins it.
    return it->second.ready ? nullptr : L.arena->base() + it->second.offset;
  }

  const uint64_t bytes = slot_bytes(layer, expert);
  if (bytes > L.arena->capacity()) return nullptr;

  uint64_t offset = 0;
  bool placed = false;
  // A hard insert leaves the reserve for pre-warm; a speculative one never
  // evicts, so it can only take free space.
  const uint64_t free_bytes = L.arena->capacity() - L.arena->used();
  const uint64_t floor = allow_evict ? L.reserve : 0;
  if (free_bytes >= bytes && free_bytes - bytes >= floor) {
    placed = L.arena->allocate(bytes, &offset);
  }
  if (!placed && allow_evict) {
    placed = evict_for(layer, bytes, newcomer_score(layer, expert), L.reserve, &offset);
  }
  if (!placed) {
    // A pre-warm that found no room is the normal case on a full pool, not a
    // refused swap, so only a hard insert counts as rejected.
    if (allow_evict) ++stats_.rejected;
    return nullptr;
  }

  Entry e;
  e.offset = offset;
  e.bytes = bytes;
  e.ready = false;
  e.speculative = !allow_evict;
  e.hot_tick = tick_;
  const auto g = ghost_.find(key);
  if (g != ghost_.end()) {
    e.hot = g->second.first;
    e.hot_tick = g->second.second;
  }
  L.entries.emplace(key, e);
  ++stats_.inserts;
  if (!allow_evict) ++stats_.prewarm_inserts;
  return L.arena->base() + offset;
}

void ExpertPool::commit(uint32_t layer, uint32_t expert) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return;
  const auto it = layers_[layer].entries.find(make_key(layer, expert));
  if (it == layers_[layer].entries.end()) return;
  it->second.ready = true;
}

void ExpertPool::discard(uint32_t layer, uint32_t expert) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return;
  Layer& L = layers_[layer];
  const auto it = L.entries.find(make_key(layer, expert));
  if (it == L.entries.end() || it->second.ready) return;
  L.arena->release(it->second.offset, it->second.bytes);
  L.entries.erase(it);
}

bool ExpertPool::contains(uint32_t layer, uint32_t expert) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return false;
  return layers_[layer].entries.count(make_key(layer, expert)) != 0;
}

bool ExpertPool::ready(uint32_t layer, uint32_t expert) const {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return false;
  const auto it = layers_[layer].entries.find(make_key(layer, expert));
  return it != layers_[layer].entries.end() && it->second.ready;
}

void ExpertPool::observe(uint32_t layer, const uint32_t* ids, const float* weights, uint32_t n) {
  std::lock_guard<std::mutex> lock(mu_);
  if (layer >= layers_.size()) return;
  Layer& L = layers_[layer];
  for (uint32_t i = 0; i < n; ++i) {
    const auto it = L.entries.find(make_key(layer, ids[i]));
    if (it == L.entries.end()) continue;
    // Weighted by the expert's share of the mixture, so a slot that barely
    // contributed counts for less than the one that carried the token.
    it->second.hot = hot_of(it->second.hot, it->second.hot_tick) +
                     static_cast<float>(n) * weights[i];
    it->second.hot_tick = tick_;
  }
}

std::vector<uint32_t> ExpertPool::speculate(uint32_t layer, const float* probs,
                                            uint32_t n_expert, const uint32_t* chosen,
                                            uint32_t n_chosen) {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<uint32_t> out;
  if (layer >= layers_.size()) return out;
  Layer& L = layers_[layer];
  if (L.spec.size() != n_expert) L.spec.assign(n_expert, 0.0f);
  for (uint32_t i = 0; i < n_expert; ++i) L.spec[i] = probs[i];
  if (!L.arena || cfg_.prewarm_depth == 0) return out;

  // The runner-ups are the best guess at what the next token will want: they
  // lost the top-k cut by a hair and a small shift in the residual flips them.
  std::vector<std::pair<float, uint32_t>> cand;
  for (uint32_t i = 0; i < n_expert; ++i) {
    if (probs[i] < cfg_.prewarm_min_prob) continue;
    if (L.entries.count(make_key(layer, i)) != 0) continue;
    bool taken = false;
    for (uint32_t j = 0; j < n_chosen; ++j) taken |= chosen[j] == i;
    if (taken) continue;
    cand.emplace_back(probs[i], i);
  }
  std::sort(cand.begin(), cand.end(),
            [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
              return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
  if (cand.size() > cfg_.prewarm_depth) cand.resize(cfg_.prewarm_depth);
  out.reserve(cand.size());
  for (const auto& c : cand) out.push_back(c.second);
  return out;
}

void ExpertPool::advance_token() {
  std::lock_guard<std::mutex> lock(mu_);
  ++tick_;
}

void ExpertPool::clear() {
  std::lock_guard<std::mutex> lock(mu_);
  for (Layer& L : layers_) {
    if (!L.arena) continue;
    if (!L.entries.empty()) storage_dirty_.store(true, std::memory_order_release);
    for (auto& kv : L.entries) L.arena->release(kv.second.offset, kv.second.bytes);
    L.entries.clear();
  }
}

PoolStats ExpertPool::stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  PoolStats s = stats_;
  for (const Layer& L : layers_) {
    if (!L.arena) continue;
    s.bytes_capacity += L.arena->capacity();
    s.bytes_used += L.arena->used();
    s.entries += L.entries.size();
    for (const auto& kv : L.entries) s.pinned += kv.second.pins != 0 ? 1 : 0;
  }
  return s;
}

void ExpertPool::reset_stats() {
  std::lock_guard<std::mutex> lock(mu_);
  stats_ = PoolStats{};
  for (Layer& L : layers_) {
    L.hits = 0;
    L.misses = 0;
  }
}

std::vector<LayerStats> ExpertPool::layer_stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  std::vector<LayerStats> out;
  out.reserve(layers_.size());
  for (const Layer& L : layers_) {
    LayerStats s;
    if (L.arena) {
      s.capacity = L.arena->capacity();
      s.used = L.arena->used();
      s.reserve = L.reserve;
    }
    s.entries = L.entries.size();
    s.hits = L.hits;
    s.misses = L.misses;
    out.push_back(s);
  }
  return out;
}

}  // namespace kllm
