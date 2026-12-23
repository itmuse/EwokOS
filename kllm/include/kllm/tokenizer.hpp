#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kllm {

// Byte-level BPE over the vocabulary the GGUF itself carries.
//
// GGUFShard::open() drops string arrays longer than a few thousand entries to
// keep every other tool's load cheap, and the vocabulary is 248320 entries, so
// this reads the header on its own and keeps only the tokenizer keys.
class Tokenizer {
 public:
  static Tokenizer load(const std::vector<std::string>& shards);

  uint32_t n_vocab() const { return static_cast<uint32_t>(tokens_.size()); }
  const std::string& model() const { return model_; }
  const std::string& pre() const { return pre_; }
  uint32_t bos_id() const { return bos_id_; }
  uint32_t eos_id() const { return eos_id_; }
  uint32_t pad_id() const { return pad_id_; }
  bool adds_bos() const { return add_bos_; }

  // Splits on the control tokens first, so "<|im_start|>" comes back as one id
  // rather than as a run of ordinary pieces.
  std::vector<uint32_t> encode(const std::string& text) const;
  std::string decode(const std::vector<uint32_t>& ids) const;

  // The raw vocabulary entry, still in the byte-encoded form it is stored in.
  const std::string& token(uint32_t id) const { return tokens_[id]; }
  int32_t token_id(const std::string& text) const {
    auto it = ids_.find(text);
    return it == ids_.end() ? -1 : static_cast<int32_t>(it->second);
  }
  bool is_control(uint32_t id) const {
    return id < types_.size() && types_[id] == kTokenControl;
  }
  bool is_literal(uint32_t id) const {
    return id < types_.size() && (types_[id] == kTokenControl || types_[id] == kTokenUserDefined);
  }
  bool is_byte(uint32_t id) const {
    return id < types_.size() && types_[id] == kTokenByte;
  }

 private:
  static constexpr int32_t kTokenControl = 3;
  static constexpr int32_t kTokenUserDefined = 4;
  static constexpr int32_t kTokenByte = 6;

  std::vector<uint32_t> encode_piece(const std::string& piece) const;
  std::vector<uint32_t> encode_gemma4(const std::string& text) const;
  void bpe_chunk_gemma(const std::string& escaped, std::vector<uint32_t>& out) const;

  std::vector<std::string> tokens_;
  std::vector<int32_t> types_;
  std::unordered_map<std::string, uint32_t> ids_;
  std::map<std::pair<std::string, std::string>, uint32_t> ranks_;
  // Control tokens longest-first, so a scan finds the longest match.
  std::vector<std::pair<std::string, uint32_t>> specials_;
  std::string model_, pre_;
  uint32_t bos_id_ = 0, eos_id_ = 0, pad_id_ = 0;
  bool add_bos_ = false, add_eos_ = false;
  bool llama_pre_ = false;
  bool gemma4_ = false;
};

}  // namespace kllm
