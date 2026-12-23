#include "kllm/embedding.hpp"

#include <stdexcept>
#include <string>

#include "kllm/quant.hpp"

namespace kllm {

TokenEmbedding::TokenEmbedding(const GGUFSet& set, const WeightStore& store) {
  const TensorInfo* t = set.find("token_embd.weight");
  if (!t) throw std::runtime_error("token_embd.weight is missing");
  if (t->dims.size() != 2) throw std::runtime_error("unexpected token_embd shape");
  n_embd_ = static_cast<uint32_t>(t->dims[0]);
  n_vocab_ = static_cast<uint32_t>(t->dims[1]);
  type_ = t->type;
  const BlockInfo bi = block_info(type_);
  if (n_embd_ % bi.block_size != 0) {
    throw std::runtime_error("token_embd row is not a whole number of blocks");
  }
  row_bytes_ = static_cast<uint64_t>(n_embd_ / bi.block_size) * bi.type_size;
  if (!can_dequantize(type_)) throw std::runtime_error("token_embd type is not supported");
  if (store.mapped()) {
    data_ = store.tensor_data(*t);
  } else {
    store_ = &store;
    tensor_ = t;
    row_buf_.resize(static_cast<size_t>(row_bytes_));
  }
}

void TokenEmbedding::lookup_preloaded(uint32_t token, const void* preloaded,
                                      float* out) const {
  if (token >= n_vocab_) throw std::out_of_range("token id out of range");
  const uint8_t* row;
  if (preloaded != nullptr) {
    row = static_cast<const uint8_t*>(preloaded) +
          static_cast<uint64_t>(token) * row_bytes_;
  } else if (data_) {
    row = static_cast<const uint8_t*>(data_) + static_cast<uint64_t>(token) * row_bytes_;
  } else {
    store_->read(tensor_->shard, tensor_->file_offset + static_cast<uint64_t>(token) * row_bytes_,
                 row_bytes_, row_buf_.data());
    row = row_buf_.data();
  }
  dequantize(type_, row, out, n_embd_);
}

void TokenEmbedding::lookup(uint32_t token, float* out) const {
  lookup_preloaded(token, nullptr, out);
}

OutputHead::OutputHead(const GGUFSet& set, const HcConfig& hc)
    : mix_(set, "output_hc", hc) {
  out_ = set.find("output.weight");
  if (!out_) throw std::runtime_error("output.weight is missing");
  if (out_->dims.size() != 2 || out_->dims[0] != hc.n_embd) {
    throw std::runtime_error("unexpected output.weight shape");
  }
  n_embd_ = hc.n_embd;
  n_vocab_ = static_cast<uint32_t>(out_->dims[1]);
  hc_ = hc.hc;
  out_type_ = out_->type;
}

void OutputHead::forward(Backend& be, TensorCache& cache, const float* res_hc,
                         float* logits) const {
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (!s.mixed) {
    s.mixed = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    s.logits = be.alloc(static_cast<uint64_t>(n_vocab_) * sizeof(float));
    s.n_tokens = 1;
  }
  // The mixer and the projection are one device chain, so the logits cost a
  // single wait however many tokens there are.
  // The mixer and the projection are one device chain, so the logits cost a
  // single wait however many tokens there are.
  const float* mixed = mix_.forward_queued(be, cache, res_hc, nullptr, nullptr, false);
  be.matvec_device(out_type_, cache.get(be, *out_), mixed, s.logits->data(), n_vocab_, n_embd_);
  be.copy_to_host_async(logits, s.logits->data(), static_cast<uint64_t>(n_vocab_) * sizeof(float));
  be.set_sync_tag("embedding");
  be.synchronize();
}

void OutputHead::forward_batch(Backend& be, TensorCache& cache, const float* res_hc,
                               uint32_t n_tokens, float* logits) const {
  if (n_tokens == 0) return;
  if (n_tokens == 1) {
    forward(be, cache, res_hc, logits);
    return;
  }
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.n_tokens < n_tokens) {
    s.mixed = be.alloc(static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
    s.logits = be.alloc(static_cast<uint64_t>(n_tokens) * n_vocab_ * sizeof(float));
    s.n_tokens = n_tokens;
  }
  std::vector<float> mixed(static_cast<size_t>(n_tokens) * n_embd_);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    mix_.forward(be, cache, res_hc + static_cast<size_t>(t) * hc_ * n_embd_,
                 mixed.data() + static_cast<size_t>(t) * n_embd_, nullptr, false);
  }
  be.matvec_batch(out_type_, cache.get(be, *out_), mixed.data(), s.logits->data(), n_vocab_,
                  n_embd_, n_tokens);
  be.copy_to_host(logits, *s.logits,
                  static_cast<uint64_t>(n_tokens) * n_vocab_ * sizeof(float));
}

}  // namespace kllm
