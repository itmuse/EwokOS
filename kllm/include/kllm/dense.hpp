#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/embedding.hpp"
#include "kllm/gguf.hpp"
#include "kllm/tensor_cache.hpp"
#include "kllm/tensor_index.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

enum class ModelArch { Llama, Qwen3, Gemma4 };

struct DenseOptions {
  uint32_t n_ctx = 2048;
  bool prefault_resident = true;
  bool direct_io = true;
};

struct DenseConfig {
  ModelArch arch = ModelArch::Llama;
  std::string arch_name;
  uint32_t n_embd = 0;
  uint32_t n_layer = 0;
  uint32_t n_head = 0;
  uint32_t n_head_kv = 0;
  uint32_t head_dim = 0;
  uint32_t n_ff = 0;
  uint32_t n_rot = 0;
  uint32_t n_ctx = 0;
  uint32_t n_vocab = 0;
  float eps = 1e-5f;
  float rope_base = 10000.0f;
  bool tied_output = false;
  bool has_rope_freqs = false;
  std::vector<float> rope_freqs;
  bool neox_rope = false;
  bool has_qk_norm = false;
  bool norm_plus_one = false;
  bool embd_scale = false;
  float final_softcap = 0.0f;
  float rope_base_swa = 10000.0f;
  uint32_t head_dim_swa = 0;
  uint32_t sliding_window = 0;
  uint32_t ple_dim = 0;
  uint32_t producer_layers = 0;
  std::vector<uint8_t> swa_layer;
};

// Dense transformer path for llama-family GGUF checkpoints (llama, mistral,
// qwen2/qwen3, gemma4): RMSNorm, GQA with RoPE, SwiGLU/GELU FFN, optional tied
// output head.  Decode is one token at a time; prompt tokens are fed through
// the same path with the output head skipped until the last token.
class DenseEngine {
 public:
  DenseEngine(const std::vector<std::string>& shards, const DenseOptions& opt);
  ~DenseEngine();
  DenseEngine(const DenseEngine&) = delete;
  DenseEngine& operator=(const DenseEngine&) = delete;

  const DenseConfig& config() const { return cfg_; }
  uint32_t n_vocab() const { return cfg_.n_vocab; }
  uint32_t n_embd() const { return cfg_.n_embd; }
  uint32_t n_layer() const { return cfg_.n_layer; }
  uint32_t n_ctx() const { return cfg_.n_ctx; }
  uint32_t pos() const { return pos_; }

  void reset() { pos_ = 0; }

  // Uploads every resident weight once.  Call before the timed region.
  void preload(Backend& be);

  // Runs `token` at the next position.  `logits`, when non-null, receives
  // n_vocab floats; when null the output head is skipped.
  void decode(Backend& be, uint32_t token, float* logits);

  // Greedy shortcut: runs `token` and returns the argmax token id from the
  // device without copying the full logits vector back to the host.
  uint32_t decode_argmax(Backend& be, uint32_t token);
  bool decode_argmax_batch(Backend& be, uint32_t token, uint32_t count, uint32_t* out);
  // Batched prompt prefill: processes all tokens through the layers and
  // returns the greedy next token / host logits of the last prompt token.
  bool prefill_argmax(Backend& be, const uint32_t* tokens, uint32_t n_tokens,
                      uint32_t* next_out);
  bool prefill_logits(Backend& be, const uint32_t* tokens, uint32_t n_tokens,
                      float* logits_out);

  uint64_t uploaded_bytes() const {
    return cache_->uploaded_bytes() + packed_bytes_ + extra_bytes_;
  }
  uint64_t uploaded_tensors() const {
    return cache_->uploads() + packed_count_ + extra_count_;
  }

 private:
  struct LayerWeights {
    const TensorInfo* attn_norm = nullptr;
    const TensorInfo* q = nullptr;
    const TensorInfo* k = nullptr;
    const TensorInfo* v = nullptr;
    const TensorInfo* o = nullptr;
    const TensorInfo* q_norm = nullptr;
    const TensorInfo* k_norm = nullptr;
    const TensorInfo* ffn_norm = nullptr;
    const TensorInfo* gate = nullptr;
    const TensorInfo* up = nullptr;
    const TensorInfo* down = nullptr;
    const TensorInfo* attn_post_norm = nullptr;
    const TensorInfo* ffn_post_norm = nullptr;
    const TensorInfo* ple_gate = nullptr;
    const TensorInfo* ple_proj = nullptr;
    const TensorInfo* ple_post_norm = nullptr;
    const TensorInfo* layer_scale = nullptr;
  };

  struct DeviceState {
    Backend* be = nullptr;
    std::unique_ptr<Buffer> x;
    std::unique_ptr<Buffer> xn;
    std::unique_ptr<Buffer> xn2;
    std::unique_ptr<Buffer> q;
    std::unique_ptr<Buffer> attn;
    std::unique_ptr<Buffer> proj;
    std::unique_ptr<Buffer> gate;
    std::unique_ptr<Buffer> up;
    std::unique_ptr<Buffer> h;
    std::unique_ptr<Buffer> down;
    std::unique_ptr<Buffer> logits;
    std::unique_ptr<Buffer> ff;
    std::unique_ptr<Buffer> pdesc;
    std::unique_ptr<Buffer> pbar;
    std::unique_ptr<Buffer> out_packed;
    std::unique_ptr<Buffer> ropecs;
    std::unique_ptr<Buffer> ple_val;
    std::unique_ptr<Buffer> ple_u;
    std::unique_ptr<Buffer> ones;
    std::unique_ptr<Buffer> zero;
    std::unique_ptr<Buffer> ple_raw;
    std::unique_ptr<Buffer> layer_scales;
    std::vector<std::unique_ptr<Buffer>> kcache;
    std::vector<std::unique_ptr<Buffer>> vcache;
    bool orin_fused = false;
  };

  void prepare(Backend& be);
  void prepare_persist(Backend& be);
  bool prefill_run(Backend& be, const uint32_t* tokens, uint32_t n_tokens);
  void forward_token(Backend& be, uint32_t token, const int* dev_row = nullptr,
                     bool emb_ready = false);
  void forward_token_fused(Backend& be);
  void forward_token_gemma(Backend& be, uint32_t token);
  void output_logits(Backend& be);
  const void* weight(Backend& be, const TensorInfo& t);
  void matvec(Backend& be, const TensorInfo& t, const void* x, void* y, uint64_t rows,
              uint64_t cols);
  bool is_special(const TensorInfo& t) const;
  bool is_packed(const Backend& be, const TensorInfo& t) const;
  std::vector<uint8_t> read_tensor_bytes(const TensorInfo& t) const;
  void repack_upload_tiled(Backend& be, const TensorInfo& t, Buffer& out);
  float read_scalar_f32(const TensorInfo& t) const;

  GGUFSet set_;
  TensorIndex index_;
  std::unique_ptr<WeightStore> store_;
  std::unique_ptr<TensorCache> cache_;
  DenseConfig cfg_;
  std::vector<LayerWeights> layers_;
  const TensorInfo* emb_tensor_ = nullptr;
  const TensorInfo* out_norm_tensor_ = nullptr;
  const TensorInfo* out_tensor_ = nullptr;
  const TensorInfo* ple_emb_tensor_ = nullptr;
  const TensorInfo* ple_model_proj_ = nullptr;
  const TensorInfo* ple_proj_norm_ = nullptr;
  std::vector<float> layer_scales_host_;
  std::unique_ptr<TokenEmbedding> emb_;
  std::map<const TensorInfo*, std::unique_ptr<Buffer>> packed_bufs_;
  std::map<const TensorInfo*, std::unique_ptr<Buffer>> extra_bufs_;
  uint64_t packed_bytes_ = 0;
  uint64_t packed_count_ = 0;
  uint64_t extra_bytes_ = 0;
  uint64_t extra_count_ = 0;
  DeviceState dev_;
  std::vector<float> emb_host_;
  std::vector<float> ple_host_;
  std::vector<uint8_t> ple_row_buf_;
  std::map<uint32_t, std::vector<uint8_t>> ple_row_cache_;
  uint64_t ple_row_bytes_ = 0;
  uint32_t pos_ = 0;
  bool persist_checked_ = false;
  bool persist_ok_ = false;
  uint32_t persist_epoch_ = 0;
  bool fused_checked_ = false;
  bool fused_ok_ = false;
  bool pack16_ = false;
  bool kv_half_ = false;
};

}  // namespace kllm
