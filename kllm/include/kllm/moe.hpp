#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/tensor_index.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

constexpr uint32_t kMaxExpertsUsed = 16;
// Tokens one forward_batch call accepts; the batched matvec keeps one
// accumulator per vector in registers, so this is a hard bound.
constexpr uint32_t kMaxBatchTokens = 64;

// The experts chosen for one token, in descending probability order.
struct ExpertSelection {
  uint32_t n = 0;
  uint32_t ids[kMaxExpertsUsed] = {};
  float weights[kMaxExpertsUsed] = {};
};

// Contiguous per-projection expert tensors in the original GGUF layout, where
// expert e of every projection is at base + e * expert_bytes.
struct DirectExpertTensors {
  const void* gate = nullptr;
  const void* up = nullptr;
  const void* down = nullptr;
  bool valid() const { return gate != nullptr && up != nullptr && down != nullptr; }
};

// Router head, as llama.cpp builds it for this architecture: softmax over all
// experts, keep the k largest probabilities, then renormalise by the sum of
// the kept ones clamped to the smallest F16 value.
ExpertSelection route_topk(const float* logits, uint32_t n_expert, uint32_t k);

// One layer's mixture of experts: router, 8 routed experts and the shared
// expert. The routed experts are not resident; gather() pulls the selected
// ones into an active buffer that forward() consumes.
class MoeLayer {
 public:
  // `layer` must carry routed experts. Throws when a tensor is missing.
  MoeLayer(const GGUFSet& set, const TensorIndex& index, const WeightStore& store,
           uint32_t layer);
  ~MoeLayer();

  uint32_t layer() const { return layer_; }
  uint32_t n_embd() const { return n_embd_; }
  uint32_t n_ff() const { return n_ff_; }
  uint32_t n_expert() const { return n_expert_; }
  uint32_t n_expert_used() const { return n_expert_used_; }
  uint32_t n_ff_shared() const { return n_ff_shared_; }

  GGMLType gate_type() const { return gate_type_; }
  GGMLType up_type() const { return up_type_; }
  GGMLType down_type() const { return down_type_; }
  GGMLType shexp_type() const { return shexp_gate_type_; }

  // Router logits for one token: [n_expert].
  // Router gate times x. A backend that can run an F32 matvec takes it, so the
  // gate does not cost a host pass over 2 MiB per layer; otherwise it falls
  // back to the CPU reference.
  void route_logits(Backend& be, const float* x, float* logits) const;
  void route_logits(const float* x, float* logits) const;
  // Router logits for a whole window whose input rows live on the device:
  // logits_host receives n_tokens rows of n_expert floats.
  void route_logits_batch(Backend& be, const float* x_dev, uint32_t n_tokens,
                          float* logits_host) const;
  bool route_topk_batch(Backend& be, const float* x_dev, uint32_t n_tokens,
                        std::vector<ExpertSelection>& sels) const;
  // The same matvec with the logits left on the device, for forward_device().
  // Null when the backend cannot run the F32 matvec.
  const float* route_logits_device(Backend& be, const float* x) const;
  ExpertSelection route(const float* x) const;

  // Bytes of one expert slot in the active buffer: gate + up + down.
  uint64_t slot_bytes() const { return gate_bytes_ + up_bytes_ + down_bytes_; }
  uint64_t active_bytes() const { return slot_bytes() * n_expert_used_; }
  uint64_t gate_bytes() const { return gate_bytes_; }
  uint64_t up_bytes() const { return up_bytes_; }
  uint64_t down_bytes() const { return down_bytes_; }

  // Copies the selected experts into `dst`, one gate/up/down triple per slot.
  // `dst` must hold active_bytes() bytes and be page aligned so the reads take
  // the direct path.
  void gather(const ExpertSelection& sel, void* dst) const;

  // out = sum_i w_i * down_i(silu(gate_i x) * up_i x)
  //     + sigmoid(shared_gate . x) * down_s(silu(gate_s x) * up_s x)
  // `active` is the buffer produced by gather().
  void forward(Backend& be, const void* active, const ExpertSelection& sel,
               const float* x, float* out) const;

  // The same, with one pointer per selected expert instead of one packed
  // buffer, so a resident expert can be used without a staging copy. A null
  // `out` leaves the mixture on the device and does not wait.
  const float* forward(Backend& be, const void* const* slots, const ExpertSelection& sel,
                       const float* x, float* out) const;

  // The mixture split in two, so a caller can put the device to work on the
  // experts it already has while the rest are still being read. forward_stage
  // encodes gate, up, the activation and down for experts [begin, end) and
  // leaves their partial products in place; forward_reduce adds the weighted
  // sum and the shared expert. forward() is forward_stage over the whole
  // selection followed by forward_reduce.
  void forward_stage(Backend& be, const void* const* slots, const ExpertSelection& sel,
                     uint32_t begin, uint32_t end, const float* x) const;
  void forward_shared(Backend& be, const float* x) const;
  const float* forward_reduce(Backend& be, const ExpertSelection& sel, const float* x,
                              float* out, const uint32_t* reduce_order = nullptr,
                              bool shared_ready = false) const;

  // The whole mixture from device-resident router logits, with the selection
  // made on the device, so no logits come back and a layer costs no wait.
  // `arena` is the base every expert of this layer sits in and `table` holds
  // one arena offset per expert, which is what lets the kernel resolve its own
  // selection. Returns nullptr when this layer cannot take the device path, in
  // which case the caller falls back to route_topk() on the host.
  const float* forward_device(Backend& be, const float* logits, const void* arena,
                              const uint32_t* table, uint32_t table_base, const float* x,
                              float* out) const;
  // True when forward_device() can run this layer at all.
  bool can_route_device() const { return gate_type_ == up_type_; }
  // Upload the per-layer router and shared-expert weights ahead of the first
  // window so they do not allocate and copy inside the prompt.
  void prepare_device(Backend& be) const;
  void prepare_batch(Backend& be, uint32_t n_tokens) const;
  // The 3*k arena offsets route_topk left behind for the last routed token,
  // or nullptr when this layer has not routed on the device yet.
  const uint32_t* route_offsets() const {
    return scratch_.wo ? static_cast<const uint32_t*>(scratch_.wo->data()) : nullptr;
  }

  // The same mixture over a window of tokens, in one chain: one router matvec,
  // one route_topk, one gate/up group, one down group and one weighted sum for
  // the whole window instead of a dozen dispatches a token. `x` is
  // [n_tokens][n_embd] on the device and the result is the device base of
  // [n_tokens][n_embd]. Returns nullptr when this layer cannot take the device
  // path, exactly as forward_device() does.
  const float* forward_batch_device(Backend& be, const void* arena, const uint32_t* table,
                                    uint32_t table_base, const float* x, uint32_t n_tokens,
                                    float* out = nullptr) const;

  // Domain-specific prefill fast path: routes the window on the device to the
  // same wo/wt layout as forward_batch_device(), reads those offsets back, and
  // runs each unique expert once for all tokens that selected it.
  const float* forward_batch_dedup(Backend& be, const void* arena, const uint32_t* table,
                                   uint32_t table_base, const float* x, uint32_t n_tokens,
                                   float* out = nullptr) const;

  // Several tokens at once. `slots` holds one host pointer per distinct expert
  // in `union_ids`, and every id in `sels` must appear there, so the union is
  // read once instead of once per token. `xs` and `outs` hold n_tokens rows of
  // n_embd floats.
  void forward_batch(Backend& be, const uint32_t* union_ids, const void* const* slots,
                     uint32_t n_union, const ExpertSelection* sels, uint32_t n_tokens,
                     const float* xs, float* outs) const;

  // The same mixture over a window of tokens whose routing was done on the host:
  // `sels` holds one selection per token, in canonical routing order, and
  // `slots` one weight pointer per (token, selection) at [t * n_expert_used + j].
  // `x` is [n_tokens][n_embd] on the device and the result is the device base of
  // [n_tokens][n_embd]. The three expert projections each become ONE
  // mul_mat_vec_q_moe launch over the whole window -- the MUL_MAT_ID node
  // llama.cpp builds -- instead of one n == 1 matvec per (token, expert), which
  // is a different reduction. Every token keeps its own selection: a window is
  // not a union. The router logits, the shared expert and the weighted sum keep
  // the arithmetic they have on the per-token path. Returns nullptr when the
  // backend cannot run the window kernel, and the caller keeps that path.
  const float* forward_batch_host(Backend& be, const ExpertSelection* sels,
                                  const void* const* slots, const float* x, uint32_t n_tokens,
                                  float* out = nullptr,
                                  const DirectExpertTensors* direct = nullptr) const;

 private:
  struct Scratch {
    const Backend* be = nullptr;
    uint32_t batch = 0;  // window size the activation planes were sized for
    std::unique_ptr<Buffer> w, gate, up, down, h, out, sg, sd, sout, dx;
    std::unique_ptr<Buffer> shared_woff;
    std::unique_ptr<Buffer> rgate, rdx, gate_inp;
    // The device-resolved selection: 3*k arena offsets and k weights, written by
    // route_topk on the device and read straight back by the group kernels.
    std::unique_ptr<Buffer> wo, wt;
    // The shared expert's gate vector and the scalar its dot product leaves
    // behind, so the tail of the mixture never has to come back to the host.
    std::unique_ptr<Buffer> shexp_gate, sdot;
    // The window-sized planes forward_batch_device() needs: router logits for
    // every token, the shared expert's intermediate rows and their gate scalars.
    std::unique_ptr<Buffer> rlogits, sh_gate, sh_up, sh_h, sh_dot;
    // Deduplicated prefill grouping: per-member offsets and per-entry lists.
    std::unique_ptr<Buffer> dwo_g, dwo_u, dwo_d, deoff, dxg, dyg, dyu, dxd, dyd;
    // Dedicated planes for the shared expert when its branch runs on the
    // auxiliary stream beside the routed chain.
    std::unique_ptr<Buffer> par_gate, par_h;
  };

  const TensorIndex* index_;
  const WeightStore* store_;
  uint32_t layer_;
  uint32_t n_embd_ = 0;
  uint32_t n_ff_ = 0;
  uint32_t n_expert_ = 0;
  uint32_t n_expert_used_ = 0;
  uint32_t n_ff_shared_ = 0;

  GGMLType gate_type_ = GGMLType::F32;
  GGMLType up_type_ = GGMLType::F32;
  GGMLType down_type_ = GGMLType::F32;
  uint64_t gate_bytes_ = 0;
  uint64_t up_bytes_ = 0;
  uint64_t down_bytes_ = 0;

  const float* gate_inp_ = nullptr;        // [n_expert, n_embd]
  const float* gate_inp_shexp_ = nullptr;  // [n_embd]
  // Host copies when the shard is not mmap-able (large GGUF on EwokOS).
  std::vector<float> gate_inp_host_, gate_inp_shexp_host_;
  // Kept so the device copies below can drop the mapped pages once uploaded.
  const TensorInfo *sg_ = nullptr, *su_ = nullptr, *sd_ = nullptr, *gin_ = nullptr;

  GGMLType shexp_gate_type_ = GGMLType::F32;
  GGMLType shexp_up_type_ = GGMLType::F32;
  GGMLType shexp_down_type_ = GGMLType::F32;
  const void* shexp_gate_ = nullptr;
  const void* shexp_up_ = nullptr;
  const void* shexp_down_ = nullptr;
  std::vector<uint8_t> shexp_gate_host_, shexp_up_host_, shexp_down_host_;
  uint64_t shexp_gate_bytes_ = 0;
  uint64_t shexp_up_bytes_ = 0;
  uint64_t shexp_down_bytes_ = 0;

  mutable Scratch scratch_;

  // One device copy of the shared expert's three projections and of the router
  // gate. The mapped originals are prefaulted resident, so once the copy exists
  // they are dropped: keeping both would hold these weights twice on a box
  // where the expert pool nearly fills RAM.
  void upload_shexp(Backend& be) const;
  void upload_router(Backend& be) const;
};

// Widest window forward_batch_host() hands the backend. 30 is the reference's
// own split of a 34-token prompt into a 30-token and a 4-token ubatch, and
// kMaxExpertsUsed * kMaxBatchTokens is what the per-member pointer array holds.
constexpr uint32_t kMaxWindowTokens = 64;

}  // namespace kllm
