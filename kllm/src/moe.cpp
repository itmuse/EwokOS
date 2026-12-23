#include "kllm/moe.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kllm/mufu.hpp"
#include "kllm/quant.hpp"

namespace kllm {

namespace {

// Smallest positive F16, the clamp llama.cpp applies to the weight sum.
constexpr float kWeightSumFloor = 6.103515625e-5f;


void ensure(Backend& be, std::unique_ptr<Buffer>& b, uint64_t bytes) {
  if (!b || b->size() < bytes) b = be.alloc(bytes);
}

// ---- ggml-cuda's router, replicated on the host ----
//
// build_moe_ffn builds soft_max -> argsort_top_k -> get_rows -> sum_rows ->
// clamp -> div, but ggml-cuda does not run that chain: ggml_cuda_try_fuse
// recognises the pattern and replaces all of it with the single kernel in
// topk-moe.cu, which is what a llama.cpp CUDA run actually executes. Both
// paths are reproduced here, and the fused one is taken whenever
// ggml_cuda_should_use_topk_moe would accept the shape (a power of two up to
// 512, or 288/384/576), because that is the kernel that decides the ids and the
// weights the experts are combined with.
//
// Every operation goes through kllm::mufu, which models the .ftz arithmetic and
// the MUFU ex2/rcp units ggml-cuda compiles to under -use_fast_math.

constexpr int kWarp = 32;

// calc_experts_per_thread: how many experts one lane of the fused kernel owns.
int experts_per_thread(int n_experts) {
  if (n_experts <= kWarp) return 1;
  if (n_experts % kWarp == 0) return n_experts / kWarp;
  return n_experts / kWarp + 1;
}

// The expert counts launch_topk_moe_cuda has an instantiation for, which is
// also what ggml_cuda_should_use_topk_moe lets through.
bool fused_topk_moe_supported(int n_experts) {
  switch (n_experts) {
    case 1:
    case 2:
    case 4:
    case 8:
    case 16:
    case 32:
    case 64:
    case 128:
    case 256:
    case 288:
    case 384:
    case 512:
    case 576:
      return true;
    default:
      return false;
  }
}

// topk-moe.cu: one warp per row, lane l owning experts l, l+32, l+64, ... .
// Softmax over the row (per-lane partials, then a 32-lane XOR butterfly for
// both the max and the sum), n_expert_used argmax rounds whose butterfly breaks
// ties on the smaller expert index, and the norm sum carried on the lane that
// won each round - so it is a butterfly too, not a serial chain.
void route_topk_fused(const float* logits, int n_experts, int k, ExpertSelection& sel) {
  const int ept = experts_per_thread(n_experts);
  const bool exact_rows = (n_experts % kWarp) == 0;
  constexpr int kMaxEpt = 18;  // 576 experts / 32 lanes

  float wt[kWarp * kMaxEpt];
  for (int i = 0; i < kWarp * kMaxEpt; ++i) wt[i] = -INFINITY;
  auto slot = [&](int lane, int i) -> float& {
    return wt[lane * kMaxEpt + i];
  };
  for (int lane = 0; lane < kWarp; ++lane) {
    for (int i = 0; i < ept; ++i) {
      const int expert = i * kWarp + lane;
      slot(lane, i) = (exact_rows || expert < n_experts) ? logits[expert] : -INFINITY;
    }
  }

  // softmax_warp_inplace: max over the lane's own slots, then the butterfly.
  float lane_max[kWarp];
  for (int lane = 0; lane < kWarp; ++lane) {
    float m = -INFINITY;
    for (int i = 0; i < ept; ++i) m = mufu::fmax(m, slot(lane, i));
    lane_max[lane] = m;
  }
  for (int off = kWarp / 2; off > 0; off >>= 1) {
    float snap[kWarp];
    std::memcpy(snap, lane_max, sizeof snap);
    for (int i = 0; i < kWarp; ++i) lane_max[i] = mufu::fmax(lane_max[i], snap[i ^ off]);
  }
  const float max_val = lane_max[0];

  // exp in slot order, one partial sum per lane, then the sum butterfly.
  float lane_sum[kWarp];
  for (int lane = 0; lane < kWarp; ++lane) {
    float s = 0.0f;
    for (int i = 0; i < ept; ++i) {
      const float v = mufu::exp_f(mufu::fsub(slot(lane, i), max_val));
      slot(lane, i) = v;
      s = mufu::fadd(s, v);
    }
    lane_sum[lane] = s;
  }
  for (int off = kWarp / 2; off > 0; off >>= 1) {
    float snap[kWarp];
    std::memcpy(snap, lane_sum, sizeof snap);
    for (int i = 0; i < kWarp; ++i) lane_sum[i] = mufu::fadd(lane_sum[i], snap[i ^ off]);
  }
  const float inv_sum = mufu::div_f(1.0f, lane_sum[0]);
  for (int lane = 0; lane < kWarp; ++lane) {
    for (int i = 0; i < ept; ++i) slot(lane, i) = mufu::fmul(slot(lane, i), inv_sum);
  }

  // NaN would make the iterative argmax pick the same expert twice.
  for (int lane = 0; lane < kWarp; ++lane) {
    for (int i = 0; i < ept; ++i) {
      if (slot(lane, i) != slot(lane, i)) slot(lane, i) = -FLT_MAX;
    }
  }

  // n_expert_used argmax rounds; the winner's slot is masked to -INFINITY.
  float out[kWarp * kMaxEpt];
  for (int i = 0; i < kWarp * kMaxEpt; ++i) out[i] = 0.0f;
  auto out_slot = [&](int lane, int i) -> float& {
    return out[lane * kMaxEpt + i];
  };
  float wt_sum[kWarp] = {0.0f};

  for (int r = 0; r < k; ++r) {
    float lmax[kWarp];
    int lexp[kWarp];
    for (int lane = 0; lane < kWarp; ++lane) {
      float mv = slot(lane, 0);
      int me = lane;
      for (int i = 1; i < ept; ++i) {
        const int expert = lane + i * kWarp;
        if ((exact_rows || expert < n_experts) && slot(lane, i) > mv) {
          mv = slot(lane, i);
          me = expert;
        }
      }
      lmax[lane] = mv;
      lexp[lane] = me;
    }
    for (int mask = kWarp / 2; mask > 0; mask /= 2) {
      float snapv[kWarp];
      int snape[kWarp];
      std::memcpy(snapv, lmax, sizeof snapv);
      std::memcpy(snape, lexp, sizeof snape);
      for (int i = 0; i < kWarp; ++i) {
        const float val = snapv[i ^ mask];
        const int expert = snape[i ^ mask];
        if (val > lmax[i] || (val == lmax[i] && expert < lexp[i])) {
          lmax[i] = val;
          lexp[i] = expert;
        }
      }
    }
    const float win_val = lmax[0];
    const int win_exp = lexp[0];
    for (int lane = 0; lane < kWarp; ++lane) {
      if ((win_exp & (kWarp - 1)) == lane) slot(lane, win_exp / kWarp) = -INFINITY;
      if ((r & (kWarp - 1)) == lane) out_slot(lane, r / kWarp) = win_val;
      if ((win_exp & (kWarp - 1)) == lane) {
        sel.ids[r] = static_cast<uint32_t>(win_exp);
        wt_sum[lane] = mufu::fadd(wt_sum[lane], win_val);
      }
    }
  }

  // with_norm: the clamp is a plain max, norm_bias is 0 for the CLAMP variant,
  // and 1.0f / wt_sum is div.approx.ftz.
  for (int off = kWarp / 2; off > 0; off >>= 1) {
    float snap[kWarp];
    std::memcpy(snap, wt_sum, sizeof snap);
    for (int i = 0; i < kWarp; ++i) wt_sum[i] = mufu::fadd(wt_sum[i], snap[i ^ off]);
  }
  const float tot = mufu::fadd(mufu::fmax(wt_sum[0], kWeightSumFloor), 0.0f);
  const float inv = mufu::div_f(1.0f, tot);

  for (int i = 0; i < ept; ++i) {
    for (int lane = 0; lane < kWarp; ++lane) {
      const int idx = i * kWarp + lane;
      if (idx < k) {
        sel.weights[idx] = mufu::fmul(mufu::fmul(out_slot(lane, i), inv), 1.0f);
      }
    }
  }
}

// warp_reduce_max / warp_reduce_sum: an XOR butterfly from width/2 down to 1.
float warp_max(float* lane) {
  for (int off = 16; off > 0; off >>= 1) {
    float snap[kWarp];
    std::memcpy(snap, lane, sizeof snap);
    for (int i = 0; i < kWarp; ++i) lane[i] = mufu::fmax(lane[i], snap[i ^ off]);
  }
  return lane[0];
}

float warp_sum(float* lane) {
  for (int off = 16; off > 0; off >>= 1) {
    float snap[kWarp];
    std::memcpy(snap, lane, sizeof snap);
    for (int i = 0; i < kWarp; ++i) lane[i] = mufu::fadd(lane[i], snap[i ^ off]);
  }
  return lane[0];
}

// block_reduce<MAX|SUM, block_size> with a runtime block size: one butterfly
// per warp, lane 0 of each warp posts to shared, then every warp reduces the
// posted partials with a second full-width butterfly whose lanes past the warp
// count read the sentinel.
float block_max(const std::vector<float>& thread_vals, int block_size) {
  const int n_warps = block_size / kWarp;
  float posted[kWarp] = {0.0f};
  for (int w = 0; w < n_warps; ++w) {
    float lane[kWarp];
    for (int i = 0; i < kWarp; ++i) lane[i] = thread_vals[static_cast<size_t>(w) * kWarp + i];
    posted[w] = warp_max(lane);
  }
  if (block_size <= kWarp) return posted[0];
  float lane[kWarp];
  for (int i = 0; i < kWarp; ++i) lane[i] = i < n_warps ? posted[i] : -INFINITY;
  return warp_max(lane);
}

float block_sum(const std::vector<float>& thread_vals, int block_size) {
  const int n_warps = block_size / kWarp;
  float posted[kWarp] = {0.0f};
  for (int w = 0; w < n_warps; ++w) {
    float lane[kWarp];
    for (int i = 0; i < kWarp; ++i) lane[i] = thread_vals[static_cast<size_t>(w) * kWarp + i];
    posted[w] = warp_sum(lane);
  }
  if (block_size <= kWarp) return posted[0];
  float lane[kWarp];
  for (int i = 0; i < kWarp; ++i) lane[i] = i < n_warps ? posted[i] : 0.0f;
  return warp_sum(lane);
}

// The unfused chain, for the shapes topk-moe.cu has no instantiation for:
// soft_max_f32<true, ncols, block> (block = the smallest power of two at least
// ncols, capped at 1024) takes the max with a 32-lane XOR butterfly, one shared
// post per warp and a second butterfly whose lanes past the warp count hold
// -INFINITY, then expf (ex2.approx of x*log2e), the same two butterflies for
// the sum and one rcp.approx multiply. The argsort is bitonic: padding entries
// sort to the end and a pair is exchanged by the owner of its lower index only,
// so equal probabilities keep their index order. sum_rows over k <= 8 is one
// thread's serial chain.
void route_topk_separate(const float* logits, int ncols, int k, ExpertSelection& sel) {
  std::vector<float> probs(static_cast<size_t>(ncols));

  if (ncols <= 8) {
    // soft_max_f32_short: one thread per row, both passes serial.
    float max_val = -INFINITY;
    for (int col = 0; col < ncols; ++col) {
      const float val = mufu::fadd(mufu::fmul(logits[col], 1.0f), 0.0f);
      probs[col] = val;
      max_val = mufu::fmax(max_val, val);
    }
    float sum = 0.0f;
    for (int col = 0; col < ncols; ++col) {
      const float e = mufu::exp_f(mufu::fsub(probs[col], max_val));
      probs[col] = e;
      sum = mufu::fadd(sum, e);
    }
    const float inv_sum = mufu::div_f(1.0f, sum);
    for (int col = 0; col < ncols; ++col) probs[col] = mufu::fmul(probs[col], inv_sum);
  } else {
    int block_size = kWarp;
    while (block_size < ncols && block_size < 1024) block_size *= 2;

    std::vector<float> thread_max(static_cast<size_t>(block_size), -INFINITY);
    for (int tid = 0; tid < block_size; ++tid) {
      for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;
        if (col >= ncols) break;
        const float val = mufu::fadd(mufu::fmul(logits[col], 1.0f), 0.0f);
        probs[col] = val;
        thread_max[tid] = mufu::fmax(thread_max[tid], val);
      }
    }
    const float max_val = block_max(thread_max, block_size);

    std::vector<float> thread_sum(static_cast<size_t>(block_size), 0.0f);
    for (int tid = 0; tid < block_size; ++tid) {
      for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;
        if (col >= ncols) break;
        const float e = mufu::exp_f(mufu::fsub(probs[col], max_val));
        thread_sum[tid] = mufu::fadd(thread_sum[tid], e);
        probs[col] = e;
      }
    }
    const float sum = block_sum(thread_sum, block_size);

    const float inv_sum = mufu::div_f(1.0f, sum);
    for (int tid = 0; tid < block_size; ++tid) {
      for (int col0 = 0; col0 < ncols; col0 += block_size) {
        const int col = col0 + tid;
        if (col >= ncols) break;
        probs[col] = mufu::fmul(probs[col], inv_sum);
      }
    }
  }

  // k_argsort_f32_i32<GGML_SORT_ORDER_DESC>.
  int ncols_pad = 1;
  while (ncols_pad < ncols) ncols_pad *= 2;
  std::vector<int> idx(static_cast<size_t>(ncols_pad));
  for (int col = 0; col < ncols_pad; ++col) idx[col] = col;
  for (int kk = 2; kk <= ncols_pad; kk *= 2) {
    for (int j = kk / 2; j > 0; j /= 2) {
      for (int col = 0; col < ncols_pad; ++col) {
        const int ixj = col ^ j;
        if (ixj <= col) continue;
        const int a = idx[col];
        const int b = idx[ixj];
        if ((col & kk) == 0) {
          if (a >= ncols || (b < ncols && probs[a] < probs[b])) {
            idx[col] = b;
            idx[ixj] = a;
          }
        } else {
          if (b >= ncols || (a < ncols && probs[a] > probs[b])) {
            idx[col] = b;
            idx[ixj] = a;
          }
        }
      }
    }
  }

  // get_rows, then sum_rows: reduce_rows_f32_short is one thread's serial chain
  // while k <= CUDA_REDUCE_ROWS_SHORT_NCOLS (8); above it reduce_rows_f32 gives
  // each of 32 threads one column and a single butterfly reduces the row.
  float sel_w[kMaxExpertsUsed] = {};
  for (int s = 0; s < k; ++s) sel_w[s] = probs[static_cast<size_t>(idx[s])];

  float wsum = 0.0f;
  if (k <= 8) {
    for (int s = 0; s < k; ++s) wsum = mufu::fadd(wsum, sel_w[s]);
  } else {
    float lane[kWarp];
    for (int i = 0; i < kWarp; ++i) lane[i] = i < k ? sel_w[i] : 0.0f;
    wsum = warp_sum(lane);
  }

  // clamp_cuda is fminf(fmaxf(x, min), INFINITY); op_div is a/b, which fast
  // math lowers to div.approx.ftz.
  const float tot = mufu::clamp_f(wsum, kWeightSumFloor, INFINITY);

  for (int s = 0; s < k; ++s) {
    sel.ids[s] = static_cast<uint32_t>(idx[s]);
    sel.weights[s] = mufu::div_f(sel_w[s], tot);
  }
}

}  // namespace

ExpertSelection route_topk(const float* logits, uint32_t n_expert, uint32_t k) {
  if (k == 0 || k > kMaxExpertsUsed) throw std::invalid_argument("bad expert count");
  if (n_expert < k) throw std::invalid_argument("fewer experts than k");

  const int ncols = static_cast<int>(n_expert);
  ExpertSelection sel;
  sel.n = k;
  if (fused_topk_moe_supported(ncols)) {
    route_topk_fused(logits, ncols, static_cast<int>(k), sel);
  } else {
    route_topk_separate(logits, ncols, static_cast<int>(k), sel);
  }
  return sel;
}

MoeLayer::MoeLayer(const GGUFSet& set, const TensorIndex& index, const WeightStore& store,
                   uint32_t layer)
    : index_(&index), store_(&store), layer_(layer) {
  const std::string p = "blk." + std::to_string(layer) + ".";
  const TensorInfo* g = set.find(p + "ffn_gate_exps.weight");
  const TensorInfo* u = set.find(p + "ffn_up_exps.weight");
  const TensorInfo* d = set.find(p + "ffn_down_exps.weight");
  if (!g || !u || !d) {
    throw std::runtime_error("layer " + std::to_string(layer) + " has no routed experts");
  }
  n_expert_ = static_cast<uint32_t>(g->dims[2]);
  n_embd_ = static_cast<uint32_t>(g->dims[0]);
  n_ff_ = static_cast<uint32_t>(g->dims[1]);
  if (u->dims[0] != n_embd_ || u->dims[1] != n_ff_ || u->dims[2] != n_expert_ ||
      d->dims[0] != n_ff_ || d->dims[1] != n_embd_ || d->dims[2] != n_expert_) {
    throw std::runtime_error("expert tensor shapes disagree in layer " + std::to_string(layer));
  }
  gate_type_ = g->type;
  up_type_ = u->type;
  down_type_ = d->type;
  gate_bytes_ = g->nbytes / n_expert_;
  up_bytes_ = u->nbytes / n_expert_;
  down_bytes_ = d->nbytes / n_expert_;

  n_expert_used_ = static_cast<uint32_t>(set.meta_u64_arch("expert_used_count", 0));
  if (n_expert_used_ == 0 || n_expert_used_ > kMaxExpertsUsed) {
    throw std::runtime_error("expert_used_count missing or too large");
  }

  const TensorInfo* gin = set.find(p + "ffn_gate_inp.weight");
  if (!gin || gin->dims[0] != n_embd_ || gin->dims[1] != n_expert_ ||
      gin->type != GGMLType::F32) {
    throw std::runtime_error("router tensor missing or unexpected in layer " +
                             std::to_string(layer));
  }
  if (store.mapped()) {
    gate_inp_ = static_cast<const float*>(store.tensor_data(*gin));
  } else {
    gate_inp_host_.resize(gin->nbytes / sizeof(float));
    store.read(gin->shard, gin->file_offset, gin->nbytes, gate_inp_host_.data());
    gate_inp_ = gate_inp_host_.data();
  }
  gin_ = gin;

  const TensorInfo* sg = set.find(p + "ffn_gate_shexp.weight");
  const TensorInfo* su = set.find(p + "ffn_up_shexp.weight");
  const TensorInfo* sd = set.find(p + "ffn_down_shexp.weight");
  const TensorInfo* sgi = set.find(p + "ffn_gate_inp_shexp.weight");
  if (!sg || !su || !sd || !sgi) {
    throw std::runtime_error("shared expert tensors missing in layer " +
                             std::to_string(layer));
  }
  n_ff_shared_ = static_cast<uint32_t>(sg->dims[1]);
  if (sg->dims[0] != n_embd_ || su->dims[0] != n_embd_ || su->dims[1] != n_ff_shared_ ||
      sd->dims[0] != n_ff_shared_ || sd->dims[1] != n_embd_ || sgi->dims[0] != n_embd_ ||
      sgi->type != GGMLType::F32) {
    throw std::runtime_error("shared expert shapes disagree in layer " +
                             std::to_string(layer));
  }
  shexp_gate_type_ = sg->type;
  shexp_up_type_ = su->type;
  shexp_down_type_ = sd->type;
  sg_ = sg;
  su_ = su;
  sd_ = sd;
  if (store.mapped()) {
    shexp_gate_ = store.tensor_data(*sg);
    shexp_up_ = store.tensor_data(*su);
    shexp_down_ = store.tensor_data(*sd);
  } else {
    shexp_gate_host_.resize(sg->nbytes);
    shexp_up_host_.resize(su->nbytes);
    shexp_down_host_.resize(sd->nbytes);
    store.read(sg->shard, sg->file_offset, sg->nbytes, shexp_gate_host_.data());
    store.read(su->shard, su->file_offset, su->nbytes, shexp_up_host_.data());
    store.read(sd->shard, sd->file_offset, sd->nbytes, shexp_down_host_.data());
    shexp_gate_ = shexp_gate_host_.data();
    shexp_up_ = shexp_up_host_.data();
    shexp_down_ = shexp_down_host_.data();
  }
  shexp_gate_bytes_ = sg->nbytes;
  shexp_up_bytes_ = su->nbytes;
  shexp_down_bytes_ = sd->nbytes;
  if (store.mapped()) {
    gate_inp_shexp_ = static_cast<const float*>(store.tensor_data(*sgi));
  } else {
    gate_inp_shexp_host_.resize(sgi->nbytes / sizeof(float));
    store.read(sgi->shard, sgi->file_offset, sgi->nbytes, gate_inp_shexp_host_.data());
    gate_inp_shexp_ = gate_inp_shexp_host_.data();
  }
}

MoeLayer::~MoeLayer() = default;

void MoeLayer::prepare_batch(Backend& be, uint32_t n_tokens) const {
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  const uint64_t sel = static_cast<uint64_t>(n_tokens) * n_expert_used_;
  ensure(be, s.gate, 2 * sel * n_ff_ * sizeof(float));
  ensure(be, s.h, sel * n_ff_ * sizeof(float));
  ensure(be, s.down, sel * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.wt, sel * sizeof(float));
  ensure(be, s.rlogits, static_cast<uint64_t>(n_tokens) * n_expert_ * sizeof(float));
  ensure(be, s.sh_gate, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_up, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_h, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_dot, static_cast<uint64_t>(n_tokens) * sizeof(float));
}

void MoeLayer::prepare_device(Backend& be) const {
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_shexp(be);
  upload_router(be);
}

void MoeLayer::upload_shexp(Backend& be) const {
  Scratch& s = scratch_;
  if (s.sg) return;
  s.sg = be.alloc(shexp_gate_bytes_ + shexp_up_bytes_);
  s.sd = be.alloc(shexp_down_bytes_);
  be.copy_host_visible(s.sg->data(), shexp_gate_, shexp_gate_bytes_);
  be.copy_host_visible(static_cast<uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
                       shexp_up_, shexp_up_bytes_);
  be.copy_host_visible(s.sd->data(), shexp_down_, shexp_down_bytes_);
  if ((be.kind() == DeviceKind::Cuda || be.kind() == DeviceKind::Metal ||
       be.kind() == DeviceKind::Vulkan) &&
      be.has_device_route() &&
      shexp_gate_type_ == GGMLType::Q8_0 && shexp_up_type_ == GGMLType::Q8_0 &&
      n_embd_ % 256 == 0 && n_ff_shared_ % 4 == 0 && shexp_gate_bytes_ <= UINT32_MAX &&
      n_ff_shared_ <= static_cast<uint64_t>(n_expert_used_) * n_ff_) {
    const uint32_t offsets[2] = {0, static_cast<uint32_t>(shexp_gate_bytes_)};
    s.shared_woff = be.alloc(sizeof(offsets));
    be.copy_to_device(s.shared_woff->data(), offsets, sizeof(offsets));
  }
  store_->advise_tensor(*sg_, Advice::DontNeed);
  store_->advise_tensor(*su_, Advice::DontNeed);
  store_->advise_tensor(*sd_, Advice::DontNeed);
}

void MoeLayer::upload_router(Backend& be) const {
  Scratch& s = scratch_;
  if (s.gate_inp) return;
  const uint64_t gate_bytes = static_cast<uint64_t>(n_expert_) * n_embd_ * sizeof(float);
  s.gate_inp = be.alloc(gate_bytes);
  be.copy_host_visible(s.gate_inp->data(), gate_inp_, gate_bytes);
  store_->advise_tensor(*gin_, Advice::DontNeed);
}

void MoeLayer::route_logits(const float* x, float* logits) const {
  matvec_quant(GGMLType::F32, gate_inp_, x, logits, n_expert_, n_embd_);
}

void MoeLayer::route_logits_batch(Backend& be, const float* x_dev, uint32_t n_tokens,
                                  float* logits_host) const {
  if (n_tokens == 0) return;
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_router(be);
  ensure(be, s.rlogits, static_cast<uint64_t>(n_tokens) * n_expert_ * sizeof(float));
  be.matvec_batch_device_queued(GGMLType::F32, s.gate_inp->data(), x_dev, s.rlogits->data(),
                                n_expert_, n_embd_, n_tokens);
  be.copy_to_host_async(logits_host, s.rlogits->data(),
                        static_cast<uint64_t>(n_tokens) * n_expert_ * sizeof(float));
  be.set_sync_tag("moe route_logits batch");
  be.synchronize();
}

bool MoeLayer::route_topk_batch(Backend& be, const float* x_dev, uint32_t n_tokens,
                                std::vector<ExpertSelection>& sels) const {
  if (n_tokens == 0) return true;
  if (n_expert_ != 256 || n_expert_used_ != 8 || !be.has_route_topk_batch()) return false;
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_router(be);
  ensure(be, s.rlogits, static_cast<uint64_t>(n_tokens) * n_expert_ * sizeof(float));
  be.matvec_batch_device_queued(GGMLType::F32, s.gate_inp->data(), x_dev, s.rlogits->data(),
                                n_expert_, n_embd_, n_tokens);
  uint32_t ids[64 * 8];
  float wts[64 * 8];
  if (!be.route_topk_256_k8_batch(static_cast<const float*>(s.rlogits->data()), n_tokens, ids,
                                  wts)) {
    return false;
  }
  sels.resize(n_tokens);
  for (uint32_t t = 0; t < n_tokens; ++t) {
    ExpertSelection& sel = sels[t];
    sel.n = 8;
    for (uint32_t i = 0; i < 8; ++i) {
      sel.ids[i] = ids[t * 8 + i];
      sel.weights[i] = wts[t * 8 + i];
    }
  }
  return true;
}

void MoeLayer::route_logits(Backend& be, const float* x, float* logits) const {
  if (!be.has_matvec(GGMLType::F32)) {
    route_logits(x, logits);
    return;
  }
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.batch > 1) {
    // Decode resumes after a prefill window: drop the window-sized activation
    // planes, keep the uploaded weights. ensure() regrows them single-sized.
    s.gate.reset(); s.up.reset(); s.down.reset(); s.h.reset();
    s.out.reset(); s.sout.reset(); s.wo.reset(); s.wt.reset();
    s.rlogits.reset(); s.sh_gate.reset(); s.sh_up.reset(); s.sh_h.reset();
    s.sh_dot.reset(); s.w.reset(); s.dx.reset();
    s.batch = 0;
  }
  upload_router(be);
  ensure(be, s.rgate, static_cast<uint64_t>(n_expert_) * sizeof(float));
  ensure(be, s.rdx, static_cast<uint64_t>(n_embd_) * sizeof(float));
  const float* dx = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.rdx->data(), x,
                            static_cast<uint64_t>(n_embd_) * sizeof(float));
    dx = static_cast<const float*>(s.rdx->data());
  }
  be.matvec_device(GGMLType::F32, s.gate_inp->data(), dx, s.rgate->data(), n_expert_,
                   n_embd_);
  be.copy_to_host_async(logits, s.rgate->data(),
                        static_cast<uint64_t>(n_expert_) * sizeof(float));
  be.set_sync_tag("moe route_logits");
  be.synchronize();
}

// The same matvec with the logits left where the kernel wrote them, so a
// device-side top-k can consume them without a read-back. Null when the backend
// cannot run the F32 matvec and the caller has to fall back to route_logits().
const float* MoeLayer::route_logits_device(Backend& be, const float* x) const {
  if (!be.has_matvec(GGMLType::F32)) return nullptr;
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.batch > 1) {
    // Decode resumes after a prefill window: drop the window-sized activation
    // planes, keep the uploaded weights. ensure() regrows them single-sized.
    s.gate.reset(); s.up.reset(); s.down.reset(); s.h.reset();
    s.out.reset(); s.sout.reset(); s.wo.reset(); s.wt.reset();
    s.rlogits.reset(); s.sh_gate.reset(); s.sh_up.reset(); s.sh_h.reset();
    s.sh_dot.reset(); s.w.reset(); s.dx.reset();
    s.batch = 0;
  }
  upload_router(be);
  ensure(be, s.rgate, static_cast<uint64_t>(n_expert_) * sizeof(float));
  ensure(be, s.rdx, static_cast<uint64_t>(n_embd_) * sizeof(float));
  const float* dx = x;
  if (!be.is_device_addressable(x)) {
    be.copy_to_device_async(s.rdx->data(), x,
                            static_cast<uint64_t>(n_embd_) * sizeof(float));
    dx = static_cast<const float*>(s.rdx->data());
  }
  be.matvec_device(GGMLType::F32, s.gate_inp->data(), dx, s.rgate->data(), n_expert_,
                   n_embd_);
  return static_cast<const float*>(s.rgate->data());
}

ExpertSelection MoeLayer::route(const float* x) const {
  std::vector<float> logits(n_expert_);
  route_logits(x, logits.data());
  return route_topk(logits.data(), n_expert_, n_expert_used_);
}

void MoeLayer::gather(const ExpertSelection& sel, void* dst) const {
  if (sel.n != n_expert_used_) throw std::runtime_error("selection size mismatch");
  uint8_t* out = static_cast<uint8_t*>(dst);
  for (uint32_t i = 0; i < sel.n; ++i) {
    if (sel.ids[i] >= n_expert_) throw std::out_of_range("expert id out of range");
    store_->read(index_->expert(layer_, sel.ids[i]), out + i * slot_bytes());
  }
}

void MoeLayer::forward(Backend& be, const void* active, const ExpertSelection& sel,
                       const float* x, float* out) const {
  const void* slots[kMaxExpertsUsed];
  for (uint32_t i = 0; i < sel.n; ++i) {
    slots[i] = static_cast<const uint8_t*>(active) + i * slot_bytes();
  }
  forward(be, slots, sel, x, out);
}

const float* MoeLayer::forward(Backend& be, const void* const* slots, const ExpertSelection& sel,
                               const float* x, float* out) const {
  forward_stage(be, slots, sel, 0, sel.n, x);
  return forward_reduce(be, sel, x, out);
}

void MoeLayer::forward_stage(Backend& be, const void* const* slots, const ExpertSelection& sel,
                             uint32_t begin, uint32_t end, const float* x) const {
  if (sel.n != n_expert_used_) throw std::runtime_error("selection size mismatch");
  if (begin > end || end > sel.n) throw std::runtime_error("bad expert range");

  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.batch > 1) {
    // Decode resumes after a prefill window: drop the window-sized activation
    // planes, keep the uploaded weights. ensure() regrows them single-sized.
    s.gate.reset(); s.up.reset(); s.down.reset(); s.h.reset();
    s.out.reset(); s.sout.reset(); s.wo.reset(); s.wt.reset();
    s.rlogits.reset(); s.sh_gate.reset(); s.sh_up.reset(); s.sh_h.reset();
    s.sh_dot.reset(); s.w.reset(); s.dx.reset();
    s.batch = 0;
  }
  upload_shexp(be);
  if (!s.shexp_gate) {
    s.shexp_gate = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device(s.shexp_gate->data(), gate_inp_shexp_,
                      static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  // Own guard: forward_batch_device fills shexp_gate without ever touching sdot,
  // so a windowed prefill followed by a per-token decode would otherwise reach
  // the shared-expert gate with sdot still null.
  if (!s.sdot) s.sdot = be.alloc(sizeof(float));
  const uint32_t k = sel.n;
  // gate and up share one buffer: gate rows first, then the up rows.
  ensure(be, s.gate, 2 * static_cast<uint64_t>(k) * n_ff_ * sizeof(float));
  ensure(be, s.h, static_cast<uint64_t>(k) * n_ff_ * sizeof(float));
  ensure(be, s.down, static_cast<uint64_t>(k) * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_embd_) * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_embd_) * sizeof(float));

  // A page-locked slot is already addressable from the device, so it goes
  // straight into the kernels; anything else is staged on the device first.
  const void* wslot[kMaxExpertsUsed];
  bool stage = false;
  for (uint32_t i = begin; i < end; ++i) stage |= !be.is_device_addressable(slots[i]);
  if (stage) {
    uint8_t* wbase = static_cast<uint8_t*>(be.staging_scratch(static_cast<size_t>(active_bytes())));
    if (wbase == nullptr) {
      ensure(be, s.w, active_bytes());
      wbase = static_cast<uint8_t*>(s.w->data());
    }
    for (uint32_t i = begin; i < end; ++i) {
      if (be.is_device_addressable(slots[i])) {
        wslot[i] = slots[i];
      } else {
        be.copy_to_device(wbase + i * slot_bytes(), slots[i], slot_bytes());
        wslot[i] = wbase + i * slot_bytes();
      }
    }
  } else {
    for (uint32_t i = begin; i < end; ++i) wslot[i] = slots[i];
  }

  float* g = static_cast<float*>(s.gate->data());
  float* h = static_cast<float*>(s.h->data());
  float* d = static_cast<float*>(s.down->data());

  // The whole mixture is one device chain: x goes up once, every projection
  // reads it in place, and only the weighted sum comes back. Syncing per
  // matvec would cost more than the matvecs themselves on a backend whose
  // round trip is ~0.1 ms.
  const float* dx = x;
  if (!be.is_device_addressable(x)) {
    ensure(be, s.dx, static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device_async(s.dx->data(), x, static_cast<uint64_t>(n_embd_) * sizeof(float));
    dx = static_cast<const float*>(s.dx->data());
  }
  if (begin == end) return;

  // gate and up for every selected expert, then the activation, then down: the
  // mixture never leaves the device until the weighted sum is done.
  //
  // gate and up are one 2*(end-begin)-matrix group, because they are adjacent in
  // the slot and read the same x; down is a second group whose members each read
  // their own slice of h. Both go through one dispatch when the backend can
  // address the whole group, which is the difference between 24 launches a layer
  // and 2.
  if (end - begin == 0) return;
  const uint8_t* lo = static_cast<const uint8_t*>(wslot[begin]);
  for (uint32_t i = begin; i < end; ++i) {
    lo = std::min(lo, static_cast<const uint8_t*>(wslot[i]));
  }
  const uint32_t n = end - begin;
  // matvec_group addresses its members as 32-bit offsets from one base, which
  // only holds while the whole group sits in one buffer. A split mixture mixes
  // pool slots with the gather scratch, and those can be gigabytes apart, so
  // such a group has to go a member at a time instead of truncating.
  //
  // This flag flips with pool eviction, so the fused and per-member kernels MUST
  // be bitwise-identical (backend.hpp matvec_group invariant); otherwise cache
  // state would leak into the FFN result. Never let the two paths round differently.
  uint64_t max_off = 0;
  for (uint32_t i = begin; i < end; ++i) {
    max_off = std::max<uint64_t>(max_off, static_cast<const uint8_t*>(wslot[i]) - lo);
  }
  const bool groupable = max_off + slot_bytes() <= UINT32_MAX;
  uint32_t w_off[2 * kMaxExpertsUsed];
  uint32_t x_off[2 * kMaxExpertsUsed];
  // gate rows land in g[begin, begin+n) and up rows in g[begin+n, begin+2n),
  // which is what lets one dispatch write both halves of the pair. The up half
  // is consumed by the activation before any later call can overwrite it.
  if (gate_type_ == up_type_ && groupable) {
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t o = static_cast<uint32_t>(static_cast<const uint8_t*>(wslot[begin + i]) - lo);
      w_off[i] = o;
      w_off[n + i] = o + static_cast<uint32_t>(gate_bytes_);
      x_off[i] = 0;
      x_off[n + i] = 0;
    }
    be.matvec_group(gate_type_, lo, w_off, dx, x_off, 2 * n,
                    g + static_cast<size_t>(begin) * n_ff_, n_ff_, n_embd_);
  } else {
    for (uint32_t i = 0; i < n; ++i) {
      const uint8_t* w = static_cast<const uint8_t*>(wslot[begin + i]);
      be.matvec_device(gate_type_, w, dx, g + static_cast<size_t>(begin + i) * n_ff_, n_ff_,
                       n_embd_);
      be.matvec_device(up_type_, w + gate_bytes_, dx,
                       g + static_cast<size_t>(begin + n + i) * n_ff_, n_ff_, n_embd_);
    }
  }
  be.silu_mul(g + static_cast<size_t>(begin) * n_ff_,
              g + static_cast<size_t>(begin + n) * n_ff_,
              h + static_cast<size_t>(begin) * n_ff_,
              static_cast<uint64_t>(n) * n_ff_);
  if (groupable) {
    for (uint32_t i = 0; i < n; ++i) {
      w_off[i] = static_cast<uint32_t>(static_cast<const uint8_t*>(wslot[begin + i]) - lo) +
                 static_cast<uint32_t>(gate_bytes_ + up_bytes_);
      x_off[i] = static_cast<uint32_t>(i) * n_ff_ * sizeof(float);
    }
    be.matvec_group(down_type_, lo, w_off, h + static_cast<size_t>(begin) * n_ff_, x_off, n,
                    d + static_cast<size_t>(begin) * n_embd_, n_embd_, n_ff_);
  } else {
    for (uint32_t i = 0; i < n; ++i) {
      be.matvec_device(down_type_,
                       static_cast<const uint8_t*>(wslot[begin + i]) + gate_bytes_ + up_bytes_,
                       h + static_cast<size_t>(begin + i) * n_ff_,
                       d + static_cast<size_t>(begin + i) * n_embd_, n_embd_, n_ff_);
    }
  }

}

void MoeLayer::forward_shared(Backend& be, const float* x) const {
  prepare_device(be);
  Scratch& s = scratch_;
  if (!s.shexp_gate) {
    s.shexp_gate = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_host_visible(s.shexp_gate->data(), gate_inp_shexp_,
                         static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  ensure(be, s.sdot, sizeof(float));
  ensure(be, s.par_gate, 2 * static_cast<uint64_t>(n_ff_shared_) * sizeof(float));
  ensure(be, s.par_h, static_cast<uint64_t>(n_ff_shared_) * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_embd_) * sizeof(float));
  float* gate = static_cast<float*>(s.par_gate->data());
  float* up = gate + n_ff_shared_;
  float* h = static_cast<float*>(s.par_h->data());
  be.matvec_device(shexp_gate_type_, s.sg->data(), x, gate, n_ff_shared_, n_embd_);
  be.matvec_device(shexp_up_type_,
                   static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_, x, up,
                   n_ff_shared_, n_embd_);
  be.silu_mul(gate, up, h, n_ff_shared_);
  be.matvec_device(shexp_down_type_, s.sd->data(), h, s.sout->data(), n_embd_, n_ff_shared_);
  be.matvec_device(GGMLType::F32, s.shexp_gate->data(), x, s.sdot->data(), 1, n_embd_);
}

const float* MoeLayer::forward_reduce(Backend& be, const ExpertSelection& sel, const float* x,
                                      float* out, const uint32_t* reduce_order,
                                      bool shared_ready) const {
  Scratch& s = scratch_;
  float* g = static_cast<float*>(s.gate->data());
  // The routed gate rows are dead by now and the routed up rows sit right behind
  // them, so the shared expert reuses both halves of that one buffer.
  float* u = g + static_cast<size_t>(sel.n) * n_ff_;
  float* h = static_cast<float*>(s.h->data());
  const float* dx = be.is_device_addressable(x) ? x : static_cast<const float*>(s.dx->data());

  be.weighted_sum(static_cast<const float*>(s.down->data()), sel.weights, sel.n, n_embd_,
                  static_cast<float*>(s.out->data()), reduce_order);

  if (!shared_ready) {
    be.matvec_device(shexp_gate_type_, s.sg->data(), dx, g, n_ff_shared_, n_embd_);
    be.matvec_device(shexp_up_type_,
                     static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
                     dx, u, n_ff_shared_, n_embd_);
    be.silu_mul(g, u, h, n_ff_shared_);
    be.matvec_device(shexp_down_type_, s.sd->data(), h, s.sout->data(), n_embd_, n_ff_shared_);
    be.matvec_device(GGMLType::F32, s.shexp_gate->data(), dx, s.sdot->data(), 1, n_embd_);
  }
  be.gated_add(static_cast<float*>(s.out->data()), static_cast<const float*>(s.sout->data()),
               static_cast<const float*>(s.sdot->data()), n_embd_, 1);

  if (out) {
    be.copy_to_host(out, s.out->data(), static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  return static_cast<const float*>(s.out->data());
}

const float* MoeLayer::forward_device(Backend& be, const float* logits, const void* arena,
                                      const uint32_t* table, uint32_t table_base,
                                      const float* x, float* out) const {
  // One dispatch covers gate and up only when they share a type; otherwise the
  // fused group cannot be built and the host path is the one that works.
  if (gate_type_ != up_type_) return nullptr;
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  if (s.batch > 1) {
    // Decode resumes after a prefill window: drop the window-sized activation
    // planes, keep the uploaded weights. ensure() regrows them single-sized.
    s.gate.reset(); s.up.reset(); s.down.reset(); s.h.reset();
    s.out.reset(); s.sout.reset(); s.wo.reset(); s.wt.reset();
    s.rlogits.reset(); s.sh_gate.reset(); s.sh_up.reset(); s.sh_h.reset();
    s.sh_dot.reset(); s.w.reset(); s.dx.reset();
    s.batch = 0;
  }
  upload_shexp(be);
  if (!s.shexp_gate) {
    s.shexp_gate = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device(s.shexp_gate->data(), gate_inp_shexp_,
                      static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  // Own guard: forward_batch_device fills shexp_gate without ever touching sdot,
  // so a windowed prefill followed by a per-token decode would otherwise reach
  // the shared-expert gate with sdot still null.
  if (!s.sdot) s.sdot = be.alloc(sizeof(float));
  const uint32_t k = n_expert_used_;
  ensure(be, s.gate, 2 * static_cast<uint64_t>(k) * n_ff_ * sizeof(float));
  ensure(be, s.h, static_cast<uint64_t>(k) * n_ff_ * sizeof(float));
  ensure(be, s.down, static_cast<uint64_t>(k) * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_embd_) * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_embd_) * sizeof(float));
  ensure(be, s.wo, 3 * static_cast<uint64_t>(k) * sizeof(uint32_t));
  ensure(be, s.wt, static_cast<uint64_t>(k) * sizeof(float));
  ensure(be, s.par_gate, 2 * static_cast<uint64_t>(n_ff_shared_) * sizeof(float));
  ensure(be, s.par_h, static_cast<uint64_t>(n_ff_shared_) * sizeof(float));

  const float* dx = x;
  if (!be.is_device_addressable(x)) {
    ensure(be, s.dx, static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device_async(s.dx->data(), x, static_cast<uint64_t>(n_embd_) * sizeof(float));
    dx = static_cast<const float*>(s.dx->data());
  }

  float* g = static_cast<float*>(s.gate->data());
  float* h = static_cast<float*>(s.h->data());
  float* d = static_cast<float*>(s.down->data());
  uint32_t* wo = static_cast<uint32_t*>(s.wo->data());
  float* wt = static_cast<float*>(s.wt->data());

  // The shared expert branch shares nothing with the routed chain except the
  // input dx, so on a backend with a second stream it runs beside the route
  // and the routed experts; gated_add is the only join.
  const bool par = be.aux_fork();
  if (par) {
    float* pg = static_cast<float*>(s.par_gate->data());
    float* ph = static_cast<float*>(s.par_h->data());
    if (s.shared_woff) {
      const uint32_t pair_x_off[2] = {};
      be.matvec_group_woff(shexp_gate_type_, s.sg->data(),
                           static_cast<const uint32_t*>(s.shared_woff->data()), dx,
                           pair_x_off, 2, pg, n_ff_shared_, n_embd_);
    } else {
      be.matvec_device(shexp_gate_type_, s.sg->data(), dx, pg, n_ff_shared_, n_embd_);
      be.matvec_device(shexp_up_type_,
                       static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
                       dx, pg + n_ff_shared_, n_ff_shared_, n_embd_);
    }
    be.silu_mul(pg, pg + n_ff_shared_, ph, n_ff_shared_);
    be.matvec_device(shexp_down_type_, s.sd->data(), ph, s.sout->data(), n_embd_, n_ff_shared_);
    be.matvec_device(GGMLType::F32, s.shexp_gate->data(), dx, s.sdot->data(), 1, n_embd_);
    be.aux_return();
  }

  be.route_topk_device(logits, table, table_base, n_expert_, k,
                       static_cast<uint32_t>(gate_bytes_),
                       static_cast<uint32_t>(gate_bytes_ + up_bytes_), wo, wt, 1);

  // Gate rows and up rows share one x, so their offsets are all zero; down
  // reads each expert's own slice of h, which does not depend on the routing.
  uint32_t x_off[2 * kMaxExpertsUsed] = {};
  if (!be.matvec_gate_up_silu(gate_type_, arena, wo, dx, k, h, n_ff_, n_embd_)) {
    be.matvec_group_woff(gate_type_, arena, wo, dx, x_off, 2 * k, g, n_ff_, n_embd_);
    be.silu_mul(g, g + static_cast<size_t>(k) * n_ff_, h, static_cast<uint64_t>(k) * n_ff_);
  }
  for (uint32_t i = 0; i < k; ++i) x_off[i] = i * n_ff_ * sizeof(float);
  be.matvec_group_woff(down_type_, arena, wo + 2 * k, h, x_off, k, d, n_embd_, n_ff_);

  if (par) {
    be.aux_join();
  } else {
    // The shared expert reuses the routed gate and up halves, which the
    // activation above has already consumed.
    float* u = g + static_cast<size_t>(k) * n_ff_;
    if (s.shared_woff) {
      u = g + n_ff_shared_;
      if (!be.matvec_gate_up_silu(shexp_gate_type_, s.sg->data(),
                                  static_cast<const uint32_t*>(s.shared_woff->data()), dx, 1,
                                  h, n_ff_shared_, n_embd_)) {
        const uint32_t pair_x_off[2] = {};
        be.matvec_group_woff(shexp_gate_type_, s.sg->data(),
                             static_cast<const uint32_t*>(s.shared_woff->data()), dx,
                             pair_x_off, 2, g, n_ff_shared_, n_embd_);
        be.silu_mul(g, u, h, n_ff_shared_);
      }
    } else {
      be.matvec_device(shexp_gate_type_, s.sg->data(), dx, g, n_ff_shared_, n_embd_);
      be.matvec_device(shexp_up_type_,
                       static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
                       dx, u, n_ff_shared_, n_embd_);
      be.silu_mul(g, u, h, n_ff_shared_);
    }
    be.matvec_device(shexp_down_type_, s.sd->data(), h, s.sout->data(), n_embd_, n_ff_shared_);
  }
  bool tail_done = false;
  if (!par) {
    tail_done = be.moe_finalize_dot(
        d, wt, k, n_embd_, static_cast<const float*>(s.sout->data()),
        static_cast<float*>(s.out->data()), dx,
        static_cast<const float*>(s.shexp_gate->data()), static_cast<float*>(s.sdot->data()));
    if (!tail_done) {
      be.matvec_device(GGMLType::F32, s.shexp_gate->data(), dx, s.sdot->data(), 1, n_embd_);
    }
  }
  if (!tail_done &&
      !be.moe_finalize(d, wt, k, n_embd_, static_cast<const float*>(s.sout->data()),
                       static_cast<const float*>(s.sdot->data()),
                       static_cast<float*>(s.out->data()))) {
    be.weighted_sum_device(d, wt, k, n_embd_, static_cast<float*>(s.out->data()), 1);
    be.gated_add(static_cast<float*>(s.out->data()), static_cast<const float*>(s.sout->data()),
                 static_cast<const float*>(s.sdot->data()), n_embd_, 1);
  }

  if (out) {
    be.copy_to_host(out, s.out->data(), static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  return static_cast<const float*>(s.out->data());
}

const float* MoeLayer::forward_batch_device(Backend& be, const void* arena,
                                            const uint32_t* table, uint32_t table_base,
                                            const float* x, uint32_t n_tokens,
                                            float* out) const {
  if (gate_type_ != up_type_) return nullptr;
  if (n_tokens == 0 || n_tokens > kMaxBatchTokens) {
    throw std::runtime_error("mixture window must be 1..16 tokens");
  }
  if (!be.is_device_addressable(x)) {
    throw std::runtime_error("mixture window input must be on the device");
  }

  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_shexp(be);
  if (!s.shexp_gate) {
    s.shexp_gate = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device(s.shexp_gate->data(), gate_inp_shexp_,
                      static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  upload_router(be);

  s.batch = n_tokens;
  const uint32_t k = n_expert_used_;
  // Selection-major throughout: a group's members are numbered by selection,
  // so route_topk writes its offsets at s * n_tokens + t and every plane below
  // is [selection][token][...]. That is what lets one group dispatch cover the
  // window and still leave the gate rows and the up rows in two halves.
  const uint64_t sel = static_cast<uint64_t>(n_tokens) * k;
  ensure(be, s.gate, 2 * sel * n_ff_ * sizeof(float));
  ensure(be, s.h, sel * n_ff_ * sizeof(float));
  ensure(be, s.down, sel * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.wo, 3 * sel * sizeof(uint32_t));
  ensure(be, s.wt, sel * sizeof(float));
  ensure(be, s.rlogits, static_cast<uint64_t>(n_tokens) * n_expert_ * sizeof(float));
  ensure(be, s.sh_gate, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_up, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_h, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_dot, static_cast<uint64_t>(n_tokens) * sizeof(float));

  float* g = static_cast<float*>(s.gate->data());
  float* h = static_cast<float*>(s.h->data());
  float* d = static_cast<float*>(s.down->data());
  uint32_t* wo = static_cast<uint32_t*>(s.wo->data());
  float* wt = static_cast<float*>(s.wt->data());

  be.matvec_batch_device_queued(GGMLType::F32, s.gate_inp->data(), x, s.rlogits->data(),
                                n_expert_, n_embd_, n_tokens);
  be.route_topk_device(static_cast<const float*>(s.rlogits->data()), table, table_base,
                       n_expert_, k, static_cast<uint32_t>(gate_bytes_),
                       static_cast<uint32_t>(gate_bytes_ + up_bytes_), wo, wt, n_tokens);

  // 2k members a token: its k gate rows then its k up rows, all reading that
  // token's own x. Member m is selection j = m / n_tokens of token m % n_tokens.
  uint32_t x_off[2 * kMaxExpertsUsed * kMaxBatchTokens];
  for (uint32_t j = 0; j < 2 * k; ++j) {
    for (uint32_t t = 0; t < n_tokens; ++t) x_off[j * n_tokens + t] = t * n_embd_ * sizeof(float);
  }
  be.matvec_group_woff(gate_type_, arena, wo, x, x_off, 2 * k * n_tokens, g, n_ff_, n_embd_);
  be.silu_mul(g, g + static_cast<size_t>(k) * n_tokens * n_ff_, h,
              static_cast<uint64_t>(k) * n_tokens * n_ff_);
  for (uint32_t j = 0; j < k; ++j) {
    for (uint32_t t = 0; t < n_tokens; ++t) {
      x_off[j * n_tokens + t] = (j * n_tokens + t) * n_ff_ * sizeof(float);
    }
  }
  be.matvec_group_woff(down_type_, arena, wo + 2 * static_cast<size_t>(k) * n_tokens, h, x_off,
                       k * n_tokens, d, n_embd_, n_ff_);
  be.weighted_sum_device(d, wt, k, n_embd_, static_cast<float*>(s.out->data()), n_tokens);

  // The shared expert reads the same weights for every token, so each of its
  // four projections is one dispatch over the window rather than one a token.
  float* sg = static_cast<float*>(s.sh_gate->data());
  float* su = static_cast<float*>(s.sh_up->data());
  float* sh = static_cast<float*>(s.sh_h->data());
  be.matvec_batch_device_queued(shexp_gate_type_, s.sg->data(), x, sg, n_ff_shared_, n_embd_,
                                n_tokens);
  be.matvec_batch_device_queued(
      shexp_up_type_, static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
      x, su, n_ff_shared_, n_embd_, n_tokens);
  be.silu_mul(sg, su, sh, static_cast<uint64_t>(n_tokens) * n_ff_shared_);
  be.matvec_batch_device_queued(shexp_down_type_, s.sd->data(), sh, s.sout->data(), n_embd_,
                                n_ff_shared_, n_tokens);
  be.matvec_batch_device_queued(GGMLType::F32, s.shexp_gate->data(), x, s.sh_dot->data(), 1,
                                n_embd_, n_tokens);
  be.gated_add(static_cast<float*>(s.out->data()), static_cast<const float*>(s.sout->data()),
               static_cast<const float*>(s.sh_dot->data()), n_embd_, n_tokens);

  if (out) {
    be.copy_to_host(out, s.out->data(), static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  }
  return static_cast<const float*>(s.out->data());
}

const float* MoeLayer::forward_batch_dedup(Backend& be, const void* arena,
                                         const uint32_t* table, uint32_t table_base,
                                         const float* x, uint32_t n_tokens,
                                         float* out) const {
  if (gate_type_ != up_type_ || n_tokens < 2 || n_tokens > 16 || !be.is_device_addressable(x))
    return nullptr;
  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_shexp(be);
  if (!s.shexp_gate) {
    s.shexp_gate = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device(s.shexp_gate->data(), gate_inp_shexp_,
                      static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  upload_router(be);
  s.batch = n_tokens;
  const uint32_t k = n_expert_used_;
  const uint64_t sel = static_cast<uint64_t>(n_tokens) * k;
  ensure(be, s.gate, 2 * sel * n_ff_ * sizeof(float));
  ensure(be, s.h, sel * n_ff_ * sizeof(float));
  ensure(be, s.down, sel * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.wo, 3 * sel * sizeof(uint32_t));
  ensure(be, s.wt, sel * sizeof(float));
  ensure(be, s.rlogits, static_cast<uint64_t>(n_tokens) * n_expert_ * sizeof(float));
  ensure(be, s.sh_gate, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_up, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_h, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_dot, static_cast<uint64_t>(n_tokens) * sizeof(float));

  float* g = static_cast<float*>(s.gate->data());
  float* h = static_cast<float*>(s.h->data());
  float* d = static_cast<float*>(s.down->data());
  uint32_t* wo = static_cast<uint32_t*>(s.wo->data());
  float* wt = static_cast<float*>(s.wt->data());

  be.matvec_batch_device_queued(GGMLType::F32, s.gate_inp->data(), x, s.rlogits->data(),
                                n_expert_, n_embd_, n_tokens);
  be.route_topk_device(static_cast<const float*>(s.rlogits->data()), table, table_base,
                       n_expert_, k, static_cast<uint32_t>(gate_bytes_),
                       static_cast<uint32_t>(gate_bytes_ + up_bytes_), wo, wt, n_tokens);
  constexpr uint32_t kMaxDedupEntries = 512;
  if (sel > kMaxDedupEntries) return nullptr;
  uint32_t wo_h[3 * kMaxDedupEntries];
  be.copy_to_host_async(wo_h, s.wo->data(), 3 * sel * sizeof(uint32_t));
  be.set_sync_tag("moe dedup route");
  be.synchronize();

  uint32_t member_key[kMaxDedupEntries];
  uint32_t woff_g[kMaxDedupEntries], woff_u[kMaxDedupEntries], woff_d[kMaxDedupEntries];
  uint32_t mcount[kMaxDedupEntries];
  uint32_t eoff[kMaxDedupEntries + 1];
  uint32_t member_of[kMaxDedupEntries];
  uint32_t cursor[kMaxDedupEntries];
  uint32_t xoff_g[kMaxDedupEntries], yoff_g[kMaxDedupEntries], yoff_u[kMaxDedupEntries];
  uint32_t xoff_d[kMaxDedupEntries], yoff_d[kMaxDedupEntries];
  uint32_t U = 0;
  for (uint32_t t = 0; t < n_tokens; ++t) {
    for (uint32_t j = 0; j < k; ++j) {
      const uint32_t slot = j * n_tokens + t;
      const uint32_t key = wo_h[slot];
      uint32_t u = 0;
      while (u < U && member_key[u] != key) ++u;
      if (u == U) {
        member_key[U] = key;
        woff_g[U] = key;
        woff_u[U] = wo_h[(k + j) * n_tokens + t];
        woff_d[U] = wo_h[(2 * k + j) * n_tokens + t];
        mcount[U] = 0;
        ++U;
      }
      member_of[slot] = u;
      ++mcount[u];
    }
  }
  uint32_t acc = 0;
  for (uint32_t u = 0; u < U; ++u) {
    eoff[u] = acc;
    cursor[u] = acc;
    acc += mcount[u];
  }
  eoff[U] = acc;
  for (uint32_t i = 0; i < sel; ++i) {
    const uint32_t u = member_of[i];
    const uint32_t pos = cursor[u]++;
    const uint32_t t = i % n_tokens;
    xoff_g[pos] = t * n_embd_;
    yoff_g[pos] = i * n_ff_;
    yoff_u[pos] = static_cast<uint32_t>(sel) * n_ff_ + i * n_ff_;
    xoff_d[pos] = i * n_ff_;
    yoff_d[pos] = i * n_embd_;
  }
  auto put = [&](std::unique_ptr<Buffer>& b, const uint32_t* v, uint32_t n) {
    ensure(be, b, static_cast<uint64_t>(n) * sizeof(uint32_t));
    be.copy_host_visible(b->data(), v, n * sizeof(uint32_t));
  };
  put(s.dwo_g, woff_g, U); put(s.dwo_u, woff_u, U); put(s.dwo_d, woff_d, U);
  put(s.deoff, eoff, U + 1); put(s.dxg, xoff_g, static_cast<uint32_t>(sel));
  put(s.dyg, yoff_g, static_cast<uint32_t>(sel)); put(s.dyu, yoff_u, static_cast<uint32_t>(sel));
  put(s.dxd, xoff_d, static_cast<uint32_t>(sel)); put(s.dyd, yoff_d, static_cast<uint32_t>(sel));
  const uint32_t E = static_cast<uint32_t>(sel);
  const uint64_t g_bytes = 2 * sel * n_ff_ * sizeof(float);
  const uint64_t h_bytes = sel * n_ff_ * sizeof(float);
  const uint64_t d_bytes = sel * n_embd_ * sizeof(float);
  const uint64_t x_bytes = static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float);
  if (!be.matvec_group_multi(gate_type_, arena, s.dwo_g->data(), s.deoff->data(), x,
                             s.dxg->data(), s.dyg->data(), g, x_bytes, g_bytes, n_ff_, n_embd_, U,
                             E))
    return nullptr;
  if (!be.matvec_group_multi(up_type_, arena, s.dwo_u->data(), s.deoff->data(), x, s.dxg->data(),
                             s.dyu->data(), g, x_bytes, g_bytes, n_ff_, n_embd_, U, E))
    return nullptr;
  be.silu_mul(g, g + static_cast<size_t>(sel) * n_ff_, h, sel * n_ff_);
  if (!be.matvec_group_multi(down_type_, arena, s.dwo_d->data(), s.deoff->data(), h,
                             s.dxd->data(), s.dyd->data(), d, h_bytes, d_bytes, n_embd_, n_ff_, U,
                             E))
    return nullptr;
  be.submit();

  float* sg = static_cast<float*>(s.sh_gate->data());
  float* su = static_cast<float*>(s.sh_up->data());
  float* sh = static_cast<float*>(s.sh_h->data());
  be.matvec_batch_device_queued(shexp_gate_type_, s.sg->data(), x, sg, n_ff_shared_, n_embd_,
                                n_tokens);
  be.matvec_batch_device_queued(shexp_up_type_,
                                static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_, x,
                                su, n_ff_shared_, n_embd_, n_tokens);
  be.silu_mul(sg, su, sh, static_cast<uint64_t>(n_tokens) * n_ff_shared_);
  be.matvec_batch_device_queued(shexp_down_type_, s.sd->data(), sh, s.sout->data(), n_embd_,
                                n_ff_shared_, n_tokens);
  be.matvec_batch_device_queued(GGMLType::F32, s.shexp_gate->data(), x, s.sh_dot->data(), 1,
                                n_embd_, n_tokens);
  float* out_dev = static_cast<float*>(s.out->data());
  if (!be.moe_finalize_batch(d, wt, k, n_embd_, static_cast<const float*>(s.sout->data()),
                             static_cast<const float*>(s.sh_dot->data()), out_dev, n_tokens)) {
    be.weighted_sum_device(d, wt, k, n_embd_, out_dev, n_tokens);
    be.gated_add(out_dev, static_cast<const float*>(s.sout->data()),
                 static_cast<const float*>(s.sh_dot->data()), n_embd_, n_tokens);
  }
  if (out) {
    be.copy_to_host(out, s.out->data(),
                    static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  }
  return static_cast<const float*>(s.out->data());
}

void MoeLayer::forward_batch(Backend& be, const uint32_t* union_ids, const void* const* slots,
                             uint32_t n_union, const ExpertSelection* sels, uint32_t n_tokens,
                             const float* xs, float* outs) const {
  if (n_tokens == 0) return;
  if (n_tokens > kMaxBatchTokens) {
    throw std::runtime_error("forward_batch takes at most 16 tokens");
  }
  if (n_union == 0 || n_union > kMaxExpertsUsed * n_tokens) {
    throw std::runtime_error("union size out of range");
  }

  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_shexp(be);
  s.batch = n_tokens;
  // Every selection gets its own row, so the totals are n_tokens * n_used.
  const uint64_t n_sel = static_cast<uint64_t>(n_tokens) * n_expert_used_;
  ensure(be, s.gate, n_sel * n_ff_ * sizeof(float));
  ensure(be, s.up, n_sel * n_ff_ * sizeof(float));
  ensure(be, s.h, n_sel * n_ff_ * sizeof(float));
  ensure(be, s.down, n_sel * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));

  const void* wslot[kMaxExpertsUsed * kMaxBatchTokens];
  bool stage = false;
  for (uint32_t j = 0; j < n_union; ++j) stage |= !be.is_device_addressable(slots[j]);
  if (stage) {
    ensure(be, s.w, slot_bytes() * n_union);
    uint8_t* wbase = static_cast<uint8_t*>(s.w->data());
    for (uint32_t j = 0; j < n_union; ++j) {
      if (be.is_device_addressable(slots[j])) {
        wslot[j] = slots[j];
      } else {
        be.copy_to_device(wbase + j * slot_bytes(), slots[j], slot_bytes());
        wslot[j] = wbase + j * slot_bytes();
      }
    }
  } else {
    for (uint32_t j = 0; j < n_union; ++j) wslot[j] = slots[j];
  }

  float* g = static_cast<float*>(s.gate->data());
  float* u = static_cast<float*>(s.up->data());
  float* h = static_cast<float*>(s.h->data());
  float* d = static_cast<float*>(s.down->data());

  // One pass per distinct expert: every token that routed to it shares a single
  // read of its weights through the batched matvec. Rows are laid out expert by
  // expert, so a token's eight contributions are gathered on the host below.
  //
  // The reference runs one MUL_MAT_ID over the whole window, and it is the
  // window -- not this group -- that picks the kernel, so the backend is told
  // how wide the window is before the groups start.
  be.set_moe_window(n_tokens);
  std::vector<uint32_t> tok, row_of;
  std::vector<float> wts, xg;
  uint32_t row = 0;
  for (uint32_t j = 0; j < n_union; ++j) {
    tok.clear();
    wts.clear();
    for (uint32_t t = 0; t < n_tokens; ++t) {
      for (uint32_t i = 0; i < sels[t].n; ++i) {
        if (sels[t].ids[i] == union_ids[j]) {
          tok.push_back(t);
          wts.push_back(sels[t].weights[i]);
          break;
        }
      }
    }
    const uint32_t k = static_cast<uint32_t>(tok.size());
    if (k == 0) continue;

    xg.resize(static_cast<size_t>(k) * n_embd_);
    for (uint32_t i = 0; i < k; ++i) {
      std::memcpy(xg.data() + static_cast<size_t>(i) * n_embd_,
                  xs + static_cast<size_t>(tok[i]) * n_embd_, n_embd_ * sizeof(float));
      row_of.push_back(tok[i]);
    }
    const uint8_t* wg = static_cast<const uint8_t*>(wslot[j]);
    be.matvec_batch_queued(gate_type_, wg, xg.data(), g + static_cast<size_t>(row) * n_ff_, n_ff_,
                           n_embd_, k);
    be.matvec_batch_queued(up_type_, wg + gate_bytes_, xg.data(),
                           u + static_cast<size_t>(row) * n_ff_, n_ff_, n_embd_, k);
    row += k;
  }
  be.silu_mul(g, u, h, static_cast<uint64_t>(row) * n_ff_);

  row = 0;
  uint32_t j = 0;
  for (uint32_t jj = 0; jj < n_union; ++jj) {
    uint32_t k = 0;
    for (uint32_t t = 0; t < n_tokens; ++t) {
      for (uint32_t i = 0; i < sels[t].n; ++i) {
        if (sels[t].ids[i] == union_ids[jj]) {
          ++k;
          break;
        }
      }
    }
    if (k == 0) continue;
    const uint8_t* wd = static_cast<const uint8_t*>(wslot[jj]) + gate_bytes_ + up_bytes_;
    be.matvec_batch_device_queued(down_type_, wd, h + static_cast<size_t>(row) * n_ff_,
                                  d + static_cast<size_t>(row) * n_embd_, n_embd_, n_ff_, k);
    row += k;
    ++j;
  }

  std::vector<float> dh(static_cast<size_t>(row) * n_embd_);
  be.copy_to_host(dh.data(), s.down->data(), dh.size() * sizeof(float));
  be.set_moe_window(0);
  std::fill(outs, outs + static_cast<size_t>(n_tokens) * n_embd_, 0.0f);
  // row_of was filled in the same order as the gate/up/down rows.
  {
    size_t r = 0;
    for (uint32_t jj = 0; jj < n_union; ++jj) {
      uint32_t k = 0;
      for (uint32_t t = 0; t < n_tokens; ++t) {
        for (uint32_t i = 0; i < sels[t].n; ++i) {
          if (sels[t].ids[i] == union_ids[jj]) {
            ++k;
            break;
          }
        }
      }
      for (uint32_t i = 0; i < k; ++i, ++r) {
        float* out = outs + static_cast<size_t>(row_of[r]) * n_embd_;
        const float* di = dh.data() + r * n_embd_;
        float w = 0.0f;
        for (uint32_t ii = 0; ii < sels[row_of[r]].n; ++ii) {
          if (sels[row_of[r]].ids[ii] == union_ids[jj]) w = sels[row_of[r]].weights[ii];
        }
        for (uint32_t c = 0; c < n_embd_; ++c) out[c] += w * di[c];
      }
    }
  }

  // The shared expert runs for every token, so it is one batch of n_tokens.
  be.matvec_batch_queued(shexp_gate_type_, s.sg->data(), xs, g, n_ff_shared_, n_embd_, n_tokens);
  be.matvec_batch_queued(
      shexp_up_type_, static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
      xs, u, n_ff_shared_, n_embd_, n_tokens);
  be.silu_mul(g, u, h, static_cast<uint64_t>(n_tokens) * n_ff_shared_);
  be.matvec_batch_device_queued(shexp_down_type_, s.sd->data(), h, s.sout->data(), n_embd_,
                                n_ff_shared_, n_tokens);
  std::vector<float> sdh(static_cast<size_t>(n_tokens) * n_embd_);
  be.copy_to_host(sdh.data(), s.sout->data(), sdh.size() * sizeof(float));
  for (uint32_t t = 0; t < n_tokens; ++t) {
    const float* x = xs + static_cast<size_t>(t) * n_embd_;
    float dot = 0.0f;
    for (uint32_t c = 0; c < n_embd_; ++c) dot += gate_inp_shexp_[c] * x[c];
    const float shared_scale = 1.0f / (1.0f + std::exp(-dot));
    float* out = outs + static_cast<size_t>(t) * n_embd_;
    const float* dt = sdh.data() + static_cast<size_t>(t) * n_embd_;
    for (uint32_t c = 0; c < n_embd_; ++c) out[c] += shared_scale * dt[c];
  }
}

// The window's mixture with the routing done on the host. The router logits, the
// shared expert and the weighted sum keep the arithmetic the per-token path
// gives them; only the three routed projections change, and they change into the
// single MUL_MAT_ID launch llama.cpp builds for a window -- one launch a
// projection instead of n_tokens * n_expert_used n == 1 matvecs, which is a
// different reduction (mmvq's warp-only butterfly over the whole K range, not
// the n == 1 kernel's cross-warp partials).
const float* MoeLayer::forward_batch_host(Backend& be, const ExpertSelection* sels,
                                          const void* const* slots, const float* x,
                                          uint32_t n_tokens, float* out,
                                          const DirectExpertTensors* direct) const {
  // 2..8 is MMVQ_MAX_BATCH_SIZE, where ggml runs mul_mat_vec_q_moe. Past it the
  // MUL_MAT_ID node leaves mmvq: a type with an MMQ instantiation (this model's
  // IQ2_XS down) goes to mul_mat_q, and one without (IQ1_M gate/up) falls
  // through to the sorted per-expert fallback. The backend decides which of
  // those a window takes; this side only has to hand it the window.
  if (!be.has_moe_window()) return nullptr;
  if (n_tokens < 2 || n_tokens > kMaxWindowTokens) return nullptr;
  if (!be.is_device_addressable(x)) return nullptr;
  const uint32_t k = n_expert_used_;
  if (static_cast<uint64_t>(n_tokens) * k > kMaxExpertsUsed * kMaxBatchTokens) return nullptr;
  for (uint32_t t = 0; t < n_tokens; ++t) {
    if (sels[t].n != k) throw std::runtime_error("selection size mismatch");
  }

  Scratch& s = scratch_;
  if (s.be != &be) {
    s = Scratch{};
    s.be = &be;
  }
  upload_shexp(be);
  if (!s.shexp_gate) {
    s.shexp_gate = be.alloc(static_cast<uint64_t>(n_embd_) * sizeof(float));
    be.copy_to_device(s.shexp_gate->data(), gate_inp_shexp_,
                      static_cast<uint64_t>(n_embd_) * sizeof(float));
  }
  s.batch = n_tokens;
  // Selection-major throughout, exactly as forward_batch_device lays it out:
  // member m = slot * n_tokens + token, so a group's members are numbered by
  // selection and the gate rows and the up rows stay in two halves.
  const uint64_t sel = static_cast<uint64_t>(n_tokens) * k;
  ensure(be, s.gate, 2 * sel * n_ff_ * sizeof(float));
  ensure(be, s.h, sel * n_ff_ * sizeof(float));
  ensure(be, s.down, sel * n_embd_ * sizeof(float));
  ensure(be, s.out, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.sout, static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  ensure(be, s.wt, sel * sizeof(float));
  ensure(be, s.sh_gate, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_up, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_h, static_cast<uint64_t>(n_tokens) * n_ff_shared_ * sizeof(float));
  ensure(be, s.sh_dot, static_cast<uint64_t>(n_tokens) * sizeof(float));

  std::vector<uint32_t> member_ids(sel);
  for (uint32_t m = 0; m < sel; ++m) {
    const uint32_t j = m / n_tokens;
    const uint32_t t = m % n_tokens;
    member_ids[m] = sels[t].ids[j];
  }
  const bool use_direct = direct != nullptr && direct->valid();
  std::vector<int64_t> w_off(sel);
  const uint8_t* base = nullptr;
  if (!use_direct) {
    // A slot the backend cannot address is staged one slot_bytes apart, so the
    // kernel's expert stride stays uniform whatever the pool handed us. The bytes
    // are the same either way, so this is invisible to the arithmetic.
    const void* wptr[kMaxExpertsUsed * kMaxBatchTokens];
    bool stage = false;
    for (uint32_t m = 0; m < sel; ++m) {
      const uint32_t j = m / n_tokens;
      const uint32_t t = m % n_tokens;
      wptr[m] = slots[static_cast<size_t>(t) * k + j];
      stage |= !be.is_device_addressable(wptr[m]);
    }
    if (stage) {
      ensure(be, s.w, slot_bytes() * sel);
      uint8_t* wbase = static_cast<uint8_t*>(s.w->data());
      for (uint32_t m = 0; m < sel; ++m) {
        if (be.is_device_addressable(wptr[m])) continue;
        be.copy_to_device(wbase + m * slot_bytes(), wptr[m], slot_bytes());
        wptr[m] = wbase + m * slot_bytes();
      }
    }

    base = static_cast<const uint8_t*>(wptr[0]);
    for (uint32_t m = 1; m < sel; ++m) {
      base = std::min(base, static_cast<const uint8_t*>(wptr[m]));
    }
    for (uint32_t m = 0; m < sel; ++m) {
      w_off[m] = static_cast<int64_t>(static_cast<const uint8_t*>(wptr[m]) - base);
    }
  }

  float* g = static_cast<float*>(s.gate->data());
  float* h = static_cast<float*>(s.h->data());
  float* d = static_cast<float*>(s.down->data());

  // gate and up: llama.cpp reshapes their input to [n_embd][1][n_tokens], so
  // every slot of the window reads its own token's row. down: its input is
  // [n_ff][n_used][n_tokens], so every slot reads its own slice of h.
  auto project = [&](GGMLType type, const void* w, uint64_t expert_bytes, const void* src,
                     uint32_t src1_channels, float* y, uint64_t rows, uint64_t cols) -> bool {
    if (use_direct) {
      for (uint32_t m = 0; m < sel; ++m) {
        w_off[m] = static_cast<int64_t>(member_ids[m]) * static_cast<int64_t>(expert_bytes);
      }
    }
    return be.moe_window_mul_mat_id_sel(type, w, w_off.data(), member_ids.data(), src,
                                        src1_channels, y, rows, cols, k, n_tokens, n_expert_);
  };
  static int dbg_calls = 0;
  const bool dbg_hash = std::getenv("KLLM_TRACE_MOEHASH") && dbg_calls < 6;
  auto dbg_print = [&](const char* tag, const float* buf, size_t n) {
    if (!dbg_hash) return;
    std::vector<float> hv(n);
    be.copy_to_host(hv.data(), buf, n * sizeof(float));
    uint64_t h = 1469598103934665603ull;
    const auto* pp = reinterpret_cast<const uint8_t*>(hv.data());
    for (size_t i = 0; i < n * sizeof(float); ++i) { h ^= pp[i]; h *= 1099511628211ull; }
    std::fprintf(stderr, "MOEHASH %d direct=%d %s %llx first=%.6g %.6g %.6g\n", dbg_calls,
                 (int)use_direct, tag, (unsigned long long)h, hv[0], hv[1], hv[2]);
  };
  if (use_direct) {
    if (!project(gate_type_, direct->gate, gate_bytes_, x, 1, g, n_ff_, n_embd_)) return nullptr;
    dbg_print("gate", g, static_cast<size_t>(sel) * n_ff_);
    if (!project(up_type_, direct->up, up_bytes_, x, 1, g + sel * n_ff_, n_ff_, n_embd_)) {
      return nullptr;
    }
    dbg_print("up", g + sel * n_ff_, static_cast<size_t>(sel) * n_ff_);
    be.silu_mul(g, g + sel * n_ff_, h, sel * n_ff_);
    if (!project(down_type_, direct->down, down_bytes_, h, k, d, n_embd_, n_ff_)) return nullptr;
    dbg_print("down", d, static_cast<size_t>(sel) * n_embd_);
  } else {
    if (!be.moe_window_mul_mat_id_sel(gate_type_, base, w_off.data(), member_ids.data(), x, 1, g,
                                      n_ff_, n_embd_, k, n_tokens, n_expert_)) {
      return nullptr;
    }
    dbg_print("gate", g, static_cast<size_t>(sel) * n_ff_);
    if (!be.moe_window_mul_mat_id_sel(up_type_, base + gate_bytes_, w_off.data(), member_ids.data(),
                                      x, 1, g + sel * n_ff_, n_ff_, n_embd_, k, n_tokens,
                                      n_expert_)) {
      return nullptr;
    }
    dbg_print("up", g + sel * n_ff_, static_cast<size_t>(sel) * n_ff_);
    be.silu_mul(g, g + sel * n_ff_, h, sel * n_ff_);
    if (!be.moe_window_mul_mat_id_sel(down_type_, base + gate_bytes_ + up_bytes_, w_off.data(),
                                      member_ids.data(), h, k, d, n_embd_, n_ff_, k, n_tokens,
                                      n_expert_)) {
      return nullptr;
    }
    dbg_print("down", d, static_cast<size_t>(sel) * n_embd_);
  }
  if (dbg_hash) ++dbg_calls;

  // The weights go to the device selection-major (slot * n_tokens + token), which
  // is the layout weighted_sum_device folds in: slot 0 of every token first, so
  // the accumulation order is the canonical routing order the per-token path
  // reaches through reduce_order.
  std::vector<float> wt(sel);
  for (uint32_t j = 0; j < k; ++j) {
    for (uint32_t t = 0; t < n_tokens; ++t) wt[j * n_tokens + t] = sels[t].weights[j];
  }
  be.copy_to_device_async(s.wt->data(), wt.data(), sel * sizeof(float));
  be.weighted_sum_device(d, static_cast<const float*>(s.wt->data()), k, n_embd_,
                         static_cast<float*>(s.out->data()), n_tokens);

  // The shared expert is a plain MUL_MAT per projection, and llama.cpp builds
  // it with the whole window as src1: n_tokens columns, not n_tokens calls with
  // one column. Which kernel that lands on is the window width's decision, not
  // the per-token one -- Q8_0 [512, 2048] is mul_mat_q_few up to 24 columns and
  // mul_mat_q at 30, Q8_0 [2048, 512] is mul_mat_vec_q up to 8 and mul_mat_q
  // above -- so the window has to hand the backend all n_tokens columns at once
  // and let it pick, exactly as forward_batch_device() does.
  //
  // The gate's dot product stays a one-row matvec per token: it is an F32
  // [1, n_embd] weight, a shape the window's dense dispatch does not own.
  float* sg = static_cast<float*>(s.sh_gate->data());
  float* su = static_cast<float*>(s.sh_up->data());
  float* sh = static_cast<float*>(s.sh_h->data());
  float* sout = static_cast<float*>(s.sout->data());
  float* sdot = static_cast<float*>(s.sh_dot->data());
  be.matvec_batch_device_queued(shexp_gate_type_, s.sg->data(), x, sg, n_ff_shared_, n_embd_,
                                n_tokens);
  be.matvec_batch_device_queued(
      shexp_up_type_, static_cast<const uint8_t*>(s.sg->data()) + shexp_gate_bytes_,
      x, su, n_ff_shared_, n_embd_, n_tokens);
  be.silu_mul(sg, su, sh, static_cast<uint64_t>(n_tokens) * n_ff_shared_);
  be.matvec_batch_device_queued(shexp_down_type_, s.sd->data(), sh, sout, n_embd_, n_ff_shared_,
                                n_tokens);
  be.matvec_batch_device_queued(GGMLType::F32, s.shexp_gate->data(), x, sdot, 1, n_embd_,
                                n_tokens);
  be.gated_add(static_cast<float*>(s.out->data()), sout, sdot, n_embd_, n_tokens);
  if (out) {
    be.copy_to_host(out, s.out->data(),
                    static_cast<uint64_t>(n_tokens) * n_embd_ * sizeof(float));
  }
  return static_cast<const float*>(s.out->data());
}

}  // namespace kllm
