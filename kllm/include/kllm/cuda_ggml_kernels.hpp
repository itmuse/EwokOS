#pragma once
// The ggml CUDA kernels kllm runs verbatim for the prompt window: llama.cpp's MMQ
// (mul_mat_q) for the quantized weights, and its cuBLAS fallbacks for the F32 /
// BF16 / IQ1_M weights that MMQ does not cover.
//
// These are the kernels ggml picks when a 34-token prompt is ONE ubatch, which
// is what makes the reference trajectory what it is. The n == 1 decode path
// keeps using kllm's own mmvq port and never comes through here.

#include <cstdint>

namespace kllm {

// ggml_type ids, as in src/backend/cuda/ggml/ggml.h.
bool cuda_mmq_supported(int ggml_type);

// y[t][i] = sum_k W[i][k] * x[t][k] with W a [rows = ne01][cols = ne00]
// quantized matrix in ggml row layout. x is [ne11][ne00] F32 with a row stride
// of s11 floats, y is [ne11][ne01] F32 with a row stride of s1 floats. Both
// pointers are device pointers and `stream` is a cudaStream_t passed as void*.
void cuda_mmq_mul_mat(const void* w, int ggml_type, const void* x, int64_t s11,
                      float* dst, int64_t s1, int64_t ne00, int64_t ne01, int64_t ne11,
                      void* stream);

// The MUL_MAT_ID shape of a MoE layer: W is [ne00, ne01, ne02] experts, x is
// [n_tokens][ne00] broadcast across experts, ids is [n_tokens][n_used] expert
// indices with a row stride of ids_stride, and dst is
// [n_tokens][n_used][ne01] with strides s2 (per slot) and s1 (per row).
void cuda_mmq_mul_mat_id(const void* w, int ggml_type, const void* x, int64_t stride_token,
                         const int32_t* ids, int64_t ids_stride, float* dst, int64_t s1,
                         int64_t s2, int64_t ne00, int64_t ne01, int64_t ne02, int64_t n_tokens,
                         int64_t n_used, void* stream);

// ---------------------------------------------------------------------------
// Few-row MMQ (ggml_cuda_mul_mat_q_few): what ggml picks for a MUL_MAT whose
// src1 has 2..24 columns and whose weight type has a few-row decoder. The
// 4-token window of the reference's second forward is exactly that shape for
// the K-quant weights, so this is what makes that window match.
// ---------------------------------------------------------------------------

// True when ggml_cuda_should_use_mmq_few() would route this shape to
// mul_mat_q_few. The pointers are only read for ggml_cuda_is_aligned(), so pass
// the ones the real call will use.
bool cuda_mmq_few_should_use(int ggml_type, const void* w, const void* x, int64_t ne00,
                             int64_t ne01, int64_t ne11);

// Same layout as cuda_mmq_mul_mat, with contiguous src1 rows (s11 == ne00) and
// contiguous dst rows (s1 == ne01). Call only when cuda_mmq_few_should_use()
// said yes.
void cuda_mmq_few_mul_mat(const void* w, int ggml_type, const void* x, float* dst, int64_t ne00,
                          int64_t ne01, int64_t ne11, void* stream);

// The MUL_MAT_ID counterpart: W is [ne00, ne01, ne02] experts, x is
// [n_tokens][ne00] with a row stride of stride_token floats, ids is
// [n_tokens][n_used] with a row stride of ids_stride, dst is
// [n_tokens][n_used][ne01] contiguous.
void cuda_mmq_few_mul_mat_id(const void* w, int ggml_type, const void* x, int64_t stride_token,
                             const int32_t* ids, int64_t ids_stride, float* dst, int64_t ne00,
                             int64_t ne01, int64_t ne02, int64_t n_tokens, int64_t n_used,
                             void* stream);

// Same, with the per-expert stride of W given in bytes (nb02). kllm's expert
// pool interleaves [gate | up | down] inside one slot, so a projection's
// experts sit slot_bytes apart rather than ne01 rows apart; the kernel only
// reads nb02 as "bytes between consecutive experts", so this is what lets the
// pool layout be used without copying the weights.
//
// src1_ne11 / src1_stride_col / src1_stride_channel (floats) describe src1,
// which is [ne00][1][n_tokens] for gate / up (every slot reads the token's own
// row) and [ne00][n_used][n_tokens] for down (every slot reads its own h slice).
// dst_stride_slot / dst_stride_token (floats) are the dst strides: ggml's dst
// is [slot][token][row] with ne01 per slot, kllm's group buffer is member-major
// (member = slot*n_tokens + token), so they have to be swapped to write in
// place.
void cuda_mmq_few_mul_mat_id_strided(const void* w, int ggml_type, const void* x, int64_t ne00,
                                     int64_t ne01, int64_t ne02, int64_t nb02,
                                     int64_t src1_ne11, int64_t src1_stride_col,
                                     int64_t src1_stride_channel, const int32_t* ids,
                                     int64_t ids_stride, float* dst, int64_t dst_stride_slot,
                                     int64_t dst_stride_token, int64_t n_tokens, int64_t n_used,
                                     void* stream);

// True when ggml_cuda_should_use_mmq_few() would route this MUL_MAT_ID (ids !=
// nullptr) to mul_mat_q_few.
bool cuda_mmq_few_should_use_id(int ggml_type, const void* w, const void* x, int64_t ne00,
                                int64_t ne01, int64_t ne02, int64_t nb02, int64_t stride_token,
                                const int32_t* ids, int64_t ids_stride, int64_t n_tokens,
                                int64_t n_used);

// The same predicate for the general shape above.
bool cuda_mmq_few_should_use_id_strided(int ggml_type, const void* w, const void* x, int64_t ne00,
                                        int64_t ne01, int64_t ne02, int64_t nb02,
                                        int64_t src1_ne11, int64_t src1_stride_col,
                                        int64_t src1_stride_channel, const int32_t* ids,
                                        int64_t ids_stride, int64_t n_tokens, int64_t n_used);

// Whether ggml would run a window of n_tokens of this shape through
// mul_mat_q_few at all. The caller has one expert's weights and one group of
// tokens rather than the window's ids, and the predicate never reads them.
bool cuda_mmq_few_window_uses_few(int ggml_type, const void* w, const void* x, int64_t ne00,
                                  int64_t ne01, int64_t n_tokens);

// One (expert, token) pair of a MoE window through mmvq.cu's mul_mat_vec_q_moe
// geometry (one warp per column, two src0 rows per block, the whole K range in
// that warp, warp-only reduction). This is what ggml runs for a MUL_MAT_ID with
// 2..8 tokens whose type has no few-row decoder; x is one token row [ne00] F32
// on the device, dst receives [ne01] floats. Returns false for a type the port
// has no MoE-geometry kernel for.
bool cuda_mmvq_moe_matvec(const void* w, int ggml_type, const void* x, float* dst, int64_t ne00,
                          int64_t ne01, void* stream);

// The whole window in ONE mul_mat_vec_q_moe launch: what ggml runs for a
// MUL_MAT_ID whose window is 2..8 tokens wide and whose type has no few-row
// decoder (IQ1_M gate/up, IQ2_XS down). x is member-major
// [n_used*n_tokens][ne00] and dst is member-major [n_used*n_tokens][ne01] with
// member = slot*n_tokens + token; ids is ggml's [n_used][n_tokens] with a row
// stride of n_used and nb02 is the byte distance between consecutive experts.
// Returns false for a type the port has no MoE-id kernel for.
bool cuda_mmvq_moe_mul_mat_id(const void* w, int ggml_type, const void* x, const int32_t* ids,
                              float* dst, int64_t ne00, int64_t ne01, int64_t nb02,
                              int64_t n_tokens, int64_t n_used, void* stream);

// The same single launch for a projection whose src1 is broadcast across the
// experts, which is the shape llama.cpp builds for the gate/up projections:
// src1 is [ne00][1][n_tokens], so every slot of the window reads its own token's
// row and only n_tokens rows are quantised. x is [n_tokens][ne00] token-major,
// dst is member-major [n_used*n_tokens][ne01] with member = slot*n_tokens +
// token, and ids is ggml's [n_used][n_tokens] with a row stride of n_used.
// Returns false for a type the port has no MoE-id kernel for.
bool cuda_mmvq_moe_mul_mat_id_bcast(const void* w, int ggml_type, const void* x,
                                    const int32_t* ids, float* dst, int64_t ne00, int64_t ne01,
                                    int64_t nb02, int64_t n_tokens, int64_t n_used, void* stream);

// The n == 1 mmvq geometry over n columns, which is what kllm's dense window
// path runs for a shape ggml sends to mmvq. x is [n][ne00] and dst [n][ne01],
// both contiguous and on the device. Returns false for a type the port has no
// kernel for.
bool cuda_mmvq_batch_matvec(const void* w, int ggml_type, const void* x, float* dst, int64_t ne00,
                            int64_t ne01, int64_t n, void* stream);

// ---------------------------------------------------------------------------
// The cuBLAS fallback (ggml_cuda_mul_mat_cublas), for the weights MMQ does not
// cover: F32 (router gate), BF16 (attn_k, indexer, ssm_beta_alpha, ple_*,
// output_hc_*, token_embd) and IQ1_M (dequantized to the compute type first).
// ---------------------------------------------------------------------------
// The ggml_type ggml_cuda_mul_mat_cublas would compute in for this src0 type and
// ne11: GGML_TYPE_F32, GGML_TYPE_BF16 or GGML_TYPE_F16.
int cuda_cublas_compute_type(int ggml_type, int64_t ne11);

// Same layout as cuda_mmq_mul_mat: W is [ne01][ne00] in ggml row layout (any
// type), x is [ne11][ne00] F32 with a row stride of s11 floats, dst is
// [ne11][ne01] F32 with a row stride of s1 floats.
void cuda_cublas_mul_mat(const void* w, int ggml_type, const void* x, int64_t s11,
                         float* dst, int64_t s1, int64_t ne00, int64_t ne01, int64_t ne11,
                         void* stream);

// ---------------------------------------------------------------------------
// flash-attn, DENSE ncols2 == 1 instances.
//
// Measured on GB10 (sm_121, llama.cpp a274a39, real ggml graph + ggml_backend_cuda
// + nsys) with the model's shapes (DKQ = DV = 256, n_head = 16, n_head_kv = 2,
// F16 K/V, F16 mask [n_kv][n_q]): a 34-token prompt that is ONE ubatch does NOT
// reach the sparse ncols1 = 1 / ncols2 = 8 instances. ggml picks
//     n_q = 34, n_kv = 34/35/64 -> flash_attn_ext_f16<256, 256, 64, 1, dense>
//     n_q = 32                  -> flash_attn_ext_f16<256, 256, 32, 1, dense>
//     n_q = 16                  -> flash_attn_ext_f16<256, 256, 16, 1, dense>
//     n_q <= 8                  -> flash_attn_ext_f16<256, 256,  8, 1, dense>
// because ggml_cuda_flash_attn_ext_mma_f16_get_ncols2 requires n_kv % 256 == 0
// for the GQA-packed tile, and FATTN_KQ_STRIDE is 256.
//
// Implemented in src/backend/cuda/fattn_port.cuh (namespace fa_port).
// ---------------------------------------------------------------------------

// Number of float2 the stream-k fixup scratch needs for this shape; 0 means no
// fixup is launched and dst_meta may be nullptr.
size_t cuda_fattn_mma_f16_dense_scratch(int n_q, int n_kv, int n_head, int n_head_kv,
                                        int head_dim);

// q    : [head_dim][n_q ][n_head   ] F32, contiguous
// k    : [head_dim][n_kv][n_head_kv] F16, contiguous
// v    : [head_dim][n_kv][n_head_kv] F16, contiguous
// mask : [n_kv][n_q] F16, contiguous
// dst  : [head_dim][n_head][n_q] F32 -- ggml_flash_attn_ext's permuted layout,
//        element (q, head, d) at dst[(q*n_head + head)*head_dim + d]
// dst_meta: at least cuda_fattn_mma_f16_dense_scratch(...) float2 values, or
//           nullptr to let the call allocate and free a temporary (which
//           synchronizes `stream` before the free).
// stream  : cudaStream_t passed as void*. Everything is enqueued on it.
// Returns false when the shape is outside the supported set (head_dim != 256,
// n_head % n_head_kv != 0, or n_q >= 1024).
bool cuda_fattn_mma_f16_dense(const void* q, const void* k, const void* v, const void* mask,
                              float* dst, int n_q, int n_kv, int n_head, int n_head_kv,
                              int head_dim, float scale, void* dst_meta, void* stream);

// ---------------------------------------------------------------------------
// flash-attn, DENSE ncols2 == 8 instances -- the ones the reference's real
// forward sequence reaches.
//
// llama_kv_cache::get_n_kv pads the used cell count up to a multiple of 256
// (and never below 256), so with a mask present, max_bias == 0 and
// gqa_ratio = 16/2 = 8, ggml_cuda_flash_attn_ext_mma_f16_get_ncols2 returns 8
// for every forward and ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1 picks
//     n_q == 1 -> flash_attn_ext_f16<256, 256, 1, 8, dense>
//     n_q == 2 -> flash_attn_ext_f16<256, 256, 2, 8, dense>
//     n_q <= 4 -> flash_attn_ext_f16<256, 256, 4, 8, dense>
//     n_q >  4 -> flash_attn_ext_f16<256, 256, 8, 8, dense>
// The sparse branch in front of that is rejected because K->ne[1] == 256 is
// below max(4096, 2*n_gather).
//
// nstages becomes 2 (cp.async, ncols2 >= 2), which turns on the multi-stage
// K/V pipeline and the K/V block rotation inside the kernel.
// ---------------------------------------------------------------------------

// Number of float2 the stream-k fixup scratch needs for this shape; 0 means no
// fixup is launched and dst_meta may be nullptr.
size_t cuda_fattn_mma_f16_dense_gqa8_scratch(int n_q, int n_kv, int n_head, int n_head_kv,
                                             int head_dim);

// time_major selects F16 [cell][head][dim]; n_kv is 256-aligned and GQA is 8.
bool cuda_fattn_mma_f16_dense_gqa8(const void* q, const void* k, const void* v, const void* mask,
                                   float* dst, int n_q, int n_kv, int n_head, int n_head_kv,
                                   int head_dim, float scale, void* dst_meta, void* stream,
                                   bool time_major);

// ---------------------------------------------------------------------------
// A MoE window wider than MMVQ_MAX_BATCH_SIZE (8) tokens.
// ---------------------------------------------------------------------------

// The MUL_MAT_ID of a MoE window whose src1 is not the broadcast shape: src1 is
// [ne00][ne11][n_tokens] with s11 = nb11/sizeof(float) and s12 = nb12/sizeof(float),
// which is what llama.cpp feeds the down projection ([ne00][n_used][n_tokens],
// every slot with its own row). Everything else matches cuda_mmq_mul_mat_id.
void cuda_mmq_mul_mat_id_ex(const void* w, int ggml_type, const void* x, int64_t s11, int64_t s12,
                            int64_t ne11, const int32_t* ids, int64_t ids_stride, float* dst,
                            int64_t s1, int64_t s2, int64_t ne00, int64_t ne01, int64_t ne02,
                            int64_t n_tokens, int64_t n_used, void* stream);

// The whole window's MUL_MAT_ID the way ggml runs it once the window is wider
// than 8 tokens, which is the point where mul_mat_vec_q_moe stops being asked:
//
//   * a weight type with a mul_mat_q instantiation (this model's IQ2_XS down)
//     becomes ONE mul_mat_q launch over the window;
//   * any other quantized type (IQ1_M gate/up) falls through to the sorted
//     per-expert fallback, which regroups the members by expert and runs the
//     dense kernel ggml picks for that expert's column count -- mul_mat_vec_q
//     up to 8 columns, cuBLAS above.
//
// `w_off` holds one byte offset per member, member m = slot * n_tokens + token,
// from `w` to that member's expert matrix. `member_ids` is the router's expert
// id per member in the same order (nullptr falls back to ids recovered from
// `w_off`). src1 is
// [cols][src1_channels][n_tokens] in ggml's own layout and dst is member-major
// [n_used * n_tokens][rows]. `n_expert` is src0's expert count, which mmq(id)
// needs for its J_best search and its tile count. Returns false when the shape
// is one this port does not carry.
bool cuda_moe_window_mul_mat_id(int ggml_type, const void* w, const int64_t* w_off,
                                const uint32_t* member_ids, const void* x, int src1_channels,
                                float* dst, int64_t rows, int64_t cols, int n_used, int n_tokens,
                                int n_expert, void* stream);

}  // namespace kllm
