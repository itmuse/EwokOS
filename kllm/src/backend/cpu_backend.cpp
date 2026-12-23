#include <cstdlib>
#include <cstring>
#include <string>
#include <new>
#include <cmath>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cstdio>
#if defined(__ewokos__)
#include <ewoksys/dma.h>
#endif
#if defined(__ewokos__) && defined(KLLM_MUSA)
#include <ewoksys/sys.h>
extern "C" {
#include <bsp/bsp_gpu.h>
}
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "kllm/backend.hpp"
#include "kllm/ops.hpp"
#include "kllm/quant.hpp"

namespace kllm {

namespace {

#if defined(__ewokos__) && defined(KLLM_MUSA)
struct MusaArgs {
  uint64_t w;
  uint64_t xq;
  uint64_t y;
  uint64_t x;
  uint32_t op;
  uint32_t rows;
  uint32_t cols;
  uint32_t split;
};

struct MusaBuf {
  uintptr_t cpu;
  uint32_t size;
  uint64_t gpu;
  uint32_t wrows;
  uint32_t wcols;
  uint16_t wtype;
  uint8_t packed;
};

static bool g_musa_mode = false;
static bool g_musa_ready = false;
static uint8_t* g_musa_args_bo = nullptr;
static uint64_t g_musa_next_va = 0x2000000000ULL;
static uint8_t* g_musa_xq_cpu = nullptr;
static uint64_t g_musa_xq_gpu = 0;
static MusaBuf g_musa_bufs[512];
static int g_musa_buf_count = 0;

static bool musa_register(void* p, uint32_t size) {
  if (!g_musa_ready || p == nullptr || size == 0) return false;
  if (g_musa_buf_count >= (int)(sizeof(g_musa_bufs) / sizeof(g_musa_bufs[0])))
    return false;
  uint64_t pa = dma_phy_addr((ewokos_addr_t)(uintptr_t)p);
  if (pa == 0) return false;
  uint64_t gva = (g_musa_next_va + 4095ull) & ~4095ull;
  if (bsp_gpu_map_phys(gva, pa, size) != 0) return false;
  MusaBuf& b = g_musa_bufs[g_musa_buf_count++];
  b.cpu = (uintptr_t)p;
  b.size = size;
  b.gpu = gva;
  b.wrows = b.wcols = 0;
  b.wtype = 0;
  b.packed = 0;
  g_musa_next_va = gva + size;
  return true;
}

static void musa_unregister(void* p) {
  uintptr_t a = (uintptr_t)p;
  for (int i = 0; i < g_musa_buf_count; ++i) {
    if (g_musa_bufs[i].cpu == a) {
      g_musa_bufs[i] = g_musa_bufs[g_musa_buf_count - 1];
      g_musa_buf_count--;
      return;
    }
  }
}

static MusaBuf* musa_find_buf(const void* p) {
  uintptr_t a = (uintptr_t)p;
  for (int i = 0; i < g_musa_buf_count; ++i)
    if (g_musa_bufs[i].cpu == a) return &g_musa_bufs[i];
  return nullptr;
}

static bool musa_lookup(const void* p, uint64_t need, uint64_t* gpu) {
  uintptr_t a = (uintptr_t)p;
  for (int i = 0; i < g_musa_buf_count; ++i) {
    const MusaBuf& b = g_musa_bufs[i];
    if (a < b.cpu || a - b.cpu > b.size) continue;
    uint64_t off = (uint64_t)(a - b.cpu);
    if (need <= (uint64_t)b.size - off) {
      *gpu = b.gpu + off;
      return true;
    }
  }
  return false;
}

static void musa_cache_op_range(const void* p, size_t bytes, int op) {
  const uint8_t* q = (const uint8_t*)p;
  while (bytes > 0) {
    uint32_t c = bytes > (8u << 20) ? (8u << 20) : (uint32_t)bytes;
    sys_cache_op((void*)q, c, op);
    q += c;
    bytes -= c;
  }
}

static float musa_h2f(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t man = h & 0x3ffu;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      int e = -1;
      uint32_t m = man;
      do { ++e; m <<= 1; } while ((m & 0x400u) == 0);
      bits = sign | ((uint32_t)(127 - 15 - e) << 23) | ((m & 0x3ffu) << 13);
    }
  } else if (exp == 0x1f) {
    bits = sign | 0x7f800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  uint32_t u = bits;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

static bool musa_packable(GGMLType type, uint64_t rows, uint64_t cols) {
  if (type != GGMLType::Q4_K && type != GGMLType::Q6_K) return false;
  if (rows == 0 || cols == 0 || (cols % 256ULL) != 0) return false;
  return (cols / 256ULL) <= 32ULL;
}

static size_t musa_weight_storage_bytes(GGMLType type, uint64_t rows, uint64_t cols,
                                        size_t logical) {
  if (!g_musa_mode || !musa_packable(type, rows, cols)) return logical;
  const uint64_t groups = (rows + 127ULL) / 128ULL;
  const uint64_t nb = cols / 256ULL;
  const uint64_t bytes = groups * 128ULL * nb * (type == GGMLType::Q4_K ? 192ULL : 288ULL);
  return bytes > logical ? (size_t)bytes : logical;
}

static void musa_unpack_q6_bytes(const uint8_t* blk, uint8_t* qlin) {
  const uint8_t* ql = blk;
  const uint8_t* qh = blk + 128;
  for (uint32_t n0 = 0; n0 < 256; n0 += 128) {
    for (int l = 0; l < 32; ++l) {
      qlin[n0 + l]      = (uint8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4));
      qlin[n0 + l + 32] = (uint8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4));
      qlin[n0 + l + 64] = (uint8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4));
      qlin[n0 + l + 96] = (uint8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4));
    }
    ql += 64;
    qh += 32;
  }
}

static void musa_prepare_weight(void* data, GGMLType type, uint64_t rows, uint64_t cols,
                                size_t logical) {
  if (!g_musa_mode || !g_musa_ready || !musa_packable(type, rows, cols)) return;
  MusaBuf* b = musa_find_buf(data);
  if (b == nullptr) return;
  const uint64_t nb = cols / 256ULL;
  const uint64_t groups = (rows + 127ULL) / 128ULL;
  const bool q4 = (type == GGMLType::Q4_K);
  const size_t module = q4 ? 144u : 210u;
  const size_t tmp_bytes = (size_t)(128ULL * nb * module);
  uint8_t* tmp = (uint8_t*)std::malloc(tmp_bytes);
  if (tmp == nullptr) return;
  uint8_t* base = (uint8_t*)data;
  for (int64_t gi = (int64_t)groups - 1; gi >= 0; --gi) {
    const uint64_t r0 = (uint64_t)gi * 128ULL;
    const uint64_t nr = rows - r0 < 128ULL ? rows - r0 : 128ULL;
    const uint8_t* src = base + r0 * nb * module;
    std::memcpy(tmp, src, (size_t)(nr * nb * module));
    const uint64_t g = (uint64_t)gi;
    if (q4) {
      uint8_t* gdst = base + g * 128ULL * nb * 192ULL;
      if (nr < 128ULL) std::memset(gdst, 0, (size_t)(128ULL * nb * 192ULL));
      for (uint64_t r = 0; r < nr; ++r) {
        const uint8_t* rowp = tmp + r * nb * 144ULL;
        for (uint64_t bi = 0; bi < nb; ++bi) {
          const uint8_t* blk = rowp + bi * 144ULL;
          const float d = musa_h2f((uint16_t)(blk[0] | (blk[1] << 8)));
          const float dm = musa_h2f((uint16_t)(blk[2] | (blk[3] << 8)));
          uint8_t sc[8], mn[8];
          for (int j = 0; j < 8; ++j) {
            const uint8_t* qp = blk + 4;
            if (j < 4) {
              sc[j] = qp[j] & 63u;
              mn[j] = qp[j + 4] & 63u;
            } else {
              sc[j] = (uint8_t)((qp[j + 4] & 0xFu) | ((qp[j - 4] >> 6) << 4));
              mn[j] = (uint8_t)((qp[j + 4] >> 4) | ((qp[j] >> 6) << 4));
            }
          }
          uint8_t* db = gdst + bi * 12ULL * 2048ULL + r * 16ULL;
          for (int p = 0; p < 4; ++p) {
            float hdr[4] = {d * (float)sc[2 * p], d * (float)sc[2 * p + 1],
                            dm * (float)mn[2 * p], dm * (float)mn[2 * p + 1]};
            std::memcpy(db + (uint64_t)(3 * p) * 2048ULL, hdr, 16);
            std::memcpy(db + (uint64_t)(3 * p + 1) * 2048ULL, blk + 16 + p * 32, 16);
            std::memcpy(db + (uint64_t)(3 * p + 2) * 2048ULL, blk + 32 + p * 32, 16);
          }
        }
      }
    } else {
      uint8_t* gdst = base + g * 128ULL * nb * 288ULL;
      if (nr < 128ULL) std::memset(gdst, 0, (size_t)(128ULL * nb * 288ULL));
      uint8_t qlin[256];
      for (uint64_t r = 0; r < nr; ++r) {
        const uint8_t* rowp = tmp + r * nb * 210ULL;
        for (uint64_t bi = 0; bi < nb; ++bi) {
          const uint8_t* blk = rowp + bi * 210ULL;
          musa_unpack_q6_bytes(blk, qlin);
          for (int i = 0; i < 256; ++i)
            qlin[i] = (uint8_t)(int8_t)((int)qlin[i] - 32);
          uint8_t dchunk[16];
          std::memset(dchunk, 0, 16);
          std::memcpy(dchunk, blk + 208, 2);
          uint8_t* db = gdst + bi * 18ULL * 2048ULL + r * 16ULL;
          std::memcpy(db, blk + 192, 16);
          std::memcpy(db + 2048ULL, dchunk, 16);
          for (int j = 0; j < 16; ++j)
            std::memcpy(db + (uint64_t)(2 + j) * 2048ULL, qlin + j * 16, 16);
        }
      }
    }
  }
  std::free(tmp);
  b->packed = 1;
  b->wtype = (uint16_t)(q4 ? 1 : 2);
  b->wrows = (uint32_t)rows;
  b->wcols = (uint32_t)cols;
  const uint64_t storage = musa_weight_storage_bytes(type, rows, cols, logical);
  musa_cache_op_range(base, (size_t)storage, SYS_CACHE_OP_CLEAN);
}

static bool musa_weight_packed(const void* w) {
  MusaBuf* b = musa_find_buf(w);
  return b != nullptr && b->packed != 0;
}

static bool musa_unpack_weight_row(GGMLType type, const void* packed, uint32_t row,
                                   float* out, uint32_t k) {
  if (!g_musa_ready || packed == nullptr || out == nullptr) return false;
  MusaBuf* b = musa_find_buf(packed);
  if (b == nullptr || !b->packed || row >= b->wrows || k != b->wcols) return false;
  const uint16_t wt = (type == GGMLType::Q4_K) ? 1u : (type == GGMLType::Q6_K ? 2u : 0u);
  if (wt == 0 || b->wtype != wt) return false;
  const uint32_t nb = k / 256u;
  const uint32_t g = row / 128u;
  const uint32_t lane = row % 128u;
  const uint8_t* base = (const uint8_t*)packed;
  if (wt == 1u) {
    for (uint32_t bi = 0; bi < nb; ++bi) {
      const uint8_t* db = base + ((uint64_t)g * nb + bi) * 12ULL * 2048ULL + lane * 16ULL;
      float* orow = out + (uint64_t)bi * 256ULL;
      for (int p = 0; p < 4; ++p) {
        const float* hdr = (const float*)(db + (uint64_t)(3 * p) * 2048ULL);
        const float a0 = hdr[0], a1 = hdr[1], c0 = hdr[2], c1 = hdr[3];
        for (int half = 0; half < 2; ++half) {
          const uint8_t* qb = db + (uint64_t)(3 * p + 1 + half) * 2048ULL;
          for (int i = 0; i < 16; ++i) {
            const int lo = qb[i] & 0xFu;
            const int hi = qb[i] >> 4;
            const int pos = half * 16 + i;
            orow[(2 * p) * 32 + pos] = a0 * (float)lo - c0;
            orow[(2 * p + 1) * 32 + pos] = a1 * (float)hi - c1;
          }
        }
      }
    }
    return true;
  }
  for (uint32_t bi = 0; bi < nb; ++bi) {
    const uint8_t* db = base + ((uint64_t)g * nb + bi) * 18ULL * 2048ULL + lane * 16ULL;
    const int8_t* sc = (const int8_t*)db;
    const uint16_t dh = (uint16_t)(db[2048] | (db[2049] << 8));
    const float d = musa_h2f(dh);
    float* orow = out + (uint64_t)bi * 256ULL;
    for (int j = 0; j < 16; ++j) {
      const float a = d * (float)sc[j];
      const int8_t* qb = (const int8_t*)(db + (uint64_t)(2 + j) * 2048ULL);
      for (int l = 0; l < 16; ++l)
        orow[j * 16 + l] = a * (float)qb[l];
    }
  }
  return true;
}

static bool musa_init(void) {
  int r = bsp_gpu_init("/etc/firmware/mthreads/mtfw-gen2_1.bin");
  if (r != 0) {
    std::fprintf(stderr, "kllm musa: gpu init failed %d\n", r);
    return false;
  }
  r = bsp_gpu_bundle_load("/etc/firmware/mthreads/kllm_musa", 0);
  if (r != 0) {
    std::fprintf(stderr, "kllm musa: bundle load failed %d\n", r);
    return false;
  }
  g_musa_args_bo = (uint8_t*)bsp_gpu_bundle_bo(0x107445000ULL);
  if (g_musa_args_bo == nullptr) {
    std::fprintf(stderr, "kllm musa: args BO missing\n");
    return false;
  }
  ewokos_addr_t xq = dma_alloc_cached(65536u);
  if (xq == 0) {
    std::fprintf(stderr, "kllm musa: xq alloc failed\n");
    return false;
  }
  uint64_t xq_pa = dma_phy_addr(xq);
  uint64_t xq_gpu = (g_musa_next_va + 4095ull) & ~4095ull;
  if (xq_pa == 0 || bsp_gpu_map_phys(xq_gpu, xq_pa, 65536u) != 0) {
    dma_free(xq);
    std::fprintf(stderr, "kllm musa: xq map failed\n");
    return false;
  }
  g_musa_xq_cpu = (uint8_t*)(uintptr_t)xq;
  g_musa_xq_gpu = xq_gpu;
  g_musa_next_va = xq_gpu + 65536ull;
  g_musa_ready = true;
  return true;
}

static bool musa_matvec(GGMLType type, const void* w, const float* x,
                        void* y, uint64_t rows, uint64_t cols) {
  if (!g_musa_ready || (type != GGMLType::Q4_K && type != GGMLType::Q6_K))
    return false;
  if (rows == 0 || cols == 0 || (cols % 256) != 0 ||
      rows > UINT32_MAX || cols > UINT32_MAX || x == nullptr || y == nullptr)
    return false;
  const uint32_t nb = (uint32_t)(cols / 256ULL);
  if (nb > 32u || (uint64_t)nb * 304u > 65536u) return false;
  MusaBuf* wb = musa_find_buf(w);
  if (wb == nullptr || !wb->packed || wb->wrows != (uint32_t)rows ||
      wb->wcols != (uint32_t)cols ||
      wb->wtype != (uint16_t)(type == GGMLType::Q4_K ? 1u : 2u))
    return false;
  uint64_t yg = 0;
  if (!musa_lookup(y, rows * sizeof(float), &yg)) return false;
  static uint8_t q8raw[32u * 292u];
  quantize_row_q8k(x, q8raw, cols);
  for (uint32_t b = 0; b < nb; ++b) {
    const uint8_t* src = q8raw + (uint64_t)b * 292ull;
    uint8_t* dst = g_musa_xq_cpu + (uint64_t)b * 304ull;
    std::memcpy(dst, src, 4);
    std::memset(dst + 4, 0, 12);
    std::memcpy(dst + 16, src + 4, 256);
    std::memcpy(dst + 272, src + 260, 32);
  }
  sys_cache_op((void*)g_musa_xq_cpu, nb * 304u, SYS_CACHE_OP_CLEAN);
  uint32_t groups = (uint32_t)((rows + 127ULL) / 128ULL);
  uint32_t split = 1;
  if (groups > 0 && groups < 48u) {
    split = (48u + groups - 1u) / groups;
    if (split > 8u) split = 8u;
    if (split > nb) split = nb;
    if (split < 1u) split = 1u;
  }
  const size_t ybytes = (size_t)(rows * sizeof(float));
  if (ybytes > UINT32_MAX) return false;
  if (split > 1u) std::memset(y, 0, ybytes);
  sys_cache_op(y, (unsigned int)ybytes, SYS_CACHE_OP_CLEAN);
  MusaArgs* a = (MusaArgs*)g_musa_args_bo;
  a->w = wb->gpu;
  a->xq = g_musa_xq_gpu;
  a->y = yg;
  a->x = 0;
  a->op = (type == GGMLType::Q4_K) ? 0u : 1u;
  a->rows = (uint32_t)rows;
  a->cols = (uint32_t)cols;
  a->split = split;
  __sync_synchronize();
  int r = bsp_gpu_bundle_submit(0x4100606000ULL, 0x1550u, 3, 5000);
  if (r == 0) sys_cache_op(y, (unsigned int)ybytes, SYS_CACHE_OP_INVAL);
  return r == 0;
}
#endif

static inline bool musa_mode_enabled() {
#if defined(__ewokos__) && defined(KLLM_MUSA)
  return g_musa_mode;
#else
  return false;
#endif
}

class CpuBuffer : public Buffer {
 public:
  // The counter is shared with the backend rather than referenced, so a buffer
  // that outlives the backend it came from still decrements live memory.
  CpuBuffer(size_t bytes, std::shared_ptr<std::atomic<uint64_t>> live)
      : size_(bytes), live_(std::move(live)) {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_mode && bytes > 0) {
      uint64_t asz = (bytes + 16383ull) & ~16383ull;
      if (asz <= UINT32_MAX) {
        ewokos_addr_t va = dma_alloc_cached(static_cast<uint32_t>(asz));
        if (va != 0) {
          p_ = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
          dma_ = true;
          musa_register(p_, static_cast<uint32_t>(asz));
        }
      }
    }
#endif
#if defined(__ewokos__)
    if (!musa_mode_enabled() && bytes >= (256u << 10) && bytes <= UINT32_MAX) {
      ewokos_addr_t va = dma_alloc_cached(static_cast<uint32_t>(bytes));
      if (va != 0) {
        p_ = reinterpret_cast<void*>(static_cast<uintptr_t>(va));
        dma_ = true;
      }
    }
#endif
    if (p_ == nullptr && bytes != 0 &&
        ::posix_memalign(&p_, 4096, bytes) != 0)
      throw std::bad_alloc();
    live_->fetch_add(size_);
  }
  ~CpuBuffer() override {
#if defined(__ewokos__)
    if (dma_) {
#if defined(KLLM_MUSA)
      musa_unregister(p_);
#endif
      dma_free(static_cast<ewokos_addr_t>(reinterpret_cast<uintptr_t>(p_)));
      live_->fetch_sub(size_);
      return;
    }
#endif
    std::free(p_);
    live_->fetch_sub(size_);
  }
  void* data() override { return p_; }
  const void* data() const override { return p_; }
  size_t size() const override { return size_; }

 private:
  void* p_ = nullptr;
#if defined(__ewokos__)
  bool dma_ = false;
#endif
  size_t size_;
  std::shared_ptr<std::atomic<uint64_t>> live_;
};

static void rope_pairs_scalar(float* x, uint32_t rows, uint32_t cols, uint32_t pos,
                              float base, const float* ff) {
  const uint32_t half = cols / 2;
  const float theta_scale = std::pow(base, -2.0f / static_cast<float>(cols));
  for (uint32_t r = 0; r < rows; ++r) {
    float* p = x + static_cast<size_t>(r) * cols;
    float theta = 1.0f;
    for (uint32_t j = 0; j < half; ++j) {
      const float freq = ff ? theta / ff[j] : theta;
      const float ang = static_cast<float>(pos) * freq;
      const float c = std::cos(ang);
      const float s = std::sin(ang);
      const float x0 = p[2 * j];
      const float x1 = p[2 * j + 1];
      p[2 * j] = x0 * c - x1 * s;
      p[2 * j + 1] = x0 * s + x1 * c;
      theta *= theta_scale;
    }
  }
}

static void rope_neox_scalar(float* x, uint32_t rows, uint32_t cols, uint32_t n_rot,
                             uint32_t pos, float base, const float* ff) {
  const uint32_t half = n_rot / 2;
  const float theta_scale = std::pow(base, -2.0f / static_cast<float>(n_rot));
  for (uint32_t r = 0; r < rows; ++r) {
    float* p = x + static_cast<size_t>(r) * cols;
    float theta = 1.0f;
    for (uint32_t j = 0; j < half; ++j) {
      const float freq = ff ? theta / ff[j] : theta;
      const float ang = static_cast<float>(pos) * freq;
      const float c = std::cos(ang);
      const float s = std::sin(ang);
      const float x0 = p[j];
      const float x1 = p[j + half];
      p[j] = x0 * c - x1 * s;
      p[j + half] = x0 * s + x1 * c;
      theta *= theta_scale;
    }
  }
}

#if defined(__aarch64__)
static inline float32x4_t cpu_exp_f32x4(float32x4_t x) {
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2 = vdupq_n_f32(0.6931471805599453f);
  x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.0f)), vdupq_n_f32(87.0f));
  float32x4_t ni = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vsubq_f32(x, vmulq_f32(ni, ln2));
  float32x4_t p = vdupq_n_f32(1.0f / 720.0f);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 120.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
  int32x4_t e = vaddq_s32(vcvtq_s32_f32(ni), vdupq_n_s32(127));
  return vmulq_f32(p, vreinterpretq_f32_u32(
                          vshlq_n_u32(vreinterpretq_u32_s32(e), 23)));
}
#endif

// Reference implementation: correct and slow. Every device kernel is checked
// against this.
class CpuBackend : public Backend {
 public:
  const char* name() const override { return "cpu"; }
  DeviceKind kind() const override { return DeviceKind::Cpu; }
  std::string describe() const override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_mode) return "m1000 musa";
#endif
    return "cpu reference";
  }

  std::unique_ptr<Buffer> alloc(size_t bytes) override {
    return std::unique_ptr<Buffer>(new CpuBuffer(bytes, live_));
  }
  uint64_t allocated_bytes() const override { return live_->load(); }
  void memory_info(uint64_t* free_bytes, uint64_t* total_bytes) const override {
    *free_bytes = 0;
    *total_bytes = 0;
  }
  void copy_to_device(void* dst, const void* src, size_t bytes) override {
    std::memcpy(dst, src, bytes);
#if defined(__ewokos__) && defined(KLLM_MUSA)
    musa_cache_op_range(dst, bytes, SYS_CACHE_OP_CLEAN);
#endif
  }
  void copy_to_host(void* dst, const void* src, size_t bytes) override {
    std::memcpy(dst, src, bytes);
  }
  void synchronize() override {}

  bool has_matvec(GGMLType type) const override { return can_dequantize(type); }
  bool repacks_weights() const override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    return g_musa_mode;
#else
    return false;
#endif
  }
  size_t weight_storage_bytes(GGMLType type, uint64_t rows, uint64_t cols,
                              size_t logical_bytes) const override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_mode)
      return musa_weight_storage_bytes(type, rows, cols, logical_bytes);
#else
    (void)type; (void)rows; (void)cols;
#endif
    return logical_bytes;
  }
  void prepare_weight(void* data, GGMLType type, uint64_t rows, uint64_t cols,
                      size_t logical_bytes) override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_mode)
      musa_prepare_weight(data, type, rows, cols, logical_bytes);
#else
    (void)data; (void)type; (void)rows; (void)cols; (void)logical_bytes;
#endif
  }
  bool unpack_weight_row(GGMLType type, const void* packed, uint32_t row,
                         float* out, uint32_t k) const override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_mode)
      return musa_unpack_weight_row(type, packed, row, out, k);
#else
    (void)type; (void)packed; (void)row; (void)out; (void)k;
#endif
    return false;
  }

  void matvec(GGMLType type, const void* w, const float* x, void* y,
              uint64_t rows, uint64_t cols) override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_ready && musa_matvec(type, w, x, y, rows, cols))
      return;
    if (g_musa_ready && musa_weight_packed(w))
      throw std::runtime_error("kllm musa: packed matvec failed");
#endif
    matvec_quant(type, w, x, static_cast<float*>(y), rows, cols);
  }

  void matvec_batch(GGMLType type, const void* w, const float* xs, void* y,
                    uint64_t rows, uint64_t cols, uint32_t n) override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_ready && musa_weight_packed(w)) {
      for (uint32_t t = 0; t < n; ++t) {
        if (!musa_matvec(type, w, xs + (size_t)t * cols,
                         (uint8_t*)y + (size_t)t * rows * sizeof(float), rows, cols))
          throw std::runtime_error("kllm musa: batch matvec failed");
      }
      return;
    }
#endif
    matvec_quant_batch(type, w, xs, static_cast<float*>(y), rows, cols, n);
  }

  bool matvec_qkv_packed(const void* wq, void* yq, uint64_t nq,
                         const void* wk, void* yk, uint64_t nk,
                         const void* wv, void* yv, uint64_t nv,
                         GGMLType tq, GGMLType tk, GGMLType tv,
                         const void* x, uint64_t cols) override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_ready) return false;
#endif
    const CpuMatvecOp ops[3] = {{tq, wq, yq, nq},
                                {tk, wk, yk, nk},
                                {tv, wv, yv, nv}};
    return cpu_matvec_multi(ops, 3, static_cast<const float*>(x), cols);
  }

  bool matvec_gate_silu(GGMLType type, const void* wg, const void* wu,
                        void* h, uint64_t rows, const void* x,
                        uint64_t cols) override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_ready) return false;
#endif
    if (type != GGMLType::Q4_K && type != GGMLType::Q6_K) return false;
    gate_scratch_.resize(static_cast<size_t>(rows));
    up_scratch_.resize(static_cast<size_t>(rows));
    const CpuMatvecOp ops[2] = {
        {type, wg, gate_scratch_.data(), rows},
        {type, wu, up_scratch_.data(), rows}};
    if (!cpu_matvec_multi(ops, 2, static_cast<const float*>(x), cols))
      return false;
    silu_mul(gate_scratch_.data(), up_scratch_.data(),
             static_cast<float*>(h), rows);
    return true;
  }

  void silu_mul(const float* a, const float* b, float* out, uint64_t n) override {
#if defined(__aarch64__)
    const float32x4_t one = vdupq_n_f32(1.0f);
    uint64_t i = 0;
    for (; i + 4 <= n; i += 4) {
      float32x4_t av = vld1q_f32(a + i);
      float32x4_t p = cpu_exp_f32x4(vnegq_f32(av));
      float32x4_t y = vdivq_f32(av, vaddq_f32(one, p));
      vst1q_f32(out + i, vmulq_f32(y, vld1q_f32(b + i)));
    }
    for (; i < n; ++i) {
      const float v = a[i];
      out[i] = v / (1.0f + std::exp(-v)) * b[i];
    }
#else
    for (uint64_t i = 0; i < n; ++i) {
      const float v = a[i];
      out[i] = v / (1.0f + std::exp(-v)) * b[i];
    }
#endif
  }

  void add_inplace(float* dst, const float* src, uint64_t n) override {
    for (uint64_t i = 0; i < n; ++i) dst[i] += src[i];
  }

  void rope_fill(uint32_t rot, uint32_t pos, float base, const float* ff,
                 bool neox) {
    RopeCache& rc = rope_cache_;
    if (rc.valid && rc.neox == neox && rc.pos == pos && rc.rot == rot &&
        rc.base == base && rc.ff == ff)
      return;
    const uint32_t half = rot / 2;
    const float theta_scale = std::pow(base, -2.0f / static_cast<float>(rot));
    float theta = 1.0f;
    for (uint32_t j = 0; j < half; ++j) {
      const float freq = ff ? theta / ff[j] : theta;
      const float ang = static_cast<float>(pos) * freq;
      rc.cv[j] = std::cos(ang);
      rc.sv[j] = std::sin(ang);
      theta *= theta_scale;
    }
    rc.valid = true;
    rc.neox = neox;
    rc.pos = pos;
    rc.rot = rot;
    rc.base = base;
    rc.ff = ff;
  }

  void rope_pairs(float* x, uint32_t rows, uint32_t cols, uint32_t pos, float base,
                  const float* ff) override {
    const uint32_t half = cols / 2;
    if (half > 256) {
      rope_pairs_scalar(x, rows, cols, pos, base, ff);
      return;
    }
    rope_fill(cols, pos, base, ff, false);
    const float* cv = rope_cache_.cv;
    const float* sv = rope_cache_.sv;
    for (uint32_t r = 0; r < rows; ++r) {
      float* p = x + static_cast<size_t>(r) * cols;
      for (uint32_t j = 0; j < half; ++j) {
        const float x0 = p[2 * j];
        const float x1 = p[2 * j + 1];
        p[2 * j] = x0 * cv[j] - x1 * sv[j];
        p[2 * j + 1] = x0 * sv[j] + x1 * cv[j];
      }
    }
  }

  void rope_neox(float* x, uint32_t rows, uint32_t cols, uint32_t n_rot, uint32_t pos, float base,
                 const float* ff) override {
    const uint32_t half = n_rot / 2;
    if (half > 256) {
      rope_neox_scalar(x, rows, cols, n_rot, pos, base, ff);
      return;
    }
    rope_fill(n_rot, pos, base, ff, true);
    const float* cv = rope_cache_.cv;
    const float* sv = rope_cache_.sv;
    for (uint32_t r = 0; r < rows; ++r) {
      float* p = x + static_cast<size_t>(r) * cols;
      for (uint32_t j = 0; j < half; ++j) {
        const float x0 = p[j];
        const float x1 = p[j + half];
        p[j] = x0 * cv[j] - x1 * sv[j];
        p[j + half] = x0 * sv[j] + x1 * cv[j];
      }
    }
  }

  void gelu_mul(const float* a, const float* b, float* out, uint64_t n) override {
    for (uint64_t i = 0; i < n; ++i) {
      const float v = a[i];
      const float t = (0.044715f * v) * v;
      const float inner = 0.7978845608f * (v + v * t);
      out[i] = 0.5f * v * (1.0f + std::tanh(inner)) * b[i];
    }
  }

  void scale_inplace(float* x, float scale, uint64_t n) override {
    for (uint64_t i = 0; i < n; ++i) x[i] *= scale;
  }

  void rms_add(const float* x, const float* gamma, const float* residual, float* y, uint64_t n,
               float eps) override {
    double ss = 0.0;
    for (uint64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    for (uint64_t i = 0; i < n; ++i) {
      const float v = residual[i] + gamma[i] * x[i] * inv;
      y[i] = v;
    }
  }

  void rms_add_scale_norm(const float* x, const float* gamma, const float* residual,
                          const float* scale, float* y, const float* gamma2, float* y2,
                          uint64_t n, float eps) override {
    double ss = 0.0;
    for (uint64_t i = 0; i < n; ++i) ss += static_cast<double>(x[i]) * x[i];
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(n)) + eps);
    const float sc = scale[0];
    double ss2 = 0.0;
    for (uint64_t i = 0; i < n; ++i) {
      const float v = (residual[i] + gamma[i] * x[i] * inv) * sc;
      y[i] = v;
      ss2 += static_cast<double>(v) * v;
    }
    const float inv2 = 1.0f / std::sqrt(static_cast<float>(ss2 / static_cast<double>(n)) + eps);
    for (uint64_t i = 0; i < n; ++i) y2[i] = gamma2[i] * y[i] * inv2;
  }

  void gqa_decode(const float* q, const float* k_cache, const float* v_cache, uint32_t n_kv,
                  uint32_t n_head, uint32_t n_head_kv, uint32_t head_dim, float scale,
                  float* out) override {
    const uint32_t group = n_head / n_head_kv;
    scores_.resize(n_kv);
    float* scores = scores_.data();
    for (uint32_t h = 0; h < n_head; ++h) {
      const uint32_t kvh = h / group;
      const float* qh = q + static_cast<size_t>(h) * head_dim;
      float mx = -INFINITY;
      for (uint32_t i = 0; i < n_kv; ++i) {
        const float* kr = k_cache + (static_cast<size_t>(i) * n_head_kv + kvh) * head_dim;
        float d = 0.0f;
#if defined(__aarch64__)
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        float32x4_t acc1 = vdupq_n_f32(0.0f);
        uint32_t j = 0;
        for (; j + 8 <= head_dim; j += 8) {
          acc0 = vfmaq_f32(acc0, vld1q_f32(qh + j), vld1q_f32(kr + j));
          acc1 = vfmaq_f32(acc1, vld1q_f32(qh + j + 4), vld1q_f32(kr + j + 4));
        }
        for (; j + 4 <= head_dim; j += 4)
          acc0 = vfmaq_f32(acc0, vld1q_f32(qh + j), vld1q_f32(kr + j));
        d = vaddvq_f32(vaddq_f32(acc0, acc1));
        for (; j < head_dim; ++j) d += qh[j] * kr[j];
#else
        for (uint32_t j = 0; j < head_dim; ++j) d += qh[j] * kr[j];
#endif
        scores[i] = d * scale;
        if (scores[i] > mx) mx = scores[i];
      }
      const float neg_mx = -mx;
#if defined(__aarch64__)
      uint32_t ei = 0;
      const float32x4_t vneg_mx = vdupq_n_f32(neg_mx);
      for (; ei + 4 <= n_kv; ei += 4) {
        float32x4_t x = vld1q_f32(scores + ei);
        x = cpu_exp_f32x4(vaddq_f32(x, vneg_mx));
        vst1q_f32(scores + ei, x);
      }
      for (; ei < n_kv; ++ei) scores[ei] = std::exp(scores[ei] - mx);
#else
      for (uint32_t i = 0; i < n_kv; ++i) scores[i] = std::exp(scores[i] - mx);
#endif
      double sum = 0.0;
      for (uint32_t i = 0; i < n_kv; ++i) sum += scores[i];
      float* oh = out + static_cast<size_t>(h) * head_dim;
      for (uint32_t j = 0; j < head_dim; ++j) oh[j] = 0.0f;
      for (uint32_t i = 0; i < n_kv; ++i) {
        const float wgt = static_cast<float>(scores[i] / sum);
        const float* vr = v_cache + (static_cast<size_t>(i) * n_head_kv + kvh) * head_dim;
#if defined(__aarch64__)
        const float32x4_t vw = vdupq_n_f32(wgt);
        uint32_t j = 0;
        for (; j + 8 <= head_dim; j += 8) {
          vst1q_f32(oh + j,
                    vfmaq_f32(vld1q_f32(oh + j), vw, vld1q_f32(vr + j)));
          vst1q_f32(oh + j + 4,
                    vfmaq_f32(vld1q_f32(oh + j + 4), vw, vld1q_f32(vr + j + 4)));
        }
        for (; j + 4 <= head_dim; j += 4)
          vst1q_f32(oh + j,
                    vfmaq_f32(vld1q_f32(oh + j), vw, vld1q_f32(vr + j)));
        for (; j < head_dim; ++j) oh[j] += wgt * vr[j];
#else
        for (uint32_t j = 0; j < head_dim; ++j) oh[j] += wgt * vr[j];
#endif
      }
    }
  }

  void gated_add(float* out, const float* x, const float* gate, uint64_t n,
                 uint32_t n_tokens) override {
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float g = 1.0f / (1.0f + std::exp(-gate[t]));
      for (uint64_t i = 0; i < n; ++i) out[t * n + i] += g * x[t * n + i];
    }
  }

  void weighted_sum(const float* d, const float* w, uint32_t n_slots, uint64_t n,
                    float* out, const uint32_t* order = nullptr) override {
    for (uint64_t c = 0; c < n; ++c) {
      float acc = 0.0f;
      for (uint32_t s = 0; s < n_slots; ++s) {
        const uint32_t slot = order ? order[s] : s;
        acc += w[slot] * d[static_cast<uint64_t>(slot) * n + c];
      }
      out[c] = acc;
    }
  }

  void copy_to_device_async(void* dst, const void* src, size_t bytes) override {
    std::memcpy(dst, src, bytes);
#if defined(__ewokos__) && defined(KLLM_MUSA)
    musa_cache_op_range(dst, bytes, SYS_CACHE_OP_CLEAN);
#endif
  }
  void copy_to_host_async(void* dst, const void* src, size_t bytes) override {
    std::memcpy(dst, src, bytes);
  }
  void matvec_device(GGMLType type, const void* w, const void* x, void* y,
                     uint64_t rows, uint64_t cols) override {
#if defined(__ewokos__) && defined(KLLM_MUSA)
    if (g_musa_ready &&
        musa_matvec(type, w, static_cast<const float*>(x), y, rows, cols))
      return;
    if (g_musa_ready && musa_weight_packed(w))
      throw std::runtime_error("kllm musa: packed matvec failed");
#endif
    matvec_quant(type, w, static_cast<const float*>(x), static_cast<float*>(y), rows, cols);
  }
  void rms_norm_grouped(const float* x, const float* gamma, float* y, uint32_t groups,
                        uint32_t n, float eps, uint32_t gamma_groups) override {
    for (uint32_t g = 0; g < groups; ++g) {
      const size_t o = static_cast<size_t>(g) * n;
      const size_t go = static_cast<size_t>(g % gamma_groups) * n;
      rms_norm(x + o, gamma + go, y + o, n, eps);
    }
  }
  void hc_lo_post(float* lo, float* out, uint32_t n_lo, uint32_t n_tail, float scale,
                  uint32_t n_tokens) override {
    const uint32_t n_rows = n_lo + n_tail;
    for (uint32_t t = 0; t < n_tokens; ++t) {
      float* l = lo + static_cast<size_t>(t) * n_rows;
      float* o = out + static_cast<size_t>(t) * n_lo;
      for (uint32_t j = 0; j < n_lo; ++j) o[j] = silu(l[j] * scale);
      for (uint32_t j = 0; j < n_tail; ++j) l[n_lo + j] *= scale;
    }
  }
  void hc_mix(const float* xn, const float* gate, float* out, uint32_t hc, uint32_t n_embd,
              float scale, uint32_t n_tokens, bool fused = true) override {
    const size_t hc_dim = static_cast<size_t>(hc) * n_embd;
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float* xt = xn + t * hc_dim;
      const float* gt = gate + t * hc_dim;
      float* ot = out + static_cast<size_t>(t) * n_embd;
      for (uint32_t i = 0; i < n_embd; ++i) {
        float acc;
        if (fused) {
          acc = 0.0f;
          for (uint32_t c = 0; c < hc; ++c) {
            const size_t o = static_cast<size_t>(c) * n_embd + i;
            acc += xt[o] * sigmoid(gt[o]);
          }
        } else {
          acc = xt[i] * sigmoid(gt[i]);
          for (uint32_t c = 1; c < hc; ++c) {
            const size_t o = static_cast<size_t>(c) * n_embd + i;
            acc = acc + xt[o] * sigmoid(gt[o]);
          }
        }
        ot[i] = acc * scale;
      }
    }
  }
  void hc_combine(float* res, const float* block, const float* inject, uint32_t hc,
                  uint32_t n_embd, uint32_t n_tokens, uint32_t inj_stride) override {
    for (uint32_t t = 0; t < n_tokens; ++t) {
      const float* b = block + static_cast<uint64_t>(t) * n_embd;
      for (uint32_t c = 0; c < hc; ++c) {
        const float w = 2.0f * sigmoid(inject[static_cast<uint64_t>(t) * inj_stride + c]);
        float* r = res + (static_cast<uint64_t>(t) * hc + c) * n_embd;
        for (uint32_t i = 0; i < n_embd; ++i) r[i] += b[i] * w;
      }
    }
  }

  void deltanet_conv(const float* x, const float* kernel, float* window, float* out,
                     uint32_t channels, uint32_t ksize) override {
    const uint32_t w = ksize - 1;
    for (uint32_t c = 0; c < channels; ++c) {
      const float* k = kernel + static_cast<size_t>(c) * ksize;
      float* win = window + static_cast<size_t>(c) * w;
      float sum = 0.0f;
      for (uint32_t j = 0; j < w; ++j) sum += k[j] * win[j];
      sum += k[ksize - 1] * x[c];
      out[c] = silu(sum);
    }
    for (uint32_t c = 0; c < channels; ++c) {
      float* win = window + static_cast<size_t>(c) * w;
      for (uint32_t j = 0; j + 1 < w; ++j) win[j] = win[j + 1];
      win[w - 1] = x[c];
    }
  }

  void deltanet_step(const float* conv_out, const float* z, const float* ba,
                     const float* dt_bias, const float* a, const float* norm, float* ssm,
                     float* out, uint32_t nk, uint32_t nv, uint32_t S, float eps) override {
    const float* q_all = conv_out;
    const float* k_all = conv_out + static_cast<size_t>(S) * nk;
    const float* v_all = conv_out + 2 * static_cast<size_t>(S) * nk;
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(S));
    std::vector<float> delta(S);
    for (uint32_t h = 0; h < nv; ++h) {
      const uint32_t hk = h % nk;
      const float* q = q_all + static_cast<size_t>(hk) * S;
      const float* k = k_all + static_cast<size_t>(hk) * S;
      const float* v = v_all + static_cast<size_t>(h) * S;

      float qq = 0.0f, kk = 0.0f;
      for (uint32_t i = 0; i < S; ++i) {
        qq += q[i] * q[i];
        kk += k[i] * k[i];
      }
      const float q_inv = 1.0f / std::sqrt(qq + eps);
      const float k_inv = 1.0f / std::sqrt(kk + eps);

      float* M = ssm + static_cast<uint64_t>(h) * S * S;
      const float decay = std::exp(softplus(ba[nv + h] + dt_bias[h]) * a[h]);
      for (uint64_t i = 0; i < static_cast<uint64_t>(S) * S; ++i) M[i] *= decay;

      for (uint32_t j = 0; j < S; ++j) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < S; ++i)
          sum += M[static_cast<uint64_t>(i) * S + j] * (k[i] * k_inv);
        delta[j] = (v[j] - sum) * sigmoid(ba[h]);
      }
      for (uint32_t j = 0; j < S; ++j) {
        const float d = delta[j];
        for (uint32_t i = 0; i < S; ++i)
          M[static_cast<uint64_t>(i) * S + j] += (k[i] * k_inv) * d;
      }

      float* o = out + static_cast<size_t>(h) * S;
      for (uint32_t j = 0; j < S; ++j) {
        float sum = 0.0f;
        for (uint32_t i = 0; i < S; ++i)
          sum += M[static_cast<uint64_t>(i) * S + j] * (q[i] * q_inv);
        o[j] = sum * inv_sqrt;
      }

      float ss = 0.0f;
      for (uint32_t j = 0; j < S; ++j) ss += o[j] * o[j];
      const float n_inv = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
      const float* zz = z + static_cast<size_t>(h) * S;
      for (uint32_t j = 0; j < S; ++j) o[j] = o[j] * n_inv * norm[j] * sigmoid(zz[j]);
    }
  }

  uint32_t argmax_device(const float* x, uint32_t n) override {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; ++i) {
      if (x[i] > x[best]) best = i;
    }
    return best;
  }

  void fill_zero(void* p, size_t bytes) override { std::memset(p, 0, bytes); }

  void register_host(void*, size_t) override {}
  void unregister_host(void*) override {}
  bool is_device_addressable(const void*) const override { return true; }

 private:
  struct RopeCache {
    bool valid = false;
    bool neox = false;
    uint32_t pos = 0;
    uint32_t rot = 0;
    float base = 0.0f;
    const float* ff = nullptr;
    float cv[256];
    float sv[256];
  };
  RopeCache rope_cache_;
  std::vector<float> scores_;
  std::vector<float> gate_scratch_;
  std::vector<float> up_scratch_;
  std::shared_ptr<std::atomic<uint64_t>> live_ = std::make_shared<std::atomic<uint64_t>>(0);
};

}  // namespace

std::unique_ptr<Backend> make_cpu_backend() {
  return std::unique_ptr<Backend>(new CpuBackend());
}

std::unique_ptr<Backend> make_musa_backend() {
#if defined(__ewokos__) && defined(KLLM_MUSA)
  if (!g_musa_ready) {
    g_musa_mode = true;
    if (!musa_init()) {
      g_musa_mode = false;
      return nullptr;
    }
  }
  return std::unique_ptr<Backend>(new CpuBackend());
#else
  return nullptr;
#endif
}

}  // namespace kllm
