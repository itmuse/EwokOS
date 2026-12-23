#pragma once

#include <cstdint>

// Shared layout constants and helpers for the K-quants, usable from host C++,
// CUDA and (later) Metal Shading Language.
#if defined(__CUDACC__)
#define KLLM_HD __host__ __device__
#else
#define KLLM_HD
#endif

namespace kllm {

constexpr uint32_t kQK_K = 256;          // elements per super-block
constexpr uint32_t kQ4KBlockBytes = 144;
constexpr uint32_t kQ5KBlockBytes = 176;
constexpr uint32_t kQ6KBlockBytes = 210;
constexpr uint32_t kQ4KScalesOffset = 4;
constexpr uint32_t kQ4KQuantsOffset = 16;

struct ScaleMin {
  uint8_t d;
  uint8_t m;
};

// Q4_K and Q5_K pack eight 6-bit scales and eight 6-bit mins into 12 bytes.
KLLM_HD inline ScaleMin scale_min_k4(int j, const uint8_t* q) {
  ScaleMin r;
  if (j < 4) {
    r.d = q[j] & 63;
    r.m = q[j + 4] & 63;
  } else {
    r.d = static_cast<uint8_t>((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
    r.m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
  return r;
}

// IEEE half to float, bit-exact for normals, subnormals, inf and nan.
KLLM_HD inline float half_to_float(uint16_t h) {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1F;
  const uint32_t man = h & 0x3FF;
  uint32_t bits;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      int e = -1;
      uint32_t m = man;
      do {
        ++e;
        m <<= 1;
      } while ((m & 0x400) == 0);
      bits = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | ((m & 0x3FF) << 13);
    }
  } else if (exp == 0x1F) {
    bits = sign | 0x7F800000u | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f;
  // memcpy is not available in device code; the union pun is.
  union {
    uint32_t u;
    float f;
  } pun;
  pun.u = bits;
  f = pun.f;
  return f;
}

KLLM_HD inline uint16_t read_le16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (p[1] << 8));
}

}  // namespace kllm
