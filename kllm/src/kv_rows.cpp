#include "kllm/kv_rows.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#include "kllm/quant.hpp"

namespace kllm {

KvRows::~KvRows() {
  if (data_ != nullptr && !external_) std::free(data_);
}

KvRows::KvRows(KvRows&& o) noexcept
    : data_(o.data_), external_(o.external_), bytes_(o.bytes_), rows_(o.rows_),
      width_(o.width_), blocks_(o.blocks_), fmt_(o.fmt_) {
  o.data_ = nullptr;
  o.external_ = false;
  o.bytes_ = o.rows_ = o.width_ = o.blocks_ = 0;
}

KvRows& KvRows::operator=(KvRows&& o) noexcept {
  if (this != &o) {
    if (data_ != nullptr && !external_) std::free(data_);
    data_ = o.data_;
    external_ = o.external_;
    bytes_ = o.bytes_;
    rows_ = o.rows_;
    width_ = o.width_;
    blocks_ = o.blocks_;
    fmt_ = o.fmt_;
    o.data_ = nullptr;
    o.external_ = false;
    o.bytes_ = o.rows_ = o.width_ = o.blocks_ = 0;
  }
  return *this;
}

void KvRows::reset(uint64_t rows, uint32_t width, Format fmt) {
  if (width == 0 || width % kBlock != 0) {
    throw std::runtime_error("a KvRows width must be a positive multiple of 32");
  }
  const uint32_t blocks = width / kBlock;
  const uint32_t bb = fmt == Format::Q4_0 ? kQ4BlockBytes : kBlockBytes;
  const uint64_t stride = fmt == Format::F32 ? static_cast<uint64_t>(width) * sizeof(float)
                          : fmt == Format::F16 ? static_cast<uint64_t>(width) * sizeof(uint16_t)
                                               : static_cast<uint64_t>(blocks) * bb;
  if (rows != 0 && stride > std::numeric_limits<size_t>::max() / rows) {
    throw std::runtime_error("KvRows is too large to allocate");
  }
  rows_ = rows;
  width_ = width;
  blocks_ = blocks;
  fmt_ = fmt;
  const size_t bytes = static_cast<size_t>(rows * stride);
  const size_t padded = (bytes + kAlign - 1) / kAlign * kAlign;
  void* p = nullptr;
  if (::posix_memalign(&p, kAlign, padded == 0 ? kAlign : padded) != 0) {
    throw std::bad_alloc();
  }
  if (data_ != nullptr && !external_) std::free(data_);
  data_ = static_cast<uint8_t*>(p);
  external_ = false;
  bytes_ = bytes;
  std::memset(p, 0, padded);
}

void KvRows::adopt(void* p) {
  if (data_ != nullptr && !external_) std::free(data_);
  data_ = static_cast<uint8_t*>(p);
  external_ = true;
}

uint8_t* KvRows::at(uint64_t row) {
  if (row >= rows_) throw std::out_of_range("KvRows row out of range");
  return data_ + row * stride();
}

const uint8_t* KvRows::at(uint64_t row) const {
  if (row >= rows_) throw std::out_of_range("KvRows row out of range");
  return data_ + row * stride();
}

void KvRows::store(uint64_t row, const float* src) {
  uint8_t* p = at(row);
  if (fmt_ == Format::F32) {
    std::memcpy(p, src, static_cast<size_t>(width_) * sizeof(float));
    return;
  }
  if (fmt_ == Format::F16) {
    for (uint32_t j = 0; j < width_; ++j) {
      const uint16_t h = fp32_to_fp16(src[j]);
      std::memcpy(p + static_cast<size_t>(j) * sizeof(h), &h, sizeof(h));
    }
    return;
  }
  if (fmt_ == Format::Q4_0) {
    // ggml's quantize_row_q4_0: d = amax / -8, xi = min(15, (int8_t)(x/d + 8.5)),
    // value j lives in nibble j&1 of qs[j/2]; dequant is (xi - 8) * d.
    for (uint32_t b = 0; b < blocks_; ++b) {
      const float* x = src + static_cast<size_t>(b) * kBlock;
      float amax = 0.0f;
      for (uint32_t j = 0; j < kBlock; ++j) amax = std::max(amax, std::fabs(x[j]));
      const float d = amax / -8.0f;
      const float id = d != 0.0f ? 1.0f / d : 0.0f;
      const uint16_t h = fp32_to_fp16(d);
      std::memcpy(p, &h, sizeof(h));
      uint8_t* qs = p + sizeof(h);
      std::memset(qs, 0, 16);
      for (uint32_t j = 0; j < kBlock; ++j) {
        const int xi = std::min<int>(15, static_cast<int8_t>(x[j] * id + 8.5f));
        qs[j / 2] |= static_cast<uint8_t>(static_cast<uint32_t>(xi) << (4 * (j & 1)));
      }
      p += kQ4BlockBytes;
    }
    return;
  }
  // ggml's quantize_row_q8_0: one scale per 32 values, taken from the block's
  // largest magnitude and rounded to F16 before it is stored.
  for (uint32_t b = 0; b < blocks_; ++b) {
    const float* x = src + static_cast<size_t>(b) * kBlock;
    float amax = 0.0f;
    for (uint32_t j = 0; j < kBlock; ++j) amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t h = fp32_to_fp16(d);
    std::memcpy(p, &h, sizeof(h));
    int8_t* qs = reinterpret_cast<int8_t*>(p + sizeof(h));
    for (uint32_t j = 0; j < kBlock; ++j) {
      qs[j] = static_cast<int8_t>(std::round(x[j] * id));
    }
    p += kBlockBytes;
  }
}

void KvRows::load(uint64_t row, float* dst) const {
  const uint8_t* p = at(row);
  if (fmt_ == Format::F32) {
    std::memcpy(dst, p, static_cast<size_t>(width_) * sizeof(float));
    return;
  }
  if (fmt_ == Format::F16) {
    for (uint32_t j = 0; j < width_; ++j) {
      uint16_t h;
      std::memcpy(&h, p + static_cast<size_t>(j) * sizeof(h), sizeof(h));
      dst[j] = fp16_to_fp32(h);
    }
    return;
  }
  if (fmt_ == Format::Q4_0) {
    for (uint32_t b = 0; b < blocks_; ++b) {
      uint16_t h;
      std::memcpy(&h, p, sizeof(h));
      const float d = fp16_to_fp32(h);
      const uint8_t* qs = p + sizeof(h);
      float* y = dst + static_cast<size_t>(b) * kBlock;
      for (uint32_t j = 0; j < kBlock; ++j) {
        const uint32_t nib = (qs[j / 2] >> (4 * (j & 1))) & 0xFu;
        y[j] = (static_cast<float>(nib) - 8.0f) * d;
      }
      p += kQ4BlockBytes;
    }
    return;
  }
  for (uint32_t b = 0; b < blocks_; ++b) {
    uint16_t h;
    std::memcpy(&h, p, sizeof(h));
    const float d = fp16_to_fp32(h);
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + sizeof(h));
    float* y = dst + static_cast<size_t>(b) * kBlock;
    for (uint32_t j = 0; j < kBlock; ++j) y[j] = d * static_cast<float>(qs[j]);
    p += kBlockBytes;
  }
}

void KvRows::axpy(uint64_t row, float w, float* dst) const {
  const uint8_t* p = at(row);
  if (fmt_ == Format::F32) {
    const float* x = reinterpret_cast<const float*>(p);
    for (uint32_t i = 0; i < width_; ++i) dst[i] += w * x[i];
    return;
  }
  if (fmt_ == Format::F16) {
    for (uint32_t i = 0; i < width_; ++i) {
      uint16_t h;
      std::memcpy(&h, p + static_cast<size_t>(i) * sizeof(h), sizeof(h));
      dst[i] += w * fp16_to_fp32(h);
    }
    return;
  }
  if (fmt_ == Format::Q4_0) {
    for (uint32_t b = 0; b < blocks_; ++b) {
      uint16_t h;
      std::memcpy(&h, p, sizeof(h));
      const float wd = w * fp16_to_fp32(h);
      const uint8_t* qs = p + sizeof(h);
      float* y = dst + static_cast<size_t>(b) * kBlock;
      for (uint32_t j = 0; j < kBlock; ++j) {
        const uint32_t nib = (qs[j / 2] >> (4 * (j & 1))) & 0xFu;
        y[j] += wd * (static_cast<float>(nib) - 8.0f);
      }
      p += kQ4BlockBytes;
    }
    return;
  }
  for (uint32_t b = 0; b < blocks_; ++b) {
    uint16_t h;
    std::memcpy(&h, p, sizeof(h));
    const float wd = w * fp16_to_fp32(h);
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + sizeof(h));
    float* y = dst + static_cast<size_t>(b) * kBlock;
    for (uint32_t j = 0; j < kBlock; ++j) y[j] += wd * static_cast<float>(qs[j]);
    p += kBlockBytes;
  }
}

float KvRows::dot(uint64_t row, const float* x) const {
  const uint8_t* p = at(row);
  if (fmt_ == Format::F16) {
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 8 <= width_; i += 8) {
      for (uint32_t k = 0; k < 8; ++k) {
        uint16_t h;
        std::memcpy(&h, p + static_cast<size_t>(i + k) * sizeof(h), sizeof(h));
        a[k] += fp16_to_fp32(h) * x[i + k];
      }
    }
    float sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (; i < width_; ++i) {
      uint16_t h;
      std::memcpy(&h, p + static_cast<size_t>(i) * sizeof(h), sizeof(h));
      sum += fp16_to_fp32(h) * x[i];
    }
    return sum;
  }
  if (fmt_ == Format::F32) {
    // Eight lanes that stay independent. One accumulator is a run of dependent
    // adds, and four scalars are still four scalar chains; a lane array is the
    // shape the vectoriser turns into two float4 accumulators. The addition
    // order is written out here, so nothing has to be reassociated.
    const float* r = reinterpret_cast<const float*>(p);
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t i = 0;
    for (; i + 8 <= width_; i += 8) {
      for (uint32_t k = 0; k < 8; ++k) a[k] += r[i + k] * x[i + k];
    }
    float sum = ((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7]));
    for (; i < width_; ++i) sum += r[i] * x[i];
    return sum;
  }
  if (fmt_ == Format::Q4_0) {
    float sum = 0.0f;
    for (uint32_t b = 0; b < blocks_; ++b) {
      uint16_t h;
      std::memcpy(&h, p, sizeof(h));
      const uint8_t* qs = p + sizeof(h);
      const float* xb = x + static_cast<size_t>(b) * kBlock;
      float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (uint32_t j = 0; j < kBlock; j += 8) {
        for (uint32_t k = 0; k < 8; ++k) {
          const uint32_t jj = j + k;
          const uint32_t nib = (qs[jj / 2] >> (4 * (jj & 1))) & 0xFu;
          a[k] += (static_cast<float>(nib) - 8.0f) * xb[jj];
        }
      }
      sum += fp16_to_fp32(h) * (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])));
      p += kQ4BlockBytes;
    }
    return sum;
  }
  float sum = 0.0f;
  for (uint32_t b = 0; b < blocks_; ++b) {
    uint16_t h;
    std::memcpy(&h, p, sizeof(h));
    const int8_t* qs = reinterpret_cast<const int8_t*>(p + sizeof(h));
    const float* xb = x + static_cast<size_t>(b) * kBlock;
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t j = 0; j < kBlock; j += 8) {
      for (uint32_t k = 0; k < 8; ++k) a[k] += static_cast<float>(qs[j + k]) * xb[j + k];
    }
    sum += fp16_to_fp32(h) * (((a[0] + a[1]) + (a[2] + a[3])) + ((a[4] + a[5]) + (a[6] + a[7])));
    p += kBlockBytes;
  }
  return sum;
}

}  // namespace kllm
