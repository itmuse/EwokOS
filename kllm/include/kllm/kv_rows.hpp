#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <vector>

namespace kllm {

// Rows of a fixed width that are written once and read many times, which is
// exactly what a KV cache is. F32 keeps the values as the projection produced
// them; Q8_0 packs them the way ggml does, 34 bytes per 32 values, which takes
// this model's 46 KiB/token cache down to 7 KiB/token.
class KvRows {
 public:
  KvRows() = default;
  ~KvRows();
  KvRows(const KvRows&) = delete;
  KvRows& operator=(const KvRows&) = delete;
  KvRows(KvRows&& o) noexcept;
  KvRows& operator=(KvRows&& o) noexcept;
  enum class Format { F32, F16, Q8_0, Q4_0 };

  static constexpr uint32_t kBlock = 32;
  static constexpr uint32_t kBlockBytes = 34;
  static constexpr uint32_t kQ4BlockBytes = 18;
  // A device backend wraps the rows in place, and the Metal one wants the range
  // on a page boundary, so the storage is over-aligned rather than malloc'd.
  static constexpr size_t kAlign = 16384;

  // `width` must be a positive multiple of kBlock. Every row starts zeroed.
  void reset(uint64_t rows, uint32_t width, Format fmt = Format::F32);

  uint64_t rows() const { return rows_; }
  uint32_t width() const { return width_; }
  Format format() const { return fmt_; }
  uint64_t bytes() const { return bytes_; }
  // The whole cache as one range, for a backend that wants to wrap it.
  void* base() { return data_; }
  const void* base() const { return data_; }

  void store(uint64_t row, const float* src);
  void load(uint64_t row, float* dst) const;
  // The row in place, for a device backend that writes straight into the cache.
  float* row_ptr(uint64_t row) { return reinterpret_cast<float*>(at(row)); }
  // The row's bytes whatever the format, for a writer that packs its own blocks.
  void* row_raw(uint64_t row) { return at(row); }
  const float* row_ptr(uint64_t row) const { return reinterpret_cast<const float*>(at(row)); }
  // Re-point the rows at backend-owned memory (the previous allocation is
  // released and the new block is not freed here).
  void adopt(void* p);
  // dst[i] += w * row[i]
  void axpy(uint64_t row, float w, float* dst) const;
  // sum_i row[i] * x[i]
  float dot(uint64_t row, const float* x) const;

 private:
  uint64_t stride() const {
    if (fmt_ == Format::F32) return static_cast<uint64_t>(width_) * sizeof(float);
    if (fmt_ == Format::F16) return static_cast<uint64_t>(width_) * sizeof(uint16_t);
    return static_cast<uint64_t>(blocks_) * block_bytes();
  }
  uint32_t block_bytes() const {
    return fmt_ == Format::Q4_0 ? kQ4BlockBytes : kBlockBytes;
  }
  uint8_t* at(uint64_t row);
  const uint8_t* at(uint64_t row) const;

  uint8_t* data_ = nullptr;
  bool external_ = false;
  uint64_t bytes_ = 0;
  uint64_t rows_ = 0;
  uint32_t width_ = 0;
  uint32_t blocks_ = 0;
  Format fmt_ = Format::F32;
};

}  // namespace kllm
