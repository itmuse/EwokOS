#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <utility>

#include "kllm/backend.hpp"
#include "kllm/gguf.hpp"
#include "kllm/weight_store.hpp"

namespace kllm {

// Keeps the small resident weights on the device that runs them. A CPU backend
// reads the mapping directly; a device backend gets one upload per tensor.
class TensorCache {
 public:
  explicit TensorCache(const WeightStore& store) : store_(&store) {}

  // Device pointer to `t`'s raw bytes, valid for as long as `be` lives.
  const void* get(Backend& be, const TensorInfo& t);

  // Uploads the listed resident tensors in staged batches, so the first prompt
  // does not pay one flush per tensor while its kernels are being queued.
  void preload(Backend& be, const std::vector<const TensorInfo*>& tensors);

  uint64_t uploaded_bytes() const { return uploaded_bytes_; }
  uint64_t uploads() const { return uploads_; }

 private:
  const WeightStore* store_;
  std::map<std::pair<const Backend*, const TensorInfo*>, std::unique_ptr<Buffer>> entries_;
  uint64_t uploaded_bytes_ = 0;
  uint64_t uploads_ = 0;
};

}  // namespace kllm
