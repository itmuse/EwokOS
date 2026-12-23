#pragma once

#include <cstdint>
#include <map>

namespace kllm {

// Page-aligned bump/free-list allocator over one contiguous block. The expert
// hot cache carves its slots out of a single arena so the budget is a hard cap
// and slot addresses stay stable for the lifetime of an entry.
class Arena {
 public:
  static constexpr uint64_t kAlign = 4096;
  // The block itself is aligned and padded to the Metal page size so a backend
  // can wrap it without a copy; slots are still rounded to kAlign.
  static constexpr uint64_t kBaseAlign = 16384;

  explicit Arena(uint64_t capacity_bytes);
  ~Arena();
  Arena(const Arena&) = delete;
  Arena& operator=(const Arena&) = delete;

  // First fit over the free list. `bytes` is rounded up to kAlign; release()
  // must be called with the same value.
  bool allocate(uint64_t bytes, uint64_t* offset);
  void release(uint64_t offset, uint64_t bytes);

  uint8_t* base() const { return base_; }
  // Replace the backing block with memory owned by someone else (a backend
  // allocation the GPU can address without host-pointer import).
  void adopt(uint8_t* p);
  // Drop the backing block but keep the capacity and free list, so a pool can
  // move its layer arenas to another backing store without changing their sizes.
  void release_storage();
  // Allocate a fresh host backing block after release_storage()/mapped reuse.
  void allocate_host();
  // Forget the backing block after the caller unmapped it externally.
  void forget_storage();
  uint64_t capacity() const { return capacity_; }
  uint64_t used() const { return used_; }
  uint64_t largest_free() const;

 private:
  uint8_t* base_ = nullptr;
  uint64_t capacity_ = 0;
  uint64_t used_ = 0;
  uint64_t block_ = 0;                 // bytes actually reserved, for the free path
  bool superpage_ = false;             // reserved through vm_allocate, not malloc
  bool external_ = false;
  std::map<uint64_t, uint64_t> free_;  // offset -> length, coalesced
};

}  // namespace kllm
