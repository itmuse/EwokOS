#include "kllm/arena.hpp"

#include <cstdlib>
#include <iterator>
#include <new>
#include <stdexcept>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

namespace kllm {

namespace {
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
}  // namespace

Arena::Arena(uint64_t capacity_bytes) : capacity_(align_up(capacity_bytes, kAlign)) {
  if (capacity_ == 0) return;
  // Rounded up past the logical capacity so the end is page-aligned too; the
  // tail is slack the allocator never hands out.
  block_ = align_up(capacity_, kBaseAlign);

#if defined(__APPLE__)
  // An expert pool is read at a few hundred scattered offsets per token, so on a
  // multi-gigabyte arena the page-table walk costs more than the reads. 2 MiB
  // pages cut the entries the GPU has to translate by 512x. Apple Silicon rejects
  // VM_FLAGS_SUPERPAGE_SIZE_2MB with KERN_INVALID_ARGUMENT at every size, so
  // there this always falls through to posix_memalign and its 16 KiB pages.
  constexpr uint64_t kSuper = 2ull << 20;
  if (block_ >= kSuper) {
    vm_address_t addr = 0;
    const kern_return_t kr = vm_allocate(mach_task_self(), &addr, align_up(block_, kSuper),
                                         VM_FLAGS_ANYWHERE | VM_FLAGS_SUPERPAGE_SIZE_2MB);
    if (kr == KERN_SUCCESS) {
      base_ = reinterpret_cast<uint8_t*>(addr);
      superpage_ = true;
      block_ = align_up(block_, kSuper);
    }
  }
#endif

  if (base_ == nullptr) {
    void* p = nullptr;
    if (::posix_memalign(&p, static_cast<size_t>(kBaseAlign), static_cast<size_t>(block_)) !=
        0) {
      throw std::bad_alloc();
    }
    base_ = static_cast<uint8_t*>(p);
  }
  free_[0] = capacity_;
}

void Arena::adopt(uint8_t* p) {
  if (!external_ && !superpage_ && base_ != nullptr) std::free(base_);
  base_ = p;
  superpage_ = false;
  external_ = true;
}

void Arena::release_storage() {
  if (base_ == nullptr) return;
  if (!external_) {
#if defined(__APPLE__)
    if (superpage_) {
      vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(base_), block_);
    } else
#endif
    {
      std::free(base_);
    }
  }
  base_ = nullptr;
  block_ = 0;
  superpage_ = false;
  external_ = false;
}

void Arena::allocate_host() {
  if (base_ != nullptr) return;
  const uint64_t block = align_up(capacity_, kBaseAlign);
  void* p = nullptr;
  if (::posix_memalign(&p, static_cast<size_t>(kBaseAlign), static_cast<size_t>(block)) != 0) {
    throw std::bad_alloc();
  }
  base_ = static_cast<uint8_t*>(p);
  block_ = block;
  superpage_ = false;
  external_ = false;
}

void Arena::forget_storage() {
  base_ = nullptr;
  block_ = 0;
  superpage_ = false;
  external_ = false;
}

Arena::~Arena() {
  if (external_) return;
#if defined(__APPLE__)
  if (superpage_) {
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(base_), block_);
    return;
  }
#endif
  std::free(base_);
}

bool Arena::allocate(uint64_t bytes, uint64_t* offset) {
  const uint64_t n = align_up(bytes, kAlign);
  if (n == 0 || n > capacity_ - used_) return false;
  for (auto it = free_.begin(); it != free_.end(); ++it) {
    if (it->second < n) continue;
    const uint64_t off = it->first;
    const uint64_t rest = it->second - n;
    free_.erase(it);
    if (rest != 0) free_[off + n] = rest;
    used_ += n;
    *offset = off;
    return true;
  }
  return false;
}

void Arena::release(uint64_t offset, uint64_t bytes) {
  const uint64_t n = align_up(bytes, kAlign);
  if (n == 0 || offset + n > capacity_) {
    throw std::out_of_range("arena release outside the arena");
  }
  uint64_t off = offset;
  uint64_t len = n;

  auto next = free_.lower_bound(off);
  if (next != free_.end() && next->first == off + len) {
    len += next->second;
    free_.erase(next);
  }
  auto at = free_.lower_bound(off);
  if (at != free_.begin()) {
    auto prev = std::prev(at);
    if (prev->first + prev->second == off) {
      off = prev->first;
      len += prev->second;
      free_.erase(prev);
    }
  }
  free_[off] = len;
  used_ -= n;
}

uint64_t Arena::largest_free() const {
  uint64_t best = 0;
  for (const auto& kv : free_) best = kv.second > best ? kv.second : best;
  return best;
}

}  // namespace kllm
