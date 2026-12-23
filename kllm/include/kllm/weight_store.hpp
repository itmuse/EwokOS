#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "kllm/gguf.hpp"
#include "kllm/tensor_index.hpp"

namespace kllm {

enum class Advice { WillNeed, DontNeed, Random, Sequential };

struct WeightStoreOptions {
  // Map the shards; required for map() / tensor_data().
  bool mmap = true;
  // Serve reads through a second descriptor that bypasses the page cache
  // (O_DIRECT on Linux, F_NOCACHE on macOS). Without it 2 MB expert fetches
  // fill the page cache and squeeze the hot cache's own memory.
  bool direct_io = true;
  // Touch every resident tensor page at open so those weights are RAM-backed
  // before the first token.
  bool prefault_resident = true;
  // A read-only file appended after the GGUF shards and served by read() only.
  // The expert pack uses it: its 10 GB must not be mapped, and none of it is a
  // resident tensor.
  std::string extra_file;
};

// Read-only access to the model bytes. Resident weights are mapped and
// prefaulted; expert weights and the n-gram table stay on disk.
class WeightStore {
 public:
  static constexpr uint64_t kDirectAlign = 4096;

  static std::unique_ptr<WeightStore> open(const GGUFSet& set,
                                           const TensorIndex& index,
                                           const WeightStoreOptions& opt = {});

  ~WeightStore();
  WeightStore(const WeightStore&) = delete;
  WeightStore& operator=(const WeightStore&) = delete;

  // Zero-copy pointer into the mapping. Valid while the store is open.
  const void* map(uint32_t shard, uint64_t file_offset) const;
  const void* tensor_data(const TensorInfo& t) const;
  bool mapped() const { return mapped_; }

  // Copies [file_offset, file_offset + nbytes) of `shard` into dst. dst should
  // be kDirectAlign-aligned to take the direct path; an unaligned buffer still
  // works but goes through the page cache.
  void read(uint32_t shard, uint64_t file_offset, uint64_t nbytes, void* dst) const;
  // EwokOS fast path: reads into a DMA-cached staging buffer, letting
  // sdfsd/NVMe fill it directly (zero copy through the VFS shm bounce).
  bool read_dma(uint32_t shard, uint64_t file_offset, uint64_t nbytes, void* dst) const;
  void read(const ExpertRange& r, void* dst) const {
    read(r.shard, r.file_offset, r.nbytes, dst);
  }
  // Reads gate, up and down back to back into one buffer.
  void read(const ExpertEntry& e, void* dst) const;

  void advise(uint32_t shard, uint64_t file_offset, uint64_t nbytes, Advice a) const;
  void advise_tensor(const TensorInfo& t, Advice a) const;
  void advise_expert(const ExpertEntry& e, Advice a) const;

  uint32_t shard_count() const { return static_cast<uint32_t>(sizes_.size()); }
  uint64_t shard_size(uint32_t shard) const;
  int buffered_fd(uint32_t shard) const { return fds_.at(shard); }
  uint64_t prefaulted_bytes() const { return prefaulted_bytes_; }
  bool direct_io() const { return direct_io_; }

  uint64_t read_calls() const { return read_calls_.load(); }
  uint64_t bytes_read() const { return bytes_read_.load(); }

  static void* alloc_aligned(uint64_t bytes);
  static void free_aligned(void* p);
  static bool is_aligned(const void* p) {
    return reinterpret_cast<uintptr_t>(p) % kDirectAlign == 0;
  }

 private:
  WeightStore() = default;

  // Appends one file as the next shard index. `mmap` false leaves map() unable
  // to serve it, which is what the expert pack wants.
  void add_file(const std::string& path, bool mmap, bool direct);

  std::vector<std::string> paths_;
  std::vector<uint64_t> sizes_;
  std::vector<int> fds_;
  std::vector<int> direct_fds_;
  std::vector<std::vector<int>> extra_read_fds_;
  mutable std::atomic<uint32_t> fd_rr_{0};
  std::vector<void*> maps_;
  std::vector<uint8_t> memory_maps_;
  bool direct_io_ = false;
  uint64_t prefaulted_bytes_ = 0;
  bool mapped_ = false;
  mutable std::atomic<uint64_t> read_calls_{0};
  mutable std::atomic<uint64_t> bytes_read_{0};
};

}  // namespace kllm
