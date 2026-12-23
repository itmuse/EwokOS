#include "kllm/weight_store.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__ewokos__)
#include <ewoksys/vfs.h>
#endif

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <new>
#include <stdexcept>

namespace kllm {

namespace {

constexpr uint64_t kPage = WeightStore::kDirectAlign;
// Apple Silicon's page size, which newBufferWithBytesNoCopy demands.
constexpr uint64_t kPinAlign = 16384;

uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1) / a * a; }
uint64_t align_down(uint64_t v, uint64_t a) { return v / a * a; }

std::string errno_text(const std::string& what, const std::string& path) {
  return what + " " + path + ": " + std::strerror(errno);
}

bool pread_exact_try(int fd, uint64_t offset, uint64_t len, void* dst,
                     const std::string& path) {
  uint8_t* out = static_cast<uint8_t*>(dst);
  while (len > 0) {
    const ssize_t n = ::pread(fd, out, len, static_cast<off_t>(offset));
    if (n < 0) {
      if (errno == EINTR) continue;
      if (errno == EFAULT || errno == EINVAL) return false;
      throw std::runtime_error(errno_text("pread failed on", path));
    }
    if (n == 0) throw std::runtime_error("short read (EOF) on " + path);
    out += n;
    offset += static_cast<uint64_t>(n);
    len -= static_cast<uint64_t>(n);
  }
  return true;
}

void pread_exact(int fd, uint64_t offset, uint64_t len, void* dst,
                 const std::string& path) {
  if (!pread_exact_try(fd, offset, len, dst, path))
    throw std::runtime_error(errno_text("pread failed on", path));
}

int open_direct(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error(errno_text("open failed on", path));
#if defined(O_DIRECT)
  int flags = fcntl(fd, F_GETFL);
  if (flags >= 0 && fcntl(fd, F_SETFL, flags | O_DIRECT) == 0) return fd;
  ::close(fd);
  throw std::runtime_error("O_DIRECT unavailable on " + path);
#elif defined(F_NOCACHE)
  if (fcntl(fd, F_NOCACHE, 1) == 0) return fd;
  ::close(fd);
  throw std::runtime_error("F_NOCACHE unavailable on " + path);
#else
  /* EwokOS has no O_DIRECT/F_NOCACHE: keep the buffered fd so pread() still
     satisfies the aligned path (the VFS read copies through the page cache). */
  return fd;
#endif
}

int advice_to_madv(Advice a) {
  switch (a) {
    case Advice::WillNeed: return MADV_WILLNEED;
    case Advice::DontNeed: return MADV_DONTNEED;
    case Advice::Random: return MADV_RANDOM;
    case Advice::Sequential: return MADV_SEQUENTIAL;
  }
  return MADV_NORMAL;
}

}  // namespace

void WeightStore::add_file(const std::string& path, bool mmap, bool direct) {
  const uint8_t* mem = nullptr;
  uint64_t mem_size = 0;
  if (lookup_memory_file(path, &mem, &mem_size)) {
    paths_.push_back(path);
    sizes_.push_back(mem_size);
    fds_.push_back(-1);
    direct_fds_.push_back(-1);
    maps_.push_back(const_cast<uint8_t*>(mem));
    memory_maps_.push_back(1);
    extra_read_fds_.emplace_back();
    mapped_ = true;
    return;
  }
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error(errno_text("open failed on", path));
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    ::close(fd);
    throw std::runtime_error(errno_text("fstat failed on", path));
  }
  paths_.push_back(path);
  sizes_.push_back(static_cast<uint64_t>(st.st_size));
  fds_.push_back(fd);
  direct_fds_.push_back(-1);
  maps_.push_back(nullptr);
  memory_maps_.push_back(0);
  std::vector<int> extras;
#if defined(__ewokos__)
  /* EwokOS copies VFS reads through a per-fd shared-memory bounce buffer;
   * one fd serialises concurrent prefetch workers on that bounce lock.
   * Open a few extra descriptors so each worker reaches sdfsd/NVMe on its
   * own bounce segment. */
  for (int i = 0; i < 3; ++i) {
    int efd = ::open(path.c_str(), O_RDONLY);
    if (efd >= 0) extras.push_back(efd);
  }
#endif
  extra_read_fds_.push_back(std::move(extras));

  if (mmap) {
    void* m = ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (m == MAP_FAILED) throw std::runtime_error(errno_text("mmap failed on", path));
    maps_.back() = m;
    mapped_ = true;
  }
  if (direct) {
    direct_fds_.back() = open_direct(path);
    direct_io_ = true;
  }
}

std::unique_ptr<WeightStore> WeightStore::open(const GGUFSet& set,
                                               const TensorIndex& index,
                                               const WeightStoreOptions& opt) {
  std::unique_ptr<WeightStore> ws(new WeightStore());
  for (const GGUFShard& shard : set.shards()) {
    ws->add_file(shard.path(), opt.mmap, opt.direct_io);
  }
  if (!opt.extra_file.empty()) {
    // Mapped as well as read directly: the device route addresses a pack slot
    // where it already is, so a slot the OS has paged out is faulted back in by
    // the device access instead of being copied into a pool arena.
    ws->add_file(opt.extra_file, opt.mmap, opt.direct_io);
  }
  if (opt.mmap) {
    if (opt.prefault_resident) {
      for (const TensorInfo& t : index.resident()) {
        ws->advise_tensor(t, Advice::WillNeed);
        const uint8_t* p = static_cast<const uint8_t*>(ws->tensor_data(t));
        uint64_t sum = 0;
        for (uint64_t i = 0; i < t.nbytes; i += kPage) sum += p[i];
        // Keep the loop from being optimised away without touching every page
        // twice.
        volatile uint64_t sink = sum;
        (void)sink;
        ws->prefaulted_bytes_ += t.nbytes;
      }
    }
    if (const TensorInfo* ple = index.ple_tensor()) {
      ws->advise_tensor(*ple, Advice::Random);
      // The table is read through the buffered fd, one tiny row per head per
      // token. Default read-ahead turns that into a multi-KiB random read whose
      // latency lands on the decode critical path.
#if defined(__linux__) && defined(POSIX_FADV_RANDOM)
      if (ple->shard < ws->fds_.size()) {
        ::posix_fadvise(ws->fds_[ple->shard], 0, 0, POSIX_FADV_RANDOM);
      }
#endif
    }
  }
  return ws;
}

WeightStore::~WeightStore() {
  for (size_t i = 0; i < paths_.size(); ++i) {
    const bool memory = i < memory_maps_.size() && memory_maps_[i] != 0;
    if (maps_[i] && !memory) ::munmap(maps_[i], static_cast<size_t>(sizes_[i]));
    if (direct_fds_[i] >= 0) ::close(direct_fds_[i]);
    for (int efd : extra_read_fds_[i]) ::close(efd);
    if (fds_[i] >= 0) ::close(fds_[i]);
  }
}

const void* WeightStore::map(uint32_t shard, uint64_t file_offset) const {
  if (shard >= maps_.size()) throw std::out_of_range("shard index out of range");
  if (!maps_[shard]) throw std::runtime_error("store was opened without mmap");
  if (file_offset >= sizes_[shard]) throw std::out_of_range("offset past end of shard");
  return static_cast<const uint8_t*>(maps_[shard]) + file_offset;
}

const void* WeightStore::tensor_data(const TensorInfo& t) const {
  if (t.file_offset + t.nbytes > shard_size(t.shard)) {
    throw std::out_of_range("tensor " + t.name + " extends past its shard");
  }
  return map(t.shard, t.file_offset);
}

void WeightStore::read(uint32_t shard, uint64_t file_offset, uint64_t nbytes,
                       void* dst) const {
  if (shard >= fds_.size()) throw std::out_of_range("shard index out of range");
  if (file_offset + nbytes > sizes_[shard]) {
    throw std::out_of_range("read extends past the end of the shard");
  }
  read_calls_.fetch_add(1);
  bytes_read_.fetch_add(nbytes);
  if (nbytes == 0) return;
  if (shard < memory_maps_.size() && memory_maps_[shard] != 0) {
    std::memcpy(dst, static_cast<const uint8_t*>(maps_[shard]) + file_offset,
                static_cast<size_t>(nbytes));
    return;
  }

  const std::string& path = paths_[shard];
  uint8_t* out = static_cast<uint8_t*>(dst);
  uint64_t off = file_offset;
  uint64_t left = nbytes;

#if defined(__ewokos__)
  {
    const std::vector<int>& extra = extra_read_fds_[shard];
    int fd = fds_[shard];
    if (!extra.empty()) {
      const uint32_t pick = fd_rr_.fetch_add(1, std::memory_order_relaxed) %
                            static_cast<uint32_t>(extra.size() + 1);
      if (pick != 0) fd = extra[pick - 1];
    }
    pread_exact(fd, off, left, out, path);
    return;
  }
#endif
  const bool direct = direct_io_ && is_aligned(dst);
  if (direct) {
    // O_DIRECT needs a block-aligned file offset, length and destination. The
    // ragged head and tail are small enough that the page cache does not care.
    const uint64_t head = off & (kPage - 1);
    if (head != 0) {
      const uint64_t hn = std::min(kPage - head, left);
      pread_exact(fds_[shard], off, hn, out, path);
      off += hn;
      out += hn;
      left -= hn;
    }
    const uint64_t mid = align_down(left, kPage);
    if (mid != 0) {
      // O_DIRECT cannot pin driver-mapped Vulkan allocations (RADV returns
      // EFAULT), so such destinations fall back to the buffered descriptor.
      if (!pread_exact_try(direct_fds_[shard], off, mid, out, path))
        pread_exact(fds_[shard], off, mid, out, path);
      off += mid;
      out += mid;
      left -= mid;
    }
  }
  if (left != 0) pread_exact(fds_[shard], off, left, out, path);
}

bool WeightStore::read_dma(uint32_t shard, uint64_t file_offset, uint64_t nbytes,
                           void* dst) const {
  if (shard < memory_maps_.size() && memory_maps_[shard] != 0) {
    if (file_offset + nbytes > sizes_[shard]) return false;
    std::memcpy(dst, static_cast<const uint8_t*>(maps_[shard]) + file_offset,
                static_cast<size_t>(nbytes));
    return true;
  }
#if defined(__ewokos__)
  if (shard >= fds_.size() || file_offset + nbytes > sizes_[shard]) return false;
  const std::vector<int>& extra = extra_read_fds_[shard];
  int fd = fds_[shard];
  if (!extra.empty()) {
    const uint32_t pick = fd_rr_.fetch_add(1, std::memory_order_relaxed) %
                          static_cast<uint32_t>(extra.size() + 1);
    if (pick != 0) fd = extra[pick - 1];
  }
  fsinfo_t info;
  if (vfs_get_by_fd(fd, &info) != 0) return false;
  uint8_t* out = static_cast<uint8_t*>(dst);
  uint64_t off = file_offset;
  uint64_t left = nbytes;
  while (left > 0) {
    const int n = vfs_pread_dma(fd, &info, out, static_cast<uint32_t>(left),
                                static_cast<off_t>(off));
    if (n <= 0) return false;
    out += n;
    off += static_cast<uint64_t>(n);
    left -= static_cast<uint64_t>(n);
  }
  return true;
#else
  (void)shard; (void)file_offset; (void)nbytes; (void)dst;
  return false;
#endif
}

void WeightStore::read(const ExpertEntry& e, void* dst) const {
  if (e.contiguous()) {
    read(e.whole(), dst);
    return;
  }
  uint8_t* out = static_cast<uint8_t*>(dst);
  read(e.gate, out);
  out += e.gate.nbytes;
  read(e.up, out);
  out += e.up.nbytes;
  read(e.down, out);
}

void WeightStore::advise(uint32_t shard, uint64_t file_offset, uint64_t nbytes,
                         Advice a) const {
  if (shard >= maps_.size() || !maps_[shard]) return;
  if (shard < memory_maps_.size() && memory_maps_[shard] != 0) return;
  if (nbytes == 0 || file_offset >= sizes_[shard]) return;
  const uint64_t start = align_down(file_offset, kPage);
  const uint64_t end = align_up(std::min(file_offset + nbytes, sizes_[shard]), kPage);
  ::madvise(static_cast<uint8_t*>(maps_[shard]) + start,
            static_cast<size_t>(end - start), advice_to_madv(a));
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
  if (a == Advice::DontNeed && shard < fds_.size() && fds_[shard] >= 0) {
    ::posix_fadvise(fds_[shard], static_cast<off_t>(start),
                    static_cast<off_t>(end - start), POSIX_FADV_DONTNEED);
  }
#endif
}

void WeightStore::advise_tensor(const TensorInfo& t, Advice a) const {
  advise(t.shard, t.file_offset, t.nbytes, a);
}

void WeightStore::advise_expert(const ExpertEntry& e, Advice a) const {
  advise(e.gate.shard, e.gate.file_offset, e.gate.nbytes, a);
  advise(e.up.shard, e.up.file_offset, e.up.nbytes, a);
  advise(e.down.shard, e.down.file_offset, e.down.nbytes, a);
}

uint64_t WeightStore::shard_size(uint32_t shard) const {
  if (shard >= sizes_.size()) throw std::out_of_range("shard index out of range");
  return sizes_[shard];
}

void* WeightStore::alloc_aligned(uint64_t bytes) {
  // Padded to the Metal page size so a backend can wrap the block without a
  // copy; kDirectAlign alignment still holds for O_DIRECT reads.
  const size_t n = static_cast<size_t>(align_up(bytes, kPinAlign));
  void* p = nullptr;
  if (::posix_memalign(&p, static_cast<size_t>(kPinAlign), n) != 0) {
    throw std::bad_alloc();
  }
  return p;
}

void WeightStore::free_aligned(void* p) { std::free(p); }

}  // namespace kllm
