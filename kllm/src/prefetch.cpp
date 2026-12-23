#include "kllm/prefetch.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__ewokos__)
#include <ewoksys/dma.h>
#endif

#if defined(__linux__)
#include <linux/io_uring.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#if defined(__NR_io_uring_setup)
#define KLLM_HAVE_IO_URING 1
#endif
#endif

namespace kllm {

namespace {

#if defined(KLLM_HAVE_IO_URING)
struct PrefetchRing {
  int fd = -1;
  unsigned* sq_head = nullptr;
  unsigned* sq_tail = nullptr;
  unsigned* sq_mask = nullptr;
  unsigned* sq_array = nullptr;
  io_uring_sqe* sqes = nullptr;
  unsigned* cq_head = nullptr;
  unsigned* cq_tail = nullptr;
  unsigned* cq_mask = nullptr;
  io_uring_cqe* cqes = nullptr;
  void* sq_ptr = nullptr;
  void* cq_ptr = nullptr;
  size_t sq_sz = 0;
  size_t cq_sz = 0;
  unsigned entries = 0;
};

PrefetchRing* ring_init(unsigned entries) {
  auto* r = new PrefetchRing();
  io_uring_params p{};
  r->fd = static_cast<int>(::syscall(__NR_io_uring_setup, entries, &p));
  if (r->fd < 0) {
    delete r;
    return nullptr;
  }
  r->entries = p.sq_entries;
  r->sq_sz = p.sq_off.array + p.sq_entries * sizeof(unsigned);
  r->cq_sz = p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe);
  r->sq_ptr = ::mmap(nullptr, r->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd,
                     IORING_OFF_SQ_RING);
  r->cq_ptr = ::mmap(nullptr, r->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, r->fd,
                     IORING_OFF_CQ_RING);
  r->sqes = static_cast<io_uring_sqe*>(
      ::mmap(nullptr, p.sq_entries * sizeof(io_uring_sqe), PROT_READ | PROT_WRITE,
             MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES));
  if (r->sq_ptr == MAP_FAILED || r->cq_ptr == MAP_FAILED || r->sqes == MAP_FAILED) {
    ::close(r->fd);
    delete r;
    return nullptr;
  }
  auto* sq = static_cast<unsigned char*>(r->sq_ptr);
  auto* cq = static_cast<unsigned char*>(r->cq_ptr);
  r->sq_head = reinterpret_cast<unsigned*>(sq + p.sq_off.head);
  r->sq_tail = reinterpret_cast<unsigned*>(sq + p.sq_off.tail);
  r->sq_mask = reinterpret_cast<unsigned*>(sq + p.sq_off.ring_mask);
  r->sq_array = reinterpret_cast<unsigned*>(sq + p.sq_off.array);
  r->cq_head = reinterpret_cast<unsigned*>(cq + p.cq_off.head);
  r->cq_tail = reinterpret_cast<unsigned*>(cq + p.cq_off.tail);
  r->cq_mask = reinterpret_cast<unsigned*>(cq + p.cq_off.ring_mask);
  r->cqes = reinterpret_cast<io_uring_cqe*>(cq + p.cq_off.cqes);
  return r;
}

void ring_free(PrefetchRing* r) {
  if (r == nullptr) return;
  if (r->sq_ptr && r->sq_ptr != MAP_FAILED) ::munmap(r->sq_ptr, r->sq_sz);
  if (r->cq_ptr && r->cq_ptr != MAP_FAILED) ::munmap(r->cq_ptr, r->cq_sz);
  if (r->sqes && r->sqes != MAP_FAILED) {
    ::munmap(r->sqes, r->entries * sizeof(io_uring_sqe));
  }
  if (r->fd >= 0) ::close(r->fd);
  delete r;
}

struct RingRead {
  int fd;
  uint64_t offset;
  uint64_t nbytes;
  void* dst;
};
#endif

// A non-contiguous expert is three reads, so the caller's callback fires once,
// after the last of them, with the worst outcome.
struct Fanout {
  std::atomic<uint32_t> left{0};
  std::atomic<bool> ok{true};
  std::function<void(bool)> done;
};

}  // namespace

bool ReadTicket::ready() const { return ready_.load(std::memory_order_acquire); }

void ReadTicket::wait() {
  std::exception_ptr err;
  {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this] { return ready(); });
    err = error_;
  }
  if (err) std::rethrow_exception(err);
}

bool ReadTicket::complete(std::exception_ptr err) {
  std::lock_guard<std::mutex> lock(mu_);
  if (err && !error_) error_ = err;
  if (--remaining_ != 0) return false;
  ready_.store(true, std::memory_order_release);
  cv_.notify_all();
  return true;
}

Prefetcher::Prefetcher(const WeightStore& store, int depth) : store_(store) {
  if (depth < 1) depth = 1;
  workers_.reserve(static_cast<size_t>(depth));
  for (int i = 0; i < depth; ++i) {
    workers_.emplace_back([this] { worker_loop(); });
  }
}

Prefetcher::~Prefetcher() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  cv_work_.notify_all();
  for (std::thread& t : workers_) t.join();
#if defined(KLLM_HAVE_IO_URING)
  ring_free(static_cast<PrefetchRing*>(ring_));
  ring_ = nullptr;
#endif
}

void Prefetcher::read_rows(const ExpertRange* ranges, void* base, uint64_t stride, size_t n) {
  if (n == 0) return;
  for (size_t i = 0; i < n; ++i) {
    if (ranges[i].shard >= store_.shard_count()) throw std::out_of_range("shard index out of range");
    if (ranges[i].file_offset + ranges[i].nbytes > store_.shard_size(ranges[i].shard)) {
      throw std::out_of_range("read extends past the end of the shard");
    }
  }
#if defined(KLLM_HAVE_IO_URING)
  auto* ring = static_cast<PrefetchRing*>(ring_);
  if (ring == nullptr) {
    ring = ring_init(64);
    ring_ = ring;
  }
  if (ring != nullptr) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<RingRead> reads(n);
    uint64_t total_bytes = 0;
    for (size_t i = 0; i < n; ++i) {
      reads[i] = RingRead{store_.buffered_fd(ranges[i].shard), ranges[i].file_offset,
                          ranges[i].nbytes,
                          static_cast<uint8_t*>(base) + i * stride};
      total_bytes += ranges[i].nbytes;
    }
    size_t done = 0;
    while (done < n) {
      const size_t chunk = std::min<size_t>(n - done, ring->entries);
      unsigned tail = __atomic_load_n(ring->sq_tail, __ATOMIC_RELAXED);
      for (size_t i = 0; i < chunk; ++i) {
        const RingRead& rd = reads[done + i];
        const unsigned slot = tail & *ring->sq_mask;
        io_uring_sqe* sqe = &ring->sqes[slot];
        std::memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ;
        sqe->fd = rd.fd;
        sqe->off = rd.offset;
        sqe->addr = reinterpret_cast<uint64_t>(rd.dst);
        sqe->len = static_cast<uint32_t>(rd.nbytes);
        sqe->user_data = i;
        ring->sq_array[slot] = slot;
        ++tail;
      }
      __atomic_store_n(ring->sq_tail, tail, __ATOMIC_RELEASE);
      unsigned to_submit = static_cast<unsigned>(chunk);
      unsigned got = 0;
      while (got < chunk) {
        const int ret = static_cast<int>(::syscall(__NR_io_uring_enter, ring->fd, to_submit,
                                                   chunk - got, IORING_ENTER_GETEVENTS, nullptr,
                                                   0));
        if (ret < 0) {
          if (errno == EINTR) continue;
          throw std::runtime_error("io_uring_enter failed: " + std::string(std::strerror(errno)));
        }
        to_submit = 0;
        unsigned head = __atomic_load_n(ring->cq_head, __ATOMIC_ACQUIRE);
        const unsigned ct = __atomic_load_n(ring->cq_tail, __ATOMIC_ACQUIRE);
        while (head != ct) {
          const io_uring_cqe* cqe = &ring->cqes[head & *ring->cq_mask];
          const RingRead& rd = reads[done + cqe->user_data];
          if (cqe->res < 0) {
            __atomic_store_n(ring->cq_head, head + 1, __ATOMIC_RELEASE);
            throw std::runtime_error(std::string("io_uring read failed: ") +
                                     std::strerror(-cqe->res));
          }
          if (static_cast<uint64_t>(cqe->res) != rd.nbytes) {
            __atomic_store_n(ring->cq_head, head + 1, __ATOMIC_RELEASE);
            throw std::runtime_error("io_uring short read");
          }
          ++got;
          ++head;
        }
        __atomic_store_n(ring->cq_head, head, __ATOMIC_RELEASE);
      }
      done += chunk;
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
    jobs_.fetch_add(n);
    bytes_.fetch_add(total_bytes);
    io_ns_.fetch_add(static_cast<uint64_t>(ns));
    {
      std::lock_guard<std::mutex> lock(mu_);
      busy_ns_ += static_cast<uint64_t>(ns);
    }
    return;
  }
#endif
  for (size_t i = 0; i < n; ++i) {
    submit(ranges[i], static_cast<uint8_t*>(base) + i * stride);
  }
  wait_idle();
}

void Prefetcher::push(Job&& job, bool background) {
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (!busy_) {
      busy_ = true;
      busy_since_ = std::chrono::steady_clock::now();
    }
    if (background) {
      bg_queue_.push_back(std::move(job));
      ++bg_in_flight_;
    } else {
      queue_.push_back(std::move(job));
      ++in_flight_;
    }
  }
  cv_work_.notify_one();
}

void Prefetcher::submit(const ExpertRange& r, void* dst) {
  push(Job{r.shard, r.file_offset, r.nbytes, dst, nullptr, nullptr}, false);
}

void Prefetcher::submit(const ExpertEntry& e, void* dst) {
  if (e.contiguous()) {
    submit(e.whole(), dst);
    return;
  }
  uint8_t* out = static_cast<uint8_t*>(dst);
  submit(e.gate, out);
  submit(e.up, out + e.gate.nbytes);
  submit(e.down, out + e.gate.nbytes + e.up.nbytes);
}

std::shared_ptr<ReadTicket> Prefetcher::submit_tracked(const ExpertEntry& e, void* dst,
                                                        bool background) {
  const bool contiguous = e.contiguous();
  std::shared_ptr<ReadTicket> ticket(new ReadTicket(contiguous ? 1 : 3));
  if (contiguous) {
    const ExpertRange r = e.whole();
    push(Job{r.shard, r.file_offset, r.nbytes, dst, nullptr, ticket}, background);
  } else {
    uint8_t* out = static_cast<uint8_t*>(dst);
    const ExpertRange parts[] = {e.gate, e.up, e.down};
    uint64_t off = 0;
    for (const ExpertRange& r : parts) {
      push(Job{r.shard, r.file_offset, r.nbytes, out + off, nullptr, ticket}, background);
      off += r.nbytes;
    }
  }
  return ticket;
}

void Prefetcher::wait_any(const std::vector<std::shared_ptr<ReadTicket>>& tickets) {
  if (tickets.empty()) return;
  std::unique_lock<std::mutex> lock(mu_);
  cv_idle_.wait(lock, [&tickets] {
    return std::any_of(tickets.begin(), tickets.end(),
                       [](const std::shared_ptr<ReadTicket>& ticket) {
                         return ticket && ticket->ready();
                       });
  });
}

void Prefetcher::submit_background(const ExpertEntry& e, void* dst,
                                   std::function<void(bool)> on_done) {
  if (!e.contiguous()) {
    auto state = std::make_shared<Fanout>();
    state->done = std::move(on_done);
    state->left.store(3);
    auto part = [state](bool ok) {
      if (!ok) state->ok.store(false);
      if (state->left.fetch_sub(1) == 1 && state->done) state->done(state->ok.load());
    };
    uint8_t* out = static_cast<uint8_t*>(dst);
    const ExpertRange parts[3] = {e.gate, e.up, e.down};
    uint64_t off = 0;
    for (const ExpertRange& r : parts) {
      push(Job{r.shard, r.file_offset, r.nbytes, out + off, part, nullptr}, true);
      off += r.nbytes;
    }
    return;
  }
  const ExpertRange w = e.whole();
  push(Job{w.shard, w.file_offset, w.nbytes, dst, std::move(on_done), nullptr}, true);
}

void Prefetcher::worker_loop() {
#if defined(__ewokos__)
  constexpr uint32_t kDmaStage = 2u * 1024u * 1024u;
  void* dma_stage = reinterpret_cast<void*>(dma_alloc_cached(kDmaStage));
#endif
  for (;;) {
    Job job{};
    bool background = false;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_work_.wait(lock,
                    [this] { return stop_ || !queue_.empty() || !bg_queue_.empty(); });
      if (queue_.empty() && bg_queue_.empty()) return;  // stop_ and drained
      if (!queue_.empty()) {
        job = std::move(queue_.front());
        queue_.pop_front();
      } else {
        job = std::move(bg_queue_.front());
        bg_queue_.pop_front();
        background = true;
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    std::exception_ptr err;
    try {
      bool done_dma = false;
#if defined(__ewokos__)
      if (dma_stage != nullptr && job.nbytes >= (128u * 1024u) &&
          job.nbytes <= kDmaStage && (job.file_offset & 4095u) == 0 &&
          (job.nbytes & 4095u) == 0) {
        ewokos_addr_t phys = 0;
        if (dma_range_cached((ewokos_addr_t)job.dst, static_cast<uint32_t>(job.nbytes),
                             &phys)) {
          if (store_.read_dma(job.shard, job.file_offset, job.nbytes, job.dst)) {
            done_dma = true;
          }
        }
        if (!done_dma &&
            store_.read_dma(job.shard, job.file_offset, job.nbytes, dma_stage)) {
          std::memcpy(job.dst, dma_stage, static_cast<size_t>(job.nbytes));
          done_dma = true;
        }
      }
#endif
      if (!done_dma) store_.read(job.shard, job.file_offset, job.nbytes, job.dst);
    } catch (...) {
      err = std::current_exception();
    }
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

    jobs_.fetch_add(1);
    bytes_.fetch_add(job.nbytes);
    io_ns_.fetch_add(static_cast<uint64_t>(ns));
    if (background) background_.fetch_add(1);
    if (err) errors_.fetch_add(1);

    // Tracked reads report on their ticket, speculative reads on their callback.
    if (job.on_done) {
      try {
        job.on_done(err == nullptr);
      } catch (...) {
      }
    } else if (err && !job.ticket) {
      std::lock_guard<std::mutex> lock(mu_);
      if (!error_) error_ = err;
    }

    {
      std::lock_guard<std::mutex> lock(mu_);
      // Publish under mu_ so wait_any cannot miss the completion notification.
      const bool ticket_ready = job.ticket && job.ticket->complete(err);
      if (background) {
        --bg_in_flight_;
      } else {
        --in_flight_;
      }
      if (in_flight_ == 0 && bg_in_flight_ == 0) {
        if (busy_) {
          busy_ns_ += static_cast<uint64_t>(
              std::chrono::duration_cast<std::chrono::nanoseconds>(
                  std::chrono::steady_clock::now() - busy_since_)
                  .count());
          busy_ = false;
        }
      }
      if (in_flight_ == 0 || ticket_ready) cv_idle_.notify_all();
    }
  }
#if defined(__ewokos__)
  if (dma_stage != nullptr)
    dma_free(reinterpret_cast<ewokos_addr_t>(dma_stage));
#endif
}

void Prefetcher::wait_idle() {
  std::exception_ptr err;
  {
    std::unique_lock<std::mutex> lock(mu_);
    cv_idle_.wait(lock, [this] { return in_flight_ == 0; });
    err = error_;
    error_ = nullptr;
  }
  if (err) std::rethrow_exception(err);
}

void Prefetcher::wait_all() {
  std::exception_ptr err;
  {
    std::unique_lock<std::mutex> lock(mu_);
    cv_idle_.wait(lock, [this] { return in_flight_ == 0 && bg_in_flight_ == 0; });
    err = error_;
    error_ = nullptr;
  }
  if (err) std::rethrow_exception(err);
}

size_t Prefetcher::pending() const {
  std::lock_guard<std::mutex> lock(mu_);
  return in_flight_;
}

size_t Prefetcher::background_pending() const {
  std::lock_guard<std::mutex> lock(mu_);
  return bg_in_flight_;
}

PrefetchStats Prefetcher::stats() const {
  PrefetchStats s;
  s.jobs = jobs_.load();
  s.bytes = bytes_.load();
  s.errors = errors_.load();
  s.background = background_.load();
  s.io_seconds = static_cast<double>(io_ns_.load()) / 1e9;
  {
    std::lock_guard<std::mutex> lock(mu_);
    s.busy_seconds = static_cast<double>(busy_ns_) / 1e9;
  }
  return s;
}

}  // namespace kllm
