#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "kllm/weight_store.hpp"

namespace kllm {

struct PrefetchStats {
  uint64_t jobs = 0;
  uint64_t bytes = 0;
  uint64_t errors = 0;
  uint64_t background = 0;
  double io_seconds = 0.0;    // summed over workers
  // Wall time during which at least one job was queued or in flight. This, not
  // io_seconds, is the denominator for the bandwidth the device delivered.
  double busy_seconds = 0.0;
};

class ReadTicket {
 public:
  bool ready() const;
  // Waits for every part and rethrows the first read error, without consuming it.
  void wait();

 private:
  friend class Prefetcher;
  explicit ReadTicket(size_t parts) : remaining_(parts) {}
  bool complete(std::exception_ptr err);

  std::atomic<bool> ready_{false};
  std::mutex mu_;
  std::condition_variable cv_;
  size_t remaining_;
  std::exception_ptr error_;
};

// Fixed-depth reader for expert weights.
//
// A single thread tops out near 2.6 GB/s on this NVMe while four reach ~8 GB/s,
// so expert fetches are issued from several threads at once. The pool is the
// portable choice: the same code runs on macOS, where io_uring does not exist.
//
// Two lanes share the workers. A foreground read is one the caller is waiting
// on, so wait_idle() covers it and workers always take it first. A background
// read is a speculative pre-warm nobody is waiting on: it never blocks
// wait_idle(), its failure is reported through its own callback instead of an
// exception, and wait_all() is the only way to be sure it has landed.
class Prefetcher {
 public:
  Prefetcher(const WeightStore& store, int depth);
  ~Prefetcher();
  Prefetcher(const Prefetcher&) = delete;
  Prefetcher& operator=(const Prefetcher&) = delete;

  // Queues a read into dst, which must stay valid until wait_idle() returns.
  void submit(const ExpertRange& r, void* dst);
  void submit(const ExpertEntry& e, void* dst);

  // dst must stay valid until the ticket is ready; only ticket.wait() reports errors.
  std::shared_ptr<ReadTicket> submit_tracked(const ExpertEntry& e, void* dst,
                                             bool background = false);
  // Waits for any ticket from this reader to be ready, without rethrowing errors.
  void wait_any(const std::vector<std::shared_ptr<ReadTicket>>& tickets);

  // Queues a speculative read. `on_done` runs on the worker that did the read,
  // with false when the read failed, and dst must stay valid until then.
  void submit_background(const ExpertEntry& e, void* dst, std::function<void(bool)> on_done);

  // Reads ranges[i] into base + i * stride and waits for all of them. On Linux
  // the batch goes through io_uring so small scattered rows do not pay a worker
  // pool wake-up each; elsewhere it queues on the workers like submit().
  void read_rows(const ExpertRange* ranges, void* base, uint64_t stride, size_t n);

  // Blocks until every foreground read has finished. Rethrows the first error
  // from an untracked foreground read.
  void wait_idle();
  // Blocks until both lanes are empty.
  void wait_all();

  size_t pending() const;
  size_t background_pending() const;
  int depth() const { return static_cast<int>(workers_.size()); }
  PrefetchStats stats() const;

 private:
  struct Job {
    uint32_t shard;
    uint64_t file_offset;
    uint64_t nbytes;
    void* dst;
    std::function<void(bool)> on_done;
    std::shared_ptr<ReadTicket> ticket;
  };

  void worker_loop();
  void push(Job&& job, bool background);

  const WeightStore& store_;
  std::vector<std::thread> workers_;
  mutable std::mutex mu_;
  std::condition_variable cv_work_;
  std::condition_variable cv_idle_;
  std::deque<Job> queue_;
  std::deque<Job> bg_queue_;
  size_t in_flight_ = 0;
  size_t bg_in_flight_ = 0;
  bool stop_ = false;
  std::exception_ptr error_;
  bool busy_ = false;
  std::chrono::steady_clock::time_point busy_since_{};
  uint64_t busy_ns_ = 0;
  std::atomic<uint64_t> jobs_{0};
  std::atomic<uint64_t> bytes_{0};
  std::atomic<uint64_t> errors_{0};
  std::atomic<uint64_t> background_{0};
  std::atomic<uint64_t> io_ns_{0};
  void* ring_ = nullptr;
};

}  // namespace kllm
