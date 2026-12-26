// The thread pool of the fa_video_cpu kernels.
//
// run(n, f) calls f(0..n-1) across the workers and the calling thread and
// returns when all are done.  Workers spin for a moment before they sleep: a
// kernel here is a few stages of well under a millisecond, and a condition
// variable round trip (~45 us) between them would cost more than the work.
// The spin is bounded, so an idle pool parks itself.

#ifndef FRAME_ANALYTICS_VIDEO_POOL_H
#define FRAME_ANALYTICS_VIDEO_POOL_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

namespace fav {

inline void cpu_relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
  __asm__ volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

class Pool {
 public:
  ~Pool() { shutdown(); }

  void set_threads(int n) {
    std::lock_guard<std::mutex> g(run_mu_);
    if (n < 1) n = 1;
    if (n == want_) return;
    shutdown();
    want_ = n;
  }
  int threads() const { return want_; }

  // one job at a time: a second caller queues behind the first
  void run(int n, const std::function<void(int)>& f) {
    if (n <= 0) return;
    if (n == 1 || want_ <= 1) {
      for (int i = 0; i < n; i++) f(i);
      return;
    }
    std::lock_guard<std::mutex> g(run_mu_);
    start();
    const int helpers = std::min(n - 1, (int)workers_.size());
    fn_ = &f;
    total_ = n;
    next_.store(0, std::memory_order_relaxed);
    active_.store(helpers, std::memory_order_relaxed);
    // generation and helper count travel in one atomic, so a worker can never
    // pair the generation of one job with the helper count of another.
    // seq_cst: this store and the load of parked_ must not be reordered, or a
    // worker on its way into the condition variable misses the wake-up.
    const uint64_t gen = (job_.load(std::memory_order_relaxed) >> kBits) + 1;
    job_.store((gen << kBits) | (uint64_t)helpers, std::memory_order_seq_cst);
    if (parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(m_);
      cv_.notify_all();
    }
    drain();
    for (int i = 0; i < kSpin && active_.load(std::memory_order_acquire) != 0; i++) cpu_relax();
    if (active_.load(std::memory_order_acquire) != 0) {
      std::unique_lock<std::mutex> lk(m_);
      done_.wait(lk, [&] { return active_.load(std::memory_order_acquire) == 0; });
    }
    // a task that threw (bad_alloc on a huge clip) must not reach a worker
    // thread's top level -- that is std::terminate -- so it is carried here
    // and rethrown on the calling thread, where the entry point turns it
    // into a status code
    std::exception_ptr err;
    {
      std::lock_guard<std::mutex> lk(m_);
      err = err_;
      err_ = nullptr;
    }
    if (err) std::rethrow_exception(err);
  }

 private:
  static constexpr int kSpin = 4096;
  static constexpr int kBits = 20;

  void drain() {
    for (;;) {
      const int i = next_.fetch_add(1, std::memory_order_relaxed);
      if (i >= total_) break;
      try {
        (*fn_)(i);
      } catch (...) {
        std::lock_guard<std::mutex> lk(m_);
        if (!err_) err_ = std::current_exception();
        next_.store(total_, std::memory_order_relaxed);   // skip the rest of the job
      }
    }
  }
  void worker(int id, uint64_t seen) {
    for (;;) {
      bool woke = false;
      for (int i = 0; i < kSpin && !woke; i++) {
        if (stop_.load(std::memory_order_acquire)) return;
        woke = (job_.load(std::memory_order_acquire) >> kBits) != seen;
        if (!woke) cpu_relax();
      }
      if (!woke) {
        std::unique_lock<std::mutex> lk(m_);
        parked_.fetch_add(1, std::memory_order_seq_cst);
        cv_.wait(lk, [&] {
          return stop_.load(std::memory_order_acquire) ||
                 (job_.load(std::memory_order_seq_cst) >> kBits) != seen;
        });
        parked_.fetch_sub(1, std::memory_order_seq_cst);
        if (stop_.load(std::memory_order_acquire)) return;
      }
      const uint64_t job = job_.load(std::memory_order_acquire);
      seen = job >> kBits;
      if ((uint64_t)id >= (job & ((uint64_t{1} << kBits) - 1))) continue;   // not needed
      drain();
      if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(m_);
        done_.notify_all();
      }
    }
  }
  void start() {
    if (!workers_.empty()) return;
    stop_.store(false);
    const uint64_t seen = job_.load() >> kBits;
    for (int t = 0; t + 1 < want_; t++) workers_.emplace_back([this, t, seen] { worker(t, seen); });
  }
  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_.store(true);
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
  }

  std::mutex run_mu_, m_;
  std::exception_ptr err_;
  std::condition_variable cv_, done_;
  std::vector<std::thread> workers_;
  const std::function<void(int)>* fn_ = nullptr;
  int total_ = 0, want_ = 1;
  // each written by one thread and polled by all the others: own cache lines
  alignas(64) std::atomic<int> next_{0};
  alignas(64) std::atomic<int> active_{0};
  alignas(64) std::atomic<int> parked_{0};
  alignas(64) std::atomic<uint64_t> job_{0};
  alignas(64) std::atomic<bool> stop_{false};
};

// Never destroyed: joining workers from a static destructor races with the
// interpreter shutting down around it.
inline Pool& pool() {
  static Pool* p = new Pool;
  return *p;
}

}  // namespace fav

#endif
