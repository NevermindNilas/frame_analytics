// The thread pool of the fa_video_cpu kernels.
//
// run(n, f) calls f(0..n-1) across the workers and the calling thread and
// returns when all are done.  Workers spin for a moment before they sleep: a
// kernel here is a few stages of well under a millisecond, and a condition
// variable round trip (~45 us) between them would cost more than the work.
// The spin is bounded, so an idle pool parks itself.
//
// The size follows torch.set_num_threads (_video_native.py passes it on), and
// a forked child, which has none of its parent's threads, builds a new pool.

#ifndef FRAME_ANALYTICS_VIDEO_POOL_H
#define FRAME_ANALYTICS_VIDEO_POOL_H

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <pthread.h>
#endif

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
  // threads a job uses at most, the caller included
  int threads() const { return want_.load(std::memory_order_relaxed) + 1; }

  // takes effect between jobs
  void set_threads(int n) {
    std::lock_guard<std::mutex> g(run_mu_);
    n = std::max(n - 1, 0);
    {
      std::lock_guard<std::mutex> lk(m_);
      want_.store(n, std::memory_order_relaxed);
      cv_.notify_all();
    }
    for (; (int)workers_.size() > n; workers_.pop_back()) workers_.back().join();
    // from the current generation on: a worker must not join a finished job
    const uint64_t seen = job_.load(std::memory_order_relaxed) >> kBits;
    try {
      while ((int)workers_.size() < n) {
        const int id = (int)workers_.size();
        workers_.emplace_back([this, id, seen] { worker(id, seen); });
      }
    } catch (const std::system_error&) {
      // no more threads to be had (a container's pid limit): work with these
      want_.store((int)workers_.size(), std::memory_order_relaxed);
    }
  }

  // one job at a time: a second caller queues behind the first
  void run(int n, const std::function<void(int)>& f) {
    if (n <= 0) return;
    if (n == 1 || threads() == 1) {
      for (int i = 0; i < n; i++) f(i);
      return;
    }
    std::lock_guard<std::mutex> g(run_mu_);
    const int helpers = std::min(n, threads()) - 1;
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
    const auto surplus = [&] { return id >= want_.load(std::memory_order_relaxed); };
    for (;;) {
      bool woke = false;
      for (int i = 0; i < kSpin && !woke; i++) {
        if (surplus()) return;
        woke = (job_.load(std::memory_order_acquire) >> kBits) != seen;
        if (!woke) cpu_relax();
      }
      if (!woke) {
        std::unique_lock<std::mutex> lk(m_);
        parked_.fetch_add(1, std::memory_order_seq_cst);
        cv_.wait(lk, [&] {
          return surplus() || (job_.load(std::memory_order_seq_cst) >> kBits) != seen;
        });
        parked_.fetch_sub(1, std::memory_order_seq_cst);
        if (surplus()) return;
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

  std::mutex run_mu_, m_;
  std::exception_ptr err_;
  std::condition_variable cv_, done_;
  std::vector<std::thread> workers_;
  const std::function<void(int)>* fn_ = nullptr;
  int total_ = 0;
  std::atomic<int> want_{0};  // workers; changes only between jobs
  // each written by one thread and polled by all the others: own cache lines
  alignas(64) std::atomic<int> next_{0};
  alignas(64) std::atomic<int> active_{0};
  alignas(64) std::atomic<int> parked_{0};
  alignas(64) std::atomic<uint64_t> job_{0};
};

// Never destroyed: joining workers from a static destructor races with the
// interpreter shutting down around it.
struct PoolSlot {
  std::atomic<Pool*> pool{nullptr};
  std::atomic<int> threads{1};
  std::mutex* mu = new std::mutex;   // guards building it
};
inline PoolSlot& pool_slot() {
  static PoolSlot* s = new PoolSlot;
  return *s;
}

inline Pool& pool() {
  PoolSlot& s = pool_slot();
  Pool* p = s.pool.load(std::memory_order_acquire);
  if (!p) {
    std::lock_guard<std::mutex> g(*s.mu);
    p = s.pool.load(std::memory_order_relaxed);
    if (!p) {
      p = new Pool;
      p->set_threads(s.threads.load(std::memory_order_relaxed));
      s.pool.store(p, std::memory_order_release);
    }
  }
  return *p;
}

inline void set_num_threads(int n) {
  pool_slot().threads.store(n, std::memory_order_relaxed);
  pool().set_threads(n);
}

#if !defined(_WIN32)
// The child drops its copy of the pool, whose locks may be held.  Hooked when
// the library loads, so that no fork can fall between a lock and the hook.
struct ForkHook {
  ForkHook() {
    pool_slot();
    pthread_atfork(nullptr, nullptr, [] {
      pool_slot().pool.store(nullptr, std::memory_order_relaxed);
      pool_slot().mu = new std::mutex;
    });
  }
};
static const ForkHook fork_hook;
#endif

}  // namespace fav

#endif
