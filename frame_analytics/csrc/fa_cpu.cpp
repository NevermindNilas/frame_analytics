// CPU kernels for frame_analytics, behind the C ABI in fa_abi.h.
//
// Same structural trick as the CUDA path: the 11x11 Gaussian is separable and
// the expectation planes are produced in one sweep, so nothing full-resolution
// is ever written to memory. Work is cut into strips SSIM_COLS wide, so each
// thread's ring of filtered rows stays resident in L1.
//
// Hot loops are hand-written for AVX2; the portable versions beside them are
// plain loops over contiguous float arrays that every compiler vectorises.
//
// This file is compiled *twice* into two separate shared libraries: once at the
// platform baseline and once with AVX2 enabled.  The loader asks the baseline
// build (which is safe to load anywhere) whether the host has AVX2 and, if so,
// uses the sibling instead.  Compiling one binary with /arch:AVX2 and shipping
// it to everybody would fault on pre-Haswell hardware; compiling only a
// baseline one would give up the vector width these loops exist for.

#include "fa_abi.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>
#if !defined(_WIN32)
#include <pthread.h>
#endif

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#endif

// NEON is used for the uint8 squared error only: its int64 widening multiply is
// the one loop here that compilers do not vectorise themselves.
#if defined(__AVX2__)
#include <immintrin.h>
#define FA_AVX2 1
#elif defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
#include <arm_neon.h>
#define FA_NEON 1
#endif

#if defined(_MSC_VER)
#define FA_RESTRICT __restrict
#else
#define FA_RESTRICT __restrict__
#endif

namespace fa {
namespace cpu {

// -------------------------------------------------------------------------
// Narrow float types
//
// at::Half and at::BFloat16 came from the torch headers this file no longer
// includes, so the two conversions are open-coded.  Both are exact: bfloat16
// is the top half of a float32 and half's mantissa fits, so neither rounds.
// -------------------------------------------------------------------------

struct half_t {
  uint16_t bits;
  // Branch-free, so a loop over half data auto-vectorises (integer shifts and
  // adds, one int->float convert, two selects). The three-way if/else this
  // replaced kept every half-input kernel scalar: MSE over a 1080p half pair
  // ran at a quarter of its float32 speed while reading half the bytes.
  operator float() const {
    const uint32_t h = bits;
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t em = h & 0x7FFFu;                 // exponent | mantissa
    // normal: exponent rebiased 15 -> 127; inf/nan (exponent 31) needs the
    // float exponent all-ones, i.e. rebiased twice
    uint32_t u = (em << 13) + 0x38000000u;
    u = em >= 0x7C00u ? u + 0x38000000u : u;
    // subnormal or zero: value is mantissa * 2^-24, which float32 holds
    // exactly (computed, not bit-shifted, so it is immune to DAZ/FTZ)
    const float fs = static_cast<float>(static_cast<int32_t>(em)) * (1.0f / 16777216.0f);
    uint32_t us;
    std::memcpy(&us, &fs, 4);
    u = em < 0x0400u ? us : u;
    u |= sign;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
  }
};

struct bf16_t {
  uint16_t bits;
  operator float() const {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
  }
};

// Stands in for AT_DISPATCH_ALL_TYPES_AND2. The five codes are exactly the
// dtypes backend.py lets through.
//
// Variadic on purpose: the body contains template argument lists such as
// `ssim_tile<scalar_t, true>`, and braces do not shield a comma from the
// preprocessor the way parentheses do. Only `...`/`__VA_ARGS__` puts the
// pieces back together.
#define FA_DISPATCH(CODE, ...)                                                 \
  switch (CODE) {                                                              \
    case FA_U8:   { using scalar_t = uint8_t; __VA_ARGS__ } break;             \
    case FA_F16:  { using scalar_t = half_t;  __VA_ARGS__ } break;             \
    case FA_BF16: { using scalar_t = bf16_t;  __VA_ARGS__ } break;             \
    case FA_F32:  { using scalar_t = float;   __VA_ARGS__ } break;             \
    case FA_F64:  { using scalar_t = double;  __VA_ARGS__ } break;             \
    default: return FA_E_DTYPE;                                                \
  }

constexpr int MAX_WIN = FA_MAX_WIN;

// -------------------------------------------------------------------------
// Task pool
//
// ``at::parallel_for`` is a compile-time alias for an OpenMP parallel region.
// A JIT-loaded extension is not compiled with /openmp (and adding it on
// Windows would drag a second OpenMP runtime into a process that already has
// Intel's), so those pragmas are dropped and every at::parallel_for here would
// silently run single-threaded. This pool sidesteps the whole question: plain
// std::thread, work-stealing over a task index, calling thread participates.
// -------------------------------------------------------------------------

// Workers spin briefly on the generation counter before sleeping on the
// condition variable, and the caller does the same while waiting for them to
// finish. A pure condvar handoff costs ~45us of wall clock per call, which is
// more than the entire metric for anything under about a megapixel -- it made
// small-image PSNR slower than the pure-PyTorch libraries. The spin is bounded,
// so an idle pool still parks itself.
constexpr int SPIN_ROUNDS = 8192;

static inline void cpu_relax() {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
  _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
  __builtin_ia32_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#else
  std::this_thread::yield();
#endif
}

// Every one of these is written by one thread and read by all the others on
// the launch path, so two of them sharing a line turns a single store into a
// storm of invalidations across the whole pool.  `cursor_` is the worst
// offender: with 16 threads racing `fetch_add` on it, anything living on the
// same line is effectively unreadable for the duration of the call.
#define FA_PAD alignas(64)

class TaskPool {
 public:
  explicit TaskPool(int nthreads) { resize(nthreads); }

  // Threads a job may use, the caller included.
  int size() const { return use_.load(std::memory_order_relaxed) + 1; }

  // Takes effect between jobs. Shrinking leaves the surplus workers parked.
  void resize(int nthreads) {
    std::lock_guard<std::mutex> job(run_mu_);
    const int n = std::max(0, nthreads - 1);
    // a new worker starts from the current generation: from zero it would take
    // the last finished job for one it has yet to join
    const uint64_t seen = job_.load(std::memory_order_relaxed) >> kJobBits;
    int have = static_cast<int>(workers_.size());
    try {
      for (; have < n; ++have)
        workers_.emplace_back([this, i = have, seen] { worker(i, seen); });
    } catch (const std::system_error&) {
      // no more threads to be had (a container's pid limit): work with these
    }
    use_.store(std::min(n, have), std::memory_order_relaxed);
  }

  void run(int64_t ntasks, const std::function<void(int64_t)>& fn) {
    if (ntasks <= 0) return;
    // A task that itself calls run() (or a pool worker doing so) would wait on
    // a pool it is part of: run those inline.
    if (size() == 1 || ntasks == 1 || in_pool_) {
      for (int64_t i = 0; i < ntasks; ++i) fn(i);
      return;
    }
    // The pool holds one job at a time -- fn_/cursor_/total_/active_ are
    // single-job state. ctypes drops the GIL around every call, so two Python
    // threads can arrive here together; without this they overwrite each
    // other's job mid-flight (crashes, heap corruption). They queue instead:
    // either one alone already fills every core.
    std::lock_guard<std::mutex> job(run_mu_);
    struct InPool {
      InPool() { in_pool_ = true; }
      ~InPool() { in_pool_ = false; }
    } scope;
    // The calling thread takes a share too, so `ntasks - 1` helpers is the
    // most that can ever be useful.  Waking all 16 for three tasks cost more
    // in cursor contention than the tasks did in work.
    const int want = static_cast<int>(std::min<int64_t>(ntasks - 1, size() - 1));

    fn_ = &fn;
    total_.store(ntasks, std::memory_order_relaxed);
    cursor_.store(0, std::memory_order_relaxed);
    active_.store(want, std::memory_order_relaxed);
    // seq_cst, not release: this store and the `parked_` load below must not
    // be reordered against each other.  Under acquire/release alone both this
    // thread and a worker on its way into the condition variable can read a
    // stale value of the other's flag, and the wake-up is lost.
    //
    // The job's generation and its helper count travel in *one* atomic. They
    // used to be two (a generation counter and a separate `target_`), and a
    // worker that read the generation of job A, got preempted, and then read
    // the target of job B joined B while still believing it had seen A -- so
    // it joined B a second time on its next spin and decremented `active_`
    // twice. B then returned with a task still running, the next job's
    // bookkeeping inherited the stray decrement, and the pool eventually
    // deadlocked (every thread in futex_wait). It took a small job followed by
    // a large one under CPU contention, e.g. a 4-task luma pass and then SSIM.
    const uint64_t next = ((job_.load(std::memory_order_relaxed) >> kJobBits) + 1);
    job_.exchange((next << kJobBits) | static_cast<uint64_t>(want),
                  std::memory_order_seq_cst);

    if (parked_.load(std::memory_order_seq_cst) > 0) {
      std::lock_guard<std::mutex> lk(mu_);
      cv_work_.notify_all();
    }

    drain();  // the calling thread is a worker too

    for (int i = 0; i < SPIN_ROUNDS; ++i) {
      if (active_.load(std::memory_order_acquire) == 0) return;
      cpu_relax();
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this] { return active_.load(std::memory_order_acquire) == 0; });
  }

 private:
  void drain() {
    const int64_t n = total_.load(std::memory_order_relaxed);
    for (;;) {
      const int64_t i = cursor_.fetch_add(1, std::memory_order_relaxed);
      if (i >= n) return;
      (*fn_)(i);
    }
  }

  void worker(int id, uint64_t seen) {
    for (;;) {
      bool woke = false;
      for (int i = 0; i < SPIN_ROUNDS; ++i) {
        if (stop_.load(std::memory_order_acquire)) return;
        if ((job_.load(std::memory_order_acquire) >> kJobBits) != seen) { woke = true; break; }
        cpu_relax();
      }
      if (!woke) {
        std::unique_lock<std::mutex> lk(mu_);
        parked_.fetch_add(1, std::memory_order_seq_cst);
        // predicate is re-checked under the lock, so a generation bump that
        // lands between the spin ending and the lock being taken is not lost
        cv_work_.wait(lk, [&] {
          return stop_.load(std::memory_order_acquire) ||
                 (job_.load(std::memory_order_seq_cst) >> kJobBits) != seen;
        });
        parked_.fetch_sub(1, std::memory_order_seq_cst);
        if (stop_.load(std::memory_order_acquire)) return;
      }
      // generation and helper count from the same load: see run()
      const uint64_t job = job_.load(std::memory_order_acquire);
      seen = job >> kJobBits;
      in_pool_ = true;
      // no share this round -- back to spinning without touching `cursor_` or
      // `active_`, both of which the participating threads are hammering
      if (static_cast<uint64_t>(id) >= (job & kJobMask)) continue;
      drain();
      // Only the thread that finishes last takes the mutex.  Having every
      // worker take it to decrement turned each call into a 15-way convoy,
      // which was most of the pool's launch cost.
      if (active_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        std::lock_guard<std::mutex> lk(mu_);
        cv_done_.notify_all();
      }
    }
  }

  static thread_local bool in_pool_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::mutex run_mu_;   // one job in the pool at a time; see run()
  std::condition_variable cv_work_, cv_done_;
  const std::function<void(int64_t)>* fn_ = nullptr;
  FA_PAD std::atomic<int64_t> cursor_{0};
  FA_PAD std::atomic<int64_t> total_{0};
  FA_PAD std::atomic<int> active_{0};
  FA_PAD std::atomic<int> parked_{0};
  // (generation << kJobBits) | helpers wanted for that generation's job
  static constexpr int kJobBits = 20;
  static constexpr uint64_t kJobMask = (uint64_t{1} << kJobBits) - 1;
  FA_PAD std::atomic<uint64_t> job_{0};
  FA_PAD std::atomic<bool> stop_{false};
  std::atomic<int> use_{0};   // workers a job may wake; the rest stay parked
};

thread_local bool TaskPool::in_pool_ = false;

// The thread count used to arrive as at::get_num_threads(); across a C boundary
// there is no ATen to ask, so the loader sets it from torch.get_num_threads()
// before a call and again whenever it changes.
static std::atomic<int> g_nthreads{0};
static std::atomic<TaskPool*> g_pool{nullptr};
static std::mutex* g_pool_mu = new std::mutex;   // guards building it

#if !defined(_WIN32)
// fork() copies the pool but not its threads: a job in the child would wait for
// them forever (a DataLoader worker after the parent has scored something).
// The child drops the copy, whose locks may be held, and builds its own. Hooked
// when the library loads, so that no fork can fall between lock and hook.
static void forget_pool_in_child() {
  g_pool.store(nullptr, std::memory_order_relaxed);
  g_pool_mu = new std::mutex;
}
struct ForkHook {
  ForkHook() { pthread_atfork(nullptr, nullptr, forget_pool_in_child); }
};
static const ForkHook g_fork_hook;
#endif

// Deliberately leaked: joining worker threads during static destruction races
// with the interpreter tearing down around us.
static TaskPool& pool() {
  TaskPool* p = g_pool.load(std::memory_order_acquire);
  if (p) return *p;
  std::lock_guard<std::mutex> lk(*g_pool_mu);
  p = g_pool.load(std::memory_order_relaxed);
  if (!p) {
    int n = g_nthreads.load(std::memory_order_relaxed);
    if (n <= 0) n = static_cast<int>(std::thread::hardware_concurrency());
    p = new TaskPool(std::max(1, n));
    g_pool.store(p, std::memory_order_release);
  }
  return *p;
}

// -------------------------------------------------------------------------
// Pixel losses: MSE, L1, Charbonnier, Huber
//
// One templated sweep, as on the CUDA side. MSE and L1 over uint8 take an
// exact integer accumulator; the other two are float terms folded into a
// double sum, which is still far wider than the float32 that every other
// library reduces in.
// -------------------------------------------------------------------------

// -------------------------------------------------------------------------
// uint8 squared error, vectorised by hand
//
// The scalar form of this loop -- `acc += (int64_t)d * (int64_t)d` -- is the
// one loop in the file that neither MSVC nor GCC will vectorise: the widening
// multiply into a 64-bit accumulator has no lane-preserving form, so both give
// up and emit scalar code.  It measured 5.1 Gelem/s per thread, which is how
// `cv2.PSNR` (39-45 Gelem/s on one core, from exactly this instruction
// sequence) came to beat a 16-thread version of this function outright.
//
// The trick is that the *pairwise* widening multiply does exist: `madd_epi16`
// on x86, `vmull_u8` + `vpadalq_u16` on NEON.  Squares of a uint8 difference
// fit in 16 bits, so both inputs stay narrow and only the accumulator has to
// widen.  A 32-bit accumulator then has to be flushed to 64 bits before it can
// overflow, which is what the blocking is for.
//
// The result is bit-identical to the scalar loop: every operation is exact
// integer arithmetic, and integer addition is associative, so the
// reassociation the vector form performs changes nothing.
// -------------------------------------------------------------------------

#if defined(FA_AVX2)
// Each `madd_epi16` lane holds the sum of two squares, at most 2*255^2 =
// 130050, and there are two of them per iteration.  2^31 / (2*130050) = 8256
// iterations of headroom; 4096 keeps a comfortable margin and costs one flush
// per 128 KiB.
constexpr int64_t FA_U8_BLOCK = 4096 * 32;

static int64_t sq_diff_u8_simd(const uint8_t* a, const uint8_t* b, int64_t n) {
  const __m256i zero = _mm256_setzero_si256();
  int64_t total = 0;
  for (int64_t i = 0; i < n; i += FA_U8_BLOCK) {
    const int64_t stop = std::min(i + FA_U8_BLOCK, n);
    __m256i acc = zero;
    int64_t j = i;
    for (; j + 32 <= stop; j += 32) {
      const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + j));
      const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + j));
      // |a - b| on unsigned bytes, without ever forming a signed difference:
      // saturating subtract each way, then or.  One of the two is always zero.
      const __m256i d = _mm256_or_si256(_mm256_subs_epu8(va, vb),
                                        _mm256_subs_epu8(vb, va));
      const __m256i lo = _mm256_unpacklo_epi8(d, zero);
      const __m256i hi = _mm256_unpackhi_epi8(d, zero);
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(lo, lo));
      acc = _mm256_add_epi32(acc, _mm256_madd_epi16(hi, hi));
    }
    // widen all eight i32 lanes to i64 and fold; the lanes are sums of squares,
    // so a zero-extend is the right widening
    const __m256i wide = _mm256_add_epi64(_mm256_unpacklo_epi32(acc, zero),
                                          _mm256_unpackhi_epi32(acc, zero));
    alignas(32) int64_t buf[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(buf), wide);
    total += buf[0] + buf[1] + buf[2] + buf[3];
    for (; j < stop; ++j) {
      const int d = static_cast<int>(a[j]) - static_cast<int>(b[j]);
      total += static_cast<int64_t>(d) * static_cast<int64_t>(d);
    }
  }
  return total;
}
#define FA_HAVE_U8_SIMD 1

static inline __m256i absdiff_u8(const uint8_t* a, const uint8_t* b) {
  const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a));
  const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b));
  return _mm256_or_si256(_mm256_subs_epu8(va, vb), _mm256_subs_epu8(vb, va));
}

static inline int64_t sum_epi64(__m256i v) {
  alignas(32) int64_t t[4];
  _mm256_store_si256(reinterpret_cast<__m256i*>(t), v);
  return t[0] + t[1] + t[2] + t[3];
}

static int64_t abs_diff_u8_simd(const uint8_t* a, const uint8_t* b, int64_t n) {
  __m256i s0 = _mm256_setzero_si256(), s1 = s0;
  int64_t i = 0;
  for (; i + 64 <= n; i += 64) {
    s0 = _mm256_add_epi64(s0, _mm256_sad_epu8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i))));
    s1 = _mm256_add_epi64(s1, _mm256_sad_epu8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i + 32)),
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i + 32))));
  }
  int64_t total = sum_epi64(_mm256_add_epi64(s0, s1));
  for (; i < n; ++i) total += a[i] > b[i] ? a[i] - b[i] : b[i] - a[i];
  return total;
}

// Huber's three integer sums over |d|: squares up to `knee`, values above it,
// and how many are above it. A square up to 15^2 still fits a byte, and then a
// shuffle looks it up and sad_epu8 adds it.
static void huber_u8_simd(const uint8_t* a, const uint8_t* b, int64_t n, int knee,
                          int64_t* sq, int64_t* big, int64_t* nbig) {
  const __m256i zero = _mm256_setzero_si256(), one = _mm256_set1_epi8(1);
  const __m256i kn = _mm256_set1_epi8(static_cast<char>(knee));
  const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      0, 1, 4, 9, 16, 25, 36, 49, 64, 81, 100, 121, static_cast<char>(144),
      static_cast<char>(169), static_cast<char>(196), static_cast<char>(225)));
  __m256i s2 = zero, s1 = zero, s0 = zero;
  int64_t i = 0;
  while (i + 32 <= n) {
    const int64_t stop = std::min(i + FA_U8_BLOCK, n);
    __m256i acc = zero;   // 32-bit lanes, as in sq_diff_u8_simd
    for (; i + 32 <= stop; i += 32) {
      const __m256i d = absdiff_u8(a + i, b + i);
      const __m256i low = _mm256_cmpeq_epi8(_mm256_min_epu8(d, kn), d);
      const __m256i dl = _mm256_and_si256(low, d);
      s1 = _mm256_add_epi64(s1, _mm256_sad_epu8(_mm256_andnot_si256(low, d), zero));
      s0 = _mm256_add_epi64(s0, _mm256_sad_epu8(_mm256_andnot_si256(low, one), zero));
      if (knee <= 15) {
        s2 = _mm256_add_epi64(s2, _mm256_sad_epu8(_mm256_shuffle_epi8(lut, dl), zero));
      } else {
        const __m256i lo = _mm256_unpacklo_epi8(dl, zero), hi = _mm256_unpackhi_epi8(dl, zero);
        acc = _mm256_add_epi32(acc, _mm256_add_epi32(_mm256_madd_epi16(lo, lo),
                                                     _mm256_madd_epi16(hi, hi)));
      }
    }
    s2 = _mm256_add_epi64(s2, _mm256_add_epi64(_mm256_unpacklo_epi32(acc, zero),
                                               _mm256_unpackhi_epi32(acc, zero)));
  }
  *sq = sum_epi64(s2);
  *big = sum_epi64(s1);
  *nbig = sum_epi64(s0);
  for (; i < n; ++i) {
    const int d = std::abs(static_cast<int>(a[i]) - static_cast<int>(b[i]));
    if (d <= knee) *sq += d * d;
    else { *big += d; ++*nbig; }
  }
}

#elif defined(FA_NEON)
// `vpadalq_u16` folds two u16 squares into each u32 lane per source register,
// so a lane grows by at most 4*255^2 = 260100 per iteration.  2^32 / 260100 =
// 16513; 4096 iterations again leaves a wide margin.
constexpr int64_t FA_U8_BLOCK = 4096 * 16;

static int64_t sq_diff_u8_simd(const uint8_t* a, const uint8_t* b, int64_t n) {
  int64_t total = 0;
  for (int64_t i = 0; i < n; i += FA_U8_BLOCK) {
    const int64_t stop = std::min(i + FA_U8_BLOCK, n);
    uint32x4_t acc = vdupq_n_u32(0);
    int64_t j = i;
    for (; j + 16 <= stop; j += 16) {
      const uint8x16_t d = vabdq_u8(vld1q_u8(a + j), vld1q_u8(b + j));
      const uint8x8_t dl = vget_low_u8(d);
      const uint8x8_t dh = vget_high_u8(d);
      acc = vpadalq_u16(acc, vmull_u8(dl, dl));
      acc = vpadalq_u16(acc, vmull_u8(dh, dh));
    }
    total += static_cast<int64_t>(vgetq_lane_u32(acc, 0)) +
             static_cast<int64_t>(vgetq_lane_u32(acc, 1)) +
             static_cast<int64_t>(vgetq_lane_u32(acc, 2)) +
             static_cast<int64_t>(vgetq_lane_u32(acc, 3));
    for (; j < stop; ++j) {
      const int d = static_cast<int>(a[j]) - static_cast<int>(b[j]);
      total += static_cast<int64_t>(d) * static_cast<int64_t>(d);
    }
  }
  return total;
}
#define FA_HAVE_U8_SIMD 1
#endif

// The penalty is evaluated in float and only the *sum* is double. That is not
// a shortcut: a float square root is an 8-wide AVX2 instruction against 4-wide
// for the double one, and it retires in roughly half the cycles, so the
// all-double loop ran the Charbonnier penalty at a quarter of the throughput
// for digits that a subsequent sum over millions of terms averages away
// anyway. MSE is the exception -- rounding the square before accumulating it
// is exactly the error the wide accumulator exists to avoid -- and so is a
// float64 input tensor, where the caller has asked for the precision.
template <int OP, typename A>
static inline A pix_term_cpu(A d, A p) {
  if (OP == FA_OP_MSE) return d * d;
  if (OP == FA_OP_L1) return std::fabs(d);
  if (OP == FA_OP_CHARB) return std::sqrt(d * d + p);
  // Huber as `0.5*min(a,delta)^2 + delta*(a - min(a,delta))`. Identical to the
  // piecewise definition, but it is one min and one subtract rather than a
  // select over two different expressions, so it survives auto-vectorisation.
  const A a = std::fabs(d);
  const A lo = a < p ? a : p;
  return A(0.5) * lo * lo + p * (a - lo);
}

template <typename T, int OP>
static double pix_sum_range(const T* a, const T* b, int64_t begin, int64_t end,
                            double p) {
  constexpr bool WIDE = (OP == FA_OP_MSE || std::is_same<T, double>::value);
  double acc = 0.0;
  if (WIDE) {
    for (int64_t i = begin; i < end; ++i) {
      const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
      acc += pix_term_cpu<OP, double>(d, p);
    }
  } else {
    const float pf = static_cast<float>(p);
    for (int64_t i = begin; i < end; ++i) {
      const float d = static_cast<float>(a[i]) - static_cast<float>(b[i]);
      acc += pix_term_cpu<OP, float>(d, pf);
    }
  }
  return acc;
}

// |a - b| of bytes takes 256 values, so a loss over them is a histogram times
// a table, and has no square root per pixel. Eight counters per value, so that
// a run of equal differences does not wait on its own store.
static void hist_absdiff_u8(const uint8_t* a, const uint8_t* b, int64_t n, int64_t* hist) {
  uint32_t h[8][256] = {};
  for (int64_t i = 0; i < n;) {
    const int64_t stop = std::min<int64_t>(n, i + (int64_t{1} << 30));
#if defined(FA_AVX2)
    for (; i + 32 <= stop; i += 32) {
      const __m256i d = absdiff_u8(a + i, b + i);
      const __m128i half[2] = {_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1)};
      for (int k = 0; k < 4; ++k) {
        const uint64_t v = static_cast<uint64_t>(
            k & 1 ? _mm_extract_epi64(half[k >> 1], 1) : _mm_cvtsi128_si64(half[k >> 1]));
        ++h[0][v & 255];
        ++h[1][(v >> 8) & 255];
        ++h[2][(v >> 16) & 255];
        ++h[3][(v >> 24) & 255];
        ++h[4][(v >> 32) & 255];
        ++h[5][(v >> 40) & 255];
        ++h[6][(v >> 48) & 255];
        ++h[7][v >> 56];
      }
    }
#endif
    for (; i < stop; ++i) ++h[i & 7][a[i] > b[i] ? a[i] - b[i] : b[i] - a[i]];
    for (int k = 0; k < 256; ++k)
      for (int j = 0; j < 8; ++j) {
        hist[k] += h[j][k];
        h[j][k] = 0;
      }
  }
}

template <int OP>
static double pix_sum_u8(const uint8_t* a, const uint8_t* b, int64_t begin,
                         int64_t end, double p) {
  a += begin;
  b += begin;
  const int64_t n = end - begin;
#if defined(FA_HAVE_U8_SIMD)
  if (OP == FA_OP_MSE) return static_cast<double>(sq_diff_u8_simd(a, b, n));
#endif
#if defined(FA_AVX2)
  if (OP == FA_OP_L1) return static_cast<double>(abs_diff_u8_simd(a, b, n));
  if (OP == FA_OP_HUBER && p >= 0.0) {
    // 0.5 d^2 up to delta, delta |d| - 0.5 delta^2 above
    int64_t sq, big, nbig;
    huber_u8_simd(a, b, n, p < 255.0 ? static_cast<int>(p) : 255, &sq, &big, &nbig);
    return 0.5 * static_cast<double>(sq) + p * static_cast<double>(big) -
           0.5 * p * p * static_cast<double>(nbig);
  }
#endif
  if (OP == FA_OP_MSE || OP == FA_OP_L1) {
    int64_t acc = 0;
    for (int64_t i = 0; i < n; ++i) {
      const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
      acc += (OP == FA_OP_MSE) ? static_cast<int64_t>(d) * static_cast<int64_t>(d)
                               : static_cast<int64_t>(d < 0 ? -d : d);
    }
    return static_cast<double>(acc);
  }
  // Terms rounded to float, as the portable path rounds them.
  const float pf = static_cast<float>(p);
  int64_t hist[256] = {};
  hist_absdiff_u8(a, b, n, hist);
  double acc = 0.0;
  for (int k = 0; k < 256; ++k)
    acc += static_cast<double>(hist[k]) *
           static_cast<double>(pix_term_cpu<OP, float>(static_cast<float>(k), pf));
  return acc;
}

// Smallest slice worth handing to a second thread: about two microseconds of
// work, the scale of the pool's launch cost.
static int64_t min_slice(int dtype, int op) {
  if (op == FA_OP_CHARB) return 1 << 13;
  return dtype == FA_U8 ? 1 << 16 : 1 << 14;
}

// Per-image sums into `sums` (n_images doubles).
static int pixel_sums(const void* a, const void* b, int dtype,
                      int64_t n_images, int64_t per, int op, double param,
                      double* sums) {
  if (op < 0 || op > 3) return FA_E_OP;
  if (n_images <= 0 || per <= 0) return FA_E_SHAPE;

  // one chunk per image per thread-sized slice, so the whole batch is one
  // parallel region rather than N of them
  // Several slices per thread: cores differ in speed, and one slice each
  // leaves the fast ones waiting for the slow ones.
  const int64_t slices = 4 * static_cast<int64_t>(pool().size());
  const int64_t chunk = std::max<int64_t>(min_slice(dtype, op),
                                          ((per + slices - 1) / slices + 63) & ~int64_t{63});
  const int64_t per_img_chunks = (per + chunk - 1) / chunk;
  const int64_t ntasks = per_img_chunks * n_images;
  // up to about 8 us of work, waking the pool costs more than it saves
  const bool serial = dtype == FA_U8 && op != FA_OP_CHARB && per * n_images <= 1 << 18;
  // the common shapes are a handful of tasks, and a heap allocation per call
  // is measurable against a reduction that now takes tens of microseconds
  double stack_partial[128];
  std::vector<double> heap_partial;
  double* partial = stack_partial;
  if (ntasks > static_cast<int64_t>(sizeof(stack_partial) / sizeof(double))) {
    heap_partial.resize(static_cast<size_t>(ntasks));
    partial = heap_partial.data();
  }

// Defined outside the dispatch switch below rather than inside it: a
// preprocessor directive may not appear within a macro's argument list, and
// FA_DISPATCH is a macro, so a #define nested in its body argument is
// ill-formed.  (This bit both MSVC and nvcc under AT_DISPATCH before.)
#define FA_CASE(OP)                                                            \
  case OP:                                                                     \
    v = is_u8 ? pix_sum_u8<OP>(au, bu, s, e, param)                            \
              : pix_sum_range<scalar_t, OP>(ap, bp, s, e, param);              \
    break;

  FA_DISPATCH(dtype, {
    const scalar_t* ap = static_cast<const scalar_t*>(a);
    const scalar_t* bp = static_cast<const scalar_t*>(b);
    const bool is_u8 = (dtype == FA_U8);
    const uint8_t* au = reinterpret_cast<const uint8_t*>(a);
    const uint8_t* bu = reinterpret_cast<const uint8_t*>(b);
    const auto slice = [&](int64_t t) {
      const int64_t img = t / per_img_chunks;
      const int64_t k = t - img * per_img_chunks;
      const int64_t s = img * per + k * chunk;
      const int64_t e = std::min(s + chunk, img * per + per);
      double v = 0.0;
      switch (op) {
        FA_CASE(FA_OP_MSE)
        FA_CASE(FA_OP_L1)
        FA_CASE(FA_OP_CHARB)
        default: FA_CASE(FA_OP_HUBER)
      }
      partial[t] = v;
    };
    if (serial) {
      for (int64_t t = 0; t < ntasks; ++t) slice(t);
    } else {
      pool().run(ntasks, slice);
    }
  })

#undef FA_CASE

  for (int64_t i = 0; i < n_images; ++i) {
    double acc = 0.0;
    const int64_t base = i * per_img_chunks;
    for (int64_t k = 0; k < per_img_chunks; ++k) acc += partial[base + k];
    sums[i] = acc;
  }
  return FA_OK;
}

// -------------------------------------------------------------------------
// SSIM
//
// Moment planes: x', y', x'y' and (x'-y')^2, with x' = x - shift -- the same
// four the CUDA kernel blurs (see the NPLANE note in fa_cuda.cu).
//
// A tile is a strip of output columns narrow enough that its ring -- the last
// KW rows of the four horizontally filtered planes -- sits in L1; it walks
// down the rows, so only the KW-1 rows above its first are filtered twice.
// Each row goes through three steps: products, horizontal taps into the ring,
// vertical taps fused with the epilogue.
//
// The window is symmetric, so the AVX2 build folds the taps: add the two
// samples that share a weight, then multiply. The arithmetic count is the
// same, but the adds have ports of their own next to the two FMA units, and
// there are half as many roundings in the chain. The compiler will not find
// this by itself, nor keep the horizontal pass free of store/reload traffic,
// hence the intrinsics; the generic loops below them serve every other target
// and an asymmetric window.
// -------------------------------------------------------------------------

constexpr int SSIM_PLANES = 4;
constexpr int SSIM_COLS = 128;   // widest tile: a ring of 11 * 4 * 128 floats
constexpr int RAW_STRIDE = 144;  // between the planes of an unfiltered row
static_assert(RAW_STRIDE >= SSIM_COLS + MAX_WIN - 1 && RAW_STRIDE % 16 == 0, "");

// what a tile accumulates
constexpr int SUM_SSIM = 0;
constexpr int SUM_BOTH = 1;   // SSIM and its contrast-structure factor
constexpr int SUM_CS = 2;

struct SsimConst {
  const float* win;
  bool symmetric;
  bool wide;        // C1 * C2 is near either end of float32
  bool unbounded;   // samples may be of any size: B1 * B2 may overflow
  float shift, C1, C2;
};

// Free functions taking everything by value, and not lambdas: bounds and
// pointers read through a closure stop MSVC proving them loop-invariant, and
// it then vectorises none of these loops (a silent 4x).
template <typename T>
static void ssim_products(const T* FA_RESTRICT x, const T* FA_RESTRICT y,
                          float* FA_RESTRICT raw, const int span,
                          const int stride, const float shift) {
  float* FA_RESTRICT rx = raw;
  float* FA_RESTRICT ry = raw + stride;
  float* FA_RESTRICT rxy = raw + 2 * static_cast<size_t>(stride);
  float* FA_RESTRICT rdd = raw + 3 * static_cast<size_t>(stride);
  for (int c = 0; c < span; ++c) {
    const float xv = static_cast<float>(x[c]) - shift;
    const float yv = static_cast<float>(y[c]) - shift;
    const float dv = xv - yv;
    rx[c] = xv;
    ry[c] = yv;
    rxy[c] = xv * yv;
    rdd[c] = dv * dv;
  }
}

// The j-th tap to add: from both ends inwards, the small ones first, so that
// the sum rounds at full size only once or twice.
template <int KW>
static constexpr int tap_order(int j) { return j & 1 ? KW - 1 - j / 2 : j / 2; }

// Code between FA_ORDERED_BEGIN and FA_ORDERED_END adds in the order written:
// -ffast-math lets a compiler regroup, which would undo tap_order here. Each
// function also takes FA_ORDERED (gcc) and opens with FA_ORDERED_BODY (clang).
#if defined(__clang__)
#define FA_ORDERED
#define FA_ORDERED_BODY _Pragma("clang fp reassociate(off)")
#define FA_ORDERED_BEGIN
#define FA_ORDERED_END
#elif defined(__GNUC__)
#define FA_ORDERED __attribute__((optimize("no-associative-math")))
#define FA_ORDERED_BODY
#define FA_ORDERED_BEGIN
#define FA_ORDERED_END
#elif defined(_MSC_VER)
#define FA_ORDERED
#define FA_ORDERED_BODY
#define FA_ORDERED_BEGIN __pragma(float_control(precise, on, push))
#define FA_ORDERED_END __pragma(float_control(pop))
#else
#define FA_ORDERED
#define FA_ORDERED_BODY
#define FA_ORDERED_BEGIN
#define FA_ORDERED_END
#endif

// SYM: equal taps share a multiplication.
FA_ORDERED_BEGIN
template <int KW, bool SYM>
FA_ORDERED static void ssim_horiz(const float* FA_RESTRICT raw, const int stride,
                       float* FA_RESTRICT dst, const int cols,
                       const float* FA_RESTRICT win) {
  FA_ORDERED_BODY
  float w[KW];
  for (int j = 0; j < KW; ++j) w[j] = win[j];
  for (int p = 0; p < SSIM_PLANES; ++p) {
    const float* FA_RESTRICT src = raw + static_cast<size_t>(p) * stride;
    float* FA_RESTRICT d = dst + static_cast<size_t>(p) * cols;
    for (int c = 0; c < cols; ++c) {
      float a;
      if (SYM && KW > 2) {
        a = w[0] * (src[c] + src[c + KW - 1]);
        for (int j = 1; j < KW / 2; ++j) a += w[j] * (src[c + j] + src[c + KW - 1 - j]);
        if (KW & 1) a += w[KW / 2] * src[c + KW / 2];
      } else {
        a = w[0] * src[c];
        for (int j = 1; j < KW; ++j) a += w[tap_order<KW>(j)] * src[c + tap_order<KW>(j)];
      }
      d[c] = a;
    }
  }
}

// The denominators are built on the numerators,
//
//     mu_x^2 + mu_y^2         = 2 mu_x mu_y + (mu_x - mu_y)^2
//     sigma_xx + sigma_yy     = 2 sigma_xy + E[(x-y)^2] - (mu_x - mu_y)^2
//
// which is cheaper than forming them separately, does not cancel, and scores
// identical images exactly 1. WIDE: for a B1 * B2 that float32 cannot hold.
template <int KW, int MODE, bool WIDE, bool SYM>
FA_ORDERED static void ssim_vert(const float* const* FA_RESTRICT rows, const int cols,
                                 const float* FA_RESTRICT win, const float shift,
                                 const float C1, const float C2, float* FA_RESTRICT vs,
                                 float* FA_RESTRICT vcs) {
  FA_ORDERED_BODY
  float w[KW];
  for (int j = 0; j < KW; ++j) w[j] = win[j];
  const float* FA_RESTRICT r[KW];
  for (int j = 0; j < KW; ++j) r[j] = rows[j];
  for (int c = 0; c < cols; ++c) {
    float b0, b1, b2, b3;
    if (SYM && KW > 2) {
      b0 = w[0] * (r[0][c] + r[KW - 1][c]);
      b1 = w[0] * (r[0][cols + c] + r[KW - 1][cols + c]);
      b2 = w[0] * (r[0][2 * cols + c] + r[KW - 1][2 * cols + c]);
      b3 = w[0] * (r[0][3 * cols + c] + r[KW - 1][3 * cols + c]);
      for (int j = 1; j < KW / 2; ++j) {
        b0 += w[j] * (r[j][c] + r[KW - 1 - j][c]);
        b1 += w[j] * (r[j][cols + c] + r[KW - 1 - j][cols + c]);
        b2 += w[j] * (r[j][2 * cols + c] + r[KW - 1 - j][2 * cols + c]);
        b3 += w[j] * (r[j][3 * cols + c] + r[KW - 1 - j][3 * cols + c]);
      }
      if (KW & 1) {
        constexpr int j = KW / 2;
        b0 += w[j] * r[j][c];
        b1 += w[j] * r[j][cols + c];
        b2 += w[j] * r[j][2 * cols + c];
        b3 += w[j] * r[j][3 * cols + c];
      }
    } else {
      b0 = w[0] * r[0][c];
      b1 = w[0] * r[0][cols + c];
      b2 = w[0] * r[0][2 * cols + c];
      b3 = w[0] * r[0][3 * cols + c];
      for (int i = 1; i < KW; ++i) {
        const int j = tap_order<KW>(i);
        b0 += w[j] * r[j][c];
        b1 += w[j] * r[j][cols + c];
        b2 += w[j] * r[j][2 * cols + c];
        b3 += w[j] * r[j][3 * cols + c];
      }
    }
    const float du = b0 - b1;
    const float A2 = 2.0f * (b2 - b0 * b1) + C2;
    const float B2 = A2 + (b3 - du * du);
    if (MODE != SUM_CS) {
      const float A1 = 2.0f * (b0 + shift) * (b1 + shift) + C1;
      const float B1 = A1 + du * du;
      vs[c] = WIDE ? (A1 / B1) * (A2 / B2) : (A1 * A2) / (B1 * B2);
    }
    if (MODE != SUM_SSIM) vcs[c] = A2 / B2;
  }
}
FA_ORDERED_END

// Samples 1e9 times the data range overflow B1 * B2, which leaves a 0 or a NaN
// in a row of SSIM values. (Read as bits: -ffast-math knows no NaN.)
static bool overflowed(const float* v, int n) {
  uint32_t top = 0;
  for (int c = 0; c < n; ++c) {
    uint32_t u;
    std::memcpy(&u, v + c, sizeof(u));
    top = std::max(top, (u << 1) - 1u);
  }
  return top >= 0xFF000000u;
}

static double sum_row(const float* v, int n) {
  double s = 0.0;
  for (int c = 0; c < n; ++c) s += static_cast<double>(v[c]);
  return s;
}

#if defined(FA_AVX2)
template <>
inline void ssim_products<uint8_t>(const uint8_t* FA_RESTRICT x,
                                   const uint8_t* FA_RESTRICT y,
                                   float* FA_RESTRICT raw, const int span,
                                   const int stride, const float shift) {
  const __m256 sh = _mm256_set1_ps(shift);
  float* rx = raw;
  float* ry = raw + stride;
  float* rxy = raw + 2 * static_cast<size_t>(stride);
  float* rdd = raw + 3 * static_cast<size_t>(stride);
  int c = 0;
  for (; c + 8 <= span; c += 8) {
    const __m256 xv = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(x + c)))), sh);
    const __m256 yv = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(y + c)))), sh);
    const __m256 dv = _mm256_sub_ps(xv, yv);
    _mm256_storeu_ps(rx + c, xv);
    _mm256_storeu_ps(ry + c, yv);
    _mm256_storeu_ps(rxy + c, _mm256_mul_ps(xv, yv));
    _mm256_storeu_ps(rdd + c, _mm256_mul_ps(dv, dv));
  }
  for (; c < span; ++c) {
    const float xv = static_cast<float>(x[c]) - shift;
    const float yv = static_cast<float>(y[c]) - shift;
    rx[c] = xv;
    ry[c] = yv;
    rxy[c] = xv * yv;
    rdd[c] = (xv - yv) * (xv - yv);
  }
}

// The folded passes, small outer taps first: the sum then rounds at full size
// only once, and a constant stays that constant. `cols` is a multiple of 8. A
// ring row holds its planes interleaved, eight columns of each in turn, so the
// vertical pass needs one pointer per row and those fit in registers. `raw`
// planes are RAW_STRIDE apart.
template <int KW>
static inline __m256 ssim_htap(const float* s, const __m256* w) {
  constexpr int HALF = KW / 2;
  if (HALF == 0) return _mm256_mul_ps(w[0], _mm256_loadu_ps(s));
  __m256 a = _mm256_mul_ps(w[0], _mm256_add_ps(_mm256_loadu_ps(s), _mm256_loadu_ps(s + KW - 1)));
  for (int j = 1; j < HALF; ++j)
    a = _mm256_fmadd_ps(w[j], _mm256_add_ps(_mm256_loadu_ps(s + j),
                                            _mm256_loadu_ps(s + KW - 1 - j)), a);
  return (KW & 1) ? _mm256_fmadd_ps(w[HALF], _mm256_loadu_ps(s + HALF), a) : a;
}

template <int KW>
static void ssim_horiz_fold(const float* raw, float* dst, const int cols, const float* win) {
  constexpr int HALF = KW / 2;
  __m256 w[HALF + 1];
  for (int j = 0; j <= HALF && j < KW; ++j) w[j] = _mm256_set1_ps(win[j]);
  for (int c = 0; c < cols; c += 8, raw += 8, dst += 32) {
    _mm256_store_ps(dst, ssim_htap<KW>(raw, w));
    _mm256_store_ps(dst + 8, ssim_htap<KW>(raw + RAW_STRIDE, w));
    _mm256_store_ps(dst + 16, ssim_htap<KW>(raw + 2 * RAW_STRIDE, w));
    _mm256_store_ps(dst + 24, ssim_htap<KW>(raw + 3 * RAW_STRIDE, w));
  }
}

template <int KW, int P>
static inline __m256 ssim_vtap(const float* const* r, const size_t o, const __m256* w) {
  constexpr int HALF = KW / 2;
  if (HALF == 0) return _mm256_mul_ps(w[0], _mm256_load_ps(r[0] + o + 8 * P));
  __m256 a = _mm256_mul_ps(w[0], _mm256_add_ps(_mm256_load_ps(r[0] + o + 8 * P),
                                               _mm256_load_ps(r[KW - 1] + o + 8 * P)));
  for (int j = 1; j < HALF; ++j)
    a = _mm256_fmadd_ps(w[j], _mm256_add_ps(_mm256_load_ps(r[j] + o + 8 * P),
                                            _mm256_load_ps(r[KW - 1 - j] + o + 8 * P)), a);
  return (KW & 1) ? _mm256_fmadd_ps(w[HALF], _mm256_load_ps(r[HALF] + o + 8 * P), a) : a;
}

template <int KW, int MODE, bool WIDE>
static void ssim_vert_fold(const float* const* rows, const int cols,
                           const float* win, const float shift, const float C1,
                           const float C2, float* vs, float* vcs) {
  constexpr int HALF = KW / 2;
  __m256 w[HALF + 1];
  for (int j = 0; j <= HALF && j < KW; ++j) w[j] = _mm256_set1_ps(win[j]);
  const float* r[KW];
  for (int j = 0; j < KW; ++j) r[j] = rows[j];
  const __m256 sh = _mm256_set1_ps(shift), c1 = _mm256_set1_ps(C1), c2 = _mm256_set1_ps(C2);
  // `o` indexes the ring, and four times as fast as the outputs
  float* out = MODE == SUM_CS ? vcs : vs;
  const size_t n = 4 * static_cast<size_t>(cols);
  for (size_t o = 0; o < n; o += 32, out += 8) {
    const __m256 b0 = ssim_vtap<KW, 0>(r, o, w);
    const __m256 b1 = ssim_vtap<KW, 1>(r, o, w);
    const __m256 b2 = ssim_vtap<KW, 2>(r, o, w);
    const __m256 b3 = ssim_vtap<KW, 3>(r, o, w);
    const __m256 du = _mm256_sub_ps(b0, b1);
    const __m256 sxy = _mm256_fnmadd_ps(b0, b1, b2);
    const __m256 A2 = _mm256_add_ps(_mm256_add_ps(sxy, sxy), c2);
    const __m256 B2 = _mm256_add_ps(A2, _mm256_fnmadd_ps(du, du, b3));
    if (MODE != SUM_CS) {
      const __m256 mx = _mm256_add_ps(b0, sh), my = _mm256_add_ps(b1, sh);
      const __m256 A1 = _mm256_fmadd_ps(_mm256_add_ps(mx, mx), my, c1);
      const __m256 B1 = _mm256_fmadd_ps(du, du, A1);
      _mm256_store_ps(out, WIDE ? _mm256_mul_ps(_mm256_div_ps(A1, B1), _mm256_div_ps(A2, B2))
                                : _mm256_div_ps(_mm256_mul_ps(A1, A2), _mm256_mul_ps(B1, B2)));
    }
    if (MODE == SUM_CS) _mm256_store_ps(out, _mm256_div_ps(A2, B2));
    if (MODE == SUM_BOTH) _mm256_store_ps(vcs + o / 4, _mm256_div_ps(A2, B2));
  }
}

static double sum_row_avx2(const float* v, int n) {
  __m256d a = _mm256_setzero_pd(), b = a;
  int c = 0;
  for (; c + 8 <= n; c += 8) {
    a = _mm256_add_pd(a, _mm256_cvtps_pd(_mm_loadu_ps(v + c)));
    b = _mm256_add_pd(b, _mm256_cvtps_pd(_mm_loadu_ps(v + c + 4)));
  }
  alignas(32) double t[4];
  _mm256_store_pd(t, _mm256_add_pd(a, b));
  return t[0] + t[1] + t[2] + t[3] + sum_row(v + c, n - c);
}
#endif

// ATen's avg_pool2d(2) of one row pair, ((a + b) + c) + d then / 4, floor
// mode, so the pyramid is bit-identical to the one the Python loop builds.
//
// -ffast-math licenses the compiler to reassociate that sum into
// (a+b)+(c+d) when it vectorises this loop -- which it does, and which is up
// to an ulp away from ATen's. (GCC will not inline an FA_ORDERED function into
// a caller built with different options; it is called once per row, so that
// costs nothing.)
FA_ORDERED_BEGIN
template <typename T>
FA_ORDERED static void pool2_row(const T* FA_RESTRICT r0, const T* FA_RESTRICT r1,
                                 float* FA_RESTRICT dst, const int n) {
  FA_ORDERED_BODY
  for (int i = 0; i < n; ++i) {
    dst[i] = (((static_cast<float>(r0[2 * i]) + static_cast<float>(r0[2 * i + 1])) +
               static_cast<float>(r1[2 * i])) +
              static_cast<float>(r1[2 * i + 1])) / 4.0f;
  }
}
FA_ORDERED_END

#if defined(FA_AVX2)
template <>   // integer sums, so exact in any order
inline void pool2_row<uint8_t>(const uint8_t* FA_RESTRICT r0, const uint8_t* FA_RESTRICT r1,
                               float* FA_RESTRICT dst, const int n) {
  const __m128i one = _mm_set1_epi8(1);
  const __m256 q = _mm256_set1_ps(0.25f);
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r0 + 2 * i));
    const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(r1 + 2 * i));
    const __m128i s = _mm_add_epi16(_mm_maddubs_epi16(a, one), _mm_maddubs_epi16(b, one));
    _mm256_storeu_ps(dst + i, _mm256_mul_ps(q, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s))));
  }
  for (; i < n; ++i)
    dst[i] = 0.25f * static_cast<float>(r0[2 * i] + r0[2 * i + 1] + r1[2 * i] + r1[2 * i + 1]);
}
#endif

// Where a tile's rows come from. One indirect call per row of 128 columns
// keeps the filter itself out of the per-dtype instantiations.
struct RowSrc {
  const void* x;    // the plane's first sample
  const void* y;
  int W, col;       // the plane's width; the tile's first column
  void (*load)(const RowSrc&, int row, float* raw, int span, int stride,
               float shift, float* tmp);
};

template <typename T>
static void load_plane(const RowSrc& s, int row, float* raw, int span, int stride,
                       float shift, float*) {
  const int64_t o = static_cast<int64_t>(row) * s.W + s.col;
  ssim_products<T>(static_cast<const T*>(s.x) + o, static_cast<const T*>(s.y) + o,
                   raw, span, stride, shift);
}

// The 2x2 mean of a plane, formed a row at a time so that it is never stored.
// `col` counts in the pooled plane, W in the source.
template <typename T>
static void load_pooled(const RowSrc& s, int row, float* raw, int span, int stride,
                        float shift, float* tmp) {
  const int64_t o = 2 * (static_cast<int64_t>(row) * s.W + s.col);
  const T* x = static_cast<const T*>(s.x) + o;
  const T* y = static_cast<const T*>(s.y) + o;
  pool2_row<T>(x, x + s.W, tmp, span);
  pool2_row<T>(y, y + s.W, tmp + stride, span);
  ssim_products<float>(tmp, tmp + stride, raw, span, stride, shift);
}

// Per-thread scratch, 64-byte aligned: a bounded ~30 KiB, kept between calls.
static float* ssim_scratch(size_t n) {
  thread_local std::vector<float> buf;
  if (buf.size() < n + 16) buf.resize(n + 16);
  const uintptr_t p = reinterpret_cast<uintptr_t>(buf.data());
  return reinterpret_cast<float*>((p + 63) & ~static_cast<uintptr_t>(63));
}

// Output rows [row0, row0 + rows) of a strip `cols` <= SSIM_COLS wide.
template <int KW, int MODE>
static void ssim_tile(const RowSrc& src, const int row0, const int rows,
                      const int cols, const SsimConst& k, float* map,
                      const int map_stride, double* sum_s, double* sum_cs) {
  const int span = cols + KW - 1;
  const int cols8 = (cols + 7) & ~7;
  constexpr int stride = RAW_STRIDE;
  const size_t ring_row = static_cast<size_t>(SSIM_PLANES) * cols8;
  float* raw = ssim_scratch(static_cast<size_t>(6) * stride + KW * ring_row +
                            2 * static_cast<size_t>(cols8) + 16);
  float* tmp = raw + static_cast<size_t>(SSIM_PLANES) * stride;
  float* ring = tmp + 2 * static_cast<size_t>(stride);
  float* vs = ring + KW * ring_row;
  float* vcs = vs + cols8;
  // columns past the tile: filtered along with the last vector, never read
  for (int p = 0; p < SSIM_PLANES; ++p)
    std::fill(raw + static_cast<size_t>(p) * stride + span,
              raw + static_cast<size_t>(p + 1) * stride, 0.0f);

  auto horiz = [&](int i) {   // i: input row, counted from row0
    src.load(src, row0 + i, raw, span, stride, k.shift, tmp);
    float* dst = ring + static_cast<size_t>(i % KW) * ring_row;
#if defined(FA_AVX2)
    if (k.symmetric) return ssim_horiz_fold<KW>(raw, dst, cols8, k.win);
#else
    if (k.symmetric) return ssim_horiz<KW, true>(raw, stride, dst, cols8, k.win);
#endif
    ssim_horiz<KW, false>(raw, stride, dst, cols8, k.win);
  };
  auto vert = [&](const float* const* r, auto wide) {
    constexpr bool WIDE = decltype(wide)::value;
#if defined(FA_AVX2)
    if (k.symmetric)
      return ssim_vert_fold<KW, MODE, WIDE>(r, cols8, k.win, k.shift, k.C1, k.C2, vs, vcs);
#else
    if (k.symmetric)
      return ssim_vert<KW, MODE, WIDE, true>(r, cols8, k.win, k.shift, k.C1, k.C2, vs, vcs);
#endif
    ssim_vert<KW, MODE, WIDE, false>(r, cols8, k.win, k.shift, k.C1, k.C2, vs, vcs);
  };
  for (int i = 0; i < KW - 1; ++i) horiz(i);
  double s = 0.0, cs = 0.0;
  for (int o = 0; o < rows; ++o) {
    horiz(o + KW - 1);
    const float* r[KW];
    for (int j = 0; j < KW; ++j) r[j] = ring + static_cast<size_t>((o + j) % KW) * ring_row;
    if (!k.wide) vert(r, std::false_type{});
    if (k.wide || (MODE != SUM_CS && k.unbounded && overflowed(vs, cols)))
      vert(r, std::true_type{});
#if defined(FA_AVX2)
    if (MODE != SUM_CS) s += sum_row_avx2(vs, cols);
    if (MODE != SUM_SSIM) cs += sum_row_avx2(vcs, cols);
#else
    if (MODE != SUM_CS) s += sum_row(vs, cols);
    if (MODE != SUM_SSIM) cs += sum_row(vcs, cols);
#endif
    if (map) std::memcpy(map + static_cast<int64_t>(o) * map_stride, vs, sizeof(float) * cols);
  }
  if (MODE != SUM_CS) *sum_s += s;
  if (MODE != SUM_SSIM) *sum_cs += cs;
}

// The window size is a template parameter of the tile (so its tap loops
// unroll); this picks the instantiation. Every width the ABI accepts, 1..11,
// has one -- Python only sends the odd ones, but the C entry point promises
// the whole range.
template <int MODE>
static void ssim_tile_k(int K, const RowSrc& src, int row0, int rows, int cols,
                        const SsimConst& k, float* map, int map_stride,
                        double* s, double* cs) {
#define FA_TILE_K(KK)                                                          \
  case KK: ssim_tile<KK, MODE>(src, row0, rows, cols, k, map, map_stride, s, cs); break;
  switch (K) {
    FA_TILE_K(1) FA_TILE_K(2) FA_TILE_K(3) FA_TILE_K(4) FA_TILE_K(5)
    FA_TILE_K(6) FA_TILE_K(7) FA_TILE_K(8) FA_TILE_K(9) FA_TILE_K(10)
    default: FA_TILE_K(11)
  }
#undef FA_TILE_K
}

// How to cut `planes` HxW grids into tasks: `cols` x `rows` each, about
// `per_thread` per thread so that slow cores do not hold up the fast ones,
// but no smaller than pays for the hand-off. Columns are cut first -- a
// strip's own halo is only paid in the row direction.
struct Cut { int rows, cols; };
static Cut cut_plane(int planes, int H, int W, int align) {
  constexpr int64_t MIN_PIXELS = 6000;
  const int64_t want = 10 * static_cast<int64_t>(pool().size());
  Cut c{std::max(align, (H + align - 1) / align * align), 2 * SSIM_COLS};
  auto count = [&] {
    return static_cast<int64_t>(planes) * ((W + c.cols - 1) / c.cols) *
           ((H + c.rows - 1) / c.rows);
  };
  while (count() < want && static_cast<int64_t>(c.rows) * std::min(c.cols, W) >= 2 * MIN_PIXELS) {
    if (c.cols > 64 && c.rows <= 128) {
      c.cols /= 2;
    } else {
      const int half = (c.rows / 2 + align - 1) / align * align;
      if (half >= c.rows) break;
      c.rows = half;
    }
  }
  return c;
}

static bool is_symmetric(const float* w, int K) {
  for (int i = 0; i < K / 2; ++i)
    if (w[i] != w[K - 1 - i]) return false;
  return true;
}

static SsimConst ssim_const(const float* win, int K, int dtype, double shift,
                            double C1, double C2) {
  return SsimConst{win, is_symmetric(win, K),
                   !(std::min(C1, C2) > 1e-15 && std::max(C1, C2) < 1e15),
                   dtype != FA_U8 && dtype != FA_F16,
                   static_cast<float>(shift), static_cast<float>(C1),
                   static_cast<float>(C2)};
}

struct Task {
  int plane, row0, rows, col0, cols;
};

static int ssim_impl(const void* x, const void* y, int dtype, int N, int C,
                     int H, int W, const float* win, int K, double shift,
                     double C1, double C2, float* map_out, bool want_cs,
                     double* out_a, double* out_b) {
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (K < 1 || K > MAX_WIN) return FA_E_WINDOW;
  const int Hout = H - K + 1, Wout = W - K + 1;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  const int planes = N * C;
  const SsimConst k = ssim_const(win, K, dtype, shift, C1, C2);

  const Cut cut = cut_plane(planes, Hout, Wout, 1);
  std::vector<Task> tasks;
  for (int p = 0; p < planes; ++p)
    for (int r = 0; r < Hout; r += cut.rows)
      for (int c = 0; c < Wout; c += cut.cols)
        tasks.push_back(Task{p, r, std::min(cut.rows, Hout - r), c,
                             std::min(cut.cols, Wout - c)});
  std::vector<double> sums(2 * tasks.size(), 0.0);

  FA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    pool().run(static_cast<int64_t>(tasks.size()), [&](int64_t i) {
      const Task& t = tasks[i];
      const int64_t base = static_cast<int64_t>(t.plane) * H * W;
      for (int c = t.col0; c < t.col0 + t.cols; c += SSIM_COLS) {
        const RowSrc src{xp + base, yp + base, W, c, load_plane<scalar_t>};
        const int cols = std::min(SSIM_COLS, t.col0 + t.cols - c);
        float* map = map_out ? map_out + (static_cast<int64_t>(t.plane) * Hout + t.row0) * Wout + c
                             : nullptr;
        if (want_cs) {
          ssim_tile_k<SUM_BOTH>(K, src, t.row0, t.rows, cols, k, nullptr, 0,
                                &sums[2 * i], &sums[2 * i + 1]);
        } else {
          ssim_tile_k<SUM_SSIM>(K, src, t.row0, t.rows, cols, k, map, Wout,
                                &sums[2 * i], nullptr);
        }
      }
    });
  })

  // fold task sums back to one value per plane, in a fixed order
  for (int p = 0; p < planes; ++p) out_a[p] = 0.0;
  for (size_t i = 0; i < tasks.size(); ++i) out_a[tasks[i].plane] += sums[2 * i];
  if (want_cs) {
    for (int p = 0; p < planes; ++p) out_b[p] = 0.0;
    for (size_t i = 0; i < tasks.size(); ++i) out_b[tasks[i].plane] += sums[2 * i + 1];
    // divide, do not multiply by a precomputed reciprocal
    const double npix = static_cast<double>(Hout) * Wout;
    for (int p = 0; p < planes; ++p) {
      out_a[p] /= npix;
      out_b[p] /= npix;
    }
  }
  return FA_OK;
}

// -------------------------------------------------------------------------
// MS-SSIM pyramid
//
// The whole pyramid in one call and two parallel regions. A task of the first
// takes a region of the frame that fits its L2 and does everything that needs
// the frame itself: scale 0, scale 1 off a 2x2 mean formed on the fly, and
// that region of levels 2 and up. The second scores those levels, which hold
// a twelfth of the frame -- the only thing stored.
//
// Run from Python, every scale alternated between torch's OpenMP pool and
// this one, and each pool spins for a while after its region ends: at 512x512
// that interference was well over half of MS-SSIM's wall time.
// -------------------------------------------------------------------------

constexpr int MS_MAX = 16;

struct MsLevel { int H, W; int64_t off; };   // off: x planes, then y planes

// Levels 2.. of rows [r0, r1) x columns [c0, c1) of one plane of the frame,
// both ends multiples of 2^(n-1) or the frame's own edge.
template <typename T>
static void ms_pyramid(const T* src, const MsLevel* lv, int n, int64_t plane,
                       float* pyr, int r0, int r1, int c0, int c1) {
  const int W = lv[0].W, w1 = lv[1].W;
  const int l0 = c0 >> 1, l1 = std::min(c1 >> 1, w1);
  float* tmp = ssim_scratch(2 * static_cast<size_t>(l1 - l0) + 32);
  float* tmp1 = tmp + (l1 - l0) + 16;
  auto at = [&](int l) { return pyr + lv[l].off + plane * lv[l].H * lv[l].W; };
  const int b0 = c0 >> 2, b1 = std::min(c1 >> 2, lv[2].W);
  if (b1 <= b0) return;
  for (int r = r0 >> 2; r < std::min(r1 >> 2, lv[2].H); ++r) {
    const T* s = src + 4 * static_cast<int64_t>(r) * W + 2 * l0;
    pool2_row<T>(s, s + W, tmp, 2 * (b1 - b0));
    pool2_row<T>(s + 2 * static_cast<int64_t>(W), s + 3 * static_cast<int64_t>(W), tmp1,
                 2 * (b1 - b0));
    pool2_row<float>(tmp, tmp1, at(2) + static_cast<int64_t>(r) * lv[2].W + b0, b1 - b0);
  }
  for (int l = 3; l < n; ++l) {
    const int a0 = c0 >> l, a1 = std::min(c1 >> l, lv[l].W), up = lv[l - 1].W;
    if (a1 <= a0) return;
    for (int r = r0 >> l; r < std::min(r1 >> l, lv[l].H); ++r) {
      const float* s = at(l - 1) + 2 * static_cast<int64_t>(r) * up + 2 * a0;
      pool2_row<float>(s, s + up, at(l) + static_cast<int64_t>(r) * lv[l].W + a0, a1 - a0);
    }
  }
}

// Means of every (scale, plane): SSIM at the coarsest, cs at the others.
static int ms_ssim_means(const void* x, const void* y, int dtype, int planes,
                         int H, int W, const float* win, int K, double shift,
                         double C1, double C2, int n, double* out) {
  MsLevel lv[MS_MAX];
  int64_t total = 0;
  for (int l = 0; l < n; ++l) {
    lv[l] = MsLevel{l ? lv[l - 1].H / 2 : H, l ? lv[l - 1].W / 2 : W, total};
    if (lv[l].H < K || lv[l].W < K) return FA_E_SHAPE;
    if (l >= 2) total += static_cast<int64_t>(planes) * lv[l].H * lv[l].W;
  }
  const SsimConst k = ssim_const(win, K, dtype, shift, C1, C2);
  // not a std::vector: it would write every page once just to clear it
  std::unique_ptr<float[]> pyr(total ? new float[2 * static_cast<size_t>(total)] : nullptr);

  struct Tile { int scale, plane, row0, rows, col0, cols; };
  std::vector<Tile> tasks;
  auto add = [&](int l, const Cut& c, int h, int w) {
    for (int p = 0; p < planes; ++p)
      for (int r = 0; r < h; r += c.rows)
        for (int q = 0; q < w; q += c.cols)
          tasks.push_back(Tile{l, p, r, std::min(c.rows, h - r), q, std::min(c.cols, w - q)});
  };
  // one strip of one scale; the last scale's score is its SSIM
  auto score = [&](int l, const RowSrc& src, int row0, int row1, int col0, int col1, double* s) {
    row1 = std::min(row1, lv[l].H - K + 1);
    col1 = std::min(col1, lv[l].W - K + 1);
    if (row1 <= row0) return;
    RowSrc t = src;
    for (t.col = col0; t.col < col1; t.col += SSIM_COLS) {
      const int cols = std::min(SSIM_COLS, col1 - t.col);
      if (l == n - 1) {
        ssim_tile_k<SUM_SSIM>(K, t, row0, row1 - row0, cols, k, nullptr, 0, s, nullptr);
      } else {
        ssim_tile_k<SUM_CS>(K, t, row0, row1 - row0, cols, k, nullptr, 0, nullptr, s);
      }
    }
  };
  auto fold = [&](const std::vector<double>& sums, int per) {
    for (size_t i = 0; i < tasks.size(); ++i)
      for (int l = 0; l < per; ++l)
        out[static_cast<size_t>(tasks[i].scale + l) * planes + tasks[i].plane] += sums[i * per + l];
  };
  std::fill(out, out + static_cast<size_t>(n) * planes, 0.0);

  const int align = 1 << (n - 1);
  Cut cut = cut_plane(planes, H, W, align);
  cut.cols = std::max(cut.cols, align);
  add(0, cut, H, W);
  const int near = std::min(n, 2);
  std::vector<double> sums(near * tasks.size(), 0.0);
  FA_DISPATCH(dtype, {
    pool().run(static_cast<int64_t>(tasks.size()), [&](int64_t i) {
      const Tile& t = tasks[i];
      const int64_t base = static_cast<int64_t>(t.plane) * H * W;
      const scalar_t* xp = static_cast<const scalar_t*>(x) + base;
      const scalar_t* yp = static_cast<const scalar_t*>(y) + base;
      const int r1 = t.row0 + t.rows, c1 = t.col0 + t.cols;
      score(0, RowSrc{xp, yp, W, 0, load_plane<scalar_t>}, t.row0, r1, t.col0, c1, &sums[near * i]);
      if (n > 1)
        score(1, RowSrc{xp, yp, W, 0, load_pooled<scalar_t>}, t.row0 / 2, r1 / 2, t.col0 / 2,
              c1 / 2, &sums[near * i + 1]);
      if (n > 2) {
        ms_pyramid<scalar_t>(xp, lv, n, t.plane, pyr.get(), t.row0, r1, t.col0, c1);
        ms_pyramid<scalar_t>(yp, lv, n, t.plane, pyr.get() + total, t.row0, r1, t.col0, c1);
      }
    });
  })
  fold(sums, near);

  if (n > 2) {
    tasks.clear();
    for (int l = 2; l < n; ++l) {
      const int h = lv[l].H - K + 1, w = lv[l].W - K + 1;
      add(l, cut_plane(planes, h, w, 1), h, w);
    }
    sums.assign(tasks.size(), 0.0);
    pool().run(static_cast<int64_t>(tasks.size()), [&](int64_t i) {
      const Tile& t = tasks[i];
      const float* p = pyr.get() + lv[t.scale].off +
                       static_cast<int64_t>(t.plane) * lv[t.scale].H * lv[t.scale].W;
      score(t.scale, RowSrc{p, p + total, lv[t.scale].W, 0, load_plane<float>}, t.row0,
            t.row0 + t.rows, t.col0, t.col0 + t.cols, &sums[i]);
    });
    fold(sums, 1);
  }
  for (int l = 0; l < n; ++l)
    for (int p = 0; p < planes; ++p)
      out[static_cast<size_t>(l) * planes + p] /=
          static_cast<double>(lv[l].H - K + 1) * (lv[l].W - K + 1);
  return FA_OK;
}

// -------------------------------------------------------------------------
// GMSD
//
// Same shape as the CUDA kernel: optional 2x box downsample, a Prewitt pair,
// the similarity map and its first two moments, with nothing full-resolution
// written out. Three downsampled rows are enough state to produce one output
// row, so the whole thing runs out of a 3-row ring in L1.
//
// The map is q = (2 g1 g2 + T) / (g1^2 + g2^2 + T). With s the squared gradient
// magnitude (plus eps), the tiles form its distance from 1,
//
//     1 - q = (s1 + s2 - 2 sqrt(s1 s2)) / (s1 + s2 + T),
//
// which takes one root instead of two and has the same deviation. It is also
// exactly 0 for equal patches however -ffast-math groups the sums, as
// sqrt(s * s) is s.
// -------------------------------------------------------------------------

// Under /fp:fast MSVC scored wrongly around samples that overflow.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on, push)
#endif

// q does not change when gradients are divided by sqrt(T) and eps by T, and T
// becomes 1. Then only gradients 1e9 times the data range can overflow the
// product of two squares; fa_cpu_gmsd scores such a tile again with a root each,
// and in the original units.
struct GmsdConst {
  float unit, eps, T;
  GmsdConst(double Tc, double e, bool scale) {
    scale = scale && Tc >= 1e-12 && Tc <= 1e30;
    unit = scale ? static_cast<float>(1.0 / std::sqrt(Tc)) : 1.0f;
    eps = static_cast<float>(scale ? e / Tc : e);
    T = scale ? 1.0f : static_cast<float>(Tc);
  }
};

constexpr int GMSD_COLS = 1024;   // widest tile: six ring rows of it fit L1

// Free functions, not lambda bodies: see ssim_products.
template <typename T>
static void gmsd_load_row_down(const T* FA_RESTRICT xr, const T* FA_RESTRICT yr,
                               float* FA_RESTRICT dx, float* FA_RESTRICT dy,
                               const int span, const int W) {
  for (int c = 0; c < span; ++c) {
    dx[c] = 0.25f * (static_cast<float>(xr[2 * c]) + static_cast<float>(xr[2 * c + 1]) +
                     static_cast<float>(xr[2 * c + W]) + static_cast<float>(xr[2 * c + W + 1]));
    dy[c] = 0.25f * (static_cast<float>(yr[2 * c]) + static_cast<float>(yr[2 * c + 1]) +
                     static_cast<float>(yr[2 * c + W]) + static_cast<float>(yr[2 * c + W + 1]));
  }
}

#if defined(FA_AVX2)
// Rows first, then neighbours: one horizontal add per eight outputs.
static void pool_row_f32(const float* a, const float* b, float* d, int n) {
  int c = 0;
  for (; c + 8 <= n; c += 8) {
    const __m256 u = _mm256_add_ps(_mm256_loadu_ps(a + 2 * c), _mm256_loadu_ps(b + 2 * c));
    const __m256 v = _mm256_add_ps(_mm256_loadu_ps(a + 2 * c + 8), _mm256_loadu_ps(b + 2 * c + 8));
    const __m256d h = _mm256_castps_pd(_mm256_hadd_ps(u, v));
    _mm256_storeu_ps(d + c, _mm256_mul_ps(_mm256_castpd_ps(_mm256_permute4x64_pd(h, 0xD8)),
                                          _mm256_set1_ps(0.25f)));
  }
  for (; c < n; ++c)
    d[c] = 0.25f * ((a[2 * c] + b[2 * c]) + (a[2 * c + 1] + b[2 * c + 1]));
}
template <>
inline void gmsd_load_row_down<float>(const float* FA_RESTRICT xr, const float* FA_RESTRICT yr,
                                      float* FA_RESTRICT dx, float* FA_RESTRICT dy,
                                      const int span, const int W) {
  pool_row_f32(xr, xr + W, dx, span);
  pool_row_f32(yr, yr + W, dy, span);
}
#endif

template <typename T>
static void gmsd_load_row_plain(const T* FA_RESTRICT xr, const T* FA_RESTRICT yr,
                                float* FA_RESTRICT dx, float* FA_RESTRICT dy,
                                const int span) {
  for (int c = 0; c < span; ++c) {
    dx[c] = static_cast<float>(xr[c]);
    dy[c] = static_cast<float>(yr[c]);
  }
}

// One row of 1 - q. WIDE: with a root each.
template <bool WIDE>
static void gmsd_row(const float* const* FA_RESTRICT x, const float* const* FA_RESTRICT y,
                     float* FA_RESTRICT e, const int cols, const float unit,
                     const float eps, const float T) {
  const float* FA_RESTRICT x0 = x[0];
  const float* FA_RESTRICT x1 = x[1];
  const float* FA_RESTRICT x2 = x[2];
  const float* FA_RESTRICT y0 = y[0];
  const float* FA_RESTRICT y1 = y[1];
  const float* FA_RESTRICT y2 = y[2];
  for (int c = 0; c < cols; ++c) {
    const float ax = ((x0[c] - x0[c + 2]) + (x1[c] - x1[c + 2]) + (x2[c] - x2[c + 2])) * unit;
    const float ay = ((x0[c] - x2[c]) + (x0[c + 1] - x2[c + 1]) + (x0[c + 2] - x2[c + 2])) * unit;
    const float bx = ((y0[c] - y0[c + 2]) + (y1[c] - y1[c + 2]) + (y2[c] - y2[c + 2])) * unit;
    const float by = ((y0[c] - y2[c]) + (y0[c + 1] - y2[c + 1]) + (y0[c + 2] - y2[c + 2])) * unit;
    const float s1 = (ax * ax + ay * ay) + eps;
    const float s2 = (bx * bx + by * by) + eps;
    if (WIDE) {
      const float d = std::sqrt(s1) - std::sqrt(s2);
      e[c] = d * d / (s1 + s2 + T);
    } else {
      e[c] = (s1 + s2 - 2.0f * std::sqrt(s1 * s2)) / (s1 + s2 + T);
    }
  }
}

template <typename T, bool DOWN, bool WIDE>
static void gmsd_tile(const T* xp, const T* yp, int H, int W,
                      const GmsdConst& k, const Task& t,
                      double* out_sum, double* out_sumsq) {
  const int cols = t.cols;
  const int span = cols + 2;
  const int64_t plane_off = static_cast<int64_t>(t.plane) * H * W;

  float* bx = ssim_scratch(7 * static_cast<size_t>(span));
  float* by = bx + 3 * static_cast<size_t>(span);
  float* e = by + 3 * static_cast<size_t>(span);

  auto load_row = [&](int dr) {
    float* FA_RESTRICT dx = bx + static_cast<size_t>(dr % 3) * span;
    float* FA_RESTRICT dy = by + static_cast<size_t>(dr % 3) * span;
    if (DOWN) {
      gmsd_load_row_down<T>(xp + plane_off + static_cast<int64_t>(2 * dr) * W + 2 * t.col0,
                            yp + plane_off + static_cast<int64_t>(2 * dr) * W + 2 * t.col0,
                            dx, dy, span, W);
    } else {
      gmsd_load_row_plain<T>(xp + plane_off + static_cast<int64_t>(dr) * W + t.col0,
                             yp + plane_off + static_cast<int64_t>(dr) * W + t.col0,
                             dx, dy, span);
    }
  };

  load_row(t.row0);
  load_row(t.row0 + 1);

  double sum = 0.0, sumsq = 0.0;
  for (int o = 0; o < t.rows; ++o) {
    load_row(t.row0 + o + 2);
    const float* rx[3];
    const float* ry[3];
    for (int j = 0; j < 3; ++j) {
      rx[j] = bx + static_cast<size_t>((t.row0 + o + j) % 3) * span;
      ry[j] = by + static_cast<size_t>((t.row0 + o + j) % 3) * span;
    }
    gmsd_row<WIDE>(rx, ry, e, cols, k.unit / 3.0f, k.eps, k.T);
    for (int c = 0; c < cols; ++c) {
      const double v = e[c];
      sum += v;
      sumsq += v * v;
    }
  }
  *out_sum = sum;
  *out_sumsq = sumsq;
}

#if defined(FA_AVX2)
// The AVX2 tiles.
struct GmsdSums {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();   // sum(1 - q)
  __m256d q0 = _mm256_setzero_pd(), q1 = _mm256_setzero_pd();   // of its square
  void add(__m256 e) {
    const __m256d l = _mm256_cvtps_pd(_mm256_castps256_ps128(e));
    const __m256d u = _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1));
    s0 = _mm256_add_pd(s0, l);
    s1 = _mm256_add_pd(s1, u);
    q0 = _mm256_fmadd_pd(l, l, q0);
    q1 = _mm256_fmadd_pd(u, u, q1);
  }
  static double fold(__m256d a, __m256d b) {
    alignas(32) double v[4];
    _mm256_store_pd(v, _mm256_add_pd(a, b));
    return (v[0] + v[1]) + (v[2] + v[3]);
  }
};

static inline __m256 gmsd_e(__m256 s1, __m256 s2, __m256 T) {   // T: the scaled one
  const __m256 r = _mm256_sqrt_ps(_mm256_mul_ps(s1, s2)), s = _mm256_add_ps(s1, s2);
  return _mm256_div_ps(_mm256_fnmadd_ps(_mm256_set1_ps(2.0f), r, s), _mm256_add_ps(s, T));
}

// Rows are padded so that whole vectors may run past the tile: by the two
// halo columns and one vector.
constexpr int GMSD_ROW = (GMSD_COLS + 2 + 16 + 15) & ~15;

// uint8: pooled samples and both Prewitt sums are small integers, so
// everything up to the squared gradient is exact in 16-bit lanes.
template <bool DOWN>
static void gmsd_tile_u8(const uint8_t* xp, const uint8_t* yp, int H, int W,
                         const GmsdConst& k, const Task& t, double* out_sum,
                         double* out_sumsq) {
  constexpr int F = DOWN ? 2 : 1;
  const int cols = t.cols, span = cols + 2;
  const int64_t off = (static_cast<int64_t>(t.plane) * H + F * t.row0) * W + F * t.col0;
  alignas(32) int16_t buf[2][3][GMSD_ROW];
  std::memset(buf, 0, sizeof(buf));

  auto load = [&](int r) {
    for (int im = 0; im < 2; ++im) {
      const uint8_t* s = (im ? yp : xp) + off + static_cast<int64_t>(F * r) * W;
      int16_t* d = buf[im][r % 3];
      int c = 0;
      if (DOWN) {
        const __m256i one = _mm256_set1_epi8(1);
        for (; c + 16 <= span; c += 16) {
          const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 2 * c));
          const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 2 * c + W));
          _mm256_store_si256(reinterpret_cast<__m256i*>(d + c),
                             _mm256_add_epi16(_mm256_maddubs_epi16(a, one),
                                              _mm256_maddubs_epi16(b, one)));
        }
        for (; c < span; ++c)
          d[c] = static_cast<int16_t>(s[2 * c] + s[2 * c + 1] + s[2 * c + W] + s[2 * c + W + 1]);
      } else {
        for (; c + 16 <= span; c += 16)
          _mm256_store_si256(reinterpret_cast<__m256i*>(d + c), _mm256_cvtepu8_epi16(
              _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + c))));
        for (; c < span; ++c) d[c] = s[c];
      }
    }
  };
  load(0);
  load(1);

  constexpr float UNIT = DOWN ? 1.0f / 12.0f : 1.0f / 3.0f;   // of a Prewitt sum
  const __m256 k2 = _mm256_set1_ps(UNIT * UNIT * k.unit * k.unit);
  const __m256 ep = _mm256_set1_ps(k.eps), T = _mm256_set1_ps(k.T);
  const int last = ((cols + 15) & ~15) - 16;
  // the unpacks below leave columns 0-3, 8-11 in one vector, 4-7, 12-15 in the other
  alignas(32) int32_t m[2][8];
  for (int i = 0; i < 16; ++i) m[(i >> 2) & 1][(i & 3) | ((i >> 3) << 2)] = last + i < cols ? -1 : 0;

  GmsdSums acc;
  for (int o = 0; o < t.rows; ++o) {
    load(o + 2);
    const int ia = o % 3, ib = (o + 1) % 3, ic = (o + 2) % 3;   // rows o, o+1, o+2
    for (int c = 0; c < cols; c += 16) {
      __m256 g[2][2];
      for (int im = 0; im < 2; ++im) {
        auto at = [&](int r, int k) {
          return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(buf[im][r] + c + k));
        };
        // dx = (a0 + b0 + c0) - (a2 + b2 + c2),  dy = (a0 + a1 + a2) - (c0 + c1 + c2)
        const __m256i u = _mm256_sub_epi16(at(ia, 0), at(ic, 2));
        const __m256i v = _mm256_sub_epi16(at(ia, 2), at(ic, 0));
        const __m256i dx = _mm256_add_epi16(_mm256_sub_epi16(u, v),
                                            _mm256_sub_epi16(at(ib, 0), at(ib, 2)));
        const __m256i dy = _mm256_add_epi16(_mm256_add_epi16(u, v),
                                            _mm256_sub_epi16(at(ia, 1), at(ic, 1)));
        const __m256i lo = _mm256_unpacklo_epi16(dx, dy), hi = _mm256_unpackhi_epi16(dx, dy);
        g[im][0] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(lo, lo)), k2, ep);
        g[im][1] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(hi, hi)), k2, ep);
      }
      for (int h = 0; h < 2; ++h) {
        __m256 e = gmsd_e(g[0][h], g[1][h], T);
        if (c == last)
          e = _mm256_and_ps(e, _mm256_load_ps(reinterpret_cast<const float*>(m[h])));
        acc.add(e);
      }
    }
  }
  *out_sum = GmsdSums::fold(acc.s0, acc.s1);
  *out_sumsq = GmsdSums::fold(acc.q0, acc.q1);
}

// The narrow float types.
template <typename T, bool DOWN>
static void gmsd_tile_f32(const T* xp, const T* yp, int H, int W,
                          const GmsdConst& k, const Task& t, double* out_sum,
                          double* out_sumsq) {
  constexpr int F = DOWN ? 2 : 1;
  const int cols = t.cols, span = cols + 2;
  const int64_t off = (static_cast<int64_t>(t.plane) * H + F * t.row0) * W + F * t.col0;
  alignas(32) float buf[2][3][GMSD_ROW];
  std::memset(buf, 0, sizeof(buf));
  auto load = [&](int r) {
    const int64_t o = off + static_cast<int64_t>(F * r) * W;
    if (DOWN) {
      gmsd_load_row_down<T>(xp + o, yp + o, buf[0][r % 3], buf[1][r % 3], span, W);
    } else {
      gmsd_load_row_plain<T>(xp + o, yp + o, buf[0][r % 3], buf[1][r % 3], span);
    }
  };
  load(0);
  load(1);
  constexpr float THIRD = 1.0f / 3.0f;
  const __m256 k2 = _mm256_set1_ps(THIRD * THIRD * k.unit * k.unit);
  const __m256 ep = _mm256_set1_ps(k.eps), Tv = _mm256_set1_ps(k.T);
  const int last = ((cols + 7) & ~7) - 8;
  alignas(32) int32_t m[8];
  for (int i = 0; i < 8; ++i) m[i] = last + i < cols ? -1 : 0;

  GmsdSums acc;
  for (int o = 0; o < t.rows; ++o) {
    load(o + 2);
    const int ia = o % 3, ib = (o + 1) % 3, ic = (o + 2) % 3;
    for (int c = 0; c < cols; c += 8) {
      __m256 g[2];
      for (int im = 0; im < 2; ++im) {
        auto at = [&](int r, int k) { return _mm256_loadu_ps(buf[im][r] + c + k); };
        const __m256 u = _mm256_sub_ps(at(ia, 0), at(ic, 2));
        const __m256 v = _mm256_sub_ps(at(ia, 2), at(ic, 0));
        const __m256 dx = _mm256_add_ps(_mm256_sub_ps(u, v), _mm256_sub_ps(at(ib, 0), at(ib, 2)));
        const __m256 dy = _mm256_add_ps(_mm256_add_ps(u, v), _mm256_sub_ps(at(ia, 1), at(ic, 1)));
        g[im] = _mm256_fmadd_ps(_mm256_fmadd_ps(dx, dx, _mm256_mul_ps(dy, dy)), k2, ep);
      }
      __m256 e = gmsd_e(g[0], g[1], Tv);
      if (c == last) e = _mm256_and_ps(e, _mm256_load_ps(reinterpret_cast<const float*>(m)));
      acc.add(e);
    }
  }
  *out_sum = GmsdSums::fold(acc.s0, acc.s1);
  *out_sumsq = GmsdSums::fold(acc.q0, acc.q1);
}
#endif

template <typename T, bool DOWN>
static void gmsd_any(const T* xp, const T* yp, int H, int W, const GmsdConst& k,
                     const Task& t, double* s, double* sq) {
#if defined(FA_AVX2)
  if constexpr (std::is_same<T, uint8_t>::value) {
    return gmsd_tile_u8<DOWN>(xp, yp, H, W, k, t, s, sq);
  } else if constexpr (!std::is_same<T, double>::value) {
    return gmsd_tile_f32<T, DOWN>(xp, yp, H, W, k, t, s, sq);
  }
#endif
  gmsd_tile<T, DOWN, false>(xp, yp, H, W, k, t, s, sq);
}

#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(pop)
#endif

// std::isfinite is always true under -ffast-math.
static bool finite_at(const double* p) {
  uint64_t u;
  std::memcpy(&u, p, sizeof(u));
  return (u >> 52 & 0x7FF) != 0x7FF;
}

// torch's clamp_min(0): NaN stays NaN, which `t < 0 ? 0 : t` does not ensure
// under -ffast-math.
static double clamp_min0(double t) {
  uint64_t u;
  std::memcpy(&u, &t, sizeof(u));
  return u >> 63 && u << 1 <= 0xFFE0000000000000u ? 0.0 : t;
}

// -------------------------------------------------------------------------
// RGB -> luma with the border crop folded in (see fa_cuda.cu's
// luma_pair_kernel): one pass over the strided, cropped RGB view of each
// frame, writing the contiguous luma plane in the working dtype. Same
// ((cr*r + cg*g) + cb*b) + off chain as functional.rgb_to_luma.
// -------------------------------------------------------------------------

template <typename T, typename O>
static void luma_rows(const T* FA_RESTRICT src, O* FA_RESTRICT dst, int64_t sC,
                      int Wc, O cr, O cg, O cb, O off, bool has_off) {
  const T* FA_RESTRICT r = src;
  const T* FA_RESTRICT g = src + sC;
  const T* FA_RESTRICT b = src + 2 * sC;
  if (has_off) {
    for (int c = 0; c < Wc; ++c)
      dst[c] = ((cr * static_cast<O>(static_cast<float>(r[c])) +
                 cg * static_cast<O>(static_cast<float>(g[c]))) +
                cb * static_cast<O>(static_cast<float>(b[c]))) + off;
  } else {
    for (int c = 0; c < Wc; ++c)
      dst[c] = (cr * static_cast<O>(static_cast<float>(r[c])) +
                cg * static_cast<O>(static_cast<float>(g[c]))) +
               cb * static_cast<O>(static_cast<float>(b[c]));
  }
}

// float64 input widens exactly rather than through float
template <>
inline void luma_rows<double, double>(const double* FA_RESTRICT src,
                                      double* FA_RESTRICT dst, int64_t sC,
                                      int Wc, double cr, double cg, double cb,
                                      double off, bool has_off) {
  const double* FA_RESTRICT r = src;
  const double* FA_RESTRICT g = src + sC;
  const double* FA_RESTRICT b = src + 2 * sC;
  for (int c = 0; c < Wc; ++c) {
    const double v = (cr * r[c] + cg * g[c]) + cb * b[c];
    dst[c] = has_off ? v + off : v;
  }
}

template <typename T, typename O>
static void luma_pair(const T* x, const T* y, O* ox, O* oy, int N, int Hc,
                      int Wc, int64_t sN, int64_t sC, int64_t sH, double cr,
                      double cg, double cb, double off) {
  const int64_t rows = static_cast<int64_t>(N) * Hc;
  // ~64k pixels per task: enough to amortise the hand-off, small enough to
  // spread a single 1080p frame over every core
  const int64_t per = std::max<int64_t>(1, 65536 / std::max(Wc, 1));
  const int64_t ntasks = (rows + per - 1) / per;
  const O fr = static_cast<O>(cr), fg = static_cast<O>(cg),
          fb = static_cast<O>(cb), fo = static_cast<O>(off);
  const bool has_off = off != 0.0;
  pool().run(ntasks, [&](int64_t t) {
    const int64_t r0 = t * per, r1 = std::min(rows, r0 + per);
    for (int64_t rr = r0; rr < r1; ++rr) {
      const int64_t n = rr / Hc, row = rr - n * Hc;
      const int64_t si = n * sN + row * sH;
      const int64_t di = rr * Wc;
      luma_rows<T, O>(x + si, ox + di, sC, Wc, fr, fg, fb, fo, has_off);
      luma_rows<T, O>(y + si, oy + di, sC, Wc, fr, fg, fb, fo, has_off);
    }
  });
}

}  // namespace cpu
}  // namespace fa

// --------------------------------------------------------------------------
// C ABI
// --------------------------------------------------------------------------

using namespace fa::cpu;

extern "C" {

FA_API int fa_cpu_abi_version(void) { return FA_ABI_VERSION; }

FA_API int fa_cpu_has_avx2(void) {
#if defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || defined(_M_IX86)
#if defined(_MSC_VER)
  int regs[4];
  __cpuid(regs, 0);
  if (regs[0] < 7) return 0;
  __cpuid(regs, 1);
  const bool osxsave = (regs[2] & (1 << 27)) != 0;
  const bool avx = (regs[2] & (1 << 28)) != 0;
  if (!osxsave || !avx) return 0;
  // XMM and YMM state must actually be saved by the OS, or a VEX-encoded
  // instruction faults even though CPUID advertises the feature.
  const unsigned long long xcr0 = _xgetbv(0);
  if ((xcr0 & 0x6) != 0x6) return 0;
  __cpuidex(regs, 7, 0);
  return (regs[1] & (1 << 5)) != 0 ? 1 : 0;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") ? 1 : 0;
#endif
#else
  return 0;
#endif
}

FA_API int fa_cpu_set_num_threads(int n) {
  if (n > 0) g_nthreads.store(n, std::memory_order_relaxed);
  TaskPool& p = pool();
  if (n > 0 && p.size() != n) p.resize(n);
  return p.size();
}

FA_API int fa_cpu_num_threads(void) { return pool().size(); }

FA_API int fa_cpu_pool_run(int64_t ntasks, fa_task_fn fn, void* ctx) {
  if (!fn) return FA_E_ARG;
  pool().run(ntasks, [&](int64_t i) { fn(ctx, i); });
  return FA_OK;
}

FA_API int fa_cpu_luma_pair(const void* x, const void* y, int dtype,
                            int N, int Hc, int Wc,
                            int64_t sN, int64_t sC, int64_t sH,
                            double cr, double cg, double cb, double off,
                            int out_dtype, void* out_x, void* out_y) {
  if (!x || !y || !out_x || !out_y) return FA_E_ARG;
  if (N <= 0 || Hc <= 0 || Wc <= 0) return FA_E_SHAPE;
  if (out_dtype == FA_F32) {
    FA_DISPATCH(dtype, {
      luma_pair<scalar_t, float>(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),
          static_cast<float*>(out_x), static_cast<float*>(out_y), N, Hc, Wc,
          sN, sC, sH, cr, cg, cb, off);
    })
  } else if (out_dtype == FA_F64) {
    FA_DISPATCH(dtype, {
      luma_pair<scalar_t, double>(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),
          static_cast<double*>(out_x), static_cast<double*>(out_y), N, Hc, Wc,
          sN, sC, sH, cr, cg, cb, off);
    })
  } else {
    return FA_E_DTYPE;
  }
  return FA_OK;
}

// psnr_bias == FA_PSNR_NONE means "skip the dB conversion", matching the CUDA
// side's sentinel.
//
// Sums, divided, and optionally converted to dB -- the whole reduction, before
// returning to Python. Doing those last three steps as torch ops on scalar
// tensors cost ~10us of dispatch per call, which at 512x512 was half the total
// runtime of `psnr()`. The CUDA path has always folded them into its finalize
// kernel; this is the CPU counterpart.
FA_API int fa_cpu_pixel_reduce(const void* a, const void* b, int dtype,
                               int64_t n_images, int64_t n_per_image,
                               int op, double param, double psnr_bias,
                               int per_image, double* out) {
  if (!a || !b || !out) return FA_E_ARG;
  if (n_images <= 0 || n_per_image <= 0) return FA_E_SHAPE;

  double stack_sums[64];
  std::vector<double> heap_sums;
  double* sums = stack_sums;
  if (n_images > static_cast<int64_t>(sizeof(stack_sums) / sizeof(double))) {
    heap_sums.resize(static_cast<size_t>(n_images));
    sums = heap_sums.data();
  }

  const int rc = pixel_sums(a, b, dtype, n_images, n_per_image, op, param, sums);
  if (rc != FA_OK) return rc;

  const bool want_psnr = (psnr_bias != FA_PSNR_NONE);
  // divide, do not multiply by a precomputed reciprocal: the last ulp is the
  // difference between an exact integer uint8 sum and one that is off by one
  const double n_each = static_cast<double>(n_per_image);
  const double n_total = static_cast<double>(n_images) * n_each;

  if (!per_image) {
    double acc = 0.0;
    for (int64_t i = 0; i < n_images; ++i) acc += sums[i];
    const double mean = acc / n_total;
    // mean == 0 gives log10(0) == -inf, hence +inf dB, which is correct
    out[0] = want_psnr ? psnr_bias - 10.0 * std::log10(mean) : mean;
    return FA_OK;
  }
  for (int64_t i = 0; i < n_images; ++i) {
    const double m = sums[i] / n_each;
    out[i] = want_psnr ? psnr_bias - 10.0 * std::log10(m) : m;
  }
  return FA_OK;
}

FA_API int fa_cpu_ssim(const void* x, const void* y, int dtype,
                       int N, int C, int H, int W,
                       const float* win, int K,
                       double shift, double C1, double C2,
                       float* map_out, double* out_per_plane) {
  if (!x || !y || !win || !out_per_plane) return FA_E_ARG;
  return ssim_impl(x, y, dtype, N, C, H, W, win, K, shift, C1, C2, map_out,
                   false, out_per_plane, nullptr);
}

// Plane means of the SSIM map and of its contrast-structure factor -- the
// per-scale primitive MS-SSIM is built out of.
FA_API int fa_cpu_ssim_cs(const void* x, const void* y, int dtype,
                          int N, int C, int H, int W,
                          const float* win, int K,
                          double shift, double C1, double C2,
                          double* out_ssim, double* out_cs) {
  if (!x || !y || !win || !out_ssim || !out_cs) return FA_E_ARG;
  return ssim_impl(x, y, dtype, N, C, H, W, win, K, shift, C1, C2, nullptr,
                   true, out_ssim, out_cs);
}

// MS-SSIM end to end: the pyramid, the per-scale (ssim, cs) plane means and
// the weighted product, matching functional.ms_ssim's Python chain operation
// for operation. Either output may be null.
FA_API int fa_cpu_ms_ssim(const void* x, const void* y, int dtype,
                          int N, int C, int H, int W,
                          const float* win, int K,
                          double shift, double C1, double C2,
                          int n_scales, const double* weights,
                          double* out_per_image, double* out_total) {
  if (!x || !y || !win || !weights) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (K < 1 || K > MAX_WIN) return FA_E_WINDOW;
  if (n_scales < 1 || n_scales > MS_MAX) return FA_E_ARG;
  const int planes = N * C;
  if (dtype < FA_U8 || dtype > FA_F64) return FA_E_DTYPE;

  std::vector<double> means(static_cast<size_t>(n_scales) * planes);
  const int rc = ms_ssim_means(x, y, dtype, planes, H, W, win, K, shift, C1, C2,
                               n_scales, means.data());
  if (rc != FA_OK) return rc;

  // stack -> clamp_min(0) -> pow(weights) -> prod over scales -> mean over
  // channels -> mean over images. The product runs from scale 0 like torch's.
  double run = 0.0;
  for (int n = 0; n < N; ++n) {
    double acc = 0.0;
    for (int c = 0; c < C; ++c) {
      const size_t p = static_cast<size_t>(n) * C + c;
      double v = 1.0;
      for (int i = 0; i < n_scales; ++i) {
        v *= std::pow(clamp_min0(means[static_cast<size_t>(i) * planes + p]), weights[i]);
      }
      acc += v;
    }
    const double m = acc / C;
    if (out_per_image) out_per_image[n] = m;
    run += m;
  }
  if (out_total) *out_total = run / N;
  return FA_OK;
}

FA_API int fa_cpu_gmsd(const void* x, const void* y, int dtype,
                       int N, int C, int H, int W,
                       double Tc, double eps, int downsample,
                       double* out_mean, double* out_std) {
  if (!x || !y || !out_mean || !out_std) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;

  const int Hd = downsample ? H / 2 : H;
  const int Wd = downsample ? W / 2 : W;
  const int Hout = Hd - 2, Wout = Wd - 2;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  const int planes = N * C;

  const GmsdConst k(Tc, eps, true), plain(Tc, eps, false);
  // Whole rows where they fit: that is what the prefetchers follow. Then
  // about ten strips per thread, none under ~4000 samples.
  const int64_t strips = static_cast<int64_t>(planes) * ((Wout + GMSD_COLS - 1) / GMSD_COLS);
  const int64_t per = std::max<int64_t>(1, 10 * static_cast<int64_t>(pool().size()) / strips);
  const int rows = std::max(static_cast<int>((Hout + per - 1) / per),
                            4000 / std::min(Wout, GMSD_COLS) + 1);
  std::vector<Task> tasks;
  for (int p = 0; p < planes; ++p)
    for (int r = 0; r < Hout; r += rows)
      for (int c = 0; c < Wout; c += GMSD_COLS)
        tasks.push_back(Task{p, r, std::min(rows, Hout - r), c,
                             std::min(GMSD_COLS, Wout - c)});

  std::vector<double> sums(tasks.size(), 0.0), sumsq(tasks.size(), 0.0);
  FA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    pool().run(static_cast<int64_t>(tasks.size()), [&](int64_t i) {
      if (downsample) {
        gmsd_any<scalar_t, true>(xp, yp, H, W, k, tasks[i], &sums[i], &sumsq[i]);
      } else {
        gmsd_any<scalar_t, false>(xp, yp, H, W, k, tasks[i], &sums[i], &sumsq[i]);
      }
    });
    for (size_t i = 0; i < tasks.size(); ++i) {
      if (finite_at(&sumsq[i])) continue;
      if (downsample) {
        gmsd_tile<scalar_t, true, true>(xp, yp, H, W, plain, tasks[i], &sums[i], &sumsq[i]);
      } else {
        gmsd_tile<scalar_t, false, true>(xp, yp, H, W, plain, tasks[i], &sums[i], &sumsq[i]);
      }
    }
  })

  std::vector<double> e(N, 0.0), e2(N, 0.0);
  for (size_t i = 0; i < tasks.size(); ++i) {
    e[tasks[i].plane / C] += sums[i];
    e2[tasks[i].plane / C] += sumsq[i];
  }
  const double npix = static_cast<double>(Hout) * Wout * C;
  for (int i = 0; i < N; ++i) {
    const double m = e[i] / npix, var = e2[i] / npix - m * m;
    out_mean[i] = 1.0 - m;
    // the maximum would turn a NaN into the score of equal images
    out_std[i] = finite_at(&e2[i]) ? std::sqrt(var > 0.0 ? var : 0.0) : e2[i];
  }
  return FA_OK;
}

}  // extern "C"
