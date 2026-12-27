// CPU building blocks for the image-metric kernels.
//
//   parallel_for   the process-wide pool (fa_cpu's), exceptions -> status code
//   Buf<T>         64-byte aligned scratch that throws std::bad_alloc
//   vf             8 float lanes: AVX2 when compiled for it, plain arrays the
//                  compiler vectorises (SSE/NEON) otherwise
//   vlog/vexp/...  float32 math on vf, ~1-2 ulp, no libm calls
//   load_row<T>    any input dtype -> float32 row
//
// Compiled without -ffast-math (see _cabi.py): sums do not vectorise by
// themselves, so reduce into a vf (or a VSum) and take hsum at the end.
// -ffp-contract=fast is on in the Linux AVX2 build, so `a*b - c*d` may round its
// two products differently: where identical images must give an exact result,
// write the expression so that both images go through the same code (or use a - b
// forms). The portable (SSE/NEON) and macOS builds have it off, and fuse only
// what fmadd()/fnmadd() say: compilers for ARM fuse the two images unalike.

#ifndef FRAME_ANALYTICS_IQA_CPU_H
#define FRAME_ANALYTICS_IQA_CPU_H

#include "iqa_abi.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <utility>

#if defined(__AVX2__)
#include <immintrin.h>
#define FA_AVX2 1
#endif

#if defined(_MSC_VER)
#define FA_RESTRICT __restrict
#define FA_INLINE __forceinline
#else
#define FA_RESTRICT __restrict__
#define FA_INLINE inline __attribute__((always_inline))
#endif

namespace fa {
namespace iqa {

// --------------------------------------------------------------------------
// threads
// --------------------------------------------------------------------------

typedef int (*pool_run_fn)(int64_t, fa_task_fn, void*);
extern pool_run_fn g_pool_run;   // core.cpp; null = run inline
extern std::atomic<int> g_threads;

inline int num_threads() {
  const int n = g_threads.load(std::memory_order_relaxed);
  return n > 0 ? n : 1;
}

// f(0..n-1) across the pool, calling thread included; nested calls run inline.
// A task that throws (bad_alloc) turns into FA_E_NOMEM, not std::terminate.
template <typename F>
int parallel_for(int64_t n, const F& f) {
  struct Ctx { const F* f; std::atomic<bool> bad; } ctx{&f, {false}};
  auto tramp = [](void* c, int64_t i) {
    Ctx* k = static_cast<Ctx*>(c);
    try { (*k->f)(i); } catch (...) { k->bad.store(true, std::memory_order_relaxed); }
  };
  if (!g_pool_run || n <= 1) {
    for (int64_t i = 0; i < n; ++i) tramp(&ctx, i);
  } else {
    g_pool_run(n, tramp, &ctx);
  }
  return ctx.bad.load() ? FA_E_NOMEM : FA_OK;
}

// --------------------------------------------------------------------------
// memory
// --------------------------------------------------------------------------

template <typename T>
class Buf {
 public:
  Buf() = default;
  explicit Buf(size_t n) { resize(n); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
  Buf(Buf&& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); }
  Buf& operator=(Buf&& o) noexcept { std::swap(p_, o.p_); std::swap(n_, o.n_); return *this; }
  ~Buf() { release(); }
  // contents are not preserved and not initialised
  void resize(size_t n) {
    if (n <= n_) return;
    release();
    const size_t bytes = (n * sizeof(T) + 63) / 64 * 64;
#if defined(_MSC_VER)
    p_ = static_cast<T*>(_aligned_malloc(bytes, 64));
#else
    void* q = nullptr;
    if (posix_memalign(&q, 64, bytes) != 0) q = nullptr;
    p_ = static_cast<T*>(q);
#endif
    if (!p_) throw std::bad_alloc();
    n_ = n;
  }
  T* data() { return p_; }
  const T* data() const { return p_; }
  T& operator[](size_t i) { return p_[i]; }
  size_t size() const { return n_; }

 private:
  void release() {
#if defined(_MSC_VER)
    _aligned_free(p_);
#else
    std::free(p_);
#endif
    p_ = nullptr;
    n_ = 0;
  }
  T* p_ = nullptr;
  size_t n_ = 0;
};

// Per-thread scratch that survives the call (no page faults the next time).
// Tag makes it private to one use; keep it to about a megabyte per thread.
template <typename Tag, typename T>
T* thread_scratch(size_t n) {
  static thread_local Buf<T> b;
  b.resize(n);
  return b.data();
}

// --------------------------------------------------------------------------
// 8-lane float vector
// --------------------------------------------------------------------------

constexpr int VL = 8;

#if defined(FA_AVX2)
struct vf {
  __m256 v;
  FA_INLINE vf() {}
  FA_INLINE vf(__m256 x) : v(x) {}
  FA_INLINE vf(float x) : v(_mm256_set1_ps(x)) {}
  static FA_INLINE vf load(const float* p) { return _mm256_loadu_ps(p); }
  static FA_INLINE vf load_u8(const uint8_t* p) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(
        _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
  }
  FA_INLINE void store(float* p) const { _mm256_storeu_ps(p, v); }
};
struct vi {
  __m256i v;
  FA_INLINE vi() {}
  FA_INLINE vi(__m256i x) : v(x) {}
  FA_INLINE vi(int32_t x) : v(_mm256_set1_epi32(x)) {}
};
FA_INLINE vf operator+(vf a, vf b) { return _mm256_add_ps(a.v, b.v); }
FA_INLINE vf operator-(vf a, vf b) { return _mm256_sub_ps(a.v, b.v); }
FA_INLINE vf operator*(vf a, vf b) { return _mm256_mul_ps(a.v, b.v); }
FA_INLINE vf operator/(vf a, vf b) { return _mm256_div_ps(a.v, b.v); }
FA_INLINE vf fmadd(vf a, vf b, vf c) { return _mm256_fmadd_ps(a.v, b.v, c.v); }   // a*b + c
FA_INLINE vf fnmadd(vf a, vf b, vf c) { return _mm256_fnmadd_ps(a.v, b.v, c.v); } // c - a*b
FA_INLINE vf vmin(vf a, vf b) { return _mm256_min_ps(a.v, b.v); }
FA_INLINE vf vmax(vf a, vf b) { return _mm256_max_ps(a.v, b.v); }
FA_INLINE vf vsqrt(vf a) { return _mm256_sqrt_ps(a.v); }
FA_INLINE vf vabs(vf a) { return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v); }
FA_INLINE vf vfloor(vf a) { return _mm256_floor_ps(a.v); }
FA_INLINE vf vround(vf a) { return _mm256_round_ps(a.v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
// comparisons give all-ones / all-zeros lanes for select() and mask_and()
FA_INLINE vf operator<(vf a, vf b) { return _mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ); }
FA_INLINE vf operator<=(vf a, vf b) { return _mm256_cmp_ps(a.v, b.v, _CMP_LE_OQ); }
FA_INLINE vf operator>(vf a, vf b) { return _mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ); }
FA_INLINE vf operator>=(vf a, vf b) { return _mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ); }
FA_INLINE vf mask_and(vf m, vf a) { return _mm256_and_ps(m.v, a.v); }             // m ? a : 0
FA_INLINE vf mask_or(vf a, vf b) { return _mm256_or_ps(a.v, b.v); }
FA_INLINE vf select(vf m, vf a, vf b) { return _mm256_blendv_ps(b.v, a.v, m.v); } // m ? a : b
FA_INLINE int movemask(vf m) { return _mm256_movemask_ps(m.v); }
FA_INLINE vi as_int(vf a) { return _mm256_castps_si256(a.v); }
FA_INLINE vf as_float(vi a) { return _mm256_castsi256_ps(a.v); }
FA_INLINE vi to_int(vf a) { return _mm256_cvtps_epi32(a.v); }                     // nearest
FA_INLINE vf to_float(vi a) { return _mm256_cvtepi32_ps(a.v); }
FA_INLINE vi operator+(vi a, vi b) { return _mm256_add_epi32(a.v, b.v); }
FA_INLINE vi operator-(vi a, vi b) { return _mm256_sub_epi32(a.v, b.v); }
FA_INLINE vi operator&(vi a, vi b) { return _mm256_and_si256(a.v, b.v); }
FA_INLINE vi operator|(vi a, vi b) { return _mm256_or_si256(a.v, b.v); }
template <int K> FA_INLINE vi shl(vi a) { return _mm256_slli_epi32(a.v, K); }
template <int K> FA_INLINE vi sar(vi a) { return _mm256_srai_epi32(a.v, K); }
FA_INLINE double hsum(vf a) {   // lanes widened first: exact to float64
  const __m256d d = _mm256_add_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a.v)),
                                  _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1)));
  const __m128d q = _mm_add_pd(_mm256_castpd256_pd128(d), _mm256_extractf128_pd(d, 1));
  return _mm_cvtsd_f64(_mm_add_sd(q, _mm_unpackhi_pd(q, q)));
}
// lanes 0..n-1 all-ones, the rest zero (0 <= n <= 8)
FA_INLINE vf first_n(int n) {
  return _mm256_castsi256_ps(_mm256_cmpgt_epi32(
      _mm256_set1_epi32(n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)));
}
#else
#define FA_LANES(E) for (int l = 0; l < VL; ++l) { E; }
struct vf {
  float v[VL];
  FA_INLINE vf() {}
  FA_INLINE vf(float x) { FA_LANES(v[l] = x) }
  static FA_INLINE vf load(const float* p) { vf r; std::memcpy(r.v, p, sizeof r.v); return r; }
  static FA_INLINE vf load_u8(const uint8_t* p) { vf r; FA_LANES(r.v[l] = (float)p[l]) return r; }
  FA_INLINE void store(float* p) const { std::memcpy(p, v, sizeof v); }
};
struct vi {
  int32_t v[VL];
  FA_INLINE vi() {}
  FA_INLINE vi(int32_t x) { FA_LANES(v[l] = x) }
};
FA_INLINE vf bits_f(const uint32_t* u) { vf r; std::memcpy(r.v, u, sizeof r.v); return r; }
#define FA_VOP(NAME, EXPR) \
  FA_INLINE vf NAME(vf a, vf b) { vf r; FA_LANES(r.v[l] = (EXPR)) return r; }
FA_VOP(operator+, a.v[l] + b.v[l])
FA_VOP(operator-, a.v[l] - b.v[l])
FA_VOP(operator*, a.v[l] * b.v[l])
FA_VOP(operator/, a.v[l] / b.v[l])
FA_VOP(vmin, a.v[l] < b.v[l] ? a.v[l] : b.v[l])
FA_VOP(vmax, a.v[l] > b.v[l] ? a.v[l] : b.v[l])
#undef FA_VOP
#if defined(__aarch64__) || defined(__ARM_FEATURE_FMA) || defined(__FMA__)
FA_INLINE vf fmadd(vf a, vf b, vf c) { vf r; FA_LANES(r.v[l] = __builtin_fmaf(a.v[l], b.v[l], c.v[l])) return r; }
FA_INLINE vf fnmadd(vf a, vf b, vf c) { vf r; FA_LANES(r.v[l] = __builtin_fmaf(-a.v[l], b.v[l], c.v[l])) return r; }
#else
FA_INLINE vf fmadd(vf a, vf b, vf c) { vf r; FA_LANES(r.v[l] = a.v[l] * b.v[l] + c.v[l]) return r; }
FA_INLINE vf fnmadd(vf a, vf b, vf c) { vf r; FA_LANES(r.v[l] = c.v[l] - a.v[l] * b.v[l]) return r; }
#endif
FA_INLINE vf vsqrt(vf a) { vf r; FA_LANES(r.v[l] = std::sqrt(a.v[l])) return r; }
FA_INLINE vf vabs(vf a) { vf r; FA_LANES(r.v[l] = std::fabs(a.v[l])) return r; }
FA_INLINE vf vfloor(vf a) { vf r; FA_LANES(r.v[l] = std::floor(a.v[l])) return r; }
FA_INLINE vf vround(vf a) { vf r; FA_LANES(r.v[l] = std::nearbyint(a.v[l])) return r; }
#define FA_VCMP(OP) \
  FA_INLINE vf operator OP(vf a, vf b) { \
    uint32_t u[VL]; FA_LANES(u[l] = a.v[l] OP b.v[l] ? 0xFFFFFFFFu : 0u) return bits_f(u); }
FA_VCMP(<) FA_VCMP(<=) FA_VCMP(>) FA_VCMP(>=)
#undef FA_VCMP
FA_INLINE vi as_int(vf a) { vi r; std::memcpy(r.v, a.v, sizeof r.v); return r; }
FA_INLINE vf as_float(vi a) { vf r; std::memcpy(r.v, a.v, sizeof r.v); return r; }
FA_INLINE vi to_int(vf a) { vi r; FA_LANES(r.v[l] = (int32_t)std::lrintf(a.v[l])) return r; }
FA_INLINE vf to_float(vi a) { vf r; FA_LANES(r.v[l] = (float)a.v[l]) return r; }
#define FA_IOP(OP) FA_INLINE vi operator OP(vi a, vi b) { \
  vi r; FA_LANES(r.v[l] = (int32_t)((uint32_t)a.v[l] OP (uint32_t)b.v[l])) return r; }
FA_IOP(+) FA_IOP(-) FA_IOP(&) FA_IOP(|)
#undef FA_IOP
template <int K> FA_INLINE vi shl(vi a) { vi r; FA_LANES(r.v[l] = (int32_t)((uint32_t)a.v[l] << K)) return r; }
template <int K> FA_INLINE vi sar(vi a) { vi r; FA_LANES(r.v[l] = a.v[l] >> K) return r; }
FA_INLINE vf mask_and(vf m, vf a) { return as_float(as_int(m) & as_int(a)); }
FA_INLINE vf mask_or(vf a, vf b) { return as_float(as_int(a) | as_int(b)); }
FA_INLINE vf select(vf m, vf a, vf b) {
  const vi mi = as_int(m); vf r; FA_LANES(r.v[l] = mi.v[l] ? a.v[l] : b.v[l]) return r; }
FA_INLINE int movemask(vf m) { const vi i = as_int(m); int r = 0; FA_LANES(r |= (i.v[l] < 0) << l) return r; }
FA_INLINE double hsum(vf a) { double s = 0; FA_LANES(s += a.v[l]) return s; }
FA_INLINE vf first_n(int n) { uint32_t u[VL]; FA_LANES(u[l] = l < n ? 0xFFFFFFFFu : 0u) return bits_f(u); }
#endif

FA_INLINE vf operator-(vf a) { return vf(0.0f) - a; }
FA_INLINE vf& operator+=(vf& a, vf b) { a = a + b; return a; }
FA_INLINE vf vclamp(vf x, float lo, float hi) { return vmin(vmax(x, vf(lo)), vf(hi)); }

// n < 8 trailing lanes, zeros above
FA_INLINE vf load_n(const float* p, int n) {
  float t[VL] = {0};
  std::memcpy(t, p, sizeof(float) * n);
  return vf::load(t);
}
FA_INLINE void store_n(vf a, float* p, int n) {
  float t[VL];
  a.store(t);
  std::memcpy(p, t, sizeof(float) * n);
}

// Lane-wise compensated (Kahan-Babuska / TwoSum) accumulator. ~48 bits of
// running sum in float32 arithmetic, for the cost of six adds.
struct VSum {
  vf hi = vf(0.0f), lo = vf(0.0f);
  FA_INLINE void add(vf x) {
    const vf s = hi + x;
    const vf bp = s - hi;
    lo = lo + ((hi - (s - bp)) + (x - bp));
    hi = s;
  }
  FA_INLINE double sum() const {     // TwoSum leaves lo NaN once hi is infinite
    const double h = hsum(hi);
    return std::isfinite(h) ? h + hsum(lo) : h;
  }
};

// --------------------------------------------------------------------------
// float32 math
// --------------------------------------------------------------------------

// natural log, x > 0 and normal (musl's logf, ~1 ulp)
FA_INLINE vf vlog(vf x) {
  const vi off(0x3f3504f3);
  const vi ix = as_int(x) - off;
  const vf k = to_float(sar<23>(ix));
  const vf m = as_float((ix & vi(0x007fffff)) + off);
  const vf f = m - vf(1.0f);
  const vf s = f / (vf(2.0f) + f);
  const vf z = s * s;
  const vf w = z * z;
  const vf t1 = w * fmadd(w, vf(0.24279078841f), vf(0.40000972152f));
  const vf t2 = z * fmadd(w, vf(0.28498786688f), vf(0.66666662693f));
  const vf hfsq = vf(0.5f) * f * f;
  const vf r = fmadd(s, hfsq + t1 + t2, k * vf(9.0580006145e-06f));
  return fmadd(k, vf(6.9313812256e-01f), (r - hfsq) + f);
}
FA_INLINE vf vlog2(vf x) { return vlog(x) * vf(1.44269504089f); }
FA_INLINE vf vlog10(vf x) { return vlog(x) * vf(0.43429448190f); }

// e^x, clamped to the finite, normal range (musl's expf, ~1 ulp)
FA_INLINE vf vexp(vf x) {
  x = vclamp(x, -87.33654f, 88.72283f);
  const vf k = vround(x * vf(1.4426950216f));
  const vf hi = fnmadd(k, vf(6.9314575195e-1f), x);
  const vf lo = k * vf(1.4286067653e-6f);
  const vf r = hi - lo;
  const vf xx = r * r;
  const vf c = fnmadd(xx, fmadd(xx, vf(-2.7667332906e-3f), vf(1.6666625440e-1f)), r);
  const vf y = vf(1.0f) + (r * c / (vf(2.0f) - c) - lo + hi);
  // two half steps, so k = 128 does not overflow the exponent
  const vi ki = to_int(k), h = sar<1>(ki);
  return y * as_float(shl<23>(h + vi(127))) * as_float(shl<23>(ki - h + vi(127)));
}
// x^y for x > 0 (float32 log: relative error grows with |y log x|, ~|y log x| ulp)
FA_INLINE vf vpow(vf x, vf y) { return vexp(y * vlog(x)); }

// cube root of x >= 0
FA_INLINE vf vcbrt(vf x) {
  vf t = as_float(to_int(to_float(as_int(x)) * vf(1.0f / 3.0f)) + vi(709921077));
  t = select(x > vf(1e-30f), t, vf(1.0f));
  for (int i = 0; i < 2; ++i) {                      // Halley
    const vf t3 = t * t * t;
    t = t * ((t3 + x + x) / (t3 + t3 + x));
  }
  return mask_and(x > vf(1e-30f), t);
}

// --------------------------------------------------------------------------
// input rows
// --------------------------------------------------------------------------

struct half_t {
  uint16_t bits;
  FA_INLINE operator float() const {   // branch-free, exact
    const uint32_t em = bits & 0x7FFFu;
    uint32_t u = (em << 13) + 0x38000000u;
    u = em >= 0x7C00u ? u + 0x38000000u : u;
    const float fs = (float)(int32_t)em * (1.0f / 16777216.0f);
    uint32_t us;
    std::memcpy(&us, &fs, 4);
    u = (em < 0x0400u ? us : u) | ((uint32_t)(bits & 0x8000u) << 16);
    float out;
    std::memcpy(&out, &u, 4);
    return out;
  }
};
struct bf16_t {
  uint16_t bits;
  FA_INLINE operator float() const {
    const uint32_t u = (uint32_t)bits << 16;
    float out;
    std::memcpy(&out, &u, 4);
    return out;
  }
};

// out[i] = scale * p[i]
template <typename T>
FA_INLINE void load_row(const T* FA_RESTRICT p, int n, float scale, float* FA_RESTRICT out) {
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]) * scale;
}

// 2x2 floor-mode mean of rows a (upper) and b, w output samples
template <typename T>
FA_INLINE void pool2_row(const T* FA_RESTRICT a, const T* FA_RESTRICT b, int w,
                         float* FA_RESTRICT out) {
  for (int i = 0; i < w; ++i)
    out[i] = 0.25f * ((static_cast<float>(a[2 * i]) + static_cast<float>(a[2 * i + 1])) +
                      (static_cast<float>(b[2 * i]) + static_cast<float>(b[2 * i + 1])));
}
#if defined(FA_AVX2)
template <>
FA_INLINE void pool2_row<uint8_t>(const uint8_t* FA_RESTRICT a, const uint8_t* FA_RESTRICT b,
                                  int w, float* FA_RESTRICT out) {
  const __m128i one = _mm_set1_epi8(1);
  const __m256 q = _mm256_set1_ps(0.25f);
  int i = 0;
  for (; i + 8 <= w; i += 8) {
    const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 2 * i));
    const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 2 * i));
    const __m128i s = _mm_add_epi16(_mm_maddubs_epi16(va, one), _mm_maddubs_epi16(vb, one));
    _mm256_storeu_ps(out + i, _mm256_mul_ps(q, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s))));
  }
  for (; i < w; ++i)
    out[i] = 0.25f * (float)(a[2 * i] + a[2 * i + 1] + b[2 * i] + b[2 * i + 1]);
}
template <>
FA_INLINE void pool2_row<float>(const float* FA_RESTRICT a, const float* FA_RESTRICT b,
                                int w, float* FA_RESTRICT out) {
  const __m256 q = _mm256_set1_ps(0.25f);
  int i = 0;
  for (; i + 8 <= w; i += 8) {
    const __m256 a0 = _mm256_loadu_ps(a + 2 * i), a1 = _mm256_loadu_ps(a + 2 * i + 8);
    const __m256 b0 = _mm256_loadu_ps(b + 2 * i), b1 = _mm256_loadu_ps(b + 2 * i + 8);
    const __m256 s = _mm256_add_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(b0, b1));
    const __m256 o = _mm256_castpd_ps(
        _mm256_permute4x64_pd(_mm256_castps_pd(s), 0xD8));   // undo hadd's lane order
    _mm256_storeu_ps(out + i, _mm256_mul_ps(q, o));
  }
  for (; i < w; ++i)
    out[i] = 0.25f * ((a[2 * i] + a[2 * i + 1]) + (b[2 * i] + b[2 * i + 1]));
}
#endif

// The body sees `scalar_t`. float64 input is the PyTorch path's.
#define FA_IQA_DISPATCH(CODE, ...)                                             \
  switch (CODE) {                                                              \
    case FA_U8:   { using scalar_t = uint8_t; __VA_ARGS__ } break;             \
    case FA_F16:  { using scalar_t = fa::iqa::half_t; __VA_ARGS__ } break;     \
    case FA_BF16: { using scalar_t = fa::iqa::bf16_t; __VA_ARGS__ } break;     \
    case FA_F32:  { using scalar_t = float;   __VA_ARGS__ } break;             \
    default: return FA_E_DTYPE;                                                \
  }

// Wrap an entry point's body: a bad_alloc on the calling thread is a status.
#define FA_IQA_TRY(...)                                                        \
  try { __VA_ARGS__ } catch (const std::bad_alloc&) { return FA_E_NOMEM; }     \
  catch (...) { return FA_E_INTERNAL; }

}  // namespace iqa
}  // namespace fa

#endif
