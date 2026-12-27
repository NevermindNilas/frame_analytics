// Shared by the spectral metrics (FSIM, SR-SIM, VSI) on the CPU:
//
//   Front / box_row   box-mean decimation straight from the input, a row at a
//                     time, with the colour transform folded in (it is linear,
//                     so it runs on the window sums)
//   Fft               complex FFTs of any length, eight lines at once (one per
//                     lane): Stockham, radices 2 3 4 5; other prime factors by
//                     a folded direct DFT, large ones by a chirp transform
//   transpose8        between "lanes are columns" and "lanes are rows"

#ifndef FRAME_ANALYTICS_SPECTRAL_CPU_H
#define FRAME_ANALYTICS_SPECTRAL_CPU_H

#include "iqa_cpu.h"

#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#define FA_INLINE_LAMBDA
#else
#define FA_INLINE_LAMBDA __attribute__((always_inline))
#endif

namespace fa {
namespace iqa {
namespace {      // every metric is its own translation unit

// --------------------------------------------------------------------------
// steps
// --------------------------------------------------------------------------

// Dependent steps of independent tasks, all in one parallel region. A region
// ends when every thread of the pool has been there, which takes a scheduler
// tick or two once other processes want the cores; a step here ends with its
// tasks, whoever ran them.
class Steps {
 public:
  // f(i), i < n, after everything added before it
  template <class F>
  void add(int64_t n, const F& f) { steps_.emplace_back(n, f); }

  int run() {
    int64_t most = 1;
    for (const Step& s : steps_) most = std::max(most, s.n);
    std::atomic<bool> bad{false};
    const int rc = parallel_for(std::min<int64_t>(num_threads(), most), [&](int64_t) {
      for (Step& s : steps_) {
        for (int64_t i; (i = s.next.fetch_add(1, std::memory_order_relaxed)) < s.n;) {
          // a task that fails still counts as done: others wait for it
          try { if (!bad.load(std::memory_order_relaxed)) s.f(i); } catch (...) { bad.store(true); }
          s.done.fetch_add(1, std::memory_order_acq_rel);
        }
        while (s.done.load(std::memory_order_acquire) < s.n) std::this_thread::yield();
      }
    });
    return bad.load() ? FA_E_NOMEM : rc;
  }

 private:
  struct Step {
    Step(int64_t n_, std::function<void(int64_t)> f_) : n(n_), f(std::move(f_)) {}
    const int64_t n;
    const std::function<void(int64_t)> f;
    std::atomic<int64_t> next{0}, done{0};
  };
  std::deque<Step> steps_;            // never moves what it holds
};

// --------------------------------------------------------------------------
// decimated planes
// --------------------------------------------------------------------------

constexpr int EDGE_ZERO = 0, EDGE_CLAMP = 1;

// Output sample (oy, ox) is the mean over rows oy*f - off ... + f - 1 and the
// same columns; beyond the image lies zero (after the colour transform: the
// constant is not there either) or the edge pixel.
struct Front {
  int c, H, W;
  int64_t sc, sh;
  int f, off, edge;
  int h, w;
  int planes;
  float k[3][4];         // r, g, b, constant; the window mean's 1/f^2 folded in
  size_t scratch() const { return static_cast<size_t>(4) * (W + h_pad()); }
  int h_pad() const { return 2 * f + 64; }
};

inline Front make_front(int c, int H, int W, int64_t sc, int64_t sh, int f, int off, int edge, int h,
                        int w, int planes, const double* k) {
  Front F{};
  F.c = c; F.H = H; F.W = W; F.sc = sc; F.sh = sh;
  F.f = f; F.off = off; F.edge = edge; F.h = h; F.w = w; F.planes = planes;
  for (int p = 0; p < planes; ++p)
    for (int j = 0; j < 4; ++j)
      F.k[p][j] = static_cast<float>(j < 3 ? k[4 * p + j] / (static_cast<double>(f) * f) : k[4 * p + j]);
  return F;
}

template <typename T> struct Acc { typedef float type; };
template <> struct Acc<uint8_t> { typedef uint16_t type; };      // f <= 257

// b[i] = b[2i] + b[2i + 1], i < n, in place
FA_INLINE void halve_row(float* b, int n) {
  int i = 0;
#if defined(FA_AVX2)
  for (; i + 8 <= n; i += 8) {
    const __m256 s = _mm256_hadd_ps(_mm256_loadu_ps(b + 2 * i), _mm256_loadu_ps(b + 2 * i + 8));
    _mm256_storeu_ps(b + i, _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(s), 0xD8)));
  }
#endif
  for (; i < n; ++i) b[i] = b[2 * i] + b[2 * i + 1];
}

// Row oy of the decimated planes of one image (its first element at p).
// scratch: F.scratch() floats. out[plane]: F.w floats.
template <typename T>
void box_row(const T* p, const Front& F, int oy, float* FA_RESTRICT scratch, float* const* out) {
  typedef typename Acc<T>::type A;
  const int f = F.f, y0 = oy * f - F.off, use = std::min(F.W, F.w * f - F.off);
  const size_t pitch = static_cast<size_t>(F.W + F.h_pad());
  for (int c = 0; c < F.c; ++c) {
    A* FA_RESTRICT acc = reinterpret_cast<A*>(scratch + 3 * pitch);
    bool any = false;
    for (int y = y0; y < y0 + f; ++y) {
      int yc = std::min(std::max(y, 0), F.H - 1);
      if (yc != y && F.edge == EDGE_ZERO) continue;
      const T* FA_RESTRICT r = p + c * F.sc + yc * F.sh;
      if (any) for (int x = 0; x < use; ++x) acc[x] = static_cast<A>(acc[x] + r[x]);
      else for (int x = 0; x < use; ++x) acc[x] = static_cast<A>(r[x]);
      any = true;
    }
    float* FA_RESTRICT b = scratch + c * pitch;
    for (int x = 0; x < F.off; ++x) b[x] = 0.0f;
    for (int x = 0; x < use; ++x) b[F.off + x] = static_cast<float>(acc[x]);
    const float fill = F.edge == EDGE_CLAMP ? static_cast<float>(acc[use - 1]) : 0.0f;
    for (int x = F.off + use; x < F.w * f; ++x) b[x] = fill;
    int g = f;
    for (; g % 2 == 0; g /= 2) halve_row(b, F.w * (g / 2));
    if (g == 3) {
      for (int x = 0; x < F.w; ++x) b[x] = b[3 * x] + b[3 * x + 1] + b[3 * x + 2];
    } else if (g > 1) {
      for (int x = 0; x < F.w; ++x) {
        float s = 0.0f;
        for (int i = 0; i < g; ++i) s += b[g * x + i];
        b[x] = s;
      }
    }
  }
  const float* FA_RESTRICT r = scratch;
  const float* FA_RESTRICT g = scratch + pitch;
  const float* FA_RESTRICT b = scratch + 2 * pitch;
  const auto inside = [f](int from, int n) {              // of f rows or columns, the part in the image
    return static_cast<float>(std::min(from + f, n) - std::max(from, 0)) / static_cast<float>(f);
  };
  for (int q = 0; q < F.planes; ++q) {
    float* FA_RESTRICT o = out[q];
    const float k0 = F.k[q][0], k1 = F.k[q][1], k2 = F.k[q][2];
    const float k3 = F.edge == EDGE_ZERO ? F.k[q][3] * inside(y0, F.H) : F.k[q][3];
    if (F.c == 1) for (int x = 0; x < F.w; ++x) o[x] = k0 * r[x] + k3;
    else for (int x = 0; x < F.w; ++x) o[x] = k0 * r[x] + (k1 * g[x] + (k2 * b[x] + k3));
    if (F.edge == EDGE_ZERO && k3 != 0.0f) {              // only the outer windows leave the image
      o[0] -= k3 * (1.0f - inside(-F.off, F.W));
      if (F.w > 1) o[F.w - 1] -= k3 * (1.0f - inside((F.w - 1) * f - F.off, F.W));
    }
  }
}

// One sample of plane 0.
template <typename T>
float box_sample(const T* p, const Front& F, int oy, int ox) {
  double v = F.k[0][3];
  for (int c = 0; c < F.c; ++c) {
    double s = 0.0;
    for (int y = oy * F.f - F.off; y < oy * F.f - F.off + F.f; ++y)
      for (int x = ox * F.f - F.off; x < ox * F.f - F.off + F.f; ++x)
        if (y >= 0 && y < F.H && x >= 0 && x < F.W) s += static_cast<float>(p[c * F.sc + y * F.sh + x]);
    v += F.k[0][c] * s;
  }
  return static_cast<float>(v);
}

// Median of five; any of them if there is a NaN.
inline float median5(const float* v) {
  const float lo = std::max(std::min(v[0], v[1]), std::min(v[2], v[3]));
  const float hi = std::min(std::max(v[0], v[1]), std::max(v[2], v[3]));
  return std::max(std::min(lo, hi), std::min(std::max(lo, hi), v[4]));
}

// A level most of plane 0 is near, whatever single samples do: the median of
// the centre and the quarter points. Taking it off before an FFT whose DC is
// not used cuts the rounding error.
template <typename T>
float plane_level(const T* p, const Front& F) {
  float v[5];
  for (int i = 0; i < 5; ++i)
    v[i] = box_sample(p, F, i == 4 ? F.h / 2 : (1 + 2 * (i & 1)) * F.h / 4,
                      i == 4 ? F.w / 2 : (1 + (i & 2)) * F.w / 4);
  return median5(v);
}

// --------------------------------------------------------------------------
// complex vectors
// --------------------------------------------------------------------------

// eight float64 lanes, for the few steps float32 is too coarse for
struct vd {
#if defined(FA_AVX2)
  __m256d a, b;
  FA_INLINE vd() {}
  FA_INLINE vd(__m256d x, __m256d y) : a(x), b(y) {}
  FA_INLINE vd(double x) : a(_mm256_set1_pd(x)), b(a) {}
  explicit FA_INLINE vd(vf x)
      : a(_mm256_cvtps_pd(_mm256_castps256_ps128(x.v))), b(_mm256_cvtps_pd(_mm256_extractf128_ps(x.v, 1))) {}
  FA_INLINE vf narrow() const { return _mm256_set_m128(_mm256_cvtpd_ps(b), _mm256_cvtpd_ps(a)); }
  static FA_INLINE vd load(const double* p) { return {_mm256_loadu_pd(p), _mm256_loadu_pd(p + 4)}; }
  FA_INLINE void store(double* p) const { _mm256_storeu_pd(p, a); _mm256_storeu_pd(p + 4, b); }
#else
  double v[VL];
  FA_INLINE vd() {}
  FA_INLINE vd(double x) { for (int l = 0; l < VL; ++l) v[l] = x; }
  explicit FA_INLINE vd(vf x) { for (int l = 0; l < VL; ++l) v[l] = x.v[l]; }
  FA_INLINE vf narrow() const { vf r; for (int l = 0; l < VL; ++l) r.v[l] = static_cast<float>(v[l]); return r; }
  static FA_INLINE vd load(const double* p) { vd r; std::memcpy(r.v, p, sizeof r.v); return r; }
  FA_INLINE void store(double* p) const { std::memcpy(p, v, sizeof v); }
#endif
  static FA_INLINE vd first(double x) { const double t[VL] = {x}; return load(t); }      // x, 0, 0, ...
  double sum() const { double t[VL], s = 0.0; store(t); for (double e : t) s += e; return s; }
};
#if defined(FA_AVX2)
FA_INLINE vd operator+(vd x, vd y) { return {_mm256_add_pd(x.a, y.a), _mm256_add_pd(x.b, y.b)}; }
FA_INLINE vd operator-(vd x, vd y) { return {_mm256_sub_pd(x.a, y.a), _mm256_sub_pd(x.b, y.b)}; }
FA_INLINE vd operator*(vd x, vd y) { return {_mm256_mul_pd(x.a, y.a), _mm256_mul_pd(x.b, y.b)}; }
FA_INLINE vd operator/(vd x, vd y) { return {_mm256_div_pd(x.a, y.a), _mm256_div_pd(x.b, y.b)}; }
FA_INLINE vd fmadd(vd x, vd y, vd z) { return {_mm256_fmadd_pd(x.a, y.a, z.a), _mm256_fmadd_pd(x.b, y.b, z.b)}; }
FA_INLINE vd fnmadd(vd x, vd y, vd z) { return {_mm256_fnmadd_pd(x.a, y.a, z.a), _mm256_fnmadd_pd(x.b, y.b, z.b)}; }
FA_INLINE vd vsqrt(vd x) { return {_mm256_sqrt_pd(x.a), _mm256_sqrt_pd(x.b)}; }
#else
FA_INLINE vd operator+(vd x, vd y) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = x.v[l] + y.v[l]; return r; }
FA_INLINE vd operator-(vd x, vd y) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = x.v[l] - y.v[l]; return r; }
FA_INLINE vd operator*(vd x, vd y) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = x.v[l] * y.v[l]; return r; }
FA_INLINE vd operator/(vd x, vd y) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = x.v[l] / y.v[l]; return r; }
FA_INLINE vd fmadd(vd x, vd y, vd z) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = x.v[l] * y.v[l] + z.v[l]; return r; }
FA_INLINE vd fnmadd(vd x, vd y, vd z) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = z.v[l] - x.v[l] * y.v[l]; return r; }
FA_INLINE vd vsqrt(vd x) { vd r; for (int l = 0; l < VL; ++l) r.v[l] = std::sqrt(x.v[l]); return r; }
#endif
template <class V> struct Scalar { typedef float type; };
template <> struct Scalar<vd> { typedef double type; };

template <class V> struct cx { V r, i; };
typedef cx<vf> cv;
typedef cx<vd> cd;
template <class V> FA_INLINE cx<V> operator+(const cx<V>& a, const cx<V>& b) { return {a.r + b.r, a.i + b.i}; }
template <class V> FA_INLINE cx<V> operator-(const cx<V>& a, const cx<V>& b) { return {a.r - b.r, a.i - b.i}; }
// a + s * i * b, a - s * i * b with s = +1 (INV) or -1: no negation needed
template <bool INV, class V> FA_INLINE cx<V> add_i(const cx<V>& a, const cx<V>& b) {
  return INV ? cx<V>{a.r - b.i, a.i + b.r} : cx<V>{a.r + b.i, a.i - b.r};
}
template <bool INV, class V> FA_INLINE cx<V> sub_i(const cx<V>& a, const cx<V>& b) { return add_i<!INV>(a, b); }
// a * (c + i s), conjugated root for INV
template <bool INV, class V, class S> FA_INLINE cx<V> twiddle(const cx<V>& a, const S* w) {
  const V c(w[0]), s(w[1]);
  return INV ? cx<V>{fmadd(a.r, c, a.i * s), fnmadd(a.r, s, a.i * c)}
             : cx<V>{fnmadd(a.i, s, a.r * c), fmadd(a.r, s, a.i * c)};
}

FA_INLINE void transpose8(vf (&m)[8]) {
#if defined(FA_AVX2)
  __m256 t[8], u[8];
  for (int i = 0; i < 4; ++i) {
    t[2 * i] = _mm256_unpacklo_ps(m[2 * i].v, m[2 * i + 1].v);
    t[2 * i + 1] = _mm256_unpackhi_ps(m[2 * i].v, m[2 * i + 1].v);
  }
  for (int i = 0; i < 2; ++i) {
    u[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0x44);
    u[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], 0xEE);
    u[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0x44);
    u[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], 0xEE);
  }
  for (int i = 0; i < 4; ++i) {
    m[i] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x20);
    m[i + 4] = _mm256_permute2f128_ps(u[i], u[i + 4], 0x31);
  }
#else
  float a[8][8], b[8][8];
  for (int i = 0; i < 8; ++i) m[i].store(a[i]);
  for (int i = 0; i < 8; ++i) for (int j = 0; j < 8; ++j) b[j][i] = a[i][j];
  for (int i = 0; i < 8; ++i) m[i] = vf::load(b[i]);
#endif
}

// --------------------------------------------------------------------------
// similarity terms
// --------------------------------------------------------------------------

// Scharr gradient magnitude / 16 from the rows above, at and below
FA_INLINE vf grad_mag(const float* u, const float* c, const float* d) {
  const vf a0 = vf::load(u - 1), a1 = vf::load(u), a2 = vf::load(u + 1);
  const vf b0 = vf::load(c - 1), b2 = vf::load(c + 1);
  const vf c0 = vf::load(d - 1), c1 = vf::load(d), c2 = vf::load(d + 1);
  const vf gx = fmadd(vf(3.0f), (a0 - a2) + (c0 - c2), vf(10.0f) * (b0 - b2));
  const vf gy = fmadd(vf(3.0f), (a0 - c0) + (a2 - c2), vf(10.0f) * (a1 - c1));
  return vsqrt(fmadd(gx, gx, gy * gy)) * vf(1.0f / 16.0f);
}

// (2ab + c) / (a^2 + b^2 + c): one for a = b, however the products round, and
// good to a few ulp near zero too, where roots and small powers are taken of it
FA_INLINE vf similar(vf a, vf b, float c) {
  const vf t = (a - b) * (a - b), d = fmadd(a, a, fmadd(b, b, vf(c)));
  const vf far = t + t > d;
  const vf q = select(far, fmadd(a + a, b, vf(c)), t) / d;
  return select(far, q, vf(1.0f) - q);
}

// --------------------------------------------------------------------------
// FFT
// --------------------------------------------------------------------------

template <class V>
class FftOf {
 public:
  typedef cx<V> cv;
  typedef typename Scalar<V>::type S;
  explicit FftOf(int n) : n_(n) {
    const double tau = 6.283185307179586476925286766559;
    int m = n;
    std::vector<int> r;                      // the biggest prime first: no twiddles there
    while (m % 4 == 0) { r.push_back(4); m /= 4; }
    if (m % 2 == 0) { r.insert(r.begin(), 2); m /= 2; }
    for (int p = 3; p <= m; p += 2) while (m % p == 0) { r.push_back(p); m /= p; }
    std::reverse(r.begin(), r.end());
    int Ns = 1;
    for (int q : r) {
      Stage s;
      s.r = q;
      s.ns = Ns;
      for (int k = 0; k < Ns; ++k)
        for (int i = 1; i < q; ++i) {
          const int64_t all = static_cast<int64_t>(Ns) * q;
          const double a = tau * static_cast<double>(static_cast<int64_t>(i) * k % all) / static_cast<double>(all);
          s.tw.push_back(static_cast<S>(std::cos(a)));
          s.tw.push_back(static_cast<S>(-std::sin(a)));
        }
      if (q > CHIRP) {
        chirp_tables(s);
      } else if (q > 5) {
        for (int k = 0; k < q; ++k) {
          s.root.push_back(static_cast<S>(std::cos(tau * k / q)));
          s.root.push_back(static_cast<S>(std::sin(tau * k / q)));
        }
      }
      st_.push_back(std::move(s));
      Ns *= q;
    }
  }

  int size() const { return n_; }

  // Transform the n vectors load(i); a and b are n-long work arrays, the
  // result is in the one returned. INV: e^{+i...}, no scaling.
  template <bool INV, class Load>
  cv* run(const Load& load, cv* a, cv* b) const {
    if (st_.empty()) {
      a[0] = load(0);
      return a;
    }
    stage<INV>(st_[0], load, a);
    for (size_t s = 1; s < st_.size(); ++s) {
      const cv* src = a;
      stage<INV>(st_[s], [src](int i) -> const cv& { return src[i]; }, b);
      std::swap(a, b);
    }
    return a;
  }

  static std::shared_ptr<const FftOf> get(int n) {      // plans are kept: few sizes, small tables
    static std::mutex mu;
    static std::map<int, std::shared_ptr<const FftOf>> cache;
    std::lock_guard<std::mutex> g(mu);
    if (cache.size() > 64) cache.clear();
    auto& p = cache[n];
    if (!p) p = std::make_shared<FftOf>(n);
    return p;
  }

 private:
  template <class> friend class FftOf;
  static constexpr int CHIRP = 100;          // primes above it take the chirp transform

  struct Stage {
    int r, ns;
    std::vector<S> tw, root;
    std::vector<S> chirp, kernel;          // e^{-i pi n^2 / r}; the transform of its conjugate
    std::shared_ptr<const FftOf> conv;
  };

  // Bluestein: a DFT of r points as a convolution with a chirp, which runs
  // through transforms of a length M >= 2 r - 1 of small factors.
  static void chirp_tables(Stage& s) {
    const int p = s.r;
    int M = 2 * p - 1;
    for (;; ++M) {
      int m = M;
      for (int q : {2, 3, 5}) while (m % q == 0) m /= q;
      if (m == 1 && M % 4 == 0) break;
    }
    s.conv = std::make_shared<FftOf>(M);
    std::vector<double> c(2 * static_cast<size_t>(p));
    for (int64_t n = 0; n < p; ++n) {
      const double a = 3.1415926535897932384626433832795 * static_cast<double>(n * n % (2 * p)) / p;
      c[2 * n] = std::cos(a);
      c[2 * n + 1] = -std::sin(a);
    }
    s.chirp.assign(c.begin(), c.end());
    Buf<vd> mem(6 * static_cast<size_t>(M));
    cd* in = reinterpret_cast<cd*>(mem.data());
    for (int i = 0; i < M; ++i) {
      const int n = std::min(i, M - i);
      in[i] = n < p ? cd{vd(c[2 * n]), vd(-c[2 * n + 1])} : cd{vd(0.0), vd(0.0)};
    }
    const cd* k = FftOf<vd>(M).template smooth<false>(in, in + M, in + 2 * static_cast<int64_t>(M));
    for (int i = 0; i < M; ++i) {
      double t[VL];
      k[i].r.store(t);
      s.kernel.push_back(static_cast<S>(t[0] / M));
      k[i].i.store(t);
      s.kernel.push_back(static_cast<S>(t[0] / M));
    }
  }

  template <bool INV, class Load>
  void stage(const Stage& s, const Load& load, cv* FA_RESTRICT out) const {
    if (s.ns == 1) pick<INV, true>(s, load, out);
    else pick<INV, false>(s, load, out);
  }
  template <bool INV, bool FIRST, class Load>
  void pick(const Stage& s, const Load& load, cv* FA_RESTRICT out) const {
    switch (s.r) {
      case 2: pass<INV, FIRST, 2>(s, load, out); break;
      case 3: pass<INV, FIRST, 3>(s, load, out); break;
      case 4: pass<INV, FIRST, 4>(s, load, out); break;
      case 5: pass<INV, FIRST, 5>(s, load, out); break;
      default: s.conv ? chirp<INV, FIRST>(s, load, out) : direct<INV, FIRST>(s, load, out);
    }
  }

  template <bool INV, bool FIRST, int R, class Load>
  void pass(const Stage& s, const Load& load, cv* FA_RESTRICT out) const {
    const int m = n_ / R, Ns = s.ns;
    for (int q = 0; q < m; q += Ns) {
      const S* w = s.tw.data();
      cv* o = out + static_cast<int64_t>(q) * R;
      for (int k = 0; k < Ns; ++k, w += 2 * (R - 1), ++o) {
        const int j = q + k;
        const auto in = [&](int i) FA_INLINE_LAMBDA {
          const cv v = load(j + i * m);
          return FIRST ? v : twiddle<INV>(v, w + 2 * (i - 1));
        };
        if (R == 2) {
          const cv x0 = load(j), x1 = in(1);
          o[0] = x0 + x1;
          o[Ns] = x0 - x1;
        } else if (R == 3) {
          const cv x0 = load(j), x1 = in(1), x2 = in(2);
          const cv t = x1 + x2, d = x1 - x2;
          const V h(static_cast<S>(-0.5)), sn(static_cast<S>(0.86602540378443864676));
          const cv c = {fmadd(t.r, h, x0.r), fmadd(t.i, h, x0.i)};
          const cv e = {d.r * sn, d.i * sn};
          o[0] = x0 + t;
          o[Ns] = add_i<INV>(c, e);
          o[2 * Ns] = sub_i<INV>(c, e);
        } else if (R == 4) {
          const cv x0 = load(j), x2 = in(2);
          const cv a = x0 + x2, b = x0 - x2;
          const cv x1 = in(1), x3 = in(3);
          const cv c = x1 + x3, d = x1 - x3;
          o[0] = a + c;
          o[2 * Ns] = a - c;
          o[Ns] = add_i<INV>(b, d);
          o[3 * Ns] = sub_i<INV>(b, d);
        } else {
          const cv x0 = load(j), x1 = in(1), x4 = in(4);
          const cv a1 = x1 + x4, b1 = x1 - x4;
          const cv x2 = in(2), x3 = in(3);
          const cv a2 = x2 + x3, b2 = x2 - x3;
          const V c1(static_cast<S>(0.30901699437494742410)), c2(static_cast<S>(-0.80901699437494742410));
          const V s1(static_cast<S>(0.95105651629515357212)), s2(static_cast<S>(0.58778525229247312917));
          o[0] = {x0.r + a1.r + a2.r, x0.i + a1.i + a2.i};
          const cv p1 = {fmadd(a2.r, c2, fmadd(a1.r, c1, x0.r)), fmadd(a2.i, c2, fmadd(a1.i, c1, x0.i))};
          const cv p2 = {fmadd(a2.r, c1, fmadd(a1.r, c2, x0.r)), fmadd(a2.i, c1, fmadd(a1.i, c2, x0.i))};
          const cv q1 = {fmadd(b1.r, s1, b2.r * s2), fmadd(b1.i, s1, b2.i * s2)};
          const cv q2 = {fnmadd(b2.r, s1, b1.r * s2), fnmadd(b2.i, s1, b1.i * s2)};
          o[Ns] = add_i<INV>(p1, q1);
          o[4 * Ns] = sub_i<INV>(p1, q1);
          o[2 * Ns] = add_i<INV>(p2, q2);
          o[3 * Ns] = sub_i<INV>(p2, q2);
        }
      }
    }
  }

  // in: 3 M vectors, the first r of them the input. Forward transform, not in
  // order of memory but returned as a pointer to it; compiled once, and with
  // smooth lengths only, or the templates would never end.
  cv* convolve(const Stage& s, cv* in) const {
    const int p = s.r, M = s.conv->n_;
    cv *a = in + M, *b = a + M;
    const S *c = s.chirp.data(), *kernel = s.kernel.data();
    for (int i = 0; i < p; ++i) in[i] = twiddle<false>(in[i], c + 2 * i);
    for (int i = p; i < M; ++i) in[i] = {V(S(0)), V(S(0))};
    const cv* f = s.conv->template smooth<false>(in, a, b);
    cv* g = f == a ? b : a;
    for (int i = 0; i < M; ++i) in[i] = twiddle<false>(f[i], kernel + 2 * i);
    cv* r = s.conv->template smooth<true>(in, g, g == a ? b : a);
    for (int i = 0; i < p; ++i) r[i] = twiddle<false>(r[i], c + 2 * i);
    return r;
  }

  // run() for an array and radices up to 5
  template <bool INV>
  cv* smooth(const cv* in, cv* a, cv* b) const {
    for (const Stage& s : st_) {
      const auto load = [in](int i) FA_INLINE_LAMBDA -> const cv& { return in[i]; };
      switch (s.r) {
        case 2: pass<INV, false, 2>(s, load, a); break;
        case 3: pass<INV, false, 3>(s, load, a); break;
        case 4: pass<INV, false, 4>(s, load, a); break;
        default: pass<INV, false, 5>(s, load, a);
      }
      in = a;
      std::swap(a, b);
    }
    return b;
  }

  template <bool INV, bool FIRST, class Load>
  void chirp(const Stage& s, const Load& load, cv* FA_RESTRICT out) const {
    const int p = s.r, m = n_ / p, Ns = s.ns;
    struct Tag { };
    cv* in = reinterpret_cast<cv*>(thread_scratch<Tag, S>(static_cast<size_t>(3) * s.conv->n_ * 2 * VL));
    // the inverse transform is the forward one with r and i swapped on both sides
    const auto turn = [](const cv& v) FA_INLINE_LAMBDA { return INV ? cv{v.i, v.r} : v; };
    for (int q = 0; q < m; q += Ns) {
      for (int k = 0; k < Ns; ++k) {
        const S* w = s.tw.data() + static_cast<int64_t>(k) * 2 * (p - 1);
        for (int i = 0; i < p; ++i) {
          const cv v = load(q + k + i * m);
          in[i] = turn(FIRST || !i ? v : twiddle<INV>(v, w + 2 * (i - 1)));
        }
        const cv* r = convolve(s, in);
        cv* o = out + static_cast<int64_t>(q) * p + k;
        for (int i = 0; i < p; ++i) o[static_cast<int64_t>(i) * Ns] = turn(r[i]);
      }
    }
  }

  // odd prime radix, conjugate pairs folded: about p fused multiply-adds per
  // output, which up to p of about a hundred beats the chirp transform
  template <bool INV, bool FIRST, class Load>
  void direct(const Stage& s, const Load& load, cv* FA_RESTRICT out) const {
    const int p = s.r, m = n_ / p, Ns = s.ns, hp = (p - 1) / 2;
    struct Tag { };
    cv* a = reinterpret_cast<cv*>(thread_scratch<Tag, S>(static_cast<size_t>(2) * hp * 2 * VL));
    cv* b = a + hp;
    for (int q = 0; q < m; q += Ns) {
      for (int k = 0; k < Ns; ++k) {
        const int j = q + k;
        const S* w = s.tw.data() + static_cast<int64_t>(k) * 2 * (p - 1);
        const cv x0 = load(j);
        cv sum = x0;
        for (int i = 1; i <= hp; ++i) {
          cv u = load(j + i * m), v = load(j + (p - i) * m);
          if (!FIRST) { u = twiddle<INV>(u, w + 2 * (i - 1)); v = twiddle<INV>(v, w + 2 * (p - i - 1)); }
          a[i - 1] = u + v;
          b[i - 1] = u - v;
          sum = sum + a[i - 1];
        }
        cv* o = out + static_cast<int64_t>(q) * p + k;
        o[0] = sum;
        for (int i = 1; i <= hp; ++i) {
          cv c = x0, d = {V(S(0)), V(S(0))};
          for (int e = 0, x = 0; e < hp; ++e) {
            x += i;
            if (x >= p) x -= p;
            const V cs(s.root[2 * x]), sn(s.root[2 * x + 1]);
            c = {fmadd(a[e].r, cs, c.r), fmadd(a[e].i, cs, c.i)};
            d = {fmadd(b[e].r, sn, d.r), fmadd(b[e].i, sn, d.i)};
          }
          o[i * Ns] = add_i<INV>(c, d);
          o[(p - i) * Ns] = sub_i<INV>(c, d);
        }
      }
    }
  }

  int n_;
  std::vector<Stage> st_;
};

typedef FftOf<vf> Fft;
typedef FftOf<vd> FftD;

}  // namespace
// f(first, count) over N image pairs, as many at a time as keep `bytes` of
// scratch each within a cache's reach (and memory use from growing with N).
template <class F>
int in_chunks(int N, size_t bytes, const F& f) {
  const size_t fit = (size_t(16) << 20) / bytes;
  const int step = fit < 1 ? 1 : fit < static_cast<size_t>(N) ? static_cast<int>(fit) : N;
  for (int n = 0; n < N; n += step) {
    const int rc = f(n, std::min(step, N - n));
    if (rc != FA_OK) return rc;
  }
  return FA_OK;
}

// Image `n` of a batch with `stride` samples from one to the next.
inline const void* image_at(const void* p, int dtype, int64_t stride, int n) {
  const int64_t size = dtype == FA_U8 ? 1 : dtype == FA_F32 ? 4 : 2;
  return static_cast<const char*>(p) + n * stride * size;
}

}  // namespace iqa
}  // namespace fa

#endif
