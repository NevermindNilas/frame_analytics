// CPU kernels for VMAF's features (libvmaf 3.2 float_vif / float_adm / float_motion): the
// per-frame accumulators.
//
// Everything per pixel is libvmaf's float arithmetic in libvmaf's operation order -- no FMA
// contraction (pragmas below, plus -ffp-contract=off on the command line), double where
// libvmaf promotes to double, the SSE reciprocal estimate where libvmaf divides with rcp_s
// (x86).  The sums are libvmaf's too: per row, left to right, in float, then the row sums top to
// bottom.  A sum along a row is one dependency chain, so eight rows are summed at once, one per
// vector lane.
//
// Work is cut into bands of rows of one scale of one frame.  A band runs start to finish -- its
// samples, both filter passes, the statistic and the row sums -- in buffers that stay in the
// first two cache levels; only the images of the next scale are written out.  A band of the next
// scale is queued as soon as the rows it reads are there, and a new frame is opened when nothing
// else is ready, so no thread waits at a stage boundary and few frames are in flight.
//
// The caller (frame_analytics/vmaf.py) turns the raw accumulators into features: VIF num/den,
// ADM's powf and noise floor, motion's mean.

#ifndef FRAME_ANALYTICS_VIDEO_VMAF_CPU_H
#define FRAME_ANALYTICS_VIDEO_VMAF_CPU_H

#include "fa_abi.h"
#include "fa_video_pool.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#include <emmintrin.h>
#define FAV_X86 1
#else
#define FAV_X86 0
#endif

#if defined(_MSC_VER)
#define FAV_INLINE __forceinline
#else
#define FAV_INLINE inline __attribute__((always_inline))
#endif

namespace {
namespace vmf {

// libvmaf's double-precision constants (adm_tools.c: no 'f' suffix, so the
// products they enter are formed in double)
constexpr double kOneBy30 = 0.0333333351;
constexpr double kOneBy15 = 0.0666666701;

// --------------------------------------------------------------------------
// 8-lane float vectors: AVX2, or plain arrays the compiler may vectorise
// --------------------------------------------------------------------------

#if defined(__AVX2__)

struct F8 { __m256 v; };
struct M8 { __m256 v; };

FAV_INLINE F8 ld(const float* p) { return {_mm256_loadu_ps(p)}; }
FAV_INLINE void st(float* p, F8 a) { _mm256_storeu_ps(p, a.v); }
FAV_INLINE F8 bc(float x) { return {_mm256_set1_ps(x)}; }
FAV_INLINE F8 zero() { return {_mm256_setzero_ps()}; }
FAV_INLINE F8 add(F8 a, F8 b) { return {_mm256_add_ps(a.v, b.v)}; }
FAV_INLINE F8 sub(F8 a, F8 b) { return {_mm256_sub_ps(a.v, b.v)}; }
FAV_INLINE F8 mul(F8 a, F8 b) { return {_mm256_mul_ps(a.v, b.v)}; }
FAV_INLINE F8 dvd(F8 a, F8 b) { return {_mm256_div_ps(a.v, b.v)}; }
// MAXPS / MINPS are exactly C's  a > b ? a : b  /  a < b ? a : b
FAV_INLINE F8 cmax(F8 a, F8 b) { return {_mm256_max_ps(a.v, b.v)}; }
FAV_INLINE F8 cmin(F8 a, F8 b) { return {_mm256_min_ps(a.v, b.v)}; }
FAV_INLINE F8 vabs(F8 a) { return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v)}; }
FAV_INLINE M8 lt(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
FAV_INLINE M8 gt(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
FAV_INLINE M8 ge(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)}; }
FAV_INLINE M8 mand(M8 a, M8 b) { return {_mm256_and_ps(a.v, b.v)}; }
FAV_INLINE F8 sel(M8 m, F8 t, F8 f) { return {_mm256_blendv_ps(f.v, t.v, m.v)}; }

// log2f_approx (vif_tools.c) is exponent + polynomial(mantissa - 1): those two
FAV_INLINE void log2_parts(F8 x, F8& base, F8& t) {
  const __m256i u = _mm256_castps_si256(x.v);
  const __m256i e = _mm256_sub_epi32(
      _mm256_srli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7F800000)), 23),
      _mm256_set1_epi32(127));
  base = {_mm256_cvtepi32_ps(e)};
  const F8 rem = {_mm256_castsi256_ps(_mm256_or_si256(
      _mm256_and_si256(u, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000)))};
  t = sub(rem, bc(1.0f));
}

FAV_INLINE __m256 join(__m128 lo, __m128 hi) {
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

// (float)(1.0 + (double)a / ((double)b + c)), a >= 0, b > 0
FAV_INLINE F8 d_one_plus_div(F8 a, F8 b, double c) {
  const __m256d one = _mm256_set1_pd(1.0), cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  const __m256d blo = _mm256_cvtps_pd(_mm256_castps256_ps128(b.v));
  const __m256d bhi = _mm256_cvtps_pd(_mm256_extractf128_ps(b.v, 1));
  const __m256d rlo = _mm256_add_pd(one, _mm256_div_pd(alo, _mm256_add_pd(blo, cc)));
  const __m256d rhi = _mm256_add_pd(one, _mm256_div_pd(ahi, _mm256_add_pd(bhi, cc)));
  return {join(_mm256_cvtpd_ps(rlo), _mm256_cvtpd_ps(rhi))};
}

// (float)(1.0 + (double)a / c), a >= c.  For c = 2 the division is exact and up to 2^29 so is
// the double sum, which leaves one rounding: float arithmetic gives the same
FAV_INLINE F8 d_one_plus_divc(F8 a, double c) {
  if (c == 2.0 &&
      _mm256_movemask_ps(_mm256_cmp_ps(a.v, _mm256_set1_ps(536870912.0f), _CMP_LT_OQ)) == 0xFF)
    return add(bc(1.0f), mul(a, bc(0.5f)));
  const __m256d one = _mm256_set1_pd(1.0), cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  return {join(_mm256_cvtpd_ps(_mm256_add_pd(one, _mm256_div_pd(alo, cc))),
               _mm256_cvtpd_ps(_mm256_add_pd(one, _mm256_div_pd(ahi, cc))))};
}

// (float)(c * (double)a)
FAV_INLINE F8 d_mulc(F8 a, double c) {
  const __m256d cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  return {join(_mm256_cvtpd_ps(_mm256_mul_pd(cc, alo)), _mm256_cvtpd_ps(_mm256_mul_pd(cc, ahi)))};
}

// (float)((double)s + c * (double)a)
FAV_INLINE F8 d_add_mulc(F8 s, const float* a, double c) {
  const __m256d cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm_loadu_ps(a)), ahi = _mm256_cvtps_pd(_mm_loadu_ps(a + 4));
  const __m256d slo = _mm256_cvtps_pd(_mm256_castps256_ps128(s.v));
  const __m256d shi = _mm256_cvtps_pd(_mm256_extractf128_ps(s.v, 1));
  return {join(_mm256_cvtpd_ps(_mm256_add_pd(slo, _mm256_mul_pd(cc, alo))),
               _mm256_cvtpd_ps(_mm256_add_pd(shi, _mm256_mul_pd(cc, ahi))))};
}

// libvmaf's DIVS: n * rcp_s(d) on x86 (one Newton step on the estimate)
FAV_INLINE F8 divs(F8 n, F8 d, bool rcp) {
  if (rcp) {
    const __m256 xi = _mm256_rcp_ps(d.v);
    const __m256 r = _mm256_add_ps(
        xi, _mm256_mul_ps(xi, _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(d.v, xi))));
    return {_mm256_mul_ps(n.v, r)};
  }
  return dvd(n, d);
}

#else  // portable lanes

struct F8 { float v[8]; };
struct M8 { bool v[8]; };

#define FAV_L for (int i = 0; i < 8; i++)
FAV_INLINE F8 ld(const float* p) { F8 r; FAV_L r.v[i] = p[i]; return r; }
FAV_INLINE void st(float* p, F8 a) { FAV_L p[i] = a.v[i]; }
FAV_INLINE F8 bc(float x) { F8 r; FAV_L r.v[i] = x; return r; }
FAV_INLINE F8 zero() { return bc(0.0f); }
FAV_INLINE F8 add(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] + b.v[i]; return r; }
FAV_INLINE F8 sub(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] - b.v[i]; return r; }
FAV_INLINE F8 mul(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] * b.v[i]; return r; }
FAV_INLINE F8 dvd(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] / b.v[i]; return r; }
FAV_INLINE F8 cmax(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }
FAV_INLINE F8 cmin(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return r; }
FAV_INLINE F8 vabs(F8 a) { F8 r; FAV_L r.v[i] = std::fabs(a.v[i]); return r; }
FAV_INLINE M8 lt(F8 a, F8 b) { M8 r; FAV_L r.v[i] = a.v[i] < b.v[i]; return r; }
FAV_INLINE M8 gt(F8 a, F8 b) { M8 r; FAV_L r.v[i] = a.v[i] > b.v[i]; return r; }
FAV_INLINE M8 ge(F8 a, F8 b) { M8 r; FAV_L r.v[i] = a.v[i] >= b.v[i]; return r; }
FAV_INLINE M8 mand(M8 a, M8 b) { M8 r; FAV_L r.v[i] = a.v[i] && b.v[i]; return r; }
FAV_INLINE F8 sel(M8 m, F8 t, F8 f) { F8 r; FAV_L r.v[i] = m.v[i] ? t.v[i] : f.v[i]; return r; }

FAV_INLINE void log2_parts(F8 x, F8& base, F8& t) {
  FAV_L {
    uint32_t u;
    std::memcpy(&u, &x.v[i], 4);
    const uint32_t ur = (u & 0x007FFFFFu) | 0x3F800000u;
    float rem;
    std::memcpy(&rem, &ur, 4);
    base.v[i] = (float)((int32_t)((u & 0x7F800000u) >> 23) - 127);
    t.v[i] = rem - 1.0f;
  }
}
FAV_INLINE F8 d_one_plus_div(F8 a, F8 b, double c) {
  F8 r; FAV_L r.v[i] = (float)(1.0 + (double)a.v[i] / ((double)b.v[i] + c)); return r;
}
FAV_INLINE F8 d_one_plus_divc(F8 a, double c) {
  F8 r; FAV_L r.v[i] = (float)(1.0 + (double)a.v[i] / c); return r;
}
FAV_INLINE F8 d_mulc(F8 a, double c) { F8 r; FAV_L r.v[i] = (float)(c * (double)a.v[i]); return r; }
FAV_INLINE F8 d_add_mulc(F8 s, const float* a, double c) {
  F8 r; FAV_L r.v[i] = (float)((double)s.v[i] + c * (double)a[i]); return r;
}
FAV_INLINE F8 divs(F8 n, F8 d, bool rcp) {
#if FAV_X86
  if (rcp) {
    F8 r;
    FAV_L {
      const float x = d.v[i];
      const float xi = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
      const float t = x * xi;
      const float u = 1.0f - t;
      const float w = xi * u;
      r.v[i] = n.v[i] * (xi + w);
    }
    return r;
  }
#endif
  (void)rcp;
  return dvd(n, d);
}
#undef FAV_L

#endif

// a's and b's elements at even / odd positions
#if defined(__AVX2__)
FAV_INLINE void split(F8 a, F8 b, F8& even, F8& odd) {
  even = {_mm256_castpd_ps(_mm256_permute4x64_pd(
      _mm256_castps_pd(_mm256_shuffle_ps(a.v, b.v, 0x88)), 0xD8))};
  odd = {_mm256_castpd_ps(_mm256_permute4x64_pd(
      _mm256_castps_pd(_mm256_shuffle_ps(a.v, b.v, 0xDD)), 0xD8))};
}
FAV_INLINE bool all(M8 m) { return _mm256_movemask_ps(m.v) == 0xFF; }
FAV_INLINE F8 clear(M8 m, F8 a) { return {_mm256_andnot_ps(m.v, a.v)}; }  // m ? 0 : a
#else
FAV_INLINE void split(F8 a, F8 b, F8& even, F8& odd) {
  for (int i = 0; i < 4; i++) {
    even.v[i] = a.v[2 * i];
    even.v[i + 4] = b.v[2 * i];
    odd.v[i] = a.v[2 * i + 1];
    odd.v[i + 4] = b.v[2 * i + 1];
  }
}
FAV_INLINE F8 clear(M8 m, F8 a) { return sel(m, zero(), a); }
FAV_INLINE bool all(M8 m) {
  bool r = true;
  for (int i = 0; i < 8; i++) r = r && m.v[i];
  return r;
}
#endif

// --------------------------------------------------------------------------
// libvmaf's sums
// --------------------------------------------------------------------------

// Running sums of eight rows: float32 (exact) or double
struct Sum8 {
  alignas(32) float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  double d[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

// s[k] += the n columns of eight rows, left to right; K term planes side by side, so that their
// dependency chains overlap.  Row r of plane k: x[k] + r * stride
template <int K>
void add_rows(Sum8* s, const float* const* x, size_t stride, int n, bool exact) {
  if (!exact) {
    for (int k = 0; k < K; k++)
      for (int r = 0; r < 8; r++) {
        double a = s[k].d[r];
        for (int j = 0; j < n; j++) a += (double)x[k][(size_t)r * stride + j];
        s[k].d[r] = a;
      }
    return;
  }
  int j = 0;
#if defined(__AVX2__)
  __m256 acc[K];
  for (int k = 0; k < K; k++) acc[k] = _mm256_load_ps(s[k].f);
  for (; j + 4 <= n; j += 4) {
    for (int k = 0; k < K; k++) {
      const float* p = x[k] + j;
      const __m256 r0 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)),
                                             _mm_loadu_ps(p + 4 * stride), 1);
      const __m256 r1 = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + stride)),
                                             _mm_loadu_ps(p + 5 * stride), 1);
      const __m256 r2 = _mm256_insertf128_ps(
          _mm256_castps128_ps256(_mm_loadu_ps(p + 2 * stride)), _mm_loadu_ps(p + 6 * stride), 1);
      const __m256 r3 = _mm256_insertf128_ps(
          _mm256_castps128_ps256(_mm_loadu_ps(p + 3 * stride)), _mm_loadu_ps(p + 7 * stride), 1);
      const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
      const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
      __m256 a = acc[k];
      a = _mm256_add_ps(a, _mm256_shuffle_ps(t0, t2, 0x44));
      a = _mm256_add_ps(a, _mm256_shuffle_ps(t0, t2, 0xEE));
      a = _mm256_add_ps(a, _mm256_shuffle_ps(t1, t3, 0x44));
      a = _mm256_add_ps(a, _mm256_shuffle_ps(t1, t3, 0xEE));
      acc[k] = a;
    }
  }
  for (int k = 0; k < K; k++) _mm256_store_ps(s[k].f, acc[k]);
#endif
  for (; j < n; j++)
    for (int k = 0; k < K; k++)
      for (int r = 0; r < 8; r++) s[k].f[r] = s[k].f[r] + x[k][(size_t)r * stride + j];
}

void put_rows(const Sum8& s, int nr, bool exact, double* out) {
  for (int r = 0; r < nr; r++) out[r] = exact ? (double)s.f[r] : s.d[r];
}

// sum of row sums, top to bottom, as libvmaf: float (exact) or double
double sum_rows(const double* rows, int n, bool exact) {
  if (exact) {
    float a = 0.0f;
    for (int i = 0; i < n; i++) a = a + (float)rows[i];
    return (double)a;
  }
  double a = 0.0;
  for (int i = 0; i < n; i++) a += rows[i];
  return a;
}

// --------------------------------------------------------------------------
// inputs and parameters
// --------------------------------------------------------------------------

struct Prm {
  float vf[4][17];
  float mf[5];
  float lo[4], hi[4];
  float rf[4][2];
  float cos1, adm_eps, vif_eps, smi, vif_egl_f;
  float poly[9];
  double nsq, adm_egl;
  bool egl_is_float, rcp, exact;
};

// one plane: raw code values (libvmaf's picture_copy, (float)code / div - 128) or floats
struct Src {
  const unsigned char* base;
  int dtype;   // 0 u8, 1 u16, 2 i16, 3 i32, 4 f32 (already in units), 5 f32 to multiply by div
  int64_t rs;  // row stride in elements
  float div;
  int h, w;

  template <typename T>
  FAV_INLINE void conv(const T* p, int n, float* dst) const {
    if (div != 1.0f) {
      for (int j = 0; j < n; j++) {
        float x = (float)p[j];
        x = x / div;
        dst[j] = x + -128.0f;
      }
    } else {
      for (int j = 0; j < n; j++) dst[j] = (float)p[j] + -128.0f;
    }
  }
  // columns [c, c + n) of row y
  void row(int y, int c, int n, float* dst) const {
    const int64_t off = (int64_t)y * rs + c;
    switch (dtype) {
      case 0: conv((const uint8_t*)base + off, n, dst); break;
      case 1: conv((const uint16_t*)base + off, n, dst); break;
      case 2: conv((const int16_t*)base + off, n, dst); break;
      case 3: conv((const int32_t*)base + off, n, dst); break;
      case 5: {
        const float* p = (const float*)base + off;
        for (int j = 0; j < n; j++) {
          const float x = p[j] * div;
          dst[j] = x + -128.0f;
        }
        break;
      }
      default: std::memcpy(dst, (const float*)base + off, sizeof(float) * (size_t)n); break;
    }
  }
};

FAV_INLINE int mir_vif(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - i - 2 : i); }
FAV_INLINE int mir_dwt(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - i - 1 : i); }

// A thread's buffers.  Every row in them has room for loads and stores of eight past its end.
struct Scratch {
  std::vector<float> buf[4];
  float* get(int i, size_t n) {
    if (buf[i].size() < n + 16) buf[i].assign(n + 16, 0.0f);
    float* p = buf[i].data();
    return (float*)(((uintptr_t)p + 63) & ~(uintptr_t)63);
  }
};
Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

// --------------------------------------------------------------------------
// filters.  All are symmetric, so FW taps have FW / 2 + 1 values.  libvmaf starts every sum at
// 0.0f; 0.0f + x differs from x only for x = -0, and the sign of a zero is gone at the next
// 0.0f + ..., so only the passes whose results are kept start at zero explicitly.
// --------------------------------------------------------------------------

template <int FW>
constexpr int tap(int k) {
  return k <= FW / 2 ? k : FW - 1 - k;
}

template <int FW, int... K>
FAV_INLINE void down_cols(const float* const* src, const float* f, float* out, int n,
                          std::integer_sequence<int, K...>) {
  F8 c[FW / 2 + 1];
  for (int k = 0; k <= FW / 2; k++) c[k] = bc(f[k]);
  for (int j = 0; j < n; j += 8) {
    F8 a = mul(c[0], ld(src[0] + j));
    ((a = add(a, mul(c[tap<FW>(K + 1)], ld(src[K + 1] + j)))), ...);
    st(out + j, a);
  }
}
// vertical: out[0, n) from the FW rows src
template <int FW>
void fir_rows(const float* const* src, const float* f, float* out, int n) {
  down_cols<FW>(src, f, out, n, std::make_integer_sequence<int, FW - 1>());
}

template <int FW, int... K>
FAV_INLINE void right_cols(const float* x, const float* f, float* out, int n,
                           std::integer_sequence<int, K...>) {
  F8 c[FW / 2 + 1];
  for (int k = 0; k <= FW / 2; k++) c[k] = bc(f[k]);
  for (int j = 0; j < n; j += 8) {
    F8 a = add(zero(), mul(c[0], ld(x + j)));
    ((a = add(a, mul(c[tap<FW>(K + 1)], ld(x + j + K + 1)))), ...);
    st(out + j, a);
  }
}
// horizontal: out[j] from x[j .. j + FW)
template <int FW>
void fir_cols(const float* x, const float* f, float* out, int n) {
  right_cols<FW>(x, f, out, n, std::make_integer_sequence<int, FW - 1>());
}

// --------------------------------------------------------------------------
// float_vif
// --------------------------------------------------------------------------

constexpr int kStrip = 128;  // columns filtered at a time: a window of rows then fits the L1

// log2f_approx of n <= 64 values in place.  The polynomial is one long dependency chain; eight of
// them side by side keep the arithmetic units busy
FAV_INLINE void log2_row(float* x, int n, const float* poly) {
  const int m = (n + 7) / 8;
  F8 base[8], t[8], v[8];
  for (int i = 0; i < m; i++) {
    log2_parts(ld(x + 8 * i), base[i], t[i]);
    v[i] = bc(poly[0]);  // 0 * t + poly[0]
  }
  if (m == 8) {
    for (int k = 1; k < 9; k++) {
      const F8 p = bc(poly[k]);
      for (int i = 0; i < 8; i++) v[i] = add(mul(v[i], t[i]), p);
    }
  } else {
    for (int i = 0; i < m; i++)
      for (int k = 1; k < 9; k++) v[i] = add(mul(v[i], t[i]), bc(poly[k]));
  }
  for (int i = 0; i < m; i++) st(x + 8 * i, add(base[i], v[i]));
}

// vif_statistic_s for n <= 64 pixels; mom: the five moments, stride os.  libvmaf zeroes g
// (and sets sv) where sigma1_sq or sigma2_sq is below eps and where g < 0.  Below eps,
// sigma1_sq is also below sigma_nsq, which overrides both results; and with g = 0 the numerator is
// log2(1 + 0 / (sv + nsq)) whatever sv is.  So only g needs those rules.
void vif_terms(const float* mom, size_t os, int n, const Prm& P, float* num, float* den) {
  const F8 z = zero(), one = bc(1.0f), eps = bc(P.vif_eps), egl = bc(P.vif_egl_f);
  const F8 nsq = bc((float)P.nsq), smi = bc(P.smi);
  alignas(32) float s1s[64], s2s[64], cov[64];
  bool some = false;
  for (int j = 0; j < n; j += 8) {
    const F8 mu1 = ld(mom + j), mu2 = ld(mom + os + j);
    const F8 s1 = cmax(sub(ld(mom + 2 * os + j), mul(mu1, mu1)), z);
    const F8 s2 = cmax(sub(ld(mom + 3 * os + j), mul(mu2, mu2)), z);
    const F8 s12 = sub(ld(mom + 4 * os + j), mul(mu1, mu2));
    st(s1s + j, s1);
    st(s2s + j, s2);
    st(cov + j, s12);
    some |= !all(lt(s1, nsq));
  }
  if (some) {
    for (int j = 0; j < n; j += 8) {
      const F8 s1 = ld(s1s + j), s2 = ld(s2s + j), s12 = ld(cov + j);
      F8 g = dvd(s12, add(s1, eps));
      const F8 sv = cmax(sub(s2, mul(g, s12)), eps);
      g = cmin(cmax(clear(lt(s2, eps), g), z), egl);
      st(num + j, d_one_plus_div(mul(mul(g, g), s1), sv, P.nsq));
      st(den + j, d_one_plus_divc(s1, P.nsq));
    }
    log2_row(num, n, P.poly);
    log2_row(den, n, P.poly);
  }
  for (int j = 0; j < n; j += 8) {
    // sigma1_sq < sigma_nsq: a double comparison, exact for float s1
    const M8 low = lt(ld(s1s + j), nsq);
    const F8 nl = sub(one, mul(ld(s2s + j), smi));
    if (!some) {
      st(num + j, nl);
      st(den + j, one);
      continue;
    }
    st(num + j, sel(low, nl, clear(lt(ld(cov + j), z), ld(num + j))));
    st(den + j, sel(low, one, ld(den + j)));
  }
}

// Rows [r0, r1) of one frame at one scale: the statistic's row sums, and with FD > 0 the rows
// [r0 / 2, r1 / 2) of the next scale's images (vif_dec2_s after its filter).  r0 is even.
template <int FW, int FD>
void vif_band(const Src& sx, const Src& sy, int r0, int r1, const float* f, const float* fd,
              const Prm& P, float* const* down, double* row_num, double* row_den) {
  constexpr int R = FW / 2, RD = FD / 2, S = kStrip;
  const int h = sx.h, w = sx.w;
  const int nr = r1 - r0, ns = nr + 2 * R;
  const int oh = h / 2, ow = w / 2;
  const int d0 = r0 / 2, d1 = std::min(r1 / 2, oh);
  Scratch& B = scratch();
  // source rows of the strip, planes x, y, x^2, y^2, xy
  constexpr size_t ss = S + 16;
  float* src = B.get(0, (size_t)ns * 5 * ss);
  // vertically filtered rows, 2R columns kept from the strip before
  constexpr size_t vs = S + 3 * R + 16;
  float* ver = B.get(1, (size_t)nr * 5 * vs);
  constexpr size_t os = S + R + 16;
  float* mom = B.get(2, (size_t)21 * os);  // the five moments of one output row
  float* tn = mom + 5 * os;                // terms of eight rows
  float* td = tn + 8 * os;
  const size_t ds = (size_t)w + 2 * RD + 32;
  float* dv = FD ? B.get(3, (size_t)2 * (d1 - d0) * ds + 3 * ds) : nullptr;
  std::vector<Sum8> sums((size_t)2 * ((nr + 7) / 8));
  const float* p[FW];

  for (int c0 = 0; c0 < w; c0 += S) {
    const int c1 = std::min(c0 + S, w), nc = c1 - c0;
    for (int i = 0; i < ns; i++) {
      const int y = mir_vif(r0 - R + i, h);
      float* a = src + (size_t)i * 5 * ss;
      sx.row(y, c0, nc, a);
      sy.row(y, c0, nc, a + ss);
      for (int j = 0; j < nc; j += 8) {
        const F8 u = ld(a + j), v = ld(a + ss + j);
        st(a + 2 * ss + j, mul(u, u));
        st(a + 3 * ss + j, mul(v, v));
        st(a + 4 * ss + j, mul(u, v));
      }
    }
    if (FD)
      for (int o = d0; o < d1; o++)
        for (int q = 0; q < 2; q++) {
          for (int k = 0; k < FD; k++)
            p[k] = src + (size_t)(2 * o - RD + k - (r0 - R)) * 5 * ss + (size_t)q * ss;
          alignas(32) float t[S + 8];
          fir_rows<FD ? FD : 1>(p, fd, t, nc);
          std::memcpy(dv + (size_t)(2 * (o - d0) + q) * ds + RD + c0, t, sizeof(float) * nc);
        }
    // output columns of this strip: [o0, o1), the filter reaches R further
    const int o0 = std::max(c0 - R, 0), o1 = c1 == w ? w : c1 - R, no = o1 - o0;
    for (int i = 0; i < nr; i++) {
      const int k8 = i & 7;
      for (int m = 0; m < 5; m++) {
        for (int k = 0; k < FW; k++) p[k] = src + (size_t)(i + k) * 5 * ss + (size_t)m * ss;
        float* v = ver + ((size_t)i * 5 + m) * vs;  // v[0]: column c0 - 2R
        fir_rows<FW>(p, f, v + 2 * R, nc);
        if (c0 == 0)
          for (int c = 1; c <= R; c++) v[2 * R - c] = v[2 * R + c];
        if (c1 == w)
          for (int c = 1; c <= R; c++) v[2 * R + nc - 1 + c] = v[2 * R + nc - 1 - c];
        fir_cols<FW>(v + (o0 - R) - (c0 - 2 * R), f, mom + (size_t)m * os, no);
        std::memmove(v, v + nc, sizeof(float) * 2 * R);
      }
      for (int j = 0; j < no; j += 64)
        vif_terms(mom + j, os, std::min(64, no - j), P, tn + (size_t)k8 * os + j,
                  td + (size_t)k8 * os + j);
      if (k8 == 7 || i == nr - 1) {
        const float* x[2] = {tn, td};
        add_rows<2>(&sums[(size_t)(i / 8) * 2], x, os, no, P.exact);
      }
    }
  }
  for (int i = 0; i < nr; i += 8) {
    put_rows(sums[(size_t)(i / 8) * 2], std::min(8, nr - i), P.exact, row_num + r0 + i);
    put_rows(sums[(size_t)(i / 8) * 2 + 1], std::min(8, nr - i), P.exact, row_den + r0 + i);
  }
  if (FD) {
    float* even = dv + (size_t)2 * (d1 - d0) * ds;
    float* odd = even + ds / 2 + 8;
    float* line = even + 2 * ds;
    F8 c[RD + 1];
    for (int k = 0; k <= RD; k++) c[k] = bc(fd[k]);
    for (int o = d0; o < d1; o++)
      for (int q = 0; q < 2; q++) {
        float* v = dv + (size_t)(2 * (o - d0) + q) * ds;
        for (int k = 1; k <= RD; k++) {
          v[RD - k] = v[RD + k];
          v[RD + w - 1 + k] = v[RD + w - 1 - k];
        }
        for (int j = 0; j < ow + RD; j += 8) {
          F8 e, d;
          split(ld(v + 2 * j), ld(v + 2 * j + 8), e, d);
          st(even + j, e);
          st(odd + j, d);
        }
        for (int j = 0; j < ow; j += 8) {
          F8 a = zero();
          for (int k = 0; k < FD; k++)
            a = add(a, mul(c[tap<FD ? FD : 1>(k)], ld((k & 1 ? odd : even) + j + k / 2)));
          st(line + j, a);
        }
        std::memcpy(down[q] + (size_t)o * ow, line, sizeof(float) * (size_t)ow);
      }
  }
}

// --------------------------------------------------------------------------
// float_motion: 5-tap blur (convolution_f32_c_s) and SAD
// --------------------------------------------------------------------------

// rows [r0, r1) of the blurred plane -> out, stride `os`
void blur_rows(const Src& s, int r0, int r1, const float* f, float* rows, float* line, float* out,
               size_t os) {
  constexpr int R = 2;
  const int w = s.w;
  const size_t ss = (size_t)w + 24;
  for (int i = 0; i < r1 - r0 + 2 * R; i++)
    s.row(mir_vif(r0 - R + i, s.h), 0, w, rows + (size_t)i * ss);
  for (int i = r0; i < r1; i++) {
    const float* p[5];
    for (int k = 0; k < 5; k++) p[k] = rows + (size_t)(i - r0 + k) * ss;
    fir_rows<5>(p, f, line + R, w);
    for (int c = 1; c <= R; c++) {
      line[R - c] = line[R + c];
      line[R + w - 1 + c] = line[R + w - 1 - c];
    }
    fir_cols<5>(line, f, out + (size_t)(i - r0) * os, w);
  }
}

// Row sums of |blur(cur) - blur(prev)| for rows [r0, r1).  The frame before is blurred again
// here rather than kept: that is cheaper than moving a plane of floats through memory.
// before: an already blurred frame instead of prev; keep: where the blurred rows go, or null
void motion_band(const Src& cur, const Src* prev, const float* before, int r0, int r1,
                 const Prm& P, float* keep, double* row_sad) {
  const int w = cur.w;
  Scratch& B = scratch();
  const size_t os = (size_t)w + 24;
  float* rows = B.get(0, 12 * os);
  float* line = B.get(1, os);
  float* blur = B.get(2, 24 * os);
  float* other = blur + 8 * os;
  float* term = blur + 16 * os;
  for (int b = r0; b < r1; b += 8) {
    const int e = std::min(b + 8, r1), nr = e - b;
    blur_rows(cur, b, e, P.mf, rows, line, blur, os);
    if (keep)
      for (int i = 0; i < nr; i++)
        std::memcpy(keep + (size_t)(b + i) * w, blur + (size_t)i * os, sizeof(float) * (size_t)w);
    if (!prev && !before) continue;
    if (prev) blur_rows(*prev, b, e, P.mf, rows, line, other, os);
    for (int i = 0; i < nr; i++) {
      const float* x = blur + (size_t)i * os;
      const float* y = other + (size_t)i * os;
      float* t = term + (size_t)i * os;
      if (!prev) {
        std::memcpy(other, before + (size_t)(b + i) * w, sizeof(float) * (size_t)w);
        y = other;
      }
      for (int j = 0; j < w; j += 8) st(t + j, vabs(sub(ld(x + j), ld(y + j))));
    }
    Sum8 s;
    const float* x[1] = {term};
    add_rows<1>(&s, x, os, w, P.exact);
    put_rows(s, nr, P.exact, row_sad + b);
  }
}

// --------------------------------------------------------------------------
// float_adm
// --------------------------------------------------------------------------

FAV_INLINE int adm_border(int n) { return (int)(n * 0.1 - 0.5); }

// MIN / MAX(rst * egl, t) with egl a double (adm_decouple_s)
FAV_INLINE float egl_min(float rst, double egl, float t) {
  const double p = (double)rst * egl;
  return (float)(p < (double)t ? p : (double)t);
}
FAV_INLINE float egl_max(float rst, double egl, float t) {
  const double p = (double)rst * egl;
  return (float)(p > (double)t ? p : (double)t);
}

// adm_decouple_s restored component, gain-limited where the angles agree
FAV_INLINE F8 restore(F8 k, F8 o, F8 t, M8 flag, const Prm& P) {
  const F8 z = zero();
  k = cmin(bc(1.0f), cmax(z, k));  // in this order a NaN stays one, as in the C code
  F8 rst = mul(k, o);
  if (P.egl_is_float) {
    // egl * rst is exact in double, so rounding it to float first and
    // comparing in float picks the same value
    const F8 g = bc((float)P.adm_egl);
    rst = sel(mand(flag, gt(rst, z)), cmin(mul(rst, g), t), rst);
    rst = sel(mand(flag, lt(rst, z)), cmax(mul(rst, g), t), rst);
  } else {
    alignas(32) float rr[8], tt[8];
    alignas(32) float ff[8];
    st(rr, rst);
    st(tt, t);
    st(ff, sel(flag, bc(1.0f), z));
    for (int i = 0; i < 8; i++) {
      if (ff[i] != 0.0f && rr[i] > 0.0f) rr[i] = egl_min(rr[i], P.adm_egl, tt[i]);
      if (ff[i] != 0.0f && rr[i] < 0.0f) rr[i] = egl_max(rr[i], P.adm_egl, tt[i]);
    }
    rst = ld(rr);
  }
  return rst;
}

// Source rows with their mirrored margins, the last few kept
struct RowCache {
  static constexpr int kKeep = 8;
  const Src* s;
  float* mem;
  size_t stride;
  int tag[kKeep];
  void init(const Src* src, float* m, size_t st_) {
    s = src;
    mem = m;
    stride = st_;
    for (int& t : tag) t = -1;
  }
  const float* get(int y) {
    float* r = mem + (size_t)(y % kKeep) * stride + 8;
    if (tag[y % kKeep] != y) {
      const int w = s->w;
      s->row(y, 0, w, r);
      r[-1] = r[1];
      r[w] = r[w - 1];
      r[w + 1] = r[w - 2];
      tag[y % kKeep] = y;
    }
    return r;
  }
};

// adm_dwt2_s, one output row of the four bands (wb = (w + 1) / 2 columns each).
// t: scratch, 4 rows of wb + 24
void dwt_row(RowCache& C, int o, int wb, const Prm& P, float* t, float* a, float* v, float* hh,
             float* d) {
  const int h = C.s->h;
  const float* r[4];
  for (int k = 0; k < 4; k++) r[k] = C.get(mir_dwt(2 * o - 1 + k, h)) - 1;
  const size_t ts = (size_t)wb + 24;
  float *ol = t, *el = t + ts, *oh = t + 2 * ts, *eh = t + 3 * ts;
  F8 L[4], H[4];
  for (int k = 0; k < 4; k++) {
    L[k] = bc(P.lo[k]);
    H[k] = bc(P.hi[k]);
  }
  // vertical; o*[q] is column 2q - 1, e*[q] column 2q
  for (int q = 0; q <= wb; q += 8) {
    F8 lo[2], hi[2];
    for (int m = 0; m < 2; m++) {
      const int c = 2 * q + 8 * m;
      const F8 x0 = ld(r[0] + c), x1 = ld(r[1] + c), x2 = ld(r[2] + c), x3 = ld(r[3] + c);
      lo[m] = add(add(add(mul(L[0], x0), mul(L[1], x1)), mul(L[2], x2)), mul(L[3], x3));
      hi[m] = add(add(add(mul(H[0], x0), mul(H[1], x1)), mul(H[2], x2)), mul(H[3], x3));
    }
    F8 e, u;
    split(lo[0], lo[1], u, e);
    st(ol + q, u);
    st(el + q, e);
    split(hi[0], hi[1], u, e);
    st(oh + q, u);
    st(eh + q, e);
  }
  const F8 z = zero();
  for (int j = 0; j < wb; j += 8) {
    const F8 l0 = ld(ol + j), l1 = ld(el + j), l2 = ld(ol + j + 1), l3 = ld(el + j + 1);
    const F8 h0 = ld(oh + j), h1 = ld(eh + j), h2 = ld(oh + j + 1), h3 = ld(eh + j + 1);
    st(a + j, add(add(add(add(z, mul(L[0], l0)), mul(L[1], l1)), mul(L[2], l2)), mul(L[3], l3)));
    st(v + j, add(add(add(add(z, mul(H[0], l0)), mul(H[1], l1)), mul(H[2], l2)), mul(H[3], l3)));
    st(hh + j, add(add(add(add(z, mul(L[0], h0)), mul(L[1], h1)), mul(L[2], h2)), mul(L[3], h3)));
    st(d + j, add(add(add(add(z, mul(H[0], h0)), mul(H[1], h1)), mul(H[2], h2)), mul(H[3], h3)));
  }
}

// One level, band rows [r0, r1) of one frame: adm_dwt2_s of both images -> adm_decouple_s ->
// adm_csf_s -> adm_cm_s (num h/v/d) and adm_csf_den_scale_s (den h/v/d), row sums ->
// rows[k * hb + i], k = 0..5; band a of both images -> low, unless null.
void adm_band(const Src& so, const Src& st_, int level, int r0, int r1, const Prm& P,
              float* const* low, double* rows) {
  const int w = so.w;
  const int hb = (so.h + 1) / 2, wb = (w + 1) / 2;
  const int top = adm_border(hb), left = adm_border(wb), right = wb - left, rw = right - left;
  Scratch& B = scratch();
  const size_t cs = (size_t)w + 48;
  float* cache = B.get(0, 2 * RowCache::kKeep * cs + 4 * ((size_t)wb + 24));
  RowCache co, ct;
  co.init(&so, cache, cs);
  ct.init(&st_, cache + RowCache::kKeep * cs, cs);
  float* tmp = cache + 2 * RowCache::kKeep * cs;
  // per band row: planes of wb + margins; column c at [8 + c]
  const size_t ps = (size_t)wb + 32;
  float* bands = B.get(1, 8 * ps);
  constexpr int kPlanes = 9, kRing = 4;  // |csf| / 30, |csf|, |restored csf|, each h v d
  float* ring = B.get(2, (size_t)kRing * kPlanes * ps);
  const size_t ts = (size_t)rw + 16;
  float* term = B.get(3, (size_t)6 * 8 * ts);
  const F8 rf[3] = {bc(P.rf[level][0]), bc(P.rf[level][0]), bc(P.rf[level][1])};
  const F8 eps = bc(P.adm_eps), cos1 = bc(P.cos1), z = zero();
  // term planes [k0, k0 + 3), rows y0 + [0, nr) of the band
  auto add_group = [&](int k0, int y0, int nr) {
    const float* x[3];
    for (int q = 0; q < 3; q++) x[q] = term + (size_t)(k0 + q) * 8 * ts;
    Sum8 s[3];
    add_rows<3>(s, x, ts, rw, P.exact);
    for (int q = 0; q < 3; q++) put_rows(s[q], nr, P.exact, rows + (size_t)(k0 + q) * hb + y0);
  };
  // the region's rows of this band
  const int g0 = std::max(r0, top), g1 = std::min(r1, hb - top);
  const int c0 = g0 < g1 ? std::max(g0 - 1, 0) : r0, c1 = g0 < g1 ? std::min(g1 + 1, hb) : r1;
  auto plane = [&](int y, int k) {
    return ring + ((size_t)(y % kRing) * kPlanes + k) * ps + 8;
  };
  for (int y = std::min(c0, r0); y < std::max(c1, r1); y++) {
    float* b[2][4];
    for (int q = 0; q < 2; q++) {
      for (int k = 0; k < 4; k++) b[q][k] = bands + (size_t)(q * 4 + k) * ps + 8;
      dwt_row(q ? ct : co, y, wb, P, tmp, b[q][0], b[q][1], b[q][2], b[q][3]);
      if (low && y >= r0 && y < r1)
        std::memcpy(low[q] + (size_t)y * wb, b[q][0], sizeof(float) * (size_t)wb);
    }
    if (g0 >= g1 || y < c0 || y >= c1) continue;
    const float *Ov = b[0][1], *Oh = b[0][2], *Od = b[0][3];
    const float *Tv = b[1][1], *Th = b[1][2], *Td = b[1][3];
    float* pl[kPlanes];
    for (int k = 0; k < kPlanes; k++) pl[k] = plane(y, k);
    for (int j = std::max(left - 1, 0); j < std::min(right + 1, wb); j += 8) {
      const F8 o3[3] = {ld(Oh + j), ld(Ov + j), ld(Od + j)};
      const F8 t3[3] = {ld(Th + j), ld(Tv + j), ld(Td + j)};
      const F8 ot_dp = add(mul(o3[0], t3[0]), mul(o3[1], t3[1]));
      const F8 o_mag = add(mul(o3[0], o3[0]), mul(o3[1], o3[1]));
      const F8 t_mag = add(mul(t3[0], t3[0]), mul(t3[1], t3[1]));
      const M8 flag = mand(ge(ot_dp, z), ge(mul(ot_dp, ot_dp), mul(mul(cos1, o_mag), t_mag)));
      for (int k = 0; k < 3; k++) {
        const F8 rst = restore(divs(t3[k], add(o3[k], eps), P.rcp), o3[k], t3[k], flag, P);
        const F8 a = vabs(mul(rf[k], sub(t3[k], rst)));
        st(pl[k] + j, d_mulc(a, kOneBy30));
        st(pl[3 + k] + j, a);
        st(pl[6 + k] + j, vabs(mul(rst, rf[k])));
      }
    }
    // mirrored neighbour columns (-1 -> 1, wb -> wb - 1), read where the region touches the edge
    for (int k = 0; k < 3; k++) {
      pl[k][-1] = pl[k][1];
      pl[k][wb] = pl[k][wb - 1];
    }
    if (y >= g0 && y < g1) {
      const float* o3[3] = {Oh, Ov, Od};
      const int k8 = (y - g0) & 7;
      for (int k = 0; k < 3; k++) {
        float* t = term + ((size_t)(3 + k) * 8 + k8) * ts;
        for (int j = 0; j < rw; j += 8) {
          const F8 v = vabs(mul(rf[k], ld(o3[k] + left + j)));
          st(t + j, mul(mul(v, v), v));
        }
      }
      if (k8 == 7 || y == g1 - 1) add_group(3, y - k8, k8 + 1);
    }
    // the rows whose neighbours are there now: y - 1, and y itself at the image's last row
    for (int i = y - 1; i <= y; i++) {
      if (i < g0 || i >= g1 || (i == y && y != hb - 1)) continue;
      const int yu = i == 0 ? 1 : i - 1, yd = i == hb - 1 ? hb - 1 : i + 1, k8 = (i - g0) & 7;
      const float *fu[3], *fc[3], *fd[3], *ac[3], *xr[3];
      for (int k = 0; k < 3; k++) {
        fu[k] = plane(yu, k) + left;
        fc[k] = plane(i, k) + left;
        fd[k] = plane(yd, k) + left;
        ac[k] = plane(i, 3 + k) + left;
        xr[k] = plane(i, 6 + k) + left;
      }
      float* t = term + (size_t)k8 * ts;
      for (int j = 0; j < rw; j += 8) {
        F8 thr = z;
        for (int k = 0; k < 3; k++) {
          F8 s = add(add(ld(fu[k] + j - 1), ld(fu[k] + j)), ld(fu[k] + j + 1));
          s = add(s, ld(fc[k] + j - 1));
          s = d_add_mulc(s, ac[k] + j, kOneBy15);
          s = add(s, ld(fc[k] + j + 1));
          s = add(add(add(s, ld(fd[k] + j - 1)), ld(fd[k] + j)), ld(fd[k] + j + 1));
          thr = k ? add(thr, s) : s;
        }
        for (int k = 0; k < 3; k++) {
          F8 x = sub(ld(xr[k] + j), thr);
          x = sel(lt(x, z), z, x);
          st(t + (size_t)k * 8 * ts + j, mul(mul(x, x), x));
        }
      }
      if (k8 == 7 || i == g1 - 1) add_group(0, i - k8, k8 + 1);
    }
  }
}

// --------------------------------------------------------------------------
// the frames' bands, in dependency order
// --------------------------------------------------------------------------

struct Dims {
  int vh[4], vw[4];  // VIF scales
  int ah[5], aw[5];  // ADM level inputs (0 = the frame); band size of level l is [l + 1]
  Dims(int h, int w) {
    vh[0] = ah[0] = h;
    vw[0] = aw[0] = w;
    for (int s = 1; s < 4; s++) {
      vh[s] = vh[s - 1] / 2;
      vw[s] = vw[s - 1] / 2;
    }
    for (int l = 1; l < 5; l++) {
      ah[l] = (ah[l - 1] + 1) / 2;
      aw[l] = (aw[l - 1] + 1) / 2;
    }
  }
};

// what one frame keeps between its scales
struct Images {
  std::unique_ptr<float[]> mem;
  float* vif[4][2];  // scales 1..3
  float* low[3][2];  // band a of levels 0..2
  Images(const Dims& D, bool with_vif, bool with_adm) {
    size_t n = 0;
    size_t v[4] = {0, 0, 0, 0}, a[3] = {0, 0, 0};
    for (int s = 1; with_vif && s < 4; s++) v[s] = (size_t)D.vh[s] * D.vw[s] + 16;
    for (int l = 0; with_adm && l < 3; l++) a[l] = (size_t)D.ah[l + 1] * D.aw[l + 1] + 16;
    for (size_t x : v) n += 2 * x;
    for (size_t x : a) n += 2 * x;
    mem.reset(new float[n ? n : 1]);
    float* p = mem.get();
    for (int s = 0; s < 4; s++)
      for (float*& q : vif[s]) {
        q = p;
        p += v[s];
      }
    for (int l = 0; l < 3; l++)
      for (float*& q : low[l]) {
        q = p;
        p += a[l];
      }
  }
};

enum Kind { kVif, kAdm, kMotion };
struct Job {
  Kind kind;
  int frame, scale, band;
};

// Ready jobs, newest first: bands of a later scale go before the rest of the one they were made
// from (their input is still in cache) and open frames before new ones, so few frames hold images
// at a time.
struct Queue {
  std::mutex mu;
  std::vector<Job> ready;
  std::atomic<int> open{0};       // jobs not finished, of all frames
  std::atomic<bool> stop{false};  // a job threw
  int next_frame = 0;
};

// How the scales are cut into bands, and which bands of scale s - 1 a band of scale s waits for
struct Bands {
  int rows[3][4], size[3][4], count[3][4];
  Bands(const Dims& D, bool fine) {
    for (int s = 0; s < 4; s++) {
      set(kVif, s, D.vh[s], fine ? 16 : 32);
      set(kAdm, s, D.ah[s + 1], fine ? 24 : 48);
      set(kMotion, s, s ? 0 : D.vh[0], 32);
    }
  }
  void set(Kind k, int s, int n, int b) {
    rows[k][s] = n;
    size[k][s] = b;
    count[k][s] = (n + b - 1) / b;
  }
  void inputs(Kind k, int s, int band, int& first, int& last) const {
    const int r0 = band * size[k][s], r1 = std::min(rows[k][s], r0 + size[k][s]);
    // a row of VIF's scale s comes from row 2i of the scale before; its filter reaches 8 >> s
    // further.  A band row of ADM's level s reads rows 2i - 1 .. 2i + 2 of the band before, and
    // adm_cm_s needs one band row more on either side
    int lo = k == kVif ? 2 * (r0 - (8 >> s)) : 2 * r0 - 3;
    int hi = k == kVif ? 2 * (r1 - 1 + (8 >> s)) : 2 * r1 + 2;
    lo = std::max(lo, 0);
    hi = std::min(hi, rows[k][s - 1] - 1);
    first = lo / size[k][s - 1];
    last = hi / size[k][s - 1];
  }
};
// a frame's bands that still wait, and for how many others
struct Waiting {
  int left = 0;  // unfinished bands with images
  std::vector<int> on[2][4];
};

}  // namespace vmf
}  // namespace

extern "C" {

// out[i] = powf(x[i], y): the C library's powf, which is what libvmaf pools
// ADM with (glibc's is not correctly rounded, so a rounded double pow differs
// in the last bit now and then).
FA_API int fav_cpu_powf(const float* x, int n, float y, float* out) {
  try {
    if ((!x || !out) && n > 0) return FA_E_ARG;
    for (int i = 0; i < n; i++) out[i] = powf(x[i], y);
    return FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

// Host reciprocal estimate as a table, for the CUDA kernels.  Finds the
// smallest k (<= 23) such that rcpss of an input in [1, 2) depends only on
// its top k mantissa bits, writes the 2^k result bit patterns to `table`
// (room for 2^23 entries is never needed when k is small; the caller passes
// 1 << max_bits entries), and checks the exponent-scaling emulation over a
// sweep of all float inputs.  *bits = k, or -1 (no SSE, or not reproducible).
FA_API int fav_cpu_rcp_table(int max_bits, uint32_t* table, int* bits) {
  if (!table || !bits || max_bits < 1 || max_bits > 23) return FA_E_ARG;
  *bits = -1;
#if FAV_X86
  auto rcp = [](uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    const float r = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
    uint32_t o;
    std::memcpy(&o, &r, 4);
    return o;
  };
  int k = -1;
  for (int kk = 8; kk <= max_bits && k < 0; kk++) {
    const uint32_t grp = 1u << (23 - kk);
    bool ok = true;
    for (uint32_t m = 0; m < (1u << 23) && ok; m += grp) {
      const uint32_t r0 = rcp(0x3F800000u | m);
      for (uint32_t t = 1; t < grp; t++)
        if (rcp(0x3F800000u | (m + t)) != r0) {
          ok = false;
          break;
        }
    }
    if (ok) k = kk;
  }
  if (k < 0) return FA_OK;
  for (uint32_t q = 0; q < (1u << k); q++) table[q] = rcp(0x3F800000u | (q << (23 - k)));
  // emulation check, the same rules as the CUDA kernels
  for (uint64_t uu = 0; uu < 0x100000000ull; uu += 997) {
    const uint32_t u = (uint32_t)uu;
    const uint32_t s = u & 0x80000000u, E = (u >> 23) & 255u, m = u & 0x7FFFFFu;
    uint32_t want;
    if (E == 0) {
      want = s | 0x7F800000u;
    } else if (E == 255) {
      if (m) continue;  // NaN in, NaN out
      want = s;
    } else {
      const uint32_t r = table[m >> (23 - k)];
      const int er = (int)((r >> 23) & 255u) - ((int)E - 127);
      want = er <= 0 ? s : (s | ((uint32_t)er << 23) | (r & 0x7FFFFFu));
    }
    if (rcp(u) != want) return FA_OK;
  }
  *bits = k;
#else
  (void)table;
#endif
  return FA_OK;
}

// VMAF accumulators of n frames (h x w).  ref / dist: luma planes, dtype
// 0 = uint8, 1 = uint16, 2 = int16, 3 = int32 (code values; units =
// (float)code / in_div - 128), 4 = float32 already in units, 5 = float32
// samples; units = sample * in_div - 128.  Frame / row strides in elements.
// flags: 1 VIF, 2 ADM, 4 motion, 8 exact (float sums as libvmaf; else
// double), 16 divide instead of rcp_s.  params: see
// vmaf.py (_native_params).  Outputs (double): vif (n, 4, 2) num/den sums,
// adm (n, 4, 6) num h/v/d + den h/v/d cube sums, sad (n) row-wise |blur
// difference| sums (frame 0 against prev_blur, or 0 without it); blur_last
// (h x w) the last frame's blurred plane.
FA_API int fav_cpu_vmaf(const void* ref, const void* dist, int dtype, int n, int h, int w,
                        int64_t fstride, int64_t rstride, float in_div, int flags,
                        const float* params, double vif_sigma_nsq, double adm_egl,
                        const float* prev_blur, float* blur_last, double* vif_out,
                        double* adm_out, double* sad_out) {
  try {
    using namespace vmf;
    const bool do_vif = flags & 1, do_adm = flags & 2, do_mot = flags & 4;
    if (!ref || !params) return FA_E_ARG;
    if ((do_vif || do_adm) && !dist) return FA_E_ARG;
    if ((do_vif && !vif_out) || (do_adm && !adm_out) || (do_mot && !sad_out)) return FA_E_ARG;
    if (n <= 0 || h < 16 || w < 16) return FA_E_SHAPE;
    if (dtype < 0 || dtype > 5) return FA_E_DTYPE;
    Prm P;
    {
      int o = 0;
      const int fws[4] = {17, 9, 5, 3};
      for (int s = 0; s < 4; s++) {
        for (int k = 0; k < fws[s]; k++) P.vf[s][k] = params[o++];
      }
      for (int k = 0; k < 5; k++) P.mf[k] = params[o++];
      for (int k = 0; k < 4; k++) P.lo[k] = params[o++];
      for (int k = 0; k < 4; k++) P.hi[k] = params[o++];
      for (int s = 0; s < 4; s++) {
        P.rf[s][0] = params[o++];
        P.rf[s][1] = params[o++];
      }
      P.cos1 = params[o++];
      P.adm_eps = params[o++];
      P.vif_eps = params[o++];
      P.smi = params[o++];
      P.vif_egl_f = params[o++];
      for (int k = 0; k < 9; k++) P.poly[k] = params[o++];
    }
    P.nsq = vif_sigma_nsq;
    P.adm_egl = adm_egl;
    P.egl_is_float = (double)(float)adm_egl == adm_egl;
    P.exact = (flags & 8) != 0;
    P.rcp = FAV_X86 && !(flags & 16);
    for (int s = 0; s < 4; s++) {
      const int fw = (16 >> s) + 1;
      for (int k = 0; k < fw / 2; k++)
        if (P.vf[s][k] != P.vf[s][fw - 1 - k]) return FA_E_ARG;
    }
    if (P.mf[0] != P.mf[4] || P.mf[1] != P.mf[3]) return FA_E_ARG;
    const Dims D(h, w);
    const int64_t esz = dtype == 0 ? 1 : dtype < 3 ? 2 : 4;
    auto frame = [&](const void* p, int f) {
      return Src{(const unsigned char*)p + (int64_t)f * fstride * esz, dtype, rstride, in_div, h,
                 w};
    };
    auto image = [](const float* p, int ih, int iw) {
      return Src{(const unsigned char*)p, 4, iw, 1.0f, ih, iw};
    };

    // row sums, all frames
    size_t vat[5] = {0}, aat[5] = {0};
    for (int s = 0; s < 4; s++) {
      vat[s + 1] = vat[s] + (do_vif ? (size_t)2 * D.vh[s] : 0);
      aat[s + 1] = aat[s] + (do_adm ? (size_t)6 * D.ah[s + 1] : 0);
    }
    const size_t per = vat[4] + aat[4] + (do_mot ? (size_t)h : 0);
    std::vector<double> sums(per * n);
    auto vif_rows = [&](int f, int s) { return sums.data() + per * f + vat[s]; };
    auto adm_rows = [&](int f, int l) { return sums.data() + per * f + vat[4] + aat[l]; };
    auto mot_rows = [&](int f) { return sums.data() + per * f + vat[4] + aat[4]; };

    fav::Pool& pl = fav::pool();
    const int T = std::max(1, pl.threads());
    Queue Q;
    std::vector<std::unique_ptr<Images>> img(n), spare;
    std::vector<Waiting> wait(n);
    const bool keep_blur = do_mot && blur_last;
    auto has_motion = [&](int f) { return f > 0 || prev_blur || (keep_blur && f == n - 1); };
    // short bands balance better, long ones filter fewer rows twice
    const Bands B(D, T > 1 && n * 8 < T);
    int chain = 0, all_jobs = 0;
    for (int s = 0; s < 4; s++)
      chain += (do_vif ? B.count[kVif][s] : 0) + (do_adm ? B.count[kAdm][s] : 0);
    for (int f = 0; f < n; f++)
      all_jobs += chain + (do_mot && has_motion(f) ? B.count[kMotion][0] : 0);
    Q.open.store(all_jobs);

    // with the lock held
    auto push_all = [&](Kind k, int f) {
      for (int i = B.count[k][0] - 1; i >= 0; i--) Q.ready.push_back(Job{k, f, 0, i});
    };
    auto open_frame = [&](int f) {
      if (chain) {
        if (spare.empty()) {
          img[f].reset(new Images(D, do_vif, do_adm));
        } else {
          img[f] = std::move(spare.back());
          spare.pop_back();
        }
        wait[f].left = chain;
        for (int k = 0; k < 2; k++)
          for (int s = 1; s < 4 && (k == kVif ? do_vif : do_adm); s++) {
            wait[f].on[k][s].resize(B.count[k][s]);
            for (int b = 0; b < B.count[k][s]; b++) {
              int first, last;
              B.inputs((Kind)k, s, b, first, last);
              wait[f].on[k][s][b] = last - first + 1;
            }
          }
      }
      if (do_mot && has_motion(f)) push_all(kMotion, f);
      if (do_adm) push_all(kAdm, f);
      if (do_vif) push_all(kVif, f);
    };
    auto work = [&](const Job& J) {
      const int f = J.frame, s = J.scale;
      const int r0 = J.band * B.size[J.kind][s];
      const int r1 = std::min(B.rows[J.kind][s], r0 + B.size[J.kind][s]);
      if (J.kind == kMotion) {
        const Src cur = frame(ref, f), prev = frame(ref, f > 0 ? f - 1 : 0);
        motion_band(cur, f > 0 ? &prev : nullptr, f > 0 ? nullptr : prev_blur, r0, r1, P,
                    keep_blur && f == n - 1 ? blur_last : nullptr, mot_rows(f));
        return;
      }
      Images& I = *img[f];
      if (J.kind == kVif) {
        const Src x = s ? image(I.vif[s][0], D.vh[s], D.vw[s]) : frame(ref, f);
        const Src y = s ? image(I.vif[s][1], D.vh[s], D.vw[s]) : frame(dist, f);
        double* rn = vif_rows(f, s);
        double* rd = rn + D.vh[s];
        const float *a = P.vf[s], *b = P.vf[s < 3 ? s + 1 : 3];
        switch (s) {
          case 0: vif_band<17, 9>(x, y, r0, r1, a, b, P, I.vif[1], rn, rd); break;
          case 1: vif_band<9, 5>(x, y, r0, r1, a, b, P, I.vif[2], rn, rd); break;
          case 2: vif_band<5, 3>(x, y, r0, r1, a, b, P, I.vif[3], rn, rd); break;
          default: vif_band<3, 0>(x, y, r0, r1, a, b, P, nullptr, rn, rd); break;
        }
      } else {
        const Src x = s ? image(I.low[s - 1][0], D.ah[s], D.aw[s]) : frame(ref, f);
        const Src y = s ? image(I.low[s - 1][1], D.ah[s], D.aw[s]) : frame(dist, f);
        adm_band(x, y, s, r0, r1, P, s < 3 ? I.low[s] : nullptr, adm_rows(f, s));
      }
    };
    auto finish = [&](const Job& J) {
      if (J.kind != kMotion) {
        std::lock_guard<std::mutex> g(Q.mu);
        Waiting& W = wait[J.frame];
        const int s = J.scale + 1;
        for (int b = s < 4 ? B.count[J.kind][s] - 1 : -1; b >= 0; b--) {
          int first, last;
          B.inputs(J.kind, s, b, first, last);
          if (J.band >= first && J.band <= last && --W.on[J.kind][s][b] == 0)
            Q.ready.push_back(Job{J.kind, J.frame, s, b});
        }
        if (--W.left == 0) spare.push_back(std::move(img[J.frame]));
      }
      Q.open.fetch_sub(1, std::memory_order_release);
    };
    auto loop = [&](int) {
      try {
        while (!Q.stop.load(std::memory_order_relaxed)) {
          Job J;
          bool got = false, last = false;
          {
            std::lock_guard<std::mutex> g(Q.mu);
            while (Q.ready.empty() && Q.next_frame < n) open_frame(Q.next_frame++);
            if (!Q.ready.empty()) {
              J = Q.ready.back();
              Q.ready.pop_back();
              got = true;
            } else {
              last = Q.open.load(std::memory_order_acquire) == 0;
            }
          }
          if (got) {
            work(J);
            finish(J);
          } else if (last) {
            return;
          } else {
            for (int i = 0; i < 64; i++) fav::cpu_relax();
          }
        }
      } catch (...) {
        Q.stop.store(true);
        throw;
      }
    };
    // a small frame has work for a few threads only, and every one woken has to be waited for
    pl.run(std::min(T, (all_jobs + 3) / 4), loop);

    // the per-frame sums, top to bottom
    for (int f = 0; f < n; f++) {
      for (int s = 0; do_vif && s < 4; s++)
        for (int k = 0; k < 2; k++)
          vif_out[(f * 4 + s) * 2 + k] =
              sum_rows(vif_rows(f, s) + (size_t)k * D.vh[s], D.vh[s], P.exact);
      for (int l = 0; do_adm && l < 4; l++) {
        const int hb = D.ah[l + 1], top = adm_border(hb);
        for (int k = 0; k < 6; k++)
          adm_out[(f * 4 + l) * 6 + k] =
              sum_rows(adm_rows(f, l) + (size_t)k * hb + top, hb - 2 * top, P.exact);
      }
      if (do_mot) sad_out[f] = f || prev_blur ? sum_rows(mot_rows(f), h, P.exact) : 0.0;
    }
    return FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"

#endif
