// frame_analytics -- CPU kernels for the video-coding metrics (CAMBI, XPSNR, VMAF).
//
// A separate library from fa_cpu.cpp (fa_video_cpu), loaded by
// frame_analytics/_video_native.py.  Same C-ABI conventions as fa_abi.h: int
// status, caller-owned buffers.  Built WITHOUT -ffast-math: every float
// operation must round exactly as libvmaf's does.
//
// CAMBI (libvmaf src/feature/cambi.c): fa_video_cambi_cpu.h.
//
// XPSNR (FFmpeg libavfilter/vf_xpsnr.c): fa_video_xpsnr_cpu.h.
//
// VMAF (libvmaf 3.2 float_vif / float_adm / float_motion): the per-frame
// accumulators, in libvmaf's float arithmetic and summation order (see the
// section at the end of the file).

#include "fa_abi.h"

#include "fa_video_cambi_cpu.h"
#include "fa_video_pool.h"
#include "fa_video_xpsnr_cpu.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <new>
#include <mutex>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define FAV_ABI_VERSION 4

namespace {

using fav::Pool;
using fav::pool;

}  // namespace

extern "C" {

FA_API int fav_cpu_abi_version(void) { return FAV_ABI_VERSION; }

FA_API int fav_cpu_set_num_threads(int n) {
  pool().set_threads(n);
  return FA_OK;
}

}  // extern "C"

// ===========================================================================
// VMAF (libvmaf 3.2 float_vif / float_adm / float_motion): per-frame
// accumulators.  Everything per pixel is libvmaf's float arithmetic in
// libvmaf's operation order -- no FMA contraction (pragmas below, plus
// -ffp-contract=off on the command line), double where libvmaf promotes to
// double, the SSE reciprocal estimate where libvmaf divides with rcp_s (x86).
// The sums are libvmaf's too: per row, left to right, in float, then the row
// sums top to bottom.  A sum along a row is one dependency chain, so eight
// rows are summed at once, one per vector lane (8x8 transposes).
//
// The caller (frame_analytics/vmaf.py) turns the raw accumulators into
// features: VIF num/den, ADM's powf and noise floor, motion's mean.
// ===========================================================================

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

#include <cmath>
#include <memory>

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

// log2f_approx (vif_tools.c): exponent + Horner polynomial on the mantissa
FAV_INLINE F8 log2_approx(F8 x, const float* poly) {
  const __m256i u = _mm256_castps_si256(x.v);
  const __m256i e = _mm256_sub_epi32(
      _mm256_srli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7F800000)), 23),
      _mm256_set1_epi32(127));
  const F8 base = {_mm256_cvtepi32_ps(e)};
  const F8 rem = {_mm256_castsi256_ps(_mm256_or_si256(
      _mm256_and_si256(u, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000)))};
  const F8 t = sub(rem, bc(1.0f));
  F8 var = zero();
  for (int i = 0; i < 9; i++) var = add(mul(var, t), bc(poly[i]));
  return add(base, var);
}

FAV_INLINE __m256 join(__m128 lo, __m128 hi) {
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

// (float)(1.0 + (double)a / ((double)b + c))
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

// (float)(1.0 + (double)a / c)
FAV_INLINE F8 d_one_plus_divc(F8 a, double c) {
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
FAV_INLINE F8 d_add_mulc(F8 s, F8 a, double c) {
  const __m256d cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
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

FAV_INLINE F8 log2_approx(F8 x, const float* poly) {
  F8 r;
  FAV_L {
    uint32_t u;
    std::memcpy(&u, &x.v[i], 4);
    const uint32_t ur = (u & 0x007FFFFFu) | 0x3F800000u;
    float rem;
    std::memcpy(&rem, &ur, 4);
    const float base = (float)((int32_t)((u & 0x7F800000u) >> 23) - 127);
    const float t = rem - 1.0f;
    float var = 0.0f;
    for (int k = 0; k < 9; k++) {
      var = var * t;
      var = var + poly[k];
    }
    r.v[i] = base + var;
  }
  return r;
}
FAV_INLINE F8 d_one_plus_div(F8 a, F8 b, double c) {
  F8 r; FAV_L r.v[i] = (float)(1.0 + (double)a.v[i] / ((double)b.v[i] + c)); return r;
}
FAV_INLINE F8 d_one_plus_divc(F8 a, double c) {
  F8 r; FAV_L r.v[i] = (float)(1.0 + (double)a.v[i] / c); return r;
}
FAV_INLINE F8 d_mulc(F8 a, double c) { F8 r; FAV_L r.v[i] = (float)(c * (double)a.v[i]); return r; }
FAV_INLINE F8 d_add_mulc(F8 s, F8 a, double c) {
  F8 r; FAV_L r.v[i] = (float)((double)s.v[i] + c * (double)a.v[i]); return r;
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

// --------------------------------------------------------------------------
// libvmaf's float sums: eight rows at once, each lane one row, left to right
// --------------------------------------------------------------------------

// rows[0..8): row pointers (unused ones may repeat a real row); n columns.
// out[r] = the row's sum -- float accumulation (exact) or double.
template <bool EXACT>
void rowsum8(const float* const* rows, int n, double* out) {
#if defined(__AVX2__)
  if (EXACT) {
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
      __m256 r0 = _mm256_loadu_ps(rows[0] + j), r1 = _mm256_loadu_ps(rows[1] + j);
      __m256 r2 = _mm256_loadu_ps(rows[2] + j), r3 = _mm256_loadu_ps(rows[3] + j);
      __m256 r4 = _mm256_loadu_ps(rows[4] + j), r5 = _mm256_loadu_ps(rows[5] + j);
      __m256 r6 = _mm256_loadu_ps(rows[6] + j), r7 = _mm256_loadu_ps(rows[7] + j);
      const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
      const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
      const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
      const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
      const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
      const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
      const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
      const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s0, s4, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s1, s5, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s2, s6, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s3, s7, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s0, s4, 0x31));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s1, s5, 0x31));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s2, s6, 0x31));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; j < n; j++)
      acc = _mm256_add_ps(acc, _mm256_set_ps(rows[7][j], rows[6][j], rows[5][j], rows[4][j],
                                             rows[3][j], rows[2][j], rows[1][j], rows[0][j]));
    alignas(32) float o[8];
    _mm256_store_ps(o, acc);
    for (int r = 0; r < 8; r++) out[r] = (double)o[r];
    return;
  }
#endif
  if (EXACT) {
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < n; j++)
      for (int r = 0; r < 8; r++) a[r] = a[r] + rows[r][j];
    for (int r = 0; r < 8; r++) out[r] = (double)a[r];
  } else {
    double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < n; j++)
      for (int r = 0; r < 8; r++) a[r] += (double)rows[r][j];
    for (int r = 0; r < 8; r++) out[r] = a[r];
  }
}

// row sums [0, nr) of 8-row term block `buf` (row stride `ts`) -> out[0, nr)
void sum_block(const float* buf, int ts, int nr, int n, bool exact, double* out) {
  const float* rows[8];
  for (int r = 0; r < 8; r++) rows[r] = buf + (size_t)(r < nr ? r : 0) * ts;
  double tmp[8];
  if (exact)
    rowsum8<true>(rows, n, tmp);
  else
    rowsum8<false>(rows, n, tmp);
  for (int r = 0; r < nr; r++) out[r] = tmp[r];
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
  int vfw[4];
  float mf[5];
  float lo[4], hi[4];
  float rf[4][2];
  float cos1, adm_eps, vif_eps, smi, vif_egl_f;
  float poly[9];
  double nsq, adm_egl;
  bool egl_is_float, rcp, exact;
};

// one luma plane source: libvmaf's picture_copy, (float)code / scaler - 128
struct Src {
  const unsigned char* base;
  int dtype;  // 0 u8, 1 u16, 2 i16, 3 i32, 4 f32 (already in units)
  int64_t fs, rs;  // strides in elements
  float div;
  int h, w;

  template <typename T>
  FAV_INLINE void conv(const T* p, float* dst) const {
    if (div != 1.0f) {
      for (int j = 0; j < w; j++) {
        float x = (float)p[j];
        x = x / div;
        dst[j] = x + -128.0f;
      }
    } else {
      for (int j = 0; j < w; j++) dst[j] = (float)p[j] + -128.0f;
    }
  }
  void row(int f, int y, float* dst) const {
    const int64_t off = (int64_t)f * fs + (int64_t)y * rs;
    switch (dtype) {
      case 0: conv((const uint8_t*)base + off, dst); break;
      case 1: conv((const uint16_t*)base + off, dst); break;
      case 2: conv((const int16_t*)base + off, dst); break;
      case 3: conv((const int32_t*)base + off, dst); break;
      default: std::memcpy(dst, (const float*)base + off, sizeof(float) * (size_t)w); break;
    }
    for (int j = w; j < w + 16; j++) dst[j] = 0.0f;
  }
};

// internal float image, row stride w; every buffer carries >= 16 floats of
// zeroed slack so 8-wide loads may run past a row's end
struct Img {
  float* p;
  int h, w;
};

FAV_INLINE int mir_vif(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - i - 2 : i); }
FAV_INLINE int mir_dwt(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - i - 1 : i); }

// pointers to the logical rows [l0, l1) (mirrored into [0, h)) of a raw
// frame (converted into `scr`) or of an internal image
template <int (*MIR)(int, int)>
void rows_of(const Src* s, int f, const Img* im, int h, int w, int l0, int l1,
             std::vector<float>& scr, std::vector<const float*>& out) {
  out.resize((size_t)(l1 - l0));
  if (im) {
    for (int l = l0; l < l1; l++) out[l - l0] = im->p + (size_t)MIR(l, h) * w;
    return;
  }
  const size_t stride = (size_t)w + 16;
  scr.resize((size_t)(l1 - l0) * stride);
  for (int l = l0; l < l1; l++) {
    float* d = &scr[(size_t)(l - l0) * stride];
    s->row(f, MIR(l, h), d);
    out[l - l0] = d;
  }
}

// mirror R samples each side of a row stored at buf + R (libvmaf's
// convolution_edge_s: -c -> c, w-1+c -> w-1-c)
FAV_INLINE void pad_mirror(float* buf, int w, int R) {
  for (int c = 1; c <= R; c++) {
    buf[R - c] = buf[R + c];
    buf[R + w - 1 + c] = buf[R + w - 1 - c];
  }
}

// --------------------------------------------------------------------------
// float_vif
// --------------------------------------------------------------------------

struct Scratch {
  std::vector<float> a, b, c, d, e;
  std::vector<const float*> pa, pb;
};
Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

// vif_statistic_s for 8 pixels
FAV_INLINE void vif_stat(F8 mu1, F8 mu2, F8 xx, F8 yy, F8 xy, const Prm& P, F8& num, F8& den) {
  const F8 z = zero();
  const F8 eps = bc(P.vif_eps);
  F8 s1 = sub(xx, mul(mu1, mu1));
  F8 s2 = sub(yy, mul(mu2, mu2));
  const F8 s12 = sub(xy, mul(mu1, mu2));
  s1 = cmax(s1, z);
  s2 = cmax(s2, z);
  F8 g = dvd(s12, add(s1, eps));
  F8 sv = sub(s2, mul(g, s12));
  const M8 m1 = lt(s1, eps);
  g = sel(m1, z, g);
  sv = sel(m1, s2, sv);
  s1 = sel(m1, z, s1);
  const M8 m2 = lt(s2, eps);
  g = sel(m2, z, g);
  sv = sel(m2, z, sv);
  const M8 m3 = lt(g, z);
  sv = sel(m3, s2, sv);
  g = sel(m3, z, g);
  sv = cmax(sv, eps);
  g = cmin(g, bc(P.vif_egl_f));
  F8 n = log2_approx(d_one_plus_div(mul(mul(g, g), s1), sv, P.nsq), P.poly);
  F8 d = log2_approx(d_one_plus_divc(s1, P.nsq), P.poly);
  n = sel(lt(s12, z), z, n);
  // sigma1_sq < vif_sigma_nsq: a double comparison, exact for float s1
  const M8 low = lt(s1, bc((float)P.nsq));
  n = sel(low, sub(bc(1.0f), mul(s2, bc(P.smi))), n);
  d = sel(low, bc(1.0f), d);
  num = n;
  den = d;
}

// one output row: vertical pass of x, y, x^2, y^2, xy (rows px[0..FW),
// py[0..FW)), mirrored, horizontal pass, statistic -> tn, td
template <int FW>
void vif_row(const float* const* px, const float* const* py, int w, const Prm& P,
             const float* f, float* vb, int vs, float* tn, float* td) {
  constexpr int R = FW / 2;
  F8 fk[FW];
  for (int k = 0; k < FW; k++) fk[k] = bc(f[k]);
  float* v1 = vb;
  float* v2 = vb + vs;
  float* v3 = vb + 2 * vs;
  float* v4 = vb + 3 * vs;
  float* v5 = vb + 4 * vs;
  for (int j = 0; j < w; j += 8) {
    F8 a1 = zero(), a2 = zero(), a3 = zero(), a4 = zero(), a5 = zero();
    for (int k = 0; k < FW; k++) {
      const F8 x = ld(px[k] + j), y = ld(py[k] + j);
      a1 = add(a1, mul(fk[k], x));
      a2 = add(a2, mul(fk[k], y));
      a3 = add(a3, mul(fk[k], mul(x, x)));
      a4 = add(a4, mul(fk[k], mul(y, y)));
      a5 = add(a5, mul(fk[k], mul(x, y)));
    }
    st(v1 + R + j, a1);
    st(v2 + R + j, a2);
    st(v3 + R + j, a3);
    st(v4 + R + j, a4);
    st(v5 + R + j, a5);
  }
  pad_mirror(v1, w, R);
  pad_mirror(v2, w, R);
  pad_mirror(v3, w, R);
  pad_mirror(v4, w, R);
  pad_mirror(v5, w, R);
  for (int j = 0; j < w; j += 8) {
    F8 m1 = zero(), m2 = zero(), xx = zero(), yy = zero(), xy = zero();
    for (int k = 0; k < FW; k++) {
      m1 = add(m1, mul(fk[k], ld(v1 + j + k)));
      m2 = add(m2, mul(fk[k], ld(v2 + j + k)));
      xx = add(xx, mul(fk[k], ld(v3 + j + k)));
      yy = add(yy, mul(fk[k], ld(v4 + j + k)));
      xy = add(xy, mul(fk[k], ld(v5 + j + k)));
    }
    F8 n, d;
    vif_stat(m1, m2, xx, yy, xy, P, n, d);
    st(tn + j, n);
    st(td + j, d);
  }
}

// VIF statistic sums of rows [r0, r1) of one frame at one scale
template <int FW>
void vif_stats(const Src* sr, const Src* sd, const Img* ir, const Img* id, int f, int h, int w,
               int r0, int r1, const float* filt, const Prm& P, double* row_num,
               double* row_den) {
  constexpr int R = FW / 2;
  Scratch& S = scratch();
  const int vs = w + 2 * R + 16;
  const int ts = w + 16;
  S.c.assign((size_t)5 * vs, 0.0f);
  S.d.resize((size_t)16 * ts);
  float* tn = S.d.data();
  float* td = tn + (size_t)8 * ts;
  for (int sb = r0; sb < r1; sb += 32) {
    const int se = std::min(sb + 32, r1);
    rows_of<mir_vif>(sr, f, ir, h, w, sb - R, se + R, S.a, S.pa);
    rows_of<mir_vif>(sd, f, id, h, w, sb - R, se + R, S.b, S.pb);
    for (int i0 = sb; i0 < se; i0 += 8) {
      const int nr = std::min(8, se - i0);
      for (int k = 0; k < nr; k++) {
        const int i = i0 + k;
        vif_row<FW>(&S.pa[i - sb], &S.pb[i - sb], w, P, filt, S.c.data(), vs,
                    tn + (size_t)k * ts, td + (size_t)k * ts);
      }
      sum_block(tn, ts, nr, w, P.exact, row_num + i0);
      sum_block(td, ts, nr, w, P.exact, row_den + i0);
    }
  }
}

// vif_dec2_s(filter(img)): output rows [o0, o1) of the next scale
template <int FW>
void vif_down(const Src* s, const Img* im, int f, int h, int w, int o0, int o1, const float* filt,
              Img out) {
  constexpr int R = FW / 2;
  Scratch& S = scratch();
  const int ow = w / 2;
  const int vs = w + 2 * R + 16;
  S.c.assign((size_t)vs, 0.0f);
  S.e.assign((size_t)2 * (ow + R + 16), 0.0f);
  float* E = S.e.data();
  float* O = E + (ow + R + 16);
  F8 fk[FW];
  for (int k = 0; k < FW; k++) fk[k] = bc(filt[k]);
  rows_of<mir_vif>(s, f, im, h, w, 2 * o0 - R, 2 * (o1 - 1) + R + 1, S.a, S.pa);
  std::vector<float>& tmp = S.d;
  tmp.resize((size_t)ow + 16);
  float* vb = S.c.data();
  for (int i = o0; i < o1; i++) {
    const float* const* px = &S.pa[(size_t)2 * (i - o0)];
    for (int j = 0; j < w; j += 8) {
      F8 a = zero();
      for (int k = 0; k < FW; k++) a = add(a, mul(fk[k], ld(px[k] + j)));
      st(vb + R + j, a);
    }
    pad_mirror(vb, w, R);
    const int nq = ow + R;
    for (int q = 0; q < nq; q++) {
      E[q] = vb[2 * q];
      O[q] = vb[2 * q + 1];
    }
    for (int j = 0; j < ow; j += 8) {
      F8 a = zero();
      for (int k = 0; k < FW; k++) a = add(a, mul(fk[k], ld(((k & 1) ? O : E) + j + k / 2)));
      st(tmp.data() + j, a);
    }
    std::memcpy(out.p + (size_t)i * ow, tmp.data(), sizeof(float) * (size_t)ow);
  }
}

// --------------------------------------------------------------------------
// float_motion: 5-tap blur (convolution_f32_c_s) and SAD
// --------------------------------------------------------------------------

void blur_rows(const Src* s, int f, int h, int w, int i0, int i1, const float* mf, float* out) {
  constexpr int R = 2;
  Scratch& S = scratch();
  const int vs = w + 2 * R + 16;
  S.c.assign((size_t)vs, 0.0f);
  S.d.resize((size_t)w + 16);
  F8 fk[5];
  for (int k = 0; k < 5; k++) fk[k] = bc(mf[k]);
  rows_of<mir_vif>(s, f, nullptr, h, w, i0 - R, i1 + R, S.a, S.pa);
  float* vb = S.c.data();
  for (int i = i0; i < i1; i++) {
    const float* const* px = &S.pa[(size_t)(i - i0)];
    for (int j = 0; j < w; j += 8) {
      F8 a = zero();
      for (int k = 0; k < 5; k++) a = add(a, mul(fk[k], ld(px[k] + j)));
      st(vb + R + j, a);
    }
    pad_mirror(vb, w, R);
    for (int j = 0; j < w; j += 8) {
      F8 a = zero();
      for (int k = 0; k < 5; k++) a = add(a, mul(fk[k], ld(vb + j + k)));
      st(S.d.data() + j, a);
    }
    std::memcpy(out + (size_t)i * w, S.d.data(), sizeof(float) * (size_t)w);
  }
}

// vmaf_image_sad_c row sums of |a - b| for rows [i0, i1)
void sad_rows(const float* a, const float* b, int w, int i0, int i1, bool exact, double* rows) {
  Scratch& S = scratch();
  const int ts = w + 16;
  S.d.assign((size_t)8 * ts, 0.0f);
  float* t = S.d.data();
  for (int r0 = i0; r0 < i1; r0 += 8) {
    const int nr = std::min(8, i1 - r0);
    for (int k = 0; k < nr; k++) {
      const float* pa = a + (size_t)(r0 + k) * w;
      const float* pb = b + (size_t)(r0 + k) * w;
      float* o = t + (size_t)k * ts;
      int j = 0;
      for (; j + 8 <= w; j += 8) st(o + j, vabs(sub(ld(pa + j), ld(pb + j))));
      for (; j < w; j++) o[j] = std::fabs(pa[j] - pb[j]);
    }
    sum_block(t, ts, nr, w, exact, rows + r0);
  }
}

// --------------------------------------------------------------------------
// float_adm
// --------------------------------------------------------------------------

// adm_dwt2_s output rows [o0, o1) of one image -> a, v, h, d planes (ho x wo)
void dwt_rows(const Src* s, const Img* im, int f, int h, int w, int o0, int o1, const Prm& P,
              float* A, float* V, float* H, float* D) {
  Scratch& S = scratch();
  const int wo = (w + 1) / 2;
  const int qs = wo + 16;
  S.c.resize((size_t)2 * (w + 16));
  S.e.assign((size_t)4 * qs, 0.0f);
  S.d.resize((size_t)4 * qs);
  float* tlo = S.c.data();
  float* thi = tlo + (w + 16);
  float* El = S.e.data();
  float* Ol = El + qs;
  float* Eh = Ol + qs;
  float* Oh = Eh + qs;
  float* oa = S.d.data();
  float* ov = oa + qs;
  float* oh = ov + qs;
  float* od = oh + qs;
  const F8 L0 = bc(P.lo[0]), L1 = bc(P.lo[1]), L2 = bc(P.lo[2]), L3 = bc(P.lo[3]);
  const F8 H0 = bc(P.hi[0]), H1 = bc(P.hi[1]), H2 = bc(P.hi[2]), H3 = bc(P.hi[3]);
  rows_of<mir_dwt>(s, f, im, h, w, 2 * o0 - 1, 2 * o1 + 1, S.a, S.pa);
  for (int i = o0; i < o1; i++) {
    const float* const* rp = &S.pa[(size_t)2 * (i - o0)];
    const float *s0 = rp[0], *s1 = rp[1], *s2 = rp[2], *s3 = rp[3];
    for (int j = 0; j < w; j += 8) {
      const F8 a0 = ld(s0 + j), a1 = ld(s1 + j), a2 = ld(s2 + j), a3 = ld(s3 + j);
      F8 lo = zero(), hi = zero();
      lo = add(lo, mul(L0, a0));
      lo = add(lo, mul(L1, a1));
      lo = add(lo, mul(L2, a2));
      lo = add(lo, mul(L3, a3));
      hi = add(hi, mul(H0, a0));
      hi = add(hi, mul(H1, a1));
      hi = add(hi, mul(H2, a2));
      hi = add(hi, mul(H3, a3));
      st(tlo + j, lo);
      st(thi + j, hi);
    }
    // Ev[q] = t[m(2q)], Od[q] = t[m(2q - 1)], q in [0, wo]
    for (int q = 0; q <= wo; q++) {
      const int e = mir_dwt(2 * q, w), o = mir_dwt(2 * q - 1, w);
      El[q] = tlo[e];
      Ol[q] = tlo[o];
      Eh[q] = thi[e];
      Oh[q] = thi[o];
    }
    for (int j = 0; j < wo; j += 8) {
      const F8 l0 = ld(Ol + j), l1 = ld(El + j), l2 = ld(Ol + j + 1), l3 = ld(El + j + 1);
      const F8 h0 = ld(Oh + j), h1 = ld(Eh + j), h2 = ld(Oh + j + 1), h3 = ld(Eh + j + 1);
      F8 a = zero(), v = zero(), hh = zero(), d = zero();
      a = add(a, mul(L0, l0));
      a = add(a, mul(L1, l1));
      a = add(a, mul(L2, l2));
      a = add(a, mul(L3, l3));
      v = add(v, mul(H0, l0));
      v = add(v, mul(H1, l1));
      v = add(v, mul(H2, l2));
      v = add(v, mul(H3, l3));
      hh = add(hh, mul(L0, h0));
      hh = add(hh, mul(L1, h1));
      hh = add(hh, mul(L2, h2));
      hh = add(hh, mul(L3, h3));
      d = add(d, mul(H0, h0));
      d = add(d, mul(H1, h1));
      d = add(d, mul(H2, h2));
      d = add(d, mul(H3, h3));
      st(oa + j, a);
      st(ov + j, v);
      st(oh + j, hh);
      st(od + j, d);
    }
    const size_t off = (size_t)i * wo, nb = sizeof(float) * (size_t)wo;
    std::memcpy(A + off, oa, nb);
    std::memcpy(V + off, ov, nb);
    std::memcpy(H + off, oh, nb);
    std::memcpy(D + off, od, nb);
  }
}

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
  k = sel(lt(k, z), z, sel(gt(k, bc(1.0f)), bc(1.0f), k));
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

// band planes of one image at one level
struct Bands {
  const float *a, *v, *h, *d;
};

// One ADM level, region rows [r0, r1) of one frame: adm_decouple_s ->
// adm_csf_s -> adm_cm_s (num h/v/d) and adm_csf_den_scale_s (den h/v/d)
// row sums -> rows[k * hb + i], k = 0..5.
void adm_cm_sub(const Bands& o, const Bands& t, int hb, int wb, int level, int r0, int r1,
                const Prm& P, double* rows) {
  Scratch& S = scratch();
  const int L = adm_border(wb);
  const int Rt = wb - L;
  const int cr0 = std::max(r0 - 1, 0), cr1 = std::min(r1 + 1, hb);
  const int cc0 = std::max(L - 1, 0), cc1 = std::min(Rt + 1, wb);
  const int cw = cc1 - cc0;
  const int ps = cw + 2 + 16;     // padded csf row: [1 + c - cc0]
  const int nrow = cr1 - cr0;
  const int rw = Rt - L;          // region width
  const int ts = rw + 16;
  // per stored row: csf_a h/v/d, flt h/v/d (padded), xr h/v/d (unpadded, from col cc0)
  S.c.assign((size_t)nrow * 9 * ps, 0.0f);
  S.d.resize((size_t)6 * 8 * ts);
  const float rfh = P.rf[level][0], rfd = P.rf[level][1];
  const F8 rf[3] = {bc(rfh), bc(rfh), bc(rfd)};
  const F8 eps = bc(P.adm_eps), cos1 = bc(P.cos1), z = zero();
  alignas(32) float tmp[9][8];
  for (int y = cr0; y < cr1; y++) {
    float* base = &S.c[(size_t)(y - cr0) * 9 * ps];
    const size_t ro = (size_t)y * wb;
    for (int j = cc0; j < cc1; j += 8) {
      const int nv = std::min(8, cc1 - j);
      F8 oh, ov, od, th, tv, td;
      if (nv == 8) {
        oh = ld(o.h + ro + j); ov = ld(o.v + ro + j); od = ld(o.d + ro + j);
        th = ld(t.h + ro + j); tv = ld(t.v + ro + j); td = ld(t.d + ro + j);
      } else {
        float b6[6][8] = {};
        for (int q = 0; q < nv; q++) {
          b6[0][q] = o.h[ro + j + q]; b6[1][q] = o.v[ro + j + q]; b6[2][q] = o.d[ro + j + q];
          b6[3][q] = t.h[ro + j + q]; b6[4][q] = t.v[ro + j + q]; b6[5][q] = t.d[ro + j + q];
        }
        oh = ld(b6[0]); ov = ld(b6[1]); od = ld(b6[2]);
        th = ld(b6[3]); tv = ld(b6[4]); td = ld(b6[5]);
      }
      const F8 kh = divs(th, add(oh, eps), P.rcp);
      const F8 kv = divs(tv, add(ov, eps), P.rcp);
      const F8 kd = divs(td, add(od, eps), P.rcp);
      const F8 ot_dp = add(mul(oh, th), mul(ov, tv));
      const F8 o_mag = add(mul(oh, oh), mul(ov, ov));
      const F8 t_mag = add(mul(th, th), mul(tv, tv));
      const M8 flag = mand(ge(ot_dp, z), ge(mul(ot_dp, ot_dp), mul(mul(cos1, o_mag), t_mag)));
      const F8 rh = restore(kh, oh, th, flag, P);
      const F8 rv = restore(kv, ov, tv, flag, P);
      const F8 rd = restore(kd, od, td, flag, P);
      const F8 ah = mul(rf[0], sub(th, rh));
      const F8 av = mul(rf[1], sub(tv, rv));
      const F8 ad = mul(rf[2], sub(td, rd));
      st(tmp[0], ah); st(tmp[1], av); st(tmp[2], ad);
      st(tmp[3], d_mulc(vabs(ah), kOneBy30));
      st(tmp[4], d_mulc(vabs(av), kOneBy30));
      st(tmp[5], d_mulc(vabs(ad), kOneBy30));
      st(tmp[6], mul(rh, rf[0])); st(tmp[7], mul(rv, rf[1])); st(tmp[8], mul(rd, rf[2]));
      for (int b = 0; b < 9; b++)
        std::memcpy(base + (size_t)b * ps + 1 + (j - cc0), tmp[b], sizeof(float) * (size_t)nv);
    }
    // mirrored neighbour columns (-1 -> 1, wb -> wb - 1) where the region
    // touches the band edge
    for (int b = 0; b < 6; b++) {
      float* r = base + (size_t)b * ps;
      if (cc0 == 0) r[0] = r[2];
      if (cc1 == wb) r[1 + cw] = r[cw];
    }
  }
  float* terms = S.d.data();
  for (int i0 = r0; i0 < r1; i0 += 8) {
    const int nr = std::min(8, r1 - i0);
    for (int k = 0; k < nr; k++) {
      const int i = i0 + k;
      const int yu = (i - 1 < 0 ? 1 : i - 1), yd = (i + 1 >= hb ? hb - 1 : i + 1);
      const float* ru = &S.c[(size_t)(yu - cr0) * 9 * ps];
      const float* rc = &S.c[(size_t)(i - cr0) * 9 * ps];
      const float* rdn = &S.c[(size_t)(yd - cr0) * 9 * ps];
      const size_t ro = (size_t)i * wb;
      for (int j = L; j < Rt; j += 8) {
        const int c = j - cc0;  // padded index of column j-1 is c, of j is c + 1
        F8 thr = zero();
        for (int b = 0; b < 3; b++) {
          const float* fu = ru + (size_t)(3 + b) * ps + c;
          const float* fc = rc + (size_t)(3 + b) * ps + c;
          const float* fd = rdn + (size_t)(3 + b) * ps + c;
          const float* ac = rc + (size_t)b * ps + c;
          F8 sum = zero();
          sum = add(sum, ld(fu));
          sum = add(sum, ld(fu + 1));
          sum = add(sum, ld(fu + 2));
          sum = add(sum, ld(fc));
          sum = d_add_mulc(sum, vabs(ld(ac + 1)), kOneBy15);
          sum = add(sum, ld(fc + 2));
          sum = add(sum, ld(fd));
          sum = add(sum, ld(fd + 1));
          sum = add(sum, ld(fd + 2));
          thr = add(thr, sum);
        }
        float* to = terms + (size_t)k * ts + (j - L);
        for (int b = 0; b < 3; b++) {
          F8 x = sub(vabs(ld(rc + (size_t)(6 + b) * ps + c + 1)), thr);
          x = sel(lt(x, zero()), zero(), x);
          st(to + (size_t)b * 8 * ts, mul(mul(x, x), x));
        }
        // den: |rf * o|^3 (o read straight from the band; past Rt is junk
        // that the sum never reads)
        const F8 dh = vabs(mul(rf[0], ld(o.h + ro + j)));
        const F8 dv = vabs(mul(rf[1], ld(o.v + ro + j)));
        const F8 dd = vabs(mul(rf[2], ld(o.d + ro + j)));
        st(to + (size_t)3 * 8 * ts, mul(mul(dh, dh), dh));
        st(to + (size_t)4 * 8 * ts, mul(mul(dv, dv), dv));
        st(to + (size_t)5 * 8 * ts, mul(mul(dd, dd), dd));
      }
    }
    for (int b = 0; b < 6; b++)
      sum_block(terms + (size_t)b * 8 * ts, ts, nr, rw, P.exact, rows + (size_t)b * hb + i0);
  }
}

// in sub-bands of 16 rows, so the csf rows stay in L2
void adm_cm_rows(const Bands& o, const Bands& t, int hb, int wb, int level, int r0, int r1,
                 const Prm& P, double* rows) {
  for (int sb = r0; sb < r1; sb += 16)
    adm_cm_sub(o, t, hb, wb, level, sb, std::min(sb + 16, r1), P, rows);
}

// --------------------------------------------------------------------------
// workspace: large buffers are reused across calls (fresh pages cost more
// than the work at 1080p)
// --------------------------------------------------------------------------

std::mutex g_ws_mutex;
std::vector<std::unique_ptr<float[]>> g_ws_free;
std::vector<size_t> g_ws_size;

struct Buf {
  std::unique_ptr<float[]> p;
  size_t n = 0;
  float* get(size_t want) {
    if (n < want) {
      {
        std::lock_guard<std::mutex> g(g_ws_mutex);
        for (size_t i = 0; i < g_ws_free.size(); i++) {
          if (g_ws_size[i] >= want) {
            p = std::move(g_ws_free[i]);
            n = g_ws_size[i];
            g_ws_free.erase(g_ws_free.begin() + i);
            g_ws_size.erase(g_ws_size.begin() + i);
            break;
          }
        }
      }
      if (n < want) {
        p.reset(new float[want]);
        n = want;
      }
    }
    return p.get();
  }
  ~Buf() {
    if (!p) return;
    std::lock_guard<std::mutex> g(g_ws_mutex);
    if (g_ws_free.size() < 16) {
      g_ws_free.push_back(std::move(p));
      g_ws_size.push_back(n);
    }
  }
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
// (float)code / in_div - 128), 4 = float32 already in units; frame / row
// strides in elements.  flags: 1 VIF, 2 ADM, 4 motion, 8 exact (float sums
// as libvmaf; else double), 16 divide instead of rcp_s.  params: see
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
    if (dtype < 0 || dtype > 4) return FA_E_DTYPE;
    Prm P;
    {
      int o = 0;
      const int fws[4] = {17, 9, 5, 3};
      for (int s = 0; s < 4; s++) {
        P.vfw[s] = fws[s];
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
  
    Src sr{(const unsigned char*)ref, dtype, fstride, rstride, in_div, h, w};
    Src sd{(const unsigned char*)dist, dtype, fstride, rstride, in_div, h, w};
  
    Pool& pl = pool();
    const int T = std::max(1, pl.threads());
    auto band = [&](int rows) {  // rows per task, a multiple of 8
      int b = (int)(((int64_t)rows * n + 3 * T - 1) / (3 * T));
      b = (b + 7) & ~7;
      return std::max(8, std::min(64, b));
    };
  
    // sizes
    int vh[4], vw[4];
    vh[0] = h;
    vw[0] = w;
    for (int s = 1; s < 4; s++) {
      vh[s] = vh[s - 1] / 2;
      vw[s] = vw[s - 1] / 2;
    }
    int ah[5], aw[5];  // ADM level inputs (0 = frame), ah[l+1] = band size of level l
    ah[0] = h;
    aw[0] = w;
    for (int l = 1; l < 5; l++) {
      ah[l] = (ah[l - 1] + 1) / 2;
      aw[l] = (aw[l - 1] + 1) / 2;
    }
  
    // buffers
    Buf vimg[4], vrows[4], aband[4], arows[4], blur, srows;
    float* vimg_p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t vimg_sz[4] = {0, 0, 0, 0};
    double* vrow_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (do_vif) {
      for (int s = 0; s < 4; s++) {
        if (s > 0) {
          vimg_sz[s] = (size_t)vh[s] * vw[s] + 16;
          vimg_p[s] = vimg[s].get(vimg_sz[s] * 2 * n);
          for (int q = 0; q < 2 * n; q++)
            std::fill(vimg_p[s] + q * vimg_sz[s] + (vimg_sz[s] - 16), vimg_p[s] + (q + 1) * vimg_sz[s],
                      0.0f);
        }
        vrow_p[s] = (double*)vrows[s].get((size_t)n * vh[s] * 2 * 2);
      }
    }
    float* aband_p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t aband_sz[4] = {0, 0, 0, 0};
    double* arow_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (do_adm) {
      for (int l = 0; l < 4; l++) {
        aband_sz[l] = (size_t)ah[l + 1] * aw[l + 1] + 16;
        aband_p[l] = aband[l].get(aband_sz[l] * 8 * n);
        for (size_t q = 0; q < (size_t)8 * n; q++)
          std::fill(aband_p[l] + q * aband_sz[l] + (aband_sz[l] - 16),
                    aband_p[l] + (q + 1) * aband_sz[l], 0.0f);
        arow_p[l] = (double*)arows[l].get((size_t)n * 6 * ah[l + 1] * 2);
      }
    }
    const size_t fsz = (size_t)h * w + 16;
    float* blur_p = nullptr;
    double* srow_p = nullptr;
    if (do_mot) {
      blur_p = blur.get(fsz * n);
      srow_p = (double*)srows.get((size_t)n * h * 2);
    }
    auto vim = [&](int s, int f, int img) {  // VIF image of scale s >= 1
      return Img{vimg_p[s] + (size_t)(2 * f + img) * vimg_sz[s], vh[s], vw[s]};
    };
    auto bandp = [&](int l, int f, int img, int b) {  // b: 0 a, 1 v, 2 h, 3 d
      return aband_p[l] + (size_t)((f * 2 + img) * 4 + b) * aband_sz[l];
    };
  
    std::vector<std::function<void()>> tasks;
    auto run = [&]() {
      pl.run((int)tasks.size(), [&](int i) { tasks[i](); });
      tasks.clear();
    };
  
    auto add_vif_stats = [&](int s) {
      const int rows = band(vh[s]);
      for (int f = 0; f < n; f++)
        for (int r0 = 0; r0 < vh[s]; r0 += rows) {
          const int r1 = std::min(vh[s], r0 + rows);
          tasks.push_back([&, s, f, r0, r1]() {
            const Src* a = s == 0 ? &sr : nullptr;
            const Src* b = s == 0 ? &sd : nullptr;
            Img ir{}, id{};
            if (s > 0) {
              ir = vim(s, f, 0);
              id = vim(s, f, 1);
            }
            double* rn = vrow_p[s] + (size_t)f * vh[s] * 2;
            double* rd = rn + vh[s];
            const float* filt = P.vf[s];
            const Img* pr = s ? &ir : nullptr;
            const Img* pd = s ? &id : nullptr;
            switch (P.vfw[s]) {
              case 17: vif_stats<17>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
              case 9: vif_stats<9>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
              case 5: vif_stats<5>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
              default: vif_stats<3>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
            }
          });
        }
    };
    auto add_vif_down = [&](int s) {  // scale s -> s + 1, filter of scale s + 1
      const int oh = vh[s + 1];
      const int rows = band(oh);
      for (int f = 0; f < n; f++)
        for (int img = 0; img < 2; img++)
          for (int o0 = 0; o0 < oh; o0 += rows) {
            const int o1 = std::min(oh, o0 + rows);
            tasks.push_back([&, s, f, img, o0, o1]() {
              const Src* src = s == 0 ? (img ? &sd : &sr) : nullptr;
              Img in{};
              if (s > 0) in = vim(s, f, img);
              const Img* pin = s ? &in : nullptr;
              const Img out = vim(s + 1, f, img);
              const float* filt = P.vf[s + 1];
              switch (P.vfw[s + 1]) {
                case 9: vif_down<9>(src, pin, f, vh[s], vw[s], o0, o1, filt, out); break;
                case 5: vif_down<5>(src, pin, f, vh[s], vw[s], o0, o1, filt, out); break;
                default: vif_down<3>(src, pin, f, vh[s], vw[s], o0, o1, filt, out); break;
              }
            });
          }
    };
    auto add_dwt = [&](int l) {
      const int oh = ah[l + 1];
      const int rows = band(oh);
      for (int f = 0; f < n; f++)
        for (int img = 0; img < 2; img++)
          for (int o0 = 0; o0 < oh; o0 += rows) {
            const int o1 = std::min(oh, o0 + rows);
            tasks.push_back([&, l, f, img, o0, o1]() {
              const Src* src = l == 0 ? (img ? &sd : &sr) : nullptr;
              Img in{};
              if (l > 0) in = Img{bandp(l - 1, f, img, 0), ah[l], aw[l]};
              dwt_rows(src, l ? &in : nullptr, f, ah[l], aw[l], o0, o1, P, bandp(l, f, img, 0),
                       bandp(l, f, img, 1), bandp(l, f, img, 2), bandp(l, f, img, 3));
            });
          }
    };
    auto add_cm = [&](int l) {
      const int hb = ah[l + 1], wb = aw[l + 1];
      const int T0 = adm_border(hb);
      const int B0 = hb - T0;
      const int rows = band(B0 - T0);
      for (int f = 0; f < n; f++)
        for (int r0 = T0; r0 < B0; r0 += rows) {
          const int r1 = std::min(B0, r0 + rows);
          tasks.push_back([&, l, f, r0, r1, hb, wb]() {
            const Bands o{bandp(l, f, 0, 0), bandp(l, f, 0, 1), bandp(l, f, 0, 2), bandp(l, f, 0, 3)};
            const Bands t{bandp(l, f, 1, 0), bandp(l, f, 1, 1), bandp(l, f, 1, 2), bandp(l, f, 1, 3)};
            adm_cm_rows(o, t, hb, wb, l, r0, r1, P, arow_p[l] + (size_t)f * 6 * hb);
          });
        }
    };
  
    // stage 1: everything that reads the input
    if (do_vif) {
      add_vif_stats(0);
      add_vif_down(0);
    }
    if (do_adm) add_dwt(0);
    if (do_mot) {
      const int rows = band(h);
      for (int f = 0; f < n; f++)
        for (int i0 = 0; i0 < h; i0 += rows) {
          const int i1 = std::min(h, i0 + rows);
          tasks.push_back([&, f, i0, i1]() { blur_rows(&sr, f, h, w, i0, i1, P.mf, blur_p + f * fsz); });
        }
    }
    run();
    // stage 2
    if (do_vif) {
      add_vif_stats(1);
      add_vif_down(1);
    }
    if (do_adm) {
      add_cm(0);
      add_dwt(1);
    }
    if (do_mot) {
      const int rows = band(h);
      for (int f = 0; f < n; f++) {
        if (f == 0 && !prev_blur) continue;
        for (int i0 = 0; i0 < h; i0 += rows) {
          const int i1 = std::min(h, i0 + rows);
          tasks.push_back([&, f, i0, i1]() {
            const float* a = f ? blur_p + (f - 1) * fsz : prev_blur;
            sad_rows(a, blur_p + f * fsz, w, i0, i1, P.exact, srow_p + (size_t)f * h);
          });
        }
      }
    }
    run();
    // stages 3 and 4
    for (int s = 2; s < 4; s++) {
      if (do_vif) {
        add_vif_stats(s);
        if (s < 3) add_vif_down(s);
      }
      if (do_adm) {
        add_cm(s - 1);
        add_dwt(s);
      }
      run();
    }
    if (do_adm) {
      add_cm(3);
      run();
    }
  
    // the per-frame sums, top to bottom
    for (int f = 0; f < n; f++) {
      if (do_vif)
        for (int s = 0; s < 4; s++) {
          const double* rn = vrow_p[s] + (size_t)f * vh[s] * 2;
          vif_out[(f * 4 + s) * 2 + 0] = sum_rows(rn, vh[s], P.exact);
          vif_out[(f * 4 + s) * 2 + 1] = sum_rows(rn + vh[s], vh[s], P.exact);
        }
      if (do_adm)
        for (int l = 0; l < 4; l++) {
          const int hb = ah[l + 1];
          const int T0 = adm_border(hb);
          const double* rr = arow_p[l] + (size_t)f * 6 * hb;
          for (int k = 0; k < 6; k++)
            adm_out[(f * 4 + l) * 6 + k] = sum_rows(rr + (size_t)k * hb + T0, hb - 2 * T0, P.exact);
        }
      if (do_mot)
        sad_out[f] = (f == 0 && !prev_blur) ? 0.0 : sum_rows(srow_p + (size_t)f * h, h, P.exact);
    }
    if (do_mot && blur_last)
      std::memcpy(blur_last, blur_p + (n - 1) * fsz, sizeof(float) * (size_t)h * w);
    return FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"
