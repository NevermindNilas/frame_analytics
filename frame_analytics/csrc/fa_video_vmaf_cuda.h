// CUDA kernels for VMAF's features (libvmaf 3.2 float_vif / float_adm / float_motion): the
// per-frame accumulators, the same numbers as fa_video_cpu's fav_cpu_vmaf.
//
// Every rounding is spelled out (__fmul_rn / __fadd_rn / __fdiv_rn, the double ones where
// libvmaf promotes to double), so no FMA can creep in; the library is also built with
// -fmad=false.  libvmaf's rcp_s (the x86 reciprocal estimate) comes from the host CPU as a
// table indexed by the top mantissa bits.
//
// libvmaf adds every row left to right in float32 and the row sums top to bottom, so a sum
// cannot be split.  The kernels are built around that order instead of storing term maps for a
// later pass: a block owns a band of 32 rows and walks across the image in 32-column tiles.
//
//   vertical    lane = column.  Each sample is multiplied once per distinct tap and added to
//               the running sum of every row it belongs to ("transposed" FIR), taps in order.
//   horizontal  lane = row.  The same going right, the partial sums staying in registers from
//               tile to tile, so nothing is computed twice.
//   terms       per pixel, all warps
//   sums        lane = row, left to right, carried from tile to tile
//
// Warps share the work by role (one per VIF moment, one per ADM band pair).  Only the images
// the next scale reads go to global memory, and the terms where a band is cut up (see Split).

#ifndef FRAME_ANALYTICS_VIDEO_VMAF_CUDA_H
#define FRAME_ANALYTICS_VIDEO_VMAF_CUDA_H

#include "fa_abi.h"

#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

namespace {
namespace vmc {

struct VArgs {
  float vf[4][17];
  float mf[5];
  float lo[4], hi[4];
  float rf[4][2];
  float cos1, adm_eps, vif_eps, smi, vif_egl_f;
  float poly[9];
  double nsq, adm_egl;
  float nsq_f;
  float adm_egl_f;  // adm_egl as a float, when it is exactly one (else NaN)
  int rcp_bits;
};

// libvmaf's double-precision constants (adm_tools.c), and each split into a
// float pair (hi + lo == the double to ~2^-48)
constexpr double kOneBy30 = 0.0333333351;
constexpr double kOneBy15 = 0.0666666701;
constexpr float kOneBy30Hi = (float)kOneBy30;
constexpr float kOneBy30Lo = (float)(kOneBy30 - (double)(float)kOneBy30);
constexpr float kOneBy15Hi = (float)kOneBy15;
constexpr float kOneBy15Lo = (float)(kOneBy15 - (double)(float)kOneBy15);

__device__ __forceinline__ float fm(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fa(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float fs(float a, float b) { return __fsub_rn(a, b); }
__device__ __forceinline__ float cmax(float a, float b) { return a > b ? a : b; }
__device__ __forceinline__ float cmin(float a, float b) { return a < b ? a : b; }

__device__ __forceinline__ int mir_vif(int i, int n) {
  i = i < 0 ? -i : (i >= n ? 2 * n - i - 2 : i);
  return i < 0 ? 0 : (i >= n ? n - 1 : i);  // far outside: clamp (never feeds a kept output)
}
__device__ __forceinline__ int mir_dwt(int i, int n) {
  i = i < 0 ? -i : (i >= n ? 2 * n - i - 1 : i);
  return i < 0 ? 0 : (i >= n ? n - 1 : i);
}

constexpr int kN = 32;  // rows per band, columns per tile
// the odd stride keeps both access directions free of bank conflicts
typedef float Tile[kN][kN + 1];

// ---- arithmetic ---------------------------------------------------------------
//
// GA102-class GPUs run FP64 at 1/64 of FP32, and libvmaf's per-pixel double expressions would
// dominate the kernels.  Each is evaluated as a float-float pair (error below 2^-40, far under
// the 2^-24 of the final float); unless that value lies within 2^-38 of a float rounding midpoint
// -- where libvmaf's double roundings could tip it -- rounding it gives libvmaf's float.  The
// rare near-ties (and exact powers of two) come out as NaN and send the pixel to the slow, literal
// version, so the fast path has a single branch.

// a + b as an exact pair (TwoSum)
__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e) {
  s = fa(a, b);
  const float bb = fs(s, a);
  e = fa(fs(a, fs(s, bb)), fs(b, bb));
}

// round(hi + lo), hi + lo >= 0, if no double rounding can tip it, else NaN
__device__ __forceinline__ float settle(float hi, float lo) {
  const float f = fa(hi, lo);
  const unsigned fb = __float_as_uint(f);
  const float dd = fa(fs(hi, f), lo);                           // (hi + lo) - f
  const float half = fm(fs(__uint_as_float(fb + 1), f), 0.5f);  // half ulp above f
  const bool ok = ((fb & 0x7FFFFFu) != 0) & (fs(half, fabsf(dd)) > fm(f, 3.637978807091713e-12f));
  return ok ? f : __int_as_float(0x7FC00000);
}

// 1 / x to about 23 bits, normal x
__device__ __forceinline__ float rcp_near(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
// x / y correctly rounded, if nothing here under- or overflows: what the compiler emits for a
// division behind its range check
__device__ __forceinline__ float div_mid(float x, float y) {
  float r = rcp_near(y);
  r = __fmaf_rn(r, __fmaf_rn(r, -y, 1.0f), r);
  float q = fm(x, r);
  q = __fmaf_rn(__fmaf_rn(q, -y, x), r, q);
  return __fmaf_rn(__fmaf_rn(q, -y, x), r, q);
}

// ---- float_vif ------------------------------------------------------------------

__device__ __forceinline__ float log2_approx(float x, const VArgs& a) {
  const unsigned u = __float_as_uint(x);
  const float base = (float)((int)((u & 0x7F800000u) >> 23) - 127);
  const float t = fs(__uint_as_float((u & 0x007FFFFFu) | 0x3F800000u), 1.0f);
  float var = a.poly[0];  // 0 * t + poly[0]
#pragma unroll
  for (int i = 1; i < 9; i++) var = fa(fm(var, t), a.poly[i]);
  return fa(base, var);
}

// (float)(1.0 + (double)p / ((double)sv + 2.0)), p >= 0, sv > 0, or NaN
__device__ __forceinline__ float one_plus_ratio(float p, float sv) {
  float dh, dl, vh, e;
  two_sum(sv, 2.0f, dh, dl);
  const float r = rcp_near(dh);
  float q = fm(p, r);
  q = __fmaf_rn(__fmaf_rn(-q, dh, p), r, q);
  // the remainder of a quotient this close is exact
  const float ql = fm(fs(__fmaf_rn(-q, dh, p), fm(q, dl)), r);
  two_sum(1.0f, q, vh, e);
  const float f = settle(vh, fa(e, ql));
  return p == 0.0f ? 1.0f : f;
}

// vif_statistic_s's two arguments to log2f, as written, from the variances and the covariance
__device__ __noinline__ float2 vif_ratios(float s1, float s2, float s12, float eps, float egl,
                                          double nsq) {
  float g = __fdiv_rn(s12, fa(s1, eps));
  const float sv = cmax(fs(s2, fm(g, s12)), eps);
  g = s2 < eps || g < 0.0f ? 0.0f : cmin(g, egl);
  const double p = (double)fm(fm(g, g), s1);
  return make_float2(__double2float_rn(__dadd_rn(1.0, __ddiv_rn(p, __dadd_rn((double)sv, nsq)))),
                     __double2float_rn(__dadd_rn(1.0, __ddiv_rn((double)s1, nsq))));
}

// vif_statistic_s for two pixels, columns c[] of row r of the five moments m: the arithmetic is
// one long dependency chain, and a second one gives the warp something to issue meanwhile.
//
// libvmaf zeroes g (and sets sv) where sigma1_sq or sigma2_sq is below eps and where g < 0.  Below
// eps, sigma1_sq is also below sigma_nsq, which overrides both results; and with g = 0 the
// numerator is log2(1 + 0 / (sv + nsq)) whatever sv is.  So only g needs those rules.
__device__ __forceinline__ void vif_stat(const Tile* m, int r, const int* c, const VArgs& a,
                                         float* num, float* den) {
  float s1[2], s2[2], s12[2], na[2], da[2];
  bool low[2], rare[2];
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const float mu1 = m[0][r][c[k]], mu2 = m[1][r][c[k]];
    s1[k] = fmaxf(fs(m[2][r][c[k]], fm(mu1, mu1)), 0.0f);
    s2[k] = fmaxf(fs(m[3][r][c[k]], fm(mu2, mu2)), 0.0f);
    s12[k] = fs(m[4][r][c[k]], fm(mu1, mu2));
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    low[k] = s1[k] < a.nsq_f;  // a double comparison, exact for float s1
    float g = div_mid(s12[k], fa(s1[k], a.vif_eps));
    const float sv = fmaxf(fs(s2[k], fm(g, s12[k])), a.vif_eps);
    g = (s2[k] < a.vif_eps) | (g < 0.0f) ? 0.0f : fminf(g, a.vif_egl_f);
    na[k] = one_plus_ratio(fm(fm(g, g), s1[k]), sv);
    // (float)(1.0 + (double)s1 / 2): the division is exact and so is the double sum, which leaves
    // one rounding
    da[k] = fa(1.0f, fm(s1[k], 0.5f));
    // a near-tie, or values outside the ranges these lines are exact for
    const float v = fabsf(s12[k]);
    rare[k] = !low[k] & (isnan(na[k]) | (a.nsq_f != 2.0f) | (fmaxf(fmaxf(s1[k], s2[k]), v) > 1e8f) |
                         ((v < 1e-20f) & (v > 0.0f)));
  }
  if (rare[0] | rare[1]) {
#pragma unroll
    for (int k = 0; k < 2; k++) {
      const float2 v = vif_ratios(s1[k], s2[k], s12[k], a.vif_eps, a.vif_egl_f, a.nsq);
      na[k] = rare[k] ? v.x : na[k];
      da[k] = rare[k] ? v.y : da[k];
    }
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const float n = log2_approx(na[k], a), d = log2_approx(da[k], a);
    num[k] = low[k] ? fs(1.0f, fm(s2[k], a.smi)) : s12[k] < 0.0f ? 0.0f : n;
    den[k] = low[k] ? 1.0f : d;
  }
}

// ---- float_adm ------------------------------------------------------------------

// the host CPU's rcpss, from its table (see fav_cpu_rcp_table)
__device__ __forceinline__ float rcp_host(float x, const uint32_t* tab, int bits) {
  const unsigned u = __float_as_uint(x);
  const unsigned s = u & 0x80000000u, E = (u >> 23) & 255u, m = u & 0x7FFFFFu;
  if (E == 0) return __uint_as_float(s | 0x7F800000u);
  if (E == 255) return m ? x : __uint_as_float(s);
  const unsigned r = __ldg(tab + (m >> (23 - bits)));
  const int er = (int)((r >> 23) & 255u) - ((int)E - 127);
  return __uint_as_float(er <= 0 ? s : (s | ((unsigned)er << 23) | (r & 0x7FFFFFu)));
}

// The table of Intel's CPUs: 1 / (the middle of the 2^-11 wide interval of x), rounded to 13 bits.
// Computing that is cheaper than 32 lanes loading from 32 places.  One Newton step from any start
// within 2^-23 gives every entry but the last, whose float is a tie (checked for all 2048).
constexpr int kIntelRcp = 64;  // as rcp_bits

// libvmaf's DIVS for three pairs: n * rcp_s(d), one Newton step on the estimate
__device__ __forceinline__ void divs3(const float* n, const float* d, const uint32_t* tab, int bits,
                                      float* q) {
  if (bits > 0) {
    unsigned u[3], r[3];
#pragma unroll
    for (int b = 0; b < 3; b++) u[b] = __float_as_uint(d[b]);
    if (bits == kIntelRcp) {
#pragma unroll
      for (int b = 0; b < 3; b++) {
        const unsigned m = u[b] & 0x7FF000u;
        const float mid = __uint_as_float(m | 0x3F800800u);
        float q = rcp_near(mid);
        q = __fmaf_rn(__fmaf_rn(-mid, q, 1.0f), q, q);
        r[b] = m == 0x7FF000u ? 0x3F000800u : __float_as_uint(fs(fa(q, 1536.0f), 1536.0f));
      }
    } else {
#pragma unroll
      for (int b = 0; b < 3; b++) r[b] = __ldg(tab + ((u[b] & 0x7FFFFFu) >> (23 - bits)));
    }
    float xi[3];
    bool plain = true;
#pragma unroll
    for (int b = 0; b < 3; b++) {
      // the table is for [1, 2): shift the exponent, take over the sign
      xi[b] = __uint_as_float((r[b] + 0x3F800000u - (u[b] & 0x7F800000u)) | (u[b] & 0x80000000u));
      plain &= ((u[b] >> 23) & 255u) - 1u < 250u;
    }
    if (!plain) {
#pragma unroll
      for (int b = 0; b < 3; b++) xi[b] = rcp_host(d[b], tab, bits == kIntelRcp ? 11 : bits);
    }
#pragma unroll
    for (int b = 0; b < 3; b++)
      q[b] = fm(n[b], fa(xi[b], fm(xi[b], fs(1.0f, fm(d[b], xi[b])))));
    return;
  }
#pragma unroll
  for (int b = 0; b < 3; b++) q[b] = __fdiv_rn(n[b], d[b]);
}

// (float)(c * (double)x) for x >= 0, c a double: hi/lo are c split in floats; or NaN
__device__ __forceinline__ float mul_dconst(float x, float chi, float clo) {
  const float ph = fm(x, chi);
  const float f = settle(ph, fa(__fmaf_rn(x, chi, -ph), fm(x, clo)));
  return x == 0.0f ? 0.0f : f;
}

// (float)((double)s + c * (double)x) for s, x >= 0, or NaN
__device__ __forceinline__ float add_mul_dconst(float s, float x, float chi, float clo) {
  const float ph = fm(x, chi);
  const float pl = fa(__fmaf_rn(x, chi, -ph), fm(x, clo));
  float vh, e;
  two_sum(s, ph, vh, e);
  const float f = settle(vh, fa(e, pl));
  return x == 0.0f ? s : f;
}

// adm_decouple_s: the restored component, gain-limited where the angles agree
__device__ __forceinline__ float restore(float k, float o, float t, bool flag, double egl,
                                         float egl_f) {
  float rst = fm(__saturatef(k), o);
  if (egl_f >= 1.0f) {
    // egl * rst is exact in double, so rounding it to float first and comparing in float picks
    // the same value
    const float v = fm(rst, egl_f);
    const float lim = rst > 0.0f ? fminf(v, t) : fmaxf(v, t);
    return flag && rst != 0.0f ? lim : rst;
  }
  if (flag && rst > 0.0f) {
    const double p = __dmul_rn((double)rst, egl);
    rst = (float)(p < (double)t ? p : (double)t);
  }
  if (flag && rst < 0.0f) {
    const double p = __dmul_rn((double)rst, egl);
    rst = (float)(p > (double)t ? p : (double)t);
  }
  return rst;
}

// ---- samples ----------------------------------------------------------------

// a plane of n frames: raw code values (libvmaf's picture_copy turns them into
// (float)code / div - 128; div is a power of two) or float units
struct In {
  const void* p;
  int64_t fs;  // frame stride in elements
  int rs;      // row stride in bytes
  float mul;   // 1 / div, or a float sample's factor
  float add;   // to float samples: -128, or -0 if they are in units
  int sgn;     // 0x8000 when a 16-bit code is signed
};

constexpr int kU8 = 0, kI16 = 1, kF32 = 2, kUnits = 3;  // kUnits: float, as the kernels store it
template <int DT> struct Elem { typedef uint8_t T; };
template <> struct Elem<kI16> { typedef uint16_t T; };
template <> struct Elem<kF32> { typedef float T; };
template <> struct Elem<kUnits> { typedef float T; };

// address of column x of frame f, row 0
template <int DT>
__device__ __forceinline__ const char* column(const In& in, int f, int x) {
  return (const char*)((const typename Elem<DT>::T*)in.p + (int64_t)f * in.fs + x);
}
template <int DT>
__device__ __forceinline__ typename Elem<DT>::T fetch(const In& in, const char* col, int y) {
  return __ldg((const typename Elem<DT>::T*)(col + (int64_t)y * in.rs));
}
template <int DT>
__device__ __forceinline__ float units(const In& in, typename Elem<DT>::T v) {
  if (DT == kUnits) return (float)v;
  if (DT == kF32) return fa(fm((float)v, in.mul), in.add);
  if (DT == kU8) return fa((float)(int)v, -128.0f);
  return fa(fm((float)(((int)v ^ in.sgn) - in.sgn), in.mul), -128.0f);
}

// ---- filters ----------------------------------------------------------------
//
// The vertical passes ask for all their samples before they use the first: a load that misses
// takes hundreds of cycles, and one wait per tile is cheap where one per row is not.
//
// libvmaf starts every sum at 0.0f.  0.0f + x differs from x only for x = -0, and the sign of a
// zero is gone at the next 0.0f + ...; so only the horizontal passes whose results leave the
// kernel start at zero explicitly.

// vertical, `kN` output rows; rows[i]: the source row of tap position i.  KIND 0: the samples of
// a, 1: their squares, 2: a * b
template <int FW, int KIND, int DT>
__device__ __forceinline__ void fir_down(const In& ia, const char* a, const In& ib, const char* b,
                                         const int* rows, const float* tap, Tile& out, int t) {
  constexpr int R = FW / 2, NR = kN + 2 * R;
  // two planes take two rounds; the other warps have brought the second one's lines by then
  constexpr int B = KIND == 2 ? (NR + 1) / 2 : NR;
  float acc[kN];
  typename Elem<DT>::T sa[B], sb[B];
#pragma unroll
  for (int i = 0; i < NR; i++) {
    if (i % B == 0) {
#pragma unroll
      for (int k = 0; k < B; k++) {
        if (i + k >= NR) continue;
        const int y = rows[i + k];
        sa[k] = fetch<DT>(ia, a, y);
        if (KIND == 2) sb[k] = fetch<DT>(ib, b, y);
      }
    }
    float v = units<DT>(ia, sa[i % B]);
    if (KIND == 1) v = fm(v, v);
    if (KIND == 2) v = fm(v, units<DT>(ib, sb[i % B]));
    float p[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) p[k] = fm(tap[k], v);
#pragma unroll
    for (int k = 0; k < FW; k++) {
      const int r = i - k;
      if (r < 0 || r >= kN) continue;
      const float q = p[k <= R ? k : FW - 1 - k];  // the filters are symmetric
      acc[r] = k ? fa(acc[r], q) : q;
      if (k == FW - 1) out[r][t] = acc[r];
    }
  }
}

// horizontal, in place: the value for column c is written at column c + 2R of the walk.
// s[k]: the sum that has k taps
template <int FW, bool ZERO>
__device__ __forceinline__ void fir_right(float* s, const float* tap, Tile& x, int t) {
  constexpr int R = FW / 2;
#pragma unroll 4
  for (int c = 0; c < kN; c++) {
    const float v = x[t][c];
    float p[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) p[k] = fm(tap[k], v);
    x[t][c] = fa(s[FW - 1], p[0]);
#pragma unroll
    for (int k = FW - 2; k >= 1; k--) s[k + 1] = fa(s[k], p[k <= R ? k : FW - 1 - k]);
    s[1] = ZERO ? fa(0.0f, p[0]) : p[0];
  }
}

// both passes at every second row and column (vif_dec2_s after the filter): 16 output rows into
// out[r0 ..], rows[0]: the first output row's first tap
template <int FW, int DT>
__device__ __forceinline__ void fir_down2(const In& in, const char* col, const int* rows,
                                          const float* tap, Tile& out, int r0, int t) {
  constexpr int R = FW / 2;
  float acc[kN / 2];
  typename Elem<DT>::T sa[kN - 1 + 2 * R];
#pragma unroll
  for (int i = 0; i < kN - 1 + 2 * R; i++) sa[i] = fetch<DT>(in, col, rows[i]);
#pragma unroll
  for (int i = 0; i < kN - 1 + 2 * R; i++) {
    const float v = units<DT>(in, sa[i]);
    float p[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) p[k] = fm(tap[k], v);
#pragma unroll
    for (int k = i & 1; k < FW; k += 2) {
      const int r = (i - k) / 2;
      if (i < k || r >= kN / 2) continue;
      const float q = p[k <= R ? k : FW - 1 - k];
      acc[r] = k ? fa(acc[r], q) : q;
      if (k == FW - 1) out[r0 + r][t] = acc[r];
    }
  }
}
// ... the pair of columns g gives output column g - R at x[t][g % 16].  s[m]: 2m taps
template <int FW>
__device__ __forceinline__ void fir_right2(float* s, const float* tap, Tile& x, int t) {
  constexpr int R = FW / 2;
#pragma unroll 4
  for (int g = 0; g < kN / 2; g++) {
    const float v0 = x[t][2 * g], v1 = x[t][2 * g + 1];
    float p0[R + 1], p1[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) {
      p0[k] = fm(tap[k], v0);
      p1[k] = fm(tap[k], v1);
    }
    x[t][g] = fa(s[R], p0[0]);
#pragma unroll
    for (int m = R - 1; m >= 0; m--) {
      const int k = 2 * m;
      const float q0 = p0[k <= R ? k : FW - 1 - k], q1 = p1[k + 1 <= R ? k + 1 : FW - 2 - k];
      s[m + 1] = fa(fa(m ? s[m] : 0.0f, q0), q1);
    }
  }
}

// a row's running sum: float32 as libvmaf, or double
struct Sum {
  float f;
  double d;
  __device__ __forceinline__ void clear() {
    f = 0.0f;
    d = 0.0;
  }
  __device__ __forceinline__ double value(bool exact) const { return exact ? (double)f : d; }
};
// adds x[t][at * STEP + from], at in [lo, hi)
template <int STEP>
__device__ __forceinline__ void add_row(Sum& s, const float* x, int lo, int hi, bool exact) {
  if (exact) {
    float f = s.f;
    int c = lo;
    // read ahead: an addition every few cycles, not one per shared memory round trip
    for (; c + 16 <= hi; c += 16) {
      float v[16];
#pragma unroll
      for (int k = 0; k < 16; k++) v[k] = x[(c + k) * STEP];
#pragma unroll
      for (int k = 0; k < 16; k++) f = fa(f, v[k]);
    }
    for (; c < hi; c++) f = fa(f, x[c * STEP]);
    s.f = f;
  } else {
    double d = s.d;
    for (int c = lo; c < hi; c++) d = __dadd_rn(d, (double)x[c * STEP]);
    s.d = d;
  }
}

// Few frames or a small scale give too few bands to fill the GPU.  A band's walk is then cut into
// `segs` pieces, a block each.  A piece repeats the tile before its first to have the filters'
// state, and leaves its terms in `terms` for sum_kernel instead of adding them:
// (map, frame, band, column, 32 rows), so a warp writes and reads whole cache lines
struct Split {
  int segs;
  float* terms;
};
// the tiles [first, last) of piece s, less the repeated one
__device__ __forceinline__ void piece(int tiles, int segs, int s, int& first, int& last) {
  first = s * tiles / segs;
  last = (s + 1) * tiles / segs;
}

// ---- float_vif ----------------------------------------------------------------

// One scale; grid: bands of rows, frames (* pieces).  The row sums of the VIF
// statistic (rows: num (n, h), then den) and the next scale's images, down (2n, h/2, w/2).
// FD = 0: the last scale.  Warps 0..4: the filtered x, y, x^2, y^2, xy; warp 5: the sums and
// the decimation.
template <int FW, int FD, int DT>
__global__ void __launch_bounds__(192) vif_kernel(const In xr, const In yr, int h, int w,
                                                 const VArgs a, const Split sp, float* down,
                                                 double* rows, int n, bool exact) {
  constexpr int R = FW / 2, RD = FD / 2;
  __shared__ Tile mom[5], term[2];
  __shared__ int ry[kN + 2 * R];
  const int f = blockIdx.y / sp.segs, y0 = blockIdx.x * kN;
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  // static indices: the taps stay constant operands
  const float* tap = a.vf[FW == 17 ? 0 : FW == 9 ? 1 : FW == 5 ? 2 : 3];
  const float* tapd = a.vf[FD == 9 ? 1 : FD == 5 ? 2 : 3];
  const int nr = min(kN, h - y0);
  const int oh = h >> 1, ow = w >> 1;
  for (int i = threadIdx.x; i < kN + 2 * R; i += 192) ry[i] = mir_vif(y0 - R + i, h);
  float st[FW], sd[RD + 1];
#pragma unroll
  for (int k = 0; k < FW; k++) st[k] = 0.0f;
#pragma unroll
  for (int k = 0; k <= RD; k++) sd[k] = 0.0f;
  Sum num, den;
  num.clear();
  den.clear();
  __syncthreads();
  int first, tiles;
  piece((w + 2 * R + kN - 1) / kN, sp.segs, blockIdx.y % sp.segs, first, tiles);
  float* const out = sp.terms ? sp.terms + ((size_t)f * gridDim.x + blockIdx.x) * w * kN : nullptr;
  const size_t map = (size_t)n * gridDim.x * w * kN;
  for (int u = max(first - 1, 0); u <= tiles; u++) {
    const int q0 = u * kN;
    if (role < 5) {
      if (u == tiles) return;
      const int x = mir_vif(q0 + t - R, w);
      const char* cx = column<DT>(xr, f, x);
      const char* cy = column<DT>(yr, f, x);
      Tile& m = mom[role];
      if (role < 2)
        fir_down<FW, 0, DT>(xr, role ? cy : cx, xr, cy, ry, tap, m, t);
      else if (role < 4)
        fir_down<FW, 1, DT>(xr, role & 1 ? cy : cx, xr, cy, ry, tap, m, t);
      else
        fir_down<FW, 2, DT>(xr, cx, yr, cy, ry, tap, m, t);
      __syncwarp();
      fir_right<FW, false>(st, tap, m, t);
    } else {
      if (u > 0 && !out) {
        // terms of tile u - 1: column c holds image column q0 - 32 + c - 2R
        const int lo = max(0, 2 * R + kN - q0), hi = min(kN, w + 2 * R + kN - q0);
        add_row<1>(num, term[0][t], lo, hi, exact);
        add_row<1>(den, term[1][t], lo, hi, exact);
        __syncwarp();
      }
      if (u == tiles) break;
      if (FD) {
        const int x = mir_vif(q0 + t - RD, w);
        fir_down2<FD ? FD : 1, DT>(xr, column<DT>(xr, f, x), ry + R - RD, tapd, term[0], 0, t);
        fir_down2<FD ? FD : 1, DT>(yr, column<DT>(yr, f, x), ry + R - RD, tapd, term[0], kN / 2, t);
        __syncwarp();
        fir_right2<FD ? FD : 1>(sd, tapd, term[0], t);
        __syncwarp();
        const int j = q0 / 2 + (t & 15) - RD;
        if (j >= 0 && j < ow && u >= first) {
#pragma unroll 4
          for (int k = 0; k < kN / 2; k++) {
            const int r = 2 * k + (t >> 4), i = y0 / 2 + (r & 15);
            if (i < oh) down[((size_t)(2 * f + (r >> 4)) * oh + i) * ow + j] = term[0][r][t & 15];
          }
        }
      }
    }
    __syncthreads();
    for (int c0 = role; c0 < kN && u >= first; c0 += 12) {
      const int c[2] = {c0, min(c0 + 6, kN)};  // column kN: padding
      float nu[2], de[2];
      vif_stat(mom, t, c, a, nu, de);
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int x = q0 + c[k] - 2 * R;
        if (!out) {
          term[0][t][c[k]] = nu[k];
          term[1][t][c[k]] = de[k];
        } else if (t < nr && x >= 0 && x < w && c[k] < kN) {
          out[(size_t)x * kN + t] = nu[k];
          out[(size_t)x * kN + t + map] = de[k];
        }
      }
    }
    __syncthreads();
  }
  if (t < nr && !out) {
    rows[(size_t)f * h + y0 + t] = num.value(exact);
    rows[(size_t)(n + f) * h + y0 + t] = den.value(exact);
  }
}

// ---- float_motion ---------------------------------------------------------------

// Row sums of |blur(frame f) - blur(frame f - 1)|; frame 0 against `prev`, a blurred frame, if
// there is one.  Both blurs are made on the spot, one per warp: keeping n blurred frames costs
// more than the second filter pass.  last: the blurred last frame.
template <int DT>
__global__ void __launch_bounds__(64) motion_kernel(const In xr, int h, int w, const VArgs a,
                                                   const Split sp, const float* prev, float* last,
                                                   double* rows, bool exact) {
  constexpr int R = 2;
  __shared__ Tile blur[2];
  __shared__ int ry[kN + 2 * R];
  const int f = blockIdx.y / sp.segs, y0 = blockIdx.x * kN;
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  const int nr = min(kN, h - y0);
  const bool sad = f > 0 || prev, keep = last && f == (int)gridDim.y / sp.segs - 1;
  if (!sad && !keep) return;
  for (int i = threadIdx.x; i < kN + 2 * R; i += 64) ry[i] = mir_vif(y0 - R + i, h);
  float st[5];
#pragma unroll
  for (int k = 0; k < 5; k++) st[k] = 0.0f;
  Sum sum;
  sum.clear();
  __syncthreads();
  int first, tiles;
  piece((w + 2 * R + kN - 1) / kN, sp.segs, blockIdx.y % sp.segs, first, tiles);
  float* const out = sp.terms ? sp.terms + ((size_t)f * gridDim.x + blockIdx.x) * w * kN : nullptr;
  for (int u = max(first - 1, 0); u < tiles; u++) {
    const int q0 = u * kN, x = q0 + t - 2 * R;
    if (role == 0 || f > 0) {
      const char* col = column<DT>(xr, f - role, mir_vif(q0 + t - R, w));
      fir_down<5, 0, DT>(xr, col, xr, col, ry, a.mf, blur[role], t);
      __syncwarp();
      fir_right<5, true>(st, a.mf, blur[role], t);
      __syncwarp();
      if (role == 0 && keep && x >= 0 && x < w && u >= first)
        for (int r = 0; r < nr; r++) last[(size_t)(y0 + r) * w + x] = blur[0][r][t];
    } else if (prev && x >= 0 && x < w) {
      for (int r = 0; r < nr; r++) blur[1][r][t] = __ldg(prev + (size_t)(y0 + r) * w + x);
    }
    __syncthreads();
    if (role == 0 && sad && u >= first) {
      const int lo = max(0, 2 * R - q0), hi = min(kN, w + 2 * R - q0);
      if (out) {
        if (t < nr) {
          for (int c = lo; c < hi; c++)
            out[(size_t)(q0 + c - 2 * R) * kN + t] = fabsf(fs(blur[0][t][c], blur[1][t][c]));
        }
      } else if (exact) {
        for (int c = lo; c < hi; c++) sum.f = fa(sum.f, fabsf(fs(blur[0][t][c], blur[1][t][c])));
      } else {
        for (int c = lo; c < hi; c++)
          sum.d = __dadd_rn(sum.d, (double)fabsf(fs(blur[0][t][c], blur[1][t][c])));
      }
    }
    __syncthreads();
  }
  if (role == 0 && t < nr && !out) rows[(size_t)f * h + y0 + t] = sum.value(exact);
}

// ---- float_adm --------------------------------------------------------------------

// One level: adm_dwt2_s of both images -> adm_decouple_s -> adm_csf_s -> adm_cm_s and
// adm_csf_den_scale_s, row sums of the region's cube terms -> rows (6, n, rh); band a of both
// images -> low (2n, hb, wb) unless null.
//
// A block computes 32 band rows and sums the inner 30 (adm_cm_s looks one row up and down); per
// step it takes 32 input columns to 16 band columns, one column behind for the dwt and one more
// for adm_cm_s.  Warp z * 2 + g filters image z vertically with the low (g = 0) or high taps.
constexpr int kInner = kN - 2, kHalf = kN / 2;

// ADM_CM_THRESH_S_I_J over the three bands: v, the neighbours in order; c, |csf| at the centre.
// All are >= 0, so the starts at 0.0f change nothing.  WIDE: in double, as written in libvmaf;
// else NaN where the shortcut cannot decide a rounding
template <bool WIDE>
__device__ __forceinline__ float threshold(const float (*v)[8], const float* c) {
  float thr = 0.0f;
#pragma unroll
  for (int b = 0; b < 3; b++) {
    float s = fa(fa(fa(v[b][0], v[b][1]), v[b][2]), v[b][3]);
    if (WIDE)
      s = __double2float_rn(__dadd_rn((double)s, __dmul_rn(kOneBy15, (double)c[b])));
    else
      s = add_mul_dconst(s, c[b], kOneBy15Hi, kOneBy15Lo);
    s = fa(fa(fa(fa(s, v[b][4]), v[b][5]), v[b][6]), v[b][7]);
    thr = b ? fa(thr, s) : s;
  }
  return thr;
}

template <int DT>
__global__ void __launch_bounds__(256) adm_kernel(const In xr, const In yr, int h, int w, int hb,
                                                 int wb, int top, int left, int level,
                                                 const VArgs a, const Split sp,
                                                 const uint32_t* tab, float* low,
                                                 double* rows, int n, bool exact) {
  __shared__ Tile band[4];                    // vertical pass, then (a, v), (h, d) interleaved
  __shared__ float flt[3][kN][kHalf + 3];     // |csf| / 30, two columns carried over
  __shared__ float mid[6][kN][kHalf + 1];     // |csf| and |restored| of the centre, one carried
  __shared__ int ry[2 * kN + 2];
  const int f = blockIdx.y / sp.segs, y0 = blockIdx.x * kInner - 1;  // band row of tile row 0
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  const int rh = hb - 2 * top, right = wb - left;
  const float rf[3] = {a.rf[level][0], a.rf[level][0], a.rf[level][1]};
  for (int i = threadIdx.x; i < 2 * kN + 2; i += 256) ry[i] = mir_dwt(2 * y0 - 1 + i, h);
  const In in = role & 2 ? yr : xr;
  float c[4];
#pragma unroll
  for (int k = 0; k < 4; k++) c[k] = role & 1 ? a.hi[k] : a.lo[k];
  float sl = 0.0f, sh = 0.0f;
  Sum s0, s1;
  s0.clear();
  s1.clear();
  __syncthreads();
  int first, steps;
  piece((wb + 2 + kHalf - 1) / kHalf, sp.segs, blockIdx.y % sp.segs, first, steps);
  const int rw = right - left;
  // terms of band column x: out + x * kN
  float* const out =
      sp.terms ? sp.terms + (((size_t)f * gridDim.x + blockIdx.x) * rw - left) * kN : nullptr;
  const size_t map = (size_t)n * gridDim.x * rw * kN;
  const bool inside = t >= 1 && t <= kInner && y0 + t >= top && y0 + t < hb - top;
  for (int u = max(first - 1, 0); u < steps; u++) {
    const int j0 = u * kHalf;
    if (role < 4) {
      Tile& b = band[role];
      const char* col = column<DT>(in, f, mir_dwt(2 * j0 - 1 + t, w));
      float acc[kN];
      typename Elem<DT>::T sa[2 * kN + 2];
#pragma unroll
      for (int i = 0; i < 2 * kN + 2; i++) sa[i] = fetch<DT>(in, col, ry[i]);
#pragma unroll
      for (int i = 0; i < 2 * kN + 2; i++) {
        const float v = units<DT>(in, sa[i]);
#pragma unroll
        for (int k = i & 1; k < 4; k += 2) {
          const int r = (i - k) / 2;
          if (i < k || r >= kN) continue;
          acc[r] = k ? fa(acc[r], fm(c[k], v)) : fm(c[k], v);
          if (k == 3) b[r][t] = acc[r];
        }
      }
      __syncwarp();
#pragma unroll 4
      for (int p = 0; p < kHalf; p++) {
        const float v0 = b[t][2 * p], v1 = b[t][2 * p + 1];
        b[t][2 * p] = fa(fa(sl, fm(a.lo[2], v0)), fm(a.lo[3], v1));
        b[t][2 * p + 1] = fa(fa(sh, fm(a.hi[2], v0)), fm(a.hi[3], v1));
        sl = fa(fa(0.0f, fm(a.lo[0], v0)), fm(a.lo[1], v1));
        sh = fa(fa(0.0f, fm(a.hi[0], v0)), fm(a.hi[1], v1));
      }
    }
    __syncthreads();
    // position p of the tiles now is band column j0 + p - 1.  Two columns per warp, side by side
    // (see vif_stat); columns outside the image are computed too, but never read
    const int r = t, cols[2] = {role, role + 8};
    {
      float o3[2][3], t3[2][3], ca[2][3], rs[2][3], fl[2][3], dn[2][3];
      bool tie = false;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int p = cols[k];
        o3[k][0] = band[1][r][2 * p];
        o3[k][1] = band[0][r][2 * p + 1];
        o3[k][2] = band[1][r][2 * p + 1];
        t3[k][0] = band[3][r][2 * p];
        t3[k][1] = band[2][r][2 * p + 1];
        t3[k][2] = band[3][r][2 * p + 1];
      }
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const float *o = o3[k], *d = t3[k];
        const float ot_dp = fa(fm(o[0], d[0]), fm(o[1], d[1]));
        const float o_mag = fa(fm(o[0], o[0]), fm(o[1], o[1]));
        const float t_mag = fa(fm(d[0], d[0]), fm(d[1], d[1]));
        const bool flag = (ot_dp >= 0.0f) && (fm(ot_dp, ot_dp) >= fm(fm(a.cos1, o_mag), t_mag));
        const float den[3] = {fa(o[0], a.adm_eps), fa(o[1], a.adm_eps), fa(o[2], a.adm_eps)};
        float q[3];
        divs3(d, den, tab, a.rcp_bits, q);
#pragma unroll
        for (int b = 0; b < 3; b++) {
          const float rst = restore(q[b], o[b], d[b], flag, a.adm_egl, a.adm_egl_f);
          ca[k][b] = fabsf(fm(rf[b], fs(d[b], rst)));
          rs[k][b] = fabsf(fm(rst, rf[b]));
          fl[k][b] = mul_dconst(ca[k][b], kOneBy30Hi, kOneBy30Lo);
          tie |= fl[k][b] != fl[k][b];
          const float dv = fabsf(fm(rf[b], o[b]));
          dn[k][b] = fm(fm(dv, dv), dv);
        }
      }
      if (tie) {
#pragma unroll
        for (int b = 0; b < 6; b++)
          fl[b / 3][b % 3] = __double2float_rn(__dmul_rn(kOneBy30, (double)ca[b / 3][b % 3]));
      }
      // the next level's input, before the tile is reused; lanes along the rows
      if (low && u >= first) {
        for (int i = role; i < kInner; i += 8) {
          const int l = i / 2 * 2 + 1 + (t >> 4), p = t & 15, y = y0 + l, x = j0 + p - 1;
          if (l > kInner || y >= hb || x < 0 || x >= wb) continue;
          low[((size_t)(2 * f + (i & 1)) * hb + y) * wb + x] = band[2 * (i & 1)][l][2 * p];
        }
      }
      __syncthreads();
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int p = cols[k], x = j0 + p - 1;
#pragma unroll
        for (int b = 0; b < 3; b++) {
          flt[b][r][2 + p] = fl[k][b];
          mid[b][r][1 + p] = ca[k][b];
          mid[3 + b][r][1 + p] = rs[k][b];
        }
        if (!out) {
          band[0][r][2 * p] = dn[k][0];
          band[0][r][2 * p + 1] = dn[k][1];
          band[1][r][2 * p] = dn[k][2];
        } else if (inside && x >= left && x < right && u >= first) {
#pragma unroll
          for (int b = 0; b < 3; b++) out[(ptrdiff_t)x * kN + r + (3 + b) * map] = dn[k][b];
        }
      }
    }
    __syncthreads();
    // the masking threshold and the numerator, at band column j0 + p - 2
    if (inside && u >= first) {
      const int y = y0 + r;
      // ADM_CM_THRESH_S_*: -1 -> 1, n -> n - 1
      const int ru = y == 0 ? r + 1 : r - 1, rd = y == hb - 1 ? r : r + 1;
      float v[2][3][8], ce[2][3], xr[2][3], thr[2];
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int p = cols[k], x = j0 + p - 2;
        const int cl = x == 0 ? p + 2 : p, cr = x == wb - 1 ? p + 1 : p + 2;
#pragma unroll
        for (int b = 0; b < 3; b++) {
          v[k][b][0] = flt[b][ru][cl];
          v[k][b][1] = flt[b][ru][p + 1];
          v[k][b][2] = flt[b][ru][cr];
          v[k][b][3] = flt[b][r][cl];
          v[k][b][4] = flt[b][r][cr];
          v[k][b][5] = flt[b][rd][cl];
          v[k][b][6] = flt[b][rd][p + 1];
          v[k][b][7] = flt[b][rd][cr];
          ce[k][b] = mid[b][r][p];
          xr[k][b] = mid[3 + b][r][p];
        }
      }
#pragma unroll
      for (int k = 0; k < 2; k++) thr[k] = threshold<false>(v[k], ce[k]);
      if (thr[0] != thr[0] || thr[1] != thr[1]) {
#pragma unroll
        for (int k = 0; k < 2; k++) thr[k] = threshold<true>(v[k], ce[k]);
      }
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int p = cols[k], x = j0 + p - 2;
        float nu[3];
#pragma unroll
        for (int b = 0; b < 3; b++) {
          const float e = fs(xr[k][b], thr[k]), g = e < 0.0f ? 0.0f : e;
          nu[b] = fm(fm(g, g), g);
        }
        if (!out) {
          band[2][r][2 * p] = nu[0];
          band[2][r][2 * p + 1] = nu[1];
          band[3][r][2 * p] = nu[2];
        } else if (x >= left && x < right) {
#pragma unroll
          for (int b = 0; b < 3; b++) out[(ptrdiff_t)x * kN + r + b * map] = nu[b];
        }
      }
    }
    __syncthreads();
    // every warp reads only the tile it is the next to overwrite: no barrier after this
    if (!out && role < 4) {
      const int off = role < 2 ? 1 : 2;
      const int lo = max(0, left + off - j0), hi = min(kHalf, right + off - j0);
      add_row<2>(s0, band[role][t], lo, hi, exact);
      if (!(role & 1)) add_row<2>(s1, band[role][t] + 1, lo, hi, exact);
    }
    if (role == 4) {
#pragma unroll
      for (int b = 0; b < 3; b++) {
        flt[b][t][0] = flt[b][t][kHalf];
        flt[b][t][1] = flt[b][t][kHalf + 1];
        mid[b][t][0] = mid[b][t][kHalf];
        mid[3 + b][t][0] = mid[3 + b][t][kHalf];
      }
    }
    __syncwarp();
  }
  if (!inside || out || role > 3) return;
  // den h, v, d are sums 3..5, num h, v, d sums 0..2
  const int k = role == 0 ? 3 : role == 1 ? 5 : role == 2 ? 0 : 2;
  double* o = rows + (size_t)f * rh + (y0 + t - top);
  o[(size_t)k * n * rh] = s0.value(exact);
  if (!(role & 1)) o[(size_t)(k + 1) * n * rh] = s1.value(exact);
}

// ---- the sums -------------------------------------------------------------------------

// The row sums of `terms` (see Split), w columns; grid: bands, maps * frames.  Lane r of band b
// is row b * step + r - lead, wanted in [0, nrows).  Warps 0..3 bring the next 128 columns while
// warp 4 adds the last ones.
__global__ void __launch_bounds__(160) sum_kernel(const float* terms, int w, int step, int lead,
                                                 int lo, int hi, int nrows, double* rows,
                                                 bool exact) {
  constexpr int kC = 4 * kN;
  __shared__ float buf[2][kC][kN];
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  const float* p = terms + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * w * kN + t;
  Sum s;
  s.clear();
  for (int x = 0, k = 0; x < w + kC; x += kC, k ^= 1) {
    if (role < 4) {
      const int x0 = x + role * kN;
      float v[kN];
#pragma unroll
      for (int c = 0; c < kN; c++) v[c] = x0 + c < w ? __ldg(p + (size_t)(x0 + c) * kN) : 0.0f;
#pragma unroll
      for (int c = 0; c < kN; c++) buf[k][role * kN + c][t] = v[c];
    } else if (x) {
      add_row<kN>(s, &buf[k ^ 1][0][t], 0, min(kC, w + kC - x), exact);
    }
    __syncthreads();
  }
  const int y = blockIdx.x * step + t - lead;
  if (role == 4 && t >= lo && t <= hi && y >= 0 && y < nrows)
    rows[(size_t)blockIdx.y * nrows + y] = s.value(exact);
}

// Per (group, map, frame): the frame's row sums added top to bottom.  The row sums of group g are
// at rows + base, laid out (M, n, nrows); the result goes to out[f * kOut + m + off],
// 0 for frames < skip.  One launch for every feature of the call.
struct FinGroup {
  int64_t base;
  double* out;
  int M, nrows, off, skip;
};
constexpr int kMaxGroups = 9;
constexpr int kOut = 33;  // results per frame: 8 of VIF, 24 of ADM, the SAD
struct FinArgs {
  FinGroup g[kMaxGroups];
  int ng, n;
};

__device__ __forceinline__ void add_all(Sum& s, const float* v, int n) {
  add_row<1>(s, v, 0, n, true);
}
__device__ __forceinline__ void add_all(Sum& s, const double* v, int n) {
  for (int c = 0; c < n; c++) s.d = __dadd_rn(s.d, v[c]);
}

template <bool EXACT> struct Acc { typedef double T; };
template <> struct Acc<true> { typedef float T; };

template <bool EXACT>
__global__ void __launch_bounds__(256) final_kernel(const double* rows, const FinArgs A) {
  constexpr int kB = 256;
  // converted by the warps that load: a conversion costs a warp as much as a lane
  __shared__ typename Acc<EXACT>::T v[2][kB];
  int i = blockIdx.x, g = 0;
  while (i >= A.g[g].M * A.n) i -= A.g[g++].M * A.n;
  const FinGroup& G = A.g[g];
  const int m = i / A.n, f = i - m * A.n, t = threadIdx.x;
  const double* r = rows + G.base + ((size_t)m * A.n + f) * G.nrows;
  Sum s;
  s.clear();
  if (f >= G.skip) {
    for (int q = 0, k = 0; q < G.nrows + kB; q += kB, k ^= 1) {
      if (q + t < G.nrows) v[k][t] = (typename Acc<EXACT>::T)__ldg(r + q + t);
      if (t == 0 && q) add_all(s, v[k ^ 1], min(kB, G.nrows + kB - q));
      __syncthreads();
    }
  }
  if (t == 0) G.out[(size_t)f * kOut + m + G.off] = s.value(EXACT);
}

// ---- driver -----------------------------------------------------------------

inline int adm_border(int n) { return (int)(n * 0.1 - 0.5); }

inline size_t al(size_t b) { return (b + 255) & ~(size_t)255; }

// Pieces per band (see Split).  A launch takes as long as its fullest SM: that many blocks, but at
// least `busy` (fewer do not keep the SM's schedulers busy), times the tiles one block walks, plus
// for split sums the repeated tile and sum_kernel (fitted to timings on a GA102).  room: the
// blocks an SM holds without starving its L1 cache
inline int pieces(int blocks, int tiles, int sms, int maps, int room, double busy) {
  int best = 1;
  double least = 1e30;
  for (int s = 1; s <= std::max(1, tiles / 3); s++) {
    const int load = (blocks * s + sms - 1) / sms;
    if (s > 1 && load > room) break;
    const double extra = s > 1 ? 2.0 + blocks * maps / 40.0 : 0.0;
    const double walk = tiles / (double)s + (s > 1 ? 1.5 : 0.0);
    const double t = walk * std::max((double)load, busy) + extra;
    if (t < 0.97 * least) {
      least = t;
      best = s;
    }
  }
  return best;
}

// A stream of the library's own beside the caller's, and the events that tie the two together
struct Side {
  cudaStream_t st;
  cudaEvent_t fork, join;
};
// Kept from call to call, per device.  A call owns the one it takes until it has queued its work;
// what a later call puts on the same stream merely comes after it.
struct Sides {
  std::mutex mu;
  std::map<int, std::vector<Side>> idle;
};
inline Sides& sides() {
  static Sides* s = new Sides;  // never destroyed: the CUDA runtime may be gone by then
  return *s;
}

// False, and no side stream, when `st` is being captured into a graph (a stream shared with other
// threads must not end up in it) or when there is none to be had
inline bool take_side(cudaStream_t st, int& dev, Side& out) {
  cudaStreamCaptureStatus cap;
  if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone ||
      cudaGetDevice(&dev) != cudaSuccess)
    return false;
  {
    std::lock_guard<std::mutex> g(sides().mu);
    std::vector<Side>& idle = sides().idle[dev];
    if (!idle.empty()) {
      out = idle.back();
      idle.pop_back();
      return true;
    }
  }
  Side s{};
  // non-blocking: else it would take turns with the default stream
  if (cudaStreamCreateWithFlags(&s.st, cudaStreamNonBlocking) == cudaSuccess) {
    if (cudaEventCreateWithFlags(&s.fork, cudaEventDisableTiming) == cudaSuccess) {
      if (cudaEventCreateWithFlags(&s.join, cudaEventDisableTiming) == cudaSuccess) {
        out = s;
        return true;
      }
      cudaEventDestroy(s.fork);
    }
    cudaStreamDestroy(s.st);
  }
  cudaGetLastError();  // not this call's failure
  return false;
}
inline void give_side(int dev, const Side& s) {
  std::lock_guard<std::mutex> g(sides().mu);
  sides().idle[dev].push_back(s);
}

// What one kernel launch works on.  VIF runs beside ADM and motion, which take turns, so the
// workspace has two parts: per scale the images the next one reads, then the split sums' terms.
// The row sums of all of them stay
struct Step {
  int h, w;        // input size
  int bands, segs;
  size_t img, terms;  // offsets in bytes
  int64_t rows;       // offset in doubles
};
struct Plan {
  Step vif[4], adm[4], mot;
  size_t rows, total;
};

Plan plan_of(int n, int h, int w, int flags) {
  int dev = 0, sms = 0;
  if (cudaGetDevice(&dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms < 1)
    sms = 64;
  Plan P{};
  size_t top = 0;
  int64_t rows = 0;
  if (flags & 1) {
    size_t img[2] = {0, 0};
    int vh = h, vw = w;
    img[1] = al(sizeof(float) * (size_t)2 * n * (h / 2) * (w / 2));
    const size_t free = img[1] + al(sizeof(float) * (size_t)2 * n * (h / 4) * (w / 4));
    const int rad[4] = {8, 4, 2, 1};
    for (int s = 0; s < 4; s++) {
      Step& S = P.vif[s];
      S.h = vh;
      S.w = vw;
      S.bands = (vh + kN - 1) / kN;
      S.segs = pieces(S.bands * n, (vw + 2 * rad[s] + kN - 1) / kN, sms, 2, 4, 2.0);
      // scale 1 needs one image buffer, scale 2 the other, scale 3 the first again
      S.img = img[s & 1];
      S.terms = s == 0 ? img[1] : free;
      if (S.segs > 1)
        top = std::max(top, S.terms + sizeof(float) * (size_t)2 * n * S.bands * kN * vw);
      S.rows = rows;
      rows += (int64_t)2 * n * vh;
      vh /= 2;
      vw /= 2;
    }
    top = std::max(top, free);
  }
  const size_t part = al(top);  // where the second part starts
  if (flags & 2) {
    int ih = h, iw = w;
    const size_t one = part + al(sizeof(float) * (size_t)2 * n * ((h + 1) / 2) * ((w + 1) / 2));
    const size_t free =
        one + al(sizeof(float) * (size_t)2 * n * (((h + 1) / 2 + 1) / 2) * (((w + 1) / 2 + 1) / 2));
    for (int l = 0; l < 4; l++) {
      Step& S = P.adm[l];
      const int hb = (ih + 1) / 2, wb = (iw + 1) / 2;
      const int rh = hb - 2 * adm_border(hb), rw = wb - 2 * adm_border(wb);
      S.h = ih;
      S.w = iw;
      S.bands = (hb + kInner - 1) / kInner;
      S.segs = pieces(S.bands * n, (wb + 2 + kHalf - 1) / kHalf, sms, 6, 2, 1.5);
      S.img = l & 1 ? one : part;
      S.terms = l == 0 ? one : free;
      if (S.segs > 1)
        top = std::max(top, S.terms + sizeof(float) * (size_t)6 * n * S.bands * kN * rw);
      S.rows = rows;
      rows += (int64_t)6 * n * rh;
      ih = hb;
      iw = wb;
    }
    top = std::max(top, free);
  }
  if (flags & 4) {
    Step& S = P.mot;
    S.h = h;
    S.w = w;
    S.bands = (h + kN - 1) / kN;
    S.segs = pieces(S.bands * n, (w + 4 + kN - 1) / kN, sms, 1, 4, 2.0);
    S.terms = part;
    if (S.segs > 1) top = std::max(top, part + sizeof(float) * (size_t)n * S.bands * kN * w);
    S.rows = rows;
    rows += (int64_t)n * h;
  }
  P.rows = al(top);
  P.total = P.rows + sizeof(double) * (size_t)rows;
  return P;
}

inline In plane_of(const void* p, int64_t fs, int64_t rs_bytes) {
  return In{p, fs, (int)rs_bytes, 1.0f, -0.0f, 0};
}

void add_group(FinArgs& A, const Step& S, double* out, int M, int nrows, int off, int skip) {
  A.g[A.ng++] = FinGroup{S.rows, out, M, nrows, off, skip};
}

}  // namespace vmc
}  // namespace

extern "C" {

// Workspace bytes fav_cuda_vmaf needs for these sizes and flags.
FA_API int fav_cuda_vmaf_workspace(int n, int h, int w, int flags, int64_t* bytes) {
  if (!bytes) return FA_E_ARG;
  if (n <= 0 || h < 16 || w < 16) return FA_E_SHAPE;
  *bytes = (int64_t)vmc::plan_of(n, h, w, flags).total;
  return FA_OK;
}

// The CUDA twin of fav_cpu_vmaf (same arguments, all device pointers; int32 samples are not taken;
// the outputs of one frame are 33 doubles after those of the last), plus the host's reciprocal
// table (rcp_tab, rcp_bits > 0; 64: 11 bits, and the table is the one kIntelRcp describes; else
// divide), a workspace of fav_cuda_vmaf_workspace bytes and a stream.
FA_API int fav_cuda_vmaf(const void* ref, const void* dist, int dtype, int n, int h, int w,
                         int64_t fstride, int64_t rstride, float in_div, int flags,
                         const float* params, double vif_sigma_nsq, double adm_egl,
                         const float* prev_blur, float* blur_last, double* vif_out,
                         double* adm_out, double* sad_out, const void* rcp_tab, int rcp_bits,
                         void* workspace, void* stream) {
  using namespace vmc;
  const bool do_vif = flags & 1, do_adm = flags & 2, do_mot = flags & 4, exact = flags & 8;
  if (!ref || !params || !workspace) return FA_E_ARG;
  if ((do_vif || do_adm) && !dist) return FA_E_ARG;
  if ((do_vif && !vif_out) || (do_adm && !adm_out) || (do_mot && !sad_out)) return FA_E_ARG;
  if (n <= 0 || h < 16 || w < 16 || n > 65535) return FA_E_SHAPE;
  if (dtype < 0 || dtype > 5 || dtype == 3) return FA_E_DTYPE;
  int e2 = 0;
  if (dtype != 5 && (frexpf(in_div, &e2) != 0.5f || (dtype == 0 && in_div != 1.0f)))
    return FA_E_ARG;
  if (rcp_bits > 0 && (!rcp_tab || (rcp_bits > 23 && rcp_bits != kIntelRcp))) return FA_E_ARG;
  const int64_t esz = dtype == 0 ? 1 : dtype >= 4 ? 4 : 2;
  if (rstride < 0 || rstride * esz > INT32_MAX || (int64_t)w * 4 > INT32_MAX) return FA_E_SHAPE;
  cudaStream_t st = (cudaStream_t)stream;
  VArgs a;
  {
    int o = 0;
    const int fws[4] = {17, 9, 5, 3};
    for (int s = 0; s < 4; s++) {
      for (int k = 0; k < 17; k++) a.vf[s][k] = k < fws[s] ? params[o++] : 0.0f;
      for (int k = 0; k < fws[s]; k++)
        if (a.vf[s][k] != a.vf[s][fws[s] - 1 - k]) return FA_E_ARG;
    }
    for (int k = 0; k < 5; k++) a.mf[k] = params[o++];
    if (a.mf[0] != a.mf[4] || a.mf[1] != a.mf[3]) return FA_E_ARG;
    for (int k = 0; k < 4; k++) a.lo[k] = params[o++];
    for (int k = 0; k < 4; k++) a.hi[k] = params[o++];
    for (int s = 0; s < 4; s++) {
      a.rf[s][0] = params[o++];
      a.rf[s][1] = params[o++];
    }
    a.cos1 = params[o++];
    a.adm_eps = params[o++];
    a.vif_eps = params[o++];
    a.smi = params[o++];
    a.vif_egl_f = params[o++];
    for (int k = 0; k < 9; k++) a.poly[k] = params[o++];
  }
  a.nsq = vif_sigma_nsq;
  a.nsq_f = (float)vif_sigma_nsq;
  if ((double)a.nsq_f != a.nsq || !(a.nsq_f > a.vif_eps)) return FA_E_ARG;
  a.adm_egl = adm_egl;
  a.adm_egl_f = (double)(float)adm_egl == adm_egl ? (float)adm_egl
                                                   : std::numeric_limits<float>::quiet_NaN();
  a.rcp_bits = (flags & 16) ? 0 : rcp_bits;
  const uint32_t* tab = (const uint32_t*)rcp_tab;

  const Plan P = plan_of(n, h, w, flags);
  char* ws = (char*)workspace;
  double* rows = (double*)(ws + P.rows);
  const int sgn = dtype == 2 ? 0x8000 : 0;
  const float mul = dtype == 5 ? in_div : 1.0f / in_div, add = dtype == 5 ? -128.0f : -0.0f;
  const In xr0{ref, fstride, (int)(rstride * esz), mul, add, sgn};
  const In yr0{dist, fstride, (int)(rstride * esz), mul, add, sgn};
  FinArgs fin;
  fin.ng = 0;
  fin.n = n;
  const auto split_of = [&](const Step& S) {
    return Split{S.segs, S.segs > 1 ? (float*)(ws + S.terms) : nullptr};
  };

  // ADM and motion on a second stream: neither they nor VIF keep the GPU busy alone.  To the
  // caller it is all on `stream`: the side starts after what is queued there, and what follows
  // there waits for the side
  Side side{};
  int dev = 0;
  const bool two = do_vif && (do_adm || do_mot) && take_side(st, dev, side);
  const cudaStream_t st2 = two ? side.st : st;
  if (two) {
    if (cudaEventRecord(side.fork, st) != cudaSuccess ||
        cudaStreamWaitEvent(side.st, side.fork, 0) != cudaSuccess)
      cudaStreamSynchronize(st);
  }

  if (do_vif) {
    In xr = xr0, yr = yr0;
    for (int s = 0; s < 4; s++) {
      const Step& S = P.vif[s];
      const Split sp = split_of(S);
      const dim3 grid(S.bands, n * S.segs);
      float* down = s < 3 ? (float*)(ws + S.img) : nullptr;
      double* rw = rows + S.rows;
      if (s == 0 && dtype == 0)
        vif_kernel<17, 9, kU8><<<grid, 192, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 0 && dtype < 4)
        vif_kernel<17, 9, kI16><<<grid, 192, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 0)
        vif_kernel<17, 9, kF32><<<grid, 192, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 1)
        vif_kernel<9, 5, kUnits><<<grid, 192, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 2)
        vif_kernel<5, 3, kUnits><<<grid, 192, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else
        vif_kernel<3, 0, kUnits><<<grid, 192, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      if (sp.terms)
        sum_kernel<<<dim3(S.bands, 2 * n), 160, 0, st>>>(sp.terms, S.w, kN, 0, 0, kN - 1, S.h, rw,
                                                         exact);
      add_group(fin, S, vif_out, 2, S.h, 2 * s, 0);
      const int64_t dw = S.w / 2, pl = (S.h / 2) * dw;
      xr = plane_of(down, 2 * pl, 4 * dw);
      yr = plane_of(down + pl, 2 * pl, 4 * dw);
    }
  }

  if (do_adm) {
    In xr = xr0, yr = yr0;
    for (int l = 0; l < 4; l++) {
      const Step& S = P.adm[l];
      const Split sp = split_of(S);
      const int hb = (S.h + 1) / 2, wb = (S.w + 1) / 2;
      const int top = adm_border(hb), left = adm_border(wb);
      const int rh = hb - 2 * top;
      float* low = l < 3 ? (float*)(ws + S.img) : nullptr;
      double* rw = rows + S.rows;
      const dim3 grid(S.bands, n * S.segs);
      if (l == 0 && dtype == 0)
        adm_kernel<kU8><<<grid, 256, 0, st2>>>(xr, yr, S.h, S.w, hb, wb, top, left, l, a, sp, tab,
                                               low, rw, n, exact);
      else if (l == 0 && dtype < 4)
        adm_kernel<kI16><<<grid, 256, 0, st2>>>(xr, yr, S.h, S.w, hb, wb, top, left, l, a, sp, tab,
                                                low, rw, n, exact);
      else if (l == 0)
        adm_kernel<kF32><<<grid, 256, 0, st2>>>(xr, yr, S.h, S.w, hb, wb, top, left, l, a, sp, tab,
                                                low, rw, n, exact);
      else
        adm_kernel<kUnits><<<grid, 256, 0, st2>>>(xr, yr, S.h, S.w, hb, wb, top, left, l, a, sp,
                                                  tab, low, rw, n, exact);
      if (sp.terms)
        sum_kernel<<<dim3(S.bands, 6 * n), 160, 0, st2>>>(sp.terms, wb - 2 * left, kInner, 1 + top,
                                                          1, kInner, rh, rw, exact);
      add_group(fin, S, adm_out, 6, rh, 6 * l, 0);
      const int64_t pl = (int64_t)hb * wb;
      xr = plane_of(low, 2 * pl, (int64_t)4 * wb);
      yr = plane_of(low + pl, 2 * pl, (int64_t)4 * wb);
    }
  }

  if (do_mot) {
    const Step& S = P.mot;
    const Split sp = split_of(S);
    const dim3 grid(S.bands, n * S.segs);
    double* rw = rows + S.rows;
    if (dtype == 0)
      motion_kernel<kU8><<<grid, 64, 0, st2>>>(xr0, h, w, a, sp, prev_blur, blur_last, rw, exact);
    else if (dtype < 4)
      motion_kernel<kI16><<<grid, 64, 0, st2>>>(xr0, h, w, a, sp, prev_blur, blur_last, rw, exact);
    else
      motion_kernel<kF32><<<grid, 64, 0, st2>>>(xr0, h, w, a, sp, prev_blur, blur_last, rw, exact);
    if (sp.terms)
      sum_kernel<<<dim3(S.bands, n), 160, 0, st2>>>(sp.terms, w, kN, 0, 0, kN - 1, h, rw, exact);
    add_group(fin, S, sad_out, 1, h, 0, prev_blur ? 0 : 1);
  }

  if (two) {
    if (cudaEventRecord(side.join, side.st) != cudaSuccess ||
        cudaStreamWaitEvent(st, side.join, 0) != cudaSuccess)
      cudaStreamSynchronize(side.st);
    give_side(dev, side);
  }

  // every frame sum, top to bottom, in one launch
  int items = 0;
  for (int k = 0; k < fin.ng; k++) items += fin.g[k].M * n;
  if (items > 0) {
    if (exact)
      final_kernel<true><<<items, 256, 0, st>>>(rows, fin);
    else
      final_kernel<false><<<items, 256, 0, st>>>(rows, fin);
  }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

}  // extern "C"

#endif
