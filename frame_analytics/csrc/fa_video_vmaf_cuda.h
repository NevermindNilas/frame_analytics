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
// ADM and motion have filters of 4 and 5 taps, short enough to be computed directly, by all warps
// on a share of a 64-column step each.
//
// What the kernels are shaped by, measured on a GA102: a scheduler issues one warp instruction a
// cycle, and the separately rounded products and sums of the filters fill most of those.  So no
// warp may idle at a barrier, several blocks must fit an SM (registers and shared memory), all
// warps run the same code (the instruction cache holds little more than one copy of a filter),
// and samples come in lines, not elements.
//
// Only the images the next scale reads go to global memory, and the terms where a band is cut up
// (see Split).

#ifndef FRAME_ANALYTICS_VIDEO_VMAF_CUDA_H
#define FRAME_ANALYTICS_VIDEO_VMAF_CUDA_H

#include "fa_abi.h"

#include <cuda_runtime.h>
#include <math.h>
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
// the stride keeps both access directions free of bank conflicts, also for pairs of columns: a
// 64-bit access takes shared memory no longer than one of 32
constexpr int kP = kN + 2;
typedef float Tile[kN][kP];
__device__ __forceinline__ float2 pair_at(const float* row, int c) {
  return *(const float2*)(row + c);
}
__device__ __forceinline__ void put_pair(float* row, int c, float a, float b) {
  *(float2*)(row + c) = make_float2(a, b);
}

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

// hi + lo rounded, hi >= 0 being their float sum and the pair good to 2^-38: if both ends of that
// interval round to one float, so does the value; else there is a tie
__device__ __forceinline__ float round_pair(float hi, float lo, bool& tie) {
  constexpr float kTol = 3.637978807091713e-12f;
  const float f = fa(hi, __fmaf_rn(hi, kTol, lo));
  tie |= f != fa(hi, __fmaf_rn(hi, -kTol, lo));
  return f;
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
  const unsigned u = __float_as_uint(x);  // x >= 1
  const float base = (float)((int)(u >> 23) - 127);
  const float t = fs(__uint_as_float((u & 0x007FFFFFu) | 0x3F800000u), 1.0f);
  float var = a.poly[0];  // 0 * t + poly[0]
#pragma unroll
  for (int i = 1; i < 9; i++) var = fa(fm(var, t), a.poly[i]);
  return fa(base, var);
}

// (float)(1.0 + (double)p / ((double)sv + 2.0)) for p and sv in [0, kVifTop].  tie: it may not be,
// the exact value being too close to where the rounding changes
constexpr float kVifTop = 1.6e7f;
__device__ __forceinline__ float one_plus_ratio(float p, float sv, bool& tie) {
  // the sums' errors by Dekker's two steps: 2 and 1 are multiples of an ulp of the sums below 2^24,
  // which is all it takes when they are not the larger terms
  const float dh = fa(sv, 2.0f), dl = fs(sv, fs(dh, 2.0f));
  const float r = rcp_near(dh);
  const float q = fm(p, r);
  // the rest of the quotient, to about 2^-42 of it
  const float ql = fm(fs(__fmaf_rn(-q, dh, p), fm(q, dl)), r);
  const float vh = fa(1.0f, q);
  return round_pair(vh, fa(fs(q, fs(vh, 1.0f)), ql), tie);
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

// vif_statistic_s for two pixels, columns c and c + 1 of row r of the five moments m: the
// arithmetic is one long dependency chain, and a second one gives the warp something to issue
// meanwhile.
//
// libvmaf zeroes g (and sets sv) where sigma1_sq or sigma2_sq is below eps and where g < 0.  Below
// eps, sigma1_sq is also below sigma_nsq, which overrides both results; and with g = 0 the
// numerator is log2(1 + 0 / (sv + nsq)) whatever sv is.  So only g needs those rules.
__device__ __forceinline__ void vif_stat(const Tile* m, int r, int c, const VArgs& a,
                                         float* num, float* den) {
  float s1[2], s2[2], s12[2], na[2], da[2];
  bool low[2], rare[2];
  float2 z[5];
#pragma unroll
  for (int i = 0; i < 5; i++) z[i] = pair_at(m[i][r], c);
#pragma unroll
  for (int k = 0; k < 2; k++) {
    const float mu1 = k ? z[0].y : z[0].x, mu2 = k ? z[1].y : z[1].x;
    s1[k] = fmaxf(fs(k ? z[2].y : z[2].x, fm(mu1, mu1)), 0.0f);
    s2[k] = fmaxf(fs(k ? z[3].y : z[3].x, fm(mu2, mu2)), 0.0f);
    s12[k] = fs(k ? z[4].y : z[4].x, fm(mu1, mu2));
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
    low[k] = s1[k] < a.nsq_f;  // a double comparison, exact for float s1
    // where s12 is so small that the division loses bits they change nothing: g * s12 vanishes
    // beside s2 or eps, g * g * s1 beside 1
    float g = div_mid(s12[k], fa(s1[k], a.vif_eps));
    const float sv = fmaxf(fs(s2[k], fm(g, s12[k])), a.vif_eps);
    g = (s2[k] < a.vif_eps) | (g < 0.0f) ? 0.0f : fminf(g, a.vif_egl_f);
    const float p = fm(fm(g, g), s1[k]);
    bool tie = false;
    na[k] = one_plus_ratio(p, sv, tie);
    // (float)(1.0 + (double)s1 / 2): the division is exact and so is the double sum, which leaves
    // one rounding
    da[k] = fa(1.0f, fm(s1[k], 0.5f));
    rare[k] = !low[k] & (tie | (fmaxf(fmaxf(s1[k], s2[k]), p) > kVifTop) | (a.nsq_f != 2.0f));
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

// libvmaf's DIVS for the bands of two pixels: q = n * rcp_s(o + eps), one Newton step on the
// estimate
__device__ __forceinline__ void ratios(const float (*n)[3], const float (*o)[3], float eps,
                                       const uint32_t* tab, int bits, float (*q)[3]) {
  float d[2][3], r[2][3];
  bool plain = true;
#pragma unroll
  for (int k = 0; k < 2; k++) {
#pragma unroll
    for (int b = 0; b < 3; b++) d[k][b] = fa(o[k][b], eps);
    // all normal, and so are their reciprocals (false for a NaN)
    plain &= fminf(fminf(fabsf(d[k][0]), fabsf(d[k][1])), fabsf(d[k][2])) >= 1.17549435e-38f;
    plain &= fa(fa(fabsf(d[k][0]), fabsf(d[k][1])), fabsf(d[k][2])) <= 1e37f;
  }
  if (bits <= 0) {
#pragma unroll
    for (int b = 0; b < 6; b++) q[b / 3][b % 3] = __fdiv_rn(n[b / 3][b % 3], d[b / 3][b % 3]);
    return;
  }
  if (bits == kIntelRcp && plain) {
#pragma unroll
    for (int b = 0; b < 6; b++) {
      const float mid = __uint_as_float((__float_as_uint(d[b / 3][b % 3]) & 0xFFFFF000u) | 0x800u);
      float z = rcp_near(mid);
      z = __fmaf_rn(__fmaf_rn(-mid, z, 1.0f), z, z);
      r[b / 3][b % 3] = __uint_as_float((__float_as_uint(z) + 0x400u) & 0xFFFFF800u);
    }
  } else {
#pragma unroll 1
    for (int b = 0; b < 6; b++)
      r[b / 3][b % 3] = rcp_host(d[b / 3][b % 3], tab, bits == kIntelRcp ? 11 : bits);
  }
#pragma unroll
  for (int k = 0; k < 2; k++) {
#pragma unroll
    for (int b = 0; b < 3; b++)
      q[k][b] = fm(n[k][b], fa(r[k][b], fm(r[k][b], fs(1.0f, fm(d[k][b], r[k][b])))));
  }
}

// (float)(c / 30 as libvmaf has it, in double) for x >= 0.  x * hi + (x * lo) is good to 2^-53
// before its one rounding: only where a change of 2^-45 matters could the double product's own
// rounding, too (tie)
__device__ __forceinline__ float mul_dconst(float x, bool& tie) {
  constexpr float kTol = (float)(kOneBy30 * 2.842170943040401e-14);
  const float f = __fmaf_rn(x, kOneBy30Hi, fm(x, kOneBy30Lo + kTol));
  tie |= f != __fmaf_rn(x, kOneBy30Hi, fm(x, kOneBy30Lo - kTol));
  return f;
}

// (float)((double)s + c / 15 (double)x) for s, x >= 0, but for ties
__device__ __forceinline__ float add_mul_dconst(float s, float x, bool& tie) {
  const float ph = fm(x, kOneBy15Hi);
  const float pl = __fmaf_rn(x, kOneBy15Lo, __fmaf_rn(x, kOneBy15Hi, -ph));
  float vh, e;
  two_sum(s, ph, vh, e);
  return round_pair(vh, fa(e, pl), tie);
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

// the element at row y of a column, rs bytes apart
template <class W>
__device__ __forceinline__ W load_at(const char* col, int y, int rs) {
  const char* p;  // fewer instructions than col + (int64_t)y * rs gets
  asm("mad.wide.s32 %0, %1, %2, %3;" : "=l"(p) : "r"(y), "r"(rs), "l"(col));
  return __ldg((const W*)p);
}
// address of column x of frame f, row 0
template <int DT>
__device__ __forceinline__ const char* column(const In& in, int f, int x) {
  return (const char*)((const typename Elem<DT>::T*)in.p + (int64_t)f * in.fs + x);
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
// zero is gone at the next 0.0f + ...; so only the decimated images, which leave the kernel, start
// at zero explicitly.

// vertical, `kN` output rows from kN + 2R samples
// get(i, v): the samples i .. i + kC, few enough at a time to keep the registers down
constexpr int kC = 16;
template <int FW, class GET>
__device__ __forceinline__ void fir_down(const GET& get, const float* tap, Tile& out, int t) {
  constexpr int R = FW / 2, NR = kN + 2 * R;
  float acc[kN], v[kC];
#pragma unroll
  for (int i = 0; i < NR; i++) {
    if (i % kC == 0) get(i, v);
    float p[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) p[k] = fm(tap[k], v[i % kC]);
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
template <int FW>
__device__ __forceinline__ void fir_right(float* s, const float* tap, Tile& x, int t) {
  constexpr int R = FW / 2;
  float* const row = x[t];
#pragma unroll 2
  for (int c = 0; c < kN; c += 2) {
    const float2 z = pair_at(row, c);
    float o[2];
#pragma unroll
    for (int e = 0; e < 2; e++) {
      const float v = e ? z.y : z.x;
      float p[R + 1];
#pragma unroll
      for (int k = 0; k <= R; k++) p[k] = fm(tap[k], v);
      o[e] = fa(s[FW - 1], p[0]);
#pragma unroll
      for (int k = FW - 2; k >= 1; k--) s[k + 1] = fa(s[k], p[k <= R ? k : FW - 1 - k]);
      s[1] = p[0];
    }
    put_pair(row, c, o[0], o[1]);
  }
}

// both passes at every second row and column (vif_dec2_s after the filter): 16 output rows into
// out[r0 ..] from the 31 + 2R samples v
template <int FW, class GET>
__device__ __forceinline__ void fir_down2(const GET& get, const float* tap, Tile& out, int r0,
                                          int t) {
  constexpr int R = FW / 2;
  float acc[kN / 2], v[kC];
#pragma unroll
  for (int i = 0; i < kN - 1 + 2 * R; i++) {
    if (i % kC == 0) get(i, v);
    float p[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) p[k] = fm(tap[k], v[i % kC]);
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
// ... column c of the walk being D before the filter's first: the pair of columns g ends output
// column g - kEnd, at x[t][g % 16].  s[m]: the sum that began m pairs ago
template <int FW, int D> struct Dec {
  static constexpr int kBegin = D / 2, kEnd = (FW - 1 + D) / 2;
};
template <int FW, int D>
__device__ __forceinline__ void fir_right2(float* s, const float* tap, Tile& x, int t) {
  constexpr int R = FW / 2, M0 = Dec<FW, D>::kBegin, M1 = Dec<FW, D>::kEnd;
#pragma unroll 4
  for (int g = 0; g < kN / 2; g++) {
    const float v0 = x[t][2 * g], v1 = x[t][2 * g + 1];
    float p0[R + 1], p1[R + 1];
#pragma unroll
    for (int k = 0; k <= R; k++) {
      p0[k] = fm(tap[k], v0);
      p1[k] = fm(tap[k], v1);
    }
#pragma unroll
    for (int m = M1; m >= M0; m--) {
      const int k0 = 2 * m - D, k1 = k0 + 1;
      float z = m > M0 ? s[m - M0 - 1] : 0.0f;
      if (k0 >= 0 && k0 < FW) z = fa(z, p0[k0 <= R ? k0 : FW - 1 - k0]);
      if (k1 >= 0 && k1 < FW) z = fa(z, p1[k1 <= R ? k1 : FW - 1 - k1]);
      if (m == M1)
        x[t][g] = z;
      else
        s[m - M0] = z;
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

// two rows' sums at once: s0 of the even elements of x, s1 of the odd ones
__device__ __forceinline__ void add_rows(Sum& s0, Sum& s1, const float* x, int lo, int hi,
                                         bool exact) {
  if (exact) {
    int c = lo;
    for (; c + 8 <= hi; c += 8) {
      float2 v[8];
#pragma unroll
      for (int k = 0; k < 8; k++) v[k] = pair_at(x, 2 * (c + k));
#pragma unroll
      for (int k = 0; k < 8; k++) {
        s0.f = fa(s0.f, v[k].x);
        s1.f = fa(s1.f, v[k].y);
      }
    }
    for (; c < hi; c++) {
      const float2 v = pair_at(x, 2 * c);
      s0.f = fa(s0.f, v.x);
      s1.f = fa(s1.f, v.y);
    }
  } else {
    for (int c = lo; c < hi; c++) {
      const float2 v = pair_at(x, 2 * c);
      s0.d = __dadd_rn(s0.d, (double)v.x);
      s1.d = __dadd_rn(s1.d, (double)v.y);
    }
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

// A window of samples in shared memory: NR rows of both images, 128 bytes of each (4, 2 or 1 tiles
// of 32 columns).  A load that misses the L1 costs an SM the same 8 to 10 cycles for 32 bytes as
// for 128, and with a load per tile and moment the misses were most of the kernels' time.
template <bool C, class A, class B> struct If { typedef A T; };
template <class A, class B> struct If<false, A, B> { typedef B T; };
template <int NR, int DT> struct alignas(4) Window {
  typedef typename Elem<DT>::T T;
  static constexpr int E = DT == kU8 ? 2 : 1;          // tiles per window
  static constexpr int S = sizeof(T), P = 32 * E * S;  // bytes per sample, per row
  static constexpr int B = P / 32;                     // ... and lane
  char v[2][NR][P];

  // rows (part, 4) of plane `pl`, the columns from x0 on, mirrored by MIR
  template <int (*MIR)(int, int)>
  __device__ __forceinline__ void load(const In& in, int pl, int part, int f, int x0, int w,
                                       const int* ry, int t) {
    typedef typename If<B == 4, uint32_t, uint16_t>::T W;  // what a lane moves at a time
    constexpr int K = (NR + 3) / 4;
    const char* row0 = column<DT>(in, f, 0);
    W s[K];
    const bool whole = x0 >= 0 && x0 + 32 * E <= w &&
                       (B == S || ((((size_t)row0 + x0 * S) | (size_t)in.rs) & (B - 1)) == 0);
    if (whole) {
      const char* col = row0 + (ptrdiff_t)(x0 + t * (B / S)) * S;
#pragma unroll
      for (int k = 0; k < K; k++) s[k] = load_at<W>(col, ry[min(part + 4 * k, NR - 1)], in.rs);
    } else {
#pragma unroll
      for (int k = 0; k < K; k++) s[k] = 0;
#pragma unroll 1
      for (int e = 0; e < B / S; e++) {
        const char* col = row0 + (ptrdiff_t)MIR(x0 + t * (B / S) + e, w) * S;
#pragma unroll
        for (int k = 0; k < K; k++) {
          typedef typename If<S == 4, uint32_t, typename If<S == 2, uint16_t, uint8_t>::T>::T Z;
          const uint32_t z = load_at<Z>(col, ry[min(part + 4 * k, NR - 1)], in.rs);
          s[k] |= (W)(z << (8 * S * e & 31));
        }
      }
    }
#pragma unroll
    for (int k = 0; k < K; k++) {
      const int i = part + 4 * k;
      if (DT == kU8) s[k] = (W)(s[k] ^ 0x8080u);  // code - 128 as a signed byte
      if (DT == kF32) s[k] = (W)__float_as_uint(units<kF32>(in, __uint_as_float(s[k])));
      if (i < NR) ((W*)v[pl][i])[t] = s[k];
    }
  }
  // rows [lo, hi) of column t of tile e.  All the loads, then the conversions, and those of 32-bit
  // integers: they take a cycle, those of bytes wait for a unit of their own
  __device__ __forceinline__ void column_of(const In& in, int pl, int e, int t, int lo, int hi,
                                            float* o) const {
    int s[kC];
    const char* p = &v[pl][0][0] + (32 * e + t) * S;
#pragma unroll
    for (int i = lo; i < hi; i++) {
      // volatile: else the loads of one tile get merged with those of another
      const unsigned q = (unsigned)__cvta_generic_to_shared(p + P * i);
      if (DT == kU8)
        asm volatile("ld.shared.s8 %0, [%1];" : "=r"(s[i - lo]) : "r"(q) : "memory");
      else if (DT == kI16)
        asm volatile("ld.shared.u16 %0, [%1];" : "=r"(s[i - lo]) : "r"(q) : "memory");
      else
        asm volatile("ld.shared.b32 %0, [%1];" : "=r"(s[i - lo]) : "r"(q) : "memory");
    }
#pragma unroll
    for (int i = 0; i < hi - lo; i++) {
      if (DT == kU8)
        o[i] = (float)s[i];
      else if (DT == kI16)
        o[i] = fa(fm((float)((s[i] ^ in.sgn) - in.sgn), in.mul), -128.0f);
      else
        o[i] = __int_as_float(s[i]);
    }
  }
};

// One scale; grid: bands of rows, frames (* pieces).  The row sums of the VIF
// statistic (rows: num (n, h), then den) and the next scale's images, down (2n, h/2, w/2).
// FD = 0: the last scale.  Warps 0..4: the filtered x, y, x^2, y^2, xy; 5: the decimation; 6, 7:
// the sums of the last tile; the statistic and the samples: all.
constexpr int kVifW = 8;

template <int FW, int FD, int DT>
__global__ void __launch_bounds__(kVifW * 32, DT == kU8 ? 3 : 2)
    vif_kernel(const In xr, const In yr, int h, int w, const VArgs a, const Split sp, float* down,
               double* rows, int n, bool exact) {
  constexpr int R = FW / 2, NR = kN + 2 * R;
  constexpr int FS = FD ? FD : 1, D = R - FS / 2;  // the decimation's filter, inside the other
  typedef Window<NR, DT> Win;
  __shared__ Win win;
  // the moments (then the terms in the first two); x and y decimated, 16 rows each
  alignas(8) __shared__ Tile mom[FD ? 6 : 5];
  __shared__ int ry[NR];
  const int f = blockIdx.y / sp.segs, y0 = blockIdx.x * kN;
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  // static indices: the taps stay constant operands
  const float* tap = a.vf[FW == 17 ? 0 : FW == 9 ? 1 : FW == 5 ? 2 : 3];
  const float* tapd = a.vf[FD == 9 ? 1 : FD == 5 ? 2 : 3];
  const int nr = min(kN, h - y0);
  const int oh = h >> 1, ow = w >> 1;
  if (threadIdx.x < NR) ry[threadIdx.x] = mir_vif(y0 - R + threadIdx.x, h);
  float st[FW];
#pragma unroll
  for (int k = 0; k < FW; k++) st[k] = 0.0f;
  Sum sum;
  sum.clear();
  __syncthreads();
  int first, tiles;
  piece((w + 2 * R + kN - 1) / kN, sp.segs, blockIdx.y % sp.segs, first, tiles);
  const int start = max(first - 1, 0);
  float* const out = sp.terms ? sp.terms + ((size_t)f * gridDim.x + blockIdx.x) * w * kN : nullptr;
  const size_t map = (size_t)n * gridDim.x * w * kN;
  for (int u = start; u < tiles; u++) {
    const int q0 = u * kN, e = u % Win::E;
    if (e == 0 || u == start) {
      win.template load<mir_vif>(role & 1 ? yr : xr, role & 1, role >> 1, f, (u - e) * kN - R, w,
                                 ry, t);
      __syncthreads();
    }
    if (role < 5) {
      const auto get = [&](int i, float* v) {
        const int hi = min(i + kC, NR);
        win.column_of(xr, role & 1, e, t, i, hi, v);
        if (role == 4) {
          float z[kC];
          win.column_of(xr, 1, e, t, i, hi, z);
#pragma unroll
          for (int k = 0; k < hi - i; k++) v[k] = fm(v[k], z[k]);
        } else if (role >= 2) {
#pragma unroll
          for (int k = 0; k < hi - i; k++) v[k] = fm(v[k], v[k]);
        }
      };
      fir_down<FW>(get, tap, mom[role], t);
      __syncwarp();
      fir_right<FW>(st, tap, mom[role], t);
    } else if (role == 5) {
      if (FD) {
#pragma unroll 1
        for (int pl = 0; pl < 2; pl++) {
          const auto get = [&](int i, float* v) {
            win.column_of(xr, pl, e, t, D + i, min(D + i + kC, NR - D), v);
          };
          fir_down2<FS>(get, tapd, mom[FD ? 5 : 0], pl * (kN / 2), t);
        }
        __syncwarp();
        fir_right2<FS, D>(st, tapd, mom[FD ? 5 : 0], t);
        __syncwarp();
        // lanes along the rows of the output, two rows at a time
        const int j = q0 / 2 + (t & 15) - Dec<FS, D>::kEnd, i0 = y0 / 2 + (t >> 4);
        if (j >= 0 && j < ow && u >= first) {
          float* o = down + ((size_t)(2 * f) * oh + i0) * ow + j;
          const size_t pl = (size_t)oh * ow;
#pragma unroll 4
          for (int i = 0; i < kN / 2; i += 2) {
            if (i0 + i < oh) {
              o[0] = mom[FD ? 5 : 0][(t >> 4) + i][t & 15];
              o[pl] = mom[FD ? 5 : 0][kN / 2 + (t >> 4) + i][t & 15];
            }
            o += 2 * (size_t)ow;
          }
        }
      }
    }
    __syncthreads();
    if (u >= first) {
      for (int c = 2 * role; c < kN; c += 2 * kVifW) {
        float nu[2], de[2];
        vif_stat(mom, t, c, a, nu, de);
        if (!out) {
          put_pair(mom[0][t], c, nu[0], nu[1]);
          put_pair(mom[1][t], c, de[0], de[1]);
        } else {
#pragma unroll
          for (int k = 0; k < 2; k++) {
            const int x = q0 + c + k - 2 * R;
            if (t < nr && x >= 0 && x < w) {
              out[(size_t)x * kN + t] = nu[k];
              out[(size_t)x * kN + t + map] = de[k];
            }
          }
        }
      }
    }
    __syncthreads();
    // the warp that is the next to overwrite a tile reads it: no barrier after this
    if (u >= first && role < 2 && !out)
      add_row<1>(sum, mom[role][t], max(0, 2 * R - q0), min(kN, w + 2 * R - q0), exact);
    __syncwarp();
  }
  if (role < 2 && t < nr && !out)
    rows[(size_t)(role * n + f) * h + y0 + t] = sum.value(exact);
}

constexpr int kCols = 64;  // input columns per step of motion and ADM
template <int DT> struct Two { typedef uint16_t T; };
template <> struct Two<kI16> { typedef uint32_t T; };
template <> struct Two<kF32> { typedef float2 T; };
template <> struct Two<kUnits> { typedef float2 T; };
__device__ __forceinline__ void split(uint16_t v, uint8_t* o) {
  o[0] = (uint8_t)v;
  o[1] = (uint8_t)(v >> 8);
}
__device__ __forceinline__ void split(uint32_t v, uint16_t* o) {
  o[0] = (uint16_t)v;
  o[1] = (uint16_t)(v >> 16);
}
__device__ __forceinline__ void split(float2 v, float* o) {
  o[0] = v.x;
  o[1] = v.y;
}

// ---- float_motion ---------------------------------------------------------------

// Row sums of |blur(frame f) - blur(frame f - 1)|; frame 0 against `prev`, a blurred frame, if
// there is one.  Both blurs are made on the spot: keeping n blurred frames costs more than the
// second filter pass.  last: the blurred last frame.
//
// A step takes 64 columns of both frames.  Eight warps share each pass: vertically an image and
// eight rows, two columns a lane; horizontally eight columns of both images.
template <int DT>
__global__ void __launch_bounds__(256, 3) motion_kernel(const In xr, int h, int w, const VArgs a,
                                                       const Split sp, const float* prev,
                                                       float* last, double* rows, bool exact) {
  typedef typename Elem<DT>::T T;
  typedef typename Two<DT>::T T2;
  constexpr int R = 2, kO = 2 * R, kQ = 8, kIn = kQ + 2 * R;
  // filtered down, after the last columns of the step before; `prev` as it is
  alignas(8) __shared__ float vt[2][kN][kO + kCols + 2];
  alignas(8) __shared__ float dt[kN][kCols + 2];  // |difference|, 2 columns behind
  __shared__ int ry[kN + 2 * R];
  const int f = blockIdx.y / sp.segs, y0 = blockIdx.x * kN;
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  const bool sad = f > 0 || prev, keep = last && f == (int)gridDim.y / sp.segs - 1;
  if (!sad && !keep) return;
  if (threadIdx.x < kN + 2 * R) ry[threadIdx.x] = mir_vif(y0 - R + threadIdx.x, h);
  Sum sum;
  sum.clear();
  __syncthreads();
  int first, steps;
  piece((w + R + kCols - 1) / kCols, sp.segs, blockIdx.y % sp.segs, first, steps);
  float* const out = sp.terms ? sp.terms + ((size_t)f * gridDim.x + blockIdx.x) * w * kN : nullptr;
  const int img = role >> 2, q = kQ * (role & 3);
  const bool stored = img && f == 0;  // the second image is `prev`
  const char* const row0 = column<DT>(xr, stored ? 0 : f - img, 0);
  const bool pairs = (((size_t)row0 | (size_t)xr.rs) & (sizeof(T2) - 1)) == 0;
  for (int u = max(first - 1, 0);; u++) {
    const int j0 = u * kCols;
    // dt still has the step before
    if (role == 0 && u > first && sad && !out)
      add_row<1>(sum, dt[t], max(0, R + kCols - j0), min(kCols, w + R + kCols - j0), exact);
    if (u == steps) break;
    const int x = j0 + 2 * t;
    float o[kQ][2];
    if (stored) {
#pragma unroll
      for (int r = 0; r < kQ; r++) {
        o[r][0] = o[r][1] = 0.0f;
        if (prev && y0 + q + r < h) {
          const float* p = prev + (size_t)(y0 + q + r) * w + x;
          if (x < w) o[r][0] = __ldg(p);
          if (x + 1 < w) o[r][1] = __ldg(p + 1);
        }
      }
    } else {
      T s[kIn][2];
      if (pairs && j0 + kCols <= w) {
        const char* col = row0 + (ptrdiff_t)x * (ptrdiff_t)sizeof(T);
        T2 z[kIn];
#pragma unroll
        for (int i = 0; i < kIn; i++) z[i] = load_at<T2>(col, ry[q + i], xr.rs);
#pragma unroll
        for (int i = 0; i < kIn; i++) split(z[i], s[i]);
      } else {
        const char* c0 = row0 + (ptrdiff_t)min(x, w - 1) * (ptrdiff_t)sizeof(T);
        const char* c1 = row0 + (ptrdiff_t)min(x + 1, w - 1) * (ptrdiff_t)sizeof(T);
#pragma unroll
        for (int i = 0; i < kIn; i++) {
          s[i][0] = load_at<T>(c0, ry[q + i], xr.rs);
          s[i][1] = load_at<T>(c1, ry[q + i], xr.rs);
        }
      }
      float p[kIn][2][R + 1];
#pragma unroll
      for (int i = 0; i < kIn; i++) {
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const float v = units<DT>(xr, s[i][e]);
#pragma unroll
          for (int k = 0; k <= R; k++) p[i][e][k] = fm(a.mf[k], v);
        }
      }
#pragma unroll
      for (int r = 0; r < kQ; r++) {
#pragma unroll
        for (int e = 0; e < 2; e++)
          o[r][e] = fa(fa(fa(fa(p[r][e][0], p[r + 1][e][1]), p[r + 2][e][2]), p[r + 3][e][1]),
                       p[r + 4][e][0]);
      }
    }
#pragma unroll
    for (int r = 0; r < kQ; r++) put_pair(vt[img][q + r], kO + 2 * t, o[r][0], o[r][1]);
    __syncthreads();
    // columns outside the picture are copies of filtered ones
    if (role < 2 && (u == 0 || j0 + kCols > w)) {
      float* v = vt[role][t] + kO - j0;
      if (u == 0) {
#pragma unroll
        for (int k = 1; k <= R; k++) v[-k] = v[mir_vif(-k, w)];
      }
      for (int k = w; k < w + R; k++)
        if (k >= j0 && k < j0 + kCols) v[k] = v[mir_vif(k, w)];
    }
    if (u == 0 || j0 + kCols > w) __syncthreads();
    // pass 0 only for the blurred last frame
    for (int pass = keep && u >= first ? 0 : 1; pass < (sad ? 2 : 1); pass++) {
      const int c0 = kQ * role;
      float b[2][kQ];
#pragma unroll
      for (int m = 0; m < 2; m++) {
        if (m && (f == 0 || !pass)) {
#pragma unroll
          for (int c = 0; c < kQ; c++) b[1][c] = pass ? vt[1][t][c0 + R + c] : 0.0f;
          continue;
        }
        float p[kIn][R + 1];
#pragma unroll
        for (int i = 0; i < kIn; i += 2) {
          const float2 z = pair_at(vt[m][t], c0 + i);
#pragma unroll
          for (int k = 0; k <= R; k++) {
            p[i][k] = fm(a.mf[k], z.x);
            p[i + 1][k] = fm(a.mf[k], z.y);
          }
        }
#pragma unroll
        for (int c = 0; c < kQ; c++)
          b[m][c] = fa(fa(fa(fa(p[c][0], p[c + 1][1]), p[c + 2][2]), p[c + 3][1]), p[c + 4][0]);
      }
#pragma unroll
      for (int c = 0; c < kQ; c++)
        if (pass) b[0][c] = fabsf(fs(b[0][c], b[1][c]));
#pragma unroll
      for (int c = 0; c < kQ; c += 2) put_pair(dt[t], c0 + c, b[0][c], b[0][c + 1]);
      if (!pass) {
        __syncthreads();
#pragma unroll
        for (int e = 0; e < 2; e++) {
          const int xo = j0 + 2 * t + e - R;
          for (int r = role; r < kN; r += 8)
            if (xo >= 0 && xo < w && y0 + r < h) last[(size_t)(y0 + r) * w + xo] = dt[r][2 * t + e];
        }
        __syncthreads();
      } else if (out && sad && u >= first && y0 + t < h) {
#pragma unroll
        for (int c = 0; c < kQ; c++) {
          const int xo = j0 + c0 + c - R;
          if (xo >= 0 && xo < w) out[(size_t)xo * kN + t] = b[0][c];
        }
      }
    }
    // carry the last columns over; read before the next step's vertical pass overwrites them
    const float2 z0 = pair_at(vt[role & 1][t], kCols), z1 = pair_at(vt[role & 1][t], kCols + 2);
    __syncthreads();
    if (role < 2) {
      put_pair(vt[role][t], 0, z0.x, z0.y);
      put_pair(vt[role][t], 2, z1.x, z1.y);
    }
  }
  if (role == 0 && y0 + t < h && sad && !out)
    rows[(size_t)f * h + y0 + t] = sum.value(exact);
}

// ---- float_adm --------------------------------------------------------------------

// One level: adm_dwt2_s of both images -> adm_decouple_s -> adm_csf_s -> adm_cm_s and
// adm_csf_den_scale_s, row sums of the region's cube terms -> rows (6, n, rh); band a of both
// images -> low (2n, hb, wb) unless null.
//
// A block computes 32 band rows and sums the inner 30 (adm_cm_s looks one row up and down); a step
// takes 64 input columns to 32 band columns, one column behind for the dwt and one more for
// adm_cm_s.  All eight warps share every stage:
//   vertical    an image, eight band rows: a lane has two columns
//   horizontal  an image, the low or high rows, half of the columns
//   the rest    four columns
constexpr int kInner = kN - 2;

// ADM_CM_THRESH_S_I_J of one band: v, the neighbours in order; c, |csf| at the centre.
// All are >= 0, so the starts at 0.0f change nothing.  WIDE: in double, as written in libvmaf;
// else `tie` where the shortcut cannot decide a rounding
template <bool WIDE>
__device__ __forceinline__ float neighbours(const float* v, float c, bool& tie) {
  float s = fa(fa(fa(v[0], v[1]), v[2]), v[3]);
  if (WIDE)
    s = __double2float_rn(__dadd_rn((double)s, __dmul_rn(kOneBy15, (double)c)));
  else
    s = add_mul_dconst(s, c, tie);
  return fa(fa(fa(fa(s, v[4]), v[5]), v[6]), v[7]);
}

template <int DT>
__global__ void __launch_bounds__(256, 2) adm_kernel(const In xr, const In yr, int h, int w, int hb,
                                                    int wb, int top, int left, int level,
                                                    const VArgs a, const Split sp,
                                                    const uint32_t* tab, float* low,
                                                    double* rows, int n, bool exact) {
  typedef typename Elem<DT>::T T;
  typedef typename Two<DT>::T T2;
  constexpr int kO = 4, kQ = 8;  // columns 1..3 of a tile: the last three of the step before
  // image * 2 + (0 low, 1 high): the vertical pass; then its low and high band interleaved; then,
  // but for band a, the terms: the denominator's in the first image, the numerator's in the other
  alignas(8) __shared__ float vt[4][kN][kO + kCols + 2];
  alignas(8) __shared__ float flt[3][kN][kP];  // |csf| / 30, two columns carried over
  __shared__ short ry[2 * kN + 2];  // the input rows, from the tile's first on
  const int f = blockIdx.y / sp.segs, y0 = blockIdx.x * kInner - 1;  // band row of tile row 0
  const int role = threadIdx.x >> 5, t = threadIdx.x & 31;
  const int rh = hb - 2 * top, right = wb - left;
  const float rf[3] = {a.rf[level][0], a.rf[level][0], a.rf[level][1]};
  const int in0 = 2 * y0 - 1;
  if (threadIdx.x < 2 * kN + 2) ry[threadIdx.x] = (short)(mir_dwt(in0 + threadIdx.x, h) - in0);
  Sum s0, s1;
  s0.clear();
  s1.clear();
  // |csf| and |restored| of the four columns; the last one's of the step before
  float ca[4][3], rs[4][3], ca_old[3], rs_old[3];
#pragma unroll
  for (int b = 0; b < 3; b++) ca_old[b] = rs_old[b] = 0.0f;
  __syncthreads();
  int first, steps;
  piece((wb + 2 + kN - 1) / kN, sp.segs, blockIdx.y % sp.segs, first, steps);
  const int start = max(first - 1, 0);
  const int rw = right - left;
  // terms of band column x: out + x * kN
  float* const out =
      sp.terms ? sp.terms + (((size_t)f * gridDim.x + blockIdx.x) * rw - left) * kN : nullptr;
  const size_t map = (size_t)n * gridDim.x * rw * kN;
  const int y = y0 + t;
  const bool inside = t >= 1 && t <= kInner && y >= top && y < hb - top;
  // ADM_CM_THRESH_S_*: -1 -> 1, n -> n - 1
  const int up = y == 0 ? t + 1 : max(t - 1, 0), dn = y == hb - 1 ? t : min(t + 1, kN - 1);
  // the row sums' warps: den h and d, den v, num h and d, num v
  const int ks = role == 0 ? 3 : role == 1 ? 4 : role == 2 ? 0 : 1;
  const size_t o0 = ((size_t)ks * n + f) * rh + (y - top), o1 = o0 + (size_t)2 * n * rh;
  const bool sums = role < 4 && !out;
  for (int u = start;; u++) {
    const int j0 = u * kN;
    if (sums && u > first) {
      // the terms of the step before
      const float* row = vt[(role & 2) + 1 - (role & 1)][t] + kO;
      const int off = j0 - kN - (role < 2 ? 1 : 2);  // column of slot 0
      const int lo = max(0, left - off), hi = min(kN, right - off);
      if (role & 1)
        add_row<2>(s0, row + 1, lo, hi, exact);
      else
        add_rows(s0, s1, row, lo, hi, exact);
    }
    if (u == steps) break;
    {
      const int img = role >> 2, q = role & 3;
      const In in = img ? yr : xr;
      const char* row0 = column<DT>(in, f, 0);
      const int x = 2 * j0 + 2 * t;
      T s[2 * kQ + 2][2];
      if (2 * j0 + kCols <= w && (((size_t)row0 | (size_t)in.rs) & (sizeof(T2) - 1)) == 0) {
        const char* col = row0 + (ptrdiff_t)x * (ptrdiff_t)sizeof(T);
        T2 z[2 * kQ + 2];
#pragma unroll
        for (int i = 0; i < 2 * kQ + 2; i++)
          z[i] = load_at<T2>(col, in0 + ry[2 * kQ * q + i], in.rs);
#pragma unroll
        for (int i = 0; i < 2 * kQ + 2; i++) split(z[i], s[i]);
      } else {
        const char* c0 = column<DT>(in, f, mir_dwt(x, w));
        const char* c1 = column<DT>(in, f, mir_dwt(x + 1, w));
#pragma unroll
        for (int i = 0; i < 2 * kQ + 2; i++) {
          const int r = in0 + ry[2 * kQ * q + i];
          s[i][0] = load_at<T>(c0, r, in.rs);
          s[i][1] = load_at<T>(c1, r, in.rs);
        }
      }
      float acc[2][kQ][2];
#pragma unroll
      for (int i = 0; i < 2 * kQ + 2; i++) {
        const float v[2] = {units<DT>(in, s[i][0]), units<DT>(in, s[i][1])};
#pragma unroll
        for (int k = i & 1; k < 4; k += 2) {
          const int r = (i - k) / 2;
          if (i < k || r >= kQ) continue;
#pragma unroll
          for (int e = 0; e < 2; e++) {
            const float pl = fm(a.lo[k], v[e]), ph = fm(a.hi[k], v[e]);
            acc[0][r][e] = k ? fa(acc[0][r][e], pl) : pl;
            acc[1][r][e] = k ? fa(acc[1][r][e], ph) : ph;
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int r = 0; r < kQ; r++) {
#pragma unroll
        for (int g = 0; g < 2; g++)
          put_pair(vt[2 * img + g][kQ * q + r], kO + 2 * t, acc[g][r][0], acc[g][r][1]);
      }
      __syncthreads();
    }
    {
      // slot p of the tile will be band column j0 + p - 1, from input columns 2 * (j0 + p) - 3 on
      const int half = role & 1, at = kN * half;
      float* row = vt[role >> 1][t];
      float v[kN + 4], ol[kN / 2], oh[kN / 2];
#pragma unroll
      for (int i = 0; i < kN + 4; i += 2) {
        const float2 z = pair_at(row, at + i);
        v[i] = z.x;
        v[i + 1] = z.y;
      }
      if (u == 0 && !half) v[3] = v[5];  // column -1 is column 1
#pragma unroll
      for (int i = 0; i < kN / 2; i++) {
        const float* z = v + 1 + 2 * i;
        ol[i] = fm(a.lo[0], z[0]);
        oh[i] = fm(a.hi[0], z[0]);
#pragma unroll
        for (int k = 1; k < 4; k++) {
          ol[i] = fa(ol[i], fm(a.lo[k], z[k]));
          oh[i] = fa(oh[i], fm(a.hi[k], z[k]));
        }
      }
      __syncthreads();
#pragma unroll
      for (int i = 0; i < kN / 2; i++) put_pair(row, kO + at + 2 * i, ol[i], oh[i]);
      if (half) {
        row[1] = v[kN + 1];
        put_pair(row, 2, v[kN + 2], v[kN + 3]);
      }
      __syncthreads();
    }
    // the next level's input, lanes along the rows
    if (low && u >= first) {
      const int x = j0 + t - 1, img = role & 1;
      if (x >= 0 && x < wb) {
        float* o = low + ((ptrdiff_t)(2 * f + img) * hb + y0 + 1 + (role >> 1)) * wb + x;
#pragma unroll 4
        for (int r = 1 + (role >> 1); r <= kInner; r += 4) {
          if (y0 + r < hb) *o = vt[2 * img][r][kO + 2 * t];
          o += (ptrdiff_t)4 * wb;
        }
      }
    }
#pragma unroll 1
    for (int g = 0; g < 4; g += 2) {
      // two columns side by side: the arithmetic is one long dependency chain, and a second one
      // gives the warp something to issue meanwhile
      const int p0 = 4 * role + g;
      float o3[2][3], t3[2][3], fl[2][3], cc[2][3], rr[2][3];
      bool tie = false;
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const int c = kO + 2 * (p0 + k);
        const float2 oz = pair_at(vt[1][t], c), tz = pair_at(vt[3][t], c);
        o3[k][0] = oz.x;
        o3[k][1] = vt[0][t][c + 1];
        o3[k][2] = oz.y;
        t3[k][0] = tz.x;
        t3[k][1] = vt[2][t][c + 1];
        t3[k][2] = tz.y;
      }
      float q[2][3];
      ratios(t3, o3, a.adm_eps, tab, a.rcp_bits, q);
#pragma unroll
      for (int k = 0; k < 2; k++) {
        const float *o = o3[k], *d = t3[k];
        const float ot_dp = fa(fm(o[0], d[0]), fm(o[1], d[1]));
        const float o_mag = fa(fm(o[0], o[0]), fm(o[1], o[1]));
        const float t_mag = fa(fm(d[0], d[0]), fm(d[1], d[1]));
        const bool flag = (ot_dp >= 0.0f) & (fm(ot_dp, ot_dp) >= fm(fm(a.cos1, o_mag), t_mag));
#pragma unroll
        for (int b = 0; b < 3; b++) {
          const float rst = restore(q[k][b], o[b], d[b], flag, a.adm_egl, a.adm_egl_f);
          cc[k][b] = fabsf(fm(rf[b], fs(d[b], rst)));
          rr[k][b] = fabsf(fm(rst, rf[b]));
          fl[k][b] = mul_dconst(cc[k][b], tie);
        }
      }
      if (tie) {
#pragma unroll
        for (int b = 0; b < 6; b++)
          fl[b / 3][b % 3] = __double2float_rn(__dmul_rn(kOneBy30, (double)cc[b / 3][b % 3]));
      }
#pragma unroll
      for (int b = 0; b < 3; b++) put_pair(flt[b][t], 2 + p0, fl[0][b], fl[1][b]);
#pragma unroll
      for (int k = 0; k < 2; k++) {
        float d3[3];
#pragma unroll
        for (int b = 0; b < 3; b++) {
          const float dv = fabsf(fm(rf[b], o3[k][b]));
          d3[b] = fm(fm(dv, dv), dv);
        }
        if (!out) {
          const int c = kO + 2 * (p0 + k);
          put_pair(vt[1][t], c, d3[0], d3[2]);
          vt[0][t][c + 1] = d3[1];
        } else {
          const int x = j0 + p0 + k - 1;
          if (inside && x >= left && x < right && u >= first) {
#pragma unroll
            for (int b = 0; b < 3; b++) out[(ptrdiff_t)x * kN + t + (3 + b) * map] = d3[b];
          }
        }
      }
#pragma unroll
      for (int k = 0; k < 2; k++) {
#pragma unroll
        for (int b = 0; b < 3; b++) {
          if (g == 0) {
            ca[k][b] = cc[k][b];
            rs[k][b] = rr[k][b];
          } else {
            ca[2 + k][b] = cc[k][b];
            rs[2 + k][b] = rr[k][b];
          }
        }
      }
    }
    if (role == 7) {
      // slot 31 lacks its right neighbour: the last warp takes the one of the step before
#pragma unroll
      for (int b = 0; b < 3; b++) {
        const float c = ca[3][b], r = rs[3][b];
        ca[3][b] = ca_old[b];
        rs[3][b] = rs_old[b];
        ca_old[b] = c;
        rs_old[b] = r;
      }
    }
    __syncthreads();
    // the masking threshold and the numerator, for slots p0 .. p0 + 2 and p3
    if (u >= first) {
      const int p0 = 4 * role, p3 = role == 7 ? -1 : p0 + 3;
      float v[4][3][8];
#pragma unroll
      for (int b = 0; b < 3; b++) {
#pragma unroll
        for (int i = 0; i < 3; i++) {
          const float* z = flt[b][i == 0 ? up : i == 1 ? t : dn];
          float c[10];
#pragma unroll
          for (int k = 0; k < 3; k++) {
            const float2 e = pair_at(z, p0 + 2 * k);
            c[2 * k] = e.x;
            c[2 * k + 1] = e.y;
          }
          const float2 e0 = pair_at(z, p3 + 1), e1 = pair_at(z, p3 + 3);
          c[6] = e0.x;
          c[7] = e0.y;
          c[8] = e1.x;
#pragma unroll
          for (int k = 0; k < 4; k++) {
            const float *m = k < 3 ? c + k + 1 : c + 6;
            const float l = m[0], r = m[2];
            if (i == 0) {
              v[k][b][0] = l;
              v[k][b][1] = m[1];
              v[k][b][2] = r;
            } else if (i == 1) {
              v[k][b][3] = l;
              v[k][b][4] = r;
            } else {
              v[k][b][5] = l;
              v[k][b][6] = m[1];
              v[k][b][7] = r;
            }
          }
        }
      }
      if (j0 - 1 + p0 <= 0 || j0 + 3 + p0 >= wb) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
          const int x = j0 - 1 + (k < 3 ? p0 + k : p3);
          if (x == 0 || x == wb - 1) {
#pragma unroll
            for (int b = 0; b < 3; b++) {
              float* z = v[k][b];
              if (x == 0) {
                z[0] = z[2];
                z[3] = z[4];
                z[5] = z[7];
              }
              if (x == wb - 1) {
                z[2] = z[1];
                z[4] = flt[b][t][3 + (k < 3 ? p0 + k : p3) - 1];
                z[7] = z[6];
              }
            }
          }
        }
      }
#pragma unroll
      for (int g = 0; g < 4; g += 2) {
        float thr[2];
        bool tie = false;
#pragma unroll
        for (int k = 0; k < 2; k++) {
#pragma unroll
          for (int b = 0; b < 3; b++) {
            const float s = neighbours<false>(v[g + k][b], ca[g + k][b], tie);
            thr[k] = b ? fa(thr[k], s) : s;
          }
        }
        if (tie) {
#pragma unroll
          for (int k = 0; k < 2; k++) {
#pragma unroll
            for (int b = 0; b < 3; b++) {
              const float s = neighbours<true>(v[g + k][b], ca[g + k][b], tie);
              thr[k] = b ? fa(thr[k], s) : s;
            }
          }
        }
#pragma unroll
        for (int k = 0; k < 2; k++) {
          const int p = g + k < 3 ? p0 + g + k : p3;
          float nu[3];
#pragma unroll
          for (int b = 0; b < 3; b++) {
            const float e = fs(rs[g + k][b], thr[k]), z = e < 0.0f ? 0.0f : e;
            nu[b] = fm(fm(z, z), z);
          }
          if (!out) {
            const int c = kO + 2 * (p + 1);
            put_pair(vt[3][t], c, nu[0], nu[2]);
            vt[2][t][c + 1] = nu[1];
          } else {
            const int x = j0 + p - 1;
            if (inside && x >= left && x < right) {
#pragma unroll
              for (int b = 0; b < 3; b++) out[(ptrdiff_t)x * kN + t + b * map] = nu[b];
            }
          }
        }
      }
    }
    __syncthreads();
    if (role >= 5) put_pair(flt[role - 5][t], 0, flt[role - 5][t][kN], flt[role - 5][t][kN + 1]);
  }
  if (sums && inside) {
    rows[o0] = s0.value(exact);
    if (!(role & 1)) rows[o1] = s1.value(exact);
  }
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
    if (t < 0.95 * least) {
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
      S.segs = pieces(S.bands * n, (wb + 2 + kN - 1) / kN, sms, 6, 2, 2.0);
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
    S.segs = pieces(S.bands * n, (w + 2 + kCols - 1) / kCols, sms, 1, 3, 2.5);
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
      const int vt = kVifW * 32;
      if (s == 0 && dtype == 0)
        vif_kernel<17, 9, kU8><<<grid, vt, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 0 && dtype < 4)
        vif_kernel<17, 9, kI16><<<grid, vt, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 0)
        vif_kernel<17, 9, kF32><<<grid, vt, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 1)
        vif_kernel<9, 5, kUnits><<<grid, vt, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else if (s == 2)
        vif_kernel<5, 3, kUnits><<<grid, vt, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
      else
        vif_kernel<3, 0, kUnits><<<grid, vt, 0, st>>>(xr, yr, S.h, S.w, a, sp, down, rw, n, exact);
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
      motion_kernel<kU8><<<grid, 256, 0, st2>>>(xr0, h, w, a, sp, prev_blur, blur_last, rw, exact);
    else if (dtype < 4)
      motion_kernel<kI16><<<grid, 256, 0, st2>>>(xr0, h, w, a, sp, prev_blur, blur_last, rw, exact);
    else
      motion_kernel<kF32><<<grid, 256, 0, st2>>>(xr0, h, w, a, sp, prev_blur, blur_last, rw, exact);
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

// The features from the sums fav_cuda_vmaf left (copied to the host): 11 rows of n doubles, adm2,
// adm_scale0..3, motion, motion2, vif_scale0..3, of which only those `flags` asks for are written.
// As libvmaf's compute_adm / compute_motion / compute_vif: float sums, the C library's powf.
// first: frame 0 begins a clip and has no motion.
FA_API void fav_cuda_vmaf_finish(const double* raw, int n, int h, int w, int flags, int first,
                                 double* out) {
  const float third = (float)(1.0 / 3.0);
  float noise[4];
  for (int l = 0, lh = h, lw = w; l < 4; l++) {
    lh = (lh + 1) / 2;
    lw = (lw + 1) / 2;
    const double area = (double)(lw - 2 * vmc::adm_border(lw)) * (lh - 2 * vmc::adm_border(lh));
    noise[l] = powf((float)(area * 0.03125), third);
  }
  const double limit = 1e-10 * ((double)w * h) / (1920.0 * 1080.0);
  for (int f = 0; f < n; f++) {
    const double* p = raw + (size_t)f * vmc::kOut;
    double* o = out + f;
    if (flags & 2) {
      double num = 0.0, den = 0.0;
      for (int l = 0; l < 4; l++) {
        float q[6];
        for (int k = 0; k < 6; k++) q[k] = powf((float)p[8 + 6 * l + k], third) + noise[l];
        const float a = q[0] + q[1], b = q[3] + q[4];
        const double nu = (double)(a + q[2]), de = (double)(b + q[5]);
        num += nu;
        den += de;
        o[(size_t)(1 + l) * n] = nu / de;
      }
      if (num < limit) num = 0.0;
      if (den < limit) den = 0.0;
      o[0] = den == 0.0 ? 1.0 : num / den;
    }
    if (flags & 4)
      o[(size_t)5 * n] = first && !f ? 0.0 : (double)((float)p[32] / (float)((double)w * h));
    if (flags & 1)
      for (int s = 0; s < 4; s++)
        o[(size_t)(7 + s) * n] = (double)(float)p[2 * s] / (double)(float)p[2 * s + 1];
  }
  if (flags & 4) {
    const double* m = out + (size_t)5 * n;
    for (int f = 0; f < n; f++) {
      double v = m[f];
      if (f + 1 < n && !(v <= m[f + 1]) && v == v) v = m[f + 1];  // a NaN stays one
      out[(size_t)6 * n + f] = v;
    }
  }
}

// libsvm's svm_predict for an RBF nu-SVR, per column of x: feature i is slope[i] * x[row[i]] +
// icpt[i]; sv (nsv, nf)
FA_API void fav_cuda_vmaf_svr(const double* x, int n, const int* row, const double* slope,
                              const double* icpt, int nf, const double* sv, const double* coef,
                              int nsv, double gamma, double rho, double* out) {
  for (int f = 0; f < n; f++) {
    double sum = 0.0;
    for (int s = 0; s < nsv; s++) {
      double q = 0.0;
      for (int i = 0; i < nf; i++) {
        const double d = slope[i] * x[(size_t)row[i] * n + f] + icpt[i] - sv[(size_t)s * nf + i];
        q += d * d;
      }
      sum += coef[s] * exp(-gamma * q);
    }
    out[f] = sum - rho;
  }
}

}  // extern "C"

#endif
