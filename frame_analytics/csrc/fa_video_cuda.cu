// frame_analytics -- CUDA kernels for the video-coding metrics (CAMBI, VMAF, and
// XPSNR in fa_video_xpsnr_cuda.h).
//
// A separate library from fa_cuda.cu (fa_video_cuda), loaded by
// frame_analytics/_video_native.py.  Same C-ABI conventions as fa_abi.h.
//
// CAMBI c-values.  libvmaf keeps one histogram per image column (counts of
// each grey level in the window around that column, for the current row) and
// slides it down the image.  Here one thread owns one output column and keeps
// *its* column of that histogram in shared memory, laid out [level][thread]
// so a warp's 32 counters for one level are 32 consecutive halfwords.  Each
// thread only ever touches its own column, so there are no atomics and no
// barriers; per output row it removes the window row that left and adds the
// one that entered (skipping pixels whose level did not change, as libvmaf's
// uh_slide does) and evaluates its pixel.  Blocks cover a strip of columns and
// a band of rows; a band seeds its histograms from the window above its first
// row.  Counts are exact integers, and the one float step -- (float)(w*p0*pm)
// times the correctly rounded reciprocal of (p0+pm) -- is libvmaf's, so the
// c-value maps are bit-identical to libvmaf's.
//
// Input `vm` is the per-pixel histogram row: (level - band_base) for masked
// in-band pixels, 0xFFFF for everything else -- built by the caller.

#include "fa_abi.h"
#include "fa_video_xpsnr_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>
#include <limits>

#define FAV_ABI_VERSION 3

namespace {

struct CambiArgs {
  int h, w, pad, nd, vlt, base, size, rows, cap;
  int tvi[32];
  int wt[32];
};

// one warp per block: threads own consecutive output columns
constexpr int kThreads = 32;

__device__ __forceinline__ void slide_add(uint16_t* hist, const uint16_t* __restrict__ row,
                                          int jl, int jr, unsigned plo, unsigned cap, int t) {
  for (int j = jl; j < jr; j++) {
    const unsigned v = (unsigned)__ldg(row + j) - plo;
    if (v < cap) hist[v * kThreads + t]++;
  }
}

__device__ __forceinline__ void slide_sub(uint16_t* hist, const uint16_t* __restrict__ row,
                                          int jl, int jr, unsigned plo, unsigned cap, int t) {
  for (int j = jl; j < jr; j++) {
    const unsigned v = (unsigned)__ldg(row + j) - plo;
    if (v < cap) hist[v * kThreads + t]--;
  }
}

// c-values of the rows [r0, r1) x a 32-column strip.  The histogram holds
// `cap` levels; the block first finds the level range [lo, hi] present in its
// whole input region (strip + window), and when that is wider than `cap`
// makes several passes, each counting levels [plo, plo + cap) and serving the
// centre pixels whose +/- num_diffs neighbourhood falls inside that window.
// Levels outside [lo, hi] are absent from every window of this block, so
// treating them as zero is exact.
__global__ void __launch_bounds__(kThreads) cambi_cvalues_kernel(
    const uint16_t* __restrict__ vm, float* __restrict__ out, const CambiArgs a) {
  extern __shared__ uint16_t hist[];  // [cap][32]
  const int t = threadIdx.x;
  const int c0 = blockIdx.x * kThreads;
  const int c = c0 + t;
  const int r0 = blockIdx.y * a.rows;
  const int r1 = min(a.h, r0 + a.rows);
  if (r0 >= r1) return;
  const size_t plane = (size_t)a.h * a.w;
  const uint16_t* V = vm + (size_t)blockIdx.z * plane;
  float* O = out + (size_t)blockIdx.z * plane;
  const unsigned size = (unsigned)a.size;

  // level range of the region (whole warp cooperates; 0xFFFF = not counted)
  const int rr0 = max(r0 - a.pad, 0), rr1 = min(r1 + a.pad, a.h);
  const int cc0 = max(c0 - a.pad, 0), cc1 = min(c0 + kThreads + a.pad, a.w);
  unsigned lo = 0xFFFFu, hi = 0u;
  for (int r = rr0; r < rr1; r++) {
    const uint16_t* row = V + (size_t)r * a.w;
    for (int j = cc0 + t; j < cc1; j += kThreads) {
      const unsigned v = __ldg(row + j);
      if (v < size) {
        lo = min(lo, v);
        hi = max(hi, v);
      }
    }
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    lo = min(lo, __shfl_xor_sync(0xFFFFFFFFu, lo, o));
    hi = max(hi, __shfl_xor_sync(0xFFFFFFFFu, hi, o));
  }
  if (c >= a.w) return;  // no barriers below
  if (lo > hi) {         // nothing counted anywhere near: all zero
    for (int r = r0; r < r1; r++) O[(size_t)r * a.w + c] = 0.0f;
    return;
  }
  const int jl = max(c - a.pad, 0);
  const int jr = min(c + a.pad + 1, a.w);
  const unsigned cap = (unsigned)a.cap;
  const int stride = a.cap - 2 * a.nd;   // > 0 by construction

  for (int plo = (int)lo;; plo += stride) {
    const int phi = plo + a.cap;
    const int srv_lo = (plo == (int)lo) ? (int)lo : plo + a.nd;
    const bool last = phi > (int)hi;
    const int srv_hi = last ? (int)hi + 1 : phi - a.nd;

    for (unsigned l = 0; l < cap; l++) hist[l * kThreads + t] = 0;
    for (int r = max(r0 - a.pad, 0); r < min(r0 + a.pad, a.h); r++)
      slide_add(hist, V + (size_t)r * a.w, jl, jr, (unsigned)plo, cap, t);

    for (int r = r0; r < r1; r++) {
      const int sub = (r > r0 && r - a.pad - 1 >= 0) ? r - a.pad - 1 : -1;
      const int add = (r + a.pad < a.h) ? r + a.pad : -1;
      if (sub >= 0 && add >= 0) {
        const uint16_t* rs = V + (size_t)sub * a.w;
        const uint16_t* ra = V + (size_t)add * a.w;
#pragma unroll 4
        for (int j = jl; j < jr; j++) {
          const unsigned vs = __ldg(rs + j);
          const unsigned va = __ldg(ra + j);
          if (vs != va) {
            const unsigned ds = vs - (unsigned)plo, da = va - (unsigned)plo;
            if (ds < cap) hist[ds * kThreads + t]--;
            if (da < cap) hist[da * kThreads + t]++;
          }
        }
      } else if (add >= 0) {
        slide_add(hist, V + (size_t)add * a.w, jl, jr, (unsigned)plo, cap, t);
      } else if (sub >= 0) {
        slide_sub(hist, V + (size_t)sub * a.w, jl, jr, (unsigned)plo, cap, t);
      }

      const unsigned v = __ldg(V + (size_t)r * a.w + c);
      const bool served = v < size && (int)v >= srv_lo && (int)v < srv_hi;
      if (served) {
        const int value = (int)v + a.base + a.nd;
        const int cv = (int)v - plo;
        const unsigned p0 = hist[cv * kThreads + t];
        float best = 0.0f;
        for (int d = 0; d < a.nd; d++) {
          if (value <= a.tvi[d] && value + d + 1 > a.vlt) {
            const int i1 = cv + d + 1;
            const int i2 = cv - d - 1;
            const unsigned p1 = i1 < a.cap ? hist[i1 * kThreads + t] : 0u;
            const unsigned p2 = i2 >= 0 ? hist[i2 * kThreads + t] : 0u;
            const unsigned pm = p1 > p2 ? p1 : p2;
            const float num = (float)(int)(a.wt[d] * p0 * pm);
            const float val = __fmul_rn(num, __fdiv_rn(1.0f, (float)(pm + p0)));
            if (val > best) best = val;
          }
        }
        O[(size_t)r * a.w + c] = best;
      } else if (plo == (int)lo && !(v < size)) {
        O[(size_t)r * a.w + c] = 0.0f;
      }
    }
    if (last) break;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// per-pixel stages: 10-bit conversion + resize + anti-dither, spatial mask,
// and per scale decimate + mode filter + histogram-row encoding
// ---------------------------------------------------------------------------

namespace {

template <typename S>
__device__ __forceinline__ unsigned to10(const S* src, size_t idx, int up, int down,
                                         unsigned rnd) {
  return ((((unsigned)src[idx]) << up) + rnd) >> down;
}

template <typename S>
__global__ void cambi_preprocess_kernel(const S* __restrict__ src, int in_h, int in_w,
                                        int16_t* __restrict__ out, int h, int w,
                                        const int* __restrict__ iy, const int* __restrict__ ix,
                                        int up, int down, int anti_dither) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  const int f = blockIdx.z;
  if (c >= w) return;
  const S* s = src + (size_t)f * in_h * in_w;
  const unsigned rnd = down ? (1u << (down - 1)) : 0u;
  auto at = [&](int rr, int cc) -> unsigned {
    const int sr = iy ? iy[rr] : rr;
    const int sc = ix ? ix[cc] : cc;
    return to10(s, (size_t)sr * in_w + sc, up, down, rnd);
  };
  unsigned v = at(r, c);
  if (anti_dither) {
    const bool lr = r == h - 1, lc = c == w - 1;
    if (!lr && !lc)
      v = (v + at(r, c + 1) + at(r + 1, c) + at(r + 1, c + 1)) >> 2;
    else if (!lr)
      v = (v + at(r + 1, c)) >> 1;
    else if (!lc)
      v = (v + at(r, c + 1)) >> 1;
  }
  out[((size_t)f * h + r) * w + c] = (int16_t)v;
}

// horizontal 7-sums of the zero-derivative indicator (zero outside the image)
__global__ void cambi_deriv_hsum_kernel(const int16_t* __restrict__ img, uint8_t* __restrict__ hs,
                                        int h, int w) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (c >= w) return;
  const int16_t* row = img + ((size_t)blockIdx.z * h + r) * w;
  const int16_t* nxt = r + 1 < h ? row + w : nullptr;
  int s = 0;
  for (int dc = -3; dc <= 3; dc++) {
    const int cc = c + dc;
    if (cc < 0 || cc >= w) continue;
    const int16_t v = row[cc];
    const bool hz = cc == w - 1 || v == row[cc + 1];
    const bool vt = nxt == nullptr || v == nxt[cc];
    s += (hz && vt) ? 1 : 0;
  }
  hs[((size_t)blockIdx.z * h + r) * w + c] = (uint8_t)s;
}

__global__ void cambi_mask_vsum_kernel(const uint8_t* __restrict__ hs, uint8_t* __restrict__ mask,
                                       int h, int w, int mask_index) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  if (c >= w) return;
  const uint8_t* p = hs + (size_t)blockIdx.z * h * w;
  int s = 0;
  for (int dr = -3; dr <= 3; dr++) {
    const int rr = r + dr;
    if (rr >= 0 && rr < h) s += p[(size_t)rr * w + c];
  }
  mask[((size_t)blockIdx.z * h + r) * w + c] = s > mask_index ? 1 : 0;
}

__device__ __forceinline__ int mode3(int a, int b, int c) {
  if (a == b || a == c) return a;
  if (b == c) return b;
  return min(min(a, b), c);
}

// x(r, c) = prev(r << dec, c << dec); out = libvmaf filter_mode(x);
// vm = (out - base) where mask(r << mstep_log, ...) and in band, else 0xFFFF
__global__ void cambi_scale_kernel(const int16_t* __restrict__ prev, int prev_h, int prev_w,
                                   int dec, const uint8_t* __restrict__ mask0, int mh, int mw,
                                   int mshift, int16_t* __restrict__ filt,
                                   uint16_t* __restrict__ vm, int h, int w, int base, int size) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  const int r = blockIdx.y;
  const int f = blockIdx.z;
  if (c >= w) return;
  const int16_t* P = prev + (size_t)f * prev_h * prev_w;
  auto x = [&](int rr, int cc) -> int {
    return P[(size_t)(rr << dec) * prev_w + (cc << dec)];
  };
  auto hz = [&](int rr) -> int {
    if (c == 0 || c == w - 1) return x(rr, c);
    return mode3(x(rr, c - 1), x(rr, c), x(rr, c + 1));
  };
  int v;
  if (r == 0 || r == h - 1)
    v = x(r, c);
  else
    v = mode3(hz(r - 1), hz(r), hz(r + 1));
  const size_t o = ((size_t)f * h + r) * w + c;
  filt[o] = (int16_t)v;
  const bool m = mask0[((size_t)f * mh + ((size_t)r << mshift)) * mw + ((size_t)c << mshift)] != 0;
  const unsigned d = (unsigned)(v - base);
  vm[o] = (m && d < (unsigned)size) ? (uint16_t)d : (uint16_t)0xFFFF;
}

inline dim3 grid_for(int w, int h, int n) { return dim3((w + 127) / 128, h, n); }

}  // namespace

extern "C" {

// src (n, in_h, in_w): dtype 0 = uint8, 1 = uint16/int16 bits, 2 = int32.
// iy / ix: device int32 nearest-neighbour indices or NULL.  out: (n, h, w) int16.
FA_API int fav_cuda_cambi_preprocess(const void* src, int dtype, int n, int in_h, int in_w,
                                     int bit_depth, int h, int w, const void* iy,
                                     const void* ix, int anti_dither, void* out,
                                     void* stream) {
  if (!src || !out) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || n > 65535 || h > 65535) return FA_E_SHAPE;
  const int up = bit_depth < 10 ? 10 - bit_depth : 0;
  const int down = bit_depth > 10 ? bit_depth - 10 : 0;
  cudaStream_t st = (cudaStream_t)stream;
  const int* jy = (const int*)iy;
  const int* jx = (const int*)ix;
  if (dtype == 0)
    cambi_preprocess_kernel<uint8_t><<<grid_for(w, h, n), 128, 0, st>>>(
        (const uint8_t*)src, in_h, in_w, (int16_t*)out, h, w, jy, jx, up, down, anti_dither);
  else if (dtype == 1)
    cambi_preprocess_kernel<uint16_t><<<grid_for(w, h, n), 128, 0, st>>>(
        (const uint16_t*)src, in_h, in_w, (int16_t*)out, h, w, jy, jx, up, down, anti_dither);
  else if (dtype == 2)
    cambi_preprocess_kernel<uint32_t><<<grid_for(w, h, n), 128, 0, st>>>(
        (const uint32_t*)src, in_h, in_w, (int16_t*)out, h, w, jy, jx, up, down, anti_dither);
  else
    return FA_E_DTYPE;
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

// img (n, h, w) int16 -> mask (n, h, w) uint8; scratch (n, h, w) uint8
FA_API int fav_cuda_cambi_mask(const void* img, int n, int h, int w, int mask_index,
                               void* scratch, void* mask, void* stream) {
  if (!img || !scratch || !mask) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || n > 65535 || h > 65535) return FA_E_SHAPE;
  cudaStream_t st = (cudaStream_t)stream;
  cambi_deriv_hsum_kernel<<<grid_for(w, h, n), 128, 0, st>>>((const int16_t*)img,
                                                             (uint8_t*)scratch, h, w);
  cambi_mask_vsum_kernel<<<grid_for(w, h, n), 128, 0, st>>>((const uint8_t*)scratch,
                                                            (uint8_t*)mask, h, w, mask_index);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

// one scale: (optionally 2x-decimated) mode filter of `prev`, plus vm rows
FA_API int fav_cuda_cambi_scale(const void* prev, int n, int prev_h, int prev_w, int dec,
                                const void* mask0, int mh, int mw, int mshift, void* filt,
                                void* vm, int h, int w, int band_base, int band_size,
                                void* stream) {
  if (!prev || !mask0 || !filt || !vm) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || n > 65535 || h > 65535) return FA_E_SHAPE;
  cambi_scale_kernel<<<grid_for(w, h, n), 128, 0, (cudaStream_t)stream>>>(
      (const int16_t*)prev, prev_h, prev_w, dec, (const uint8_t*)mask0, mh, mw, mshift,
      (int16_t*)filt, (uint16_t*)vm, h, w, band_base, band_size);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

}  // extern "C"

extern "C" {

FA_API int fav_cuda_abi_version(void) { return FAV_ABI_VERSION; }

// vm: (n, h, w) uint16 histogram rows (0xFFFF = not counted); out: (n, h, w)
// float32 c-values.  tvi_adj / weights: num_diffs host ints.  rows: output
// rows per block; cap: histogram levels held at once (> 2 * num_diffs).
FA_API int fav_cuda_cambi_cvalues(const void* vm, void* out, int n, int h, int w, int ws,
                                  int num_diffs, const int* tvi_adj, int vlt,
                                  const int* weights, int band_base, int band_size, int rows,
                                  int cap, void* stream) {
  if (!vm || !out || !tvi_adj || !weights) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || rows <= 0) return FA_E_SHAPE;
  if (num_diffs < 1 || num_diffs > 32 || band_size <= 0 || band_size >= 0xFFFF) return FA_E_ARG;
  if (n > 65535) return FA_E_SHAPE;
  if (cap > band_size) cap = band_size;
  if (cap <= 2 * num_diffs && cap < band_size) return FA_E_ARG;
  CambiArgs a;
  a.h = h;
  a.w = w;
  a.pad = ws >> 1;
  a.nd = num_diffs;
  a.vlt = vlt;
  a.base = band_base;
  a.size = band_size;
  a.rows = rows;
  a.cap = cap;
  for (int d = 0; d < 32; d++) {
    a.tvi[d] = d < num_diffs ? tvi_adj[d] : 0;
    a.wt[d] = d < num_diffs ? weights[d] : 0;
  }
  const size_t smem = (size_t)cap * kThreads * sizeof(uint16_t);
  cudaError_t e;
  if (smem > 48 * 1024) {
    e = cudaFuncSetAttribute(cambi_cvalues_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             (int)smem);
    if (e != cudaSuccess) return -(int)e;
  }
  const int bands = (h + rows - 1) / rows;
  if (bands > 65535) return FA_E_SHAPE;
  dim3 grid((w + kThreads - 1) / kThreads, bands, n);
  cambi_cvalues_kernel<<<grid, kThreads, smem, (cudaStream_t)stream>>>(
      (const uint16_t*)vm, (float*)out, a);
  e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

FA_API const char* fav_cuda_error_string(int code) {
  return cudaGetErrorString((cudaError_t)(code < 0 ? -code : code));
}

}  // extern "C"

// ===========================================================================
// VMAF (libvmaf 3.2 float_vif / float_adm / float_motion): per-frame
// accumulators, the same numbers as fa_video_cpu's fav_cpu_vmaf.
//
// Every rounding is spelled out (__fmul_rn / __fadd_rn / __fdiv_rn, the
// double ones where libvmaf promotes to double), so no FMA can creep in; the
// library is also built with -fmad=false.  libvmaf's rcp_s (the x86
// reciprocal estimate) comes from the host CPU as a table indexed by the top
// mantissa bits.  The sums are libvmaf's: per-pixel terms go to maps, one
// thread per row adds a row left to right, one thread per frame adds the row
// sums top to bottom.
// ===========================================================================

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
__device__ __forceinline__ int mir_cm(int i, int n) {
  i = i < 0 ? 1 : (i >= n ? n - 1 : i);  // ADM_CM_THRESH_S_*: -1 -> 1, n -> n - 1
  return i >= n ? n - 1 : i;
}

// a luma plane: raw code values (picture_copy) or float units
struct In {
  const void* p;
  int64_t fs, rs;
  float div;
};

template <int DT>
__device__ __forceinline__ float ld_in(const In& in, int f, int y, int x) {
  const int64_t o = (int64_t)f * in.fs + (int64_t)y * in.rs + x;
  float v;
  if (DT == 0)
    v = (float)__ldg((const uint8_t*)in.p + o);
  else if (DT == 1)
    v = (float)__ldg((const uint16_t*)in.p + o);
  else if (DT == 2)
    v = (float)__ldg((const int16_t*)in.p + o);
  else if (DT == 3)
    v = (float)__ldg((const int32_t*)in.p + o);
  else
    return __ldg((const float*)in.p + o);
  if (in.div != 1.0f) v = __fdiv_rn(v, in.div);
  return fa(v, -128.0f);
}

// ---- float_vif ------------------------------------------------------------

__device__ __forceinline__ float log2_approx(float x, const float* poly) {
  const unsigned u = __float_as_uint(x);
  const float base = (float)((int)((u & 0x7F800000u) >> 23) - 127);
  const float rem = __uint_as_float((u & 0x007FFFFFu) | 0x3F800000u);
  const float t = fs(rem, 1.0f);
  float var = 0.0f;
#pragma unroll
  for (int i = 0; i < 9; i++) var = fa(fm(var, t), poly[i]);
  return fa(base, var);
}

// GA102-class GPUs run FP64 at 1/64 of FP32, and these per-pixel double
// expressions dominated the kernels.  Each is evaluated as a float-float pair
// (error ~2^-45, far below the 2^-24 of the final float); unless that value
// lies within 2^-40 of a float rounding midpoint -- where libvmaf's double
// roundings could tip it -- rounding it gives libvmaf's float.  The rare
// near-ties (and exact powers of two) take the double path.

// a + b as an exact pair (TwoSum)
__device__ __forceinline__ void two_sum(float a, float b, float& s, float& e) {
  s = fa(a, b);
  const float bb = fs(s, a);
  e = fa(fs(a, fs(s, bb)), fs(b, bb));
}

// round(hi + lo) if no double rounding can tip it, else NaN
__device__ __forceinline__ float settle(float hi, float lo) {
  const float f = fa(hi, lo);
  const unsigned fb = __float_as_uint(f);
  const float dd = fa(fs(hi, f), lo);                                  // (hi + lo) - f
  const float half = fm(fs(__uint_as_float(fb + 1), f), 0.5f);         // half ulp above |f|
  const bool ok = (fb & 0x7FFFFFu) != 0 && (fb & 0x7F800000u) != 0 &&
                  (fb & 0x7F800000u) != 0x7F000000u &&
                  fs(half, fabsf(dd)) > fm(fabsf(f), 9.094947017729282e-13f);  // 2^-40
  return ok ? f : __int_as_float(0x7FC00000);
}

// (float)(1.0 + (double)p / ((double)sv + 2.0)), p >= 0, sv > 0
__device__ __forceinline__ float vif_num_arg(float p, float sv, double nsq) {
  if (p == 0.0f) return 1.0f;
  if (nsq == 2.0) {
    float dh, dl;
    two_sum(sv, 2.0f, dh, dl);
    const float qh = __fdiv_rn(p, dh);
    const float r = __fmaf_rn(-qh, dh, p);  // exact remainder
    const float ql = __fdiv_rn(fs(r, fm(qh, dl)), dh);
    float vh, e;
    two_sum(1.0f, qh, vh, e);
    const float f = settle(vh, fa(e, ql));
    if (f == f) return f;
  }
  return __double2float_rn(__dadd_rn(1.0, __ddiv_rn((double)p, __dadd_rn((double)sv, nsq))));
}

// (float)(1.0 + (double)s1 / nsq) for s1 >= nsq: with nsq = 2 the division is
// exact and (s1 < 2^29) the sum fits a double, so this is one float rounding
__device__ __forceinline__ float vif_den_arg(float s1, double nsq) {
  if (nsq == 2.0 && s1 < 536870912.0f) return fa(1.0f, fm(s1, 0.5f));
  return __double2float_rn(__dadd_rn(1.0, __ddiv_rn((double)s1, nsq)));
}

__device__ __forceinline__ void vif_stat(float mu1, float mu2, float xx, float yy, float xy,
                                         const VArgs& a, float& num, float& den) {
  const float eps = a.vif_eps;
  float s1 = fs(xx, fm(mu1, mu1));
  float s2 = fs(yy, fm(mu2, mu2));
  const float s12 = fs(xy, fm(mu1, mu2));
  s1 = cmax(s1, 0.0f);
  s2 = cmax(s2, 0.0f);
  float g = __fdiv_rn(s12, fa(s1, eps));
  float sv = fs(s2, fm(g, s12));
  if (s1 < eps) {
    g = 0.0f;
    sv = s2;
    s1 = 0.0f;
  }
  if (s2 < eps) {
    g = 0.0f;
    sv = 0.0f;
  }
  if (g < 0.0f) {
    sv = s2;
    g = 0.0f;
  }
  sv = cmax(sv, eps);
  g = cmin(g, a.vif_egl_f);
  // libvmaf computes both logs, then zeroes num where sigma12 < 0, then
  // overrides both where sigma1_sq < sigma_nsq; skipping the overridden
  // computations gives the same values
  if ((double)s1 < a.nsq) {
    num = fs(1.0f, fm(s2, a.smi));
    den = 1.0f;
    return;
  }
  den = log2_approx(vif_den_arg(s1, a.nsq), a.poly);
  num = s12 < 0.0f ? 0.0f : log2_approx(vif_num_arg(fm(fm(g, g), s1), sv, a.nsq), a.poly);
}

constexpr int kVT = 32;  // tile width
constexpr int kVH = 16;  // tile height

// per-pixel VIF num/den maps of one scale; grid (w/32, h/16, n)
template <int FW, int DT>
__global__ void __launch_bounds__(256) vif_stat_kernel(In xr, In yr, int h, int w, int s,
                                                      const VArgs a, float* tnum, float* tden) {
  constexpr int R = FW / 2, IW = kVT + 2 * R, IH = kVH + 2 * R;
  __shared__ float sx[IH][IW], sy[IH][IW];
  __shared__ float sv[5][kVH][IW];
  const int f = blockIdx.z, c0 = blockIdx.x * kVT, r0 = blockIdx.y * kVH;
  const int tid = threadIdx.x;
  const float* fk = a.vf[FW == 17 ? 0 : FW == 9 ? 1 : FW == 5 ? 2 : 3];  // static: constant operands
  for (int i = tid; i < IH * IW; i += 256) {
    const int ly = i / IW, lx = i - ly * IW;
    const int y = mir_vif(r0 - R + ly, h), x = mir_vif(c0 - R + lx, w);
    sx[ly][lx] = ld_in<DT>(xr, f, y, x);
    sy[ly][lx] = ld_in<DT>(yr, f, y, x);
  }
  __syncthreads();
  for (int i = tid; i < kVH * IW; i += 256) {
    const int ty = i / IW, lx = i - ty * IW;
    float a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f;
#pragma unroll
    for (int k = 0; k < FW; k++) {
      const float x = sx[ty + k][lx], y = sy[ty + k][lx], c = fk[k];
      a1 = fa(a1, fm(c, x));
      a2 = fa(a2, fm(c, y));
      a3 = fa(a3, fm(c, fm(x, x)));
      a4 = fa(a4, fm(c, fm(y, y)));
      a5 = fa(a5, fm(c, fm(x, y)));
    }
    sv[0][ty][lx] = a1;
    sv[1][ty][lx] = a2;
    sv[2][ty][lx] = a3;
    sv[3][ty][lx] = a4;
    sv[4][ty][lx] = a5;
  }
  __syncthreads();
  for (int i = tid; i < kVH * kVT; i += 256) {
    const int ty = i / kVT, tx = i - ty * kVT;
    const int y = r0 + ty, x = c0 + tx;
    if (y >= h || x >= w) continue;
    float m1 = 0.0f, m2 = 0.0f, xx = 0.0f, yy = 0.0f, xy = 0.0f;
#pragma unroll
    for (int k = 0; k < FW; k++) {
      const float c = fk[k];
      m1 = fa(m1, fm(c, sv[0][ty][tx + k]));
      m2 = fa(m2, fm(c, sv[1][ty][tx + k]));
      xx = fa(xx, fm(c, sv[2][ty][tx + k]));
      yy = fa(yy, fm(c, sv[3][ty][tx + k]));
      xy = fa(xy, fm(c, sv[4][ty][tx + k]));
    }
    float n, d;
    vif_stat(m1, m2, xx, yy, xy, a, n, d);
    const size_t o = ((size_t)f * h + y) * w + x;
    tnum[o] = n;
    tden[o] = d;
  }
}

// vif_dec2_s(filter(img)) with the next scale's filter: the input tile in
// shared memory, the vertical pass at the kept (even) rows, the horizontal
// pass at the kept columns.  grid (ow/32, oh/8, 2n), block 256.
template <int FW, int DT>
__global__ void __launch_bounds__(256) vif_down_kernel(In xr, In yr, int h, int w, int oh, int ow,
                                                      int s, const VArgs a, float* out) {
  constexpr int R = FW / 2, TW = 32, TH = 8;
  constexpr int IW = 2 * TW - 1 + 2 * R, IH = 2 * TH - 1 + 2 * R;
  __shared__ float sin[IH][IW];
  __shared__ float sv[TH][IW];
  const int z = blockIdx.z, f = z >> 1;
  const int j0 = blockIdx.x * TW, i0 = blockIdx.y * TH;
  const In in = (z & 1) ? yr : xr;  // by value: a reference would put both in local memory
  const float* fk = a.vf[FW == 17 ? 0 : FW == 9 ? 1 : FW == 5 ? 2 : 3];  // static: constant operands
  for (int i = threadIdx.x; i < IH * IW; i += 256) {
    const int ly = i / IW, lx = i - ly * IW;
    sin[ly][lx] = ld_in<DT>(in, f, mir_vif(2 * i0 - R + ly, h), mir_vif(2 * j0 - R + lx, w));
  }
  __syncthreads();
  for (int i = threadIdx.x; i < TH * IW; i += 256) {
    const int ty = i / IW, lx = i - ty * IW;
    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < FW; k++) v = fa(v, fm(fk[k], sin[2 * ty + k][lx]));
    sv[ty][lx] = v;
  }
  __syncthreads();
  const int ty = threadIdx.x / TW, tx = threadIdx.x - ty * TW;
  const int i = i0 + ty, j = j0 + tx;
  if (i >= oh || j >= ow) return;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < FW; k++) acc = fa(acc, fm(fk[k], sv[ty][2 * tx + k]));
  out[((size_t)z * oh + i) * ow + j] = acc;
}

// ---- float_motion -----------------------------------------------------------

// 5-tap blur of the reference (tiled like vif_down, no decimation); out =
// slot f + 1 of the (n + 1)-slot buffer.  grid (w/32, h/8, n), block 256.
template <int DT>
__global__ void __launch_bounds__(256) blur_kernel(In xr, int h, int w, const VArgs a, float* out,
                                                  float* last) {
  constexpr int R = 2, TW = 32, TH = 8, IW = TW + 2 * R, IH = TH + 2 * R;
  __shared__ float sin[IH][IW];
  __shared__ float sv[TH][IW];
  const int f = blockIdx.z, j0 = blockIdx.x * TW, i0 = blockIdx.y * TH;
  for (int i = threadIdx.x; i < IH * IW; i += 256) {
    const int ly = i / IW, lx = i - ly * IW;
    sin[ly][lx] = ld_in<DT>(xr, f, mir_vif(i0 - R + ly, h), mir_vif(j0 - R + lx, w));
  }
  __syncthreads();
  for (int i = threadIdx.x; i < TH * IW; i += 256) {
    const int ty = i / IW, lx = i - ty * IW;
    float v = 0.0f;
#pragma unroll
    for (int k = 0; k < 5; k++) v = fa(v, fm(a.mf[k], sin[ty + k][lx]));
    sv[ty][lx] = v;
  }
  __syncthreads();
  const int ty = threadIdx.x / TW, tx = threadIdx.x - ty * TW;
  const int i = i0 + ty, j = j0 + tx;
  if (i >= h || j >= w) return;
  float acc = 0.0f;
#pragma unroll
  for (int k = 0; k < 5; k++) acc = fa(acc, fm(a.mf[k], sv[ty][tx + k]));
  out[((size_t)(f + 1) * h + i) * w + j] = acc;
  if (last && f == (int)gridDim.z - 1) last[(size_t)i * w + j] = acc;
}

// ---- float_adm ------------------------------------------------------------

// adm_dwt2_s: one output of each band; grid (wo/32, ho/8, 2n)
template <int DT>
__global__ void dwt_kernel(In xr, In yr, int h, int w, int ho, int wo, const VArgs a,
                           float* bands, int64_t plane) {
  const int j = blockIdx.x * 32 + threadIdx.x, i = blockIdx.y * 8 + threadIdx.y;
  const int z = blockIdx.z, f = z >> 1;
  if (i >= ho || j >= wo) return;
  const In in = (z & 1) ? yr : xr;  // by value: a reference would put both in local memory
  int ry[4], cx[4];
#pragma unroll
  for (int k = 0; k < 4; k++) {
    ry[k] = mir_dwt(2 * i - 1 + k, h);
    cx[k] = mir_dwt(2 * j - 1 + k, w);
  }
  float lo[4], hi[4];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    float l = 0.0f, g = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; k++) {
      const float s = ld_in<DT>(in, f, ry[k], cx[q]);
      l = fa(l, fm(a.lo[k], s));
      g = fa(g, fm(a.hi[k], s));
    }
    lo[q] = l;
    hi[q] = g;
  }
  float ba = 0.0f, bv = 0.0f, bh = 0.0f, bd = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; k++) {
    ba = fa(ba, fm(a.lo[k], lo[k]));
    bv = fa(bv, fm(a.hi[k], lo[k]));
    bh = fa(bh, fm(a.lo[k], hi[k]));
    bd = fa(bd, fm(a.hi[k], hi[k]));
  }
  float* b = bands + (size_t)z * 4 * plane + (size_t)i * wo + j;
  b[0] = ba;
  b[plane] = bv;
  b[2 * plane] = bh;
  b[3 * plane] = bd;
}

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

__device__ __forceinline__ float divs(float n, float d, const uint32_t* tab, int bits) {
  if (bits > 0) {
    const float xi = rcp_host(d, tab, bits);
    return fm(n, fa(xi, fm(xi, fs(1.0f, fm(d, xi)))));
  }
  return __fdiv_rn(n, d);
}

// (float)(c * (double)x) for x >= 0, c a double: hi/lo are c split in floats
__device__ __forceinline__ float mul_dconst(float x, double c, float chi, float clo) {
  if (x == 0.0f) return 0.0f;
  const float ph = fm(x, chi);
  const float f = settle(ph, fa(__fmaf_rn(x, chi, -ph), fm(x, clo)));
  if (f == f) return f;
  return __double2float_rn(__dmul_rn(c, (double)x));
}

// (float)((double)s + c * (double)x) for s, x >= 0
__device__ __forceinline__ float add_mul_dconst(float s, float x, double c, float chi, float clo) {
  if (x == 0.0f) return s;
  const float ph = fm(x, chi);
  const float pl = fa(__fmaf_rn(x, chi, -ph), fm(x, clo));
  float vh, e;
  two_sum(s, ph, vh, e);
  const float f = settle(vh, fa(e, pl));
  if (f == f) return f;
  return __double2float_rn(__dadd_rn((double)s, __dmul_rn(c, (double)x)));
}

__device__ __forceinline__ float restore(float k, float o, float t, bool flag, double egl,
                                         float egl_f) {
  k = k < 0.0f ? 0.0f : (k > 1.0f ? 1.0f : k);
  float rst = fm(k, o);
  if (egl_f == egl_f) {
    // egl * rst is exact in double, so rounding it to float first and
    // comparing in float picks the same value
    if (flag && rst > 0.0f) rst = cmin(fm(rst, egl_f), t);
    if (flag && rst < 0.0f) rst = cmax(fm(rst, egl_f), t);
    return rst;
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

constexpr int kCT = 32, kCH = 8;

// One level: adm_decouple_s + adm_csf_s on the tile and its 1-pixel ring
// (mirrored at the band edges), then adm_cm_s's threshold and the num / den
// cube terms of the region pixels -> terms (6, n, rh, rw).
// grid (rw/32, rh/8, n), block 256.
__global__ void __launch_bounds__(256) adm_cm_kernel(const float* bands, int64_t plane, int hb,
                                                    int wb, int top, int left, int rh, int rw,
                                                    int level, const VArgs a,
                                                    const uint32_t* tab, float* terms, int n) {
  __shared__ float csf[3][kCH + 2][kCT + 2], flt[3][kCH + 2][kCT + 2];
  __shared__ float xr[3][kCH][kCT];
  const int f = blockIdx.z;
  const int y0 = top + blockIdx.y * kCH, x0 = left + blockIdx.x * kCT;
  const float* ob = bands + (size_t)(f * 2 + 0) * 4 * plane;
  const float* tb = bands + (size_t)(f * 2 + 1) * 4 * plane;
  const float rf[3] = {a.rf[level][0], a.rf[level][0], a.rf[level][1]};
  for (int i = threadIdx.x; i < (kCH + 2) * (kCT + 2); i += 256) {
    const int ly = i / (kCT + 2), lx = i - ly * (kCT + 2);
    const int y = mir_cm(y0 - 1 + ly, hb), x = mir_cm(x0 - 1 + lx, wb);
    const size_t o = (size_t)y * wb + x;
    // bands: 0 a, 1 v, 2 h, 3 d; angles h, v, d
    const float oh = ob[2 * plane + o], ov = ob[plane + o], od = ob[3 * plane + o];
    const float th = tb[2 * plane + o], tv = tb[plane + o], td = tb[3 * plane + o];
    const float kh = divs(th, fa(oh, a.adm_eps), tab, a.rcp_bits);
    const float kv = divs(tv, fa(ov, a.adm_eps), tab, a.rcp_bits);
    const float kd = divs(td, fa(od, a.adm_eps), tab, a.rcp_bits);
    const float ot_dp = fa(fm(oh, th), fm(ov, tv));
    const float o_mag = fa(fm(oh, oh), fm(ov, ov));
    const float t_mag = fa(fm(th, th), fm(tv, tv));
    const bool flag = (ot_dp >= 0.0f) && (fm(ot_dp, ot_dp) >= fm(fm(a.cos1, o_mag), t_mag));
    const float rh_ = restore(kh, oh, th, flag, a.adm_egl, a.adm_egl_f);
    const float rv_ = restore(kv, ov, tv, flag, a.adm_egl, a.adm_egl_f);
    const float rd_ = restore(kd, od, td, flag, a.adm_egl, a.adm_egl_f);
    const float ch = fm(rf[0], fs(th, rh_)), cv = fm(rf[1], fs(tv, rv_)), cd = fm(rf[2], fs(td, rd_));
    csf[0][ly][lx] = ch;
    csf[1][ly][lx] = cv;
    csf[2][ly][lx] = cd;
    flt[0][ly][lx] = mul_dconst(fabsf(ch), kOneBy30, kOneBy30Hi, kOneBy30Lo);
    flt[1][ly][lx] = mul_dconst(fabsf(cv), kOneBy30, kOneBy30Hi, kOneBy30Lo);
    flt[2][ly][lx] = mul_dconst(fabsf(cd), kOneBy30, kOneBy30Hi, kOneBy30Lo);
    if (ly >= 1 && ly <= kCH && lx >= 1 && lx <= kCT) {
      xr[0][ly - 1][lx - 1] = fm(rh_, rf[0]);
      xr[1][ly - 1][lx - 1] = fm(rv_, rf[1]);
      xr[2][ly - 1][lx - 1] = fm(rd_, rf[2]);
    }
  }
  __syncthreads();
  const int ty = threadIdx.x / kCT, tx = threadIdx.x - ty * kCT;
  const int gy = y0 + ty, gx = x0 + tx;
  if (gy - top >= rh || gx - left >= rw) return;
  float thr = 0.0f;
#pragma unroll
  for (int b = 0; b < 3; b++) {
    float sum = 0.0f;
    sum = fa(sum, flt[b][ty][tx]);
    sum = fa(sum, flt[b][ty][tx + 1]);
    sum = fa(sum, flt[b][ty][tx + 2]);
    sum = fa(sum, flt[b][ty + 1][tx]);
    sum = add_mul_dconst(sum, fabsf(csf[b][ty + 1][tx + 1]), kOneBy15, kOneBy15Hi, kOneBy15Lo);
    sum = fa(sum, flt[b][ty + 1][tx + 2]);
    sum = fa(sum, flt[b][ty + 2][tx]);
    sum = fa(sum, flt[b][ty + 2][tx + 1]);
    sum = fa(sum, flt[b][ty + 2][tx + 2]);
    thr = fa(thr, sum);
  }
  const size_t o = (size_t)gy * wb + gx;
  const size_t mo = (size_t)rh * rw * n;
  const size_t t0 = ((size_t)f * rh + (gy - top)) * rw + (gx - left);
  const float oo[3] = {ob[2 * plane + o], ob[plane + o], ob[3 * plane + o]};
#pragma unroll
  for (int b = 0; b < 3; b++) {
    float x = fs(fabsf(xr[b][ty][tx]), thr);
    x = x < 0.0f ? 0.0f : x;
    terms[b * mo + t0] = fm(fm(x, x), x);
    const float dv = fabsf(fm(rf[b], oo[b]));
    terms[(3 + b) * mo + t0] = fm(fm(dv, dv), dv);
  }
}

// ---- libvmaf's sums ---------------------------------------------------------

// rows of `maps` (m maps of R rows x C columns, row stride C, map stride
// mstride): out[m * R + r] = the row's sum, left to right.  ABSDIFF: the
// terms are |maps[r][c] - maps[r - delta][c]| (motion SAD), except for rows
// r < first, which take other[r][c] instead (frame 0 against prev_blur).
// grid (R/32, M)
template <bool EXACT, bool ABSDIFF>
__global__ void __launch_bounds__(32) rowsum_kernel(const float* maps, const float* other,
                                                   int first, int64_t delta, int R, int C,
                                                   int64_t mstride, double* out) {
  // one warp, 32 rows: each 32x32 tile is loaded coalesced (lane = column)
  // into shared memory, then lane r adds row r's 32 terms in order
  __shared__ float tile[32][33];
  const int t = threadIdx.x;
  const int r0 = blockIdx.x * 32;
  const float* base = maps + (size_t)blockIdx.y * mstride;
  float accf = 0.0f;
  double accd = 0.0;
  const int nr = min(32, R - r0);
  for (int c0 = 0; c0 < C; c0 += 32) {
    const int c = c0 + t;
    if (c < C) {
      for (int rr = 0; rr < nr; rr++) {
        const size_t o = (size_t)(r0 + rr) * C + c;
        if (ABSDIFF) {
          const float b = r0 + rr < first ? __ldg(other + o) : __ldg(base + o - delta);
          tile[rr][t] = fabsf(fs(__ldg(base + o), b));
        } else {
          tile[rr][t] = __ldg(base + o);
        }
      }
    }
    __syncwarp();
    const int nc = min(32, C - c0);
    if (t < nr) {
      for (int k = 0; k < nc; k++) {
        if (EXACT)
          accf = fa(accf, tile[t][k]);
        else
          accd = __dadd_rn(accd, (double)tile[t][k]);
      }
    }
    __syncwarp();
  }
  if (t < nr) out[(size_t)blockIdx.y * R + r0 + t] = EXACT ? (double)accf : accd;
}

// per (group, map, frame): the frame's row sums added top to bottom.  Row
// sums of group g are at rows + base, laid out (M, n, nrows); the result goes
// to out[f * fstride + m * mstride + off]; frames < skip get 0.  One launch
// for every feature of the call.
struct FinGroup {
  int64_t base;
  double* out;
  int M, nrows, fstride, mstride, off, skip;
};
constexpr int kMaxGroups = 9;
struct FinArgs {
  FinGroup g[kMaxGroups];
  int ng, n;
};

// one warp per item: coalesced loads of 32 row sums at a time into shared
// memory, lane 0 adds them in order
template <bool EXACT>
__global__ void __launch_bounds__(32) final_kernel(const double* rows, const FinArgs A) {
  __shared__ double v[32];
  int i = blockIdx.x;
  const int t = threadIdx.x;
  for (int k = 0; k < A.ng; k++) {
    const FinGroup& G = A.g[k];
    const int cnt = G.M * A.n;
    if (i >= cnt) {
      i -= cnt;
      continue;
    }
    const int m = i / A.n, f = i - m * A.n;
    const double* r = rows + G.base + ((size_t)m * A.n + f) * G.nrows;
    float accf = 0.0f;
    double accd = 0.0;
    if (f >= G.skip) {
      for (int q0 = 0; q0 < G.nrows; q0 += 32) {
        const int nq = min(32, G.nrows - q0);
        if (t < nq) v[t] = __ldg(r + q0 + t);
        __syncwarp();
        if (t == 0) {
          for (int q = 0; q < nq; q++) {
            if (EXACT)
              accf = fa(accf, (float)v[q]);
            else
              accd = __dadd_rn(accd, v[q]);
          }
        }
        __syncwarp();
      }
    }
    if (t == 0)
      G.out[(size_t)f * G.fstride + (size_t)m * G.mstride + G.off] =
          f < G.skip ? 0.0 : (EXACT ? (double)accf : accd);
    return;
  }
}

// ---- driver -----------------------------------------------------------------

inline int adm_border(int n) { return (int)(n * 0.1 - 0.5); }

struct Layout {
  size_t blur, terms, rows, vimg[4], band[4], total;
};

inline size_t al(size_t b) { return (b + 255) & ~(size_t)255; }

Layout layout(int n, int h, int w, int flags) {
  Layout L{};
  size_t off = 0;
  const bool vif = flags & 1, adm = flags & 2, mot = flags & 4;
  size_t terms = 0, rows = 0;
  if (mot) {
    L.blur = off;
    off += al(sizeof(float) * (size_t)(n + 1) * h * w);
    rows += (size_t)n * h;
  }
  if (vif) {
    terms = std::max(terms, (size_t)2 * n * h * w);
    int vh = h, vw = w;
    rows += (size_t)2 * n * vh;
    for (int s = 1; s < 4; s++) {
      vh /= 2;
      vw /= 2;
      L.vimg[s] = off;
      off += al(sizeof(float) * (size_t)2 * n * vh * vw);
      rows += (size_t)2 * n * vh;
    }
  }
  if (adm) {
    int bh = h, bw = w;
    for (int l = 0; l < 4; l++) {
      bh = (bh + 1) / 2;
      bw = (bw + 1) / 2;
      L.band[l] = off;
      off += al(sizeof(float) * (size_t)8 * n * bh * bw);
      const int t = adm_border(bh), lf = adm_border(bw);
      terms = std::max(terms, (size_t)6 * n * (bh - 2 * t) * (bw - 2 * lf));
      rows += (size_t)6 * n * (bh - 2 * t);
    }
  }
  L.terms = off;
  off += al(sizeof(float) * terms);
  L.rows = off;
  off += al(sizeof(double) * rows);
  L.total = off;
  return L;
}

template <int FW>
void launch_vif_stat(int dt, const In& xr, const In& yr, int n, int h, int w, int s,
                     const VArgs& a, float* tn, float* td, cudaStream_t st) {
  const dim3 grid((w + kVT - 1) / kVT, (h + kVH - 1) / kVH, n);
  switch (dt) {
    case 0: vif_stat_kernel<FW, 0><<<grid, 256, 0, st>>>(xr, yr, h, w, s, a, tn, td); break;
    case 1: vif_stat_kernel<FW, 1><<<grid, 256, 0, st>>>(xr, yr, h, w, s, a, tn, td); break;
    case 2: vif_stat_kernel<FW, 2><<<grid, 256, 0, st>>>(xr, yr, h, w, s, a, tn, td); break;
    case 3: vif_stat_kernel<FW, 3><<<grid, 256, 0, st>>>(xr, yr, h, w, s, a, tn, td); break;
    default: vif_stat_kernel<FW, 4><<<grid, 256, 0, st>>>(xr, yr, h, w, s, a, tn, td); break;
  }
}

template <int FW>
void launch_vif_down(int dt, const In& xr, const In& yr, int n, int h, int w, int s,
                     const VArgs& a, float* out, cudaStream_t st) {
  const int oh = h / 2, ow = w / 2;
  const dim3 grid((ow + 31) / 32, (oh + 7) / 8, 2 * n), blk(256);
  switch (dt) {
    case 0: vif_down_kernel<FW, 0><<<grid, blk, 0, st>>>(xr, yr, h, w, oh, ow, s, a, out); break;
    case 1: vif_down_kernel<FW, 1><<<grid, blk, 0, st>>>(xr, yr, h, w, oh, ow, s, a, out); break;
    case 2: vif_down_kernel<FW, 2><<<grid, blk, 0, st>>>(xr, yr, h, w, oh, ow, s, a, out); break;
    case 3: vif_down_kernel<FW, 3><<<grid, blk, 0, st>>>(xr, yr, h, w, oh, ow, s, a, out); break;
    default: vif_down_kernel<FW, 4><<<grid, blk, 0, st>>>(xr, yr, h, w, oh, ow, s, a, out); break;
  }
}

void launch_rowsum(bool exact, bool absdiff, const float* maps, const float* other, int first,
                   int64_t delta, int M, int R, int C, int64_t mstride, double* out,
                   cudaStream_t st) {
  if (R <= 0) return;
  const dim3 grid((R + 31) / 32, M);
  if (exact) {
    if (absdiff)
      rowsum_kernel<true, true><<<grid, 32, 0, st>>>(maps, other, first, delta, R, C, mstride, out);
    else
      rowsum_kernel<true, false><<<grid, 32, 0, st>>>(maps, other, first, delta, R, C, mstride,
                                                     out);
  } else {
    if (absdiff)
      rowsum_kernel<false, true><<<grid, 32, 0, st>>>(maps, other, first, delta, R, C, mstride,
                                                     out);
    else
      rowsum_kernel<false, false><<<grid, 32, 0, st>>>(maps, other, first, delta, R, C, mstride,
                                                      out);
  }
}

void add_group(FinArgs& A, int64_t& base, double* out, int M, int nrows, int fstride,
               int mstride, int off, int skip) {
  FinGroup& G = A.g[A.ng++];
  G.base = base;
  G.out = out;
  G.M = M;
  G.nrows = nrows;
  G.fstride = fstride;
  G.mstride = mstride;
  G.off = off;
  G.skip = skip;
  base += (int64_t)M * A.n * nrows;
}

}  // namespace vmc
}  // namespace

extern "C" {

// Workspace bytes fav_cuda_vmaf needs for these sizes and flags.
FA_API int fav_cuda_vmaf_workspace(int n, int h, int w, int flags, int64_t* bytes) {
  if (!bytes) return FA_E_ARG;
  if (n <= 0 || h < 16 || w < 16) return FA_E_SHAPE;
  *bytes = (int64_t)vmc::layout(n, h, w, flags).total;
  return FA_OK;
}

// The CUDA twin of fav_cpu_vmaf (same arguments and outputs, all device
// pointers), plus the host-reciprocal table (rcp_tab, rcp_bits > 0; else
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
  if (n <= 0 || h < 16 || w < 16 || n > 65535 / 2) return FA_E_SHAPE;
  if (dtype < 0 || dtype > 4) return FA_E_DTYPE;
  if (rcp_bits > 0 && (!rcp_tab || rcp_bits > 23)) return FA_E_ARG;
  cudaStream_t st = (cudaStream_t)stream;
  VArgs a;
  {
    int o = 0;
    const int fws[4] = {17, 9, 5, 3};
    for (int s = 0; s < 4; s++)
      for (int k = 0; k < 17; k++) a.vf[s][k] = k < fws[s] ? params[o++] : 0.0f;
    for (int k = 0; k < 5; k++) a.mf[k] = params[o++];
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
  a.adm_egl = adm_egl;
  a.adm_egl_f = (double)(float)adm_egl == adm_egl ? (float)adm_egl
                                                   : std::numeric_limits<float>::quiet_NaN();
  a.rcp_bits = (flags & 16) ? 0 : rcp_bits;
  const uint32_t* tab = (const uint32_t*)rcp_tab;

  const Layout L = layout(n, h, w, flags);
  char* ws = (char*)workspace;
  float* terms = (float*)(ws + L.terms);
  double* rows = (double*)(ws + L.rows);
  const In xr0{ref, fstride, rstride, in_div};
  const In yr0{dist, fstride, rstride, in_div};
  const dim3 blk(32, 8);
  FinArgs fin;
  fin.ng = 0;
  fin.n = n;
  int64_t rbase = 0;

  if (do_mot) {
    float* blur = (float*)(ws + L.blur);  // slots 1..n: frames 0..n-1
    const size_t hw = (size_t)h * w;
    const dim3 grid((w + 31) / 32, (h + 7) / 8, n);
    switch (dtype) {
      case 0: blur_kernel<0><<<grid, 256, 0, st>>>(xr0, h, w, a, blur, blur_last); break;
      case 1: blur_kernel<1><<<grid, 256, 0, st>>>(xr0, h, w, a, blur, blur_last); break;
      case 2: blur_kernel<2><<<grid, 256, 0, st>>>(xr0, h, w, a, blur, blur_last); break;
      case 3: blur_kernel<3><<<grid, 256, 0, st>>>(xr0, h, w, a, blur, blur_last); break;
      default: blur_kernel<4><<<grid, 256, 0, st>>>(xr0, h, w, a, blur, blur_last); break;
    }
    // frames 1..n-1 against the slot before, frame 0 against prev_blur (without
    // one, against itself: its sum is replaced by 0 anyway)
    launch_rowsum(exact, true, blur + hw, prev_blur ? prev_blur : blur + hw, h, (int64_t)hw, 1,
                  n * h, w, 0, rows + rbase, st);
    add_group(fin, rbase, sad_out, 1, h, 1, 0, 0, prev_blur ? 0 : 1);
  }

  if (do_vif) {
    int vh = h, vw = w;
    In xr = xr0, yr = yr0;
    int dt = dtype;
    for (int s = 0; s < 4; s++) {
      if (s > 0) {
        float* out = (float*)(ws + L.vimg[s]);
        switch (s) {
          case 1: launch_vif_down<9>(dt, xr, yr, n, vh, vw, s, a, out, st); break;
          case 2: launch_vif_down<5>(dt, xr, yr, n, vh, vw, s, a, out, st); break;
          default: launch_vif_down<3>(dt, xr, yr, n, vh, vw, s, a, out, st); break;
        }
        vh /= 2;
        vw /= 2;
        const int64_t pl = (int64_t)vh * vw;
        xr = In{out, 2 * pl, vw, 1.0f};
        yr = In{out + pl, 2 * pl, vw, 1.0f};
        dt = 4;
      }
      const size_t m = (size_t)n * vh * vw;
      switch (s) {
        case 0: launch_vif_stat<17>(dt, xr, yr, n, vh, vw, s, a, terms, terms + m, st); break;
        case 1: launch_vif_stat<9>(dt, xr, yr, n, vh, vw, s, a, terms, terms + m, st); break;
        case 2: launch_vif_stat<5>(dt, xr, yr, n, vh, vw, s, a, terms, terms + m, st); break;
        default: launch_vif_stat<3>(dt, xr, yr, n, vh, vw, s, a, terms, terms + m, st); break;
      }
      launch_rowsum(exact, false, terms, nullptr, 0, 0, 2, n * vh, vw, (int64_t)m, rows + rbase,
                    st);
      add_group(fin, rbase, vif_out, 2, vh, 8, 1, 2 * s, 0);
    }
  }

  if (do_adm) {
    int ih = h, iw = w;
    In xr = xr0, yr = yr0;
    int dt = dtype;
    for (int l = 0; l < 4; l++) {
      const int hb = (ih + 1) / 2, wb = (iw + 1) / 2;
      const int64_t plane = (int64_t)hb * wb;
      float* bands = (float*)(ws + L.band[l]);
      const dim3 grid((wb + 31) / 32, (hb + 7) / 8, 2 * n);
      switch (dt) {
        case 0: dwt_kernel<0><<<grid, blk, 0, st>>>(xr, yr, ih, iw, hb, wb, a, bands, plane); break;
        case 1: dwt_kernel<1><<<grid, blk, 0, st>>>(xr, yr, ih, iw, hb, wb, a, bands, plane); break;
        case 2: dwt_kernel<2><<<grid, blk, 0, st>>>(xr, yr, ih, iw, hb, wb, a, bands, plane); break;
        case 3: dwt_kernel<3><<<grid, blk, 0, st>>>(xr, yr, ih, iw, hb, wb, a, bands, plane); break;
        default: dwt_kernel<4><<<grid, blk, 0, st>>>(xr, yr, ih, iw, hb, wb, a, bands, plane); break;
      }
      const int top = adm_border(hb), left = adm_border(wb);
      const int rh = hb - 2 * top, rw = wb - 2 * left;
      const dim3 cg((rw + kCT - 1) / kCT, (rh + kCH - 1) / kCH, n);
      adm_cm_kernel<<<cg, 256, 0, st>>>(bands, plane, hb, wb, top, left, rh, rw, l, a, tab, terms,
                                        n);
      launch_rowsum(exact, false, terms, nullptr, 0, 0, 6, n * rh, rw, (int64_t)n * rh * rw,
                    rows + rbase, st);
      add_group(fin, rbase, adm_out, 6, rh, 24, 1, 6 * l, 0);
      // the next level reads band a: frame stride 8 planes, dist 4 planes on
      xr = In{bands, 8 * plane, wb, 1.0f};
      yr = In{bands + 4 * plane, 8 * plane, wb, 1.0f};
      dt = 4;
      ih = hb;
      iw = wb;
    }
  }
  // every frame sum, top to bottom, in one launch
  int items = 0;
  for (int k = 0; k < fin.ng; k++) items += fin.g[k].M * n;
  if (items > 0) {
    if (exact)
      final_kernel<true><<<items, 32, 0, st>>>(rows, fin);
    else
      final_kernel<false><<<items, 32, 0, st>>>(rows, fin);
  }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

}  // extern "C"
