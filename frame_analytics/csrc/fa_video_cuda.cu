// frame_analytics -- CUDA kernels for the video-coding metrics (CAMBI).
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

#include <cuda_runtime.h>
#include <stdint.h>

#define FAV_ABI_VERSION 1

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
