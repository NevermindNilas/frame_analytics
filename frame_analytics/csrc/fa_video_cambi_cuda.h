// CAMBI (libvmaf 3.2 src/feature/cambi.c), CUDA.
//
//   prep    raw samples -> 10 bit / encode size / anti-dither, spatial mask and
//           scale 0's mode filter, in one pass; one warp per strip walks down
//           the rows with every filter's state in registers
//   scale   the same for scales 1..4: mode filter of the 2x decimated image
//   cval    the c-values of every scale and frame in one launch, summed and
//           counted on the way
//   coarse, only where more pixels than the top k have a positive c-value: a
//   fine    radix selection of the k-th largest, two histogram passes
//   finish  the per-scale means
//
// c-values.  libvmaf keeps a histogram per image column (how often each grey
// level occurs in the window around that column) and slides it down the image.
// Here a warp owns 32 columns, one lane each, and slides 32 such histograms.
// The row that enters and the row that leaves are taken as bit masks: for each
// level that occurs in them, a lane's change is a popcount of that level's
// columns inside its window.  Masked areas are smooth, so a row has a handful
// of levels where it has 33 to 65 pixels.  Only levels that occur near the
// block get counters.  When those run out the histogram is rebuilt from the
// current window; a block that needs more for one window is finished by a
// second launch with larger tables, in several ranges of levels if it has to.
//
// Counts are exact integers and the one float step -- (float)(w * p0 * pm)
// times the correctly rounded reciprocal of (p0 + pm) -- is libvmaf's, so the
// c-values are bit-identical to libvmaf's.  They are multiples of 2^-24 below
// 2^15, so the pooled sums are exact 64-bit integers.

#ifndef FRAME_ANALYTICS_VIDEO_CAMBI_CUDA_H
#define FRAME_ANALYTICS_VIDEO_CAMBI_CUDA_H

#include "fa_abi.h"

#include <cuda_runtime.h>
#include <stdint.h>

#include <algorithm>

namespace {
namespace cmb {

constexpr int kScales = 5;
constexpr int kLanes = 32;
constexpr int kMaxLevels = 1088;
constexpr int kGroup = 8;                              // rows per activity flag
constexpr unsigned kNone = 0xFFFFu;                    // not counted
constexpr unsigned kMaskBit = 0x8000u;                 // next-scale image: value | mask

struct F32In { float v; };

template <bool B>
struct bool_t {
  static constexpr bool value = B;
};

// ---- sample input ---------------------------------------------------------------

struct Prep {
  int64_t fs, rs;           // source strides, in samples
  int h, w;                 // working size
  int nh, nw;               // size of the next image
  int up, down, rnd;        // to 10 bits
  unsigned mx;              // largest legal sample
  int dither, speedup, mask_index;
  int base, size;           // grey levels that count
  int strips, rows;
};

// `bits` collects every sample: the largest legal one is 2^k - 1
template <typename T>
__device__ __forceinline__ unsigned raw(const T* p, unsigned mx, unsigned& bits) {
  const unsigned v = (unsigned)__ldg(p);
  bits |= v;
  return v;
}
// round((double)x * mx), half to even: the product as an exact float pair
template <>
__device__ __forceinline__ unsigned raw<F32In>(const F32In* p, unsigned mx, unsigned& bits) {
  const float x = __ldg(&p->v), m = (float)mx;
  const float hi = __fmul_rn(x, m), lo = __fmaf_rn(x, m, -hi);
  const float r0 = floorf(hi);
  const float d = (hi - r0) - 0.5f;
  int v = (int)r0;
  if (d > -lo || (d == -lo && (v & 1))) v++;
  bits |= x == x ? (unsigned)v : 0x80000000u;
  return (unsigned)v;
}

// libvmaf's 3-tap mode: the value two of them share, else the smallest
__device__ __forceinline__ int mode3(int a, int b, int c) {
  int m = min(min(a, b), c);
  m = b == c ? b : m;
  return (a == b) | (a == c) ? a : m;
}

// A warp covers 32 columns and delivers the inner 24: the anti-dither filter,
// the derivative and the 7x7 count look one, one and three columns further.
// Neighbours come from the other lanes, and the rows are read eight at a time
// so that a block waits for memory once per eight rows.
constexpr int kInner = 24;

template <typename T, bool RESIZE>
__global__ void prep_kernel(const T* __restrict__ src, const Prep a, const int* __restrict__ iy,
                            const int* __restrict__ ix, uint16_t* __restrict__ vm,
                            uint16_t* __restrict__ next, uint8_t* __restrict__ flags,
                            int* __restrict__ bad_out) {
  const int t = threadIdx.x, f = blockIdx.z;
  const int c = (int)blockIdx.x * kInner - 3 + t;
  const int r0 = blockIdx.y * a.rows, r1 = min(r0 + a.rows, a.h);
  const int cc = min(max(c, 0), a.w - 1);
  const bool in_img = c == cc, last_col = c == a.w - 1, edge = c <= 0 || c >= a.w - 1;
  const bool out_col = in_img && t >= 3 && t < 3 + kInner;
  const bool out_vm = out_col && !a.speedup, out_nx = out_col && !(c & 1);
  const T* S = src + (int64_t)f * a.fs + (RESIZE ? ix[cc] : cc);
  char* VM = (char*)(vm + ((size_t)f * a.h * a.w + cc));
  char* NX = (char*)(next + ((size_t)f * a.nh * a.nw + (cc >> 1)));
  const int vm_step = 2 * a.w, nx_step = 2 * a.nw;      // bytes per row
  uint8_t* FL = flags + ((size_t)f * a.strips * ((a.h + kGroup - 1) / kGroup) + (cc >> 5));
  const bool pair = a.dither && !last_col;
  unsigned seen = 0;
  int q1 = 0;                               // row y-1's part of the 2x2 sum
  int x2 = 0, x3 = 0, x4 = 0, x5 = 0;       // the 10-bit image at y-2 .. y-5
  bool e2 = false;                          // x2 equals its right neighbour
  int h2 = 0, h3 = 0;                       // horizontal modes of rows y-2, y-3
  int m3 = 0, m4 = 0, m5 = 0;               // the mode filter's rows y-3 .. y-5
  int cnt[kGroup] = {0, 0, 0, 0, 0, 0, 0, 0};   // zero derivatives of the last rows
  int sum = 0;                              // of the last 7 of them
  // eight rows; BORDER: some of them need the image's first or last rows
  auto batch = [&](int yb, auto border) {
    constexpr bool BORDER = decltype(border)::value;
    unsigned v[kGroup];
#pragma unroll
    for (int i = 0; i < kGroup; i++) {
      const int y = BORDER ? min(max(yb + i, 0), a.h - 1) : yb + i;
      v[i] = raw(S + (int64_t)(RESIZE ? iy[y] : y) * (int64_t)a.rs, a.mx, seen);
    }
    unsigned act = 0;
#pragma unroll
    for (int i = 0; i < kGroup; i++) {
      const int y = yb + i, r = y - 5;
      const int u = sizeof(T) == 1 ? (int)(v[i] << a.up)
                                   : (int)(((v[i] << a.up) + a.rnd) >> a.down);
      const int right = __shfl_down_sync(0xFFFFFFFFu, u, 1);
      const int q = u + (pair ? right : u);
      const int x = (q1 + (a.dither && (!BORDER || y < a.h) ? q : q1)) >> 2;   // row y-1
      const int xr = __shfl_down_sync(0xFFFFFFFFu, x, 1), xl = __shfl_up_sync(0xFFFFFFFFu, x, 1);
      const int hz = edge ? x : mode3(xl, x, xr);
      bool zero = e2 & (x2 == x);
      if (BORDER) zero = y >= 2 && y - 2 < a.h && e2 && (y - 2 == a.h - 1 || x2 == x);
      cnt[i] = __popc((__ballot_sync(0xFFFFFFFFu, zero) >> (t - 3)) & 0x7Fu);
      sum += cnt[i] - cnt[(i + 1) & 7];                              // in place of row y-9's
      const int m = mode3(h3, h2, hz);                               // row y-2
      if (!BORDER || (r >= r0 && r < r1)) {
        const bool plain = a.speedup || (BORDER && (r == 0 || r == a.h - 1));
        const int o = plain ? x5 : m5;
        const bool mask = sum > a.mask_index;
        const unsigned d = (unsigned)(o - a.base);
        const bool on = mask & (d < (unsigned)a.size);
        if (out_vm) *(uint16_t*)(VM + (int64_t)r * vm_step) = on ? (uint16_t)d : (uint16_t)kNone;
        act |= on;
        if (!(i & 1) && out_nx)
          *(uint16_t*)(NX + (int64_t)(r >> 1) * nx_step) = (uint16_t)(mask ? o | kMaskBit : o);
      }
      q1 = q;
      x5 = x4;
      x4 = x3;
      x3 = x2;
      x2 = x;
      e2 = in_img & (last_col | (x == xr));
      h3 = h2;
      h2 = hz;
      m5 = m4;
      m4 = m3;
      m3 = m;
    }
    if (act && out_vm) FL[(int64_t)((yb - 5) / kGroup) * a.strips] = 1;
  };
  for (int yb = r0 - 3; yb < r1 + 5; yb += kGroup) {
    if (yb - 5 >= max(r0, 1) && yb + kGroup <= min(a.h - 1, r1 + 5))
      batch(yb, bool_t<false>());
    else
      batch(yb, bool_t<true>());
  }
  if (in_img && seen > a.mx) *bad_out = 1;
}

// x (h, w): 10-bit values with the mask in the top bit, already decimated.  A
// warp delivers 30 columns of 8 rows, all of whose input it reads at once.
constexpr int kScaleInner = 30;

__global__ void scale_kernel(const uint16_t* __restrict__ x, int h, int w, int nh, int nw,
                             int base, int size, int strips, uint16_t* __restrict__ vm,
                             uint16_t* __restrict__ next, uint8_t* __restrict__ flags) {
  const int t = threadIdx.x, f = blockIdx.z, c = (int)blockIdx.x * kScaleInner - 1 + t;
  const int r0 = blockIdx.y * kGroup;
  const int cc = min(max(c, 0), w - 1);
  const bool edge = c <= 0 || c >= w - 1, out_col = c == cc && t >= 1 && t <= kScaleInner;
  const uint16_t* X = x + ((size_t)f * h * w + cc);
  unsigned o[kGroup + 2];
#pragma unroll
  for (int i = 0; i < kGroup + 2; i++)
    o[i] = __ldg(X + (size_t)min(max(r0 - 1 + i, 0), h - 1) * w);
  int hz[kGroup + 2];
#pragma unroll
  for (int i = 0; i < kGroup + 2; i++) {
    const int v = o[i] & 0x7FFF;
    const int l = __shfl_up_sync(0xFFFFFFFFu, v, 1), r = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    hz[i] = edge ? v : mode3(l, v, r);
  }
  if (!out_col) return;
  uint16_t* VM = vm + ((size_t)f * h * w + c);
  uint16_t* NX = next + ((size_t)f * nh * nw + (c >> 1));
  unsigned act = 0;
#pragma unroll
  for (int i = 0; i < kGroup; i++) {
    const int r = r0 + i;
    if (r < h) {
      const unsigned own = o[i + 1];
      const int v = (r == 0 || r == h - 1) ? (int)(own & 0x7FFF) : mode3(hz[i], hz[i + 1], hz[i + 2]);
      const unsigned d = (unsigned)(v - base);
      const bool on = (own & kMaskBit) && d < (unsigned)size;
      VM[(size_t)r * w] = on ? (uint16_t)d : (uint16_t)kNone;
      act |= on;
      if (next && !((r | c) & 1)) NX[(size_t)(r >> 1) * nw] = (uint16_t)(v | (own & kMaskBit));
    }
  }
  if (act) flags[(size_t)f * strips * ((h + kGroup - 1) / kGroup) + (size_t)blockIdx.y * strips + (c >> 5)] = 1;
}

// ---- c-values -------------------------------------------------------------------------

struct Acc {
  unsigned long long sum;   // of the positive c-values, in units of 2^-24
  unsigned nnz, pad;
};

struct ScaleInfo {
  int h, w, strips, bands, k;       // k: how many values the pooling averages
  size_t vm, cv, fl;                // offsets of frame 0; frames are dense
};

struct Cval {
  ScaleInfo s[kScales];
  int first[kScales + 1];           // blocks of a frame before scale s
  int tiles[kScales + 1];           // selection blocks of a frame before scale s
  int rows, pad, nd, vlt, base, size;
  int tvi[32], wt[32];
  bool map;                         // keep the c-values for a selection
};

// c >= 0.5 as an integer multiple of 2^-24
__device__ __forceinline__ unsigned long long fixed24(float c) {
  const unsigned u = __float_as_uint(c);
  return (unsigned long long)((u & 0x7FFFFFu) | 0x800000u) << ((u >> 23) - 126u);
}

__device__ __forceinline__ unsigned long long warp_sum(unsigned long long v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    const unsigned lo = __shfl_xor_sync(0xFFFFFFFFu, (unsigned)v, o);
    const unsigned hi = __shfl_xor_sync(0xFFFFFFFFu, (unsigned)(v >> 32), o);
    v += ((unsigned long long)hi << 32) | lo;
  }
  return v;
}

// One warp's 32 sliding histograms.  CH chunks of 32 columns cover the strip
// and `pad` columns on each side.  A grey level gets one of SLOTS rows of 32
// counters when it first occurs; `map` says which (0: none, and row 0 stays
// zero).  With a MAP smaller than the range of levels it is circular, and all
// the levels held at once have to lie within MAP of each other.
constexpr int kBatch = 4;

template <int CH, int SLOTS, int MAP>
struct Window {
  uint16_t (*hist)[kLanes];
  uint8_t* map;
  const uint16_t* V;
  int h, w, t, used, nd;
  unsigned win[CH];
  int col[CH];                       // this lane's column in each chunk, < 0: outside
  unsigned lo, n;                    // levels [lo, lo + n) are counted
  unsigned least, most;              // of the levels held

  static __device__ __forceinline__ unsigned at(unsigned L) { return L & (MAP - 1); }

  __device__ __forceinline__ void init(int c0, int pad) {
#pragma unroll
    for (int k = 0; k < CH; k++) {
      const int b = (CH == 2 ? -16 : -32) + 32 * k;     // relative to the strip
      const int l = max(t - pad - b, 0), r = min(t + pad - b, 31);
      win[k] = l > r ? 0u : (0xFFFFFFFFu >> (31 - r)) & (0xFFFFFFFFu << l);
      const int j = c0 + b + t;
      col[k] = j < w ? j : -1;
    }
    hist[0][t] = 0;
  }
  __device__ __forceinline__ void clear(unsigned lo_, unsigned n_) {
    __syncwarp();
    for (int i = t; i < MAP / 4; i += kLanes) ((unsigned*)map)[i] = 0;
    __syncwarp();
    used = 1;
    least = kNone;
    most = 0;
    lo = lo_;
    n = n_;
  }
  // the lane's levels in rows r .. r + kBatch - 1 that lie in [r0, r1)
  __device__ __forceinline__ void load(int r, int r0, int r1, unsigned (&v)[kBatch][CH]) const {
#pragma unroll
    for (int i = 0; i < kBatch; i++) {
      const bool in = r + i >= r0 && r + i < r1;
#pragma unroll
      for (int k = 0; k < CH; k++)
        v[i][k] = in && col[k] >= 0 ? (unsigned)__ldg(V + ((int64_t)(r + i) * w + col[k])) : kNone;
    }
#pragma unroll
    for (int i = 0; i < kBatch; i++)
#pragma unroll
      for (int k = 0; k < CH; k++) v[i][k] = v[i][k] - lo < n ? v[i][k] : kNone;
  }
  // the counters of a level about to change; null when there is no room
  __device__ __forceinline__ uint16_t* counters(unsigned L) {
    if (L < least || L > most) {
      least = min(least, L);
      most = max(most, L);
      if (most - least + 2 * nd >= MAP) return nullptr;
    }
    unsigned p = map[at(L)];
    if (p == 0) {
      if (used == SLOTS) return nullptr;
      p = used++;
      hist[p][t] = 0;
      __syncwarp();                   // every lane has looked the level up
      if (t == 0) map[at(L)] = (uint8_t)p;
      __syncwarp();
    }
    return &hist[p][t];
  }
  // rows entering an empty window; false when the levels do not fit
  __device__ __forceinline__ bool seed(unsigned (&a)[kBatch][CH]) {
    for (;;) {
      unsigned own = kNone;
#pragma unroll
      for (int i = 0; i < kBatch; i++)
#pragma unroll
        for (int k = 0; k < CH; k++) own = min(own, a[i][k]);
      const unsigned any = __ballot_sync(0xFFFFFFFFu, own != kNone);
      if (!any) return true;
      const unsigned L = __shfl_sync(0xFFFFFFFFu, own, __ffs(any) - 1);
      int delta = 0;
#pragma unroll
      for (int i = 0; i < kBatch; i++)
#pragma unroll
        for (int k = 0; k < CH; k++) {
          const bool e = a[i][k] == L;
          delta += __popc(__ballot_sync(0xFFFFFFFFu, e) & win[k]);
          a[i][k] = e ? kNone : a[i][k];
        }
      uint16_t* c = counters(L);
      if (!c) return false;
      *c = (uint16_t)(*c + delta);
    }
  }
  __device__ __forceinline__ int change(unsigned L, unsigned (&a)[CH], unsigned (&b)[CH]) {
    int delta = 0;
#pragma unroll
    for (int k = 0; k < CH; k++) {
      const bool ea = a[k] == L, eb = b[k] == L;
      delta += __popc(__ballot_sync(0xFFFFFFFFu, ea) & win[k]) -
               __popc(__ballot_sync(0xFFFFFFFFu, eb) & win[k]);
      a[k] = ea ? kNone : a[k];
      b[k] = eb ? kNone : b[k];
    }
    return delta;
  }
  // One row enters, one leaves.  Two levels at a time: a step is mostly
  // waiting for shared memory.
  __device__ __forceinline__ bool slide(unsigned (&a)[CH], unsigned (&b)[CH]) {
#pragma unroll
    for (int k = 0; k < CH; k++) {
      const bool same = a[k] == b[k];
      a[k] = same ? kNone : a[k];
      b[k] = same ? kNone : b[k];
    }
    for (;;) {
      unsigned own = kNone;
#pragma unroll
      for (int k = 0; k < CH; k++) own = min(own, min(a[k], b[k]));
      const unsigned any = __ballot_sync(0xFFFFFFFFu, own != kNone);
      if (!any) return true;
      const unsigned L0 = __shfl_sync(0xFFFFFFFFu, own, __ffs(any) - 1);
      const unsigned L1 = __shfl_sync(0xFFFFFFFFu, own, 31 - __clz(any));
      const int d0 = change(L0, a, b);
      if (L1 != L0) {
        const int d1 = change(L1, a, b);
        uint16_t *c0 = counters(L0), *c1 = c0 ? counters(L1) : nullptr;
        if (!c1) return false;
        const int n0 = *c0, n1 = *c1;
        *c0 = (uint16_t)(n0 + d0);
        *c1 = (uint16_t)(n1 + d1);
      } else {
        uint16_t* c0 = counters(L0);
        if (!c0) return false;
        *c0 = (uint16_t)(*c0 + d0);
      }
    }
  }
  __device__ __forceinline__ unsigned count(unsigned L) const { return hist[map[at(L)]][t]; }
};

// The c-value of level v, from its count and those of its neighbours up to nd
// away.  Levels below 0 wrap to entries that are never filled.
template <int ND, typename W>
__device__ __forceinline__ float cvalue(const W& H, unsigned v, const Cval& a) {
  const int nd = ND ? ND : a.nd;
  const int value = (int)v + a.base + nd;
  const unsigned own = H.count(v);
  float best = 0.0f;
  auto step = [&](int d, unsigned pm) {
    const bool seen = value <= a.tvi[d] && value + d + 1 > a.vlt && pm != 0;
    const float val = __fmul_rn((float)(int)(a.wt[d] * own * pm), __frcp_rn((float)(int)(pm + own)));
    best = seen && val > best ? val : best;
  };
  if (ND) {
    unsigned pm[ND ? ND : 1];
#pragma unroll
    for (int d = 0; d < ND; d++) pm[d] = max(H.count(v + d + 1), H.count(v - d - 1));
#pragma unroll
    for (int d = 0; d < ND; d++) step(d, pm[d]);
  } else {
    for (int d = 0; d < nd; d++) step(d, max(H.count(v + d + 1), H.count(v - d - 1)));
  }
  return best;
}

// tier 0 has room for few levels, which lets many blocks run at once; a block
// that needs more leaves the row it got to in `resume` for tier 1.
template <int CH, int ND, int SLOTS, int MAP, bool LAST>
__global__ void __launch_bounds__(kLanes) cval_kernel(const uint16_t* __restrict__ vm,
                                                     const uint8_t* __restrict__ flags,
                                                     float* __restrict__ cv, Acc* acc,
                                                     uint8_t* __restrict__ resume,
                                                     const Cval a) {
  __shared__ uint16_t hist[SLOTS][kLanes];
  __shared__ __align__(4) uint8_t map[MAP];
  const int t = threadIdx.x, f = blockIdx.y;
  uint8_t* left = resume + (size_t)f * a.first[kScales] + blockIdx.x;
  int s = 0;
  while (s + 1 < kScales && (int)blockIdx.x >= a.first[s + 1]) s++;
  const int from = LAST ? *left : 0;
  if (LAST && from == 0) return;
  const ScaleInfo& q = a.s[s];
  const int bi = blockIdx.x - a.first[s];
  const int strip = bi % q.strips, r0 = (bi / q.strips) * a.rows, r1 = min(r0 + a.rows, q.h);
  const int h = q.h, w = q.w, nd = ND ? ND : a.nd;

  // the 8-row groups of this block with anything to score
  unsigned act;
  {
    const int g = r0 / kGroup + t;
    const uint8_t* F = flags + q.fl + (size_t)f * q.strips * ((h + kGroup - 1) / kGroup);
    act = __ballot_sync(0xFFFFFFFFu, g * kGroup < r1 && F[(size_t)g * q.strips + strip] != 0);
  }
  if (LAST) act &= 0xFFFFFFFFu << ((from - 1) / kGroup);
  if (!act) return;

  const int c0 = strip * kLanes;
  const unsigned size = (unsigned)a.size;
  Window<CH, SLOTS, MAP> W;
  W.hist = hist;
  W.map = map;
  W.V = vm + q.vm + (size_t)f * h * w;
  W.h = h;
  W.w = w;
  W.t = t;
  W.nd = nd;
  W.init(c0, a.pad);
  const bool in = c0 + t < w;
  float* C = cv + q.cv + (size_t)f * h * w + (in ? c0 + t : 0);
  const uint16_t* own = W.V + (in ? c0 + t : 0);
  unsigned long long sum = 0;
  unsigned nnz = 0;

  // rows [ra, rb), centre levels [slo, slo + sn), counting [lo, lo + n); stops
  // at a row whose window does not fit and returns it
  auto run = [&](int ra, int rb, unsigned slo, unsigned sn, unsigned lo, unsigned n) -> int {
    W.clear(lo, n);
    unsigned va[kBatch][CH], vb[kBatch][CH], vc[kBatch];
    const int top = max(ra - a.pad, 0), seed_end = min(ra + a.pad, h);
    for (int r = top; r < seed_end; r += kBatch) {
      W.load(r, top, seed_end, va);
      if (!W.seed(va)) return ra;
    }
    for (int r = ra; r < rb; r += kBatch) {
      W.load(r + a.pad, 0, h, va);
      W.load(r - a.pad - 1, top, h, vb);
#pragma unroll
      for (int i = 0; i < kBatch; i++)
        vc[i] = r + i < rb && in ? (unsigned)__ldg(own + (int64_t)(r + i) * w) : kNone;
#pragma unroll
      for (int i = 0; i < kBatch; i++) {
        if (r + i >= rb) break;
        if (!W.slide(va[i], vb[i])) return r + i;
        const unsigned v = vc[i];
        const bool here = v - slo < sn;
        float best = 0.0f;
        if (here) {
          best = cvalue<ND>(W, v, a);
          if (best > 0.0f) {
            sum += fixed24(best);
            nnz++;
          }
        }
        if (a.map && in && (here || (slo == 0 && v == kNone))) C[(int64_t)(r + i) * w] = best;
      }
    }
    return rb;
  };

  const int gap = (2 * a.pad) / kGroup + 2;   // idle groups worth a restart
  while (act) {
    const int g0 = __ffs(act) - 1;
    int g1 = g0 + 1;                          // groups [g0, g1)
    for (;;) {
      const unsigned rest = g1 < 32 ? act >> g1 : 0u;
      if (!rest) break;
      const int skip = __ffs(rest) - 1;
      if (skip >= gap) break;
      g1 += skip + 1;
    }
    act = g1 < 32 ? act & (0xFFFFFFFFu << g1) : 0u;
    const int re = min(r0 + g1 * kGroup, r1);
    int r = max(r0 + g0 * kGroup, LAST ? r0 + from - 1 : 0);
    while (r < re) {
      const int stop = run(r, re, 0u, size, 0u, size);
      if (stop == re) break;
      if (stop - r >= a.pad) {                // levels that have gone hold slots
        r = stop;
        continue;
      }
      if (!LAST) {
        if (t == 0) *left = (uint8_t)(stop - r0 + 1);
        act = 0;
        break;
      }
      // too many levels at once: ranges of levels that are sure to fit
      const int step = SLOTS - 1 - 2 * nd;
      for (int b = 0; b < a.size; b += step) {
        const int lo = max(b - nd, 0);
        run(stop, re, b, min(step, a.size - b), lo, min(b + step + nd, a.size) - lo);
      }
      break;
    }
  }

  sum = warp_sum(sum);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) nnz += __shfl_xor_sync(0xFFFFFFFFu, nnz, o);
  if (t == 0 && nnz) {
    Acc* A = acc + (size_t)f * kScales + s;
    atomicAdd(&A->sum, sum);
    atomicAdd(&A->nnz, nnz);
  }
}

// ---- top-k selection --------------------------------------------------------------------
//
// Positive c-values are at least 1/2 and below 2^15, so their float bits minus
// those of 1/2 are an order-preserving 27-bit key.  One pass takes a histogram
// (with sums) of its upper 11 bits, one of the lower 16 bits inside the bin
// that holds the k-th largest value.

constexpr int kBins = 2048, kFine = 65536, kTile = 256, kSelRows = 128, kFinish = 256;

struct Bin {
  unsigned long long low;       // sum of the keys' lower 16 bits
  unsigned n, pad;
};

__device__ __forceinline__ unsigned key(float c) { return __float_as_uint(c) - 0x3F000000u; }
__device__ __forceinline__ float value_of(unsigned key) { return __uint_as_float(key + 0x3F000000u); }

// The bin holding the need-th value counted from the top; `need` becomes its
// rank inside that bin.  A warp works on it together.
__device__ __forceinline__ unsigned pick(const Bin* bins, unsigned& need) {
  const int t = threadIdx.x & 31;
  constexpr int per = kBins / 32;
  const Bin* p = bins + (31 - t) * per;         // lane 0 has the largest values
  unsigned own = 0;
#pragma unroll 8
  for (int i = 0; i < per; i++) own += p[i].n;
  unsigned acc = own;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const unsigned v = __shfl_up_sync(0xFFFFFFFFu, acc, o);
    if (t >= o) acc += v;
  }
  const unsigned hit = __ballot_sync(0xFFFFFFFFu, acc >= need);
  const int lane = __ffs(hit) - 1;
  unsigned bin = 0, rem = 0;
  if (t == lane) {
    rem = need - (acc - own);
    int i = per - 1;
    for (; i > 0; i--) {
      if (p[i].n >= rem) break;
      rem -= p[i].n;
    }
    bin = (unsigned)((31 - t) * per + i);
  }
  need = __shfl_sync(0xFFFFFFFFu, rem, lane);
  return __shfl_sync(0xFFFFFFFFu, bin, lane);
}

// one block of 256 columns x 128 rows; calls fn(c-value) for the positive ones
template <typename Fn>
__device__ __forceinline__ void each_positive(const Cval& a, int s, int f, int tile,
                                              const float* cv, const uint8_t* flags, Fn&& fn) {
  const ScaleInfo& q = a.s[s];
  const int across = (q.w + kTile - 1) / kTile;
  const int c = (tile % across) * kTile + threadIdx.x, r0 = (tile / across) * kSelRows;
  const int r1 = min(r0 + kSelRows, q.h);
  if (c >= q.w) return;
  const float* C = cv + q.cv + (size_t)f * q.h * q.w + c;
  const uint8_t* F =
      flags + q.fl + (size_t)f * q.strips * ((q.h + kGroup - 1) / kGroup) + (c >> 5);
  for (int g = r0; g < r1; g += kGroup) {
    if (!F[(int64_t)(g / kGroup) * q.strips]) continue;       // never written: all zero
    float x[kGroup];
#pragma unroll
    for (int i = 0; i < kGroup; i++) x[i] = g + i < r1 ? C[(int64_t)(g + i) * q.w] : 0.0f;
#pragma unroll
    for (int i = 0; i < kGroup; i++)
      if (x[i] > 0.0f) fn(x[i]);
  }
}

__device__ __forceinline__ int tile_scale(const Cval& a) {
  int s = 0;
  while (s + 1 < kScales && (int)blockIdx.x >= a.tiles[s + 1]) s++;
  return s;
}

__global__ void coarse_kernel(const float* __restrict__ cv, const uint8_t* __restrict__ flags,
                              const Acc* acc, Bin* bins, unsigned* fine, const Cval a) {
  __shared__ unsigned n[kBins], low[kBins];
  const int f = blockIdx.y, s = tile_scale(a), tile = blockIdx.x - a.tiles[s];
  if (acc[(size_t)f * kScales + s].nnz <= (unsigned)a.s[s].k) return;
  const size_t slot = (size_t)f * kScales + s;
  // the next pass counts into this array: clear this block's part of it
  const int nt = a.tiles[s + 1] - a.tiles[s];
  const int z0 = (int)((int64_t)kFine * tile / nt), z1 = (int)((int64_t)kFine * (tile + 1) / nt);
  for (int i = z0 + (int)threadIdx.x; i < z1; i += kTile) fine[slot * kFine + i] = 0;
  for (int i = threadIdx.x; i < kBins; i += kTile) n[i] = low[i] = 0;
  __syncthreads();
  each_positive(a, s, f, tile, cv, flags, [&](float x) {
    const unsigned u = key(x);
    atomicAdd(&n[u >> 16], 1u);
    atomicAdd(&low[u >> 16], u & 0xFFFFu);      // at most 2^15 pixels a block
  });
  __syncthreads();
  Bin* out = bins + slot * kBins;
  for (int i = threadIdx.x; i < kBins; i += kTile)
    if (n[i]) {
      atomicAdd(&out[i].n, n[i]);
      atomicAdd(&out[i].low, (unsigned long long)low[i]);
    }
}

__global__ void fine_kernel(const float* __restrict__ cv, const uint8_t* __restrict__ flags,
                            const Acc* acc, const Bin* bins, unsigned* fine, const Cval a) {
  const int f = blockIdx.y, s = tile_scale(a), tile = blockIdx.x - a.tiles[s];
  if (acc[(size_t)f * kScales + s].nnz <= (unsigned)a.s[s].k) return;
  const size_t slot = (size_t)f * kScales + s;
  unsigned need = (unsigned)a.s[s].k;
  const unsigned bin = pick(bins + slot * kBins, need);
  unsigned* out = fine + slot * kFine;
  each_positive(a, s, f, tile, cv, flags, [&](float x) {
    const unsigned u = key(x);
    if ((u >> 16) == bin) atomicAdd(&out[u & 0xFFFFu], 1u);
  });
}

// mean of the k largest c-values per (frame, scale)
__global__ void finish_kernel(const Acc* acc, const Bin* bins, const unsigned* fine, const Cval a,
                              double* scores) {
  __shared__ unsigned count[kFinish];
  __shared__ unsigned long long part[kFinish / 32];
  const int f = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  const size_t slot = (size_t)f * kScales + s;
  const unsigned k = (unsigned)a.s[s].k;
  unsigned long long sum = acc[slot].sum;
  if (acc[slot].nnz > k) {
    unsigned need = k;
    const Bin* B = bins + slot * kBins;
    const unsigned bin = pick(B, need);
    sum = 0;
    for (unsigned i = t; i < kBins; i += kFinish)
      if (i > bin && B[i].n)
        sum += (B[i].n * (unsigned long long)(0x800000u | (i & 127u) << 16) + B[i].low) << (i >> 7);
    // the fine counts, from the largest value down
    constexpr int per = kFine / kFinish;
    const unsigned* q = fine + slot * kFine + (kFinish - 1 - t) * per;
    unsigned own = 0;
#pragma unroll 8
    for (int i = 0; i < per; i++) own += q[i];
    count[t] = own;
    __syncthreads();
    unsigned before = 0;
    for (int i = 0; i < t; i++) before += count[i];
    if (before < need && own) {
      unsigned room = need - before;
      for (int i = per - 1; i >= 0 && room; i--) {
        const unsigned m = min(q[i], room);
        room -= m;
        if (m)
          sum += m * fixed24(value_of((bin << 16) | (unsigned)((kFinish - 1 - t) * per + i)));
      }
    }
    sum = warp_sum(sum);
    if ((t & 31) == 0) part[t >> 5] = sum;
    __syncthreads();
    if (t == 0)
      for (int i = 1; i < kFinish / 32; i++) sum += part[i];
  }
  if (t == 0) scores[slot] = (double)sum * (1.0 / 16777216.0) / (double)k;
}

// a frame's score: the scales' means weighted 16, 8, 4, 2, 1, added in the order
// torch's CPU sum takes five values in, so that both devices give the same bits
__global__ void score_kernel(const double* s, int n, double norm, double* out) {
  const int f = blockIdx.x * blockDim.x + threadIdx.x;
  if (f >= n) return;
  s += (size_t)f * kScales;
  double t = __dadd_rn(__dmul_rn(s[0], 16.0), s[4]);
  for (int i = 1; i < 4; i++) t = __dadd_rn(t, __dmul_rn(s[i], (double)(16 >> i)));
  out[f] = __ddiv_rn(t, norm);
}

// ---- driver -------------------------------------------------------------------------------

struct Layout {
  size_t vm, cv, fine, next[kScales], flags, acc, bins, resume, zero, zero_bytes, total;
  Cval c;
};

inline size_t al(size_t b) { return (b + 255) & ~(size_t)255; }

// g frames at a time
inline Layout layout(int g, int h, int w, int speedup, double topk, int rows) {
  Layout L{};
  L.c.rows = rows;
  int sh = speedup ? (h + 1) >> 1 : h, sw = speedup ? (w + 1) >> 1 : w;
  size_t vm = 0, cv = 0, fl = 0, off = 0;
  bool map = false;
  for (int s = 0; s < kScales; s++) {
    ScaleInfo& q = L.c.s[s];
    q.h = sh;
    q.w = sw;
    q.strips = (sw + kLanes - 1) / kLanes;
    const long long num = (long long)sh * sw;
    q.k = (int)std::min<long long>(std::max<long long>((long long)(topk * (double)num), 1), num);
    map |= q.k < num;
    q.bands = (sh + rows - 1) / rows;
    L.c.first[s + 1] = L.c.first[s] + q.strips * q.bands;
    L.c.tiles[s + 1] = L.c.tiles[s] + (sw + kTile - 1) / kTile * ((sh + kSelRows - 1) / kSelRows);
    q.vm = vm;
    q.cv = cv;
    q.fl = fl;
    vm += (size_t)g * sh * sw;
    cv += (size_t)g * sh * sw;
    fl += (size_t)g * q.strips * ((sh + kGroup - 1) / kGroup);
    if (s > 0 || speedup) {
      L.next[s] = off;                         // the decimated input of scale s
      off += al(sizeof(uint16_t) * (size_t)g * sh * sw);
    }
    sh = (sh + 1) >> 1;
    sw = (sw + 1) >> 1;
  }
  L.c.map = map;
  L.vm = off;
  off += al(sizeof(uint16_t) * vm);
  L.cv = off;
  if (map) off += al(sizeof(float) * cv);
  L.fine = off;
  if (map) off += al(sizeof(unsigned) * (size_t)g * kScales * kFine);
  L.zero = off;                                // everything from here starts as 0
  L.flags = off;
  off += al(fl);
  L.acc = off;
  off += al(sizeof(Acc) * (size_t)g * kScales);
  L.resume = off;
  off += al((size_t)g * L.c.first[kScales]);
  L.bins = off;
  if (map) off += al(sizeof(Bin) * (size_t)g * kScales * kBins);
  L.zero_bytes = off - L.zero;
  L.total = off;
  return L;
}

template <typename T>
void launch_prep(const void* src, const Prep& p, const int* iy, const int* ix, int n,
                 uint16_t* vm, uint16_t* next, uint8_t* flags, int* bad, cudaStream_t st) {
  const dim3 grid((p.w + kInner - 1) / kInner, (p.h + p.rows - 1) / p.rows, n);
  if (iy)
    prep_kernel<T, true><<<grid, kLanes, 0, st>>>((const T*)src, p, iy, ix, vm, next, flags, bad);
  else
    prep_kernel<T, false><<<grid, kLanes, 0, st>>>((const T*)src, p, iy, ix, vm, next, flags,
                                                   bad);
}

template <int CH, int ND>
void launch_cval(dim3 grid, const uint16_t* vm, const uint8_t* flags, float* cv, Acc* acc,
                 uint8_t* resume, const Cval& c, cudaStream_t st) {
  cval_kernel<CH, ND, 56, 256, false><<<grid, kLanes, 0, st>>>(vm, flags, cv, acc, resume, c);
  cval_kernel<CH, ND, 160, 2048, true><<<grid, kLanes, 0, st>>>(vm, flags, cv, acc, resume, c);
}

}  // namespace cmb
}  // namespace

extern "C" {

// Workspace bytes fav_cuda_cambi needs to take `group` frames at a time.
FA_API int fav_cuda_cambi_workspace(int group, int h, int w, int speedup, double topk, int rows,
                                    int64_t* bytes) {
  if (!bytes || group <= 0 || h <= 0 || w <= 0 || rows <= 0) return FA_E_ARG;
  *bytes = (int64_t)cmb::layout(group, h, w, speedup, topk, rows).total;
  return FA_OK;
}

// src: n frames (in_h, in_w), strides in samples; dtype 0 = uint8, 1 = uint16
// (or int16 bits), 2 = int32, 3 = float32 in [0, 1]; max_val: the largest legal
// sample.  iy / ix: device int32 nearest-neighbour rows / columns of the
// (h, w) working size, or NULL when it is the input size.  scores: (n, 5)
// float64 pooled c-values per scale.  bad: device int32 (zeroed by the
// caller), set when a sample was illegal.  rows: rows per c-value block, a
// multiple of 8 up to 128.
FA_API int fav_cuda_cambi(const void* src, int dtype, int n, int in_h, int in_w, int64_t fs,
                          int64_t rs, int bit_depth, int max_val, int h, int w, const void* iy,
                          const void* ix, int anti_dither, int window_size, int mask_index,
                          int speedup, int num_diffs, const int* tvi_adj, int vlt,
                          const int* weights, int band_base, int band_size, double topk,
                          void* scores, void* bad, int group, int rows, void* workspace,
                          void* stream) {
  using namespace cmb;
  if (!src || !scores || !bad || !workspace || !tvi_adj || !weights) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || in_h <= 0 || in_w <= 0 || group <= 0) return FA_E_SHAPE;
  if (n > 65535 || h > 65535 * 8 || (iy == nullptr) != (ix == nullptr)) return FA_E_SHAPE;
  if (num_diffs < 1 || num_diffs > 32 || band_size <= 0 || band_size >= kMaxLevels) return FA_E_ARG;
  if (window_size < 1 || window_size > 65) return FA_E_WINDOW;
  if (rows < kGroup || rows > 128 || (rows & (kGroup - 1))) return FA_E_ARG;
  if (dtype < 0 || dtype > 3) return FA_E_DTYPE;
  cudaStream_t st = (cudaStream_t)stream;
  const int64_t elem = dtype == 0 ? 1 : dtype == 1 ? 2 : 4;
  group = std::min(group, n);
  Layout L = layout(group, h, w, speedup, topk, rows);
  Cval& C = L.c;
  C.pad = window_size >> 1;
  C.nd = num_diffs;
  C.vlt = vlt;
  C.base = band_base;
  C.size = band_size;
  for (int d = 0; d < 32; d++) {
    C.tvi[d] = d < num_diffs ? tvi_adj[d] : 0;
    C.wt[d] = d < num_diffs ? weights[d] : 0;
  }
  const int blocks = C.first[kScales], tiles = C.tiles[kScales];

  Prep p;
  p.fs = fs;
  p.rs = rs;
  p.h = h;
  p.w = w;
  p.nh = (h + 1) >> 1;
  p.nw = (w + 1) >> 1;
  p.up = bit_depth < 10 ? 10 - bit_depth : 0;
  p.down = bit_depth > 10 ? bit_depth - 10 : 0;
  p.rnd = p.down ? 1 << (p.down - 1) : 0;
  p.mx = (unsigned)max_val;
  p.dither = anti_dither != 0;
  p.speedup = speedup != 0;
  p.mask_index = mask_index;
  p.base = band_base;
  p.size = band_size;
  p.strips = (w + kLanes - 1) / kLanes;
  p.rows = rows;

  char* ws = (char*)workspace;
  uint16_t* vm = (uint16_t*)(ws + L.vm);
  float* cv = (float*)(ws + L.cv);
  uint8_t* flags = (uint8_t*)(ws + L.flags);
  Acc* acc = (Acc*)(ws + L.acc);
  Bin* bins = (Bin*)(ws + L.bins);
  unsigned* fine = (unsigned*)(ws + L.fine);
  uint8_t* resume = (uint8_t*)(ws + L.resume);
  auto image = [&](int s) { return (uint16_t*)(ws + L.next[s]); };

  for (int f0 = 0; f0 < n; f0 += group) {
    const int g = std::min(group, n - f0);
    cudaError_t e = cudaMemsetAsync(ws + L.zero, 0, L.zero_bytes, st);
    if (e != cudaSuccess) return -(int)e;
    const char* from = (const char*)src + (int64_t)f0 * fs * elem;
    uint16_t* first_next = image(speedup ? 0 : 1);
    const int *jy = (const int*)iy, *jx = (const int*)ix;
    switch (dtype) {
      case 0: launch_prep<uint8_t>(from, p, jy, jx, g, vm, first_next, flags, (int*)bad, st); break;
      case 1: launch_prep<uint16_t>(from, p, jy, jx, g, vm, first_next, flags, (int*)bad, st); break;
      case 2: launch_prep<uint32_t>(from, p, jy, jx, g, vm, first_next, flags, (int*)bad, st); break;
      default: launch_prep<F32In>(from, p, jy, jx, g, vm, first_next, flags, (int*)bad, st); break;
    }
    for (int s = speedup ? 0 : 1; s < kScales; s++) {
      const ScaleInfo& q = C.s[s];
      const bool more = s + 1 < kScales;
      const dim3 grid((q.w + kScaleInner - 1) / kScaleInner, (q.h + kGroup - 1) / kGroup, g);
      scale_kernel<<<grid, kLanes, 0, st>>>(image(s), q.h, q.w, more ? C.s[s + 1].h : 0,
                                            more ? C.s[s + 1].w : 0, band_base, band_size,
                                            q.strips, vm + q.vm,
                                            more ? image(s + 1) : nullptr, flags + q.fl);
    }
    const bool narrow = C.pad <= 16;
    if (num_diffs == 4 && narrow)
      launch_cval<2, 4>(dim3(blocks, g), vm, flags, cv, acc, resume, C, st);
    else if (num_diffs == 4)
      launch_cval<3, 4>(dim3(blocks, g), vm, flags, cv, acc, resume, C, st);
    else if (narrow)
      launch_cval<2, 0>(dim3(blocks, g), vm, flags, cv, acc, resume, C, st);
    else
      launch_cval<3, 0>(dim3(blocks, g), vm, flags, cv, acc, resume, C, st);
    if (C.map) {
      coarse_kernel<<<dim3(tiles, g), kTile, 0, st>>>(cv, flags, acc, bins, fine, C);
      fine_kernel<<<dim3(tiles, g), kTile, 0, st>>>(cv, flags, acc, bins, fine, C);
    }
    finish_kernel<<<dim3(g, kScales), kFinish, 0, st>>>(acc, bins, fine, C,
                                                        (double*)scores + (size_t)f0 * kScales);
  }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

// The frame scores (n) of the per-scale means `scores` (n, 5).
FA_API int fav_cuda_cambi_pool(const double* scores, int n, double norm, double* out,
                               void* stream) {
  if (!scores || !out) return FA_E_ARG;
  if (n <= 0) return FA_E_SHAPE;
  cmb::score_kernel<<<(n + 31) / 32, 32, 0, (cudaStream_t)stream>>>(scores, n, norm, out);
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

}  // extern "C"

#endif
