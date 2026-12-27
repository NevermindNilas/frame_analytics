// XPSNR (ffmpeg vf_xpsnr.c), CUDA: the integer block statistics.
//
// One launch per plane and no intermediate: a CUDA block is an XPSNR block,
// each thread owns a column of it (a 2-pixel column in the downsampled mode)
// and walks down the rows with the filter's row sums in registers, so the
// spatial and temporal activity and the SSE come out of one read of the
// planes.  Input is converted on the fly and range-checked on the way: a
// sample outside the bit depth sets the top bit of its block's SSE.

#ifndef FRAME_ANALYTICS_VIDEO_XPSNR_CUDA_H
#define FRAME_ANALYTICS_VIDEO_XPSNR_CUDA_H

#include "fa_video_xpsnr.h"

#include <cuda_runtime.h>

namespace {
namespace xps {

constexpr int kMaxT = 256;

struct F32In { float v; };   // [0, 1] floats, quantised to the bit depth

__device__ __forceinline__ unsigned ld(const uint16_t* p, unsigned mx, unsigned& bad) {
  const unsigned v = __ldg(p);
  bad |= v > mx;
  return v;
}
__device__ __forceinline__ unsigned ld(const uint8_t* p, unsigned mx, unsigned& bad) {
  const unsigned v = __ldg(p);
  bad |= v > mx;
  return v;
}
__device__ __forceinline__ unsigned ld(const uint32_t* p, unsigned mx, unsigned& bad) {
  const unsigned v = __ldg(p);
  bad |= v > mx;
  return v;
}
// round((double)x * mx), half to even: the product as an exact float pair
__device__ __forceinline__ unsigned ld(const F32In* p, unsigned mx, unsigned& bad) {
  const float x = __ldg(&p->v), m = (float)mx;
  const float hi = __fmul_rn(x, m), lo = __fmaf_rn(x, m, -hi);
  const float r0 = floorf(hi);
  const float d = (hi - r0) - 0.5f;   // exact
  int v = (int)r0;
  if (d > -lo || (d == -lo && (v & 1))) v++;
  bad |= !(x == x) || (unsigned)v > mx;
  return (unsigned)v;
}

template <typename T>
struct Src {
  const T* org;   // frame 0
  const T* rec;
  const T* m1;    // the original's frames -1 and -2; null = all zero
  const T* m2;
  int64_t ofs, ors, rfs, rrs;   // frame and row strides, in samples
  // frame f - k of the original
  __device__ __forceinline__ const T* prev(int f, int k) const {
    if (f >= k) return org + (int64_t)(f - k) * ofs;
    return f - k == -1 ? m1 : m2;
  }
  // the history planes are dense
  __device__ __forceinline__ int64_t prev_stride(int f, int k, int w) const {
    return f >= k ? ors : (int64_t)w;
  }
};

// adds the threads' sums of a block and stores them as one item of `out`
template <int M>
__device__ __forceinline__ void block_store(uint64_t (&v)[M], unsigned bad, uint64_t* out) {
  __shared__ uint64_t part[M][kMaxT / 32];
  __shared__ int any[kMaxT / 32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const unsigned act = __activemask();
  const int nl = __popc(act);
  for (int m = 0; m < M; m++) {
    unsigned lo = (unsigned)v[m], hi = (unsigned)(v[m] >> 32);
    uint64_t s = v[m];
    for (int o = 1; o < 32; o <<= 1) {
      // lanes past the block (a last, partial warp) are simply absent
      const int src = lane + o;
      lo = __shfl_down_sync(act, (unsigned)s, o);
      hi = __shfl_down_sync(act, (unsigned)(s >> 32), o);
      if (src < nl) s += ((uint64_t)hi << 32) | lo;
    }
    if (lane == 0) part[m][warp] = s;
  }
  const bool b = __any_sync(act, bad != 0);
  if (lane == 0) any[warp] = b;
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = (blockDim.x + 31) >> 5;
    uint64_t flag = 0;
    for (int m = 0; m < M; m++) {
      uint64_t s = 0;
      for (int q = 0; q < nw; q++) s += part[m][q];
      if (m == 0) {
        for (int q = 0; q < nw; q++) flag |= any[q] ? fav_xpsnr::kBad : 0;
        s |= flag;
      }
      out[m] = s;
    }
  }
}

// 2048x1152 and below: 3x3 high-pass at every interior pixel.  With
// G = 2c + l + r of a row, the filter 12c - 2(l + r + u + d) - corners is
// 16c - 2G(y) - G(y - 1) - G(y + 1).
template <typename T, int ORD>
__global__ void luma_kernel(const Src<T> s, int h, int w, int b, int nbx, int nblk,
                            unsigned mx, uint64_t* out) {
  const int f = blockIdx.z, bx = blockIdx.x * b, by = blockIdx.y * b;
  const int xe = min(bx + b, w), ye = min(by + b, h);
  uint64_t acc[3] = {0, 0, 0};
  unsigned bad = 0;
  const T* O = s.org + (int64_t)f * s.ofs;
  const T* R = s.rec + (int64_t)f * s.rfs;
  const T* P1 = ORD >= 1 ? s.prev(f, 1) : nullptr;
  const T* P2 = ORD == 2 ? s.prev(f, 2) : nullptr;
  const int64_t s1 = s.prev_stride(f, 1, w), s2 = s.prev_stride(f, 2, w);
  for (int x = bx + threadIdx.x; x < xe; x += blockDim.x) {
    const bool in = x >= 1 && x < w - 1;
    const int xl = x > 0 ? x - 1 : 0, xr = x < w - 1 ? x + 1 : x;
    auto row = [&](int y, int& c, int& g) {
      const T* p = O + (int64_t)y * s.ors;
      c = (int)ld(p + x, mx, bad);
      g = 2 * c + (int)ld(p + xl, mx, bad) + (int)ld(p + xr, mx, bad);
    };
    int cm, gu = 0, gm, cd = 0, gd = 0;
    if (by > 0) row(by - 1, cd, gu);
    row(by, cm, gm);
    unsigned sa = 0, ta = 0, sse32 = 0;
    uint64_t sse = 0;
    for (int y = by; y < ye; y++) {
      if (y + 1 < h) row(y + 1, cd, gd);
      if (in && y >= 1 && y < h - 1) sa += (unsigned)abs(16 * cm - 2 * gm - gu - gd);
      const int d = cm - (int)ld(R + (int64_t)y * s.rrs + x, mx, bad);
      if (sizeof(T) == 1)
        sse32 += (unsigned)(d * d);
      else
        sse += (uint64_t)((int64_t)d * d);
      if (ORD >= 1) {
        int t = cm;
        unsigned skip = 0;
        const int p1 = P1 ? (int)ld(P1 + (int64_t)y * s1 + x, mx, skip) : 0;
        t -= ORD == 2 ? 2 * p1 : p1;
        if (ORD == 2 && P2) t += (int)ld(P2 + (int64_t)y * s2 + x, mx, skip);
        ta += (unsigned)abs(t);
      }
      gu = gm;
      gm = gd;
      cm = cd;
    }
    acc[0] += sse + sse32;
    acc[1] += sa;
    acc[2] += ta;
  }
  block_store(acc, bad, out + ((int64_t)f * nblk + (int64_t)blockIdx.y * nbx + blockIdx.x) * 3);
}

// above 2048x1152: the 6x6 high-pass and the frame differences on 2x2 cells;
// samples past the plane read 0.  A row gives C = p[x] + p[x+1], N = p[x-1] +
// p[x+2], F = p[x-2] + p[x+3]; the filter is 12C - 3N - F on the cell's two
// rows, -3C - 2N - F one row out, -C - N two rows out.
template <typename T, int ORD>
__global__ void luma_ds_kernel(const Src<T> s, int h, int w, int b, int nbx, int nblk,
                               unsigned mx, uint64_t* out) {
  const int f = blockIdx.z, bx = blockIdx.x * b, by = blockIdx.y * b;
  const int xe = min(bx + b, w), ye = min(by + b, h);
  uint64_t acc[3] = {0, 0, 0};
  unsigned bad = 0;
  const T* O = s.org + (int64_t)f * s.ofs;
  const T* R = s.rec + (int64_t)f * s.rfs;
  const T* P1 = ORD >= 1 ? s.prev(f, 1) : nullptr;
  const T* P2 = ORD == 2 ? s.prev(f, 2) : nullptr;
  const int64_t s1 = s.prev_stride(f, 1, w), s2 = s.prev_stride(f, 2, w);
  for (int x = bx + 2 * (int)threadIdx.x; x < xe; x += 2 * blockDim.x) {
    const bool in = x >= 2 && x < w - 2, right = x + 1 < w;
    // one pair of rows: what it adds to the cell itself, to the cell above
    // (as its rows +2, +3) and to the cell below (as its rows -2, -1)
    auto pair = [&](int y, int& own, int& up, int& down, int& sum, int& c0, int& c1, int& c2,
                    int& c3) {
      own = up = down = sum = 0;
      c0 = c1 = c2 = c3 = 0;
      for (int k = 0; k < 2; k++) {
        if (y + k >= h) break;
        const T* p = O + (int64_t)(y + k) * s.ors + x;
        const int a = (int)ld(p, mx, bad), e = right ? (int)ld(p + 1, mx, bad) : 0;
        if (k == 0) { c0 = a; c1 = e; } else { c2 = a; c3 = e; }
        const int C = a + e;
        sum += C;
        if (!in) continue;
        const int N = (int)ld(p - 1, mx, bad) + (x + 2 < w ? (int)ld(p + 2, mx, bad) : 0);
        const int F = (int)ld(p - 2, mx, bad) + (x + 3 < w ? (int)ld(p + 3, mx, bad) : 0);
        const int B = 3 * C + 2 * N + F, D = C + N;
        own += 12 * C - 3 * N - F;
        up -= k == 0 ? B : D;
        down -= k == 0 ? D : B;
      }
    };
    auto cell = [&](const T* P, int64_t rs, int y) {   // 2x2 sum of a history frame
      if (!P) return 0;
      unsigned skip = 0;
      int v = 0;
      for (int k = 0; k < 2; k++) {
        if (y + k >= h) break;
        const T* p = P + (int64_t)(y + k) * rs + x;
        v += (int)ld(p, mx, skip) + (right ? (int)ld(p + 1, mx, skip) : 0);
      }
      return v;
    };
    int own, up, down, sum, a[4], q0, q1, q2, q3;
    int down_prev = 0;
    if (by > 0) pair(by - 2, own, up, down_prev, sum, a[0], a[1], a[2], a[3]);
    pair(by, own, up, down, sum, a[0], a[1], a[2], a[3]);
    unsigned sa = 0, ta = 0, sse32 = 0;
    uint64_t sse = 0;
    for (int y = by; y < ye; y += 2) {
      int own2 = 0, up2 = 0, down2 = 0, sum2 = 0;
      q0 = q1 = q2 = q3 = 0;
      if (y + 2 < h) pair(y + 2, own2, up2, down2, sum2, q0, q1, q2, q3);
      if (in && y >= 2 && y < h - 2) sa += (unsigned)abs(down_prev + own + up2);
      for (int k = 0; k < 4; k++) {
        const int yy = y + (k >> 1), xx = x + (k & 1);
        if (yy >= h || xx >= w) continue;
        const int d = a[k] - (int)ld(R + (int64_t)yy * s.rrs + xx, mx, bad);
        if (sizeof(T) == 1)
          sse32 += (unsigned)(d * d);
        else
          sse += (uint64_t)((int64_t)d * d);
      }
      if (ORD >= 1) {
        int t = sum - (ORD == 2 ? 2 : 1) * cell(P1, s1, y);
        if (ORD == 2) t += cell(P2, s2, y);
        ta += (unsigned)abs(t);
      }
      down_prev = down;
      own = own2; up = up2; down = down2; sum = sum2;
      a[0] = q0; a[1] = q1; a[2] = q2; a[3] = q3;
    }
    acc[0] += sse + sse32;
    acc[1] += sa;
    acc[2] += ta;
  }
  block_store(acc, bad, out + ((int64_t)f * nblk + (int64_t)blockIdx.y * nbx + blockIdx.x) * 3);
}

// SSE of bh x bw blocks (chroma planes)
template <typename T>
__global__ void sse_kernel(const T* org, const T* rec, int64_t ofs, int64_t ors, int64_t rfs,
                           int64_t rrs, int h, int w, int bh, int bw, int nbx, int nblk,
                           unsigned mx, uint64_t* out) {
  const int f = blockIdx.z, bx = blockIdx.x * bw, by = blockIdx.y * bh;
  const int xe = min(bx + bw, w), ye = min(by + bh, h);
  uint64_t acc[1] = {0};
  unsigned bad = 0;
  for (int x = bx + threadIdx.x; x < xe; x += blockDim.x)
    for (int y = by; y < ye; y++) {
      const int d = (int)ld(org + (int64_t)f * ofs + (int64_t)y * ors + x, mx, bad) -
                    (int)ld(rec + (int64_t)f * rfs + (int64_t)y * rrs + x, mx, bad);
      acc[0] += (uint64_t)((int64_t)d * d);
    }
  block_store(acc, bad, out + (int64_t)f * nblk + (int64_t)blockIdx.y * nbx + blockIdx.x);
}

template <typename T>
int launch_luma(const Src<T>& s, int n, int h, int w, int b, int ds, int order, unsigned mx,
                uint64_t* out, cudaStream_t st) {
  const int nbx = (w + b - 1) / b, nby = (h + b - 1) / b, nblk = nbx * nby;
  const dim3 grid(nbx, nby, n);
  const int T0 = ds ? b / 2 : b;
  const int nt = T0 < kMaxT ? T0 : kMaxT;
#define FAV_L(K)                                                                        \
  switch (order) {                                                                      \
    case 0: K<T, 0><<<grid, nt, 0, st>>>(s, h, w, b, nbx, nblk, mx, out); break;        \
    case 1: K<T, 1><<<grid, nt, 0, st>>>(s, h, w, b, nbx, nblk, mx, out); break;        \
    default: K<T, 2><<<grid, nt, 0, st>>>(s, h, w, b, nbx, nblk, mx, out); break;       \
  }
  if (ds) {
    FAV_L(luma_ds_kernel)
  } else {
    FAV_L(luma_kernel)
  }
#undef FAV_L
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

}  // namespace xps
}  // namespace

extern "C" {

// The original's luma `org` and the decoded `rec` (n, h, w), strides in
// samples; m1 / m2: the original's two previous frames (h, w), dense, or NULL
// for all-zero ones.  dtype 0 = uint8, 1 = uint16, 2 = int32, 3 = float32 in
// [0, 1].  order: temporal difference 0 (none), 1 or 2.  max_val: the largest
// legal sample.  out: (n, blocks, 3) uint64 {SSE, spatial, temporal}.
FA_API int fav_cuda_xpsnr_luma(const void* org, const void* rec, const void* m1, const void* m2,
                               int dtype, int n, int h, int w, int64_t ofs, int64_t ors,
                               int64_t rfs, int64_t rrs, int b, int ds, int order, int max_val,
                               void* out, void* stream) {
  using namespace xps;
  if (!org || !rec || !out) return FA_E_ARG;
  if (n <= 0 || n > 65535 || h <= 0 || w <= 0 || b < 4 || (b & 3)) return FA_E_SHAPE;
  if ((h + b - 1) / b > 65535) return FA_E_SHAPE;
  cudaStream_t st = (cudaStream_t)stream;
  uint64_t* o = (uint64_t*)out;
#define FAV_X(T)                                                                             \
  return launch_luma<T>(Src<T>{(const T*)org, (const T*)rec, (const T*)m1, (const T*)m2, ofs, \
                               ors, rfs, rrs},                                               \
                        n, h, w, b, ds, order, (unsigned)max_val, o, st)
  switch (dtype) {
    case 0: FAV_X(uint8_t);
    case 1: FAV_X(uint16_t);
    case 2: FAV_X(uint32_t);
    case 3: FAV_X(F32In);
    default: return FA_E_DTYPE;
  }
#undef FAV_X
}

// SSE of the bh x bw blocks of one plane: out (n, blocks) uint64
FA_API int fav_cuda_xpsnr_sse(const void* org, const void* rec, int dtype, int n, int h, int w,
                              int64_t ofs, int64_t ors, int64_t rfs, int64_t rrs, int bh, int bw,
                              int max_val, void* out, void* stream) {
  using namespace xps;
  if (!org || !rec || !out) return FA_E_ARG;
  if (n <= 0 || n > 65535 || h <= 0 || w <= 0 || bh <= 0 || bw <= 0) return FA_E_SHAPE;
  const int nbx = (w + bw - 1) / bw, nby = (h + bh - 1) / bh;
  if (nby > 65535) return FA_E_SHAPE;
  const dim3 grid(nbx, nby, n);
  const int nt = bw < kMaxT ? bw : kMaxT;
  cudaStream_t st = (cudaStream_t)stream;
#define FAV_X(T)                                                                              \
  sse_kernel<T><<<grid, nt, 0, st>>>((const T*)org, (const T*)rec, ofs, ors, rfs, rrs, h, w, \
                                     bh, bw, nbx, nbx * nby, (unsigned)max_val, (uint64_t*)out)
  switch (dtype) {
    case 0: FAV_X(uint8_t); break;
    case 1: FAV_X(uint16_t); break;
    case 2: FAV_X(uint32_t); break;
    case 3: FAV_X(F32In); break;
    default: return FA_E_DTYPE;
  }
#undef FAV_X
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -(int)e;
}

// host side: see fa_video_xpsnr.h
FA_API int fav_cuda_xpsnr_finish(const void* luma, int n, int h, int w, int b, int ds,
                                 int bit_depth, double avg_act, int nchroma,
                                 const void* const* chroma, const int* nblk_c, void* wsse) {
  try {
    return fav_xpsnr::finish((const uint64_t*)luma, n, h, w, b, ds, bit_depth, avg_act, nchroma,
                             (const uint64_t* const*)chroma, nblk_c, (uint64_t*)wsse);
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"

#endif
