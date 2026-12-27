// Shared by the spectral metrics (FSIM, SR-SIM, VSI) on CUDA:
//
//   Front / box_planes   box-mean decimation straight from the input, with the
//                        colour transform folded in (it is linear, so it runs
//                        on the window sums)
//   fft_lines            1-D FFTs of any length in shared memory, a batch of
//                        lines per block
//   last_block           "am I the block that finishes this image?", so a
//                        reduction needs no launch of its own

#ifndef FRAME_ANALYTICS_SPECTRAL_CUDA_H
#define FRAME_ANALYTICS_SPECTRAL_CUDA_H

#include "iqa_cuda.h"

#include <type_traits>

namespace fa {
namespace iqa {

// Single instructions, about one ulp; denormals count as zero. The IEEE ones the
// library is compiled for cost ten times that where a kernel is full of them.
__device__ __forceinline__ float fast_sqrt(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float fast_rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float median5(const float* v) {
  const float lo = fmaxf(fminf(v[0], v[1]), fminf(v[2], v[3])), hi = fminf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
  return fmaxf(fminf(lo, hi), fminf(fmaxf(lo, hi), v[4]));
}

// A level most of an h x w plane is near, whatever single samples do: the median
// of the centre and the quarter points. Taking it off before an FFT whose DC is
// not used cuts the rounding error.
__device__ __forceinline__ void level_samples(const float* __restrict__ p, int h, int w, float (&v)[5]) {
  const int64_t y0 = h / 4 * static_cast<int64_t>(w), y1 = 3 * h / 4 * static_cast<int64_t>(w);
  const int x0 = w / 4, x1 = 3 * w / 4;
  v[0] = p[y0 + x0];
  v[1] = p[y0 + x1];
  v[2] = p[y1 + x0];
  v[3] = p[y1 + x1];
  v[4] = p[static_cast<int64_t>(h / 2) * w + w / 2];
}
__device__ __forceinline__ float plane_level(const float* __restrict__ p, int h, int w) {
  float v[5];
  level_samples(p, h, w, v);
  return median5(v);
}

// (2ab + c) / (a^2 + b^2 + c): one for a = b, however the products round, and
// good to a few ulp near zero too, where roots and small powers are taken of it
__device__ __forceinline__ float similar(float a, float b, float c) {
  const float t = (a - b) * (a - b), d = a * a + b * b + c, r = fast_rcp(d);
  return t + t > d ? fmaf(a + a, b, c) * r : 1.0f - t * r;
}

// Scharr gradient magnitude / 16; q: upper left of the 3 x 3 samples, rows SW apart
template <int SW>
__device__ __forceinline__ float scharr(const float* q) {
  const float dx = 3.0f * ((q[0] - q[2]) + (q[2 * SW] - q[2 * SW + 2])) + 10.0f * (q[SW] - q[SW + 2]);
  const float dy = 3.0f * ((q[0] - q[2 * SW]) + (q[2] - q[2 * SW + 2])) + 10.0f * (q[1] - q[2 * SW + 1]);
  return fast_sqrt(dx * dx + dy * dy) * (1.0f / 16.0f);
}

// Extrema by atomicMax on zeroed words: x -> a key ordered like x and above 0,
// and the bitwise complement of the key for the minimum.
__device__ __forceinline__ unsigned int order_key(float x) {
  const unsigned int u = __float_as_uint(x);
  return u & 0x80000000u ? ~u : u | 0x80000000u;
}
__device__ __forceinline__ float key_value(unsigned int k) {
  return __uint_as_float(k & 0x80000000u ? k & 0x7fffffffu : ~k);
}
struct Extrema {
  unsigned int nlo = 0, hi = 0;
  __device__ __forceinline__ void add(float x) {
    const unsigned int k = order_key(x);
    nlo = max(nlo, ~k);
    hi = max(hi, k);
  }
};

// Block-wide extrema into to[k][max of ~key, max of key], one atomic per word
// and block: a warp each would queue up at the few words all blocks share.
// smem: a word per warp and value. blockDim.x >= 2 K.
template <int K>
__device__ __forceinline__ void publish_extrema(Extrema (&e)[K], unsigned int* smem, unsigned int* to) {
  const int tid = threadIdx.x, wid = tid >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      e[k].nlo = max(e[k].nlo, __shfl_down_sync(0xffffffffu, e[k].nlo, off));
      e[k].hi = max(e[k].hi, __shfl_down_sync(0xffffffffu, e[k].hi, off));
    }
    if ((tid & 31) == 0) {
      smem[wid * 2 * K + 2 * k] = e[k].nlo;
      smem[wid * 2 * K + 2 * k + 1] = e[k].hi;
    }
  }
  __syncthreads();
  if (tid < 2 * K) {
    unsigned int m = 0;
    for (int w = 0; w < static_cast<int>(blockDim.x >> 5); ++w) m = max(m, smem[w * 2 * K + tid]);
    atomicMax(to + tid, m);
  }
}

// f(integral_constant<0>) ... f(integral_constant<N-1>), unrolled
template <int I, int N, class F>
__device__ __forceinline__ void cfor(const F& f) {
  if constexpr (I < N) {
    f(std::integral_constant<int, I>{});
    cfor<I + 1, N>(f);
  }
}

// --------------------------------------------------------------------------
// decimated planes
// --------------------------------------------------------------------------

constexpr int EDGE_ZERO = 0, EDGE_CLAMP = 1;

// Output sample (oy, ox) is the mean over rows oy*f - off ... + f - 1 and the
// same columns; beyond the image lies zero (after the colour transform: the
// constant is not there either) or the edge pixel.
struct Front {
  Shape s;
  int f, off, edge;
  int h, w;
  int planes;            // how many rows of k are used
  float k[3][4];         // r, g, b, constant; the window mean's 1/f^2 folded in
};

static inline Front make_front(const Shape& s, int f, int off, int edge, int h, int w, int planes,
                               const double* k) {
  Front F{};
  F.s = s;
  F.f = f;
  F.off = off;
  F.edge = edge;
  F.h = h;
  F.w = w;
  F.planes = planes;
  for (int p = 0; p < planes; ++p)
    for (int c = 0; c < 4; ++c)
      F.k[p][c] = static_cast<float>(c < 3 ? k[4 * p + c] / (static_cast<double>(f) * f)
                                           : k[4 * p + c]);
  return F;
}

// Sums over an R x Q (or smaller) piece of the window: rows y ... y + ny - 1,
// columns x ... x + nx - 1, three channels. All loads are issued before the
// first is used -- one DRAM latency per piece, not one per pixel. The piece
// overlaps the image; rows and columns off it count as zero or as the edge.
template <int R, int Q, typename T>
__device__ __forceinline__ void piece_sum(const T* const (&p)[3], const Front& F, int64_t base,
                                          int y, int ny, int x, int nx, float (&s)[3]) {
  constexpr int G = Q < 4 ? Q : 4;           // columns summed first
  static_assert(Q == 1 || Q == 2 || Q % 4 == 0, "whole groups");
  float v[R][3][Q];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const int yi = y + r, yc = min(max(yi, 0), F.s.h - 1);
    const bool on_y = r < ny && (F.edge == EDGE_CLAMP || yc == yi);
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
      for (int i = 0; i < Q; ++i) {
        const int xi = x + i, xc = min(max(xi, 0), F.s.w - 1);
        const bool on = c < F.s.c && on_y && i < nx && (F.edge == EDGE_CLAMP || xc == xi);
        v[r][c][i] = on ? ld(p[c], base + yc * F.s.sh + xc) : 0.0f;
      }
  }
#pragma unroll
  for (int r = 0; r < R; ++r)
#pragma unroll
    for (int c = 0; c < 3; ++c)
#pragma unroll
      for (int i = 0; i < Q; i += G) {
        if constexpr (G == 4) s[c] += (v[r][c][i] + v[r][c][i + 1]) + (v[r][c][i + 2] + v[r][c][i + 3]);
        else if constexpr (G == 2) s[c] += v[r][c][i] + v[r][c][i + 1];
        else s[c] += v[r][c][i];
      }
}
// 4 x 4 bytes by the aligned word: the word a valid byte lives in is always readable
__device__ __forceinline__ void word_sum(const unsigned char* const (&p)[3], int C, const Front& F,
                                         int64_t base, int y, int ny, int x, int nx, float (&s)[3]) {
  const int xa = min(max(x, 0), F.s.w - 1), xb = max(min(x + nx, F.s.w), xa + 1);
  const int extra = F.edge == EDGE_CLAMP ? nx - (xb - xa) : 0;     // (then x >= 0)
  unsigned int lo[4][3], hi[4][3], lead[4][3];
  bool on[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int yi = y + r, yc = min(max(yi, 0), F.s.h - 1);
    on[r] = r < ny && (F.edge == EDGE_CLAMP || yc == yi);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      lo[r][c] = hi[r][c] = lead[r][c] = 0;
      if (on[r] && c < C) {
        const uintptr_t a = reinterpret_cast<uintptr_t>(p[c] + base + yc * F.s.sh + xa);
        lead[r][c] = static_cast<unsigned int>(a) & 3u;
        lo[r][c] = *reinterpret_cast<const unsigned int*>(a & ~static_cast<uintptr_t>(3));
        hi[r][c] = *reinterpret_cast<const unsigned int*>((a + (xb - xa - 1)) & ~static_cast<uintptr_t>(3));
      }
    }
  }
  const unsigned int mask = 0xffffffffu >> (8 * (4 - (xb - xa)));
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    unsigned int t = 0, edge = 0;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const unsigned int v = __funnelshift_r(lo[r][c], hi[r][c], 8 * lead[r][c]) & mask;
      t += (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
      edge += v >> (8 * (xb - xa - 1));
    }
    s[c] += static_cast<float>((t & 0xffffu) + (t >> 16) + extra * edge);
  }
}

// Channel sums of the window of output sample (oy, ox), R x Q pixels at a
// time.
template <int R, int Q, typename T>
__device__ __forceinline__ void box_sums(const T* p, const Front& F, int in, int oy, int ox,
                                         float (&s)[3]) {
  const int y0 = oy * F.f - F.off, x0 = ox * F.f - F.off;
  const T* const pc[3] = {p, p + F.s.sc, p + 2 * F.s.sc};
  s[0] = s[1] = s[2] = 0.0f;
  for (int j = 0; j < F.f; j += R)
    for (int i = 0; i < F.f; i += Q) {
      const int ny = min(R, F.f - j), nx = min(Q, F.f - i);
      if (F.edge == EDGE_ZERO && (y0 + j >= F.s.h || x0 + i >= F.s.w || y0 + j + ny <= 0 || x0 + i + nx <= 0))
        continue;
      if constexpr (std::is_same<T, unsigned char>::value && R == 4 && Q == 4)
        word_sum(pc, F.s.c, F, in * F.s.sn, y0 + j, ny, x0 + i, nx, s);
      else
        piece_sum<R, Q>(pc, F, in * F.s.sn, y0 + j, ny, x0 + i, nx, s);
    }
}

// fn(Piece<R, Q>) with the pieces that suit samples T and windows of f. Up to 16
// pixels, a row of the window goes in one step: memory comes in sectors of 32
// bytes, and by the time a second step asks for the rest of one, the other
// blocks have pushed it out of both caches -- frames larger than those were read
// twice. 48 loads are as many as leave two blocks room for their registers. A
// kernel for each piece, not one for all: that one's code pushes the next
// launch's out of the instruction cache.
template <int R_, int Q_> struct Piece { static constexpr int R = R_, Q = Q_; };
template <typename T, class Fn>
static inline void with_piece(int f, const Fn& fn) {
  if (f == 1) fn(Piece<1, 1>{});
  else if (f == 2) fn(Piece<2, 2>{});
  else if constexpr (std::is_same<T, unsigned char>::value) fn(Piece<4, 4>{});
  else if (f <= 4) fn(Piece<4, 4>{});
  else if (f <= 8) fn(Piece<2, 8>{});
  else fn(Piece<1, 16>{});
}

// The part of the window of output sample (oy, ox) the constant counts for.
__device__ __forceinline__ float coverage(const Front& F, int oy, int ox) {
  if (F.edge == EDGE_CLAMP || F.f == 1) return 1.0f;
  const int y0 = oy * F.f - F.off, x0 = ox * F.f - F.off;
  const int ny = min(y0 + F.f, F.s.h) - max(y0, 0), nx = min(x0 + F.f, F.s.w) - max(x0, 0);
  return static_cast<float>(ny * nx) / static_cast<float>(F.f * F.f);
}

template <int P>
__device__ __forceinline__ void mix_planes(const Front& F, const float (&s)[3], float cover, float (&out)[P]) {
#pragma unroll
  for (int i = 0; i < P; ++i) {
    const float c = F.k[i][3] * cover;
    out[i] = F.s.c == 1 ? fmaf(F.k[i][0], s[0], c)
                        : fmaf(F.k[i][0], s[0], fmaf(F.k[i][1], s[1], fmaf(F.k[i][2], s[2], c)));
  }
}

// The decimated planes of both images: planes[2 n + side][p][y][x], a tile of
// FRONT_W x FRONT_H samples (one per thread) at tile position (ty, tx).
constexpr int FRONT_W = 32, FRONT_H = 8;
template <typename T, int P, class PIECE>
__device__ __forceinline__ void front_tile(const T* __restrict__ x, const T* __restrict__ y,
                                           const Front& F, int im, int ty, int tx,
                                           float* __restrict__ planes) {
  const int t = threadIdx.x, oy = ty * FRONT_H + t / FRONT_W, ox = tx * FRONT_W + t % FRONT_W;
  if (oy >= F.h || ox >= F.w) return;
  float s[3], v[P];
  box_sums<PIECE::R, PIECE::Q>(im & 1 ? y : x, F, im >> 1, oy, ox, s);
  mix_planes<P>(F, s, coverage(F, oy, ox), v);
  const int64_t px = static_cast<int64_t>(F.h) * F.w;
  float* out = planes + static_cast<int64_t>(im) * F.planes * px + static_cast<int64_t>(oy) * F.w + ox;
#pragma unroll
  for (int p = 0; p < P; ++p) if (p < F.planes) out[p * px] = v[p];
}

template <typename T, int P, class PIECE>
__global__ void front_kernel(const T* __restrict__ x, const T* __restrict__ y, Front F,
                             float* __restrict__ planes, int* __restrict__ zero, int64_t nzero) {
  const int64_t bid = (static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const int64_t all = static_cast<int64_t>(gridDim.x) * gridDim.y * gridDim.z * blockDim.x;
  for (int64_t i = bid * blockDim.x + threadIdx.x; i < nzero; i += all) zero[i] = 0;
  front_tile<T, P, PIECE>(x, y, F, blockIdx.z, blockIdx.y, blockIdx.x, planes);
}

// --------------------------------------------------------------------------
// small DFTs in registers; INV: e^{+i...}, no scaling
// --------------------------------------------------------------------------

constexpr double PI_D = 3.14159265358979323846;

// Taylor series on [-pi/4, pi/4], evaluated by the compiler
constexpr double sin_small(double x) {
  double t = x, s = x;
  for (int k = 1; k < 12; ++k) { t *= -x * x / ((2 * k) * (2 * k + 1)); s += t; }
  return s;
}
constexpr double cos_small(double x) {
  double t = 1.0, s = 1.0;
  for (int k = 1; k < 12; ++k) { t *= -x * x / ((2 * k - 1) * (2 * k)); s += t; }
  return s;
}
// cos / sin of 2 pi k / n, exact at multiples of pi/2
constexpr double cos2pi(int k, int n) {
  k %= n;
  const int quad = (4 * k + n / 2) / n;             // nearest multiple of pi/2
  const double r = 2.0 * PI_D * (4.0 * k - static_cast<double>(quad) * n) / (4.0 * n);
  return quad % 4 == 0 ? cos_small(r) : quad % 4 == 1 ? -sin_small(r)
       : quad % 4 == 2 ? -cos_small(r) : sin_small(r);
}
constexpr double sin2pi(int k, int n) { return cos2pi(4 * k + 3 * n, 4 * n); }   // cos(a - pi/2)

__device__ __forceinline__ float2 operator+(float2 a, float2 b) { return {a.x + b.x, a.y + b.y}; }
__device__ __forceinline__ float2 operator-(float2 a, float2 b) { return {a.x - b.x, a.y - b.y}; }
__device__ __forceinline__ float2 operator*(float s, float2 a) { return {s * a.x, s * a.y}; }
__device__ __forceinline__ float2 cmul(float2 a, float2 b) {
  return {a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x};
}
__device__ __forceinline__ float2 cmulc(float2 a, float2 b) {   // a * conj(b)
  return {a.x * b.x + a.y * b.y, a.y * b.x - a.x * b.y};
}
// a * (+i for INV, -i otherwise)
template <bool INV>
__device__ __forceinline__ float2 rot90(float2 a) {
  return INV ? float2{-a.y, a.x} : float2{a.y, -a.x};
}

// a * e^{-+2 pi i K / N}
template <bool INV, int K, int N>
__device__ __forceinline__ float2 ctw(float2 a) {
  constexpr int k = K % N;
  if constexpr (k == 0) return a;
  else if constexpr (4 * k == N) return rot90<INV>(a);
  else if constexpr (2 * k == N) return {-a.x, -a.y};
  else {
    constexpr float c = static_cast<float>(cos2pi(k, N));
    constexpr float s = static_cast<float>(INV ? sin2pi(k, N) : -sin2pi(k, N));
    return {a.x * c - a.y * s, a.x * s + a.y * c};
  }
}

constexpr int radix_first(int r) {     // the A of a composite r = A * B
  return r == 6 || r == 9 || r == 12 ? 3 : r == 8 || r == 16 ? 4 : r == 10 || r == 15 || r == 20 ? 5
       : r == 18 ? 6 : r == 24 ? 8 : 0;
}

template <bool INV, int R>
__device__ __forceinline__ void dft(float2 (&v)[R]) {
  if constexpr (R == 2) {
    const float2 a = v[0];
    v[0] = a + v[1];
    v[1] = a - v[1];
  } else if constexpr (R == 4) {
    const float2 a = v[0] + v[2], b = v[0] - v[2], c = v[1] + v[3], d = rot90<INV>(v[1] - v[3]);
    v[0] = a + c;
    v[1] = b + d;
    v[2] = a - c;
    v[3] = b - d;
  } else if constexpr (radix_first(R) == 0) {   // odd prime, conjugate pairs folded
    constexpr int H = (R - 1) / 2;
    float2 a[H], b[H];
    float2 s = v[0];
    cfor<0, H>([&](auto q) {
      a[q] = v[q + 1] + v[R - 1 - q];
      b[q] = v[q + 1] - v[R - 1 - q];
      s = s + a[q];
    });
    const float2 x0 = v[0];
    v[0] = s;
    cfor<0, H>([&](auto i) {
      float2 c = x0, d = {0.0f, 0.0f};
      cfor<0, H>([&](auto q) {
        constexpr int e = ((decltype(i)::value + 1) * (decltype(q)::value + 1)) % R;
        constexpr float cs = static_cast<float>(cos2pi(e, R));
        constexpr float sn = static_cast<float>(sin2pi(e, R));
        c = {fmaf(cs, a[q].x, c.x), fmaf(cs, a[q].y, c.y)};
        d = {fmaf(sn, b[q].x, d.x), fmaf(sn, b[q].y, d.y)};
      });
      const float2 r = rot90<INV>(d);
      v[i + 1] = c + r;
      v[R - 1 - i] = c - r;
    });
  } else {
    constexpr int A = radix_first(R), B = R / A;
    float2 y[R];
    cfor<0, B>([&](auto n2) {
      float2 t[A];
      cfor<0, A>([&](auto n1) { t[n1] = v[n1 * B + n2]; });
      dft<INV, A>(t);
      cfor<0, A>([&](auto k1) {
        y[k1 * B + n2] = ctw<INV, decltype(k1)::value * decltype(n2)::value, R>(t[k1]);
      });
    });
    cfor<0, A>([&](auto k1) {
      float2 t[B];
      cfor<0, B>([&](auto n2) { t[n2] = y[k1 * B + n2]; });
      dft<INV, B>(t);
      cfor<0, B>([&](auto k2) { v[k1 + A * k2] = t[k2]; });
    });
  }
}

// --------------------------------------------------------------------------
// Stockham FFT of `lines` lines in shared memory
// --------------------------------------------------------------------------

constexpr int FFT_MAX_STAGES = 8;
constexpr int FFT_RADICES[] = {10, 9, 8, 7, 6, 5, 4, 3, 2};

// Radices listed above run in registers; any other (odd prime) factor is a
// direct DFT through shared memory, which needs a second buffer.
struct FftPlan {
  int n, stages, generic;     // generic: how many leading stages are direct
  int r[FFT_MAX_STAGES];
  int span;                   // most butterflies per line in any stage
};

static inline bool fft_search(int n, int left, int top, int* r, int depth, int& best, int* out) {
  if (n == 1) {
    if (depth < best) { best = depth; for (int i = 0; i < depth; ++i) out[i] = r[i]; return true; }
    return false;
  }
  if (depth + 1 >= best || left == 0) return false;
  bool ok = false;
  for (int f : FFT_RADICES) {
    if (f > top || n % f) continue;
    r[depth] = f;
    ok |= fft_search(n / f, left - 1, f, r, depth + 1, best, out);
  }
  return ok;
}

static inline FftPlan fft_plan(int n) {
  FftPlan p{};
  p.n = n;
  int m = n;
  for (int q = 11; q <= m; q += 2) {
    bool prime = true;
    for (int d = 3; d * d <= q; d += 2) prime &= q % d != 0;
    while (prime && m % q == 0 && p.generic < 3) { p.r[p.generic++] = q; m /= q; }
  }
  int best = FFT_MAX_STAGES - p.generic + 1, tmp[FFT_MAX_STAGES], out[FFT_MAX_STAGES] = {0};
  if (m > 1) {
    fft_search(m, FFT_MAX_STAGES - p.generic, 10, tmp, 0, best, out);
    // the smallest radix first: its short strides collide least in the banks
    for (int i = 0; i < best; ++i) p.r[p.generic + i] = out[best - 1 - i];
  } else {
    best = 0;
  }
  p.stages = p.generic + best;
  if (m > 1 && best > FFT_MAX_STAGES - p.generic) p.stages = -1;     // four primes > 7 and more
  p.span = 1;
  for (int i = 0; i < p.stages; ++i) p.span = p.span > n / p.r[i] ? p.span : n / p.r[i];
  return p;
}

struct KeepInShared {};

template <bool INV, int R, class Load, class Store>
__device__ __forceinline__ void fft_stage(int N, int L, int Ns, bool first, bool last,
                                          const float2* __restrict__ tw, float2* S,
                                          const Load& load, const Store& store) {
  constexpr bool KEEP = std::is_same<Store, KeepInShared>::value;
  const int T = blockDim.x, tid = threadIdx.x, m = N / R;
  const int q = min(L, max(1, T / m));             // lines per round
  const int step = m / Ns;
  const bool to_out = !KEEP && last;
  for (int l0 = 0; l0 < L; l0 += q) {
    const int ql = min(q, L - l0);
    const int j = tid / ql, line = l0 + tid % ql;
    const bool on = j < m;
    const int k = on ? j % Ns : 0;
    float2 v[R];
    if (on) {
      if (first) {
        cfor<0, R>([&](auto i) { v[i] = load(line, j + i * m); });
      } else {
        cfor<0, R>([&](auto i) { v[i] = S[(j + i * m) * L + line]; });
        cfor<1, R>([&](auto i) {
          const float2 w = tw[i * k * step];
          v[i] = INV ? cmulc(v[i], w) : cmul(v[i], w);
        });
      }
      dft<INV, R>(v);
    }
    if (!first && !to_out) __syncthreads();        // in place: everyone has read
    if (on) {
      const int o = (j - k) * R + k;
      if constexpr (!KEEP) {
        if (last) cfor<0, R>([&](auto i) { store(line, o + i * Ns, v[i]); });
        else cfor<0, R>([&](auto i) { S[(o + i * Ns) * L + line] = v[i]; });
      } else {
        cfor<0, R>([&](auto i) { S[(o + i * Ns) * L + line] = v[i]; });
      }
    }
  }
  if (!to_out) __syncthreads();
}

// Direct radix-p stage, S -> S2: conjugate pairs folded, so p FMAs per output.
template <bool INV>
__device__ __forceinline__ void fft_stage_direct(int N, int L, int p, int Ns,
                                                 const float2* __restrict__ tw,
                                                 float2* S, float2* S2) {
  const int T = blockDim.x, tid = threadIdx.x, m = N / p, hp = (p + 1) / 2;
  const int step = m / Ns;
  const int all = L * m;
  for (int e = tid; e < all * hp; e += T) {
    const int b = e % all, q = e / all, line = b % L, j = b / L, k = j % Ns;
    float2* pa = S + (j + q * m) * L + line;
    float2* pb = S + (j + (p - q) * m) * L + line;
    if (q == 0) continue;
    float2 a = *pa, c = *pb;
    if (Ns > 1) {
      const float2 wa = tw[q * k * step], wc = tw[(p - q) * k * step];
      a = INV ? cmulc(a, wa) : cmul(a, wa);
      c = INV ? cmulc(c, wc) : cmul(c, wc);
    }
    *pa = a + c;
    *pb = a - c;
  }
  __syncthreads();
  for (int e = tid; e < all * hp; e += T) {
    const int b = e % all, i = e / all, line = b % L, j = b / L, k = j % Ns;
    const float2* src = S + j * L + line;
    const int ml = m * L;
    float2 c = src[0], d = {0.0f, 0.0f};
    int ix = 0;
    for (int q = 1; q < hp; ++q) {
      ix += i;
      if (ix >= p) ix -= p;
      const float2 w = tw[ix * m];               // cos, -sin
      const float2 a = src[q * ml], s = src[(p - q) * ml];
      c = {fmaf(w.x, a.x, c.x), fmaf(w.x, a.y, c.y)};
      d = {fmaf(-w.y, s.x, d.x), fmaf(-w.y, s.y, d.y)};
    }
    const float2 r = rot90<INV>(d);
    const int o = (j - k) * p + k;
    S2[(o + i * Ns) * L + line] = c + r;
    if (i) S2[(o + (p - i) * Ns) * L + line] = c - r;
  }
  __syncthreads();
}

// load(line, i) -> float2 supplies the input; store(line, i, v) takes the
// result, or KeepInShared leaves it in S[i * L + line]. S and S2 (needed only
// with direct stages) trade places. Needs blockDim.x >= plan.span. Ends with
// S consistent across the block only if the result is kept there.
// tw: e^{-2 pi i k / n}, k < n.
template <bool INV, class Load, class Store>
__device__ __forceinline__ void fft_lines(const FftPlan& p, int L, const float2* __restrict__ tw,
                                          float2*& S, float2*& S2, const Load& load,
                                          const Store& store) {
  constexpr bool KEEP = std::is_same<Store, KeepInShared>::value;
  bool first = true;
  if (p.generic || p.stages == 0) {
    for (int e = threadIdx.x; e < p.n * L; e += blockDim.x) S[e] = load(e % L, e / L);
    __syncthreads();
    first = false;
  }
  int Ns = 1;
  for (int s = 0; s < p.stages; ++s) {
    const bool last = s + 1 == p.stages;
#define FA_RADIX(R) \
    case R: fft_stage<INV, R>(p.n, L, Ns, first, last, tw, S, load, store); break;
    if (s < p.generic) {
      fft_stage_direct<INV>(p.n, L, p.r[s], Ns, tw, S, S2);
      float2* t = S;
      S = S2;
      S2 = t;
    } else {
      switch (p.r[s]) {
        FA_RADIX(2) FA_RADIX(3) FA_RADIX(4) FA_RADIX(5) FA_RADIX(6) FA_RADIX(7) FA_RADIX(8)
        FA_RADIX(9) FA_RADIX(10)
      }
    }
#undef FA_RADIX
    Ns *= p.r[s];
    first = false;
  }
  if constexpr (!KEEP) {
    if (p.generic == p.stages)
      for (int e = threadIdx.x; e < p.n * L; e += blockDim.x) store(e % L, e / L, S[e]);
  }
}

// The two ways to run a batch of L lines, with one interface.
//
// FftAny: any length, planned at run time. FftFixed<R1, R2>: n = R1 * R2 in two
// large radices with every stride a constant -- one trip through shared memory
// and a third of the registers. Its scratch rows are padded to an odd length,
// which spreads the strided side of the exchange over the banks. Its table is
// laid out by butterfly: tw[j * R2 + i] = e^{-2 pi i (i j) / n}, j < R1.
struct FftAny {
  static constexpr int R1 = 0, FIXED = 0;
  template <bool INV, int L, class Load, class Store>
  __device__ __forceinline__ static void run(const FftPlan& p, const float2* tw, float2*& S,
                                             float2*& S2, const Load& load, const Store& store) {
    fft_lines<INV>(p, L, tw, S, S2, load, store);
  }
  static int cells(const FftPlan& p) { return p.generic ? 2 * p.n : p.n; }   // scratch per line
  // one butterfly per thread and stage where 256 threads allow it
  static constexpr int max_threads(int) { return 1024; }
  static constexpr int min_blocks(int) { return 1; }
  static int threads(const FftPlan& p, int L) {
    const int want = p.span * L < 256 ? p.span * L : 256;
    return div_up(want > p.span ? want : p.span, 32) * 32;
  }
};

// v[i] *= w^i, i < R, from the row {w^0, w^1, ...} of a table: a third of the
// powers are loaded, the others are products of two
template <bool INV, int R>
__device__ __forceinline__ void apply_twiddles(float2 (&v)[R], const float2* __restrict__ row) {
  const auto mul = [](float2 a, float2 w) { return INV ? cmulc(a, w) : cmul(a, w); };
  if constexpr (R <= 10) {
    cfor<1, R>([&](auto i) { v[i] = mul(v[i], row[i]); });
  } else {
    float2 low[4];
    cfor<1, 4>([&](auto b) { low[b] = row[b]; v[b] = mul(v[b], low[b]); });
    cfor<1, (R + 3) / 4>([&](auto a) {
      const float2 w = row[4 * a];
      v[4 * a] = mul(v[4 * a], w);
      cfor<1, 4>([&](auto b) {
        if constexpr (4 * decltype(a)::value + decltype(b)::value < R)
          v[4 * a + b] = mul(v[4 * a + b], cmul(w, low[b]));
      });
    });
  }
}

template <int R1_, int R2>
struct FftFixed {
  static constexpr int R1 = R1_;
  static constexpr int FIXED = R1 * R2, PAD = R2 | 1, SPAN = R1 > R2 ? R1 : R2;
  template <bool INV, int L, class Load, class Store>
  __device__ __forceinline__ static void run(const FftPlan&, const float2* __restrict__ tw, float2*& S,
                                             float2*&, const Load& load, const Store& store) {
    constexpr bool KEEP = std::is_same<Store, KeepInShared>::value;
    const int tid = threadIdx.x, j = tid / L, line = tid % L;
    if (tid < L * R2) {
      float2 v[R1];
      cfor<0, R1>([&](auto i) { v[i] = load(line, j + i * R2); });
      dft<INV, R1>(v);
      cfor<0, R1>([&](auto i) { S[(i * PAD + j) * L + line] = v[i]; });
    }
    __syncthreads();
    float2 v[R2];
    if (tid < L * R1) {
      cfor<0, R2>([&](auto i) { v[i] = S[(j * PAD + i) * L + line]; });
      apply_twiddles<INV>(v, tw + j * R2);
      dft<INV, R2>(v);
    }
    if constexpr (KEEP) {
      __syncthreads();
      if (tid < L * R1) cfor<0, R2>([&](auto i) { S[(j + i * R1) * L + line] = v[i]; });
      __syncthreads();
    } else {
      if (tid < L * R1) cfor<0, R2>([&](auto i) { store(line, j + i * R1, v[i]); });
    }
  }
  static int cells(const FftPlan&) { return R1 * PAD; }
  static constexpr int max_threads(int L) { return (L * SPAN + 31) / 32 * 32; }
  static constexpr int min_blocks(int L) { return 600 / max_threads(L); }   // per SM: caps registers
  static int threads(const FftPlan&, int L) { return max_threads(L); }
};

// --------------------------------------------------------------------------
// reduction without a launch of its own
// --------------------------------------------------------------------------

// Is this the block that completes `blocks`? Call on every thread, after
// thread 0 stored the block's partial result; the counter starts at zero. The
// finisher must read the partials through a volatile pointer (no stale L1).
__device__ __forceinline__ bool last_block(int* counter, int blocks, int* flag) {
  if (threadIdx.x == 0) {
    __threadfence();
    *flag = atomicAdd(counter, 1) == blocks - 1;
    __threadfence();
  }
  __syncthreads();
  return *flag != 0;
}

__device__ __forceinline__ void ff_merge(FF& a, float hi, float lo) {
  a.add(hi);
  a.lo = __fadd_rn(a.lo, lo);
}

// block_sum without float64, which a block of 512 threads would wait on:
// totals on thread 0. smem: K * 32 entries, blockDim.x a multiple of 32.
template <int K>
__device__ __forceinline__ void block_sum_ff(FF (&v)[K], float2* smem) {
  const int tid = threadIdx.x;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float hi = __shfl_down_sync(0xffffffffu, v[k].hi, off);
      const float lo = __shfl_down_sync(0xffffffffu, v[k].lo, off);
      if ((tid & 31) < off) ff_merge(v[k], hi, lo);
    }
    if ((tid & 31) == 0) smem[k * 32 + (tid >> 5)] = {v[k].hi, v[k].lo};
  }
  __syncthreads();
  if (tid == 0)
#pragma unroll
    for (int k = 0; k < K; ++k)
      for (int i = 1; i < static_cast<int>(blockDim.x >> 5); ++i) ff_merge(v[k], smem[k * 32 + i].x, smem[k * 32 + i].y);
}

// Sum K accumulators over a block and, in the block that comes last, over all
// `blocks` of them: true there, with the totals on thread 0.
// partial: K entries per block.
template <int K>
__device__ __forceinline__ bool reduce_blocks(FF (&v)[K], volatile float* partial, int block, int blocks,
                                              int* counter, float2* smem, int* flag) {
  block_sum_ff(v, smem);
  if (threadIdx.x == 0)
#pragma unroll
    for (int k = 0; k < K; ++k) {
      partial[2 * (block * K + k)] = v[k].hi;
      partial[2 * (block * K + k) + 1] = v[k].lo;
    }
  if (!last_block(counter, blocks, flag)) return false;
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = {0.0f, 0.0f};
  for (int i = threadIdx.x; i < blocks; i += blockDim.x)
#pragma unroll
    for (int k = 0; k < K; ++k) ff_merge(v[k], partial[2 * (i * K + k)], partial[2 * (i * K + k) + 1]);
  block_sum_ff(v, smem);
  return true;
}

// --------------------------------------------------------------------------
// several dependent steps in one launch
//
// Small steps cost more in launches than in work. Instead every block draws a
// ticket and does the task of that number; tasks are numbered step after step,
// and a block first waits until the previous step is complete.
//
// This ends on any device, whatever the number of blocks it holds at once or
// the order it starts them in: a launch has as many blocks as tasks, a block
// waits only for lower tickets, and whoever drew one has started. Threads that
// have executed a step are guaranteed progress (parallel forward progress, CUDA
// C++ execution model), preempted or not; and a volatile load is a fresh one.
// --------------------------------------------------------------------------

__device__ __forceinline__ int draw_ticket(int* counter, int* held) {
  if (threadIdx.x == 0) *held = atomicAdd(counter, 1);
  __syncthreads();
  return *held;
}
__device__ __forceinline__ void wait_step(const int* done, int tasks) {
  if (threadIdx.x == 0) {
    while (*reinterpret_cast<const volatile int*>(done) < tasks) {}
    __threadfence();
  }
  __syncthreads();
}
__device__ __forceinline__ void end_step(int* done) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(done, 1);
  }
}

// The decimated sizes with an FftFixed (common video formats). Python asks for
// the table layout through fa_iqa_cuda_fsim_radix.
#define FA_FFT_CASE(N_, R1_, R2_, ...) \
  case N_: { using FFT = FftFixed<R1_, R2_>; __VA_ARGS__ } break;
#define FA_FFT_DISPATCH(N_, ...)                 \
  switch (N_) {                                  \
    FA_FFT_CASE(240, 15, 16, __VA_ARGS__)        \
    FA_FFT_CASE(256, 16, 16, __VA_ARGS__)        \
    FA_FFT_CASE(270, 15, 18, __VA_ARGS__)        \
    FA_FFT_CASE(480, 20, 24, __VA_ARGS__)        \
    default: { using FFT = FftAny; __VA_ARGS__ } \
  }

}  // namespace iqa
}  // namespace fa

#endif
