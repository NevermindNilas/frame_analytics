// LPIPS (AlexNet) on CUDA. Direct convolution is 59 GMAC for a 1080p pair,
// more than 3 ms at the peak FP32 rate of a 3090, so the trunk runs as
//
//   conv1       direct, tensor cores; input cast, normalisation, ReLU, tap 1
//               and the max-pool in the same kernel
//   conv2       16x16 FFT tiles (12x12 outputs), complex products as real GEMMs
//   conv3..5    Winograd F(6x6, 3x3)
//
// (a pass over few pixels takes 8x8 FFT tiles and F(2x2, 3x3): more products,
// but a quarter of the weights to read and more tiles to spread over the SMs)
// and every inverse transform folds its ReLU, its tap and its pool in, so no
// activation is stored that the next layer does not read.
//
// Tensor cores without tensor-core accuracy: every operand is split into two
// halves, a = hi + lo (22 bits and a sign), and a product is
// hi*hi + hi*lo + lo*hi; the dropped lo*lo is below float32 rounding. The f32
// accumulator of the mma instruction truncates, so a step of 16 products is
// summed from zero, small terms first, and added to the total in FP32.
//
// Activations are stored as per-tile patches [image][tile][y][x][channel]. A
// 3x3/2 pool window straddles tiles, so a pooled patch carries one extra
// leading row and column: this tile's share of the neighbours' last cells.

#include "iqa_cuda.h"

#include <algorithm>
#include <cmath>

namespace fa {
namespace iqa {
namespace {

constexpr float NORM_EPS = 1e-10f;

// --------------------------------------------------------------------------
// split-precision tensor-core products
// --------------------------------------------------------------------------

// d = c + A(16x16) B(16x8); PTX ISA, "mma.m16n8k16". Lane = 4 * group + q:
// A words: rows (group, group + 8), columns 2q, 2q + 1 and those + 8;
// B words: column group, rows 2q, 2q + 1 and those + 8;
// C words: row group columns 2q, 2q + 1, then row group + 8.
__device__ __forceinline__ void mma(float (&d)[4], const uint4& a, unsigned b0, unsigned b1) {
#if __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ unsigned half_bits(float v) {
  const __half h = __float2half_rn(v);
  return *reinterpret_cast<const unsigned short*>(&h);
}
__device__ __forceinline__ void split(float v, unsigned& hi, unsigned& lo) {
  const __half h = __float2half_rn(v);
  hi = *reinterpret_cast<const unsigned short*>(&h);
  lo = half_bits(v - __half2float(h));
}
__device__ __forceinline__ void split8(const float (&v)[8], uint4& hi, uint4& lo) {
  unsigned h[8], l[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) split(v[i], h[i], l[i]);
  hi = make_uint4(h[0] | h[1] << 16, h[2] | h[3] << 16, h[4] | h[5] << 16, h[6] | h[7] << 16);
  lo = make_uint4(l[0] | l[1] << 16, l[2] | l[3] << 16, l[4] | l[5] << 16, l[6] | l[7] << 16);
}

// 2^e such that v * 2^e < 2^top for all |v| <= m; 1 for zero, inf and NaN
__device__ __forceinline__ float scale_to(float m, int top) {
  if (!(m > 1e-30f && m < 1e30f)) return 1.0f;
  int x;
  frexpf(m, &x);
  return ldexpf(1.0f, top - x);
}

// --------------------------------------------------------------------------
// activations
// --------------------------------------------------------------------------

constexpr int CG = 32;   // channels stored together

struct Patches {
  int h, w;          // valid cells
  int tx, tiles;     // tiles per row, per image
  int c;
};
// a tile owns SY x SX cells; E = 1: plus the leading halo row and column
template <int SY, int SX, int E>
struct PatchOps {
  static constexpr int ROW = SX + E, CELLS = (SY + E) * (SX + E);
  // start of (image, tile, channel group of c), halo included
  __device__ __forceinline__ static int64_t at(const Patches& s, int img, int tile, int c) {
    return ((static_cast<int64_t>(img) * s.tiles + tile) * s.c + (c & ~(CG - 1))) * CELLS + (c & (CG - 1));
  }
};

__device__ __forceinline__ void zero_of(float2& v) { v = make_float2(0.0f, 0.0f); }
__device__ __forceinline__ void zero_of(float4& v) { v = make_float4(0.0f, 0.0f, 0.0f, 0.0f); }
__device__ __forceinline__ float2 maxv(float2 a, float2 b) {
  return make_float2(fmaxf(a.x, b.x), fmaxf(a.y, b.y));
}
__device__ __forceinline__ float4 maxv(float4 a, float4 b) {
  return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

// Cells (y, x0 .. x0 + N), channels c.. of one image; zero outside. y and x
// are at least -SY and -SX.
template <typename OPS, int SY, int SX, int E, int N, typename VEC>
__device__ __forceinline__ void cell_row(const float* P, const Patches& s, int img, int y, int x0, int c,
                                         VEC (&out)[N]) {
  const bool row_in = y >= 0 && y < s.h;
  const int ty = (y + SY) / SY - 1, ly = y - ty * SY;
  const bool down = E && ly == SY - 1 && ty * s.tx + s.tx < s.tiles;
  const float* base = P + OPS::at(s, img, ty * s.tx, c);
  const int64_t tile = static_cast<int64_t>(OPS::CELLS) * s.c;
  const float* row = base + (ly + E) * OPS::ROW * CG;
  const float* next = base + s.tx * tile;
#pragma unroll
  for (int i = 0; i < N; ++i) {
    const int x = x0 + i;
    zero_of(out[i]);
    if (!(row_in && x >= 0 && x < s.w)) continue;
    const int tx = x / SX, lx = x - tx * SX;
    const int64_t o = tx * tile + (lx + E) * CG;
    out[i] = *reinterpret_cast<const VEC*>(row + o);
    if (E) {
      const bool right = lx == SX - 1 && tx + 1 < s.tx;
      const int64_t r = (tx + 1) * tile;
      if (right) out[i] = maxv(out[i], *reinterpret_cast<const VEC*>(row + r));
      if (down) out[i] = maxv(out[i], *reinterpret_cast<const VEC*>(next + o));
      if (down && right) out[i] = maxv(out[i], *reinterpret_cast<const VEC*>(next + r));
    }
  }
}

// --------------------------------------------------------------------------
// the tap: sum_c w_c (f0_c / n0 - f1_c / n1)^2, n = |f| + eps
//
// Accumulated from e = f0 - f1, so nearly identical images lose no digits and
// identical ones give exactly 0: up to its sign the difference is
// e / n_larger - k f_smaller, k = 1 / n_smaller - 1 / n_larger. Which image has the
// smaller norm shows only at the end, so both get their sums; deriving one's from
// the other's would multiply a rounding error of the larger by k^2.
// --------------------------------------------------------------------------

struct Tap {
  // sums of f0^2, f1^2, e (f0 + f1), w e^2; w e f, w f^2 for either image
  float s0, s1, g, d, m0, m1, b0, b1;
  __device__ __forceinline__ void zero() { s0 = s1 = g = d = m0 = m1 = b0 = b1 = 0.0f; }
  __device__ __forceinline__ void add(float f0, float f1, float w) {
    const float e = f0 - f1, we = w * e;
    s0 = fmaf(f0, f0, s0);
    s1 = fmaf(f1, f1, s1);
    g = fmaf(e, f0 + f1, g);
    d = fmaf(we, e, d);
    m0 = fmaf(we, f0, m0);
    m1 = fmaf(we, f1, m1);
    b0 = fmaf(w * f0, f0, b0);
    b1 = fmaf(w * f1, f1, b1);
  }
  // plus the lane `d` away
  __device__ __forceinline__ void merge(int d) {
    float* v[8] = {&s0, &s1, &g, &this->d, &m0, &m1, &b0, &b1};
#pragma unroll
    for (int i = 0; i < 8; ++i) *v[i] += __shfl_xor_sync(0xffffffffu, *v[i], d);
  }
  __device__ __forceinline__ float value() const {
    if (g == 0.0f && d == 0.0f) return 0.0f;
    const float r0 = sqrtf(s0), r1 = sqrtf(s1);
    const float i0 = 1.0f / (r0 + NORM_EPS), i1 = 1.0f / (r1 + NORM_EPS);
    const float k = fabsf(g) / (r0 + r1) * i0 * i1;
    const bool lt = r0 < r1;                        // e is smaller - larger then
    const float i = lt ? i1 : i0, m = lt ? -m0 : m1, b = lt ? b0 : b1;
    const float v = (d * i) * i - 2.0f * (m * i) * k + (b * k) * k;
    return v < 0.0f ? 0.0f : v;                     // keeps NaN
  }
};

__device__ __forceinline__ float relu(float v) { return v < 0.0f ? 0.0f : v; }   // keeps NaN

// block sum of a float-float per thread, written by thread 0
__device__ __forceinline__ void finish_tap(const FF& acc, double* smem, double* out) {
  double v[1] = {acc.value()};
  block_sum(v, smem);
  if (threadIdx.x == 0) *out = v[0];
}

// --------------------------------------------------------------------------
// conv1
// --------------------------------------------------------------------------

// 363 taps as 184 pairs: 5 horizontal pairs of each of the 33 kernel rows, then
// the last column, two rows to a pair
constexpr int C1 = 64, K1_STEPS = 23;

struct Conv1 {
  int h, w;            // output positions
  float mean[3];       // image mean, input units
  float off[3];        // EXACT: mean rounded to 1/8
  float pad[3];        // EXACT: what a sample outside the image holds
  float resid[3];      // EXACT: off - mean
  float unit;          // 1 / (data_range * weight scale)
  float fscale;        // power of two: data_range * fscale in [1, 2)
};

// Eight samples from p on, read as the aligned words around them: up to three
// samples more, which must exist
__device__ __forceinline__ uint2 bytes8(const unsigned char* p) {
  const unsigned sh = static_cast<unsigned>(reinterpret_cast<size_t>(p) & 3) * 8;
  const unsigned* q = reinterpret_cast<const unsigned*>(reinterpret_cast<size_t>(p) & ~static_cast<size_t>(3));
  const unsigned a = q[0], b = q[1], c = sh ? q[2] : 0u;
  return make_uint2(__funnelshift_r(a, b, sh), __funnelshift_r(b, c, sh));
}

// uint8 samples x - off as halves, exactly, for four of them: 0x6400 | x is
// 1024 + x
__device__ __forceinline__ uint2 center4(unsigned v, __half2 k1024, __half2 off) {
  const unsigned lo = (v & 0xFFu) | (v & 0xFF00u) << 8 | 0x64006400u;
  const unsigned hi = (v >> 16 & 0xFFu) | (v >> 8 & 0xFF0000u) | 0x64006400u;
  __half2 a = *reinterpret_cast<const __half2*>(&lo), b = *reinterpret_cast<const __half2*>(&hi);
  a = __hsub2(__hsub2(a, k1024), off);
  b = __hsub2(__hsub2(b, k1024), off);
  return make_uint2(*reinterpret_cast<unsigned*>(&a), *reinterpret_cast<unsigned*>(&b));
}

// tab: bias[64], lin[64], weight sums [3][64] (already in weight-scale units)
//
// A warp computes 16 positions (8 x 2) of both images for all 64 channels.
// EXACT (uint8): x - off is a multiple of 1/8 below 256, i.e. one half holds it
// exactly and two products per tap are enough.
template <typename T, int WX, int WY, bool EXACT>
__global__ __launch_bounds__(32 * WX * WY, 2) void conv1_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape s, Conv1 g,
    const uint4* __restrict__ W, const float* __restrict__ tab, float* __restrict__ P,
    unsigned* __restrict__ peak, double* __restrict__ partial) {
  constexpr int NT = 32 * WX * WY, BX = 8 * WX, BY = 2 * WY;
  constexpr int SW = 4 * BX + 8, SH = 4 * BY + 7, HW = SW / 2, QW = SW / 8;
  constexpr int NPIX = 2 * 3 * SH * QW;                 // uint4: eight halves
  constexpr int CX = BX / 2 + 1, CY = BY / 2 + 1;
  constexpr int LW = (256 + NT - 1) / NT;
  __shared__ uint4 smw[2][256];
  __shared__ uint4 pix4[(EXACT ? 1 : 2) * NPIX];        // reused for the pool cells
  static_assert(sizeof(float) * 2 * CX * CY * C1 <= sizeof(pix4), "cells fit");
  __shared__ double smd[32];
  const unsigned* pix = reinterpret_cast<const unsigned*>(pix4);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int grp = lane >> 2, q = lane & 3;
  const int x0 = blockIdx.x * BX, y0 = blockIdx.y * BY, n = blockIdx.z;

  // both tiles, minus the mean: [image][channel][row][column]
  float fscale = EXACT ? 1.0f : g.fscale, vmax = 0.0f;
  // one address and one bounds test per block: integer work would dominate here
  const int px0 = 4 * x0 - 2, py0 = 4 * y0 - 2;
  const T* org0 = x + s.at(n, 0, py0, px0);
  const T* org1 = y + s.at(n, 0, py0, px0);
  const bool inner = px0 >= 0 && py0 >= 0 && py0 + SH <= s.h && px0 + SW + 3 <= s.w;
  const __half2 off2[3] = {__float2half2_rn(g.off[0]), __float2half2_rn(g.off[1]), __float2half2_rn(g.off[2])};
  const __half2 k1024 = __float2half2_rn(1024.0f);
  auto stage = [&]() {
    vmax = 0.0f;
    for (int i = tid; i < NPIX; i += NT) {
      const int r = i / QW, col = i - r * QW;            // r: [image][channel][row]
      const int ic = r / SH, img = ic >= 3, c = ic - 3 * img;
      const int ry = r - ic * SH;
      const T* src = (img ? org1 : org0) + c * s.sc + ry * s.sh + 8 * col;
      if (EXACT) {
        const __half2 off = off2[c];
        uint4 v;
        if (inner) {
          const uint2 b = bytes8(reinterpret_cast<const unsigned char*>(src));
          const uint2 lo = center4(b.x, k1024, off), hi = center4(b.y, k1024, off);
          v = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
          const int py = py0 + ry, px = px0 + 8 * col;
          const unsigned pad = half_bits(g.pad[c]);
          unsigned h[8];
#pragma unroll
          for (int j = 0; j < 8; ++j)
            h[j] = py >= 0 && py < s.h && px + j >= 0 && px + j < s.w ? half_bits(ld(src, j) - g.off[c]) : pad;
          v = make_uint4(h[0] | h[1] << 16, h[2] | h[3] << 16, h[4] | h[5] << 16, h[6] | h[7] << 16);
        }
        pix4[i] = v;
      } else {
        float v[8];
        uint4 hi, lo;
        const float m = g.mean[c];
        if (inner) {
#pragma unroll
          for (int j = 0; j < 8; ++j) v[j] = ld(src, j);
        } else {
          const int py = py0 + ry, px = px0 + 8 * col;
#pragma unroll
          for (int j = 0; j < 8; ++j)
            v[j] = py >= 0 && py < s.h && px + j >= 0 && px + j < s.w ? ld(src, j) : m;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          v[j] = (v[j] - m) * fscale;
          vmax = fmaxf(vmax, fabsf(v[j]));
        }
        split8(v, hi, lo);
        pix4[i] = hi;
        pix4[NPIX + i] = lo;
      }
    }
  };
  stage();
  if (!EXACT) {
    __syncthreads();
    // samples tens of thousands of data ranges away need a scale of their own
    if (__syncthreads_or(vmax > 65000.0f && vmax < 1e37f)) {
#pragma unroll
      for (int d = 16; d; d >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, d));
      float* sv = reinterpret_cast<float*>(smd);
      if (lane == 0) sv[warp] = vmax;
      __syncthreads();
      for (int i = 0; i < WX * WY; ++i) vmax = fmaxf(vmax, sv[i]);
      fscale *= scale_to(vmax, 15);
      __syncthreads();
      stage();
    }
  }

  float f[2][8][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int k = 0; k < 4; ++k) f[a][j][k] = 0.0f;

  const int bx = warp % WX, by = warp / WX;
  const int org = 8 * by * HW + 16 * bx + 2 * grp;   // word of the first position's corner
  uint4 rw[LW];
#pragma unroll
  for (int i = 0; i < LW; ++i) rw[i] = W[tid + i * NT];
  for (int st = 0; st < K1_STEPS; ++st) {
    uint4* sb = smw[st & 1];
#pragma unroll
    for (int i = 0; i < LW; ++i) sb[tid + i * NT] = rw[i];
    if (st + 1 < K1_STEPS)
#pragma unroll
      for (int i = 0; i < LW; ++i) rw[i] = W[(st + 1) * 256 + tid + i * NT];
    __syncthreads();
    uint4 ah[2], al[2];
    {
      const int u0 = st * 8 + q, u1 = u0 + 4;
      const int r0 = u0 / 5, r1 = u1 / 5;
      const bool v0 = u0 < 165, v1 = u1 < 165;
      // last column: rows 2 j and 2 j + 1, column pair 5
      const int j0 = 2 * (u0 - 165), j1 = 2 * (u1 - 165);
      auto word = [](int r, int c) { return ((r / 11) * SH + r % 11) * HW + c; };
      const int a0 = org + word(v0 ? r0 : j0, v0 ? u0 - 5 * r0 : 5);
      const int a1 = org + word(v1 ? r1 : j1, v1 ? u1 - 5 * r1 : 5);
      const int b0 = org + word(j0 + 1, 5), b1 = org + word(j1 + 1, 5);
      auto pair = [&](const unsigned* p, bool v, int a, int b, int row) {
        unsigned w = p[a];
        if (!v) w = (w & 0xFFFFu) | (row + 1 < 33 ? p[b] << 16 : 0u);
        return w;
      };
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        const unsigned* p = pix + a * 3 * SH * HW;
        const bool k0 = v0 || j0 < 33, k1 = v1 || j1 < 33;
        ah[a] = make_uint4(k0 ? pair(p, v0, a0, b0, j0) : 0u, k0 ? pair(p + 4 * HW, v0, a0, b0, j0) : 0u,
                           k1 ? pair(p, v1, a1, b1, j1) : 0u, k1 ? pair(p + 4 * HW, v1, a1, b1, j1) : 0u);
        if (!EXACT) {
          p += 4 * NPIX;
          al[a] = make_uint4(k0 ? pair(p, v0, a0, b0, j0) : 0u, k0 ? pair(p + 4 * HW, v0, a0, b0, j0) : 0u,
                             k1 ? pair(p, v1, a1, b1, j1) : 0u, k1 ? pair(p + 4 * HW, v1, a1, b1, j1) : 0u);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
      uint4 b[4];
      float d[2][4][4];
#pragma unroll
      for (int k = 0; k < 4; ++k) b[k] = sb[(j + k) * 32 + lane];
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          d[a][k][0] = d[a][k][1] = d[a][k][2] = d[a][k][3] = 0.0f;
          mma(d[a][k], ah[a], b[k].z, b[k].w);
        }
      if (!EXACT)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int k = 0; k < 4; ++k) mma(d[a][k], al[a], b[k].x, b[k].y);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int k = 0; k < 4; ++k) mma(d[a][k], ah[a], b[k].x, b[k].y);
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int e = 0; e < 4; ++e) f[a][j + k][e] += d[a][k][e];
    }
  }

  // bias, ReLU, tap: this thread holds 16 channels of positions (px, py + 0/1)
  const int px = x0 + bx * 8 + grp, py = y0 + by * 2;
  const float unit = g.unit / fscale;
  float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f};
  float top[2] = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int c = j * 8 + 2 * q + k;
      float bias = tab[c];
      if (EXACT)
#pragma unroll
        for (int i = 0; i < 3; ++i) bias += g.resid[i] * g.unit * tab[128 + 64 * i + c];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const bool in = px < g.w && py + r < g.h;
        const float a = in ? relu(fmaf(f[0][j][2 * r + k], unit, bias)) : 0.0f;
        const float b = in ? relu(fmaf(f[1][j][2 * r + k], unit, bias)) : 0.0f;
        f[0][j][2 * r + k] = a;
        f[1][j][2 * r + k] = b;
        s0[r] = fmaf(a, a, s0[r]);
        s1[r] = fmaf(b, b, s1[r]);
        top[0] = fmaxf(top[0], a);
        top[1] = fmaxf(top[1], b);
      }
    }
  FF acc = {0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r) {
#pragma unroll
    for (int d = 1; d < 4; d <<= 1) {
      s0[r] += __shfl_xor_sync(0xffffffffu, s0[r], d);
      s1[r] += __shfl_xor_sync(0xffffffffu, s1[r], d);
    }
    const float i0 = 1.0f / (sqrtf(s0[r]) + NORM_EPS), i1 = 1.0f / (sqrtf(s1[r]) + NORM_EPS);
    float t = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const float d = __fsub_rn(__fmul_rn(f[0][j][2 * r + k], i0), __fmul_rn(f[1][j][2 * r + k], i1));
        t = fmaf(tab[64 + j * 8 + 2 * q + k] * d, d, t);
      }
    acc.add(t);
  }
#pragma unroll
  for (int a = 0; a < 2; ++a) {
#pragma unroll
    for (int d = 16; d; d >>= 1) top[a] = fmaxf(top[a], __shfl_xor_sync(0xffffffffu, top[a], d));
    // non-negative floats order like integers
    if (lane == 0) atomicMax(peak + a * gridDim.z + n, __float_as_uint(top[a]));
  }

  // 3x3/2 max-pool into cells (y, x) in [-1, BY/2) x [-1, BX/2); each phase
  // has one writer per cell
  float* cells = reinterpret_cast<float*>(pix4);
  __syncthreads();
  for (int i = tid; i < 2 * CX * CY * C1; i += NT) cells[i] = 0.0f;
  __syncthreads();
  const int cx = bx * 4 + (grp >> 1) + 1, cy = by + 1;
  auto put = [&](int a, int j, int yy, int xx, float2 v, bool fresh) {
    float2* o = reinterpret_cast<float2*>(cells + ((a * CY + yy) * CX + xx) * C1 + j * 8 + 2 * q);
    *o = fresh ? v : maxv(*o, v);
  };
#pragma unroll
  for (int phase = 0; phase < 4; ++phase) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const float2 r0 = make_float2(f[a][j][0], f[a][j][1]), r1 = make_float2(f[a][j][2], f[a][j][3]);
        if (phase < 2) {
          float2 m = phase == 0 ? maxv(r0, r1) : r0, t = m;
#pragma unroll
          for (int d = 4; d <= 8; d += 4) {         // past the last lane: the caller's own value
            t.x = fmaxf(t.x, __shfl_down_sync(0xffffffffu, m.x, d));
            t.y = fmaxf(t.y, __shfl_down_sync(0xffffffffu, m.y, d));
          }
          if (!(grp & 1)) put(a, j, cy - phase, cx, t, phase == 0);
        } else if (grp == 0) {
          put(a, j, cy - (phase - 2), cx - 1, phase == 2 ? maxv(r0, r1) : r0, false);
        }
      }
    __syncthreads();
  }
  const int64_t blk = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
  const int64_t per = static_cast<int64_t>(gridDim.x) * gridDim.y;
#pragma unroll
  for (int a = 0; a < 2; ++a) {
    float4* o = reinterpret_cast<float4*>(P + ((a * gridDim.z + n) * per + blk) * (CX * CY * C1));
    const float4* in = reinterpret_cast<const float4*>(cells + a * CX * CY * C1);
    for (int i = tid; i < CX * CY * C1 / 4; i += NT) {       // [cell][channel] -> [group][cell][channel]
      const int ce = i >> 4, g32 = (i >> 3) & 1;
      o[(g32 * CX * CY + ce) * 8 + (i & 7)] = in[i];
    }
  }
  finish_tap(acc, smd, partial + n * per + blk);
}

// --------------------------------------------------------------------------
// batched GEMM: Z[p][t][o] = sum_k V[p][t][k] W[p][k][o]
//
// V: [t / 64][p][k / 16][t % 64][hi: 16 halves | lo: 16 halves]
// Z: [t][p][o], everything the inverse transform of a tile needs in one place
//    CPLX: [t][o / zc][p][o % zc], what a pass of the inverse reads in one piece
// W: [p][k / 16][o / 8][lane][hi 2 words | lo 2 words], fragment order
//
// 64 x 128 outputs per block, all K, staged 16 at a time through a double
// buffer; the next step's loads are issued before this one is computed.
// --------------------------------------------------------------------------

// CPLX: K and O are (re, im) halves and W holds only the re rows [Re | Im]; the
// im rows are [-Im | Re].
template <bool CPLX, int zc>
__global__ __launch_bounds__(128) void gemm_kernel(const uint4* __restrict__ V, const uint4* __restrict__ W,
                                                   int T, int K16, int O, float* __restrict__ Z) {
  constexpr int NT = 128;
  __shared__ uint4 sma[2][256], smb[2][512];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int mw = warp >> 1, nw = warp & 1;
  const int p = blockIdx.z, t0 = blockIdx.x * 64, o0 = blockIdx.y * 128;
  const uint4* Vp = V + (static_cast<int64_t>(blockIdx.x) * gridDim.z + p) * K16 * 256;
  const uint4* Wp = W + static_cast<int64_t>(p) * (CPLX ? K16 / 2 : K16) * O * 4;
  const int left = T - t0;
  uint4 ra[2], rb[4];
  float c[2][8][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) c[i][j][e] = 0.0f;
  auto fetch = [&](int k) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int e = tid + i * NT;
      ra[i] = (e >> 2) < left ? Vp[k * 256 + e] : make_uint4(0, 0, 0, 0);
    }
    const bool im = CPLX && k >= K16 / 2;
    const uint4* w = Wp + static_cast<int64_t>(im ? k - K16 / 2 : k) * O * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int e = o0 * 4 + tid + i * NT;                       // 32 per 8 columns
      const bool neg = im && e < O * 2;
      if (im) e += neg ? O * 2 : -O * 2;
      rb[i] = w[e];
      if (CPLX) {
        const unsigned f = neg ? 0x80008000u : 0u;
        rb[i] = make_uint4(rb[i].x ^ f, rb[i].y ^ f, rb[i].z ^ f, rb[i].w ^ f);
      }
    }
  };
  fetch(0);
  const bool live = mw * 32 < left;
  for (int k = 0; k < K16; ++k) {
    uint4* sa = sma[k & 1];
    uint4* sb = smb[k & 1];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int e = tid + i * NT, r = e >> 2;
      unsigned* d = reinterpret_cast<unsigned*>(sa + (r >> 4) * 64 + ((e >> 1) & 1) * 32 + (r & 7) * 4) +
                    ((r >> 3) & 1) + 2 * (e & 1);
      d[0] = ra[i].x;
      d[4] = ra[i].y;
      d[8] = ra[i].z;
      d[12] = ra[i].w;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) sb[tid + i * NT] = rb[i];
    if (k + 1 < K16) fetch(k + 1);
    __syncthreads();
    if (!live) continue;
    uint4 ah[2], al[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      ah[i] = sa[(mw * 2 + i) * 64 + lane];
      al[i] = sa[(mw * 2 + i) * 64 + 32 + lane];
    }
#pragma unroll
    for (int j = 0; j < 8; j += 4) {
      uint4 b[4];
      float d[2][4][4];
#pragma unroll
      for (int h = 0; h < 4; ++h) b[h] = sb[(nw * 8 + j + h) * 32 + lane];
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          d[i][h][0] = d[i][h][1] = d[i][h][2] = d[i][h][3] = 0.0f;
          mma(d[i][h], al[i], b[h].x, b[h].y);
        }
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 4; ++h) mma(d[i][h], ah[i], b[h].z, b[h].w);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 4; ++h) mma(d[i][h], ah[i], b[h].x, b[h].y);
#pragma unroll
      for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int h = 0; h < 4; ++h)
#pragma unroll
          for (int e = 0; e < 4; ++e) c[i][j + h][e] += d[i][h][e];
    }
  }
  // zc divides 64, the columns of a warp
  const int stride = gridDim.z * zc, c0 = o0 + nw * 64;
  float* Zp = Z + static_cast<int64_t>(t0) * gridDim.z * O +
              (CPLX ? static_cast<int64_t>(c0 / zc) * stride + p * zc : static_cast<int64_t>(p) * O + c0) + 2 * (lane & 3);
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = mw * 32 + i * 16 + h * 8 + (lane >> 2);
      if (r < left)
#pragma unroll
        for (int j = 0; j < 8; ++j)
          *reinterpret_cast<float2*>(Zp + static_cast<int64_t>(r) * gridDim.z * O +
                                     (CPLX ? j * 8 / zc * stride + j * 8 % zc : j * 8)) =
              make_float2(c[i][j][2 * h], c[i][j][2 * h + 1]);
    }
}

// --------------------------------------------------------------------------
// FFT tiles of FN x FN, 16 or 8, for (FN - 4) x (FN - 4) outputs (conv2)
//
// Two channels share one complex transform. A real tile has (FN^2 - 4) / 2
// independent complex frequencies and 4 real ones. With h = FN / 2 they are
//   FN (v - 1) + u                      v = 1..h - 1, u = 0..FN - 1
//   FN (h - 1) + (u - 1), + h - 1       v = 0 and v = h, u = 1..h - 1
//   the last four                       (0, 0), (0, h), (h, 0), (h, h)
// Lanes run over channels everywhere: a stride of one frequency would put a
// whole warp on one shared-memory bank.
// --------------------------------------------------------------------------

constexpr int fft_chunk(int n) { return 256 / n; }          // outputs per pass of the inverse
constexpr int fft_points(int n) { return (n * n - 4) / 2 + 4; }
// V gain: at most 2 FN^2
constexpr int fft_top(int n) { return 15 - (n == 16 ? 9 : 7); }

__device__ __forceinline__ float2 cadd(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float2 csub(float2 a, float2 b) { return make_float2(a.x - b.x, a.y - b.y); }
__device__ __forceinline__ float2 cmul(float2 a, float c, float s) {   // a * (c + i s)
  return make_float2(a.x * c - a.y * s, a.x * s + a.y * c);
}
template <int S>
__device__ __forceinline__ void radix4(float2& a, float2& b, float2& c, float2& d) {
  const float2 p = cadd(a, c), m = csub(a, c), q = cadd(b, d), t = csub(b, d);
  const float2 r = make_float2(-S * t.y, S * t.x);       // S i (b - d)
  a = cadd(p, q);
  c = csub(p, q);
  b = cadd(m, r);
  d = csub(m, r);
}
// X[k] = sum x[j] exp(S 2 pi i j k / N), in natural order
template <int S>
__device__ __forceinline__ void fft(float2 (&z)[8]) {
  constexpr float h = 0.70710678118654752f;
  float2 a[4] = {z[0], z[2], z[4], z[6]}, b[4] = {z[1], z[3], z[5], z[7]};
  radix4<S>(a[0], a[1], a[2], a[3]);
  radix4<S>(b[0], b[1], b[2], b[3]);
  b[1] = cmul(b[1], h, S * h);
  b[2] = make_float2(-S * b[2].y, S * b[2].x);
  b[3] = cmul(b[3], -h, S * h);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    z[k] = cadd(a[k], b[k]);
    z[k + 4] = csub(a[k], b[k]);
  }
}
template <int S>
__device__ __forceinline__ void fft(float2 (&z)[16]) {
  constexpr float c1 = 0.92387953251128674f, s1 = 0.38268343236508977f, h = 0.70710678118654752f;
#pragma unroll
  for (int j = 0; j < 4; ++j) radix4<S>(z[j], z[j + 4], z[j + 8], z[j + 12]);
  z[5] = cmul(z[5], c1, S * s1);
  z[9] = cmul(z[9], h, S * h);
  z[13] = cmul(z[13], s1, S * c1);
  z[6] = cmul(z[6], h, S * h);
  z[10] = make_float2(-S * z[10].y, S * z[10].x);
  z[14] = cmul(z[14], -h, S * h);
  z[7] = cmul(z[7], s1, S * c1);
  z[11] = cmul(z[11], -h, S * h);
  z[15] = cmul(z[15], -c1, -S * s1);
#pragma unroll
  for (int k = 0; k < 4; ++k) radix4<S>(z[4 * k], z[4 * k + 1], z[4 * k + 2], z[4 * k + 3]);
#pragma unroll
  for (int k = 0; k < 4; ++k)
#pragma unroll
    for (int m = k + 1; m < 4; ++m) {
      const float2 t = z[4 * k + m];
      z[4 * k + m] = z[4 * m + k];
      z[4 * m + k] = t;
    }
}
// where tile t's 16 channels k16 of point p go: hi at [0], [1], lo at [2], [3]
__device__ __forceinline__ uint4* v_slot(uint4* V, int64_t t, int P, int p, int K16, int k16) {
  return V + ((((t >> 6) * P + p) * K16 + k16) * 64 + (t & 63)) * 4;
}

// one tile of one image, 32 channels per block
template <int FN, int CH, int SX>
__global__ __launch_bounds__(16 * FN) void fft_fwd_kernel(const float* __restrict__ P, Patches s, int tx,
                                                      int tile0, const unsigned* __restrict__ peak,
                                                      uint4* __restrict__ V) {
  constexpr int FM = FN - 4, FP = fft_points(FN), FH = FN / 2;
  __shared__ float2 sm[FN * FN * 16];                      // [y][x][pair]
  const int tid = threadIdx.x, pr = tid & 15, ln = tid >> 4;
  const int img = blockIdx.y, tile = tile0 + blockIdx.x, c0 = blockIdx.z * 32;
  const int y0 = (tile / tx) * FM - 2, x0 = (tile % tx) * FM - 2;
  const float sc = scale_to(__uint_as_float(peak[img]), fft_top(FN));
  float2 z[FN];
  cell_row<PatchOps<4, SX, 1>, 4, SX, 1>(P, s, img, y0 + ln, x0, c0 + 2 * pr, z);
#pragma unroll
  for (int i = 0; i < FN; ++i) z[i] = make_float2(z[i].x * sc, z[i].y * sc);
  fft<-1>(z);
#pragma unroll
  for (int i = 0; i < FN; ++i) sm[(ln * FN + i) * 16 + pr] = z[i];
  __syncthreads();
#pragma unroll
  for (int i = 0; i < FN; ++i) z[i] = sm[(i * FN + ln) * 16 + pr];
  fft<-1>(z);
#pragma unroll
  for (int i = 0; i < FN; ++i) sm[(i * FN + ln) * 16 + pr] = z[i];
  __syncthreads();

  const int64_t t = static_cast<int64_t>(img) * gridDim.x + blockIdx.x;
  constexpr int K16 = 2 * CH / 16;
  const int c = c0 + 2 * pr;
  auto put = [&](int p, float2 f, float2 m) {              // values at (u, v) and (-u, -v)
    const float re[2] = {f.x + m.x, f.y + m.y}, im[2] = {f.y - m.y, m.x - f.x};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      unsigned h0, l0, h1, l1;
      split(w ? im[0] : re[0], h0, l0);
      split(w ? im[1] : re[1], h1, l1);
      unsigned* o = reinterpret_cast<unsigned*>(v_slot(V, t, FP, p, K16, c / 16 + w * (CH / 16))) + (pr & 7);
      o[0] = h0 | h1 << 16;
      o[8] = l0 | l1 << 16;
    }
  };
  auto at = [&](int u, int v) { return sm[(u * FN + v) * 16 + pr]; };
#pragma unroll
  for (int i = 0; i < FH - 1; ++i) put(FN * i + ln, at(ln, i + 1), at((FN - ln) % FN, FN - 1 - i));
  constexpr int rest = FN * (FH - 1);
  if (ln < FN - 2) {
    const int u = ln % (FH - 1) + 1, v = ln < FH - 1 ? 0 : FH;
    put(rest + ln, at(u, v), at(FN - u, v));
  } else {
    const int v = ln == FN - 2 ? 0 : FH;
    put(rest + ln, at(0, v), at(0, v));
    put(rest + 2 + ln, at(FH, v), at(FH, v));
  }
}

// one tile of an image pair: all channels, 2 PR at a time
template <int FN, int CH>
__global__ __launch_bounds__(256) void fft_inv_kernel(const float* __restrict__ Z, int tx, int tile0,
                                                      int tiles, int H, int W, float unit,
                                                      const unsigned* __restrict__ peak,
                                                      const float* __restrict__ tab, float* __restrict__ P,
                                                      unsigned* __restrict__ peak_out,
                                                      double* __restrict__ partial) {
  constexpr int FM = FN - 4, FP = fft_points(FN), FH = FN / 2;
  constexpr int PR = 128 / FN, LN = 2 * PR, QD = PR / 2;   // pairs, (image, pair)s, groups of 4 channels
  __shared__ float2 sm[FN * FN * LN];                      // [y][x][image][pair]
  __shared__ double smd[32];
  const int tid = threadIdx.x, N = gridDim.y, n = blockIdx.y;
  const int tile = tile0 + blockIdx.x, y0 = (tile / tx) * FM, x0 = (tile % tx) * FM;
  const int lo = tid % LN, ln = tid / LN;                  // (image, pair), line
  const int limg = lo / PR, pr = lo % PR;
  const float inv0 = unit / scale_to(__uint_as_float(peak[n]), fft_top(FN));
  const float inv1 = unit / scale_to(__uint_as_float(peak[N + n]), fft_top(FN));
  const float* Zt = Z + ((static_cast<int64_t>(limg) * N + n) * gridDim.x + blockIdx.x) * FP * (2 * CH) + 2 * pr;
  constexpr int ZC = fft_chunk(FN);
  static_assert(ZC == 2 * PR, "a chunk of Z per pass");
  const float zs = limg ? inv1 : inv0;
  constexpr int TN = (FM * FM * QD + 255) / 256;
  Tap tap[TN];                                             // 4 channels of a position each
#pragma unroll
  for (int i = 0; i < TN; ++i) tap[i].zero();
  float top[2] = {0.0f, 0.0f};
  // the next channels are requested while these are transformed
  constexpr int rest = FN * (FH - 1);
  float2 re[FH + 1], im[FH + 1], bias;
  float4 lw;
  auto fetch = [&](int c0) {
#pragma unroll
    for (int i = 0; i <= FH; ++i) {
      const int p = i < FH ? FN * i + ln : rest + 2 + ln;
      if (i == FH && ln < FN - 2) continue;
      const float* z = Zt + c0 * FP + p * ZC;
      re[i] = *reinterpret_cast<const float2*>(z);
      im[i] = *reinterpret_cast<const float2*>(z + CH * FP);
    }
    bias = *reinterpret_cast<const float2*>(tab + c0 + 2 * pr);
    lw = reinterpret_cast<const float4*>(tab + CH + c0)[tid % QD];
  };
  fetch(0);
  for (int c0 = 0; c0 < CH; c0 += 2 * PR) {
    const float2 b = bias;
    const float4 w = lw;
    {
      // A(f) + i B(f), and the same at -f from conjugate symmetry
      auto put = [&](int u, int v, int mu, int mv, float2 r, float2 q) {
        r = make_float2(r.x * zs, r.y * zs);
        q = make_float2(q.x * zs, q.y * zs);
        sm[(mu * FN + mv) * LN + lo] = make_float2(r.x + q.y, r.y - q.x);
        sm[(u * FN + v) * LN + lo] = make_float2(r.x - q.y, q.x + r.y);
      };
#pragma unroll
      for (int i = 0; i < FH - 1; ++i) put(ln, i + 1, (FN - ln) % FN, FN - 1 - i, re[i], im[i]);
      if (ln < FN - 2) {
        const int u = ln % (FH - 1) + 1, v = ln < FH - 1 ? 0 : FH;
        put(u, v, FN - u, v, re[FH - 1], im[FH - 1]);
      } else {
        const int v = ln == FN - 2 ? 0 : FH;
        sm[v * LN + lo] = make_float2(re[FH - 1].x * zs, re[FH - 1].y * zs);
        sm[(FH * FN + v) * LN + lo] = make_float2(re[FH].x * zs, re[FH].y * zs);
      }
      if (c0 + 2 * PR < CH) fetch(c0 + 2 * PR);
    }
    __syncthreads();
    float2 z[FN];
#pragma unroll
    for (int i = 0; i < FN; ++i) z[i] = sm[(i * FN + ln) * LN + lo];
    fft<1>(z);
#pragma unroll
    for (int i = 0; i < FM; ++i) sm[(i * FN + ln) * LN + lo] = z[i];
    __syncthreads();
    if (ln < FM) {
#pragma unroll
      for (int i = 0; i < FN; ++i) z[i] = sm[(ln * FN + i) * LN + lo];
      fft<1>(z);
#pragma unroll
      for (int i = 0; i < FM; ++i)
        sm[(ln * FN + i) * LN + lo] = make_float2(relu(z[i].x + b.x), relu(z[i].y + b.y));
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < TN; ++i) {
      const int it = tid + 256 * i, pos = it / QD, h = it % QD;
      if (pos >= FM * FM) continue;
      const float4* a = reinterpret_cast<const float4*>(sm + ((pos / FM) * FN + pos % FM) * LN) + h;
      const float4 f0 = a[0], f1 = a[QD];
      tap[i].add(f0.x, f1.x, w.x);
      tap[i].add(f0.y, f1.y, w.y);
      tap[i].add(f0.z, f1.z, w.z);
      tap[i].add(f0.w, f1.w, w.w);
    }
    constexpr int CS = FM / 2 + 1;
    for (int it = tid; it < CS * CS * 2 * QD; it += 256) {      // [cell][image][4 channels]
      const int h = it % QD, ce = it / (2 * QD), im = it / QD & 1, cy = ce / CS - 1, cx = ce % CS - 1;
      float4 m = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
      for (int j = 0; j < 9; ++j) {
        const int yy = 2 * cy + j / 3, xx = 2 * cx + j % 3;
        if (yy >= 0 && xx >= 0 && yy < FM && xx < FM)
          m = maxv(m, reinterpret_cast<const float4*>(sm)[((yy * FN + xx) * 2 + im) * QD + h]);
      }
      const int64_t t = (static_cast<int64_t>(im) * N + n) * tiles + tile;
      const int c = c0 + 4 * h;
      *reinterpret_cast<float4*>(P + (t * CH + (c & ~(CG - 1))) * CS * CS + ce * CG + (c & (CG - 1))) = m;
      top[im] = fmaxf(top[im], fmaxf(fmaxf(m.x, m.y), fmaxf(m.z, m.w)));
    }
    __syncthreads();
  }
#pragma unroll
  for (int a = 0; a < 2; ++a) {
#pragma unroll
    for (int d = 16; d; d >>= 1) top[a] = fmaxf(top[a], __shfl_xor_sync(0xffffffffu, top[a], d));
    if ((tid & 31) == 0) atomicMax(peak_out + a * N + n, __float_as_uint(top[a]));
  }
  FF acc = {0.0f, 0.0f};
#pragma unroll
  for (int i = 0; i < TN; ++i) {
    const int it = tid + 256 * i, pos = it / QD;
#pragma unroll
    for (int d = 1; d < QD; d <<= 1) tap[i].merge(d);
    if (it % QD == 0 && pos < FM * FM && y0 + pos / FM < H && x0 + pos % FM < W) acc.add(tap[i].value());
  }
  finish_tap(acc, smd, partial + static_cast<int64_t>(n) * tiles + tile);
}

// --------------------------------------------------------------------------
// Winograd (conv3..conv5) on tiles of WN x WN: F(6x6, 3x3) with the points 0,
// +-1, +-2, +-1/2, inf, or F(2x2, 3x3) with 0, +-1, inf
// --------------------------------------------------------------------------

// the data transform's gain per axis is at most 15, or 2
constexpr int wino_top(int n) { return 15 - (n == 8 ? 8 : 2); }

// every coefficient is exact
__device__ __forceinline__ void wino_fwd(float (&x)[8]) {
  const float a = fmaf(-4.25f, x[4], x[2] + x[6]), b = fmaf(-4.25f, x[3], x[1] + x[5]);
  const float c = fmaf(0.25f, x[2], fmaf(-1.25f, x[4], x[6]));
  const float d = fmaf(0.5f, x[1], fmaf(-2.5f, x[3], 2.0f * x[5]));
  const float e = fmaf(4.0f, x[2], fmaf(-5.0f, x[4], x[6]));
  const float f = fmaf(2.0f, x[1], fmaf(-2.5f, x[3], 0.5f * x[5]));
  const float o0 = fmaf(5.25f, x[4] - x[2], x[0] - x[6]);
  const float o7 = fmaf(5.25f, x[3] - x[5], x[7] - x[1]);
  x[0] = o0;
  x[1] = a + b;
  x[2] = a - b;
  x[3] = c + d;
  x[4] = c - d;
  x[5] = e + f;
  x[6] = e - f;
  x[7] = o7;
}
__device__ __forceinline__ void wino_fwd(float (&x)[4]) {
  const float o0 = x[0] - x[2], o3 = x[3] - x[1], a = x[1] + x[2], b = x[2] - x[1];
  x[0] = o0;
  x[1] = a;
  x[2] = b;
  x[3] = o3;
}
__device__ __forceinline__ void wino_inv(const float (&z)[4], float (&y)[2]) {
  y[0] = z[0] + (z[1] + z[2]);
  y[1] = z[3] + (z[1] - z[2]);
}
__device__ __forceinline__ void wino_inv(const float (&z)[8], float (&y)[6]) {
  const float a = z[1] + z[2], b = z[1] - z[2];
  const float c = z[3] + z[4], d = z[3] - z[4];
  const float e = z[5] + z[6], f = z[5] - z[6];
  y[0] = z[0] + a + fmaf(32.0f, e, c);
  y[1] = b + fmaf(16.0f, f, 2.0f * d);
  y[2] = a + fmaf(8.0f, e, 4.0f * c);
  y[3] = b + fmaf(4.0f, f, 8.0f * d);
  y[4] = a + fmaf(2.0f, e, 16.0f * c);
  y[5] = z[7] + b + fmaf(32.0f, d, f);
}

// Where a grid of n <= 6 positions starts in its only tile of F(6x6, 3x3). With so few positions
// to average, the tile's rounding shows in the score, and 2 or 4 of them collect
// two to three times less of it one position further in; other numbers gain nothing.
// Positions of conv3..5 count from the tile's corner; those before the grid hold
// zeros, as padding does.
__host__ __forceinline__ int wino_origin(int n) { return n == 2 || n == 4; }

// 32 / WN tiles of one image, 32 channels per block. (oy, ox): position of the source's
// first cell
template <int WN, int E>
__global__ __launch_bounds__(128) void wino_fwd_kernel(const float* __restrict__ P, Patches s, int oy, int ox,
                                                       int tx, int tile0, int nt,
                                                       const unsigned* __restrict__ peak,
                                                       uint4* __restrict__ V) {
  constexpr int WM = WN - 2, TB = 32 / WN, G = 4 * TB;
  __shared__ float4 sm[WN * WN * TB * 8];                  // [y][x][tile][32 channels]
  const int tid = threadIdx.x, grp = tid % G, ln = tid / G;
  const int k = blockIdx.x * TB + (grp >> 2), c = blockIdx.z * 32 + 8 * (grp & 3);
  const int img = blockIdx.y, tile = tile0 + k;
  const bool on = k < nt;
  const int y0 = (tile / tx) * WM - 1 - oy, x0 = (tile % tx) * WM - 1 - ox;
  const float sc = scale_to(__uint_as_float(peak[img]), wino_top(WN));
  float v[8][WN];                                          // [channel][point]
  if (on) {
    float4 r[2][WN];
#pragma unroll
    for (int h = 0; h < 2; ++h)
      cell_row<PatchOps<WM, WM, E>, WM, WM, E>(P, s, img, y0 + ln, x0, c + 4 * h, r[h]);
#pragma unroll
    for (int i = 0; i < WN; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        v[4 * h][i] = r[h][i].x * sc;
        v[4 * h + 1][i] = r[h][i].y * sc;
        v[4 * h + 2][i] = r[h][i].z * sc;
        v[4 * h + 3][i] = r[h][i].w * sc;
      }
#pragma unroll
    for (int j = 0; j < 8; ++j) wino_fwd(v[j]);
#pragma unroll
    for (int i = 0; i < WN; ++i)
#pragma unroll
      for (int h = 0; h < 2; ++h)
        sm[(ln * WN + i) * TB * 8 + 2 * grp + h] = make_float4(v[4 * h][i], v[4 * h + 1][i], v[4 * h + 2][i], v[4 * h + 3][i]);
  }
  __syncthreads();
  if (!on) return;
#pragma unroll
  for (int i = 0; i < WN; ++i)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float4 a = sm[(i * WN + ln) * TB * 8 + 2 * grp + h];
      v[4 * h][i] = a.x;
      v[4 * h + 1][i] = a.y;
      v[4 * h + 2][i] = a.z;
      v[4 * h + 3][i] = a.w;
    }
#pragma unroll
  for (int j = 0; j < 8; ++j) wino_fwd(v[j]);
  uint4* o = v_slot(V, static_cast<int64_t>(img) * nt + k, WN * WN, ln, s.c / 16, c >> 4) + ((c >> 3) & 1);
  const int64_t step = static_cast<int64_t>(WN) * (s.c / 16) * 256;
#pragma unroll
  for (int i = 0; i < WN; ++i) {
    float w[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) w[j] = v[j][i];
    uint4 hi, lo;
    split8(w, hi, lo);
    o[i * step] = hi;
    o[i * step + 2] = lo;
  }
}

// one tile of an image pair: all channels, CB at a time. P may be null (last tap).
// The grid is [oy, H) x [ox, W)
template <int WN>
__global__ __launch_bounds__(128) void wino_inv_kernel(const float* __restrict__ Z, int CH, int tx, int tile0,
                                                       int tiles, int oy, int ox, int H, int W, float unit,
                                                       const unsigned* __restrict__ peak,
                                                       const float* __restrict__ tab, float* __restrict__ P,
                                                       unsigned* __restrict__ peak_out,
                                                       double* __restrict__ partial) {
  constexpr int WM = WN - 2, CB = 512 / WN, G = CB / 8, Q = CB / 4;
  // the tap: a thread takes RUN groups of 4 channels of one position
  constexpr int RUN = WN == 8 ? 8 : 1, PARTS = Q / RUN;
  __shared__ float4 sm[WM * WN * 2 * Q];                   // [y][x][image][CB channels]
  __shared__ double smd[32];
  const int tid = threadIdx.x, N = gridDim.y, n = blockIdx.y;
  const int grp = tid % G, img = tid / G & 1, ln = tid / (2 * G);
  const int tile = tile0 + blockIdx.x, y0 = (tile / tx) * WM, x0 = (tile % tx) * WM;
  const int64_t t = (static_cast<int64_t>(img) * N + n) * gridDim.x + blockIdx.x;
  const float zs = unit / scale_to(__uint_as_float(peak[img * N + n]), wino_top(WN));
  const int pos = tid < WM * WM * PARTS ? tid / PARTS : -1, part = tid % PARTS;
  auto inside = [&](int y, int x) { return y >= oy && y < H && x >= ox && x < W; };
  const bool in = pos >= 0 && inside(y0 + pos / WM, x0 + pos % WM);
  Tap tap;
  tap.zero();
  float top = 0.0f;
  for (int c0 = 0; c0 < CH; c0 += CB) {
    const int c = c0 + 8 * grp;
    {
      float v[8][WN], o[WM];
#pragma unroll
      for (int i = 0; i < WN; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float4 a = *reinterpret_cast<const float4*>(Z + (t * (WN * WN) + i * WN + ln) * CH + c + 4 * h);
          v[4 * h][i] = a.x * zs;
          v[4 * h + 1][i] = a.y * zs;
          v[4 * h + 2][i] = a.z * zs;
          v[4 * h + 3][i] = a.w * zs;
        }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        wino_inv(v[k], o);
#pragma unroll
        for (int i = 0; i < WM; ++i) v[k][i] = o[i];
      }
#pragma unroll
      for (int i = 0; i < WM; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
          sm[((i * WN + ln) * 2 + img) * Q + 2 * grp + h] =
              make_float4(v[4 * h][i], v[4 * h + 1][i], v[4 * h + 2][i], v[4 * h + 3][i]);
    }
    __syncthreads();
    if (ln < WM) {
      float v[8][WN], o[WM];
#pragma unroll
      for (int i = 0; i < WN; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float4 a = sm[((ln * WN + i) * 2 + img) * Q + 2 * grp + h];
          v[4 * h][i] = a.x;
          v[4 * h + 1][i] = a.y;
          v[4 * h + 2][i] = a.z;
          v[4 * h + 3][i] = a.w;
        }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        wino_inv(v[k], o);
        const float b = tab[c + k];
#pragma unroll
        for (int i = 0; i < WM; ++i) {
          v[k][i] = inside(y0 + ln, x0 + i) ? relu(o[i] + b) : 0.0f;
          top = fmaxf(top, v[k][i]);
        }
      }
      const int64_t tp = (static_cast<int64_t>(img) * N + n) * tiles + tile;
#pragma unroll
      for (int i = 0; i < WM; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const float4 a = make_float4(v[4 * h][i], v[4 * h + 1][i], v[4 * h + 2][i], v[4 * h + 3][i]);
          sm[((ln * WN + i) * 2 + img) * Q + 2 * grp + h] = a;
          if (P)
            *reinterpret_cast<float4*>(P + (tp * CH + (c & ~(CG - 1))) * (WM * WM) + (ln * WM + i) * CG +
                                       (c & (CG - 1)) + 4 * h) = a;
        }
    }
    __syncthreads();
    if (in) {                                              
      const float4* a = sm + ((pos / WM) * WN + pos % WM) * 2 * Q + RUN * part;
      const float4* lw = reinterpret_cast<const float4*>(tab + CH + c0 + 4 * RUN * part);
#pragma unroll
      for (int i = 0; i < RUN; ++i) {
        const float4 f0 = a[i], f1 = a[Q + i], w = lw[i];
        tap.add(f0.x, f1.x, w.x);
        tap.add(f0.y, f1.y, w.y);
        tap.add(f0.z, f1.z, w.z);
        tap.add(f0.w, f1.w, w.w);
      }
    }
    __syncthreads();
  }
  if (P) {                                                 // lanes of a warp hold both images
    float m[2] = {img ? 0.0f : top, img ? top : 0.0f};
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
      for (int d = 16; d; d >>= 1) m[a] = fmaxf(m[a], __shfl_xor_sync(0xffffffffu, m[a], d));
      if ((tid & 31) == 0) atomicMax(peak_out + a * N + n, __float_as_uint(m[a]));
    }
  }
#pragma unroll
  for (int d = 1; d < PARTS; d <<= 1) tap.merge(d);
  FF acc = {0.0f, 0.0f};
  if (in && part == 0) acc.add(tap.value());
  finish_tap(acc, smd, partial + static_cast<int64_t>(n) * tiles + tile);
}

// --------------------------------------------------------------------------
// score
// --------------------------------------------------------------------------

struct Score {
  int blocks[5];
  int64_t offset[5];   // of layer i's partial sums, in doubles
  double weight[5];    // 1 / positions
};

__global__ void score_kernel(const double* __restrict__ partial, Score s, float* __restrict__ out) {
  __shared__ double smem[32];
  double v[1] = {0.0};
  for (int l = 0; l < 5; ++l) {
    const double* p = partial + s.offset[l] + static_cast<int64_t>(blockIdx.x) * s.blocks[l];
    double a = 0.0;
    for (int i = threadIdx.x; i < s.blocks[l]; i += blockDim.x) a += p[i];
    v[0] += a * s.weight[l];
  }
  block_sum(v, smem);
  if (threadIdx.x == 0) out[blockIdx.x] = static_cast<float>(v[0]);
}

// One conv2 pass over tiles t0..t0 + nt
struct Pass {
  int N, t0, nt;
  cudaStream_t st;
};
template <int FN, int SX>
void conv2_pass(const Pass& p, const float* src, const Patches& in, int tx, int tiles, int H, int W, float unit,
                const unsigned* pin, const uint4* wt, const float* tab, uint4* V, float* Z, float* dst,
                unsigned* pout, double* partial) {
  const int T = 2 * p.N * p.nt;
  fft_fwd_kernel<FN, 64, SX><<<dim3(p.nt, 2 * p.N, 2), 16 * FN, 0, p.st>>>(src, in, tx, p.t0, pin, V);
  gemm_kernel<true, fft_chunk(FN)><<<dim3(div_up(T, 64), 3, fft_points(FN)), 128, 0, p.st>>>(V, wt, T, 8, 384, Z);
  fft_inv_kernel<FN, 192><<<dim3(p.nt, p.N), 256, 0, p.st>>>(Z, tx, p.t0, tiles, H, W, unit, pin, tab, dst, pout,
                                                            partial);
}
// ... and one of conv3..conv5, whose input is pooled (conv3) or not
template <int WN>
void wino_pass(const Pass& p, bool pooled, const float* src, const Patches& in, int O, int oy, int ox, int tx,
               int tiles, int H, int W, float unit, const unsigned* pin, const uint4* wt, const float* tab,
               uint4* V, float* Z, float* dst, unsigned* pout, double* partial) {
  const int T = 2 * p.N * p.nt;
  const dim3 grid(div_up(p.nt, 32 / WN), 2 * p.N, in.c / 32);
  if (pooled) wino_fwd_kernel<WN, 1><<<grid, 128, 0, p.st>>>(src, in, oy, ox, tx, p.t0, p.nt, pin, V);
  else wino_fwd_kernel<WN, 0><<<grid, 128, 0, p.st>>>(src, in, 0, 0, tx, p.t0, p.nt, pin, V);
  gemm_kernel<false, 1><<<dim3(div_up(T, 64), O / 128, WN * WN), 128, 0, p.st>>>(V, wt, T, in.c / 16, O, Z);
  wino_inv_kernel<WN><<<dim3(p.nt, p.N), 128, 0, p.st>>>(Z, O, tx, p.t0, tiles, oy, ox, H, W, unit, pin, tab, dst,
                                                        dst ? pout : nullptr, partial);
}

// floats of 2 N images' patches of SY x SX cells, with the pool halo or without
int64_t patch_floats(const Patches& s, int N, int sy, int sx, int halo) {
  return 2LL * N * (sy + halo) * (sx + halo) * s.c * s.tiles;
}

// The images of one part of a batch, at once; arguments as below
int lpips_part(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn, int64_t sc,
               int64_t sh, double L, bool fine, int64_t budget, const void* const* consts, const double* wscale,
               float* out, void* work, int64_t* work_bytes, int device, cudaStream_t st) {
  const int ch[6] = {3, 64, 192, 384, 256, 256};

  Conv1 g{};
  g.h = (H + 4 - 11) / 4 + 1;
  g.w = (W + 4 - 11) / 4 + 1;
  const int h2 = (g.h - 3) / 2 + 1, w2 = (g.w - 3) / 2 + 1;       // conv2
  const int h3 = (h2 - 3) / 2 + 1, w3 = (w2 - 3) / 2 + 1;         // conv3..5
  if (h3 < 1 || w3 < 1) return FA_E_SHAPE;

  // uint8 minus a multiple of 1/8 fits one half as long as both stay below 256
  bool exact = dtype == FA_U8;
  const double shift[3] = {-0.030, -0.088, -0.188};
  for (int c = 0; c < 3; ++c) {
    const double m = (1.0 + shift[c]) * L * 0.5, o = floor(m * 8.0 + 0.5) / 8.0;
    exact = exact && o >= 0.0 && o <= 255.0;
    g.mean[c] = static_cast<float>(m);
    g.off[c] = static_cast<float>(o);
    g.resid[c] = static_cast<float>(o - m);
    g.pad[c] = static_cast<float>(m - o);
  }

  const int FN = fine ? 8 : 16, FM = FN - 4, WN = fine ? 4 : 8, WM = WN - 2;
  const bool wide = exact && !fine;                        // conv1's blocks
  const int bx = wide ? 16 : 8, by = 8;
  const int gx = div_up(g.w, bx), gy = div_up(g.h, by);
  const Patches p1{h2, w2, gx, gx * gy, ch[1]};
  const int tx2 = div_up(w2, FM), t2 = tx2 * div_up(h2, FM);
  const Patches p2{h3, w3, tx2, t2, ch[2]};
  const int oy = fine ? 0 : wino_origin(h3), ox = fine ? 0 : wino_origin(w3), h4 = h3 + oy, w4 = w3 + ox;
  const int tx3 = div_up(w4, WM), t3 = tx3 * div_up(h4, WM);
  const Patches f3{h4, w4, tx3, t3, ch[3]};
  const Patches f4{h4, w4, tx3, t3, ch[4]};

  // strips: tiles per pass, rounded so that the GEMM's 64-row blocks are full
  // unless the budget is smaller than that
  int strip[5] = {0, 0, 0, 0, 0};
  int64_t vf[5] = {0}, zf[5] = {0};      // floats of V and Z per pass
  for (int l = 1; l < 5; ++l) {
    const int64_t tiles = l == 1 ? t2 : t3, pts = l == 1 ? 2 * fft_points(FN) : WN * WN;
    const int64_t v = 2L * N * pts * ch[l], z = 2L * N * pts * ch[l + 1];
    int64_t k = budget / (4 * (v + z)), step = 32;
    while (step > 1 && (N * step) % 64 == 0) step /= 2;
    if (k >= step) k = k / step * step;
    if (k < 1) k = 1;
    if (k > tiles) k = tiles;
    strip[l] = static_cast<int>(k);
    vf[l] = (2 * N * k + 63) / 64 * 64 * pts * ch[l];     // whole GEMM blocks
    zf[l] = k * z;
  }

  Score sc_{};
  const int64_t blocks[5] = {p1.tiles, t2, t3, t3, t3};
  const int64_t cells3 = static_cast<int64_t>(h3) * w3;
  const int64_t cells[5] = {static_cast<int64_t>(g.h) * g.w, static_cast<int64_t>(h2) * w2, cells3, cells3, cells3};
  int64_t nd = 0;
  for (int l = 0; l < 5; ++l) {
    sc_.blocks[l] = static_cast<int>(blocks[l]);
    sc_.offset[l] = nd;
    sc_.weight[l] = 1.0 / static_cast<double>(cells[l]);
    nd += N * blocks[l];
  }

  // [partials, peaks][p2 | f4][ p1, V2, Z2 | f3, V3, Z3 | f3, V4, Z4 | V5, Z5 ]
  auto mx = [](int64_t a, int64_t b) { return a > b ? a : b; };
  const int64_t few = 2 * nd + 8L * N;
  const int64_t na = (mx(patch_floats(p2, N, WM, WM, 1), patch_floats(f4, N, WM, WM, 0)) + 63) / 64 * 64;
  const int64_t n1 = patch_floats(p1, N, 4, wide ? 8 : 4, 1);
  const int64_t n3 = patch_floats(f3, N, WM, WM, 0);
  int64_t nb = n1 + vf[1] + zf[1];
  nb = mx(nb, n3 + vf[2] + zf[2]);
  nb = mx(nb, n3 + vf[3] + zf[3]);
  nb = mx(nb, vf[4] + zf[4]);
  const int64_t head = (few + 63) / 64 * 64;
  if (!work) {
    *work_bytes = 4 * (head + na + nb);
    return FA_OK;
  }
  FA_DEVICE_SCOPE(device);
  // mma() is empty in code for older architectures, which is also what a new GPU
  // gets from a build that carries nothing but their PTX
  cudaFuncAttributes code{};
  cudaError_t e = cudaFuncGetAttributes(&code, score_kernel);
  if (e != cudaSuccess) return -static_cast<int>(e);
  if (code.ptxVersion < 80) return FA_E_ARG;
  double* partial = static_cast<double*>(work);
  unsigned* peak = reinterpret_cast<unsigned*>(partial + nd);     // [layer][2 N]
  float* a = static_cast<float*>(work) + head;
  float* b = a + na;
  e = cudaMemsetAsync(peak, 0, 8L * N * 4, st);
  if (e != cudaSuccess) return -static_cast<int>(e);
  const float* tab[5];
  const uint4* wt[5];
  for (int l = 0; l < 5; ++l) {
    wt[l] = static_cast<const uint4*>(consts[l]);
    tab[l] = static_cast<const float*>(consts[5 + l]);
  }

  g.unit = static_cast<float>(1.0 / (L * wscale[0]));
  g.fscale = static_cast<float>(L > 1e-30 && L < 1e30 ? exp2(-floor(log2(L))) : 1.0);
  const Shape s{N, 3, H, W, sn, sc, sh};
  const dim3 grid1(gx, gy, N);
  if (exact && fine) {
    conv1_kernel<uint8_t, 1, 4, true><<<grid1, 128, 0, st>>>(
        static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(y), s, g, wt[0], tab[0], b, peak,
        partial + sc_.offset[0]);
  } else if (exact) {
    conv1_kernel<uint8_t, 2, 4, true><<<grid1, 256, 0, st>>>(
        static_cast<const uint8_t*>(x), static_cast<const uint8_t*>(y), s, g, wt[0], tab[0], b, peak,
        partial + sc_.offset[0]);
  } else {
    FA_IQA_DISPATCH(dtype, {
      conv1_kernel<scalar_t, 1, 4, false><<<grid1, 128, 0, st>>>(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), s, g, wt[0], tab[0], b, peak,
          partial + sc_.offset[0]);
    })
  }
  FA_LAUNCH_CHECK();

  for (int l = 1; l < 5; ++l) {
    const int tiles = l == 1 ? t2 : t3;
    const Patches& in = l == 1 ? p1 : l == 2 ? p2 : l == 3 ? f3 : f4;
    const float* src = l == 1 ? b : l == 2 ? a : l == 3 ? b : a;
    float* dst = l == 1 ? a : l == 2 ? b : l == 3 ? a : nullptr;
    float* vz = b + (l == 1 ? n1 : l == 4 ? 0 : n3);
    uint4* V = reinterpret_cast<uint4*>(vz);
    float* Z = vz + vf[l];
    const unsigned* pin = peak + 2 * N * (l - 1);
    unsigned* pout = peak + 2 * N * l;
    const float unit = static_cast<float>(1.0 / wscale[l]);
    for (int t0 = 0; t0 < tiles; t0 += strip[l]) {
      const int nt = tiles - t0 < strip[l] ? tiles - t0 : strip[l];
      const Pass pass{N, t0, nt, st};
      double* part = partial + sc_.offset[l];
      if (l == 1) {
        const auto go = fine ? conv2_pass<8, 4> : exact ? conv2_pass<16, 8> : conv2_pass<16, 4>;
        go(pass, src, in, tx2, t2, h2, w2, unit, pin, wt[l], tab[l], V, Z, dst, pout, part);
      } else {
        const auto go = fine ? wino_pass<4> : wino_pass<8>;
        go(pass, l == 2, src, in, ch[l + 1], oy, ox, tx3, t3, h4, w4, unit, pin, wt[l], tab[l], V, Z, dst, pout,
           part);
      }
      FA_LAUNCH_CHECK();
    }
  }
  score_kernel<<<N, 128, 0, st>>>(partial, sc_, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// consts: 10 device pointers, the packed weights of conv1..conv5 and then the
// tables (bias, lin; conv1 also its weight sums). wscale: the power of two each
// layer's packed weights were multiplied by. All of it is built once per
// device by frame_analytics/perceptual.py.
// fine: the weights are for small tiles (conv2: 8x8 FFT, conv3..5: F(2x2, 3x3)),
// which multiply more but read a quarter of the weights.
// budget: bytes one layer's transform-domain tensors may take; the tiles are
// processed in strips that fit. out: N device floats.
// work == null: only report the scratch size.
FA_API int fa_iqa_cuda_lpips(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                             int64_t sn, int64_t sc, int64_t sh, double L, int fine, int64_t budget,
                             const void* const* consts, const double* wscale, float* out,
                             void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || C != 3 || H < 32 || W < 32) return FA_E_SHAPE;
  if (work ? !x || !y || !consts || !wscale || !out : !work_bytes) return FA_E_ARG;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  // a batch in parts of about one 1080p frame whose conv2 fits the budget with a
  // tile of every image: memory does not grow with N
  const int64_t tile = 2LL * 2 * fft_points(fine ? 8 : 16) * (64 + 192) * 4;
  const int64_t most = std::max<int64_t>(1, std::min<int64_t>((int64_t{1} << 21) / (static_cast<int64_t>(H) * W),
                                                              budget / tile));
  const int step = static_cast<int>(std::min<int64_t>(N, most));
  const int64_t size = dtype == FA_F32 ? 4 : dtype == FA_U8 ? 1 : 2;
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  if (!work) {
    // a smaller last part may round its strips to more tiles
    int64_t whole = 0, last = 0;
    int rc = lpips_part(nullptr, nullptr, dtype, step, H, W, sn, sc, sh, L, fine, budget, nullptr, nullptr, nullptr,
                        nullptr, &whole, device, st);
    if (rc == FA_OK)
      rc = lpips_part(nullptr, nullptr, dtype, (N - 1) % step + 1, H, W, sn, sc, sh, L, fine, budget, nullptr,
                      nullptr, nullptr, nullptr, &last, device, st);
    *work_bytes = std::max(whole, last);
    return rc;
  }
  for (int n = 0; n < N; n += step) {
    const int rc = lpips_part(static_cast<const char*>(x) + n * sn * size,
                              static_cast<const char*>(y) + n * sn * size, dtype, std::min(step, N - n), H, W,
                              sn, sc, sh, L, fine, budget, consts, wscale, out + n, work, nullptr, device, st);
    if (rc != FA_OK) return rc;
  }
  return FA_OK;
}

}  // extern "C"
