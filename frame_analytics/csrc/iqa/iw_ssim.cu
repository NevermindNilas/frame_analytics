// IW-SSIM on CUDA (block-GSM information weights, 3x3 blocks plus parent).
//
//   reduce   lo[i+1] from lo[i], one launch per level; lo[0] is the input
//   parent   the reference's detail bands that serve as a parent, stored
//   cov      covariance of the reference's neighbourhood vectors
//   solve    its eigenvalues and pseudo-inverse, on the device: no host sync
//   score    contrast-structure times information weight, summed
//   coarse   plain SSIM of the last low-pass level
//   combine  one number per image
//
// cov, solve and score take every scale in one or two launches. The detail
// bands hi[i] = lo[i] - up(lo[i+1]) are formed in shared memory wherever they
// are read: most of these kernels wait for memory, and a stored band would be
// read as often as the levels it comes from.
//
// Precision. The pyramid taps are dyadic (the two sqrt(2) of a 2-D pass make a
// factor 2), so uint8 levels are exact and flat areas give exactly 0. Moments
// are taken of x + y and d = x - y: cs = 1 - 2 var(d) / (...) then has no
// cancellation, and the residual variance of the GSM fit is written in d for
// the same reason. Where x is so much larger than y that y = x - d is lost, the
// fit is made from y instead, in a second launch of score for the blocks that
// ask for it. The quadratic form y' C^-1 y goes through a triangular factor,
// which loses half the digits to the condition number of C instead of all of
// them.

#include "vifiw_cuda.h"

#include <cfloat>
#include <cmath>
#include <type_traits>

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_SCALES = 8;
constexpr int SCOL = 128;            // threads per block, one column each
constexpr int GR = 12;               // rows staged per barrier; starts even, so parity is static
constexpr int GC = GR / 2 + 2;       // coarse rows under them
constexpr int KW = 11, HALO = KW - 1;
constexpr int NLAG = 13;             // lags of the neighbour products
constexpr int NV = NLAG + 10;        // cov's sums per tile: lags, products with the parent
constexpr int NF = 45;               // and per frame block
constexpr int NC = 55;               // upper triangle of the 10 x 10 factor
constexpr int NG = 68;               // solve's output: factor, eigenvalues, their maximum; whole float4
constexpr int NP = 3;                // sums per block: w, w (1 - cs), 1 - cs
constexpr double LOST = -1.0;        // for w: the block has to be scored again, carefully
constexpr float EPS = 1.1920928955078125e-07f;      // the definition's guards, for float32

struct Level {
  int h, w;
  int64_t lo;                        // float offset of x's planes; y's follow
  int64_t par;                       // x's detail band, if it is a parent
  int tile, strips, cols;            // score
  int ctile, cstrips, ccols, frames; // cov
  int64_t part, cov;                 // offsets into the block sums
};

struct Plan {
  int s, n, c;
  int planes;
  Level l[MAX_SCALES];
  float tap[KW / 2 + 1];             // tap |j - 5| = d of the Gaussian
  float c2;                          // 2 C2
  float isn;                         // 1 / noise variance
  float lost_at;                     // var(x - y) / noise variance from which y is lost in x - y
  double c1, c2d, sn;
  double weight[MAX_SCALES];
  __host__ __device__ int blocks(int i) const { return l[i].strips * l[i].cols; }
  __host__ __device__ int ctiles(int i) const { return l[i].cstrips * l[i].ccols; }
  __host__ __device__ int64_t cblocks(int i) const { return static_cast<int64_t>(planes) * (ctiles(i) + l[i].frames); }
  __host__ __device__ int64_t csize(int i) const {
    return static_cast<int64_t>(NV) * ctiles(i) + static_cast<int64_t>(NF) * l[i].frames;
  }
};

__device__ __forceinline__ int ceil_div(int a, int b) { return (a + b - 1) / b; }
__device__ __forceinline__ int reflect(int i, int n) {
  i = i < 0 ? -i : i;
  return i >= n ? 2 * (n - 1) - i : i;
}
// a coarse index as the zero-insertion upsampling sees it: reflected at the
// start, repeated at the end
__device__ __forceinline__ int coarse_index(int i, int n) { return min(i < 0 ? -i : i, n - 1); }

// Loads of K consecutive rows of a column at p, clamped to rows 0 .. h - 1,
// from row r: one 64-bit address, and offsets that fit 32 bits and do not wait
// for each other.
constexpr int64_t MAX_PITCH = int64_t(1) << 26;
template <int K, typename T>
__device__ __forceinline__ void load_rows(const T* p, int64_t pitch, int h, int r, float (&v)[K]) {
  const int first = max(min(r, h - 1), 0), step = static_cast<int>(pitch);
  p += first * pitch;
#pragma unroll
  for (int k = 0; k < K; ++k) v[k] = ld(p, (max(min(r + k, h - 1), 0) - first) * step);
}
// The same for GC rows of a coarse level from row r >= -2, where row -1 is
// row 1 and row -2 anything.
__device__ __forceinline__ void load_coarse(const float* p, int64_t pitch, int h, int r, float (&v)[GC]) {
  load_rows(p, pitch, h, r, v);
  if (r == -1) v[0] = v[2];
  if (r == -2) v[1] = v[3];
}

// --------------------------------------------------------------------------
// pyramid
// --------------------------------------------------------------------------

// Threads work in pairs, one output column each: the even one takes x, the odd
// one y.
template <typename T>
__global__ __launch_bounds__(SCOL, 6) void reduce_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp, Shape s, int tile,
    float* __restrict__ ox, float* __restrict__ oy) {
  constexpr int SW = SCOL + 4, RG = 16;
  __shared__ float2 stage[RG * SW];
  const int tx = threadIdx.x, plane = blockIdx.z;
  const int hn = (s.h + 1) / 2, wn = (s.w + 1) / 2;
  const int y0 = blockIdx.y * tile, x0 = blockIdx.x * SCOL;
  const int rows = 2 * min(tile, hn - y0) + 3;       // from input row 2 y0 - 2
  const int64_t base = s.at(plane / s.c, plane % s.c, 0, 0);
  const int c0 = reflect(min(x0 - 2 + tx, s.w + 1), s.w);
  const int c1 = reflect(min(x0 - 2 + SCOL + tx, s.w + 1), s.w);
  const int col = (x0 + tx) >> 1;
  float* out = ((tx & 1) ? oy : ox) + (static_cast<int64_t>(plane) * hn + y0) * wn + col;
  const float* src = reinterpret_cast<const float*>(stage) + 2 * (tx & ~1) + (tx & 1);
  float now = 0.0f, last = 0.0f;                     // outputs in progress

  for (int r0 = 0; r0 < rows; r0 += RG) {
    __syncthreads();
    for (int part = 0; part < (tx < 4 ? 2 : 1); ++part) {
      const int c = part ? c1 : c0, at = part ? SCOL + tx : tx;
      float a[RG], b[RG];
#pragma unroll
      for (int i = 0; i < RG; ++i) {
        const int64_t o = base + reflect(2 * y0 - 2 + min(r0 + i, rows - 1), s.h) * s.sh + c;
        a[i] = ld(xp, o);
        b[i] = ld(yp, o);
      }
#pragma unroll
      for (int i = 0; i < RG; ++i) stage[i * SW + at] = make_float2(a[i], b[i]);
    }
    __syncthreads();
    const int group = min(RG, rows - r0);
    for (int i = 0; i < group; ++i) {
      const float* p = src + 2 * i * SW;
      const float h = fmaf(6.0f, p[4], fmaf(4.0f, p[2] + p[6], p[0] + p[8])) * (1.0f / 128.0f);
      const int r = r0 + i;
      if (r & 1) {
        last = fmaf(4.0f, h, last);
        now = fmaf(4.0f, h, now);
      } else {
        const float done = last + h;
        last = fmaf(6.0f, h, now);
        now = h;
        if (r >= 4 && col < wn) out[static_cast<int64_t>((r >> 1) - 2) * wn] = done;
      }
    }
  }
}

__global__ __launch_bounds__(SCOL, 6) void parent_kernel(float* __restrict__ lev, Plan p, int tile) {
  int64_t b = blockIdx.x;
  int i = 1;
  for (;; ++i) {
    const int64_t nb = static_cast<int64_t>(p.planes) * ceil_div(p.l[i].w, SCOL) * ceil_div(p.l[i].h, tile);
    if (b < nb) break;
    b -= nb;
  }
  const Level& l = p.l[i];
  const Level& m = p.l[i + 1];
  const int cols = ceil_div(l.w, SCOL), strips = ceil_div(l.h, tile);
  const int y0 = static_cast<int>(b / cols % strips) * tile, plane = static_cast<int>(b / cols / strips);
  const int x = static_cast<int>(b % cols) * SCOL + threadIdx.x;
  if (x >= l.w) return;
  const int64_t at = (static_cast<int64_t>(plane) * l.h + y0) * l.w + x;
  const float* f = lev + l.lo + at;
  float* o = lev + l.par + at;
  const float* g = lev + m.lo + static_cast<int64_t>(plane) * m.h * m.w;
  const bool odd = x & 1;
  const int j0 = coarse_index((x >> 1) - 1, m.w), j1 = x >> 1, j2 = coarse_index((x >> 1) + 1, m.w);
  const int rows = min(tile, l.h - y0);

  for (int r0 = 0; r0 < rows; r0 += GR) {
    float a[GR], c[3][GC], h[GC];
    load_rows(f, l.w, rows, r0, a);
    const int first = ((y0 + r0) >> 1) - 1;
    load_coarse(g + j0, m.w, m.h, first, c[0]);
    load_coarse(g + j1, m.w, m.h, first, c[1]);
    load_coarse(g + j2, m.w, m.h, first, c[2]);
#pragma unroll
    for (int k = 0; k < GC; ++k)
      h[k] = odd ? 4.0f * (c[1][k] + c[2][k]) : fmaf(6.0f, c[1][k], c[0][k] + c[2][k]);
#pragma unroll
    for (int k = 0; k < GR; ++k) {
      const int q = (k >> 1) + 1;
      const float up = (k & 1) ? 4.0f * (h[q] + h[q + 1]) : fmaf(6.0f, h[q], h[q - 1] + h[q + 1]);
      if (r0 + k < rows) o[static_cast<int64_t>(r0 + k) * l.w] = fmaf(-1.0f / 128.0f, up, a[k]);
    }
  }
}

// --------------------------------------------------------------------------
// detail rows in shared memory
// --------------------------------------------------------------------------

// One plane pair of a level and of the level below it.
template <typename T>
struct Source {
  const T *x, *y;
  int64_t sh;
  int h, w;
  const float *lx, *ly;
  int hn, wn;
};
template <typename T>
__device__ __forceinline__ Source<T> source(const Plan& p, int i, int plane, const T* x, const T* y,
                                            const Shape& s, const float* lev) {
  const Level& l = p.l[i];
  const Level& m = p.l[i + 1];
  Source<T> f;
  f.h = l.h;
  f.w = l.w;
  if (i == 0) {
    const int64_t o = s.at(plane / s.c, plane % s.c, 0, 0);
    f.x = x + o;
    f.y = y + o;
    f.sh = s.sh;
  } else {
    const int64_t pl = static_cast<int64_t>(l.h) * l.w;
    const float* q = lev + l.lo + plane * pl;
    f.x = reinterpret_cast<const T*>(q);
    f.y = reinterpret_cast<const T*>(q + p.planes * pl);
    f.sh = l.w;
  }
  const int64_t pl = static_cast<int64_t>(m.h) * m.w;
  f.lx = lev + m.lo + plane * pl;
  f.ly = f.lx + p.planes * pl;
  f.hn = m.h;
  f.wn = m.w;
  return f;
}

// a -= the upsampled level below, at column `at` of the staged coarse rows
__device__ __forceinline__ void subtract_up(const float* coarse, int step, int pitch, bool odd, float (&a)[GR]) {
  float h[GC];
#pragma unroll
  for (int k = 0; k < GC; ++k) {
    const float *q = coarse + k * pitch, l = q[0], m = q[step], r = q[2 * step];
    h[k] = odd ? 4.0f * (m + r) : fmaf(6.0f, m, l + r);
  }
#pragma unroll
  for (int i = 0; i < GR; ++i) {
    const int k = (i >> 1) + 1;
    const float up = (i & 1) ? 4.0f * (h[k] + h[k + 1]) : fmaf(6.0f, h[k], h[k - 1] + h[k + 1]);
    a[i] = fmaf(-1.0f / 128.0f, up, a[i]);
  }
}

// Stage rows y .. y + GR - 1 and columns x0 .. x0 + SCOL + EXTRA - 1 of the
// detail band, x0 and y even: x alone (S = float), 0 outside the image; or
// (x + y, x - y) (S = float2), anything outside. `coarse`: GC rows of
// (SCOL + EXTRA) / 2 + 3.
template <int EXTRA, typename T, typename S>
__device__ __forceinline__ void stage_detail(const Source<T>& f, int x0, int y, S* stage, S* coarse) {
  constexpr int LINE = SCOL + EXTRA, CW = LINE / 2 + 3;
  constexpr bool PAIR = sizeof(S) == sizeof(float2);
  constexpr int STEP = PAIR ? 2 : 1;
  const int tx = threadIdx.x;
  float* st = reinterpret_cast<float*>(stage);
  float* co = reinterpret_cast<float*>(coarse);
  if (tx < CW) {
    const int j = coarse_index((x0 >> 1) - 1 + tx, f.wn);
    float a[GC], b[GC];
    load_coarse(f.lx + j, f.wn, f.hn, (y >> 1) - 1, a);
    if (PAIR) load_coarse(f.ly + j, f.wn, f.hn, (y >> 1) - 1, b);
#pragma unroll
    for (int k = 0; k < GC; ++k) {
      if (PAIR) reinterpret_cast<float2*>(co)[k * CW + tx] = make_float2(a[k], b[k]);
      else co[k * CW + tx] = a[k];
    }
  }
  __syncthreads();
  for (int part = 0; part < (tx < EXTRA ? 2 : 1); ++part) {
    const int at = part ? SCOL + tx : tx, c = x0 + at;
    const int cc = max(min(c, f.w - 1), 0);
    float a[GR], b[GR];
    load_rows(f.x + cc, f.sh, f.h, y, a);
    if (PAIR) load_rows(f.y + cc, f.sh, f.h, y, b);
    const float* q = co + (at >> 1) * STEP;
    subtract_up(q, STEP, STEP * CW, at & 1, a);
    if (PAIR) subtract_up(q + 1, STEP, STEP * CW, at & 1, b);
#pragma unroll
    for (int i = 0; i < GR; ++i) {
      if (PAIR) reinterpret_cast<float2*>(st)[i * LINE + at] = make_float2(a[i] + b[i], a[i] - b[i]);
      else st[i * LINE + at] = c >= 0 && c < f.w && y + i >= 0 && y + i < f.h ? a[i] : 0.0f;
    }
  }
}

// The parent band enlarged to its child's grid: bilinear at
// (2 r - 1/2) hp / (4 hp - 3) - 1/2 = (4 r - 5) / 8 + (3/8) (4 r - 1) / (4 hp - 3).
// The first term is exact in eighths and the second below 3/4, so float32 keeps
// the fraction to the last bit whatever the image size.
struct Lerp { int i; float f; };
__device__ __forceinline__ Lerp parent_at(int r, int hp) {
  const int e = 4 * r - 5;
  const float f = (e & 7) * 0.125f + __fdividef(0.375f * static_cast<float>(4 * r - 1), static_cast<float>(4 * hp - 3));
  const int c = f >= 1.0f;
  Lerp p = {(e >> 3) + c, f - c};
  if (p.i < 0) p = {0, 0.0f};
  return p;
}

// The parent's values for child rows y - 1 .. y + GR - 2, y even, at this
// thread's column c. Row y - 1 + g falls between parent rows y / 2 - 2 + k and
// k + 1, with k one of two for a given g: no table, no second lookup.
__device__ __forceinline__ void stage_parent(const float* band, int hp, int wp, int y, Lerp c, float* out) {
  constexpr int K = GR / 2 + 3;
  float a[K], b[K];
  load_rows(band + c.i, wp, hp, y / 2 - 2, a);
  load_rows(band + min(c.i + 1, wp - 1), wp, hp, y / 2 - 2, b);
#pragma unroll
  for (int k = 0; k < K; ++k) a[k] = fmaf(c.f, b[k] - a[k], a[k]);
  const float step = __fdividef(0.375f, static_cast<float>(4 * hp - 3));
#pragma unroll
  for (int g = 0; g < GR; ++g) {
    const int k = (g + 1) >> 1;
    const float f = ((g & 1) ? 0.375f : 0.875f) + step * static_cast<float>(4 * (y - 1 + g) - 1);
    const bool on = f >= 1.0f;
    const float u = on ? a[k + 1] : a[k], v = on ? a[k + 2] : a[k + 1];
    out[g * SCOL + threadIdx.x] = fmaf(on ? f - 1.0f : f, v - u, u);
  }
}

// --------------------------------------------------------------------------
// covariance
// --------------------------------------------------------------------------

// The 45 products between the nine neighbours x(p + a), x(p + b) depend on p
// and on the lag b - a. Summed over every p for which either lies in the image
// (x = 0 outside) only the lag is left: 13 sums. What the block grid does not
// have -- the centres on the image's edge and one beyond -- is subtracted by
// solve; the blocks behind the tiles add it up.

// Sums over the frame: position t runs along rows -1, 0, h - 1, h, then along
// columns -1, 0, w - 1, w.
template <typename T>
__device__ __forceinline__ void frame_sums(const Source<T>& f, int at, int step, float (&acc)[NF]) {
#pragma unroll
  for (int k = 0; k < NF; ++k) acc[k] = 0.0f;
  const int along = f.w + 2, down = f.h - 2, total = 4 * (along + down);
  for (int t = at; t < total; t += step) {
    int r, c;
    if (t < 4 * along) {
      const int k = t / along;
      r = k < 2 ? k - 1 : f.h + k - 3;
      c = t % along - 1;
    } else {
      const int u = t - 4 * along, k = u / down;
      c = k < 2 ? k - 1 : f.w + k - 3;
      r = 1 + u % down;
    }
    float v[9];
#pragma unroll
    for (int k = 0; k < 9; ++k) {
      const int y = r + k / 3 - 1, x = c + k % 3 - 1;
      const bool in = y >= 0 && y < f.h && x >= 0 && x < f.w;
      const int yy = max(min(y, f.h - 1), 0), xx = max(min(x, f.w - 1), 0);
      const int wy[3] = {yy & 1 ? 0 : 1, yy & 1 ? 4 : 6, yy & 1 ? 4 : 1};
      const int wx[3] = {xx & 1 ? 0 : 1, xx & 1 ? 4 : 6, xx & 1 ? 4 : 1};
      float up = 0.0f;
#pragma unroll
      for (int i = 0; i < 3; ++i)
#pragma unroll
        for (int j = 0; j < 3; ++j)
          up = fmaf(static_cast<float>(wy[i] * wx[j]),
                    f.lx[static_cast<int64_t>(coarse_index((yy >> 1) - 1 + i, f.hn)) * f.wn +
                         coarse_index((xx >> 1) - 1 + j, f.wn)],
                    up);
      v[k] = in ? fmaf(-1.0f / 128.0f, up, ld(f.x, yy * f.sh + xx)) : 0.0f;
    }
    int k = 0;
#pragma unroll
    for (int a = 0; a < 9; ++a)
#pragma unroll
      for (int b = a; b < 9; ++b, ++k) acc[k] = fmaf(v[a], v[b], acc[k]);
  }
}

// Block sums of K per-thread floats, each to out[k * stride]. Their rounding is
// independent from thread to thread; no compensation needed.
template <int K>
__device__ __forceinline__ void put_sums(float (&v)[K], float* smem, float* out, int stride) {
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v[k] += __shfl_down_sync(0xffffffffu, v[k], off);
    if ((threadIdx.x & 31) == 0) smem[k * (SCOL / 32) + warp] = v[k];
  }
  __syncthreads();
  if (threadIdx.x < K) {
    const float* q = smem + threadIdx.x * (SCOL / 32);
    out[static_cast<int64_t>(threadIdx.x) * stride] = (q[0] + q[1]) + (q[2] + q[3]);
  }
}

// T = float: also every scale from the second on, in one launch.
template <typename T, bool FIRST>
__global__ __launch_bounds__(SCOL, 4) void cov_kernel(const T* __restrict__ xp, Shape s, const float* __restrict__ lev,
                                                      Plan p, float* __restrict__ out) {
  constexpr int EXTRA = 4, LINE = SCOL + EXTRA;
  __shared__ float stage[GR * LINE], coarse[GC * (LINE / 2 + 3)], pst[GR * SCOL], smem[NF * (SCOL / 32)];

  int i = FIRST ? 0 : 1;
  int64_t b = blockIdx.x;
  for (; b >= p.cblocks(i); ++i) b -= p.cblocks(i);
  const Level& l = p.l[i];
  const int tx = threadIdx.x, tiles = p.ctiles(i), per = tiles + l.frames;
  const int plane = static_cast<int>(b / per), k0 = static_cast<int>(b % per);
  const Source<T> f = source<T>(p, i, plane, xp, xp, s, lev);
  float* o = out + l.cov + plane * p.csize(i);
  if (k0 >= tiles) {
    float acc[NF];
    frame_sums(f, (k0 - tiles) * SCOL + tx, l.frames * SCOL, acc);
    put_sums(acc, smem, o + static_cast<int64_t>(NV) * tiles + (k0 - tiles), l.frames);
    return;
  }

  // This tile: products whose later row is one of `ctile` rows and whose
  // earlier sample (for the parent: the centre) is in the thread's column.
  const int c = k0 % l.ccols * SCOL + tx, y0 = k0 / l.ccols * l.ctile;
  const bool parent = i < p.s - 2, centre = parent && c >= 1 && c < l.w - 1;
  const int hp = p.l[i + 1].h, wp = p.l[i + 1].w;
  const float* band = lev + p.l[i + 1].par + static_cast<int64_t>(plane) * hp * wp;
  const Lerp pc = parent_at(max(min(c, l.w - 2), 1), wp);
  const int rows = min(l.ctile, l.h - y0) + 2;       // from row y0 - 2

  float acc[NV], v[9];
#pragma unroll
  for (int k = 0; k < NV; ++k) acc[k] = 0.0f;
#pragma unroll
  for (int k = 0; k < 9; ++k) v[k] = 0.0f;
  for (int r0 = 0; r0 < rows; r0 += GR) {
    __syncthreads();
    stage_detail<EXTRA>(f, c - tx - 2, y0 - 2 + r0, stage, coarse);
    if (parent) stage_parent(band, hp, wp, y0 - 2 + r0, pc, pst);
    __syncthreads();
    const int group = min(GR, rows - r0);
    for (int g = 0; g < group; ++g) {
      const float* q = stage + g * LINE + tx;
      const float n0 = q[0], n4 = q[4];
#pragma unroll
      for (int k = 0; k < 6; ++k) v[k] = v[k + 3];
      v[6] = q[1];
      v[7] = q[2];
      v[8] = q[3];
      if (r0 + g < 2) continue;
      acc[0] = fmaf(v[7], v[7], acc[0]);
      acc[1] = fmaf(v[7], v[8], acc[1]);
      acc[2] = fmaf(v[7], n4, acc[2]);
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        const float e = d ? v[1] : v[4];
        acc[3 + 5 * d] = fmaf(e, n0, acc[3 + 5 * d]);
#pragma unroll
        for (int k = 0; k < 3; ++k) acc[4 + 5 * d + k] = fmaf(e, v[6 + k], acc[4 + 5 * d + k]);
        acc[7 + 5 * d] = fmaf(e, n4, acc[7 + 5 * d]);
      }
      if (parent) {
        const float u = pst[g * SCOL + tx];
        if (centre && y0 + r0 + g - 3 >= 1) {
#pragma unroll
          for (int k = 0; k < 9; ++k) acc[NLAG + k] = fmaf(u, v[k], acc[NLAG + k]);
          acc[NLAG + 9] = fmaf(u, u, acc[NLAG + 9]);
        }
      }
    }
  }
  put_sums(acc, smem, o + k0, tiles);
}

// --------------------------------------------------------------------------
// eigenvalues and pseudo-inverse
// --------------------------------------------------------------------------

__device__ __forceinline__ int tri(int a, int b) { return a * (19 - a) / 2 + b; }     // a <= b < 10
__device__ __forceinline__ int pair9(int a, int b) { return a * (17 - a) / 2 + b; }   // a <= b < 9
__device__ __forceinline__ int lag_index(int a, int b) {
  const int dr = b / 3 - a / 3, dc = b % 3 - a % 3;
  return dr * 5 + dc;
}
// pair k of round r of a round-robin tournament between ten
__device__ __forceinline__ void draw(int r, int k, int& a, int& b) {
  a = r + k;
  b = r - k;
  a = k == 0 ? 9 : a >= 9 ? a - 9 : a;
  b = b < 0 ? b + 9 : b;
}

// Sum of n floats at q, every `step`-th from `from`: the loads of eight terms
// overlap instead of following each other.
__device__ __forceinline__ FF strided_sum(const float* q, int from, int step, int n) {
  FF t = {0.0f, 0.0f};
  for (int b = from; b < n; b += 8 * step) {
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = b + k * step < n ? q[b + k * step] : 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) t.add(v[k]);
  }
  return t;
}

// Rotation by the angle with tangent t, to the precision of its type.
__device__ __forceinline__ void rotation(float t, float2& z) {
  z.x = rsqrtf(fmaf(t, t, 1.0f));
  z.y = t * z.x;
}
__device__ __forceinline__ void rotation(float t, double2& z) {
  const double d = static_cast<double>(t), u = fma(d, d, 1.0);
  const double r = static_cast<double>(rsqrtf(static_cast<float>(u)));
  z.x = r * fma(-0.5 * u * r, r, 1.5);               // a Newton step: to 1e-14
  z.y = d * z.x;
}
// A rotation by t brings an entry that the sweep has already zeroed back as t
// times its neighbour: what a sweep leaves is at most the largest `x` times the
// largest `y` of its rotations. In float64 relative to the two eigenvalues; the
// float32 pass only prepares.
constexpr float LEFT = 3e-6f;
__device__ __forceinline__ float2 left(float t, float e, float, float, float2) {
  return make_float2(fabsf(t * e), LEFT / 1e-7f);
}
__device__ __forceinline__ float2 left(float t, float e, float ea, float eb, double2) {
  const float hi = fmaxf(fmaxf(ea, eb), 1e-7f), r = rsqrtf(hi * fmaxf(fminf(ea, eb), 1e-7f));
  return make_float2(fabsf(t) * hi * r, fabsf(e) * r);
}

// Cyclic Jacobi, five disjoint rotations at a time: A (trace 1) becomes
// diagonal, V <- V times the rotations. The angles need no more than float32 as
// long as each rotation is orthogonal to the precision of T.
template <typename T, typename T2>
__device__ __forceinline__ void jacobi(T* A, T* V, T2* cs, float2* rest, float least) {
  constexpr int N = 10;
  const int tx = threadIdx.x;
  for (int sweep = 0; sweep < 20; ++sweep) {
    float2 most = {0.0f, 0.0f};
    for (int round = 0; round < N - 1; ++round) {
      __syncthreads();
      if (tx < N / 2) {
        int a, b;
        draw(round, tx, a, b);
        const float e = static_cast<float>(A[a * N + b]);
        T2 z;
        z.x = T(1);
        z.y = T(0);
        if (fabsf(e) > least) {
          const T ea = A[a * N + a], eb = A[b * N + b];
          const float th = __fdividef(static_cast<float>(eb - ea), 2.0f * e);
          const float t = copysignf(__fdividef(1.0f, fabsf(th) + sqrtf(fmaf(th, th, 1.0f))), th);
          rotation(t, z);
          const float2 v = left(t, e, static_cast<float>(ea), static_cast<float>(eb), z);
          most.x = fmaxf(most.x, v.x);
          most.y = fmaxf(most.y, v.y);
        }
        cs[tx] = z;
      }
      __syncthreads();
      if (tx < 25) {                                 // a 2 x 2 block, from both sides
        const int k = tx / 5, j = tx % 5;
        int a, b, u, v;
        draw(round, k, a, b);
        draw(round, j, u, v);
        const T2 zk = cs[k], zj = cs[j];
        const T m00 = A[a * N + u], m01 = A[a * N + v], m10 = A[b * N + u], m11 = A[b * N + v];
        const T t00 = zk.x * m00 - zk.y * m10, t01 = zk.x * m01 - zk.y * m11;
        const T t10 = zk.y * m00 + zk.x * m10, t11 = zk.y * m01 + zk.x * m11;
        A[a * N + u] = zj.x * t00 - zj.y * t01;
        A[a * N + v] = zj.y * t00 + zj.x * t01;
        A[b * N + u] = zj.x * t10 - zj.y * t11;
        A[b * N + v] = zj.y * t10 + zj.x * t11;
      } else if (tx >= 32 && tx < 82) {              // in warps of their own: float64 issues by the warp
        int a, b;
        draw(round, (tx - 32) % 5, a, b);
        const T2 z = cs[(tx - 32) % 5];
        T* m = V + (tx - 32) / 5 * N;
        const T e = m[a], f = m[b];
        m[a] = z.x * e - z.y * f;
        m[b] = z.y * e + z.x * f;
      }
    }
    if (tx < N / 2) rest[tx] = most;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < N / 2; ++k) {
      most.x = fmaxf(most.x, rest[k].x);
      most.y = fmaxf(most.y, rest[k].y);
    }
    __syncthreads();
    if (!(most.x * most.y > LEFT)) break;
  }
  __syncthreads();
}

// One block per plane and scale. The pseudo-inverse keeps eigenvalues down to a
// millionth of the largest, of which float32 leaves one digit: Jacobi there
// first, and what it leaves of the matrix once more in float64. (Newton steps on
// the eigenvectors are quicker still, but diverge where eigenvalues lie close
// together.)
__global__ void solve_kernel(const float* __restrict__ cov, Plan p, float* __restrict__ out) {
  constexpr int N = 10, PER = SCOL / NV, FPER = SCOL / NF;
  __shared__ float2 part[NV * PER], ring[NF * FPER];
  __shared__ double A[N * N], V[N * N], S[N * N];
  __shared__ float W[N * N], U[N * N];
  __shared__ double2 cs[N / 2];
  __shared__ float2 rest[N / 2];
  const int i = blockIdx.x % (p.s - 1), plane = blockIdx.x / (p.s - 1), tx = threadIdx.x;
  const Level& l = p.l[i];
  const int n = i < p.s - 2 ? 10 : 9, nb = p.ctiles(i);
  const float* sums = cov + l.cov + plane * p.csize(i);
  float* o = out + static_cast<int64_t>(NG) * blockIdx.x;

  if (tx < NV * PER) {
    const FF t = strided_sum(sums + static_cast<int64_t>(tx % NV) * nb, tx / NV, PER, nb);
    part[tx] = make_float2(t.hi, t.lo);
  }
  if (tx < NF * FPER) {
    const FF t = strided_sum(sums + static_cast<int64_t>(NV) * nb + tx % NF * l.frames, tx / NF, FPER, l.frames);
    ring[tx] = make_float2(t.hi, t.lo);
  }
  __syncthreads();
  const int row = tx / N, col = tx % N;
  const bool on = tx < N * N;
  if (on) {
    const int a = min(row, col), b = max(row, col);
    const int k = b < 9 ? lag_index(a, b) : NLAG + a;
    FF t = {0.0f, 0.0f};
#pragma unroll
    for (int j = 0; j < PER; ++j) ff_add(t, part[j * NV + k].x, part[j * NV + k].y);
    if (b < 9)
#pragma unroll
      for (int j = 0; j < FPER; ++j) ff_add(t, -ring[j * NF + pair9(a, b)].x, -ring[j * NF + pair9(a, b)].y);
    A[tx] = t.value();
  }
  __syncthreads();
  float trace = 0.0f;                                // bounds the square of every sample of the blocks
#pragma unroll
  for (int k = 0; k < N; ++k) trace += static_cast<float>(A[k * N + k]);
  const float nsn = n * static_cast<float>(p.sn);
  // Nothing the noise would not hide: the weights only depend on y. Or so
  // much, or NaN, that the score kernel's sums overflow: no weight, no score.
  if (!(trace > 1e-10f * nsn) || !(trace < 1e36f)) {
    if (tx < NG) o[tx] = trace < 1e36f ? 0.0f : NAN;
    return;
  }
  __syncthreads();
  if (on) {
    A[tx] *= static_cast<double>(1.0f / trace);
    W[tx] = static_cast<float>(A[tx]);
    U[tx] = row == col ? 1.0f : 0.0f;
  }
  jacobi(W, U, reinterpret_cast<float2*>(cs), rest, 1e-9f);

  // V: U made orthogonal to float64, U (3 - U' U) / 2; then A <- V' A V
  if (on) {
    double t = 0.0;
    for (int k = 0; k < N; ++k) t += static_cast<double>(U[k * N + row]) * static_cast<double>(U[k * N + col]);
    S[tx] = t;
  }
  __syncthreads();
  if (on) {
    double t = 0.0;
    for (int k = 0; k < N; ++k) t += static_cast<double>(U[row * N + k]) * S[k * N + col];
    V[tx] = 1.5 * static_cast<double>(U[tx]) - 0.5 * t;
  }
  __syncthreads();
  if (on) {
    double t = 0.0;
    for (int k = 0; k < N; ++k) t += A[row * N + k] * V[k * N + col];
    S[tx] = t;
  }
  __syncthreads();
  if (on) {
    double t = 0.0;
    for (int k = 0; k < N; ++k) t += V[k * N + row] * S[k * N + col];
    A[tx] = t;
  }
  jacobi(A, V, cs, rest, 1e-14f);

  // Negative eigenvalues (rounding) are dropped and the rest rescaled to the
  // same trace; the pseudo-inverse ignores what is below n eps of the largest.
  float neg = 0.0f, pos = 0.0f, top = 0.0f;
#pragma unroll
  for (int k = 0; k < N; ++k) {
    const float v = static_cast<float>(A[k * N + k]);
    neg += fminf(v, 0.0f);
    pos += fmaxf(v, 0.0f);
    top = fmaxf(top, v);
  }
  const float scale = (1.0f + neg / pos) * trace, cut = n * EPS * top;
  const float unit = rsqrtf(scale) * rsqrtf(nsn);    // apart: their product may leave float32
  if (on) {
    // unit^2 W' W = C^+ / (n sn), for a vector whose first nine entries are 2 x
    const float v = static_cast<float>(A[row * N + row]);
    W[tx] = v > cut ? static_cast<float>(V[col * N + row]) * (col < 9 ? 0.5f : 1.0f) / sqrtf(v) : 0.0f;
  }
  if (tx < N) o[NC + tx] = fmaxf(static_cast<float>(A[tx * N + tx]), 0.0f) * scale;
  if (tx == 0) o[NC + N] = top * scale;
  for (int k = 0; k < N; ++k) {                      // W = Q R, modified Gram-Schmidt
    __syncthreads();
    if (tx < N && tx >= k) {
      float q[N], n2 = 0.0f, d = 0.0f;
#pragma unroll
      for (int r = 0; r < N; ++r) {
        q[r] = W[r * N + k];
        n2 = fmaf(q[r], q[r], n2);
        d = fmaf(q[r], W[r * N + tx], d);
      }
      const bool ok = n2 > 0.0f;
      o[tri(k, tx)] = ok ? d / sqrtf(n2) * unit : 0.0f;
      const float t = ok && tx > k ? d / n2 : 0.0f;
#pragma unroll
      for (int r = 0; r < N; ++r)
        if (tx > k) W[r * N + tx] = fmaf(-t, q[r], W[r * N + tx]);
    }
  }
}

// --------------------------------------------------------------------------
// score
// --------------------------------------------------------------------------

template <int I>
__device__ __forceinline__ void gauss_slot(float (&ring)[KW][4], const float (&h)[4], const float (&w)[6],
                                           float (&m)[4]) {
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    ring[I][q] = h[q];
    float v = w[5] * (ring[(I + 1) % KW][q] + h[q]);
#pragma unroll
    for (int j = 1; j < KW / 2; ++j)
      v = fmaf(w[5 - j], ring[(I + 1 + j) % KW][q] + ring[(I + KW - j) % KW][q], v);
    m[q] = fmaf(w[0], ring[(I + 1 + KW / 2) % KW][q], v);
  }
}
__device__ __forceinline__ void gauss_step(int i, float (&ring)[KW][4], const float (&h)[4], const float (&w)[6],
                                           float (&m)[4]) {
#define FA_SLOT(I) case I: gauss_slot<I>(ring, h, w, m); break;
  switch (i) {
    FA_SLOT(0) FA_SLOT(1) FA_SLOT(2) FA_SLOT(3) FA_SLOT(4) FA_SLOT(5)
    FA_SLOT(6) FA_SLOT(7) FA_SLOT(8) FA_SLOT(9) FA_SLOT(10)
    default: __builtin_unreachable();
  }
#undef FA_SLOT
}

// The detail band of f.y at row r, column c.
template <typename T>
__device__ __forceinline__ float y_detail(const Source<T>& f, int r, int c) {
  const int i = r >> 1, j = c >> 1;
  float h[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const float* q = f.ly + static_cast<int64_t>(coarse_index(i - 1 + k, f.hn)) * f.wn;
    const float m = q[j], t = q[coarse_index(j + 1, f.wn)];
    h[k] = c & 1 ? 4.0f * (m + t) : fmaf(6.0f, m, q[coarse_index(j - 1, f.wn)] + t);
  }
  const float up = r & 1 ? 4.0f * (h[1] + h[2]) : fmaf(6.0f, h[1], h[0] + h[2]);
  return fmaf(-1.0f / 128.0f, up, ld(f.y, r * f.sh + c));
}

// Gain and residual variance of the fit over the block centred on (r, c), where
// x dwarfs y and y = x - d has lost its digits. x: the block, times 2.
template <typename T>
__device__ __forceinline__ float2 fit_small_y(const Source<T>& f, int r, int c, const float (&x)[10]) {
  double a = 0.0, b = 0.0, aa = 0.0, bb = 0.0, ab = 0.0;
  for (int k = 0; k < 9; ++k) {
    const double u = 0.5 * x[k], v = y_detail(f, r + k / 3 - 1, c + k % 3 - 1);
    a += u;
    b += v;
    aa += u * u;
    bb += v * v;
    ab += u * v;
  }
  const double sxx = (9.0 * aa - a * a) / 81.0, syy = (9.0 * bb - b * b) / 81.0, sxy = (9.0 * ab - a * b) / 81.0;
  const double t = sxx < EPS || syy < EPS ? 0.0 : sxy / (sxx + EPS);
  return make_float2(static_cast<float>(t), syy < EPS ? 0.0f : static_cast<float>(fmax(syy - t * sxy, 0.0)));
}

// 1 / x for a normal x: one unit in the last place, no range check.
__device__ __forceinline__ float rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

// Running product of factors >= 1 as mantissa and exponent.
struct Product {
  float m;
  int e;
  __device__ __forceinline__ void mul(float v) {
    const int b = __float_as_int(v);
    e += (b >> 23) - 127;
    m *= __int_as_float((b & 0x007fffff) | 0x3f800000);
  }
  // log2f's polynomial (3e-8 absolute) without its special cases: m is in
  // [1, 2^11)
  __device__ __forceinline__ float log2() const {
    const int b = __float_as_int(m), k = (b - 0x3f3504f3) & static_cast<int>(0xff800000);
    const float f = __int_as_float(b - k) - 1.0f;
    float q = 0.0970201418f;
    q = fmaf(q, f, -0.168453932f);
    q = fmaf(q, f, 0.171688706f);
    q = fmaf(q, f, -0.179009482f);
    q = fmaf(q, f, 0.205123723f);
    q = fmaf(q, f, -0.240465328f);
    q = fmaf(q, f, 0.288571149f);
    q = fmaf(q, f, -0.360674173f);
    q = fmaf(q, f, 0.480898201f);
    q = fmaf(q, f, -0.721347511f);
    return fmaf(f, 1.44269502f, f * (f * q)) + static_cast<float>(e + (k >> 23));
  }
};

// The output position (r, c) of the 11 x 11 window goes with the information
// weight of the 3 x 3 block centred on (r + 5, c + 5): that one is complete
// four rows earlier and waits in `late`, private to the thread. A block in which
// x dwarfs y leaves LOST for its w; CAREFUL scores just those. (Both in one
// kernel cost the ordinary blocks their registers.)
template <typename T, bool FIRST, bool CAREFUL>
__global__ __launch_bounds__(SCOL, 3) void score_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp, Shape s, const float* __restrict__ lev, Plan p,
    const float* __restrict__ gsm, double* __restrict__ out) {
  constexpr int LINE = SCOL + HALO;
  __shared__ float2 stage[GR * LINE], coarse[GC * (LINE / 2 + 3)], smem[NP * 32];
  __shared__ float pst[GR * SCOL], late[4 * SCOL];
  __shared__ float4 coef[NG / 4];

  int i = FIRST ? 0 : 1;
  int64_t b = blockIdx.x;
  for (; b >= static_cast<int64_t>(p.planes) * p.blocks(i); ++i) b -= static_cast<int64_t>(p.planes) * p.blocks(i);
  const Level& l = p.l[i];
  if (CAREFUL && out[l.part + NP * b] != LOST) return;
  const int tx = threadIdx.x;
  const int x0 = static_cast<int>(b % l.cols) * SCOL;
  const int y0 = static_cast<int>(b / l.cols % l.strips) * l.tile;
  const int plane = static_cast<int>(b / p.blocks(i));
  const Source<T> f = source<T>(p, i, plane, xp, yp, s, lev);
  const bool parent = i < p.s - 2, use = x0 + tx + HALO < l.w;
  const int hp = p.l[i + 1].h, wp = p.l[i + 1].w;
  const float* band = lev + p.l[i + 1].par + static_cast<int64_t>(plane) * hp * wp;
  const Lerp pc = parent_at(min(x0 + tx + 5, l.w - 2), wp);
  const int rows = min(l.tile + HALO, l.h - y0);
  if (tx < NG / 4)
    coef[tx] = reinterpret_cast<const float4*>(gsm)[static_cast<int64_t>(NG / 4) * (plane * (p.s - 1) + i) + tx];

  float ring[KW][4];
  float last[2][3], box[2][5];                       // of the two rows before: 2 x, sums of three
#pragma unroll
  for (int k = 0; k < 3; ++k) last[0][k] = last[1][k] = 0.0f;
#pragma unroll
  for (int k = 0; k < 5; ++k) box[0][k] = box[1][k] = 0.0f;
  float sw = 0.0f, swe = 0.0f, se = 0.0f;
  bool lost = false;

  int slot = 0;
  for (int r0 = 0; r0 < rows; r0 += GR) {
    __syncthreads();
    stage_detail<HALO>(f, x0, y0 + r0, stage, coarse);
    if (parent) stage_parent(band, hp, wp, y0 + r0, pc, pst);
    __syncthreads();
    // The 66 coefficients are read again for every group: staging needs their
    // registers.
    float tri_[NG];
#pragma unroll
    for (int k = 0; k < NG / 4; ++k) {
      const float4 t = coef[k];
      tri_[4 * k] = t.x;
      tri_[4 * k + 1] = t.y;
      tri_[4 * k + 2] = t.z;
      tri_[4 * k + 3] = t.w;
    }
    const float* lam = tri_ + NC;
    const float top = tri_[NC + 10];
    const int group = min(GR, rows - r0);
    // Two rows a turn: which of `last` and `box` is the older row is then fixed
    // in the code, and nothing has to move.
    const auto step = [&](int g, auto parity) {
      constexpr int O = decltype(parity)::value;
      const int r = r0 + g;
      const float2* q = stage + g * LINE + tx;

      float h[4], m[4];
      {
        const float2 c = q[5];
        const float a = p.tap[0] * c.x, e = p.tap[0] * c.y;
        h[0] = a;
        h[1] = e;
        h[2] = a * c.x;
        h[3] = e * c.y;
#pragma unroll
        for (int d = 1; d <= 5; ++d) {
          const float2 lt = q[5 - d], rt = q[5 + d];
          h[0] = fmaf(p.tap[d], lt.x + rt.x, h[0]);
          h[1] = fmaf(p.tap[d], lt.y + rt.y, h[1]);
          h[2] = fmaf(p.tap[d], fmaf(lt.x, lt.x, rt.x * rt.x), h[2]);
          h[3] = fmaf(p.tap[d], fmaf(lt.y, lt.y, rt.y * rt.y), h[3]);
        }
      }
      gauss_step(slot, ring, h, p.tap, m);
      slot = slot + 1 == KW ? 0 : slot + 1;

      float* delay = late + (r & 3) * SCOL + tx;
      const float w = *delay;
      if (r >= 4 && r < l.tile + 6) {                // rows of this tile's 3 x 3 blocks
        const float2 qa = q[4], qb = q[5], qc = q[6];
        const float xa = qa.x + qa.y, xb = qb.x + qb.y, xc = qc.x + qc.y;      // 2 x
        const float n0 = xa + xb + xc, n1 = qa.y + qb.y + qc.y;
        const float n2 = fmaf(xa, xa, fmaf(xb, xb, xc * xc));
        const float n3 = fmaf(qa.y, qa.y, fmaf(qb.y, qb.y, qc.y * qc.y));
        const float n4 = fmaf(xa, qa.y, fmaf(xb, qb.y, xc * qc.y));
        const float s0 = box[0][0] + box[1][0] + n0, s1 = box[0][1] + box[1][1] + n1;
        const float s2 = box[0][2] + box[1][2] + n2, s3 = box[0][3] + box[1][3] + n3;
        const float s4 = box[0][4] + box[1][4] + n4;
        const float v[10] = {last[O][0], last[O][1], last[O][2], last[1 - O][0], last[1 - O][1], last[1 - O][2],
                             xa, xb, xc, parent ? pst[g * SCOL + tx] : 0.0f};
        box[O][0] = n0;
        box[O][1] = n1;
        box[O][2] = n2;
        box[O][3] = n3;
        box[O][4] = n4;
        last[O][0] = xa;
        last[O][1] = xb;
        last[O][2] = xc;
        if (r >= 6) {
          float ss = 0.0f;
          int k = 0;
#pragma unroll
          for (int a = 0; a < 10; ++a) {
            float t = 0.0f;
#pragma unroll
            for (int c = a; c < 10; ++c, ++k) t = fmaf(tri_[k], v[c], t);
            ss = fmaf(t, t, ss);
          }
          // y = g x + noise of variance vv, fitted over the block
          const float sxx = fmaxf(fmaf(9.0f, s2, -s0 * s0) * (1.0f / 324.0f), 0.0f);
          const float sdd = fmaf(9.0f, s3, -s1 * s1) * (1.0f / 81.0f);
          const float sxd = fmaf(9.0f, s4, -s0 * s1) * (1.0f / 162.0f);
          const float syy = fmaxf(fmaf(-2.0f, sxd, sxx + sdd), 0.0f);
          const float u = sxd + EPS, t = u * rcp(sxx + EPS);
          const bool no_x = sxx < EPS, no_y = syy < EPS;
          float gain = no_x || no_y ? 0.0f : 1.0f - t;
          const float res = no_y ? 0.0f : no_x ? syy : fmaxf(fmaf(-t, u, sdd + EPS), 0.0f);
          float P = fmaf(res, p.isn, 1.0f);
          const bool bad = use && sdd * p.isn > p.lost_at * P;
          if (!CAREFUL) {
            lost |= bad;
          } else if (bad) {
            const float2 fit = fit_small_y(f, y0 + r - 1, x0 + tx + 5, v);
            gain = fit.x;
            P = fmaf(fit.y, p.isn, 1.0f);
          }
          const float Q = fmaf(gain, gain, P) * ss;
          // sum over k of log2(P + Q lam[k]), two or three factors at a time
          // unless their product could overflow
          Product z = {1.0f, 0};
          float info;
          if (fmaf(Q, top, P) < 0x1p42f) {
            z.mul(fmaf(Q, lam[0], P) * fmaf(Q, lam[1], P) * fmaf(Q, lam[2], P));
            z.mul(fmaf(Q, lam[3], P) * fmaf(Q, lam[4], P) * fmaf(Q, lam[5], P));
            z.mul(fmaf(Q, lam[6], P) * fmaf(Q, lam[7], P));
            z.mul(fmaf(Q, lam[8], P) * (parent ? fmaf(Q, lam[9], P) : 1.0f));
            info = z.log2();
          } else {                                   // Q lam is of second order in the variances
            const float ps = P * 0x1p-64f, qs = Q * 0x1p-64f;
#pragma unroll
            for (int a = 0; a < 9; ++a) z.mul(fmaf(qs, lam[a], ps));
            z.mul(parent ? fmaf(qs, lam[9], ps) : 0x1p-64f);
            z.e += 640;
            info = fmaf(qs, top, ps) <= FLT_MAX ? z.log2() : NAN;
          }
          *delay = info < EPS ? 0.0f : info;
        }
      }
      if (r >= HALO && use) {
        const float su = fmaf(-m[0], m[0], m[2]), sd = fmaf(-m[1], m[1], m[3]);
        const float e = 2.0f * sd * rcp(su + sd + p.c2);               // 1 - cs
        se += e;
        sw += w;
        swe = fmaf(w, e, swe);
      }
    };
    for (int g = 0; g < group; g += 2) {
      step(g, std::integral_constant<int, 0>());
      if (g + 1 < group) step(g + 1, std::integral_constant<int, 1>());
    }
  }

  lost = __syncthreads_or(lost);
  FF acc[NP] = {{sw, 0.0f}, {swe, 0.0f}, {se, 0.0f}};
  double sum[NP];
  block_sum_ff(acc, smem, sum);
  if (tx == 0) {
    double* o = out + l.part + NP * b;
#pragma unroll
    for (int k = 0; k < NP; ++k) o[k] = k == 0 && lost ? LOST : sum[k];
  }
}

// SSIM of the last low-pass level, whose values reach 2^(s-1) times the data
// range: moments about each window's centre pixel. Tiny, so not separable.
// Images without anything in common come close to 0 here and the exponent then
// magnifies the error, so a small ssim is summed for what it is.
__global__ __launch_bounds__(SCOL) void coarse_kernel(const float* __restrict__ lev, Plan p, double* __restrict__ out) {
  __shared__ float2 smem[NP * 32];
  const Level& l = p.l[p.s - 1];
  const int nb = p.blocks(p.s - 1), plane = blockIdx.x / nb, tx = threadIdx.x;
  const int wo = l.w - HALO, npx = (l.h - HALO) * wo;
  const int64_t pl = static_cast<int64_t>(l.h) * l.w;
  const float* x = lev + l.lo + plane * pl;
  const float* y = x + p.planes * pl;
  const float c1 = static_cast<float>(p.c1), c2 = static_cast<float>(p.c2d);
  FF se = {0.0f, 0.0f};
  for (int at = (blockIdx.x % nb) * SCOL + tx; at < npx; at += nb * SCOL) {
    const int64_t o = static_cast<int64_t>(at / wo) * l.w + at % wo;
    const float x0 = x[o + int64_t{5} * l.w + 5], y0 = y[o + int64_t{5} * l.w + 5];
    float ma = 0.0f, mb = 0.0f, md = 0.0f, saa = 0.0f, sbb = 0.0f, sdd = 0.0f, sab = 0.0f;
    const float d0 = x0 - y0;
    for (int r = 0; r < KW; ++r) {
      float a[KW], c[KW];
#pragma unroll
      for (int j = 0; j < KW; ++j) {
        a[j] = x[o + static_cast<int64_t>(r) * l.w + j];
        c[j] = y[o + static_cast<int64_t>(r) * l.w + j];
      }
      float ha = 0.0f, hb = 0.0f, hd = 0.0f, haa = 0.0f, hbb = 0.0f, hdd = 0.0f, hab = 0.0f;
#pragma unroll
      for (int j = 0; j < KW; ++j) {
        const float w = p.tap[j < 5 ? 5 - j : j - 5];
        const float u = a[j] - x0, v = c[j] - y0, d = (a[j] - c[j]) - d0;
        ha = fmaf(w, u, ha);
        hb = fmaf(w, v, hb);
        hd = fmaf(w, d, hd);
        haa = fmaf(w * u, u, haa);
        hbb = fmaf(w * v, v, hbb);
        hdd = fmaf(w * d, d, hdd);
        hab = fmaf(w * u, v, hab);
      }
      const float w = p.tap[r < 5 ? 5 - r : r - 5];
      ma = fmaf(w, ha, ma);
      mb = fmaf(w, hb, mb);
      md = fmaf(w, hd, md);
      saa = fmaf(w, haa, saa);
      sbb = fmaf(w, hbb, sbb);
      sdd = fmaf(w, hdd, sdd);
      sab = fmaf(w, hab, sab);
    }
    const float va = fmaf(-ma, ma, saa), vb = fmaf(-mb, mb, sbb), vd = fmaf(-md, md, sdd);
    const float mx = ma + x0, my = mb + y0, dm = md + d0;
    const float dl = mx * mx + my * my + c1, dc = va + vb + c2;
    const float el = dm * dm / dl, ec = vd / dc, e = fmaf(-el, ec, el + ec);     // 1 - (1 - el)(1 - ec)
    if (e > 0.5f) {
      const float cov = fmaf(-ma, mb, sab);
      se.add(1.0f);
      se.add(-(fmaf(2.0f * mx, my, c1) / dl) * (fmaf(2.0f, cov, c2) / dc));
    } else {
      se.add(e);
    }
  }
  FF acc[NP] = {{0.0f, 0.0f}, {0.0f, 0.0f}, se};
  double sum[NP];
  block_sum_ff(acc, smem, sum);
  if (tx == 0)
    for (int k = 0; k < NP; ++k) out[l.part + static_cast<int64_t>(NP) * blockIdx.x + k] = sum[k];
}

// 256 threads: four channels at a time, eight threads to a scale.
__global__ void combine_kernel(const double* __restrict__ part, Plan p, double* __restrict__ out) {
  __shared__ double term[4 * MAX_SCALES];
  const int tx = threadIdx.x, ch = tx >> 6, i = (tx >> 3) & 7, sub = tx & 7;
  double total = 0.0;
  for (int c0 = 0; c0 < p.c; c0 += 4) {
    const bool on = i < p.s && c0 + ch < p.c;
    double v[NP] = {0.0, 0.0, 0.0};
    if (on) {
      const int nb = p.blocks(i);
      const double* q = part + p.l[i].part + static_cast<int64_t>(NP) * nb * (blockIdx.x * p.c + c0 + ch);
      for (int b = sub; b < nb; b += 32) {
        double t[4][NP];                             // four loads under way at a time
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
          for (int k = 0; k < NP; ++k) t[j][k] = b + 8 * j < nb ? q[NP * (b + 8 * j) + k] : 0.0;
#pragma unroll
        for (int k = 0; k < NP; ++k) v[k] += (t[0][k] + t[1][k]) + (t[2][k] + t[3][k]);
      }
    }
#pragma unroll
    for (int k = 0; k < NP; ++k)
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) v[k] += __shfl_xor_sync(0xffffffffu, v[k], off);
    __syncthreads();
    if (sub == 0) {
      double t = 1.0;
      if (on) {
        const double npx = static_cast<double>(p.l[i].h - HALO) * (p.l[i].w - HALO);
        t = v[0] == 0.0 ? 1.0 - v[2] / npx : 1.0 - v[1] / v[0];
        t = t <= 0.0 ? pow(0.0, p.weight[i]) : exp(p.weight[i] * log(t));
      }
      term[tx >> 3] = t;
    }
    __syncthreads();
    if (tx == 0)
      for (int c = 0; c < 4 && c0 + c < p.c; ++c) {
        double t = 1.0;
        for (int k = 0; k < p.s; ++k) t *= term[8 * c + k];
        total += t;
      }
  }
  if (tx == 0) out[blockIdx.x] = total / p.c;
}

template <bool CAREFUL>
int launch_score(const void* x, const void* y, int dtype, const int64_t (&blocks)[2], const Shape& s, const float* lev,
                 const Plan& p, const float* gsm, double* part, cudaStream_t st) {
  FA_IQA_DISPATCH(dtype, {
    score_kernel<scalar_t, true, CAREFUL><<<static_cast<unsigned>(blocks[0]), SCOL, 0, st>>>(
        static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), s, lev, p, gsm, part);
  })
  if (blocks[1])
    score_kernel<float, false, CAREFUL><<<static_cast<unsigned>(blocks[1]), SCOL, 0, st>>>(nullptr, nullptr, s, lev, p,
                                                                                          gsm, part);
  return FA_OK;
}

// Rows per tile, `halo` less than a multiple of GR: tall tiles waste less on the
// halo and on what a block costs besides its rows (`fixed`, in groups), short
// ones fill the device.
int tile_rows(int h, int cols, int planes, int halo, double fixed) {
  int best = 0;
  double least = 0.0;
  for (int g = halo / GR + 1; g <= 16; ++g) {
    const double blocks = static_cast<double>(planes) * cols * div_up(h, g * GR - halo);
    const double cost = (g + fixed) * (blocks > 240.0 ? blocks / 240.0 + 0.75 : 1.0);
    if (!best || cost < least) { best = g; least = cost; }
  }
  return best * GR - halo;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// c1, c2, sn: SSIM constants and noise variance in the input's units squared.
// weights: num_scales host doubles. out: N device doubles. work == null: only
// report the scratch size.
FA_API int fa_iqa_cuda_iw_ssim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                               int64_t sn_, int64_t sc, int64_t sh, double sigma, double c1, double c2,
                               double sn, int num_scales, const double* weights, double* out,
                               void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (num_scales < 2 || num_scales > MAX_SCALES || N < 1 || C < 1 || static_cast<int64_t>(N) * C > 65535 ||
      sh > MAX_PITCH || W > MAX_PITCH)
    return FA_E_SHAPE;
  Plan p{};
  p.s = num_scales;
  p.n = N;
  p.c = C;
  p.planes = N * C;
  int64_t nf = 0, nd = 0, nc = 0, blocks[2] = {}, cblocks[2] = {}, pblocks = 0;
  constexpr int PTILE = 4 * GR;
  for (int i = 0, h = H, w = W; i < p.s; ++i, h = (h + 1) / 2, w = (w + 1) / 2) {
    if (h < KW || w < KW) return FA_E_SHAPE;
    Level& l = p.l[i];
    l.h = h;
    l.w = w;
    const int64_t size = static_cast<int64_t>(p.planes) * h * w;
    if (i) { l.lo = nf; nf += 2 * size; }
    if (i && i < p.s - 1) {
      l.par = nf;
      nf += size;
      pblocks += static_cast<int64_t>(p.planes) * div_up(w, SCOL) * div_up(h, PTILE);
    }
    l.part = nd;
    if (i < p.s - 1) {
      l.cols = div_up(w - HALO, SCOL);
      l.tile = tile_rows(h - HALO, l.cols, p.planes, HALO, 0.5);
      l.strips = div_up(h - HALO, l.tile);
      l.ccols = div_up(w, SCOL);
      l.ctile = tile_rows(h, l.ccols, p.planes, 2, 1.0);
      l.cstrips = div_up(h, l.ctile);
      l.frames = div_up(4 * (w + h), 4 * SCOL);
      l.cov = nc;
      nc += p.planes * p.csize(i);
      blocks[i > 0] += static_cast<int64_t>(p.planes) * p.blocks(i);
      cblocks[i > 0] += p.cblocks(i);
    } else {
      l.cols = min(div_up((h - HALO) * (w - HALO), SCOL), 512);
      l.strips = 1;
    }
    nd += static_cast<int64_t>(NP) * p.planes * p.blocks(i);
  }
  nc = (nc + 3) & ~int64_t{3};
  const int64_t ng = static_cast<int64_t>(NG) * p.planes * (p.s - 1);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = nd * 8 + (ng + nc + nf) * 4 + 8;
    return FA_OK;
  }
  if (!x || !y || !weights || !out) return FA_E_ARG;
  for (int i = 0; i < p.s; ++i) p.weight[i] = weights[i];
  double g[KW / 2 + 1], sum = 0.0;
  for (int d = 0; d <= KW / 2; ++d) {
    g[d] = std::exp(-static_cast<double>(d * d) / (2.0 * sigma * sigma));
    sum += d ? 2.0 * g[d] : g[d];
  }
  for (int d = 0; d <= KW / 2; ++d) p.tap[d] = static_cast<float>(g[d] / sum);
  p.c1 = c1;
  p.c2d = c2;
  p.c2 = static_cast<float>(2.0 * c2);
  p.sn = sn;
  p.isn = static_cast<float>(1.0 / sn);
  // uint8 samples cannot get there with the default noise variance and data range
  const bool may_lose = dtype != FA_U8 || sn < 0.25;
  p.lost_at = may_lose ? 4e4f : FLT_MAX;

  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  double* part = static_cast<double*>(work);
  float* gsm = reinterpret_cast<float*>(part + nd + (nd & 1));       // read as float4
  float* cov = gsm + ng;
  float* lev = cov + nc;
  const Shape s{N, C, H, W, sn_, sc, sh};
  const unsigned planes = static_cast<unsigned>(p.planes);

  for (int i = 0; i + 1 < p.s; ++i) {
    const Level& l = p.l[i];
    const Level& m = p.l[i + 1];
    float* ox = lev + m.lo;
    float* oy = ox + static_cast<int64_t>(planes) * m.h * m.w;
    int tile = 54;                                   // 2 * 54 + 3 = 111 of 112 staged rows
    while (tile > 14 && static_cast<int64_t>(planes) * div_up(m.w, SCOL / 2) * div_up(m.h, tile) < 240) tile -= 8;
    const dim3 grid(div_up(m.w, SCOL / 2), div_up(m.h, tile), planes);
    if (i == 0) {
      FA_IQA_DISPATCH(dtype, {
        reduce_kernel<scalar_t><<<grid, SCOL, 0, st>>>(static_cast<const scalar_t*>(x),
                                                      static_cast<const scalar_t*>(y), s, tile, ox, oy);
      })
    } else {
      const int64_t pl = static_cast<int64_t>(l.h) * l.w;
      const Shape t{N, C, l.h, l.w, C * pl, pl, l.w};
      const float* f = lev + l.lo;
      reduce_kernel<float><<<grid, SCOL, 0, st>>>(f, f + planes * pl, t, tile, ox, oy);
    }
    FA_LAUNCH_CHECK();
  }
  if (pblocks) parent_kernel<<<static_cast<unsigned>(pblocks), SCOL, 0, st>>>(lev, p, PTILE);
  FA_LAUNCH_CHECK();
  FA_IQA_DISPATCH(dtype, {
    cov_kernel<scalar_t, true><<<static_cast<unsigned>(cblocks[0]), SCOL, 0, st>>>(
        static_cast<const scalar_t*>(x), s, lev, p, cov);
  })
  if (cblocks[1])
    cov_kernel<float, false><<<static_cast<unsigned>(cblocks[1]), SCOL, 0, st>>>(nullptr, s, lev, p, cov);
  FA_LAUNCH_CHECK();
  solve_kernel<<<planes * (p.s - 1), SCOL, 0, st>>>(cov, p, gsm);
  FA_LAUNCH_CHECK();
  int rc = launch_score<false>(x, y, dtype, blocks, s, lev, p, gsm, part, st);
  if (rc == FA_OK && may_lose) rc = launch_score<true>(x, y, dtype, blocks, s, lev, p, gsm, part, st);
  if (rc != FA_OK) return rc;
  coarse_kernel<<<planes * p.blocks(p.s - 1), SCOL, 0, st>>>(lev, p, part);
  FA_LAUNCH_CHECK();
  combine_kernel<<<N, 256, 0, st>>>(part, p, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
