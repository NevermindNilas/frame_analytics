// SR-SIM / SR-SIMc on CUDA: two launches.
//
//   front    colour transform and decimation straight from the input
//   then, one step after the other within a launch (see draw_ticket):
//   rows     quarter-size bicubic samples of the luma, two rows per block, and
//            their half spectrum
//   columns  a strip of two frequency columns and their mirror images: forward
//            FFT, log amplitude minus its 3 x 3 mean, inverse FFT
//   lines    inverse FFT of two rows, squared magnitude, horizontal blur
//   blur     vertical blur and the extrema of the saliency map
//   pool     gradients and chroma while the saliency is still under way, then
//            its bicubic resize to the decimated size, similarity, weighted sums
//
// The 3 x 3 mean repeats the spectrum's edges instead of wrapping around, so
// next to them it is not symmetric: the inverse transform is a complex one.
//
// log(1e-8 + |X|) of a coefficient that is zero sees rounding noise instead.
// Pictures have none, but exact patterns (a rectangle, a ramp, bars) consist of
// them. The columns step finds out: an image with coefficients down at the noise
// of float32 is suspect, and the blocks of its lines step first make its
// spectrum again, in float64 and straight from the input. For all other images
// that is one flag to read.

#include "spectral_cuda.h"

#include <algorithm>
#include <cmath>

namespace fa {
namespace iqa {
namespace {

constexpr int WIN = 10, WPAD = WIN / 2;      // even: the blurred map is one larger
constexpr float LOG_EPS = 1e-8f, C1 = 0.40f;

struct Dims {
  int h, w;                  // decimated luma
  int hs, ws, hw;            // saliency size, ws / 2 + 1
  int cubic;
  float ih, iw, ihs, iws;    // 1 / (2 h) and so on, see resize_taps
  __host__ __device__ __forceinline__ int64_t px() const { return static_cast<int64_t>(h) * w; }
};

struct Taps {
  int i;                     // samples i - 1 ... i + 2, to be clamped
  float w[4];
};

// Output d of a resize from `in` to `out` samples (corners not aligned). The
// position num / den is an integer ratio; rden = 1 / den may be a little off.
__device__ __forceinline__ Taps resize_taps(int d, int in, int out, float rden, bool cubic) {
  Taps r;
  const int den = 2 * out, num = (2 * d + 1) * in - out;
  r.i = static_cast<int>(floorf(static_cast<float>(num) * rden));
  int rest = num - r.i * den;
  if (rest < 0) { rest += den; --r.i; }
  if (rest >= den) { rest -= den; ++r.i; }
  const float t = static_cast<float>(rest) * rden, u = 1.0f - t;
  if (cubic) {
    constexpr float A = -0.75f;
    r.w[0] = A * t * u * u;
    r.w[1] = ((A + 2.0f) * t - (A + 3.0f)) * t * t + 1.0f;
    r.w[2] = ((A + 2.0f) * u - (A + 3.0f)) * u * u + 1.0f;
    r.w[3] = A * u * t * t;
  } else {
    r.w[0] = r.w[3] = 0.0f;
    r.w[1] = u;
    r.w[2] = t;
  }
  return r;
}

// The same in float64, a weight at a time: an array of them would live in local
// memory, and that slows the launch of the whole kernel down.
struct WideTaps {
  int i;
  double t;
  bool cubic;
  __device__ __forceinline__ WideTaps(int d, int in, int out, double rden, bool cubic) : cubic(cubic) {
    const int den = 2 * out, num = (2 * d + 1) * in - out;
    i = (num + den) / den - 1;               // floor: num > -den
    t = (num - i * den) * rden;
  }
  __device__ __forceinline__ double weight(int k) const {
    const double v = k == 0 || k == 1 ? t : 1.0 - t, A = -0.75;      // distance to sample 0 or 1
    if (k == 0 || k == 3) return cubic ? A * (1.0 - v) * (1.0 - v) * v : 0.0;
    return cubic ? ((A + 2.0) * v - (A + 3.0)) * v * v + 1.0 : 1.0 - v;
  }
};

__device__ __forceinline__ int clampi(int i, int n) { return min(max(i, 0), n - 1); }

// --------------------------------------------------------------------------
// rows
// --------------------------------------------------------------------------

template <class FFT>
__device__ __forceinline__ void rows_task(int im, int task, const float* __restrict__ planes, int P,
                                          const Dims& d, const FftPlan& pw,
                                          const float2* __restrict__ tw, float2* __restrict__ spec,
                                          float* __restrict__ level, unsigned int* __restrict__ peak,
                                          float2* smem) {
  const int y0 = 2 * task, ws = d.ws, tid = threadIdx.x;
  const float* p = planes + static_cast<int64_t>(im) * P * d.px();
  float near[5], ref = 0.0f, most = 0.0f;
  level_samples(p, d.h, d.w, near);
  float* in = reinterpret_cast<float*>(smem);           // rows y0 and y0 + 1 as re and im
  float2 *S = smem + ws, *S2 = S + ws;
  for (int e = tid; e < 2 * ws; e += blockDim.x) {
    const int y = min(y0 + (e & 1), d.hs - 1);
    const Taps ty = resize_taps(y, d.h, d.hs, d.ihs, d.cubic), tx = resize_taps(e >> 1, d.w, d.ws, d.iws, d.cubic);
    float a[4][4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float* row = p + static_cast<int64_t>(clampi(ty.i - 1 + j, d.h)) * d.w;
#pragma unroll
      for (int i = 0; i < 4; ++i) a[j][i] = row[clampi(tx.i - 1 + i, d.w)];
    }
    // Kept from moving up: it would wait for its samples before the others are
    // on their way.
#pragma unroll
    for (int i = 0; i < 5; ++i) asm volatile("" : "+f"(near[i]));
    ref = median5(near);
    float v = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float r = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) r = fmaf(tx.w[i], a[j][i] - ref, r);
      v = fmaf(ty.w[j], r, v);
    }
    in[e] = y0 + (e & 1) < d.hs ? v : 0.0f;
    most = fmaxf(most, fabsf(v));
  }
  if (tid == 0 && y0 == 0) level[im] = ref;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) most = fmaxf(most, __shfl_down_sync(0xffffffffu, most, off));
  if ((tid & 31) == 0) atomicMax(peak + im, __float_as_uint(most));
  __syncthreads();
  FFT::template run<false, 1>(pw, tw, S, S2, [&](int, int i) { return smem[i]; }, KeepInShared{});
  float2* out = spec + static_cast<int64_t>(im) * d.hw * d.hs;
  for (int fx = tid; fx < d.hw; fx += blockDim.x) {
    const float2 a = S[fx], b = S[fx ? ws - fx : 0];
    out[static_cast<int64_t>(fx) * d.hs + y0] = {0.5f * (a.x + b.x), 0.5f * (a.y - b.y)};
    if (y0 + 1 < d.hs) out[static_cast<int64_t>(fx) * d.hs + y0 + 1] = {0.5f * (a.y + b.y), 0.5f * (b.x - a.x)};
  }
}

// --------------------------------------------------------------------------
// columns
// --------------------------------------------------------------------------

// v scaled to where its squares neither vanish nor overflow, and by what
__device__ __forceinline__ float in_range(float2& v) {
  const float m = fmaxf(fabsf(v.x), fabsf(v.y)), s = m < 1e-15f ? 1e30f : m > 1e18f ? 1e-20f : 1.0f;
  v = s * v;
  return s;
}

// The rounding error of a float32 coefficient is some 2^-24 sqrt(hs ws) peak,
// peak the largest sample. An image is suspect if any coefficient is below NOISE
// of that (a single one spoils the 3 x 3 means around it), or a quarter of a
// block's are below 16 NOISE. Those of pictures are not, blurred ones included.
constexpr float NOISE = 256.0f / (1 << 24);

// READY: spec holds the coefficients, not the half-way result of the rows
template <class FFT, bool READY>
__device__ __forceinline__ void columns_task(int im, int task, const float2* __restrict__ spec,
                                             const float* __restrict__ level, const unsigned int* __restrict__ peak,
                                             int* __restrict__ suspect, const Dims& d,
                                             const FftPlan& ph, const float2* __restrict__ tw, int cells,
                                             float2* __restrict__ Q, float2* smem) {
  constexpr int L = 4;
  const int hs = d.hs, ws = d.ws, fx0 = 2 * task, tid = threadIdx.x;
  float2 *S = smem, *S2 = S + static_cast<int64_t>(L) * hs, *V = S + static_cast<int64_t>(L) * cells;
  float* la = reinterpret_cast<float*>(V + static_cast<int64_t>(L) * hs);
  const float2* src = spec + static_cast<int64_t>(im) * d.hw * hs;
  const float near = level[im], area = static_cast<float>(hs) * static_cast<float>(ws);
  const float noise = NOISE * fast_sqrt(area) * __uint_as_float(peak[im]);
  // lines: columns fx0 - 1 ... fx0 + 2
  const auto load = [&](int l, int i) {
    const int c = fx0 - 1 + l;
    return c >= 0 && c < d.hw ? src[static_cast<int64_t>(c) * hs + i] : float2{0.0f, 0.0f};
  };
  if constexpr (READY) {
    for (int e = tid; e < L * hs; e += blockDim.x) S[e] = load(e % L, e / L);
    __syncthreads();
  } else {
    FFT::template run<false, L>(ph, tw, S, S2, load, KeepInShared{});
  }
  bool tiny = false, small = false;
  for (int e = tid; e < L * hs; e += blockDim.x) {
    if (e == 1 && fx0 == 0 && !READY) S[e].x += near * area;
    float2 v = S[e];
    const float s = in_range(v), a = fast_sqrt(v.x * v.x + v.y * v.y) / s;
    la[e] = logf(a + LOG_EPS);
    const int l = e % L;
    if (l == 1 || (l == 2 && fx0 + 1 < d.hw)) {
      tiny |= a < noise;
      small |= a < 16.0f * noise;
    }
  }
  const int found = __syncthreads_count(small);
  if (!READY && (tiny || (tid == 0 && 4 * found >= min(2 * hs, static_cast<int>(blockDim.x))))) suspect[im] = 1;
  // log amplitude at (ky, kx) of the full spectrum, its edges repeated
  const auto at = [&](int ky, int kx) {
    ky = clampi(ky, hs);
    kx = clampi(kx, ws);
    if (kx >= d.hw) {
      kx = ws - kx;
      ky = ky ? hs - ky : 0;
    }
    return la[ky * L + kx - (fx0 - 1)];
  };
  const float scale = 1.0f / area;
  // lines: fx0, fx0 + 1 and their mirror images
  const auto column = [&](int l) {
    const int fx = fx0 + (l & 1);
    if (fx >= d.hw) return -1;
    if (l < 2) return fx;
    return fx == 0 || 2 * fx == ws ? -1 : ws - fx;
  };
  for (int e = tid; e < L * hs; e += blockDim.x) {
    const int l = e % L, ky = e / L, kx = column(l);
    float2 v = {0.0f, 0.0f};
    if (kx >= 0) {
      float s = 0.0f;
#pragma unroll
      for (int j = -1; j <= 1; ++j)
#pragma unroll
        for (int i = -1; i <= 1; ++i) s += at(ky + j, kx + i);
      const bool mirror = l >= 2;
      v = S[(mirror && ky ? hs - ky : ky) * L + (l & 1) + 1];
      if (mirror) v.y = -v.y;
      const float to = in_range(v), a = fast_sqrt(v.x * v.x + v.y * v.y);
      // exp(log(|v| + eps) - mean) v / |v|, where zero counts as (1, 0)
      if (a == 0.0f) v = {expf(-s * (1.0f / 9.0f)) * LOG_EPS * scale, 0.0f};
      else v = (expf(-s * (1.0f / 9.0f)) * scale * ((a / to + LOG_EPS) / a)) * v;
    }
    V[e] = v;
  }
  __syncthreads();
  float2* out = Q + static_cast<int64_t>(im) * hs * ws;
  FFT::template run<true, L>(ph, tw, S, S2, [&](int l, int i) { return V[i * L + l]; },
                             [&](int l, int i, float2 v) {
                               const int kx = column(l);
                               if (kx >= 0) out[static_cast<int64_t>(i) * ws + kx] = v;
                             });
}

// --------------------------------------------------------------------------
// lines, blur
// --------------------------------------------------------------------------

template <class FFT>
__device__ __forceinline__ void lines_task(int im, int task, const float2* __restrict__ Q,
                                           const Dims& d, const FftPlan& pw,
                                           const float2* __restrict__ tw, const float* win,
                                           float* __restrict__ rows, float2* smem) {
  constexpr int L = 2;
  const int ws = d.ws, y0 = L * task, tid = threadIdx.x;
  float2 *S = smem, *S2 = S + L * ws;
  const float2* src = Q + (static_cast<int64_t>(im) * d.hs + y0) * ws;
  FFT::template run<true, L>(pw, tw, S, S2, [&](int l, int i) {
    return y0 + l < d.hs ? src[l * ws + i] : float2{0.0f, 0.0f};
  }, KeepInShared{});
  for (int e = tid; e < L * ws; e += blockDim.x) S[e].x = S[e].x * S[e].x + S[e].y * S[e].y;
  __syncthreads();
  for (int e = tid; e < L * (ws + 1); e += blockDim.x) {
    const int l = e % L, x = e / L;
    if (y0 + l >= d.hs) continue;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < WIN; ++k) s = fmaf(win[k], S[clampi(x + k - WPAD, ws) * L + l].x, s);
    rows[(static_cast<int64_t>(im) * d.hs + y0 + l) * (ws + 1) + x] = s;
  }
}

constexpr int BLUR_W = 32, BLUR_H = 8;

__device__ __forceinline__ void blur_task(int im, int task, const float* __restrict__ rows,
                                          const Dims& d, const float* win, float* __restrict__ sal,
                                          unsigned int* __restrict__ extrema, unsigned int* smem) {
  const int w1 = d.ws + 1, across = (d.ws + BLUR_W) / BLUR_W, tid = threadIdx.x;
  const int y = task / across * BLUR_H + tid / BLUR_W, x = task % across * BLUR_W + tid % BLUR_W;
  Extrema ext[1];
  if (y <= d.hs && x < w1) {
    const float* src = rows + static_cast<int64_t>(im) * d.hs * w1 + x;
    float v[WIN], s = 0.0f;
#pragma unroll
    for (int k = 0; k < WIN; ++k) v[k] = src[static_cast<int64_t>(clampi(y + k - WPAD, d.hs)) * w1];
#pragma unroll
    for (int k = 0; k < WIN; ++k) s = fmaf(win[k], v[k], s);
    sal[(static_cast<int64_t>(im) * (d.hs + 1) + y) * w1 + x] = s;
    ext[0].add(s);
  }
  publish_extrema(ext, smem, extrema + 2 * im);
}

// --------------------------------------------------------------------------
// pool
// --------------------------------------------------------------------------

// All blocks of the usual sizes fit on the device at once, so they fetch what
// the front made before the saliency is there.
constexpr int BW = 32, BH = 16, SW = BW + 2, SH = BH + 2;
constexpr int THREADS = 256, ROUNDS = BW * BH / THREADS;
constexpr int MH = 10, MW = 14;              // saliency samples under a tile, see patch_fits

struct PoolShared {
  float ys[2 * SH * SW];
  float patch[2 * MH * MW];                  // saliency
  float mid[2][MH * BW];                     // its rows resized along x
  float2 sums[2 * 32];
  int flag;
};

// Do `held` samples of a map of m reach under any `tile` of its resize to n?
__host__ inline bool patch_fits(int held, int tile, int m, int n) {
  return static_cast<int64_t>((n < tile ? n : tile) - 1) * m <= static_cast<int64_t>(held - 5) * n;
}

// step, steps: counter of the last saliency step and its tasks
template <int P>
__device__ __forceinline__ void pool_task(int n, int task, int tasks, const float* __restrict__ planes,
                                          const float* sal,
                                          const unsigned int* extrema, const Dims& d,
                                          float c2, float c3, float lambda, volatile float* partial,
                                          int* counter, double* __restrict__ out, const int* step, int steps,
                                          PoolShared& sm) {
  const int tid = threadIdx.x, h1 = d.hs + 1, w1 = d.ws + 1, across = (d.w + BW - 1) / BW;
  const int x0 = task % across * BW, y0 = task / across * BH;
  const int64_t px = d.px();
  const float* pl = planes + INT64_C(2) * n * P * px;
  const int m0 = resize_taps(y0, h1, d.h, d.ih, d.cubic).i - 1;    // first row and column of the patch
  const int l0 = resize_taps(x0, w1, d.w, d.iw, d.cubic).i - 1;

  constexpr int HALO = (2 * SH * SW + THREADS - 1) / THREADS, CELLS = MH * MW;
  constexpr int PATCH = (2 * CELLS + THREADS - 1) / THREADS;
  float v[HALO], u[PATCH], c[ROUNDS][4], local[ROUNDS], mn[2], inv[2];
#pragma unroll
  for (int j = 0; j < HALO; ++j) {           // luma, edges repeated
    const int e = tid + j * THREADS, side = e >= SH * SW, i = e - side * SH * SW;
    const int gy = clampi(y0 + i / SW - 1, d.h), gx = clampi(x0 + i % SW - 1, d.w);
    v[j] = i < SH * SW ? pl[side * P * px + static_cast<int64_t>(gy) * d.w + gx] : 0.0f;
  }
  if (P == 3)
#pragma unroll
    for (int j = 0; j < ROUNDS; ++j) {
      const int gy = min(y0 + tid / BW + j * (THREADS / BW), d.h - 1), gx = min(x0 + tid % BW, d.w - 1);
      const float* q = pl + static_cast<int64_t>(gy) * d.w + gx;
      c[j][0] = q[px];
      c[j][1] = q[4 * px];
      c[j][2] = q[2 * px];
      c[j][3] = q[5 * px];
    }
#pragma unroll
  for (int j = 0; j < HALO; ++j) if (tid + j * THREADS < 2 * SH * SW) sm.ys[tid + j * THREADS] = v[j];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const float* g = sm.ys + (tid / BW + j * (THREADS / BW)) * SW + tid % BW;
    local[j] = fast_sqrt(similar(scharr<SW>(g), scharr<SW>(g + SH * SW), c2));
    if (P == 3 && lambda != 0.0f) {
      const float sc = similar(c[j][0], c[j][1], c3) * similar(c[j][2], c[j][3], c3);
      local[j] *= sc > 0.0f ? expf(lambda * logf(sc)) : 0.0f;
    }
  }

  wait_step(step, steps);
#pragma unroll
  for (int j = 0; j < PATCH; ++j) {
    const int e = tid + j * THREADS, side = e >= CELLS, i = e - side * CELLS;
    const int my = clampi(m0 + i / MW, h1), mx = clampi(l0 + i % MW, w1);
    u[j] = i < CELLS ? sal[(static_cast<int64_t>(2 * n + side) * h1 + my) * w1 + mx] : 0.0f;
  }
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    mn[side] = key_value(~extrema[2 * (2 * n + side)]);
    inv[side] = key_value(extrema[2 * (2 * n + side) + 1]);
  }
#pragma unroll
  for (int j = 0; j < PATCH; ++j) if (tid + j * THREADS < 2 * CELLS) sm.patch[tid + j * THREADS] = u[j];
#pragma unroll
  for (int side = 0; side < 2; ++side) inv[side] = 1.0f / fmaxf(inv[side] - mn[side], 1e-12f);
  __syncthreads();
  const Taps tx = resize_taps(min(x0 + tid % BW, d.w - 1), w1, d.w, d.iw, d.cubic);
  for (int e = tid; e < 2 * MH * BW; e += THREADS) {      // the same column every time
    const int side = e >= MH * BW, i = e - side * MH * BW;
    const float* row = sm.patch + side * CELLS + i / BW * MW + tx.i - 1 - l0;
    const float low = side ? mn[1] : mn[0], by = side ? inv[1] : inv[0];      // (indexing takes a stack)
    float r = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) r = fmaf(tx.w[k], (row[k] - low) * by, r);
    sm.mid[side][i] = r;
  }
  __syncthreads();
  FF sum[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const int r = tid / BW + j * (THREADS / BW), x = tid % BW, gy = y0 + r;
    if (gy >= d.h || x0 + x >= d.w) continue;
    const Taps t = resize_taps(gy, h1, d.h, d.ih, d.cubic);
    float s[2];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      s[side] = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) s[side] = fmaf(t.w[k], sm.mid[side][(t.i - 1 + k - m0) * BW + x], s[side]);
    }
    const float w = fmaxf(s[0], s[1]);
    sum[0].add_prod(local[j] * similar(s[0], s[1], C1), w);
    sum[1].add(w);
  }
  if (reduce_blocks(sum, partial + INT64_C(4) * n * tasks, task, tasks, counter + n, sm.sums, &sm.flag) && tid == 0) {
    const double num = sum[0].value(), den = sum[1].value();
    out[n] = den <= 0.0 && num == num ? 1.0 : num / den;        // NaN stays
  }
}

// --------------------------------------------------------------------------
// the launch of all steps
// --------------------------------------------------------------------------

constexpr int STEPS = 4;                     // before the pool

struct Buffers {
  const float *planes, *win;
  const float2 *th, *tw;                     // FFT roots of hs, ws
  int* counters;                             // ticket, steps done, pool blocks done per pair
  unsigned int *extrema, *peak;              // [image][2] of the map, [image] of the small luma
  int *suspect, *units;                      // [image], [image][given out, done][REDO]
  float *level, *rows, *sal, *part;
  float2 *spec, *Q;
  double* out;
};
struct Steps { int per_image[STEPS], tasks[STEPS], tiles; };

// --------------------------------------------------------------------------
// redo: the spectrum of a suspect image in float64
// --------------------------------------------------------------------------

struct Source {
  const void *x, *y;
  int dtype;
  Front F;
  float2 k[3];               // luma: r, g, b over f^2, each as high and low part
  double offset;             // and its constant
  double ihs, iws;           // 1 / (2 hs), 1 / (2 ws)
};
constexpr int REDO = 3;                      // phases: rows, columns, the columns step from the logarithm on
struct Redo {
  Source src;
  FftPlan ph, pw;            // of dft_lines
  const double2 *th, *tw;    // FFT roots of hs, ws: e^{-2 pi i k / n}, k < n
  double noise;              // of a float64 coefficient, for samples up to 1
  double2* wide;             // the spectra
  int units[REDO];           // of an image; 0: no redo
};
constexpr int REDO_CELLS = (sizeof(Redo) + 15) / 16 * 2;       // of float2

// Channel sums of a decimated sample's window, to some 48 bits (of bytes: exact).
template <typename T>
__device__ __forceinline__ void wide_sums(const T* p, const Front& F, int in, int oy, int ox, FF (&s)[3]) {
  for (int j = 0; j < F.f; ++j) {
    const int64_t row = in * F.s.sn + min(oy * F.f + j, F.s.h - 1) * F.s.sh;
    for (int i = 0; i < F.f; i += 4) {
      float v[4][3];                         // all on their way before the first is used
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int64_t at = row + min(ox * F.f + i + e, F.s.w - 1);
#pragma unroll
        for (int c = 0; c < 3; ++c) v[e][c] = c < F.s.c && i + e < F.f ? ld(p, at + c * F.s.sc) : 0.0f;
      }
#pragma unroll
      for (int e = 0; e < 4; ++e)
#pragma unroll
        for (int c = 0; c < 3; ++c) s[c].add(v[e][c]);
    }
  }
}
__device__ __forceinline__ void wide_sums(const unsigned char* p, const Front& F, int in, int oy, int ox, FF (&s)[3]) {
  float v[3];
  box_sums<4, 4>(p, F, in, oy, ox, v);
#pragma unroll
  for (int c = 0; c < 3; ++c) s[c].hi = v[c];
}

// Rows y0 and y0 + 1 of the quarter-size luma, minus ref, as pairs in[2 x + row].
template <typename T>
__device__ __forceinline__ void wide_samples(const T* p, const Source& q, const Dims& d, int n, int y0, double ref,
                                             double* in) {
  for (int e = threadIdx.x; e < 2 * d.ws; e += blockDim.x) {
    const int y = y0 + (e & 1);
    double v = 0.0;
    if (y < d.hs) {
      const WideTaps ty(y, d.h, d.hs, q.ihs, d.cubic), tx(e >> 1, d.w, d.ws, q.iws, d.cubic);
      for (int t = 0; t < 16; ++t) {
        FF s[3] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}}, sum = {0.0f, 0.0f};
        wide_sums(p, q.F, n, clampi(ty.i - 1 + t / 4, d.h), clampi(tx.i - 1 + t % 4, d.w), s);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          sum.add_prod(q.k[c].x, s[c].hi);
          sum.lo = __fadd_rn(sum.lo, __fmaf_rn(q.k[c].x, s[c].lo, __fmul_rn(q.k[c].y, s[c].hi)));
        }
        v = fma(ty.weight(t / 4) * tx.weight(t % 4), sum.value() - ref, v);
      }
    }
    in[e] = v;
  }
}

// DFT of L lines, S[i * L + line], in small factors, one table lookup and one
// complex product per term: slower than FftAny, but short code in few registers.
// C: float2 or double2; tw: e^{-2 pi i k / n}. The result is in S or S2:
// returned is which.
template <bool INV, class C>
__device__ __forceinline__ C* dft_lines(const FftPlan& p, int L, const C* __restrict__ tw, C* S, C* S2) {
  int Ns = 1;
  for (int g = 0; g < p.stages; ++g) {
    const int r = p.r[g], m = p.n / r, span = Ns * r;
    for (int e = threadIdx.x; e < p.n * L; e += blockDim.x) {
      const int line = e % L, o = e / L, at = o % span, step = at * (p.n / span);
      const C* src = S + (o / span * Ns + at % Ns) * L + line;
      C v = {0, 0};
      for (int q = 0, ix = 0; q < r; ++q) {
        const C a = src[q * m * L];
        C w = tw[ix];
        if (INV) w.y = -w.y;
        v = {fma(a.x, w.x, fma(-a.y, w.y, v.x)), fma(a.x, w.y, fma(a.y, w.x, v.y))};
        ix += step;
        if (ix >= p.n) ix -= p.n;
      }
      S2[e] = v;
    }
    __syncthreads();
    C* t = S;
    S = S2;
    S2 = t;
    Ns = span;
  }
  return S;
}
// ... with the interface of FftAny
struct FftSmall {
  template <bool INV, int L, class Load, class Store>
  __device__ __forceinline__ static void run(const FftPlan& p, const float2* tw, float2*& S, float2*& S2,
                                             const Load& load, const Store& store) {
    for (int e = threadIdx.x; e < p.n * L; e += blockDim.x) S[e] = load(e % L, e / L);
    __syncthreads();
    float2* v = dft_lines<INV>(p, L, tw, S, S2);
    if (v != S) {
      S2 = S;
      S = v;
    }
    if constexpr (!std::is_same<Store, KeepInShared>::value)
      for (int e = threadIdx.x; e < p.n * L; e += blockDim.x) store(e % L, e / L, S[e]);
  }
};

__device__ __forceinline__ void wide_rows(int im, int unit, const Redo& r, const Dims& d, const Buffers& b,
                                          double2* smem) {
  const Source& q = r.src;
  const int y0 = 2 * unit, ws = d.ws, tid = threadIdx.x;
  const double ref = b.level[im] - q.offset;
  double* in = reinterpret_cast<double*>(smem);           // rows y0 and y0 + 1 as re and im
  const void* px = im & 1 ? q.y : q.x;
  switch (q.dtype) {
    case FA_U8: wide_samples(static_cast<const unsigned char*>(px), q, d, im >> 1, y0, ref, in); break;
    case FA_F16: wide_samples(static_cast<const half_t*>(px), q, d, im >> 1, y0, ref, in); break;
    case FA_BF16: wide_samples(static_cast<const bf16_t*>(px), q, d, im >> 1, y0, ref, in); break;
    default: wide_samples(static_cast<const float*>(px), q, d, im >> 1, y0, ref, in);
  }
  __syncthreads();
  const double2* S = dft_lines<false>(r.pw, 1, r.tw, smem, smem + ws);
  double2* out = r.wide + static_cast<int64_t>(im) * d.hw * d.hs;
  for (int fx = tid; fx < d.hw; fx += blockDim.x) {
    const double2 u = S[fx], v = S[fx ? ws - fx : 0];
    out[static_cast<int64_t>(fx) * d.hs + y0] = {0.5 * (u.x + v.x), 0.5 * (u.y - v.y)};
    if (y0 + 1 < d.hs) out[static_cast<int64_t>(fx) * d.hs + y0 + 1] = {0.5 * (u.y + v.y), 0.5 * (v.x - u.x)};
  }
}

__device__ __forceinline__ void wide_columns(int im, int unit, const Redo& r, const Dims& d, const Buffers& b,
                                             double2* smem) {
  constexpr int L = 2;
  const int hs = d.hs, tid = threadIdx.x;
  const int64_t base = (static_cast<int64_t>(im) * d.hw + L * unit) * hs;
  const int cells = min(L, d.hw - L * unit) * hs;       // [column][y]
  for (int e = tid; e < L * hs; e += blockDim.x)
    smem[e % hs * L + e / hs] = e < cells ? r.wide[base + e] : double2{0.0, 0.0};
  __syncthreads();
  const double2* S = dft_lines<false>(r.ph, L, r.th, smem, smem + L * hs);
  // Below this a coefficient is the rounding noise of float64 and becomes zero.
  // Far below LOG_EPS, so that only its phase matters.
  const double area = static_cast<double>(hs) * d.ws;
  const double noise = fmin(r.noise * static_cast<double>(__uint_as_float(b.peak[im])), 1e-9);
  for (int e = tid; e < cells; e += blockDim.x) {
    double2 v = S[e % hs * L + e / hs];
    if (e == 0 && unit == 0) v.x += b.level[im] * area;
    const bool zero = v.x * v.x + v.y * v.y <= noise * noise;       // (NaN is not)
    b.spec[base + e] = zero ? float2{0.0f, 0.0f} : float2{static_cast<float>(v.x), static_cast<float>(v.y)};
  }
}

// The blocks that need the image draw units of a phase until none is left, then
// wait for those the others have drawn. Whoever drew one has started, so this
// ends however many there are.
__device__ __forceinline__ void redo_spectrum(int im, const Redo& from, const Dims& d, const Buffers& b, float2* th,
                                              float2* smem, int* held) {
  const int tid = threadIdx.x;
  Redo& r = *reinterpret_cast<Redo*>(smem);  // not indexed as a parameter: see steps_kernel
  if (tid == 0) r = from;
  __syncthreads();
  for (int e = tid; e < d.hs; e += blockDim.x) th[e] = {static_cast<float>(r.th[e].x), static_cast<float>(r.th[e].y)};
  smem += REDO_CELLS;
  double2* wide = reinterpret_cast<double2*>(smem);
  int *next = b.units + 2 * REDO * im, *done = next + REDO;
  for (int phase = 0; phase < REDO; ++phase) {
    for (;;) {
      __syncthreads();                       // *held is thread 0's again
      const int unit = draw_ticket(next + phase, held);
      if (unit >= r.units[phase]) break;
      if (phase == 0) wide_rows(im, unit, r, d, b, wide);
      else if (phase == 1) wide_columns(im, unit, r, d, b, wide);
      else columns_task<FftSmall, true>(im, unit, b.spec, b.level, b.peak, nullptr, d, r.ph, th, d.hs, b.Q, smem);
      end_step(done + phase);
    }
    wait_step(done + phase, r.units[phase]);
  }
}

// The bound is on registers: a batch needs several blocks at a time on each
// multiprocessor, and left alone the redo takes the room of two. (Planned at run
// time the transforms spill at 4.)
template <class FFTH, class FFTW, int P>
__global__ void __launch_bounds__(THREADS, FFTH::FIXED ? 4 : 3)
steps_kernel(Dims d, FftPlan plan_h, FftPlan plan_w, Steps steps, int cells, float c2, float c3, float lambda,
             Buffers b, Redo redo) {
  extern __shared__ __align__(16) float2 tables[];       // (the redo keeps double2 in it)
  __shared__ int held;
  // Indexed at run time as parameters they would be copied to local memory, and a
  // kernel with a stack takes several microseconds more to launch.
  __shared__ FftPlan ph, pw;
  __shared__ Steps st;
  if (threadIdx.x == 0) {
    if (FFTH::FIXED == 0) {
      ph = plan_h;
      pw = plan_w;
    }
    st = steps;
  }
  // the tables are fetched while the ticket is on its way
  for (int e = threadIdx.x; e < d.hs + d.ws; e += THREADS) tables[e] = e < d.hs ? b.th[e] : b.tw[e - d.hs];
  const float2* tw = tables + d.hs;
  float* win = reinterpret_cast<float*>(tables + d.hs + d.ws);
  if (threadIdx.x < WIN) win[threadIdx.x] = b.win[threadIdx.x];
  float2* smem = tables + d.hs + d.ws + WIN / 2 + ((d.hs + d.ws + WIN / 2) & 1);
  int task = draw_ticket(b.counters, &held), step = 0;
  while (step < STEPS && task >= st.tasks[step]) task -= st.tasks[step++];
  int* done = b.counters + 1;
  if (step == STEPS) {
    pool_task<P>(task / st.tiles, task % st.tiles, st.tiles, b.planes, b.sal, b.extrema, d, c2, c3, lambda,
                 b.part, done + STEPS, b.out, done + STEPS - 1, st.tasks[STEPS - 1],
                 *reinterpret_cast<PoolShared*>(smem));
    return;
  }
  const int im = task / st.per_image[step], i = task % st.per_image[step];
  if (step > 0) wait_step(done + step - 1, st.tasks[step - 1]);
  if (step == 2) {
    if (threadIdx.x == 0) held = redo.units[0] ? *reinterpret_cast<const volatile int*>(b.suspect + im) : 0;
    __syncthreads();
    if (held) redo_spectrum(im, redo, d, b, tables, smem, &held);      // (tables: the roots of hs, not needed here)
  }
  switch (step) {
    case 0: rows_task<FFTW>(im, i, b.planes, P, d, pw, tw, b.spec, b.level, b.peak, smem); break;
    case 1:
      columns_task<FFTH, false>(im, i, b.spec, b.level, b.peak, b.suspect, d, ph, tables, cells, b.Q, smem);
      break;
    case 2: lines_task<FFTW>(im, i, b.Q, d, pw, tw, win, b.rows, smem); break;
    default: blur_task(im, i, b.rows, d, win, b.sal, b.extrema, reinterpret_cast<unsigned int*>(smem));
  }
  end_step(done + step);
}

// n in factors 4 and primes, for dft_lines
FftPlan small_factors(int n) {
  FftPlan p{};
  p.n = n;
  for (int q = 4; n > 1; q = q == 4 ? 2 : q == 2 ? 3 : q + 2)
    for (; n % q == 0; n /= q) {
      if (p.stages == FFT_MAX_STAGES) { p.stages = -1; return p; }
      p.r[p.stages++] = q;
    }
  return p;
}

// Saliency sizes with a fixed-size FFT: 16:9 video at 1080 and 2160 lines, and
// squares. Elsewhere both transforms are planned at run time.
#define FA_SRSIM_DISPATCH(H_, W_, ...)                                                          \
  if (H_ == 68 && W_ == 120) {                                                                  \
    using FFTH = FftFixed<4, 17>; using FFTW = FftFixed<10, 12>; __VA_ARGS__                    \
  } else if (H_ == 64 && W_ == 64) {                                                            \
    using FFTH = FftFixed<8, 8>; using FFTW = FftFixed<8, 8>; __VA_ARGS__                       \
  } else {                                                                                      \
    using FFTH = FftAny; using FFTW = FftAny; __VA_ARGS__                                       \
  }

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// First radix of the fixed-size FFT along the height (or width) of an hs x ws
// saliency map: the table layout. 0 for a plain table.
FA_API int fa_iqa_cuda_srsim_radix(int hs, int ws, int width) {
  using namespace fa::iqa;
  FA_SRSIM_DISPATCH(hs, ws, return width ? FFTW::R1 : FFTH::R1;)
}

// f: box decimation, edges repeated up to a multiple of it. hs x ws: size of
// the saliency map. k: 12 host doubles, the rows (r, g, b, constant) of Y, I, Q.
// win: the 10 blur taps; twh, tww: FFT roots of hs and ws (device floats);
// twhd, twwd: the same as doubles, plain tables.
// c2, c3: gradient and chroma constants; lambda < 0: no chroma term.
// out: N device doubles.
FA_API int fa_iqa_cuda_srsim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                             int64_t sn, int64_t sc, int64_t sh, int f, int hs, int ws, int cubic,
                             const double* k, double c2, double c3, double lambda, const float* win,
                             const float* twh, const float* tww, const double* twhd,
                             const double* twwd, double* out, void* work, int64_t* work_bytes,
                             int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || H < 1 || W < 1 || f < 1 || hs < 1 || ws < 1 || (C != 1 && C != 3)) return FA_E_SHAPE;
  Dims d;
  d.h = (H + f - 1) / f;
  d.w = (W + f - 1) / f;
  d.hs = hs;
  d.ws = ws;
  d.hw = ws / 2 + 1;
  d.cubic = cubic;
  // (one pixel: PyTorch pairs a 2 x 2 saliency map with it)
  if ((d.h == 1 && d.w == 1) || hs > d.h || ws > d.w || d.px() > (1 << 30)
      || d.h > 16384 || d.w > 16384 || !patch_fits(MH, BH, hs + 1, d.h) || !patch_fits(MW, BW, ws + 1, d.w))
    return FA_E_SHAPE;
  const FftPlan ph = fft_plan(hs), pw = fft_plan(ws);
  if (ph.stages < 0 || pw.stages < 0 || 2 * N > 16383) return FA_E_SHAPE;
  const int I = 2 * N, P = lambda >= 0.0 && C == 3 ? 3 : 1;
  const int64_t px = d.px();

  int ch = 0, cw = 0;
  FA_SRSIM_DISPATCH(hs, ws, { ch = FFTH::cells(ph); cw = FFTW::cells(pw); })
  const int64_t H8 = INT64_C(8) * hs, W8 = INT64_C(8) * ws, CH8 = INT64_C(8) * ch, CW8 = INT64_C(8) * cw;
  int64_t smem = std::max({static_cast<int64_t>(sizeof(PoolShared)), W8 + CW8, 4 * CH8 + 6 * H8, 2 * CW8});
  const int64_t tables = H8 + W8 + (WIN / 2 + 1) * 8;
  const int64_t room = 48 * 1024 - 192 - tables;
  if (smem > room || ph.span > THREADS || pw.span > THREADS) return FA_E_SHAPE;

  // Maps too wide for the shared memory of the redo (from a picture of some
  // 4700 columns that is not decimated) go without.
  Redo redo{};
  redo.ph = small_factors(hs);
  redo.pw = small_factors(ws);
  const int64_t redo_smem = std::max(INT64_C(32) * ws, INT64_C(80) * hs) + 8 * REDO_CELLS;
  if (redo_smem <= room && redo.ph.stages >= 0 && redo.pw.stages >= 0) {
    smem = std::max(smem, redo_smem);
    redo.units[0] = div_up(hs, 2);
    redo.units[1] = redo.units[2] = div_up(d.hw, 2);
  }

  Steps steps;
  const int per_image[STEPS] = {div_up(hs, 2), div_up(d.hw, 2), div_up(hs, 2),
                                div_up(ws + 1, BLUR_W) * div_up(hs + 1, BLUR_H)};
  int all = 0;
  for (int i = 0; i < STEPS; ++i) {
    steps.per_image[i] = per_image[i];
    all += steps.tasks[i] = per_image[i] * I;
  }
  steps.tiles = div_up(d.w, BW) * div_up(d.h, BH);
  if (static_cast<int64_t>(steps.tiles) * N > (1 << 30)) return FA_E_SHAPE;
  all += steps.tiles * N;
  const int64_t n_zero = 1 + STEPS + N + (INT64_C(4) + 2 * REDO) * I;
  int64_t at = 0;
  const auto take = [&](int64_t bytes) { const int64_t o = at; at += (bytes + 255) / 256 * 256; return o; };
  const int64_t o_zero = take(n_zero * 4), o_part = take(INT64_C(16) * N * steps.tiles), o_level = take(I * INT64_C(4));
  const int64_t o_planes = take(static_cast<int64_t>(I) * P * px * 4);
  const int64_t o_spec = take(static_cast<int64_t>(I) * d.hw * hs * 8);
  const int64_t o_wide = take(redo.units[0] ? static_cast<int64_t>(I) * d.hw * hs * 16 : 0);
  const int64_t o_q = take(static_cast<int64_t>(I) * hs * ws * 8);
  const int64_t o_rows = take(static_cast<int64_t>(I) * hs * (ws + 1) * 4);
  const int64_t o_sal = take(static_cast<int64_t>(I) * (hs + 1) * (ws + 1) * 4);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = at;
    return FA_OK;
  }
  if (!x || !y || !k || !win || !twh || !tww || !twhd || !twwd || !out) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  char* base = static_cast<char*>(work);
  const auto fp = [&](int64_t o) { return reinterpret_cast<float*>(base + o); };
  int* zero = reinterpret_cast<int*>(base + o_zero);

  const Shape s{N, C, H, W, sn, sc, sh};
  const Front F = make_front(s, f, 0, EDGE_CLAMP, d.h, d.w, P, k);
  Buffers b;
  b.win = win;
  b.th = reinterpret_cast<const float2*>(twh);
  b.tw = reinterpret_cast<const float2*>(tww);
  b.counters = zero;
  b.extrema = reinterpret_cast<unsigned int*>(zero + 1 + STEPS + N);
  b.peak = b.extrema + INT64_C(2) * I;
  b.suspect = reinterpret_cast<int*>(b.peak + I);
  b.units = b.suspect + I;
  redo.th = reinterpret_cast<const double2*>(twhd);
  redo.tw = reinterpret_cast<const double2*>(twwd);
  redo.noise = 1e-14 * std::sqrt(static_cast<double>(hs) * ws);
  redo.wide = reinterpret_cast<double2*>(base + o_wide);
  redo.src = {x, y, dtype, F, {}, k[3], 0.5 / hs, 0.5 / ws};
  for (int i = 0; i < C; ++i) {
    const double v = k[i] / (static_cast<double>(f) * f);
    redo.src.k[i] = {static_cast<float>(v), static_cast<float>(v - static_cast<float>(v))};
  }
  b.planes = fp(o_planes);
  b.level = fp(o_level);
  b.rows = fp(o_rows);
  b.sal = fp(o_sal);
  b.part = fp(o_part);
  b.out = out;
  b.spec = reinterpret_cast<float2*>(base + o_spec);
  b.Q = reinterpret_cast<float2*>(base + o_q);
  d.ih = 0.5f / d.h;
  d.iw = 0.5f / d.w;
  d.ihs = 0.5f / hs;
  d.iws = 0.5f / ws;
  const float c2f = static_cast<float>(c2), c3f = static_cast<float>(c3), lf = static_cast<float>(lambda);
  const dim3 grid(div_up(d.w, FRONT_W), div_up(d.h, FRONT_H), I);
  FA_IQA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    with_piece<scalar_t>(f, [&](auto piece) {
      using PIECE = decltype(piece);
      if (P == 3)
        front_kernel<scalar_t, 3, PIECE><<<grid, FRONT_W * FRONT_H, 0, st>>>(xp, yp, F, fp(o_planes), zero, n_zero);
      else
        front_kernel<scalar_t, 1, PIECE><<<grid, FRONT_W * FRONT_H, 0, st>>>(xp, yp, F, fp(o_planes), zero, n_zero);
    });
  })
  FA_LAUNCH_CHECK();
  FA_SRSIM_DISPATCH(hs, ws, {
    if (P == 3)
      steps_kernel<FFTH, FFTW, 3><<<all, THREADS, tables + smem, st>>>(d, ph, pw, steps, ch, c2f, c3f, lf, b, redo);
    else
      steps_kernel<FFTH, FFTW, 1><<<all, THREADS, tables + smem, st>>>(d, ph, pw, steps, ch, c2f, c3f, lf, b, redo);
  })
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
