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

#include "spectral_cuda.h"

#include <algorithm>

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

__device__ __forceinline__ int clampi(int i, int n) { return min(max(i, 0), n - 1); }

// --------------------------------------------------------------------------
// rows
// --------------------------------------------------------------------------

template <class FFT>
__device__ __forceinline__ void rows_task(int im, int task, const float* __restrict__ planes, int P,
                                          const Dims& d, const FftPlan& pw,
                                          const float2* __restrict__ tw, float2* __restrict__ spec,
                                          float* __restrict__ level, float2* smem) {
  const int y0 = 2 * task, ws = d.ws, tid = threadIdx.x;
  const float* p = planes + static_cast<int64_t>(im) * P * d.px();
  float near[5], ref = 0.0f;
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
  }
  if (tid == 0 && y0 == 0) level[im] = ref;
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

template <class FFT>
__device__ __forceinline__ void columns_task(int im, int task, const float2* __restrict__ spec,
                                             const float* __restrict__ level, const Dims& d,
                                             const FftPlan& ph, const float2* __restrict__ tw, int cells,
                                             float2* __restrict__ Q, float2* smem) {
  constexpr int L = 4;
  const int hs = d.hs, ws = d.ws, fx0 = 2 * task, tid = threadIdx.x;
  float2 *S = smem, *S2 = S + static_cast<int64_t>(L) * hs, *V = S + static_cast<int64_t>(L) * cells;
  float* la = reinterpret_cast<float*>(V + static_cast<int64_t>(L) * hs);
  const float2* src = spec + static_cast<int64_t>(im) * d.hw * hs;
  const float near = level[im];
  // lines: columns fx0 - 1 ... fx0 + 2
  FFT::template run<false, L>(ph, tw, S, S2, [&](int l, int i) {
    const int c = fx0 - 1 + l;
    return c >= 0 && c < d.hw ? src[static_cast<int64_t>(c) * hs + i] : float2{0.0f, 0.0f};
  }, KeepInShared{});
  const float dc = near * (static_cast<float>(hs) * static_cast<float>(ws));
  for (int e = tid; e < L * hs; e += blockDim.x) {
    if (e == 1 && fx0 == 0) S[e].x += dc;
    float2 v = S[e];
    const float s = in_range(v);
    la[e] = logf(fast_sqrt(v.x * v.x + v.y * v.y) / s + LOG_EPS);
  }
  __syncthreads();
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
  const float scale = 1.0f / (static_cast<float>(hs) * static_cast<float>(ws));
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
    float r = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) r = fmaf(tx.w[k], (row[k] - mn[side]) * inv[side], r);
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
  const float2 *th, *tw;
  int* counters;                             // ticket, steps done, pool blocks done per pair
  unsigned int* extrema;
  float *level, *rows, *sal, *part;
  float2 *spec, *Q;
  double* out;
};
struct Steps { int per_image[STEPS], tasks[STEPS], tiles; };

template <class FFTH, class FFTW, int P>
__global__ void __launch_bounds__(THREADS)
steps_kernel(Dims d, FftPlan ph, FftPlan pw, Steps st, int cells, float c2, float c3, float lambda, Buffers b) {
  extern __shared__ float2 tables[];
  __shared__ int held;
  // the tables are fetched while the ticket is on its way
  for (int e = threadIdx.x; e < d.hs + d.ws; e += THREADS) tables[e] = e < d.hs ? b.th[e] : b.tw[e - d.hs];
  const float2 *th = tables, *tw = tables + d.hs;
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
  if (step > 0) wait_step(done + step - 1, st.tasks[step - 1]);
  const int im = task / st.per_image[step], i = task % st.per_image[step];
  switch (step) {
    case 0: rows_task<FFTW>(im, i, b.planes, P, d, pw, tw, b.spec, b.level, smem); break;
    case 1: columns_task<FFTH>(im, i, b.spec, b.level, d, ph, th, cells, b.Q, smem); break;
    case 2: lines_task<FFTW>(im, i, b.Q, d, pw, tw, win, b.rows, smem); break;
    default: blur_task(im, i, b.rows, d, win, b.sal, b.extrema, reinterpret_cast<unsigned int*>(smem));
  }
  end_step(done + step);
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
// win: the 10 blur taps; twh, tww: FFT roots of hs and ws (device floats).
// c2, c3: gradient and chroma constants; lambda < 0: no chroma term.
// out: N device doubles.
FA_API int fa_iqa_cuda_srsim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                             int64_t sn, int64_t sc, int64_t sh, int f, int hs, int ws, int cubic,
                             const double* k, double c2, double c3, double lambda, const float* win,
                             const float* twh, const float* tww, double* out, void* work,
                             int64_t* work_bytes, int device, void* stream) {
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
  const int64_t smem = std::max({static_cast<int64_t>(sizeof(PoolShared)), W8 + CW8, 4 * CH8 + 6 * H8, 2 * CW8});
  const int64_t tables = H8 + W8 + (WIN / 2 + 1) * 8;
  if (tables + smem > 48 * 1024 - 64 || ph.span > THREADS || pw.span > THREADS) return FA_E_SHAPE;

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
  const int64_t n_zero = 1 + STEPS + N + INT64_C(2) * I;
  int64_t at = 0;
  const auto take = [&](int64_t bytes) { const int64_t o = at; at += (bytes + 255) / 256 * 256; return o; };
  const int64_t o_zero = take(n_zero * 4), o_part = take(INT64_C(16) * N * steps.tiles), o_level = take(I * INT64_C(4));
  const int64_t o_planes = take(static_cast<int64_t>(I) * P * px * 4);
  const int64_t o_spec = take(static_cast<int64_t>(I) * d.hw * hs * 8);
  const int64_t o_q = take(static_cast<int64_t>(I) * hs * ws * 8);
  const int64_t o_rows = take(static_cast<int64_t>(I) * hs * (ws + 1) * 4);
  const int64_t o_sal = take(static_cast<int64_t>(I) * (hs + 1) * (ws + 1) * 4);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = at;
    return FA_OK;
  }
  if (!x || !y || !k || !win || !twh || !tww || !out) return FA_E_ARG;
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
    if (P == 3)
      front_kernel<scalar_t, 3><<<grid, FRONT_W * FRONT_H, 0, st>>>(xp, yp, F, fp(o_planes), zero, n_zero);
    else
      front_kernel<scalar_t, 1><<<grid, FRONT_W * FRONT_H, 0, st>>>(xp, yp, F, fp(o_planes), zero, n_zero);
  })
  FA_LAUNCH_CHECK();
  FA_SRSIM_DISPATCH(hs, ws, {
    if (P == 3)
      steps_kernel<FFTH, FFTW, 3><<<all, THREADS, tables + smem, st>>>(d, ph, pw, steps, ch, c2f, c3f, lf, b);
    else
      steps_kernel<FFTH, FFTW, 1><<<all, THREADS, tables + smem, st>>>(d, ph, pw, steps, ch, c2f, c3f, lf, b);
  })
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
