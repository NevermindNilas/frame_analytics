// MDSI on CUDA, in two kernels.
//
//   map_kernel    box-decimates a tile of both images straight from the input,
//                 forms the gradient-chromaticity similarity G at the reduced
//                 size (256..511 samples on the short side, whatever the input)
//                 and stores one float per sample
//   pool_kernel   the mean absolute deviation of G^q about its mean, and the
//                 score
//
// Everything runs on distances from a perfect match: 1 - S(a, b) is
// (a - b)^2 / (a^2 + b^2 + c), and u = 1 - G^q follows from D = 1 - G without
// ever subtracting nearly equal numbers. Deviations do not care about the
// shift, small distortions keep their digits, and identical images give
// exactly 0. For G < 0 the power is complex: G^q = |G|^q (cos pi q, sin pi q).

#include "gradient_args.h"
#include "gradient_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int NT = 512;
constexpr int SW = 32, SH = 16;            // staged samples, one per thread
constexpr int LX = 2, TW = SW - LX - 1;    // samples a block owns; the first staged column
constexpr int LY = 1, TH = SH - LY - 1;    // only passes bytes on (see packed_boxes)
constexpr int PT = 256;                    // pool_kernel threads
constexpr int PER_BLOCK = 4 * PT;          // samples per pool_kernel block

struct Params {
  Shape s;
  int k;                  // decimation factor
  int packed;             // k if packed_boxes<k> applies, else 0
  int hd, wd;
  float m[9];             // LHM rows, scaled to 0..255 and by the box weight
  float side;             // middle tap of the smoothing (1 Prewitt, 2 Sobel)
  float c1, c2, c3;       // c1 and c2 over the squared tap normalisation
  float alpha, q;
  float cosq, sinq;
};

__device__ __forceinline__ float sqrt_fast(float x) {
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

template <int RUN, typename T>
__device__ __forceinline__ float sum_run(const T* p, int64_t o) {
  float v[RUN];
#pragma unroll
  for (int i = 0; i < RUN; ++i) v[i] = ld(p, o + i);
#pragma unroll
  for (int n = RUN / 2; n > 0; n /= 2)
#pragma unroll
    for (int i = 0; i < n; ++i) v[i] += v[i + n];
  return v[0];
}

// Sums over input rows [y0, y1) and columns [x0, x1) of P planes. One plane
// after the other, a run of a row at a time: that is the order DRAM likes, and
// walking the six planes of a 4K float32 pair in step takes twice as long.
template <typename T, int P>
__device__ __forceinline__ void boxes(const T* const (&plane)[P], int64_t sh, int y0, int y1, int x0,
                                      int x1, float (&out)[P]) {
#pragma unroll
  for (int j = 0; j < P; ++j) {
    float s = 0.0f;
    for (int y = y0; y < y1; ++y) {
      const int64_t o = y * sh;
      int i = x0;
      for (; i + 8 <= x1; i += 8) s += sum_run<8>(plane[j], o + i);
      if (i + 4 <= x1) { s += sum_run<4>(plane[j], o + i); i += 4; }
      for (; i < x1; ++i) s += ld(plane[j], o + i);
    }
    out[j] = s;
  }
}
// uint8 is not short of bandwidth: the planes' loads share one latency.
template <int P>
__device__ __forceinline__ void boxes(const unsigned char* const (&plane)[P], int64_t sh, int y0, int y1,
                                      int x0, int x1, float (&out)[P]) {
  unsigned int s[P] = {};
  for (int y = y0; y < y1; ++y)
    for (int i = x0; i < x1; i += 4) {
      const int nb = min(x1 - i, 4);
      unsigned int v[P];
#pragma unroll
      for (int j = 0; j < P; ++j) v[j] = load_bytes(plane[j] + y * sh + i, nb);
#pragma unroll
      for (int j = 0; j < P; ++j) s[j] = sum_bytes(v[j], 0x01010101u, s[j]);
    }
#pragma unroll
  for (int j = 0; j < P; ++j) out[j] = static_cast<float>(static_cast<int>(s[j]));
}

// uint8, K = 4 or 8, word-aligned rows: a box starts K/2 - 1 bytes before a
// K-byte word, so each lane reads the one word its own box mostly covers, for
// all K rows, and hands the bytes past the box to the lane on its right.
// Clamped rows and samples are read but not counted, which spares the branches.
template <int K, int P>
__device__ __forceinline__ void packed_boxes(const unsigned char* const (&plane)[P], const Params& p,
                                             int gy, int gx, bool in, float (&out)[P]) {
  typedef typename std::conditional<K == 4, unsigned int, uint2>::type word_t;
  constexpr unsigned int OWN = K == 4 ? 0x00010101u : 0x00000001u;     // of the (upper) word
  constexpr unsigned int ONES = 0x01010101u;
  const int cx = min(max(gx, 0), p.wd - 1) * K, y0 = gy * K - (K / 2 - 1);
  unsigned int s[P] = {}, next[P] = {};
#pragma unroll
  for (int half = 0; half < K / 4; ++half) {
    word_t v[P][4];
    unsigned int live[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int y = y0 + 4 * half + r, cy = min(max(y, 0), p.s.h - 1);
      live[r] = in && y == cy ? ~0u : 0u;
      const int64_t o = cy * p.s.sh + cx;
#pragma unroll
      for (int j = 0; j < P; ++j) v[j][r] = *reinterpret_cast<const word_t*>(plane[j] + o);
    }
#pragma unroll
    for (int j = 0; j < P; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        const unsigned int* w = reinterpret_cast<const unsigned int*>(&v[j][r]);
        if (K == 8) s[j] = sum_bytes(w[0], ONES & live[r], s[j]);
        s[j] = sum_bytes(w[K / 8], OWN & live[r], s[j]);
        next[j] = sum_bytes(w[K / 8], (ONES - OWN) & live[r], next[j]);
      }
  }
#pragma unroll
  for (int j = 0; j < P; ++j) {
    const unsigned int left = __shfl_up_sync(0xffffffffu, next[j], 1);
    out[j] = in ? static_cast<float>(static_cast<int>(s[j] + left)) : 0.0f;
  }
}
template <int K, int P, typename T>
__device__ __forceinline__ void packed_boxes(const T* const (&)[P], const Params&, int, int, bool,
                                             float (&)[P]) {}

// K = 1: the samples themselves
template <int P, typename T>
__device__ __forceinline__ void samples(const T* const (&plane)[P], int64_t o, float (&out)[P]) {
  float v[P];
#pragma unroll
  for (int j = 0; j < P; ++j) v[j] = ld(plane[j], o);
#pragma unroll
  for (int j = 0; j < P; ++j) out[j] = v[j];
}

// G^q as stored: 1 - G^q, or |G|^q with bit 30 set where G < 0. Both are below
// 2 in magnitude (|G| <= 2, 0 < q <= 1), so that bit is otherwise clear.
__device__ __forceinline__ float encode(float D, float q) {
  const float g = 1.0f - D, a = fabsf(g);
  float p, u;
  if (q == 0.25f) {
    const float r2 = sqrt_fast(a);
    p = sqrt_fast(r2);
    u = D * rcp_fast((1.0f + p) * (1.0f + r2));
  } else {
    p = powf(a, q);
    u = -expm1f(q * log1pf(-D));
  }
  return g < 0.0f ? __int_as_float(__float_as_int(p) | 0x40000000) : u;
}
// 1 - G^q as a complex number
__device__ __forceinline__ void decode(float v, float cosq, float sinq, float& re, float& im) {
  const int b = __float_as_int(v);
  re = v;
  im = 0.0f;
  if (b & 0x40000000) {
    const float p = __int_as_float(b & ~0x40000000);
    re = 1.0f - p * cosq;
    im = -p * sinq;
  }
}

// partial: per block, the sums of Re and Im of 1 - G^q
template <typename T, bool RGB>
__global__ __launch_bounds__(NT) void map_kernel(const T* __restrict__ x, const T* __restrict__ y,
                                                 Params p, float* __restrict__ map,
                                                 float2* __restrict__ partial, int* __restrict__ done) {
  __shared__ float sl[2][SH][SW];          // luminance
  __shared__ float red[2 * 32];
  const int tid = threadIdx.x, n = blockIdx.z;
  const int c = tid % SW, r = tid / SW;
  const int gx = static_cast<int>(blockIdx.x) * TW + c - LX, gy = static_cast<int>(blockIdx.y) * TH + r - LY;
  const bool in = gx >= 0 && gx < p.wd && gy >= 0 && gy < p.hd;

  constexpr int CHANS = RGB ? 3 : 1, P = 2 * CHANS;
  const T* plane[P];
  float s[P];
#pragma unroll
  for (int ch = 0; ch < CHANS; ++ch) {
    plane[ch] = x + p.s.at(n, ch, 0, 0);
    plane[CHANS + ch] = y + p.s.at(n, ch, 0, 0);
  }
  if (p.packed == 4) {
    packed_boxes<4>(plane, p, gy, gx, in, s);
  } else if (p.packed == 8) {
    packed_boxes<8>(plane, p, gy, gx, in, s);
  } else if (!in || c < LX - 1) {
    // left of what this block needs, or outside the image
  } else if (p.k == 1) {
    samples(plane, gy * p.s.sh + gx, s);
  } else {
    const int x0 = gx * p.k - (p.k - 1) / 2, y0 = gy * p.k - (p.k - 1) / 2;
    boxes(plane, p.s.sh, max(y0, 0), min(y0 + p.k, p.s.h), max(x0, 0), min(x0 + p.k, p.s.w), s);
  }

  float lx = 0.0f, ly = 0.0f, dc = 0.0f;
  if (in && c >= LX - 1) {
    float v[2][3];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
      for (int ch = 0; ch < 3; ++ch)     // grey: three equal channels
        v[im][ch] = s[im * CHANS + (RGB ? ch : 0)];
    float t[2][3];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
      for (int i = 0; i < 3; ++i)
        t[im][i] = fmaf(p.m[3 * i + 2], v[im][2], fmaf(p.m[3 * i + 1], v[im][1], p.m[3 * i] * v[im][0]));
    lx = t[0][0];
    ly = t[1][0];
    const float dh = t[0][1] - t[1][1], dm = t[0][2] - t[1][2];
    const float e = fmaf(t[0][1], t[0][1], fmaf(t[1][1], t[1][1],
                    fmaf(t[0][2], t[0][2], fmaf(t[1][2], t[1][2], p.c3))));
    dc = fmaf(dh, dh, dm * dm) * rcp_fast(e);
  }
  sl[0][r][c] = lx;
  sl[1][r][c] = ly;
  __syncthreads();

  float acc[2] = {0.0f, 0.0f};
  if (in && r >= LY && r < LY + TH && c >= LX && c < LX + TW) {
    float g[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const float* a = &sl[im][r - 1][c - 1];
      const float* b = a + 2 * SW;
      const float d0 = a[2] - a[0], d2 = b[2] - b[0];
      g[im][0] = fmaf(p.side, a[SW + 2] - a[SW], d0 + d2);
      g[im][1] = fmaf(p.side, b[1] - a[1], (b[0] - a[0]) + (b[2] - a[2]));
    }
    // the fused image's gradient is the mean of the two
    const float fx = 0.5f * (g[0][0] + g[1][0]), fy = 0.5f * (g[0][1] + g[1][1]);
    const float a2 = fmaf(g[0][0], g[0][0], g[0][1] * g[0][1]);
    const float b2 = fmaf(g[1][0], g[1][0], g[1][1] * g[1][1]);
    const float f2 = fmaf(fx, fx, fy * fy);
    const float a = sqrt_fast(a2), b = sqrt_fast(b2), f = sqrt_fast(f2);
    const float ab = a - b, af = a - f, bf = b - f;
    const float gs = fmaf(ab * ab, rcp_fast(a2 + b2 + p.c1),
                     fmaf(af * af, rcp_fast(a2 + f2 + p.c2), -(bf * bf * rcp_fast(b2 + f2 + p.c2))));
    const float D = fmaf(p.alpha, gs - dc, dc), v = encode(D, p.q);
    map[(static_cast<int64_t>(n) * p.hd + gy) * p.wd + gx] = v;
    decode(v, p.cosq, p.sinq, acc[0], acc[1]);
    if (D != D) acc[0] = D;                // a NaN's bit 30 says nothing; the mean carries it
  }
  block_sum_f(acc, red);
  if (tid == 0) {
    const int b = blockIdx.y * gridDim.x + blockIdx.x;
    partial[n * gridDim.y * gridDim.x + b] = make_float2(acc[0], acc[1]);
    if (b == 0) done[n] = 0;
  }
}

// s^(1/4) in float64 for a few multiplications: one Newton step on a float root
__device__ __forceinline__ double root4(double s) {
  if (!(s > 1e-30)) return pow(s, 0.25);
  const float r = sqrtf(sqrtf(static_cast<float>(s)));
  const double rd = r, r2 = rd * rd;
  return rd - static_cast<double>(static_cast<float>(r2 * r2 - s) / (4.0f * r * r * r));
}

// Block blockIdx.x of image blockIdx.y; the last one to finish an image writes
// its score. Float sums are enough: they reach the score through a fourth root,
// and a slip of the mean moves the deviations on either side of it both ways.
__global__ __launch_bounds__(PT) void pool_kernel(const float* __restrict__ map,
                                                  const float2* __restrict__ partial, int cols,
                                                  int count, float cosq, float sinq, double rho,
                                                  double expo, float* dev, int* done,
                                                  double* __restrict__ out) {
  __shared__ float red[2 * 32];
  __shared__ float mean[2];
  const int tid = threadIdx.x, n = blockIdx.y;
  const float* q = map + static_cast<int64_t>(n) * count + static_cast<int64_t>(blockIdx.x) * PER_BLOCK + tid;
  const int left = count - static_cast<int>(blockIdx.x) * PER_BLOCK - tid;
  float v[PER_BLOCK / PT];
#pragma unroll
  for (int k = 0; k < PER_BLOCK / PT; ++k) v[k] = k * PT < left ? q[k * PT] : 0.0f;

  float m[2] = {0.0f, 0.0f};
  for (int i = tid; i < cols; i += PT) {
    const float2 a = partial[static_cast<int64_t>(n) * cols + i];
    m[0] += a.x;
    m[1] += a.y;
  }
  block_sum_f(m, red);
  if (tid == 0) {
    mean[0] = m[0] / static_cast<float>(count);
    mean[1] = m[1] / static_cast<float>(count);
  }
  __syncthreads();

  const float mr = mean[0], mi = mean[1], rh = static_cast<float>(rho);
  float s[1] = {0.0f};
#pragma unroll
  for (int k = 0; k < PER_BLOCK / PT; ++k) {
    float re, im;
    decode(v[k], cosq, sinq, re, im);
    re -= mr;
    im -= mi;
    float d = im == 0.0f ? fabsf(re) : sqrt_fast(fmaf(re, re, im * im));
    if (rh != 1.0f) d = powf(d, rh);
    if (k * PT < left) s[0] += d;
  }
  block_sum_f(s, red);

  // every sum is in memory before its block is counted
  float* d = dev + static_cast<int64_t>(n) * gridDim.x;
  if (tid == 0) {
    d[blockIdx.x] = s[0];
    __threadfence();
    mean[0] = atomicAdd(done + n, 1) == static_cast<int>(gridDim.x) - 1 ? 1.0f : 0.0f;
  }
  __syncthreads();
  if (mean[0] == 0.0f) return;
  __threadfence();        // and no sum is read before the count that covers it
  s[0] = 0.0f;
  for (int i = tid; i < static_cast<int>(gridDim.x); i += PT)
    s[0] += *static_cast<const volatile float*>(d + i);
  block_sum_f(s, red);
  if (tid == 0) {
    const double t = static_cast<double>(s[0]) / count;
    out[n] = expo == 0.25 ? root4(t) : pow(t, expo);
  }
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// out: n device doubles. work == null: only report the scratch size.
FA_API int fa_iqa_cuda_mdsi(const void* x, const void* y, const FaMdsiArgs* a, double* out,
                            void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  const int N = a->n, C = a->c, H = a->h, W = a->w, k = a->k;
  if (N < 1 || N > 65535 || (C != 1 && C != 3) || H < 1 || W < 1 || k < 1) return FA_E_SHAPE;
  Params p;
  p.s = Shape{N, C, H, W, a->sn, a->sc, a->sh};
  p.k = k;
  p.hd = div_up(H, k);
  p.wd = div_up(W, k);
  const dim3 grid(div_up(p.wd, TW), div_up(p.hd, TH), N);
  if (grid.y > 65535 || static_cast<int64_t>(p.hd) * p.wd > (1 << 30)) return FA_E_SHAPE;
  const int cols = grid.x * grid.y, count = p.hd * p.wd;
  const dim3 pool(div_up(count, PER_BLOCK), N);
  const int64_t n_map = static_cast<int64_t>(N) * count, n_part = static_cast<int64_t>(2) * N * cols;
  const int64_t n_dev = static_cast<int64_t>(N) * pool.x;
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = 4 * (n_map + n_part + n_dev + N) + 8;
    return FA_OK;
  }
  if (!x || !y || !out || !(a->q > 0.0 && a->q <= 1.0)) return FA_E_ARG;
  static const double lhm[9] = {0.2989, 0.5870, 0.1140, 0.30, 0.04, -0.35, 0.34, -0.60, 0.17};
  for (int i = 0; i < 9; ++i) p.m[i] = static_cast<float>(lhm[i] * a->scale / (static_cast<double>(k) * k));
  const double tap = a->sobel ? 0.25 : static_cast<double>(1.0f / 3.0f);
  p.side = a->sobel ? 2.0f : 1.0f;
  p.c1 = static_cast<float>(a->c1 / (tap * tap));
  p.c2 = static_cast<float>(a->c2 / (tap * tap));
  p.c3 = static_cast<float>(a->c3);
  p.alpha = static_cast<float>(a->alpha);
  p.q = static_cast<float>(a->q);
  p.cosq = static_cast<float>(cos(3.14159265358979323846 * a->q));
  p.sinq = static_cast<float>(sin(3.14159265358979323846 * a->q));
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  float2* partial = static_cast<float2*>(work);
  float* map = reinterpret_cast<float*>(partial) + n_part;
  float* dev = map + n_map;
  int* done = reinterpret_cast<int*>(dev + n_dev);
  p.packed = 0;
  if (a->dtype == FA_U8 && (k == 4 || k == 8) && W % k == 0 &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
        static_cast<uintptr_t>(a->sn | a->sc | a->sh)) & (k - 1)) == 0)
    p.packed = k;
  FA_IQA_DISPATCH(a->dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    if (C == 3) map_kernel<scalar_t, true><<<grid, NT, 0, st>>>(xp, yp, p, map, partial, done);
    else map_kernel<scalar_t, false><<<grid, NT, 0, st>>>(xp, yp, p, map, partial, done);
  })
  FA_LAUNCH_CHECK();
  pool_kernel<<<pool, PT, 0, st>>>(map, partial, cols, count, p.cosq, p.sinq, a->rho,
                                   a->o / a->rho, dev, done,
                                   out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
