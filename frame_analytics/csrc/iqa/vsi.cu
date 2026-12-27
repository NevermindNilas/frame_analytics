// VSI on CUDA: two launches.
//
//   front     decimated L, M, N planes straight from the input, and the
//             bilinear 256 x 256 picture SDSP saliency works on, in CIE Lab
//   then, one step after the other within a launch (see draw_ticket):
//   rows      FFTs of two rows of that picture, both images
//   columns   FFT, log-Gabor filter, inverse FFT along y
//   saliency  inverse row FFTs, centre and colour bias; the extrema the map
//             has at full size (a bilinear patch has them at the outer ones of
//             the samples that fall into it)
//   pool      gradients and chroma while the saliency is still under way, then
//             the decimated saliency, similarity, weighted sums
//
// The filter is real and even, so the real and imaginary part of a complex
// picture pass it separately: L + i A of either image, and B of the first +
// i B of the second. It ends at a quarter of the sampling rate: 129 of the 256
// frequencies either way.

#include "spectral_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int S = 256, B = 64, KX = 2 * B + 1;     // map size, band limit, columns kept
constexpr int LINES = 3;                           // complex pictures per pair
constexpr int THREADS = 256;
constexpr float C_VS = 1.27f, C_GM = 386.0f, C_CH = 130.0f, ALPHA = 0.40f, LAMBDA = 0.020f;
constexpr float COS_PI_LAMBDA = 0.998026728428271561953f, SIGMA_C2 = 1e-6f, EPS = 1.1920928955078125e-7f;
typedef FftFixed<16, 16> FFT;

struct Args {
  Shape s;
  float q[3][4];             // input channels -> r, g, b in 0 ... 1
  int f, h, w;
  // tables, see _plan in vsi.py
  const float *lg, *centre, *cell_y, *cell_x, *dec_y, *dec_x;
  const float2* roots;
  int* counters;             // ticket, steps done, pool blocks done per pair
  unsigned int *ab_ext, *map_ext;   // [image][A, B][2], [image][2]
  float *planes, *lab, *map, *part; // lab: [image][L, A, B][256][256]
  float2 *X, *Y;             // [pair][line][kx + 64][y]
  double* out;
};

constexpr int STEPS = 3, ROW_TASKS = S / 2, COL_TASKS = (KX + 1) / 2;   // the steps before the pool

// --------------------------------------------------------------------------
// front
// --------------------------------------------------------------------------

__device__ __forceinline__ float linear_light(float c) {
  if (c <= 0.04045f) return c * (1.0f / 12.92f);
  const float u = (c + 0.055f) * (1.0f / 1.055f);
  return u * u * expf(0.4f * logf(u));
}
__device__ __forceinline__ float lab_curve(float t) {
  return t > 0.008856f ? cbrtf(t) : fmaf(t, 903.3f / 116.0f, 16.0f / 116.0f);
}
// X, Y and Z relative to the white point, from linear r, g, b
constexpr double XYZ[3][3] = {{0.4124564 / 0.9642, 0.3575761 / 0.9642, 0.1804375 / 0.9642},
                              {0.2126729, 0.7151522, 0.0721750},
                              {0.0193339 / 0.8251, 0.1191920 / 0.8251, 0.9503041 / 0.8251}};
template <int I>
__device__ __forceinline__ float xyz(float r, float g, float b) {
  constexpr float kr = static_cast<float>(XYZ[I][0]), kg = static_cast<float>(XYZ[I][1]), kb = static_cast<float>(XYZ[I][2]);
  return r * kr + g * kg + b * kb;
}
// lab_curve(p) - lab_curve(q) for p = xyz<I>, q = xyz<J>, fp and fq their curves.
// Subtracting those leaves grey pictures few digits, and their colour saliency
// hangs on the smallest a and b: take the difference before the cube root.
template <int I, int J>
__device__ __forceinline__ float curve_step(float r, float g, float b, float p, float q, float fp, float fq) {
  constexpr double dr = XYZ[I][0] - XYZ[J][0], dg = XYZ[I][1] - XYZ[J][1], db = XYZ[I][2] - XYZ[J][2];
  constexpr float kr = static_cast<float>(dr), kb = static_cast<float>(db), all = static_cast<float>(dr + dg + db);
  const float d = fmaf(r - g, kr, fmaf(b - g, kb, g * all));
  if (p > 0.008856f && q > 0.008856f) return d / (fp * fp + fp * fq + fq * fq);
  return p <= 0.008856f && q <= 0.008856f ? d * (903.3f / 116.0f) : fp - fq;
}
__device__ __forceinline__ float3 to_lab(float3 c) {
  const float r = linear_light(c.x), g = linear_light(c.y), b = linear_light(c.z);
  const float x = xyz<0>(r, g, b), y = xyz<1>(r, g, b), z = xyz<2>(r, g, b);
  const float fx = lab_curve(x), fy = lab_curve(y), fz = lab_curve(z);
  return {y <= 0.008856f ? y * 903.3f : 116.0f * fy - 16.0f, 500.0f * curve_step<0, 1>(r, g, b, x, y, fx, fy),
          200.0f * curve_step<1, 2>(r, g, b, y, z, fy, fz)};
}

struct Tap { int i, j; float t; };           // nodes i, j and the weight of j
__device__ __forceinline__ Tap sample_tap(int d, int in) {
  const int num = max((2 * d + 1) * in - S, 0);
  const int i = min(num / (2 * S), in - 1);
  return {i, min(i + 1, in - 1), static_cast<float>(num % (2 * S)) * (1.0f / (2 * S))};
}

// Pixel (d, e) of the 256 x 256 picture as L, a, b.
template <typename T>
__device__ __forceinline__ float3 sample_lab(const T* __restrict__ p, const Args& a, int n, int d, int e) {
  const Shape& s = a.s;
  const Tap ty = sample_tap(d, s.h), tx = sample_tap(e, s.w);
  const int64_t r0 = n * s.sn + ty.i * s.sh, r1 = n * s.sn + ty.j * s.sh;
  float v[3][4];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const int64_t at = c * s.sc;
    const bool on = c < s.c;
    v[c][0] = on ? ld(p, at + r0 + tx.i) : 0.0f;
    v[c][1] = on ? ld(p, at + r0 + tx.j) : 0.0f;
    v[c][2] = on ? ld(p, at + r1 + tx.i) : 0.0f;
    v[c][3] = on ? ld(p, at + r1 + tx.j) : 0.0f;
  }
  float u[3];
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float f = v[c][0] + tx.t * (v[c][1] - v[c][0]), g = v[c][2] + tx.t * (v[c][3] - v[c][2]);
    u[c] = f + ty.t * (g - f);
  }
  float o[3];
#pragma unroll
  for (int c = 0; c < 3; ++c)
    o[c] = fmaf(a.q[c][0], u[0], fmaf(a.q[c][1], u[1], fmaf(a.q[c][2], u[2], a.q[c][3])));
  return to_lab({o[0], o[1], o[2]});
}

// The first of the 256 samples whose node is `node` or a later one.
__device__ __forceinline__ int first_sample(int node, int in) {
  return node == 0 ? 0 : min(max(2 * S * node + S - in + 2 * in - 1, 0) / (2 * in), S);
}

// The samples of the picture between a tile's input pixels go with the tile, so
// that they share what is in the cache. They go first if the windows alone fill
// it; bytes do not, and there the windows had better not wait for the samples.
template <typename T, class PIECE>
__global__ void vsi_front_kernel(const T* __restrict__ x, const T* __restrict__ y, Front F, Args a, int64_t nzero) {
  const int64_t bid = (static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  const int64_t all = static_cast<int64_t>(gridDim.x) * gridDim.y * gridDim.z * blockDim.x;
  for (int64_t i = bid * blockDim.x + threadIdx.x; i < nzero; i += all) a.counters[i] = 0;
  const int im = blockIdx.z, ty = blockIdx.y, tx = blockIdx.x;
  constexpr bool FIRST = sizeof(T) > 1;
  if (!FIRST) front_tile<T, 3, PIECE>(x, y, F, im, ty, tx, a.planes);
  const int d0 = first_sample(ty * FRONT_H * F.f, a.s.h), e0 = first_sample(tx * FRONT_W * F.f, a.s.w);
  const int d1 = ty + 1 == static_cast<int>(gridDim.y) ? S : first_sample((ty + 1) * FRONT_H * F.f, a.s.h);
  const int e1 = tx + 1 == static_cast<int>(gridDim.x) ? S : first_sample((tx + 1) * FRONT_W * F.f, a.s.w);
  const int across = e1 - e0;
  float* lab = a.lab + INT64_C(3) * S * S * im;
  for (int i = threadIdx.x; i < across * (d1 - d0); i += blockDim.x) {
    const int d = d0 + i / across, e = e0 + i % across;
    const float3 v = sample_lab(im & 1 ? y : x, a, im >> 1, d, e);
    lab[d * S + e] = v.x;
    lab[S * S + d * S + e] = v.y;
    lab[2 * S * S + d * S + e] = v.z;
  }
  if (FIRST) front_tile<T, 3, PIECE>(x, y, F, im, ty, tx, a.planes);
}

// --------------------------------------------------------------------------
// rows
// --------------------------------------------------------------------------

__device__ __forceinline__ void rows_task(int n, int task, const Args& a, const float2* tw, float2* smem) {
  constexpr int L = 2 * LINES;
  const int tid = threadIdx.x;
  float2 *S1 = smem, *S2 = nullptr, *V = smem + L * 16 * 17;
  const float* lab = a.lab + INT64_C(2) * n * 3 * S * S;
  float v[2][2][3];                                    // [image][row][L, a, b]
#pragma unroll
  for (int i = 0; i < 12; ++i)
    v[i / 6][i / 3 % 2][i % 3] = lab[((i / 6 * 3 + i % 3) * S + 2 * task + i / 3 % 2) * S + tid];
  // Constants most of the picture is near (the filter drops them): the median
  // of the centre and the quarter points. Without them the FFTs round less.
  float* lv = reinterpret_cast<float*>(smem);          // [image][L, a, b][5]
  const int p = tid % 5;
  const float near = lab[(tid / 5 % 6 * S + (p == 4 ? S / 2 : (p & 1 ? 3 : 1) * S / 4)) * S
                         + (p == 4 ? S / 2 : (p & 2 ? 3 : 1) * S / 4)];
  if (tid < 30) lv[tid] = near;
  __syncthreads();
  float level[2][3];
#pragma unroll
  for (int c = 0; c < 6; ++c) level[c / 3][c % 3] = median5(lv + 5 * c);
  __syncthreads();
  Extrema ext[4];                                      // [image][a, b]
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      ext[2 * im].add(v[im][r][1]);
      ext[2 * im + 1].add(v[im][r][2]);
      V[(r * LINES + im) * S + tid] = {v[im][r][0] - level[im][0], v[im][r][1] - level[im][1]};
      reinterpret_cast<float*>(V + (r * LINES + 2) * S + tid)[im] = v[im][r][2] - level[im][2];
    }
  publish_extrema(ext, reinterpret_cast<unsigned int*>(smem), a.ab_ext + 8 * n);
  __syncthreads();
  const FftPlan none{};
  FFT::run<false, L>(none, tw, S1, S2, [&](int l, int i) { return V[l * S + i]; }, KeepInShared{});
  for (int e = tid; e < L * KX; e += THREADS) {
    const int l = e % L, k = e / L;
    a.X[((static_cast<int64_t>(n) * LINES + l % LINES) * KX + k) * S + 2 * task + l / LINES]
        = S1[((k - B) & (S - 1)) * L + l];
  }
}

// --------------------------------------------------------------------------
// columns
// --------------------------------------------------------------------------

__device__ __forceinline__ void columns_task(int n, int task, const Args& a, const float2* tw, float2* smem,
                                             const int* step0, int tasks0) {
  constexpr int L = 2 * LINES, MINE = (L * KX + THREADS - 1) / THREADS;
  const int tid = threadIdx.x;
  float g[MINE];                                       // fetched before the wait
#pragma unroll
  for (int j = 0; j < MINE; ++j) {
    const int e = min(tid + j * THREADS, L * KX - 1), kx = 2 * task + e % L / LINES - B;
    g[j] = kx <= B ? a.lg[abs(e / L - B) * (B + 1) + abs(kx)] : 0.0f;
  }
  wait_step(step0, tasks0);
  float2 *S1 = smem, *S2 = nullptr, *V = smem + L * 16 * 17;
  const FftPlan none{};
  FFT::run<false, L>(none, tw, S1, S2, [&](int l, int i) {
    const int k = 2 * task + l / LINES;
    return k < KX ? a.X[((static_cast<int64_t>(n) * LINES + l % LINES) * KX + k) * S + i] : float2{0.0f, 0.0f};
  }, KeepInShared{});
  // V: [line][ky + 64]
#pragma unroll
  for (int j = 0; j < MINE; ++j) {
    const int e = tid + j * THREADS, l = e % L, k = e / L;
    if (e < L * KX) V[l * KX + k] = g[j] * S1[((k - B) & (S - 1)) * L + l];
  }
  __syncthreads();
  FFT::run<true, L>(none, tw, S1, S2, [&](int l, int i) {
    const int k = (i + B) & (S - 1);
    return k < KX ? V[l * KX + k] : float2{0.0f, 0.0f};
  }, [&](int l, int i, float2 v) {
    const int k = 2 * task + l / LINES;
    if (k < KX) a.Y[((static_cast<int64_t>(n) * LINES + l % LINES) * KX + k) * S + i] = v;
  });
}

// --------------------------------------------------------------------------
// saliency
// --------------------------------------------------------------------------

// Rows 2 task ... 2 task + 2: the third, the next block's first, closes the
// last row of cells.
__device__ __forceinline__ void saliency_task(int n, int task, const Args& a, const float2* tw,
                                              float2* smem, const int* step1, int tasks1) {
  constexpr int R = 3, L = R * LINES;
  const int tid = threadIdx.x, y0 = 2 * task;
  float2 *S1 = smem, *S2 = nullptr;
  // ready since step 0, so fetched before the wait for step 1
  float ab[2][R][2], lo[2][2], inv[2][2], cy[R];
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float* p = a.lab + (static_cast<int64_t>(2 * n + im) * 3 + 1 + c) * S * S + tid;
#pragma unroll
      for (int r = 0; r < R; ++r) ab[im][r][c] = p[min(y0 + r, S - 1) * S];
      const unsigned int* e = a.ab_ext + ((2 * n + im) * 2 + c) * 2;
      lo[im][c] = key_value(~e[0]);
      inv[im][c] = 1.0f / fmaxf(key_value(e[1]) - lo[im][c], 1e-12f);
    }
#pragma unroll
  for (int r = 0; r < R; ++r) cy[r] = a.centre[min(y0 + r, S - 1)];
  const float cx = a.centre[tid] * (1.0f / (static_cast<float>(S) * S));   // the inverse FFT's scale
  const int cell = min(tid, S - 2);
  const float ux0 = a.cell_x[2 * cell], ux1 = a.cell_x[2 * cell + 1];
  float uy[2][2];
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    const int c = min(y0 + r, S - 2);
    uy[r][0] = a.cell_y[2 * c];
    uy[r][1] = a.cell_y[2 * c + 1];
  }
  wait_step(step1, tasks1);
  const FftPlan none{};
  FFT::run<true, L>(none, tw, S1, S2, [&](int l, int i) {
    const int k = (i + B) & (S - 1), y = y0 + l / LINES;
    return k < KX && y < S ? a.Y[((static_cast<int64_t>(n) * LINES + l % LINES) * KX + k) * S + y] : float2{0.0f, 0.0f};
  }, KeepInShared{});
  float v[2][R];
#pragma unroll
  for (int r = 0; r < R; ++r) {
    const float2 b = S1[tid * L + r * LINES + 2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const float2 la = S1[tid * L + r * LINES + im];
      const float bb = im ? b.y : b.x;
      const float p = ab[im][r][0] - lo[im][0], q = ab[im][r][1] - lo[im][1];
      const float na = p * inv[im][0], nb = q * inv[im][1];
      v[im][r] = fast_sqrt(la.x * la.x + la.y * la.y + bb * bb) * (cy[r] * cx)
                 * -expm1f((na * na + nb * nb) * (-1.0f / SIGMA_C2));
    }
  }
  __syncthreads();
  float* m = reinterpret_cast<float*>(smem);           // [image][row][x]
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int r = 0; r < R; ++r) {
      m[(im * R + r) * S + tid] = v[im][r];
      if (r < 2) a.map[(static_cast<int64_t>(2 * n + im) * S + y0 + r) * S + tid] = v[im][r];
    }
  __syncthreads();
  Extrema ext[2];
#pragma unroll
  for (int im = 0; im < 2; ++im)
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if (tid >= S - 1 || y0 + r >= S - 1 || ux0 > ux1 || uy[r][0] > uy[r][1]) continue;
      const float* q = m + (im * R + r) * S + tid;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float c0 = fmaf(uy[r][e], q[S] - q[0], q[0]), c1 = fmaf(uy[r][e], q[S + 1] - q[1], q[1]);
        ext[im].add(fmaf(ux0, c1 - c0, c0));
        ext[im].add(fmaf(ux1, c1 - c0, c0));
      }
    }
  publish_extrema(ext, reinterpret_cast<unsigned int*>(m + 2 * R * S), a.map_ext + 4 * n);
}

// --------------------------------------------------------------------------
// pool
// --------------------------------------------------------------------------

// The blocks fetch what the front made before the saliency is there.
constexpr int BW = 32, BH = 16, SW = BW + 2, SH = BH + 2, ROUNDS = BW * BH / THREADS;
constexpr int MH = 24, MW = 39;              // saliency nodes under a tile, unless the picture is small

struct PoolShared {
  float ys[2 * SH * SW];
  float patch[2 * MH * MW];
  float mid[2][MH * BW];                     // its rows resized along x
  float2 sums[2 * 32];
  int flag;
};

__device__ __forceinline__ void pool_task(int n, int task, int tasks, const Args& a, const int* step2, int tasks2,
                                          PoolShared& sm) {
  const int tid = threadIdx.x, across = (a.w + BW - 1) / BW, h = a.h, w = a.w;
  const int x0 = task % across * BW, y0 = task / across * BH, x = tid % BW, gx = min(x0 + x, w - 1);
  const int64_t px = static_cast<int64_t>(h) * w;
  const float* pl = a.planes + INT64_C(2) * n * 3 * px;
  const float* map = a.map + INT64_C(2) * n * S * S;
  // the patch does for 203 x 239 decimated samples and more; the nodes under a
  // smaller picture's tile are read as needed
  const bool small = (BH - 1) * S > (MH - 5) * h || (BW - 1) * S > (MW - 5) * w;
  // first row and column of the patch, as in _axis_tables of vsi.py
  const auto first_node = [](int o, int in) { return min(max((2 * o + 1) * S - in, 0) / (2 * in), S - 4); };
  const int m0 = first_node(y0 * a.f, a.s.h), l0 = first_node(x0 * a.f, a.s.w);

  constexpr int HALO = (2 * SH * SW + THREADS - 1) / THREADS, CELLS = MH * MW;
  constexpr int PATCH = (2 * CELLS + THREADS - 1) / THREADS;
  float v[HALO], u[PATCH], c[ROUNDS][4], local[ROUNDS], wx[5], wy[ROUNDS][5], mn[2], rng[2];
#pragma unroll
  for (int j = 0; j < HALO; ++j) {
    const int e = tid + j * THREADS, side = e >= SH * SW, i = e - side * SH * SW;
    const int yy = y0 + i / SW - 1, xx = x0 + i % SW - 1;
    const bool in = i < SH * SW && yy >= 0 && xx >= 0 && yy < h && xx < w;
    v[j] = in ? pl[side * 3 * px + static_cast<int64_t>(yy) * w + xx] : 0.0f;
  }
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const int gy = min(y0 + tid / BW + j * (THREADS / BW), h - 1);
    const float* q = pl + static_cast<int64_t>(gy) * w + gx;
    c[j][0] = q[px];
    c[j][1] = q[4 * px];
    c[j][2] = q[2 * px];
    c[j][3] = q[5 * px];
#pragma unroll
    for (int k = 0; k < 5; ++k) wy[j][k] = a.dec_y[5 * gy + k];
  }
#pragma unroll
  for (int k = 0; k < 5; ++k) wx[k] = a.dec_x[5 * gx + k];
#pragma unroll
  for (int j = 0; j < HALO; ++j) if (tid + j * THREADS < 2 * SH * SW) sm.ys[tid + j * THREADS] = v[j];
  __syncthreads();
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const float* q = sm.ys + (tid / BW + j * (THREADS / BW)) * SW + x;
    const float g = similar(scharr<SW>(q), scharr<SW>(q + SH * SW), C_GM);
    const float p = similar(c[j][0], c[j][1], C_CH) * similar(c[j][2], c[j][3], C_CH);
    local[j] = expf(fmaf(ALPHA, logf(g), LAMBDA * logf(fabsf(p))));
    if (p < 0.0f) local[j] *= COS_PI_LAMBDA;
  }

  wait_step(step2, tasks2);
#pragma unroll
  for (int j = 0; j < PATCH; ++j) {
    const int e = tid + j * THREADS, im = e >= CELLS, i = e - im * CELLS;
    u[j] = i < CELLS && !small ? map[(im * S + min(m0 + i / MW, S - 1)) * S + min(l0 + i % MW, S - 1)] : 0.0f;
  }
#pragma unroll
  for (int im = 0; im < 2; ++im) {
    mn[im] = key_value(~a.map_ext[2 * (2 * n + im)]);
    rng[im] = key_value(a.map_ext[2 * (2 * n + im) + 1]);
  }
#pragma unroll
  for (int j = 0; j < PATCH; ++j) if (tid + j * THREADS < 2 * CELLS) sm.patch[tid + j * THREADS] = u[j];
#pragma unroll
  for (int im = 0; im < 2; ++im) rng[im] = 1.0f / ((rng[im] - mn[im]) + EPS);
  __syncthreads();
  if (!small)
    for (int e = tid; e < 2 * MH * BW; e += THREADS) {    // the same column every time
      const int im = e >= MH * BW, i = e - im * MH * BW;
      const float* row = sm.patch + im * CELLS + i / BW * MW + static_cast<int>(wx[0]) - l0;
      sm.mid[im][i] = wx[1] * row[0] + wx[2] * row[1] + (wx[3] * row[2] + wx[4] * row[3]);
    }
  __syncthreads();
  FF sum[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const int r = tid / BW + j * (THREADS / BW);
    if (y0 + r >= h || x0 + x >= w) continue;
    float s[2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      float t = 0.0f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int row = static_cast<int>(wy[j][0]) + k;
        float z;
        if (small) {
          const float* q = map + (im * S + row) * S + static_cast<int>(wx[0]);
          z = wx[1] * q[0] + wx[2] * q[1] + (wx[3] * q[2] + wx[4] * q[3]);
        } else {
          z = sm.mid[im][(row - m0) * BW + x];
        }
        t = fmaf(wy[j][k + 1], z, t);
      }
      s[im] = (t - mn[im]) * rng[im];
      s[im] = s[im] < 0.0f ? 0.0f : s[im] > 1.0f ? 1.0f : s[im];        // NaN stays
    }
    const float weight = fmaxf(s[0], s[1]);
    sum[0].add_prod(local[j] * similar(s[0], s[1], C_VS), weight);
    sum[1].add(weight);
  }
  if (reduce_blocks(sum, a.part + INT64_C(4) * n * tasks, task, tasks, a.counters + 1 + STEPS + n, sm.sums, &sm.flag)
      && tid == 0) {
    constexpr double eps = 2.220446049250313e-16;
    a.out[n] = (sum[0].value() + eps) / (sum[1].value() + eps);
  }
}

// --------------------------------------------------------------------------
// the launch of all steps
// --------------------------------------------------------------------------

__global__ void __launch_bounds__(THREADS) steps_kernel(Args a, int tiles) {
  __shared__ float2 tables[S];
  constexpr size_t FFTS = 2 * 2 * LINES * 16 * 17, POOL = (sizeof(PoolShared) + 7) / 8;
  __shared__ float2 smem[FFTS > POOL ? FFTS : POOL];
  __shared__ int held;
  tables[threadIdx.x] = a.roots[threadIdx.x];          // under way together with the ticket
  constexpr int per_pair[STEPS] = {ROW_TASKS, COL_TASKS, ROW_TASKS};
  int task = draw_ticket(a.counters, &held);
  int* done = a.counters + 1;
  const int N = a.s.n;
  if (task < per_pair[0] * N) {
    rows_task(task / per_pair[0], task % per_pair[0], a, tables, smem);
    end_step(done);
    return;
  }
  task -= per_pair[0] * N;
  if (task < per_pair[1] * N) {
    columns_task(task / per_pair[1], task % per_pair[1], a, tables, smem, done, per_pair[0] * N);
    end_step(done + 1);
    return;
  }
  task -= per_pair[1] * N;
  if (task < per_pair[2] * N) {
    wait_step(done, per_pair[0] * N);
    saliency_task(task / per_pair[2], task % per_pair[2], a, tables, smem, done + 1, per_pair[1] * N);
    end_step(done + 2);
    return;
  }
  task -= per_pair[2] * N;
  pool_task(task / tiles, task % tiles, tiles, a, done + 2, per_pair[2] * N, *reinterpret_cast<PoolShared*>(smem));
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// f: box decimation, incomplete windows dropped. k: 12 host doubles, input
// channels and a constant -> L, M, N on the 0..255 scale. q: likewise -> r, g, b
// in 0..1. tables: device floats, see _plan in vsi.py. out: N device doubles.
FA_API int fa_iqa_cuda_vsi(const void* x, const void* y, int dtype, int N, int C, int H, int W, int64_t sn,
                           int64_t sc, int64_t sh, int f, const double* k, const double* q,
                           const float* tables, double* out, void* work, int64_t* work_bytes, int device,
                           void* stream) {
  using namespace fa::iqa;
  if (N < 1 || f < 1 || H < f || W < f || (C != 1 && C != 3)) return FA_E_SHAPE;
  if (H > (1 << 21) || W > (1 << 21) || N > 16383) return FA_E_SHAPE;
  const int I = 2 * N;
  Args a{};
  a.f = f;
  a.h = H / f;
  a.w = W / f;
  const int64_t px = static_cast<int64_t>(a.h) * a.w;
  const int64_t tiles = static_cast<int64_t>(div_up(a.w, BW)) * div_up(a.h, BH);
  if (tiles * N > (1 << 30)) return FA_E_SHAPE;
  const int64_t n_zero = 1 + STEPS + N + INT64_C(6) * I;
  int64_t at = 0;
  const auto take = [&](int64_t bytes) { const int64_t o = at; at += (bytes + 255) / 256 * 256; return o; };
  const int64_t map = static_cast<int64_t>(S) * S * 4;
  const int64_t spectra = static_cast<int64_t>(N) * LINES * KX * S * 8;
  const int64_t o_zero = take(n_zero * 4), o_part = take(INT64_C(16) * N * tiles);
  const int64_t o_lab = take(I * 3 * map), o_map = take(I * map), o_x = take(spectra), o_y = take(spectra);
  const int64_t o_planes = take(I * 3 * px * 4);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = at;
    return FA_OK;
  }
  if (!x || !y || !k || !q || !tables || !out) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  char* base = static_cast<char*>(work);
  a.s = Shape{N, C, H, W, sn, sc, sh};
  for (int i = 0; i < 12; ++i) a.q[i / 4][i % 4] = static_cast<float>(q[i]);
  a.roots = reinterpret_cast<const float2*>(tables);
  a.lg = tables + 2 * S;
  a.centre = a.lg + (B + 1) * (B + 1);
  a.cell_y = a.centre + S;
  a.cell_x = a.cell_y + 2 * (S - 1);
  a.dec_y = a.cell_x + 2 * (S - 1);
  a.dec_x = a.dec_y + INT64_C(5) * a.h;
  a.counters = reinterpret_cast<int*>(base + o_zero);
  a.ab_ext = reinterpret_cast<unsigned int*>(a.counters + 1 + STEPS + N);
  a.map_ext = a.ab_ext + INT64_C(4) * I;
  a.part = reinterpret_cast<float*>(base + o_part);
  a.lab = reinterpret_cast<float*>(base + o_lab);
  a.map = reinterpret_cast<float*>(base + o_map);
  a.X = reinterpret_cast<float2*>(base + o_x);
  a.Y = reinterpret_cast<float2*>(base + o_y);
  a.planes = reinterpret_cast<float*>(base + o_planes);
  a.out = out;
  const Front F = make_front(a.s, f, 0, EDGE_CLAMP, a.h, a.w, 3, k);
  const dim3 grid(div_up(a.w, FRONT_W), div_up(a.h, FRONT_H), I);
  FA_IQA_DISPATCH(dtype, {
    with_piece<scalar_t>(f, [&](auto piece) {
      vsi_front_kernel<scalar_t, decltype(piece)><<<grid, FRONT_W * FRONT_H, 0, st>>>(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), F, a, n_zero);
    });
  })
  FA_LAUNCH_CHECK();
  steps_kernel<<<(2 * ROW_TASKS + COL_TASKS + tiles) * N, THREADS, 0, st>>>(a, static_cast<int>(tiles));
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
