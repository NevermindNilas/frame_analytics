// LPIPS (AlexNet) on the CPU. Direct convolution is 59 GMAC for a 1080p pair;
// Winograd on 8x8 tiles brings the multiplications down to 11:
//
//   conv1       11x11 with stride 4 is a 3x3 convolution of the 48 channels
//               (3 colours x 4 x 4 pixel phases) of a quarter-resolution grid:
//               F(6x6, 3x3)
//   conv2       F(4x4, 5x5), the same eight points
//   conv3..5    F(6x6, 3x3)
//
// or, on small images, F(3x3, 3x3) and, on tiny ones, F(2x2, 5x5).
//
// Tiles are multiplied three positions at a time, both images together: six rows
// of the GEMM kernel. AlexNet's activations are 60-90% zeros and cluster by
// channel, so a channel that is zero all over those six tiles is left out of the
// product: a tenth of the work in conv3, a third in conv5, more on flat content.
//
// conv1 and conv2 have weights small enough to stream past an L2-sized group of
// tiles, so a task runs transform, GEMM, inverse, ReLU, tap and max-pool for its
// group and leaves only the pooled cells behind. The transformed weights of
// conv3..5 (16-24 MB) would have to be re-read for every such group; those
// layers run phase by phase over a strip of tiles instead, one matrix per
// frequency point, sized to stay in the shared cache. The three advance
// together, so a layer reads its input while that is still in the cache and only
// a few tile rows of every activation are kept. An input of few tiles spends its
// time reading those weights, not multiplying: the set of the smaller tiles (10 MB
// at most per layer) then wins although it multiplies more. It is also the more
// accurate one, which counts where few positions are averaged: the large tiles
// lose twice what direct convolution does over the network, four times in conv1;
// the small ones lose less.
//
// A 3x3/2 pool window straddles tile groups: a pooled patch carries a leading
// halo row and column with this group's share of the neighbours' last cells,
// and the reader takes the maximum.

#include "iqa_cpu.h"

#include <mutex>

namespace fa {
namespace iqa {
namespace {

constexpr int WN = 8, WP = WN * WN;         // points per axis, per tile, at most
// ... of a tile with m outputs per axis: 3 and 6 for 3x3 kernels, 2 and 4 for 5x5
constexpr int points(int m) { return m == 3 ? 5 : m == 2 ? 6 : WN; }
constexpr float NORM_EPS = 1e-10f;
constexpr int64_t STRIP_FLOATS = 7 << 20;   // V + Z of a conv3..5 strip
constexpr int GT = 3;                       // tile positions per group
constexpr int MOST1 = 9, MOST2 = 6;         // blocks per conv1 and conv2 task: V + Z fit in L2

// --------------------------------------------------------------------------
// Winograd, points 0, +-1, +-2, +-1/2, inf. Every coefficient is exact.
// --------------------------------------------------------------------------

FA_INLINE void fwd8(const vf* x, int s, vf* o, int t) {
  const vf x0 = x[0], x1 = x[s], x2 = x[2 * s], x3 = x[3 * s];
  const vf x4 = x[4 * s], x5 = x[5 * s], x6 = x[6 * s], x7 = x[7 * s];
  const vf a = fnmadd(vf(4.25f), x4, x2 + x6), b = fnmadd(vf(4.25f), x3, x1 + x5);
  const vf c = fmadd(vf(0.25f), x2, fnmadd(vf(1.25f), x4, x6));
  const vf d = fmadd(vf(0.5f), x1, fnmadd(vf(2.5f), x3, x5 + x5));
  const vf e = fmadd(vf(4.0f), x2, fnmadd(vf(5.0f), x4, x6));
  const vf f = fmadd(vf(2.0f), x1, fnmadd(vf(2.5f), x3, vf(0.5f) * x5));
  o[0] = fmadd(vf(5.25f), x4 - x2, x0 - x6);
  o[t] = a + b;
  o[2 * t] = a - b;
  o[3 * t] = c + d;
  o[4 * t] = c - d;
  o[5 * t] = e + f;
  o[6 * t] = e - f;
  o[7 * t] = fmadd(vf(5.25f), x3 - x5, x7 - x1);
}

// points 0, +-1, 2, inf
FA_INLINE void fwd5(const vf* x, int s, vf* o, int t) {
  const vf x0 = x[0], x1 = x[s], x2 = x[2 * s], x3 = x[3 * s], x4 = x[4 * s];
  const vf two(2.0f), a = x3 - x1;
  o[0] = fmadd(two, x0 - x2, a);
  o[t] = fnmadd(two, x1, x3 - x2);
  o[2 * t] = fmadd(two, x1, fnmadd(vf(3.0f), x2, x3));
  o[3 * t] = a;
  o[4 * t] = fnmadd(two, a, x4 - x2);
}

// points 0, +-1, +-2, inf
FA_INLINE void fwd6(const vf* x, int s, vf* o, int t) {
  const vf x0 = x[0], x1 = x[s], x2 = x[2 * s], x3 = x[3 * s], x4 = x[4 * s], x5 = x[5 * s];
  const vf four(4.0f), five(5.0f);
  const vf a = fnmadd(four, x2, x4), b = fnmadd(four, x1, x3), c = x4 - x2, d = x3 - x1;
  o[0] = fmadd(four, x0, fnmadd(five, x2, x4));
  o[t] = a + b;
  o[2 * t] = a - b;
  o[3 * t] = c + (d + d);
  o[4 * t] = c - (d + d);
  o[5 * t] = fmadd(four, x1, fnmadd(five, x3, x5));
}

// M points out, for tiles of points(M)
template <int M>
FA_INLINE void inv(const vf* z, int s, vf* y, int t) {
  const vf a = z[s] + z[2 * s], b = z[s] - z[2 * s];
  if constexpr (M == 2) {
    const vf d = z[3 * s] - z[4 * s];
    y[0] = z[0] + a + (z[3 * s] + z[4 * s]);
    y[t] = z[5 * s] + b + (d + d);
  } else if constexpr (M == 3) {
    const vf c = z[3 * s];
    y[0] = z[0] + a + c;
    y[t] = b + (c + c);
    y[2 * t] = z[4 * s] + fmadd(vf(4.0f), c, a);
  } else {
    const vf c = z[3 * s] + z[4 * s], d = z[3 * s] - z[4 * s];
    const vf e = z[5 * s] + z[6 * s], f = z[5 * s] - z[6 * s];
    y[0] = z[0] + a + fmadd(vf(32.0f), e, c);
    y[t] = b + fmadd(vf(16.0f), f, d + d);
    y[2 * t] = a + fmadd(vf(8.0f), e, vf(4.0f) * c);
    if constexpr (M == 4) {
      y[3 * t] = z[7 * s] + b + fmadd(vf(4.0f), f, vf(8.0f) * d);
    } else {
      y[3 * t] = b + fmadd(vf(4.0f), f, vf(8.0f) * d);
      y[4 * t] = a + fmadd(vf(2.0f), e, vf(16.0f) * c);
      y[5 * t] = z[7 * s] + b + fmadd(vf(32.0f), d, f);
    }
  }
}

// --------------------------------------------------------------------------
// GEMM: Z[t][o] = sum_k V[t][k] W[o / 16][k][o % 16], k over a list of channels
//
// Sums restart every KC terms. Rounding in these sums is the largest error of the
// whole metric: runs of 16 rather than 64 take a third off it for 1% of the time.
// --------------------------------------------------------------------------

constexpr int KC = 16;

template <int R>
void ukernel(const float* FA_RESTRICT v, int64_t ldv, const float* FA_RESTRICT w,
             float* FA_RESTRICT z, int64_t ldz, const uint16_t* FA_RESTRICT idx, int K) {
  int k0 = 0;
  do {
    const int k1 = std::min(K, k0 + KC);
    vf a[R][2];
    for (int r = 0; r < R; ++r) a[r][0] = a[r][1] = vf(0.0f);
    for (int i = k0; i < k1; ++i) {
      const int64_t k = idx[i];
      const vf w0 = vf::load(w + 16 * k), w1 = vf::load(w + 16 * k + 8);
      for (int r = 0; r < R; ++r) {
        const vf b(v[r * ldv + k]);
        a[r][0] = fmadd(b, w0, a[r][0]);
        a[r][1] = fmadd(b, w1, a[r][1]);
      }
    }
    for (int r = 0; r < R; ++r) {
      float* o = z + r * ldz;
      if (k0) {
        a[r][0] = a[r][0] + vf::load(o);
        a[r][1] = a[r][1] + vf::load(o + 8);
      }
      a[r][0].store(o);
      a[r][1].store(o + 8);
    }
    k0 += KC;
  } while (k0 < K);
}

// Rows of V and Z are (tile, image) pairs; a tile row of tx tiles is div_up(tx,
// GT) groups, the last one possibly short. idx, cnt: active channels by group.
void gemm(const float* V, const float* W, float* Z, const uint16_t* idx, const int* cnt, int64_t g0,
          int64_t g1, int tx, int K, int O) {
  const int segs = (tx + GT - 1) / GT;
  for (int o = 0; o < O; o += 16, W += 16 * static_cast<int64_t>(K))
    for (int64_t g = g0; g < g1; ++g) {
      const int64_t t = g / segs * tx + g % segs * GT;
      const int rows = 2 * std::min<int>(GT, tx - static_cast<int>(g % segs) * GT);
      const float* v = V + 2 * t * K;
      float* z = Z + 2 * t * O + o;
      const uint16_t* ix = idx + g * K;
#if defined(FA_AVX2)
      if (rows == 6) ukernel<6>(v, K, W, z, O, ix, cnt[g]);
      else if (rows == 4) ukernel<4>(v, K, W, z, O, ix, cnt[g]);
      else ukernel<2>(v, K, W, z, O, ix, cnt[g]);
#else
      for (int r = 0; r < rows; r += 2) ukernel<2>(v + r * K, K, W, z + r * O, O, ix, cnt[g]);
#endif
    }
}

// Floats between consecutive points of a [point][t][channel] tensor. One tile
// touches all 64 points at once: an odd multiple of a cache line past a page
// keeps them in different L1 sets.
inline int64_t point_stride(int64_t T, int C) {
  const int64_t f = (T * C + 1023) / 1024 * 1024;
  return f + 5 * 16;
}

// in: Q x Q vectors (one group of 8 channels); out: V[p * ps]
template <int Q>
FA_INLINE void tile_fwd(const vf* in, float* V, int64_t ps) {
  const auto fwd = [](const vf* x, int st, vf* o) {
    if constexpr (Q == 5) fwd5(x, st, o, 1);
    else if constexpr (Q == 6) fwd6(x, st, o, 1);
    else fwd8(x, st, o, 1);
  };
  vf tmp[Q * Q], o[Q];
  for (int y = 0; y < Q; ++y) fwd(in + y * Q, 1, tmp + y * Q);
  for (int x = 0; x < Q; ++x) {
    fwd(tmp + x, Q, o);
    for (int y = 0; y < Q; ++y) o[y].store(V + (y * Q + x) * ps);
  }
}

// Z[p * ps] -> M x M outputs, bias and ReLU applied, at out[y * sy + x * sx]
template <int M>
FA_INLINE void tile_inv(const float* Z, int64_t ps, vf bias, float* out, int64_t sy, int64_t sx) {
  constexpr int Q = points(M);
  vf tmp[Q * M], in[Q], o[M];
  for (int y = 0; y < Q; ++y) {
    for (int x = 0; x < Q; ++x) in[x] = vf::load(Z + (y * Q + x) * ps);
    inv<M>(in, 1, tmp + y * M, 1);
  }
  for (int x = 0; x < M; ++x) {
    inv<M>(tmp + x, M, o, 1);
    for (int y = 0; y < M; ++y) {
      const vf v = o[y] + bias;
      select(v < vf(0.0f), vf(0.0f), v).store(out + y * sy + x * sx);   // keeps NaN
    }
  }
}

// --------------------------------------------------------------------------
// the tap: sum_c w_c (f0_c / n0 - f1_c / n1)^2, n = |f| + eps
//
// Accumulated from e = f0 - f1, so nearly identical images lose no digits and
// identical ones give exactly 0.
// --------------------------------------------------------------------------

// lane r of the result: the sum of the lanes of a[r]
FA_INLINE vf hsum8(const vf* a) {
#if defined(FA_AVX2)
  const __m256 p = _mm256_hadd_ps(_mm256_hadd_ps(a[0].v, a[1].v), _mm256_hadd_ps(a[2].v, a[3].v));
  const __m256 q = _mm256_hadd_ps(_mm256_hadd_ps(a[4].v, a[5].v), _mm256_hadd_ps(a[6].v, a[7].v));
  return _mm256_add_ps(_mm256_permute2f128_ps(p, q, 0x20), _mm256_permute2f128_ps(p, q, 0x31));
#else
  float t[VL], o[VL];
  for (int r = 0; r < VL; ++r) {
    a[r].store(t);
    o[r] = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
  }
  return vf::load(o);
#endif
}

// Sum of the tap over n positions in a row, C channels each. The norms come
// first: with fs the smaller-normed image's features, the difference of the unit
// vectors is e / n_larger - fs (n0 - n1) / (n0 n1), and no term of that is large
// next to the result, whatever the ratio of the norms.
double tap_row(const float* FA_RESTRICT f0, const float* FA_RESTRICT f1, const float* FA_RESTRICT lin,
               int C, int n) {
  double sum = 0.0;
  for (int x = 0; x < n; x += VL) {
    const int m = std::min(VL, n - x);
    const float* p0 = f0 + static_cast<int64_t>(x) * C;
    const float* p1 = f1 + static_cast<int64_t>(x) * C;
    vf q[4][VL];                                     // f0^2, f1^2, e (f0 + f1), l diff^2
    for (int r = 0; r < VL; ++r) q[0][r] = q[1][r] = q[2][r] = q[3][r] = vf(0.0f);
    for (int r = 0; r < m; ++r) {
      vf s0(0.0f), s1(0.0f), g(0.0f);
      for (int c = r * C; c < (r + 1) * C; c += VL) {
        const vf a = vf::load(p0 + c), b = vf::load(p1 + c);
        s0 = fmadd(a, a, s0);
        s1 = fmadd(b, b, s1);
        g = fmadd(a - b, a + b, g);
      }
      q[0][r] = s0;
      q[1][r] = s1;
      q[2][r] = g;
    }
    const vf zero(0.0f), one(1.0f), eps(NORM_EPS);
    const vf r0 = vsqrt(hsum8(q[0])), r1 = vsqrt(hsum8(q[1])), g = hsum8(q[2]);
    const vf i0 = one / (r0 + eps), i1 = one / (r1 + eps), swap = r0 < r1;
    float scale[VL], shift[VL];
    select(swap, i1, i0).store(scale);
    select(vabs(g) <= zero, zero, g / (r0 + r1) * i0 * i1).store(shift);   // 0 / 0 for two zero vectors
    const int first = movemask(swap);                // positions where image 0 has the smaller norm
    for (int r = 0; r < m; ++r) {
      const float* fs = first >> r & 1 ? p0 : p1;
      const vf vs(scale[r]), vk(shift[r]);
      vf d(0.0f);
      for (int c = 0; c < C; c += VL) {
        const int64_t i = static_cast<int64_t>(r) * C + c;
        const vf t = fnmadd(vk, vf::load(fs + i), (vf::load(p0 + i) - vf::load(p1 + i)) * vs);
        d = fmadd(vf::load(lin + c) * t, t, d);
      }
      q[3][r] = d;
    }
    sum += hsum(hsum8(q[3]));
  }
  return sum;
}

// --------------------------------------------------------------------------
// activations
// --------------------------------------------------------------------------

// [x or y][tile row, a ring][patch][sy + e][sx + e][c]; e = 1: with the pool
// halo. Tile rows count through the images of a batch.
struct Patches {
  float* p;
  int n;                 // image pairs
  int h, w, c;           // valid cells, channels
  int sy, sx, e;         // cells a patch owns
  int nx, ny;            // patches
  int ring;              // patch rows kept, of n * ny
  int64_t patch() const { return static_cast<int64_t>(sy + e) * (sx + e) * c; }
  int64_t size() const { return 2 * patch() * nx * ring; }
  // img: the pair's index, plus n for y
  float* at(int img, int py, int px) const {
    const int64_t row = (static_cast<int64_t>(img % n) * ny + py) % ring + (img >= n ? ring : 0);
    return p + (row * nx + px) * patch();
  }
  // cells [y0, y0 + ny) x [x0, x0 + nx) as a dense block, zero outside
  void gather(int img, int y0, int x0, int rows, int cols, float* FA_RESTRICT out) const {
    const size_t cb = sizeof(float) * c;
    for (int i = 0; i < rows; ++i) {
      const int y = y0 + i;
      float* o = out + static_cast<int64_t>(i) * cols * c;
      if (y < 0 || y >= h) {
        std::memset(o, 0, cb * cols);
        continue;
      }
      const int py = y / sy, ly = y - py * sy;
      const bool down = e && ly == sy - 1 && py + 1 < ny;
      for (int j = 0; j < cols;) {
        const int x = x0 + j;
        if (x < 0 || x >= w) {
          std::memset(o + static_cast<int64_t>(j) * c, 0, cb);
          ++j;
          continue;
        }
        const int px = x / sx, lx = x - px * sx;
        const int run = std::min(std::min(sx - lx, w - x), cols - j);
        const float* s = at(img, py, px) + (static_cast<int64_t>(ly + e) * (sx + e) + lx + e) * c;
        std::memcpy(o + static_cast<int64_t>(j) * c, s, cb * run);
        if (e) {
          const bool right = lx + run == sx && px + 1 < nx;
          const auto merge = [&](const float* q, int k) {
            float* d = o + static_cast<int64_t>(j + k) * c;
            for (int v = 0; v < c; v += VL) vmax(vf::load(d + v), vf::load(q + v)).store(d + v);
          };
          if (right) merge(at(img, py, px + 1) + static_cast<int64_t>(ly + 1) * (sx + 1) * c, run - 1);
          if (down) {
            const float* q = at(img, py + 1, px);
            for (int k = 0; k < run; ++k) merge(q + static_cast<int64_t>(lx + 1 + k) * c, k);
            if (right) merge(at(img, py + 1, px + 1), run - 1);
          }
        }
        j += run;
      }
    }
  }
};

// 3x3/2 max-pool of a block of rows x cols positions (both even) into a patch
void pool_patch(const float* FA_RESTRICT f, int rows, int cols, int C, const Patches& P,
                float* FA_RESTRICT out, float* FA_RESTRICT hmax) {
  const int64_t line = static_cast<int64_t>(P.sx + 1) * C;
  const auto down = [&](float* o, const float* a, int n) {
    for (int c = 0; c < n; c += VL) vmax(vf::load(o + c), vf::load(a + c)).store(o + c);
  };
  for (int y = 0; y < rows; ++y) {
    const float* r = f + static_cast<int64_t>(y) * cols * C;
    // even rows close one cell and open the next
    float* h = y & 1 ? hmax : out + (y / 2 + 1) * line;
    for (int cx = -1; cx < cols / 2; ++cx, h += C) {
      const float* a = r + static_cast<int64_t>(cx < 0 ? 0 : 2 * cx) * C;
      const float* b = cx < 0 ? a : a + C;
      const float* d = 2 * cx + 2 < cols ? r + static_cast<int64_t>(2 * cx + 2) * C : b;
      for (int c = 0; c < C; c += VL)
        vmax(vmax(vf::load(a + c), vf::load(b + c)), vf::load(d + c)).store(h + c);
    }
    if (y & 1) {
      down(out + (y / 2 + 1) * line, hmax, cols / 2 * C + C);
    } else {
      float* o = out + y / 2 * line;
      const float* n = out + (y / 2 + 1) * line;
      if (y == 0) std::memcpy(o, n, sizeof(float) * (cols / 2 * C + C));
      else down(o, n, cols / 2 * C + C);
    }
  }
}

inline int div_up(int a, int b) { return (a + b - 1) / b; }

struct Net {
  const float* w[5];     // [point][o / 16][k][16]
  const float* tab[5];   // bias[C], lin[C]
};

struct Input {
  int n, h, w;
  int64_t sn, sc, sh;
  float gain[3], off[3];   // normalised = gain * x + off
};

struct Work;
struct Rows;

// per-thread bump allocator over one persistent buffer
struct Arena {
  float* p;
  explicit Arena(int64_t floats) : p(thread_scratch<Work, float>(static_cast<size_t>(floats))) {}
  float* take(int64_t n) {
    float* r = p;
    p += (n + 15) / 16 * 16;
    return r;
  }
};

// --------------------------------------------------------------------------
// conv1 and conv2: everything about a group of tiles in one task
// --------------------------------------------------------------------------

// GEMM, inverse, tap and pool of a run of blocks of B x B outputs. V is ready: the
// blocks' tiles of M x M outputs in raster order. Returns the tap's sum
template <int B, int M>
double finish_run(const Net& net, int l, const float* V, int64_t vs, float* Z, int64_t zs, float* f,
                  const uint16_t* idx, const int* cnt, int blocks, int K, int O, int y0, int x0, int h,
                  int w, const Patches& P, int n, int N, int py, int px) {
  constexpr int S = B / M;
  const int cols = B * blocks, tx = S * blocks;      // positions, tiles in a row
  const float* tab = net.tab[l];
  for (int p = 0; p < points(M) * points(M); ++p)
    gemm(V + p * vs, net.w[l] + static_cast<int64_t>(p) * K * O, Z + p * zs, idx, cnt, 0,
         S * div_up(tx, GT), tx, K, O);
  const int64_t img = static_cast<int64_t>(B) * cols * O;
  for (int t = 0; t < 2 * S * tx; ++t) {
    const int u = t >> 1;
    float* o = f + (t & 1) * img + (static_cast<int64_t>(u / tx) * cols + u % tx) * M * O;
    for (int c = 0; c < O; c += VL)
      tile_inv<M>(Z + static_cast<int64_t>(t) * O + c, zs, vf::load(tab + c), o + c,
                  static_cast<int64_t>(cols) * O, O);
  }
  double s = 0.0;
  for (int y = 0; y < B && y0 + y < h; ++y) {
    const float* a = f + static_cast<int64_t>(y) * cols * O;
    s += tap_row(a, a + img, tab + O, O, std::min(cols, w - x0));
  }
  for (int i = 0; i < 2; ++i) pool_patch(f + i * img, B, cols, O, P, P.at(i * N + n, py, px), Z);
  return s;
}

// one pixel row, normalised; samples outside the image are 0
template <typename T>
void pixel_row(const T* p, int w, int x0, int n, float gain, float off, float* FA_RESTRICT out) {
  int i = 0;
  for (; i < n && x0 + i < 0; ++i) out[i] = 0.0f;
  const int m = std::min(n, w - x0);
  for (; i < m; ++i) out[i] = static_cast<float>(p[x0 + i]) * gain + off;
  for (; i < n; ++i) out[i] = 0.0f;
}

// M: outputs per axis of a tile, 6 or 3; tasks and patches count in blocks of 6
template <int M, typename T>
double conv1_task(const T* x, const T* y, const Input& in, const Net& net, int h, int w,
                  const Patches& P, int tg, int n, int ty, int g) {
  constexpr int B = 6, K = 48, O = 64, Q = points(M), NP = Q * Q, S = B / M;
  const int tx0 = g * tg, blocks = std::min(tg, div_up(w, B) - tx0), tx = S * blocks, TT = 2 * S * tx;
  const int px = 4 * B * blocks + 8;                 // pixels across the group
  const int64_t vs = point_stride(TT, K), zs = point_stride(TT, O);
  Arena a(vs * NP + zs * NP + 2LL * B * B * blocks * O + 32LL * px + 256);
  constexpr int GROUPS = S * (S * MOST1 / GT);
  uint16_t idx[K * GROUPS];                          // every channel of every group
  int cnt[GROUPS];
  for (int i = 0; i < K * GROUPS; ++i) idx[i] = static_cast<uint16_t>(i % K);
  std::fill(cnt, cnt + GROUPS, K);
  float* V = a.take(vs * NP);
  float* Z = a.take(zs * NP);
  float* f = a.take(2LL * B * B * blocks * O);
  float* rows = a.take(32LL * px);
  for (int i = 0; i < 2; ++i)
    for (int c = 0; c < 3; ++c) {
      const T* src = (i ? y : x) + n * in.sn + c * in.sc;
      for (int r = 0; r < 32; ++r) {
        const int yy = 4 * B * ty + r - 2;
        if (yy < 0 || yy >= in.h) std::memset(rows + r * px, 0, sizeof(float) * px);
        else pixel_row(src + yy * in.sh, in.w, 4 * B * tx0 - 2, px, in.gain[c], in.off[c], rows + r * px);
      }
      for (int t = 0; t < S * tx; ++t)
        for (int half = 0; half < 2; ++half) {       // phases (2 half + {0, 1}) x {0..3}
          const int y0 = t / tx * M, x0 = t % tx * M;
          vf v[NP];
          for (int gy = 0; gy < Q; ++gy) {
            const float* r0 = rows + static_cast<int64_t>(4 * (y0 + gy) + 2 * half) * px + 4 * x0;
            const float* r1 = r0 + px;
            for (int gx = 0; gx < Q; ++gx) {
#if defined(FA_AVX2)
              v[gy * Q + gx] = _mm256_insertf128_ps(
                  _mm256_castps128_ps256(_mm_loadu_ps(r0 + 4 * gx)), _mm_loadu_ps(r1 + 4 * gx), 1);
#else
              float q[VL];
              std::memcpy(q, r0 + 4 * gx, 16);
              std::memcpy(q + 4, r1 + 4 * gx, 16);
              v[gy * Q + gx] = vf::load(q);
#endif
            }
          }
          tile_fwd<Q>(v, V + static_cast<int64_t>(2 * t + i) * K + 16 * c + 8 * half, vs);
        }
    }
  return finish_run<B, M>(net, 0, V, vs, Z, zs, f, idx, cnt, blocks, K, O, B * ty, B * tx0, h, w, P, n,
                          in.n, ty, g);
}

// The channels with a bit set in any of the masks nz[tiles][C / 8]
int active(const uint8_t* nz, int tiles, int C, uint16_t* idx) {
  int n = 0;
  for (int c = 0; c < C; c += VL) {
    unsigned m = 0;
    for (int t = 0; t < tiles; ++t) m |= nz[(t * C + c) / VL];
    for (int b = 0; b < VL; ++b)
      if (m >> b & 1) idx[n++] = static_cast<uint16_t>(c + b);
  }
  return n;
}

// Forward transform of the tiles from (ty, tx) on, of images img0 and img1. V:
// the first one's row; nz[C / 8]: bits of the channels that are not all zero.
template <int M>
void fwd_tiles(const Patches& S, int img0, int img1, int ty, int tx, int tiles, int pad,
               float* tmp, float* V, int64_t vs, uint8_t* nz) {
  constexpr int Q = points(M);
  const int C = S.c, cols = M * tiles + Q - M;
  const int64_t img = static_cast<int64_t>(Q) * cols * C;
  S.gather(img0, M * ty - pad, M * tx - pad, Q, cols, tmp);
  S.gather(img1, M * ty - pad, M * tx - pad, Q, cols, tmp + img);
  for (int c = 0; c < C; c += VL) {
    vf any(0.0f);                                    // activations are >= 0, or NaN
    for (int t = 0; t < 2 * tiles; ++t) {
      const float* s = tmp + (t & 1) * img + static_cast<int64_t>(t >> 1) * M * C + c;
      vf v[Q * Q];
      for (int y = 0; y < Q; ++y)
        for (int x = 0; x < Q; ++x) {
          const vf a = vf::load(s + (static_cast<int64_t>(y) * cols + x) * C);
          v[y * Q + x] = a;
          any = any + a;
        }
      tile_fwd<Q>(v, V + static_cast<int64_t>(t) * C + c, vs);
    }
    nz[c / VL] = static_cast<uint8_t>(~movemask(any <= vf(0.0f)));
  }
}

// M: outputs per axis of a tile, 4 or 2; tasks and patches count in blocks of 4
template <int M>
double conv2_task(const Patches& in, const Net& net, const Patches& P, int tg, int N, int n, int ty, int g) {
  constexpr int B = 4, K = 64, O = 192, Q = points(M), NP = Q * Q, S = B / M;
  const int tx0 = g * tg, blocks = std::min(tg, div_up(in.w, B) - tx0), tx = S * blocks;
  const int64_t vs = point_stride(2 * S * tx, K), zs = point_stride(2 * S * tx, O);
  const int64_t nt = 2LL * Q * (M * GT + Q - M) * K, nf = 2LL * B * B * blocks * O;
  Arena a(vs * NP + zs * NP + std::max(nt, nf) + 256);
  float* V = a.take(vs * NP);
  float* Z = a.take(zs * NP);
  float* f = a.take(std::max(nt, nf));
  constexpr int GROUPS = S * (S * MOST2 / GT);
  uint16_t idx[K * GROUPS];
  int cnt[GROUPS], k = 0;
  for (int sy = 0; sy < S; ++sy)
    for (int t = 0; t < tx; t += GT, ++k) {
      uint8_t nz[K / VL];
      fwd_tiles<M>(in, n, N + n, S * ty + sy, S * tx0 + t, std::min(GT, tx - t), 2, f,
                   V + 2LL * (sy * tx + t) * K, vs, nz);
      cnt[k] = active(nz, 1, K, idx + k * K);
    }
  return finish_run<B, M>(net, 1, V, vs, Z, zs, f, idx, cnt, blocks, K, O, B * ty, B * tx0, in.h, in.w, P, n,
                          N, ty, g);
}

// --------------------------------------------------------------------------
// conv3..conv5: transform, GEMM and inverse as separate passes over a strip
// --------------------------------------------------------------------------

// V + Z of nr tile rows
inline int64_t wide_floats(const Patches& S, int O, int64_t nr, int m) {
  const int64_t t = 2 * nr * div_up(S.w, m);
  return points(m) * points(m) * (point_stride(t, S.c) + point_stride(t, O));
}

// Tile rows r0..r1 of one layer. D.p null: the last layer, whose activations
// only feed the tap.
template <int M>
int wide_layer(const Net& net, int l, const Patches& S, const Patches& D, int64_t r0, int64_t r1,
               float* VZ, double* score) {
  constexpr int NP = points(M) * points(M);
  const int K = S.c, O = D.c, h = S.h, w = S.w, N = S.n;
  const int tx = div_up(w, M), ty = div_up(h, M), segs = div_up(tx, GT);
  const float* tab = net.tab[l];
  const int nr = static_cast<int>(r1 - r0), groups = nr * segs;
  const int tiles = nr * tx;
  Buf<double> part(static_cast<size_t>(tiles));
  Buf<uint8_t> nz(static_cast<size_t>(tiles) * K / VL);
  Buf<uint16_t> idx(static_cast<size_t>(groups) * K);
  Buf<int> cnt(static_cast<size_t>(groups));
  const int64_t vs = point_stride(2LL * tiles, K), zs = point_stride(2LL * tiles, O);
  float* V = VZ;
  float* Z = VZ + NP * vs;
  int rc = parallel_for(tiles, [&](int64_t t) {
    const int64_t gr = r0 + t / tx;
    const int n = static_cast<int>(gr / ty);
    float* tmp = thread_scratch<Rows, float>(2ull * WP * 384);
    fwd_tiles<M>(S, n, N + n, static_cast<int>(gr % ty), static_cast<int>(t % tx), 1, 1, tmp,
              V + 2 * t * K, vs, nz.data() + t * K / VL);
  });
  if (rc != FA_OK) return rc;
  for (int g = 0; g < groups; ++g) {
    const int x = g % segs * GT;
    cnt[static_cast<size_t>(g)] = active(nz.data() + (static_cast<int64_t>(g / segs) * tx + x) * K / VL,
                                         std::min(GT, tx - x), K, idx.data() + static_cast<int64_t>(g) * K);
  }
  const int gb = groups <= 3 ? groups : div_up(groups, 2);
  const int nb = div_up(groups, gb);
  rc = parallel_for(static_cast<int64_t>(NP) * nb, [&](int64_t i) {
    const int64_t p = i / nb, g = i % nb * gb;
    gemm(V + p * vs, net.w[l] + p * K * O, Z + p * zs, idx.data(), cnt.data(), g,
         std::min<int64_t>(groups, g + gb), tx, K, O);
  });
  if (rc != FA_OK) return rc;
  rc = parallel_for(tiles, [&](int64_t t) {
    const int64_t gr = r0 + t / tx;
    const int x = static_cast<int>(t % tx), x0 = x * M;
    const int n = static_cast<int>(gr / ty), y = static_cast<int>(gr % ty), y0 = y * M;
    float* tmp = thread_scratch<Rows, float>(2ull * WP * 384);
    const float* side[2];
    for (int k = 0; k < 2; ++k) {
      float* o = D.p ? D.at(k * N + n, y, x) : tmp + k * M * M * O;
      side[k] = o;
      for (int c = 0; c < O; c += VL)
        tile_inv<M>(Z + (2 * t + k) * O + c, zs, vf::load(tab + c), o + c, static_cast<int64_t>(M) * O, O);
    }
    double s = 0.0;
    for (int yy = 0; yy < M && y0 + yy < h; ++yy) {
      const int64_t o = static_cast<int64_t>(yy) * M * O;
      s += tap_row(side[0] + o, side[1] + o, tab + O, O, std::min(M, w - x0));
    }
    part[static_cast<size_t>(t)] = s;
  });
  if (rc != FA_OK) return rc;
  for (int t = 0; t < tiles; ++t)
    score[(r0 + t / tx) / ty] += part[static_cast<size_t>(t)] / (static_cast<double>(h) * w);
  return FA_OK;
}

// One frame's worth of activations outlives the call: mapping and zeroing the
// pages again would be a sixth of a 1080p call. Larger frames, and callers that
// find the buffer in use, allocate their own.
constexpr size_t KEEP_FLOATS = 20u << 20;

class Frame {
 public:
  explicit Frame(size_t floats) : lock_(mutex(), std::defer_lock) {
    if (floats <= KEEP_FLOATS && lock_.try_lock()) {
      kept().resize(floats);
      p = kept().data();
    } else {
      own_.resize(floats);
      p = own_.data();
    }
  }
  Frame(const Frame&) = delete;
  Frame& operator=(const Frame&) = delete;
  float* p;

 private:
  static std::mutex& mutex() { static std::mutex m; return m; }
  static Buf<float>& kept() { static Buf<float> b; return b; }
  std::unique_lock<std::mutex> lock_;
  Buf<float> own_;
};

// Outputs per axis of a tile: m1 in conv1, m2 in conv2, M in conv3..5
template <int M, typename T>
int run(const T* x, const T* y, const Input& in, const Net& net, int m1, int m2, float* out) {
  const int N = in.n;
  const int h1 = (in.h + 4 - 11) / 4 + 1, w1 = (in.w + 4 - 11) / 4 + 1;
  const int h2 = (h1 - 3) / 2 + 1, w2 = (w1 - 3) / 2 + 1;
  const int h3 = (h2 - 3) / 2 + 1, w3 = (w2 - 3) / 2 + 1;
  if (h3 < 1 || w3 < 1) return FA_E_SHAPE;
  // blocks per task, fewer on small images to keep threads busy; never more than a
  // row has, a patch is that wide
  const auto run_of = [&](int ny, int nx, int most) {
    return std::min(std::min(most, nx), GT * std::max(1, ny * nx * N / (GT * 6 * num_threads())));
  };
  const int tg1 = run_of(div_up(h1, 6), div_up(w1, 6), MOST1), tg2 = run_of(div_up(h2, 4), div_up(w2, 4), MOST2);
  Buf<double> score(static_cast<size_t>(N));
  std::fill(score.data(), score.data() + N, 0.0);

  const auto patches = [N](int h, int w, int c, int sy, int sx, int e, int nx, int ny) {
    return Patches{nullptr, N, h, w, c, sy, sx, e, nx, ny, N * ny};
  };
  Patches p1 = patches(h2, w2, 64, 3, 3 * tg1, 1, div_up(div_up(w1, 6), tg1), div_up(h1, 6));
  Patches p2 = patches(h3, w3, 192, 2, 2 * tg2, 1, div_up(div_up(w2, 4), tg2), div_up(h2, 4));
  Patches f3 = patches(h3, w3, 384, M, M, 0, div_up(w3, M), div_up(h3, M));
  Patches f4 = f3, f5 = f3;
  f4.c = f5.c = 256;
  const int64_t rows = static_cast<int64_t>(N) * f3.ny;

  // tile rows of conv3 and conv4 at a time; conv5 has room for a few more
  int64_t step = 1;
  while (step < rows && wide_floats(f3, 256, step + 1, M) <= STRIP_FLOATS) ++step;
  const int64_t nvz = std::max(wide_floats(f3, 256, step, M), wide_floats(p2, 384, step, M));
  int64_t most5 = step;
  while (most5 < rows && wide_floats(f4, 256, most5 + 1, M) <= nvz) ++most5;
  // a row above the strip and one the next layer has not reached yet
  f3.ring = f4.ring = static_cast<int>(std::min(rows, step + 2));

  // conv1's output lives where V and Z will be, unless the image is so large
  // that conv1 and conv2 also go in bands of rows
  const bool bands = N == 1 && p1.size() > 2 * STRIP_FLOATS;
  if (bands) {
    p1.ring = static_cast<int>(std::min<int64_t>(p1.ny, std::max<int64_t>(16, STRIP_FLOATS / (p1.size() / p1.ny))));
    p2.ring = std::min(p2.ny, 3 * p1.ring / 4 + 6);
  }
  const int64_t n1 = p1.size(), na = bands ? n1 + nvz : std::max(n1, nvz);
  Frame frame(static_cast<size_t>(na + p2.size() + f3.size() + f4.size()));
  p1.p = frame.p;
  float* VZ = frame.p + (bands ? n1 : 0);
  p2.p = frame.p + na;
  f3.p = p2.p + p2.size();
  f4.p = f3.p + f3.size();

  const auto layer = [&](const Patches& P, int r0, int r1, double cells, auto&& task) {
    const int64_t per = static_cast<int64_t>(P.nx) * (r1 - r0);
    Buf<double> part(static_cast<size_t>(N * per + 1));
    const int rc = parallel_for(N * per, [&](int64_t i) {
      const int j = static_cast<int>(i % per);
      part[static_cast<size_t>(i)] = task(static_cast<int>(i / per), r0 + j / P.nx, j % P.nx);
    });
    if (rc != FA_OK) return rc;
    for (int64_t i = 0; i < N * per; ++i) score[static_cast<size_t>(i / per)] += part[static_cast<size_t>(i)] / cells;
    return static_cast<int>(FA_OK);
  };
  // conv3..5 as far as conv3's input allows. A tile row reads one row of cells
  // of the next, unless it is an image's last.
  int64_t d3 = 0, d4 = 0, d5 = 0;
  const auto ready = [&](int64_t done) { return done % f3.ny ? done - 1 : done; };
  const auto advance = [&](int64_t avail) {
    int rc = FA_OK;
    while (rc == FA_OK && d3 < avail) {
      const int64_t a = std::min(avail, d3 + step);
      rc = wide_layer<M>(net, 2, p2, f3, d3, a, VZ, score.data());
      d3 = a;
      for (const int64_t e = ready(d3); rc == FA_OK && d4 < e;) {
        const int64_t b = std::min(e, d4 + step);
        rc = wide_layer<M>(net, 3, f3, f4, d4, b, VZ, score.data());
        d4 = b;
        for (const int64_t q = ready(d4); rc == FA_OK && d5 < q;) {
          const int64_t c = std::min(q, d5 + most5);
          rc = wide_layer<M>(net, 4, f4, f5, d5, c, VZ, score.data());
          d5 = c;
        }
      }
    }
    return rc;
  };
  for (int a = 0, b = 0; b < p2.ny;) {
    // conv2's tile row t starts in patch row (4 t - 2) / 3 of its input and
    // reads up to pooled row 4 t + 5, which the patch after may complete
    const int a1 = bands && a ? std::min(p1.ny, std::max(4 * b - 2, 0) / 3 + p1.ring) : std::min(p1.ny, p1.ring);
    int rc = layer(p1, a, a1, static_cast<double>(h1) * w1, [&](int n, int ty, int g) {
      return (m1 == 3 ? conv1_task<3, T> : conv1_task<6, T>)(x, y, in, net, h1, w1, p1, tg1, n, ty, g);
    });
    if (rc != FA_OK) return rc;
    a = a1;
    int b1 = b;
    while (b1 < p2.ny && (a == p1.ny || (4 * b1 + 5) / 3 + 1 < a)) ++b1;
    rc = layer(p2, b, b1, static_cast<double>(h2) * w2, [&](int n, int ty, int g) {
      return (m2 == 2 ? conv2_task<2> : conv2_task<4>)(p1, net, p2, tg2, N, n, ty, g);
    });
    b = b1;
    // likewise conv3: up to pooled row M (t + 1)
    if (rc == FA_OK) rc = advance(b == p2.ny ? rows : std::max(2 * b - 4, 0) / M);
    if (rc != FA_OK) return rc;
  }
  for (int i = 0; i < N; ++i) out[i] = static_cast<float>(score[static_cast<size_t>(i)]);
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// consts: 10 host pointers, the transformed weights of conv1..conv5 and then
// {bias, lin} per layer; frame_analytics/perceptual.py builds them once.
// tile: three decimal digits, the outputs per axis the weights of conv1 (3 or 6),
// conv2 (2 or 4) and conv3..5 (3 or 6) are for.
// out: N floats.
FA_API int fa_iqa_cpu_lpips(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                            int64_t sn, int64_t sc, int64_t sh, double L, int tile,
                            const void* const* consts, float* out) {
  using namespace fa::iqa;
  if (N < 1 || C != 3 || H < 32 || W < 32) return FA_E_SHAPE;
  const int m1 = tile / 100, m2 = tile / 10 % 10, m3 = tile % 10;
  if (!x || !y || !consts || !out || (m1 != 3 && m1 != 6) || (m2 != 2 && m2 != 4) || (m3 != 3 && m3 != 6))
    return FA_E_ARG;
  // the last rows and columns the stride never reaches: a NaN there is no one's,
  // but every output of a tile sees all of the tile's input
  H = std::min(H, (H - 7) / 4 * 4 + 9);
  W = std::min(W, (W - 7) / 4 * 4 + 9);
  Input in{N, H, W, sn, sc, sh, {0, 0, 0}, {0, 0, 0}};
  const double shift[3] = {-0.030, -0.088, -0.188}, scale[3] = {0.458, 0.448, 0.450};
  for (int c = 0; c < 3; ++c) {
    in.gain[c] = static_cast<float>(2.0 / (L * scale[c]));
    in.off[c] = static_cast<float>((-1.0 - shift[c]) / scale[c]);
  }
  Net net;
  for (int l = 0; l < 5; ++l) {
    net.w[l] = static_cast<const float*>(consts[l]);
    net.tab[l] = static_cast<const float*>(consts[5 + l]);
  }
  FA_IQA_TRY(FA_IQA_DISPATCH(dtype, {
    // a batch in parts of about one 1080p frame: memory does not grow with N
    const int step = static_cast<int>(std::max<int64_t>(1, (int64_t{1} << 21) / (static_cast<int64_t>(H) * W)));
    for (int n = 0; n < N; n += step) {
      in.n = std::min(step, N - n);
      const scalar_t* xn = static_cast<const scalar_t*>(x) + n * sn;
      const scalar_t* yn = static_cast<const scalar_t*>(y) + n * sn;
      const int rc = (m3 == 3 ? run<3, scalar_t> : run<6, scalar_t>)(xn, yn, in, net, m1, m2, out + n);
      if (rc != FA_OK) return rc;
    }
    return FA_OK;
  }))
  return FA_E_INTERNAL;
}

}  // extern "C"
