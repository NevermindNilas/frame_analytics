// NLPD on CUDA: one kernel per pyramid level, which reads the level, writes
// the next one and reduces the normalised band difference.
//
// Per level and plane the metric is
//   lo   = 5x5 low-pass of cur, stride 2               (the next level)
//   band = cur - lowpass(bilinear_up(lo))
//   z    = band / (P * |band| + sigma)                 (four taps: N W E S)
//   mse  = mean (z_x - z_y)^2
// Every step but the last is separable, and upsample + low-pass together are,
// per axis, a 4-tap filter on lo with position dependent taps (axis_taps).
//
// A thread owns two columns of the level, i.e. one column of lo, and walks
// down the rows two at a time. Vertical neighbours live in register rings;
// horizontal ones are exchanged through shared memory, all three exchanges of
// a step behind a single barrier: what a step writes is the previous step's
// result, and two alternating buffers let readers of one step overlap the
// writers of the next. Everything that depends on the row only (taps, row
// offsets, masks) comes from a table the block fills first, which keeps
// integer work, half as fast as float32 here, out of the loop.
//
// Two things the band does not see are taken out for accuracy: every plane is
// offset by its first pixel, which keeps the subtraction above from cancelling
// larger numbers than it has to (unless that pixel is far out of range, where
// it would do the opposite), and the input stays in its own units (scaling
// sigma by the data range L gives the same z as dividing every pixel by L).

#include "pyramid_cuda.h"

#include <type_traits>

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_LEVELS = 6;
constexpr int BX = 128;            // threads; a halo of three where tiles meet
constexpr int HALO = 3, OWN = BX - 2 * HALO;
constexpr int RING = 5;            // steps the register rings span, and the unroll
constexpr int LEAD = 8;            // steps of a tile beyond the row pairs it owns
constexpr int MAX_STEPS = 70;

constexpr float K0 = 0.05f, K1 = 0.25f, K2 = 0.4f;

// reflect, clamped: tiles also touch rows and columns that carry no weight
__device__ __forceinline__ int reflect(int i, int n) {
  i = abs(i);
  return max(min(i, 2 * (n - 1) - i), 0);
}

// Low-pass (reflect padding) of the align_corners upsample of lo, n samples
// wide, at sample i: weights of lo[base .. base + 3].
//
// Position i maps to i * (ceil(n/2) - 1) / (n - 1) = i / 2 - i * e with
// e = 0 for odd n and 1 / (2 (n - 1)) for even n, so even i = 2m interpolates
// lo[m - 1], lo[m] (weights ie, 1 - ie) and odd i = 2m + 1 lo[m], lo[m + 1]
// (1/2 + ie, 1/2 - ie), without a division or a floor whose rounding could
// matter.
__device__ __forceinline__ float4 axis_taps(int i, int n, int base) {
  const float e = (n & 1) ? 0.0f : 0.5f / static_cast<float>(n - 1);
  const float d = static_cast<float>(i) * e;
  float4 w = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (i >= 2 && i < n - 2) {
    if (i & 1) {
      w.x = fmaf(K0, 0.5f + (d - 2.0f * e), K1 * (d - e));
      w.z = fmaf(K0, 0.5f + (d + 2.0f * e), fmaf(K1, 1.0f - (d + e), K2 * (0.5f - d)));
      w.w = K0 * (0.5f - (d + 2.0f * e));
      w.y = 1.0f - (w.x + w.z + w.w);          // the taps sum to 1 as well as they can
    } else {
      w.x = K0 * (d - 2.0f * e);
      w.y = fmaf(K0, 1.0f - (d - 2.0f * e), fmaf(K1, 0.5f + (d - e), K2 * d));
      w.w = fmaf(K1, 0.5f - (d + e), K0 * (1.0f - (d + 2.0f * e)));
      w.z = 1.0f - (w.x + w.y + w.w);
      if (base == (i >> 1) - 1) w = make_float4(w.y, w.z, w.w, 0.0f);   // odd n: w.x is 0
    }
  } else if (i >= 0 && i < n) {                                         // mirrored taps
#pragma unroll 1
    for (int t = -2; t <= 2; ++t) {
      const float k = t == 0 ? K2 : ((t & 1) ? K1 : K0);
      const int q = reflect(i + t, n);
      const int at = ((q - 1) >> 1) - base;                             // lower lo sample
      const float up = ((q & 1) ? 0.5f : 1.0f) - static_cast<float>(q) * e;
      const float hi = k * up, lo = k * (1.0f - up);
      w.x += (at == 0 ? lo : 0.0f) + (at == -1 ? hi : 0.0f);
      w.y += (at == 1 ? lo : 0.0f) + (at == 0 ? hi : 0.0f);
      w.z += (at == 2 ? lo : 0.0f) + (at == 1 ? hi : 0.0f);
      w.w += (at == 3 ? lo : 0.0f) + (at == 2 ? hi : 0.0f);
    }
  }
  return w;
}

__device__ __forceinline__ float low5(float a, float b, float c, float d, float e) {
  return fmaf(K0, a + e, fmaf(K1, b + d, K2 * c));
}

struct Level { float north, west, east, south, sigma; };

// Two consecutive samples as loaded, converted on use: a load is issued one
// step ahead, so that its latency overlaps the current step's work. A: aligned
// to both.
template <int A, typename T> struct Two {
  T v[2];
  __device__ __forceinline__ void load(const T* p) { v[0] = p[0]; v[1] = p[1]; }
  __device__ __forceinline__ float a() const { return ld(v, 0); }
  __device__ __forceinline__ float b() const { return ld(v, 1); }
};
template <typename T> struct Two<1, T> {                 // float32
  float2 v;
  __device__ __forceinline__ void load(const T* p) { v = *reinterpret_cast<const float2*>(p); }
  __device__ __forceinline__ float a() const { return v.x; }
  __device__ __forceinline__ float b() const { return v.y; }
};
template <> struct Two<1, unsigned char> {
  unsigned short v;
  __device__ __forceinline__ void load(const unsigned char* p) {
    v = *reinterpret_cast<const unsigned short*>(p);
  }
  __device__ __forceinline__ float a() const { return static_cast<float>(v & 0xff); }
  __device__ __forceinline__ float b() const { return static_cast<float>(v >> 8); }
};
template <> struct Two<1, half_t> {
  unsigned int v;
  __device__ __forceinline__ void load(const half_t* p) { v = *reinterpret_cast<const unsigned int*>(p); }
  __device__ __forceinline__ float a() const { return ld(reinterpret_cast<const half_t*>(&v), 0); }
  __device__ __forceinline__ float b() const { return ld(reinterpret_cast<const half_t*>(&v), 1); }
};
template <> struct Two<1, bf16_t> {
  unsigned int v;
  __device__ __forceinline__ void load(const bf16_t* p) { v = *reinterpret_cast<const unsigned int*>(p); }
  __device__ __forceinline__ float a() const { return __uint_as_float(v << 16); }
  __device__ __forceinline__ float b() const { return __uint_as_float(v & 0xffff0000u); }
};

// What a step needs to know about its rows. Step n loads row pair n, makes lo
// row n - 1 and band pair n - 4, and normalises pair n - 5.
struct Row {
  float4 w0, w1;                   // vertical taps of the two rows of pair n - 4
  float m0, m1;                    // do the rows of pair n - 5 count?
  int edge;                        // ... and mirror: 1 the first is row 0, 2 the second is,
                                   //     4 the second is the last row
  int write;                       // element offset of lo row n - 1 if this tile's, or -1
  int64_t r0, r1;                     // byte offsets of the rows of pair n
};

// score = (sum_j mse_j^0.3)^(1 / 0.6)
struct Plan {
  int levels;
  Track track[MAX_LEVELS];         // sum of squared differences
  double inv[MAX_LEVELS];          // 1 / samples per image
};

// Double-precision roots from a float guess and one Newton step whose
// correction only needs float precision: a dozen FP64 operations against the
// hundreds of pow().
__device__ __forceinline__ double pow_3_10(double m) {
  const float f = static_cast<float>(m);
  if (!(f > 1e-30f && f < 1e30f)) return pow(m, 0.3);
  const double y = powf(f, 0.3f), s = 1.0f / f;          // m^3 is out of float's range
  const double y2 = y * y, y4 = y2 * y2, t = m * s;
  const double q = (y4 * s) * (y4 * s) * (y2 * s);       // y^10 / f^3, about 1
  const float r = static_cast<float>(t * t * t - q) / static_cast<float>(q);
  return y + y * static_cast<double>(0.1f * r);
}
__device__ __forceinline__ double pow_5_3(double v) {
  const float f = static_cast<float>(v);
  if (!(f > 1e-6f && f < 1e6f)) return pow(v, 1.0 / 0.6);
  const double z = powf(f, 5.0f / 3.0f);
  const double z3 = z * z * z, v2 = v * v;
  const float r = static_cast<float>(v2 * v2 * v - z3) / static_cast<float>(z3);
  return z + z * static_cast<double>(r * (1.0f / 3.0f));
}

// Row pair q holds rows 2q + o and 2q + o + 1, with o = -1 for odd H: the
// newest five rows are then lo's window for either parity. Columns likewise.
// A tile owns pairs q0 .. q0 + th - 1.
template <typename T, int A>
__global__ __launch_bounds__(BX) void level_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape s, int H, int W, Level lv, int th,
    float2* partials, int64_t first, float* __restrict__ nx, float* __restrict__ ny, int ns, Plan p,
    Final fin) {
  // per buffer: vertical low-pass of cur (x0 x1 y0 y1 -> xy of column 0, xy
  // of column 1), upsampled lo column (xy of row 0, xy of row 1), |band| of
  // column 0 and of column 1 (likewise)
  constexpr int LINE = BX + 4, V = 0, U = LINE, A0 = 2 * LINE, A1 = 3 * LINE;
  __shared__ float4 xch[2][4 * LINE];
  __shared__ Row table[MAX_STEPS + 1];
  __shared__ float2 smem[32];
  __shared__ unsigned int flag;

  const int tx = threadIdx.x;
  const int H2 = (H + 1) / 2, W2 = (W + 1) / 2, oy = -(H & 1), ox = -(W & 1);
  const int k = blockIdx.x * OWN + tx;       // lo column
  const int q0 = blockIdx.y * th, q1 = min(q0 + th, H2);
  const int steps = (q1 - q0 + LEAD + RING - 1) / RING * RING;   // <= th + LEAD
  const int c0 = 2 * k + ox;
  const bool own = k < W2 && (tx >= HALO || blockIdx.x == 0) &&
                   (tx < BX - HALO || blockIdx.x + 1 == gridDim.x);

  for (int i = tx; i <= steps; i += BX) {
    const int n = q0 - 3 + i, i0 = 2 * (n - 5) + oy;
    const bool in = n - 5 >= q0 && n - 5 < q1;
    Row* r = table + i;
    r->w0 = axis_taps(2 * (n - 4) + oy, H, n - 6);
    r->w1 = axis_taps(2 * (n - 4) + oy + 1, H, n - 5);
    r->m0 = in && i0 >= 0 ? 1.0f : 0.0f;
    r->m1 = in ? 1.0f : 0.0f;
    r->edge = (i0 == 0 ? 1 : 0) | (i0 + 1 == 0 ? 2 : 0) | (i0 + 1 == H - 1 ? 4 : 0);
    r->write = nx && n - 1 >= q0 && n - 1 < q1 ? (n - 1) * ns : -1;
    r->r0 = reflect(2 * n + oy, H) * (s.sh * static_cast<int64_t>(sizeof(T)));
    r->r1 = reflect(2 * n + oy + 1, H) * (s.sh * static_cast<int64_t>(sizeof(T)));
  }
#pragma unroll
  for (int b = 0; b < 2; ++b)                // slots outside the block or the image stay zero
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      xch[b][a * LINE + tx + 2] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (tx < 4) xch[b][a * LINE + (tx < 2 ? tx : BX + tx)] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }

  const float4 wa = axis_taps(c0, W, k - 2), wb = axis_taps(c0 + 1, W, k - 1);
  // Image edges. An even width mirrors by filling the exchange slots just
  // outside: 1 first lo column, 2 the last, 4 the one before it. An odd one
  // has an invisible column in the first pair: 8.
  // The shuffle by nothing stops the compiler from recomputing it every step.
  const bool in = k < W2;
  const int cedge = __shfl_down_sync(
      0xffffffffu, (k == 0 ? (ox ? 8 : 1) : 0) | (k == W2 - 1 ? 2 : 0) | (k == W2 - 2 ? 4 : 0), 0);

  // columns outside the image are read from inside and never used
  const int64_t base = s.at(blockIdx.z / s.c, blockIdx.z % s.c, 0, max(min(c0, W - 2), 0));
  const int64_t corner = s.at(blockIdx.z / s.c, blockIdx.z % s.c, 0, 0);
  float zx = ld(x, corner), zy = ld(y, corner);
  if (!(fabsf(zx) <= 64.0f * lv.sigma)) zx = 0.0f;     // sigma is L / 56 .. L / 3.6
  if (!(fabsf(zy) <= 64.0f * lv.sigma)) zy = 0.0f;
  const char* xb = reinterpret_cast<const char*>(x + base);
  const char* yb = reinterpret_cast<const char*>(y + base);
  const int64_t lob = static_cast<int64_t>(blockIdx.z) * H2 * ns + k;
  float* nxb = nx + lob;
  float* nyb = ny + lob;

  // rings by step: rows of cur [row][col][image], lo [image], band and |band|
  float cur[RING][2][2][2], lo[RING][2], bd[RING][2][2][2], ab[RING][2][2][2];
#pragma unroll
  for (int i = 0; i < RING; ++i) {
    lo[i][0] = lo[i][1] = 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = j >> 2, c = (j >> 1) & 1, im = j & 1;
      cur[i][r][c][im] = bd[i][r][c][im] = ab[i][r][c][im] = 0.0f;
    }
  }
  FF acc[1] = {{0.0f, 0.0f}};
  float4 *pa = &xch[0][tx + 2], *pb = &xch[1][tx + 2];
  __syncthreads();

  Two<A, T> ahead[2][2];                     // the next pair: [row][image]
  const auto fetch = [&](const Row* r) {
    const int64_t d0 = r->r0, d1 = r->r1;
    ahead[0][0].load(reinterpret_cast<const T*>(xb + d0));
    ahead[0][1].load(reinterpret_cast<const T*>(yb + d0));
    ahead[1][0].load(reinterpret_cast<const T*>(xb + d1));
    ahead[1][1].load(reinterpret_cast<const T*>(yb + d1));
  };
  fetch(table);

  for (int i0 = 0; i0 < steps; i0 += RING) {
#pragma unroll
    for (int u = 0; u < RING; ++u) {
#define SLOT(D) ((u + RING - (D)) % RING)
      const Row* row = table + i0 + u;
      float4* px = (u & 1) ? pb : pa;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float(&c)[2][2] = cur[SLOT(0)][r];
        c[0][0] = ahead[r][0].a() - zx; c[1][0] = ahead[r][0].b() - zx;
        c[0][1] = ahead[r][1].a() - zy; c[1][1] = ahead[r][1].b() - zy;
        if (!A && (cedge & 8)) {               // read columns 0, 1; column 0 goes second
          c[1][0] = c[0][0];
          c[1][1] = c[0][1];
        }
      }
      fetch(row + 1);
      float v[2][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = j >> 1, im = j & 1;
        v[c][im] = low5(cur[SLOT(2)][1][c][im], cur[SLOT(1)][0][c][im], cur[SLOT(1)][1][c][im],
                        cur[SLOT(0)][0][c][im], cur[SLOT(0)][1][c][im]);
      }
      const float4 w0 = row->w0, w1 = row->w1;
      // lo rows q - 2 .. q + 2 = n - 6 .. n - 2; n - 6 is still in slot(6) = slot(1)
      float t[2][2];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        const float l0 = lo[SLOT(1)][im], l1 = lo[SLOT(0)][im], l2 = lo[SLOT(4)][im],
                    l3 = lo[SLOT(3)][im], l4 = lo[SLOT(2)][im];
        t[0][im] = fmaf(w0.x, l0, fmaf(w0.y, l1, fmaf(w0.z, l2, w0.w * l3)));
        t[1][im] = fmaf(w1.x, l1, fmaf(w1.y, l2, fmaf(w1.z, l3, w1.w * l4)));
      }
      float(&ac)[2][2][2] = ab[SLOT(1)];
      if (in) {
        const float4 sv = make_float4(v[0][0], v[0][1], v[1][0], v[1][1]);
        const float4 a0 = make_float4(ac[0][0][0], ac[0][0][1], ac[1][0][0], ac[1][0][1]);
        const float4 a1 = make_float4(ac[0][1][0], ac[0][1][1], ac[1][1][0], ac[1][1][1]);
        px[V] = sv;
        px[U] = make_float4(t[0][0], t[0][1], t[1][0], t[1][1]);
        px[A0] = a0;
        px[A1] = a1;
        if (cedge) {
          if (cedge & 1) { px[V - 1] = sv; px[A1 - 1] = a1; }
          if (cedge & 2) {
            *reinterpret_cast<float2*>(&px[V + 1].x) = make_float2(sv.x, sv.y);
            px[A0 + 1] = a0;
          }
          if (cedge & 4) *reinterpret_cast<float2*>(&px[V + 2].z) = make_float2(sv.z, sv.w);
        }
      }
      __syncthreads();

      const float4 state = *reinterpret_cast<const float4*>(&row->m0);
      {                                      // lo row n - 1
        float2 l = *reinterpret_cast<const float2*>(&px[V - 1].z);
        const float4 r = px[V + 1];
        if (!A && (cedge & 8)) {             // columns -2, -1 are 2, 1
          l = make_float2(r.z, r.w);
          v[0][0] = r.x;
          v[0][1] = r.y;
        }
        const float vx = low5(l.x, v[0][0], v[1][0], r.x, r.z);
        const float vy = low5(l.y, v[0][1], v[1][1], r.y, r.w);
        lo[SLOT(1)][0] = vx;
        lo[SLOT(1)][1] = vy;
        const int o = __float_as_int(state.w);
        if (own && o >= 0) {
          nxb[o] = vx;
          nyb[o] = vy;
        }
      }
      float(&bn)[2][2][2] = bd[SLOT(0)];     // band pair n - 4
      float(&an)[2][2][2] = ab[SLOT(0)];
      {
        const float4 a = px[U - 2], c = px[U - 1], e = px[U + 1], f = px[U + 2];
        const float(&p)[2][2][2] = cur[SLOT(4)];
#define FA_H(W_, P0, P1, P2, P3) fmaf(W_.x, P0, fmaf(W_.y, P1, fmaf(W_.z, P2, W_.w * (P3))))
        bn[0][0][0] = p[0][0][0] - FA_H(wa, a.x, c.x, t[0][0], e.x);
        bn[0][0][1] = p[0][0][1] - FA_H(wa, a.y, c.y, t[0][1], e.y);
        bn[1][0][0] = p[1][0][0] - FA_H(wa, a.z, c.z, t[1][0], e.z);
        bn[1][0][1] = p[1][0][1] - FA_H(wa, a.w, c.w, t[1][1], e.w);
        bn[0][1][0] = p[0][1][0] - FA_H(wb, c.x, t[0][0], e.x, f.x);
        bn[0][1][1] = p[0][1][1] - FA_H(wb, c.y, t[0][1], e.y, f.y);
        bn[1][1][0] = p[1][1][0] - FA_H(wb, c.z, t[1][0], e.z, f.z);
        bn[1][1][1] = p[1][1][1] - FA_H(wb, c.w, t[1][1], e.w, f.w);
#undef FA_H
#pragma unroll
        for (int j = 0; j < 8; ++j)
          an[j >> 2][(j >> 1) & 1][j & 1] = fabsf(bn[j >> 2][(j >> 1) & 1][j & 1]);
      }
      const float4 wl = px[A1 - 1], er = px[A0 + 1];
      const float west[2][2] = {{wl.x, wl.y}, {wl.z, wl.w}}, east[2][2] = {{er.x, er.y}, {er.z, er.w}};
      float(&ap)[2][2][2] = ab[SLOT(2)];
      // Mirrored rows and columns overwrite values nobody needs any more.
      const int redge = __float_as_int(state.z);
      if (redge) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int a = j >> 1, im = j & 1;
          if (redge & 1) ap[1][a][im] = ac[1][a][im];
          if (redge & 2) ac[0][a][im] = an[0][a][im];
          if (redge & 4) an[0][a][im] = ac[0][a][im];
        }
      }
      if (!A && (cedge & 8))
#pragma unroll
        for (int j = 0; j < 4; ++j) ac[j >> 1][0][j & 1] = east[j >> 1][j & 1];
      float z[2];
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        float sq[2];
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          float den[2];
#pragma unroll
          for (int im = 0; im < 2; ++im) {
            const float no = r ? ac[0][c][im] : ap[1][c][im], so = r ? an[0][c][im] : ac[1][c][im];
            const float we = c ? ac[r][0][im] : west[r][im], ea = c ? east[r][im] : ac[r][1][im];
            den[im] = fmaf(lv.north, no, fmaf(lv.west, we, fmaf(lv.east, ea,
                      fmaf(lv.south, so, lv.sigma))));
          }
          // Two quotients: over a common denominator the terms of the numerator
          // can be den[0] / den[1] times the result, and overflow. The products
          // must not fuse with the subtraction: equal inputs give exactly 0.
          sq[c] = __fmul_rn(bd[SLOT(1)][r][c][0], rcp_approx(den[0])) -
                  __fmul_rn(bd[SLOT(1)][r][c][1], rcp_approx(den[1]));
        }
        if (!A && (cedge & 8)) sq[0] = 0.0f;
        z[r] = fmaf(sq[1], sq[1], sq[0] * sq[0]);
      }
      // selected, not multiplied by 0: a row that does not count may overflow
      acc[0].add((state.x != 0.0f ? z[0] : 0.0f) + (state.y != 0.0f ? z[1] : 0.0f));
#undef SLOT
    }
    float4* const swap = pa;                 // RING is odd
    pa = pb;
    pb = swap;
  }
  if (!own) acc[0].hi = acc[0].lo = 0.0f;
  block_sum_ff(acc, smem);
  if (tx == 0)
    put_partial(partials + first + (static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
                    blockIdx.x, acc[0]);
  if (!fin.done) return;
  const int n = blockIdx.z / s.c;
  if (!last_block(fin, n, &flag)) return;
  double* mse = reinterpret_cast<double*>(smem);
  gather(partials, p.track, p.levels, n, mse);
  if (tx < p.levels) mse[tx] = pow_3_10(mse[tx] * p.inv[tx]);
  __syncthreads();
  if (tx == 0) {
    double sum = 0.0;
    for (int j = 0; j < p.levels; ++j) sum += mse[j];
    fin.out[n] = pow_5_3(sum);
  }
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: levels x (north, west, east, south, sigma), host; sigma in the
// input's units. out: N device doubles. work == null: only report the scratch
// size. Sides of at least 8 on every level.
FA_API int fa_iqa_cuda_nlpd(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                            int64_t sn, int64_t sc, int64_t sh, int levels, const double* taps,
                            double* out, void* work, int64_t* work_bytes, int device,
                            void* stream) {
  using namespace fa::iqa;
  if (levels < 1 || levels > MAX_LEVELS || N < 1 || C < 1 || static_cast<int64_t>(N) * C > 65535)
    return FA_E_SHAPE;
  const int64_t planes = static_cast<int64_t>(N) * C;
  Plan p{};
  p.levels = levels;
  // the levels written alternate between two buffers: 1, 3, 5 and 2, 4
  int64_t np = 0, nf[2] = {0, 0};
  int hs[MAX_LEVELS + 1], ws[MAX_LEVELS + 1], ths[MAX_LEVELS];
  hs[0] = H;
  ws[0] = W;
  for (int j = 0; j < levels; ++j) {
    if (hs[j] < 8 || ws[j] < 8) return FA_E_SHAPE;
    hs[j + 1] = (hs[j] + 1) / 2;
    ws[j + 1] = (ws[j] + 1) / 2;
    const int tiles = div_up(ws[j + 1] - 2 * HALO > 0 ? ws[j + 1] - 2 * HALO : 1, OWN);
    // steps come in multiples of RING; one block nearly fills an SM
    ths[j] = tile_rows(hs[j + 1], planes * tiles, LEAD, 2 * RING - LEAD, RING, MAX_STEPS - LEAD, 82);
    p.track[j] = Track{np, 1, C * tiles * div_up(hs[j + 1], ths[j])};
    p.inv[j] = 1.0 / (static_cast<double>(C) * hs[j] * ws[j]);
    np += static_cast<int64_t>(N) * p.track[j].cols;
    if (j + 1 < levels) {
      const int64_t sz = 2 * planes * hs[j + 1] * ((ws[j + 1] + 3) / 4 * 4);
      if (sz > nf[j & 1]) nf[j & 1] = sz;
    }
  }
  np = (np + 1) & ~int64_t{1};
  const int64_t nc = (N + int64_t{3}) / 4 * 4;        // block counters
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = np * 8 + (nc + nf[0] + nf[1]) * 4;
    return FA_OK;
  }
  if (!x || !y || !taps || !out) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  float2* partials = static_cast<float2*>(work);
  unsigned int* done = reinterpret_cast<unsigned int*>(partials + np);
  float* buf[2] = {reinterpret_cast<float*>(done + nc), nullptr};
  buf[1] = buf[0] + nf[0];
  cudaMemsetAsync(done, 0, N * sizeof(unsigned int), st);
  FA_LAUNCH_CHECK();

  const float *cx = nullptr, *cy = nullptr;
  for (int j = 0; j < levels; ++j) {
    const double* t = taps + 5 * j;
    const Level lv{(float)t[0], (float)t[1], (float)t[2], (float)t[3], (float)t[4]};
    const int h2 = hs[j + 1], w2 = ws[j + 1], ns = (w2 + 3) / 4 * 4;
    float* nx = j + 1 < levels ? buf[j & 1] : nullptr;
    float* ny = nx ? nx + planes * h2 * ns : nullptr;
    const dim3 grid(div_up(w2 - 2 * HALO > 0 ? w2 - 2 * HALO : 1, OWN), div_up(h2, ths[j]),
                    static_cast<unsigned>(planes));
    const Final fin{nx ? nullptr : done, out, C * grid.x * grid.y};
    const auto go = [&](auto px, auto py, const Shape& s) {
      typedef typename std::remove_cv<typename std::remove_pointer<decltype(px)>::type>::type T;
      const unsigned long long e = sizeof(T);
      const bool al = !(ws[j] & 1) &&
          !((reinterpret_cast<unsigned long long>(px) | reinterpret_cast<unsigned long long>(py) |
             s.sh * e | s.sc * e | s.sn * e) & (2 * e - 1));
      if (al) level_kernel<T, 1><<<grid, BX, 0, st>>>(px, py, s, hs[j], ws[j], lv, ths[j],
                                                      partials, p.track[j].off, nx, ny, ns, p, fin);
      else level_kernel<T, 0><<<grid, BX, 0, st>>>(px, py, s, hs[j], ws[j], lv, ths[j],
                                                   partials, p.track[j].off, nx, ny, ns, p, fin);
    };
    if (j == 0) {
      const Shape s{N, C, H, W, sn, sc, sh};
      FA_IQA_DISPATCH(dtype, {
        go(static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), s);
      })
    } else {
      const int64_t rs = (ws[j] + 3) / 4 * 4, hw = hs[j] * rs;
      go(cx, cy, Shape{N, C, hs[j], ws[j], C * hw, hw, rs});
    }
    FA_LAUNCH_CHECK();
    cx = nx;
    cy = ny;
  }
  return FA_OK;
}

}  // extern "C"
