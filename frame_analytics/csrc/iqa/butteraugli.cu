// Butteraugli on CUDA.
//
//   low_kernel     the pair -> XYB minus its low band (5 planes), and the
//                  weighted low-band difference (1 plane)
//   bands_kernel   those 5 planes -> the summed AC difference and the
//                  original's activity (2 planes)
//   finish_kernel  masking, the map, and its maximum or power sums
//
// run at half size first, whose map the full-size finish reads. Eight planes
// of scratch at a time, plus the half-size map.
//
// The five planes are x0, y0, x0 - x1, y0 - y1 and e = b0 - b1 - c * (y0 - y1):
// everything done to B is linear up to the point where the images are
// compared, so only its difference is needed, and identical images give exact
// zeros throughout.
//
// The first two kernels walk a tile downwards four rows at a time. Every stage
// is a list of tasks spread over the threads; consecutive stages run in
// alternating halves of an iteration, each on what the previous one left
// behind, so an iteration needs two barriers however long the chain is.

#include "percept_cuda.h"

#include <atomic>
#include <cmath>

namespace fa {
namespace iqa {
namespace {

constexpr int R_LF = 16, R_HF = 7, R_UHF = 3, R_MASK = 6;

// Half of a truncated Gaussian, centre first, and the mass that is lost with
// 0, 1, .. taps outside the image: these blurs renormalise at the border.
template <int R>
struct Blur {
  float w[R + 1];
  float miss[R + 2];
  __device__ __forceinline__ float gain(int i, int n) const {
    if (i >= R && i + R < n) return 1.0f;
    const int a = min(max(R - i, 0), R + 1), b = min(max(i + R - (n - 1), 0), R + 1);
    return 1.0f / (1.0f - miss[a] - miss[b]);
  }
};

struct Malta { float w0, w1, n1; };

struct Plan {
  int h, w, ws;                   // this scale; ws: row stride of the planes
  int h0, w0;                     // the image
  int tile_h;
  float inv_l;
  bool linear;
  float mix[3][3], bias[3], off[3];   // off: bias + the log's offset
  float w5[3];                    // the 5-tap blur, centre first
  Blur<R_LF> lf;
  Blur<R_HF> hf;
  Blur<R_UHF> uhf;
  Blur<R_MASK> mask;
  float wdc[3];                   // of the squared low-band differences
  float wmf[3];                   // .. of the middle band
  float l2[2][2];                 // HF, x/y: symmetric and asymmetric part
  Malta mal[6];                   // uhf x, uhf y, hf x, hf y, mf x, mf y
  float xmul;
};

constexpr float C_BY = 0.362267051518f;      // of Y in the low band's B

// q-th plane, row y, of an (N, P, h, ws) stack
__device__ __forceinline__ long row_at(const Plan& p, int plane, int y) {
  return (static_cast<long>(plane) * p.h + y) * p.ws;
}

__device__ __forceinline__ float sqrt_approx(float x) {      // 2^-23 relative (PTX ISA)
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ float4 zero4() { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

// --------------------------------------------------------------------------
// low band
// --------------------------------------------------------------------------

template <int TW>
struct LowShared {
  float m[6][8][TW + 2 * R_LF + 4];     // mixed linear light, both images, 8 rows
  float x[5][4][TW + 2 * R_LF];         // the five planes
  float l[5][4][TW], c[5][4][TW];       // blurred along the row; the centre
  float d[3][4][TW];                    // low-band difference terms
  float lut[256];
};

// Four rows of a symmetric column blur in transposed form: every input is added
// into the outputs it reaches, so what is kept are 2R + 2 partial sums, not
// inputs. `acc` is a ring of S groups of four of them and V the group that is
// completed (and started over) now. The outputs lag the inputs by R rows.
template <int V, int S, int R>
__device__ __forceinline__ void down_step(float (&acc)[4 * S], const float (&in)[4],
                                          const Blur<R>& b, float (&out)[4]) {
  // output k of group q lies at 4q - R + k from the first input
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float t = acc[V * 4 + k];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int d = R + j - k;
      if (d <= R) t = fmaf(b.w[d], in[j], t);
    }
    out[k] = t;
  }
#pragma unroll
  for (int q = 1; q <= S; ++q) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float t = q == S ? 0.0f : acc[(V + q) % S * 4 + k];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = R + j - k - 4 * q, d = e < 0 ? -e : e;
        if (d <= R) t = fmaf(b.w[d], in[j], t);
      }
      acc[(V + q) % S * 4 + k] = t;
    }
  }
}

__device__ __forceinline__ int mirror(int i, int n) {      // -1 -> 0, n -> n - 1
  i = i < 0 ? -1 - i : i >= n ? 2 * n - 1 - i : i;
  return min(max(i, 0), n - 1);
}

// Samples i and i + 1 (one aligned load) or any single one, as linear light.
template <typename T>
__device__ __forceinline__ float2 light2(const T* f, const Plan& p, const float* lut) {
  return !is_u8<T>::value && p.linear ? Eotf<T, true>::pair(f, p.inv_l, lut)
                                      : Eotf<T, false>::pair(f, p.inv_l, lut);
}
template <typename T>
__device__ __forceinline__ float light(const T* f, long i, const Plan& p, const float* lut) {
  return !is_u8<T>::value && p.linear ? Eotf<T, true>::get(f, i, p.inv_l, lut)
                                      : Eotf<T, false>::get(f, i, p.inv_l, lut);
}

// Pixels ix, ix + 1 of row iy of this scale, three channels.
template <typename T, bool HALF>
__device__ __forceinline__ void light_pair(const T* f, long sc, long sh, int iy, int ix, bool pairs,
                                           const Plan& p, const float* lut, float2 (&v)[3]) {
  int m0 = ix, m1 = ix + 1;
  if (iy < 0 || iy >= p.h) iy = mirror(iy, p.h);
  if (ix < 0 || ix + 1 >= p.w) {
    m0 = mirror(ix, p.w);
    m1 = mirror(ix + 1, p.w);
  }
  if (!HALF) {
    f += iy * sh + m0;
    if (pairs && m1 == m0 + 1) {
#pragma unroll
      for (int k = 0; k < 3; ++k) v[k] = light2(f + k * sc, p, lut);
    } else {
#pragma unroll
      for (int k = 0; k < 3; ++k)
        v[k] = make_float2(light(f + k * sc, 0, p, lut), light(f + k * sc, m1 - m0, p, lut));
    }
  } else {
    // the 2x2 mean, the last row and column of the image repeated
    f += 2 * iy * sh;
    const long dy = 2 * iy + 1 < p.h0 ? sh : 0;
    const bool whole = pairs && 2 * m0 + 1 < p.w0 && 2 * m1 + 1 < p.w0;
    const int m[2] = {m0, m1};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      float o[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const T* g = f + k * sc + 2 * m[q];
        if (whole) {
          const float2 a = light2(g, p, lut), b = light2(g + dy, p, lut);
          o[q] = 0.25f * ((a.x + a.y) + (b.x + b.y));
        } else {
          const int dx = 2 * m[q] + 1 < p.w0 ? 1 : 0;
          o[q] = 0.25f * ((light(g, 0, p, lut) + light(g, dx, p, lut)) +
                          (light(g + dy, 0, p, lut) + light(g + dy, dx, p, lut)));
        }
      }
      v[k] = make_float2(o[0], o[1]);
    }
  }
}

template <typename T, int TW, bool HALF>
__global__ __launch_bounds__((5 * TW + 127) / 128 * 128) void low_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape sh, bool pairs, const Plan p,
    const float* __restrict__ lut_g, float* __restrict__ rest, float* __restrict__ dc) {
  extern __shared__ float4 smem[];
  LowShared<TW>& s = *reinterpret_cast<LowShared<TW>*>(smem);
  constexpr int NT = (5 * TW + 127) / 128 * 128, CX = TW + 2 * R_LF, CM = CX + 4, NQ = CX / 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = blockIdx.z, x0 = blockIdx.x * TW, y0 = blockIdx.y * p.tile_h;
  const int rows = min(p.tile_h, p.h - y0), groups = (rows + 3) / 4;
  const bool edge = x0 < 18 || x0 + TW + 18 > p.w || y0 < 18 || y0 + rows + 24 > p.h;
  if (is_u8<T>::value && tid < 256) s.lut[tid] = lut_g[tid];

  const bool busy = tid < 5 * TW;                // (whole warps to spare)
  const int pl = busy ? tid / TW : 0, col = tid % TW;     // what this thread blurs downwards
  const int cx = x0 + col;
  const float gx = cx < p.w ? p.lf.gain(cx, p.w) : 0.0f;
  float* dst = rest + row_at(p, 5 * n + pl, y0) + cx;
  float acc[32], cen[16];
#pragma unroll
  for (int k = 0; k < 32; ++k) acc[k] = 0.0f;
#pragma unroll
  for (int k = 0; k < 16; ++k) cen[k] = 0.0f;

  for (int i = 0; i <= 10 + groups; ++i) {
    __syncthreads();
    // linear light, mixed: rows y0 - 18 + 4i ..
    if (i <= 8 + groups) {
      for (int t = tid; t < (CM / 2) * 8; t += NT) {
        const int r = t / (CM / 2), c = t - r * (CM / 2), j = r & 3, img = r >> 2;
        const int iy = y0 - R_LF - 2 + 4 * i + j, ix = x0 - R_LF - 2 + 2 * c;
        if (edge && (iy < -2 || iy >= p.h + 2 || ix < -2 || ix >= p.w + 2)) continue;
        float2 v[3];
        light_pair<T, HALF>((img ? y : x) + n * sh.sn, sh.sc, sh.sh, iy, ix, pairs, p, s.lut, v);
        float2* o = reinterpret_cast<float2*>(s.m[img * 3][(4 * i + j) & 7]) + c;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const float a = p.mix[k][0], b = p.mix[k][1], d = p.mix[k][2];
          o[k * (8 * CM / 2)] = make_float2(fmaf(a, v[0].x, fmaf(b, v[1].x, d * v[2].x)),
                                            fmaf(a, v[0].y, fmaf(b, v[1].y, d * v[2].y)));
        }
      }
    }
    // rows y0 - 24 + 4i .. of the five planes, blurred along the row
    if (busy && i >= 2 && i <= 9 + groups) {
      const int r = tid / (TW / 4), qc = tid - r * (TW / 4);     // plane * 4 + row
      const float4* f = reinterpret_cast<const float4*>(s.x[0][r]) + qc;
      float v[36];
#pragma unroll
      for (int k = 0; k < 9; ++k) {
        const float4 a = f[k];
        v[4 * k] = a.x; v[4 * k + 1] = a.y; v[4 * k + 2] = a.z; v[4 * k + 3] = a.w;
      }
      float o[4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float t = p.lf.w[0] * v[16 + q];
#pragma unroll
        for (int k = 1; k <= R_LF; ++k) t = fmaf(p.lf.w[k], v[16 + q - k] + v[16 + q + k], t);
        o[q] = t;
      }
      float4* g = reinterpret_cast<float4*>(s.l[0][r]) + qc;
      g[0] = make_float4(o[0], o[1], o[2], o[3]);
      g[5 * TW] = make_float4(v[16], v[17], v[18], v[19]);      // s.c
    }
    // the low-band difference, rows y0 + 4(i - 11) ..
    if (i >= 11 && tid < TW) {
      const int j = tid / (TW / 4), qc = tid % (TW / 4), oy = y0 + 4 * (i - 11) + j, ox = x0 + 4 * qc;
      if (oy < y0 + rows && ox < p.w) {
        const float4* f = reinterpret_cast<const float4*>(s.d[0][j]) + qc;
        const float4 a = f[0], b = f[TW], c = f[2 * TW];
        *reinterpret_cast<float4*>(dc + row_at(p, n, oy) + ox) =
            make_float4(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z, a.w + b.w + c.w);
      }
    }
    __syncthreads();
    // XYB rows y0 - 20 + 4i ..: half a warp per image, 16 pixel quads
    if (i >= 1 && i <= 8 + groups && warp < NQ / 4) {
      const int q = warp * 16 + (lane & 15), img = lane >> 4, j = q / NQ, qc = q - j * NQ;
      const int iy = y0 - R_LF + 4 * (i - 1) + j, ix = x0 - R_LF + 4 * qc;
      const float4* row[5];
#pragma unroll
      for (int a = 0; a < 5; ++a)
        row[a] = reinterpret_cast<const float4*>(s.m[img * 3][(4 * i - 4 + j + a) & 7]) + qc;
      float cur[3][4];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        float v[8], mid[4];
#pragma unroll
        for (int a = 0; a < 5; ++a) {
          const float4 u = row[a][k * (8 * CM / 4)], z = row[a][k * (8 * CM / 4) + 1];
          const float r[8] = {u.x, u.y, u.z, u.w, z.x, z.y, z.z, z.w};
          const float w = p.w5[a < 2 ? 2 - a : a - 2];
#pragma unroll
          for (int b = 0; b < 8; ++b) v[b] = a ? fmaf(w, r[b], v[b]) : w * r[b];
          if (a == 2) {
#pragma unroll
            for (int b = 0; b < 4; ++b) mid[b] = r[b + 2];
          }
        }
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          const float bl = fmaf(p.w5[2], v[a] + v[a + 4], fmaf(p.w5[1], v[a + 1] + v[a + 3],
                                                              p.w5[0] * v[a + 2]));
          const float pre = fmaxf(bl, 0.0f) + p.bias[k];
          const float g = fmaf(19.245013259874995f * 0.6931471805599453f,
                               lg2_approx(pre + 9.9710635769299145f), -23.16046239805755f);
          const float sens = fmaxf(fdiv(g, pre), 1e-4f);
          cur[k][a] = fmaxf((mid[a] + p.bias[k]) * sens, p.bias[k]);
        }
      }
      float o[3][4];
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        float vx = cur[0][a] - cur[1][a], vy = cur[0][a] + cur[1][a], vb = cur[2][a];
        if (edge && !(iy >= 0 && iy < p.h && ix + a >= 0 && ix + a < p.w)) vx = vy = vb = 0.0f;
        const float ux = __shfl_xor_sync(0xffffffffu, vx, 16);
        const float uy = __shfl_xor_sync(0xffffffffu, vy, 16);
        const float ub = __shfl_xor_sync(0xffffffffu, vb, 16);
        o[0][a] = img ? ux - vx : vx;
        o[1][a] = img ? uy - vy : vy;
        o[2][a] = fmaf(-C_BY, o[1][a], ub - vb);
      }
      float4* f = reinterpret_cast<float4*>(s.x[img * 2][j]) + qc;
      f[0] = make_float4(o[0][0], o[0][1], o[0][2], o[0][3]);
      f[CX] = make_float4(o[1][0], o[1][1], o[1][2], o[1][3]);
      if (img) f[2 * CX] = make_float4(o[2][0], o[2][1], o[2][2], o[2][3]);
    }
    // down the columns; output rows y0 + 4(i - 10) ..
    if (busy && i >= 2 && i <= 9 + groups) {
      const int g = i - 2;
      float in[4], old[4], out[4];
      const float* f = s.l[pl][0] + col;
#pragma unroll
      for (int j = 0; j < 4; ++j) in[j] = f[j * TW];
#define FA_STEP(V)                                                             \
  case V: {                                                                    \
    down_step<V, 8>(acc, in, p.lf, out);                                       \
    for (int j = 0; j < 4; ++j) {                                              \
      old[j] = cen[(V & 3) * 4 + j];                                           \
      cen[(V & 3) * 4 + j] = f[(20 + j) * TW];                                 \
    }                                                                          \
  } break
      switch (g & 7) {
        FA_STEP(0); FA_STEP(1); FA_STEP(2); FA_STEP(3);
        FA_STEP(4); FA_STEP(5); FA_STEP(6); FA_STEP(7);
      }
#undef FA_STEP
      if (g >= 8 && cx < p.ws) {
        const int oy = y0 + 4 * (g - 8), left = y0 + rows - oy;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          float low = out[j] * gx;
          if (edge) low *= p.lf.gain(min(oy + j, p.h - 1), p.h);
          if (j < left) dst[j * static_cast<long>(p.ws)] = old[j] - low;
          if (pl >= 2) s.d[pl - 2][j][col] = p.wdc[pl - 2] * (low * low);
        }
        dst += 4 * static_cast<long>(p.ws);
      }
    }
  }
}

// --------------------------------------------------------------------------
// the other bands
// --------------------------------------------------------------------------

// Columns of the rings, relative to the tile: the blurs and the line filter
// each need a margin of the stage before.
template <int TW>
struct BandShared {
  float h[5][4][TW + 32];       // from x0 - 16: rest, blurred down
  float u[4][12][TW + 20];      // from x0 - 9: hx0, hy0, hx1, hy1
  float ul[4][4][TW + 20];      //   blurred down
  float mu[4][12][TW + 8];      // from x0 - 4: line filter input, uhf and hf
  float mm[2][20][TW + 8];      //   mf, which is ready earlier
  float a[2][16][TW + 12];      // from x0 - 6: activity
  float al[2][4][TW + 12];      //   blurred down
  float mo[6][4][TW];           // line filter output
  float ac[24][TW];             // the sum of everything else
};

__device__ __forceinline__ float remove0(float x, float w) {
  return fmaxf(x - w, 0.0f) + fminf(x + w, 0.0f);
}
__device__ __forceinline__ float amplify0(float x, float w) {
  return x + fminf(fmaxf(x, -w), w);
}
__device__ __forceinline__ float soft_clamp(float x, float m) {
  const float c = fminf(fmaxf(x, -m), m);
  return fmaf(x - c, 0.724216145665f, c);
}

// see butteraugli.py (_half_open, _malta_diff)
__device__ __forceinline__ float half_open(float r0, float r1, float lo, float hi) {
  const float a = fabsf(r0), t = r0 < 0.0f ? -r1 : r1;
  const float v = fmaxf(fmaf(lo, a, -t), 0.0f) - fmaxf(fmaf(-hi, a, t), 0.0f);
  return r0 < 0.0f ? -v : v;
}
__device__ __forceinline__ float malta_diff(float r0, float r1, const Malta& m) {
  const float den = fmaf(0.5f, fabsf(r0) + fabsf(r1), m.n1);
  return fdiv(fmaf(m.w0, r0 - r1, m.w1 * half_open(r0, r1, 0.55f, 1.05f)), den);
}
__device__ __forceinline__ float l2_asym(float r0, float r1, const float (&w)[2]) {
  const float d = r0 - r1, v = half_open(r0, r1, 0.4f, 1.0f);
  return fmaf(w[0], d * d, w[1] * (v * v));
}

// Sum over the lines through (r, c) of (sum along the line)^2. Lines are
// symmetric about the pixel, so they are built from pairs of opposite samples,
// and pairs that several lines share are added once.
template <bool DENSE, int NR, int NC>
__device__ __forceinline__ float malta(const float (&d)[NR][NC], int r, int c) {
#define P(DY, DX) (d[r + (DY)][c + (DX)] + d[r - (DY)][c - (DX)])
#define SQ(E) { const float q_ = (E); t = fmaf(q_, q_, t); }
  const float v = d[r][c];
  float t = 0.0f;
  if (DENSE) {
    // the four lines that count twice first
    const float h1 = v + P(0, 1), v1 = v + P(1, 0);
    SQ(v1 + (P(2, -1) + P(3, -1) + P(4, -1)));
    SQ(v1 + (P(2, 1) + P(3, 1) + P(4, 1)));
    SQ(h1 + (P(1, 2) + P(1, 3) + P(1, 4)));
    SQ(h1 + (P(-1, 2) + P(-1, 3) + P(-1, 4)));
    t += t;
    SQ(h1 + (P(0, 2) + P(0, 3) + P(0, 4)));
    SQ(v1 + (P(2, 0) + P(3, 0) + P(4, 0)));
    const float a = v + P(1, 1), b = v + P(1, -1);
    SQ(a + (P(2, 2) + P(3, 3)));
    SQ(b + (P(2, -2) + P(3, -3)));
    SQ(a + (P(2, 1) + P(3, 2)));
    SQ(b + (P(2, -1) + P(3, -2)));
    SQ(a + (P(1, 2) + P(2, 3)));
    SQ(b + (P(1, -2) + P(2, -3)));
  } else {
    SQ(v + (P(0, 2) + P(0, 4)));
    SQ(v + (P(2, 0) + P(4, 0)));
    SQ(v + (P(2, 2) + P(3, 3)));
    SQ(v + (P(2, -2) + P(3, -3)));
    const float a = v + P(2, -1), b = v + P(2, 1), e = v + P(1, 2), f = v + P(-1, 2);
    SQ(a + P(4, -1));
    SQ(b + P(4, 1));
    SQ(e + P(1, 4));
    SQ(f + P(-1, 4));
    SQ(b + P(3, 2));
    SQ(a + P(3, -2));
    SQ(e + P(2, 3));
    SQ(f + P(2, -3));
    SQ(f + P(-2, 4));
    SQ(e + P(2, 4));
    SQ(b + P(4, 2));
    SQ(a + P(4, -2));
  }
#undef SQ
#undef P
  return t;
}

// A 4 x 2 task of the line filter: rows [r0, r0 + 2) of the ring m.
template <bool DENSE, int NR, int W>
__device__ __forceinline__ void malta_task(const float (&m)[NR][W], int row, int qc, float weight,
                                           float4* o0, float4* o1) {
  float d[10][12];
#pragma unroll
  for (int a = 0; a < 10; ++a) {
    int r = row + a;
    if (r >= NR) r -= NR;
    const float4* f = reinterpret_cast<const float4*>(m[r]) + qc;
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float4 v = f[k];
      d[a][4 * k] = v.x; d[a][4 * k + 1] = v.y; d[a][4 * k + 2] = v.z; d[a][4 * k + 3] = v.w;
    }
  }
  float o[2][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int k = 0; k < 4; ++k) o[a][k] = weight * malta<DENSE>(d, 4 + a, 4 + k);
  *o0 = make_float4(o[0][0], o[0][1], o[0][2], o[0][3]);
  *o1 = make_float4(o[1][0], o[1][1], o[1][2], o[1][3]);
}

// Four rows by four columns of a symmetric column blur, input rows through f.
template <int R, typename Load>
__device__ __forceinline__ void blur_down(const Blur<R>& b, const Load& load, float (&o)[4][4]) {
  float v[2 * R + 4][4];
#pragma unroll
  for (int a = 0; a < 2 * R + 4; ++a) {
    const float4 t = load(a);
    v[a][0] = t.x; v[a][1] = t.y; v[a][2] = t.z; v[a][3] = t.w;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float t = b.w[0] * v[R + j][c];
#pragma unroll
      for (int k = 1; k <= R; ++k) t = fmaf(b.w[k], v[R + j - k][c] + v[R + j + k][c], t);
      o[j][c] = t;
    }
}

// Four columns of a row blur; v[0] is R columns left of the first.
template <int R>
__device__ __forceinline__ void blur_across(const Blur<R>& b, const float* v, float (&o)[4]) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    float t = b.w[0] * v[R + c];
#pragma unroll
    for (int k = 1; k <= R; ++k) t = fmaf(b.w[k], v[R + c - k] + v[R + c + k], t);
    o[c] = t;
  }
}

template <int NQ>
__device__ __forceinline__ void load4(const float* f, float* v) {
#pragma unroll
  for (int k = 0; k < NQ; ++k) {
    const float4 a = reinterpret_cast<const float4*>(f)[k];
    v[4 * k] = a.x; v[4 * k + 1] = a.y; v[4 * k + 2] = a.z; v[4 * k + 3] = a.w;
  }
}

__device__ __forceinline__ void put4(float* f, const float (&v)[4]) {
  *reinterpret_cast<float4*>(f) = make_float4(v[0], v[1], v[2], v[3]);
}

constexpr int BW = 12;         // warps

template <int TW>
__global__ __launch_bounds__(BW * 32) void bands_kernel(const float* __restrict__ rest, const Plan p, float* __restrict__ ac_g,
                             float* __restrict__ act_g) {
  extern __shared__ float4 smem[];
  BandShared<TW>& s = *reinterpret_cast<BandShared<TW>*>(smem);
  constexpr int QH = (TW + 32) / 4, QU = (TW + 20) / 4, QA = (TW + 12) / 4, QO = TW / 4;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n = blockIdx.z, x0 = blockIdx.x * TW, y0 = blockIdx.y * p.tile_h;
  const int rows = min(p.tile_h, p.h - y0), last = 6 + (rows + 3) / 4;
  const bool edge = x0 < 16 || x0 + TW + 20 > p.w || y0 < 32 || y0 + rows + 32 > p.h;
  rest += row_at(p, 5 * n, 0);
  ac_g += row_at(p, n, 0);
  act_g += row_at(p, n, 0);

  for (int t = tid; t < 24 * TW; t += BW * 32) s.ac[0][t] = 0.0f;

  for (int i = 0; i <= last; ++i) {
    // first image row of: the hf blur; the uhf blur; the output. The line
    // filter's output starts two rows below the latter.
    const int ra = y0 - 11 + 4 * i, rb = y0 - 18 + 4 * i, re = y0 - 28 + 4 * i, rc = re + 2;
    __syncthreads();
    // ---- first half
    // Line filter: rows rc .. rc + 3, two at a time.
    if (warp < 6 && i >= 6) {
      const int t = lane, qc = t % QO, half = t / QO;
      if (half < 2) {
        float4* o0 = reinterpret_cast<float4*>(s.mo[warp][2 * half]) + qc;
        float4* o1 = reinterpret_cast<float4*>(s.mo[warp][2 * half + 1]) + qc;
        // uhf and hf rows sit in the ring at (row - (y0 - 18)) % 12, mf at
        // (row - (y0 - 11)) % 20; here minus the filter's 4, plus a multiple
        const int ru = (rc + 2 * half - 4 - y0 + 18 + 12) % 12;
        const int rm = (rc + 2 * half - 4 - y0 + 11 + 40) % 20;
        const float wt = (warp & 1) ? 1.0f : p.xmul;
        if (warp < 2)
          malta_task<true>(s.mu[warp], ru, qc, wt, o0, o1);
        else if (warp < 4)
          malta_task<false>(s.mu[warp], ru, qc, wt, o0, o1);
        else
          malta_task<false>(s.mm[warp - 4], rm, qc, wt, o0, o1);
      }
    }
    // rest, blurred down: rows ra ..
    if (warp >= 6 && warp < 10 && ra < y0 + rows + 9) {
      const int t = (warp - 6) * 32 + lane;
      if (t < 5 * QH) {
        const int pl = t / QH, qc = t % QH, ix = x0 - 16 + 4 * qc;
        float o[4][4];
        if (ix >= 0 && ix < p.ws) {
          const float* f = rest + ix;
          blur_down(p.hf, [&](int a) {
            const int r = ra - R_HF + a;
            return r >= 0 && r < p.h ? *reinterpret_cast<const float4*>(f + row_at(p, pl, r)) : zero4();
          }, o);
        } else {
#pragma unroll
          for (int j = 0; j < 4; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) put4(s.h[pl][j] + 4 * qc, o[j]);
      }
    }
    // the hf input, blurred down: rows rb ..
    if ((warp == 6 || warp >= 10) && i >= 3) {
      const int t = (warp == 6 ? 2 : warp - 10) * 32 + lane;
      if (t < 4 * QU) {
        const int pl = t / QU, qc = t % QU;
        const int r0 = (rb - R_UHF - (y0 - 11) + 24) % 12;
        const float* f = s.u[pl][0] + 4 * qc;
        float o[4][4];
        blur_down(p.uhf, [&](int a) {
          int r = r0 + a;
          if (r >= 12) r -= 12;
          return *reinterpret_cast<const float4*>(f + r * (TW + 20));
        }, o);
#pragma unroll
        for (int j = 0; j < 4; ++j) put4(s.ul[pl][j] + 4 * qc, o[j]);
      }
    }
    // activity, blurred down: rows re ..
    if (warp >= 10 && i >= 7) {
      const int t = (warp - 10) * 32 + lane;
      if (t < 2 * QA) {
        const int pl = t / QA, qc = t % QA;
        const int r0 = re - R_MASK - (y0 - 18);
        const float* f = s.a[pl][0] + 4 * qc;
        float o[4][4];
        blur_down(p.mask, [&](int a) {
          return *reinterpret_cast<const float4*>(f + ((r0 + a) & 15) * (TW + 12));
        }, o);
#pragma unroll
        for (int j = 0; j < 4; ++j) put4(s.al[pl][j] + 4 * qc, o[j]);
      }
    }
    __syncthreads();
    // ---- second half
    // Split rest into mf and what is above it: rows ra .., columns x0 - 9 ..
    if (warp < 3 && ra < y0 + rows + 9) {
      const int t = warp * 32 + lane;
      if (t < 4 * QU) {
        const int qc = t % QU, j = t / QU, iy = ra + j, ix = x0 - 9 + 4 * qc;
        float mf[5][4], c[4][4];
#pragma unroll
        for (int k = 0; k < 5; ++k) {
          float v[20];
          load4<5>(s.h[k][j] + 4 * qc, v);
          blur_across(p.hf, v, mf[k]);
        }
        const bool in_y = iy >= 0 && iy < p.h;
#pragma unroll
        for (int k = 0; k < 4; ++k)
#pragma unroll
          for (int a = 0; a < 4; ++a)
            c[k][a] = in_y && ix + a >= 0 && ix + a < p.ws ? rest[row_at(p, k, iy) + ix + a] : 0.0f;
        const float gy = edge && in_y ? p.hf.gain(iy, p.h) : 1.0f;
        const int ru = (4 * i + j) % 12, rm = (4 * i + j) % 20, rs = (4 * i + j) % 24;
        float hx[2][4], hy[2][4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          const bool in = !edge || (in_y && ix + a >= 0 && ix + a < p.w);
          const float g = edge && in ? gy * p.hf.gain(ix + a, p.w) : 1.0f;
          const float mx0 = mf[0][a] * g, my0 = mf[1][a] * g, mdx = mf[2][a] * g, mdy = mf[3][a] * g;
          const float mx1 = mx0 - mdx, my1 = my0 - mdy;
          const float db = fmaf(C_BY, mdy, mf[4][a] * g);
          const float sx[2] = {c[0][a] - mx0, (c[0][a] - c[2][a]) - mx1};
          const float sy[2] = {c[1][a] - my0, (c[1][a] - c[3][a]) - my1};
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            const float sup = fmaf(fdiv(46.0f, fmaf(sy[m], sy[m], 46.0f)), 1.0f - 0.653020556257f,
                                   0.653020556257f);
            hx[m][a] = in ? sx[m] * sup : 0.0f;
            hy[m][a] = in ? sy[m] : 0.0f;
          }
          const float bx0 = remove0(mx0, 0.29f), bx1 = remove0(mx1, 0.29f);
          const float by0 = amplify0(my0, 0.1f), by1 = amplify0(my1, 0.1f);
          const int cm = 4 * qc + a - 5, co = cm - 4;
          if (cm >= 0 && cm < TW + 8) {
            s.mm[0][rm][cm] = in ? malta_diff(bx0, bx1, p.mal[4]) : 0.0f;
            s.mm[1][rm][cm] = in ? malta_diff(by0, by1, p.mal[5]) : 0.0f;
          }
          if (co >= 0 && co < TW) {
            const float dx = bx0 - bx1, dy = by0 - by1;
            s.ac[rs][co] = fmaf(p.wmf[0], dx * dx, fmaf(p.wmf[1], dy * dy, p.wmf[2] * (db * db)));
          }
        }
        put4(s.u[0][ru] + 4 * qc, hx[0]);
        put4(s.u[1][ru] + 4 * qc, hy[0]);
        put4(s.u[2][ru] + 4 * qc, hx[1]);
        put4(s.u[3][ru] + 4 * qc, hy[1]);
      }
    }
    // The two upper bands and the activity: rows rb .., columns x0 - 6 ..
    if (warp >= 3 && warp < 6 && i >= 3) {
      const int t = (warp - 3) * 32 + lane;
      if (t < 4 * QA) {
        const int qc = t % QA, j = t / QA, iy = rb + j, ix = x0 - 6 + 4 * qc;
        const int rc_ = (rb + j - (y0 - 11) + 24) % 12;
        float lo[4][4], c[4][4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float v[12], w[8];
          load4<3>(s.ul[k][j] + 4 * qc, v);
          blur_across(p.uhf, v, lo[k]);
          load4<2>(s.u[k][rc_] + 4 * qc, w);
#pragma unroll
          for (int a = 0; a < 4; ++a) c[k][a] = w[3 + a];
        }
        const bool in_y = iy >= 0 && iy < p.h;
        const float gy = edge && in_y ? p.uhf.gain(iy, p.h) : 1.0f;
        float act[2][4], md[4][4], l2[4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          const bool in = !edge || (in_y && ix + a >= 0 && ix + a < p.w);
          const float g = edge && in ? gy * p.uhf.gain(ix + a, p.w) : 1.0f;
          float ux[2], uy[2], hx[2], hy[2];
#pragma unroll
          for (int m = 0; m < 2; ++m) {
            const float lx = lo[2 * m][a] * g;
            const float ly = soft_clamp(lo[2 * m + 1][a] * g, 28.4691806922f);
            ux[m] = remove0(c[2 * m][a] - lx, 0.04f);
            uy[m] = soft_clamp(c[2 * m + 1][a] - ly, 5.19175294647f) * 2.69313763794f;
            hx[m] = remove0(lx, 1.5f);
            hy[m] = amplify0(ly * 2.155f, 0.132f);
            const float xd = (ux[m] + hx[m]) * 2.5f, yd = (uy[m] + hy[m]) * 0.4f;
            // sqrt(e + off) - sqrt(off), without the cancellation
            const float e = 6.19424080439f * sqrt_approx(fmaf(xd, xd, yd * yd));
            constexpr float off = (float)(6.19424080439 * 12.61050594197);
            constexpr float root = 8.838128222070164f;
            act[m][a] = in ? fdiv(e, sqrt_approx(e + off) + root) : 0.0f;
          }
          md[0][a] = in ? malta_diff(ux[0], ux[1], p.mal[0]) : 0.0f;
          md[1][a] = in ? malta_diff(uy[0], uy[1], p.mal[1]) : 0.0f;
          md[2][a] = in ? malta_diff(hx[0], hx[1], p.mal[2]) : 0.0f;
          md[3][a] = in ? malta_diff(hy[0], hy[1], p.mal[3]) : 0.0f;
          l2[a] = l2_asym(hx[0], hx[1], p.l2[0]) + l2_asym(hy[0], hy[1], p.l2[1]);
        }
        const int ru = (4 * i + j) % 12, ra_ = (4 * i + j) & 15;
#pragma unroll
        for (int m = 0; m < 2; ++m) put4(s.a[m][ra_] + 4 * qc, act[m]);
        const int cm = 4 * qc - 2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2* f = reinterpret_cast<float2*>(s.mu[k][ru]) + 2 * qc - 1;
          if (qc > 0) f[0] = make_float2(md[k][0], md[k][1]);
          if (qc < QA - 1) f[1] = make_float2(md[k][2], md[k][3]);
        }
        const int rs = (rb + j - (y0 - 11) + 48) % 24;
#pragma unroll
        for (int a = 0; a < 4; ++a) {
          const int co = cm + a - 4;
          if (co >= 0 && co < TW) s.ac[rs][co] += l2[a];
        }
      }
    }
    // Everything meets: rows re ..
    if (warp >= 6 && warp < 8 && i >= 6) {
      const int t = (warp - 6) * 32 + lane;
      if (t < TW) {
        const int qc = t % QO, j = t / QO, iy = re + j, ix = x0 + 4 * qc;
        float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 6; ++k) {
          float v[4];
          load4<1>(s.mo[k][(j + 2) & 3] + 4 * qc, v);
#pragma unroll
          for (int a = 0; a < 4; ++a) m[a] += v[a];
        }
        const int rs = (re + j - (y0 - 11) + 48) % 24;
        if (j < 2) {      // these two rows are output next time
          int rn = rs + 4;
          if (rn >= 24) rn -= 24;
#pragma unroll
          for (int a = 0; a < 4; ++a) s.ac[rn][4 * qc + a] += m[a];
        }
        if (i >= 7 && iy < y0 + rows && ix < p.ws) {
          float act[2][4], v[4];
#pragma unroll
          for (int k = 0; k < 2; ++k) {
            float w[16];
            load4<4>(s.al[k][j] + 4 * qc, w);
            blur_across(p.mask, w, act[k]);
          }
          load4<1>(s.ac[rs] + 4 * qc, v);
          const float gy = edge ? p.mask.gain(iy, p.h) : 1.0f;
          float oa[4], om[4];
#pragma unroll
          for (int a = 0; a < 4; ++a) {
            const bool in = !edge || ix + a < p.w;
            const float g = edge && in ? gy * p.mask.gain(ix + a, p.w) : 1.0f;
            const float d = (act[0][a] - act[1][a]) * g;
            oa[a] = fmaf(10.0f, d * d, j < 2 ? v[a] : v[a] + m[a]);
            // the padding never wins a minimum in the erosion
            om[a] = in ? act[0][a] * g : INFINITY;
          }
          put4(ac_g + row_at(p, 0, iy) + ix, oa);
          put4(act_g + row_at(p, 0, iy) + ix, om);
        }
      }
    }
  }
}

// --------------------------------------------------------------------------
// the map
// --------------------------------------------------------------------------

constexpr int FW = 128, FH = 32;       // of a finish block; a warp owns 8 rows

enum { OUT_MAP = 1, OUT_MAX = 2, OUT_NORM = 4 };

// Smallest three of {v, 2v, 2v, the eight neighbours three pixels away}, mixed.
// partial: 6 floats per block, (hi, lo) of three power sums or the maximum.
template <int MODE>
__global__ void finish_kernel(const float* __restrict__ dc, const float* __restrict__ ac,
                              const float* __restrict__ act, const float* __restrict__ half,
                              int half_h, int half_ws, const Plan p, float pw,
                              float* __restrict__ map, long map_ws, float2* __restrict__ partial,
                              int blocks) {
  __shared__ float2 sm[3][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.z, ix = blockIdx.x * FW + 4 * lane;
  const long plane = row_at(p, n, 0);
  dc += plane;
  ac += plane;
  act += plane;
  float top = 0.0f;
  FF sum[3] = {};
  if (ix < p.w) {
    for (int k = 0; k < FH / 4; ++k) {
      const int iy = blockIdx.y * FH + warp * (FH / 4) + k;
      if (iy >= p.h) break;
      const long at = static_cast<long>(iy) * p.ws + ix;
      float v[3][12];
#pragma unroll
      for (int a = 0; a < 3; ++a) {
        const int r = iy + 3 * a - 3;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          const int q = ix + 4 * c - 4;
          const float4 t = r >= 0 && r < p.h && q >= 0 && q < p.ws
                               ? *reinterpret_cast<const float4*>(act + static_cast<long>(r) * p.ws + q)
                               : make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
          v[a][4 * c] = t.x; v[a][4 * c + 1] = t.y; v[a][4 * c + 2] = t.z; v[a][4 * c + 3] = t.w;
        }
      }
      const float4 d4 = *reinterpret_cast<const float4*>(dc + at);
      const float4 a4 = *reinterpret_cast<const float4*>(ac + at);
      const float dv[4] = {d4.x, d4.y, d4.z, d4.w}, av[4] = {a4.x, a4.y, a4.z, a4.w};
      float2 h2 = {0.0f, 0.0f};
      if (half) h2 = *reinterpret_cast<const float2*>(
                    half + (static_cast<long>(n) * half_h + (iy >> 1)) * half_ws + (ix >> 1));
      float o[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const float mid = v[1][4 + c];
        float m0 = mid, m1 = 2.0f * mid, m2 = m1;
#pragma unroll
        for (int a = 0; a < 9; ++a) {
          if (a == 4) continue;
          const float q = v[a / 3][1 + c + 3 * (a % 3)];
          const float q1 = fmaxf(m0, q);
          m0 = fminf(m0, q);
          const float q2 = fmaxf(m1, q1);
          m1 = fminf(m1, q1);
          m2 = fminf(m2, q2);
        }
        const float mask = fmaf(0.45f, m0, fmaf(0.3f, m1, 0.25f * m2));
        constexpr float S = (float)(1.0 / (17.83 * 0.79079917404));
        const float g_ac = fmaf(S, fdiv(2.5485944793f, fmaf(0.451936922203f, mask, 0.829591754942f)), S);
        const float g_dc = fmaf(S, fdiv(0.505054525019f, fmaf(3.87449418804f, mask, 0.20025578522f)), S);
        float d = sqrtf(fmaf(dv[c], g_dc * g_dc, av[c] * (g_ac * g_ac)));
        if (half) d = fmaf(0.85f, d, 0.5f * (c < 2 ? h2.x : h2.y));
        o[c] = d;
      }
      if (MODE & OUT_MAP) {
        float* f = map + static_cast<long>(n) * p.h * map_ws + static_cast<long>(iy) * map_ws + ix;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (ix + c < p.w) f[c] = o[c];
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (ix + c >= p.w) break;
        if (MODE & OUT_MAX) top = o[c] > top || o[c] != o[c] ? o[c] : top;
        if (MODE & OUT_NORM) {
          const float a = pw == 3.0f ? o[c] * o[c] * o[c] : powf(o[c], pw), b = a * a;
          sum[0].add(a);
          sum[1].add(b);
          sum[2].add(b * b);
        }
      }
    }
  }
  if (!(MODE & (OUT_MAX | OUT_NORM))) return;
  partial += (static_cast<long>(n) * blocks + blockIdx.y * gridDim.x + blockIdx.x) * 3;
  if (MODE & OUT_MAX) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float t = __shfl_down_sync(0xffffffffu, top, off);
      top = t > top || t != t ? t : top;
    }
    if (lane == 0) sm[0][warp].x = top;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
      for (int k = 1; k < 4; ++k) {
        const float t = sm[0][k].x;
        top = t > top || t != t ? t : top;
      }
      partial[0] = make_float2(top, 0.0f);
    }
  } else {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const FF t = warp_sum(sum[k]);
      if (lane == 0) sm[k][warp] = make_float2(t.hi, t.lo);
    }
    __syncthreads();
    if (threadIdx.x < 3) {
      const int k = threadIdx.x;
      FF t = {sm[k][0].x, sm[k][0].y};
#pragma unroll
      for (int a = 1; a < 4; ++a) {
        t.lo = __fadd_rn(t.lo, sm[k][a].y);
        t.add(sm[k][a].x);
      }
      partial[k] = make_float2(t.hi, t.lo);
    }
  }
}

// One block per image: the maximum, or the mean of the three norms.
__global__ void score_kernel(const float2* __restrict__ partial, int blocks, double px, float pw,
                             double* __restrict__ out) {
  __shared__ double smem[3 * 32];
  const int tid = threadIdx.x;
  partial += static_cast<long>(blockIdx.x) * blocks * 3;
  if (pw == 0.0f) {
    float top = 0.0f;
    for (int b = tid; b < blocks; b += blockDim.x) {
      const float t = partial[b * 3].x;
      top = t > top || t != t ? t : top;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float t = __shfl_down_sync(0xffffffffu, top, off);
      top = t > top || t != t ? t : top;
    }
    if ((tid & 31) == 0) smem[tid >> 5] = top;
    __syncthreads();
    if (tid == 0) {
      double t = smem[0];
      for (int k = 1; k < blockDim.x / 32; ++k) t = smem[k] > t || smem[k] != smem[k] ? smem[k] : t;
      out[blockIdx.x] = t;
    }
    return;
  }
  double v[3] = {0.0, 0.0, 0.0};
  for (int b = tid; b < blocks; b += blockDim.x)
#pragma unroll
    for (int k = 0; k < 3; ++k) v[k] += static_cast<double>(partial[b * 3 + k].x) + partial[b * 3 + k].y;
  block_sum(v, smem);
  if (tid == 0) {
    double t = 0.0;
#pragma unroll
    for (int k = 0; k < 3; ++k) t += pow(v[k] / px, 1.0 / (static_cast<double>(pw) * (1 << k)));
    out[blockIdx.x] = t / 3.0;
  }
}

// --------------------------------------------------------------------------
// host side
// --------------------------------------------------------------------------

struct Device { int sms, shared; };

static Device device_info() {
  static std::atomic<long long> cache[64];
  int d = 0;
  cudaGetDevice(&d);
  long long v = d < 64 ? cache[d].load(std::memory_order_relaxed) : 0;
  if (!v) {
    int a = 0, b = 0;
    cudaDeviceGetAttribute(&a, cudaDevAttrMultiProcessorCount, d);
    cudaDeviceGetAttribute(&b, cudaDevAttrMaxSharedMemoryPerBlockOptin, d);
    v = (static_cast<long long>(a) << 32) | b;
    if (d < 64) cache[d].store(v, std::memory_order_relaxed);
  }
  return {static_cast<int>(v >> 32), static_cast<int>(v & 0x7fffffff)};
}

// Rows per tile: `wide` tiles stand side by side, each costs its rows plus the
// halo, and the slowest multiprocessor decides.
static int pick_tile_h(long wide, int h, int sms, int halo) {
  int best = 0;
  long cost = 0;
  for (int k = 1; k <= 64; ++k) {
    const int t = (div_up(h, k) + 3) / 4 * 4;
    const long blocks = wide * div_up(h, t);
    const long c = (blocks + sms - 1) / sms * (t + halo);
    if (!best || c < cost) {
      best = t;
      cost = c;
    }
    if (t <= 16) break;
  }
  return best;
}

template <int R>
static Blur<R> make_blur(double sigma) {
  double k[R + 1], sum = 0.0;
  for (int i = 0; i <= R; ++i) {
    k[i] = exp(-i * i / (2.0 * sigma * sigma));
    sum += i ? 2.0 * k[i] : k[i];
  }
  Blur<R> b;
  double lost = 0.0;
  for (int i = 0; i <= R; ++i) {
    b.w[i] = static_cast<float>(k[i] / sum);
    b.miss[i] = static_cast<float>(lost);
    lost += k[R - i] / sum;
  }
  b.miss[R + 1] = static_cast<float>(lost);
  return b;
}

static Malta make_malta(double w, double norm1, double up, double down, double mulli) {
  const double k = mulli / (3.75 * 2.0 + 1.0) * norm1;
  return {static_cast<float>(k * sqrt(0.5 * w * up)), static_cast<float>(k * sqrt(0.33 * w * down)),
          static_cast<float>(norm1)};
}

static Plan make_plan(int h, int w, int h0, int w0, double inv_l, bool linear, double it,
                      double asym, double xmul) {
  static const double mix[3][3] = {{0.29956550340058319, 0.63373087833825936, 0.077705617820981968},
                                   {0.22158691104574774, 0.69391388044116142, 0.0987313588422},
                                   {0.02, 0.02, 0.20480129041026129}};
  static const double bias[3] = {1.7557483643287353, 1.7557483643287353, 12.226454707163354};
  Plan p{};
  p.h = h;
  p.w = w;
  p.ws = (w + 3) & ~3;
  p.h0 = h0;
  p.w0 = w0;
  p.inv_l = static_cast<float>(inv_l);
  p.linear = linear;
  p.xmul = static_cast<float>(xmul);
  for (int i = 0; i < 3; ++i) {
    p.bias[i] = static_cast<float>(bias[i]);
    for (int j = 0; j < 3; ++j) p.mix[i][j] = static_cast<float>(mix[i][j] * it);
  }
  const Blur<2> b5 = make_blur<2>(1.2);
  for (int i = 0; i < 3; ++i) p.w5[i] = b5.w[i];
  p.lf = make_blur<R_LF>(7.15593339443);
  p.hf = make_blur<R_HF>(3.22489901262);
  p.uhf = make_blur<R_UHF>(1.56416327805);
  p.mask = make_blur<R_MASK>(2.7);
  p.wdc[0] = static_cast<float>(xmul * 29.2353797994 * 33.832837186260 * 33.832837186260);
  p.wdc[1] = static_cast<float>(0.844626970982 * 14.458268100570 * 14.458268100570);
  p.wdc[2] = static_cast<float>(0.703646627719 * 49.87984651440 * 49.87984651440);
  p.wmf[0] = static_cast<float>(xmul * 2150.0);
  p.wmf[1] = 10.6195433239f;
  p.wmf[2] = 16.2176043152f;
  const double whf[2] = {xmul * 400.0, 1.50815703118};
  for (int i = 0; i < 2; ++i) {
    p.l2[i][0] = static_cast<float>(0.8 * whf[i] * asym);
    p.l2[i][1] = static_cast<float>(0.8 * whf[i] / asym);
  }
  const double dense = 0.39905817637, sparse = 0.611612573796, ra = sqrt(asym);
  p.mal[0] = make_malta(173.5, 5.0, asym, 1.0 / asym, dense);
  p.mal[1] = make_malta(1.10039032555, 71.7800275169, asym, 1.0 / asym, dense);
  p.mal[2] = make_malta(6923.99476109, 8051.15833247, ra, 1.0 / ra, sparse);
  p.mal[3] = make_malta(18.7237414387, 4498534.45232, ra, 1.0 / ra, sparse);
  p.mal[4] = make_malta(8246.75321353, 1009002.70582, 1.0, 1.0, sparse);
  p.mal[5] = make_malta(37.0819870399, 130262059.556, 1.0, 1.0, sparse);
  return p;
}

// A launch with more shared memory than a kernel gets by default. The opt-in is
// per kernel and device, and sticks.
#define FA_LAUNCH_BIG(BYTES, GRID, NT, STREAM, ...)                            \
  do {                                                                         \
    static std::atomic<unsigned long long> done{0};                            \
    const unsigned long long bit = 1ull << (device & 63);                      \
    if (!(done.load(std::memory_order_relaxed) & bit)) {                       \
      const cudaError_t e = cudaFuncSetAttribute(                              \
          __VA_ARGS__, cudaFuncAttributeMaxDynamicSharedMemorySize, BYTES);    \
      if (e != cudaSuccess) return -static_cast<int>(e);                       \
      done.fetch_or(bit, std::memory_order_relaxed);                           \
    }                                                                          \
  } while (0);                                                                 \
  __VA_ARGS__<<<GRID, NT, BYTES, STREAM>>>

struct Job {
  const void *x, *y;
  const float* lut;
  Shape sh;
  bool pairs;
  int device;
  cudaStream_t st;
  float *rest, *dc, *ac, *act, *half;
  int n;                       // images in this chunk
};

template <typename T, int TW, bool HALF>
static int run_low(const Job& j, Plan p, int sms) {
  const int cols = div_up(p.w, TW), device = j.device;
  p.tile_h = pick_tile_h(static_cast<long>(cols) * j.n, p.h, sms, 2 * R_LF + 8);
  FA_LAUNCH_BIG(sizeof(LowShared<TW>), dim3(cols, div_up(p.h, p.tile_h), j.n),
                (5 * TW + 127) / 128 * 128, j.st,
                low_kernel<T, TW, HALF>)(static_cast<const T*>(j.x), static_cast<const T*>(j.y), j.sh,
                                         j.pairs, p, j.lut, j.rest, j.dc);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

template <int TW>
static int run_bands(const Job& j, Plan p, int sms) {
  const int cols = div_up(p.w, TW), device = j.device;
  p.tile_h = pick_tile_h(static_cast<long>(cols) * j.n, p.h, sms, 24);
  FA_LAUNCH_BIG(sizeof(BandShared<TW>), dim3(cols, div_up(p.h, p.tile_h), j.n), BW * 32, j.st,
                bands_kernel<TW>)(j.rest, p, j.ac, j.act);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// linear: the input is linear light already. lut: 256 device floats, uint8 ->
// linear light in either case (uint8 input only). pw: 0 for
// the maximum of the map, else the exponent of the norm. out: N device doubles,
// or, with want_map, N x H x W device floats.
// work == null: only report the scratch size.
FA_API int fa_iqa_cuda_butteraugli(const void* x, const void* y, int dtype, int N, int H, int W,
                                   int64_t sn, int64_t sc, int64_t sh, double inv_l,
                                   int linear, const void* lut, double intensity, double asym, double xmul,
                                   double pw, int want_map, void* out, void* work,
                                   int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || H < 8 || W < 8) return FA_E_SHAPE;
  const bool two = min(H, W) >= 15;
  Plan full = make_plan(H, W, H, W, inv_l, linear != 0, intensity, asym, xmul);
  Plan half = make_plan((H + 1) / 2, (W + 1) / 2, H, W, inv_l, linear != 0, intensity, asym, xmul);
  const long plane = static_cast<long>(H) * full.ws, hplane = static_cast<long>(half.h) * half.ws;
  // as many images at a time as make up about a 1080p frame
  const int chunk = static_cast<int>(min(static_cast<long>(N), max(1L, (1L << 21) / plane)));
  const int fb = div_up(W, FW) * div_up(H, FH);
  const long np = want_map ? 0 : 3L * N * fb;
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = 8 * np + 4 * (8 * plane + (two ? hplane : 0)) * chunk;
    return FA_OK;
  }
  if (!x || !y || !out || (dtype == FA_U8 && !lut)) return FA_E_ARG;

  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const Device dev = device_info();
  const bool big_low = dev.shared >= (int)sizeof(LowShared<96>);
  const bool big_bands = dev.shared >= (int)sizeof(BandShared<64>);
  float* f = static_cast<float*>(work);
  float2* partial = reinterpret_cast<float2*>(f + (8 * plane + (two ? hplane : 0)) * chunk);
  for (int n0 = 0; n0 < N; n0 += chunk) {
    Job j{x, y, static_cast<const float*>(lut), {N, 3, H, W, sn, sc, sh}, false, device, st,
          f, f + 5 * plane * chunk, f + 6 * plane * chunk, f + 7 * plane * chunk, f + 8 * plane * chunk,
          min(chunk, N - n0)};
    for (int k = two ? 1 : 0; k >= 0; --k) {
      const Plan& p = k ? half : full;
      int rc = FA_OK;
      FA_IQA_DISPATCH(dtype, {
        Job t = j;
        t.x = static_cast<const scalar_t*>(x) + n0 * sn;
        t.y = static_cast<const scalar_t*>(y) + n0 * sn;
        t.pairs = pairs_aligned<scalar_t>(t.x, t.y, t.sh);
        rc = big_low ? (k ? run_low<scalar_t, 96, true>(t, p, dev.sms)
                          : run_low<scalar_t, 96, false>(t, p, dev.sms))
                     : (k ? run_low<scalar_t, 48, true>(t, p, dev.sms)
                          : run_low<scalar_t, 48, false>(t, p, dev.sms));
      })
      if (rc != FA_OK) return rc;
      rc = big_bands ? run_bands<64>(j, p, dev.sms) : run_bands<32>(j, p, dev.sms);
      if (rc != FA_OK) return rc;
      const dim3 grid(div_up(p.w, FW), div_up(p.h, FH), j.n);
      if (k)
        finish_kernel<OUT_MAP><<<grid, 128, 0, st>>>(j.dc, j.ac, j.act, nullptr, 0, 0, p, 0.0f, j.half,
                                                     p.ws, nullptr, 0);
      else if (want_map)
        finish_kernel<OUT_MAP><<<grid, 128, 0, st>>>(j.dc, j.ac, j.act, two ? j.half : nullptr, half.h,
                                                     half.ws, p, 0.0f,
                                                     static_cast<float*>(out) + n0 * static_cast<long>(H) * W,
                                                     W, nullptr, 0);
      else if (pw == 0.0)
        finish_kernel<OUT_MAX><<<grid, 128, 0, st>>>(j.dc, j.ac, j.act, two ? j.half : nullptr, half.h,
                                                     half.ws, p, 0.0f, nullptr, 0,
                                                     partial + 3L * n0 * fb, fb);
      else
        finish_kernel<OUT_NORM><<<grid, 128, 0, st>>>(j.dc, j.ac, j.act, two ? j.half : nullptr, half.h,
                                                      half.ws, p, static_cast<float>(pw), nullptr, 0,
                                                      partial + 3L * n0 * fb, fb);
      FA_LAUNCH_CHECK();
    }
  }
  if (!want_map) {
    score_kernel<<<N, 256, 0, st>>>(partial, fb, static_cast<double>(H) * W, static_cast<float>(pw),
                                    static_cast<double*>(out));
    FA_LAUNCH_CHECK();
  }
  return FA_OK;
}

}  // extern "C"
