// Butteraugli on CUDA.
//
//   low_kernel     the pair -> XYB minus its low band (5 planes), the weighted
//                  low-band difference (1 plane), and the half-size pair, on
//                  which it then runs again
//   bands_kernel   those 5 planes of both scales -> the summed AC difference
//                  and the original's activity (2 planes)
//   finish_kernel  masking, the map, and its maximum or power sums
//
// Eight planes of scratch per scale, ten in all.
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

// n / d, 2 ulp for |d| within 2^+-126 (PTX ISA); equal arguments, equal results
__device__ __forceinline__ float div_approx(float n, float d) {
  float r;
  asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(n), "f"(d));
  return r;
}

// Half of a truncated Gaussian, centre first, and the mass that is lost with
// 0, 1, .. taps outside the image: these blurs renormalise at the border.
template <int R>
struct Blur {
  float w[R + 1];
  float miss[R + 2];
  __device__ __forceinline__ float gain(int i, int n) const {
    const int a = min(max(R - i, 0), R + 1), b = min(max(i + R - (n - 1), 0), R + 1);
    return div_approx(1.0f, 1.0f - miss[a] - miss[b]);
  }
};

struct Malta { float w0, w1, n1; };

struct Plan {
  int h, w, ws;                   // this scale; ws: row stride of the planes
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
// How far bands_kernel reads out of a stack of planes: rows (above), floats.
constexpr int OUT_ROWS = 20, OUT_FLOATS = 128;

// One scale as the bands and the map see it; tiles: rows of tiles of tile_h.
struct Scale {
  const float *rest, *dc;
  float *ac, *act;
  int h, w, ws, tile_h, cols, tiles;
};
struct Size { int h, w, ws; };

// q-th plane, row y, of an (N, P, h, ws) stack
template <typename P>
__device__ __forceinline__ int64_t row_at(const P& p, int plane, int y) {
  return (static_cast<int64_t>(plane) * p.h + y) * p.ws;
}

__device__ __forceinline__ float sqrt_approx(float x) {      // 2^-23 relative (PTX ISA)
  float r;
  asm("sqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// x, but computed anew for all the compiler knows: what follows from it is not
// moved out of a loop, where it would take registers away from every stage.
__device__ __forceinline__ int here(int x) {
  asm volatile("" : "+r"(x));
  return x;
}

template <bool V> struct Flag { static constexpr bool value = V; };

__device__ __forceinline__ void put2(float* f, float a, float b) {
  *reinterpret_cast<float2*>(f) = make_float2(a, b);
}
template <int NP>
__device__ __forceinline__ void load2(const float* f, float* v) {
#pragma unroll
  for (int k = 0; k < NP; ++k) {
    const float2 a = reinterpret_cast<const float2*>(f)[k];
    v[2 * k] = a.x; v[2 * k + 1] = a.y;
  }
}

// --------------------------------------------------------------------------
// low band
// --------------------------------------------------------------------------

template <int TW>
struct LowShared {
  float m[6][8][TW + 2 * R_LF + 4];     // mixed linear light, both images, 8 rows
  float x[5][4][TW + 2 * R_LF];         // the five planes
  float l[5][4][TW];                    // blurred along the row
  float c[5][20][TW];                   // the planes again, until their blur is ready
  float d[3][4][TW];                    // low-band difference terms
  float lut[256];
};

// Four rows of a symmetric column blur in transposed form: every input is added
// into the outputs it reaches, so what is kept are 2R + 2 partial sums, not
// inputs. The first group of four is completed now; as every sum is rewritten
// anyway, the others move up a group for free, and all steps are the same code.
// The outputs lag the inputs by R rows.
template <int S, int R>
__device__ __forceinline__ void down_step(float (&acc)[4 * S], const float (&in)[4],
                                          const Blur<R>& b, float (&out)[4]) {
  // output k of group q lies at 4q - R + k from the first input
#pragma unroll
  for (int q = 0; q <= S; ++q) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float t = q == S ? 0.0f : acc[q * 4 + k];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int e = R + j - k - 4 * q, d = e < 0 ? -e : e;
        if (d <= R) t = fmaf(b.w[d], in[j], t);
      }
      if (q) acc[(q - 1) * 4 + k] = t;
      else out[k] = t;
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
__device__ __forceinline__ float light(const T* f, int64_t i, const Plan& p, const float* lut) {
  return !is_u8<T>::value && p.linear ? Eotf<T, true>::get(f, i, p.inv_l, lut)
                                      : Eotf<T, false>::get(f, i, p.inv_l, lut);
}

// The samples behind two neighbouring pixels, as they are in memory.
template <typename T> struct PairOf { typedef unsigned int type; };
template <> struct PairOf<unsigned char> { typedef unsigned short type; };
template <> struct PairOf<float> { typedef float2 type; };
__device__ __forceinline__ unsigned short turned(unsigned short v, bool t) {
  return t ? static_cast<unsigned short>(v << 8 | v >> 8) : v;
}
__device__ __forceinline__ unsigned int turned(unsigned int v, bool t) { return t ? v << 16 | v >> 16 : v; }
__device__ __forceinline__ float2 turned(float2 v, bool t) {
  return t ? make_float2(v.y, v.x) : v;
}

// Every iteration takes four rows further, in two halves:
//   first   linear light and cone mixes; the long blur along the rows
//   second  XYB; the long blur down the columns
// The latter keeps partial sums in registers. Half of the warps carry them, for
// two columns each, and do both blurs; the others have their registers to
// themselves for the pixelwise work. Each has a loop of its own, barrier for
// barrier the same. Input is asked for half an iteration before it is used.
//
// half: where the 2x2 means of the linear input go, planes [n][x, y][channel],
// or null.
template <int TW>
constexpr int low_columns() {      // warps of either half; see the tasks below
  int w = (5 * TW / 2 + 31) / 32;
  while (2 * (TW + 2 * R_LF + 4) > 64 * w - 5 * TW / 2 || 2 * (TW + 2 * R_LF) > 32 * w) ++w;
  return w;
}

template <typename T, int TW>
__global__ __launch_bounds__(low_columns<TW>() * 64) void low_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape sh, bool pairs, const Plan p,
    const float* __restrict__ lut_g, float* __restrict__ rest, float* __restrict__ dc,
    float* __restrict__ half, Shape hs) {
  extern __shared__ float4 smem[];
  LowShared<TW>& s = *reinterpret_cast<LowShared<TW>*>(smem);
  constexpr int NC = low_columns<TW>() * 32, CX = TW + 2 * R_LF, CM = CX + 4;
  // tasks of 2 x 2 pixels; what does not fit the workers goes to columns to spare
  constexpr int NL = CM / 2 * 4, NX = CX / 2 * 4, IDLE = NC - 5 * TW / 2;
  static_assert(NL <= NC + IDLE && NX <= NC, "one task per thread");
  const int tid = threadIdx.x, n = blockIdx.z, x0 = blockIdx.x * TW, y0 = blockIdx.y * p.tile_h;
  const int rows = min(p.tile_h, p.h - y0), groups = (rows + 3) / 4;
  // Blocks at the left and right border have copies of the loops of their own
  // (side): they would take the way out to the unlikely code in every iteration.
  const bool at_side = !pairs || x0 < 18 || x0 + TW + 18 > p.w;
  const bool single = !pairs || ((p.w & 1) && x0 + TW + 18 > p.w);     // no loads of two
  const auto near_y = [&](int i) { return y0 - 40 + 4 * i < R_LF || y0 - 14 + 4 * i > p.h; };
  if (is_u8<T>::value && tid < 256) s.lut[tid] = lut_g[tid];
  x += n * sh.sn;
  y += n * sh.sn;
  half += n * hs.sn;

  // Task t of iteration i: rows y0 - 18 + 4i .. The pixels just outside the
  // image are mirrored ones.
  typedef typename PairOf<T>::type raw_t;
  const auto ask = [&](auto side, int t, int i, raw_t (&raw)[2][3]) {
    const int r = t / (CM / 2), c = t - r * (CM / 2);
    const int iy = y0 - R_LF - 2 + 4 * i + (r & 1) * 2, ix = x0 - R_LF - 2 + 2 * c;
    const T* f = r >> 1 ? y : x;
    if (!side.value && __builtin_expect(!near_y(i), 1)) {
      f += iy * sh.sh + ix;
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int k = 0; k < 3; ++k) raw[e][k] = *reinterpret_cast<const raw_t*>(f + e * sh.sh + k * sh.sc);
      return;
    }
    const int m0 = mirror(ix, p.w), m1 = mirror(ix + 1, p.w);
    if (side.value && __builtin_expect(single, 0)) {
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const T* g = f + mirror(iy + e, p.h) * sh.sh;
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          const T a[2] = {g[k * sh.sc + m0], g[k * sh.sc + m1]};
          raw[e][k] = *reinterpret_cast<const raw_t*>(a);
        }
      }
      return;
    }
    // the mirror image of a pair is one, the other way around: see mix
    const int at = side.value ? min(min(m0, m1), p.w - 2) : ix;
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      const T* g = f + mirror(iy + e, p.h) * sh.sh + at;
#pragma unroll
      for (int k = 0; k < 3; ++k) raw[e][k] = *reinterpret_cast<const raw_t*>(g + k * sh.sc);
    }
  };
  const auto mix = [&](auto side, int t, int i, const raw_t (&raw)[2][3]) {
    const int r = t / (CM / 2), c = t - r * (CM / 2), col = x0 - R_LF - 2 + 2 * c;
    const bool turn = side.value && !single && (col < 0 || col >= p.w);
    float2 v[2][3];
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float2* o = reinterpret_cast<float2*>(s.m[(r >> 1) * 3][(4 * i + (r & 1) * 2 + e) & 7]) + c;
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        T a[2];
        *reinterpret_cast<raw_t*>(a) = side.value ? turned(raw[e][k], turn) : raw[e][k];
        v[e][k] = make_float2(light(a, 0, p, s.lut), light(a, 1, p, s.lut));
      }
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        const float a = p.mix[k][0], b = p.mix[k][1], d = p.mix[k][2];
        o[k * (8 * CM / 2)] = make_float2(fmaf(a, v[e][0].x, fmaf(b, v[e][1].x, d * v[e][2].x)),
                                          fmaf(a, v[e][0].y, fmaf(b, v[e][1].y, d * v[e][2].y)));
      }
    }
    const int cy = (r & 1) * 2 - R_LF - 2 + 4 * i, cx = 2 * c - R_LF - 2;
    if (hs.sn && cy >= 0 && cy < rows && cx >= 0 && cx < TW && x0 + cx < p.w) {
      float* o = half + (r >> 1) * 3 * hs.sc + (y0 + cy) / 2 * hs.sh + (x0 + cx) / 2;
#pragma unroll
      for (int k = 0; k < 3; ++k)
        o[k * hs.sc] = 0.25f * ((v[0][k].x + v[0][k].y) + (v[1][k].x + v[1][k].y));
    }
  };

  const auto columns = [&](auto side) {
    const int ctx = 2 * tid, pl = ctx / TW, col = ctx - pl * TW, cx = x0 + col;   // two columns
    const float gx[2] = {cx < p.w ? p.lf.gain(cx, p.w) : 0.0f, cx + 1 < p.w ? p.lf.gain(cx + 1, p.w) : 0.0f};
    float* dst = rest + row_at(p, 5 * n + pl, y0) + cx;
    float acc[2][32];
#pragma unroll
    for (int k = 0; k < 32; ++k) acc[0][k] = acc[1][k] = 0.0f;
    const int spare = ctx >= 5 * TW ? tid - 5 * TW / 2 + NL - IDLE : NL;       // task
    raw_t raw[2][3];
    if (spare < NL) ask(side, spare, 0, raw);
    for (int i = 0; i <= 10 + groups; ++i) {
      const bool on = i >= 2 && i <= 9 + groups && ctx < 5 * TW;
      __syncthreads();
      if (on) {        // rows y0 - 24 + 4i .. of the five planes, eight pixels
        const int t = here(tid), r = t / (TW / 8), q = 2 * (t - r * (TW / 8));     // plane * 4 + row
        const float4* f = reinterpret_cast<const float4*>(s.x[0][r]) + q;
        // samples are added to the outputs as they come: as many operations as
        // with pairs of samples, a third of the registers
        float o[8];
        float4 mid[2];
#pragma unroll
        for (int k = 0; k < 10; ++k) {
          const float4 a = f[k];
          const float v[4] = {a.x, a.y, a.z, a.w};
          if (k == 4 || k == 5) mid[k - 4] = a;
#pragma unroll
          for (int c = 0; c < 4; ++c)
#pragma unroll
            for (int u = 0; u < 8; ++u) {
              const int e = 4 * k + c - R_LF - u, d = e < 0 ? -e : e;
              if (d <= R_LF) o[u] = e == -R_LF ? p.lf.w[d] * v[c] : fmaf(p.lf.w[d], v[c], o[u]);
            }
        }
        float4* g = reinterpret_cast<float4*>(s.l[0][r]) + q;
        g[0] = make_float4(o[0], o[1], o[2], o[3]);
        g[1] = make_float4(o[4], o[5], o[6], o[7]);
        g = reinterpret_cast<float4*>(s.c[r >> 2][i % 5 * 4 + (r & 3)]) + q;
        g[0] = mid[0];
        g[1] = mid[1];
      }
      if (spare < NL && i <= 8 + groups) mix(side, here(spare), i, raw);
      __syncthreads();
      if (spare < NL && i < 8 + groups) ask(side, spare, i + 1, raw);
      if (on) {        // output rows y0 - 40 + 4i ..
        const bool edge = near_y(i);
        float in[2][4], out[2][4], old[2][4];
        const float2* f = reinterpret_cast<const float2*>(s.l[pl][0] + col);
        const float2* c = reinterpret_cast<const float2*>(s.c[pl][(i + 1) % 5 * 4] + col);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = f[j * (TW / 2)], b = c[j * (TW / 2)];
          in[0][j] = a.x; in[1][j] = a.y;
          old[0][j] = b.x; old[1][j] = b.y;
        }
        down_step<8>(acc[0], in[0], p.lf, out[0]);
        down_step<8>(acc[1], in[1], p.lf, out[1]);
        if (i >= 10 && cx < p.ws) {
          const int oy = y0 - 40 + 4 * i, left = y0 + rows - oy;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float gy = edge ? p.lf.gain(min(oy + j, p.h - 1), p.h) : 1.0f;
            const float a = out[0][j] * gx[0] * gy, b = out[1][j] * gx[1] * gy;
            if (j < left)
              *reinterpret_cast<float2*>(dst + j * static_cast<int64_t>(p.ws)) =
                  make_float2(old[0][j] - a, old[1][j] - b);
            if (pl >= 2) {
              const float w = p.wdc[pl - 2];
              *reinterpret_cast<float2*>(s.d[pl - 2][j] + col) = make_float2(w * (a * a), w * (b * b));
            }
          }
          dst += 4 * static_cast<int64_t>(p.ws);
        }
      }
    }
  };

  const auto pixels = [&](auto side) {
    const int me = tid - NC;
    raw_t raw[2][3];
    if (me < NL - IDLE) ask(side, me, 0, raw);
    for (int i = 0; i <= 10 + groups; ++i) {
      __syncthreads();
      if (i <= 8 + groups && me < NL - IDLE) mix(side, here(me), i, raw);
      if (i >= 11 && me < TW) {        // the low-band difference, rows y0 - 44 + 4i ..
        const int t = here(me), j = t / (TW / 4), qc = t - j * (TW / 4), oy = y0 - 44 + 4 * i + j, ox = x0 + 4 * qc;
        if (oy < y0 + rows && ox < p.w) {
          const float4* f = reinterpret_cast<const float4*>(s.d[0][j]) + qc;
          const float4 a = f[0], b = f[TW], c = f[2 * TW];
          *reinterpret_cast<float4*>(dc + row_at(p, n, oy) + ox) =
              make_float4(a.x + b.x + c.x, a.y + b.y + c.y, a.z + b.z + c.z, a.w + b.w + c.w);
        }
      }
      __syncthreads();
      if (i < 8 + groups && me < NL - IDLE) ask(side, here(me), i + 1, raw);
      // XYB rows y0 - 20 + 4i ..: half a warp per image
      if (i >= 1 && i <= 8 + groups && me < NX) {
        const int t = here(me), img = (t >> 4) & 1, q = (t >> 5) * 16 + (t & 15);
        const int j = q / (CX / 2) * 2, qc = q % (CX / 2);
        const bool edge = side.value || near_y(i);
        float cur[3][2][2];
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          float v[2][6], mid[2][2];
#pragma unroll
          for (int a = 0; a < 6; ++a) {
            float r[6];
            load2<3>(s.m[img * 3 + k][(4 * i - 4 + j + a) & 7] + 2 * qc, r);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int d = a - e - 2;
              if (d < -2 || d > 2) continue;
              const float w = p.w5[d < 0 ? -d : d];
#pragma unroll
              for (int b = 0; b < 6; ++b) v[e][b] = d == -2 ? w * r[b] : fmaf(w, r[b], v[e][b]);
              if (d == 0) mid[e][0] = r[2], mid[e][1] = r[3];
            }
          }
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int a = 0; a < 2; ++a) {
              const float* t = v[e] + a;
              const float bl = fmaf(p.w5[2], t[0] + t[4], fmaf(p.w5[1], t[1] + t[3], p.w5[0] * t[2]));
              const float pre = fmaxf(bl, 0.0f) + p.bias[k];
              const float g = fmaf(19.245013259874995f * 0.6931471805599453f,
                                   lg2_approx(pre + 9.9710635769299145f), -23.16046239805755f);
              const float c = (mid[e][a] + p.bias[k]) * fmaxf(div_approx(g, pre), 1e-4f);
              cur[k][e][a] = c < p.bias[k] ? p.bias[k] : c;      // NaN stays
            }
        }
        if (edge) {      // the blurs see zeros outside the image
          const int iy = y0 - R_LF + 4 * (i - 1) + j, ix = x0 - R_LF + 2 * qc;
#pragma unroll
          for (int e = 0; e < 2; ++e)
#pragma unroll
            for (int a = 0; a < 2; ++a) {
              const bool in = iy + e >= 0 && iy + e < p.h && ix + a >= 0 && ix + a < p.w;
#pragma unroll
              for (int k = 0; k < 3; ++k) cur[k][e][a] = in ? cur[k][e][a] : 0.0f;
            }
        }
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float o[3][2];
#pragma unroll
          for (int a = 0; a < 2; ++a) {
            const float vx = cur[0][e][a] - cur[1][e][a], vy = cur[0][e][a] + cur[1][e][a];
            const float vb = cur[2][e][a];
            const float ux = __shfl_xor_sync(0xffffffffu, vx, 16);
            const float uy = __shfl_xor_sync(0xffffffffu, vy, 16);
            const float ub = __shfl_xor_sync(0xffffffffu, vb, 16);
            o[0][a] = img ? ux - vx : vx;
            o[1][a] = img ? uy - vy : vy;
            o[2][a] = fmaf(-C_BY, o[1][a], ub - vb);
          }
          float* g = s.x[img * 2][j + e] + 2 * qc;
          put2(g, o[0][0], o[0][1]);
          put2(g + 4 * CX, o[1][0], o[1][1]);
          if (img) put2(g + 8 * CX, o[2][0], o[2][1]);
        }
      }
    }
  };

  // (in this order: loops that run together should be neighbours in memory)
  if (at_side) {
    if (tid < NC) columns(Flag<true>()); else pixels(Flag<true>());
  } else {
    if (tid < NC) columns(Flag<false>()); else pixels(Flag<false>());
  }
}

// --------------------------------------------------------------------------
// the other bands
// --------------------------------------------------------------------------

// Columns of the rings, relative to the tile: the blurs and the line filter
// each need a margin of the stage before.
template <int TW>
struct BandShared {
  float t[4][4 * (TW + 20) + TW + 4];   // rest blurred along the row, a column per thread
  float h[5][4][TW + 20];       // from x0 - 10: and down (plane 4 from x0)
  float u[4][12][TW + 20];      // from x0 - 10: hx0, hy0, hx1, hy1
  float ul[4][4][TW + 20];      //   blurred down
  float mu[4][12][TW + 8];      // from x0 - 4: line filter input, uhf and hf
  float mm[2][20][TW + 8];      //   mf, which is ready earlier
  float a[2][16][TW + 12];      // from x0 - 6: activity
  float al[2][4][TW + 12];      //   blurred down
  float mo[6][4][TW];           // line filter output
  float ac[24][TW];             // the sum of everything else
  // what makes up for the part of a blur outside the image, by column; 0 there
  float g_hf[TW + 20], g_uhf[TW + 12], g_mask[TW];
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
  return div_approx(fmaf(m.w0, r0 - r1, m.w1 * half_open(r0, r1, 0.55f, 1.05f)), den);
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

// A 4 x 2 task of the line filter; m is its first quad in row 0 of a ring of
// nr rows, W floats each, and the samples it needs start at `row`.
template <bool DENSE, int W>
__device__ __forceinline__ void malta_task(const float4* m, int nr, int row, float weight,
                                           float4* o0, float4* o1) {
  float d[10][12];
  const float4* f = m + row * (W / 4);
  const float4* const end = m + nr * (W / 4);
#pragma unroll
  for (int a = 0; a < 10; ++a) {
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const float4 v = f[k];
      d[a][4 * k] = v.x; d[a][4 * k + 1] = v.y; d[a][4 * k + 2] = v.z; d[a][4 * k + 3] = v.w;
    }
    f += W / 4;
    if (f >= end) f -= nr * (W / 4);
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

// Every iteration moves each stage four rows on. The stages alternate between
// two half iterations, so two barriers serve the whole chain:
//   first   the column blurs and the line filter
//   second  the row blur of the input and the pointwise work
// The long column blur is the odd one out: its state are partial sums in
// registers, so that an input row is read once. Half of the warps do the line
// filter, which needs all registers there are, the other half carry those sums;
// each half has a loop of its own, barrier for barrier the same. The two just
// fit the instruction cache, hence no fast path for tiles inside the image.
//
// Both scales go in one launch, the first `na` blocks to `sa`: the short tiles
// of the half scale, mostly margin, would leave the GPU half empty on their own.
template <int TW>
__global__ __launch_bounds__(BW * 32) void bands_kernel(const Plan p, const Scale sa, const Scale sb,
                                                        int na) {
  extern __shared__ float4 smem[];
  BandShared<TW>& s = *reinterpret_cast<BandShared<TW>*>(smem);
  constexpr int NU = TW + 20, NE = TW + 4, QU = NU / 4, QA = (TW + 12) / 4, QO = TW / 4;
  constexpr int NCTX = 4 * NU + NE;
  constexpr int NR = NU / 2, NB = 4 * NR + NE / 2;     // row blur tasks: per plane, all
  static_assert(NB <= BW * 16, "one per thread of half the block");
  static_assert(NCTX <= BW * 32 && NU % 8 == 0 && NE % 8 == 0, "two columns per thread of half the block");
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool full = blockIdx.x < na;
  const Size g = {full ? sa.h : sb.h, full ? sa.w : sb.w, full ? sa.ws : sb.ws};
  const int cols = full ? sa.cols : sb.cols, tiles = full ? sa.tiles : sb.tiles;
  const int tile_h = full ? sa.tile_h : sb.tile_h, block = full ? blockIdx.x : blockIdx.x - na;
  const int line = block / cols, n = line / tiles, x0 = (block - line * cols) * TW;
  const int y0 = (line - n * tiles) * tile_h;
  const int rows = min(tile_h, g.h - y0), last = 6 + (rows + 3) / 4;
  const bool at_side = x0 < 20 || x0 + TW + 20 > g.w;
  const float* __restrict__ rest = (full ? sa.rest : sb.rest) + row_at(g, 5 * n, 0);
  float* __restrict__ ac_g = (full ? sa.ac : sb.ac) + row_at(g, n, 0);
  float* __restrict__ act_g = (full ? sa.act : sb.act) + row_at(g, n, 0);
  // In iteration i the hf blur, the uhf blur and the output start at rows
  // y0 - 11, y0 - 18 and y0 - 28 (+ 4i); the line filter two below the last.
  const auto near_y = [&](int i) { return y0 - 28 + 4 * i < 8 || y0 + 4 * i + 12 > g.h; };

  // The next input rows, y0 + 4i .., blurred along the row, eight pixels a task:
  // planes 0..3 from x0 - 9, plane 4 from x0 - 1. Asked for half an iteration
  // before they are used. What is outside the image is read as well: other
  // rows, or the padding in front of the planes. It is thrown out below.
  const auto ask = [&](int t, int i, float (&raw)[24]) {
    const int pl = t < 4 * NR ? t / NR : 4, c = t - pl * NR;
    const int bw = pl < 4 ? NU / 8 : NE / 8, row = c / bw, bq = c - row * bw;
    const float4* f = reinterpret_cast<const float4*>(
        rest + row_at(g, pl, y0 + 4 * i + row) + (x0 - 16 + (pl < 4 ? 0 : 8) + 8 * bq));
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      const float4 a = f[k];
      raw[4 * k] = a.x; raw[4 * k + 1] = a.y; raw[4 * k + 2] = a.z; raw[4 * k + 3] = a.w;
    }
  };
  const auto across = [&](int t, int i, float (&raw)[24]) {
    const int pl = t < 4 * NR ? t / NR : 4, c = t - pl * NR;
    const int bw = pl < 4 ? NU / 8 : NE / 8, row = c / bw, bq = c - row * bw;
    if (__builtin_expect(at_side || near_y(i), 0)) {
      const int iy = y0 + 4 * i + row, bx = x0 - 16 + (pl < 4 ? 0 : 8) + 8 * bq;
      const bool in_y = iy >= 0 && iy < g.h;
#pragma unroll
      for (int k = 0; k < 6; ++k) {
        const bool in = in_y && bx + 4 * k >= 0 && bx + 4 * k < g.ws;
#pragma unroll
        for (int e = 0; e < 4; ++e) raw[4 * k + e] = in ? raw[4 * k + e] : 0.0f;
      }
    }
    float o[2][4];
    blur_across(p.hf, raw, o[0]);
    blur_across(p.hf, raw + 4, o[1]);
    float* f = s.t[row] + pl * NU + 8 * bq;
    put4(f, o[0]);
    put4(f + 4, o[1]);
  };
  // Split the input into mf and what is above it: rows ra .., columns x0 - 10 ..
  const auto split = [&](int i, const auto& between) {
    const int t = here(tid - 6 * 32), j = t / (NU / 2), qc = t - j * (NU / 2), iy = y0 - 11 + 4 * i + j, ix = x0 - 10 + 2 * qc;
    const bool in_y = iy >= 0 && iy < g.h, inside = in_y && ix >= 0 && ix < g.ws;
    float c[4][2], mf[5][2];
    const float* const at = inside ? rest + row_at(g, 0, iy) + ix : rest;
#pragma unroll
    for (int k = 0; k < 4; ++k) load2<1>(at + row_at(g, k, 0), c[k]);
    between();        // while those are on their way
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (!inside) c[k][0] = c[k][1] = 0.0f;
      load2<1>(s.h[k][j] + 2 * qc, mf[k]);
    }
    const int co = 2 * qc - 10, cm = 2 * qc - 6;
    const bool core = co >= 0 && co < TW;
    mf[4][0] = mf[4][1] = 0.0f;
    if (core) load2<1>(s.h[4][j] + co, mf[4]);
    float gx[2];
    load2<1>(s.g_hf + 2 * qc, gx);
    float gy = 1.0f;
    if (__builtin_expect(near_y(i), 0)) gy = in_y ? p.hf.gain(iy, g.h) : 0.0f;
    float hx[2][2], hy[2][2], mx[2], my[2], ac[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const float gain = gy * gx[a];
      const bool in = gain != 0.0f;
      // rounded here for both images alike: were only one of the differences
      // below fused with its product, equal images would not cancel
      const float mx0 = __fmul_rn(mf[0][a], gain), my0 = __fmul_rn(mf[1][a], gain);
      const float mdx = __fmul_rn(mf[2][a], gain), mdy = __fmul_rn(mf[3][a], gain);
      const float mx1 = mx0 - mdx, my1 = my0 - mdy;
      const float db = fmaf(C_BY, mdy, mf[4][a] * gain);
      const float sx[2] = {c[0][a] - mx0, (c[0][a] - c[2][a]) - mx1};
      const float sy[2] = {c[1][a] - my0, (c[1][a] - c[3][a]) - my1};
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const float sup = fmaf(div_approx(46.0f, fmaf(sy[m], sy[m], 46.0f)), 1.0f - 0.653020556257f,
                               0.653020556257f);
        hx[m][a] = in ? sx[m] * sup : 0.0f;
        hy[m][a] = in ? sy[m] : 0.0f;
      }
      const float bx0 = remove0(mx0, 0.29f), bx1 = remove0(mx1, 0.29f);
      const float by0 = amplify0(my0, 0.1f), by1 = amplify0(my1, 0.1f);
      mx[a] = in ? malta_diff(bx0, bx1, p.mal[4]) : 0.0f;
      my[a] = in ? malta_diff(by0, by1, p.mal[5]) : 0.0f;
      const float dx = bx0 - bx1, dy = by0 - by1;
      ac[a] = fmaf(p.wmf[0], dx * dx, fmaf(p.wmf[1], dy * dy, p.wmf[2] * (db * db)));
    }
    const int ru = (4 * i + j) % 12;
    put2(s.u[0][ru] + 2 * qc, hx[0][0], hx[0][1]);
    put2(s.u[1][ru] + 2 * qc, hy[0][0], hy[0][1]);
    put2(s.u[2][ru] + 2 * qc, hx[1][0], hx[1][1]);
    put2(s.u[3][ru] + 2 * qc, hy[1][0], hy[1][1]);
    if (cm >= 0 && cm < TW + 8) {
      float* f = s.mm[0][(4 * i + j) % 20] + cm;
      put2(f, mx[0], mx[1]);
      put2(f + 20 * (TW + 8), my[0], my[1]);
    }
    if (core) put2(s.ac[(4 * i + j) % 24] + co, ac[0], ac[1]);
  };
  // The two upper bands and the activity: rows rb .., columns x0 - 6 ..
  const auto upper = [&](int i) {
    constexpr int NP = (TW + 12) / 2;
    const int t = here(tid), j = t / NP, qc = t - j * NP, iy = y0 - 18 + 4 * i + j;
    if (j >= 4) return;
    const int rc_ = (4 * i + j - 7 + 24) % 12;
    float v[4][10], c[4][2];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      load2<5>(s.ul[k][j] + 2 * qc, v[k]);
      load2<1>(s.u[k][rc_] + 4 + 2 * qc, c[k]);
    }
    const bool in_y = iy >= 0 && iy < g.h;
    float gx[2];
    load2<1>(s.g_uhf + 2 * qc, gx);
    float gy = 1.0f;
    if (__builtin_expect(near_y(i), 0)) gy = in_y ? p.uhf.gain(iy, g.h) : 0.0f;
    float act[2][2], md[4][2], l2[2];
#pragma unroll
    for (int a = 0; a < 2; ++a) {
      const float gain = gy * gx[a];
      const bool in = gain != 0.0f;
      float lo[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float* q = v[k] + 4 + a;
        // rounded, here and below: equal images have to cancel, whatever is fused
        lo[k] = __fmul_rn(fmaf(p.uhf.w[3], q[-3] + q[3], fmaf(p.uhf.w[2], q[-2] + q[2],
                          fmaf(p.uhf.w[1], q[-1] + q[1], p.uhf.w[0] * q[0]))), gain);
      }
      float ux[2], uy[2], hx[2], hy[2];
#pragma unroll
      for (int m = 0; m < 2; ++m) {
        const float lx = lo[2 * m], ly = soft_clamp(lo[2 * m + 1], 28.4691806922f);
        ux[m] = remove0(c[2 * m][a] - lx, 0.04f);
        uy[m] = __fmul_rn(soft_clamp(c[2 * m + 1][a] - ly, 5.19175294647f), 2.69313763794f);
        hx[m] = remove0(lx, 1.5f);
        hy[m] = amplify0(__fmul_rn(ly, 2.155f), 0.132f);
        const float xd = (ux[m] + hx[m]) * 2.5f, yd = (uy[m] + hy[m]) * 0.4f;
        // sqrt(e + off) - sqrt(off), without the cancellation
        const float e = 6.19424080439f * sqrt_approx(fmaf(xd, xd, yd * yd));
        constexpr float off = (float)(6.19424080439 * 12.61050594197);
        constexpr float root = 8.838128222070164f;
        act[m][a] = in ? div_approx(e, sqrt_approx(e + off) + root) : 0.0f;
      }
      md[0][a] = in ? malta_diff(ux[0], ux[1], p.mal[0]) : 0.0f;
      md[1][a] = in ? malta_diff(uy[0], uy[1], p.mal[1]) : 0.0f;
      md[2][a] = in ? malta_diff(hx[0], hx[1], p.mal[2]) : 0.0f;
      md[3][a] = in ? malta_diff(hy[0], hy[1], p.mal[3]) : 0.0f;
      l2[a] = l2_asym(hx[0], hx[1], p.l2[0]) + l2_asym(hy[0], hy[1], p.l2[1]);
    }
    const int ru = (4 * i + j) % 12, cm = 2 * qc - 2, co = 2 * qc - 6;
    put2(s.a[0][(4 * i + j) & 15] + 2 * qc, act[0][0], act[0][1]);
    put2(s.a[1][(4 * i + j) & 15] + 2 * qc, act[1][0], act[1][1]);
    if (cm >= 0 && cm < TW + 8) {
#pragma unroll
      for (int k = 0; k < 4; ++k) put2(s.mu[k][ru] + cm, md[k][0], md[k][1]);
    }
    if (co >= 0 && co < TW) {
      float* f = s.ac[(4 * i + j - 7 + 48) % 24] + co;
      const float2 q = *reinterpret_cast<const float2*>(f);
      put2(f, q.x + l2[0], q.y + l2[1]);
    }
  };
  // Everything meets: rows re ..
  const auto meet = [&](int t, int i) {
    const int j = t / QO, qc = t - j * QO, iy = y0 - 28 + 4 * i + j, ix = x0 + 4 * qc;
    if (j >= 4) return;
    float m[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < 6; ++k) {
      float v[4];
      load4<1>(s.mo[k][(j + 2) & 3] + 4 * qc, v);
#pragma unroll
      for (int a = 0; a < 4; ++a) m[a] += v[a];
    }
    const int rs = (4 * i + j - 17 + 48) % 24;
    if (j < 2) {      // these two rows are output next time
      int rn = rs + 4;
      if (rn >= 24) rn -= 24;
      float v[4];
      load4<1>(s.ac[rn] + 4 * qc, v);
#pragma unroll
      for (int a = 0; a < 4; ++a) v[a] += m[a];
      put4(s.ac[rn] + 4 * qc, v);
    }
    if (i < 7 || iy >= y0 + rows || ix >= g.ws) return;
    float act[2][4], v[4];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      float w[16];
      load4<4>(s.al[k][j] + 4 * qc, w);
      blur_across(p.mask, w, act[k]);
    }
    load4<1>(s.ac[rs] + 4 * qc, v);
    float gx[4];
    load4<1>(s.g_mask + 4 * qc, gx);
    float gy = 1.0f;
    if (__builtin_expect(near_y(i), 0)) gy = p.mask.gain(iy, g.h);
    float oa[4], om[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const float gain = gy * gx[a];
      const bool in = gain != 0.0f;
      const float d = (act[0][a] - act[1][a]) * gain;
      oa[a] = fmaf(10.0f, d * d, j < 2 ? v[a] : v[a] + m[a]);
      // the padding never wins a minimum in the erosion
      om[a] = in ? act[0][a] * gain : INFINITY;
    }
    put4(ac_g + row_at(g, 0, iy) + ix, oa);
    put4(act_g + row_at(g, 0, iy) + ix, om);
  };

  if (at_side) {
    const auto gain = [&](const auto& b, int x) { return x >= 0 && x < g.w ? b.gain(x, g.w) : 0.0f; };
    if (tid < TW + 20) s.g_hf[tid] = gain(p.hf, x0 - 10 + tid);
    if (tid < TW + 12) s.g_uhf[tid] = gain(p.uhf, x0 - 6 + tid);
    if (tid < TW) s.g_mask[tid] = gain(p.mask, x0 + tid);
  } else {
    if (tid < TW + 20) s.g_hf[tid] = 1.0f;
    if (tid < TW + 12) s.g_uhf[tid] = 1.0f;
    if (tid < TW) s.g_mask[tid] = 1.0f;
  }

  if (warp < 6) {
    // Line filter: planes 0, 1 are uhf, 2, 3 hf, 4, 5 mf. The first four sit in
    // the ring at (row - (y0 - 18)) % 12, mf at (row - (y0 - 11)) % 20.
    const int nr = warp < 4 ? 12 : 20, half = lane / QO, qc = lane - half * QO;
    const float4* ring = reinterpret_cast<const float4*>(warp < 4 ? s.mu[warp][0] : s.mm[warp - 4][0]) + qc;
    float4* mo = reinterpret_cast<float4*>(s.mo[warp][2 * half]) + qc;
    for (int i = -5; i <= last; ++i) {
      __syncthreads();
      if (i >= 6 && lane < 2 * QO) {
        const int row = (4 * i + 2 * half + (warp < 4 ? -12 : -19 + 20)) % nr;
        const float wt = (warp & 1) ? 1.0f : p.xmul;
        if (warp < 2)
          malta_task<true, TW + 8>(ring, nr, row, wt, mo, mo + QO);
        else
          malta_task<false, TW + 8>(ring, nr, row, wt, mo, mo + QO);
      }
      __syncthreads();
      if (warp < 5) {
        if (i >= 3) upper(i);
      } else if (i >= 6) {
        meet(here(lane), i);
      }
    }
    return;
  }

  // two neighbouring columns
  const int ctx = 2 * (tid - 6 * 32), cpl = ctx < 4 * NU ? ctx / NU : 4, ccol = ctx - cpl * NU;
  float acc[2][16];
#pragma unroll
  for (int k = 0; k < 16; ++k) acc[0][k] = acc[1][k] = 0.0f;
  for (int i = -5; i <= last; ++i) {
    const bool more = 4 * i < rows + 16 && (NB == BW * 16 || tid - 6 * 32 < NB);
    __syncthreads();
    float raw[24];
    if (more) ask(here(tid - 6 * 32), i, raw);
    if (i >= -4 && ctx < NCTX) {
      float in[2][4], o[2][4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 a = *reinterpret_cast<const float2*>(s.t[j] + ctx);
        in[0][j] = a.x; in[1][j] = a.y;
      }
      down_step<4>(acc[0], in[0], p.hf, o[0]);
      down_step<4>(acc[1], in[1], p.hf, o[1]);
      if (i >= 0) {
#pragma unroll
        for (int a = 0; a < 2; ++a) {
          const int c = ccol + a + (cpl < 4 ? 1 : -1);
          if (c < 0 || c >= (cpl < 4 ? NU : TW)) continue;
#pragma unroll
          for (int j = 0; j < 4; ++j) s.h[cpl][j][c] = o[a][j];
        }
      }
    }
    // 2.5 and a bit over 1 warps, on the schedulers that have the least to do
    if (warp != 9 && i >= 3) {
      const int t = here((warp < 9 ? warp - 6 : warp - 10) * 32 + lane);
      float o[4][4];
      if (warp < 9) {                                     // the hf input
        if (t < 4 * QU) {
          const int pl = t / QU, qc = t % QU, r0 = (4 * i - 10 + 24) % 12;
          const float* f = s.u[pl][0] + 4 * qc;
          blur_down(p.uhf, [&](int a) {
            int r = r0 + a;
            if (r >= 12) r -= 12;
            return *reinterpret_cast<const float4*>(f + r * NU);
          }, o);
#pragma unroll
          for (int j = 0; j < 4; ++j) put4(s.ul[pl][j] + 4 * qc, o[j]);
        }
      } else if (t < 2 * QA && i >= 7) {                  // activity
        const int pl = t / QA, qc = t % QA, r0 = 4 * i - 16;
        const float* f = s.a[pl][0] + 4 * qc;
        blur_down(p.mask, [&](int a) {
          return *reinterpret_cast<const float4*>(f + ((r0 + a) & 15) * (TW + 12));
        }, o);
#pragma unroll
        for (int j = 0; j < 4; ++j) put4(s.al[pl][j] + 4 * qc, o[j]);
      }
    }
    __syncthreads();
    const auto rows_done = [&] {
      if (more) across(here(tid - 6 * 32), i, raw);
    };
    if (warp < 11 && i >= 0 && 4 * i < rows + 20 && tid - 6 * 32 < 2 * NU) {
      split(i, rows_done);
    } else {
      rows_done();
      if (warp == 11 && i >= 6) meet(here(32 + lane), i);
    }
  }
}

// --------------------------------------------------------------------------
// the map
// --------------------------------------------------------------------------

constexpr int FW = 128, FH = 32;       // of a finish block; a warp owns 8 rows

enum { OUT_MAP = 1, OUT_MAX = 2, OUT_NORM = 4 };

// Four pixels of the map of one scale, from its planes. The mask is the smallest
// three of {v, 2v, 2v, the eight neighbours three pixels away}, mixed.
__device__ __forceinline__ void quad(const float* __restrict__ dc, const float* __restrict__ ac,
                                     const float* __restrict__ act, const Size& g, int iy, int ix,
                                     float (&o)[4]) {
  const int64_t at = static_cast<int64_t>(iy) * g.ws + ix;
  float v[3][12];
#pragma unroll
  for (int a = 0; a < 3; ++a) {
    const int r = iy + 3 * a - 3;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const int q = ix + 4 * c - 4;
      const bool in = r >= 0 && r < g.h && q >= 0 && q < g.ws;
      float4 t = *reinterpret_cast<const float4*>(in ? act + static_cast<int64_t>(r) * g.ws + q : act);
      if (!in) t = make_float4(INFINITY, INFINITY, INFINITY, INFINITY);
      v[a][4 * c] = t.x; v[a][4 * c + 1] = t.y; v[a][4 * c + 2] = t.z; v[a][4 * c + 3] = t.w;
    }
  }
  const float4 d4 = *reinterpret_cast<const float4*>(dc + at);
  const float4 a4 = *reinterpret_cast<const float4*>(ac + at);
  const float dv[4] = {d4.x, d4.y, d4.z, d4.w}, av[4] = {a4.x, a4.y, a4.z, a4.w};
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
    const float g_ac = fmaf(S, div_approx(2.5485944793f, fmaf(0.451936922203f, mask, 0.829591754942f)), S);
    const float g_dc = fmaf(S, div_approx(0.505054525019f, fmaf(3.87449418804f, mask, 0.20025578522f)), S);
    o[c] = sqrt_approx(fmaf(dv[c], g_dc * g_dc, av[c] * (g_ac * g_ac)));
  }
}

// The map, the half scale's mixed in: a block makes its part of that first.
// partial: 6 floats per block, (hi, lo) of three power sums or the maximum.
template <int MODE>
__global__ void finish_kernel(const Scale sa, const Scale sb, bool two, float pw, float* __restrict__ map,
                              float2* __restrict__ partial, int blocks) {
  __shared__ float2 sm[3][4];
  __shared__ float4 hm[FH / 2][FW / 8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int n = blockIdx.z, ix = blockIdx.x * FW + 4 * lane;
  if (two) {
    const Size g = {sb.h, sb.w, sb.ws};
    const int64_t plane = row_at(g, n, 0);
    const int q = lane & 15, hx = blockIdx.x * (FW / 2) + 4 * q;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      const int r = warp * 4 + (lane >> 4) * 2 + k, hy = blockIdx.y * (FH / 2) + r;
      if (hx >= g.w || hy >= g.h) break;
      float o[4];
      quad(sb.dc + plane, sb.ac + plane, sb.act + plane, g, hy, hx, o);
      hm[r][q] = make_float4(o[0], o[1], o[2], o[3]);
    }
    __syncthreads();
  }
  const Size g = {sa.h, sa.w, sa.ws};
  const int64_t plane = row_at(g, n, 0);
  float top = 0.0f;
  FF sum[3] = {};
  if (ix < g.w) {
    for (int k = 0; k < FH / 4; ++k) {
      const int r = warp * (FH / 4) + k, iy = blockIdx.y * FH + r;
      if (iy >= g.h) break;
      float o[4];
      quad(sa.dc + plane, sa.ac + plane, sa.act + plane, g, iy, ix, o);
      if (two) {
        const float2 h = reinterpret_cast<const float2*>(hm[r >> 1])[lane];
#pragma unroll
        for (int c = 0; c < 4; ++c) o[c] = fmaf(0.85f, o[c], 0.5f * (c < 2 ? h.x : h.y));
      }
      if (MODE & OUT_MAP) {
        float* f = map + (static_cast<int64_t>(n) * g.h + iy) * g.w + ix;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          if (ix + c < g.w) f[c] = o[c];
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (ix + c >= g.w) break;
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
  partial += (static_cast<int64_t>(n) * blocks + blockIdx.y * gridDim.x + blockIdx.x) * 3;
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
  partial += static_cast<int64_t>(blockIdx.x) * blocks * 3;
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
    for (int k = 0; k < 3; ++k) v[k] += FF{partial[b * 3 + k].x, partial[b * 3 + k].y}.value();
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
static int pick_tile_h(int64_t wide, int h, int sms, int halo) {
  int best = 0;
  int64_t cost = 0;
  for (int k = 1; k <= 64; ++k) {
    const int t = (div_up(h, k) + 3) / 4 * 4;
    const int64_t blocks = wide * div_up(h, t);
    const int64_t c = (blocks + sms - 1) / sms * (t + halo);
    if (!best || c < cost) {
      best = t;
      cost = c;
    }
    if (t <= 4) break;
  }
  return best;
}

// The same for two sizes of tiles in one launch, the taller first, the others in
// the gaps those leave. Tiles at the border are slower than the rest: tall ones
// have to be worth a tenth more.
static void pick_tiles(Scale& a, Scale& b, int images, int sms, int halo) {
  int64_t best = -1;
  int ha = 0, hb = 0;
  for (int i = 1, last = 0; i <= 32; ++i) {
    const int ta = (div_up(a.h, i) + 3) / 4 * 4;
    if (ta == last) continue;
    last = ta;
    const int64_t xa = ta + halo, na = static_cast<int64_t>(a.cols) * images * div_up(a.h, ta);
    const int64_t t0 = na / sms * xa, late = na % sms, base = late ? t0 + xa : t0, more = xa / 10;
    if (best >= 0 && base + more >= best) continue;
    for (int j = 1, prev = 0; j <= 32; ++j) {
      const int tb = (div_up(b.h, j) + 3) / 4 * 4;
      if (tb == prev) continue;
      prev = tb;
      const int64_t xb = tb + halo, nb = static_cast<int64_t>(b.cols) * images * div_up(b.h, tb);
      int64_t t = base;
      while (best < 0 || t + more < best) {
        const int64_t u = (t - t0) / xb, v = late && t >= t0 + xa ? (t - t0 - xa) / xb : 0;
        if ((sms - late) * u + late * v >= nb) {
          best = t + more;
          ha = ta;
          hb = tb;
          break;
        }
        const int64_t next = t0 + (u + 1) * xb;
        t = late ? min(next, t0 + xa + (v + 1) * xb) : next;
      }
      if (tb <= 4) break;
    }
    if (ta <= 4) break;
  }
  a.tile_h = ha;
  b.tile_h = hb;
  a.tiles = div_up(a.h, ha);
  b.tiles = div_up(b.h, hb);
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

static Plan make_plan(int h, int w, double inv_l, bool linear, double it,
                      double asym, double xmul) {
  static const double mix[3][3] = {{0.29956550340058319, 0.63373087833825936, 0.077705617820981968},
                                   {0.22158691104574774, 0.69391388044116142, 0.0987313588422},
                                   {0.02, 0.02, 0.20480129041026129}};
  static const double bias[3] = {1.7557483643287353, 1.7557483643287353, 12.226454707163354};
  Plan p{};
  p.h = h;
  p.w = w;
  p.ws = (w + 3) & ~3;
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

template <typename T, int TW>
static int run_low(const T* x, const T* y, const Shape& sh, bool pairs, Plan p, const float* lut,
                   const Scale& to, float* half, const Shape& hs, int sms, int device, cudaStream_t st) {
  const int cols = div_up(p.w, TW);
  p.tile_h = pick_tile_h(static_cast<int64_t>(cols) * sh.n, p.h, sms, 2 * R_LF + 12);
  FA_LAUNCH_BIG(sizeof(LowShared<TW>), dim3(cols, div_up(p.h, p.tile_h), sh.n),
                low_columns<TW>() * 64, st, low_kernel<T, TW>)(
      x, y, sh, pairs, p, lut, const_cast<float*>(to.rest), const_cast<float*>(to.dc), half, hs);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

// b.h == 0: only the one scale
template <int TW>
static int run_bands(const Plan& p, Scale a, Scale b, int images, int sms, int device, cudaStream_t st) {
  a.cols = div_up(a.w, TW);
  b.cols = div_up(b.w, TW);
  if (b.h) {
    pick_tiles(a, b, images, sms, 48);
  } else {
    a.tile_h = pick_tile_h(static_cast<int64_t>(a.cols) * images, a.h, sms, 48);
    a.tiles = div_up(a.h, a.tile_h);
  }
  const int na = a.cols * a.tiles * images, nb = b.cols * b.tiles * images;
  FA_LAUNCH_BIG(sizeof(BandShared<TW>), na + nb, BW * 32, st, bands_kernel<TW>)(p, a, b, na);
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
  const Plan full = make_plan(H, W, inv_l, linear != 0, intensity, asym, xmul);
  const Plan half = make_plan((H + 1) / 2, (W + 1) / 2, 1.0, true, intensity, asym, xmul);
  const int64_t plane = static_cast<int64_t>(H) * full.ws;
  const int64_t hplane = two ? static_cast<int64_t>(half.h) * half.ws : 0;
  // as many images at a time as make up about a 1080p frame
  const int chunk = static_cast<int>(min(static_cast<int64_t>(N), max(int64_t(1), (int64_t(1) << 21) / plane)));
  const int fb = div_up(W, FW) * div_up(H, FH);
  const int64_t np = want_map ? 0 : int64_t(3) * N * fb;
  // Per image and scale: the residuals of the low band (5 planes), dc, ac, act.
  // The half-size input is gone before ac and act come, and sits in their place.
  // Margins, for loads that reach out of the planes (below there are dc, ac, act).
  const int64_t planes = 8 * (plane + hplane);
  const int64_t front = static_cast<int64_t>(OUT_ROWS) * full.ws + OUT_FLOATS, margins = front + OUT_FLOATS;
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = 8 * np + 4 * (margins + planes * chunk);
    return FA_OK;
  }
  if (!x || !y || !out || (dtype == FA_U8 && !lut)) return FA_E_ARG;

  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const Device dev = device_info();
  const bool big_low = dev.shared >= (int)sizeof(LowShared<96>);
  const bool big_bands = dev.shared >= (int)sizeof(BandShared<60>);
  const float* table = static_cast<const float*>(lut);
  float* const f = static_cast<float*>(work) + front;
  float2* partial = reinterpret_cast<float2*>(f + planes * chunk + OUT_FLOATS);
  const auto scale = [&](const Plan& p, float* at, int64_t size) {
    size *= chunk;
    return Scale{at, at + 5 * size, at + 6 * size, at + 7 * size, p.h, p.w, p.ws, 0, 0, 0};
  };
  const Scale a = scale(full, f, plane), b = two ? scale(half, f + 8 * plane * chunk, hplane) : Scale{};
  float* const lin = a.ac;
  for (int n0 = 0; n0 < N; n0 += chunk) {
    const int m = min(chunk, N - n0);
    const Shape hs{m, 3, half.h, half.w, 6 * hplane, hplane, half.ws};
    int rc = FA_OK;
    FA_IQA_DISPATCH(dtype, {
      const scalar_t* u = static_cast<const scalar_t*>(x) + n0 * sn;
      const scalar_t* v = static_cast<const scalar_t*>(y) + n0 * sn;
      const Shape shape{m, 3, H, W, sn, sc, sh};
      const bool pairs = pairs_aligned<scalar_t>(u, v, shape);
      rc = big_low ? run_low<scalar_t, 96>(u, v, shape, pairs, full, table, a, lin, hs, dev.sms, device, st)
                   : run_low<scalar_t, 48>(u, v, shape, pairs, full, table, a, lin, hs, dev.sms, device, st);
    })
    if (rc == FA_OK && two) {
      const float* const v = lin + 3 * hplane;
      rc = big_low ? run_low<float, 96>(lin, v, hs, true, half, table, b, nullptr, {}, dev.sms, device, st)
                   : run_low<float, 48>(lin, v, hs, true, half, table, b, nullptr, {}, dev.sms, device, st);
    }
    if (rc == FA_OK) rc = big_bands ? run_bands<60>(full, a, b, m, dev.sms, device, st)
                                    : run_bands<28>(full, a, b, m, dev.sms, device, st);
    if (rc != FA_OK) return rc;
    const dim3 grid(div_up(W, FW), div_up(H, FH), m);
    float2* const sums = partial + int64_t(3) * n0 * fb;
    if (want_map)
      finish_kernel<OUT_MAP><<<grid, 128, 0, st>>>(
          a, b, two, 0.0f, static_cast<float*>(out) + n0 * static_cast<int64_t>(H) * W, nullptr, fb);
    else if (pw == 0.0)
      finish_kernel<OUT_MAX><<<grid, 128, 0, st>>>(a, b, two, 0.0f, nullptr, sums, fb);
    else
      finish_kernel<OUT_NORM><<<grid, 128, 0, st>>>(a, b, two, static_cast<float>(pw), nullptr, sums, fb);
    FA_LAUNCH_CHECK();
  }
  if (!want_map) {
    score_kernel<<<N, 256, 0, st>>>(partial, fb, static_cast<double>(H) * W, static_cast<float>(pw),
                                    static_cast<double*>(out));
    FA_LAUNCH_CHECK();
  }
  return FA_OK;
}

}  // extern "C"
