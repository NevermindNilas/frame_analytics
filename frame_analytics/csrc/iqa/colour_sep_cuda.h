// The separable-filter engine under scielab and flip on CUDA: one kernel from
// the input pair to the pooled error, no intermediate in device memory.
//
// Both metrics filter three opponent planes of either image with a handful of
// Gaussians (or derivatives) and compare the results pixel by pixel. A block
// owns a strip of BW columns and marches down SEG rows of it, S rows a step:
//
//   stage   decode the next rows, BW + 2R wide, into shared memory
//   rows    NC row filters of them, appended to NC column buffers
//   cols    the column filters, S / 8 output rows per thread, and the
//           metric's epilogue straight into the thread's accumulator
//   slide   move the last 2R rows of each column buffer back to its start
//
// so a source row is decoded and row-filtered once per strip. Shared-memory
// traffic, not arithmetic, is what limits such a kernel; hence
//   * the two images travel as one float2: 64-bit loads, and both see exactly
//     the same instructions (identical images then score exactly 0);
//   * a thread filters PX neighbouring columns, or Q neighbouring rows, from
//     one window held in registers: 2r + Q loads for Q outputs, not Q (2r + 1).
//
// The metric M supplies (all static constexpr where possible):
//   R, BW, S, SUB       lead radius, strip width, rows per step, rows staged at once
//   NC, src(c), rad(c), odd(c)    row filters: source plane, radius, antisymmetric?
//   NF, vsrc(f), out(f), vodd(f)  column filters: row filter they read, output
//                                 they add to, antisymmetric?
//   NOUT, REFLECT       outputs per image; reflect or replicate at the border
//   Par                 its constants, with float h[NC][R + 1], v[NF][R + 1]
//   front(r, g, b, par, out[3]), error(const float2 (&)[NOUT], par)

#ifndef FRAME_ANALYTICS_COLOUR_SEP_CUDA_H
#define FRAME_ANALYTICS_COLOUR_SEP_CUDA_H

#include "colour_cuda.h"

#include <utility>

namespace fa {
namespace iqa {
namespace sep {

constexpr int NT = 256, PX = 2;

#define FA_HDC static __host__ __device__ constexpr

template <class M>
struct Layout {
  static constexpr int BW = M::BW, S = M::S, SUB = M::SUB, R = M::R;
  static constexpr int GROUPS = NT / BW;         // of output rows
  static constexpr int Q = S / GROUPS;           // output rows per thread
  static constexpr int SW = (BW + 2 * R + 1) & ~1;   // staged width
  FA_HDC int hist(int c) { return R + M::rad(c); }
  FA_HDC int rows(int c) { return hist(c) + S; }
  FA_HDC int off(int c) { int o = 0; for (int i = 0; i < c; ++i) o += rows(i) * BW; return o; }
  static constexpr int STAGE = (off(M::NC) + 1) & ~1;    // offsets in float2
  static constexpr int LUT = STAGE + 3 * SUB * SW;
  static constexpr int BYTES = (LUT + 128) * 8;
  FA_HDC int plane_rad(int p) {
    int r = 0;
    for (int c = 0; c < M::NC; ++c) if (M::src(c) == p && M::rad(c) > r) r = M::rad(c);
    return r;
  }
  static_assert(BW * GROUPS == NT && Q * GROUPS == S && S % SUB == 0 && S % (NT / BW) == 0, "");
};

__device__ __forceinline__ float2 fma2(float k, float2 a, float2 b) {
  return make_float2(fmaf(k, a.x, b.x), fmaf(k, a.y, b.y));
}
__device__ __forceinline__ float2 mul2(float k, float2 a) { return make_float2(k * a.x, k * a.y); }
template <bool ODD>
__device__ __forceinline__ float2 pair2(float2 a, float2 b) {   // a: the tap at -j, b: at +j
  return ODD ? make_float2(__fsub_rn(b.x, a.x), __fsub_rn(b.y, a.y))
             : make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}

// k[0..r] on a window centred at w[0]
template <int r, bool ODD>
__device__ __forceinline__ float2 fir(const float* k, const float2* w) {
  float2 s = ODD ? mul2(k[1], pair2<true>(w[-1], w[1])) : mul2(k[0], w[0]);
  #pragma unroll
  for (int j = ODD ? 2 : 1; j <= r; ++j) s = fma2(k[j], pair2<ODD>(w[-j], w[j]), s);
  return s;
}

template <class M, int C, int P>
__device__ __forceinline__ void row_filter(const typename M::Par& par, const float2* ctr, float4* out) {
  if constexpr (M::src(C) == P) {
    const float2 a = fir<M::rad(C), M::odd(C)>(par.h[C], ctr);
    const float2 b = fir<M::rad(C), M::odd(C)>(par.h[C], ctr + 1);
    *out = make_float4(a.x, a.y, b.x, b.y);
  }
}

// every row filter of plane P, for the column pair at x; dst: row of buffer 0
template <class M, int P, int... C>
__device__ __forceinline__ void row_plane(const typename M::Par& par, const float2* stage_row, int x,
                                          float2* buf, int row, std::integer_sequence<int, C...>) {
  using L = Layout<M>;
  constexpr int RP = L::plane_rad(P), LO = (M::R - RP) & ~1, SH = (M::R - RP) - LO;
  constexpr int N4 = (SH + 2 * RP + PX + 1) / 2;
  const float4* src = reinterpret_cast<const float4*>(stage_row + P * L::SUB * L::SW + x + LO);
  float2 w[2 * N4];
  #pragma unroll
  for (int i = 0; i < N4; ++i) {
    const float4 v = src[i];
    w[2 * i] = make_float2(v.x, v.y);
    w[2 * i + 1] = make_float2(v.z, v.w);
  }
  (row_filter<M, C, P>(par, w + SH + RP,
                       reinterpret_cast<float4*>(buf + L::off(C) + (L::hist(C) + row) * L::BW + x)), ...);
}

template <class M, int C, int F>
__device__ __forceinline__ void col_filter(const typename M::Par& par, const float2* w,
                                           float2 (&acc)[Layout<M>::Q][M::NOUT]) {
  if constexpr (M::vsrc(F) == C) {
    #pragma unroll
    for (int q = 0; q < Layout<M>::Q; ++q) {
      const float2 v = fir<M::rad(C), M::vodd(F)>(par.v[F], w + M::rad(C) + q);
      acc[q][M::out(F)] = M::first(F) ? v : make_float2(acc[q][M::out(F)].x + v.x,
                                                        acc[q][M::out(F)].y + v.y);
    }
  }
}

template <class M, int C, int... F>
__device__ __forceinline__ void col_buffer(const typename M::Par& par, const float2* buf, int x, int row,
                                           float2 (&acc)[Layout<M>::Q][M::NOUT],
                                           std::integer_sequence<int, F...>) {
  using L = Layout<M>;
  constexpr int N = 2 * M::rad(C) + L::Q;
  const float2* src = buf + row * L::BW + x;
  float2 w[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) w[i] = src[L::off(C) + i * L::BW];
  (col_filter<M, C, F>(par, w, acc), ...);
}

template <class M, int... C>
__device__ __forceinline__ void all_cols(const typename M::Par& par, const float2* buf, int x, int row,
                                         float2 (&acc)[Layout<M>::Q][M::NOUT],
                                         std::integer_sequence<int, C...>) {
  (col_buffer<M, C>(par, buf, x, row, acc, std::make_integer_sequence<int, M::NF>()), ...);
}

template <class M, int C>
__device__ __forceinline__ void slide_one(float2* buf, int tid) {
  using L = Layout<M>;
  #pragma unroll
  for (int i = 0; i < L::hist(C) * L::BW; i += NT)
    if (tid + i < L::hist(C) * L::BW) buf[L::off(C) + tid + i] = buf[L::off(C) + L::S * L::BW + tid + i];
}
template <class M, int... C>
__device__ __forceinline__ void slide(float2* buf, int tid, std::integer_sequence<int, C...>) {
  (slide_one<M, C>(buf, tid), ...);
}

template <bool REFLECT>
__device__ __forceinline__ int border(int i, int n) {
  if (REFLECT) {                    // |overshoot| < n is the caller's business
    i = i < 0 ? -i : i;
    return i >= n ? 2 * (n - 1) - i : i;
  }
  return min(max(i, 0), n - 1);
}

// one input value as scaled linear light, whatever the dtype
__device__ __forceinline__ float fetch(const void* p, int dtype, long o, float inv_l, const float* lut) {
  if (dtype == FA_U8) return lut[static_cast<const unsigned char*>(p)[o]];
  const float v = dtype == FA_F32 ? static_cast<const float*>(p)[o]
                : dtype == FA_F16 ? ld(static_cast<const half_t*>(p), o)
                                  : ld(static_cast<const bf16_t*>(p), o);
  return srgb_eotf(__saturatef(v * inv_l));
}

struct Input {
  const void* x;
  const void* y;
  int dtype;
  float inv_l;
  Shape s;
};

template <class M>
__global__ __launch_bounds__(NT) void strip_kernel(Input in, int seg, typename M::Par par, SrgbTable tab,
                                                   double* __restrict__ partial) {
  using L = Layout<M>;
  extern __shared__ __align__(16) float2 sm[];
  float2* const buf = sm;
  float2* const stage = sm + L::STAGE;
  float* const lut = reinterpret_cast<float*>(sm + L::LUT);
  const Shape& s = in.s;
  const int tid = threadIdx.x;
  const int x0 = blockIdx.x * L::BW, y0 = blockIdx.y * seg;
  const int rows = min(seg, s.h - y0);
  const long base = blockIdx.z * s.sn;
  if (in.dtype == FA_U8) lut[tid] = tab.lin[tid];
  FF sum = {0.0f, 0.0f};

  // `top`: the output row that slot 0 of this step computes, relative to y0
  for (int top = -2 * M::R; top < rows; top += L::S) {
    #pragma unroll 1
    for (int sub = 0; sub < L::S; sub += L::SUB) {
      __syncthreads();
      for (int i = tid; i < L::SUB * L::SW; i += NT) {
        const int r = i / L::SW, c = i % L::SW;
        const int gy = border<M::REFLECT>(y0 + top + M::R + sub + r, s.h);
        const int gx = border<M::REFLECT>(min(x0 - M::R + c, s.w - 1 + M::R), s.w);
        // rows below the image's last useful one are never read
        if (top + sub + r >= rows) continue;
        const long o = base + gy * s.sh + gx;
        float v[6];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
          v[k] = fetch(in.x, in.dtype, o + k * s.sc, in.inv_l, lut);
          v[3 + k] = fetch(in.y, in.dtype, o + k * s.sc, in.inv_l, lut);
        }
        float a[3], b[3];
        M::front(v[0], v[1], v[2], par, a);
        M::front(v[3], v[4], v[5], par, b);
        #pragma unroll
        for (int k = 0; k < 3; ++k) stage[k * L::SUB * L::SW + i] = make_float2(a[k], b[k]);
      }
      __syncthreads();
      if (tid < L::SUB * L::BW / PX) {
        const int r = tid / (L::BW / PX), x = PX * (tid % (L::BW / PX));
        const auto cs = std::make_integer_sequence<int, M::NC>();
        const float2* row = stage + r * L::SW;
        row_plane<M, 0>(par, row, x, buf, sub + r, cs);
        row_plane<M, 1>(par, row, x, buf, sub + r, cs);
        row_plane<M, 2>(par, row, x, buf, sub + r, cs);
      }
    }
    __syncthreads();
    const int x = tid % L::BW, row = tid / L::BW * L::Q;
    if (x0 + x < s.w && top + row + L::Q > 0 && top + row < rows) {
      float2 acc[L::Q][M::NOUT];
      all_cols<M>(par, buf, x, row, acc, std::make_integer_sequence<int, M::NC>());
      #pragma unroll
      for (int q = 0; q < L::Q; ++q) {
        const float e = M::error(acc[q], par);
        const int o = top + row + q;
        if (o >= 0 && o < rows) sum.add(e);
      }
    }
    __syncthreads();
    if (top + L::S < rows) slide<M>(buf, tid, std::make_integer_sequence<int, M::NC>());
  }

  __syncthreads();
  double v[1] = {sum.value()};
  block_sum(v, reinterpret_cast<double*>(sm));
  if (tid == 0)
    partial[(static_cast<long>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = v[0];
}

// Output rows per block: whole steps (the first one only fills the 2R rows of
// history), and short enough on a small batch to keep every SM busy.
template <class M>
static inline int segment_rows(int N, int H, int W) {
  const int strips = N * div_up(W, M::BW);
  int steps = 5;
  while (steps > div_up(2 * M::R + 1, M::S) && strips * div_up(H, steps * M::S - 2 * M::R) < 328) --steps;
  return steps * M::S - 2 * M::R;
}

template <class M>
static inline int run(const Input& in, const typename M::Par& par, double inv_range, double* out,
                      void* work, int64_t* work_bytes, cudaStream_t st) {
  const Shape& s = in.s;
  const int seg = segment_rows<M>(s.n, s.h, s.w);
  const dim3 grid(div_up(s.w, M::BW), div_up(s.h, seg), s.n);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = 8L * grid.x * grid.y * grid.z;
    return FA_OK;
  }
  if (!in.x || !in.y || !out) return FA_E_ARG;
  int dev = 0, room = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&room, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (room < Layout<M>::BYTES) return FA_E_SHAPE;
  cudaFuncSetAttribute(strip_kernel<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, Layout<M>::BYTES);
  double* partial = static_cast<double*>(work);
  strip_kernel<M><<<grid, NT, Layout<M>::BYTES, st>>>(in, seg, par, srgb_table(inv_range), partial);
  FA_LAUNCH_CHECK();
  mean_rows_kernel<<<s.n + 1, 128, 0, st>>>(partial, static_cast<int>(grid.x * grid.y), s.n,
                                            static_cast<double>(s.h) * s.w, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // namespace sep
}  // namespace iqa
}  // namespace fa

#endif
