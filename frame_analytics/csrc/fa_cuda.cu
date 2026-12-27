// Fused CUDA kernels for frame_analytics, behind the C ABI in fa_abi.h.
//
// Nothing here includes torch, so the resulting binary links only against a
// statically linked CUDA runtime (which dlopens the driver) and the C runtime
// -- one .dll/.so per platform, valid for every Python and every torch build.
// Consequently:
//
//   * shapes and dtypes arrive as ints, not as torch::Tensor
//   * every output buffer, including scratch, is allocated by the caller.
//     That is not just tidiness: StreamingMetrics captures a CUDA graph, and
//     cudaMalloc is illegal during capture while torch's caching allocator is
//     capture-aware, so the allocation has to happen on the Python side
//   * the stream is a parameter, and the device ordinal replaces CUDAGuard
//   * TORCH_CHECK becomes a status code; a CUDA runtime error comes back
//     negated
//
// SSIM strategy -- one kernel, no intermediate tensors.
//
// The naive pipeline materialises five full-resolution planes (x, y, x^2, y^2,
// xy), filters each horizontally, filters each vertically, then runs a long
// elementwise epilogue: roughly 38 full-plane trips through DRAM.  SSIM is
// entirely bandwidth-bound, so that is where all the time goes.
//
// Here a block slides down a strip of the output, 128 columns wide. Input rows
// pass through shared memory; each thread keeps the horizontal sums of the last
// K rows of its columns in registers, and as soon as K are resident runs the
// vertical tap, forms the SSIM value and folds it into its sum. DRAM traffic
// is the two input planes, read once each plus the K-1 halo rows per strip.
// See ssim_fwd_kernel.

#include "fa_abi.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <type_traits>

namespace fa {

constexpr int MAX_WIN = FA_MAX_WIN;
// Moment planes carried through the separable blur: x, y, x*y, (x-y)^2.
//
// The obvious set is five -- x, y, x^2, y^2, x*y -- but SSIM never wants
// sigma_xx and sigma_yy apart, only their sum, so one blurred plane can stand
// in for two.  The ring buffer is what this kernel is short of (see the
// vertical tap below), and dropping a plane takes 20% off both its footprint
// and its traffic, worth 10-14% end to end.
//
// Which substitute plane matters.  E[(x+y)^2] - 2*E[x*y] is the algebraically
// obvious one and it is the *worse* one: E[(x+y)^2] runs ~4x the magnitude of
// the variance it has to produce, so its rounding error arrives pre-amplified
// and the SSIM map lost a factor of ~2 in accuracy.  Blurring the difference
// instead keeps every intermediate the size of the answer,
//
//     sigma_xx + sigma_yy = E[(x-y)^2] + 2*sigma_xy - (mu_x - mu_y)^2
//
// and sigma_xy is already in hand.  On matched frames -- the case that
// actually gets measured -- x-y is near zero and this is more accurate than
// the five-plane form it replaces, not less: worst SSIM map error over the
// validate.py corpus goes 1.3e-05 -> 5.3e-06.
constexpr int NPLANE = 4;

// --------------------------------------------------------------------------
// narrow float types
//
// at::Half and at::BFloat16 came from headers this file no longer includes.
// half rides cuda_fp16's conversion; bfloat16 is just the top half of a
// float32, so it needs no header at all -- which also keeps this file
// compiling on toolkits whose cuda_bf16.h gates its conversions on sm_80.
// --------------------------------------------------------------------------

struct half_t { unsigned short bits; };
struct bf16_t { unsigned short bits; };

// --------------------------------------------------------------------------
// typed loads
// --------------------------------------------------------------------------

// `get` is the working-precision load every tiled kernel uses; `getd` is the
// widening one, for the reductions that promise float64 accuracy. They differ
// only for float64 input, where `get` would otherwise silently narrow the
// caller's data to float before the wide accumulator ever saw it.
template <typename T> struct Ld {
  __device__ static inline float get(const T* p, long i) { return static_cast<float>(p[i]); }
  __device__ static inline double getd(const T* p, long i) { return static_cast<double>(p[i]); }
};
template <> struct Ld<half_t> {
  __device__ static inline float get(const half_t* p, long i) {
    return __half2float(*reinterpret_cast<const __half*>(p + i));
  }
  __device__ static inline double getd(const half_t* p, long i) { return static_cast<double>(get(p, i)); }
};
template <> struct Ld<bf16_t> {
  __device__ static inline float get(const bf16_t* p, long i) {
    return __int_as_float(static_cast<int>(static_cast<unsigned int>(p[i].bits) << 16));
  }
  __device__ static inline double getd(const bf16_t* p, long i) { return static_cast<double>(get(p, i)); }
};

// --------------------------------------------------------------------------
// block reduction
// --------------------------------------------------------------------------

__device__ inline double block_reduce_sum(double v, double* smem) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.x * blockDim.y;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
  if (lane == 0) smem[warp] = v;
  __syncthreads();
  double out = 0.0;
  if (tid == 0) {
    const int nwarps = (nthreads + 31) >> 5;
    for (int i = 0; i < nwarps; ++i) out += smem[i];
  }
  return out;
}

// Two independent sums in one pass. `smem` must hold 64 doubles: the two
// halves cannot share a buffer, because thread 0 is still reading the first
// while the other warps would already be writing the second.
__device__ inline void block_reduce_sum2(double a, double b, double* smem,
                                         double* out_a, double* out_b) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int nthreads = blockDim.x * blockDim.y;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    a += __shfl_down_sync(0xffffffffu, a, off);
    b += __shfl_down_sync(0xffffffffu, b, off);
  }
  if (lane == 0) { smem[warp] = a; smem[32 + warp] = b; }
  __syncthreads();
  if (tid == 0) {
    const int nwarps = (nthreads + 31) >> 5;
    double sa = 0.0, sb = 0.0;
    for (int i = 0; i < nwarps; ++i) { sa += smem[i]; sb += smem[32 + i]; }
    *out_a = sa;
    *out_b = sb;
  }
}

// Knuth's TwoSum: hi + lo carries the running sum to ~48 bits in float32
// arithmetic. A per-element float64 add costs a 1/64-rate instruction on
// GA102 -- one per output pixel was ~10% of the SSIM kernel, and enough to
// hold float MSE a third over its DRAM floor -- while a plain float sum over
// hundreds of terms would round at 2^-24 of the running total.
//
// The _rn intrinsics are load-bearing: they are never contracted into an FMA,
// so `hi + a*b` at a call site cannot be fused into a single rounding, which
// would silently break the error-free transformation. Nothing here is
// compiled with fast-math, so the compiler may not reassociate it either.
__device__ __forceinline__ void two_sum_acc(float& hi, float& lo, float v) {
  const float s = __fadd_rn(hi, v);
  const float bp = __fsub_rn(s, hi);
  lo = __fadd_rn(lo, __fadd_rn(__fsub_rn(hi, __fsub_rn(s, bp)), __fsub_rn(v, bp)));
  hi = s;
}
// The sum. Once hi is infinite lo is NaN, and the sum is still infinite.
__device__ __forceinline__ double two_sum_value(float hi, float lo) {
  return static_cast<double>(hi) + (hi - hi == 0.0f ? static_cast<double>(lo) : 0.0);
}

// --------------------------------------------------------------------------
// Final reduction
//
// Folding this into a kernel rather than doing partial.sum(1) / n on the torch
// side matters more than it looks: for a 1080p frame the metric itself is ~20
// us of GPU work, so three extra launches plus their Python dispatch is a
// double-digit percentage of the call.
//
// Block b < nrows reduces row b (one image). Block nrows reduces everything
// (the batch total), so both outputs come from a single launch.
// --------------------------------------------------------------------------

// psnr_bias == PSNR_NONE means "this is not an MSE reduction, skip the dB
// conversion". Otherwise it is 10*log10(L^2) and the kernel emits PSNR
// alongside MSE, which saves the caller two more launches for the log.
constexpr double PSNR_NONE = FA_PSNR_NONE;

// Counts are passed as counts, and the mean is a division. `sum * (1.0/n)` is
// a rounding of a rounding: it costs the last ulp, which is enough to make
// `gmsd(x, x)` come out at 3e-08 instead of 0 and to knock an exact integer
// uint8 L1 sum off by one ulp. There is one of these per output value, so the
// divide is free.
__global__ void finalize_kernel(const double* __restrict__ partial,
                                int nrows, int ncols,
                                double n_per_image, double n_total,
                                double psnr_bias,
                                double* __restrict__ out_per_image,
                                double* __restrict__ out_total,
                                double* __restrict__ out_psnr_per_image,
                                double* __restrict__ out_psnr_total) {
  __shared__ double warp_sums[32];
  const int row = blockIdx.x;
  const bool is_total = (row == nrows);
  const long begin = is_total ? 0 : static_cast<long>(row) * ncols;
  const long end = is_total ? static_cast<long>(nrows) * ncols : begin + ncols;

  double acc = 0.0;
  for (long i = begin + threadIdx.x; i < end; i += blockDim.x) acc += partial[i];
  const double s = block_reduce_sum(acc, warp_sums);
  if (threadIdx.x == 0) {
    const double v = s / (is_total ? n_total : n_per_image);
    if (is_total) { if (out_total) *out_total = v; }
    else if (out_per_image) out_per_image[row] = v;
    if (psnr_bias != PSNR_NONE) {
      // v == 0 gives log10(0) == -inf, hence +inf dB, which is correct
      const double db = psnr_bias - 10.0 * log10(v);
      if (is_total) { if (out_psnr_total) *out_psnr_total = db; }
      else if (out_psnr_per_image) out_psnr_per_image[row] = db;
    }
  }
}

// Per-*plane* (image x channel) means of two partial arrays at once. MS-SSIM
// needs its scales combined per channel before the channels are averaged, so
// unlike `finalize` this one must not fold C away.
__global__ void finalize_planes2_kernel(const double* __restrict__ pa,
                                        const double* __restrict__ pb,
                                        int ncols, double npix,
                                        double* __restrict__ oa,
                                        double* __restrict__ ob) {
  __shared__ double smem[64];
  const int plane = blockIdx.x;
  const long base = static_cast<long>(plane) * ncols;
  double a = 0.0, b = 0.0;
  for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
    a += pa[base + i];
    b += pb[base + i];
  }
  double sa = 0.0, sb = 0.0;
  block_reduce_sum2(a, b, smem, &sa, &sb);
  if (threadIdx.x == 0) {
    oa[plane] = sa / npix;
    ob[plane] = sb / npix;
  }
}

// --------------------------------------------------------------------------
// Pixel losses: MSE, L1, Charbonnier, Huber
//
// All four are the same kernel -- one grid-stride pass over both inputs, a
// per-element penalty, a block reduction -- so they share one template rather
// than four near-copies. The penalty is the only thing that differs, and it is
// a compile-time branch.
//
// MSE and L1 on uint8 have an *exact* integer form, which is why they get a
// separate accumulator type: a 4K frame is 8.3M terms, and float32 would lose
// four digits of the sum that PSNR then takes a logarithm of.
// --------------------------------------------------------------------------

// Huber written branchlessly. `0.5*min(a,d)^2 + d*max(a-d,0)` is the same
// function as the piecewise definition, but it is a couple of min/max ops
// instead of a select, which both nvcc and the CPU vectoriser prefer.
template <int OP, typename A>
__device__ inline A pix_term(A d, A param) {
  if (OP == FA_OP_MSE) return d * d;
  if (OP == FA_OP_L1) return fabs(d);
  if (OP == FA_OP_CHARB) return sqrt(d * d + param);
  const A a = fabs(d);
  const A lo = a < param ? a : param;
  return A(0.5) * lo * lo + param * (a - lo);
}

// The accumulator's width and the *term*'s width are two separate decisions,
// and conflating them is what made MSE slow.
//
// Accumulator: every narrow-input op now sums its float terms in float-float
// (TwoSum, see two_sum_acc) and widens once per thread. MSE needs it because
// its sum goes on to be a logarithm; L1/Charbonnier/Huber used a plain float
// accumulator, which at 4K x8 (~1200 terms per thread) drifted ~6e-6 relative
// from a float64 sum -- TwoSum costs a few FP32 ops on a DRAM-bound kernel and
// removes that. The cross-thread sum is float64 either way.
//
// Term: float64 only when the *input* is float64, where narrowing would throw
// away the caller's data before anything wide ever saw it. An fp16 or fp32
// residual squared in double buys no accuracy the inputs carry, and GA102
// retires float64 at 1/64 the float rate -- MSE was spending three fp64 ops per
// element (sub, mul, add) on a kernel that should be bound on DRAM, and came
// out ~3x over its bandwidth floor with fp16 input no faster than fp32.
// `param` arrives as a double and is narrowed only for the float term: a
// float64 input's Charbonnier eps^2 (1e-6 is not a float) used to be rounded
// to float32 before the float64 term ever saw it.
template <typename T, int OP>
__global__ void pixel_kernel(const T* __restrict__ a, const T* __restrict__ b,
                             double* __restrict__ partial, long n_per_image,
                             double param, int blocks_per_image,
                             int img0) {
  __shared__ double warp_sums[32];
  constexpr bool WIDE_TERM = std::is_same<T, double>::value;
  // gridDim.y caps at 65535, so the host launches in image chunks; img0 is
  // this launch's first image.
  const int img = img0 + static_cast<int>(blockIdx.y);
  const long base = static_cast<long>(img) * n_per_image;

  double acc = 0.0;
  // Narrow input: the float32 term rides a float-float (TwoSum) accumulator
  // instead of a float64 one -- same ~1e-14 relative sum, none of the
  // 1/64-rate FP64 adds.
  float thi = 0.0f, tlo = 0.0f;
  const long stride = static_cast<long>(blockDim.x) * blocks_per_image;
  for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n_per_image; i += stride) {
    if (WIDE_TERM) {
      const double d = Ld<T>::getd(a, base + i) - Ld<T>::getd(b, base + i);
      acc += pix_term<OP, double>(d, param);
    } else {
      const float d = Ld<T>::get(a, base + i) - Ld<T>::get(b, base + i);
      two_sum_acc(thi, tlo, pix_term<OP, float>(d, static_cast<float>(param)));
    }
  }
  const double mine = WIDE_TERM ? acc : two_sum_value(thi, tlo);
  const double s = block_reduce_sum(mine, warp_sums);
  if (threadIdx.x == 0) partial[static_cast<long>(img) * blocks_per_image + blockIdx.x] = s;
}

// Every narrow type, 16 bytes per load: with one element per load the loop, not
// DRAM, sets the pace for all but float32, and small frames need far fewer
// blocks this way. The terms and the accumulator are the generic kernel's; only
// which thread folds which element changes. uint8 MSE and L1 add up integers,
// so their sums are exact.
//
// `a` and `b` point at 16-byte boundaries, `first` elements before the data. An
// image may start and end anywhere: the elements outside whole vectors, fewer
// than one vector at each end, go to the first threads of its first block.
template <typename T, int OP>
__global__ void pixel_kernel_vec(const T* __restrict__ a, const T* __restrict__ b,
                                 double* __restrict__ partial, int first,
                                 long n_per_image, float param, int blocks_per_image,
                                 int img0) {
  __shared__ double warp_sums[32];
  constexpr int N = 16 / sizeof(T);
  constexpr bool EXACT = std::is_same<T, unsigned char>::value &&
                         (OP == FA_OP_MSE || OP == FA_OP_L1);
  const int img = img0 + static_cast<int>(blockIdx.y);   // chunked, as above
  const long lo = first + static_cast<long>(img) * n_per_image, hi = lo + n_per_image;
  const long v0 = (lo + N - 1) / N, v1 = max(hi / N, v0);

  long long iacc = 0;
  float thi = 0.0f, tlo = 0.0f;
  const long stride = static_cast<long>(blockDim.x) * blocks_per_image;
  for (long i = v0 + static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x; i < v1; i += stride) {
    const uint4 va = reinterpret_cast<const uint4*>(a)[i];
    const uint4 vb = reinterpret_cast<const uint4*>(b)[i];
    const T* ea = reinterpret_cast<const T*>(&va);
    const T* eb = reinterpret_cast<const T*>(&vb);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < N; ++k) {
      if constexpr (EXACT) {
        const int d = static_cast<int>(ea[k]) - static_cast<int>(eb[k]);
        s += OP == FA_OP_MSE ? d * d : abs(d);
      } else {
        two_sum_acc(thi, tlo, pix_term<OP, float>(Ld<T>::get(ea, k) - Ld<T>::get(eb, k), param));
      }
    }
    iacc += s;
  }
  if (blockIdx.x == 0) {
    const long head = lo + threadIdx.x, tail = v1 * N + threadIdx.x;
    #pragma unroll
    for (int e = 0; e < 2; ++e) {
      const long i = e ? tail : head;
      if (i >= (e ? hi : min(hi, v0 * N))) continue;
      if constexpr (EXACT) {
        const int d = static_cast<int>(a[i]) - static_cast<int>(b[i]);
        iacc += OP == FA_OP_MSE ? d * d : abs(d);
      } else {
        two_sum_acc(thi, tlo, pix_term<OP, float>(Ld<T>::get(a, i) - Ld<T>::get(b, i), param));
      }
    }
  }
  const double s = block_reduce_sum(
      EXACT ? static_cast<double>(iacc) : two_sum_value(thi, tlo), warp_sums);
  if (threadIdx.x == 0) partial[static_cast<long>(img) * blocks_per_image + blockIdx.x] = s;
}

// --------------------------------------------------------------------------
// Pixel-loss backward
//
// d/dx of mean(f(x - y)) is g * f'(x - y) / n: one read of each input and one
// write per requested gradient. The autograd route over the compiled forward
// did the same arithmetic in ~1.8x the time at 4K x8 (7.6 ms against a 4.3 ms
// DRAM floor for forward + backward together).
//
// The upstream gradient is read off the device -- one float64 per image for
// reduction="none", one for "mean" -- so a training step never syncs. It is
// divided by the count in float64 and then rounded to the working precision,
// which is what autograd does with the float64 sum's gradient before handing
// it to the float32 elementwise chain; the derivative is then formed in that
// precision, as the chain does.
// --------------------------------------------------------------------------

template <int OP, typename A>
__device__ inline A pix_grad(A d, A param) {
  if (OP == FA_OP_MSE) return A(2) * d;
  if (OP == FA_OP_L1) return d > A(0) ? A(1) : (d < A(0) ? A(-1) : A(0));
  if (OP == FA_OP_CHARB) return d / sqrt(d * d + param);
  // Huber: d inside the quadratic zone (|d| <= delta, as torch.where picks
  // it at the boundary), delta * sign(d) outside
  return fabs(d) <= param ? d : (d > A(0) ? param : -param);
}

template <typename T> struct St {
  __device__ static inline void put(T* p, long i, float v) { p[i] = static_cast<T>(v); }
  __device__ static inline void putd(T* p, long i, double v) { p[i] = static_cast<T>(v); }
};
template <> struct St<half_t> {
  __device__ static inline void put(half_t* p, long i, float v) {
    *reinterpret_cast<__half*>(p + i) = __float2half_rn(v);
  }
  __device__ static inline void putd(half_t* p, long i, double v) { put(p, i, static_cast<float>(v)); }
};
template <> struct St<bf16_t> {
  // round-to-nearest-even on the top 16 bits, NaN kept quiet -- the same
  // conversion torch's float -> bfloat16 cast performs
  __device__ static inline void put(bf16_t* p, long i, float v) {
    unsigned int u = __float_as_uint(v);
    unsigned short out;
    if ((u & 0x7fffffffu) > 0x7f800000u) {
      out = static_cast<unsigned short>((u >> 16) | 0x40u);
    } else {
      u += 0x7fffu + ((u >> 16) & 1u);
      out = static_cast<unsigned short>(u >> 16);
    }
    p[i].bits = out;
  }
  __device__ static inline void putd(bf16_t* p, long i, double v) { put(p, i, static_cast<float>(v)); }
};

template <typename T, int OP>
__global__ void pixel_bwd_kernel(const T* __restrict__ a, const T* __restrict__ b,
                                 const double* __restrict__ g, int per_image,
                                 long n_per_image, long total, double count,
                                 double param, T* __restrict__ da,
                                 T* __restrict__ db) {
  constexpr bool WIDE = std::is_same<T, double>::value;
  const long stride = static_cast<long>(blockDim.x) * gridDim.x;
  // "mean": one scale for every element, hoisted out of the loop
  const double g0 = per_image ? 0.0 : g[0] / count;
  for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const double gd = per_image ? g[i / n_per_image] / count : g0;
    if (WIDE) {
      const double d = Ld<T>::getd(a, i) - Ld<T>::getd(b, i);
      const double v = gd * pix_grad<OP, double>(d, param);
      if (da) St<T>::putd(da, i, v);
      if (db) St<T>::putd(db, i, -v);
    } else {
      const float d = Ld<T>::get(a, i) - Ld<T>::get(b, i);
      const float v = static_cast<float>(gd) *
                      pix_grad<OP, float>(d, static_cast<float>(param));
      if (da) St<T>::put(da, i, v);
      if (db) St<T>::put(db, i, -v);
    }
  }
}

// --------------------------------------------------------------------------
// Fused SSIM, first half of the backward pass
//
// Column-sliding tiles. A block of SCOL threads owns SCOL consecutive output
// columns and a strip of `tile_h` output rows; each thread owns one column and
// walks down it. Per input row:
//
//   * the block stages the row (SCOL + KW-1 wide) into shared memory
//   * each thread forms its column's KW-tap horizontal sums of the four moment
//     planes and drops them into a KW-deep ring held in *registers*
//   * once KW rows are in the ring, the vertical tap runs straight out of
//     those registers and the SSIM epilogue consumes the result
//
// The previous design (a 32x64 tile, the vertical ring in shared memory, the
// taps re-read from shared memory) was bound on LDS: ~70 shared-memory reads
// per output pixel against a pipe that retires 32 lanes/cycle/SM to the FMA
// pipe's 128. Here the only shared-memory reads left are the 2*KW of the
// horizontal tap, so the kernel becomes FMA-bound instead, at roughly a third
// of the shared-memory traffic.
//
// Register indexing has to be static for the ring to stay in registers, so the
// row loop is unrolled by KW: inside one group of KW rows, step `s` always
// writes slot `s`, and output row `r-(KW-1)` reads slots (s+1+j) % KW -- all
// compile-time constants. Rows are staged a group at a time.
//
// Every FMA chain is the same chain, in the same order, as the 0.7.0 kernel's
// -- horizontal j = 0..KW-1, vertical j = 0..KW-1, each starting from 0 -- so
// the four moments, and therefore the coefficient maps, are bit-identical to it.
// --------------------------------------------------------------------------

constexpr int SCOL = 128;  // output columns per block == threads per block

// Per-block strip height. Chosen so `tile_h + KW - 1` input rows are a whole
// number of KW-row groups (no idle tail steps), aiming at ~64 rows -- tall
// enough that the KW-1 halo rows are a small overhead -- and stepping down
// for small frames, where the grid would otherwise be too sparse to fill the
// GPU: a 512x512 plane is only four 128-column strips wide.
static int ssim_tile_h(int Hout, int Wout, int KW) {
  const int cols = (Wout + SCOL - 1) / SCOL;
  int target = 64;
  while (target > 8 && static_cast<long>(cols) * ((Hout + target - 1) / target) < 128)
    target >>= 1;
  const int groups = (target + KW - 1 + KW - 1) / KW;   // ceil((target+KW-1)/KW)
  return groups * KW - (KW - 1);
}

// What the tile kernel does once it has the four local moments.
constexpr int MODE_PREP = 2;     // write the backward's three coefficient maps
constexpr int MODE_PREP_CS = 4;  // MODE_PREP with separate per-plane S/CS grads

// KW (the window size) is a template parameter, not a runtime value: the ring
// is indexed by it, the tap loops unroll on it, and all KW taps live in
// registers.
template <typename T, int OUT_MODE, int KW>
__global__ __launch_bounds__(SCOL, 6) void ssim_fused_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp,
    const float* __restrict__ dL_dmap, // MODE_PREP: upstream grad, may be null
    const float* __restrict__ grad_scalar,  // MODE_PREP: used when dL_dmap null
    float grad_norm,                   // MODE_PREP*: 1/(npix*planes), or 1/npix
    float* __restrict__ out_b,         // MODE_PREP: g * dS/dsigma_xx
    float* __restrict__ out_c,         // MODE_PREP: g * dS/dsigma_xy
    float* __restrict__ out_tx,        // MODE_PREP: g*dS/dmu_x - 2b*mu_x' - c*mu_y'
    float* __restrict__ out_ty,        // MODE_PREP: same with x/y swapped, may be null
    int H, int W, int Hout, int Wout,
    float shift, float C1, float C2,
    const float* __restrict__ win,     // KW taps, sum 1
    const float* __restrict__ gs_plane,   // MODE_PREP_CS: dL/d(ssim_p), per plane
    const float* __restrict__ gcs_plane,  // MODE_PREP_CS: dL/d(cs_p), per plane
    int tile_h) {

  constexpr int HALO_K = KW - 1;
  constexpr int STAGE_WK = SCOL + HALO_K;

  __shared__ float s_x[KW][STAGE_WK];
  __shared__ float s_y[KW][STAGE_WK];

  const int plane = blockIdx.z;
  const long plane_off = static_cast<long>(plane) * H * W;
  const int tile_x = blockIdx.x * SCOL;
  const int tile_y = blockIdx.y * tile_h;
  const int tx = threadIdx.x;

  float w[KW];
  #pragma unroll
  for (int j = 0; j < KW; ++j) w[j] = __ldg(win + j);

  const int out_rows = min(tile_h, Hout - tile_y);
  const int total_in_rows = out_rows + HALO_K;
  // Columns past Wout still stage and filter (they keep every thread at the
  // barriers) but never reach the epilogue.
  const bool col_ok = tile_x + tx < Wout;
  const bool col_in = tile_x + tx < W;               // staged column in-bounds
  const bool halo_t = tx < HALO_K;                   // also stages a halo column
  const bool halo_in = tile_x + SCOL + tx < W;
  const long map_col = static_cast<long>(plane) * Hout * Wout +
                       static_cast<long>(tile_y) * Wout + tile_x + tx;

  // The upstream-gradient scalars are loop-invariant; read them once.
  float g_uniform = 0.0f, gS = 0.0f, gCS = 0.0f;
  if (OUT_MODE == MODE_PREP && !dL_dmap) g_uniform = grad_scalar[0] * grad_norm;
  if (OUT_MODE == MODE_PREP_CS) {
    gS = gs_plane[plane] * grad_norm;
    gCS = gcs_plane[plane] * grad_norm;
  }

  float ring[KW][NPLANE];

  for (int r0 = 0; r0 < total_in_rows; r0 += KW) {
    // ---- stage the next KW input rows ----------------------------------- //
    // Each thread stages its own column and, for the first KW-1 threads, one
    // halo column past the tile. Written out rather than as a strided loop:
    // the generic loop compiled to several peeled variants with a branch per
    // element, which was a visible share of the per-row instruction count.
    __syncthreads();   // the previous group is done reading s_x / s_y
    #pragma unroll
    for (int rr = 0; rr < KW; ++rr) {
      const int gy = tile_y + r0 + rr;
      const bool row_ok = (r0 + rr < total_in_rows) && gy < H;
      const long row_off = plane_off + static_cast<long>(gy) * W + tile_x;
      float xv = 0.0f, yv = 0.0f;
      if (row_ok && col_in) {
        xv = Ld<T>::get(xp, row_off + tx) - shift;
        yv = Ld<T>::get(yp, row_off + tx) - shift;
      }
      s_x[rr][tx] = xv;
      s_y[rr][tx] = yv;
      if (halo_t) {
        float hx = 0.0f, hy = 0.0f;
        if (row_ok && halo_in) {
          hx = Ld<T>::get(xp, row_off + SCOL + tx) - shift;
          hy = Ld<T>::get(yp, row_off + SCOL + tx) - shift;
        }
        s_x[rr][SCOL + tx] = hx;
        s_y[rr][SCOL + tx] = hy;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < KW; ++s) {
      const int r = r0 + s;
      if (r >= total_in_rows) break;   // block-uniform

      // ---- horizontal tap -> ring slot s --------------------------------- //
      {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        #pragma unroll
        for (int j = 0; j < KW; ++j) {
          const float xv = s_x[s][tx + j];
          const float yv = s_y[s][tx + j];
          const float dv = xv - yv;
          a0 = fmaf(w[j], xv, a0);
          a1 = fmaf(w[j], yv, a1);
          a2 = fmaf(w[j], xv * yv, a2);
          a3 = fmaf(w[j], dv * dv, a3);
        }
        ring[s][0] = a0;
        ring[s][1] = a1;
        ring[s][2] = a2;
        ring[s][3] = a3;
      }
      if (r < HALO_K) continue;        // block-uniform

      // ---- vertical tap out of the register ring + epilogue ------------- //
      // Output row o = r - (KW-1) reads input rows o..o+KW-1, which sit in
      // slots (s+1+j) % KW: r0 is a multiple of KW and -(KW-1) == 1 (mod KW).
      float b0 = 0.f, b1 = 0.f, b2 = 0.f, b3 = 0.f;
      #pragma unroll
      for (int j = 0; j < KW; ++j) {
        const int slot = (s + 1 + j) % KW;
        b0 = fmaf(w[j], ring[slot][0], b0);
        b1 = fmaf(w[j], ring[slot][1], b1);
        b2 = fmaf(w[j], ring[slot][2], b2);
        b3 = fmaf(w[j], ring[slot][3], b3);
      }
      if (!col_ok) continue;

      const float ux = b0;                   // mean of the shifted data
      const float uy = b1;
      const float mx = ux + shift;           // true local mean
      const float my = uy + shift;
      const float sxy = b2 - ux * uy;
      const float du = ux - uy;
      const float sxx_syy = b3 + 2.0f * sxy - du * du;

      const float A1 = 2.0f * mx * my + C1;
      const float A2 = 2.0f * sxy + C2;
      const float B1 = mx * mx + my * my + C1;   // >= C1 > 0
      const float B2 = sxx_syy + C2;             // >= C2 > 0
      const long idx = map_col + static_cast<long>(r - HALO_K) * Wout;

      if (OUT_MODE == MODE_PREP_CS) {
        // Same three coefficient maps as MODE_PREP, but the upstream
        // gradient arrives as two per-plane scalars -- one for the plane's
        // mean SSIM, one for its mean cs -- because that is what MS-SSIM's
        // weighted product hands back. cs does not depend on the local
        // means at all, so only the SSIM half contributes to t_x / t_y.
        const float iB1 = 1.0f / B1;
        const float iB2 = 1.0f / B2;
        const float S = A1 * A2 * iB1 * iB2;
        const float CS = A2 * iB2;

        const float bb = -(gS * S + gCS * CS) * iB2;      // d/dsigma_xx
        const float cc = 2.0f * (gS * A1 * iB1 + gCS) * iB2;   // d/dsigma_xy
        const float d_ux = 2.0f * A2 * iB1 * iB2 * (my - mx * A1 * iB1);
        out_b[idx] = bb;
        out_c[idx] = cc;
        out_tx[idx] = gS * d_ux - 2.0f * bb * ux - cc * uy;
        if (out_ty) {
          const float d_uy = 2.0f * A2 * iB1 * iB2 * (mx - my * A1 * iB1);
          out_ty[idx] = gS * d_uy - 2.0f * bb * uy - cc * ux;
        }
      } else {
        const float iB1 = 1.0f / B1;
        const float iB2 = 1.0f / B2;
        const float S = A1 * A2 * iB1 * iB2;
        // Partials of S w.r.t. the independent moments (mu_x, sigma_xx,
        // sigma_xy). dS/dsigma_yy is identical to dS/dsigma_xx, which is
        // why one 'b' map serves both input gradients.
        const float d_sxy = 2.0f * A1 * iB1 * iB2;
        const float d_sxx = -S * iB2;
        const float d_ux = 2.0f * A2 * iB1 * iB2 * (my - mx * A1 * iB1);
        // The scalar-reduction case reads the upstream gradient straight
        // off the device. Pulling it to the host to pass as a launch
        // parameter would put a full sync in every training step.
        const float g = dL_dmap ? dL_dmap[idx] : g_uniform;
        const float bb = g * d_sxx;
        const float cc = g * d_sxy;
        out_b[idx] = bb;
        out_c[idx] = cc;
        // shifted means here: x(i)-mu_x is shift-invariant, and keeping the
        // magnitudes small limits cancellation when the scatter pass forms
        // 2*x'*P1 + ... + P3
        out_tx[idx] = g * d_ux - 2.0f * bb * ux - cc * uy;
        if (out_ty) {
          const float d_uy = 2.0f * A2 * iB1 * iB2 * (mx - my * A1 * iB1);
          out_ty[idx] = g * d_uy - 2.0f * bb * uy - cc * ux;
        }
      }
    }
  }
}

// --------------------------------------------------------------------------
// Forward SSIM
//
// The same column-sliding design as ssim_fused_kernel above, which now only
// serves the backward pass, tuned for what a score needs:
//
//   * a thread owns two adjacent output columns. They share all but two of
//     their KW+1 staged samples, so the x*y and (x-y)^2 products and the
//     shared-memory reads are paid once for both
//   * the taps are kernel parameters. An FMA takes its constant-memory operand
//     for free, where a tap held in a register competes for operand bandwidth
//     and cuts the FMA rate by up to half
//   * samples load in pairs, addresses are clamped instead of tested, and a
//     column outside the map is dropped once, from the final sum
//   * strips are cut to the block count that fills the GPU evenly
//
// The kernel is FMA-bound: 8 * KW fused multiply-adds per output pixel, plus
// about a quarter of that again for products and the epilogue.
// --------------------------------------------------------------------------

constexpr int FCOL = 128;          // output columns per block
constexpr int FTHR = FCOL / 2;     // threads per block, two columns each
constexpr int MS_MAX_SCALES = 16;

constexpr int FWD_SUM = 0;    // block sums of the SSIM map
constexpr int FWD_MAP = 1;    // ... and the map itself
constexpr int FWD_BOTH = 2;   // block sums of SSIM and of its cs factor
constexpr int FWD_CS = 3;     // block sums of cs; also writes the 2x2-pooled pair
constexpr int FWD_PYR = 4;    // several levels in one launch: cs or SSIM by level

struct FwdLevel {
  const void* x;     // [planes][H][W]
  const void* y;
  int H, W;
  int gx, gy;        // strips per plane
  int first;         // its first block, and first slot of the partial sums
  int pairs;         // two samples per load are aligned
  float mul, add;    // stored value -> centred sample (fixed-point levels)
  int lum;           // FWD_PYR: SSIM rather than cs
};

template <int KW, int NL> struct FwdArgs {
  FwdLevel lv[NL];
  int n;
  float w[KW];
  float shift, C1, C2;
  int wide;          // constants outside the range of `quot`
  double* sum;
  double* sum_cs;    // FWD_BOTH
  float* map;        // FWD_MAP: [planes][Hout][Wout]
  void* px;          // FWD_CS: [planes][H/2][W/2]
  void* py;
};

// Two horizontally adjacent samples: how they load, how they become centred
// floats, and how they add up in a 2x2 mean. `P` is what a pooled level is
// stored as. A uint8 frame's levels are sums of 4^k bytes, which uint16 holds
// exactly up to k = 4, in half the memory float32 takes.
template <typename T> struct Pr;
template <> struct Pr<unsigned char> {
  using raw = unsigned short;
  using P = unsigned short;
  using A = unsigned int;
  __device__ static __forceinline__ raw make(unsigned char a, unsigned char b) {
    return static_cast<raw>(a | (b << 8));
  }
  // A byte placed in the mantissa of 2^15 is 2^15 + b. `add` is
  // -(2^15 + shift), exact because the host rounds shift to a half.
  __device__ static __forceinline__ float2 cv(raw v, float, float add) {
    return make_float2(__int_as_float(__byte_perm(v, 0x47000000u, 0x7404)) + add,
                       __int_as_float(__byte_perm(v, 0x47000000u, 0x7414)) + add);
  }
  __device__ static __forceinline__ A row(raw v) { return (v & 255u) + (v >> 8); }
  __device__ static __forceinline__ P pool(A up, raw v) {
    return static_cast<P>(up + row(v));
  }
};
template <> struct Pr<unsigned short> {
  using raw = unsigned int;
  using P = unsigned short;
  using A = unsigned int;
  __device__ static __forceinline__ raw make(unsigned short a, unsigned short b) {
    return a | (static_cast<unsigned int>(b) << 16);
  }
  // as above with 2^23 + v
  __device__ static __forceinline__ float2 cv(raw v, float mul, float add) {
    return make_float2(fmaf(__int_as_float(__byte_perm(v, 0x4B000000u, 0x7410)), mul, add),
                       fmaf(__int_as_float(__byte_perm(v, 0x4B000000u, 0x7432)), mul, add));
  }
};
// The float types pool in ATen's order: ((a + b) + c) + d, then / 4.
template <typename T> struct PrF {
  using P = float;
  using A = float;
  template <typename R>
  __device__ static __forceinline__ float2 cv(R v, float, float add) {
    const float2 f = Pr<T>::fl(v);
    return make_float2(f.x + add, f.y + add);
  }
  template <typename R> __device__ static __forceinline__ A row(R v) {
    const float2 f = Pr<T>::fl(v);
    return f.x + f.y;
  }
  template <typename R> __device__ static __forceinline__ P pool(A up, R v) {
    const float2 f = Pr<T>::fl(v);
    return ((up + f.x) + f.y) * 0.25f;
  }
};
template <> struct Pr<float> : PrF<float> {
  using raw = float2;
  __device__ static __forceinline__ raw make(float a, float b) { return make_float2(a, b); }
  __device__ static __forceinline__ float2 fl(raw v) { return v; }
};
template <> struct Pr<double> : PrF<double> {
  using raw = double2;
  __device__ static __forceinline__ raw make(double a, double b) { return make_double2(a, b); }
  __device__ static __forceinline__ float2 fl(raw v) {
    return make_float2(static_cast<float>(v.x), static_cast<float>(v.y));
  }
};
template <> struct Pr<half_t> : PrF<half_t> {
  using raw = unsigned int;
  __device__ static __forceinline__ raw make(half_t a, half_t b) {
    return a.bits | (static_cast<unsigned int>(b.bits) << 16);
  }
  __device__ static __forceinline__ float2 fl(raw v) {
    const half_t h[2] = {{static_cast<unsigned short>(v & 0xffffu)},
                         {static_cast<unsigned short>(v >> 16)}};
    return make_float2(Ld<half_t>::get(h, 0), Ld<half_t>::get(h, 1));
  }
};
template <> struct Pr<bf16_t> : PrF<bf16_t> {
  using raw = unsigned int;
  __device__ static __forceinline__ raw make(bf16_t a, bf16_t b) {
    return a.bits | (static_cast<unsigned int>(b.bits) << 16);
  }
  __device__ static __forceinline__ float2 fl(raw v) {
    return make_float2(__int_as_float(static_cast<int>(v << 16)),
                       __int_as_float(static_cast<int>(v & 0xffff0000u)));
  }
};

// num / den to within an ulp, and exactly 1 when they are equal: a hardware
// reciprocal and one residual correction. A full IEEE divide costs 8% of the
// kernel. Needs den > 1e-37, and is 0 from QUOT_MAX on.
constexpr float QUOT_MAX = 8.50705917e37f;   // 2^126
__device__ __forceinline__ float quot(float num, float den) {
  float rc;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(den));
  const float q = num * rc;
  return fmaf(fmaf(-q, den, num), rc, q);
}

// Samples this type holds may be large enough for a denominator of QUOT_MAX.
template <typename T>
constexpr bool UNBOUNDED = std::is_same<T, float>::value || std::is_same<T, bf16_t>::value ||
                           std::is_same<T, double>::value;

// One block of ssim_fwd_kernel: this thread's two columns, summed. Returns the
// largest denominator given to `quot`, if the type is UNBOUNDED.
// WIDE takes denominators of any size, with IEEE divisions; its rows stay a
// loop, for a shorter build.
template <typename T, int MODE, int KW, int NL, bool WIDE>
__device__ __forceinline__ float fwd_block(const FwdArgs<KW, NL>& a,
                                          float4 (*s_px)[FTHR + KW / 2],
                                          double* sum, double* sum_cs) {
  constexpr int HK = KW - 1;
  constexpr int HP = HK / 2;               // halo pairs
  using R = typename Pr<T>::raw;
  constexpr bool TRACK = !WIDE && UNBOUNDED<T>;

  int l = 0;
  if (NL > 1) while (l + 1 < a.n && static_cast<int>(blockIdx.x) >= a.lv[l + 1].first) ++l;
  const int H = a.lv[l].H, W = a.lv[l].W, gx = a.lv[l].gx, gy = a.lv[l].gy;
  const int Hout = H - HK, Wout = W - HK;
  const int b = static_cast<int>(blockIdx.x) - a.lv[l].first;
  const int plane = b / (gx * gy);
  const int by = (b - plane * (gx * gy)) / gx;
  const int bx = b - plane * (gx * gy) - by * gx;
  const float mul = a.lv[l].mul, add = a.lv[l].add;
  const bool pairs = a.lv[l].pairs, lum = a.lv[l].lum;

  // Strip rows. FWD_CS pools row pairs, so its strips start on even rows.
  int y0 = static_cast<int>(static_cast<long>(by) * Hout / gy);
  int y1 = static_cast<int>(static_cast<long>(by + 1) * Hout / gy);
  if (MODE == FWD_CS) {
    y0 &= ~1;
    if (by + 1 < gy) y1 &= ~1;
  }
  const int total = y1 - y0 + HK;
  const int tx = threadIdx.x;
  const int c0 = bx * FCOL + 2 * tx;
  const int c1 = c0 + FCOL;                // this thread's halo pair
  const bool ok0 = c0 < Wout, ok1 = c0 + 1 < Wout;
  const bool halo = tx < HP;

  // Columns past the frame repeat its last pair; nothing uses their sums.
  const long base = (static_cast<long>(plane) * H + y0) * W;
  const T* xp = static_cast<const T*>(a.lv[l].x) + base;
  const T* yp = static_cast<const T*>(a.lv[l].y) + base;
  const int c0l = pairs ? min(c0, W - 2) : min(c0, W - 1), c0r = min(c0 + 1, W - 1);
  const int c1l = pairs ? min(c1, W - 2) : min(c1, W - 1), c1r = min(c1 + 1, W - 1);

  // FWD_CS: this block pools the rows and columns no other block does
  const int prow = by + 1 < gy ? y1 - y0 : H - y0;
  const bool pool0 = c0 + 1 < W, pool1 = halo && bx + 1 == gx && c1 + 1 < W;
  typename Pr<T>::P* px = nullptr;
  typename Pr<T>::P* py = nullptr;
  typename Pr<T>::A up[4] = {};
  if (MODE == FWD_CS) {
    const long po = (static_cast<long>(plane) * (H / 2) + y0 / 2) * (W / 2) + c0 / 2;
    px = static_cast<typename Pr<T>::P*>(a.px) + po;
    py = static_cast<typename Pr<T>::P*>(a.py) + po;
  }
  float* map = MODE == FWD_MAP
                   ? a.map + (static_cast<long>(plane) * Hout + y0) * Wout + c0
                   : nullptr;

  float ring[KW][2 * NPLANE];
  float hi[2] = {0.f, 0.f}, lo[2] = {0.f, 0.f};
  float chi[2] = {0.f, 0.f}, clo[2] = {0.f, 0.f};   // FWD_BOTH: cs
  float top = 0.f;

  for (int r0 = 0; r0 < total; r0 += KW) {
    __syncthreads();   // the previous group is done with s_px
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
      if (h && !halo) break;
      const int cl = h ? c1l : c0l, cr = h ? c1r : c0r;
      R rx[KW], ry[KW];
      if (pairs) {
        #pragma unroll
        for (int s = 0; s < KW; ++s) {
          const long o = static_cast<long>(min(r0 + s, total - 1)) * W + cl;
          rx[s] = *reinterpret_cast<const R*>(xp + o);
          ry[s] = *reinterpret_cast<const R*>(yp + o);
        }
      } else {
        #pragma unroll
        for (int s = 0; s < KW; ++s) {
          const long o = static_cast<long>(min(r0 + s, total - 1)) * W;
          rx[s] = Pr<T>::make(xp[o + cl], xp[o + cr]);
          ry[s] = Pr<T>::make(yp[o + cl], yp[o + cr]);
        }
      }
      #pragma unroll
      for (int s = 0; s < KW; ++s) {
        const float2 xv = Pr<T>::cv(rx[s], mul, add), yv = Pr<T>::cv(ry[s], mul, add);
        s_px[s][h * FTHR + tx] = make_float4(xv.x, yv.x, xv.y, yv.y);
      }
      if constexpr (MODE == FWD_CS) {
        if (h ? pool1 : pool0) {
          const int hc = h * (FCOL / 2);
          #pragma unroll
          for (int s = 0; s < KW; ++s) {
            const int r = r0 + s;
            if (r >= prow) break;
            if (r & 1) {
              const long o = static_cast<long>(r >> 1) * (W / 2) + hc;
              px[o] = Pr<T>::pool(up[2 * h], rx[s]);
              py[o] = Pr<T>::pool(up[2 * h + 1], ry[s]);
            } else {
              up[2 * h] = Pr<T>::row(rx[s]);
              up[2 * h + 1] = Pr<T>::row(ry[s]);
            }
          }
        }
      }
    }
    __syncthreads();

    // Sums of at most KW values, then one TwoSum per group of rows.
    float g[2] = {0.f, 0.f}, gc[2] = {0.f, 0.f};
    #pragma unroll (WIDE ? 1 : KW)
    for (int s = 0; s < KW; ++s) {
      const int r = r0 + s;
      if (r >= total) break;   // block-uniform
      {
        float m[2 * NPLANE];
        #pragma unroll
        for (int k = 0; k < 2 * NPLANE; ++k) m[k] = 0.f;
        #pragma unroll
        for (int i = 0; i <= HP; ++i) {
          // from both ends inwards, as the vertical sum below
          const int j = i & 1 ? HP - i / 2 : i / 2;
          const float4 v = s_px[s][tx + j];
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            const int q = p ^ (i & 1);
            const int t = 2 * j + q;       // sample's column, from c0
            const float X = q ? v.z : v.x, Y = q ? v.w : v.y;
            const float D = X - Y, XY = X * Y, DD = D * D;
            #pragma unroll
            for (int o = 0; o < 2; ++o) {
              if (t - o < 0 || t - o >= KW) continue;
              const int k = o * NPLANE;
              m[k] = fmaf(a.w[t - o], X, m[k]);
              m[k + 1] = fmaf(a.w[t - o], Y, m[k + 1]);
              m[k + 2] = fmaf(a.w[t - o], XY, m[k + 2]);
              m[k + 3] = fmaf(a.w[t - o], DD, m[k + 3]);
            }
          }
        }
        #pragma unroll
        for (int k = 0; k < 2 * NPLANE; ++k) ring[s][k] = m[k];
      }
      if (r < HK) continue;    // block-uniform
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        float m[NPLANE] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int i = 0; i < KW; ++i) {
          // small taps first: the sum rounds at full size only at the end
          const int j = i & 1 ? KW - 1 - i / 2 : i / 2;
          #pragma unroll
          for (int k = 0; k < NPLANE; ++k)
            m[k] = fmaf(a.w[j], ring[(s + 1 + j) % KW][q * NPLANE + k], m[k]);
        }

        // B - A is a sum of squares in both factors, so identical inputs give
        // B == A and a quotient of exactly 1:
        //   B1 - A1 = (mu_x - mu_y)^2
        //   B2 - A2 = E[(x-y)^2] - (mu_x - mu_y)^2
        const float du = m[0] - m[1];
        const float A2 = fmaf(2.0f, fmaf(-m[0], m[1], m[2]), a.C2);
        const float B2 = A2 + fmaf(-du, du, m[3]);
        float v;
        if (MODE == FWD_CS) {
          v = WIDE ? A2 / B2 : quot(A2, B2);
          if (TRACK) top = fmaxf(top, fabsf(B2));
        } else {
          float A1 = fmaf(2.0f * (m[0] + a.shift), m[1] + a.shift, a.C1);
          float B1 = fmaf(du, du, A1);
          if (MODE == FWD_PYR) {
            A1 = lum ? A1 : 1.0f;
            B1 = lum ? B1 : 1.0f;
          }
          v = WIDE ? (A1 / B1) * (A2 / B2) : quot(A1 * A2, B1 * B2);
          if (TRACK) top = fmaxf(top, fabsf(B1 * B2));
          if (MODE == FWD_BOTH) {
            gc[q] = __fadd_rn(gc[q], WIDE ? A2 / B2 : quot(A2, B2));
            if (TRACK) top = fmaxf(top, fabsf(B2));
          }
        }
        g[q] = __fadd_rn(g[q], v);
        if (MODE == FWD_MAP) {
          if (q ? ok1 : ok0) map[static_cast<long>(r - HK) * Wout + q] = v;
        }
      }
    }
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
      two_sum_acc(hi[q], lo[q], g[q]);
      if (MODE == FWD_BOTH) two_sum_acc(chi[q], clo[q], gc[q]);
    }
  }

  *sum = (ok0 ? static_cast<double>(hi[0]) + static_cast<double>(lo[0]) : 0.0) +
         (ok1 ? static_cast<double>(hi[1]) + static_cast<double>(lo[1]) : 0.0);
  if (MODE == FWD_BOTH)
    *sum_cs = (ok0 ? static_cast<double>(chi[0]) + static_cast<double>(clo[0]) : 0.0) +
              (ok1 ? static_cast<double>(chi[1]) + static_cast<double>(clo[1]) : 0.0);
  return top;
}

template <typename T, int MODE, int KW, int NL>
__device__ __noinline__ void fwd_block_wide(const FwdArgs<KW, NL>& a,
                                            float4 (*s_px)[FTHR + KW / 2],
                                            double* sum, double* sum_cs) {
  fwd_block<T, MODE, KW, NL, true>(a, s_px, sum, sum_cs);
}

template <typename T, int MODE, int KW, int NL>
__global__ __launch_bounds__(FTHR, MODE == FWD_CS ? 4 : 5) void ssim_fwd_kernel(
    const __grid_constant__ FwdArgs<KW, NL> a) {
  __shared__ float4 s_px[KW][FTHR + KW / 2];   // (x0, y0, x1, y1) of a sample pair
  __shared__ double s_warp[64];
  double v = 0.0, c = 0.0;
  // Samples 1e9 times the data range are too much for `quot`: start over then
  bool wide = a.wide;
  if (!wide) {
    const float top = fwd_block<T, MODE, KW, NL, false>(a, s_px, &v, &c);
    if (UNBOUNDED<T>) wide = __syncthreads_or(!(top < QUOT_MAX) || !(v + c == v + c));
  }
  if (wide) fwd_block_wide<T, MODE, KW, NL>(a, s_px, &v, &c);

  if (MODE == FWD_BOTH) {
    double s = 0.0, sc = 0.0;
    block_reduce_sum2(v, c, s_warp, &s, &sc);
    if (threadIdx.x == 0) {
      a.sum[blockIdx.x] = s;
      a.sum_cs[blockIdx.x] = sc;
    }
  } else {
    const double s = block_reduce_sum(v, s_warp);
    if (threadIdx.x == 0) a.sum[blockIdx.x] = s;
  }
}

// Most strips fwd_grid may cut a plane into. The workspace queries size the
// partial sums with it: they are not told the batch or the device.
static int fwd_max_gy(int Hout) { return std::max(1, std::min(Hout / 8, 128)); }

// Picks the strips of every level of one launch. An SM works through its
// blocks a few at a time, so a launch takes about as long as the fullest SM's
// rows. A thread always waits on its own FMAs, so fewer than ~2.6 blocks on an
// SM cost as much as 2.6.
static void fwd_grid(FwdLevel* lv, int n, int K, int planes, int nsm) {
  const int HK = K - 1;
  const int H0 = lv[0].H - HK;
  double best = 1e300;
  int best_gy = 1;
  auto cut = [&](int l, int gy0) {
    const int Ho = lv[l].H - HK;
    if (l == 0) return gy0;
    const int rows = (H0 + gy0 - 1) / gy0;
    return std::min(fwd_max_gy(Ho), (Ho + rows - 1) / rows);
  };
  for (int gy0 = 1; gy0 <= fwd_max_gy(H0); ++gy0) {
    long blocks = 0;
    int rows = 0;
    for (int l = 0; l < n; ++l) {
      const int Ho = lv[l].H - HK, gy = cut(l, gy0);
      blocks += static_cast<long>((lv[l].W - HK + FCOL - 1) / FCOL) * gy * planes;
      rows = std::max(rows, (Ho + gy - 1) / gy);
    }
    const double per_sm = std::max(2.6, static_cast<double>((blocks + nsm - 1) / nsm));
    const double cost = (rows + HK + 10) * per_sm;
    if (cost < best) {
      best = cost;
      best_gy = gy0;
    }
  }
  int first = 0;
  for (int l = 0; l < n; ++l) {
    lv[l].gy = cut(l, best_gy);
    lv[l].gx = (lv[l].W - HK + FCOL - 1) / FCOL;
    lv[l].first = first;
    first += lv[l].gx * lv[l].gy * planes;
  }
}

static int fwd_max_bpp(int H, int W, int K) {
  return ((W - K + 1 + FCOL - 1) / FCOL) * fwd_max_gy(H - K + 1);
}

// Any shift conditions the moments equally well, so the integer levels use the
// nearest half: it makes every centred sample exact.
static float fwd_shift(int dtype, double shift) {
  if (dtype != FA_U8) return static_cast<float>(shift);
  return static_cast<float>(std::min(255.0, std::max(0.0, std::floor(shift * 2.0 + 0.5) * 0.5)));
}

template <typename T, int MODE, int KW, int NL>
static void fwd_launch_k(const FwdLevel* lv, int n, int planes, const float* win,
                         float shift, double C1, double C2, double* sum,
                         double* sum_cs, float* map, void* px, void* py,
                         cudaStream_t st) {
  FwdArgs<KW, NL> a{};
  int blocks = 0;
  for (int l = 0; l < n; ++l) {
    FwdLevel& d = a.lv[l] = lv[l];
    const uintptr_t two = 2 * sizeof(T);
    d.pairs = d.W % 2 == 0 && reinterpret_cast<uintptr_t>(d.x) % two == 0 &&
              reinterpret_cast<uintptr_t>(d.y) % two == 0;
    d.add = -shift;
    if (std::is_same<T, unsigned char>::value) d.add = -(32768.0f + shift);
    if (std::is_same<T, unsigned short>::value) d.add = -(8388608.0f * d.mul + shift);
    blocks += d.gx * d.gy * planes;
  }
  a.n = n;
  for (int j = 0; j < KW; ++j) a.w[j] = win[j];
  a.shift = shift;
  a.C1 = static_cast<float>(C1);
  a.C2 = static_cast<float>(C2);
  a.wide = !(std::min(C1, C2) > 1e-15 && std::max(C1, C2) < 1e15);
  a.sum = sum;
  a.sum_cs = sum_cs;
  a.map = map;
  a.px = px;
  a.py = py;
  ssim_fwd_kernel<T, MODE, KW, NL><<<blocks, FTHR, 0, st>>>(a);
}

template <typename T, int MODE, int NL>
static int fwd_launch(int K, const FwdLevel* lv, int n, int planes, const float* win,
                      float shift, double C1, double C2, double* sum, double* sum_cs,
                      float* map, void* px, void* py, cudaStream_t st) {
  switch (K) {
#define FA_FWD(KW) \
    case KW: fwd_launch_k<T, MODE, KW, NL>(lv, n, planes, win, shift, C1, C2, sum, \
                                           sum_cs, map, px, py, st); break
    FA_FWD(11);
    FA_FWD(9);
    FA_FWD(7);
    FA_FWD(5);
    FA_FWD(3);
#undef FA_FWD
    default: return FA_E_WINDOW;
  }
  const cudaError_t e = cudaGetLastError();
  return e == cudaSuccess ? FA_OK : -static_cast<int>(e);
}

// --------------------------------------------------------------------------
// Backward scatter
//
// dL/dx(i) = 2*x'(i)*(w conv b)(i) + y'(i)*(w conv c)(i) + (w conv t_x)(i)
//
// so the second half of the backward is three (or four) more separable
// Gaussian passes, from the valid HoutxWout grid back onto the full HxW grid
// with zeros outside.
//
// Because the Gaussian window is symmetric, sum_j w_j * m(i-j) is the same
// operation as the forward's sum_j w_j * m(i+j) once the staged tile origin is
// moved back by KW-1. So this kernel is the forward's column-sliding machinery
// with a shifted origin, NP planes instead of NPLANE, and no products -- not a
// separate algorithm. Same tap order as before, so dx/dy are bit-identical to
// the 0.7.0 kernel's.
// --------------------------------------------------------------------------

template <typename T, int KW, bool NEED_DY>
__global__ __launch_bounds__(SCOL, 4) void ssim_bwd_scatter_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp,
    const float* __restrict__ mb, const float* __restrict__ mc,
    const float* __restrict__ mtx, const float* __restrict__ mty,
    T* __restrict__ dx, T* __restrict__ dy,
    const float* __restrict__ win,
    int H, int W, int Hout, int Wout, float shift, int tile_h,
    const float* __restrict__ upx, const float* __restrict__ upy,
    int Hu, int Wu) {
  // upx / upy (may be null): the gradient w.r.t. the next-coarser pyramid
  // level, [planes][Hu][Wu] with Hu = H/2, Wu = W/2 (floor). Each pixel adds
  // a quarter of its 2x2 parent's -- avg_pool2d's adjoint -- so the MS-SSIM
  // backward needs no separate pool-backward pass, full-resolution temporary,
  // or accumulate. Rows/columns floor-mode pooling dropped get nothing.

  constexpr int NP = NEED_DY ? 4 : 3;
  constexpr int HALO_K = KW - 1;
  constexpr int STAGE_WK = SCOL + HALO_K;

  __shared__ float s_stage[KW][NP][STAGE_WK];

  const int plane = blockIdx.z;
  const long map_off = static_cast<long>(plane) * Hout * Wout;
  const long img_off = static_cast<long>(plane) * H * W;
  const int tile_x = blockIdx.x * SCOL;
  const int tile_y = blockIdx.y * tile_h;
  const int tx = threadIdx.x;

  float w[KW];
  #pragma unroll
  for (int j = 0; j < KW; ++j) w[j] = __ldg(win + j);

  const int out_rows = min(tile_h, H - tile_y);
  const int total_in_rows = out_rows + HALO_K;
  const bool col_ok = tile_x + tx < W;
  // staged map columns for this thread: mx0 always, mx1 (>= 0) for the halo
  const int mx0 = tile_x + tx - HALO_K;
  const int mx1 = tile_x + SCOL + tx - HALO_K;
  const bool halo_t = tx < HALO_K;
  const long img_col = img_off + static_cast<long>(tile_y) * W + tile_x + tx;

  const float* __restrict__ src[4] = {mb, mc, mtx, mty};
  float ring[KW][NP];

  for (int r0 = 0; r0 < total_in_rows; r0 += KW) {
    // ---- stage map rows, origin shifted back by HALO_K, zero outside ---- //
    __syncthreads();
    #pragma unroll
    for (int rr = 0; rr < KW; ++rr) {
      const int my_ = tile_y + r0 + rr - HALO_K;
      const bool row_ok = (r0 + rr < total_in_rows) && my_ >= 0 && my_ < Hout;
      const long row_off = map_off + static_cast<long>(my_) * Wout + tile_x - HALO_K;
      const bool in0 = row_ok && mx0 >= 0 && mx0 < Wout;
      #pragma unroll
      for (int p = 0; p < NP; ++p)
        s_stage[rr][p][tx] = in0 ? src[p][row_off + tx] : 0.0f;
      if (halo_t) {
        const bool in1 = row_ok && mx1 < Wout;
        #pragma unroll
        for (int p = 0; p < NP; ++p)
          s_stage[rr][p][SCOL + tx] = in1 ? src[p][row_off + SCOL + tx] : 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < KW; ++s) {
      const int r = r0 + s;
      if (r >= total_in_rows) break;   // block-uniform
      {
        float a[NP];
        #pragma unroll
        for (int p = 0; p < NP; ++p) a[p] = 0.f;
        #pragma unroll
        for (int j = 0; j < KW; ++j) {
          #pragma unroll
          for (int p = 0; p < NP; ++p) a[p] = fmaf(w[j], s_stage[s][p][tx + j], a[p]);
        }
        #pragma unroll
        for (int p = 0; p < NP; ++p) ring[s][p] = a[p];
      }
      if (r < HALO_K) continue;        // block-uniform

      float acc[NP];
      #pragma unroll
      for (int p = 0; p < NP; ++p) acc[p] = 0.f;
      #pragma unroll
      for (int j = 0; j < KW; ++j) {
        const int slot = (s + 1 + j) % KW;
        #pragma unroll
        for (int p = 0; p < NP; ++p) acc[p] = fmaf(w[j], ring[slot][p], acc[p]);
      }
      if (!col_ok) continue;

      const long o = img_col + static_cast<long>(r - HALO_K) * W;
      const float xv = Ld<T>::get(xp, o) - shift;
      const float yv = Ld<T>::get(yp, o) - shift;
      const float P1 = acc[0];
      const float P2 = acc[1];
      float gx = 2.0f * xv * P1 + yv * P2 + acc[2];
      float gy = NEED_DY ? 2.0f * yv * P1 + xv * P2 + acc[3] : 0.0f;
      if (upx || upy) {
        const int pr = (tile_y + r - HALO_K) >> 1;
        const int pc = (tile_x + tx) >> 1;
        if (pr < Hu && pc < Wu) {
          const long u = static_cast<long>(plane) * Hu * Wu +
                         static_cast<long>(pr) * Wu + pc;
          // g / 4, as avg_pool2d_backward forms it; then the same add the
          // autograd graph's accumulation performed
          if (upx) gx = gx + upx[u] / 4.0f;
          if (NEED_DY && upy) gy = gy + upy[u] / 4.0f;
        }
      }
      // formed in float32 and rounded once into the input dtype: what the
      // portable chain's float32 cast and its backward hand back
      if (dx) St<T>::put(dx, o, gx);
      if (NEED_DY && dy) St<T>::put(dy, o, gy);
    }
  }
}

// --------------------------------------------------------------------------
// Zero-padded 'same' separable blur of independent float32 planes
//
// SSIMULACRA 2's blur (libjxl reads 0 outside the image and does not
// renormalise): out(r, c) = sum_i w_i sum_j w_j in(r + i - K/2, c + j - K/2).
// The scatter kernel's column-sliding machinery with the origin moved back by
// K/2 instead of K-1, one plane per block row. The compiled shifted-add form
// ran the two passes as separate full-frame kernels (0.23 + 0.42 ms for the
// 12 planes of a 1080p scale, ~1 ms when Inductor fused them), against one
// read and one write here. Taps accumulate in the same order (an FMA chain
// from w_0), so it is the compiled form's arithmetic.
// --------------------------------------------------------------------------

template <int KW>
__global__ __launch_bounds__(SCOL, 6) void blur_same_kernel(
    const float* __restrict__ src, float* __restrict__ dst,
    const float* __restrict__ win, int H, int W, int tile_h) {
  constexpr int OFF = KW / 2;
  constexpr int HALO_K = KW - 1;
  constexpr int STAGE_WK = SCOL + HALO_K;
  __shared__ float s_stage[KW][STAGE_WK];

  const long plane_off = static_cast<long>(blockIdx.z) * H * W;
  const int tile_x = blockIdx.x * SCOL;
  const int tile_y = blockIdx.y * tile_h;
  const int tx = threadIdx.x;

  float w[KW];
  #pragma unroll
  for (int j = 0; j < KW; ++j) w[j] = __ldg(win + j);

  const int out_rows = min(tile_h, H - tile_y);
  const int total_in_rows = out_rows + HALO_K;
  const bool col_ok = tile_x + tx < W;
  const int ix0 = tile_x + tx - OFF;
  const int ix1 = tile_x + SCOL + tx - OFF;
  const bool halo_t = tx < HALO_K;
  const bool in0c = ix0 >= 0 && ix0 < W;
  const bool in1c = ix1 < W;
  float ring[KW];

  for (int r0 = 0; r0 < total_in_rows; r0 += KW) {
    __syncthreads();
    #pragma unroll
    for (int rr = 0; rr < KW; ++rr) {
      const int iy = tile_y + r0 + rr - OFF;
      const bool row_ok = (r0 + rr < total_in_rows) && iy >= 0 && iy < H;
      const long row_off = plane_off + static_cast<long>(iy) * W;
      s_stage[rr][tx] = (row_ok && in0c) ? src[row_off + ix0] : 0.0f;
      if (halo_t) s_stage[rr][SCOL + tx] = (row_ok && in1c) ? src[row_off + ix1] : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int s = 0; s < KW; ++s) {
      const int r = r0 + s;
      if (r >= total_in_rows) break;   // block-uniform
      float a = 0.f;
      #pragma unroll
      for (int j = 0; j < KW; ++j) a = fmaf(w[j], s_stage[s][tx + j], a);
      ring[s] = a;
      if (r < HALO_K) continue;        // block-uniform
      float b = 0.f;
      #pragma unroll
      for (int j = 0; j < KW; ++j) b = fmaf(w[j], ring[(s + 1 + j) % KW], b);
      if (!col_ok) continue;
      dst[plane_off + static_cast<long>(tile_y + r - HALO_K) * W + tile_x + tx] = b;
    }
  }
}

// --------------------------------------------------------------------------
// host-side plumbing
// --------------------------------------------------------------------------

// Every CUDA runtime error comes back to Python negated, so a positive return
// is always one of this library's own status codes.
#define FA_CUDA_TRY(EXPR)                                                      \
  do {                                                                         \
    const cudaError_t e_ = (EXPR);                                             \
    if (e_ != cudaSuccess) return -static_cast<int>(e_);                       \
  } while (0)

#define FA_LAUNCH_CHECK()                                                      \
  do {                                                                         \
    const cudaError_t e_ = cudaGetLastError();                                 \
    if (e_ != cudaSuccess) return -static_cast<int>(e_);                       \
  } while (0)

// Replaces at::cuda::CUDAGuard. Launching on a stream that belongs to a device
// other than the current one is an error, and the caller's notion of "current"
// is torch's, not ours.
struct DeviceScope {
  int prev = -1;
  bool changed = false;
  cudaError_t status = cudaSuccess;
  explicit DeviceScope(int dev) {
    status = cudaGetDevice(&prev);
    if (status == cudaSuccess && dev >= 0 && dev != prev) {
      status = cudaSetDevice(dev);
      changed = (status == cudaSuccess);
    }
  }
  ~DeviceScope() {
    if (changed) cudaSetDevice(prev);
  }
};

#define FA_DEVICE_SCOPE(DEV)                                                   \
  DeviceScope guard_(DEV);                                                     \
  if (guard_.status != cudaSuccess) return -static_cast<int>(guard_.status)

// cudaGetDeviceProperties costs tens of microseconds -- the same order as the
// kernel it is sizing -- so the one field that is actually needed is cached.
static int sm_count(int device) {
  constexpr int MAX_DEV = 64;
  static int cache[MAX_DEV] = {0};
  if (device < 0 || device >= MAX_DEV) {
    int v = 0;
    cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount,
                           device < 0 ? 0 : device);
    return v > 0 ? v : 1;
  }
  if (cache[device] == 0) {
    int v = 0;
    if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, device) !=
            cudaSuccess || v <= 0) {
      v = 1;
    }
    cache[device] = v;
  }
  return cache[device];
}

// Stands in for AT_DISPATCH_ALL_TYPES_AND2; variadic because the bodies below
// contain template argument lists, and only `...` keeps their commas intact.
#define FA_DISPATCH(CODE, ...)                                                 \
  switch (CODE) {                                                              \
    case FA_U8:   { using scalar_t = unsigned char; __VA_ARGS__ } break;       \
    case FA_F16:  { using scalar_t = half_t;        __VA_ARGS__ } break;       \
    case FA_BF16: { using scalar_t = bf16_t;        __VA_ARGS__ } break;       \
    case FA_F32:  { using scalar_t = float;         __VA_ARGS__ } break;       \
    case FA_F64:  { using scalar_t = double;        __VA_ARGS__ } break;       \
    default: return FA_E_DTYPE;                                                \
  }

static inline int finalize(const double* partial, int nrows, int ncols,
                           double n_per_image, double n_total,
                           double psnr_bias, double* out_per_image,
                           double* out_total, double* out_psnr_pi,
                           double* out_psnr_tot, cudaStream_t stream) {
  finalize_kernel<<<nrows + 1, 256, 0, stream>>>(
      partial, nrows, ncols, n_per_image, n_total, psnr_bias, out_per_image,
      out_total, out_psnr_pi, out_psnr_tot);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

// The second half of every SSIM-family backward: three (or four) coefficient
// maps convolved back through the Gaussian and combined with x and y. Shared
// verbatim between the single-scale and the multi-scale entry points -- only
// how the maps were *produced* differs.
template <typename T>
static int ssim_bwd_scatter(const T* x, const T* y, const float* ab,
                            const float* ac, const float* atx, const float* aty,
                            const float* win, int H, int W, int Hout, int Wout,
                            int K, int planes, double shift, T* dx,
                            T* dy, cudaStream_t stream,
                            const float* upx = nullptr,
                            const float* upy = nullptr, int Hu = 0,
                            int Wu = 0) {
  // the scatter's output grid is the full HxW frame, not the valid map
  const int th = ssim_tile_h(H, W, K);
  const int gx = (W + SCOL - 1) / SCOL;
  const int gy = (H + th - 1) / th;
  dim3 block(SCOL);
  dim3 grid(gx, gy, planes);
#define FA_SCAT(KW, DY)                                                        \
  ssim_bwd_scatter_kernel<T, KW, DY><<<grid, block, 0, stream>>>(              \
      x, y, ab, ac, atx, aty, dx, dy, win, H, W, Hout, Wout, (float)shift, th, \
      upx, upy, Hu, Wu)
#define FA_SCAT_KW(DY)                                                         \
  switch (K) {                                                                 \
    case 11: FA_SCAT(11, DY); break;                                           \
    case 9:  FA_SCAT(9, DY);  break;                                           \
    case 7:  FA_SCAT(7, DY);  break;                                           \
    case 5:  FA_SCAT(5, DY);  break;                                           \
    case 3:  FA_SCAT(3, DY);  break;                                           \
    default: return FA_E_WINDOW;                                               \
  }
  if (dy) { FA_SCAT_KW(true); } else { FA_SCAT_KW(false); }
#undef FA_SCAT_KW
#undef FA_SCAT
  FA_LAUNCH_CHECK();
  return FA_OK;
}

// --------------------------------------------------------------------------
// GMSD
//
// Optional 2x box downsample, a Prewitt pair, the gradient-magnitude
// similarity map, and its first two moments -- all in one kernel, so the only
// DRAM traffic is reading the two input planes.
//
// The naive route materialises six full-resolution intermediates (four
// directional gradients and two magnitudes) before it can even start the
// similarity map. That is what every existing implementation does, and it is
// six times the bandwidth of the thing it is computing.
//
// The map is the input to a *standard deviation*, so both moments are
// accumulated in the same pass: sum(q) and sum(q^2) ride the same block
// reduction, and the variance is formed once per image at the end.
//
// A thread owns two adjacent output columns and walks down a strip with the
// last rows it needs in registers. It loads those four columns itself: its
// neighbour loads two of them as well, but in the same instruction, so the
// memory system sees them once and the kernel needs neither shared memory nor
// a barrier per row.
//
// With s the squared gradient magnitude plus eps,
//
//     q = (2 sqrt(s1 s2) + T) / (s1 + s2 + T)
//
// takes one square root instead of two, and gives equal patches exactly 1.
// Dividing s and T by T leaves q alone and keeps s1 * s2 inside float32 unless
// a gradient is 1e9 times the data range; a thread that meets one starts over
// with a root each, in the original units (WIDE).
// --------------------------------------------------------------------------

constexpr int GCOL = 128;          // output columns per block
constexpr int GTHR = GCOL / 2;     // threads per block, two columns each

// Four neighbours in one load, or two.
template <typename T> struct Quad {
  __device__ static __forceinline__ float2 two(typename Pr<T>::raw v) { return Pr<T>::fl(v); }
  using raw = uint2;               // half_t, bf16_t
  __device__ static __forceinline__ float4 cv(raw v) {
    const float2 a = Pr<T>::fl(v.x), b = Pr<T>::fl(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
  }
};
template <> struct Quad<float> {
  __device__ static __forceinline__ float2 two(float2 v) { return v; }
  using raw = float4;
  __device__ static __forceinline__ float4 cv(raw v) { return v; }
};
template <> struct Quad<unsigned char> {
  __device__ static __forceinline__ float2 two(unsigned short v) {
    return make_float2(v & 255u, v >> 8);
  }
  using raw = uchar4;
  __device__ static __forceinline__ float4 cv(raw v) { return make_float4(v.x, v.y, v.z, v.w); }
};

// Columns c, c+1 of one row of the grid the Prewitt pair runs on; downsampled
// ones as sums, not means, with the 1/4 folded into the constants. `wide`: the
// one-load form is aligned, and c + 1 is then in range.
template <typename T, bool DOWN>
__device__ __forceinline__ float2 gmsd_pair(const T* p, int W, int Wd, int c, bool wide) {
  if constexpr (!DOWN) {
    if constexpr (!std::is_same<T, double>::value) {
      if (wide) return Quad<T>::two(*reinterpret_cast<const typename Pr<T>::raw*>(p + min(c, Wd - 2)));
    }
    return make_float2(Ld<T>::get(p, min(c, Wd - 1)), Ld<T>::get(p, min(c + 1, Wd - 1)));
  } else {
    if constexpr (!std::is_same<T, double>::value) {
      if (wide) {
        using R = typename Quad<T>::raw;
        const T* q = p + 2 * min(c, Wd - 2);
        const float4 a = Quad<T>::cv(*reinterpret_cast<const R*>(q));
        const float4 b = Quad<T>::cv(*reinterpret_cast<const R*>(q + W));
        return make_float2(((a.x + a.y) + b.x) + b.y, ((a.z + a.w) + b.z) + b.w);
      }
    }
    const int i = 2 * min(c, Wd - 1), j = 2 * min(c + 1, Wd - 1);
    return make_float2(((Ld<T>::get(p, i) + Ld<T>::get(p, i + 1)) + Ld<T>::get(p, i + W)) +
                           Ld<T>::get(p, i + W + 1),
                       ((Ld<T>::get(p, j) + Ld<T>::get(p, j + 1)) + Ld<T>::get(p, j + W)) +
                           Ld<T>::get(p, j + W + 1));
  }
}

struct GmsdConst { float u, k2, eps, T; };   // units of a Prewitt sum, and of its square

// sum(q) and sum(q^2) of columns c0 and, if `two`, c0 + 1. `total`: input rows.
template <typename T, bool DOWN, bool WIDE>
__device__ __forceinline__ void gmsd_columns(const T* xp, const T* yp, int W, int Wd, int c0,
                                             bool two, int total, bool wide,
                                             const GmsdConst& k, double* s, double* ssq) {
  constexpr int GROUP = 3;          // rows whose loads go out together
  constexpr int F = DOWN ? 2 : 1;
  float v[2][GROUP + 2][4];         // [image][row r0 - 2 ..][column c0 ..]
  float s_hi = 0.f, s_lo = 0.f, q_hi = 0.f, q_lo = 0.f;
  for (int r0 = 0; r0 < total; r0 += GROUP) {
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) {
      const long o = static_cast<long>(min(r0 + j, total - 1)) * (F * W);
      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        const T* p = (im ? yp : xp) + o;
        const float2 l = gmsd_pair<T, DOWN>(p, W, Wd, c0, wide);
        const float2 h = gmsd_pair<T, DOWN>(p, W, Wd, c0 + 2, wide);
        v[im][j + 2][0] = l.x;
        v[im][j + 2][1] = l.y;
        v[im][j + 2][2] = h.x;
        v[im][j + 2][3] = h.y;
      }
    }
    #pragma unroll
    for (int j = 0; j < GROUP; ++j) {
      if (r0 + j >= total) break;
      if (r0 + j < 2) continue;
      float g[2][2];                // [image][output column]
      #pragma unroll
      for (int im = 0; im < 2; ++im) {
        const float(*u)[4] = v[im] + j;
        float d[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) d[c] = u[0][c] - u[2][c];
        const float mid = d[1] + d[2];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float dx = ((u[0][q] - u[0][q + 2]) + (u[1][q] - u[1][q + 2])) +
                           (u[2][q] - u[2][q + 2]);
          const float dy = mid + d[3 * q];
          g[im][q] = WIDE ? (dx * k.u) * (dx * k.u) + ((dy * k.u) * (dy * k.u) + k.eps)
                          : fmaf(fmaf(dx, dx, dy * dy), k.k2, k.eps);
        }
      }
      #pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (q && !two) break;
        const float a = g[0][q], b = g[1][q], B = (a + b) + k.T;
        float t;
        if (WIDE) {
          const float d = sqrtf(a) - sqrtf(b);
          t = 1.0f - d * d / B;
        } else {
          const float num = fmaf(2.0f, sqrtf(a * b), k.T);
          t = k.T == 1.0f ? quot(num, B) : num / B;
        }
        two_sum_acc(s_hi, s_lo, t);
        // t*t split exactly into p + e: the variance is a small difference
        const float p = __fmul_rn(t, t);
        two_sum_acc(q_hi, q_lo, p);
        q_lo += fmaf(t, t, -p);
      }
    }
    #pragma unroll
    for (int im = 0; im < 2; ++im)
      #pragma unroll
      for (int j = 0; j < 2; ++j)
        #pragma unroll
        for (int c = 0; c < 4; ++c) v[im][j][c] = v[im][GROUP + j][c];
  }
  *s = static_cast<double>(s_hi) + static_cast<double>(s_lo);
  *ssq = static_cast<double>(q_hi) + static_cast<double>(q_lo);
}

template <typename T, bool DOWN>
__global__ __launch_bounds__(GTHR, 8) void gmsd_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp,
    double* __restrict__ psum, double* __restrict__ psumsq,
    int H, int W, int Hd, int Wd, GmsdConst k, GmsdConst plain, int gx, int gy,
    bool wide) {
  constexpr int F = DOWN ? 2 : 1;
  __shared__ double s_warp[64];
  const int Hout = Hd - 2, Wout = Wd - 2;
  const int plane = blockIdx.x / (gx * gy);
  const int b = blockIdx.x - plane * (gx * gy);
  const int by = b / gx, bx = b - by * gx;
  const int y0 = static_cast<int>(static_cast<long>(by) * Hout / gy);
  const int y1 = static_cast<int>(static_cast<long>(by + 1) * Hout / gy);
  const int total = y1 - y0 + 2;
  const int c0 = bx * GCOL + 2 * threadIdx.x;
  const long base = (static_cast<long>(plane) * H + static_cast<long>(F) * y0) * W;

  double s = 0.0, ssq = 0.0;
  if (c0 < Wout) {
    const bool two = c0 + 1 < Wout;
    gmsd_columns<T, DOWN, false>(xp + base, yp + base, W, Wd, c0, two, total, wide, k, &s, &ssq);
    if (!std::is_same<T, unsigned char>::value && !isfinite(ssq))
      gmsd_columns<T, DOWN, true>(xp + base, yp + base, W, Wd, c0, two, total, wide, plain, &s, &ssq);
  }
  double ts = 0.0, tsq = 0.0;
  block_reduce_sum2(s, ssq, s_warp, &ts, &tsq);
  if (threadIdx.x == 0) {
    psum[blockIdx.x] = ts;
    psumsq[blockIdx.x] = tsq;
  }
}

// Most strips a plane is cut into; sizes the partial sums, as fwd_max_gy.
static int gmsd_max_gy(int Hout) { return std::max(1, std::min(Hout / 4, 128)); }

// Strips per plane, as fwd_grid picks them, but preferably no more blocks than
// run at once (8 per SM): in 4K frames a second wave streams from so many places
// that DRAM throughput can drop by a quarter.
static int gmsd_gy(int Hout, int gx, int planes, int nsm) {
  double best = 1e300;
  int gy = 1;
  for (int g = 1; g <= gmsd_max_gy(Hout); ++g) {
    const long blocks = static_cast<long>(gx) * g * planes;
    const double per_sm = std::max(8.0, static_cast<double>((blocks + nsm - 1) / nsm));
    const double cost = ((Hout + g - 1) / g + 2 + 6) * per_sm * (per_sm > 8 ? 1.1 : 1.0);
    if (cost < best) {
      best = cost;
      gy = g;
    }
  }
  return gy;
}

// --------------------------------------------------------------------------
// GMS backward: d mean(q) / d x (and / d y)
//
// q = (2 g1 g2 + T) / (g1^2 + g2^2 + T),  g = sqrt(px^2 + py^2 + eps),
// (px, py) the Prewitt pair of the (optionally 2x2-averaged) frame. So
//
//   dq/dg1 = 2 (g2 - g1) (g2 (g1 + g2) + T) / B^2,
//   dg1/dpx = px / g1,  dg1/dpy = py / g1
//
// and dL/ds is the *transposed* Prewitt correlation of the two coefficient
// maps (Gx, Gy) = (dL/dpx, dL/dpy), then the 2x2 average's adjoint (a quarter
// to each of the four source pixels; the dropped odd row/column gets zero).
//
// One kernel per 32x32 tile of the downsampled grid: stage that tile with a
// 2-pixel halo on every side, form (Gx, Gy) at every map position within 2
// above/left of the tile, then gather. Nothing full-resolution is written but
// the gradients themselves -- the portable path materialised the four
// directional gradients, both magnitudes and the map, and kept them for
// autograd. The upstream gradient is one float64 per image, read on device.
// --------------------------------------------------------------------------

constexpr int GB_T = 32;   // downsampled-grid tile edge
constexpr int GB_BY = 8;   // threads in y

template <typename T, bool DOWN, bool NEED_DY>
__global__ __launch_bounds__(GB_T * GB_BY) void gms_bwd_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp,
    const double* __restrict__ g, double npix, int C,
    int H, int W, int Hd, int Wd, int Hout, int Wout, float Tc, float eps,
    T* __restrict__ dx, T* __restrict__ dy) {
  constexpr int SS = GB_T + 4;   // staged edge: 2-pixel halo each side
  constexpr int SG = GB_T + 2;   // coefficient-map edge: 2 above/left
  __shared__ float s_x[SS][SS];
  __shared__ float s_y[SS][SS];
  __shared__ float g_x1[SG][SG], g_y1[SG][SG];
  __shared__ float g_x2[NEED_DY ? SG : 1][NEED_DY ? SG : 1];
  __shared__ float g_y2[NEED_DY ? SG : 1][NEED_DY ? SG : 1];

  const int plane = blockIdx.z;
  const long plane_off = static_cast<long>(plane) * H * W;
  const int ty0 = blockIdx.y * GB_T;
  const int tx0 = blockIdx.x * GB_T;
  const int tid = threadIdx.y * GB_T + threadIdx.x;
  constexpr int NT = GB_T * GB_BY;
  const float gq = static_cast<float>(g[plane / C] / npix);
  constexpr float THIRD = 1.0f / 3.0f;

  // ---- stage rows/cols [t0-2, t0+GB_T+2) of the downsampled grid --------- //
  for (int idx = tid; idx < SS * SS; idx += NT) {
    const int r = idx / SS, c = idx - (idx / SS) * SS;
    const int gy = ty0 - 2 + r, gx = tx0 - 2 + c;
    float xv = 0.0f, yv = 0.0f;
    if (gy >= 0 && gy < Hd && gx >= 0 && gx < Wd) {
      if (DOWN) {
        const long o = plane_off + static_cast<long>(2 * gy) * W + 2 * gx;
        xv = 0.25f * (Ld<T>::get(xp, o) + Ld<T>::get(xp, o + 1) +
                      Ld<T>::get(xp, o + W) + Ld<T>::get(xp, o + W + 1));
        yv = 0.25f * (Ld<T>::get(yp, o) + Ld<T>::get(yp, o + 1) +
                      Ld<T>::get(yp, o + W) + Ld<T>::get(yp, o + W + 1));
      } else {
        const long o = plane_off + static_cast<long>(gy) * W + gx;
        xv = Ld<T>::get(xp, o);
        yv = Ld<T>::get(yp, o);
      }
    }
    s_x[r][c] = xv;
    s_y[r][c] = yv;
  }
  __syncthreads();

  // ---- coefficient maps at map positions [t0-2, t0+GB_T) ----------------- //
  // The forward's arithmetic for px, py, g and q, in the forward's order.
  for (int idx = tid; idx < SG * SG; idx += NT) {
    const int r = idx / SG, c = idx - (idx / SG) * SG;
    const int mr = ty0 - 2 + r, mc = tx0 - 2 + c;
    float gx1 = 0.f, gy1 = 0.f, gx2 = 0.f, gy2 = 0.f;
    if (mr >= 0 && mr < Hout && mc >= 0 && mc < Wout) {
      float px[2], py[2], gm[2];
      #pragma unroll
      for (int which = 0; which < 2; ++which) {
        const float(*v)[SS] = which ? s_y : s_x;
        px[which] = ((v[r][c] - v[r][c + 2]) + (v[r + 1][c] - v[r + 1][c + 2]) +
                     (v[r + 2][c] - v[r + 2][c + 2])) * THIRD;
        py[which] = ((v[r][c] - v[r + 2][c]) + (v[r][c + 1] - v[r + 2][c + 1]) +
                     (v[r][c + 2] - v[r + 2][c + 2])) * THIRD;
        gm[which] = sqrtf(fmaf(px[which], px[which], fmaf(py[which], py[which], eps)));
      }
      // dq/dg1 = 2 (g2 B - A g1) / B^2, and the numerator factors exactly:
      //   g2 B - A g1 = (g2 - g1) (g2 (g1 + g2) + T)
      // Written that way there is no cancellation on a good match (g1 ~ g2),
      // where the textbook form subtracts two nearly equal products.
      const float B = gm[0] * gm[0] + gm[1] * gm[1] + Tc;
      const float iB2 = 1.0f / (B * B);
      const float dg = gm[1] - gm[0];
      const float sg = gm[0] + gm[1];
      const float w1 = gq * (2.0f * dg * (gm[1] * sg + Tc) * iB2) / gm[0];
      gx1 = w1 * px[0];
      gy1 = w1 * py[0];
      if (NEED_DY) {
        const float w2 = gq * (-2.0f * dg * (gm[0] * sg + Tc) * iB2) / gm[1];
        gx2 = w2 * px[1];
        gy2 = w2 * py[1];
      }
    }
    g_x1[r][c] = gx1;
    g_y1[r][c] = gy1;
    if (NEED_DY) {
      g_x2[r][c] = gx2;
      g_y2[r][c] = gy2;
    }
  }
  __syncthreads();

  // ---- transposed Prewitt + the downsample's adjoint -------------------- //
  // ds(i, j) = sum_a [Gx(i-a, j) - Gx(i-a, j-2)] / 3
  //          + sum_b [Gy(i, j-b) - Gy(i-2, j-b)] / 3
  // with map position (i-a, j-b) at local (i-t0+2-a, j-t0+2-b).
  for (int lr = threadIdx.y; lr < GB_T; lr += GB_BY) {
    const int i = ty0 + lr, j = tx0 + threadIdx.x;
    if (i >= Hd || j >= Wd) continue;
    const int r = lr + 2, c = threadIdx.x + 2;
    float d1 = ((g_x1[r][c] - g_x1[r][c - 2]) + (g_x1[r - 1][c] - g_x1[r - 1][c - 2]) +
                (g_x1[r - 2][c] - g_x1[r - 2][c - 2])) * THIRD +
               ((g_y1[r][c] - g_y1[r - 2][c]) + (g_y1[r][c - 1] - g_y1[r - 2][c - 1]) +
                (g_y1[r][c - 2] - g_y1[r - 2][c - 2])) * THIRD;
    float d2 = 0.f;
    if (NEED_DY) {
      d2 = ((g_x2[r][c] - g_x2[r][c - 2]) + (g_x2[r - 1][c] - g_x2[r - 1][c - 2]) +
            (g_x2[r - 2][c] - g_x2[r - 2][c - 2])) * THIRD +
           ((g_y2[r][c] - g_y2[r - 2][c]) + (g_y2[r][c - 1] - g_y2[r - 2][c - 1]) +
            (g_y2[r][c - 2] - g_y2[r - 2][c - 2])) * THIRD;
    }
    if (DOWN) {
      // a quarter to each source pixel; the last downsampled row/column also
      // owns the full-resolution row/column floor-mode pooling dropped
      const int r_end = (i == Hd - 1) ? H : 2 * i + 2;
      const int c_end = (j == Wd - 1) ? W : 2 * j + 2;
      for (int fr = 2 * i; fr < r_end; ++fr) {
        for (int fc = 2 * j; fc < c_end; ++fc) {
          const bool in = fr < 2 * i + 2 && fc < 2 * j + 2;
          const long o = plane_off + static_cast<long>(fr) * W + fc;
          if (dx) St<T>::put(dx, o, in ? 0.25f * d1 : 0.0f);
          if (NEED_DY && dy) St<T>::put(dy, o, in ? 0.25f * d2 : 0.0f);
        }
      }
    } else {
      const long o = plane_off + static_cast<long>(i) * W + j;
      if (dx) St<T>::put(dx, o, d1);
      if (NEED_DY && dy) St<T>::put(dy, o, d2);
    }
  }
}

// Block b reduces image b: mean and population standard deviation of its map.
__global__ void gmsd_finalize_kernel(const double* __restrict__ psum,
                                     const double* __restrict__ psumsq,
                                     int ncols, double npix,
                                     double* __restrict__ out_mean,
                                     double* __restrict__ out_std) {
  __shared__ double smem[64];
  const int img = blockIdx.x;
  const long base = static_cast<long>(img) * ncols;
  double a = 0.0, b = 0.0;
  for (int i = threadIdx.x; i < ncols; i += blockDim.x) {
    a += psum[base + i];
    b += psumsq[base + i];
  }
  double sa = 0.0, sb = 0.0;
  block_reduce_sum2(a, b, smem, &sa, &sb);
  if (threadIdx.x == 0) {
    const double m = sa / npix;
    const double var = sb / npix - m * m;
    out_mean[img] = m;
    out_std[img] = sqrt(var < 0.0 ? 0.0 : var);   // NaN stays NaN
  }
}

// --------------------------------------------------------------------------
// MS-SSIM pyramid helpers
//
// avg_pool2d(2) of x and y in one launch, widening to float on the way. The
// summation order -- ((a + b) + c) + d, then / 4 -- is ATen's (and Inductor's
// avg_pool2d lowering's), so the pyramid is bit-identical to the one the
// per-scale Python loop builds with F.avg_pool2d / the compiled cast-pool.
// Floor mode: an odd trailing row/column is dropped, as there.
// --------------------------------------------------------------------------

template <typename T>
__global__ void pool2_pair_kernel(const T* __restrict__ xs, const T* __restrict__ ys,
                                  float* __restrict__ xd, float* __restrict__ yd,
                                  int H, int W, int Ho, int Wo, long total) {
  const long stride = static_cast<long>(blockDim.x) * gridDim.x;
  const long per_plane = static_cast<long>(Ho) * Wo;
  for (long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total; i += stride) {
    const long plane = i / per_plane;
    const long rem = i - plane * per_plane;
    const int oy = static_cast<int>(rem / Wo);
    const int ox = static_cast<int>(rem - static_cast<long>(oy) * Wo);
    const long o = plane * H * W + static_cast<long>(2 * oy) * W + 2 * ox;
    xd[i] = (((Ld<T>::get(xs, o) + Ld<T>::get(xs, o + 1)) + Ld<T>::get(xs, o + W)) +
             Ld<T>::get(xs, o + W + 1)) / 4.0f;
    yd[i] = (((Ld<T>::get(ys, o) + Ld<T>::get(ys, o + 1)) + Ld<T>::get(ys, o + W)) +
             Ld<T>::get(ys, o + W + 1)) / 4.0f;
  }
}

// Two output columns per thread from one 4-wide load per input row (float4
// for float, uchar4 for uint8), on a (column-block, row, plane) grid: no
// per-pixel 64-bit index divisions, half the load instructions. Needs
// W % 4 == 0 and 16-/4-byte-aligned bases, which every pyramid level of a
// frame with W % 2^scales == 0 satisfies; same sums, so the pyramid is
// bit-identical. Worth 1-3% of a whole MS-SSIM call (7.23 -> 7.04 ms at
// 4K x8 uint8); the flat kernel above remains for everything else.
template <typename T> struct Ld4;
template <> struct Ld4<float> {
  __device__ static inline float4 get(const float* p, long i) {
    return *reinterpret_cast<const float4*>(p + i);
  }
};
template <> struct Ld4<unsigned char> {
  __device__ static inline float4 get(const unsigned char* p, long i) {
    const uchar4 v = *reinterpret_cast<const uchar4*>(p + i);
    return make_float4(v.x, v.y, v.z, v.w);
  }
};

template <typename T>
__global__ void pool2_pair_vec_kernel(const T* __restrict__ xs, const T* __restrict__ ys,
                                      float* __restrict__ xd, float* __restrict__ yd,
                                      int H, int W, int Ho, int Wo) {
  const int ox = 2 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (ox >= Wo) return;
  const int oy = blockIdx.y;
  const long plane = blockIdx.z;
  const long o = plane * H * W + static_cast<long>(2 * oy) * W + 2 * ox;
  const long d = (plane * Ho + oy) * Wo + ox;
  const bool two = ox + 1 < Wo;   // Wo odd: the last thread owns one column
  #pragma unroll
  for (int which = 0; which < 2; ++which) {
    const T* s = which ? ys : xs;
    float* dst = which ? yd : xd;
    const float4 r0 = Ld4<T>::get(s, o);
    const float4 r1 = Ld4<T>::get(s, o + W);
    dst[d] = (((r0.x + r0.y) + r1.x) + r1.y) / 4.0f;
    if (two) dst[d + 1] = (((r0.z + r0.w) + r1.z) + r1.w) / 4.0f;
  }
}

// The weighted product over scales and the two means, in one tiny launch
// instead of the stack / clamp / pow / prod / mean / mean chain of (N, C)-sized
// torch ops, each of which was its own kernel launch and dispatch.
//
//   per_plane = prod_i max(t_i, 0) ^ w_i,  t_i = cs_i (i < M-1), ssim_{M-1}
//   per_image = mean over channels,  total = mean over images
//
// Same operations as the Python chain, in the same order (sequential product
// from scale 0, sum over channels then divide). `t < 0 ? 0 : t` rather than
// fmax so a NaN propagates exactly as clamp_min does.
//
// One block. The float64 pows go first, one per thread: a pow is a long
// chain of 1/64-rate FP64 instructions on GA102, and fifteen of them in one
// thread's serial loop took ~80 us -- more than the whole 512x512 pyramid.
// They are written back into cs_all (which only this kernel reads after the
// per-scale passes; its last scale's slot is otherwise unused).
__global__ void ms_combine_kernel(const double* __restrict__ s_all,
                                  double* __restrict__ cs_all,
                                  const double* __restrict__ weights, int M,
                                  int N, int C, double* __restrict__ per_image,
                                  double* __restrict__ total) {
  __shared__ double s_img[256];
  const int planes = N * C;
  const long nterm = static_cast<long>(M) * planes;
  for (long k = threadIdx.x; k < nterm; k += blockDim.x) {
    const int i = static_cast<int>(k / planes);
    double t = (i == M - 1) ? s_all[k] : cs_all[k];
    t = t < 0.0 ? 0.0 : t;
    cs_all[k] = pow(t, weights[i]);
  }
  __syncthreads();
  double run = 0.0;   // this thread's share of the sum over images
  for (int n = threadIdx.x; n < N; n += blockDim.x) {
    double acc = 0.0;
    for (int c = 0; c < C; ++c) {
      const int p = n * C + c;
      double v = 1.0;
      for (int i = 0; i < M; ++i) v *= cs_all[static_cast<long>(i) * planes + p];
      acc += v;
    }
    const double m = acc / C;
    if (per_image) per_image[n] = m;
    run += m;
  }
  if (!total) return;
  // N is a batch, so a shared-memory fold in thread order is plenty, and it
  // keeps the summation order fixed.
  s_img[threadIdx.x] = run;
  __syncthreads();
  if (threadIdx.x == 0) {
    double t = 0.0;
    for (int i = 0; i < static_cast<int>(blockDim.x); ++i) t += s_img[i];
    *total = t / N;
  }
}

// The coarser levels, up to three per launch, from the finest one the level-0
// kernel wrote. A thread owns an 8x8 patch of the source and everything pooled
// from it. Same floor mode and summation order as above; the fixed-point
// levels just add up.
struct PyrArgs {
  const void* src;    // [planes][H][W], x planes then y planes
  void* dst[3];       // [planes][H >> i+1][W >> i+1]
  int H, W, levels, RH, RW;
  long total;         // planes * RH * RW patches
};

template <typename P>
__global__ void pyr_kernel(const PyrArgs a) {
  constexpr bool FIXED = std::is_same<P, unsigned short>::value;
  using A = typename std::conditional<FIXED, unsigned int, float>::type;
  const long i = static_cast<long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= a.total) return;
  const long plane = i / (static_cast<long>(a.RH) * a.RW);
  const int rem = static_cast<int>(i - plane * a.RH * a.RW);
  const int ry = rem / a.RW, rx = rem - ry * a.RW;
  const P* src = static_cast<const P*>(a.src) + (plane * a.H + 8 * ry) * a.W + 8 * rx;
  A v[4][4];
  #pragma unroll
  for (int l = 0; l < 3; ++l) {
    if (l >= a.levels) break;
    const int h = a.H >> (l + 1), w = a.W >> (l + 1), e = 4 >> l;
    P* dst = static_cast<P*>(a.dst[l]) + (plane * h + e * ry) * w + e * rx;
    #pragma unroll
    for (int r = 0; r < (4 >> l); ++r) {
      #pragma unroll
      for (int c = 0; c < (4 >> l); ++c) {
        if (e * ry + r >= h || e * rx + c >= w) continue;
        A s;
        if (l == 0) {
          const P* p = src + static_cast<long>(2 * r) * a.W + 2 * c;
          s = ((static_cast<A>(p[0]) + p[1]) + p[a.W]) + p[a.W + 1];
        } else {
          s = ((v[2 * r][2 * c] + v[2 * r][2 * c + 1]) + v[2 * r + 1][2 * c]) +
              v[2 * r + 1][2 * c + 1];
        }
        if (!FIXED) s = s / 4;
        v[r][c] = s;
        dst[static_cast<long>(r) * w + c] = static_cast<P>(s);
      }
    }
  }
}

// Sums of the partials of every (level, plane), as means: the last level's
// into s_all, the others' into cs_all, both [levels][planes].
struct MsSums {
  const double* partial;
  double* s_all;
  double* cs_all;
  int n;
  struct { int first, bpp; double npix; } lv[MS_MAX_SCALES];
};

__global__ void ms_sums_kernel(const MsSums a) {
  __shared__ double smem[32];
  const int plane = blockIdx.x, l = blockIdx.y;
  const int bpp = a.lv[l].bpp;
  const double* p = a.partial + a.lv[l].first + static_cast<long>(plane) * bpp;
  double v = 0.0;
  for (int i = threadIdx.x; i < bpp; i += blockDim.x) v += p[i];
  const double s = block_reduce_sum(v, smem);
  if (threadIdx.x == 0)
    (l == a.n - 1 ? a.s_all : a.cs_all)[static_cast<long>(l) * gridDim.x + plane] =
        s / a.lv[l].npix;
}

// Pyramid geometry, shared by the workspace query and the launch. Offsets are
// in elements of the pooled type; multiples of 16 keep paired loads aligned.
// Large float levels 3 and up go where level 1 was, once that is scored: two
// more launches, about 7 us, for 6% of the memory. The uint8 ones take half the
// memory and all stay.
struct MsLevel { int H, W; long off; };
constexpr long MS_REUSE_ELEMS = 1L << 20;

static int ms_levels(int dtype, int H, int W, int K, int M, int planes, MsLevel* lv,
                     long* pyr_elems, int* bpp) {
  long off = 0, end = 0;
  int b = 0;
  for (int i = 0; i < M; ++i) {
    const int h = i ? lv[i - 1].H / 2 : H;
    const int w = i ? lv[i - 1].W / 2 : W;
    if (h < K || w < K) return FA_E_SHAPE;
    if (i == 3 && dtype != FA_U8 && lv[2].off >= MS_REUSE_ELEMS) off = 0;
    lv[i] = MsLevel{h, w, off};
    if (i) off += (2L * planes * h * w + 15) & ~15L;   // x then y
    end = std::max(end, off);
    b += fwd_max_bpp(h, w, K);
  }
  *pyr_elems = end;
  *bpp = b;
  return FA_OK;
}

// One 2x2 floor-mode pool of an (x, y) pair of [planes][H][W] planes into
// float32 [planes][H/2][W/2]: the vector kernel when the layout allows it,
// the flat one otherwise. Shared by the inference pyramid and the
// differentiable MS-SSIM's forward.
static int pool2_launch(const void* cx, const void* cy, int cdt, int planes,
                        int H, int W, float* xd, float* yd, int nsm,
                        cudaStream_t st) {
  const int Ho = H / 2, Wo = W / 2;
  if (Ho <= 0 || Wo <= 0) return FA_E_SHAPE;
  const long total = static_cast<long>(planes) * Ho * Wo;
  const uintptr_t align = (cdt == FA_F32) ? 16 : 4;
  const bool vec = (cdt == FA_F32 || cdt == FA_U8) && W % 4 == 0 &&
                   reinterpret_cast<uintptr_t>(cx) % align == 0 &&
                   reinterpret_cast<uintptr_t>(cy) % align == 0;
  if (vec && Ho <= 65535 && planes <= 65535) {
    dim3 pgrid((Wo / 2 + 127) / 128, Ho, planes);
    if (cdt == FA_F32) {
      pool2_pair_vec_kernel<float><<<pgrid, 128, 0, st>>>(
          static_cast<const float*>(cx), static_cast<const float*>(cy),
          xd, yd, H, W, Ho, Wo);
    } else {
      pool2_pair_vec_kernel<unsigned char><<<pgrid, 128, 0, st>>>(
          static_cast<const unsigned char*>(cx),
          static_cast<const unsigned char*>(cy), xd, yd, H, W, Ho, Wo);
    }
  } else {
    const int blocks = static_cast<int>(
        std::min<long>((total + 255) / 256, static_cast<long>(nsm) * 16));
    FA_DISPATCH(cdt, {
      pool2_pair_kernel<scalar_t><<<blocks, 256, 0, st>>>(
          static_cast<const scalar_t*>(cx), static_cast<const scalar_t*>(cy),
          xd, yd, H, W, Ho, Wo, total);
    })
  }
  FA_LAUNCH_CHECK();
  return FA_OK;
}

// --------------------------------------------------------------------------
// RGB -> luma, with the border crop folded in
//
// The super-resolution reporting convention (Y-PSNR / Y-SSIM on a cropped
// frame) used to cost five full-frame torch kernels per input -- a widening
// cast, three scaled channel slices summed pairwise, the offset -- plus a
// contiguous copy of the cropped view, all before the metric itself ran. At
// 4K x8 that was 25x the cost of the PSNR it fed. Here both frames go through
// one launch that reads each RGB pixel once, straight out of the (strided,
// cropped) view, and writes the contiguous luma plane the metric kernels take.
//
// The arithmetic is torch's, operation for operation and rounding for
// rounding -- ((cr*r + cg*g) + cb*b) + off, each step rounded in the working
// dtype, no FMA contraction -- so the plane is bit-identical to what
// functional.rgb_to_luma produces.
// --------------------------------------------------------------------------

template <typename O> struct LumaOp;
template <> struct LumaOp<float> {
  template <typename T>
  __device__ static inline float ld(const T* p, long i) { return Ld<T>::get(p, i); }
  __device__ static inline float mul(float a, float b) { return __fmul_rn(a, b); }
  __device__ static inline float add(float a, float b) { return __fadd_rn(a, b); }
};
template <> struct LumaOp<double> {
  template <typename T>
  __device__ static inline double ld(const T* p, long i) { return Ld<T>::getd(p, i); }
  __device__ static inline double mul(double a, double b) { return __dmul_rn(a, b); }
  __device__ static inline double add(double a, double b) { return __dadd_rn(a, b); }
};

template <typename T, typename O>
__global__ void luma_pair_kernel(const T* __restrict__ xs, const T* __restrict__ ys,
                                 O* __restrict__ xd, O* __restrict__ yd,
                                 int Hc, int Wc, long sN, long sC, long sH,
                                 O cr, O cg, O cb, O off, int has_off) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (col >= Wc) return;
  const int row = blockIdx.y;
  const int n = blockIdx.z;
  const long i = static_cast<long>(n) * sN + static_cast<long>(row) * sH + col;
  const long o = (static_cast<long>(n) * Hc + row) * Wc + col;
  using Op = LumaOp<O>;
  #pragma unroll
  for (int which = 0; which < 2; ++which) {
    const T* s = which ? ys : xs;
    O v = Op::add(Op::add(Op::mul(cr, Op::ld(s, i)), Op::mul(cg, Op::ld(s, i + sC))),
                  Op::mul(cb, Op::ld(s, i + 2 * sC)));
    if (has_off) v = Op::add(v, off);
    (which ? yd : xd)[o] = v;
  }
}

// Luma and the pixel reduction in one pass: Y-PSNR / Y-MSE / Y-L1 straight
// off the cropped RGB view, with no luma plane in memory at all. Each luma
// value is luma_pair_kernel's (same rounding sequence) and each term is
// pixel_kernel's on it, so the result matches luma-then-reduce up to the
// order the float-float accumulator folds the terms in. Blocks walk whole
// rows (block b takes rows b, b + bpi, ...), so there is no per-pixel index
// division.
template <typename T, int OP>
__global__ void luma_pixel_kernel(const T* __restrict__ xs, const T* __restrict__ ys,
                                  double* __restrict__ partial, int Hc, int Wc,
                                  long sN, long sC, long sH, float cr, float cg,
                                  float cb, float off, int has_off, float param,
                                  int blocks_per_image, int img0) {
  __shared__ double warp_sums[32];
  const int img = img0 + static_cast<int>(blockIdx.y);
  using Op = LumaOp<float>;
  float thi = 0.0f, tlo = 0.0f;
  for (int row = blockIdx.x; row < Hc; row += blocks_per_image) {
    const long rbase = static_cast<long>(img) * sN + static_cast<long>(row) * sH;
    for (int col = threadIdx.x; col < Wc; col += blockDim.x) {
      const long i = rbase + col;
      float lx = Op::add(Op::add(Op::mul(cr, Ld<T>::get(xs, i)),
                                 Op::mul(cg, Ld<T>::get(xs, i + sC))),
                         Op::mul(cb, Ld<T>::get(xs, i + 2 * sC)));
      float ly = Op::add(Op::add(Op::mul(cr, Ld<T>::get(ys, i)),
                                 Op::mul(cg, Ld<T>::get(ys, i + sC))),
                         Op::mul(cb, Ld<T>::get(ys, i + 2 * sC)));
      if (has_off) {
        lx = Op::add(lx, off);
        ly = Op::add(ly, off);
      }
      two_sum_acc(thi, tlo, pix_term<OP, float>(lx - ly, param));
    }
  }
  const double s = block_reduce_sum(two_sum_value(thi, tlo), warp_sums);
  if (threadIdx.x == 0) partial[static_cast<long>(img) * blocks_per_image + blockIdx.x] = s;
}

}  // namespace fa

// --------------------------------------------------------------------------
// C ABI
// --------------------------------------------------------------------------

using namespace fa;

extern "C" {

FA_API int fa_cuda_abi_version(void) { return FA_ABI_VERSION; }

FA_API const char* fa_cuda_error_string(int code) {
  if (code < 0) return cudaGetErrorString(static_cast<cudaError_t>(-code));
  switch (code) {
    case FA_OK: return "ok";
    case FA_E_DTYPE: return "unsupported dtype";
    case FA_E_SHAPE: return "unsupported shape";
    case FA_E_WINDOW: return "unsupported window size";
    case FA_E_OP: return "unknown pixel op";
    case FA_E_ARG: return "invalid argument";
    case FA_E_NOCUDA: return "no CUDA device";
    default: return "internal error";
  }
}

FA_API int fa_cuda_device_count(int* out_count) {
  int n = 0;
  const cudaError_t e = cudaGetDeviceCount(&n);
  if (e != cudaSuccess) {
    if (out_count) *out_count = 0;
    return -static_cast<int>(e);
  }
  if (out_count) *out_count = n;
  return FA_OK;
}

FA_API int fa_cuda_pixel_workspace(int64_t n_images, int64_t n_per_image,
                                   int device, int* out_bpi) {
  if (!out_bpi) return FA_E_ARG;
  if (n_images <= 0 || n_per_image <= 0) return FA_E_SHAPE;
  const int threads = 256;
  int bpi = static_cast<int>(std::min<int64_t>(
      (n_per_image + threads - 1) / threads,
      std::max<int64_t>(1, sm_count(device) * 8 / n_images + 1)));
  if (bpi < 1) bpi = 1;
  *out_bpi = bpi;
  return FA_OK;
}

FA_API int fa_cuda_pixel_reduce(const void* a, const void* b, int dtype,
                                int64_t n_images, int64_t n_per_image,
                                int op, double param, double psnr_bias,
                                double* partial, int bpi,
                                double* out_per_image, double* out_total,
                                double* out_psnr_per_image,
                                double* out_psnr_total,
                                int device, void* stream) {
  if (!a || !b || !partial) return FA_E_ARG;
  if (op < 0 || op > 3) return FA_E_OP;
  if (n_images <= 0 || n_per_image <= 0 || bpi <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  const int threads = 256;
  // gridDim.y is capped at 65535: images go in chunks of at most that many.
  constexpr int64_t kMaxGridY = 65535;
  if (n_images > INT32_MAX) return FA_E_SHAPE;
  const float p = static_cast<float>(param);

#define FA_PIX(SC, OP)                                                         \
  for (int64_t i0 = 0; i0 < n_images; i0 += kMaxGridY) {                       \
    dim3 grid(bpi, static_cast<unsigned>(std::min(kMaxGridY, n_images - i0))); \
    pixel_kernel<SC, OP><<<grid, threads, 0, st>>>(                            \
        static_cast<const SC*>(a), static_cast<const SC*>(b), partial,         \
        n_per_image, param, bpi, static_cast<int>(i0));                        \
  }
#define FA_PIX_DISPATCH(LAUNCH)                                                \
  switch (op) {                                                                \
    case FA_OP_MSE:   LAUNCH(FA_OP_MSE);   break;                              \
    case FA_OP_L1:    LAUNCH(FA_OP_L1);    break;                              \
    case FA_OP_CHARB: LAUNCH(FA_OP_CHARB); break;                              \
    default:          LAUNCH(FA_OP_HUBER); break;                              \
  }

  bool done = false;
  // 16-byte loads need 16-byte addresses, and a contiguous tensor does not
  // promise one: a slice of a bigger tensor starts wherever its storage offset
  // puts it. A misaligned load faults, and the fault poisons the CUDA context --
  // the try/except fallback in backend.py cannot rescue the process. So start
  // from the boundary below, which works if both inputs are off by the same.
#define FA_PIX_VEC(OP)                                                         \
  for (int64_t i0 = 0; i0 < n_images; i0 += kMaxGridY) {                       \
    dim3 grid(blocks, static_cast<unsigned>(std::min(kMaxGridY, n_images - i0))); \
    pixel_kernel_vec<SCV, OP><<<grid, threads, 0, st>>>(                       \
        static_cast<const SCV*>(a) - first, static_cast<const SCV*>(b) - first, \
        partial, first, n_per_image, p, blocks, static_cast<int>(i0));         \
  }
  int blocks = bpi;
  const int size = dtype == FA_U8 ? 1 : dtype == FA_F32 ? 4 : 2;
  const uintptr_t off = reinterpret_cast<uintptr_t>(a) % 16;
  if (dtype != FA_F64 && off == reinterpret_cast<uintptr_t>(b) % 16 && off % size == 0) {
    const int first = static_cast<int>(off) / size;
    // Two blocks per SM fill it, and two loads per thread pay for a block.
    const int64_t fill = std::max<int64_t>(1, 2 * sm_count(device) / n_images);
    const int64_t work = n_per_image * size / (2 * 16 * threads) + 1;
    blocks = static_cast<int>(std::min<int64_t>(bpi, std::min(fill, work)));
    switch (dtype) {
      case FA_U8:  { using SCV = unsigned char; FA_PIX_DISPATCH(FA_PIX_VEC); break; }
      case FA_F16: { using SCV = half_t;        FA_PIX_DISPATCH(FA_PIX_VEC); break; }
      case FA_BF16:{ using SCV = bf16_t;        FA_PIX_DISPATCH(FA_PIX_VEC); break; }
      default:     { using SCV = float;         FA_PIX_DISPATCH(FA_PIX_VEC); break; }
    }
    FA_LAUNCH_CHECK();
    done = true;
  }
#undef FA_PIX_VEC

// Hoisted out of the dispatch macro below: a preprocessor directive may not
// appear inside a macro's argument list.
#define FA_PIX_SC(OP) FA_PIX(scalar_t, OP)

  if (!done) {
    FA_DISPATCH(dtype, {
      FA_PIX_DISPATCH(FA_PIX_SC);
    })
    FA_LAUNCH_CHECK();
  }

#undef FA_PIX_SC
#undef FA_PIX_DISPATCH
#undef FA_PIX

  return finalize(partial, static_cast<int>(n_images), blocks,
                  static_cast<double>(n_per_image),
                  static_cast<double>(n_images) * static_cast<double>(n_per_image),
                  psnr_bias, out_per_image, out_total, out_psnr_per_image,
                  out_psnr_total, st);
}

// Gradient of a pixel-loss reduction (ABI 2). g: one float64 (per_image == 0)
// or n_images of them, on the device. da / db may each be null.
FA_API int fa_cuda_pixel_backward(const void* a, const void* b, int dtype,
                                  int64_t n_images, int64_t n_per_image,
                                  int op, double param, const double* g,
                                  int per_image, void* da, void* db,
                                  int device, void* stream) {
  if (!a || !b || !g) return FA_E_ARG;
  if (!da && !db) return FA_E_ARG;
  if (op < 0 || op > 3) return FA_E_OP;
  if (n_images <= 0 || n_per_image <= 0) return FA_E_SHAPE;
  if (dtype == FA_U8) return FA_E_DTYPE;   // integers have no gradient
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const long total = static_cast<long>(n_images) * n_per_image;
  const double count = per_image ? static_cast<double>(n_per_image)
                                 : static_cast<double>(total);
  const int threads = 256;
  const int blocks = static_cast<int>(
      std::min<long>((total + threads - 1) / threads, static_cast<long>(sm_count(device)) * 16));
#define FA_PBWD(SC, OP)                                                        \
  pixel_bwd_kernel<SC, OP><<<blocks, threads, 0, st>>>(                        \
      static_cast<const SC*>(a), static_cast<const SC*>(b), g, per_image,      \
      n_per_image, total, count, param, static_cast<SC*>(da),                  \
      static_cast<SC*>(db))
#define FA_PBWD_OPS(SC)                                                        \
  switch (op) {                                                                \
    case FA_OP_MSE:   FA_PBWD(SC, FA_OP_MSE);   break;                         \
    case FA_OP_L1:    FA_PBWD(SC, FA_OP_L1);    break;                         \
    case FA_OP_CHARB: FA_PBWD(SC, FA_OP_CHARB); break;                         \
    default:          FA_PBWD(SC, FA_OP_HUBER); break;                         \
  }
  switch (dtype) {
    case FA_F16:  FA_PBWD_OPS(half_t); break;
    case FA_BF16: FA_PBWD_OPS(bf16_t); break;
    case FA_F32:  FA_PBWD_OPS(float);  break;
    case FA_F64:  FA_PBWD_OPS(double); break;
    default: return FA_E_DTYPE;
  }
#undef FA_PBWD_OPS
#undef FA_PBWD
  FA_LAUNCH_CHECK();
  return FA_OK;
}

FA_API int fa_cuda_ssim_workspace(int H, int W, int K, int* out_bpp) {
  if (!out_bpp) return FA_E_ARG;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  const int Hout = H - K + 1, Wout = W - K + 1;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  *out_bpp = fwd_max_bpp(H, W, K);
  return FA_OK;
}

FA_API int fa_cuda_ssim(const void* x, const void* y, int dtype,
                        int N, int C, int H, int W,
                        const float* win, int K,
                        double shift, double C1, double C2,
                        float* map_out,
                        double* partial, int bpp,
                        double* out_per_image, double* out_total,
                        int device, void* stream) {
  if (!x || !y || !win || !partial) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  const int Hout = H - K + 1, Wout = W - K + 1;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  const int planes = N * C;
  FwdLevel lv{x, y, H, W};
  fwd_grid(&lv, 1, K, planes, sm_count(device));
  const int used = lv.gx * lv.gy;
  if (bpp < used) return FA_E_ARG;

  int rc = FA_OK;
  FA_DISPATCH(dtype, {
    const float sh = fwd_shift(dtype, shift);
    rc = map_out ? fwd_launch<scalar_t, FWD_MAP, 1>(K, &lv, 1, planes, win, sh, C1, C2,
                                                    partial, nullptr, map_out, nullptr,
                                                    nullptr, st)
                 : fwd_launch<scalar_t, FWD_SUM, 1>(K, &lv, 1, planes, win, sh, C1, C2,
                                                    partial, nullptr, nullptr, nullptr,
                                                    nullptr, st);
  })
  if (rc != FA_OK || (!out_per_image && !out_total)) return rc;

  // Each image owns C consecutive plane-rows of `partial`, so one image's
  // contribution is a contiguous span -- exactly what finalize() reduces.
  const double npix = static_cast<double>(Hout) * Wout;
  return finalize(partial, N, C * used, npix * C,
                  npix * C * static_cast<double>(N), PSNR_NONE, out_per_image,
                  out_total, nullptr, nullptr, st);
}

// --------------------------------------------------------------------------
// MS-SSIM's per-scale primitive
//
// One pass produces the plane means of *both* the SSIM map and its
// contrast-structure factor. MS-SSIM wants cs at every scale and the full SSIM
// only at the coarsest, and both fall out of the same four moments, so running
// the tile kernel twice would be pure waste: the second run would re-read both
// input planes to recompute numbers it already had in registers.
// --------------------------------------------------------------------------

FA_API int fa_cuda_ssim_cs(const void* x, const void* y, int dtype,
                           int N, int C, int H, int W,
                           const float* win, int K,
                           double shift, double C1, double C2,
                           double* partial, double* partial_cs, int bpp,
                           double* out_s, double* out_cs,
                           int device, void* stream) {
  if (!x || !y || !win || !partial || !partial_cs || !out_s || !out_cs)
    return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  const int Hout = H - K + 1, Wout = W - K + 1;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  const int planes = N * C;
  FwdLevel lv{x, y, H, W};
  fwd_grid(&lv, 1, K, planes, sm_count(device));
  const int used = lv.gx * lv.gy;
  if (bpp < used) return FA_E_ARG;
  int rc = FA_OK;
  FA_DISPATCH(dtype, {
    rc = fwd_launch<scalar_t, FWD_BOTH, 1>(K, &lv, 1, planes, win, fwd_shift(dtype, shift),
                                           C1, C2, partial, partial_cs, nullptr, nullptr,
                                           nullptr, st);
  })
  if (rc != FA_OK) return rc;
  finalize_planes2_kernel<<<planes, 256, 0, st>>>(
      partial, partial_cs, used, static_cast<double>(Hout) * Wout, out_s, out_cs);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

// --------------------------------------------------------------------------
// MS-SSIM, whole pyramid in one call
//
// Level 0 is scored and pooled by the same launch, since that kernel already
// holds every sample. The coarse levels are pooled by one small launch and
// scored side by side by another -- a level of 270x480 cannot fill the GPU on
// its own -- or in two groups, see ms_levels. Two more launches reduce and
// combine.
// --------------------------------------------------------------------------

FA_API int fa_cuda_ms_ssim_workspace(int dtype, int H, int W, int K, int C_planes,
                                     int n_scales, int64_t* out_pyr_elems,
                                     int* out_max_bpp) {
  if (!out_pyr_elems || !out_max_bpp) return FA_E_ARG;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  if (n_scales < 1 || n_scales > MS_MAX_SCALES || C_planes <= 0) return FA_E_ARG;
  MsLevel lv[MS_MAX_SCALES];
  long pf = 0;
  int mb = 0;
  const int rc = ms_levels(dtype, H, W, K, n_scales, C_planes, lv, &pf, &mb);
  if (rc != FA_OK) return rc;
  *out_pyr_elems = pf;
  *out_max_bpp = mb;
  return FA_OK;
}

FA_API int fa_cuda_ms_ssim(const void* x, const void* y, int dtype,
                           int N, int C, int H, int W,
                           const float* win, int K,
                           double shift, double C1, double C2,
                           int n_scales, const double* weights,
                           float* pyr, double* partial, double* partial_cs,
                           int max_bpp, double* s_all, double* cs_all,
                           double* out_per_image, double* out_total,
                           int device, void* stream) {
  (void)partial_cs;
  if (!x || !y || !win || !weights || !partial || !s_all || !cs_all) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  if (n_scales < 1 || n_scales > MS_MAX_SCALES) return FA_E_ARG;
  const int planes = N * C;
  MsLevel lv[MS_MAX_SCALES];
  long pf = 0;
  int mb = 0;
  const int rc = ms_levels(dtype, H, W, K, n_scales, planes, lv, &pf, &mb);
  if (rc != FA_OK) return rc;
  if (mb > max_bpp || (pf > 0 && !pyr)) return FA_E_ARG;
  const bool fixed = dtype == FA_U8;
  if (fixed && n_scales > 5) return FA_E_ARG;   // 4^5 bytes overflow uint16
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int nsm = sm_count(device);
  const float sh = fwd_shift(dtype, shift);
  const size_t es = fixed ? sizeof(unsigned short) : sizeof(float);
  char* pb = reinterpret_cast<char*>(pyr);

  FwdLevel fl[MS_MAX_SCALES] = {};
  for (int i = 0; i < n_scales; ++i) {
    fl[i].H = lv[i].H;
    fl[i].W = lv[i].W;
    fl[i].mul = fixed ? std::ldexp(1.0f, -2 * i) : 1.0f;
    fl[i].lum = i == n_scales - 1;
    fl[i].x = i ? pb + lv[i].off * es : x;
    fl[i].y = i ? pb + (lv[i].off + static_cast<long>(planes) * lv[i].H * lv[i].W) * es : y;
  }

  fwd_grid(fl, 1, K, planes, nsm);
  int r = FA_OK;
  FA_DISPATCH(dtype, {
    r = n_scales == 1
            ? fwd_launch<scalar_t, FWD_SUM, 1>(K, fl, 1, planes, win, sh, C1, C2, partial,
                                               nullptr, nullptr, nullptr, nullptr, st)
            : fwd_launch<scalar_t, FWD_CS, 1>(K, fl, 1, planes, win, sh, C1, C2, partial,
                                              nullptr, nullptr, const_cast<void*>(fl[1].x),
                                              const_cast<void*>(fl[1].y), st);
  })
  if (r != FA_OK) return r;
  int used = fl[0].gx * fl[0].gy * planes;

  for (int g = 1, end; g < n_scales; g = end) {   // levels [g, end) go together
    end = g == 1 && n_scales > 3 && lv[3].off == 0 ? 3 : n_scales;
    for (int i = std::max(1, g - 1); i + 1 < end; i += 3) {
      PyrArgs p{};
      p.src = fl[i].x;
      p.H = fl[i].H;
      p.W = fl[i].W;
      p.levels = std::min(3, end - 1 - i);
      for (int k = 0; k < p.levels; ++k) p.dst[k] = const_cast<void*>(fl[i + 1 + k].x);
      p.RH = (p.H / 2 + 3) / 4;
      p.RW = (p.W / 2 + 3) / 4;
      p.total = 2L * planes * p.RH * p.RW;
      const int blocks = static_cast<int>((p.total + 255) / 256);
      if (fixed) pyr_kernel<unsigned short><<<blocks, 256, 0, st>>>(p);
      else       pyr_kernel<float><<<blocks, 256, 0, st>>>(p);
      FA_LAUNCH_CHECK();
    }
    fwd_grid(fl + g, end - g, K, planes, nsm);
    constexpr int NL = MS_MAX_SCALES - 1;
    r = fixed ? fwd_launch<unsigned short, FWD_PYR, NL>(K, fl + g, end - g, planes, win, sh,
                                                        C1, C2, partial + used, nullptr,
                                                        nullptr, nullptr, nullptr, st)
              : fwd_launch<float, FWD_PYR, NL>(K, fl + g, end - g, planes, win, sh, C1, C2,
                                               partial + used, nullptr, nullptr, nullptr,
                                               nullptr, st);
    if (r != FA_OK) return r;
    const int from = used;
    for (int i = g; i < end; ++i) {
      used += fl[i].gx * fl[i].gy * planes;
      fl[i].first += from;
    }
  }

  MsSums ms{};
  ms.partial = partial;
  ms.s_all = s_all;
  ms.cs_all = cs_all;
  ms.n = n_scales;
  for (int i = 0; i < n_scales; ++i) {
    ms.lv[i].first = fl[i].first;
    ms.lv[i].bpp = fl[i].gx * fl[i].gy;
    ms.lv[i].npix = static_cast<double>(fl[i].H - K + 1) * (fl[i].W - K + 1);
  }
  ms_sums_kernel<<<dim3(planes, n_scales), 128, 0, st>>>(ms);
  FA_LAUNCH_CHECK();
  if (out_per_image || out_total) {
    ms_combine_kernel<<<1, 256, 0, st>>>(s_all, cs_all, weights, n_scales, N, C,
                                         out_per_image, out_total);
    FA_LAUNCH_CHECK();
  }
  return FA_OK;
}

// --------------------------------------------------------------------------
// Backward
//
// Two passes. The first recomputes the local moments (the same tile kernel as
// the forward, in MODE_PREP) and emits three coefficient maps; the second
// scatters them back through the Gaussian and combines with x and y.
//
// dL_dmap may be null, in which case every map position gets the same upstream
// gradient read off `grad_scalar` -- the mean-reduction case, where
// materialising a constant HoutxWout tensor just to read it back would be pure
// bandwidth, and where pulling the scalar to the host would sync the stream
// once per training step.
// --------------------------------------------------------------------------

// The differentiable kernels take the floating dtypes autograd can hand them
// (half, bfloat16, float32): the moments are formed in float32 either way, so
// a half input is read as-is instead of being cast to a float32 copy first,
// and its gradient is written straight back in half.
#define FA_DISPATCH_GRAD(CODE, ...)                                            \
  switch (CODE) {                                                              \
    case FA_F16:  { using scalar_t = half_t; __VA_ARGS__ } break;              \
    case FA_BF16: { using scalar_t = bf16_t; __VA_ARGS__ } break;              \
    case FA_F32:  { using scalar_t = float;  __VA_ARGS__ } break;              \
    default: return FA_E_DTYPE;                                                \
  }

FA_API int fa_cuda_ssim_backward(const void* x, const void* y, int dtype,
                                 const float* dL_dmap,
                                 const float* grad_scalar,
                                 const float* win, int K,
                                 int N, int C, int H, int W,
                                 double shift, double C1, double C2,
                                 float* aux, void* dx, void* dy,
                                 int device, void* stream) {
  if (!x || !y || !win || !aux) return FA_E_ARG;
  if (!dx && !dy) return FA_E_ARG;
  if (!dL_dmap && !grad_scalar) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  const int Hout = H - K + 1, Wout = W - K + 1;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  const int planes = N * C;
  const float grad_norm =
      dL_dmap ? 0.0f
              : 1.0f / static_cast<float>(static_cast<double>(Hout) * Wout * planes);

  // b, c, t_x [, t_y] laid out as one allocation of contiguous planes
  const long aux_stride = static_cast<long>(planes) * Hout * Wout;
  float* ab = aux;
  float* ac = ab + aux_stride;
  float* atx = ac + aux_stride;
  float* aty = dy ? atx + aux_stride : nullptr;

  {
    const int th = ssim_tile_h(Hout, Wout, K);
    const int gx = (Wout + SCOL - 1) / SCOL;
    const int gy = (Hout + th - 1) / th;
    dim3 block(SCOL);
    dim3 grid(gx, gy, planes);
#define FA_PREP(KW)                                                            \
  ssim_fused_kernel<scalar_t, MODE_PREP, KW><<<grid, block, 0, st>>>(          \
      static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),        \
      dL_dmap, grad_scalar, grad_norm, ab, ac, atx, aty,                       \
      H, W, Hout, Wout, (float)shift, (float)C1, (float)C2, win,               \
      nullptr, nullptr, th)
    FA_DISPATCH_GRAD(dtype, {
      switch (K) {
        case 11: FA_PREP(11); break;
        case 9:  FA_PREP(9);  break;
        case 7:  FA_PREP(7);  break;
        case 5:  FA_PREP(5);  break;
        case 3:  FA_PREP(3);  break;
        default: return FA_E_WINDOW;
      }
      FA_LAUNCH_CHECK();
      return ssim_bwd_scatter(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),
          ab, ac, atx, aty, win, H, W, Hout, Wout, K, planes, shift,
          static_cast<scalar_t*>(dx), static_cast<scalar_t*>(dy), st);
    })
#undef FA_PREP
  }
  return FA_E_INTERNAL;   // unreachable: every dispatch arm returns
}

// --------------------------------------------------------------------------
// MS-SSIM backward
//
// Identical machinery, different upstream: the weighted product over scales
// differentiates to one gradient for each plane's mean SSIM and one for its
// mean cs, both scalars living on the device. Passing them as pointers rather
// than as launch parameters is what keeps a training step free of
// device->host syncs.
// --------------------------------------------------------------------------

FA_API int fa_cuda_ssim_cs_backward(const void* x, const void* y, int dtype,
                                    const float* gs, const float* gcs,
                                    const float* win, int K,
                                    int N, int C, int H, int W,
                                    double shift, double C1, double C2,
                                    float* aux, void* dx, void* dy,
                                    const float* up_dx, const float* up_dy,
                                    int device, void* stream) {
  if (!x || !y || !gs || !gcs || !win || !aux) return FA_E_ARG;
  if (!dx && !dy) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if ((up_dx && !dx) || (up_dy && !dy)) return FA_E_ARG;
  if (K < 3 || K > MAX_WIN) return FA_E_WINDOW;
  const int Hout = H - K + 1, Wout = W - K + 1;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  const int planes = N * C;
  const long aux_stride = static_cast<long>(planes) * Hout * Wout;
  float* ab = aux;
  float* ac = ab + aux_stride;
  float* atx = ac + aux_stride;
  float* aty = dy ? atx + aux_stride : nullptr;
  const float grad_norm =
      1.0f / static_cast<float>(static_cast<double>(Hout) * Wout);

  {
    const int th = ssim_tile_h(Hout, Wout, K);
    const int gx = (Wout + SCOL - 1) / SCOL;
    const int gy = (Hout + th - 1) / th;
    dim3 block(SCOL);
    dim3 grid(gx, gy, planes);
#define FA_PREP_CS(KW)                                                         \
  ssim_fused_kernel<scalar_t, MODE_PREP_CS, KW><<<grid, block, 0, st>>>(       \
      static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),        \
      nullptr, nullptr, grad_norm, ab, ac, atx, aty,                           \
      H, W, Hout, Wout, (float)shift, (float)C1, (float)C2, win,               \
      gs, gcs, th)
    FA_DISPATCH_GRAD(dtype, {
      switch (K) {
        case 11: FA_PREP_CS(11); break;
        case 9:  FA_PREP_CS(9);  break;
        case 7:  FA_PREP_CS(7);  break;
        case 5:  FA_PREP_CS(5);  break;
        case 3:  FA_PREP_CS(3);  break;
        default: return FA_E_WINDOW;
      }
      FA_LAUNCH_CHECK();
      return ssim_bwd_scatter(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),
          ab, ac, atx, aty, win, H, W, Hout, Wout, K, planes, shift,
          static_cast<scalar_t*>(dx), static_cast<scalar_t*>(dy), st,
          up_dx, up_dy, H / 2, W / 2);
    })
#undef FA_PREP_CS
  }
  return FA_E_INTERNAL;   // unreachable: every dispatch arm returns
}

// d(per-image mean GMS)/d(x, y) (ABI 3: half / bfloat16 / float32 input, the
// gradients written in the same dtype). g: N float64 upstream gradients on the
// device. dx / dy may each be null (not both).
FA_API int fa_cuda_gms_backward(const void* x, const void* y, int dtype,
                                const double* g, int N, int C, int H, int W,
                                double Tc, double eps, int downsample,
                                void* dx, void* dy, int device, void* stream) {
  if (!x || !y || !g) return FA_E_ARG;
  if (!dx && !dy) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  const int Hd = downsample ? H / 2 : H;
  const int Wd = downsample ? W / 2 : W;
  const int Hout = Hd - 2, Wout = Wd - 2;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const double npix = static_cast<double>(Hout) * Wout * C;
  dim3 block(GB_T, GB_BY);
  dim3 grid((Wd + GB_T - 1) / GB_T, (Hd + GB_T - 1) / GB_T, N * C);
#define FA_GMSB(DOWN, DY)                                                      \
  gms_bwd_kernel<scalar_t, DOWN, DY><<<grid, block, 0, st>>>(                  \
      static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), g,    \
      npix, C, H, W, Hd, Wd, Hout, Wout, (float)Tc, (float)eps,                \
      static_cast<scalar_t*>(dx), static_cast<scalar_t*>(dy))
  FA_DISPATCH_GRAD(dtype, {
    if (downsample) {
      if (dy) { FA_GMSB(true, true); } else { FA_GMSB(true, false); }
    } else {
      if (dy) { FA_GMSB(false, true); } else { FA_GMSB(false, false); }
    }
  })
#undef FA_GMSB
  FA_LAUNCH_CHECK();
  return FA_OK;
}

FA_API int fa_cuda_luma_pair(const void* x, const void* y, int dtype,
                             int N, int Hc, int Wc,
                             int64_t sN, int64_t sC, int64_t sH,
                             double cr, double cg, double cb, double off,
                             int out_dtype, void* out_x, void* out_y,
                             int device, void* stream) {
  if (!x || !y || !out_x || !out_y) return FA_E_ARG;
  if (N <= 0 || Hc <= 0 || Wc <= 0) return FA_E_SHAPE;
  if (N > 65535 || Hc > 65535) return FA_E_SHAPE;   // gridDim.y / .z
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  constexpr int TB = 256;
  dim3 grid((Wc + TB - 1) / TB, Hc, N);
  const int has_off = off != 0.0;
  if (out_dtype == FA_F32) {
    FA_DISPATCH(dtype, {
      luma_pair_kernel<scalar_t, float><<<grid, TB, 0, st>>>(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),
          static_cast<float*>(out_x), static_cast<float*>(out_y), Hc, Wc,
          static_cast<long>(sN), static_cast<long>(sC), static_cast<long>(sH),
          (float)cr, (float)cg, (float)cb, (float)off, has_off);
    })
  } else if (out_dtype == FA_F64) {
    FA_DISPATCH(dtype, {
      luma_pair_kernel<scalar_t, double><<<grid, TB, 0, st>>>(
          static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),
          static_cast<double*>(out_x), static_cast<double*>(out_y), Hc, Wc,
          static_cast<long>(sN), static_cast<long>(sC), static_cast<long>(sH),
          cr, cg, cb, off, has_off);
    })
  } else {
    return FA_E_DTYPE;
  }
  FA_LAUNCH_CHECK();
  return FA_OK;
}

FA_API int fa_cuda_luma_pixel_reduce(const void* x, const void* y, int dtype,
                                     int N, int Hc, int Wc,
                                     int64_t sN, int64_t sC, int64_t sH,
                                     double cr, double cg, double cb, double off,
                                     int op, double param, double psnr_bias,
                                     double* partial, int bpi,
                                     double* out_per_image, double* out_total,
                                     double* out_psnr_per_image,
                                     double* out_psnr_total,
                                     int device, void* stream) {
  if (!x || !y || !partial) return FA_E_ARG;
  if (op < 0 || op > 3) return FA_E_OP;
  if (N <= 0 || Hc <= 0 || Wc <= 0 || bpi <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  constexpr int64_t kMaxGridY = 65535;
  const int has_off = off != 0.0;
#define FA_LPIX(OP)                                                            \
  for (int64_t i0 = 0; i0 < N; i0 += kMaxGridY) {                              \
    dim3 grid(bpi, static_cast<unsigned>(std::min<int64_t>(kMaxGridY, N - i0)));\
    luma_pixel_kernel<scalar_t, OP><<<grid, 256, 0, st>>>(                     \
        static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y),      \
        partial, Hc, Wc, static_cast<long>(sN), static_cast<long>(sC),         \
        static_cast<long>(sH), (float)cr, (float)cg, (float)cb, (float)off,    \
        has_off, (float)param, bpi, static_cast<int>(i0));                     \
  }
  FA_DISPATCH(dtype, {
    switch (op) {
      case FA_OP_MSE:   FA_LPIX(FA_OP_MSE);   break;
      case FA_OP_L1:    FA_LPIX(FA_OP_L1);    break;
      case FA_OP_CHARB: FA_LPIX(FA_OP_CHARB); break;
      default:          FA_LPIX(FA_OP_HUBER); break;
    }
  })
#undef FA_LPIX
  FA_LAUNCH_CHECK();
  const double per = static_cast<double>(Hc) * Wc;
  return finalize(partial, N, bpi, per, per * N, psnr_bias, out_per_image,
                  out_total, out_psnr_per_image, out_psnr_total, st);
}

FA_API int fa_cuda_pool2_pair(const void* x, const void* y, int dtype,
                              int planes, int H, int W, float* out_x,
                              float* out_y, int device, void* stream) {
  if (!x || !y || !out_x || !out_y) return FA_E_ARG;
  if (planes <= 0 || H < 2 || W < 2) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  return pool2_launch(x, y, dtype, planes, H, W, out_x, out_y,
                      sm_count(device), static_cast<cudaStream_t>(stream));
}

FA_API int fa_cuda_blur_same(const float* src, float* dst, int planes, int H,
                             int W, const float* taps, int K, int device,
                             void* stream) {
  if (!src || !dst || !taps) return FA_E_ARG;
  if (planes <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  if (planes > 65535) return FA_E_SHAPE;   // gridDim.z
  if (K != 11) return FA_E_WINDOW;          // SSIMULACRA 2's sigma = 1.5
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);
  const int th = ssim_tile_h(H, W, K);
  dim3 grid((W + SCOL - 1) / SCOL, (H + th - 1) / th, planes);
  blur_same_kernel<11><<<grid, SCOL, 0, st>>>(src, dst, taps, H, W, th);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

FA_API int fa_cuda_gmsd_workspace(int H, int W, int downsample, int* out_bpp) {
  if (!out_bpp) return FA_E_ARG;
  const int Hd = downsample ? H / 2 : H;
  const int Wd = downsample ? W / 2 : W;
  const int Hout = Hd - 2, Wout = Wd - 2;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  *out_bpp = ((Wout + GCOL - 1) / GCOL) * gmsd_max_gy(Hout);
  return FA_OK;
}

FA_API int fa_cuda_gmsd(const void* x, const void* y, int dtype,
                        int N, int C, int H, int W,
                        double Tc, double eps, int downsample,
                        double* psum, double* psumsq, int bpp,
                        double* out_mean, double* out_std,
                        int device, void* stream) {
  if (!x || !y || !psum || !psumsq || !out_mean || !out_std) return FA_E_ARG;
  if (N <= 0 || C <= 0 || H <= 0 || W <= 0) return FA_E_SHAPE;
  const int Hd = downsample ? H / 2 : H;
  const int Wd = downsample ? W / 2 : W;
  const int Hout = Hd - 2, Wout = Wd - 2;
  if (Hout <= 0 || Wout <= 0) return FA_E_SHAPE;
  FA_DEVICE_SCOPE(device);
  cudaStream_t st = static_cast<cudaStream_t>(stream);

  const int planes = N * C;
  const int gx = (Wout + GCOL - 1) / GCOL;
  const int gy = gmsd_gy(Hout, gx, planes, sm_count(device));
  if (bpp < gx * gy) return FA_E_ARG;
  // see the kernel: everything in units of T, when T is a sane number
  const bool scale = Tc >= 1e-12 && Tc <= 1e30;
  const double t = scale ? Tc : 1.0, u = downsample ? 1.0 / 12.0 : 1.0 / 3.0;
  const GmsdConst k{static_cast<float>(u / std::sqrt(t)), static_cast<float>(u * u / t),
                    static_cast<float>(eps / t), scale ? 1.0f : static_cast<float>(Tc)};
  const GmsdConst plain{static_cast<float>(u), static_cast<float>(u * u),
                        static_cast<float>(eps), static_cast<float>(Tc)};

  FA_DISPATCH(dtype, {
    const scalar_t* xs = static_cast<const scalar_t*>(x);
    const scalar_t* ys = static_cast<const scalar_t*>(y);
    const int n = downsample ? 4 : 2;   // samples per load
    const bool wide = W % n == 0 && reinterpret_cast<uintptr_t>(x) % (n * sizeof(scalar_t)) == 0 &&
                      reinterpret_cast<uintptr_t>(y) % (n * sizeof(scalar_t)) == 0;
    if (downsample) {
      gmsd_kernel<scalar_t, true><<<gx * gy * planes, GTHR, 0, st>>>(
          xs, ys, psum, psumsq, H, W, Hd, Wd, k, plain, gx, gy, wide);
    } else {
      gmsd_kernel<scalar_t, false><<<gx * gy * planes, GTHR, 0, st>>>(
          xs, ys, psum, psumsq, H, W, Hd, Wd, k, plain, gx, gy, wide);
    }
  })
  FA_LAUNCH_CHECK();

  gmsd_finalize_kernel<<<N, 256, 0, st>>>(
      psum, psumsq, C * (gx * gy), static_cast<double>(Hout) * Wout * C, out_mean,
      out_std);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
