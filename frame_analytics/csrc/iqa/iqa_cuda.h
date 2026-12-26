// CUDA building blocks for the image-metric kernels.
//
// Everything is `static`: each metric is its own translation unit and its own
// CUDA module, so nothing here is shared between them at link time.
//
// Compiled without fast-math (IEEE division and square root, no FTZ) but with
// FMA contraction on: `a*b - c*d` may round its two products differently, so
// where identical images must score exactly, send both through the same code
// or build the expression from a - b.
//
// float64 runs at 1/64 rate on consumer GPUs: accumulate per thread with
// two_sum (float-float), widen once, and let block_sum add the doubles.

#ifndef FRAME_ANALYTICS_IQA_CUDA_H
#define FRAME_ANALYTICS_IQA_CUDA_H

#include "iqa_abi.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace fa {
namespace iqa {

// --------------------------------------------------------------------------
// input
// --------------------------------------------------------------------------

struct half_t { unsigned short bits; };
struct bf16_t { unsigned short bits; };

template <typename T>
__device__ __forceinline__ float ld(const T* p, int64_t i) { return static_cast<float>(p[i]); }
template <>
__device__ __forceinline__ float ld<half_t>(const half_t* p, int64_t i) {
  return __half2float(*reinterpret_cast<const __half*>(p + i));
}
template <>
__device__ __forceinline__ float ld<bf16_t>(const bf16_t* p, int64_t i) {
  return __int_as_float(static_cast<int>(static_cast<unsigned int>(p[i].bits) << 16));
}

// An (N, C, H, W) input pair; the strides let a border crop stay a view.
// Element strides; the last dimension is always dense.
struct Shape {
  int n, c, h, w;
  int64_t sn, sc, sh;
  __host__ __device__ int64_t at(int in, int ic, int y, int x) const {
    return in * sn + ic * sc + y * sh + x;
  }
};

// --------------------------------------------------------------------------
// accumulation
// --------------------------------------------------------------------------

// Knuth's TwoSum: hi + lo carries ~48 bits. The _rn intrinsics are never
// contracted into an FMA, which would break the error-free transform.
struct FF {
  float hi, lo;
  __device__ __forceinline__ void add(float v) {
    const float s = __fadd_rn(hi, v);
    const float bp = __fsub_rn(s, hi);
    lo = __fadd_rn(lo, __fadd_rn(__fsub_rn(hi, __fsub_rn(s, bp)), __fsub_rn(v, bp)));
    hi = s;
  }
  // += a * b, the product's rounding error included
  __device__ __forceinline__ void add_prod(float a, float b) {
    const float p = __fmul_rn(a, b);
    add(p);
    lo = __fadd_rn(lo, __fmaf_rn(a, b, -p));
  }
  // two_sum leaves lo NaN once hi is infinite
  __device__ __forceinline__ double value() const {
    return static_cast<double>(hi) + (hi - hi == 0.0f ? static_cast<double>(lo) : 0.0);
  }
};

// Sum K per-thread doubles over the block; the result is valid on thread 0
// only. smem: K * 32 doubles of shared memory. blockDim up to 1024, a multiple
// of 32.
template <int K>
__device__ __forceinline__ void block_sum(double (&v)[K], double* smem) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int warp = tid >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v[k] += __shfl_down_sync(0xffffffffu, v[k], off);
    if ((tid & 31) == 0) smem[k * 32 + warp] = v[k];
  }
  __syncthreads();
  if (tid == 0) {
    const int nw = (blockDim.x * blockDim.y + 31) >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      double s = 0.0;
      for (int i = 0; i < nw; ++i) s += smem[k * 32 + i];
      v[k] = s;
    }
  }
}

// out[r] = scale * sum(partial[r * cols ... + cols]), one block per row
static __global__ void sum_rows_kernel(const double* __restrict__ partial, int cols,
                                       double scale, double* __restrict__ out) {
  __shared__ double smem[32];
  const int64_t base = static_cast<int64_t>(blockIdx.x) * cols;
  double v[1] = {0.0};
  for (int i = threadIdx.x; i < cols; i += blockDim.x) v[0] += partial[base + i];
  block_sum(v, smem);
  if (threadIdx.x == 0) out[blockIdx.x] = v[0] * scale;
}

// --------------------------------------------------------------------------
// host side
// --------------------------------------------------------------------------

#define FA_LAUNCH_CHECK()                                                      \
  do {                                                                         \
    const cudaError_t e_ = cudaGetLastError();                                 \
    if (e_ != cudaSuccess) return -static_cast<int>(e_);                       \
  } while (0)

// torch decides which device is current; a launch needs the stream's own
struct DeviceScope {
  int prev = -1;
  bool changed = false;
  cudaError_t status;
  explicit DeviceScope(int dev) {
    status = cudaGetDevice(&prev);
    if (status == cudaSuccess && dev >= 0 && dev != prev) {
      status = cudaSetDevice(dev);
      changed = status == cudaSuccess;
    }
  }
  ~DeviceScope() { if (changed) cudaSetDevice(prev); }
};

#define FA_DEVICE_SCOPE(DEV)                                                   \
  ::fa::iqa::DeviceScope guard_(DEV);                                          \
  if (guard_.status != cudaSuccess) return -static_cast<int>(guard_.status)

// The body sees `scalar_t`. float64 input is the PyTorch path's.
#define FA_IQA_DISPATCH(CODE, ...)                                             \
  switch (CODE) {                                                              \
    case FA_U8:   { using scalar_t = unsigned char;       __VA_ARGS__ } break; \
    case FA_F16:  { using scalar_t = ::fa::iqa::half_t;   __VA_ARGS__ } break; \
    case FA_BF16: { using scalar_t = ::fa::iqa::bf16_t;   __VA_ARGS__ } break; \
    case FA_F32:  { using scalar_t = float;               __VA_ARGS__ } break; \
    default: return FA_E_DTYPE;                                                \
  }

static inline int div_up(int a, int b) { return (a + b - 1) / b; }

}  // namespace iqa
}  // namespace fa

#endif
