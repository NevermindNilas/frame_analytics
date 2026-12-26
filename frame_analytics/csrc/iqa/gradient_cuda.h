// CUDA helpers shared by the MDSI and HaarPSI kernels.

#ifndef FRAME_ANALYTICS_IQA_GRADIENT_CUDA_H
#define FRAME_ANALYTICS_IQA_GRADIENT_CUDA_H

#include "iqa_cuda.h"

#include <cstdint>
#include <type_traits>

namespace fa {
namespace iqa {

// 1/x within 1 ulp for normal x whose reciprocal is normal. `1.0f / x` and
// __fdividef guard the ends of the exponent range in several instructions.
__device__ __forceinline__ float rcp_fast(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// w (e^x - 1) for 0 <= x < 80, to ~1e-7 of the result
__device__ __forceinline__ float expm1_pos(float x, float w) {
  const float magic = 12582912.0f;                       // 1.5 * 2^23: rounds to an integer
  const float t = fmaf(x, 1.44269504f, magic);
  const float k = t - magic;
  const float r = fmaf(k, -0.693147182f, x);
  float q = fmaf(r, 1.3933823e-3f, 8.3632953e-3f);       // minimax: 2.3e-8 relative
  q = fmaf(q, r, 4.1666463e-2f);
  q = fmaf(q, r, 1.6666576e-1f);
  q = fmaf(q, r, 0.5f);
  q = fmaf(q * r, r, r);
  const float s = __int_as_float((__float_as_int(t) << 23) + 0x3f800000) * w;
  return fmaf(q, s, s - w);
}

// Sum K per-thread floats over the block with a float tree (error ~1e-7 of the
// sum, independent per block). smem: 32 * K floats; valid on thread 0 only.
template <int K>
__device__ __forceinline__ void block_sum_f(float (&v)[K], float* smem) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v[k] += __shfl_down_sync(0xffffffffu, v[k], off);
    if (lane == 0) smem[32 * k + warp] = v[k];
  }
  __syncthreads();
  if (warp != 0) return;
  const bool in = lane < static_cast<int>(blockDim.x + 31) >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    v[k] = in ? smem[32 * k + lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v[k] += __shfl_down_sync(0xffffffffu, v[k], off);
  }
}

__device__ __forceinline__ void merge(FF& a, float hi, float lo) {
  a.add(hi);
  a.lo = __fadd_rn(a.lo, lo);
}

// The same in float-float, for the sums that end up in a score. smem: 64 * K
// floats; the result is valid on thread 0 only.
template <int K>
__device__ __forceinline__ void block_sum_ff(FF (&v)[K], float* smem) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
#pragma unroll
    for (int k = 0; k < K; ++k)
      merge(v[k], __shfl_down_sync(0xffffffffu, v[k].hi, off),
            __shfl_down_sync(0xffffffffu, v[k].lo, off));
  if (lane == 0)
#pragma unroll
    for (int k = 0; k < K; ++k) {
      smem[64 * k + warp] = v[k].hi;
      smem[64 * k + 32 + warp] = v[k].lo;
    }
  __syncthreads();
  if (warp != 0) return;
  const bool in = lane < static_cast<int>(blockDim.x + 31) >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    v[k].hi = in ? smem[64 * k + lane] : 0.0f;
    v[k].lo = in ? smem[64 * k + 32 + lane] : 0.0f;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
#pragma unroll
    for (int k = 0; k < K; ++k)
      merge(v[k], __shfl_down_sync(0xffffffffu, v[k].hi, off),
            __shfl_down_sync(0xffffffffu, v[k].lo, off));
}

// c + w * (a + b) for the low (0) or high (1) byte pair of v
template <int HALF>
__device__ __forceinline__ unsigned int add_pair(unsigned int v, unsigned int w, unsigned int c) {
#if __CUDA_ARCH__ >= 610
  const unsigned int ww = w | (w << 16);
  return HALF ? __dp2a_hi(ww, v, c) : __dp2a_lo(ww, v, c);
#else
  v >>= HALF * 16;
  return c + w * ((v & 0xffu) + ((v >> 8) & 0xffu));
#endif
}

// acc + the four bytes of v, each times a weight byte of w (0 or 1)
__device__ __forceinline__ unsigned int sum_bytes(unsigned int v, unsigned int w, unsigned int acc) {
#if __CUDA_ARCH__ >= 610
  return __dp4a(v, w, acc);
#else
  v &= w * 0xffu;
  v = (v & 0x00ff00ffu) + ((v >> 8) & 0x00ff00ffu);
  return acc + (v & 0xffffu) + (v >> 16);
#endif
}

// Bytes [0, nb) at `a` in the low end of a word, zeros above; 1 <= nb <= 4.
// Reads aligned words only, and only those that hold a wanted byte.
__device__ __forceinline__ unsigned int load_bytes(const unsigned char* a, int nb) {
  const uintptr_t u = reinterpret_cast<uintptr_t>(a);
  const unsigned int off = static_cast<unsigned int>(u & 3u);
  const unsigned int* w = reinterpret_cast<const unsigned int*>(u - off);
  unsigned int v = w[0];
  if (off) v = __funnelshift_r(v, static_cast<int>(off) + nb > 4 ? w[1] : 0u, 8u * off);
  return nb == 4 ? v : v & ((1u << (8 * nb)) - 1u);
}

}  // namespace iqa
}  // namespace fa

#endif
