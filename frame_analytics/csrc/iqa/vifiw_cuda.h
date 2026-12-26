// Helpers shared by the VIFp and IW-SSIM CUDA kernels.

#ifndef FRAME_ANALYTICS_IQA_VIFIW_CUDA_H
#define FRAME_ANALYTICS_IQA_VIFIW_CUDA_H

#include "iqa_cuda.h"

namespace fa {
namespace iqa {

// a += b, float-float
__device__ __forceinline__ void ff_add(FF& a, float bhi, float blo) {
  const float s = __fadd_rn(a.hi, bhi);
  const float bp = __fsub_rn(s, a.hi);
  const float e = __fadd_rn(__fsub_rn(a.hi, __fsub_rn(s, bp)), __fsub_rn(bhi, bp));
  a.lo = __fadd_rn(__fadd_rn(a.lo, blo), e);
  a.hi = s;
}

// sum log(1 + a) without a logarithm per term: q = prod(1 + a) - 1, a form that
// keeps small terms to full relative precision; every few terms the binary
// exponent moves to `e`. One logarithm at the end.
struct LogSum {
  float q;
  int e;
  // a below 2^30, up to four of them before the next renorm
  __device__ __forceinline__ void add(float a) { q = fmaf(q, a, q + a); }
  // log(v) more, v > 0 and finite: a large 1 + a = a, in factors when their
  // product may leave float32. Call renorm first.
  __device__ __forceinline__ void mul(float v) {
    const int b = __float_as_int(v);
    e += (b >> 23) - 127;
    add(__int_as_float((b & 0x007fffff) | 0x3f800000) - 1.0f);
  }
  // leaves q < 1, or NaN
  __device__ __forceinline__ void renorm() {
    const int b = __float_as_int(q + 1.0f);
    const bool big = q >= 1.0f;
    e += big ? (b >> 23) - 127 : 0;
    q = big ? __int_as_float((b & 0x007fffff) | 0x3f800000) - 1.0f : q;
  }
  __device__ __forceinline__ FF value() const {       // natural logarithm
    FF s = {0.0f, 0.0f};
    s.add_prod(static_cast<float>(e), 0.693147182464599609375f);
    s.add(static_cast<float>(e) * -1.904654299957768e-9f);
    s.add(log1pf(q));
    return s;
  }
};

// block_sum for FF values: float adds and shuffles only, one widening at the
// very end. Result on thread 0. smem: K * 32 float2. blockDim.x threads, a
// multiple of 32.
template <int K>
__device__ __forceinline__ void block_sum_ff(FF (&v)[K], float2* smem, double (&out)[K]) {
  const int warp = threadIdx.x >> 5;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float h = __shfl_down_sync(0xffffffffu, v[k].hi, off);
      const float l = __shfl_down_sync(0xffffffffu, v[k].lo, off);
      ff_add(v[k], h, l);
    }
    if ((threadIdx.x & 31) == 0) smem[k * 32 + warp] = make_float2(v[k].hi, v[k].lo);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const int nw = blockDim.x >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      FF s = {smem[k * 32].x, smem[k * 32].y};
      for (int i = 1; i < nw; ++i) ff_add(s, smem[k * 32 + i].x, smem[k * 32 + i].y);
      out[k] = s.value();
    }
  }
}

// Strip height for the column-sliding kernels: g groups of `group` staged rows
// less the halo, kept even (a tile then owns whole rows of the next pyramid
// level). Tall tiles waste less on the halo; small images need short ones to
// reach every SM.
static inline int strip_rows(int h, int cols, int64_t planes, int group, int halo, int want) {
  const int step = (group & 1) ? 2 : 1;
  int g = step;
  while (g * group <= halo) g += step;
  const int least = g;
  while ((g + step) * group - halo <= want) g += step;
  while (g > least && planes * cols * div_up(h, g * group - halo) < 240) g -= step;
  return g * group - halo;
}

}  // namespace iqa
}  // namespace fa

#endif
