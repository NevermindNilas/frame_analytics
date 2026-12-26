// Shared by the colour metrics (ciede2000, scielab, flip): fast scalar math,
// the uint8 sRGB decode table and packed uint8 loads.
//
// The *.approx.ftz instructions are single hardware operations. Their
// documented errors (PTX ISA) are a relative 2^-23 for sqrt and rcp, 2^-22.9
// for rsqrt and 2^-22 for lg2; every use below stays at the level of float32
// rounding, and none of them sees a subnormal that matters.

#ifndef FRAME_ANALYTICS_COLOUR_CUDA_H
#define FRAME_ANALYTICS_COLOUR_CUDA_H

#include "iqa_cuda.h"

#include <cmath>

namespace fa {
namespace iqa {

#define FA_PTX_UNARY(NAME, OP)                                                 \
  __device__ __forceinline__ float NAME(float x) {                             \
    float r;                                                                   \
    asm(OP " %0, %1;" : "=f"(r) : "f"(x));                                     \
    return r;                                                                  \
  }
FA_PTX_UNARY(q_rcp, "rcp.approx.ftz.f32")
FA_PTX_UNARY(q_sqrt, "sqrt.approx.ftz.f32")
FA_PTX_UNARY(q_rsqrt, "rsqrt.approx.ftz.f32")
FA_PTX_UNARY(q_lg2, "lg2.approx.ftz.f32")
FA_PTX_UNARY(q_ex2, "ex2.approx.ftz.f32")
#undef FA_PTX_UNARY

// Cube root of a positive normal number: t * r^2 with r ~ t^(-1/3), and one
// correction step for r's error (~1 ulp in all).
__device__ __forceinline__ float q_cbrt(float t) {
  const float r = q_ex2(q_lg2(t) * (-1.0f / 3.0f));
  const float y = t * r * r;
  return fmaf(y * (2.0f / 3.0f), fmaf(-y, r, 1.0f), y);
}

// Linear light is carried scaled by 1.055^2.4, the constant the sRGB curve
// leaves behind: (v + 0.055)^2.4 alone is one rounding and one multiply less,
// and the colour matrices absorb the factor.
constexpr double LIN_SCALE = 1.1371189658248801;   // 1.055^2.4

// sRGB code value in [0, 1] -> LIN_SCALE * linear light. x^2.4 = x^3 * r^3 with
// r ~ x^(-1/5), corrected for r's error like the cube root.
__device__ __forceinline__ float srgb_eotf(float v) {
  const float x = v + 0.055f;
  const float r = q_ex2(q_lg2(x) * -0.2f), r2 = r * r;
  const float y = x * r2 * r;
  const float hi = fmaf(y * 0.6f, fmaf(-y, r2, 1.0f), y) * (x * x);
  return v <= 0.04045f ? v * static_cast<float>(LIN_SCALE / 12.92) : hi;
}

// The same for every uint8 code, correctly rounded: passed by value, so it
// lives in the kernel's constant bank and needs no allocation or upload.
struct SrgbTable {
  float lin[256];
};

static inline const SrgbTable& srgb_table(double inv_range) {
  static thread_local SrgbTable t;
  static thread_local double key = -1.0;
  if (key != inv_range) {
    for (int i = 0; i < 256; ++i) {
      const double v = std::fmin(i * inv_range, 1.0);
      t.lin[i] = static_cast<float>(v <= 0.04045 ? v * LIN_SCALE / 12.92 : std::pow(v + 0.055, 2.4));
    }
    key = inv_range;
  }
  return t;
}

// Block n < N: out[n] = image n's mean, from its `cols` partial sums. Block N:
// the batch mean, so that reduction="mean" needs no further launch.
static __global__ void mean_rows_kernel(const double* __restrict__ partial, int cols, int N,
                                        double count, double* __restrict__ out) {
  __shared__ double smem[32];
  const int n = blockIdx.x;
  const int64_t lo = n < N ? static_cast<int64_t>(n) * cols : 0;
  const int64_t hi = n < N ? lo + cols : static_cast<int64_t>(N) * cols;
  double v[1] = {0.0};
  for (int64_t i = lo + threadIdx.x; i < hi; i += blockDim.x) v[0] += partial[i];
  block_sum(v, smem);
  if (threadIdx.x == 0) out[n] = n < N ? v[0] / count : v[0] / (count * N);
}

}  // namespace iqa
}  // namespace fa

#endif
