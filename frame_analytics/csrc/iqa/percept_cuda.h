// What SSIMULACRA 2 and Butteraugli share on CUDA: the sRGB curve and the
// roots, built on the hardware log2/exp2 approximations plus one Newton step.

#ifndef FRAME_ANALYTICS_PERCEPT_CUDA_H
#define FRAME_ANALYTICS_PERCEPT_CUDA_H

#include "iqa_cuda.h"

namespace fa {
namespace iqa {

// The .ftz forms are the bare hardware instructions; without it each comes with
// a rescaling of subnormal and huge operands, which never occur here.
// lg2: 2^-22 absolute in (0.5, 2), relative elsewhere; ex2: 2 ulp (PTX ISA)
__device__ __forceinline__ float lg2_approx(float x) {
  float r;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float ex2_approx(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rcp_approx(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

// n / d for normal, non-zero d: correctly rounded but for rare ties, and
// exactly 0 for n == 0
__device__ __forceinline__ float fdiv(float n, float d) {
  const float r = rcp_approx(d);
  const float q = n * r;
  return fmaf(fmaf(-q, d, n), r, q);
}

// cube root, ~0.6 ulp; NaN passes through. CLAMP: 0 for x <= 0, else x > 0.
template <bool CLAMP>
__device__ __forceinline__ float cbrt_pos(float x) {
  const float y = ex2_approx(lg2_approx(x) * (-1.0f / 3.0f));   // x^(-1/3)
  const float yy = y * y;
  const float t = x * yy;
  const float r = fmaf(-(t * t), t, x);
  const float c = fmaf(r, yy * (1.0f / 3.0f), t);
  return CLAMP && x <= 0.0f ? 0.0f : c;
}

// a^2.4 for a > 0, ~1.5 ulp: a^2 times the fifth root of a^2
__device__ __forceinline__ float pow_2_4(float a) {
  const float z = ex2_approx(lg2_approx(a) * -0.4f);
  const float aa = a * a, z2 = z * z, z4 = z2 * z2;
  const float y = aa * z4;
  const float y2 = y * y;
  const float r = fmaf(-(y2 * y2), y, aa);
  return aa * fmaf(r, z4 * 0.2f, y);
}

__device__ __forceinline__ float srgb_to_linear(float v) {
  return v <= 0.04045f ? v * (1.0f / 12.92f) : pow_2_4((v + 0.055f) * (1.0f / 1.055f));
}

// Two neighbouring samples in one load; p is aligned to the pair.
template <typename T>
__device__ __forceinline__ float2 ld2(const T* p) {        // half and bfloat16
  const unsigned int v = *reinterpret_cast<const unsigned int*>(p);
  const T t[2] = {{static_cast<unsigned short>(v & 0xFFFFu)}, {static_cast<unsigned short>(v >> 16)}};
  return make_float2(ld(t, 0), ld(t, 1));
}
template <>
__device__ __forceinline__ float2 ld2<unsigned char>(const unsigned char* p) {
  const unsigned int v = *reinterpret_cast<const unsigned short*>(p);
  return make_float2(static_cast<float>(v & 0xFFu), static_cast<float>(v >> 8));
}
template <>
__device__ __forceinline__ float2 ld2<float>(const float* p) {
  return *reinterpret_cast<const float2*>(p);
}

// Does every pixel pair that starts at an even column sit on its own alignment?
template <typename T>
static bool pairs_aligned(const void* x, const void* y, const Shape& s) {
  const size_t m = 2 * sizeof(T) - 1;
  return ((reinterpret_cast<size_t>(x) | reinterpret_cast<size_t>(y)) & m) == 0 &&
         ((s.sn | s.sc | s.sh) & 1) == 0;
}

// Input samples as linear light. uint8 goes through a 256-entry table the
// caller staged in shared memory.
template <typename T, bool LINEAR>
struct Eotf {
  __device__ static __forceinline__ float curve(float v, float scale) {
    return LINEAR ? v * scale : srgb_to_linear(v * scale);
  }
  __device__ static __forceinline__ float get(const T* p, int64_t i, float scale, const float*) {
    return curve(ld(p, i), scale);
  }
  __device__ static __forceinline__ float2 pair(const T* p, float scale, const float*) {
    const float2 v = ld2(p);
    return make_float2(curve(v.x, scale), curve(v.y, scale));
  }
};
template <>
struct Eotf<unsigned char, false> {
  __device__ static __forceinline__ float get(const unsigned char* p, int64_t i, float,
                                              const float* lut) {
    return lut[p[i]];
  }
  __device__ static __forceinline__ float2 pair(const unsigned char* p, float, const float* lut) {
    const unsigned int v = *reinterpret_cast<const unsigned short*>(p);
    return make_float2(lut[v & 0xFFu], lut[v >> 8]);
  }
};

template <typename T> struct is_u8 { static constexpr bool value = false; };
template <> struct is_u8<unsigned char> { static constexpr bool value = true; };

// FF sum over the warp; valid on lane 0
__device__ __forceinline__ FF warp_sum(FF a) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float hi = __shfl_down_sync(0xffffffffu, a.hi, off);
    a.lo = __fadd_rn(a.lo, __shfl_down_sync(0xffffffffu, a.lo, off));
    a.add(hi);
  }
  return a;
}

}  // namespace iqa
}  // namespace fa

#endif
