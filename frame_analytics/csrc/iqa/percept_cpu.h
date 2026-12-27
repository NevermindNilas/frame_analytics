// What SSIMULACRA 2 and Butteraugli share on the CPU: the sRGB curve and
// roots without divisions, and rows of input as linear light.

#ifndef FRAME_ANALYTICS_PERCEPT_CPU_H
#define FRAME_ANALYTICS_PERCEPT_CPU_H

#include "iqa_cpu.h"

namespace fa {
namespace iqa {

// Both roots start from x^(-1/k) read off the exponent bits, take one minimax
// correction in c = x * y^k and end with a Newton step on the root itself.

// cube root, ~0.6 ulp; 0 for x <= 0, NaN passes through
FA_INLINE vf vcbrt_pos(vf x) {
  const vf y0 = as_float(vi(0x548e2aaa) - to_int(to_float(as_int(x)) * vf(1.0f / 3.0f)));
  const vf c = x * (y0 * y0 * y0);
  const vf y = y0 * fmadd(fmadd(vf(0.46875953f), c, vf(-1.1929245f)), c, vf(1.7316321f));
  const vf yy = y * y;
  const vf t = x * yy;
  const vf r = fnmadd(t * t, t, x);
  return select(x <= vf(0.0f), vf(0.0f), fmadd(r, yy * vf(1.0f / 3.0f), t));
}

// a^2.4 for a > 0, ~1.5 ulp: a^2 times the fifth root of a^2
FA_INLINE vf vpow_2_4(vf a) {
  const vf aa = a * a;
  const vf y0 = as_float(vi(0x4c23d333) - to_int(to_float(as_int(aa)) * vf(0.2f)));
  const vf q2 = y0 * y0;
  const vf c = aa * (q2 * q2 * y0);
  const vf z = y0 * fmadd(fmadd(fmadd(vf(-0.16896394f), c, vf(0.60373116f)), c, vf(-0.90305271f)),
                          c, vf(1.4681997f));
  const vf z2 = z * z, z4 = z2 * z2;
  const vf y = aa * z4;
  const vf y2 = y * y;
  const vf r = fnmadd(y2 * y2, y, aa);
  return aa * fmadd(r, z4 * vf(0.2f), y);
}

FA_INLINE vf vsrgb_to_linear(vf v) {
  // the power's argument is kept positive where its result is not used
  const vf p = vpow_2_4((vmax(v, vf(0.0f)) + vf(0.055f)) * vf(1.0f / 1.055f));
  return select(v <= vf(0.04045f), v * vf(1.0f / 12.92f), select(v > vf(0.04045f), p, v));
}

// n samples of a row as linear light; out has room for a full last vector.
// uint8 goes through lut (256 entries), other types through the curve.
template <typename T>
inline void linear_row(const T* FA_RESTRICT p, int n, float scale, const float*, bool linear,
                       float* FA_RESTRICT out) {
  load_row(p, n, scale, out);
  if (linear) return;
  for (int i = n; i % VL; ++i) out[i] = 0.0f;
  for (int i = 0; i < n; i += VL) vsrgb_to_linear(vf::load(out + i)).store(out + i);
}
template <>
inline void linear_row<uint8_t>(const uint8_t* FA_RESTRICT p, int n, float, const float* lut, bool,
                                float* FA_RESTRICT out) {
  int i = 0;
#if defined(FA_AVX2)
  for (; i + 8 <= n; i += 8)
    _mm256_storeu_ps(out + i, _mm256_i32gather_ps(lut, _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                  reinterpret_cast<const __m128i*>(p + i))), 4));
#endif
  for (; i < n; ++i) out[i] = lut[p[i]];
}

}  // namespace iqa
}  // namespace fa

#endif
