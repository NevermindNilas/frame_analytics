// Shared by the colour metrics (ciede2000, scielab, flip): division-free cube
// root and sRGB decode, and the uint8 decode table.

#ifndef FRAME_ANALYTICS_COLOUR_CPU_H
#define FRAME_ANALYTICS_COLOUR_CPU_H

#include "iqa_cpu.h"

namespace fa {
namespace iqa {

// x limited to [0, 1], NaN stays NaN: vmin and vmax return their second argument
// if either is one.
FA_INLINE vf clamp01(vf x) { return vmin(vf(1.0f), vmax(vf(0.0f), x)); }

// Cube root of a positive normal number, ~1 ulp. The seed y ~ t^(-1/3) is a
// third of the exponent field (|1 - t y^3| <= 0.103); then
// t^(1/3) = t y^2 (1 - e)^(-2/3), the last factor a fitted series (2e-8).
FA_INLINE vf cbrt_pos(vf t) {
  const vf y = as_float(vi(1419900955) - to_int(to_float(as_int(t)) * vf(1.0f / 3.0f)));
  const vf p = t * y * y;
  const vf e = fnmadd(p, y, vf(1.0f));
  vf c = fmadd(e, vf(0.430414346f), vf(0.458660425f));
  c = fmadd(c, e, vf(0.493780037f));
  c = fmadd(c, e, vf(0.555535747f));
  c = fmadd(c, e, vf(0.666666734f));
  return fmadd(p * e, c, p);
}

// Linear light is carried scaled by 1.055^2.4, the constant the sRGB curve
// leaves behind: the colour matrices absorb it.
constexpr double LIN_SCALE = 1.1371189658248801;   // 1.055^2.4

// sRGB code value in [0, 1] -> LIN_SCALE * linear light: x^2.4 with
// x = v + 0.055, as x^3 y^3 (1 - e)^(-3/5) from the seed y ~ x^(-1/5).
FA_INLINE vf srgb_eotf(vf v) {
  const vf x = v + vf(0.055f);
  const vf y = as_float(vi(1277903859) - to_int(to_float(as_int(x)) * vf(0.2f)));
  const vf y2 = y * y;
  const vf p = x * y2 * y;
  const vf e = fnmadd(p, y2, vf(1.0f));
  vf c = fmadd(e, vf(0.337501071f), vf(0.357717999f));
  c = fmadd(c, e, vf(0.374128001f));
  c = fmadd(c, e, vf(0.415838272f));
  c = fmadd(c, e, vf(0.480001382f));
  c = fmadd(c, e, vf(0.60000048f));
  const vf hi = fmadd(p * e, c, p) * (x * x);
  return select(v <= vf(0.04045f), v * vf(static_cast<float>(LIN_SCALE / 12.92)), hi);
}

struct SrgbTable {
  float lin[256];
  explicit SrgbTable(double inv_range) {
    for (int i = 0; i < 256; ++i) {
      const double v = std::min(i * inv_range, 1.0);
      lin[i] = static_cast<float>(v <= 0.04045 ? v * LIN_SCALE / 12.92 : std::pow(v + 0.055, 2.4));
    }
  }
};

// n samples of any dtype -> scaled linear light; NaN stays NaN. Pads out with
// zeros to whole vectors.
template <typename T>
FA_INLINE void decode_row(const T* FA_RESTRICT p, int n, float inv_range, const SrgbTable&,
                          float* FA_RESTRICT out) {
  load_row(p, n, inv_range, out);
  for (int i = n; i % VL; ++i) out[i] = 0.0f;
  for (int i = 0; i < n; i += VL) srgb_eotf(clamp01(vf::load(out + i))).store(out + i);
}
template <>
FA_INLINE void decode_row<uint8_t>(const uint8_t* FA_RESTRICT p, int n, float, const SrgbTable& t,
                                   float* FA_RESTRICT out) {
  for (int i = 0; i < n; ++i) out[i] = t.lin[p[i]];
  for (int i = n; i % VL; ++i) out[i] = 0.0f;
}

}  // namespace iqa
}  // namespace fa

#endif
