// sRGB -> XYZ over the D65 white as CIEDE2000 needs it, for both kernels.
//
// The matrix rows sum to 1, 1.0000001 and 1 of their white, so every grey has a
// chroma of about 1.7e-5 and, with it, a definite hue. Against a saturated
// colour that matters: dH' goes with the root of the product of the chromas.
// 500 (f(X) - f(Y)) in float32 is wrong by more than that chroma, so X - Y and
// Y - Z get rows of their own, over r - g, b - g and g, and
//   f(X) - f(Y) = (X - Y) / (f(X)^2 + f(X) f(Y) + f(Y)^2).

#ifndef FRAME_ANALYTICS_CIEDE2000_LAB_H
#define FRAME_ANALYTICS_CIEDE2000_LAB_H

namespace fa {
namespace iqa {
namespace lab {

constexpr double XR = 0.4124564 / 0.95047, XG = 0.3575761 / 0.95047, XB = 0.1804375 / 0.95047;
constexpr double YR = 0.2126729, YG = 0.7151522, YB = 0.0721750;
constexpr double ZR = 0.0193339 / 1.08883, ZG = 0.1191920 / 1.08883, ZB = 0.9503041 / 1.08883;

// 500 (X - Y) = AR (r - g) + AB (b - g) + AS g, and 200 (Y - Z) likewise
constexpr double AR = 500.0 * (XR - YR), AB = 500.0 * (XB - YB), AS = AR + AB + 500.0 * (XG - YG);
constexpr double BR = 200.0 * (YR - ZR), BB = 200.0 * (YB - ZB), BS = BR + BB + 200.0 * (YG - ZG);

constexpr float EPS = 0.008856451679035631f, SLOPE = 7.787037037037037f, OFFSET = 0.13793103448275862f;

}  // namespace lab
}  // namespace iqa
}  // namespace fa

#endif
