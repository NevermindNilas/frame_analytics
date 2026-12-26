// What both cvvdp kernels are told about the model and the display, and the
// layout of the call. Filled by frame_analytics/cvvdp.py, field by field.

#ifndef FRAME_ANALYTICS_CVVDP_PARAMS_H
#define FRAME_ANALYTICS_CVVDP_PARAMS_H

#include <stdint.h>

namespace fa {
namespace iqa {

// CV_DKL: no code values but what the display model makes of them (CPU only)
enum { CV_LINEAR = 0, CV_SRGB = 1, CV_PQ = 2, CV_HLG = 3, CV_GAMMA = 4, CV_DKL = 5 };

constexpr int CV_MAX_BANDS = 16;
constexpr int CV_NODES = 32;        // CSF table: log-luminance nodes
constexpr int CV_R = 6;             // radius of the masking blur
constexpr double CV_EPS = 1e-5;     // safe_pow()

// all float64, so Python can pass one flat array
struct CvParams {
  double dkl[9];                    // linear RGB -> DKL, row major
  double inv_l;                     // code value -> [0, 1]
  double eotf, past_eotf;           // CV_*; past_eotf: eotf, or CV_DKL for a ring in DKL
  double gamma;                     // CV_GAMMA: the exponent; CV_HLG: system gamma - 1
  double exposure, peak, gain, base;   // gain = peak - black; base = black + reflected
  double lin_lo, reflected;         // CV_LINEAR: clamp(v * exposure, lin_lo, peak) + reflected
  double axis_lo, axis_scale;       // ln(luminance) -> table position
  double q[4];                      // masker exponents
  double cross[16];                 // [masker][masked]
  double p, k, d_max;
  double blur[CV_R + 1];            // taps by distance from the centre
  double base_w[4], ch_w[4];        // pooling weights: baseband, channel
  double image_int, jod_a, jod_exp;
};
constexpr int CV_PARAMS = sizeof(CvParams) / sizeof(double);

// Both entry points find a clip's frames the same way: frame i of the call is
// x + i * sn, and the ones before it are in a dense (past_cap, C, H, W) ring,
// the oldest of the past_n valid ones in slot past_at. Before the clip starts,
// its first frame has always been there.

}  // namespace iqa
}  // namespace fa

#endif
