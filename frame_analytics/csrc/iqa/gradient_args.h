// The parameter blocks of the MDSI and HaarPSI kernels, one struct per metric
// for both devices. The caller fills one per input shape and option set and
// keeps it (class _Args in mdsi.py / haarpsi.py mirrors the layout), so a call
// passes a handful of pointers.

#ifndef FRAME_ANALYTICS_IQA_GRADIENT_ARGS_H
#define FRAME_ANALYTICS_IQA_GRADIENT_ARGS_H

#include <cstdint>

struct FaMdsiArgs {
  int64_t sn, sc, sh;          // element strides
  double scale;                // 255 / data range
  double c1, c2, c3, alpha;
  double q, rho, o;            // 0 < q <= 1, rho > 0
  int32_t dtype, n, c, h, w;   // c: 3, or 1 for three equal channels
  int32_t k;                   // box decimation factor, 1: none
  int32_t sobel;               // 0: Prewitt taps
};

struct FaHaarpsiArgs {
  int64_t sn, sc, sh;
  double scale;
  double C, alpha;             // 0 < alpha <= 24
  int32_t dtype, n, c, h, w;   // c: 3 (YIQ) or 1
  int32_t subsample;
};

#endif
