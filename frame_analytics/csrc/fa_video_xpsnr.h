// XPSNR: the host-side finish shared by fa_video_cpu and fa_video_cuda.
//
// Both kernels deliver the same integer block statistics; everything after
// them is ffmpeg's double-precision arithmetic (vf_xpsnr.c), in its order.

#ifndef FRAME_ANALYTICS_VIDEO_XPSNR_H
#define FRAME_ANALYTICS_VIDEO_XPSNR_H

#include "fa_abi.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace fav_xpsnr {

// a kernel marks a block holding a sample outside the bit depth in its SSE
constexpr uint64_t kBad = uint64_t{1} << 63;

// ffmpeg's in-line min-smoothing of the weights (frames up to 640x480)
inline void smooth(double* wt, int nblk, int nbx, int h, int w, int b) {
  for (int idx = 0; idx < nblk; idx++) {
    const int x = (idx % nbx) * b, y = (idx / nbx) * b;
    double prev;
    if (x == 0)
      prev = idx > 1 ? wt[idx - 2] : 0.0;
    else
      prev = x > b ? std::max(wt[idx - 2], wt[idx]) : wt[idx];
    if (idx > nbx) prev = std::max(prev, wt[idx - 1 - nbx]);
    if (idx > 0) wt[idx - 1] = std::min(wt[idx - 1], prev);
    if (x + b >= w && y + b >= h && idx > nbx) {
      prev = std::max(wt[idx - 1], wt[idx - nbx]);
      wt[idx] = std::min(wt[idx], prev);
    }
  }
}

inline uint64_t weighted_sse(const uint64_t* sse, const double* wt, int nblk, double avg_act) {
  double s = 0.0;
  for (int k = 0; k < nblk; k++) s += (double)sse[k] * wt[k];
  return s > 0.0 ? (uint64_t)(s * avg_act + 0.5) : 0;
}

// luma: (n, nblk, 3) sums {sse, spatial activity, temporal activity};
// chroma[c]: (n, nblk_c[c]) SSEs, nblk_c <= nblk.  wsse: (n, 1 + nchroma).
inline int finish(const uint64_t* luma, int n, int h, int w, int b, int ds, int bit_depth,
                  double avg_act, int nchroma, const uint64_t* const* chroma,
                  const int* nblk_c, uint64_t* wsse) {
  const int nbx = (w + b - 1) / b, nby = (h + b - 1) / b, nblk = nbx * nby;
  const int bv = ds ? 2 : 1;
  const double floor_act = (double)(1 << (bit_depth - 6));
  std::vector<double> wt((size_t)nblk);
  for (int f = 0; f < n; f++) {
    const uint64_t* L = luma + (size_t)f * nblk * 3;
    for (int j = 0, k = 0; j < nby; j++) {
      const int y = j * b, bh = std::min(b, h - y);
      const int y_act = y > 0 ? 0 : bv, h_act = y + bh < h ? bh : bh - bv;
      for (int i = 0; i < nbx; i++, k++) {
        const int x = i * b, bw = std::min(b, w - x);
        const int x_act = x > 0 ? 0 : bv, w_act = x + bw < w ? bw : bw - bv;
        if (w_act <= x_act || h_act <= y_act) {
          wt[k] = 1.0;
          continue;
        }
        // above 2048x1152 ffmpeg drops the spatial activity of a border
        // block with an active width of 12 or less
        const double sa = (ds && w_act <= 12) ? 0.0 : (double)L[3 * k + 1];
        const double ta = (double)(L[3 * k + 2] * 2);   // XPSNR_GAMMA
        double ms = sa / ((double)(w_act - x_act) * (double)(h_act - y_act)) +
                    ta / ((double)bw * (double)bh);
        if (ms < floor_act) ms = floor_act;
        ms = ms * ms;
        wt[k] = 1.0 / std::sqrt(ms);
      }
    }
    if ((int64_t)w * h <= 640 * 480) smooth(wt.data(), nblk, nbx, h, w, b);
    double s = 0.0;
    for (int k = 0; k < nblk; k++) s += (double)L[3 * k] * wt[k];
    wsse[(size_t)f * (1 + nchroma)] = s > 0.0 ? (uint64_t)(s * avg_act + 0.5) : 0;
    for (int c = 0; c < nchroma; c++)
      wsse[(size_t)f * (1 + nchroma) + 1 + c] =
          weighted_sse(chroma[c] + (size_t)f * nblk_c[c], wt.data(), nblk_c[c], avg_act);
  }
  return FA_OK;
}

}  // namespace fav_xpsnr

#endif
