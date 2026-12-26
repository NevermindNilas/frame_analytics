// What the two VIFp kernels share: the windows and the constants of the fit.
//
// The windows are Gaussians, sigma = n / 5, normalised to sum 1. One per scale
// (n = 2^k + 1), so the taps can be compile-time constants -- immediates on
// CUDA, no registers and no loads.

#ifndef FRAME_ANALYTICS_IQA_VIFIW_TAPS_H
#define FRAME_ANALYTICS_IQA_VIFIW_TAPS_H

#if defined(__CUDACC__)
#define FA_VIFIW_HD __host__ __device__ __forceinline__
#else
#define FA_VIFIW_HD inline
#endif

namespace fa {
namespace iqa {

// tap |j - n/2| = d of the n-tap window
template <int KW> FA_VIFIW_HD constexpr float vif_tap_d(int d);
template <> FA_VIFIW_HD constexpr float vif_tap_d<17>(int d) {
  return d == 0 ? (float)0.11877384607178972
       : d == 1 ? (float)0.11374608465521988
       : d == 2 ? (float)0.09990411251845294
       : d == 3 ? (float)0.08047510447228295
       : d == 4 ? (float)0.05945262097955645
       : d == 5 ? (float)0.040282065814295595
       : d == 6 ? (float)0.025031319134073693
       : d == 7 ? (float)0.01426550048896806
       : (float)0.007456268901255536;
}
template <> FA_VIFIW_HD constexpr float vif_tap_d<9>(int d) {
  return d == 0 ? (float)0.22417356884248774
       : d == 1 ? (float)0.19211605163996448
       : d == 2 ? (float)0.1209209059578888
       : d == 3 ? (float)0.05589817454036359
       : (float)0.018978083440539268;
}
template <> FA_VIFIW_HD constexpr float vif_tap_d<5>(int d) {
  return d == 0 ? (float)0.40261994689424746
       : d == 1 ? (float)0.24420134200323335
       : (float)0.054488684549642945;
}
template <> FA_VIFIW_HD constexpr float vif_tap_d<3>(int d) {
  return d == 0 ? (float)0.667242978860155
       : (float)0.16637851056992245;
}
template <int KW> FA_VIFIW_HD constexpr float vif_tap(int j) {
  return vif_tap_d<KW>(j < KW / 2 ? KW / 2 - j : j - KW / 2);
}

// The GSM fit's noise variance and its absolute and relative variance floor,
// in the unit the variances are scaled to.
struct VifUnit { float scale, e_abs, e_rel, noise, inv_noise; };

// `low` serves variances up to `limit` (of its unit): their third-order
// products and four information terms at a time then stay inside float32. Above
// it -- samples 10^4 times the data range and more -- the kernels take the
// longer way in the unit of `high`, which holds whatever the moments hold.
struct VifConsts { VifUnit low, high; float limit; };

inline VifUnit vif_unit(double scale, double sn, double e_abs, double e_rel) {
  return VifUnit{static_cast<float>(scale), static_cast<float>(e_abs * scale), static_cast<float>(e_rel * scale),
                 static_cast<float>(sn * scale), static_cast<float>(1.0 / (sn * scale))};
}
// False: not even that fits float32.
inline bool vif_consts(double sn, double e_abs, double e_rel, VifConsts& k) {
  const double s = 1.0 / 4096.0 / sn, t = s < 0.0625 ? s : 0.0625;
  k.low = vif_unit(s, sn, e_abs, e_rel);
  k.high = vif_unit(t, sn, e_abs, e_rel);
  k.limit = e_abs * s > 1e-16 ? 262144.0f : -1.0f;            // 2^30 noises; never, if its square is lost
  return s < 1e30 && t > 1e-30 && sn * t > 1e-30;
}

constexpr float VIF_BIG = 1073741824.0f;                      // a term LogSum::add cannot take

}  // namespace iqa
}  // namespace fa

#endif
