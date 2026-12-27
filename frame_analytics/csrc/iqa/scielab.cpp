// S-CIELAB on the CPU: the tile engine of colour_sep_cpu.h with the CSF's seven
// Gaussians and a CIE76 epilogue.

#include "colour_sep_cpu.h"

namespace fa {
namespace iqa {
namespace {

struct Front {
  void operator()(const float* pr, const float* pg, const float* pb, float* const* o, int n) const {
    for (int i = 0; i < n; i += VL) {
      const vf r = vf::load(pr + i), g = vf::load(pg + i), b = vf::load(pb + i);
      fmadd(vf(23.425071285127462f), r,
            fmadd(vf(53.04469588888001f), g, vf(0.09969009971800666f) * b)).store(o[0] + i);
      fmadd(vf(-10.724878094585648f), r,
            fmadd(vf(4.923159170872798f), g, vf(1.1667062784998605f) * b)).store(o[1] + i);
      fmadd(vf(-7.063609620653893f), r,
            fmadd(vf(-29.15042689356271f), g, vf(39.50688054803167f) * b)).store(o[2] + i);
    }
  }
};

FA_INLINE vf lab_f(vf t) {
  return select(t > vf(0.008856f), cbrt_pos(t), fmadd(t, vf(7.787f), vf(16.0f / 116.0f)));
}

struct Error {
  // (NaN passes the first form of vmax and ends at the second, below: a pixel
  // whose filters reach a NaN counts 0, as in the PyTorch path)
  static void side(const float* const* o, int n, float (*s)[sep::TW]) {
    const vf zero(0.0f);
    for (int i = 0; i < n; i += VL) {
      const vf o0 = vf::load(o[0] + i), o1 = vf::load(o[1] + i), o2 = vf::load(o[2] + i);
      const vf tx = vmax(zero, fmadd(vf(0.010306114260343275f), o0,
                                     fmadd(vf(-0.016146404011219792f), o1, vf(0.0046775133435494375f) * o2)));
      const vf ty = vmax(zero, fmadd(vf(0.011889779067423238f), o0,
                                     fmadd(vf(0.007643549575179939f), o1, vf(0.0013512574791125836f) * o2)));
      const vf tz = vmax(zero, fmadd(vf(0.011313678489389504f), o0,
                                     fmadd(vf(0.010682946911863075f), o1, vf(0.019088974915511175f) * o2)));
      const vf fx = lab_f(tx), fy = lab_f(ty), fz = lab_f(tz);
      select(ty > vf(0.008856f), vf(116.0f) * fy, fmadd(vf(903.3f), ty, vf(16.0f))).store(s[0] + i);
      (vf(500.0f) * (fx - fy)).store(s[1] + i);
      (vf(200.0f) * (fy - fz)).store(s[2] + i);
    }
  }

  void operator()(const float* const* o1, const float* const* o2, int n, VSum& sum) const {
    alignas(64) float a[3][sep::TW], b[3][sep::TW];
    side(o1, n, a);
    side(o2, n, b);
    for (int i = 0; i < n; i += VL) {
      const vf d0 = vf::load(a[0] + i) - vf::load(b[0] + i), d1 = vf::load(a[1] + i) - vf::load(b[1] + i);
      const vf d2 = vf::load(a[2] + i) - vf::load(b[2] + i);
      vf e = vmax(vsqrt(fmadd(d0, d0, fmadd(d1, d1, d2 * d2))), vf(0.0f));
      if (i + VL > n) e = mask_and(first_n(n - i), e);
      sum.add(e);
    }
  }
};

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: 7 row then 7 column filters (these times their weight), each its R + 1
// taps from the centre out (zero-extended); r0, r3, r5: radii of the narrow
// filter of each plane. out: N per-image means, then their mean.
FA_API int fa_iqa_cpu_scielab(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn,
                              int64_t sc, int64_t sh, double inv_range, int R, int r0, int r3, int r5,
                              const double* taps, double* out) {
  using namespace fa::iqa;
  if (!x || !y || !taps || !out) return FA_E_ARG;
  if (N < 1 || H < 1 || W < 1) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  if (R < 0 || R > 255 || r0 < 0 || r0 > R || r3 < 0 || r3 > R || r5 < 0 || r5 > R) return FA_E_ARG;
  FA_IQA_TRY({
    sep::Plan p;
    p.R = R;
    p.nout = 3;
    p.reflect = true;
    p.ncomp = p.ncol = 7;
    p.ngroup = 6;
    p.group[0] = {0, r0, 1, false, {0, 0, 0, 0}};
    p.group[1] = {0, R, 2, false, {1, 2, 0, 0}};
    p.group[2] = {1, r3, 1, false, {3, 0, 0, 0}};
    p.group[3] = {1, R, 1, false, {4, 0, 0, 0}};
    p.group[4] = {2, r5, 1, false, {5, 0, 0, 0}};
    p.group[5] = {2, R, 1, false, {6, 0, 0, 0}};
    const int rad[7] = {r0, R, R, r3, R, r5, R};
    for (int c = 0; c < 7; ++c) {
      p.rad[c] = rad[c];
      p.col[c] = {c, rad[c], c < 3 ? 0 : c < 5 ? 1 : 2, c != 0 && c != 3 && c != 5, sep::EVEN};
    }
    p.set_taps(taps);
    return sep::run(x, y, dtype, N, H, W, sn, sc, sh, inv_range, p, Front{}, Error{}, out);
  })
}

}  // extern "C"
