// FLIP on the CPU: the tile engine of colour_sep_cpu.h with FLIP's filters and
// epilogue. As in flip.cu, the planes filtered are y, x - y and y - z.

#include "colour_sep_cpu.h"

namespace fa {
namespace iqa {
namespace {

struct Consts { float gain, eps, lo, hi, knee, bias; };   // the remap: lo p, or hi p + bias

FA_INLINE vf lab_f(vf t) {
  return select(t > vf(0.008856451679035631f), cbrt_pos(t),
                fmadd(t, vf(7.787037037037037f), vf(0.13793103448275862f)));
}

struct Front {
  float gain;
  void operator()(const float* pr, const float* pg, const float* pb, float* const* o, int n) const {
    const vf top(static_cast<float>(LIN_SCALE));
    for (int i = 0; i < n; i += VL) {
      vf r = vf::load(pr + i), g = vf::load(pg + i), b = vf::load(pb + i);
      if (gain != 1.0f) {
        r = vmin(top, r * vf(gain));
        g = vmin(top, g * vf(gain));
        b = vmin(top, b * vf(gain));
      }
      fmadd(vf(0.1869961086464462f), r,
            fmadd(vf(0.6289429719628747f), g, vf(0.06347638079280919f) * b)).store(o[0] + i);
      fmadd(vf(0.19457819566465345f), r,
            fmadd(vf(-0.298069620272465f), g, vf(0.10349140326991878f) * b)).store(o[1] + i);
      fmadd(vf(0.17138435313411737f), r,
            fmadd(vf(0.5326772049137579f), g, vf(-0.7040615645452647f) * b)).store(o[2] + i);
    }
  }
};

struct Error {
  Consts k;

  // filtered planes of one image -> Hunt-adjusted Lab (L* as fy) and features
  // (NaN goes through to the colour difference, whose power then takes it for 0,
  // as in the PyTorch path)
  static void side(const float* const* o, int n, float (*s)[sep::TW]) {
    for (int i = 0; i < n; i += VL) {
      const vf y = vf::load(o[0] + i), cx = vf::load(o[1] + i), cz = vf::load(o[2] + i);
      const vf r = clamp01(fmadd(vf(0.9999999986768993f), y,
                                fmadd(vf(3.080341987058016f), cx, vf(0.5429430188923317f) * cz)));
      const vf g = clamp01(fmadd(vf(1.0000000003739613f), y,
                                fmadd(vf(-0.9211783957995505f), cx, vf(-0.045248412478336185f) * cz)));
      const vf b = clamp01(fmadd(vf(1.0000000001924227f), y,
                                fmadd(vf(0.052881292854557095f), cx, vf(-1.1511299134617756f) * cz)));
      const vf fx = lab_f(fmadd(vf(0.43389537830358577f), r,
                                fmadd(vf(0.3762423634932106f), g, vf(0.18986223393948112f) * b)));
      const vf fy = lab_f(fmadd(vf(0.21263682167732384f), r,
                                fmadd(vf(0.7151829818412507f), g, vf(0.07218019648142547f) * b)));
      const vf fz = lab_f(fmadd(vf(0.01775242328289024f), r,
                                fmadd(vf(0.10946562947123055f), g, vf(0.872781954634184f) * b)));
      const vf L = fmadd(vf(116.0f), fy, vf(-16.0f));
      fy.store(s[0] + i);
      (vf(5.0f) * L * (fx - fy)).store(s[1] + i);
      (vf(2.0f) * L * (fy - fz)).store(s[2] + i);
    }
    for (int i = 0; i < n; i += VL) {
      const vf ex = vf::load(o[3] + i), px = vf::load(o[4] + i);
      const vf ey = vf::load(o[5] + i), py = vf::load(o[6] + i);
      vsqrt(fmadd(ex, ex, ey * ey)).store(s[3] + i);
      vsqrt(fmadd(px, px, py * py)).store(s[4] + i);
    }
  }

  void operator()(const float* const* o1, const float* const* o2, int n, VSum& sum) const {
    alignas(64) float a[5][sep::TW], b[5][sep::TW], dc[sep::TW], ex[sep::TW];
    side(o1, n, a);
    side(o2, n, b);
    const vf zero(0.0f), one(1.0f);
    for (int i = 0; i < n; i += VL) {
      const vf d0 = vabs(vf::load(a[0] + i) - vf::load(b[0] + i));
      const vf d1 = vf::load(a[1] + i) - vf::load(b[1] + i), d2 = vf::load(a[2] + i) - vf::load(b[2] + i);
      const vf hyab = fmadd(d0, vf(116.0f), vsqrt(vmax(fmadd(d1, d1, d2 * d2), vf(k.eps))));
      const vf p = mask_and(hyab > vf(1e-30f), vpow(vmax(hyab, vf(1e-30f)), vf(0.7f)));
      select(p < vf(k.knee), vf(k.lo) * p, fmadd(vf(k.hi), p, vf(k.bias))).store(dc + i);
      const vf df = vmax(vmax(vabs(vf::load(a[3] + i) - vf::load(b[3] + i)),
                              vabs(vf::load(a[4] + i) - vf::load(b[4] + i))), vf(k.eps));
      (one - vsqrt(vf(0.7071067811865476f) * df)).store(ex + i);
    }
    for (int i = 0; i < n; i += VL) {
      const vf c = vf::load(dc + i);
      vf e = mask_and(c > vf(1e-30f), vmin(vpow(vmax(c, vf(1e-30f)), vf::load(ex + i)), one));
      if (i + VL > n) e = mask_and(first_n(n - i), e);
      sum.add(vmax(e, zero));
    }
  }
};

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: 7 row then 8 column filters, each its R + 1 taps from the centre out
// (zero-extended); rn, rf: radii that hold the narrow (A, RG) and the feature
// filters. out: N per-image means, then their mean.
FA_API int fa_iqa_cpu_flip(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn,
                           int64_t sc, int64_t sh, double inv_range, double gain, double eps,
                           double cmax, double pc, double pt, int R, int rn, int rf,
                           const double* taps, double* out) {
  using namespace fa::iqa;
  if (!x || !y || !taps || !out) return FA_E_ARG;
  if (N < 1 || H < 1 || W < 1) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  if (R < 0 || R > 255 || rn > R || rf > R || rn < 0 || rf < 0) return FA_E_ARG;
  const double knee = pc * cmax, hi = (1.0 - pt) / (cmax - knee);
  const Consts k{(float)gain, (float)eps, (float)(pt / knee), (float)hi, (float)knee,
                 (float)(pt - knee * hi)};
  FA_IQA_TRY({
    sep::Plan p;
    p.R = R;
    p.nout = 7;
    // row filters: A, RG, the two Gaussians of BY, then on y the edge and
    // point derivatives and their Gaussian
    p.ncomp = 7;
    p.ncol = 8;
    p.ngroup = 3;
    p.group[0] = {0, std::max(rn, rf), 3, true, {0, 5, 6, 4}};
    p.group[1] = {1, rn, 1, false, {1, 0, 0, 0}};
    p.group[2] = {2, R, 2, false, {2, 3, 0, 0}};
    const int rad[7] = {rn, rn, R, R, rf, rf, rf};
    for (int c = 0; c < 7; ++c) p.rad[c] = rad[c];
    // outputs A, RG, BY, edge x, point x, edge y, point y
    for (int f = 0; f < 8; ++f) {
      const int c = f < 7 ? f : 6;
      p.col[f] = {c, rad[c], f < 3 ? f : f - 1, f == 3, f == 6 ? sep::ODD : f == 7 ? sep::LEVEL : sep::EVEN};
    }
    p.set_taps(taps);
    return sep::run(x, y, dtype, N, H, W, sn, sc, sh, inv_range, p, Front{k.gain}, Error{k}, out);
  })
}

}  // extern "C"
