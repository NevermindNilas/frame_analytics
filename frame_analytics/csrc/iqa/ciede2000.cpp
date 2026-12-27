// CIEDE2000 on the CPU: decode a short run of both images into L1, then three
// vector loops over it: linear RGB to Lab, Lab to the hue and chroma terms, and
// those to the sum of dE. One loop would do the same arithmetic, but as a
// single dependency chain longer than the reorder window: 1.7x slower.
//
// The hue terms stay in the (a', b) plane, as in ciede2000.cu: no atan2, sine
// or cosine, and no cancellation for nearly equal colours.

#include "ciede2000_lab.h"
#include "colour_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int RUN = 256;          // pixels at a time: twelve rows of 1 KiB
constexpr int64_t GRAIN = 8192;   // pixels per task

struct Lab { vf fy, a, b; };   // L* = 116 fy - 16

FA_INLINE vf row(double kr, vf r, double kb, vf b, double kg, vf g) {   // on scaled linear RGB
  return fmadd(vf(static_cast<float>(kb / LIN_SCALE)), b,
               fmadd(vf(static_cast<float>(kr / LIN_SCALE)), r, vf(static_cast<float>(kg / LIN_SCALE)) * g));
}
FA_INLINE Lab to_lab(vf r, vf g, vf b) {
  const vf rg = r - g, bg = b - g;
  const vf Y = row(lab::YR, r, lab::YB, b, lab::YG, g);
  const vf A = row(lab::AR, rg, lab::AB, bg, lab::AS, g);   // 500 (X - Y)
  const vf B = row(lab::BR, rg, lab::BB, bg, lab::BS, g);   // 200 (Y - Z)
  const vf X = fmadd(A, vf(0.002f), Y), Z = fnmadd(B, vf(0.005f), Y);
  vf fx = cbrt_pos(X), fy = cbrt_pos(Y), fz = cbrt_pos(Z);
  const vf yy = fy * fy;
  vf ea = A / fmadd(fx, fx + fy, yy), eb = B / fmadd(fz, fz + fy, yy);
  const vf eps(lab::EPS), lx = X <= eps, ly = Y <= eps, lz = Z <= eps;
  if (movemask(mask_or(mask_or(lx, ly), lz))) {     // the linear piece of f
    const vf k(lab::SLOPE), c(lab::OFFSET);
    fx = select(lx, fmadd(X, k, c), fx);
    fy = select(ly, fmadd(Y, k, c), fy);
    fz = select(lz, fmadd(Z, k, c), fz);
    ea = select(mask_or(lx, ly), select(mask_and(lx, ly), A * k, vf(500.0f) * (fx - fy)), ea);
    eb = select(mask_or(ly, lz), select(mask_and(ly, lz), B * k, vf(200.0f) * (fy - fz)), eb);
  }
  return {fy, ea, eb};
}

// sqrt(q^7 / (q^7 + 1)), q = C / 25
FA_INLINE vf chroma7(vf C) {
  const vf q = C * vf(0.04f), q2 = q * q, q4 = q2 * q2;
  const vf q7 = q4 * q2 * q;
  return vsqrt(q7 / (q7 + vf(1.0f)));
}

// a with the sign of s
FA_INLINE vf with_sign(vf a, vf s) {
  return as_float(as_int(vabs(a)) | (as_int(s) & vi(INT32_MIN)));
}

struct Weights { float kL, kL015, kC, kC045, kH, kH015; };

struct Hue { vf dH, dC, Cbar, c, s; };   // primed quantities; c, s of the mean hue

FA_INLINE Hue hue_terms(vf pa, vf b1, vf qa, vf b2) {
  const vf one(1.0f), half(0.5f), zero(0.0f), tiny(1e-30f);
  const vf C1 = vsqrt(fmadd(pa, pa, b1 * b1)), C2 = vsqrt(fmadd(qa, qa, b2 * b2));
  const vf g = fnmadd(chroma7(half * (C1 + C2)), half, vf(1.5f));
  const vf a1 = g * pa, a2 = g * qa;
  const vf C1p = vsqrt(fmadd(a1, a1, b1 * b1)), C2p = vsqrt(fmadd(a2, a2, b2 * b2));

  // cross(v1, v2) with the rounding of its products put back (Kahan): near 180
  // degrees its sign picks the side that the mean hue is on
  const vf cc = C1p * C2p;
  const vf dot = fmadd(a1, a2, b1 * b2);
  const vf ba = b1 * a2;
  const vf cross = fnmadd(b1, a2, ba) - fnmadd(a1, b2, ba);
  const vf near = dot >= zero;
  const vf m = half * (cc + vabs(dot));
  const vf sm = vsqrt(m);

  // Hue differences up to 90 degrees: dH' = cross / sqrt(m) and the mean hue is
  // along v1/C1 + v2/C2. Beyond, dH' = +-2 sqrt(m) and it is along their
  // difference turned by 90 degrees. Exactly opposite hues count as +180 when
  // h1 < 180, else as -180.
  const vf h1_low = mask_or(b1 > zero, mask_and(b1 >= zero, a1 > zero));
  const vf cz = mask_and(cross >= zero, cross <= zero);
  const vf sgn = select(cz, select(h1_low, one, vf(-1.0f)), cross);
  const vf dH = select(near, cross / (sm + tiny), with_sign(sm + sm, sgn));
  const vf p1 = a1 * C2p, p2 = a2 * C1p, r1 = b1 * C2p, r2 = b2 * C1p;
  const vf hx = select(near, p1 + p2, with_sign(one, sgn) * (r2 - r1));
  const vf hy = select(near, r1 + r2, with_sign(one, sgn) * (p1 - p2));
  // with an achromatic colour dH is 0 and the mean hue no longer matters
  const vf rn = one / vsqrt(fmadd(hx, hx, fmadd(hy, hy, tiny)));    // (c and s never exceed 1)
  return {dH, C2p - C1p, half * (C1p + C2p), hx * rn, hy * rn};
}

FA_INLINE vf delta_e(vf fy1, vf fy2, const Hue& t0, const Weights& k) {
  const vf one(1.0f), zero(0.0f);
  const vf c = t0.c, s = t0.s, Cbar = t0.Cbar;
  // T is the real part of a quartic in z = c + is, by Horner's rule
  vf u = fmadd(c, vf(-0.09079809994790937f), fmadd(s, vf(-0.17820130483767357f), vf(0.3182470065178475f)));
  vf v = fmadd(c, vf(0.17820130483767357f), fmadd(s, vf(-0.09079809994790937f), vf(0.03344910824564911f)));
  vf un = fmadd(u, c, fnmadd(v, s, vf(0.24f)));
  v = fmadd(u, s, v * c);
  u = fmadd(un, c, fnmadd(v, s, vf(-0.14722431864335458f)));
  v = fmadd(un, s, fmadd(v, c, vf(0.08499999999999999f)));
  const vf T = fmadd(u, c, fnmadd(v, s, one));

  // E = exp(-((h - 275) / 25)^2): the squared angle is a series in
  // t = 1 - cos(h - 275) (weighted fit, 5e-8 in E). Hues of 0 to 90 degrees
  // are 185 or more below 275, not 85 above it.
  const vf t = one - fmadd(c, vf(0.08715574274765817f), s * vf(-0.9961946980917455f));
  vf P = fmadd(t, vf(-0.09630580684764926f), vf(-0.1270538696844718f));
  P = fmadd(P, t, vf(-0.4716673803409196f));
  P = fmadd(P, t, vf(-1.750450149821834f));
  P = fmadd(P, t, vf(-10.504988893410504f));
  const vf E = select(mask_and(s >= zero, c > zero), zero, vexp(P * t));
  // sin(60 deg * E)
  const vf E2 = E * E;
  vf R = fmadd(E2, vf(-0.0002647661868197676f), vf(0.010487605607972877f));
  R = fmadd(R, E2, vf(-0.1913948597893393f));
  R = fmadd(R, E2, vf(1.0471974082899294f));
  const vf RT = vf(-2.0f) * R * E * chroma7(Cbar);

  const vf Ld = fmadd(fy1 + fy2, vf(58.0f), vf(-66.0f));   // mean L* - 50
  const vf Ld2 = Ld * Ld;
  const vf S = vsqrt(vf(20.0f) + Ld2);
  const vf SLS = fmadd(vf(k.kL015), Ld2, vf(k.kL) * S);      // kL SL S
  const vf SC = fmadd(Cbar, vf(k.kC045), vf(k.kC));
  const vf SH = fmadd(Cbar * vf(k.kH015), T, vf(k.kH));
  const vf SCH = SC * SH;
  const vf inv = one / (SLS * SCH), invL = inv * SLS;
  const vf l = (fy2 - fy1) * vf(116.0f) * S * SCH * inv;
  const vf ch = t0.dC * SH * invL;
  const vf h = t0.dH * SC * invL;
  return vsqrt(vmax(fmadd(l, l, fmadd(ch, ch, fmadd(h, h, RT * ch * h))), zero));
}

template <typename T>
void rows(const T* x, const T* y, int64_t sc, int64_t sh, int W, int y0, int y1, float inv_range,
          const SrgbTable& tab, const Weights& k, VSum& acc) {
  // v: r g b of either image, then fy a b in place; h: the Hue terms
  alignas(64) float v[6][RUN], h[5][RUN], differ[RUN];
  for (int r = y0; r < y1; ++r) {
    for (int c0 = 0; c0 < W; c0 += RUN) {
      const int n = std::min(RUN, W - c0);
      const int64_t o = r * sh + c0;
      for (int i = 0; i < 3; ++i) {
        decode_row(x + o + i * sc, n, inv_range, tab, v[i]);
        decode_row(y + o + i * sc, n, inv_range, tab, v[3 + i]);
      }
      for (int c = 0; c < n; c += VL) {
        const vf r1 = vf::load(v[0] + c), g1 = vf::load(v[1] + c), b1 = vf::load(v[2] + c);
        const vf r2 = vf::load(v[3] + c), g2 = vf::load(v[4] + c), b2 = vf::load(v[5] + c);
        // equal colours score exactly 0 however the compiler contracts the
        // two sides (the values are at most LIN_SCALE: no NaN from the ORs),
        // and a pixel with a NaN counts 0 as well
        vf d = vabs(mask_or(mask_or(r1 - r2, g1 - g2), b1 - b2)) > vf(0.0f);
        if (c + VL > n) d = mask_and(first_n(n - c), d);
        d.store(differ + c);
        const Lab p = to_lab(r1, g1, b1), q = to_lab(r2, g2, b2);
        p.fy.store(v[0] + c); p.a.store(v[1] + c); p.b.store(v[2] + c);
        q.fy.store(v[3] + c); q.a.store(v[4] + c); q.b.store(v[5] + c);
      }
      for (int c = 0; c < n; c += VL) {
        const Hue t = hue_terms(vf::load(v[1] + c), vf::load(v[2] + c), vf::load(v[4] + c),
                                vf::load(v[5] + c));
        t.dH.store(h[0] + c); t.dC.store(h[1] + c); t.Cbar.store(h[2] + c);
        t.c.store(h[3] + c); t.s.store(h[4] + c);
      }
      for (int c = 0; c < n; c += VL) {
        const Hue t{vf::load(h[0] + c), vf::load(h[1] + c), vf::load(h[2] + c), vf::load(h[3] + c),
                    vf::load(h[4] + c)};
        acc.add(mask_and(vf::load(differ + c),
                         delta_e(vf::load(v[0] + c), vf::load(v[3] + c), t, k)));
      }
    }
  }
}

int run(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, double inv_range, const Weights& k, double* out) {
  const SrgbTable tab(inv_range);
  const int band = static_cast<int>(std::max<int64_t>(1, GRAIN / W));
  const int bands = (H + band - 1) / band;
  Buf<double> sums(static_cast<size_t>(N) * bands);
  const int rc = parallel_for(static_cast<int64_t>(N) * bands, [&](int64_t t) {
    const int b = static_cast<int>(t % bands);
    const int64_t off = (t / bands) * sn;
    VSum acc;
    FA_IQA_DISPATCH(dtype, {
      rows(static_cast<const scalar_t*>(x) + off, static_cast<const scalar_t*>(y) + off, sc, sh, W,
           b * band, std::min(H, (b + 1) * band), static_cast<float>(inv_range), tab, k, acc);
    })
    sums[t] = acc.sum();
    return FA_OK;
  });
  if (rc != FA_OK) return rc;
  double total = 0.0;
  for (int n = 0; n < N; ++n) {
    double s = 0.0;
    for (int b = 0; b < bands; ++b) s += sums[static_cast<size_t>(n) * bands + b];
    out[n] = s / (static_cast<double>(H) * W);
    total += out[n];
  }
  out[N] = total / N;
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// out: N per-image means, then their mean.
FA_API int fa_iqa_cpu_ciede2000(const void* x, const void* y, int dtype, int N, int H, int W,
                                int64_t sn, int64_t sc, int64_t sh, double inv_range,
                                double kL, double kC, double kH, double* out) {
  if (!x || !y || !out) return FA_E_ARG;
  if (N < 1 || H < 1 || W < 1) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  const fa::iqa::Weights k{(float)kL, (float)(0.015 * kL), (float)kC, (float)(0.045 * kC),
                           (float)kH, (float)(0.015 * kH)};
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, H, W, sn, sc, sh, inv_range, k, out);)
}

}  // extern "C"
