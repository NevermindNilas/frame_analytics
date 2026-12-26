// PSNR-HVS and PSNR-HVS-M on the CPU: one 8x8 block at a time, a row per
// vector, straight from the image; nothing is stored.
//
// The DCT is linear, so the error spectrum is the transform of x - y (exact in
// float32 for integer input, and 0 for identical images). The masked variant
// also needs both spectra; the second one is the first minus the error's.

#include "dct_cpu.h"
#include "dct_hvs_tables.h"

namespace fa {
namespace iqa {
namespace {

constexpr int CHUNK = 64;   // blocks per task, about

// Per-coefficient constants with the transform's missing scale folded in, in
// the transform's output order: [horizontal][vertical].
struct Tables {
  float csf[64];    // CSF^2 / 64
  float mask[64];   // 0 for DC
  float inv[64];    // 1 / (32 MASK), 0 for DC
};
constexpr Tables make_tables() {
  constexpr double c[64] = FA_HVS_CSF;
  constexpr double m[64] = FA_HVS_MASK;
  Tables t{};
  for (int i = 0; i < 64; ++i) {
    const int k = (i % 8) * 8 + i / 8;
    const double s = DCT_S[i / 8] * DCT_S[i % 8];
    t.csf[i] = static_cast<float>(c[k] * c[k] * s * s / 64.0);
    t.mask[i] = i ? static_cast<float>(m[k] * s * s) : 0.0f;
    t.inv[i] = i ? static_cast<float>(1.0 / (32.0 * m[k] * s)) : 0.0f;
  }
  return t;
}
constexpr Tables K = make_tables();

FA_INLINE void dct2(vf* v) {
  dct8(v);
  transpose8(v);
  dct8(v);
}

template <typename T>
FA_INLINE vf block_hvs(const T* x, const T* y, int64_t sh) {
  vf d[8];
  for (int r = 0; r < 8; ++r) d[r] = ld8(x + r * sh) - ld8(y + r * sh);
  dct2(d);
  vf e(0.0f);
  for (int i = 0; i < 8; ++i) e = fmadd(d[i] * d[i], vf::load(K.csf + 8 * i), e);
  return e;
}

// Squared deviations inside the 4x4 quadrants of a block and between them, as
// Haar details: no mean is subtracted, so nothing cancels and a flat block is
// exactly 0. Of samples a b c d these are (a-b)^2/2 + (c-d)^2/2 + (a+b-c-d)^2/4.
// Returns the vertical details, twice their sum; r gets the column sums.
FA_INLINE vf haar_rows(const vf* v, vf* r) {
  const vf p = v[0] - v[1], q = v[2] - v[3], s = v[0] + v[1], t = v[2] + v[3], e = s - t;
  *r = s + t;
  return fmadd(p, p, fmadd(q, q, vf(0.5f) * e * e));
}

template <typename T>
FA_INLINE vf block_hvsm(const T* x, const T* y, int64_t sh) {
  vf a[8], b[8], d[8], r[4];
  for (int i = 0; i < 8; ++i) {
    a[i] = ld8(x + i * sh);
    b[i] = ld8(y + i * sh);
    d[i] = a[i] - b[i];
  }
  const vf wa = haar_rows(a, r) + haar_rows(a + 4, r + 1);
  const vf wb = haar_rows(b, r + 2) + haar_rows(b + 4, r + 3);
  // lanes: the upper and lower quadrant of x, then of y; left ones first
  transpose4x2(r);
  vf q;
  const vf wq = haar_rows(r, &q);

  dct2(a);
  dct2(d);
  vf mx(0.0f), my(0.0f);
  for (int i = 0; i < 8; ++i) {
    const vf m = vf::load(K.mask + 8 * i), g = a[i] - d[i];
    mx = fmadd(a[i] * a[i], m, mx);
    my = fmadd(g * g, m, my);
  }

  float lx[VL], ly[VL], lw[VL], lq[VL], sx[VL], sy[VL];
  wa.store(sx); wb.store(sy); wq.store(lw); q.store(lq); mx.store(lx); my.store(ly);
  float en[2];
  for (int i = 0; i < 2; ++i) {
    const float* s = i ? sy : sx;
    const float* l = i ? ly : lx;
    const float* f = lq + 2 * i;     // f[0], f[1], f[4], f[5]
    const float* w = lw + 2 * i;
    const float within = ((s[0] + s[4]) + (s[1] + s[5])) + ((s[2] + s[6]) + (s[3] + s[7])) +
                         0.25f * ((w[0] + w[4]) + (w[1] + w[5]));
    const float m = ((l[0] + l[4]) + (l[1] + l[5])) + ((l[2] + l[6]) + (l[3] + l[7]));
    const float p = f[0] - f[4], h = f[1] - f[5], e = (f[0] + f[4]) - (f[1] + f[5]);
    const float all = within + 0.0625f * (p * p + h * h + 0.5f * e * e);
    // mask energy times quadrant variances over the block's: (16/15) / (64/63)
    en[i] = m * (all > 0.0f ? 1.05f * within / all : 0.0f);
  }
  const vf emax(std::sqrt(std::max(en[0], en[1])));
  vf e(0.0f * (en[0] + en[1]));      // 0, or the NaN std::max may drop
  for (int i = 0; i < 8; ++i) {
    const vf t = fnmadd(vf::load(K.inv + 8 * i), emax, vabs(d[i]));
    const vf u = i ? vmax(t, vf(0.0f)) : select(t < vf(0.0f), vf(0.0f), t);   // DC keeps a NaN
    e = fmadd(u * u, vf::load(K.csf + 8 * i), e);
  }
  return e;
}

template <bool MASKED, typename T>
double rows(const T* x, const T* y, int64_t sh, int wb, int n) {
  VSum s;
  for (int r = 0; r < n; ++r, x += 8 * sh, y += 8 * sh)
    for (int b = 0; b < wb; ++b)
      s.add(MASKED ? block_hvsm(x + 8 * b, y + 8 * b, sh) : block_hvs(x + 8 * b, y + 8 * b, sh));
  return s.sum();
}

int run(const void* x, const void* y, int dtype, int N, int C, int hb, int wb, int64_t sn,
        int64_t sc, int64_t sh, bool masked, bool db, double bias, double eps, double* out) {
  const int step = std::max(1, CHUNK / wb), parts = (hb + step - 1) / step;
  const int64_t per = static_cast<int64_t>(C) * parts;
  Buf<double> sums(static_cast<size_t>(N * per));
  const int rc = parallel_for(N * per, [&](int64_t t) {
    const int64_t n = t / per, c = t % per / parts, r = t % parts * step;
    const int64_t o = n * sn + c * sc + 8 * r * sh;
    const int k = std::min(step, hb - static_cast<int>(r));
    FA_IQA_DISPATCH(dtype, {
      const scalar_t* xp = static_cast<const scalar_t*>(x) + o;
      const scalar_t* yp = static_cast<const scalar_t*>(y) + o;
      sums[t] = masked ? rows<true>(xp, yp, sh, wb, k) : rows<false>(xp, yp, sh, wb, k);
    })
    return FA_OK;
  });
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    double m = 0.0;
    for (int64_t t = n * per; t < (n + 1) * per; ++t) m += sums[t];
    m /= static_cast<double>(C) * hb * wb;
    if (db) {
      if (m < eps || std::isnan(eps)) m = eps;
      m = bias - 10.0 * std::log10(m);
    }
    out[n] = m;
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// hb, wb: whole 8x8 blocks down and across. db: 0 the CSF-weighted MSE, 1 the
// PSNR. out: N doubles.
FA_API int fa_iqa_cpu_psnr_hvs(const void* x, const void* y, int dtype, int N, int C, int hb,
                               int wb, int64_t sn, int64_t sc, int64_t sh, int masked, int db,
                               double bias, double eps, double* out) {
  if (!x || !y || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || hb < 1 || wb < 1) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, C, hb, wb, sn, sc, sh, masked != 0, db != 0, bias,
                                 eps, out);)
}

}  // extern "C"
