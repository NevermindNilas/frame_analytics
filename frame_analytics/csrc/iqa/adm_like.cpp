// adm_like on the CPU: every scale of a band of rows in one task.
//
// A task owns some rows of the first pooled level and, through them, rows of
// every coarser one. Rows are pulled on demand: a level keeps its last four
// rows, and one that is missing (the first of a band, or the row an odd
// height looks ahead to) is made from the level below. Nothing is stored
// beyond those rows, there is a single parallel section, and the row a scale
// needs is usually still in L1.
//
// As on CUDA both wavelets add up the *lost* detail 1 - min(|d|, |o|) / |o|,
// exactly 0 for identical images.

#include "pyramid_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_SCALES = 16;
constexpr int ROWS = 4;            // rows a level keeps
constexpr int PAD = 2 * VL;

struct Params {
  bool db2;
  int scales;
  int h[MAX_SCALES + 1], w[MAX_SCALES + 1];
  float T[MAX_SCALES], eps;
};

struct Rows { };                   // thread_scratch tag

FA_INLINE vf lost(vf o, vf d, vf T, vf eps) {
  const vf ao = vabs(o), ad = vabs(d);
  const vf den = vmax(ao, eps);
  // vmin returns its second operand when either is NaN, as torch.minimum would.
  // An infinite o against a finite d has lost everything: no den - ... here.
  return mask_and(ao > T, vf(1.0f) - vmin(ao, ad) / den);
}

// --------------------------------------------------------------------------
// haar
// --------------------------------------------------------------------------

// a level's row against its pooled row, upsampled by nearest
template <typename P>
FA_INLINE void lost_row(const P* FA_RESTRICT o, const P* FA_RESTRICT d, const float* FA_RESTRICT lo,
                        const float* FA_RESTRICT ld, int w, float T, float eps, RunSum& acc) {
  const vf vT(T), ve(eps);
  if (w & 1) {                     // sample 0 -> 0, i -> (i - 1) / 2
    const vf r = lost(vf(static_cast<float>(o[0]) - lo[0]), vf(static_cast<float>(d[0]) - ld[0]), vT, ve);
    acc.add(mask_and(first_n(1), r));
    ++o; ++d; --w;
  }
  int j = 0;
  for (; j + VL <= w; j += VL)
    acc.add(lost(vload(o + j) - load_dup4(lo + j / 2), vload(d + j) - load_dup4(ld + j / 2), vT, ve));
  if (j < w) {
    float a[VL] = {0}, b[VL] = {0};
    for (int i = j; i < w; ++i) {
      a[i - j] = static_cast<float>(o[i]) - lo[i / 2];
      b[i - j] = static_cast<float>(d[i]) - ld[i / 2];
    }
    acc.add(mask_and(first_n(w - j), lost(vf::load(a), vf::load(b), vT, ve)));
  }
}

template <typename T>
struct Haar {
  typedef typename RowType<T>::type P;
  const Params& p;
  const T* src[2];
  int64_t stride;
  float* ring[MAX_SCALES + 1];     // [ROWS][2][width]; level 0 only if converted
  int pitch[MAX_SCALES + 1];
  int tag[MAX_SCALES + 1][ROWS];
  RunSum acc[MAX_SCALES];

  Haar(const Params& q, const T* x, const T* y, int64_t sh) : p(q), stride(sh) {
    src[0] = x;
    src[1] = y;
    size_t n = 0;
    for (int s = RowType<T>::direct ? 1 : 0; s <= p.scales; ++s) {
      pitch[s] = p.w[s] + PAD;
      n += static_cast<size_t>(2 * ROWS) * pitch[s];
    }
    float* b = thread_scratch<Rows, float>(n);
    for (int s = 0; s <= p.scales; ++s) {
      for (int i = 0; i < ROWS; ++i) tag[s][i] = -1;
      if (s == 0 && RowType<T>::direct) continue;
      ring[s] = b;
      b += static_cast<size_t>(2 * ROWS) * pitch[s];
    }
  }
  float* slot(int s, int y, int im) {
    return ring[s] + static_cast<size_t>(2 * (y % ROWS) + im) * pitch[s];
  }
  const P* row0(int y, int im, std::true_type) { return src[im] + y * stride; }
  const float* row0(int y, int im, std::false_type) { need(0, y); return slot(0, y, im); }
  const P* row0(int y, int im) {
    return row0(y, im, std::integral_constant<bool, RowType<T>::direct>());
  }

  // make row y of level s resident, both images
  void need(int s, int y) {
    int& t = tag[s][y % ROWS];
    if (t == y) return;
    t = y;
    if (s == 0) {
      for (int im = 0; im < 2; ++im) load_row(src[im] + y * stride, p.w[0], 1.0f, slot(0, y, im));
    } else if (s == 1) {
      for (int im = 0; im < 2; ++im) {
        const P* a = row0(2 * y, im);
        pool2_row<P>(a, row0(2 * y + 1, im), p.w[1], slot(1, y, im));
      }
    } else {
      need(s - 1, 2 * y);
      need(s - 1, 2 * y + 1);
      for (int im = 0; im < 2; ++im)
        pool2_row<float>(slot(s - 1, 2 * y, im), slot(s - 1, 2 * y + 1, im), p.w[s], slot(s, y, im));
    }
  }

  // Score the rows of level s that upsample from pooled row m: 2m and 2m + 1,
  // or, for an odd height, 2m + 1 and 2m + 2 (row 0 goes with m = 0).
  void own(int s, int m) {
    need(s + 1, m);
    const float *lo = slot(s + 1, m, 0), *ld = slot(s + 1, m, 1);
    const int odd = p.h[s] & 1;
    for (int i = 2 * m + (odd && m ? 1 : 0); i < 2 * m + 2 + odd; ++i) {
      if (s == 0) {
        lost_row<P>(row0(i, 0), row0(i, 1), lo, ld, p.w[0], p.T[0], p.eps, acc[0]);
      } else {
        need(s, i);
        lost_row<float>(slot(s, i, 0), slot(s, i, 1), lo, ld, p.w[s], p.T[s], p.eps, acc[s]);
      }
    }
    if ((m & 1) && s + 1 < p.scales) own(s + 1, m >> 1);
  }
  void band(int m0, int m1, double* sums) {
    for (int m = m0; m < m1; ++m) own(0, m);
    for (int s = 0; s < p.scales; ++s) sums[s] = acc[s].sum();
  }
};

// --------------------------------------------------------------------------
// db2: over samples (a, b, c, d) the pair of filters factors into
//   P = b - a / sqrt3, Q = d + sqrt3 c;  lo = L1 P + L3 Q,  hi = L2 P + L0 Q
// --------------------------------------------------------------------------

constexpr float L0 = -0.12940952255126037f, L1 = 0.2241438680420134f, L2 = 0.8365163037378079f,
                L3 = 0.48296291314453416f;
constexpr float R3 = 1.7320508075688772f, I3 = 0.5773502691896258f;

inline int reflect(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }

template <typename T>
struct Db2 {
  const Params& p;
  const T* src[2];
  int64_t stride;
  float* ring[MAX_SCALES];         // horizontal low / high of rows: [ROWS][image][lo, hi][w2]
  float* line[MAX_SCALES + 1];     // one low-low row per image
  float *even, *odd;
  int pitch[MAX_SCALES + 1];
  int tag[MAX_SCALES][ROWS];
  RunSum acc[MAX_SCALES][3];

  Db2(const Params& q, const T* x, const T* y, int64_t sh) : p(q), stride(sh) {
    src[0] = x;
    src[1] = y;
    size_t n = 0;
    for (int s = 0; s <= p.scales; ++s) {
      pitch[s] = p.w[s] + PAD;
      if (s) n += static_cast<size_t>(2 + 4 * ROWS) * pitch[s];
    }
    float* b = thread_scratch<Rows, float>(n + 2 * (p.w[1] + 2 * PAD));
    for (int s = 0; s < p.scales; ++s) {
      ring[s] = b;
      b += static_cast<size_t>(4 * ROWS) * pitch[s + 1];
      line[s + 1] = b;
      b += static_cast<size_t>(2) * pitch[s + 1];
      for (int i = 0; i < ROWS; ++i) tag[s][i] = -1;
    }
    even = b + VL;
    odd = even + p.w[1] + 2 * PAD;
  }
  float* slot(int s, int y, int im, int f) {
    return ring[s] + static_cast<size_t>(4 * (y % ROWS) + 2 * im + f) * pitch[s + 1];
  }

  template <typename U>
  void filter_row(int s, int y, int im, const U* r) {
    const int w = p.w[s], w2 = p.w[s + 1];
    split_row<U>(r, w, even, odd);
    odd[-1] = odd[0];
    if (w & 1) {
      odd[w2 - 1] = odd[w2 - 2];
      even[w2] = even[w2 - 2];
    } else {
      even[w2] = even[w2 - 1];
    }
    float *lo = slot(s, y, im, 0), *hi = slot(s, y, im, 1);
    for (int k = 0; k < w2; k += VL) {
      const vf P = fnmadd(vf(I3), vf::load(odd + k - 1), vf::load(even + k));
      const vf Q = fmadd(vf(R3), vf::load(odd + k), vf::load(even + k + 1));
      fmadd(vf(L1), P, vf(L3) * Q).store(lo + k);
      fmadd(vf(L2), P, vf(L0) * Q).store(hi + k);
    }
  }
  void rows4(int s, int m, const float* (&r)[4][2][2]) {
    for (int j = 0; j < 4; ++j) {
      const int y = reflect(2 * m - 1 + j, p.h[s]);
      need(s, y);
      for (int im = 0; im < 2; ++im)
        for (int f = 0; f < 2; ++f) r[j][im][f] = slot(s, y, im, f);
    }
  }
  // make the filtered row y of level s resident, both images
  void need(int s, int y) {
    int& t = tag[s][y % ROWS];
    if (t == y) return;
    t = y;
    if (s == 0) {
      for (int im = 0; im < 2; ++im) filter_row(0, y, im, src[im] + y * stride);
      return;
    }
    const float* r[4][2][2];
    rows4(s - 1, y, r);
    for (int im = 0; im < 2; ++im) {
      float* ll = line[s] + im * pitch[s];
      for (int k = 0; k < p.w[s]; k += VL) {
        const vf P = fnmadd(vf(I3), vf::load(r[0][im][0] + k), vf::load(r[1][im][0] + k));
        const vf Q = fmadd(vf(R3), vf::load(r[2][im][0] + k), vf::load(r[3][im][0] + k));
        fmadd(vf(L1), P, vf(L3) * Q).store(ll + k);
      }
      filter_row(s, y, im, ll);
    }
  }
  // output row m of scale s; its low-low row goes on to the next scale
  void own(int s, int m) {
    const float* r[4][2][2];
    rows4(s, m, r);
    const int w2 = p.w[s + 1];
    const bool next = s + 1 < p.scales && tag[s + 1][m % ROWS] != m;
    float* ll = line[s + 1];
    const vf vT(p.T[s]), ve(p.eps);
    for (int k = 0; k < w2; k += VL) {
      vf lh[2], hl[2], hh[2];
      for (int im = 0; im < 2; ++im) {
        const vf P = fnmadd(vf(I3), vf::load(r[0][im][0] + k), vf::load(r[1][im][0] + k));
        const vf Q = fmadd(vf(R3), vf::load(r[2][im][0] + k), vf::load(r[3][im][0] + k));
        const vf U = fnmadd(vf(I3), vf::load(r[0][im][1] + k), vf::load(r[1][im][1] + k));
        const vf V = fmadd(vf(R3), vf::load(r[2][im][1] + k), vf::load(r[3][im][1] + k));
        if (next) fmadd(vf(L1), P, vf(L3) * Q).store(ll + im * pitch[s + 1] + k);
        lh[im] = fmadd(vf(L2), P, vf(L0) * Q);
        hl[im] = fmadd(vf(L1), U, vf(L3) * V);
        hh[im] = fmadd(vf(L2), U, vf(L0) * V);
      }
      vf a = lost(lh[0], lh[1], vT, ve), b = lost(hl[0], hl[1], vT, ve),
         c = lost(hh[0], hh[1], vT, ve);
      if (k + VL > w2) {
        const vf mask = first_n(w2 - k);
        a = mask_and(mask, a);
        b = mask_and(mask, b);
        c = mask_and(mask, c);
      }
      acc[s][0].add(a);
      acc[s][1].add(b);
      acc[s][2].add(c);
    }
    if (next) {
      tag[s + 1][m % ROWS] = m;
      for (int im = 0; im < 2; ++im) filter_row(s + 1, m, im, ll + im * pitch[s + 1]);
    }
    if (s + 1 < p.scales) {
      // row j of the next scale reads up to row 2j + 2 of this one's output
      const int n = p.h[s + 1];
      if (m >= 2 && !(m & 1)) own(s + 1, (m - 2) / 2);
      if (m == n - 1) own(s + 1, (n + 1) / 2 - 1);
    }
  }
  void band(int m0, int m1, double* sums) {
    for (int m = m0; m < m1; ++m) own(0, m);
    for (int s = 0; s < p.scales; ++s)
      for (int g = 0; g < 3; ++g) sums[3 * s + g] = acc[s][g].sum();
  }
};

int run(const void* x, const void* y, int dtype, int N, int C, int64_t sn, int64_t sc, int64_t sh,
        const Params& p, const double* weights, const double* csf, double* out) {
  const int bands = p.db2 ? 3 : 1, per = bands * p.scales;
  const int64_t planes = static_cast<int64_t>(N) * C;
  const int rows = p.h[1];
  const int step = band_rows(planes, rows, 1 << std::min(p.scales - 1, 4), 48);
  const int nb = (rows + step - 1) / step;
  Buf<double> sums(static_cast<size_t>(planes * nb * per));
  const auto task = [&](int64_t t) {
    const int64_t pl = t / nb;
    const int m0 = static_cast<int>(t % nb) * step, m1 = std::min(rows, m0 + step);
    const int64_t off = (pl / C) * sn + (pl % C) * sc;
    double* o = sums.data() + t * per;
    FA_IQA_DISPATCH(dtype, {
      const scalar_t *a = static_cast<const scalar_t*>(x) + off, *b = static_cast<const scalar_t*>(y) + off;
      if (p.db2) Db2<scalar_t>(p, a, b, sh).band(m0, m1, o);
      else Haar<scalar_t>(p, a, b, sh).band(m0, m1, o);
    })
    return FA_OK;
  };
  const int rc = parallel_for(planes * nb, task);
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    const double* q = sums.data() + static_cast<int64_t>(n) * C * nb * per;
    double score = 0.0;
    for (int s = 0; s < p.scales; ++s) {
      const double cnt = static_cast<double>(C) * (p.db2 ? static_cast<double>(p.h[s + 1]) * p.w[s + 1]
                                                         : static_cast<double>(p.h[s]) * p.w[s]);
      double sub = 0.0;
      for (int g = 0; g < bands; ++g) {
        double v = 0.0;
        for (int64_t t = 0; t < static_cast<int64_t>(C) * nb; ++t) v += q[t * per + s * bands + g];
        // through memory: a fused multiply-add would sum the weights of
        // identical images differently from PyTorch
        const volatile double t = (1.0 - v / cnt) * (p.db2 ? csf[g] : 1.0);
        sub += t;
      }
      const volatile double t = sub * weights[s];
      score += t;
    }
    out[n] = score < 0.0 ? 0.0 : (score > 1.0 ? 1.0 : score);   // NaN stays NaN
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// thresholds, weights (normalised): `scales` doubles; csf: 3, normalised.
// out: N doubles.
FA_API int fa_iqa_cpu_adm_like(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                               int64_t sn, int64_t sc, int64_t sh, int db2, int scales, double eps,
                               const double* thresholds, const double* weights, const double* csf,
                               double* out) {
  if (!x || !y || !thresholds || !weights || !csf || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || scales < 1 || scales > fa::iqa::MAX_SCALES) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  fa::iqa::Params p{};
  p.db2 = db2 != 0;
  p.scales = scales;
  p.eps = static_cast<float>(eps);
  p.h[0] = H;
  p.w[0] = W;
  for (int s = 0; s < scales; ++s) {
    if (p.h[s] < 2 || p.w[s] < 2) return FA_E_SHAPE;
    p.T[s] = static_cast<float>(thresholds[s]);
    p.h[s + 1] = db2 ? (p.h[s] + 1) / 2 : p.h[s] / 2;
    p.w[s + 1] = db2 ? (p.w[s] + 1) / 2 : p.w[s] / 2;
  }
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, C, sn, sc, sh, p, weights, csf, out);)
}

}  // extern "C"
