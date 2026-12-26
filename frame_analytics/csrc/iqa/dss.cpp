// DSS on the CPU: bands of block rows, then one selection per subband.
//
// A band keeps three rows of subband samples, eight 8x8 blocks to a vector:
// luma and a pruned DCT straight from the image, the 3x3 Gaussian across them,
// and the dissimilarity 1 - s into the subband's map (1/64 of the pixels). The
// pooling then needs the k largest entries of every map: a sample gives a
// floor that leaves little more than k candidates.
//
// Working on d = 1 - s, not s: it needs no cancellation, is exactly 0 for
// identical images, and its small values keep their digits. Variances are taken
// about the centre sample, which the filter's unit sum makes exact.

#include "dct_cpu.h"

#include <functional>

namespace fa {
namespace iqa {
namespace {

// The subbands (u, v) a weight of 0.01 at sigma 1.55 leaves: row u keeps the
// first KEEP[u] columns. Other weightings may drop some more.
constexpr int NB = 17, NU = 5, LISTS = NB + 1;     // + the DC correlation term
constexpr int KEEP[NU] = {5, 4, 4, 3, 1};

struct Params {
  int C, hb, wb, k;
  int64_t sc, sh;
  bool rgb;
  float cw[3], offset;       // luma = cw . rgb, offset added to every sample
  float ge, gc;              // the 3x3 Gaussian's edge and corner taps
  int pad;                   // floats per ring row
};

template <int K>
FA_INLINE void band_row(const vf* t, float* out, int pad, double su, vf dc) {
  vf r[8];
  for (int i = 0; i < 8; ++i) r[i] = t[i];
  transpose8(r);
  dct8<K>(r);
  for (int v = 0; v < K; ++v)
    (vf(static_cast<float>(su * DCT_S[v])) * (v ? r[v] : r[v] + dc)).store(out + v * pad);
}

// The kept subbands of eight blocks side by side, out[k * pad + 0..7]
template <typename T>
void blocks8(const T* p, const Params& q, float* out) {
  vf t[NU][8];
  for (int b = 0; b < 8; ++b) {
    vf c[8];
    for (int r = 0; r < 8; ++r) {
      const T* s = p + 8 * b + r * q.sh;
      c[r] = vf(q.cw[0]) * ld8(s);
      if (q.rgb)
        c[r] = fmadd(vf(q.cw[2]), ld8(s + 2 * q.sc), fmadd(vf(q.cw[1]), ld8(s + q.sc), c[r]));
    }
    dct8<NU>(c);
    for (int u = 0; u < NU; ++u) t[u][b] = c[u];
  }
  band_row<KEEP[0]>(t[0], out, q.pad, DCT_S[0], vf(64.0f * q.offset));
  band_row<KEEP[1]>(t[1], out + 5 * q.pad, q.pad, DCT_S[1], vf(0.0f));
  band_row<KEEP[2]>(t[2], out + 9 * q.pad, q.pad, DCT_S[2], vf(0.0f));
  band_row<KEEP[3]>(t[3], out + 13 * q.pad, q.pad, DCT_S[3], vf(0.0f));
  band_row<KEEP[4]>(t[4], out + 16 * q.pad, q.pad, DCT_S[4], vf(0.0f));
}

// One row of blocks; out has a zero sample before and after every subband
template <typename T>
void block_row(const T* p, const Params& q, float* out) {
  if (q.wb >= 8) {
    for (int b = 0; b < q.wb; b += 8) {
      const int at = std::min(b, q.wb - 8);
      blocks8(p + 8 * at, q, out + 1 + at);
    }
  } else {
    T tmp[3 * 8 * 64];
    std::memset(tmp, 0, sizeof tmp);
    Params s = q;
    s.sh = 64;
    s.sc = 8 * 64;
    for (int c = 0; c < (q.rgb ? 3 : 1); ++c)
      for (int r = 0; r < 8; ++r)
        std::memcpy(tmp + c * s.sc + r * 64, p + c * q.sc + r * q.sh, sizeof(T) * 8 * q.wb);
    blocks8(tmp, s, out + 1);
  }
  for (int k = 0; k < NB; ++k) out[k * q.pad] = out[k * q.pad + 1 + q.wb] = 0.0f;
}

// Samples about the window's centre, edges then corners, and their mean
struct Window {
  vf d[8], m;
  FA_INLINE Window(const float* const* r, int64_t at, vf ge, vf gc) {
    const vf o = vf::load(r[1] + at);
    d[0] = vf::load(r[1] + at - 1) - o; d[1] = vf::load(r[1] + at + 1) - o;
    d[2] = vf::load(r[0] + at) - o;     d[3] = vf::load(r[2] + at) - o;
    d[4] = vf::load(r[0] + at - 1) - o; d[5] = vf::load(r[0] + at + 1) - o;
    d[6] = vf::load(r[2] + at - 1) - o; d[7] = vf::load(r[2] + at + 1) - o;
    m = fmadd(ge, (d[0] + d[1]) + (d[2] + d[3]), gc * ((d[4] + d[5]) + (d[6] + d[7])));
  }
};
FA_INLINE vf cov(const Window& a, const Window& b, vf ge, vf gc) {
  const vf e = fmadd(a.d[0], b.d[0], fmadd(a.d[1], b.d[1], fmadd(a.d[2], b.d[2], a.d[3] * b.d[3])));
  const vf c = fmadd(a.d[4], b.d[4], fmadd(a.d[5], b.d[5], fmadd(a.d[6], b.d[6], a.d[7] * b.d[7])));
  return fnmadd(a.m, b.m, fmadd(ge, e, gc * c));
}
FA_INLINE vf pos(vf v) { return vmax(vf(0.0f), v); }      // the operand order keeps a NaN

// What the pooling reads: 0 for anything a float32 similarity would round to 1
// with bits to spare, else the value; -1 for a NaN.
constexpr float D_MIN = 4.656612873077393e-10f;
FA_INLINE vf clean(vf d) {
  return select(d >= vf(D_MIN), d, select(d < vf(D_MIN), vf(0.0f), vf(-1.0f)));
}

// a, b: three ring rows of either image. out: this row of every map.
void similarity_row(const float* const* a, const float* const* b, const Params& q, int64_t npts,
                    float* out) {
  const vf ge(q.ge), gc(q.gc);
  for (int k = 0; k < NB; ++k) {
    const vf c(k ? 300.0f : 1000.0f);
    for (int x = 0; x < q.wb; x += VL) {
      const int64_t at = static_cast<int64_t>(k) * q.pad + 1 + x;
      const int n = std::min(VL, q.wb - x);
      const Window wa(a, at, ge, gc), wb(b, at, ge, gc);
      const vf va = pos(cov(wa, wa, ge, gc)), vb = pos(cov(wb, wb, ge, gc));
      const vf t = vsqrt(va) - vsqrt(vb);
      const vf d = clean(t * t / (va + vb + c));
      float* o = out + k * npts + x;
      if (n == VL) d.store(o); else store_n(d, o, n);
      if (k == 0) {
        const vf s = vsqrt(va * vb);
        const vf e = clean((s - cov(wa, wb, ge, gc)) / (s + c));
        o = out + NB * npts + x;
        if (n == VL) e.store(o); else store_n(e, o, n);
      }
    }
  }
}

struct Ring { };
struct Picked { };

template <typename T>
void band(const T* x, const T* y, const Params& q, int r0, int r1, float* maps) {
  const size_t row = static_cast<size_t>(NB) * q.pad;
  const int64_t npts = static_cast<int64_t>(q.hb) * q.wb;
  float* ring = thread_scratch<Ring, float>(6 * row);
  const auto at = [&](int im, int r) { return ring + (3 * im + (r + 3) % 3) * row; };
  for (int r = r0 - 1; r <= r1; ++r) {
    if (r < 0 || r >= q.hb) {
      std::memset(at(0, r), 0, row * sizeof(float));
      std::memset(at(1, r), 0, row * sizeof(float));
    } else {
      block_row(x + 8 * r * q.sh, q, at(0, r));
      block_row(y + 8 * r * q.sh, q, at(1, r));
    }
    if (r <= r0) continue;
    const float* a[3] = {at(0, r - 2), at(0, r - 1), at(0, r)};
    const float* b[3] = {at(1, r - 2), at(1, r - 1), at(1, r)};
    similarity_row(a, b, q, npts, maps + static_cast<int64_t>(r - 1) * q.wb);
  }
}

// Mean of the k largest entries of a map; NaN if the k have to include one
double pool(const float* m, int64_t n, int64_t k) {
  float* buf = thread_scratch<Picked, float>(static_cast<size_t>(n) + VL);
  const auto collect = [&](float floor) {
    int64_t c = 0;
    for (int64_t i = 0; i < n; i += VL) {
      const vf v = i + VL <= n ? vf::load(m + i) : load_n(m + i, static_cast<int>(n - i));
      const int hit = movemask(v >= vf(floor));
      if (!hit) continue;
      float t[VL];
      v.store(t);
      for (int l = 0; l < VL; ++l) {
        buf[c] = t[l];
        c += (hit >> l) & 1;
      }
    }
    return c;
  };
  float floor = D_MIN;
  constexpr int S = 1024;
  if (n > 4 * S) {
    // one pseudo-random entry from each of S strata; the k-th largest is above
    // the sample's quantile four deviations further down
    float s[S];
    const double step = static_cast<double>(n) / S, p = static_cast<double>(k) / n;
    for (uint32_t i = 0; i < S; ++i) {
      const double u = ((i * 2654435761u) >> 16) / 65536.0;
      s[i] = m[std::min(n - 1, static_cast<int64_t>((i + u) * step))];
    }
    const int r = static_cast<int>(S * p + 4.0 * std::sqrt(S * p * (1.0 - p)) + 1.0);
    if (r < S) {
      std::nth_element(s, s + r, s + S, std::greater<float>());
      floor = std::max(s[r], D_MIN);
    }
  }
  int64_t c = collect(floor);
  if (c < k && floor > D_MIN) c = collect(D_MIN);
  if (c < k) {                              // the others are 0, or NaN if those run out
    int64_t nan = 0;
    for (int64_t i = 0; i < n; ++i) nan += m[i] < 0.0f;
    if (nan > n - k) return std::nan("");
    k = c;
  } else if (c > k) {
    std::nth_element(buf, buf + k, buf + c, std::greater<float>());
  }
  VSum sum;
  for (int64_t i = 0; i < k; i += VL)
    sum.add(i + VL <= k ? vf::load(buf + i) : load_n(buf + i, static_cast<int>(k - i)));
  return sum.sum();
}

int run(const void* x, const void* y, int dtype, int N, const Params& q, int64_t sn,
        const double* weights, int reduce, double* out) {
  const int per = q.rgb ? 1 : q.C;
  const int64_t planes = static_cast<int64_t>(N) * per, npts = static_cast<int64_t>(q.hb) * q.wb;
  Buf<float> maps(static_cast<size_t>(planes * LISTS * npts));
  Buf<double> sums(static_cast<size_t>(planes * LISTS));

  const int step = std::max(4, (q.hb + 2 * num_threads() - 1) / (2 * num_threads()));
  const int64_t bands = (q.hb + step - 1) / step;
  int rc = parallel_for(planes * bands, [&](int64_t t) {
    const int64_t p = t / bands, o = p / per * sn + p % per * q.sc;
    const int r0 = static_cast<int>(t % bands) * step, r1 = std::min(q.hb, r0 + step);
    FA_IQA_DISPATCH(dtype, {
      band(static_cast<const scalar_t*>(x) + o, static_cast<const scalar_t*>(y) + o, q, r0, r1,
           maps.data() + p * LISTS * npts);
    })
    return FA_OK;
  });
  if (rc != FA_OK) return rc;
  rc = parallel_for(planes * LISTS, [&](int64_t t) {
    const int64_t k = t % LISTS;
    sums[t] = k == NB || weights[k] != 0.0 ? pool(maps.data() + t * npts, npts, q.k) / q.k : 0.0;
  });
  if (rc != FA_OK) return rc;

  double all = 0.0;
  for (int n = 0; n < N; ++n) {
    double img = 0.0;
    for (int64_t p = static_cast<int64_t>(n) * per; p < static_cast<int64_t>(n + 1) * per; ++p) {
      const double* d = &sums[p * LISTS];
      for (int k = 0; k < NB; ++k)
        if (weights[k] != 0.0) img += weights[k] * (1.0 - d[k]) * (k ? 1.0 : 1.0 - d[NB]);
    }
    img /= per;
    if (!reduce) out[n] = img;
    all += img;
  }
  if (reduce) out[0] = reduce == 1 ? all / N : all;
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// hb, wb: whole 8x8 blocks down and across. rgb: score the luma cw . rgb +
// offset of a 3-channel input, else every channel times cw[0]. side: the outer
// taps of the normalised 3-tap Gaussian. weights: 17 doubles. k: samples
// pooled per subband. out: N doubles, or one if reduce (1 mean, 2 sum).
FA_API int fa_iqa_cpu_dss(const void* x, const void* y, int dtype, int N, int C, int hb, int wb,
                          int64_t sn, int64_t sc, int64_t sh, int rgb, const double* cw,
                          double offset, double side, const double* weights, int k, int reduce,
                          double* out) {
  using namespace fa::iqa;
  if (!x || !y || !cw || !weights || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || hb < 1 || wb < 1 || (rgb && C != 3)) return FA_E_SHAPE;
  if (k < 1 || k > static_cast<int64_t>(hb) * wb) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  Params q{};
  q.C = C; q.hb = hb; q.wb = wb; q.k = k;
  q.sc = sc; q.sh = sh;
  q.rgb = rgb != 0;
  for (int i = 0; i < 3; ++i) q.cw[i] = static_cast<float>(cw[i]);
  q.offset = static_cast<float>(offset);
  q.ge = static_cast<float>(side * (1.0 - 2.0 * side));
  q.gc = static_cast<float>(side * side);
  q.pad = (wb + 2 + VL + 15) / 16 * 16;       // vector reads run past the row's end
  FA_IQA_TRY(return run(x, y, dtype, N, q, sn, weights, reduce, out);)
}

}  // extern "C"
