// NLPD on the CPU: one parallel section per pyramid level, each band of rows
// going from the level to the next one and to the normalised difference in a
// single sweep.
//
// Per level and plane
//   lo   = 5x5 low-pass of cur, stride 2               (the next level)
//   band = cur - lowpass(bilinear_up(lo))
//   z    = band / (P * |band| + sigma)                 (four taps: N W E S)
//   mse  = mean (z_x - z_y)^2
// Upsample + low-pass are, per axis, a 4-tap filter on lo with position
// dependent taps (see taps()). Rows are handled as separate even and odd
// samples, so that no filter needs a shuffle: neighbours are the other half.
//
// A band makes the few lo rows beyond its own that it needs itself, and keeps
// three rows of the difference band; only the next level is ever stored.
// Large planes go through the first levels a few at a time, reusing that
// store.
//
// Every plane is offset by its first pixel (the band does not see it), which
// keeps the subtraction from cancelling larger numbers than it has to; not if
// that pixel is far out of range, where it would do the opposite. Sigma comes
// in the input's units instead of the pixels being scaled.

#include "pyramid_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_LEVELS = 6;
constexpr int LO_ROWS = 8, BAND_ROWS = 4, SRC_ROWS = 16;   // ring sizes, powers of two
constexpr int LEFT = VL, PAD = LEFT + 2 * VL;              // spare samples around a row
constexpr int64_t BUDGET = 2 << 20;                        // floats of a level kept at a time
constexpr int MIN_BAND = 8;                                // lo rows; a band makes four more

constexpr double K0 = 0.05, K1 = 0.25, K2 = 0.4;

inline int reflect(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * (n - 1) - i : i); }
inline int row_pitch(int w) { return (w + PAD + VL - 1) / VL * VL; }

// Low-pass (reflect padding) of the align_corners upsample of lo to n samples,
// at sample i: weights of lo[base .. base + 3], base = i / 2 - 2 (even i) or
// i / 2 - 1 (odd i). Sample q maps to q / 2 - q e, e = 0 for odd n and
// 1 / (2 (n - 1)) for even n.
inline int taps_base(int i) { return (i >> 1) - 2 + (i & 1); }
inline void taps(int i, int n, double* w) {
  const int base = taps_base(i);
  w[0] = w[1] = w[2] = w[3] = 0.0;
  for (int t = -2; t <= 2; ++t) {
    const double k = t == 0 ? K2 : ((t & 1) ? K1 : K0);
    const int q = reflect(i + t, n);
    const double qe = (n & 1) ? 0.0 : q * 0.5 / (n - 1);
    const int j = (q >> 1) - 1 + (q & 1) - base;           // lower of the two lo samples
    const double up = ((q & 1) ? 0.5 : 1.0) - qe;
    if (j >= 0 && j < 4) w[j] += k * (1.0 - up);
    if (j + 1 >= 0 && j + 1 < 4) w[j + 1] += k * up;
  }
}

struct Level {
  int h, w, h2, w2;
  float north, west, east, south, sigma;
  Buf<float> col;                  // [odd][4][w2] horizontal taps
  int cp;
  const float* taps_of(int odd, int j) const { return col.data() + static_cast<size_t>(4 * odd + j) * cp; }

  void init(int H, int W, const double* t) {
    h = H; w = W; h2 = (H + 1) / 2; w2 = (W + 1) / 2;
    north = static_cast<float>(t[0]); west = static_cast<float>(t[1]);
    east = static_cast<float>(t[2]); south = static_cast<float>(t[3]);
    sigma = static_cast<float>(t[4]);
    cp = row_pitch(w2);
    col.resize(static_cast<size_t>(8) * cp);
    for (int odd = 0; odd < 2; ++odd) {
      float* o[4];
      for (int j = 0; j < 4; ++j) o[j] = col.data() + static_cast<size_t>(4 * odd + j) * cp;
      const auto put = [&](int k) {
        double v[4] = {0.0, 0.0, 0.0, 0.0};
        if (2 * k + odd < w) taps(2 * k + odd, w, v);
        for (int j = 0; j < 4; ++j) o[j][k] = static_cast<float>(v[j]);
      };
      // away from the edges the taps are linear in the position
      const int a = 1, b = (w - 3 - odd) / 2;
      double va[4], vb[4];
      taps(2 * a + odd, w, va);
      taps(2 * b + odd, w, vb);
      for (int j = 0; j < 4; ++j) {
        const double s = b > a ? (vb[j] - va[j]) / (b - a) : 0.0;
        for (int k = a; k <= b; ++k) o[j][k] = static_cast<float>(va[j] + s * (k - a));
      }
      put(0);
      for (int k = b + 1; k < w2; ++k) put(k);
      for (int j = 0; j < 4; ++j)
        for (int k = w2; k < cp; ++k) o[j][k] = 0.0f;
    }
  }
};

// sixteen samples from p as eight even and eight odd ones
template <typename P>
FA_INLINE void load_split(const P* p, vf& e, vf& o) {
  float a[VL], b[VL];
  for (int l = 0; l < VL; ++l) {
    a[l] = static_cast<float>(p[2 * l]);
    b[l] = static_cast<float>(p[2 * l + 1]);
  }
  e = vf::load(a);
  o = vf::load(b);
}
// the same of the vertical low-pass of five rows, minus z
template <typename P>
FA_INLINE void low_split(const P* const* r, int i, float z, vf& e, vf& o) {
  vf a[5], b[5];
  for (int j = 0; j < 5; ++j) load_split<P>(r[j] + i, a[j], b[j]);
  const auto f = [&](const vf* v) {
    return fmadd(vf((float)K0), (v[0] - v[2]) + (v[4] - v[2]),
                 fmadd(vf((float)K1), (v[1] - v[2]) + (v[3] - v[2]), v[2] - vf(z)));
  };
  e = f(a);
  o = f(b);
}
#if defined(FA_AVX2)
template <>
FA_INLINE void load_split<uint8_t>(const uint8_t* p, vf& e, vf& o) {
  const __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
  e = _mm256_cvtepi32_ps(_mm256_and_si256(v, _mm256_set1_epi32(0xffff)));
  o = _mm256_cvtepi32_ps(_mm256_srli_epi32(v, 16));
}
FA_INLINE void split(__m256 a, __m256 b, vf& e, vf& o) {
  const __m256 l = _mm256_permute2f128_ps(a, b, 0x20), h = _mm256_permute2f128_ps(a, b, 0x31);
  e = _mm256_shuffle_ps(l, h, 0x88);
  o = _mm256_shuffle_ps(l, h, 0xDD);
}
template <>
FA_INLINE void load_split<float>(const float* p, vf& e, vf& o) {
  // two half loads each: no cross-lane shuffle needed
  const __m256 l = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)), _mm_loadu_ps(p + 8), 1);
  const __m256 h = _mm256_insertf128_ps(_mm256_castps128_ps256(_mm_loadu_ps(p + 4)), _mm_loadu_ps(p + 12), 1);
  e = _mm256_shuffle_ps(l, h, 0x88);
  o = _mm256_shuffle_ps(l, h, 0xDD);
}
template <>
FA_INLINE void low_split<uint8_t>(const uint8_t* const* r, int i, float z, vf& e, vf& o) {
  // 20 x the low-pass is an integer: 1 5 8 5 1
  const auto ld = [&](int j) {
    return _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r[j] + i)));
  };
  const __m256i s1 = _mm256_add_epi16(ld(1), ld(3)), s0 = _mm256_add_epi16(ld(0), ld(4));
  const __m256i v = _mm256_add_epi16(_mm256_add_epi16(s0, s1),
                                     _mm256_slli_epi16(_mm256_add_epi16(s1, _mm256_slli_epi16(ld(2), 1)), 2));
  const __m256i d = _mm256_sub_epi16(v, _mm256_set1_epi16(static_cast<short>(20 * static_cast<int>(z))));
  const __m256 s = _mm256_set1_ps(0.05f);
  e = _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(d, 16), 16)));
  o = _mm256_mul_ps(s, _mm256_cvtepi32_ps(_mm256_srai_epi32(d, 16)));
}
template <>
FA_INLINE void low_split<float>(const float* const* r, int i, float z, vf& e, vf& o) {
  vf t[2];
  for (int h = 0; h < 2; ++h) {
    const vf c = vf::load(r[2] + i + VL * h);
    const vf a = (vf::load(r[0] + i + VL * h) - c) + (vf::load(r[4] + i + VL * h) - c);
    const vf b = (vf::load(r[1] + i + VL * h) - c) + (vf::load(r[3] + i + VL * h) - c);
    t[h] = fmadd(vf((float)K0), a, fmadd(vf((float)K1), b, c - vf(z)));
  }
  split(t[0].v, t[1].v, e, o);
}
#endif

struct Rows { };                   // thread_scratch tag

template <typename T>
struct Band {
  typedef typename RowType<T>::type P;
  static constexpr bool DIRECT = RowType<T>::direct;
  const Level& L;
  const T* src[2];
  int64_t stride;
  float* next[2];                  // row 0 of the next level, or null
  int64_t next_stride;
  int m0, m1;                      // lo rows owned
  float z[2];
  int hp;                          // floats in a half row
  float *lows, *bands, *conv, *ve, *vo, *up;
  int tag[SRC_ROWS];
  int have;                        // lo rows below this one exist

  Band(const Level& l, const T* x, const T* y, int64_t sh, float* nx, float* ny, int64_t ns, int a,
       int b)
      : L(l), stride(sh), next_stride(ns), m0(a), m1(b) {
    src[0] = x; src[1] = y;
    next[0] = nx; next[1] = ny;
    for (int im = 0; im < 2; ++im) {
      const float v = static_cast<float>(src[im][0]);
      z[im] = std::fabs(v) <= 64.0f * L.sigma ? v : 0.0f;     // sigma is L / 56 .. L / 3.6
    }
    hp = row_pitch(L.w2);
    const size_t n = static_cast<size_t>(hp) * (2 * LO_ROWS + 4 * BAND_ROWS + 3 + (DIRECT ? 0 : 4 * SRC_ROWS));
    float* s = thread_scratch<Rows, float>(n) + LEFT;
    lows = s;  s += static_cast<size_t>(hp) * 2 * LO_ROWS;
    bands = s; s += static_cast<size_t>(hp) * 4 * BAND_ROWS;
    ve = s; vo = ve + hp; up = vo + hp;
    conv = up + hp;
    for (int i = 0; i < SRC_ROWS; ++i) tag[i] = -1;
  }

  float* lo(int m, int im) {
    if (next[im] && m >= m0 && m < m1) return next[im] + m * next_stride;
    return lows + static_cast<size_t>(2 * (m % LO_ROWS) + im) * hp;
  }
  float* band(int i, int im, int odd) {
    return bands + static_cast<size_t>(4 * (i % BAND_ROWS) + 2 * im + odd) * hp;
  }
  const P* row(int i, int im, std::true_type) { return src[im] + i * stride; }
  const float* row(int i, int im, std::false_type) {
    const int s = i % SRC_ROWS;
    if (tag[s] != i) {
      tag[s] = i;
      for (int k = 0; k < 2; ++k)
        load_row(src[k] + i * stride, L.w, 1.0f, conv + static_cast<size_t>(4 * s + 2 * k) * hp);
    }
    return conv + static_cast<size_t>(4 * s + 2 * im) * hp;
  }
  const P* row(int i, int im) { return row(i, im, std::integral_constant<bool, DIRECT>()); }

  void make_lo(int m, int im) {
    const int w = L.w, w2 = L.w2;
    const int c = 2 * m + 1 - (L.h & 1);
    const P* r[5];
    for (int j = 0; j < 5; ++j) r[j] = row(reflect(c - 2 + j, L.h), im);
    vf e, o;
    int k = 0;
    for (; 2 * k + 2 * VL <= w; k += VL) {
      low_split<P>(r, 2 * k, z[im], e, o);
      e.store(ve + k);
      o.store(vo + k);
    }
    if (2 * k < w) {
      P t[5][2 * VL] = {};
      const P* q[5];
      for (int j = 0; j < 5; ++j) {
        std::memcpy(t[j], r[j] + 2 * k, sizeof(P) * (w - 2 * k));
        q[j] = t[j];
      }
      low_split<P>(q, 0, z[im], e, o);
      e.store(ve + k);
      o.store(vo + k);
    }
    float* d = lo(m, im);
    vo[-1] = vo[0];
    // centre sample, its two neighbours and the two beyond
    const float *cc, *n0, *n1;
    if (w & 1) {
      ve[-1] = ve[1];
      vo[w2 - 1] = vo[w2 - 2];
      ve[w2] = ve[w2 - 2];
      cc = ve; n0 = vo - 1; n1 = vo;
    } else {
      ve[w2] = ve[w2 - 1];
      vo[w2] = vo[w2 - 2];
      cc = vo; n0 = ve; n1 = ve + 1;
    }
    const vf k0((float)K0), k1((float)K1), k2((float)K2);
    for (k = 0; k < w2; k += VL)
      fmadd(k0, vf::load(cc + k - 1) + vf::load(cc + k + 1),
            fmadd(k1, vf::load(n0 + k) + vf::load(n1 + k), k2 * vf::load(cc + k))).store(d + k);
    d[-1] = d[-2] = 0.0f;          // read with weight 0
    for (int j = w2; j < w2 + 2 + VL; ++j) d[j] = 0.0f;
  }

  void make_band(int i) {
    const int w = L.w, w2 = L.w2, base = taps_base(i), top = L.h2 - 1;
    for (; have <= std::min(base + 3, top); ++have)
      for (int im = 0; im < 2; ++im) make_lo(have, im);
    double v[4];
    taps(i, L.h, v);
    const vf t0((float)v[0]), t1((float)v[1]), t2((float)v[2]), t3((float)v[3]);
    const float *a0 = L.taps_of(0, 0), *a1 = L.taps_of(0, 1), *a2 = L.taps_of(0, 2), *a3 = L.taps_of(0, 3);
    const float *b0 = L.taps_of(1, 0), *b1 = L.taps_of(1, 1), *b2 = L.taps_of(1, 2), *b3 = L.taps_of(1, 3);
    for (int im = 0; im < 2; ++im) {
      const float* r[4];           // rows outside the level have weight 0
      for (int j = 0; j < 4; ++j) r[j] = lo(std::min(std::max(base + j, 0), top), im);
      for (int k = 0; k < w2 + 2; k += VL)
        fmadd(t0, vf::load(r[0] + k), fmadd(t1, vf::load(r[1] + k),
              fmadd(t2, vf::load(r[2] + k), t3 * vf::load(r[3] + k)))).store(up + k);
      up[-1] = up[-2] = 0.0f;
      const P* s = row(i, im);
      float *be = band(i, im, 0), *bo = band(i, im, 1);
      const vf vz(z[im]);
      for (int k = 0; k < w2; k += VL) {
        vf e, o;
        if (2 * k + 2 * VL <= w) {
          load_split<P>(s + 2 * k, e, o);
        } else {
          P t[2 * VL] = {};
          std::memcpy(t, s + 2 * k, sizeof(P) * (w - 2 * k));
          load_split<P>(t, e, o);
        }
        const vf u1 = vf::load(up + k - 1), u2 = vf::load(up + k), u3 = vf::load(up + k + 1);
        const vf ue = fmadd(vf::load(a0 + k), vf::load(up + k - 2), fmadd(vf::load(a1 + k), u1,
                      fmadd(vf::load(a2 + k), u2, vf::load(a3 + k) * u3)));
        const vf uo = fmadd(vf::load(b0 + k), u1, fmadd(vf::load(b1 + k), u2,
                      fmadd(vf::load(b2 + k), u3, vf::load(b3 + k) * vf::load(up + k + 2))));
        ((e - vz) - ue).store(be + k);
        ((o - vz) - uo).store(bo + k);
      }
      bo[-1] = bo[0];
      if (w & 1) bo[w2 - 1] = bo[w2 - 2];
      else be[w2] = be[w2 - 1];
    }
  }

  // squared normalised difference of row i, between rows n and s
  void score(int i, int n, int s, RunSum& acc) {
    const vf N(L.north), W(L.west), E(L.east), S(L.south), sg(L.sigma);
    const float *be[2], *bo[2], *ne[2], *no[2], *se[2], *so[2];
    for (int im = 0; im < 2; ++im) {
      be[im] = band(i, im, 0); bo[im] = band(i, im, 1);
      ne[im] = band(n, im, 0); no[im] = band(n, im, 1);
      se[im] = band(s, im, 0); so[im] = band(s, im, 1);
    }
    const int w2 = L.w2, wo = L.w / 2;
    // Two divisions: over a common denominator the terms of the numerator can be
    // dx / dy times the result, and overflow. Equal inputs give exactly 0.
    const auto sq = [](vf bx, vf by, vf dx, vf dy) {
      const vf q = bx / dx - by / dy;
      return q * q;
    };
    for (int k = 0; k < w2; k += VL) {
      vf e[2], o[2], de[2], dd[2];
      for (int im = 0; im < 2; ++im) {
        e[im] = vf::load(be[im] + k);
        o[im] = vf::load(bo[im] + k);
        const vf ae = vabs(e[im]), ao = vabs(o[im]);
        de[im] = fmadd(N, vabs(vf::load(ne[im] + k)), fmadd(W, vabs(vf::load(bo[im] + k - 1)),
                 fmadd(E, ao, fmadd(S, vabs(vf::load(se[im] + k)), sg))));
        dd[im] = fmadd(N, vabs(vf::load(no[im] + k)), fmadd(W, ae,
                 fmadd(E, vabs(vf::load(be[im] + k + 1)), fmadd(S, vabs(vf::load(so[im] + k)), sg))));
      }
      vf re = sq(e[0], e[1], de[0], de[1]), ro = sq(o[0], o[1], dd[0], dd[1]);
      if (k + VL > wo) {
        re = mask_and(first_n(std::min(w2 - k, VL)), re);
        ro = mask_and(first_n(std::max(wo - k, 0)), ro);
      }
      acc.add(re + ro);
    }
  }

  double run() {
    const int i0 = 2 * m0, i1 = std::min(2 * m1, L.h), last = std::min(i1, L.h - 1);
    RunSum acc;
    have = std::max(taps_base(std::max(i0 - 1, 0)), 0);
    if (i0 > 0) make_band(i0 - 1);
    make_band(i0);
    for (int i = i0; i < i1; ++i) {
      if (i < last) make_band(i + 1);
      score(i, reflect(i - 1, L.h), reflect(i + 1, L.h), acc);
    }
    if (next[0])
      for (; have < m1; ++have)
        for (int im = 0; im < 2; ++im) make_lo(have, im);
    return acc.sum();
  }
};

int run(const void* x, const void* y, int dtype, int N, int C, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, int levels, const double* tp, double* out) {
  const int64_t planes = static_cast<int64_t>(N) * C;
  Level lv[MAX_LEVELS];
  int64_t size[MAX_LEVELS + 1] = {0};        // floats of one image plane of a level
  int64_t pitch[MAX_LEVELS + 1] = {0};
  for (int j = 0, h = H, w = W; j < levels; ++j) {
    if (h < 8 || w < 8) return FA_E_SHAPE;
    lv[j].init(h, w, tp + 5 * j);
    h = lv[j].h2;
    w = lv[j].w2;
    pitch[j + 1] = row_pitch(w);
    size[j + 1] = pitch[j + 1] * h;
  }
  Buf<double> sums(static_cast<size_t>(planes * levels));
  for (int64_t i = 0; i < planes * levels; ++i) sums[i] = 0.0;

  Buf<double> part;
  // level j of planes [p0, p0 + np), from cur (level 0: the input) to nxt
  const auto pass = [&](int j, int64_t p0, int64_t np, const float* cur, float* nxt) {
    const Level& L = lv[j];
    const int step = std::min(std::max(band_rows(np, L.h2, 1, 64), MIN_BAND), L.h2);
    const int nb = (L.h2 + step - 1) / step;
    part.resize(static_cast<size_t>(np * nb));
    const auto task = [&](int64_t t) {
      const int64_t pl = t / nb;
      const int a = static_cast<int>(t % nb) * step, b = std::min(L.h2, a + step);
      float* nx = nxt ? nxt + LEFT + 2 * pl * size[j + 1] : nullptr;
      float* ny = nxt ? nx + size[j + 1] : nullptr;
      if (j) {
        const float* c = cur + LEFT + 2 * pl * size[j];
        part[t] = Band<float>(L, c, c + size[j], pitch[j], nx, ny, pitch[j + 1], a, b).run();
        return FA_OK;
      }
      const int64_t q = p0 + pl, off = (q / C) * sn + (q % C) * sc;
      FA_IQA_DISPATCH(dtype, {
        part[t] = Band<scalar_t>(L, static_cast<const scalar_t*>(x) + off,
                                 static_cast<const scalar_t*>(y) + off, sh, nx, ny, pitch[j + 1], a, b).run();
      })
      return FA_OK;
    };
    const int rc = parallel_for(np * nb, task);
    if (rc != FA_OK) return rc;
    for (int64_t t = 0; t < np * nb; ++t) sums[(p0 + t / nb) * levels + j] += part[t];
    return FA_OK;
  };

  // levels below `keep` run for `group` planes at a time, the rest for all
  int keep = 1;
  while (keep < levels && 2 * planes * size[keep] > BUDGET) ++keep;
  const int64_t group = keep == 1 ? planes
      : std::min(planes, std::max<int64_t>(1, BUDGET / (2 * size[1])));
  Buf<float> store, tmp[2];
  if (keep < levels) store.resize(static_cast<size_t>(2 * planes * size[keep]));
  for (int64_t p0 = 0; p0 < planes; p0 += group) {
    const int64_t np = std::min(group, planes - p0);
    const float* cur = nullptr;
    for (int j = 0; j < keep; ++j) {
      float* nxt = nullptr;
      if (j + 1 == keep && keep < levels) {
        nxt = store.data() + 2 * p0 * size[keep];
      } else if (j + 1 < keep) {
        tmp[j & 1].resize(static_cast<size_t>(2 * group * size[j + 1]));
        nxt = tmp[j & 1].data();
      }
      const int rc = pass(j, p0, np, cur, nxt);
      if (rc != FA_OK) return rc;
      cur = nxt;
    }
  }
  const float* cur = store.data();
  for (int j = keep; j < levels; ++j) {
    float* nxt = nullptr;
    if (j + 1 < levels) {
      Buf<float>& b = tmp[(j - keep) & 1];
      b.resize(static_cast<size_t>(2 * planes * size[j + 1]));
      nxt = b.data();
    }
    const int rc = pass(j, 0, planes, cur, nxt);
    if (rc != FA_OK) return rc;
    cur = nxt;
  }

  for (int n = 0; n < N; ++n) {
    double acc = 0.0;
    for (int j = 0; j < levels; ++j) {
      double s = 0.0;
      for (int c = 0; c < C; ++c) s += sums[(static_cast<int64_t>(n) * C + c) * levels + j];
      acc += std::pow(s / (static_cast<double>(C) * lv[j].h * lv[j].w), 0.3);
    }
    out[n] = std::pow(acc, 1.0 / 0.6);
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: levels x (north, west, east, south, sigma), sigma in the input's
// units. out: N doubles. Sides of at least 8 on every level.
FA_API int fa_iqa_cpu_nlpd(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                           int64_t sn, int64_t sc, int64_t sh, int levels, const double* taps,
                           double* out) {
  if (!x || !y || !taps || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || levels < 1 || levels > fa::iqa::MAX_LEVELS) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, C, H, W, sn, sc, sh, levels, taps, out);)
}

}  // extern "C"
