// MDSI on the CPU, in three passes over images of the decimated size (256..511
// samples on the short side, whatever the input's):
//
//   1. box-decimate the input, luminance of both images and the chroma distance
//   2. the gradient-chromaticity similarity G and u = 1 - G^q
//   3. the mean absolute deviation of u
//
// Only pass 1 touches the input, a few rows per task, and it is what the call
// costs. See mdsi.cu for the arithmetic: distances from a perfect match all
// the way, so identical images give exactly 0.

#include "gradient_args.h"
#include "iqa_cpu.h"

#include <type_traits>

namespace fa {
namespace iqa {
namespace {

struct Params {
  int64_t sn, sc, sh;
  int c, h, w;
  int k;                  // decimation factor
  int hd, wd;
  float m[9];             // LHM rows, scaled to 0..255 and by the box weight
  float side;             // middle tap of the smoothing (1 Prewitt, 2 Sobel)
  float c1, c2, c3;       // c1 and c2 over the squared tap normalisation
  float alpha, q, rho;
  float cosq, sinq;
  int pitch() const { return (wd + 2 + VL - 1) / VL * VL + VL; }
};

// ---------------------------------------------------------------------------
// pass 1
// ---------------------------------------------------------------------------

// uint8 columns are summed in 16 bits, everything else in float32
template <typename S> struct Acc { typedef float type; };
template <> struct Acc<uint8_t> { typedef uint16_t type; };

// acc = the sum of `rows` rows from r on
template <typename S, typename A>
FA_INLINE void add_rows(const S* r, int64_t sh, int rows, int w, A* FA_RESTRICT acc) {
  const auto at = [&](int y, int i) { return static_cast<A>(r[y * sh + i]); };
  int y = rows % 4;
  if (y == 0) {
    y = 4;
    for (int i = 0; i < w; ++i) acc[i] = static_cast<A>((at(0, i) + at(1, i)) + (at(2, i) + at(3, i)));
  } else if (y == 1) {
    for (int i = 0; i < w; ++i) acc[i] = at(0, i);
  } else if (y == 2) {
    for (int i = 0; i < w; ++i) acc[i] = static_cast<A>(at(0, i) + at(1, i));
  } else {
    for (int i = 0; i < w; ++i) acc[i] = static_cast<A>(at(0, i) + at(1, i) + at(2, i));
  }
  for (; y < rows; y += 4)
    for (int i = 0; i < w; ++i)
      acc[i] = static_cast<A>(acc[i] + ((at(y, i) + at(y + 1, i)) + (at(y + 2, i) + at(y + 3, i))));
}

// out[j] = sum of acc over the j-th box, for the boxes wholly inside the row
template <int K, typename A>
FA_INLINE void box_row(const A* FA_RESTRICT a, int n, int k, float* FA_RESTRICT out) {
  typedef typename std::conditional<std::is_same<A, float>::value, float, int32_t>::type sum_t;
  const int kk = K ? K : k;
  for (int j = 0; j < n; ++j) {
    sum_t s = 0;
    for (int i = 0; i < kk; ++i) s += a[j * kk + i];
    out[j] = static_cast<float>(s);
  }
}

// Whole boxes straight from the pixels, eight at a time; returns how many of
// the n it did. Only uint8 with a factor of 2, 4 or 8 has such a shortcut.
template <typename S>
FA_INLINE int direct_boxes(const S*, int64_t, int, int, int, float*) { return 0; }
#if defined(FA_AVX2)
template <>
FA_INLINE int direct_boxes<uint8_t>(const uint8_t* p, int64_t sh, int rows, int k, int n, float* out) {
  const auto load = [](const uint8_t* q) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q)); };
  int j = 0;
  if (k == 2) {
    for (; j + 8 <= n; j += 8, p += 16) {
      __m128i s = _mm_setzero_si128();
      for (int y = 0; y < rows; ++y)
        s = _mm_add_epi16(s, _mm_maddubs_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + y * sh)),
                                               _mm_set1_epi8(1)));
      _mm256_storeu_ps(out + j, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(s)));
    }
  } else if (k == 4) {
    for (; j + 8 <= n; j += 8, p += 32) {
      __m256i s = _mm256_setzero_si256();
      for (int y = 0; y < rows; ++y)
        s = _mm256_add_epi16(s, _mm256_maddubs_epi16(load(p + y * sh), _mm256_set1_epi8(1)));
      _mm256_storeu_ps(out + j, _mm256_cvtepi32_ps(_mm256_madd_epi16(s, _mm256_set1_epi16(1))));
    }
  } else if (k == 8) {
    const __m256i zero = _mm256_setzero_si256();
    for (; j + 8 <= n; j += 8, p += 64) {
      __m256i a = zero, b = zero;
      for (int y = 0; y < rows; ++y) {
        a = _mm256_add_epi64(a, _mm256_sad_epu8(load(p + y * sh), zero));
        b = _mm256_add_epi64(b, _mm256_sad_epu8(load(p + y * sh + 32), zero));
      }
      const __m256i s = _mm256_or_si256(a, _mm256_slli_epi64(b, 32));      // a0 b0 a1 b1 | ...
      _mm256_storeu_ps(out + j, _mm256_cvtepi32_ps(
          _mm256_permutevar8x32_epi32(s, _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7))));
    }
  }
  return j;
}
#endif

// one decimated row of one plane
template <typename S>
void decimate(const S* p, const Params& P, int j, typename Acc<S>::type* FA_RESTRICT acc,
              float* FA_RESTRICT out) {
  const int k = P.k, w = P.w;
  if (k == 1) {
    load_row(p + j * P.sh, w, 1.0f, out);
    return;
  }
  const int pad = (k - 1) / 2;
  const int y0 = std::max(j * k - pad, 0), rows = std::min(j * k - pad + k, P.h) - y0;
  const S* r = p + y0 * P.sh;
  // the first box loses `pad` columns to the zero padding, the last few some more
  const auto box = [&](int c) {
    float s = 0.0f;
    for (int y = 0; y < rows; ++y)
      for (int i = std::max(c * k - pad, 0), e = std::min(c * k - pad + k, w); i < e; ++i)
        s += static_cast<float>(r[y * P.sh + i]);
    return s;
  };
  const int full = std::max((w + pad) / k, 1);      // boxes 1 .. full-1 are whole
  int c = 1 + direct_boxes<S>(r + k - pad, P.sh, rows, k, full - 1, out + 1);
  if (full - c >= 8) {
    const int x0 = c * k - pad, n = full - c;
    add_rows(r + x0, P.sh, rows, n * k, acc);
    switch (k) {
      case 2: box_row<2>(acc, n, k, out + c); break;
      case 3: box_row<3>(acc, n, k, out + c); break;
      case 4: box_row<4>(acc, n, k, out + c); break;
      case 8: box_row<8>(acc, n, k, out + c); break;
      default: box_row<0>(acc, n, k, out + c);
    }
    c = full;
  }
  out[0] = box(0);
  for (; c < P.wd; ++c) out[c] = box(c);
}

struct Pass1 { };

// luma rows (one sample of zeros all round) and the chroma distance of row j
template <typename S>
void colour_row(const S* x, const S* y, const Params& P, int j, float* lx, float* ly, float* dc) {
  typedef typename Acc<S>::type acc_t;
  const int cells = P.wd + VL;
  float* mem = thread_scratch<Pass1, float>(static_cast<size_t>(6) * cells + P.w + 64);
  acc_t* acc = reinterpret_cast<acc_t*>(mem + 6 * cells);
  const auto ch = [&](int i) { return mem + i * cells; };
  for (int c = 0; c < P.c; ++c) {
    decimate(x + c * P.sc, P, j, acc, ch(c));
    decimate(y + c * P.sc, P, j, acc, ch(3 + c));
  }
  const int step = P.c == 3 ? 1 : 0;            // grey: three equal channels
  const auto mix = [&](const float* m, int im, int c) {
    return fmadd(vf(m[2]), vf::load(ch(im + 2 * step) + c),
                 fmadd(vf(m[1]), vf::load(ch(im + step) + c), vf(m[0]) * vf::load(ch(im) + c)));
  };
  for (int c = 0; c < P.wd; c += VL) {
    mix(P.m, 0, c).store(lx + c);
    mix(P.m, 3, c).store(ly + c);
    const vf hx = mix(P.m + 3, 0, c), hy = mix(P.m + 3, 3, c);
    const vf mx = mix(P.m + 6, 0, c), my = mix(P.m + 6, 3, c);
    const vf dh = hx - hy, dm = mx - my;
    const vf e = fmadd(hx, hx, fmadd(hy, hy, fmadd(mx, mx, fmadd(my, my, vf(P.c3)))));
    (fmadd(dh, dh, dm * dm) / e).store(dc + c);
  }
  lx[-1] = ly[-1] = 0.0f;
  lx[P.wd] = ly[P.wd] = 0.0f;
}

// ---------------------------------------------------------------------------
// pass 2 and 3
// ---------------------------------------------------------------------------

FA_INLINE vf power(vf a, float q) {      // a^q for a >= 0; a NaN stays one
  return mask_and(a > vf(1e-37f), vexp(vf(q) * vlog(vmax(a, vf(1e-37f))))) + (a - a);
}

// u = 1 - G^q, complex where G < 0. What it returns is u, or |G|^q with bit 30
// set where G < 0 (both are below 2).
FA_INLINE vf encode(vf D, const Params& P, vf& re, vf& im) {
  const vf one(1.0f), g = one - D, a = vabs(g);
  vf p, u;
  if (P.q == 0.25f) {
    const vf r2 = vsqrt(a);
    p = vsqrt(r2);
    u = D / ((one + p) * (one + r2));
  } else {
    p = power(a, P.q);
    // near a match from the binomial series, 1 - p has no digits left there
    const vf q(P.q);
    vf s = fmadd((vf(3.0f) - q) * vf(0.25f), D, one);
    s = fmadd((vf(2.0f) - q) * vf(1.0f / 3.0f) * D, s, one);
    s = fmadd((one - q) * vf(0.5f) * D, s, one);
    u = select(vabs(D) < vf(0.03125f), q * D * s, one - p);
  }
  re = u;
  im = vf(0.0f);
  const vf neg = g < vf(0.0f);
  if (movemask(neg) == 0) return u;
  re = select(neg, one - p * vf(P.cosq), u);
  im = mask_and(neg, p * vf(-P.sinq));
  return select(neg, as_float(as_int(p) | vi(0x40000000)), u);
}
FA_INLINE void decode(vf v, const Params& P, vf& re, vf& im) {
  const vf neg = as_float(sar<31>(shl<1>(as_int(v))));
  re = v;
  im = vf(0.0f);
  if (movemask(neg) == 0) return;
  const vf p = as_float(as_int(v) & vi(~0x40000000));
  re = select(neg, vf(1.0f) - p * vf(P.cosq), v);
  im = mask_and(neg, p * vf(-P.sinq));
}

// v: the chroma distances of the row on entry, the encoded power on return
void similarity_row(const float* lx, const float* ly, int pitch, const Params& P, float* v, VSum* sum) {
  const vf half(0.5f), side(P.side), c1(P.c1), c2(P.c2), alpha(P.alpha);
  vf sr(0.0f), si(0.0f);
  for (int c = 0; c < P.wd; c += VL) {
    vf gx[2], gy[2];
    for (int im = 0; im < 2; ++im) {
      const float *b = (im ? ly : lx) + c, *a = b - pitch, *d = b + pitch;
      const vf a0 = vf::load(a - 1), a1 = vf::load(a), a2 = vf::load(a + 1);
      const vf d0 = vf::load(d - 1), d1 = vf::load(d), d2 = vf::load(d + 1);
      gx[im] = fmadd(side, vf::load(b + 1) - vf::load(b - 1), (a2 - a0) + (d2 - d0));
      gy[im] = fmadd(side, d1 - a1, (d0 - a0) + (d2 - a2));
    }
    const vf fx = half * (gx[0] + gx[1]), fy = half * (gy[0] + gy[1]);
    const vf a2 = fmadd(gx[0], gx[0], gy[0] * gy[0]), b2 = fmadd(gx[1], gx[1], gy[1] * gy[1]);
    const vf f2 = fmadd(fx, fx, fy * fy);
    const vf a = vsqrt(a2), b = vsqrt(b2), f = vsqrt(f2);
    const vf ab = a - b, af = a - f, bf = b - f;
    // ab^2 / A + af^2 / B - bf^2 / F: in one division, unless the product of the
    // denominators leaves float32 (samples a thousand times the data range)
    const vf A = a2 + b2 + c1, B = a2 + f2 + c2, F = b2 + f2 + c2, den = A * B * F;
    // af^2 F - bf^2 B = ab (F (af + bf) - bf^2 (a + b)): zero for equal
    // gradients however the compiler contracts the products
    const vf d = fnmadd(bf * bf, a + b, F * (af + bf));
    vf gs = ab * fmadd(ab, B * F, d * A) / den;
    const vf safe = mask_and(den > vf(1e-30f), den < vf(1e30f));
    if (movemask(safe) != 0xFF) gs = select(safe, gs, ab * ab / A + (af * af / B - bf * bf / F));
    const vf dc = vf::load(v + c);
    vf re, im;
    encode(fmadd(alpha, gs - dc, dc), P, re, im).store(v + c);
    if (c + VL > P.wd) {
      const vf m = first_n(P.wd - c);
      re = mask_and(m, re);
      im = mask_and(m, im);
    }
    sr += re;
    si += im;
  }
  sum[0].add(sr);
  sum[1].add(si);
}

double deviation(const float* map, int64_t pitch, const Params& P, int rows, float mr, float mi) {
  VSum sum;
  for (int r = 0; r < rows; ++r, map += pitch) {
    vf s(0.0f);
    for (int c = 0; c < P.wd; c += VL) {
      vf re, im;
      decode(vf::load(map + c), P, re, im);
      re = re - vf(mr);
      im = im - vf(mi);
      vf d = P.sinq == 0.0f || (mi == 0.0f && movemask(vabs(im) > vf(0.0f)) == 0)
                 ? vabs(re) : vsqrt(fmadd(re, re, im * im));
      if (P.rho != 1.0f) d = power(d, P.rho);
      if (c + VL > P.wd) d = mask_and(first_n(P.wd - c), d);
      s += d;
    }
    sum.add(s);
  }
  return sum.sum();
}

constexpr int CHUNK = 16384;     // samples of a pass 3 task, about 2 us

struct Planes { };

template <typename S>
int run(const S* x, const S* y, int N, const Params& P, double expo, double* out) {
  const int64_t pitch = P.pitch(), plane = pitch * (P.hd + 2);
  // three planes per image: luma of x, of y, and the map (padded alike)
  Buf<float> own;
  const size_t need = static_cast<size_t>(3 * plane) * N;
  float* mem;
  if (need <= (size_t(1) << 19)) {
    mem = thread_scratch<Planes, float>(need);     // spares the page faults
  } else {
    own.resize(need);
    mem = own.data();
  }
  const auto row = [&](int n, int k, int j) { return mem + (3 * n + k) * plane + (j + 1) * pitch + 1; };

  const int rows = std::max(1, std::min(8, P.hd * N / (6 * num_threads())));
  const int per = (P.hd + rows - 1) / rows;
  int rc = parallel_for(static_cast<int64_t>(N) * per, [&](int64_t t) {
    const int n = static_cast<int>(t / per), j0 = static_cast<int>(t % per) * rows;
    for (int k = 0; k < 2; ++k) {        // the zero padding above and below
      if (j0 == 0) std::memset(row(n, k, -1) - 1, 0, sizeof(float) * pitch);
      if (j0 + rows >= P.hd) std::memset(row(n, k, P.hd) - 1, 0, sizeof(float) * pitch);
    }
    for (int j = j0; j < std::min(j0 + rows, P.hd); ++j)
      colour_row(x + n * P.sn, y + n * P.sn, P, j, row(n, 0, j), row(n, 1, j), row(n, 2, j));
  });
  if (rc != FA_OK) return rc;

  const int band = std::max(8, P.hd * N / (3 * num_threads()));
  const int bands = (P.hd + band - 1) / band;
  Buf<double> sums(static_cast<size_t>(2) * N * bands);
  rc = parallel_for(static_cast<int64_t>(N) * bands, [&](int64_t t) {
    const int n = static_cast<int>(t / bands), j0 = static_cast<int>(t % bands) * band;
    VSum s[2];
    for (int j = j0; j < std::min(j0 + band, P.hd); ++j)
      similarity_row(row(n, 0, j), row(n, 1, j), static_cast<int>(pitch), P, row(n, 2, j), s);
    sums[2 * t] = s[0].sum();
    sums[2 * t + 1] = s[1].sum();
  });
  if (rc != FA_OK) return rc;

  const double count = static_cast<double>(P.hd) * P.wd;
  Buf<float> mean(static_cast<size_t>(2) * N);
  for (int n = 0; n < N; ++n) {
    double m[2] = {0.0, 0.0};
    for (int64_t t = 2 * static_cast<int64_t>(n) * bands; t < 2 * static_cast<int64_t>(n + 1) * bands; ++t)
      m[t % 2] += sums[t];
    for (int k = 0; k < 2; ++k) mean[2 * n + k] = static_cast<float>(m[k] / count);
  }
  const int chunk = std::max(1, CHUNK / P.wd), chunks = (P.hd + chunk - 1) / chunk;
  Buf<double> dev(static_cast<size_t>(N) * chunks);
  rc = parallel_for(static_cast<int64_t>(N) * chunks, [&](int64_t t) {
    const int n = static_cast<int>(t / chunks), j = static_cast<int>(t % chunks) * chunk;
    dev[t] = deviation(row(n, 2, j), pitch, P, std::min(chunk, P.hd - j), mean[2 * n], mean[2 * n + 1]);
  });
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    double s = 0.0;
    for (int64_t t = static_cast<int64_t>(n) * chunks; t < static_cast<int64_t>(n + 1) * chunks; ++t) s += dev[t];
    out[n] = std::pow(s / count, expo);
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// out: n doubles.
FA_API int fa_iqa_cpu_mdsi(const void* x, const void* y, const FaMdsiArgs* a, double* out) {
  using namespace fa::iqa;
  if (!x || !y || !a || !out || !(a->q > 0.0 && a->q <= 1.0)) return FA_E_ARG;
  const int C = a->c, H = a->h, W = a->w, k = a->k;
  if (a->n < 1 || (C != 1 && C != 3) || H < 1 || W < 1 || k < 1 || k > 256) return FA_E_SHAPE;
  static const double lhm[9] = {0.2989, 0.5870, 0.1140, 0.30, 0.04, -0.35, 0.34, -0.60, 0.17};
  Params p;
  p.sn = a->sn;
  p.sc = a->sc;
  p.sh = a->sh;
  p.c = C;
  p.h = H;
  p.w = W;
  p.k = k;
  p.hd = (H + k - 1) / k;
  p.wd = (W + k - 1) / k;
  for (int i = 0; i < 9; ++i) p.m[i] = static_cast<float>(lhm[i] * a->scale / (static_cast<double>(k) * k));
  const double tap = a->sobel ? 0.25 : static_cast<double>(1.0f / 3.0f);
  p.side = a->sobel ? 2.0f : 1.0f;
  p.c1 = static_cast<float>(a->c1 / (tap * tap));
  p.c2 = static_cast<float>(a->c2 / (tap * tap));
  p.c3 = static_cast<float>(a->c3);
  p.alpha = static_cast<float>(a->alpha);
  p.q = static_cast<float>(a->q);
  p.rho = static_cast<float>(a->rho);
  p.cosq = static_cast<float>(std::cos(3.14159265358979323846 * a->q));
  p.sinq = static_cast<float>(std::sin(3.14159265358979323846 * a->q));
  FA_IQA_TRY(FA_IQA_DISPATCH(a->dtype, {
    return run(static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), a->n, p,
               a->o / a->rho, out);
  }))
}

}  // extern "C"
