// HaarPSI on the CPU: tiles of the subsampled frame, streamed row by row.
//
// The arithmetic is haarpsi.cu's: the three Haar scales climb on 2x2 and 4x4
// box sums, and everything is accumulated as the distance from a perfect score
// (see there), so identical images score exactly 1. A tile keeps only the few
// rows each scale still needs, about 40 KB for both images together.

#include "gradient_args.h"
#include "iqa_cpu.h"

#include <type_traits>

namespace fa {
namespace iqa {
namespace {

constexpr int TILE_W = 240, TILE_H = 60, MIN_TILE_H = 12;
constexpr int LEFT = 8, RIGHT = 16;       // row padding: 3 / 4 samples of support, vector overrun

struct Params {
  int64_t sn, sc, sh;
  int c, h, w;          // input
  int hd, wd;           // subsampled
  float m[9];           // YIQ rows, scaled to 0..255 and by the box weight
  float C, alpha, K;    // K = 1 + exp(alpha)
};

// Eight sums of two horizontally adjacent elements.
template <typename S>
FA_INLINE vf pair_sums(const S* p) {
  float a[VL];
  for (int i = 0; i < VL; ++i) a[i] = static_cast<float>(p[2 * i]) + static_cast<float>(p[2 * i + 1]);
  return vf::load(a);
}
#if defined(FA_AVX2)
template <>
FA_INLINE vf pair_sums<float>(const float* p) {
  const __m256 s = _mm256_hadd_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(p + 8));
  return _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(s), 0xD8));
}
#endif

// Eight 2x2 sums (or eight plain samples) starting at column c of a row pair.
template <typename S, bool DOWN>
FA_INLINE vf cells(const S* a, const S* b) {
  if (!DOWN) {
    float t[VL];
    for (int i = 0; i < VL; ++i) t[i] = static_cast<float>(a[i]);
    return vf::load(t);
  }
#if defined(FA_AVX2)
  if (std::is_same<S, uint8_t>::value) {
    const __m128i one = _mm_set1_epi8(1);
    const __m128i va = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
    const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b));
    return _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(
        _mm_add_epi16(_mm_maddubs_epi16(va, one), _mm_maddubs_epi16(vb, one))));
  }
#endif
  return pair_sums(a) + pair_sums(b);
}

FA_INLINE vf distance(vf a, vf b, vf C) {
  a = vabs(a);
  b = vabs(b);
  const vf d = a - b;
  return d * d / (fmadd(a, a, C) + b * b);
}

// distance(a, b) + distance(c, d) in one division
FA_INLINE vf distances(vf a, vf b, vf c, vf d, vf C) {
  const vf p = vabs(a) - vabs(b), q = vabs(c) - vabs(d);
  const vf m = fmadd(a, a, C) + b * b, n = fmadd(c, c, C) + d * d;
  return fmadd(p * p, n, q * q * m) / (m * n);
}

// e^x - 1 for 0 <= x <= 24, to ~1e-7 of the result; NaN stays NaN
FA_INLINE vf expm1_pos(vf x) {
  const vf k = vround(x * vf(1.4426950216f));
  const vf r = fnmadd(k, vf(1.4286067653e-6f), fnmadd(k, vf(6.9314575195e-1f), x));
  vf q = fmadd(r, vf(1.3933823e-3f), vf(8.3632953e-3f));
  q = fmadd(q, r, vf(4.1666463e-2f));
  q = fmadd(q, r, vf(1.6666576e-1f));
  q = fmadd(q, r, vf(0.5f));
  q = fmadd(q * r, r, r);
  const vf s = as_float(shl<23>(to_int(k) + vi(127)));
  return fmadd(q, s, s - vf(1.0f));
}

// Haar responses from four adjacent boxes: h across rows, v across columns
struct Boxes {
  vf h, v, sum;
  FA_INLINE Boxes(const float* top, const float* bottom, int step, float w) {
    const vf tl = vf::load(top), tr = vf::load(top + step);
    const vf bl = vf::load(bottom), br = vf::load(bottom + step);
    const vf t = tl + tr, b = bl + br;
    h = (b - t) * vf(w);
    v = ((tr + br) - (tl + bl)) * vf(w);
    sum = t + b;
  }
};

struct Rows { };

template <typename S, bool RGB, bool DOWN>
void tile(const S* const* img, const S* zeros, const Params& p, int x0, int x1, int y0, int y1,
          double* sums) {
  constexpr int F = DOWN ? 2 : 1;
  const int n = x1 - x0, pitch = LEFT + n + RIGHT;
  float* mem = thread_scratch<Rows, float>(static_cast<size_t>(40) * pitch);
  const auto row = [&](int slot) { return mem + static_cast<size_t>(slot) * pitch + LEFT; };
  const auto Y = [&](int im, int r) { return row(2 * im + (r & 1)); };
  const auto IQ = [&](int im, int q, int r) { return row(4 + 4 * im + 2 * q + (r & 1)); };
  const auto S2 = [&](int im, int r) { return row(12 + 3 * im + (r + 6) % 3); };
  const auto S4 = [&](int im, int r) { return row(18 + 5 * im + (r + 10) % 5); };
  const auto D = [&](int k, int r) { return row(28 + 4 * k + (r & 3)); };
  const vf C(p.C), K(p.K), half(0.5f), ha(0.5f * p.alpha);

  // the zero padding left of the image is never written again
  const int first = std::max(x0 - 4, 0);
  if (first > x0 - 4)
    for (int s = 0; s < 12; ++s) std::fill(row(s) - LEFT, row(s), 0.0f);

  VSum num, den, flat;
  for (int j = y0 - 3; j < y1 + 4; ++j) {
    // ---- subsampled YIQ row j of both images -------------------------------
    for (int im = 0; im < 2; ++im) {
      float* oy = Y(im, j) + first - x0;
      float* oi = RGB ? IQ(im, 0, j) + first - x0 : nullptr;
      float* oq = RGB ? IQ(im, 1, j) + first - x0 : nullptr;
      const int cnt = x1 + 4 - first;
      if (j < 0 || j >= p.hd) {
        const size_t bytes = sizeof(float) * (cnt + VL);
        std::memset(oy, 0, bytes);
        if (RGB) { std::memset(oi, 0, bytes); std::memset(oq, 0, bytes); }
        continue;
      }
      const S* ra = img[im] + static_cast<int64_t>(F * j) * p.sh;
      const bool two = DOWN && F * j + 1 < p.h;
      for (int i = 0; i < cnt; i += VL) {
        const int col = F * (first + i), left = p.w - col;
        vf v[3];
        for (int ch = 0; ch < (RGB ? 3 : 1); ++ch) {
          const S* a = ra + ch * p.sc + col;
          const S* b = two ? a + p.sh : zeros;
          if (left >= F * VL) {
            v[ch] = cells<S, DOWN>(a, b);
          } else {
            S ta[2 * VL], tb[2 * VL];
            std::memset(ta, 0, sizeof ta);
            std::memset(tb, 0, sizeof tb);
            if (left > 0) {
              std::memcpy(ta, a, sizeof(S) * left);
              if (DOWN) std::memcpy(tb, b, sizeof(S) * left);
            }
            v[ch] = cells<S, DOWN>(ta, tb);
          }
        }
        if (RGB) {
          const auto mix = [&](const float* m) {
            return fmadd(vf(m[2]), v[2], fmadd(vf(m[1]), v[1], vf(m[0]) * v[0]));
          };
          mix(p.m).store(oy + i);
          mix(p.m + 3).store(oi + i);
          mix(p.m + 6).store(oq + i);
        } else {
          (vf(p.m[0]) * v[0]).store(oy + i);
        }
      }
    }

    // ---- scale 1 and chroma at row r = j - 1 -------------------------------
    {
      const int r = j - 1;
      if (r < y0 - 3) continue;
      float *dh = D(0, r), *dv = D(1, r);
      for (int c = -3; c < n + 3; c += VL) {
        const Boxes a(Y(0, r) + c, Y(0, j) + c, 1, 0.5f), b(Y(1, r) + c, Y(1, j) + c, 1, 0.5f);
        a.sum.store(S2(0, r) + c);
        b.sum.store(S2(1, r) + c);
        distance(a.h, b.h, C).store(dh + c);
        distance(a.v, b.v, C).store(dv + c);
      }
      if (RGB && r >= y0 && r < y1) {
        float* dc = D(2, r);
        const vf q(0.25f);
        for (int c = 0; c < n; c += VL) {
          const auto box = [&](int im, int k) {
            const float *t = IQ(im, k, r) + c, *b = IQ(im, k, j) + c;
            return ((vf::load(t) + vf::load(t + 1)) + (vf::load(b) + vf::load(b + 1))) * q;
          };
          distances(box(0, 0), box(1, 0), box(0, 1), box(1, 1), C).store(dc + c);
        }
      }
    }

    // ---- scale 2 at row r = j - 2 ------------------------------------------
    {
      const int r = j - 2;
      if (r < y0 - 2) continue;
      float *dh = D(0, r), *dv = D(1, r);
      for (int c = -2; c < n + 2; c += VL) {
        const Boxes a(S2(0, r - 1) + c - 1, S2(0, r + 1) + c - 1, 2, 0.25f);
        const Boxes b(S2(1, r - 1) + c - 1, S2(1, r + 1) + c - 1, 2, 0.25f);
        a.sum.store(S4(0, r - 1) + c - 1);
        b.sum.store(S4(1, r - 1) + c - 1);
        (vf::load(dh + c) + distance(a.h, b.h, C)).store(dh + c);
        (vf::load(dv + c) + distance(a.v, b.v, C)).store(dv + c);
      }
    }

    // ---- scale 3 (the weights) and the pooling at row r = j - 4 ------------
    const int r = j - 4;
    if (r < y0) continue;
    const float *dh = D(0, r), *dv = D(1, r), *dc = D(2, r);
    vf rn(0.0f), rd(0.0f), rf(0.0f);
    for (int c = 0; c < n; c += VL) {
      const Boxes a(S4(0, r - 3) + c - 3, S4(0, r + 1) + c - 3, 4, 0.125f);
      const Boxes b(S4(1, r - 3) + c - 3, S4(1, r + 1) + c - 3, 4, 0.125f);
      const vf wh = vmax(vabs(a.h), vabs(b.h)), wv = vmax(vabs(a.v), vabs(b.v));
      // the weighted terms x / (x + K) over one common denominator
      const vf xh = expm1_pos(ha * vf::load(dh + c)), xv = expm1_pos(ha * vf::load(dv + c));
      const vf eh = xh + K, ev = xv + K;
      const vf hv = xh * ev, vh = xv * eh;
      vf w = wh + wv, t = fmadd(wh, hv, wv * vh), f = hv + vh, e = eh * ev;
      if (RGB) {
        const vf xc = expm1_pos(ha * vf::load(dc + c)), ec = xc + K, xe = xc * e;
        t = fmadd(t, ec, half * w * xe);
        f = fmadd(f, ec, xe);
        e = e * ec;
      }
      const vf inv = vf(1.0f) / e;
      t = t * inv;
      f = mask_and(w <= vf(0.0f), f * inv);      // only used if every weight is zero
      if (c + VL > n) {
        const vf m = first_n(n - c);
        t = mask_and(m, t);
        w = mask_and(m, w);
        f = mask_and(m, f);
      }
      rn += t;
      rd += w;
      rf += f;
    }
    num.add(rn);
    den.add(rd);
    flat.add(rf);
  }
  sums[0] = num.sum();
  sums[1] = den.sum();
  sums[2] = flat.sum();
}

template <typename S>
int run(const S* x, const S* y, int N, const Params& p, bool down, double alpha, double* out) {
  const int tx = std::max(1, (p.wd + TILE_W / 2) / TILE_W);
  // shorter tiles when there would not be two for every thread
  const int64_t rows = static_cast<int64_t>(p.hd) * tx * N / (3 * num_threads());
  const int th = static_cast<int>(std::min<int64_t>(std::max<int64_t>(rows, MIN_TILE_H), TILE_H));
  const int ty = std::max(1, (p.hd + th / 2) / th);
  const int per = tx * ty;
  Buf<double> sums(static_cast<size_t>(3) * N * per);
  const S zeros[2 * VL] = {};
  const int rc = parallel_for(static_cast<int64_t>(N) * per, [&](int64_t t) {
    const int im = static_cast<int>(t / per), k = static_cast<int>(t % per);
    const auto cut = [](int size, int parts, int i, int align) {
      return i == parts ? size : static_cast<int>(static_cast<int64_t>(size) * i / parts) / align * align;
    };
    const int x0 = cut(p.wd, tx, k % tx, VL), x1 = cut(p.wd, tx, k % tx + 1, VL);
    const int y0 = cut(p.hd, ty, k / tx, 1), y1 = cut(p.hd, ty, k / tx + 1, 1);
    const S* img[2] = {x + im * p.sn, y + im * p.sn};
    double* s = &sums[3 * t];
    if (p.c == 3 && down) tile<S, true, true>(img, zeros, p, x0, x1, y0, y1, s);
    else if (p.c == 3) tile<S, true, false>(img, zeros, p, x0, x1, y0, y1, s);
    else if (down) tile<S, false, true>(img, zeros, p, x0, x1, y0, y1, s);
    else tile<S, false, false>(img, zeros, p, x0, x1, y0, y1, s);
  });
  if (rc != FA_OK) return rc;
  const double maps = p.c == 3 ? 3.0 : 2.0, dscale = p.c == 3 ? 1.5 : 1.0;
  for (int i = 0; i < N; ++i) {
    double v[3] = {0.0, 0.0, 0.0};
    for (int k = 0; k < 3 * per; ++k) v[k % 3] += sums[3 * static_cast<size_t>(i) * per + k];
    const double t = v[1] > 0.0 ? v[0] / (v[1] * dscale) : v[2] / (maps * p.hd * p.wd);
    const double l = 1.0 + std::log((1.0 - t) / (1.0 + t * std::exp(alpha))) / alpha;
    out[i] = std::min(l * l, 1.0);
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// out: n doubles.
FA_API int fa_iqa_cpu_haarpsi(const void* x, const void* y, const FaHaarpsiArgs* a, double* out) {
  using namespace fa::iqa;
  if (!x || !y || !a || !out || !(a->alpha > 0.0) || a->alpha > 24.0) return FA_E_ARG;
  const int C = a->c, H = a->h, W = a->w;
  const bool subsample = a->subsample != 0;
  if (a->n < 1 || (C != 1 && C != 3) || H < 1 || W < 1) return FA_E_SHAPE;
  static const double yiq[9] = {0.299, 0.587, 0.114, 0.596, -0.274, -0.322, 0.211, -0.523, 0.312};
  Params p;
  p.sn = a->sn;
  p.sc = a->sc;
  p.sh = a->sh;
  p.c = C;
  p.h = H;
  p.w = W;
  p.hd = subsample ? (H + 1) / 2 : H;
  p.wd = subsample ? (W + 1) / 2 : W;
  const double f = a->scale * (subsample ? 0.25 : 1.0);
  for (int i = 0; i < 9; ++i) p.m[i] = static_cast<float>(f * (C == 3 ? yiq[i] : 1.0));
  p.C = static_cast<float>(a->C);
  p.alpha = static_cast<float>(a->alpha);
  p.K = static_cast<float>(1.0 + std::exp(a->alpha));
  FA_IQA_TRY(FA_IQA_DISPATCH(a->dtype, {
    return run(static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), a->n, p,
               subsample, a->alpha, out);
  }))
}

}  // extern "C"
