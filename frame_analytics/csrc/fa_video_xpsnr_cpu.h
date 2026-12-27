// XPSNR (ffmpeg vf_xpsnr.c), CPU: the integer block statistics.
//
// A task is a band of rows (at most one block row high) through a run of
// consecutive frames: the original's rows it just read are the next frame's
// history, so a clip is read from memory once.  Rows are filtered with their
// sums kept in a three-row ring; 16-bit lanes where the bit depth allows.
// Anything but uint8 / uint16 is quantised to uint16 rows on the way in.

#ifndef FRAME_ANALYTICS_VIDEO_XPSNR_CPU_H
#define FRAME_ANALYTICS_VIDEO_XPSNR_CPU_H

#include "fa_video_pool.h"
#include "fa_video_xpsnr.h"

#include <cstring>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
namespace xps {

enum { DT_U8 = 0, DT_U16 = 1, DT_I32 = 2, DT_F32 = 3 };

inline int64_t elem_size(int dt) { return dt == DT_U8 ? 1 : dt == DT_U16 ? 2 : 4; }

// ---- input ------------------------------------------------------------------

inline uint32_t or_row(const uint8_t* p, int w) {
  uint32_t m = 0;
  for (int i = 0; i < w; i++) m |= p[i];
  return m;
}
inline uint32_t or_row(const uint16_t* p, int w) {
  uint16_t m = 0;
  for (int i = 0; i < w; i++) m = (uint16_t)(m | p[i]);
  return m;
}
inline uint32_t quant_row(const uint32_t* p, int w, int, uint16_t* d) {
  uint32_t m = 0;
  for (int i = 0; i < w; i++) {
    m |= p[i];
    d[i] = (uint16_t)p[i];
  }
  return m;
}
// round((double)x * mx), half to even
inline uint32_t quant_row(const float* p, int w, int mx, uint16_t* d) {
  uint32_t m = 0;
  int i = 0;
#if defined(__AVX2__)
  const __m256d q = _mm256_set1_pd((double)mx);
  __m128i any = _mm_setzero_si128();
  for (; i + 8 <= w; i += 8) {
    const __m128i a = _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p + i)), q));
    const __m128i b =
        _mm256_cvtpd_epi32(_mm256_mul_pd(_mm256_cvtps_pd(_mm_loadu_ps(p + i + 4)), q));
    any = _mm_or_si128(any, _mm_or_si128(a, b));
    _mm_storeu_si128((__m128i*)(d + i), _mm_packus_epi32(a, b));
  }
  alignas(16) uint32_t t[4];
  _mm_store_si128((__m128i*)t, any);
  m = t[0] | t[1] | t[2] | t[3];
#endif
  for (; i < w; i++) {
    const double v = std::nearbyint((double)p[i] * (double)mx);
    if (!(v >= 0.0 && v <= (double)mx)) {
      m |= 0x80000000u;
      d[i] = 0;
    } else {
      d[i] = (uint16_t)v;
      m |= d[i];
    }
  }
  return m;
}

// rows [y0, y1) of a plane; row(y) is valid only inside
template <typename T>
struct Rows {
  const T* p = nullptr;
  int64_t rs = 0;
  int y0 = 0;
  const T* row(int y) const { return p + (int64_t)(y - y0) * rs; }
};

struct Job {
  const unsigned char *org, *rec, *m1, *m2;   // m1 / m2 may be null: zeros
  int dt, n, h, w;
  int64_t ofs, ors, rfs, rrs;
  int b, ds, order, mx;
  int nbx, nby;
};

// ---- block sums of one row -----------------------------------------------------

#if defined(__AVX2__)
alignas(32) const int16_t kTail[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                       -1, -1, -1, -1, -1, 0,  0,  0,  0,  0,  0,
                                       0,  0,  0,  0,  0,  0,  0,  0,  0,  0};
inline uint64_t hsum32(__m256i v) {
  const __m256i z = _mm256_setzero_si256();
  const __m256i s = _mm256_add_epi64(_mm256_unpacklo_epi32(v, z), _mm256_unpackhi_epi32(v, z));
  const __m128i q = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
  return (uint64_t)_mm_cvtsi128_si64(q) + (uint64_t)_mm_extract_epi64(q, 1);
}
inline __m256i load16(const uint8_t* p) {
  return _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
}
inline __m256i load16(const uint16_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

// the row's per-pixel terms are 16-bit: d (signed difference), sa, ta
// (magnitudes below 2^15); every array has 16 spare entries at its end
inline void sum_row16(const int16_t* d, const int16_t* sa, const int16_t* ta, int w, int b,
                      uint64_t* acc) {
  const __m256i one = _mm256_set1_epi16(1);
  for (int x = 0; x < w; x += b, acc += 3) {
    const int e = std::min(x + b, w);
    __m256i s0 = _mm256_setzero_si256(), s1 = s0, s2 = s0;
    for (int i = x; i < e; i += 16) {
      __m256i vd = _mm256_loadu_si256((const __m256i*)(d + i));
      __m256i va = _mm256_loadu_si256((const __m256i*)(sa + i));
      __m256i vt = _mm256_loadu_si256((const __m256i*)(ta + i));
      if (e - i < 16) {
        const __m256i m = _mm256_loadu_si256((const __m256i*)(kTail + 16 - (e - i)));
        vd = _mm256_and_si256(vd, m);
        va = _mm256_and_si256(va, m);
        vt = _mm256_and_si256(vt, m);
      }
      s0 = _mm256_add_epi32(s0, _mm256_madd_epi16(vd, vd));
      s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(va, one));
      s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(vt, one));
    }
    acc[0] += hsum32(s0);
    acc[1] += hsum32(s1);
    acc[2] += hsum32(s2);
  }
}
#endif

inline void sum_row32(const int32_t* d, const int32_t* sa, const int32_t* ta, int w, int b,
                      uint64_t* acc) {
  for (int x = 0; x < w; x += b, acc += 3) {
    const int e = std::min(x + b, w);
    uint64_t s0 = 0, s1 = 0, s2 = 0;
    for (int i = x; i < e; i++) s0 += (uint64_t)((int64_t)d[i] * d[i]);
    for (int i = x; i < e; i++) s1 += (uint32_t)sa[i];
    for (int i = x; i < e; i++) s2 += (uint32_t)ta[i];
    acc[0] += s0;
    acc[1] += s1;
    acc[2] += s2;
  }
}

// ---- 3x3 high-pass, up to 2048x1152 ----------------------------------------------

// G = 2c + l + r at the interior columns: the high-pass 12c - 2(l+r+u+d) -
// corners is then 16c - 2G(y) - G(y-1) - G(y+1)
template <typename T, typename I>
void gather_row(const T* p, int w, I* g) {
  int x = 1;
#if defined(__AVX2__)
  if (sizeof(I) == 2)
    for (; x + 17 <= w; x += 16) {
      const __m256i c = load16(p + x), l = load16(p + x - 1), r = load16(p + x + 1);
      _mm256_storeu_si256((__m256i*)(g + x),
                          _mm256_add_epi16(_mm256_add_epi16(c, c), _mm256_add_epi16(l, r)));
    }
#endif
  for (; x < w - 1; x++) g[x] = (I)(2 * (int)p[x] + (int)p[x - 1] + (int)p[x + 1]);
}

// one row's terms; gu / gd null on the first / last row (no spatial activity)
template <typename T, typename I>
void terms_row(const T* o, const T* r, const T* p1, const T* p2, const I* gu, const I* gm,
               const I* gd, int w, int order, I* d, I* sa, I* ta) {
  int x = 0;
  const bool in = gu && gd;
#if defined(__AVX2__)
  if (sizeof(I) == 2)
    for (; x + 16 <= w; x += 16) {
      const __m256i c = load16(o + x);
      _mm256_storeu_si256((__m256i*)(d + x), _mm256_sub_epi16(c, load16(r + x)));
      if (order == 1) {
        _mm256_storeu_si256((__m256i*)(ta + x),
                            _mm256_abs_epi16(_mm256_sub_epi16(c, load16(p1 + x))));
      } else if (order == 2) {
        const __m256i q = load16(p1 + x);
        _mm256_storeu_si256(
            (__m256i*)(ta + x),
            _mm256_abs_epi16(_mm256_sub_epi16(_mm256_add_epi16(c, load16(p2 + x)),
                                              _mm256_add_epi16(q, q))));
      }
      if (in) {
        const __m256i m = _mm256_loadu_si256((const __m256i*)(gm + x));
        const __m256i s = _mm256_add_epi16(_mm256_loadu_si256((const __m256i*)(gu + x)),
                                           _mm256_loadu_si256((const __m256i*)(gd + x)));
        const __m256i f = _mm256_sub_epi16(_mm256_slli_epi16(c, 4),
                                           _mm256_add_epi16(_mm256_add_epi16(m, m), s));
        _mm256_storeu_si256((__m256i*)(sa + x), _mm256_abs_epi16(f));
      }
    }
#endif
  for (int i = x; i < w; i++) d[i] = (I)((int)o[i] - (int)r[i]);
  if (order == 1)
    for (int i = x; i < w; i++) ta[i] = (I)std::abs((int)o[i] - (int)p1[i]);
  else if (order == 2)
    for (int i = x; i < w; i++) ta[i] = (I)std::abs((int)o[i] - 2 * (int)p1[i] + (int)p2[i]);
  if (in) {
    for (int i = x; i < w; i++)
      sa[i] = (I)std::abs(16 * (int)o[i] - 2 * (int)gm[i] - (int)gu[i] - (int)gd[i]);
    sa[0] = sa[w - 1] = 0;
  } else {
    std::memset(sa, 0, sizeof(I) * (size_t)w);
  }
}

inline void sum_terms(const int16_t* d, const int16_t* sa, const int16_t* ta, int w, int b,
                      uint64_t* acc) {
#if defined(__AVX2__)
  sum_row16(d, sa, ta, w, b, acc);
#else
  for (int x = 0; x < w; x += b, acc += 3) {
    const int e = std::min(x + b, w);
    int32_t s0 = 0, s1 = 0, s2 = 0;   // one row of a block: far below 2^31
    for (int i = x; i < e; i++) s0 += (int32_t)d[i] * d[i];
    for (int i = x; i < e; i++) s1 += sa[i];
    for (int i = x; i < e; i++) s2 += ta[i];
    acc[0] += (uint32_t)s0;
    acc[1] += (uint32_t)s1;
    acc[2] += (uint32_t)s2;
  }
#endif
}
inline void sum_terms(const int32_t* d, const int32_t* sa, const int32_t* ta, int w, int b,
                      uint64_t* acc) {
  sum_row32(d, sa, ta, w, b, acc);
}

struct Scratch {
  std::vector<int16_t> i16;
  std::vector<int32_t> i32;
  std::vector<uint16_t> q[4];     // quantised rows: current original, history, decoded
  std::vector<uint16_t> zero;
};
inline Scratch& scratch() {
  thread_local Scratch s;
  return s;
}
inline int16_t* tmp(Scratch& s, size_t n, int16_t) {
  if (s.i16.size() < n) s.i16.resize(n);
  return s.i16.data();
}
inline int32_t* tmp(Scratch& s, size_t n, int32_t) {
  if (s.i32.size() < n) s.i32.resize(n);
  return s.i32.data();
}

// rows [y0, y1) of one frame, all in one block row; acc: its (nbx, 3) sums
template <typename T, typename I>
void band_full(const Job& J, const Rows<T>& o, const Rows<T>& r, const Rows<T>& p1,
               const Rows<T>& p2, int y0, int y1, uint64_t* acc) {
  const int w = J.w, h = J.h;
  const size_t st = (size_t)w + 32;
  I* base = tmp(scratch(), 6 * st, I());
  I* g[3] = {base, base + st, base + 2 * st};
  I *d = base + 3 * st, *sa = base + 4 * st, *ta = base + 5 * st;
  std::memset(d, 0, 3 * st * sizeof(I));
  if (w < 3 || h < 3) {
    for (int y = y0; y < y1; y++) {
      terms_row<T, I>(o.row(y), r.row(y), p1.row(y), p2.row(y), nullptr, nullptr, nullptr, w,
                      J.order, d, sa, ta);
      sum_terms(d, sa, ta, w, J.b, acc);
    }
    return;
  }
  if (y0 > 0) gather_row(o.row(y0 - 1), w, g[(y0 + 2) % 3]);
  gather_row(o.row(y0), w, g[y0 % 3]);
  for (int y = y0; y < y1; y++) {
    if (y + 1 < h) gather_row(o.row(y + 1), w, g[(y + 1) % 3]);
    terms_row<T, I>(o.row(y), r.row(y), p1.row(y), p2.row(y), y > 0 ? g[(y + 2) % 3] : nullptr,
                    g[y % 3], y + 1 < h ? g[(y + 1) % 3] : nullptr, w, J.order, d, sa, ta);
    sum_terms(d, sa, ta, w, J.b, acc);
  }
}

// ---- 6x6 high-pass on 2x2 cells, above 2048x1152 ------------------------------------

// A row of samples with two zeros before it and at least four after (what
// ffmpeg reads past an odd edge counts as 0 here).  Per cell of two columns:
//   C = p[x] + p[x+1],  N = p[x-1] + p[x+2],  F = p[x-2] + p[x+3]
// and the filter is 12C - 3N - F on the cell's own two rows (A), -3C - 2N - F
// one row out (B), -C - N two rows out (D).
template <typename T>
void cells_row(const T* p, int w, int mx, int32_t* pad, int32_t* A, int32_t* B, int32_t* D,
               int32_t* S) {
  const int nc = (w + 1) / 2;
#if defined(__AVX2__)
  if (mx <= 32767) {
    int16_t* q = (int16_t*)pad + 16;
    int x = 0;
    for (; x + 16 <= w; x += 16) _mm256_storeu_si256((__m256i*)(q + x), load16(p + x));
    for (; x < w; x++) q[x] = (int16_t)p[x];
    std::memset(q - 2, 0, 4);
    std::memset(q + w, 0, 40);
    auto pr = [](int a, int b) { return _mm256_set1_epi32((int)(((uint32_t)b << 16) | (uint16_t)a)); };
    const __m256i a0 = pr(-1, -3), a1 = pr(12, 12), a2 = pr(-3, -1);
    const __m256i b0 = pr(-1, -2), b1 = pr(-3, -3), b2 = pr(-2, -1);
    const __m256i d0 = pr(0, -1), d1 = pr(-1, -1), d2 = pr(-1, 0), one = pr(1, 1);
    for (int i = 0; i < nc; i += 8) {
      const __m256i l = _mm256_loadu_si256((const __m256i*)(q + 2 * i - 2));
      const __m256i c = _mm256_loadu_si256((const __m256i*)(q + 2 * i));
      const __m256i r = _mm256_loadu_si256((const __m256i*)(q + 2 * i + 2));
      auto comb = [&](__m256i u, __m256i v, __m256i t) {
        return _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(l, u), _mm256_madd_epi16(c, v)),
                                _mm256_madd_epi16(r, t));
      };
      _mm256_storeu_si256((__m256i*)(A + i), comb(a0, a1, a2));
      _mm256_storeu_si256((__m256i*)(B + i), comb(b0, b1, b2));
      _mm256_storeu_si256((__m256i*)(D + i), comb(d0, d1, d2));
      _mm256_storeu_si256((__m256i*)(S + i), _mm256_madd_epi16(c, one));
    }
    return;
  }
#endif
  (void)mx;
  int32_t* q = pad + 16;
  for (int x = 0; x < w; x++) q[x] = (int32_t)p[x];
  q[-1] = q[-2] = 0;
  std::memset(q + w, 0, 8 * sizeof(int32_t));
  for (int i = 0; i < nc; i++) {
    const int32_t* v = q + 2 * i;
    const int32_t C = v[0] + v[1], N = v[-1] + v[2], F = v[-2] + v[3];
    A[i] = 12 * C - 3 * N - F;
    B[i] = -3 * C - 2 * N - F;
    D[i] = -C - N;
    S[i] = C;
  }
}

template <typename T>
void cells_sum(const T* p, int w, int32_t k, int32_t* S) {   // S += k * (p[2i] + p[2i+1])
  const int nc = w / 2;
  for (int i = 0; i < nc; i++) S[i] += k * ((int32_t)p[2 * i] + (int32_t)p[2 * i + 1]);
  if (w & 1) S[nc] += k * (int32_t)p[w - 1];
}

inline uint64_t sum_abs(const int32_t* v, int n) {
  uint32_t s = 0;                 // one row of cells of a block: below 2^32
  for (int i = 0; i < n; i++) s += (uint32_t)std::abs(v[i]);
  return s;
}
template <typename T>
uint64_t sum_sq(const T* a, const T* b, int n, int mx) {
  // n <= 512, a row of a block, so 32-bit lanes hold 12-bit samples' squares
  uint64_t s = 0;
  int i = 0;
#if defined(__AVX2__)
  if (mx <= 4095) {
    __m256i v = _mm256_setzero_si256();
    for (; i + 16 <= n; i += 16) {
      const __m256i d = _mm256_sub_epi16(load16(a + i), load16(b + i));
      v = _mm256_add_epi32(v, _mm256_madd_epi16(d, d));
    }
    s = hsum32(v);
  }
#else
  if (mx <= 2047) {
    uint32_t t = 0;
    for (; i < n; i++) t += (uint32_t)(((int)a[i] - (int)b[i]) * ((int)a[i] - (int)b[i]));
    s = t;
  }
#endif
  for (; i < n; i++) {
    const int64_t d = (int64_t)a[i] - (int64_t)b[i];
    s += (uint64_t)(d * d);
  }
  return s;
}

template <typename T>
void band_ds(const Job& J, const Rows<T>& o, const Rows<T>& r, const Rows<T>& p1,
             const Rows<T>& p2, int y0, int y1, uint64_t* acc) {
  const int w = J.w, h = J.h, nc = (w + 1) / 2;
  const size_t st = (size_t)nc + 16;
  int32_t* buf = tmp(scratch(), 14 * st + (size_t)w + 64, int32_t());
  int32_t *A = buf, *B = buf + st, *D = buf + 2 * st, *S = buf + 3 * st;
  int32_t* pad = buf + 14 * st;
  // per pair of rows: what it adds to its own cells, to the cells above (as
  // their rows +2, +3) and below (as their rows -2, -1), and the 2x2 sums
  struct P { int32_t *own, *up, *down, *sum; } P0, P1;
  P0 = {buf + 4 * st, buf + 5 * st, buf + 6 * st, buf + 7 * st};
  P1 = {buf + 8 * st, buf + 9 * st, buf + 10 * st, buf + 11 * st};
  int32_t *down_prev = buf + 12 * st, *f = buf + 13 * st;
  auto pair = [&](int y, P& q) {
    if (y >= h || y < 0) {
      for (int32_t* v : {q.own, q.up, q.down, q.sum}) std::memset(v, 0, st * sizeof(int32_t));
      return;
    }
    cells_row(o.row(y), w, J.mx, pad, q.own, q.up, q.down, q.sum);        // A, B, D, S
    if (y + 1 < h) {
      cells_row(o.row(y + 1), w, J.mx, pad, A, B, D, S);
      for (int i = 0; i < nc; i++) {
        q.own[i] += A[i];
        q.up[i] += D[i];
        q.down[i] += B[i];
        q.sum[i] += S[i];
      }
    }
  };
  pair(y0 - 2, P1);
  std::memcpy(down_prev, P1.down, sizeof(int32_t) * (size_t)nc);
  pair(y0, P0);
  for (int y = y0; y < y1; y += 2) {
    pair(y + 2, P1);
    if (y >= 2 && y < h - 2) {
      for (int i = 0; i < nc; i++) f[i] = down_prev[i] + P0.own[i] + P1.up[i];
      f[0] = 0;
      for (int i = nc - 1; i >= 0 && 2 * i >= w - 2; i--) f[i] = 0;
      for (int i = 0, x = 0; x < w; i++, x += J.b)
        acc[3 * i + 1] += sum_abs(f + x / 2, (std::min(J.b, w - x) + 1) / 2);
    }
    if (J.order) {
      for (int k = 0; k < 2 && y + k < h; k++) {
        cells_sum(p1.row(y + k), w, J.order == 2 ? -2 : -1, P0.sum);
        if (J.order == 2) cells_sum(p2.row(y + k), w, 1, P0.sum);
      }
      for (int i = 0, x = 0; x < w; i++, x += J.b)
        acc[3 * i + 2] += sum_abs(P0.sum + x / 2, (std::min(J.b, w - x) + 1) / 2);
    }
    for (int k = 0; k < 2 && y + k < std::min(h, y1); k++)
      for (int i = 0, x = 0; x < w; i++, x += J.b)
        acc[3 * i] += sum_sq(o.row(y + k) + x, r.row(y + k) + x, std::min(J.b, w - x), J.mx);
    std::swap(down_prev, P0.down);
    std::swap(P0, P1);
  }
}

// ---- driver ---------------------------------------------------------------------------

template <typename T>
void band(const Job& J, const Rows<T>& o, const Rows<T>& r, const Rows<T>& p1, const Rows<T>& p2,
          int y0, int y1, uint64_t* acc) {
  if (J.ds)
    band_ds<T>(J, o, r, p1, p2, y0, y1, acc);
  else if (J.mx <= 2047)
    band_full<T, int16_t>(J, o, r, p1, p2, y0, y1, acc);
  else
    band_full<T, int32_t>(J, o, r, p1, p2, y0, y1, acc);
}

// rows [y0, y1) (inside one block row) of the frames [f0, f1)
// -> acc (f1 - f0, stride nblk * 3).  False: a sample exceeds the bit depth.
template <typename T>
bool run_direct(const Job& J, int f0, int f1, int y0, int y1, uint64_t* acc, size_t fstride) {
  const T *org = (const T*)J.org, *rec = (const T*)J.rec;
  Scratch& S = scratch();
  const size_t zn = ((size_t)J.w * sizeof(T) + 1) / 2 + 1;
  if (S.zero.size() < zn) S.zero.assign(zn, 0);
  uint32_t any = 0;
  const bool chk = J.mx < (sizeof(T) == 1 ? 255 : 65535);
  auto hist = [&](int g) {        // frame g of the original, g >= -2
    if (g >= 0) return Rows<T>{org + (int64_t)g * J.ofs, J.ors, 0};
    const T* m = (const T*)(g == -1 ? J.m1 : J.m2);
    return m ? Rows<T>{m, J.w, 0} : Rows<T>{(const T*)S.zero.data(), 0, 0};
  };
  for (int f = f0; f < f1; f++) {
    const Rows<T> o{org + (int64_t)f * J.ofs, J.ors, 0}, r{rec + (int64_t)f * J.rfs, J.rrs, 0};
    if (chk)
      for (int y = y0; y < y1; y++) any |= or_row(o.row(y), J.w) | or_row(r.row(y), J.w);
    band<T>(J, o, r, hist(f - 1), hist(f - 2), y0, y1, acc + (size_t)(f - f0) * fstride);
  }
  return any <= (uint32_t)J.mx;
}

template <typename T>
bool run_quant(const Job& J, int f0, int f1, int y0, int y1, uint64_t* acc, size_t fstride) {
  const T *org = (const T*)J.org, *rec = (const T*)J.rec;
  Scratch& S = scratch();
  const int w = J.w, H = J.ds ? 3 : 1;
  const int a0 = std::max(0, y0 - (J.ds ? 2 : 1)), a1 = std::min(J.h, y1 + H);
  const size_t st = (size_t)w + 16, sz = (size_t)(a1 - a0) * st;
  for (auto& q : S.q)
    if (q.size() < sz) q.resize(sz);
  uint32_t any = 0;
  uint16_t *cur = S.q[0].data(), *h1 = S.q[1].data(), *h2 = S.q[2].data(), *rq = S.q[3].data();
  auto fill = [&](const T* p, int64_t rs, int r0, int r1, uint16_t* d) {
    uint32_t m = 0;
    for (int y = r0; y < r1; y++) m |= quant_row(p + (int64_t)y * rs, w, J.mx, d + (size_t)(y - a0) * st);
    return m;
  };
  auto hist = [&](int g, uint16_t* d) {
    if (g >= 0) {
      fill(org + (int64_t)g * J.ofs, J.ors, y0, y1, d);
    } else if (const T* m = (const T*)(g == -1 ? J.m1 : J.m2)) {
      fill(m, w, y0, y1, d);
    } else {
      std::memset(d, 0, sz * sizeof(uint16_t));
    }
  };
  if (J.order >= 1) hist(f0 - 1, h1);
  if (J.order == 2) hist(f0 - 2, h2);
  for (int f = f0; f < f1; f++) {
    any |= fill(org + (int64_t)f * J.ofs, J.ors, a0, a1, cur);
    any |= fill(rec + (int64_t)f * J.rfs, J.rrs, y0, y1, rq);
    if (any > (uint32_t)J.mx) return false;
    const Rows<uint16_t> o{cur, (int64_t)st, a0}, r{rq, (int64_t)st, a0}, p1{h1, (int64_t)st, a0},
        p2{h2, (int64_t)st, a0};
    band<uint16_t>(J, o, r, p1, p2, y0, y1, acc + (size_t)(f - f0) * fstride);
    uint16_t* t = h2;
    h2 = h1;
    h1 = cur;
    cur = t;
  }
  return true;
}

inline bool run_rows(const Job& J, int f0, int f1, int y0, int y1, uint64_t* acc,
                     size_t fstride) {
  switch (J.dt) {
    case DT_U8: return run_direct<uint8_t>(J, f0, f1, y0, y1, acc, fstride);
    case DT_U16: return run_direct<uint16_t>(J, f0, f1, y0, y1, acc, fstride);
    case DT_I32: return run_quant<uint32_t>(J, f0, f1, y0, y1, acc, fstride);
    default: return run_quant<float>(J, f0, f1, y0, y1, acc, fstride);
  }
}

template <typename T>
uint64_t sse_rows(const T* a, const T* c, int64_t as, int64_t cs, int bh, int bw, int mx,
                  bool check, uint32_t& any) {
  uint64_t s = 0;
  for (int y = 0; y < bh; y++) {
    const T *p = a + (int64_t)y * as, *q = c + (int64_t)y * cs;
    if (check) any |= or_row(p, bw) | or_row(q, bw);
    for (int x = 0; x < bw; x += 512) s += sum_sq(p + x, q + x, std::min(512, bw - x), mx);
  }
  return s;
}

}  // namespace xps
}  // namespace

extern "C" {

// The CPU twin of fav_cuda_xpsnr_luma: same arguments and output, plus
// FA_E_ARG when a sample exceeds max_val (= 2^k - 1).
FA_API int fav_cpu_xpsnr_luma(const void* org, const void* rec, const void* m1, const void* m2,
                              int dtype, int n, int h, int w, int64_t ofs, int64_t ors,
                              int64_t rfs, int64_t rrs, int b, int ds, int order, int max_val,
                              uint64_t* out) {
  using namespace xps;
  try {
    if (!org || !rec || !out) return FA_E_ARG;
    if (n <= 0 || h <= 0 || w <= 0 || b < 4 || (b & 3)) return FA_E_SHAPE;
    if (dtype < 0 || dtype > 3) return FA_E_DTYPE;
    Job J;
    J.org = (const unsigned char*)org;
    J.rec = (const unsigned char*)rec;
    J.m1 = (const unsigned char*)m1;
    J.m2 = (const unsigned char*)m2;
    J.dt = dtype;
    J.n = n; J.h = h; J.w = w;
    J.ofs = ofs; J.ors = ors; J.rfs = rfs; J.rrs = rrs;
    J.b = b; J.ds = ds; J.order = order; J.mx = max_val;
    J.nbx = (w + b - 1) / b;
    J.nby = (h + b - 1) / b;
    const size_t nblk = (size_t)J.nbx * J.nby;
    fav::Pool& pl = fav::pool();
    const int T = std::max(1, pl.threads());
    // about three tasks per thread, none below ~32k samples.  Runs of frames
    // stay long (each start re-reads its history from memory), so split block
    // rows into `sub` bands first; bands of one block row sum into separate
    // copies of the output.
    const int64_t total = (int64_t)n * h * w;
    const int64_t want = std::max<int64_t>(1, std::min<int64_t>(3 * (int64_t)T, total >> 15));
    const int runs = (int)std::min<int64_t>(std::min(n, 4), std::max<int64_t>(1, want / (2 * J.nby)));
    int sub = (int)std::min<int64_t>(4, std::max<int64_t>(1, want / ((int64_t)runs * J.nby)));
    sub = std::min(sub, std::max(1, b / 16));
    const int band_h = ((b + sub - 1) / sub + 3) & ~3;
    const int units = runs * J.nby * sub;
    const int tasks = (int)std::min<int64_t>(units, want);
    std::vector<uint64_t> extra;
    if (sub > 1) extra.assign((size_t)(sub - 1) * n * nblk * 3, 0);
    std::memset(out, 0, sizeof(uint64_t) * (size_t)n * nblk * 3);
    std::atomic<int> bad{0};
    pl.run(tasks, [&](int t) {
      const int u0 = (int)((int64_t)units * t / tasks), u1 = (int)((int64_t)units * (t + 1) / tasks);
      for (int u = u0; u < u1; u++) {
        const int run = u / (J.nby * sub), q = u % (J.nby * sub), j = q / sub, k = q % sub;
        const int f0 = (int)((int64_t)n * run / runs), f1 = (int)((int64_t)n * (run + 1) / runs);
        const int ye = std::min(h, (j + 1) * b);
        const int y0 = std::min(ye, j * b + k * band_h), y1 = std::min(ye, y0 + band_h);
        if (y0 >= y1 || f0 >= f1) continue;
        uint64_t* o = k ? extra.data() + (size_t)(k - 1) * n * nblk * 3 : out;
        o += ((size_t)f0 * nblk + (size_t)j * J.nbx) * 3;
        if (!run_rows(J, f0, f1, y0, y1, o, nblk * 3)) bad.store(1, std::memory_order_relaxed);
      }
    });
    if (bad.load()) return FA_E_ARG;
    for (int k = 1; k < sub; k++) {
      const uint64_t* e = extra.data() + (size_t)(k - 1) * n * nblk * 3;
      for (size_t i = 0; i < (size_t)n * nblk * 3; i++) out[i] += e[i];
    }
    return FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

// SSE of the bh x bw blocks of one plane (chroma): out (n, blocks)
FA_API int fav_cpu_xpsnr_sse(const void* org, const void* rec, int dtype, int n, int h, int w,
                             int64_t ofs, int64_t ors, int64_t rfs, int64_t rrs, int bh, int bw,
                             int max_val, uint64_t* out) {
  using namespace xps;
  try {
    if (!org || !rec || !out) return FA_E_ARG;
    if (n <= 0 || h <= 0 || w <= 0 || bh <= 0 || bw <= 0) return FA_E_SHAPE;
    if (dtype < 0 || dtype > 3) return FA_E_DTYPE;
    const int nbx = (w + bw - 1) / bw, nby = (h + bh - 1) / bh;
    const int units = n * nby;
    fav::Pool& pl = fav::pool();
    const int tasks = (int)std::min<int64_t>(
        units, std::max<int64_t>(1, std::min<int64_t>(3 * (int64_t)std::max(1, pl.threads()),
                                                      ((int64_t)n * h * w) >> 16)));
    std::atomic<int> bad{0};
    pl.run(tasks, [&](int t) {
      uint32_t any = 0;
      Scratch& S = scratch();
      for (int u = (int)((int64_t)units * t / tasks); u < (int)((int64_t)units * (t + 1) / tasks);
           u++) {
        const int f = u / nby, j = u % nby;
        const int y0 = j * bh, nr = std::min(bh, h - y0);
        uint64_t* o = out + ((size_t)f * nby + j) * nbx;
        const int64_t oa = (int64_t)f * ofs + (int64_t)y0 * ors;
        const int64_t ra = (int64_t)f * rfs + (int64_t)y0 * rrs;
        for (int i = 0; i < nbx; i++) o[i] = 0;
        if (dtype == DT_U8 || dtype == DT_U16) {
          for (int i = 0; i < nbx; i++) {
            const int x = i * bw, nc = std::min(bw, w - x);
            o[i] = dtype == DT_U8
                       ? sse_rows((const uint8_t*)org + oa + x, (const uint8_t*)rec + ra + x, ors,
                                  rrs, nr, nc, max_val, max_val < 255, any)
                       : sse_rows((const uint16_t*)org + oa + x, (const uint16_t*)rec + ra + x,
                                  ors, rrs, nr, nc, max_val, max_val < 65535, any);
          }
          continue;
        }
        for (int k = 0; k < 2; k++)
          if (S.q[k].size() < (size_t)w + 16) S.q[k].resize((size_t)w + 16);
        for (int y = 0; y < nr; y++) {
          uint16_t *a = S.q[0].data(), *c = S.q[1].data();
          if (dtype == DT_I32) {
            any |= quant_row((const uint32_t*)org + oa + (int64_t)y * ors, w, max_val, a);
            any |= quant_row((const uint32_t*)rec + ra + (int64_t)y * rrs, w, max_val, c);
          } else {
            any |= quant_row((const float*)org + oa + (int64_t)y * ors, w, max_val, a);
            any |= quant_row((const float*)rec + ra + (int64_t)y * rrs, w, max_val, c);
          }
          if (any > (uint32_t)max_val) break;
          for (int i = 0; i < nbx; i++)
            o[i] += sse_rows(a + (size_t)i * bw, c + (size_t)i * bw, 0, 0, 1,
                             std::min(bw, w - i * bw), max_val, false, any);
        }
      }
      if (any > (uint32_t)max_val) bad.store(1, std::memory_order_relaxed);
    });
    return bad.load() ? FA_E_ARG : FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

// ffmpeg's weighting and sums: see fa_video_xpsnr.h
FA_API int fav_cpu_xpsnr_finish(const void* luma, int n, int h, int w, int b, int ds,
                                int bit_depth, double avg_act, int nchroma,
                                const void* const* chroma, const int* nblk_c, void* wsse) {
  try {
    return fav_xpsnr::finish((const uint64_t*)luma, n, h, w, b, ds, bit_depth, avg_act, nchroma,
                             (const uint64_t* const*)chroma, nblk_c, (uint64_t*)wsse);
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"

#endif
