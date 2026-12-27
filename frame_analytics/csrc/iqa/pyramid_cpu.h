// Shared by the CPU kernels of the pyramid metrics (nlpd, adm_like, ms_gmsd).

#ifndef FRAME_ANALYTICS_IQA_PYRAMID_CPU_H
#define FRAME_ANALYTICS_IQA_PYRAMID_CPU_H

#include "iqa_cpu.h"

#include <type_traits>

namespace fa {
namespace iqa {

// uint8 and float32 rows are read in place, half and bfloat16 converted first
template <typename T>
struct RowType {
  static constexpr bool direct = std::is_same<T, uint8_t>::value || std::is_same<T, float>::value;
  typedef typename std::conditional<direct, T, float>::type type;
};

FA_INLINE vf vload(const float* p) { return vf::load(p); }
FA_INLINE vf vload(const uint8_t* p) { return vf::load_u8(p); }

// p[0] p[0] p[1] p[1] p[2] p[2] p[3] p[3]
FA_INLINE vf load_dup4(const float* p) {
#if defined(FA_AVX2)
  return _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)),
                                  _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
#else
  vf r;
  for (int l = 0; l < VL; ++l) r.v[l] = p[l >> 1];
  return r;
#endif
}

// even and odd samples of p[0 .. w): e gets (w + 1) / 2, o gets w / 2
template <typename T>
FA_INLINE void split_row(const T* FA_RESTRICT p, int w, float* FA_RESTRICT e,
                         float* FA_RESTRICT o) {
  const int n = w / 2;
  for (int i = 0; i < n; ++i) {
    e[i] = static_cast<float>(p[2 * i]);
    o[i] = static_cast<float>(p[2 * i + 1]);
  }
  if (w & 1) e[n] = static_cast<float>(p[w - 1]);
}
#if defined(FA_AVX2)
template <>
FA_INLINE void split_row<uint8_t>(const uint8_t* FA_RESTRICT p, int w, float* FA_RESTRICT e,
                                  float* FA_RESTRICT o) {
  const int n = w / 2;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 2 * i));
    const __m128i ev = _mm_and_si128(v, _mm_set1_epi16(0xff)), od = _mm_srli_epi16(v, 8);
    _mm256_storeu_ps(e + i, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(ev)));
    _mm256_storeu_ps(o + i, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(od)));
  }
  for (; i < n; ++i) { e[i] = p[2 * i]; o[i] = p[2 * i + 1]; }
  if (w & 1) e[n] = p[w - 1];
}
template <>
FA_INLINE void split_row<float>(const float* FA_RESTRICT p, int w, float* FA_RESTRICT e,
                                float* FA_RESTRICT o) {
  const int n = w / 2;
  int i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m256 a = _mm256_loadu_ps(p + 2 * i), b = _mm256_loadu_ps(p + 2 * i + 8);
    const __m256d ev = _mm256_castps_pd(_mm256_shuffle_ps(a, b, 0x88));
    const __m256d od = _mm256_castps_pd(_mm256_shuffle_ps(a, b, 0xDD));
    _mm256_storeu_ps(e + i, _mm256_castpd_ps(_mm256_permute4x64_pd(ev, 0xD8)));
    _mm256_storeu_ps(o + i, _mm256_castpd_ps(_mm256_permute4x64_pd(od, 0xD8)));
  }
  for (; i < n; ++i) { e[i] = p[2 * i]; o[i] = p[2 * i + 1]; }
  if (w & 1) e[n] = p[w - 1];
}
#endif

// Sums vectors: plain float32 lanes within a run, compensated across runs.
struct RunSum {
  VSum total;
  vf run = vf(0.0f);
  int n = 0;
  FA_INLINE void add(vf v) {
    run += v;
    if (++n == 16) flush();
  }
  FA_INLINE void flush() { total.add(run); run = vf(0.0f); n = 0; }
  double sum() { flush(); return total.sum(); }
};

// Split `rows` rows (of each of `planes` planes) into bands of a multiple of
// `unit` rows, about six per thread in all, none longer than `cap`.
inline int band_rows(int64_t planes, int rows, int unit, int cap) {
  const int64_t want = planes * rows / (6 * static_cast<int64_t>(num_threads())) + 1;
  int64_t b = (want + unit - 1) / unit * unit;
  b = std::min<int64_t>(b, std::max(cap / unit, 1) * static_cast<int64_t>(unit));
  return static_cast<int>(std::min<int64_t>(b, rows));
}

}  // namespace iqa
}  // namespace fa

#endif
