// Helpers shared by the VIFp and IW-SSIM CPU kernels.

#ifndef FRAME_ANALYTICS_IQA_VIFIW_CPU_H
#define FRAME_ANALYTICS_IQA_VIFIW_CPU_H

#include "iqa_cpu.h"

#include <utility>

namespace fa {
namespace iqa {

#if defined(_MSC_VER)
#define FA_PREFETCH(P) ((void)(P))
#else
#define FA_PREFETCH(P) __builtin_prefetch(P)
#endif

// m ? 0 : a
FA_INLINE vf mask_out(vf m, vf a) {
#if defined(FA_AVX2)
  return _mm256_andnot_ps(m.v, a.v);
#else
  return select(m, vf(0.0f), a);
#endif
}
// lanes n.. all-ones, the ones before zero
FA_INLINE vf from_n(int n) {
  static const float lanes[VL] = {0, 1, 2, 3, 4, 5, 6, 7};
  return vf::load(lanes) >= vf(static_cast<float>(n));
}

// log(1 + q), q >= 0, to a relative ulp or two for small q as well
FA_INLINE vf vlog1p(vf q) {
  const vf u = q + vf(1.0f);
  return vlog(u) + (q - (u - vf(1.0f))) / u;
}

// sum log(1 + a) without a logarithm per term: q = prod(1 + a) - 1, a form
// that keeps small terms to full relative precision; every few terms the
// binary exponent moves to `e`. One logarithm at the end.
struct LogSum {
  vf q = vf(0.0f), e = vf(0.0f);
  // a below 2^30, up to four of them before the next renorm
  FA_INLINE void add(vf a) { q = fmadd(q, a, q + a); }
  // log(v) more, v > 0 and finite: a large 1 + a = a, in factors when their
  // product may leave float32. Call renorm first.
  FA_INLINE void mul(vf v) {
    const vi b = as_int(v);
    e += to_float(sar<23>(b) - vi(127));
    add(as_float((b & vi(0x007fffff)) | vi(0x3f800000)) - vf(1.0f));
  }
  // leaves q < 1, or NaN
  FA_INLINE void renorm() {
    const vf big = q >= vf(1.0f);
    const vi b = as_int(q + vf(1.0f));
    e += mask_and(big, to_float(sar<23>(b) - vi(127)));
    q = select(big, as_float((b & vi(0x007fffff)) | vi(0x3f800000)) - vf(1.0f), q);
  }
  FA_INLINE double sum() const { return hsum(vlog1p(q)) + hsum(e) * 0.6931471805599453; }
};

// FIR with a symmetric window of KW taps, pairs folded, over M adjacent vectors
// at once: a tap's M multiply-adds are independent, which is what hides the
// latency of the chain. at(j, i) is sample j of vector i.
namespace detail {
template <int M, class At, size_t... I>
FA_INLINE void fir_first(vf (&s)[M], const At& at, int j, vf w, std::index_sequence<I...>) {
  ((s[I] = w * at(j, static_cast<int>(I))), ...);
}
template <int M, class At, size_t... I>
FA_INLINE void fir_pair(vf (&s)[M], const At& at, int j, int k, vf w, std::index_sequence<I...>) {
  ((s[I] = fmadd(w, at(j, static_cast<int>(I)) + at(k, static_cast<int>(I)), s[I])), ...);
}
template <int KW, int M, class At, class Tap, size_t... J>
FA_INLINE void fir_impl(vf (&s)[M], const At& at, const Tap& tap, std::index_sequence<J...>) {
  constexpr std::make_index_sequence<M> all{};
  fir_first<M>(s, at, KW / 2, tap(KW / 2), all);
  (fir_pair<M>(s, at, KW / 2 - 1 - static_cast<int>(J), KW / 2 + 1 + static_cast<int>(J),
               tap(KW / 2 - 1 - static_cast<int>(J)), all), ...);
}
}  // namespace detail

template <int KW, int M, class At, class Tap>
FA_INLINE void fir(vf (&s)[M], const At& at, const Tap& tap) {
  detail::fir_impl<KW, M>(s, at, tap, std::make_index_sequence<KW / 2>());
}

// a row of any input type as float32
template <typename T>
FA_INLINE void row_f32(const T* FA_RESTRICT p, int n, float* FA_RESTRICT out) {
  for (int i = 0; i < n; ++i) out[i] = static_cast<float>(p[i]);
}
template <>
FA_INLINE void row_f32<uint8_t>(const uint8_t* FA_RESTRICT p, int n, float* FA_RESTRICT out) {
  int i = 0;
  for (; i + VL <= n; i += VL) vf::load_u8(p + i).store(out + i);
  for (; i < n; ++i) out[i] = static_cast<float>(p[i]);
}

// even and odd samples of 16 floats
FA_INLINE void split2(const float* p, vf& even, vf& odd) {
#if defined(FA_AVX2)
  const __m256 a = _mm256_loadu_ps(p), b = _mm256_loadu_ps(p + 8);
  const __m256 e = _mm256_shuffle_ps(a, b, 0x88), o = _mm256_shuffle_ps(a, b, 0xDD);
  even = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(e), 0xD8));
  odd = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(o), 0xD8));
#else
  for (int l = 0; l < VL; ++l) { even.v[l] = p[2 * l]; odd.v[l] = p[2 * l + 1]; }
#endif
}

// the inverse: out[2 i] = even[i], out[2 i + 1] = odd[i]
FA_INLINE void zip2(vf even, vf odd, float* out) {
#if defined(FA_AVX2)
  const __m256 a = _mm256_unpacklo_ps(even.v, odd.v), b = _mm256_unpackhi_ps(even.v, odd.v);
  _mm256_storeu_ps(out, _mm256_permute2f128_ps(a, b, 0x20));
  _mm256_storeu_ps(out + 8, _mm256_permute2f128_ps(a, b, 0x31));
#else
  for (int l = 0; l < VL; ++l) { out[2 * l] = even.v[l]; out[2 * l + 1] = odd.v[l]; }
#endif
}

// lane l of the result: a's lane at[l]
FA_INLINE vf pick(vf a, const int32_t* at) {
#if defined(FA_AVX2)
  return _mm256_permutevar8x32_ps(a.v, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at)));
#else
  vf r;
  for (int l = 0; l < VL; ++l) r.v[l] = a.v[at[l]];
  return r;
#endif
}

}  // namespace iqa
}  // namespace fa

#endif
