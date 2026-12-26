// CPU helpers of the 8x8 block-DCT metrics (psnr_hvs.cpp, dss.cpp).

#ifndef FRAME_ANALYTICS_IQA_DCT_CPU_H
#define FRAME_ANALYTICS_IQA_DCT_CPU_H

#include "iqa_cpu.h"

namespace fa {
namespace iqa {

// eight consecutive samples
FA_INLINE vf ld8(const uint8_t* p) { return vf::load_u8(p); }
FA_INLINE vf ld8(const float* p) { return vf::load(p); }
template <typename T>
FA_INLINE vf ld8(const T* p) {
  float t[VL];
  load_row(p, VL, 1.0f, t);
  return vf::load(t);
}

// rows <-> lanes
FA_INLINE void transpose8(vf* r) {
#if defined(FA_AVX2)
  const __m256 a0 = _mm256_unpacklo_ps(r[0].v, r[1].v), a1 = _mm256_unpackhi_ps(r[0].v, r[1].v);
  const __m256 a2 = _mm256_unpacklo_ps(r[2].v, r[3].v), a3 = _mm256_unpackhi_ps(r[2].v, r[3].v);
  const __m256 a4 = _mm256_unpacklo_ps(r[4].v, r[5].v), a5 = _mm256_unpackhi_ps(r[4].v, r[5].v);
  const __m256 a6 = _mm256_unpacklo_ps(r[6].v, r[7].v), a7 = _mm256_unpackhi_ps(r[6].v, r[7].v);
  const __m256 b0 = _mm256_shuffle_ps(a0, a2, 0x44), b1 = _mm256_shuffle_ps(a0, a2, 0xEE);
  const __m256 b2 = _mm256_shuffle_ps(a1, a3, 0x44), b3 = _mm256_shuffle_ps(a1, a3, 0xEE);
  const __m256 b4 = _mm256_shuffle_ps(a4, a6, 0x44), b5 = _mm256_shuffle_ps(a4, a6, 0xEE);
  const __m256 b6 = _mm256_shuffle_ps(a5, a7, 0x44), b7 = _mm256_shuffle_ps(a5, a7, 0xEE);
  r[0] = _mm256_permute2f128_ps(b0, b4, 0x20);
  r[1] = _mm256_permute2f128_ps(b1, b5, 0x20);
  r[2] = _mm256_permute2f128_ps(b2, b6, 0x20);
  r[3] = _mm256_permute2f128_ps(b3, b7, 0x20);
  r[4] = _mm256_permute2f128_ps(b0, b4, 0x31);
  r[5] = _mm256_permute2f128_ps(b1, b5, 0x31);
  r[6] = _mm256_permute2f128_ps(b2, b6, 0x31);
  r[7] = _mm256_permute2f128_ps(b3, b7, 0x31);
#else
  float t[8][8];
  for (int i = 0; i < 8; ++i) r[i].store(t[i]);
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) r[i].v[j] = t[j][i];
#endif
}

// 4x4 transpose inside each half: out lane l of vector i is lane i (+4 in the
// upper half) of vector l
FA_INLINE void transpose4x2(vf* r) {
#if defined(FA_AVX2)
  const __m256 a0 = _mm256_unpacklo_ps(r[0].v, r[1].v), a1 = _mm256_unpackhi_ps(r[0].v, r[1].v);
  const __m256 a2 = _mm256_unpacklo_ps(r[2].v, r[3].v), a3 = _mm256_unpackhi_ps(r[2].v, r[3].v);
  r[0] = _mm256_shuffle_ps(a0, a2, 0x44);
  r[1] = _mm256_shuffle_ps(a0, a2, 0xEE);
  r[2] = _mm256_shuffle_ps(a1, a3, 0x44);
  r[3] = _mm256_shuffle_ps(a1, a3, 0xEE);
#else
  float t[4][8];
  for (int i = 0; i < 4; ++i) r[i].store(t[i]);
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) {
      r[i].v[j] = t[j][i];
      r[i].v[j + 4] = t[j][i + 4];
    }
#endif
}

// 8-point DCT-II, even/odd split, 28 operations. The outputs are left
// unscaled: the orthonormal coefficient k is DCT_S[k] times output k, to be
// folded into whatever constant multiplies it next.
constexpr double DCT_S[8] = {0.35355339059327379, 0.49039264020161522, 0.46193976625564337,
                             0.49039264020161522, 0.35355339059327379, 0.49039264020161522,
                             0.46193976625564337, 0.49039264020161522};
constexpr float R3 = 0.84775906502257351f, R5 = 0.56645449735052150f, R7 = 0.19891236737965800f,
                R6 = 0.41421356237309505f;   // cos(k pi / 16) over cos(pi / 16) or cos(2 pi / 16)

// v[0..7] in place; only outputs k < K are formed
template <int K = 8>
FA_INLINE void dct8(vf* v) {
  const vf s0 = v[0] + v[7], d0 = v[0] - v[7], s1 = v[1] + v[6], d1 = v[1] - v[6];
  const vf s2 = v[2] + v[5], d2 = v[2] - v[5], s3 = v[3] + v[4], d3 = v[3] - v[4];
  const vf e0 = s0 + s3, e1 = s1 + s2, f0 = s0 - s3, f1 = s1 - s2;
  const vf r3(R3), r5(R5), r7(R7), r6(R6);
  v[0] = e0 + e1;
  if (K > 1) v[1] = fmadd(r7, d3, fmadd(r5, d2, fmadd(r3, d1, d0)));
  if (K > 2) v[2] = fmadd(r6, f1, f0);
  if (K > 3) v[3] = fnmadd(r7, d1, fnmadd(r5, d3, r3 * d0 - d2));
  if (K > 4) v[4] = e0 - e1;
  if (K > 5) v[5] = fmadd(r7, d2, fmadd(r5, d0, r3 * d3 - d1));
  if (K > 6) v[6] = r6 * f0 - f1;
  if (K > 7) v[7] = fmadd(r7, d0, fnmadd(r5, d1, r3 * d2 - d3));
}

}  // namespace iqa
}  // namespace fa

#endif
