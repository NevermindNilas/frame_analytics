// CUDA helpers of the 8x8 block-DCT metrics (psnr_hvs.cu, dss.cu): one thread
// owns one 8x8 block and keeps it in registers.

#ifndef FRAME_ANALYTICS_IQA_DCT_CUDA_H
#define FRAME_ANALYTICS_IQA_DCT_CUDA_H

#include "iqa_cuda.h"

namespace fa {
namespace iqa {

// --------------------------------------------------------------------------
// eight consecutive samples
// --------------------------------------------------------------------------

// Are all rows of both images on a boundary of the widest load used below?
template <typename T>
static inline bool rows_aligned(const void* x, const void* y, const Shape& s) {
  const uintptr_t unit = sizeof(T) == 4 ? 16 : 8;
  const uintptr_t bits = reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                         static_cast<uintptr_t>(s.sn | s.sc | s.sh) * sizeof(T);
  return (bits & (unit - 1)) == 0;
}

// 8 bytes from any address, read as the aligned words that hold them. Only
// words with at least one wanted byte are touched, so nothing past the
// allocation's last 8-byte word is.
template <bool ALIGNED>
__device__ __forceinline__ uint2 ld_bytes8(const void* p) {
  if (ALIGNED) return *static_cast<const uint2*>(p);
  const unsigned int off = static_cast<unsigned int>(reinterpret_cast<uintptr_t>(p) & 7u);
  const uint2* q = reinterpret_cast<const uint2*>(static_cast<const char*>(p) - off);
  uint2 w = q[0];
  if (off) {
    const uint2 h = q[1];
    const unsigned int sh = (off & 3u) * 8u;
    if (off & 4u) w = make_uint2(__funnelshift_r(w.y, h.x, sh), __funnelshift_r(h.x, h.y, sh));
    else w = make_uint2(__funnelshift_r(w.x, w.y, sh), __funnelshift_r(w.y, h.x, sh));
  }
  return w;
}

template <bool ALIGNED>
__device__ __forceinline__ void ld8(const unsigned char* p, float* v) {
  const uint2 w = ld_bytes8<ALIGNED>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = static_cast<float>((w.x >> (8 * i)) & 255u);
    v[i + 4] = static_cast<float>((w.y >> (8 * i)) & 255u);
  }
}

template <bool ALIGNED>
__device__ __forceinline__ void ld8(const float* p, float* v) {
  if (ALIGNED) {
    const float4 a = *reinterpret_cast<const float4*>(p);
    const float4 b = *reinterpret_cast<const float4*>(p + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = p[i];
  }
}

__device__ __forceinline__ float narrow_bits(unsigned int u, half_t) {
  const unsigned short b = static_cast<unsigned short>(u);
  return __half2float(*reinterpret_cast<const __half*>(&b));
}
__device__ __forceinline__ float narrow_bits(unsigned int u, bf16_t) {
  return __uint_as_float(u << 16);
}

template <bool ALIGNED, typename T>   // half_t, bf16_t
__device__ __forceinline__ void ld8(const T* p, float* v) {
  const uint2 a = ld_bytes8<ALIGNED>(p), b = ld_bytes8<ALIGNED>(p + 4);
  const unsigned int w[4] = {a.x, a.y, b.x, b.y};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[2 * i] = narrow_bits(w[i] & 0xffffu, T());
    v[2 * i + 1] = narrow_bits(w[i] >> 16, T());
  }
}

// --------------------------------------------------------------------------
// 8-point DCT-II, even/odd split, 28 operations
//
// The outputs are left unscaled: the orthonormal coefficient k is DCT_S[k]
// times output k, to be folded into whatever constant multiplies it next.
// --------------------------------------------------------------------------

constexpr double DCT_S[8] = {0.35355339059327379, 0.49039264020161522, 0.46193976625564337,
                             0.49039264020161522, 0.35355339059327379, 0.49039264020161522,
                             0.46193976625564337, 0.49039264020161522};
constexpr float R3 = 0.84775906502257351f, R5 = 0.56645449735052150f, R7 = 0.19891236737965800f,
                R6 = 0.41421356237309505f;   // cos(k pi / 16) over cos(pi / 16) or cos(2 pi / 16)

// v[0], v[S], ... v[7 S] in place; only outputs k < K are formed
template <int S, int K = 8>
__device__ __forceinline__ void dct8(float* v) {
  const float s0 = v[0] + v[7 * S], d0 = v[0] - v[7 * S];
  const float s1 = v[S] + v[6 * S], d1 = v[S] - v[6 * S];
  const float s2 = v[2 * S] + v[5 * S], d2 = v[2 * S] - v[5 * S];
  const float s3 = v[3 * S] + v[4 * S], d3 = v[3 * S] - v[4 * S];
  const float e0 = s0 + s3, e1 = s1 + s2, f0 = s0 - s3, f1 = s1 - s2;
  v[0] = e0 + e1;
  if (K > 1) v[S] = fmaf(R7, d3, fmaf(R5, d2, fmaf(R3, d1, d0)));
  if (K > 2) v[2 * S] = fmaf(R6, f1, f0);
  if (K > 3) v[3 * S] = fmaf(-R7, d1, fmaf(-R5, d3, fmaf(R3, d0, -d2)));
  if (K > 4) v[4 * S] = e0 - e1;
  if (K > 5) v[5 * S] = fmaf(R7, d2, fmaf(R5, d0, fmaf(R3, d3, -d1)));
  if (K > 6) v[6 * S] = fmaf(R6, f0, -f1);
  if (K > 7) v[7 * S] = fmaf(R7, d0, fmaf(-R5, d1, fmaf(R3, d2, -d3)));
}

// --------------------------------------------------------------------------
// one FF per thread -> one per block
// --------------------------------------------------------------------------

__device__ __forceinline__ FF warp_sum_ff(FF a) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float h = __shfl_down_sync(0xffffffffu, a.hi, off);
    const float l = __shfl_down_sync(0xffffffffu, a.lo, off);
    a.add(h);
    a.lo = __fadd_rn(a.lo, l);
  }
  return a;
}

// Trees over the warps and then over their sums: float64 has two units per SM
// here and a serial sum of 32 of them takes a microsecond. The result is valid
// on thread 0. smem: 32 entries.
__device__ __forceinline__ FF block_sum_ff(FF a, FF* smem) {
  const int tid = threadIdx.x;
  a = warp_sum_ff(a);
  if ((tid & 31) == 0) smem[tid >> 5] = a;
  __syncthreads();
  if (tid < 32) {
    a = tid < static_cast<int>(blockDim.x >> 5) ? smem[tid] : FF{0.0f, 0.0f};
    a = warp_sum_ff(a);
  }
  return a;
}

}  // namespace iqa
}  // namespace fa

#endif
