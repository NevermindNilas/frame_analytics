// Shared by the pyramid metrics (nlpd, adm_like, ms_gmsd): reductions without
// float64 and vectorised pixel loads.
//
// A tile kernel's own block_sum is where float64 hurts: at 1/64 rate a warp
// needs 16 cycles per DADD, and hundreds of blocks per launch each issue five
// of them per sum and warp. So sums stay float-float up to and including the
// per-block partials, and only the final reduction touches float64.
//
// That final reduction, over the blocks of an image, is folded into the last
// launch: the block that finishes last does it (see Final). A launch of its
// own would cost some 6 us, as much as all scales of a small image.

#ifndef FRAME_ANALYTICS_IQA_PYRAMID_CUDA_H
#define FRAME_ANALYTICS_IQA_PYRAMID_CUDA_H

#include "iqa_cuda.h"

#include <type_traits>

namespace fa {
namespace iqa {

// Sum K float-float accumulators over the block; valid on thread 0 only.
// smem: K * 32 float2.
template <int K>
__device__ __forceinline__ void block_sum_ff(FF (&v)[K], float2* smem) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
#pragma unroll
  for (int k = 0; k < K; ++k) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float h = __shfl_down_sync(0xffffffffu, v[k].hi, off);
      const float l = __shfl_down_sync(0xffffffffu, v[k].lo, off);
      v[k].add(h);
      v[k].lo += l;
    }
    if ((tid & 31) == 0) smem[k * 32 + (tid >> 5)] = make_float2(v[k].hi, v[k].lo);
  }
  __syncthreads();
  if (tid == 0) {
    const int nw = (blockDim.x * blockDim.y + 31) >> 5;
#pragma unroll
    for (int k = 0; k < K; ++k) {
#pragma unroll 1
      for (int i = 1; i < nw; ++i) {
        const float2 p = smem[k * 32 + i];
        v[k].add(p.x);
        v[k].lo += p.y;
      }
    }
  }
}

// o[0..3]: four consecutive pixels at p. A = 0: any alignment; A = 1: p is
// aligned to 4 * sizeof(T) bytes.
template <int A, typename T>
__device__ __forceinline__ void load4(const T* p, float* o) {
  if constexpr (sizeof(T) == 1) {
    unsigned int v;
    if constexpr (A) {
      v = *reinterpret_cast<const unsigned int*>(p);
    } else {
      // the one or two aligned words that hold the four bytes
      const unsigned long long a = reinterpret_cast<unsigned long long>(p);
      v = __funnelshift_r(*reinterpret_cast<const unsigned int*>(a & ~3ull),
                          *reinterpret_cast<const unsigned int*>((a + 3) & ~3ull),
                          static_cast<unsigned int>(a & 3) * 8);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = static_cast<float>((v >> (8 * i)) & 0xffu);
  } else if constexpr (A && sizeof(T) == 2) {
    const uint2 v = *reinterpret_cast<const uint2*>(p);
    const T* e = reinterpret_cast<const T*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = ld(e, i);
  } else if constexpr (A) {
    const float4 v = *reinterpret_cast<const float4*>(p);
    o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w;
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = ld(p, i);
  }
}

// Partials are volatile, so that the last block reads what others wrote and
// not its SM's cache.
__device__ __forceinline__ void put_partial(float2* p, const FF& v) {
  volatile float* o = reinterpret_cast<volatile float*>(p);
  o[0] = v.hi;
  o[1] = v.lo;
}

// Where the sums of one quantity are: partial[off + (n * cols + i) * step],
// i < cols, for image n.
struct Track { int64_t off; int step, cols; };

// What the last launch needs beside its Plan; done == null in the others.
// done: a counter per image, zeroed beforehand. blocks: per image, here.
struct Final { unsigned int* done; double* out; unsigned int blocks; };

// To be called by the whole block after its last put_partial: is it the last
// block of image n?
__device__ __forceinline__ bool last_block(const Final& f, int n, unsigned int* shared_flag) {
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    __threadfence();                       // release this block's partials
    *shared_flag = atomicAdd(f.done + n, 1u) + 1u == f.blocks;
    __threadfence();                       // acquire the others', before the barrier
  }
  __syncthreads();
  return *shared_flag != 0;
}

// sums[t] = the total of track t over its blocks, for the whole block to read.
// A warp per track, so that a small image's few partials take one pass.
__device__ __forceinline__ void gather(const float2* partial, const Track* track, int count, int n,
                                       double* sums) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x, lane = tid & 31;
  const int warps = (blockDim.x * blockDim.y) >> 5;
  for (int t = tid >> 5; t < count; t += warps) {
    const int cols = track[t].cols, step = track[t].step;
    const volatile float* p = reinterpret_cast<const volatile float*>(
        partial + track[t].off + static_cast<int64_t>(n) * cols * step);
    FF v = {0.0f, 0.0f};
    for (int i = lane; i < cols; i += 128) {
      float hi[4], lo[4];                    // all loads first: one latency, not four
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int at = i + 32 * j;
        hi[j] = at < cols ? p[2 * at * step] : 0.0f;
        lo[j] = at < cols ? p[2 * at * step + 1] : 0.0f;
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v.add(hi[j]);
        v.lo += lo[j];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float up = __shfl_down_sync(0xffffffffu, v.hi, off);
      const float low = __shfl_down_sync(0xffffffffu, v.lo, off);
      v.add(up);
      v.lo += low;
    }
    if (lane == 0) sums[t] = v.value();
  }
  __syncthreads();
}

// 1 / v for a normal v, within an ulp: the bare instruction, without the
// operators' handling of subnormals.
__device__ __forceinline__ float rcp_approx(float v) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v));
  return r;
}

// Four pixels of a row as loaded, converted on use: a load that is issued a
// step before its values are needed hides its latency behind other work.
template <int A, typename T> struct Quad {
  float v[4];
  __device__ __forceinline__ void load(const T* p) { load4<0>(p, v); }
  // pixels p[c[0..3]] instead, c < 0 for none: slower, for the edges
  __device__ __forceinline__ void pick(const T* p, const int (&c)[4]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] = c[i] < 0 ? 0.0f : ld(p, c[i]);
  }
  __device__ __forceinline__ void get(float* o) const { o[0] = v[0]; o[1] = v[1]; o[2] = v[2]; o[3] = v[3]; }
};
template <> struct Quad<1, unsigned char> {
  unsigned int v;
  __device__ __forceinline__ void load(const unsigned char* p) { v = *reinterpret_cast<const unsigned int*>(p); }
  __device__ __forceinline__ void pick(const unsigned char* p, const int (&c)[4]) {
    v = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (c[i] >= 0) v |= static_cast<unsigned int>(p[c[i]]) << (8 * i);
  }
  __device__ __forceinline__ void get(float* o) const {
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = static_cast<float>((v >> (8 * i)) & 0xffu);
  }
};
template <> struct Quad<1, float> {
  float4 v;
  __device__ __forceinline__ void load(const float* p) { v = *reinterpret_cast<const float4*>(p); }
  __device__ __forceinline__ void pick(const float* p, const int (&c)[4]) {
    v = make_float4(c[0] < 0 ? 0.0f : p[c[0]], c[1] < 0 ? 0.0f : p[c[1]], c[2] < 0 ? 0.0f : p[c[2]],
                    c[3] < 0 ? 0.0f : p[c[3]]);
  }
  __device__ __forceinline__ void get(float* o) const { o[0] = v.x; o[1] = v.y; o[2] = v.z; o[3] = v.w; }
};

// Rows per tile for a kernel whose threads walk down the rows: a tile of th
// rows takes th + lead steps, and `full` blocks run at once without slowing
// each other down, so a launch lasts its steps times its waves of `full`
// blocks. Tries th = first, first + step, .. last.
static inline int tile_rows(int rows, int64_t strips, int lead, int first, int step, int last, int64_t full) {
  int best = 0;
  int64_t cost = 0;
  for (int th = first; th <= last; th += step) {
    const int64_t c = (th + lead) * ((strips * div_up(rows, th) + full - 1) / full);
    if (!best || c < cost) {
      best = th;
      cost = c;
    }
  }
  return best;
}
// `full` for the two-scale kernels: about three blocks per SM on small
// samples, hardly more than one where float32 input saturates memory
static inline int64_t full_blocks(size_t sample_bytes) { return sample_bytes >= 4 ? 110 : 246; }

// may every row of both images be read with load4<1>?
template <typename T>
static inline bool rows_aligned(const T* x, const T* y, const Shape& s) {
  const unsigned long long e = sizeof(T);
  return !((reinterpret_cast<unsigned long long>(x) | reinterpret_cast<unsigned long long>(y) |
            s.sh * e | s.sc * e | s.sn * e) & (4 * e - 1));
}

}  // namespace iqa
}  // namespace fa

#endif
