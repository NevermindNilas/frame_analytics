// PSNR-HVS and PSNR-HVS-M on CUDA: one thread per 8x8 block, everything in
// registers. The only thing written is one partial sum per 128 blocks; the last
// thread block to finish adds those up, which saves a second launch.
//
// The DCT is linear, so the error spectrum is the transform of x - y (exact in
// float32 for integer input, and 0 for identical images). The masked variant
// also needs both spectra; the second one is the first minus the error's.

#include "dct_cuda.h"
#include "dct_hvs_tables.h"

namespace fa {
namespace iqa {
namespace {

constexpr int BT = 128;      // threads, so 8x8 blocks per partial sum

// Squared deviations inside and between the four 4x4 quadrants of a block, as
// Haar details: no mean is subtracted, so nothing cancels and a flat block is
// exactly 0. Of samples a b c d these are (a-b)^2/2 + (c-d)^2/2 + (a+b-c-d)^2/4.
struct QuadVar {
  float fine = 0.0f, coarse = 0.0f;    // sums of the first two squares, of the third
  float r[2][4], q[4];                 // row sums of the current half, quadrant sums

  __device__ __forceinline__ void row(int y, const float* v) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const float* a = v + 4 * h;
      const float p = a[0] - a[1], d = a[2] - a[3], s = a[0] + a[1], t = a[2] + a[3];
      fine = fmaf(p, p, fmaf(d, d, fine));
      coarse = fmaf(s - t, s - t, coarse);
      r[h][y & 3] = s + t;
    }
    if ((y & 3) == 3) {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float* a = r[h];
        const float p = 0.5f * (a[0] - a[1]), d = 0.5f * (a[2] - a[3]);
        const float s = a[0] + a[1], t = a[2] + a[3], e = 0.5f * (s - t);
        fine = fmaf(p, p, fmaf(d, d, fine));
        coarse = fmaf(e, e, coarse);
        q[(y >> 2) * 2 + h] = s + t;
      }
    }
  }
  // quadrant variances over the whole block's: (within 16/15) / (all 64/63)
  __device__ __forceinline__ float pop() const {
    const float p = q[0] - q[1], d = q[2] - q[3], e = (q[0] + q[1]) - (q[2] + q[3]);
    const float within = fmaf(0.5f, coarse, fine);      // twice the sum, like `all`
    const float all = fmaf(0.0625f, fmaf(p, p, fmaf(d, d, 0.5f * e * e)), within);
    return all > 0.0f ? 1.05f * within / all : 0.0f;
  }
};

// Per-coefficient constants with the transform's missing scale folded in.
struct Tables {
  float csf[64];    // CSF^2 / 64
  float mask[64];
  float inv[64];    // 1 / (32 MASK), 0 for DC
};
constexpr Tables make_tables() {
  constexpr double c[64] = FA_HVS_CSF;
  constexpr double m[64] = FA_HVS_MASK;
  Tables t{};
  for (int i = 0; i < 64; ++i) {
    const double s = DCT_S[i / 8] * DCT_S[i % 8];
    t.csf[i] = static_cast<float>(c[i] * c[i] * s * s / 64.0);
    t.mask[i] = i ? static_cast<float>(m[i] * s * s) : 0.0f;
    t.inv[i] = i ? static_cast<float>(1.0 / (32.0 * m[i] * s)) : 0.0f;
  }
  return t;
}

template <bool A, typename T>
__device__ __forceinline__ float block_hvs(const T* x, const T* y, int64_t sh) {
  constexpr Tables K = make_tables();
  float d[64];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float a[8], b[8];
    ld8<A>(x + r * sh, a);
    ld8<A>(y + r * sh, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) d[8 * r + i] = a[i] - b[i];
    dct8<1>(d + 8 * r);
  }
  float e = 0.0f;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    dct8<8>(d + v);
#pragma unroll
    for (int i = v; i < 64; i += 8) e = fmaf(d[i] * d[i], K.csf[i], e);
  }
  return e;
}

template <bool A, typename T>
__device__ __forceinline__ float block_hvsm(const T* x, const T* y, int64_t sh) {
  constexpr Tables K = make_tables();
  float d[64], a[64];
  QuadVar vx, vy;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float b[8];
    ld8<A>(x + r * sh, a + 8 * r);
    ld8<A>(y + r * sh, b);
    vx.row(r, a + 8 * r);
    vy.row(r, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) d[8 * r + i] = a[8 * r + i] - b[i];
    dct8<1>(a + 8 * r);
    dct8<1>(d + 8 * r);
  }
  float mx = 0.0f, my = 0.0f;
#pragma unroll
  for (int v = 0; v < 8; ++v) {
    dct8<8>(a + v);
    dct8<8>(d + v);
#pragma unroll
    for (int i = v ? v : 8; i < 64; i += 8) {
      const float p = a[i], q = p - d[i];
      mx = fmaf(p * p, K.mask[i], mx);
      my = fmaf(q * q, K.mask[i], my);
    }
  }
  const float ex = mx * vx.pop(), ey = my * vy.pop(), emax = sqrtf(fmaxf(ex, ey));
  // DC is not masked. fmaxf drops the NaN of a masking energy (an infinite
  // sample leaves DC infinite) and those it gives the others: DC carries it.
  float e = fmaf(d[0] * d[0], K.csf[0], 0.0f * (ex + ey));
#pragma unroll
  for (int i = 1; i < 64; ++i) {
    const float u = fmaxf(fmaf(-K.inv[i], emax, fabsf(d[i])), 0.0f);
    e = fmaf(u * u, K.csf[i], e);
  }
  return e;
}

struct Finish {
  double count, bias, eps;   // 8x8 blocks per image
  int db;
};

// partial[image][blockIdx.x]: sums over 128 consecutive 8x8 blocks, which run
// along the rows of one image's planes, one plane after the other. The last
// block of an image to arrive turns them into out[image]: the mean over its
// blocks, or bias - 10 log10(max(mean, eps)).
template <typename T, bool MASKED, bool A>
__global__ __launch_bounds__(BT) void blocks_kernel(const T* __restrict__ x,
                                                    const T* __restrict__ y, Shape s, int hb,
                                                    int wb, Finish f, double* partial,
                                                    int* arrived, double* out) {
  __shared__ FF smem[32];
  __shared__ double dmem[32];
  __shared__ int last;
  const int i = blockIdx.x * BT + threadIdx.x, plane = hb * wb, cols = gridDim.x;
  float e = 0.0f;
  if (i < s.c * plane) {
    const int c = i / plane, r = i % plane;
    const int64_t o = s.at(blockIdx.y, c, 8 * (r / wb), 8 * (r % wb));
    e = MASKED ? block_hvsm<A>(x + o, y + o, s.sh) : block_hvs<A>(x + o, y + o, s.sh);
  }
  const FF sum = block_sum_ff(FF{e, 0.0f}, smem);
  partial += static_cast<int64_t>(blockIdx.y) * cols;
  if (threadIdx.x == 0) {
    partial[blockIdx.x] = sum.value();
    __threadfence();
    last = atomicAdd(arrived + blockIdx.y, 1) == cols - 1;
  }
  __syncthreads();
  if (!last) return;
  __threadfence();
  double v[1] = {0.0};
  for (int j = threadIdx.x; j < cols; j += BT) v[0] += partial[j];
  block_sum(v, dmem);
  if (threadIdx.x == 0) {
    double m = v[0] / f.count;
    if (f.db) {
      if (m < f.eps || f.eps != f.eps) m = f.eps;
      m = f.bias - 10.0 * log10(m);
    }
    out[blockIdx.y] = m;
  }
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// hb, wb: whole 8x8 blocks down and across. db: 0 the CSF-weighted MSE, 1 the
// PSNR. out: N device doubles. work == null: only report the scratch size.
FA_API int fa_iqa_cuda_psnr_hvs(const void* x, const void* y, int dtype, int N, int C, int hb,
                                int wb, int64_t sn, int64_t sc, int64_t sh, int masked, int db,
                                double bias, double eps, double* out, void* work,
                                int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || C < 1 || hb < 1 || wb < 1 || N > 65535) return FA_E_SHAPE;
  const int64_t blocks = static_cast<int64_t>(C) * hb * wb;
  if (blocks > (1 << 30)) return FA_E_SHAPE;
  const int cols = static_cast<int>((blocks + BT - 1) / BT);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = static_cast<int64_t>(N) * cols * 8 + static_cast<int64_t>(N) * 4;
    return FA_OK;
  }
  if (!x || !y || !out) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  double* partial = static_cast<double*>(work);
  int* arrived = reinterpret_cast<int*>(partial + static_cast<int64_t>(N) * cols);
  const Finish f{static_cast<double>(blocks), bias, eps, db};
  const cudaError_t zeroed = cudaMemsetAsync(arrived, 0, N * sizeof(int), st);
  if (zeroed != cudaSuccess) return -static_cast<int>(zeroed);
  Shape s{N, C, 8 * hb, 8 * wb};
  s.sn = sn; s.sc = sc; s.sh = sh;
  const dim3 grid(cols, N);
  FA_IQA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    const bool al = rows_aligned<scalar_t>(x, y, s);
    auto* fn = masked ? (al ? blocks_kernel<scalar_t, true, true>
                            : blocks_kernel<scalar_t, true, false>)
                      : (al ? blocks_kernel<scalar_t, false, true>
                            : blocks_kernel<scalar_t, false, false>);
    fn<<<grid, BT, 0, st>>>(xp, yp, s, hb, wb, f, partial, arrived, out);
  })
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
