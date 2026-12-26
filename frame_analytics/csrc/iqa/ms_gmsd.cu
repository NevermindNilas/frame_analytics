// MS-GMSD on CUDA: one kernel per scale, which reads a level, accumulates the
// GMS deviation and writes the next level down.
//
// A block stages a 64x32 tile of the level (plus the Prewitt halo) in shared
// memory. The first level is pooled from the input while it is being staged,
// so the largest thing ever written is the *second* level: a sixteenth of the
// input's pixels.
//
// The deviation is accumulated on d = 1 - GMS = (g1 - g2)^2 / (g1^2 + g2^2 + T),
// which has the same variance as GMS, no cancellation near GMS = 1, and is
// exactly 0 for identical images.

#include "iqa_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int BW = 64, BH = 32, SW = BW + 2, SH = BH + 2;
constexpr int MAX_SCALES = 8;

template <typename T, bool DOWN>
__device__ __forceinline__ float level_px(const T* p, const Shape& s, int n, int c, int y, int x) {
  if (!DOWN) return ld(p, s.at(n, c, y, x));
  const long o = s.at(n, c, 2 * y, 2 * x);
  return 0.25f * ((ld(p, o) + ld(p, o + 1)) + (ld(p, o + s.sh) + ld(p, o + s.sh + 1)));
}

__device__ __forceinline__ float grad_mag(const float* v, float eps) {
  const float dx = ((v[0] - v[2]) + (v[SW] - v[SW + 2]) + (v[2 * SW] - v[2 * SW + 2])) * (1.0f / 3.0f);
  const float dy = ((v[0] - v[2 * SW]) + (v[1] - v[2 * SW + 1]) + (v[2] - v[2 * SW + 2])) * (1.0f / 3.0f);
  return sqrtf(fmaf(dx, dx, fmaf(dy, dy, eps)));
}

// H, W: the level's size. partial: 2 doubles per block, images contiguous.
template <typename T, bool DOWN>
__global__ __launch_bounds__(256) void scale_kernel(const T* __restrict__ x, const T* __restrict__ y,
                                                    Shape s, int H, int W, float Tc, float eps,
                                                    double* __restrict__ partial,
                                                    float* __restrict__ nx, float* __restrict__ ny) {
  __shared__ float sx[SH * SW], sy[SH * SW];
  __shared__ double smem[2 * 32];
  const int n = blockIdx.z / s.c, c = blockIdx.z % s.c;
  const int x0 = blockIdx.x * BW, y0 = blockIdx.y * BH;
  const int tid = threadIdx.x;

  for (int i = tid; i < SH * SW; i += blockDim.x) {
    const int gy = y0 + i / SW, gx = x0 + i % SW;
    const bool in = gy < H && gx < W;
    sx[i] = in ? level_px<T, DOWN>(x, s, n, c, gy, gx) : 0.0f;
    sy[i] = in ? level_px<T, DOWN>(y, s, n, c, gy, gx) : 0.0f;
  }
  __syncthreads();

  FF s1 = {0.0f, 0.0f}, s2 = {0.0f, 0.0f};
  for (int i = tid; i < BH * BW; i += blockDim.x) {
    const int r = i / BW, q = i % BW;
    const int gy = y0 + r, gx = x0 + q;
    const float* px = sx + r * SW + q;
    const float* py = sy + r * SW + q;
    if (gy < H - 2 && gx < W - 2) {
      const float g1 = grad_mag(px, eps), g2 = grad_mag(py, eps);
      const float df = g1 - g2;
      const float d = df * df / (g1 * g1 + g2 * g2 + Tc);
      s1.add(d);
      s2.add_prod(d, d);
    }
    if (nx && !(r & 1) && !(q & 1) && gy + 1 < H && gx + 1 < W) {
      const int Hn = H / 2, Wn = W / 2;
      const long o = (static_cast<long>(blockIdx.z) * Hn + gy / 2) * Wn + gx / 2;
      nx[o] = 0.25f * ((px[0] + px[1]) + (px[SW] + px[SW + 1]));
      ny[o] = 0.25f * ((py[0] + py[1]) + (py[SW] + py[SW + 1]));
    }
  }
  double v[2] = {s1.value(), s2.value()};
  block_sum(v, smem);
  if (tid == 0) {
    double* o = partial + 2 * ((static_cast<long>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
                               blockIdx.x);
    o[0] = v[0];
    o[1] = v[1];
  }
}

struct Plan {
  int m, c;
  int h[MAX_SCALES], w[MAX_SCALES];
  int blocks[MAX_SCALES];        // per plane
  long partial[MAX_SCALES];      // offset, in doubles
  long level[MAX_SCALES];        // offset of level i's x planes, in floats (i >= 1)
  double weight[MAX_SCALES];     // normalised
};

__global__ void combine_kernel(const double* __restrict__ partial, Plan p, double* __restrict__ out) {
  __shared__ double smem[2 * 32];
  double acc = 0.0;
  for (int i = 0; i < p.m; ++i) {
    const int cols = p.c * p.blocks[i];
    const double* q = partial + p.partial[i] + 2L * blockIdx.x * cols;
    double v[2] = {0.0, 0.0};
    for (int j = threadIdx.x; j < cols; j += blockDim.x) { v[0] += q[2 * j]; v[1] += q[2 * j + 1]; }
    block_sum(v, smem);
    if (threadIdx.x == 0) {
      const double cnt = static_cast<double>(p.c) * (p.h[i] - 2) * (p.w[i] - 2);
      const double mean = v[0] / cnt;
      acc += p.weight[i] * fmax(v[1] / cnt - mean * mean, 0.0);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) out[blockIdx.x] = sqrt(acc);
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// weights: m host doubles summing to 1. out: N device doubles.
// work == null: only report the scratch size.
FA_API int fa_iqa_cuda_ms_gmsd(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                               int64_t sn, int64_t sc, int64_t sh, double Tc, double eps, int down,
                               int m, const double* weights, double* out,
                               void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (m < 1 || m > MAX_SCALES || N < 1 || C < 1 || static_cast<int64_t>(N) * C > 65535)
    return FA_E_SHAPE;
  Plan p{};
  p.m = m;
  p.c = C;
  const long planes = static_cast<long>(N) * C;
  long nd = 0, nf = 0;
  int h = down ? H / 2 : H, w = down ? W / 2 : W;
  for (int i = 0; i < m; ++i) {
    if (h < 3 || w < 3) return FA_E_SHAPE;
    p.h[i] = h;
    p.w[i] = w;
    p.blocks[i] = div_up(w, BW) * div_up(h, BH);
    p.partial[i] = nd;
    nd += 2 * planes * p.blocks[i];
    if (i) { p.level[i] = nf; nf += 2 * planes * h * w; }
    h /= 2;
    w /= 2;
  }
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = nd * 8 + nf * 4;
    return FA_OK;
  }
  if (!x || !y || !weights || !out) return FA_E_ARG;
  for (int i = 0; i < m; ++i) p.weight[i] = weights[i];
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  double* partial = static_cast<double*>(work);
  float* lev = reinterpret_cast<float*>(partial + nd);

  for (int i = 0; i < m; ++i) {
    const long sz = planes * p.h[i] * p.w[i];
    float* nx = i + 1 < m ? lev + p.level[i + 1] : nullptr;
    float* ny = nx ? nx + planes * p.h[i + 1] * p.w[i + 1] : nullptr;
    const dim3 grid(div_up(p.w[i], BW), div_up(p.h[i], BH), static_cast<unsigned>(planes));
    if (i == 0) {
      const Shape s{N, C, H, W, sn, sc, sh};
      FA_IQA_DISPATCH(dtype, {
        const scalar_t* xp = static_cast<const scalar_t*>(x);
        const scalar_t* yp = static_cast<const scalar_t*>(y);
        if (down)
          scale_kernel<scalar_t, true><<<grid, 256, 0, st>>>(xp, yp, s, p.h[0], p.w[0], (float)Tc,
                                                             (float)eps, partial, nx, ny);
        else
          scale_kernel<scalar_t, false><<<grid, 256, 0, st>>>(xp, yp, s, p.h[0], p.w[0], (float)Tc,
                                                              (float)eps, partial, nx, ny);
      })
    } else {
      const Shape s{N, C, p.h[i], p.w[i], static_cast<long>(C) * p.h[i] * p.w[i],
                    static_cast<long>(p.h[i]) * p.w[i], p.w[i]};
      const float* lx = lev + p.level[i];
      scale_kernel<float, false><<<grid, 256, 0, st>>>(lx, lx + sz, s, p.h[i], p.w[i], (float)Tc,
                                                       (float)eps, partial + p.partial[i], nx, ny);
    }
    FA_LAUNCH_CHECK();
  }
  combine_kernel<<<N, 128, 0, st>>>(partial, p, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
