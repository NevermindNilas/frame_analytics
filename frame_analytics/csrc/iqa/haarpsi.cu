// HaarPSI on CUDA: one kernel from the input to block sums, one to finish.
//
// A block owns a TWxTH tile of the 2x2-subsampled frame. It stages the tile's
// samples in shared memory and climbs the three Haar scales on box sums: the
// four 2^(s-1)-wide boxes whose differences are the scale-s responses add up
// to the 2^s-wide box the next scale needs. No image-sized buffer exists.
//
// The similarity (2ab + C) / (a^2 + b^2 + C) only sees the responses' scale
// relative to C, and the pooling only the weights' ratios, so responses stay
// raw box differences and C carries their gain. uint8 input keeps the YIQ
// matrix in its integers too (x1000): every box is then an exact sum.
//
// Everything is accumulated as the distance from a perfect score. With
// d = 1 - local similarity and e = exp(-alpha),
//   (sigmoid(alpha) - sigmoid(alpha (1 - d))) (1 + e) = X / (X + 1 + 1/e),
//   X = expm1(alpha d),
// so if t is the weighted mean of that, the pooled logit over alpha is
// 1 + log((1 - t) / (1 + t / e)) / alpha: exactly 1 for identical images, and
// free of the cancellation in m / (1 - m) near them.

#include "gradient_args.h"
#include "gradient_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int TW = 32, TH = 16;        // tile, output samples
constexpr int LX = 4, LY = 3;          // staged samples left of / above the tile
constexpr int SW = TW + 8, SH = TH + 7;
constexpr int CW = TW + 2, CH = TH + 1;  // chroma: the tile and one sample after

struct Params {
  Shape s;
  int hd, wd;           // subsampled size
  float m[9];           // YIQ rows (float input)
  float c1, c2, cc;     // C over the squared gain of scale 1, 2 and chroma
  float alpha, iK;      // iK = 1 / (1 + exp(alpha))
  bool aligned;         // uint8 rows start on 8 bytes: load whole words
};

// ---------------------------------------------------------------------------
// a run of CELLS horizontally adjacent subsampled samples of one image
//
// A thread stages one run per image, so CELLS * NT covers the staged area in a
// single step. Loading and summing are apart: a thread issues every load it
// needs before it waits for the first, one memory round trip per block.
// ---------------------------------------------------------------------------

template <typename S>
struct Raw {
  static constexpr int CELLS = 2, NT = 512, ALIGN = 1;
  float v[3][2][2 * CELLS];              // channel, input row, column
  template <int CHANS, bool DOWN>
  __device__ __forceinline__ void load(const S* p, const Shape& s, int gy, int gx, bool) {
    constexpr int F = DOWN ? 2 : 1;
#pragma unroll
    for (int ch = 0; ch < CHANS; ++ch)
#pragma unroll
      for (int r = 0; r < F; ++r) {
        const S* q = p + ch * s.sc + (static_cast<int64_t>(F) * gy + r) * s.sh + F * gx;
#pragma unroll
        for (int i = 0; i < F * CELLS; ++i)
          v[ch][r][i] = F * gy + r < s.h && F * gx + i < s.w ? ld(q, i) : 0.0f;
      }
  }
  template <int CHANS> __device__ __forceinline__ void clear() {
#pragma unroll
    for (int i = 0; i < CHANS * 4 * CELLS; ++i) v[0][0][i] = 0.0f;
  }
  template <bool DOWN> __device__ __forceinline__ float cell(int ch, int i) const {
    if (!DOWN) return v[ch][0][i];
    return (v[ch][0][2 * i] + v[ch][0][2 * i + 1]) + (v[ch][1][2 * i] + v[ch][1][2 * i + 1]);
  }
};

template <>
struct Raw<unsigned char> {
  static constexpr int CELLS = 4, NT = 256, ALIGN = 8;
  uint2 v[3][2];
  template <int CHANS, bool DOWN>
  __device__ __forceinline__ void load(const unsigned char* p, const Shape& s, int gy, int gx,
                                       bool aligned) {
    constexpr int F = DOWN ? 2 : 1;
    const int nb = s.w - F * gx;         // bytes left in the row
    p += static_cast<int64_t>(F) * gy * s.sh + F * gx;
    if (aligned && DOWN && nb >= 8 && 2 * gy + 1 < s.h) {
#pragma unroll
      for (int ch = 0; ch < CHANS; ++ch, p += s.sc)
#pragma unroll
        for (int r = 0; r < 2; ++r) v[ch][r] = *reinterpret_cast<const uint2*>(p + r * s.sh);
      return;
    }
#pragma unroll
    for (int ch = 0; ch < CHANS; ++ch, p += s.sc)
#pragma unroll
      for (int r = 0; r < F; ++r) {
        const bool in = F * gy + r < s.h;
        v[ch][r].x = in ? load_bytes(p + r * s.sh, min(nb, 4)) : 0u;
        v[ch][r].y = in && nb > 4 && DOWN ? load_bytes(p + r * s.sh + 4, min(nb - 4, 4)) : 0u;
      }
  }
  template <int CHANS> __device__ __forceinline__ void clear() {
#pragma unroll
    for (int ch = 0; ch < CHANS; ++ch) v[ch][0] = v[ch][1] = make_uint2(0u, 0u);
  }
  template <bool DOWN> __device__ __forceinline__ float cell(int ch, int i) const {
    unsigned int t;
    if (!DOWN) {
      t = (v[ch][0].x >> (8 * i)) & 0xffu;
    } else {
      const unsigned int a = i < 2 ? v[ch][0].x : v[ch][0].y, b = i < 2 ? v[ch][1].x : v[ch][1].y;
      t = i & 1 ? add_pair<1>(b, 1u, add_pair<1>(a, 1u, 0u)) : add_pair<0>(b, 1u, add_pair<0>(a, 1u, 0u));
    }
    return static_cast<float>(static_cast<int>(t));
  }
};

// ---------------------------------------------------------------------------
// the tile
// ---------------------------------------------------------------------------

// a similarity as the fraction num / den = 1 - S
struct Frac {
  float num, den;
  __device__ __forceinline__ Frac() {}
  __device__ __forceinline__ Frac(float a, float b, float C) {
    const float d = fabsf(a) - fabsf(b);
    num = d * d;
    den = fmaf(a, a, fmaf(b, b, C));
  }
};
// (a + b) / 2
__device__ __forceinline__ float half_sum(const Frac& a, const Frac& b) {
  return 0.5f * fmaf(a.num, rcp_fast(a.den), b.num * rcp_fast(b.den));
}

// j-th sample of the frame of width G around the tile
template <int G>
__device__ __forceinline__ void frame_pos(int j, int& r, int& c) {
  constexpr int SIDE = TW + 2 * G;
  if (j < 2 * G * SIDE) {
    r = j / SIDE;
    c = j % SIDE - G;
    r = r < G ? r - G : r - G + TH;
  } else {
    j -= 2 * G * SIDE;
    r = j / (2 * G);
    c = j % (2 * G);
    c = c < G ? c - G : c - G + TW;
  }
}

struct Chroma { float i, q; };

template <typename S, bool RGB, bool DOWN>
__global__ __launch_bounds__(Raw<S>::NT) void tile_kernel(const S* __restrict__ x,
                                                          const S* __restrict__ y, Params p,
                                                          float4* __restrict__ partial) {
  constexpr int NT = Raw<S>::NT, CELLS = Raw<S>::CELLS, CHANS = RGB ? 3 : 1;
  constexpr int PX = TW * TH / NT;                       // samples per thread, one above the other
  static_assert(CELLS * NT >= SW * SH, "one staging step");
  __shared__ float sy[2][SH][SW];                        // luma
  __shared__ Chroma sc[2][RGB ? CH : 1][RGB ? CW : 1];
  __shared__ float s2[2][TH + 6][TW + 6];                // 2x2 box sums
  __shared__ float red[3 * 32];
  // 4x4 box sums take the place of the samples
  float (*s4)[TH + 4][TW + 4] = reinterpret_cast<float(*)[TH + 4][TW + 4]>(sy);
  const int tid = threadIdx.x, n = blockIdx.z;
  const int x0 = blockIdx.x * TW, y0 = blockIdx.y * TH;

  if (tid < SW * SH / CELLS) {
    const int r = tid / (SW / CELLS), c = CELLS * (tid % (SW / CELLS));
    const int gy = y0 + r - LY, gx = x0 + c - LX;
    Raw<S> raw[2];
    if (gy >= 0 && gy < p.hd && gx >= 0 && gx < p.wd) {
      raw[0].template load<CHANS, DOWN>(x + n * p.s.sn, p.s, gy, gx, p.aligned);
      raw[1].template load<CHANS, DOWN>(y + n * p.s.sn, p.s, gy, gx, p.aligned);
    } else {
      raw[0].template clear<CHANS>();
      raw[1].template clear<CHANS>();
    }
    const bool chroma = RGB && r >= LY && r < LY + CH && c >= LX && c < LX + CW;
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
      for (int k = 0; k < CELLS; ++k) {
        float v[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ch = 0; ch < CHANS; ++ch) v[ch] = raw[im].template cell<DOWN>(ch, k);
        sy[im][r][c + k] = RGB ? fmaf(p.m[2], v[2], fmaf(p.m[1], v[1], p.m[0] * v[0])) : p.m[0] * v[0];
        if (chroma && (CELLS <= 2 || c + k < LX + CW)) {
          const Chroma q = {fmaf(p.m[5], v[2], fmaf(p.m[4], v[1], p.m[3] * v[0])),
                            fmaf(p.m[8], v[2], fmaf(p.m[7], v[1], p.m[6] * v[0]))};
          sc[im][r - LY][c - LX + k] = q;
        }
      }
  }
  __syncthreads();

  Frac h1[PX], v1[PX];
  float dh[PX], dv[PX], dc[PX];
  const int tc = tid % TW, tr = tid / TW * PX;

  // scale 1, for the tile and the frame of 3 samples the next scales reach
  {
    float h[2][PX], v[2][PX], ci[2][PX], cq[2][PX];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      float t0 = 0.0f, d0 = 0.0f, i0 = 0.0f, q0 = 0.0f;
#pragma unroll
      for (int k = 0; k <= PX; ++k) {
        const float a = sy[im][tr + k + LY][tc + LX], b = sy[im][tr + k + LY][tc + LX + 1];
        const float t = a + b, d = b - a;
        float i = 0.0f, q = 0.0f;
        if (RGB) {
          const Chroma l = sc[im][tr + k][tc], m = sc[im][tr + k][tc + 1];
          i = l.i + m.i;
          q = l.q + m.q;
        }
        if (k) {
          h[im][k - 1] = t - t0;
          v[im][k - 1] = d + d0;
          s2[im][tr + k + 2][tc + 3] = t + t0;
          ci[im][k - 1] = i + i0;
          cq[im][k - 1] = q + q0;
        }
        t0 = t;
        d0 = d;
        i0 = i;
        q0 = q;
      }
    }
#pragma unroll
    for (int k = 0; k < PX; ++k) {
      h1[k] = Frac(h[0][k], h[1][k], p.c1);
      v1[k] = Frac(v[0][k], v[1][k], p.c1);
      if (RGB) dc[k] = half_sum(Frac(ci[0][k], ci[1][k], p.cc), Frac(cq[0][k], cq[1][k], p.cc));
    }
  }
  for (int i = tid; i < (TH + 6) * (TW + 6) - TH * TW; i += NT) {
    int r, c;
    frame_pos<3>(i, r, c);
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const float* q = &sy[im][r + LY][c + LX];
      s2[im][r + 3][c + 3] = (q[0] + q[1]) + (q[SW] + q[SW + 1]);
    }
  }
  __syncthreads();

  // scale 2, for the tile and a frame of 2
#pragma unroll
  for (int k = 0; k < PX; ++k) {
    float h[2], v[2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const float* q = &s2[im][tr + k + 2][tc + 2];
      const float tl = q[0], tr_ = q[2], bl = q[2 * (TW + 6)], br = q[2 * (TW + 6) + 2];
      const float t = tl + tr_, b = bl + br;
      h[im] = b - t;
      v[im] = (tr_ - tl) + (br - bl);
      s4[im][tr + k + 2][tc + 2] = t + b;
    }
    dh[k] = half_sum(h1[k], Frac(h[0], h[1], p.c2));
    dv[k] = half_sum(v1[k], Frac(v[0], v[1], p.c2));
  }
  for (int i = tid; i < (TH + 4) * (TW + 4) - TH * TW; i += NT) {
    int r, c;
    frame_pos<2>(i, r, c);
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const float* q = &s2[im][r + 2][c + 2];
      s4[im][r + 2][c + 2] = (q[0] + q[2]) + (q[2 * (TW + 6)] + q[2 * (TW + 6) + 2]);
    }
  }
  __syncthreads();

  // scale 3 gives the weights; pool
  float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int k = 0; k < PX; ++k) {
    if (y0 + tr + k >= p.hd || x0 + tc >= p.wd) continue;
    float h[2], v[2];
#pragma unroll
    for (int im = 0; im < 2; ++im) {
      const float* q = &s4[im][tr + k][tc];
      const float tl = q[0], tr_ = q[4], bl = q[4 * (TW + 4)], br = q[4 * (TW + 4) + 4];
      h[im] = fabsf((bl + br) - (tl + tr_));
      v[im] = fabsf((tr_ - tl) + (br - bl));
    }
    const float wh = fmaxf(h[0], h[1]), wv = fmaxf(v[0], v[1]), w = wh + wv;
    const float xh = expm1_pos(p.alpha * dh[k], p.iK), xv = expm1_pos(p.alpha * dv[k], p.iK);
    const float a = xh + 1.0f, b = xv + 1.0f;
    // the terms w x / (x + K) = w (x / K) / (x / K + 1) over one common denominator
    float num = wh * xh * b + wv * xv * a, flat = xh * b + xv * a, den = a * b;
    if (RGB) {
      const float xc = expm1_pos(p.alpha * dc[k], p.iK), e = xc + 1.0f;
      num = fmaf(num, e, 0.5f * w * xc * den);
      flat = fmaf(flat, e, xc * den);
      den *= e;
    }
    const float inv = rcp_fast(den);
    acc[0] = fmaf(num, inv, acc[0]);
    acc[1] += w;
    if (w == 0.0f) acc[2] = fmaf(flat, inv, acc[2]);     // only used if every weight is zero
  }
  block_sum_f(acc, red);
  if (tid == 0)
    partial[(static_cast<int64_t>(n) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] =
        make_float4(acc[0], acc[1], acc[2], 0.0f);
}

// one block per image: its three sums -> the score
__global__ void finish_kernel(const float4* __restrict__ partial, int cols, double dscale,
                              double fscale, double alpha, double einv, double* __restrict__ out) {
  __shared__ float smem[3 * 64];
  const float4* q = partial + static_cast<int64_t>(blockIdx.x) * cols;
  FF v[3] = {};
  for (int j = threadIdx.x; j < cols; j += blockDim.x) {
    const float4 a = q[j];
    v[0].add(a.x);
    v[1].add(a.y);
    v[2].add(a.z);
  }
  block_sum_ff(v, smem);
  if (threadIdx.x == 0) {
    const double t = v[1].hi == 0.0f ? v[2].value() * fscale : v[0].value() / (v[1].value() * dscale);
    const double l = 1.0 + log((1.0 - t) / (1.0 + t * einv)) * alpha;
    out[blockIdx.x] = l * l > 1.0 ? 1.0 : l * l;        // keeps a NaN
  }
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// out: n device doubles. work == null: only report the scratch size.
FA_API int fa_iqa_cuda_haarpsi(const void* x, const void* y, const FaHaarpsiArgs* a, double* out,
                               void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  const int N = a->n, C = a->c, H = a->h, W = a->w;
  const bool subsample = a->subsample != 0;
  const double alpha = a->alpha;
  if (N < 1 || N > 65535 || (C != 1 && C != 3) || H < 1 || W < 1) return FA_E_SHAPE;
  Params p;
  p.s = Shape{N, C, H, W, a->sn, a->sc, a->sh};
  p.hd = subsample ? (H + 1) / 2 : H;
  p.wd = subsample ? (W + 1) / 2 : W;
  const dim3 grid(div_up(p.wd, TW), div_up(p.hd, TH), N);
  if (grid.y > 65535) return FA_E_SHAPE;
  const int blocks = grid.x * grid.y;
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = static_cast<int64_t>(sizeof(float4)) * N * blocks;
    return FA_OK;
  }
  if (!x || !y || !out || !(alpha > 0.0) || alpha > 24.0) return FA_E_ARG;
  static const double yiq[9] = {0.299, 0.587, 0.114, 0.596, -0.274, -0.322, 0.211, -0.523, 0.312};
  // uint8: an integer matrix (x1000), and C in those units
  const double gain = a->scale * (subsample ? 0.25 : 1.0);
  const bool integer = a->dtype == FA_U8 && gain > 0.0;
  const double unit = integer ? gain / 1000.0 : 1.0;
  const double cu = a->C / (unit * unit);
  for (int i = 0; i < 9; ++i) {
    const double v = gain / unit * (C == 3 ? yiq[i] : 1.0);
    p.m[i] = static_cast<float>(integer ? nearbyint(v) : v);
  }
  p.c1 = static_cast<float>(cu * 4.0);         // taps 1/2
  p.c2 = static_cast<float>(cu * 16.0);        // taps 1/4
  p.cc = static_cast<float>(cu * 16.0);        // a 2x2 mean
  p.alpha = static_cast<float>(alpha);
  p.iK = static_cast<float>(1.0 / (1.0 + exp(alpha)));
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  float4* partial = static_cast<float4*>(work);
  FA_IQA_DISPATCH(a->dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    constexpr int NT = Raw<scalar_t>::NT;
    p.aligned = ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) |
                  static_cast<uintptr_t>(a->sn | a->sc | a->sh)) & (Raw<scalar_t>::ALIGN - 1)) == 0;
    if (C == 3 && subsample) tile_kernel<scalar_t, true, true><<<grid, NT, 0, st>>>(xp, yp, p, partial);
    else if (C == 3) tile_kernel<scalar_t, true, false><<<grid, NT, 0, st>>>(xp, yp, p, partial);
    else if (subsample) tile_kernel<scalar_t, false, true><<<grid, NT, 0, st>>>(xp, yp, p, partial);
    else tile_kernel<scalar_t, false, false><<<grid, NT, 0, st>>>(xp, yp, p, partial);
  })
  FA_LAUNCH_CHECK();
  const double count = static_cast<double>(p.hd) * p.wd * (C == 3 ? 3 : 2);
  finish_kernel<<<N, 256, 0, st>>>(partial, blocks, C == 3 ? 1.5 : 1.0, 1.0 / count, 1.0 / alpha,
                                   exp(alpha), out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
