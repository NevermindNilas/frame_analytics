// VIFp on CUDA: one kernel per scale, no moment planes.
//
// A block of 128 threads owns 128 columns and a strip of rows; each thread
// walks down its column. Rows are staged in shared memory a window at a time,
// every row's horizontal sums of the five moments go into a register ring, and
// the vertical taps, the GSM fit and both log sums run straight from there
// (the layout of fa_cuda.cu's SSIM kernel). The same staged rows feed the next
// scale's prefilter, so the only planes ever written are the pyramid levels
// below the first: a quarter of the input's pixels and less.
//
// Precision. The variances and their thresholds (sxx < eps + 1e-5 E[x^2])
// need the exact difference of the float32 moments, which one FMA gives:
// fma(-mu, mu, E[x^2]) rounds once. The moments stay uncentred on purpose --
// their rounding error then scales with E[x^2], as the threshold does.
//
// The information terms are log(1 + a), folded into products (LogSum) instead of
// one logarithm per position.

#include "vifiw_cuda.h"
#include "vifiw_taps.h"

#include <cfloat>
#include <cmath>

namespace fa {
namespace iqa {
namespace {

constexpr int SCOL = 128;
constexpr int MAX_SCALES = 4;
constexpr int NP = 4;              // doubles per block: num, den, sum(x - y), x != y

// Rows staged per barrier. One window: a row's place in the group is then its
// slot in the ring.
constexpr int group_rows(int kw) { return kw; }
constexpr int min_blocks(int kw) { return kw == 17 ? 3 : kw == 9 ? 5 : kw == 5 ? 6 : 8; }

// Put a row into slot `i` of the register ring and take the vertical taps
// that end on it. A register index must be static, so there is one copy of
// this per slot -- and only of this: unrolling the whole row loop is no faster
// and more than twice the code.
template <int KW, int I>
__device__ __forceinline__ void ring_slot(float (&ring)[KW][5], const float (&h)[5], float (&m)[5]) {
#pragma unroll
  for (int q = 0; q < 5; ++q) {
    ring[I][q] = h[q];
    float v = vif_tap<KW>(0) * ring[(I + 1) % KW][q];
#pragma unroll
    for (int j = 1; j < KW; ++j) v = fmaf(vif_tap<KW>(j), ring[(I + 1 + j) % KW][q], v);
    m[q] = v;
  }
}
template <int KW>
__device__ __forceinline__ void ring_step(int i, float (&ring)[KW][5], const float (&h)[5], float (&m)[5]) {
#define FA_SLOT(I) \
  case I: if ((I) < KW) ring_slot<KW, (I) % KW>(ring, h, m); break;
  switch (i) {
    FA_SLOT(0) FA_SLOT(1) FA_SLOT(2) FA_SLOT(3) FA_SLOT(4) FA_SLOT(5) FA_SLOT(6) FA_SLOT(7) FA_SLOT(8)
    FA_SLOT(9) FA_SLOT(10) FA_SLOT(11) FA_SLOT(12) FA_SLOT(13) FA_SLOT(14) FA_SLOT(15) FA_SLOT(16)
    default: __builtin_unreachable();
  }
#undef FA_SLOT
}

// One position whose variances are too large for the products in scale_kernel:
// a power of two f brings D to [1/4, 1/2), and the logarithms of large terms
// are summed factor by factor.
__device__ __forceinline__ void far_fit(const float (&m)[5], const VifUnit& k, LogSum& num, LogSum& den) {
  const float e = fmaf(k.e_rel, m[2], k.e_abs);
  const float sxx = fmaf(-m[0], m[0], m[2]) * k.scale;
  const float syy = fmaf(-m[1], m[1], m[3]) * k.scale;
  const float sxy = fmaf(-m[0], m[1], m[4]) * k.scale;
  const float D = sxx + e;
  const float f = __int_as_float(0x7e000000 - (__float_as_int(D) & 0x7f800000));
  const float d = D * f, g = sxy * f;
  const float dM = d * fmaf(k.noise, d, fmaxf(fmaf(syy, d, -g * sxy), e * d));
  const float ggs = g * (g * sxx);
  const bool mx = !(sxx < e);
  const float a = mx ? sxx * k.inv_noise : 0.0f;
  const float b = mx && !(syy < e) && !(sxy < 0.0f) ? ggs / dM : 0.0f;
  den.renorm();
  num.renorm();
  if (a > VIF_BIG) {
    den.mul(fminf(sxx, FLT_MAX));
    den.mul(k.inv_noise);
  } else {
    den.add(a);
  }
  if (b > VIF_BIG) {
    num.mul(ggs);
    num.mul(1.0f / dM);
  } else {
    num.add(b);
  }
  // the squares themselves left float32: the score is NaN
  if (sxx > FLT_MAX || ggs > FLT_MAX) num.q = NAN;
}

template <typename T, int KW, bool FIRST, bool DOWN>
__global__ __launch_bounds__(SCOL, min_blocks(KW)) void scale_kernel(
    const T* __restrict__ xp, const T* __restrict__ yp, Shape s, int tile_h, VifConsts k,
    double* __restrict__ partial, float* __restrict__ nx, float* __restrict__ ny, int Hn, int Wn) {
  constexpr int HALO = KW - 1, SW = SCOL + HALO, GR = group_rows(KW);
  constexpr int KD = DOWN ? KW / 2 + 1 : 3, PN = KD / 2 + 1;
  __shared__ float2 stage[GR * SW];
  __shared__ float2 smem[NP * 32];

  const int plane = blockIdx.z, n = plane / s.c, c = plane % s.c;
  const int tx = threadIdx.x;
  const int x0 = blockIdx.x * SCOL, y0 = blockIdx.y * tile_h;
  const int rows = min(tile_h + HALO, s.h - y0);
  const bool col_ok = x0 + tx + HALO < s.w;
  const bool col_in = x0 + tx < s.w;
  const int64_t base = s.at(n, c, y0, min(x0 + tx, s.w - 1));
  const int64_t halo_base = s.at(n, c, y0, min(x0 + SCOL + tx, s.w - 1));

  // prefilter: the even thread of a pair filters x, the odd one y
  const float* dsrc = reinterpret_cast<const float*>(stage) + 2 * (tx & ~1) + (tx & 1);
  const int dcol = (x0 + tx) >> 1;
  float* dout = ((tx & 1) ? ny : nx) + (static_cast<int64_t>(plane) * Hn + (y0 >> 1)) * Wn + dcol;
  float pend[PN];
#pragma unroll
  for (int i = 0; i < PN; ++i) pend[i] = 0.0f;

  float ring[KW][5];
  LogSum num = {0.0f, 0}, den = {0.0f, 0};
  float dsum = 0.0f;
  bool neq = false;

  for (int r0 = 0; r0 < rows; r0 += GR) {
    // Loads are clamped, not guarded: a branch per row would wait for each row
    // before it asked for the next. Whatever lies outside is never used.
    __syncthreads();
    {
      float a[GR], b[GR];
#pragma unroll
      for (int i = 0; i < GR; ++i) {
        const int64_t o = base + min(r0 + i, rows - 1) * s.sh;
        a[i] = ld(xp, o);
        b[i] = ld(yp, o);
      }
#pragma unroll
      for (int i = 0; i < GR; ++i) {
        stage[i * SW + tx] = make_float2(a[i], b[i]);
        if (FIRST) {
          const bool own = col_in && r0 + i < min(tile_h, rows);
          dsum += own ? a[i] - b[i] : 0.0f;
          neq |= own && !(a[i] == b[i]);
        }
      }
    }
    if (tx < HALO) {
      float a[GR], b[GR];
#pragma unroll
      for (int i = 0; i < GR; ++i) {
        const int64_t o = halo_base + min(r0 + i, rows - 1) * s.sh;
        a[i] = ld(xp, o);
        b[i] = ld(yp, o);
      }
#pragma unroll
      for (int i = 0; i < GR; ++i) stage[i * SW + SCOL + tx] = make_float2(a[i], b[i]);
    }
    __syncthreads();

    const int group = min(GR, rows - r0);
    for (int i = 0, slot = 0; i < group; ++i, slot = slot + 1 == KW ? 0 : slot + 1) {
      const int r = r0 + i;
      float h[5];
      {
        const float2* p = stage + i * SW + tx;
        const float2 cc = p[KW / 2];
        const float xc = cc.x, yc = cc.y;
        constexpr float w0 = vif_tap_d<KW>(0);
        const float wx = w0 * xc;
        float m0 = wx, m1 = w0 * yc, m2 = wx * xc, m3 = m1 * yc, m4 = wx * yc;
#pragma unroll
        for (int d = 1; d <= KW / 2; ++d) {
          const float w = vif_tap_d<KW>(d);
          const float2 l = p[KW / 2 - d], t = p[KW / 2 + d];
          const float a = l.x, b = t.x, e = l.y, f = t.y;
          m0 = fmaf(w, a + b, m0);
          m1 = fmaf(w, e + f, m1);
          m2 = fmaf(w, fmaf(a, a, b * b), m2);
          m3 = fmaf(w, fmaf(e, e, f * f), m3);
          m4 = fmaf(w, fmaf(a, e, b * f), m4);
        }
        h[0] = m0;
        h[1] = m1;
        h[2] = m2;
        h[3] = m3;
        h[4] = m4;
      }

      if (DOWN) {
        const float* p = dsrc + 2 * i * SW;
        float g = vif_tap_d<KD>(0) * p[2 * (KD / 2)];
#pragma unroll
        for (int d = 1; d <= KD / 2; ++d) g = fmaf(vif_tap_d<KD>(d), p[2 * (KD / 2 - d)] + p[2 * (KD / 2 + d)], g);
        // vertical taps, transposed: a row adds to every output it reaches
        if (r & 1) {
#pragma unroll
          for (int j = 0; j + 1 < PN; ++j) pend[j] = fmaf(vif_tap<KD>(2 * j + 1), g, pend[j]);
        } else {
#pragma unroll
          for (int j = PN - 1; j > 0; --j) pend[j] = fmaf(vif_tap<KD>(2 * j), g, pend[j - 1]);
          pend[0] = vif_tap<KD>(0) * g;
          const int o = (r >> 1) - (PN - 1);
          if (o >= 0 && 2 * o < tile_h && dcol < Wn) dout[static_cast<int64_t>(o) * Wn] = pend[PN - 1];
        }
      }

      float m[5];
      ring_step<KW>(slot, ring, h, m);
      if (r < HALO) continue;

      if (col_ok) {
        const float e = fmaf(k.low.e_rel, m[2], k.low.e_abs);
        const float sxx = fmaf(-m[0], m[0], m[2]) * k.low.scale;
        const float syy = fmaf(-m[1], m[1], m[3]) * k.low.scale;
        if (fmaxf(sxx, syy) > k.limit) {
          far_fit(m, k.high, num, den);
        } else {
          const float sxy = fmaf(-m[0], m[1], m[4]) * k.low.scale;
          // g = sxy / D, sv = max(syy - g sxy, e), a = g^2 sxx / (sv + noise),
          // over one common denominator
          const float D = sxx + e, s2 = sxy * sxy;
          const float M = fmaf(k.low.noise, D, fmaxf(fmaf(syy, D, -s2), e * D));
          const float a = __fdividef(s2 * sxx, D * M);
          const bool mx = !(sxx < e);                   // NaN counts, as in the definition
          den.add(mx ? sxx * k.low.inv_noise : 0.0f);
          num.add(mx && !(syy < e) && !(sxy < 0.0f) ? a : 0.0f);
        }
      }
      if ((r & 3) == 3) {
        num.renorm();
        den.renorm();
      }
    }
  }
  FF acc[NP] = {num.value(), den.value()};
  acc[2].hi = dsum;
  acc[3].hi = neq ? 1.0f : 0.0f;
  double v[NP];
  block_sum_ff(acc, smem, v);
  if (tx == 0) {
    double* o = partial + NP * ((static_cast<int64_t>(plane) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x);
#pragma unroll
    for (int q = 0; q < NP; ++q) o[q] = v[q];
  }
}

struct Plan {
  int m, c;
  int h[MAX_SCALES], w[MAX_SCALES], kw[MAX_SCALES];
  int tile_h[MAX_SCALES], blocks[MAX_SCALES];
  int64_t partial[MAX_SCALES], level[MAX_SCALES];
  double tiny, dc_tol;             // on den / num (log2 units); on |sum(x - y)|
};

__global__ void combine_kernel(const double* __restrict__ partial, Plan p, double* __restrict__ out) {
  __shared__ double smem[NP * 32];
  double v[NP] = {};
  for (int i = 0; i < p.m; ++i) {
    const int cols = p.c * p.blocks[i];
    const double* q = partial + p.partial[i] + static_cast<int64_t>(NP) * blockIdx.x * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x)
#pragma unroll
      for (int e = 0; e < NP; ++e) v[e] += q[NP * j + e];
  }
  block_sum(v, smem);
  if (threadIdx.x == 0) {
    const double inv_ln2 = 1.4426950408889634;
    const double num = v[0] * inv_ln2, den = v[1] * inv_ln2;
    double r;
    if (v[3] == 0.0) r = 1.0;                         // identical images
    else if (den > p.tiny) r = num / den;
    else r = fabs(v[2]) <= p.dc_tol && num <= p.tiny ? 1.0 : 0.0;
    out[blockIdx.x] = r;
  }
}

template <typename T, bool FIRST>
void launch(int kw, bool down, dim3 grid, cudaStream_t st, const T* x, const T* y, const Shape& s,
            int tile_h, const VifConsts& k, double* partial, float* nx, float* ny, int Hn, int Wn) {
#define FA_VIF_CASE(KW, DOWN)                                                                 \
  if (kw == KW && down == DOWN)                                                               \
    scale_kernel<T, KW, FIRST, DOWN><<<grid, SCOL, 0, st>>>(x, y, s, tile_h, k, partial, nx, ny, Hn, Wn);
  if (FIRST) { FA_VIF_CASE(17, true) }
  FA_VIF_CASE(9, true)
  FA_VIF_CASE(5, true)
  FA_VIF_CASE(3, false)
#undef FA_VIF_CASE
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// sn, e_abs: noise variance and absolute floor in the input's units squared.
// out: N device doubles. work == null: only report the scratch size.
FA_API int fa_iqa_cuda_vifp(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                            int64_t sn_, int64_t sc, int64_t sh, double sn, double e_abs, double e_rel,
                            double L, int num_scales, double* out,
                            void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (num_scales < 1 || num_scales > MAX_SCALES || N < 1 || C < 1 ||
      static_cast<int64_t>(N) * C > 65535)
    return FA_E_SHAPE;
  Plan p{};
  p.m = num_scales;
  p.c = C;
  const int64_t planes = static_cast<int64_t>(N) * C;
  int64_t nd = 0, nf = 0;
  double terms = 0.0;
  int h = H, w = W;
  for (int i = 0; i < p.m; ++i) {
    const int kw = (1 << (p.m - i)) + 1;
    if (i) { h = (h - kw) / 2 + 1; w = (w - kw) / 2 + 1; }
    if (h < kw || w < kw) return FA_E_SHAPE;
    p.h[i] = h;
    p.w[i] = w;
    p.kw[i] = kw;
    p.tile_h[i] = strip_rows(h, div_up(w, SCOL), planes, group_rows(kw), kw - 1, 120);
    p.blocks[i] = div_up(w, SCOL) * div_up(h, p.tile_h[i]);
    p.partial[i] = nd;
    nd += NP * planes * p.blocks[i];
    if (i) { p.level[i] = nf; nf += 2 * planes * h * w; }
    terms += static_cast<double>(C) * (h - kw + 1) * (w - kw + 1);
  }
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = nd * 8 + nf * 4;
    return FA_OK;
  }
  VifConsts k;
  if (!x || !y || !out || !vif_consts(sn, e_abs, e_rel, k)) return FA_E_ARG;
  p.tiny = 1e-12 * terms;
  p.dc_tol = 1e-6 * L * C * H * W;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  double* partial = static_cast<double*>(work);
  float* lev = reinterpret_cast<float*>(partial + nd);

  for (int i = 0; i < p.m; ++i) {
    const bool down = i + 1 < p.m;
    const int Hn = down ? p.h[i + 1] : 0, Wn = down ? p.w[i + 1] : 0;
    float* nx = down ? lev + p.level[i + 1] : nullptr;
    float* ny = down ? nx + planes * Hn * Wn : nullptr;
    const dim3 grid(div_up(p.w[i], SCOL), div_up(p.h[i], p.tile_h[i]), static_cast<unsigned>(planes));
    if (i == 0) {
      const Shape s{N, C, H, W, sn_, sc, sh};
      FA_IQA_DISPATCH(dtype, {
        launch<scalar_t, true>(p.kw[0], down, grid, st, static_cast<const scalar_t*>(x),
                               static_cast<const scalar_t*>(y), s, p.tile_h[0], k, partial, nx, ny, Hn, Wn);
      })
    } else {
      const int64_t pl = static_cast<int64_t>(p.h[i]) * p.w[i];
      const Shape s{N, C, p.h[i], p.w[i], C * pl, pl, p.w[i]};
      const float* lx = lev + p.level[i];
      launch<float, false>(p.kw[i], down, grid, st, lx, lx + planes * pl, s, p.tile_h[i], k,
                           partial + p.partial[i], nx, ny, Hn, Wn);
    }
    FA_LAUNCH_CHECK();
  }
  combine_kernel<<<N, 128, 0, st>>>(partial, p, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
