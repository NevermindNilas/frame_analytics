// CIEDE2000 on CUDA: one pointwise kernel, no intermediate, plus a small
// reduction.
//
// The hue terms never leave the (a', b) plane. With v1, v2 the two chroma
// vectors, dH' = 2 sqrt(C1 C2) sin(dh/2) is cross(v1, v2) / sqrt((C1 C2 + dot) / 2),
// the mean hue is the direction of their bisector, and T's cosines follow from
// its sine and cosine by the multiple-angle formulas: no atan2, no wrap logic,
// and no cancellation for nearly equal colours. Past 90 degrees of hue
// difference the complementary forms take over.

#include "ciede2000_lab.h"
#include "colour_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int NT = 256;

struct Lab { float fy, a, b; };   // L* = 116 fy - 16

// KR r + KB b + KG g on scaled linear RGB
#define FA_ROW(KR, r, KB, b, KG, g)                                            \
  fmaf(static_cast<float>(KB / LIN_SCALE), b,                                  \
       fmaf(static_cast<float>(KR / LIN_SCALE), r,                             \
            __fmul_rn(static_cast<float>(KG / LIN_SCALE), g)))
// Every product and sum is rounded explicitly: contracted into a later
// operation on one side only, equal colours would differ.
__device__ __forceinline__ Lab to_lab(float r, float g, float b) {
  const float rg = __fsub_rn(r, g), bg = __fsub_rn(b, g);
  const float Y = FA_ROW(lab::YR, r, lab::YB, b, lab::YG, g);
  const float A = FA_ROW(lab::AR, rg, lab::AB, bg, lab::AS, g);   // 500 (X - Y)
  const float B = FA_ROW(lab::BR, rg, lab::BB, bg, lab::BS, g);   // 200 (Y - Z)
  const float X = fmaf(A, 0.002f, Y), Z = fmaf(B, -0.005f, Y);
  // fx and fz only divide, where an error of 3e-7 does not grow
  float fx = q_ex2(q_lg2(X) * (1.0f / 3.0f)), fy = q_cbrt(Y), fz = q_ex2(q_lg2(Z) * (1.0f / 3.0f));
  const float yy = __fmul_rn(fy, fy);
  float ea = __fmul_rn(A, q_rcp(fmaf(fx, __fadd_rn(fx, fy), yy)));
  float eb = __fmul_rn(B, q_rcp(fmaf(fz, __fadd_rn(fz, fy), yy)));
  if (fminf(fminf(X, Y), Z) <= lab::EPS) {                      // the linear piece of f
    const bool lx = X <= lab::EPS, ly = Y <= lab::EPS, lz = Z <= lab::EPS;
    fx = lx ? fmaf(X, lab::SLOPE, lab::OFFSET) : q_cbrt(X);
    if (ly) fy = fmaf(Y, lab::SLOPE, lab::OFFSET);
    fz = lz ? fmaf(Z, lab::SLOPE, lab::OFFSET) : q_cbrt(Z);
    if (lx || ly) ea = lx && ly ? __fmul_rn(A, lab::SLOPE) : __fmul_rn(500.0f, __fsub_rn(fx, fy));
    if (ly || lz) eb = ly && lz ? __fmul_rn(B, lab::SLOPE) : __fmul_rn(200.0f, __fsub_rn(fy, fz));
  }
  return {fy, ea, eb};
}
#undef FA_ROW

// sqrt(q^7 / (q^7 + 1)), q = C / 25
__device__ __forceinline__ float chroma7(float C) {
  const float q = C * 0.04f, q2 = q * q, q4 = q2 * q2;
  const float q7 = q4 * q2 * q;
  return q7 * q_rsqrt(fmaf(q7, q7, q7) + 1e-30f);
}

struct Weights { float kL, kL015, kC, kC045, kH, kH015; };

__device__ __forceinline__ float delta_e(const Lab& p, const Lab& q, const Weights& k) {
  const float C1 = q_sqrt(fmaf(p.a, p.a, p.b * p.b));
  const float C2 = q_sqrt(fmaf(q.a, q.a, q.b * q.b));
  const float g = fmaf(chroma7(0.5f * (C1 + C2)), -0.5f, 1.5f);
  const float a1 = __fmul_rn(g, p.a), a2 = __fmul_rn(g, q.a), b1 = p.b, b2 = q.b;
  const float C1p = q_sqrt(fmaf(a1, a1, b1 * b1));
  const float C2p = q_sqrt(fmaf(a2, a2, b2 * b2));

  // The cross product with the rounding of its products put back (Kahan): near
  // 180 degrees its sign picks the side that the mean hue is on. Exactly 0 for
  // equal colours and for an achromatic one.
  const float dot = fmaf(a1, a2, b1 * b2);
  const float ba = __fmul_rn(b1, a2);
  const float cross = __fsub_rn(fmaf(-b1, a2, ba), fmaf(-a1, b2, ba));
  const bool near = dot >= 0.0f;
  const float m = 0.5f * fmaf(C1p, C2p, fabsf(dot));
  const float rm = q_rsqrt(m + 1e-30f);
  float dH, hx, hy;
  if (near) {
    dH = cross * rm;
    hx = fmaf(a1, C2p, a2 * C1p);
    hy = fmaf(b1, C2p, b2 * C1p);
  } else {
    // exactly opposite hues count as +180 when h1 < 180, else as -180
    const float sgn = cross != 0.0f ? cross : (b1 > 0.0f || (b1 == 0.0f && a1 > 0.0f) ? 1.0f : -1.0f);
    dH = copysignf(2.0f * m * rm, sgn);
    hx = copysignf(1.0f, sgn) * fmaf(b2, C1p, -(b1 * C2p));
    hy = copysignf(1.0f, sgn) * fmaf(a1, C2p, -(a2 * C1p));
  }
  // with an achromatic colour the mean hue is the other one's, but dH is 0
  // and it no longer matters
  const float rn = q_rsqrt(fmaf(hx, hx, hy * hy) + 1e-30f);
  const float c = hx * rn, s = hy * rn;

  // T is the real part of a quartic in z = c + is, by Horner's rule
  float u = fmaf(c, -0.09079809994790937f, fmaf(s, -0.17820130483767357f, 0.3182470065178475f));
  float v = fmaf(c, 0.17820130483767357f, fmaf(s, -0.09079809994790937f, 0.03344910824564911f));
  float un = fmaf(u, c, fmaf(-v, s, 0.24f));
  v = fmaf(u, s, v * c);
  u = fmaf(un, c, fmaf(-v, s, -0.14722431864335458f));
  v = fmaf(un, s, fmaf(v, c, 0.08499999999999999f));
  const float T = fmaf(u, c, fmaf(-v, s, 1.0f));

  // E = exp(-((h - 275) / 25)^2): the squared angle is a series in
  // t = 1 - cos(h - 275) (weighted fit, 5e-8 in E). Hues of 0 to 90 degrees
  // are 185 or more below 275, not 85 above it.
  const float t = 1.0f - fmaf(c, 0.08715574274765817f, s * -0.9961946980917455f);
  float P = fmaf(t, -0.13893990994791397f, -0.18329998771954006f);
  P = fmaf(P, t, -0.6804721905669333f);
  P = fmaf(P, t, -2.5253657504713027f);
  P = fmaf(P, t, -15.155495381116975f);
  const float E = (s >= 0.0f && c > 0.0f) ? 0.0f : q_ex2(P * t);
  // sin(60 deg * E)
  const float E2 = E * E;
  float R = fmaf(E2, -0.0002647661868197676f, 0.010487605607972877f);
  R = fmaf(R, E2, -0.1913948597893393f);
  R = fmaf(R, E2, 1.0471974082899294f);
  const float Cbar = 0.5f * (C1p + C2p);
  const float RT = -2.0f * R * E * chroma7(Cbar);

  const float Ld = fmaf(p.fy + q.fy, 58.0f, -66.0f);     // mean L* - 50
  const float Ld2 = Ld * Ld;
  const float SL = fmaf(k.kL015 * Ld2, q_rsqrt(20.0f + Ld2), k.kL);   // each times its k
  const float SC = fmaf(Cbar, k.kC045, k.kC);
  const float SH = fmaf(Cbar * k.kH015, T, k.kH);
  const float SCH = SC * SH;
  const float inv = q_rcp(SL * SCH), invL = inv * SL;
  const float l = (q.fy - p.fy) * 116.0f * SCH * inv;
  const float ch = (C2p - C1p) * SH * invL;
  const float h = dH * SC * invL;
  return q_sqrt(fmaxf(fmaf(l, l, fmaf(ch, ch, fmaf(h, h, RT * ch * h))), 0.0f));
}

// Rows of W pixels, `total` of them in all (a dense image is one long run cut
// into rows of any width). WORD: uint8 planes on 4-byte boundaries, read four
// pixels at a time; the last word of a row may hold up to three bytes past it,
// which are readable (aligned, in the same word as a pixel) and not counted.
struct Run { int w, h; int64_t total, sn, sc, sh; };

template <typename T, bool WORD>
__global__ __launch_bounds__(NT) void de_kernel(const T* __restrict__ x, const T* __restrict__ y, Run g,
                                                int rows, float inv_l, Weights k, SrgbTable tab,
                                                double* __restrict__ partial) {
  constexpr bool U8 = sizeof(T) == 1;
  constexpr int PX = WORD ? 4 : 1;
  __shared__ float lut[256];
  __shared__ double smem[32];
  const int tid = threadIdx.x;
  if (U8) {
    for (int i = tid; i < 256; i += blockDim.x) lut[i] = tab.lin[i];
    __syncthreads();
  }
  const int cx = (blockIdx.x * blockDim.x + tid) * PX;
  const int64_t base = blockIdx.z * g.sn;
  FF acc = {0.0f, 0.0f};
  if (cx < g.w) {
    const int y1 = min((static_cast<int>(blockIdx.y) + 1) * rows, g.h);
    for (int r = blockIdx.y * rows; r < y1; ++r) {
      const int64_t left = g.total - (static_cast<int64_t>(r) * g.w + cx);
      if (left <= 0) break;
      const int64_t o = base + r * g.sh + cx;
      if (WORD) {
        unsigned int w[6];
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
          w[i] = *reinterpret_cast<const unsigned int*>(x + o + i * g.sc);
          w[3 + i] = *reinterpret_cast<const unsigned int*>(y + o + i * g.sc);
        }
        float d[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          float v[6];
          #pragma unroll
          for (int i = 0; i < 6; ++i) v[i] = lut[(w[i] >> (8 * j)) & 255u];
          d[j] = delta_e(to_lab(v[0], v[1], v[2]), to_lab(v[3], v[4], v[5]), k);
        }
        const int64_t n = min(left, static_cast<int64_t>(g.w - cx));
        if (n < 4) {
          d[3] = 0.0f;
          if (n < 3) d[2] = 0.0f;
          if (n < 2) d[1] = 0.0f;
        }
        acc.add((d[0] + d[1]) + (d[2] + d[3]));
      } else {
        float v[6];
        bool bad = false;         // a NaN: the PyTorch path scores that pixel 0
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
          if (U8) {
            v[i] = lut[*reinterpret_cast<const unsigned char*>(x + o + i * g.sc)];
            v[3 + i] = lut[*reinterpret_cast<const unsigned char*>(y + o + i * g.sc)];
          } else {
            const float a = ld(x, o + i * g.sc), b = ld(y, o + i * g.sc);
            bad |= a != a || b != b;
            v[i] = srgb_eotf(__saturatef(a * inv_l));
            v[3 + i] = srgb_eotf(__saturatef(b * inv_l));
          }
        }
        const float d = delta_e(to_lab(v[0], v[1], v[2]), to_lab(v[3], v[4], v[5]), k);
        acc.add(bad ? 0.0f : d);
      }
    }
  }
  double v[1] = {acc.value()};
  block_sum(v, smem);
  if (tid == 0)
    partial[(static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x] = v[0];
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// out: N per-image means, then their mean. work == null: only report its size.
FA_API int fa_iqa_cuda_ciede2000(const void* x, const void* y, int dtype, int N, int H, int W,
                                 int64_t sn, int64_t sc, int64_t sh, double inv_range,
                                 double kL, double kC, double kH, double* out,
                                 void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || H < 1 || W < 1 || N > 65535) return FA_E_SHAPE;
  const bool word = dtype == FA_U8 && work &&
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y) | sn | sc | sh) & 3) == 0;
  const int64_t total = static_cast<int64_t>(H) * W;
  Run g{W, H, total, sn, sc, sh};
  if (sh == W) {                      // dense: whole blocks, whatever the width
    g.w = 1024;
    g.sh = 1024;
    g.h = static_cast<int>((total + 1023) / 1024);
  }
  const int bw = NT * (word ? 4 : 1);
  const int rows = max(16 / (word ? 4 : 1), div_up(g.h, 65535));
  const dim3 grid(div_up(g.w, bw), div_up(g.h, rows), N);
  if (!work) {                        // for the narrower blocks: an upper bound
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = 8 * (static_cast<int64_t>(N) * div_up(g.w, NT) * div_up(g.h, 4));
    return FA_OK;
  }
  if (!x || !y || !out) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const Weights k{(float)kL, (float)(0.015 * kL), (float)kC, (float)(0.045 * kC),
                  (float)kH, (float)(0.015 * kH)};
  const SrgbTable& tab = srgb_table(inv_range);
  double* partial = static_cast<double*>(work);
  FA_IQA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    if (word)
      de_kernel<scalar_t, sizeof(scalar_t) == 1><<<grid, NT, 0, st>>>(xp, yp, g, rows, (float)inv_range,
                                                                      k, tab, partial);
    else
      de_kernel<scalar_t, false><<<grid, NT, 0, st>>>(xp, yp, g, rows, (float)inv_range, k, tab, partial);
  })
  FA_LAUNCH_CHECK();
  mean_rows_kernel<<<N + 1, 128, 0, st>>>(partial, static_cast<int>(grid.x * grid.y), N,
                                          static_cast<double>(total), out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
