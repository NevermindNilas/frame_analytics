// SSIMULACRA 2 on CUDA.
//
//   scale_kernel (the input)   reads the pair once: scale 0, and level 1 of
//                              the linear-light pyramid as a by-product
//   pyramid_kernel             level 1 -> levels 2..5
//   scale_kernel (the levels)  scales 1..5 in a single launch
//   combine_kernel             108 norms -> the score
//
// so the only planes ever stored are the linear pyramid from half size down.
//
// A scale is walked by blocks that own 64 output columns and a strip of rows.
// Ten rows at a time are staged in shared memory as XYB (2x2 quads, which is
// also what the downsample wants); warp c then owns channel c and each of its
// lanes two columns: the horizontal taps read shared memory, the vertical ones
// a ring of rows held in registers, and the maps are folded into running sums.
//
// XYB is centred per channel, which removes the cancellation of
// E[x^2] - E[x]^2. The blur reads zeros outside the image, so near a border
// its weights sum to W < 1 and centring by c leaves (1 - W) terms behind; they
// are added back there and nowhere else.
//
// The outermost taps of the 11-tap filter are zero (1.6e-18): it is a 9-tap one.

#include "percept_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int NS = 6;                    // scales
constexpr int R = 4;                     // blur radius
constexpr int TW = 64, SW = TW + 2 * R;  // output and staged columns
constexpr int G = 10;                    // rows staged at a time
constexpr int QUADS = (G / 2) * (SW / 2);
constexpr int K = 2;                     // columns per thread
constexpr int NT = 3 * (TW / K);         // one warp per channel

struct Level {
  int h, w, ws;       // ws: row stride, even so that pixel pairs are aligned
  int tile_h;
  int cols, blocks;   // tiles per row, per image
  int first;          // index of its first tile within an image
  int64_t off;           // of the linear planes, in floats
  double inv_px;      // 1 / (h * w)
  __host__ __device__ int64_t at(int n, int img, int c, int y, int x) const {
    return off + (((static_cast<int64_t>(n) * 2 + img) * 3 + c) * h + y) * ws + x;
  }
};

struct Plan {
  int scales, blocks;       // blocks: tiles per image, all scales
  float w[R + 1];           // folded taps, centre first
  float miss[R + 2];        // filter mass lost with k taps outside
  Level lv[NS];
};

// distance of XYB from the per-channel centre; y_c is Y's
constexpr float CEN_X = 0.42f, CEN_Y = 0.45f, CEN_B = 0.55f;
constexpr double BIAS = 0.0037930732552754493, BIAS_CBRT = 0.15595420054924863;

// CLAMP: the input may be negative (never so for uint8)
template <bool CLAMP>
__device__ __forceinline__ void xyb_centred(const float* v, float* o) {
  const float r = v[0], g = v[1], b = v[2];
  const float m0 = fmaf(0.30f, r, fmaf(0.622f, g, fmaf(0.078f, b, (float)BIAS)));
  const float m1 = fmaf(0.23f, r, fmaf(0.692f, g, fmaf(0.078f, b, (float)BIAS)));
  const float m2 = fmaf(0.24342268924547819f, r, fmaf(0.20476744424496821f, g,
                        fmaf(0.55180986650955360f, b, (float)BIAS)));
  const float c0 = cbrt_pos<CLAMP>(m0), c1 = cbrt_pos<CLAMP>(m1), c2 = cbrt_pos<CLAMP>(m2);
  const float y = 0.5f * (c0 + c1);
  o[0] = 7.0f * (c0 - c1);
  o[1] = y - (float)(BIAS_CBRT - 0.01 + 0.45);
  o[2] = c2 - y;
}

// The three error maps of one pixel, folded into {sum, sum of 4th powers} x
// {ssim, ringing, blurring}. See ssimulacra2.py (_scale_maps) for the
// rearrangement: identical images give exact zeros.
struct Pix {
  float q, sd, den, t1, t2;
  __device__ __forceinline__ void fold(float (&a)[6]) const {
    const float num = (den - sd) + q;
    const float d = fmaxf(fdiv(fmaf(q, num, sd - q), den), 0.0f);
    const float d2 = d * d;
    a[0] += d;
    a[1] = fmaf(d2, d2, a[1]);
    const float e1 = fabsf(t1);
    const float e = fdiv(fabsf(t2) - e1, 1.0f + e1);
    const float e2 = e * e;
    if (e > 0.0f) {
      a[2] += e;
      a[3] = fmaf(e2, e2, a[3]);
    } else {
      a[4] -= e;
      a[5] = fmaf(e2, e2, a[5]);
    }
  }
};

// SCALE0: x, y are the images, `lin` receives level 1 (if there is one);
// otherwise x is the pyramid and the block finds its own scale.
template <typename T, bool SCALE0>
__global__ __launch_bounds__(NT) void scale_kernel(const T* __restrict__ x, const T* __restrict__ y,
                                                   Shape sh, bool pairs, float inv_l,
                                                   const float* __restrict__ lut_g, Plan p,
                                                   float* __restrict__ lin,
                                                   float2* __restrict__ partial) {
  __shared__ float2 s[3][2][G * SW / 2];
  __shared__ float lut[(SCALE0 && is_u8<T>::value) ? 256 : 1];
  const int tid = threadIdx.x, ch = tid >> 5, lane = tid & 31;
  const int n = blockIdx.y;
  int b = blockIdx.x, k = 0;
  if (!SCALE0) {
    b += p.lv[1].first;
    k = 1;
    while (k + 1 < p.scales && b >= p.lv[k + 1].first) ++k;
    b -= p.lv[k].first;
  }
  const Level& L = p.lv[k];
  const int H = L.h, W = L.w;
  const int x0 = (b % L.cols) * TW, y0 = (b / L.cols) * L.tile_h;
  const int rows_in = min(L.tile_h, H - y0) + 2 * R;
  const bool down = SCALE0 && p.scales > 1;
  const int64_t sy = SCALE0 ? sh.sh : L.ws, sc = SCALE0 ? sh.sc : static_cast<int64_t>(H) * L.ws;
  const T* const px[2] = {SCALE0 ? x + sh.at(n, 0, 0, 0) : x + L.at(n, 0, 0, 0, 0),
                          SCALE0 ? y + sh.at(n, 0, 0, 0) : x + L.at(n, 1, 0, 0, 0)};

  if (SCALE0 && is_u8<T>::value)
    for (int i = tid; i < 256; i += NT) lut[i] = lut_g[i];

  const int c0 = x0 + K * lane;
  const bool edge_x = x0 < R || x0 + TW + R > W;
  const float cen = ch == 0 ? CEN_X : ch == 1 ? CEN_Y : CEN_B;

  float ring[G][K][4];        // horizontal sums of the last rows
  float raw[G][K][2];         // the rows themselves, delayed by R
  // Plain float32 within a thread: at most ~100 terms, unbiased, and thousands
  // of threads are then added in float-float.
  float a[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int r0 = 0; r0 < rows_in; r0 += G) {
    __syncthreads();
    for (int q = tid; q < QUADS; q += NT) {
      const int qr = q / (SW / 2), qc = q % (SW / 2);
      const int iy = y0 - R + r0 + 2 * qr, ix = x0 - R + 2 * qc;
      float2* o = &s[0][0][2 * qr * (SW / 2) + qc];
      if (iy < 0 || iy >= H || ix < 0 || ix >= W || r0 + 2 * qr >= rows_in) {
#pragma unroll
        for (int i = 0; i < 6; ++i)
          o[i * (G * SW / 2)] = o[i * (G * SW / 2) + SW / 2] = make_float2(0.0f, 0.0f);
        continue;
      }
      // an odd last row or column is averaged with a repeat of itself, but
      // the blur sees zeros there
      const bool in_x = ix + 1 < W, in_y = iy + 1 < H;
      const int dx = in_x ? 1 : 0;
      const int64_t dy = in_y ? sy : 0;
      const bool keep = down && iy >= y0 && iy < y0 + L.tile_h && ix >= x0 && ix < x0 + TW;
      float v[2][4][3];
      if (pairs && in_x) {
#pragma unroll
        for (int i = 0; i < 6; ++i) {
          const T* f = px[i / 3] + (iy * sy + ix) + i % 3 * sc;
          const float2 t = Eotf<T, !SCALE0>::pair(f, inv_l, lut);
          const float2 u = Eotf<T, !SCALE0>::pair(f + dy, inv_l, lut);
          v[i / 3][0][i % 3] = t.x;
          v[i / 3][1][i % 3] = t.y;
          v[i / 3][2][i % 3] = u.x;
          v[i / 3][3][i % 3] = u.y;
        }
      } else {
#pragma unroll
        for (int i = 0; i < 6; ++i) {
          const T* f = px[i / 3] + (iy * sy + ix) + i % 3 * sc;
#pragma unroll
          for (int j = 0; j < 4; ++j)
            v[i / 3][j][i % 3] =
                Eotf<T, !SCALE0>::get(f + ((j & 1) ? dx : 0) + ((j & 2) ? dy : 0), 0, inv_l, lut);
        }
      }
      if (keep) {
#pragma unroll
        for (int i = 0; i < 6; ++i)
          lin[p.lv[1].at(n, i / 3, i % 3, iy >> 1, ix >> 1)] =
              0.25f * ((v[i / 3][0][i % 3] + v[i / 3][1][i % 3]) +
                       (v[i / 3][2][i % 3] + v[i / 3][3][i % 3]));
      }
#pragma unroll
      for (int img = 0; img < 2; ++img) {
        float u[4][3];
#pragma unroll
        for (int j = 0; j < 4; ++j) xyb_centred<!is_u8<T>::value>(v[img][j], u[j]);
        if (!(in_x && in_y)) {
#pragma unroll
          for (int c = 0; c < 3; ++c) {
            if (!in_x) u[1][c] = u[3][c] = 0.0f;
            if (!in_y) u[2][c] = u[3][c] = 0.0f;
          }
        }
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          float2* oi = o + (c * 2 + img) * (G * SW / 2);
          oi[0] = make_float2(u[0][c], u[1][c]);
          oi[SW / 2] = make_float2(u[2][c], u[3][c]);
        }
      }
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < G; ++g) {
      const int r = r0 + g;
      if (r >= rows_in) break;
      {
        const float* s1 = reinterpret_cast<const float*>(s[ch][0]) + g * SW + K * lane;
        const float* s2 = reinterpret_cast<const float*>(s[ch][1]) + g * SW + K * lane;
        float v1[2 * R + K], v2[2 * R + K], vp[2 * R + K], vd[2 * R + K];
#pragma unroll
        for (int j = 0; j < 2 * R + K; ++j) {
          v1[j] = s1[j];
          v2[j] = s2[j];
        }
#pragma unroll
        for (int j = 0; j < 2 * R + K; ++j) {
          const float d = v1[j] - v2[j];
          vp[j] = fmaf(v1[j], v1[j], v2[j] * v2[j]);
          vd[j] = d * d;
        }
#pragma unroll
        for (int i = 0; i < K; ++i) {
          const float* v[4] = {v1 + i, v2 + i, vp + i, vd + i};
#pragma unroll
          for (int m = 0; m < 4; ++m) {
            float t = p.w[0] * v[m][R];
#pragma unroll
            for (int j = 1; j <= R; ++j) t = fmaf(p.w[j], v[m][R - j] + v[m][R + j], t);
            ring[g][i][m] = t;
          }
          raw[g][i][0] = v1[i + R];
          raw[g][i][1] = v2[i + R];
        }
      }
      if (r < 2 * R) continue;
      Pix px[K];
      float m12[K];
#pragma unroll
      for (int i = 0; i < K; ++i) {
        float f[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
          float t = p.w[0] * ring[(g + G - R) % G][i][m];
#pragma unroll
          for (int j = 1; j <= R; ++j)
            t = fmaf(p.w[j], ring[(g + G - R - j) % G][i][m] + ring[(g + G - R + j) % G][i][m], t);
          f[m] = t;
        }
        const float dm = f[0] - f[1];
        px[i].q = dm * dm;
        px[i].sd = f[3];
        px[i].den = fmaf(-f[0], f[0], fmaf(-f[1], f[1], f[2])) + 0.0009f;
        px[i].t1 = raw[(g + G - R) % G][i][0] - f[0];
        px[i].t2 = raw[(g + G - R) % G][i][1] - f[1];
        m12[i] = f[0] + f[1];
      }
      const int oy = y0 + r - 2 * R;
      if (edge_x || oy < R || oy + R >= H) {
        const float miss_y = p.miss[max(0, R - oy)] + p.miss[max(0, oy + R - (H - 1))];
#pragma unroll
        for (int i = 0; i < K; ++i) {
          const int cx = c0 + i;
          const float miss_x = p.miss[max(0, R - cx)] +
                               p.miss[min(R + 1, max(0, cx + R - (W - 1)))];
          const float miss = miss_x + miss_y - miss_x * miss_y;
          const float e = miss * cen;
          px[i].den = fmaf(2.0f * e, fmaf(cen, 1.0f - miss, m12[i]), px[i].den);
          px[i].t1 += e;
          px[i].t2 += e;
          if (cx >= W) px[i] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f};
        }
      }
#pragma unroll
      for (int i = 0; i < K; ++i) px[i].fold(a);
    }
  }

  // one row per value, so that the lanes that add it up read neighbours
  float2* o = partial + (n * int64_t(18) + ch * 6) * p.blocks + L.first + b;
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    const FF t = warp_sum(FF{a[i], 0.0f});
    if (lane == 0) o[static_cast<int64_t>(i) * p.blocks] = make_float2(t.hi, t.lo);
  }
}

// Level 1 -> 2..5, one 32x32 tile of level 1 of one plane per block. Each
// level is the box mean of the one above, whose odd last row or column repeats.
__global__ void pyramid_kernel(Plan p, float* __restrict__ lin) {
  __shared__ float t[16 * 16];
  const int tid = threadIdx.x, pl = blockIdx.z % 6, n = blockIdx.z / 6;
  for (int k = 2; k < p.scales; ++k) {
    const Level &a = p.lv[k - 1], &b = p.lv[k];
    const int side = 32 >> (k - 1);
    const float* src = lin + a.at(n, pl / 3, pl % 3, 0, 0);
    float* dst = lin + b.at(n, pl / 3, pl % 3, 0, 0);
    const int bx = blockIdx.x * side, by = blockIdx.y * side;
    float keep[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int e = tid + i * 64;
      keep[i] = 0.0f;
      if (e >= side * side) continue;
      const int ry = e / side, rx = e % side;
      if (by + ry >= b.h || bx + rx >= b.w) continue;
      const int y0 = 2 * ry, x0 = 2 * rx;
      const int y1 = min(2 * (by + ry) + 1, a.h - 1) - 2 * by;
      const int x1 = min(2 * (bx + rx) + 1, a.w - 1) - 2 * bx;
      float v;
      if (k == 2) {
        const float* q = src + static_cast<int64_t>(2 * by) * a.ws + 2 * bx;
        v = 0.25f * ((q[static_cast<int64_t>(y0) * a.ws + x0] + q[static_cast<int64_t>(y0) * a.ws + x1]) +
                     (q[static_cast<int64_t>(y1) * a.ws + x0] + q[static_cast<int64_t>(y1) * a.ws + x1]));
      } else {
        v = 0.25f * ((t[y0 * 2 * side + x0] + t[y0 * 2 * side + x1]) +
                     (t[y1 * 2 * side + x0] + t[y1 * 2 * side + x1]));
      }
      keep[i] = v;
      dst[static_cast<int64_t>(by + ry) * b.ws + bx + rx] = v;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (tid + i * 64 < side * side) t[tid + i * 64] = keep[i];
    __syncthreads();
  }
}

// Rows per tile: tall enough to make the 2R halo rows cheap, short enough for
// at least `want` tiles. G * i - 2R of them, so no staged group is wasted.
static int tile_rows(int64_t cols, int h, int want) {
  int t = 6 * G - 2 * R;
  while (t > 2 * G - 2 * R && cols * div_up(h, t) < want) t -= G;
  return t;
}

struct Weights { double w[108]; };

// t^(1/4) for t >= 0: a float32 root and one Newton step
__device__ __forceinline__ double root4(double t) {
  const float y = sqrtf(sqrtf(static_cast<float>(t)));
  if (!(y > 0.0f)) return t;
  const double y2 = static_cast<double>(y) * y;
  return y + static_cast<double>(static_cast<float>(fma(-y2, y2, t)) / (4.0f * y * y * y));
}


// Warp i sums value i of every scale; then one thread per norm.
__global__ void combine_kernel(const float2* __restrict__ partial, Plan p, Weights wt,
                               double* __restrict__ out) {
  __shared__ float2 sum[108];
  __shared__ double smem[32];
  const int tid = threadIdx.x, i = tid >> 5, lane = tid & 31;
  const float2* q = partial + (blockIdx.x * int64_t(18) + i) * p.blocks;
  // The loads of a batch go out together; the warp barrier keeps the compiler
  // from interleaving them with the sums, which would serialise them. (The loop
  // must stay uniform across the warp for it.)
#pragma unroll 1
  for (int k = 0; k < p.scales; ++k) {
    const Level& L = p.lv[k];
    const float2* f = q + L.first;
    FF s = {0.0f, 0.0f};
    for (int b = 0; b < L.blocks; b += 4 * 32) {
      float2 v[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[j] = b + j * 32 + lane < L.blocks ? f[b + j * 32 + lane] : make_float2(0.0f, 0.0f);
      __syncwarp();
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        s.lo = __fadd_rn(s.lo, v[j].y);
        s.add(v[j].x);
      }
    }
    s = warp_sum(s);
    if (lane == 0) sum[k * 18 + i] = make_float2(s.hi, s.lo);
  }
  __syncthreads();
  double v[1] = {0.0};
  if (tid < p.scales * 18) {
    const int k = tid / 18, j = tid % 18, ch = j / 6, map = (j % 6) >> 1, norm = j & 1;
    const float2 s = sum[tid];
    double t = (static_cast<double>(s.x) + s.y) * p.lv[k].inv_px;
    if (norm) t = root4(t);
    v[0] = fabs(t) * wt.w[((ch * p.scales + k) * 2 + norm) * 3 + map];
  }
  block_sum(v, smem);
  if (tid == 0) {
    const double s = v[0] * 0.9562382616834844;
    const double c = 2.326765642916932 * s - 0.020884521182843837 * s * s +
                     6.248496625763138e-05 * s * s * s;
    out[blockIdx.x] = c <= 0.0 ? 100.0 : 100.0 - 10.0 * pow(c, 0.6276336467831387);      // NaN stays
  }
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: the 11 filter taps; weights: 108 host doubles; lut: 256 device floats,
// uint8 -> linear light (uint8 input only). out: N device doubles.
// work == null: only report the scratch size.
FA_API int fa_iqa_cuda_ssimulacra2(const void* x, const void* y, int dtype, int N, int H, int W,
                                   int64_t sn, int64_t sc, int64_t sh, double inv_l,
                                   const void* lut, const double* taps, const double* weights,
                                   double* out, void* work, int64_t* work_bytes, int device,
                                   void* stream) {
  using namespace fa::iqa;
  if (N < 1 || N > 10000 || H < 8 || W < 8) return FA_E_SHAPE;
  Plan p{};
  int64_t nf = 0;
  for (int k = 0, h = H, w = W; k < NS; ++k) {
    if (k) {
      if (h < 8 || w < 8) break;      // upstream tests the scale above
      h = (h + 1) / 2;
      w = (w + 1) / 2;
    }
    Level& L = p.lv[k];
    L.h = h;
    L.w = w;
    L.ws = (w + 1) & ~1;
    L.inv_px = 1.0 / (static_cast<double>(h) * w);
    L.cols = div_up(w, TW);
    // three tiles per SM at scale 0, two over all the levels of the second launch
    L.tile_h = tile_rows(N * static_cast<int64_t>(L.cols), h, k ? 168 >> (2 * k - 2) : 240);
    L.blocks = L.cols * div_up(h, L.tile_h);
    L.first = p.blocks;
    p.blocks += L.blocks;
    L.off = nf;
    if (k) nf += int64_t(6) * N * h * L.ws;
    p.scales = k + 1;
  }
  const int64_t np = int64_t(18) * N * p.blocks;
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = np * 8 + nf * 4;
    return FA_OK;
  }
  if (!x || !y || !taps || !weights || !out || (dtype == FA_U8 && !lut)) return FA_E_ARG;
  for (int j = 0; j <= R; ++j) p.w[j] = static_cast<float>(taps[R + 1 + j]);
  double m = 0.0;
  for (int j = 0; j <= R + 1; ++j) {      // j taps outside: the j outermost of the nine
    p.miss[j] = static_cast<float>(m);
    if (j <= R) m += taps[1 + j];
  }
  Weights wt;
  for (int i = 0; i < 108; ++i) wt.w[i] = weights[i];

  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  float2* partial = static_cast<float2*>(work);
  float* lin = reinterpret_cast<float*>(partial + np);
  const Shape s{N, 3, H, W, sn, sc, sh};
  FA_IQA_DISPATCH(dtype, {
    scale_kernel<scalar_t, true><<<dim3(p.lv[0].blocks, N), NT, 0, st>>>(
        static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), s,
        pairs_aligned<scalar_t>(x, y, s), static_cast<float>(inv_l), static_cast<const float*>(lut), p, lin, partial);
  })
  FA_LAUNCH_CHECK();
  if (p.scales > 2) {
    pyramid_kernel<<<dim3(div_up(p.lv[1].w, 32), div_up(p.lv[1].h, 32), 6 * N), 64, 0, st>>>(p, lin);
    FA_LAUNCH_CHECK();
  }
  if (p.scales > 1) {
    scale_kernel<float, false><<<dim3(p.blocks - p.lv[0].blocks, N), NT, 0, st>>>(
        lin, nullptr, s, true, 1.0f, nullptr, p, nullptr, partial);
    FA_LAUNCH_CHECK();
  }
  combine_kernel<<<N, 18 * 32, 0, st>>>(partial, p, wt, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
