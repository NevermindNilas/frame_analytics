// MS-GMSD on CUDA: one kernel per two scales, which pools its input into the
// first of them, that into the second, and accumulates the GMS deviation of
// both.
//
// A thread owns two columns of the first scale, i.e. one of the second, and
// walks down two rows (one) at a time. The 3x3 Prewitt sums split into row
// differences and row sums, so a step only needs what the threads to the right
// have in the same rows: that goes through shared memory behind one barrier,
// with two alternating buffers so that a step's readers may overlap the next
// step's writers. The rows above live in registers.
//
// What is stored is every second scale: a sixteenth of the input's pixels,
// then 1/256.
//
// The deviation is accumulated on d = 1 - GMS = (g1 - g2)^2 / (g1^2 + g2^2 + T),
// which has the same variance as GMS, no cancellation near GMS = 1, and is
// exactly 0 for identical images. Pooled samples and gradients keep their
// integer factors (4 per pooling, 3 for Prewitt); T and eps are scaled instead.
// d itself is summed eight times too large, and the final reduction undoes it.

#include "pyramid_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int BX = 128, OWN = BX - 2;  // threads; the last two only feed the others
constexpr int MAX_SCALES = 16;
constexpr int MAX_TH = 62;             // second-scale rows per tile, even

struct Eps { float T8, eps; };         // T / 8 and eps, times (3 * sample factor)^2

struct Plan {
  int m;
  Track track[2 * MAX_SCALES];         // sum d, sum d^2 of every scale
  double inv[MAX_SCALES];              // 1 / samples per image
  double weight[MAX_SCALES];           // normalised, / 64 for the deviation of 8 d
};

// within an ulp, without sqrtf's slow-path branches; s is at least TINY
constexpr float TINY = 1e-36f;
__device__ __forceinline__ float root(float s) {
  float r;                                 // rsqrtf less its scaling of subnormals
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(s));
  const float g = s * r;
  return fmaf(0.5f * r, fmaf(-g, g, s), g);
}

// 8 d. An eighth of the denominator stays under 2^126, from where on
// rcp_approx returns 0, i.e. no difference at all.
__device__ __forceinline__ float loss8(float ax, float ay, float bx, float by, Eps e) {
  const float s1 = fmaf(ax, ax, fmaf(ay, ay, e.eps)), s2 = fmaf(bx, bx, fmaf(by, by, e.eps));
  const float df = root(s1) - root(s2);
  return df * df * rcp_approx(fmaf(0.125f, s1, fmaf(0.125f, s2, e.T8)));
}

// H, W: size of the first scale. partials + first: 4 float2 per block (sum d,
// sum d^2 of either scale), images contiguous. nx, ny: the second scale, rows of ns.
template <typename T, bool DOWN, int A>
__global__ __launch_bounds__(BX) void scales_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape s, int H, int W, Eps e1, Eps e2,
    bool two, int th, float2* partials, int64_t first, float* __restrict__ nx, float* __restrict__ ny,
    int ns, Plan p, Final fin) {
  __shared__ float4 xch[2][3][BX + 2];     // per buffer: x's 2x2 samples, y's, both second-scale ones
  __shared__ float2 smem[4 * 32];
  __shared__ unsigned int flag;
  constexpr int F = DOWN ? 2 : 1;          // input pixels per sample and axis
  const int tx = threadIdx.x, k = blockIdx.x * OWN + tx;
  const int H2 = H / 2, W2 = W / 2;
  const int q0 = blockIdx.y * th, q1 = min(q0 + th, (H + 1) / 2);
  const int steps = q1 - q0 + 2;
  const bool own = tx < OWN;
  const float c0 = 2 * k < W - 2 ? 1.0f : 0.0f, c1 = 2 * k + 1 < W - 2 ? 1.0f : 0.0f;
  const float c2 = k < W2 - 2 ? 1.0f : 0.0f;
  // Threads outside the image read its first columns, like the rest of their
  // warp. Not whole: only the first of the thread's two columns exists.
  const bool inside = 2 * k < W, whole = 2 * k + 1 != W;
  const int e0 = inside ? F * 2 * k : 0;
  const int64_t base = s.at(blockIdx.z / s.c, blockIdx.z % s.c, 0, e0);
  const char* xb = reinterpret_cast<const char*>(x + base);
  const char* yb = reinterpret_cast<const char*>(y + base);
  const int pitch = static_cast<int>(s.sh * static_cast<int64_t>(sizeof(T)));   // bytes
  const int64_t lob = static_cast<int64_t>(blockIdx.z) * H2 * ns + k;
  float *nxb = nx + lob, *nyb = ny + lob;

  if (tx < 4)
    for (int i = 0; i < 3; ++i)
      xch[tx & 1][i][BX + (tx >> 1)] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  // [step parity][image][row][column]: differences and sums along the rows
  float d1[2][2][2][2], r1[2][2][2][2], d2[2][2], r2[2][2];
#pragma unroll
  for (int i = 0; i < 16; ++i) d1[i >> 3][(i >> 2) & 1][(i >> 1) & 1][i & 1] =
                               r1[i >> 3][(i >> 2) & 1][(i >> 1) & 1][i & 1] = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) d2[i >> 1][i & 1] = r2[i >> 1][i & 1] = 0.0f;
  FF acc[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};

  // rows 2n and 2n + 1 of the first scale: [row][image][input row]
  Quad<A, T> ahead[2][2][F];
  const auto fetch = [&](int n) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const int64_t o = static_cast<int64_t>(F * min(2 * n + r, H - 1)) * pitch;
#pragma unroll
      for (int j = 0; j < 2 * F; ++j) {
        const T* p = reinterpret_cast<const T*>(((j & 1) ? yb : xb) + o + (j >> 1) * static_cast<int64_t>(pitch));
        if (whole) {
          ahead[r][j & 1][j >> 1].load(p);
        } else {
          const int col[4] = {0, 1, -1, -1};
          ahead[r][j & 1][j >> 1].pick(p, col);
        }
      }
    }
  };
  if constexpr (DOWN) fetch(q0);

  for (int i0 = 0; i0 < steps; i0 += 2) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = i0 + u, n = q0 + i;    // loads rows 2n, 2n + 1
      float v[2][2][2];
      if constexpr (DOWN) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = j >> 1, im = j & 1;
          float a[4], b[4];
          ahead[r][im][0].get(a);
          ahead[r][im][1].get(b);
          v[im][r][0] = (a[0] + a[1]) + (b[0] + b[1]);
          v[im][r][1] = (a[2] + a[3]) + (b[2] + b[3]);
        }
        fetch(n + 1);
      } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int r = j >> 1, im = j & 1;
          const T* p = reinterpret_cast<const T*>((im ? yb : xb) +
                                                  static_cast<int64_t>(min(2 * n + r, H - 1)) * pitch);
          v[im][r][0] = ld(p, 0);
          v[im][r][1] = whole ? ld(p, 1) : 0.0f;
        }
      }
      float w[2];
#pragma unroll
      for (int im = 0; im < 2; ++im) w[im] = (v[im][0][0] + v[im][0][1]) + (v[im][1][0] + v[im][1][1]);
      float4* px = &xch[u][0][tx];
      px[0] = make_float4(v[0][0][0], v[0][0][1], v[0][1][0], v[0][1][1]);
      px[BX + 2] = make_float4(v[1][0][0], v[1][0][1], v[1][1][0], v[1][1][1]);
      *reinterpret_cast<float2*>(&px[2 * (BX + 2)]) = make_float2(w[0], w[1]);
      if (nx && own && n < min(q1, H2) && k < W2) {
        constexpr float q = DOWN ? 0.0625f : 0.25f;
        const int64_t o = static_cast<int64_t>(n) * ns;
        nxb[o] = q * w[0];
        nyb[o] = q * w[1];
      }
      __syncthreads();

      // rows 2n - 2 and 2n - 1 of the first scale
      float dx[2][2][2], dy[2][2][2];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        const float4 z = px[im * (BX + 2) + 1];
        const float right[2][2] = {{z.x, z.y}, {z.z, z.w}};
        float(&dn)[2][2] = d1[u][im];
        float(&rn)[2][2] = r1[u][im];
        const float(&dp)[2][2] = d1[u ^ 1][im];
        const float(&rp)[2][2] = r1[u ^ 1][im];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
          const float a = v[im][r][0], b = v[im][r][1], c = right[r][0], d = right[r][1];
          dn[r][0] = a - c;
          dn[r][1] = b - d;
          rn[r][0] = (b + c) + a;
          rn[r][1] = (b + c) + d;
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const float mid = dp[1][c] + dn[0][c];
          dx[im][0][c] = mid + dp[0][c];
          dx[im][1][c] = mid + dn[1][c];
          dy[im][0][c] = rp[0][c] - rn[0][c];
          dy[im][1][c] = rp[1][c] - rn[1][c];
        }
      }
      const bool mine = i >= 1 && n <= q1;
      float t = 0.0f, tt = 0.0f;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float m = mine && 2 * n - 2 + r < H - 2 ? 1.0f : 0.0f;
        const float a = m * c0 * loss8(dx[0][r][0], dy[0][r][0], dx[1][r][0], dy[1][r][0], e1);
        const float b = m * c1 * loss8(dx[0][r][1], dy[0][r][1], dx[1][r][1], dy[1][r][1], e1);
        t += a + b;
        tt = fmaf(a, a, fmaf(b, b, tt));
      }
      acc[0].add(t);
      acc[1].add(tt);

      // row n - 2 of the second scale
      const float2 wr = *reinterpret_cast<const float2*>(&px[2 * (BX + 2) + 1]);
      const float2 wq = *reinterpret_cast<const float2*>(&px[2 * (BX + 2) + 2]);
      float ex[2], ey[2];
#pragma unroll
      for (int im = 0; im < 2; ++im) {
        const float b = im ? wr.y : wr.x, c = im ? wq.y : wq.x;
        const float d = w[im] - c, r = (w[im] + b) + c;
        ex[im] = d + d2[u ^ 1][im] + d2[u][im];
        ey[im] = r2[u][im] - r;
        d2[u][im] = d;
        r2[u][im] = r;
      }
      if (two) {
        const float m = i >= 2 && n - 2 < min(q1, H2 - 2) ? c2 : 0.0f;
        const float d = m * loss8(ex[0], ey[0], ex[1], ey[1], e2);
        acc[2].add(d);
        acc[3].add(d * d);
      }
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (!own) acc[i].hi = acc[i].lo = 0.0f;
  __syncthreads();
  block_sum_ff(acc, smem);
  if (tx == 0) {
    float2* o = partials + first + 4 * ((static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
                                        blockIdx.x);
#pragma unroll
    for (int i = 0; i < 4; ++i) put_partial(o + i, acc[i]);
  }
  if (!fin.done) return;
  const int n = blockIdx.z / s.c;
  if (!last_block(fin, n, &flag)) return;
  double* sums = reinterpret_cast<double*>(smem);
  gather(partials, p.track, 2 * p.m, n, sums);
  if (tx < p.m) {
    const double mean = sums[2 * tx] * p.inv[tx];
    const double var = sums[2 * tx + 1] * p.inv[tx] - mean * mean;
    sums[2 * tx] = p.weight[tx] * (var < 0.0 ? 0.0 : var);
  }
  __syncthreads();
  if (tx == 0) {
    double sum = 0.0;
    for (int i = 0; i < p.m; ++i) sum += sums[2 * i];
    fin.out[n] = sqrt(sum);
  }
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
  const int64_t planes = static_cast<int64_t>(N) * C;
  Plan p{};
  p.m = m;
  const int launches = (m + 1) / 2;
  int hs[MAX_SCALES + 1], ws[MAX_SCALES + 1], th[(MAX_SCALES + 1) / 2];
  int64_t first[(MAX_SCALES + 1) / 2];
  int64_t np = 0, nf[2] = {0, 0};             // the levels stored alternate between two buffers
  hs[0] = down ? H / 2 : H;
  ws[0] = down ? W / 2 : W;
  for (int i = 0; i < m; ++i) {
    if (hs[i] < 3 || ws[i] < 3) return FA_E_SHAPE;
    p.inv[i] = 1.0 / (static_cast<double>(C) * (hs[i] - 2) * (ws[i] - 2));
    hs[i + 1] = hs[i] / 2;
    ws[i + 1] = ws[i] / 2;
  }
  for (int l = 0; l < launches; ++l) {
    const int rows = (hs[2 * l] + 1) / 2, tiles = div_up((ws[2 * l] - 1) / 2, OWN);
    th[l] = tile_rows(rows, planes * tiles, 2, 2, 2, MAX_TH,
                      full_blocks(l || dtype == FA_F32 ? 4 : 1));
    const int cols = C * tiles * div_up(rows, th[l]);
    for (int k = 4 * l; k < 4 * l + 4 && k < 2 * m; ++k) p.track[k] = Track{np + (k & 3), 4, cols};
    first[l] = np;
    np += int64_t{4} * N * cols;
    if (l + 1 < launches) {
      const int64_t sz = 2 * planes * hs[2 * l + 1] * ((ws[2 * l + 1] + 3) / 4 * 4);
      if (sz > nf[l & 1]) nf[l & 1] = sz;
    }
  }
  const int64_t nc = (N + int64_t{3}) / 4 * 4;        // block counters
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = np * 8 + (nc + nf[0] + nf[1]) * 4;
    return FA_OK;
  }
  if (!x || !y || !weights || !out) return FA_E_ARG;
  // a single sample has no deviation, whatever its square rounds to
  for (int i = 0; i < m; ++i) p.weight[i] = p.inv[i] == 1.0 ? 0.0 : weights[i] / 64.0;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  float2* partial = static_cast<float2*>(work);
  unsigned int* done = reinterpret_cast<unsigned int*>(partial + np);
  float* buf[2] = {reinterpret_cast<float*>(done + nc), nullptr};
  buf[1] = buf[0] + nf[0];
  cudaMemsetAsync(done, 0, N * sizeof(unsigned int), st);
  FA_LAUNCH_CHECK();

  const float *cx = nullptr, *cy = nullptr;
  for (int l = 0; l < launches; ++l) {
    const int h = hs[2 * l], w = ws[2 * l], h2 = hs[2 * l + 1], ns = (ws[2 * l + 1] + 3) / 4 * 4;
    const bool two = 2 * l + 1 < m;
    float* nx = l + 1 < launches ? buf[l & 1] : nullptr;
    float* ny = nx ? nx + planes * h2 * ns : nullptr;
    const dim3 grid(div_up((w - 1) / 2, OWN), div_up((h + 1) / 2, th[l]), static_cast<unsigned>(planes));
    const Final fin{nx ? nullptr : done, out, C * grid.x * grid.y};
    const bool pool = l > 0 || down;
    const double f1 = pool ? 144.0 : 9.0, f2 = 16.0 * f1;
    const Eps e1{(float)(0.125 * f1 * Tc), fmaxf((float)(f1 * eps), TINY)},
              e2{(float)(0.125 * f2 * Tc), fmaxf((float)(f2 * eps), TINY)};
    const auto go = [&](auto px, auto py, const Shape& s) {
      typedef typename std::remove_cv<typename std::remove_pointer<decltype(px)>::type>::type T;
      const auto launch = [&](auto d, auto a) {
        scales_kernel<T, decltype(d)::value, decltype(a)::value><<<grid, BX, 0, st>>>(
            px, py, s, h, w, e1, e2, two, th[l], partial, first[l], nx, ny, ns, p, fin);
      };
      typedef std::integral_constant<int, 0> no;
      typedef std::integral_constant<int, 1> yes;
      if (!pool) launch(std::false_type(), no());
      else if (rows_aligned(px, py, s)) launch(std::true_type(), yes());
      else launch(std::true_type(), no());
    };
    if (l == 0) {
      const Shape s{N, C, H, W, sn, sc, sh};
      FA_IQA_DISPATCH(dtype, {
        go(static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), s);
      })
    } else {
      const int64_t rs = (ws[2 * l - 1] + 3) / 4 * 4, hw = hs[2 * l - 1] * rs;
      go(cx, cy, Shape{N, C, hs[2 * l - 1], ws[2 * l - 1], C * hw, hw, rs});
    }
    FA_LAUNCH_CHECK();
    cx = nx;
    cy = ny;
  }
  return FA_OK;
}

}  // extern "C"
