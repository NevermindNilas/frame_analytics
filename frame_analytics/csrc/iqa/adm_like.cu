// adm_like on CUDA. Both wavelets accumulate the *lost* detail
//
//   1 - min(|d|, |o|) / |o|   where |o| > T, 0 elsewhere,
//
// exactly 0 for identical images, in every pixel; the score is one minus it.
//
// haar: a level whose sides are both even splits into 2x2 cells that need no
// neighbours, so up to four such levels run in one kernel, three of them in
// registers, which writes only the level after them (and only if a scale is
// left to read it). An odd side shifts the nearest upsample by one pixel
// against the pooling cells; those levels take a kernel of their own, one
// level at a time.
//
// db2_like: one kernel per two levels. A thread owns four columns of the first
// and walks down its rows four at a time, i.e. one column and row of the low
// band two levels down. What the filters need from the columns either side
// goes through shared memory behind one barrier per step: the first level's
// edge pixels, and the previous step's low band for the second. Two buffers
// alternate, so that a step's readers may overlap the next step's writers.

#include "pyramid_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_SCALES = 16;

struct Plan {
  int scales, bands;                 // bands: 1 (haar) or 3 (db2)
  Track track[3 * MAX_SCALES];       // [scale * bands + band]: lost detail
  double inv[MAX_SCALES];            // 1 / samples per image and band
  double weight[MAX_SCALES], csf[3];
};

// score = clamp(sum_s w_s sum_g csf_g (1 - lost_sg / count_s), 0, 1), the sums
// unfused, so that identical images add up the weights as PyTorch does.
// sums: a double per track.
__device__ __forceinline__ void finish(const float2* partials, const Plan& p, const Final& fin,
                                       int n, double* sums) {
  const int tid = threadIdx.y * blockDim.x + threadIdx.x, count = p.scales * p.bands;
  gather(partials, p.track, count, n, sums);
  if (tid < count) {
    const int s = tid / p.bands;
    sums[tid] = __dmul_rn(1.0 - sums[tid] * p.inv[s], p.csf[tid - s * p.bands]);
  }
  __syncthreads();
  if (tid != 0) return;
  double score = 0.0;
  for (int s = 0; s < p.scales; ++s) {
    double sub = 0.0;
    for (int g = 0; g < p.bands; ++g) sub = __dadd_rn(sub, sums[s * p.bands + g]);
    score = __dadd_rn(score, __dmul_rn(sub, p.weight[s]));
  }
  fin.out[n] = score < 0.0 ? 0.0 : (score > 1.0 ? 1.0 : score);    // a NaN stays one
}

__device__ __forceinline__ float lost(float o, float d, float T, float eps) {
  const float ao = fabsf(o), ad = fabsf(d);
  const float den = fmaxf(ao, eps);
  // `ao <= ad` is false for a NaN, which then propagates as torch.minimum does
  const float m = ao <= ad ? ao : ad, q = rcp_approx(den);
  // q = 0: den is infinite or above 2^126; a quarter of it is not the latter
  const float r = q > 0.0f ? (den - m) * q : 1.0f - (0.25f * m) * rcp_approx(0.25f * den);
  return ao > T ? r : 0.0f;
}

// Two rows of one level (N columns, both images) -> N / 2 pooled samples.
// Columns from n (even) on lie outside the image.
template <int N>
__device__ __forceinline__ float haar_rows(const float (&o)[2][N], const float (&d)[2][N],
                                           float* low_o, float* low_d, int n, float T, float eps) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < N; i += 2) {
    const float mo = 0.25f * ((o[0][i] + o[0][i + 1]) + (o[1][i] + o[1][i + 1]));
    const float md = 0.25f * ((d[0][i] + d[0][i + 1]) + (d[1][i] + d[1][i + 1]));
    float t = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k)
      t += lost(o[k >> 1][i + (k & 1)] - mo, d[k >> 1][i + (k & 1)] - md, T, eps);
    if (i < n) s += t;
    low_o[i / 2] = mo;
    low_d[i / 2] = md;
  }
  return s;
}

constexpr int BX = 32, BY = 4;     // threads per block, haar
constexpr int TILE = BX * 8;       // haar_even: a block's width; a thread is 8 rows tall

// K levels of even sides. A thread owns two cells of 4 x 8 pixels half a block
// apart, so that a warp's load covers whole 32-byte sectors for every dtype
// at once: L1 may have dropped a sector before a second load asks for its
// other half. The third level pairs neighbouring threads, the fourth goes
// through shared memory. Sides that are no multiple of 8 (possible for K < 3)
// end in partial cells, which are whole at 2^K granularity. partials + first:
// K float2 per block.
template <typename T, int K, int A>
__global__ __launch_bounds__(BX * BY) void haar_even_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape s, int H, int W, float4 Tc, float eps,
    float2* partials, int64_t first, float* __restrict__ nx, float* __restrict__ ny, int ns, Plan p,
    Final fin) {
  __shared__ float2 smem[K * 32];
  __shared__ float2 low3[K > 3 ? BY : 1][K > 3 ? TILE / 8 : 1];    // third-level samples
  __shared__ unsigned int flag;
  const int tx = threadIdx.x;
  const int y0 = (blockIdx.y * BY + threadIdx.y) * 8;
  FF acc[K];
#pragma unroll
  for (int k = 0; k < K; ++k) acc[k].hi = acc[k].lo = 0.0f;

  // Cells outside the image read its first pixels and count nothing: the
  // whole warp runs in step, as the shuffles need.
  int x0[2], left[2];
  int64_t o0[2];
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    x0[j] = blockIdx.x * TILE + j * (TILE / 2) + tx * 4;
    const bool in = x0[j] < W && y0 < H;
    left[j] = in ? W - x0[j] : 0;                  // pixels of the row from x0 on
    o0[j] = s.at(blockIdx.z / s.c, blockIdx.z % s.c, in ? y0 : 0, in ? x0[j] : 0);
  }
  const int64_t out = (static_cast<int64_t>(blockIdx.z) * (H >> K) + (y0 >> K)) * ns;

  float a1[2][2][2], b1[2][2][2], a2[2][2][1], b2[2][2][1];
#pragma unroll
  for (int r = 0; r < 8; r += 2) {
    const bool rin = K >= 3 || y0 + r < H;
    const int r1 = (r >> 1) & 1, r2 = (r >> 2) & 1;
    float a[2][2][4], b[2][2][4];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        const int64_t off = o0[j] + (rin ? r + q : 0) * s.sh;
        if (K >= 3 || left[j] >= 4 || (left[j] <= 0 && W >= 4)) {
          load4<A>(x + off, a[j][q]);
          load4<A>(y + off, b[j][q]);
        } else {                                   // K = 1: two pixels left
          a[j][q][0] = ld(x + off, 0); a[j][q][1] = ld(x + off, 1);
          b[j][q][0] = ld(y + off, 0); b[j][q][1] = ld(y + off, 1);
          a[j][q][2] = a[j][q][3] = b[j][q][2] = b[j][q][3] = 0.0f;
        }
      }
    }
    float t = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j)
      t += haar_rows<4>(a[j], b[j], a1[j][r1], b1[j][r1], rin ? left[j] : 0, Tc.x, eps);
    acc[0].add(t);
    if constexpr (K == 1) {
      if (nx && rin)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
          for (int i = 0; i < 2; ++i)
            if (2 * i < left[j]) {
              const int64_t o = out + (r >> 1) * static_cast<int64_t>(ns) + (x0[j] >> 1) + i;
              nx[o] = a1[j][r1][i];
              ny[o] = b1[j][r1][i];
            }
    } else if (r1) {
      t = 0.0f;
#pragma unroll
      for (int j = 0; j < 2; ++j)
        t += haar_rows<2>(a1[j], b1[j], a2[j][r2], b2[j][r2], rin ? left[j] : 0, Tc.y, eps);
      acc[1].add(t);
      if constexpr (K == 2) {
        if (nx && rin)
#pragma unroll
          for (int j = 0; j < 2; ++j)
            if (left[j] > 0) {
              const int64_t o = out + (r >> 2) * static_cast<int64_t>(ns) + (x0[j] >> 2);
              nx[o] = a2[j][r2][0];
              ny[o] = b2[j][r2][0];
            }
      }
    }
  }
  if constexpr (K >= 3) {
    float t = 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float o0_ = a2[j][0][0], o1 = a2[j][1][0], d0 = b2[j][0][0], d1 = b2[j][1][0];
      const float mo = 0.25f * ((o0_ + __shfl_xor_sync(0xffffffffu, o0_, 1)) +
                                (o1 + __shfl_xor_sync(0xffffffffu, o1, 1)));
      const float md = 0.25f * ((d0 + __shfl_xor_sync(0xffffffffu, d0, 1)) +
                                (d1 + __shfl_xor_sync(0xffffffffu, d1, 1)));
      const float l = lost(o0_ - mo, d0 - md, Tc.z, eps) + lost(o1 - mo, d1 - md, Tc.z, eps);
      if constexpr (K == 4)
        if (!(tx & 1)) low3[threadIdx.y][(j * (TILE / 2) + tx * 4) >> 3] = make_float2(mo, md);
      if (left[j] > 0) {
        t += l;
        if (K == 3 && nx && !(tx & 1)) {
          nx[out + (x0[j] >> 3)] = mo;
          ny[out + (x0[j] >> 3)] = md;
        }
      }
    }
    acc[2].add(t);
  }
  if constexpr (K == 4) {
    __syncthreads();
    if (threadIdx.y == 0) {                        // a thread per fourth-level sample
      const int r = tx >> 4, c = tx & 15, x4 = blockIdx.x * (TILE / 16) + c, y4 = blockIdx.y * (BY / 2) + r;
      if (x4 < (W >> 4) && y4 < (H >> 4)) {
        float2 v[4];
        float mo = 0.0f, md = 0.0f, t = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = low3[2 * r + (i >> 1)][2 * c + (i & 1)];
        mo = 0.25f * ((v[0].x + v[1].x) + (v[2].x + v[3].x));
        md = 0.25f * ((v[0].y + v[1].y) + (v[2].y + v[3].y));
#pragma unroll
        for (int i = 0; i < 4; ++i) t += lost(v[i].x - mo, v[i].y - md, Tc.w, eps);
        acc[3].add(t);
        if (nx) {
          const int64_t o = (static_cast<int64_t>(blockIdx.z) * (H >> 4) + y4) * ns + x4;
          nx[o] = mo;
          ny[o] = md;
        }
      }
    }
  }
  block_sum_ff(acc, smem);
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    float2* o = partials + first + K * ((static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
                                        blockIdx.x);
#pragma unroll
    for (int k = 0; k < K; ++k) put_partial(o + k, acc[k]);
  }
  if (fin.done && last_block(fin, blockIdx.z / s.c, &flag))
    finish(partials, p, fin, blockIdx.z / s.c, reinterpret_cast<double*>(smem));
}

// One level of any parity, a thread per pooled sample (m, n). On an odd side
// the upsample maps sample 0 to 0 and i to (i - 1) / 2: sample m serves pixels
// 2m + 1 and 2m + 2, and 0 as well when m = 0.
template <typename T>
__global__ __launch_bounds__(BX * BY) void haar_odd_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape s, int H, int W, float Tc, float eps,
    float2* partials, int64_t first, float* __restrict__ nx, float* __restrict__ ny, int ns, Plan p,
    Final fin) {
  __shared__ float2 smem[32];
  __shared__ unsigned int flag;
  const int m = blockIdx.y * BY + threadIdx.y, n = blockIdx.x * BX + threadIdx.x;
  const int Hn = H / 2, Wn = W / 2;
  FF acc[1] = {{0.0f, 0.0f}};
  if (m < Hn && n < Wn) {
    const int64_t o0 = s.at(blockIdx.z / s.c, blockIdx.z % s.c, 2 * m, 2 * n);
    const T* o = x + o0;
    const T* q = y + o0;
    const float mo = 0.25f * ((ld(o, 0) + ld(o, 1)) + (ld(o, s.sh) + ld(o, s.sh + 1)));
    const float md = 0.25f * ((ld(q, 0) + ld(q, 1)) + (ld(q, s.sh) + ld(q, s.sh + 1)));
    const int oh = H & 1, ow = W & 1;
    for (int r = (oh && m) ? 1 : 0; r < 2 + oh; ++r) {
      float t = 0.0f;
      for (int c = (ow && n) ? 1 : 0; c < 2 + ow; ++c)
        t += lost(ld(o, r * s.sh + c) - mo, ld(q, r * s.sh + c) - md, Tc, eps);
      acc[0].add(t);
    }
    if (nx) {
      const int64_t i = (static_cast<int64_t>(blockIdx.z) * Hn + m) * ns + n;
      nx[i] = mo;
      ny[i] = md;
    }
  }
  block_sum_ff(acc, smem);
  if (threadIdx.x == 0 && threadIdx.y == 0)
    put_partial(partials + first + (static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
                    blockIdx.x, acc[0]);
  if (fin.done && last_block(fin, blockIdx.z / s.c, &flag))
    finish(partials, p, fin, blockIdx.z / s.c, reinterpret_cast<double*>(smem));
}

// --------------------------------------------------------------------------
// db2
// --------------------------------------------------------------------------

// The Db2 pair over samples (a, b, c, d) factors into two rotations:
//   P = b - a / sqrt3 and Q = d + sqrt3 c,   lo = L1 P + L3 Q,  hi = L2 P + L0 Q.
// Output k uses P of the sample pair (2k - 1, 2k) and Q of the next pair, so
// each pair is folded once and one P is all a filter has to remember.
constexpr float L0 = -0.12940952255126037f, L1 = 0.2241438680420134f, L2 = 0.8365163037378079f,
                L3 = 0.48296291314453416f;
constexpr float R3 = 1.7320508075688772f, I3 = 0.5773502691896258f;

__device__ __forceinline__ float fold_p(float a, float b) { return fmaf(-I3, a, b); }
__device__ __forceinline__ float fold_q(float a, float b) { return fmaf(R3, a, b); }
__device__ __forceinline__ float join_lo(float p, float q) { return fmaf(L1, p, L3 * q); }
__device__ __forceinline__ float join_hi(float p, float q) { return fmaf(L2, p, L0 * q); }

// reflect, clamped: tiles also touch rows and columns that count nothing
__device__ __forceinline__ int reflect(int i, int n) {
  i = abs(i);
  return max(min(i, 2 * (n - 1) - i), 0);
}

constexpr int DX = 128;            // threads: two feed the left edge, one the right
constexpr int DLEFT = 2, DOWN = DX - 3;  // columns a tile owns
constexpr int DLEAD = 3;           // steps of a tile beyond its rows

// H, W: size of the first level; `two`: score the second one as well. A tile
// owns low-low rows q0 .. q0 + th - 1 of the second level, twice that of the
// first. partials + first: 6 float2 per block. nx, ny: the second low band.
template <typename T, int A>
__global__ __launch_bounds__(DX) void db2_kernel(
    const T* __restrict__ x, const T* __restrict__ y, Shape s, int H, int W, float T1, float T2,
    float eps, bool two, int th, float2* partials, int64_t first, float* __restrict__ nx,
    float* __restrict__ ny, int ns, Plan p, Final fin) {
  // per buffer: first and last pixel of four rows (x0 y0 x3 y3), then two rows
  // of the low band (x0 y0 x1 y1)
  __shared__ float4 xch[2][6][DX + 2];
  __shared__ float2 smem[6 * 32];
  __shared__ unsigned int flag;
  const int tx = threadIdx.x, k = blockIdx.x * DOWN + tx - DLEFT;
  const int H1 = (H + 1) / 2, W1 = (W + 1) / 2, H2 = (H1 + 1) / 2, W2 = (W1 + 1) / 2;
  const int q0 = blockIdx.y * th, q1 = min(q0 + th, H2);
  const bool own = tx >= DLEFT && tx < DLEFT + DOWN && k < W2;
  // Columns and rows that do not count get a threshold nothing exceeds, or are
  // selected away: a factor of 0 would let a NaN of theirs through.
  const float never = __int_as_float(0x7f800000);
  const float t0 = 2 * k < W1 ? T1 : never, t1 = 2 * k + 1 < W1 ? T1 : never;

  const int px0 = 4 * k;
  // threads outside the image read its first columns, like the rest of their warp
  const bool inside = px0 >= 0 && px0 < W, whole = inside ? px0 + 3 < W : W >= 4;
  const int64_t base = s.at(blockIdx.z / s.c, blockIdx.z % s.c, 0, inside && whole ? px0 : 0);
  const char* xb = reinterpret_cast<const char*>(x + base);
  const char* yb = reinterpret_cast<const char*>(y + base);
  const int64_t pitch = s.sh * static_cast<int64_t>(sizeof(T));
  const int col[4] = {reflect(px0, W), reflect(px0 + 1, W), reflect(px0 + 2, W), reflect(px0 + 3, W)};
  // mirrored neighbours. Pixels: 1 left of column 0, 2 / 4 right of an even /
  // odd width. Low band: 8 / 16 right of an even / odd width
  const int edge = __shfl_down_sync(
      0xffffffffu, (k == 0 ? 1 : 0) | (px0 + 4 == W ? 2 : 0) | (px0 + 4 == W + 1 ? 4 : 0) |
                       (2 * k + 2 == W1 ? 8 : 0) | (2 * k + 1 == W1 ? 16 : 0), 0);
  const int64_t lob = static_cast<int64_t>(blockIdx.z) * H2 * ns + k;
  float *nxb = nx + lob, *nyb = ny + lob;

  if (tx < 2)
    for (int i = 0; i < 12; ++i)
      xch[i & 1][i >> 1][tx * (DX + 1)] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  float pv[2][2][2];                         // first level's vertical P: [image][lo / hi][column]
  float ll[2][2][2];                         // low band of the last step: [row][column][image]
  float p2[2][2], ha[2][2], hb[2][2], hc[2][2];   // second level: P; rows before: first, second,
                                                  // and the second of the pair before that
#pragma unroll
  for (int i = 0; i < 8; ++i) pv[i >> 2][(i >> 1) & 1][i & 1] = ll[i >> 2][(i >> 1) & 1][i & 1] = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    p2[i >> 1][i & 1] = ha[i >> 1][i & 1] = hb[i >> 1][i & 1] = hc[i >> 1][i & 1] = 0.0f;
  FF acc[6];
#pragma unroll
  for (int i = 0; i < 6; ++i) acc[i].hi = acc[i].lo = 0.0f;

  Quad<A, T> ahead[4][2];                    // rows 4n - 1 .. 4n + 2
  const auto fetch = [&](int n) {
    int64_t o[4];
    o[0] = (4 * n - 1) * pitch;
    o[1] = o[0] + pitch; o[2] = o[1] + pitch; o[3] = o[2] + pitch;
    if (n < 1 || 4 * n + 2 >= H)
#pragma unroll
      for (int r = 0; r < 4; ++r) o[r] = reflect(4 * n - 1 + r, H) * pitch;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const T* p = reinterpret_cast<const T*>(xb + o[r]);
      const T* q = reinterpret_cast<const T*>(yb + o[r]);
      if (whole) {
        ahead[r][0].load(p);
        ahead[r][1].load(q);
      } else {
        ahead[r][0].pick(p, col);
        ahead[r][1].pick(q, col);
      }
    }
  };
  fetch(q0 - 1);

  float4 *pa = &xch[0][0][tx + 1], *pb = &xch[1][0][tx + 1];
  for (int n = q0 - 1; n <= q1 + 1; ++n) {
    float v[4][2][4];
#pragma unroll
    for (int r = 0; r < 8; ++r) ahead[r >> 1][r & 1].get(v[r >> 1][r & 1]);
    fetch(n + 1);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      pa[r * (DX + 2)] = make_float4(v[r][0][0], v[r][1][0], v[r][0][3], v[r][1][3]);
#pragma unroll
    for (int r = 0; r < 2; ++r)
      pa[(4 + r) * (DX + 2)] = make_float4(ll[r][0][0], ll[r][0][1], ll[r][1][0], ll[r][1][1]);
    __syncthreads();

    // first level, along the rows
    float h[4][2][2][2];                     // [row][image][lo / hi][column]
    float left[4][2], right[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const float2 wl = *reinterpret_cast<const float2*>(&pa[r * (DX + 2) - 1].z);
      const float2 wr = *reinterpret_cast<const float2*>(&pa[r * (DX + 2) + 1].x);
      left[r][0] = wl.x; left[r][1] = wl.y;
      right[r][0] = wr.x; right[r][1] = wr.y;
    }
    if (edge) {
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int r = j >> 1, im = j & 1;
        if (edge & 1) left[r][im] = v[r][im][1];
        if (edge & 2) right[r][im] = v[r][im][2];
        if (edge & 4) right[r][im] = v[r][im][0];
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int r = j >> 1, im = j & 1;
      const float(&p)[4] = v[r][im];
      const float pp0 = fold_p(left[r][im], p[0]), qq0 = fold_q(p[1], p[2]);
      const float pp1 = fold_p(p[1], p[2]), qq1 = fold_q(p[3], right[r][im]);
      h[r][im][0][0] = join_lo(pp0, qq0);
      h[r][im][1][0] = join_hi(pp0, qq0);
      h[r][im][0][1] = join_lo(pp1, qq1);
      h[r][im][1][1] = join_hi(pp1, qq1);
    }
    // ... and down the columns: rows 2n - 1 and 2n of the bands LL LH HL HH
    float b[2][2][4][2];                     // [row][column][band][image]
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int im = j >> 2, f = (j >> 1) & 1, c = j & 1;
      const float h0 = h[0][im][f][c], h1 = h[1][im][f][c], h2 = h[2][im][f][c], h3 = h[3][im][f][c];
      const float qa = fold_q(h0, h1), pp = fold_p(h0, h1), qb = fold_q(h2, h3);
      b[0][c][2 * f][im] = join_lo(pv[im][f][c], qa);
      b[0][c][2 * f + 1][im] = join_hi(pv[im][f][c], qa);
      b[1][c][2 * f][im] = join_lo(pp, qb);
      b[1][c][2 * f + 1][im] = join_hi(pp, qb);
      pv[im][f][c] = fold_p(h2, h3);
    }
    const bool m0 = n > q0 && n <= q1 && 2 * n - 1 < H1, m1 = n >= q0 && n < q1 && 2 * n < H1;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      const float a = lost(b[0][0][g + 1][0], b[0][0][g + 1][1], t0, eps) +
                      lost(b[0][1][g + 1][0], b[0][1][g + 1][1], t1, eps);
      const float d = lost(b[1][0][g + 1][0], b[1][0][g + 1][1], t0, eps) +
                      lost(b[1][1][g + 1][0], b[1][1][g + 1][1], t1, eps);
      acc[g].add((m0 ? a : 0.0f) + (m1 ? d : 0.0f));
    }

    if (two) {                               // rows 2 (n - 1) - 1 and 2 (n - 1) of the low band
      float hs[2][2][2];                     // [row][image][lo / hi]
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        const float4 wl = pa[(4 + r) * (DX + 2) - 1];
        const float2 wr = *reinterpret_cast<const float2*>(&pa[(4 + r) * (DX + 2) + 1].x);
        float a[2] = {wl.z, wl.w}, c[2] = {ll[r][1][0], ll[r][1][1]}, d[2] = {wr.x, wr.y};
        if (edge) {
          if (edge & 1) { a[0] = c[0]; a[1] = c[1]; }
          if (edge & 8) { d[0] = ll[r][0][0]; d[1] = ll[r][0][1]; }
          if (edge & 16) { c[0] = a[0]; c[1] = a[1]; d[0] = wl.x; d[1] = wl.y; }
        }
#pragma unroll
        for (int im = 0; im < 2; ++im) {
          const float pp = fold_p(a[im], ll[r][0][im]), qq = fold_q(c[im], d[im]);
          hs[r][im][0] = join_lo(pp, qq);
          hs[r][im][1] = join_hi(pp, qq);
        }
      }
      const int m = n - 2;                   // the row this pair completes
      if (m == 0 || 2 * n - 2 >= H1) {       // mirrored rows
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int im = j >> 1, f = j & 1;
          if (2 * n - 2 == H1) hs[1][im][f] = hb[im][f];
          if (2 * n - 3 == H1) { hs[0][im][f] = ha[im][f]; hs[1][im][f] = hc[im][f]; }
          if (m == 0) p2[im][f] = fold_p(hs[0][im][f], hb[im][f]);
        }
      }
      float e[4][2];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int im = j >> 1, f = j & 1;
        const float u = hs[0][im][f], w = hs[1][im][f];
        const float pp = p2[im][f], qq = fold_q(u, w);
        e[2 * f][im] = join_lo(pp, qq);
        e[2 * f + 1][im] = join_hi(pp, qq);
        p2[im][f] = fold_p(u, w);
        hc[im][f] = hb[im][f];
        ha[im][f] = u;
        hb[im][f] = w;
      }
      const bool mine = m >= q0 && m < q1;
      const float t2 = mine ? T2 : never;
#pragma unroll
      for (int g = 0; g < 3; ++g) acc[3 + g].add(lost(e[g + 1][0], e[g + 1][1], t2, eps));
      if (nx && own && mine) {
        const int64_t o = static_cast<int64_t>(m) * ns;
        nxb[o] = e[0][0];
        nyb[o] = e[0][1];
      }
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) ll[j >> 2][(j >> 1) & 1][j & 1] = b[j >> 2][(j >> 1) & 1][0][j & 1];
    float4* const swap = pa;
    pa = pb;
    pb = swap;
  }
#pragma unroll
  for (int g = 0; g < 6; ++g)
    if (!own) acc[g].hi = acc[g].lo = 0.0f;
  __syncthreads();
  block_sum_ff(acc, smem);
  if (tx == 0) {
    float2* o = partials + first + 6 * ((static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x +
                                        blockIdx.x);
#pragma unroll
    for (int g = 0; g < 6; ++g) put_partial(o + g, acc[g]);
  }
  if (fin.done && last_block(fin, blockIdx.z / s.c, &flag))
    finish(partials, p, fin, blockIdx.z / s.c, reinterpret_cast<double*>(smem));
}

// --------------------------------------------------------------------------
// launches
// --------------------------------------------------------------------------

// A launch covers `levels` scales from `level` on and writes the level after
// them, rows ns floats apart, at `lows`. th: db2's rows per tile.
struct Launch { int level, levels, ns, th; int64_t first, lows; };

// Split the scales into launches; fills p.track and p.inv.
int make_plan(bool db2, int N, int C, int H, int W, int scales, size_t bytes,
              Plan& p, Launch* run, int64_t* np, int64_t* nf) {
  const int64_t planes = static_cast<int64_t>(N) * C;
  int runs = 0, h = H, w = W;
  *np = *nf = 0;
  for (int s = 0; s < scales;) {
    if (h < 2 || w < 2) return -1;
    const bool even = !db2 && !((h | w) & 1);
    int k = 1, th = 0;
    if (even)
      while (k < 4 && s + k < scales && !(((h | w) >> k) & 1)) ++k;
    int lw = (w + 1) / 2, lh = (h + 1) / 2;
    int blocks = even ? div_up(w, TILE) * div_up(h, BY * 8) : div_up(lw, BX) * div_up(lh, BY);
    if (db2) {
      k = min(2, scales - s);
      if (k == 2 && (lh < 2 || lw < 2)) return -1;
      const int tiles = div_up((lw + 1) / 2, DOWN), rows = (lh + 1) / 2;
      th = tile_rows(rows, planes * tiles, DLEAD, s ? 1 : 2, 1, 64, full_blocks(s ? 4 : bytes));
      blocks = tiles * div_up(rows, th);
    }
    const int step = db2 ? 6 : k;
    for (int j = 0; j < k; ++j) {
      for (int g = 0; g < p.bands; ++g)
        p.track[(s + j) * p.bands + g] = Track{*np + j * p.bands + g, step, blocks * C};
      const int bh = db2 ? (j ? (lh + 1) / 2 : lh) : h >> j, bw = db2 ? (j ? (lw + 1) / 2 : lw) : w >> j;
      p.inv[s + j] = 1.0 / (static_cast<double>(C) * bh * bw);
    }
    const int64_t first = *np;
    *np += planes * blocks * step;
    for (int j = 0; j < k; ++j) {
      h = db2 ? (h + 1) / 2 : h / 2;
      w = db2 ? (w + 1) / 2 : w / 2;
    }
    run[runs] = Launch{s, k, (w + 3) / 4 * 4, th, first, *nf};
    ++runs;
    s += k;
    if (s < scales) *nf += 2 * planes * h * run[runs - 1].ns;
  }
  *np = (*np + 1) & ~int64_t{1};           // keep what follows 16-byte aligned
  return runs;
}

template <typename T>
void launch(bool db2, const T* x, const T* y, const Shape& s, const Launch& r, const float* T_,
            float eps, float2* partials, float* nx, float* ny, const Plan& p, Final fin, cudaStream_t st) {
  const unsigned planes = static_cast<unsigned>(s.n) * s.c;
  const int H = s.h, W = s.w, lw = (W + 1) / 2, lh = (H + 1) / 2;
  const bool al = rows_aligned(x, y, s);
  const dim3 block(BX, BY);
  if (db2) {
    const dim3 grid(div_up((lw + 1) / 2, DOWN), div_up((lh + 1) / 2, r.th), planes);
    fin.blocks = s.c * grid.x * grid.y;
    const bool two = r.levels == 2;
    const float t2 = two ? T_[1] : 0.0f;
    if (al) db2_kernel<T, 1><<<grid, DX, 0, st>>>(x, y, s, H, W, T_[0], t2, eps, two, r.th,
                                                  partials, r.first, nx, ny, r.ns, p, fin);
    else db2_kernel<T, 0><<<grid, DX, 0, st>>>(x, y, s, H, W, T_[0], t2, eps, two, r.th,
                                               partials, r.first, nx, ny, r.ns, p, fin);
    return;
  }
  if ((H | W) & 1) {
    const dim3 grid(div_up(lw, BX), div_up(lh, BY), planes);
    fin.blocks = s.c * grid.x * grid.y;
    haar_odd_kernel<T><<<grid, block, 0, st>>>(x, y, s, H, W, T_[0], eps, partials, r.first, nx,
                                               ny, r.ns, p, fin);
    return;
  }
  const int k = r.levels;
  const dim3 grid(div_up(W, TILE), div_up(H, BY * 8), planes);
  fin.blocks = s.c * grid.x * grid.y;
  const float4 t = make_float4(T_[0], k > 1 ? T_[1] : 0.0f, k > 2 ? T_[2] : 0.0f, k > 3 ? T_[3] : 0.0f);
#define FA_GO(K, A)                                                                              \
  haar_even_kernel<T, K, A><<<grid, block, 0, st>>>(x, y, s, H, W, t, eps, partials, r.first, nx, \
                                                    ny, r.ns, p, fin)
  if (k == 4) { if (al) FA_GO(4, 1); else FA_GO(4, 0); }
  else if (k == 3) { if (al) FA_GO(3, 1); else FA_GO(3, 0); }
  else if (k == 2) { if (al) FA_GO(2, 1); else FA_GO(2, 0); }
  else { if (al) FA_GO(1, 1); else FA_GO(1, 0); }
#undef FA_GO
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// thresholds, weights (normalised): `scales` host doubles; csf: 3, normalised.
// out: N device doubles. work == null: only report the scratch size.
FA_API int fa_iqa_cuda_adm_like(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                                int64_t sn, int64_t sc, int64_t sh, int db2, int scales, double eps,
                                const double* thresholds, const double* weights, const double* csf,
                                double* out, void* work, int64_t* work_bytes, int device,
                                void* stream) {
  using namespace fa::iqa;
  if (scales < 1 || scales > MAX_SCALES || N < 1 || C < 1 || static_cast<int64_t>(N) * C > 65535)
    return FA_E_SHAPE;
  Plan p{};
  p.scales = scales;
  p.bands = db2 ? 3 : 1;
  Launch run[MAX_SCALES];
  int64_t np = 0, nf = 0;
  const int runs = make_plan(db2 != 0, N, C, H, W, scales, dtype == FA_F32 ? 4 : 1, p, run, &np, &nf);
  if (runs < 1) return FA_E_SHAPE;
  const int64_t nc = (N + int64_t{3}) / 4 * 4;                  // block counters
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = np * 8 + (nc + nf) * 4;
    return FA_OK;
  }
  if (!x || !y || !thresholds || !weights || !csf || !out) return FA_E_ARG;
  float T_[MAX_SCALES];
  for (int s = 0; s < scales; ++s) {
    p.weight[s] = weights[s];
    T_[s] = static_cast<float>(thresholds[s]);
  }
  for (int g = 0; g < 3; ++g) p.csf[g] = db2 ? csf[g] : 1.0;

  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  float2* partials = static_cast<float2*>(work);
  unsigned int* done = reinterpret_cast<unsigned int*>(partials + np);
  float* lows = reinterpret_cast<float*>(done + nc);
  cudaMemsetAsync(done, 0, N * sizeof(unsigned int), st);
  FA_LAUNCH_CHECK();
  const int64_t planes = static_cast<int64_t>(N) * C;
  int h = H, w = W;
  const float *cx = nullptr, *cy = nullptr;
  for (int i = 0; i < runs; ++i) {
    const Launch& r = run[i];
    int hn = h, wn = w;
    for (int j = 0; j < r.levels; ++j) {
      hn = db2 ? (hn + 1) / 2 : hn / 2;
      wn = db2 ? (wn + 1) / 2 : wn / 2;
    }
    float* nx = i + 1 < runs ? lows + r.lows : nullptr;
    float* ny = nx ? nx + planes * hn * r.ns : nullptr;
    const Final fin{nx ? nullptr : done, out, 0};
    if (i == 0) {
      const Shape s{N, C, H, W, sn, sc, sh};
      FA_IQA_DISPATCH(dtype, {
        launch(db2 != 0, static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), s, r,
               T_, (float)eps, partials, nx, ny, p, fin, st);
      })
    } else {
      const int64_t hw = static_cast<int64_t>(h) * run[i - 1].ns;
      const Shape s{N, C, h, w, C * hw, hw, run[i - 1].ns};
      launch(db2 != 0, cx, cy, s, r, T_ + r.level, (float)eps, partials, nx, ny, p, fin, st);
    }
    FA_LAUNCH_CHECK();
    cx = nx;
    cy = ny;
    h = hn;
    w = wn;
  }
  return FA_OK;
}

}  // extern "C"
