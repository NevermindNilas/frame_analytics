// DSS on CUDA: two kernels.
//
// 1. similarity_kernel: a block transforms the 8x8 blocks of a tile and of one
//    ring around it (luma, pruned DCT) into shared memory, filters them there
//    and writes the dissimilarity 1 - s of every subband.
// 2. pool_kernel: selects the k worst of every map and sums them; the last block
//    to finish weights the subbands together.
//
// Working on d = 1 - s, not s: it needs no cancellation, is exactly 0 for
// identical images, and its small values keep their digits.

#include "dct_cuda.h"

#include <algorithm>

namespace fa {
namespace iqa {
namespace {

constexpr int TW = 14, TH = 6, SW = TW + 2, SH = TH + 2;   // blocks in a tile, and with the ring
constexpr int NT = 2 * SW * SH;        // threads: at least NB * TW

// The subbands (u, v) a weight of 0.01 at sigma 1.55 leaves, row by row:
// row u keeps the first KEEP[u] columns. Other weightings may drop some more.
constexpr int NB = 17, NV = 5, LISTS = NB + 1;     // + the DC correlation term
struct Bands {
  int u[NB], v[NB];
  float s[NB];               // the transform's missing scale
};
constexpr Bands make_bands() {
  constexpr int keep[5] = {5, 4, 4, 3, 1};
  Bands b{};
  int k = 0;
  for (int u = 0; u < 5; ++u)
    for (int v = 0; v < keep[u]; ++v, ++k) {
      b.u[k] = u;
      b.v[k] = v;
      b.s[k] = static_cast<float>(DCT_S[u] * DCT_S[v]);
    }
  return b;
}

// Second moments of three samples under the weights g1 g0 g1, as weighted
// products of their differences (p, q: outer samples minus the centre one).
// Subtracting a squared mean instead would leave rounding noise of the size of
// the common value where an image is flat; this is never negative and exactly 0
// there. The covariance of an image with itself has the bits of its variance.
struct Taps {
  float g0, g1, g01, g11;
  __device__ __forceinline__ float cov(float p, float q, float pp, float qq) const {
    return fmaf(g01, fmaf(p, pp, q * qq), g11 * ((p - q) * (pp - qq)));
  }
  __device__ __forceinline__ float mix(float a, float b, float c) const {
    return fmaf(g1, a + c, g0 * b);
  }
};

constexpr int SAMPLES = 4096;            // per map, at most
struct Part;

struct Params {
  Shape s;
  int hb, wb, planes, npts, k;
  int parts, cap;            // blocks pooling one map, bracket entries of each
  int thin;                  // a sample is one entry in 2^thin; 0: no sampling
  double inv_k, inv_n;       // 1 / k; 1 over what the last sum runs over
  int64_t stride;            // floats from one map to the next
  // scratch
  float* maps;               // [plane][LISTS][stride]
  float* samples;            // [map][SAMPLES]
  float* bracket;            // [map][part][cap]
  Part* part;                // [map][part]
  double* pooled;            // [map], then one per plane
  int* arrived;              // [map] parts done, then one counter of maps done
  double* out;
  float cw[3], offset;       // luma = cw . rgb, offset added to every sample
  Taps taps;                 // the 3x3 Gaussian is their outer product
  double weight[NB];
  int reduce;                // 0: one score per image, 1: their mean, 2: their sum
};

// --------------------------------------------------------------------------
// subband dissimilarity
// --------------------------------------------------------------------------

template <bool RGB, bool A, typename T>
__device__ __forceinline__ void subbands(const T* p, const Params& q, float* out, int step) {
  constexpr Bands B = make_bands();
  float t[8][8];
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    float a[8];
    ld8<A>(p + r * q.s.sh, a);
#pragma unroll
    for (int i = 0; i < 8; ++i) t[r][i] = q.cw[0] * a[i];
    if (RGB) {
#pragma unroll
      for (int c = 1; c < 3; ++c) {
        ld8<A>(p + c * q.s.sc + r * q.s.sh, a);
#pragma unroll
        for (int i = 0; i < 8; ++i) t[r][i] = fmaf(q.cw[c], a[i], t[r][i]);
      }
    }
    dct8<1, NV>(t[r]);
  }
  dct8<8, 5>(t[0]);
  dct8<8, 4>(t[0] + 1);
  dct8<8, 4>(t[0] + 2);
  dct8<8, 3>(t[0] + 3);
  dct8<8, 1>(t[0] + 4);
#pragma unroll
  for (int k = 0; k < NB; ++k) {
    float v = t[B.u[k]][B.v[k]];
    if (k == 0) v += 64.0f * q.offset;
    out[k * step] = B.s[k] * v;
  }
}

// A row of the 3x3 window: the centre sample, the row's mean less that sample,
// its variance, and the differences they came from
struct Row {
  float c, m, v, l, r;
  __device__ __forceinline__ Row(const float* a, const Taps& t) {
    c = a[0];
    l = a[-1] - c;
    r = a[1] - c;
    m = t.g1 * (l + r);
    v = t.cov(l, r, l, r);
  }
  // this row's mean less that of o
  __device__ __forceinline__ float over(const Row& o) const { return (c - o.c) + (m - o.m); }
};

// What the pooling reads: 0 for anything a float32 similarity would round to 1
// with bits to spare, else [2^-31, 2); -1 for a NaN. The correlation term of
// two opposite images may round to 2 or just above.
constexpr float D_MIN = 4.656612873077393e-10f, D_MAX = 1.99999988079071f;
__device__ __forceinline__ float clean(float d) {
  return d >= D_MIN ? fminf(d, D_MAX) : (d != d ? -1.0f : 0.0f);
}

// Which entry of its stratum of 2^thin a sample takes
__device__ __forceinline__ bool sampled(int i, int thin) {
  return static_cast<unsigned int>(i & ((1 << thin) - 1)) ==
         (static_cast<unsigned int>(i >> thin) * 2654435761u) >> (32 - thin);
}

template <typename T, bool RGB, bool A>
__global__ __launch_bounds__(NT) void similarity_kernel(const T* __restrict__ x,
                                                        const T* __restrict__ y, Params q) {
  __shared__ float sub[2][NB][SH * SW];
  const int p = blockIdx.z, x0 = blockIdx.x * TW, y0 = blockIdx.y * TH, tid = threadIdx.x;
  if (blockIdx.x == 0 && blockIdx.y == 0) {
    for (int i = tid; i < LISTS; i += NT) q.arrived[p * LISTS + i] = 0;
    if (tid == 0) q.arrived[q.planes * LISTS] = 0;
  }
  const int64_t base = RGB ? p * q.s.sn : (p / q.s.c) * q.s.sn + (p % q.s.c) * q.s.sc;

  // a thread per block and image
  {
    const int im = tid >= SH * SW, j = im ? tid - SH * SW : tid;
    const int by = y0 + j / SW - 1, bx = x0 + j % SW - 1;
    if (by >= 0 && by < q.hb && bx >= 0 && bx < q.wb) {
      subbands<RGB, A>((im ? y : x) + base + 8 * (by * q.s.sh + bx), q, sub[im][0] + j, SH * SW);
    } else {
#pragma unroll
      for (int k = 0; k < NB; ++k) sub[im][k][j] = 0.0f;
    }
  }
  __syncthreads();

  // then a thread per subband and column of outputs, sliding the window down
  if (tid >= NB * TW) return;
  const int k = tid / TW, c = tid % TW, col = x0 + c;
  if (col >= q.wb) return;
  const int64_t list = static_cast<int64_t>(p) * LISTS + k;
  const auto put = [&](int64_t to, int r, float d) {
    const int i = (y0 + r) * q.wb + col;
    q.maps[to * q.stride + i] = d;
    if (q.thin && sampled(i, q.thin)) q.samples[to * SAMPLES + (i >> q.thin)] = d;
  };
  const float* a = sub[0][k] + c + 1;
  const float* b = sub[1][k] + c + 1;
  const float add = k ? 300.0f : 1000.0f;
  const Taps& t = q.taps;
  Row a0(a, t), a1(a + SW, t), b0(b, t), b1(b + SW, t);
  float ua = a0.over(a1), ub = b0.over(b1);
  float c0 = t.cov(a0.l, a0.r, b0.l, b0.r), c1 = t.cov(a1.l, a1.r, b1.l, b1.r);
#pragma unroll
  for (int r = 0; r < TH; ++r) {
    if (y0 + r >= q.hb) break;
    const Row a2(a + (r + 2) * SW, t), b2(b + (r + 2) * SW, t);
    const float da = a2.over(a1), db = b2.over(b1);
    const float va = t.mix(a0.v, a1.v, a2.v) + t.cov(ua, da, ua, da);
    const float vb = t.mix(b0.v, b1.v, b2.v) + t.cov(ub, db, ub, db);
    const float d = sqrtf(va) - sqrtf(vb);
    put(list, r, clean(d * d / (va + vb + add)));
    if (k == 0) {
      const float c2 = t.cov(a2.l, a2.r, b2.l, b2.r);
      const float s = sqrtf(va * vb), ab = t.mix(c0, c1, c2) + t.cov(ua, da, ub, db);
      put(list + NB, r, clean((s - ab) / (s + add)));
      c0 = c1;
      c1 = c2;
    }
    a0 = a1; a1 = a2; ua = -da;
    b0 = b1; b1 = b2; ub = -db;
  }
  // the pooling reads whole float4s
  if (col == q.wb - 1 && y0 + TH >= q.hb)
    for (int i = q.npts; i & 3; ++i) {
      q.maps[list * q.stride + i] = 0.0f;
      if (k == 0) q.maps[(list + NB) * q.stride + i] = 0.0f;
    }
}

// --------------------------------------------------------------------------
// worst-k pooling
//
// Large maps are split among a few blocks. Each works out the same bracket of
// the k-th largest entry from the sample, sums what its share holds above it
// and stores what lies inside; the last one to arrive finds the k-th largest
// among those few with an exact radix select. If the bracket misses, or holds
// more than fits (many equal entries), the select runs on the whole map.
// --------------------------------------------------------------------------

constexpr int PT = 256;                // threads
constexpr int V4 = 8, V = 4 * V4;      // entries a thread holds at a time
constexpr int BIN_BITS = 11, BINS = 1 << BIN_BITS;
constexpr int OWN = BINS / PT;         // bins a thread scans

struct Part {
  float hi, lo;                        // sum of the entries above the bracket
  int above, inside;                   // entries above and in it
};

// Positive entries as 28-bit integers in the same order: 32 octaves from
// 2^-31. Zero and the NaN mark come out negative.
constexpr int KEYS = 1 << 28;
__device__ __forceinline__ int order(float v) { return __float_as_int(v) - (96 << 23); }
__device__ __forceinline__ float value(int o) { return __int_as_float(o + (96 << 23)); }

struct Pool {
  int4 hist[BINS / 4];
  int tot[PT / 32];
  FF warp[32];
  int bin, above, extra;
  __device__ __forceinline__ void count(int b) { atomicAdd(reinterpret_cast<int*>(hist) + b, 1); }
  __device__ __forceinline__ void clear() {
#pragma unroll
    for (int j = 0; j < OWN / 4; ++j) hist[threadIdx.x * (OWN / 4) + j] = make_int4(0, 0, 0, 0);
  }
};

// The sum of n over all higher threads of the block
__device__ __forceinline__ int sum_above(Pool& s, int n) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int a = n;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int t = __shfl_down_sync(0xffffffffu, a, off);
    if (lane + off < 32) a += t;
  }
  if (lane == 0) s.tot[warp] = a;
  __syncthreads();
  int up = lane > warp && lane < PT / 32 ? s.tot[lane] : 0;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) up += __shfl_xor_sync(0xffffffffu, up, off);
  return up + a - n;
}

// The counts of a thread's own bins, from bin first on, and how many entries lie
// above each
struct Above {
  int first, n[OWN], a[OWN];
  __device__ __forceinline__ explicit Above(Pool& s) {
    first = threadIdx.x * OWN;
#pragma unroll
    for (int j = 0; j < OWN / 4; ++j) {
      const int4 h = s.hist[threadIdx.x * (OWN / 4) + j];
      n[4 * j] = h.x; n[4 * j + 1] = h.y; n[4 * j + 2] = h.z; n[4 * j + 3] = h.w;
    }
    int t = 0;
#pragma unroll
    for (int j = OWN - 1; j >= 0; --j) { a[j] = t; t += n[j]; }
    const int up = sum_above(s, t);
#pragma unroll
    for (int j = 0; j < OWN; ++j) a[j] += up;
  }
};

struct Entries {
  float v[V];
  int have;                            // float4s in v
  // chunk c of the groups a thread is dealt; at(i) is where the i-th one lies
  template <typename F>
  __device__ __forceinline__ void load(const float4* m, int groups, int c, const F& at) {
    float4 t[V4];
    have = 0;
#pragma unroll
    for (int j = 0; j < V4; ++j) {
      const int g = at((c * V4 + j) * PT + threadIdx.x);
      if (g >= groups) break;
      t[j] = m[g];
      have = j + 1;
    }
#pragma unroll
    for (int j = 0; j < V4; ++j) {
      v[4 * j] = t[j].x; v[4 * j + 1] = t[j].y; v[4 * j + 2] = t[j].z; v[4 * j + 3] = t[j].w;
    }
  }
  __device__ __forceinline__ void load(const float4* m, int groups, int c) {
    load(m, groups, c, [](int i) { return i; });
  }
  template <typename F>
  __device__ __forceinline__ void each(const F& f) const {
#pragma unroll
    for (int j = 0; j < V4; ++j) {
      if (j >= have) break;
      f(v[4 * j]); f(v[4 * j + 1]); f(v[4 * j + 2]); f(v[4 * j + 3]);
    }
  }
};

// The k largest entries of m, all of which are in [lo, hi) or not positive,
// summed over the block's threads. s.bin < 0 if there are fewer: then all.
__device__ __forceinline__ FF sum_largest(Pool& s, const float4* m, int groups, int k, int lo,
                                          int hi) {
  const int tid = threadIdx.x, chunks = (groups + V4 * PT - 1) / (V4 * PT);
  Entries e;
  int shift = max(32 - __clz(hi - lo - 1) - BIN_BITS, 0), extra = 0;
  if (chunks == 1) e.load(m, groups, 0);
  if (tid == 0) s.bin = -1;            // the first round decides; later ones always find a bin
  for (;;) {
    s.clear();
    __syncthreads();
    for (int c = 0; c < chunks; ++c) {
      if (chunks > 1) e.load(m, groups, c);
      e.each([&](float v) {
        const int o = order(v);
        if (o >= lo && o < hi) s.count((o - lo) >> shift);
      });
    }
    __syncthreads();
    const Above b(s);
#pragma unroll
    for (int j = 0; j < OWN; ++j)
      if (b.a[j] < k && k <= b.a[j] + b.n[j]) {
        s.bin = b.first + j;
        s.above = b.a[j];
        s.extra = b.a[j] + b.n[j] - k;
      }
    __syncthreads();
    if (s.bin < 0) break;
    k -= s.above;                      // entries to take from the bin
    extra = s.extra;                   // and those to leave
    hi = lo + ((s.bin + 1) << shift);
    lo += s.bin << shift;
    if (extra == 0 || shift == 0) break;
    shift = max(shift - BIN_BITS, 0);
    __syncthreads();
  }
  // everything from lo up; if that is too much, the bin is a single value
  const int from = extra ? lo + 1 : lo;
  FF sum = {0.0f, 0.0f};
  for (int c = 0; c < chunks; ++c) {
    if (chunks > 1) e.load(m, groups, c);
    float f = 0.0f;
    e.each([&](float v) { f += order(v) >= from ? v : 0.0f; });
    sum.add(f);
  }
  if (tid == 0 && extra) sum.add_prod(static_cast<float>(k), value(lo));
  return sum;
}

// Bracket the k-th largest from the sample, four standard deviations of its
// rank either way, in whole bins
__device__ __forceinline__ void bracket(Pool& s, const Params& q, const float4* sample, int& lo,
                                        int& hi) {
  const int tid = threadIdx.x, size = q.npts >> q.thin, coarse = 28 - BIN_BITS;
  s.clear();
  if (tid == 0) {
    s.bin = BINS;                      // the first bin above the bracket
    s.above = 0;                       // the first bin in it
  }
  __syncthreads();
  Entries e;
  e.load(sample, size / 4, 0);
  e.each([&](float v) {
    if (order(v) >= 0) s.count(order(v) >> coarse);
  });
  __syncthreads();
  const Above b(s);
  const float n = static_cast<float>(size & ~3), p = static_cast<float>(q.k) / q.npts;
  const float dev = 4.0f * sqrtf(n * p * (1.0f - p)) + 1.0f, r0 = n * p - dev, r1 = n * p + dev;
#pragma unroll
  for (int j = 0; j < OWN; ++j) {
    if (b.a[j] < r0 && r0 <= b.a[j] + b.n[j]) s.bin = b.first + j + 1;
    if (b.a[j] < r1 && r1 <= b.a[j] + b.n[j]) s.above = b.first + j;
  }
  __syncthreads();
  hi = s.bin << coarse;
  lo = s.above << coarse;
}

// One block's share: every parts-th run of 32 entries
__device__ __forceinline__ void collect(Pool& s, const Params& q, const float4* m, int part, int lo,
                                        int hi, float* store, Part* res) {
  const int tid = threadIdx.x, groups = (q.npts + 3) / 4;
  const int chunks = (groups / q.parts + 8 + V4 * PT - 1) / (V4 * PT);
  const float flo = value(lo), fhi = value(hi);
  const auto at = [&](int i) { return ((i >> 3) * q.parts + part) * 8 + (i & 7); };
  Entries e;
  FF sum = {0.0f, 0.0f};
  int above = 0, inside = 0;
  for (int i = tid; i < q.cap / 4; i += PT)
    reinterpret_cast<float4*>(store)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int c = 0; c < chunks; ++c) {
    e.load(m, groups, c, at);
    float f = 0.0f;
    e.each([&](float v) {
      f += v >= fhi ? v : 0.0f;
      above += v >= fhi;
      inside += v >= flo;
    });
    sum.add(f);
  }
  inside -= above;
  int to = sum_above(s, inside);       // syncs: the zeros are in place
  const int all = to + inside;         // on thread 0
  if (inside)
    for (int c = 0; c < chunks; ++c) {
      if (chunks > 1) e.load(m, groups, c, at);
      e.each([&](float v) {
        if (v >= flo && v < fhi) {
          if (to < q.cap) store[to] = v;
          ++to;
        }
      });
    }
  __syncthreads();
  const int over = sum_above(s, above) + above;
  const FF total = block_sum_ff(sum, s.warp);
  if (tid == 0) *res = Part{total.hi, total.lo, over, all};
}

// true in every thread of the last of n blocks to get here, whose writes are
// then all visible
__device__ __forceinline__ bool last_of(Pool& s, int* counter, int n) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) s.bin = atomicAdd(counter, 1) == n - 1;
  __syncthreads();
  const bool last = s.bin != 0;
  __syncthreads();
  if (last) __threadfence();
  return last;
}

__global__ __launch_bounds__(PT) void pool_kernel(Params q) {
  __shared__ Pool s;
  const int tid = threadIdx.x, list = blockIdx.x / q.parts, part = blockIdx.x % q.parts;
  const float4* m = reinterpret_cast<const float4*>(q.maps + list * q.stride);
  const int groups = (q.npts + 3) / 4;

  FF sum = {0.0f, 0.0f};
  bool whole = true, few = false;
  if (q.thin) {
    int lo, hi;
    const float* sample = q.samples + static_cast<int64_t>(list) * SAMPLES;
    bracket(s, q, reinterpret_cast<const float4*>(sample), lo, hi);
    float* store = q.bracket + static_cast<int64_t>(list) * q.parts * q.cap;
    Part* res = q.part + static_cast<int64_t>(list) * q.parts;
    collect(s, q, m, part, lo, hi, store + part * q.cap, res + part);
    if (!last_of(s, q.arrived + list, q.parts)) return;
    int above = 0, inside = 0;
    bool fits = true;
    for (int p = 0; p < q.parts; ++p) {
      const Part r = res[p];
      above += r.above;
      inside += r.inside;
      fits &= r.inside <= q.cap;
      if (tid == p) sum = FF{r.hi, r.lo};
    }
    const int need = q.k - above;
    if (fits && need >= 0 && (inside >= need || lo == 0)) {
      whole = false;
      if (need > 0) {
        const FF rest = sum_largest(s, reinterpret_cast<const float4*>(store), q.parts * q.cap / 4,
                                    need, lo, hi);
        few = s.bin < 0;
        sum.add(rest.hi);
        sum.lo += rest.lo;
      }
    }
  }
  if (whole) {
    sum = sum_largest(s, m, groups, q.k, 0, KEYS);
    few = s.bin < 0;
  }
  __syncthreads();
  const FF all = block_sum_ff(sum, s.warp);
  double total = all.value();
  if (few) {
    // the others are zeros, unless NaN is all there is left to take
    int nan = 0;
    for (int g = tid; g < groups; g += PT) {
      const float4 t = m[g];
      nan += (t.x < 0.0f) + (t.y < 0.0f) + (t.z < 0.0f) + (t.w < 0.0f);
    }
    nan += sum_above(s, nan);
    if (nan > q.npts - q.k) total = __longlong_as_double(0x7ff8000000000000ll);
  }
  if (tid == 0) q.pooled[list] = total * q.inv_k;

  // the last map combines the subbands: a warp per plane, a lane per subband
  const int maps = q.planes * LISTS;
  if (!last_of(s, q.arrived + maps, maps)) return;
  const int lane = tid & 31, per = q.planes / q.s.n;
  double* plane = q.pooled + maps;
  for (int p = tid >> 5; p < q.planes; p += PT / 32) {
    const double* d = q.pooled + static_cast<int64_t>(p) * LISTS;
    double t = 0.0;
    if (lane < NB && q.weight[lane] != 0.0) {
      t = 1.0 - d[lane];
      if (lane == 0) t *= 1.0 - d[NB];
      t *= q.weight[lane];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) t += __shfl_down_sync(0xffffffffu, t, off);
    if (lane == 0) plane[p] = t;
    if (tid == 0 && q.planes == 1) *q.out = t;
  }
  if (q.planes == 1) return;
  __syncthreads();
  FF acc = {0.0f, 0.0f};
  for (int n = tid; n < q.s.n; n += PT) {
    double img = 0.0;
    for (int p = n * per; p < (n + 1) * per; ++p) img += plane[p];
    if (!q.reduce) q.out[n] = img * q.inv_n;
    const float hi = static_cast<float>(img);
    acc.add(hi);
    acc.add(static_cast<float>(img - hi));
  }
  if (q.reduce) {
    acc = block_sum_ff(acc, s.warp);
    if (tid == 0) q.out[0] = acc.value() * q.inv_n;
  }
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// hb, wb: whole 8x8 blocks down and across. rgb: score the luma cw . rgb +
// offset of a 3-channel input, else every channel times cw[0]. side: the outer
// taps of the normalised 3-tap Gaussian. weights: 17 host doubles. k: samples
// pooled per subband. out: N device doubles, or one if reduce (1 mean, 2 sum).
// work == null: only report the scratch size.
FA_API int fa_iqa_cuda_dss(const void* x, const void* y, int dtype, int N, int C, int hb, int wb,
                           int64_t sn, int64_t sc, int64_t sh, int rgb, const double* cw,
                           double offset, double side, const double* weights, int k,
                           int reduce, double* out, void* work, int64_t* work_bytes, int device,
                           void* stream) {
  using namespace fa::iqa;
  if (N < 1 || C < 1 || hb < 1 || wb < 1 || (rgb && C != 3)) return FA_E_SHAPE;
  const int64_t planes = rgb ? N : static_cast<int64_t>(N) * C;
  const int64_t npts = static_cast<int64_t>(hb) * wb;
  if (planes > 65535 || npts > (1 << 28) || k < 1 || k > npts) return FA_E_SHAPE;
  Params q{};
  const int64_t lists = planes * LISTS;
  q.stride = (npts + 31) / 32 * 32;
  q.parts = 1;
  if (npts >= SAMPLES) {
    while ((npts >> q.thin) >= SAMPLES) ++q.thin;
    q.parts = planes == 1 ? 4 : planes == 2 ? 2 : 1;
    q.cap = static_cast<int>(std::max<int64_t>(SAMPLES, (npts / 8 + 127) / 128 * 128) / q.parts);
  }
  const int64_t sampled = q.thin ? lists : 0;
  int64_t need = 0;
  const auto take = [&](int64_t bytes) {
    const int64_t from = need;
    need += (bytes + 127) / 128 * 128;
    return from;
  };
  const int64_t at[6] = {take(lists * q.stride * 4), take(sampled * SAMPLES * 4),
                         take(sampled * q.parts * q.cap * 4),
                         take(sampled * q.parts * static_cast<int64_t>(sizeof(Part))),
                         take((lists + planes) * 8), take((lists + 1) * 4)};
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = need;
    return FA_OK;
  }
  if (!x || !y || !cw || !weights || !out) return FA_E_ARG;
  q.s = Shape{N, C, 8 * hb, 8 * wb};
  q.s.sn = sn; q.s.sc = sc; q.s.sh = sh;
  q.hb = hb;
  q.wb = wb;
  q.planes = static_cast<int>(planes);
  q.npts = static_cast<int>(npts);
  q.k = k;
  q.inv_k = 1.0 / k;
  q.inv_n = 1.0 / static_cast<double>(reduce == 1 ? planes : planes / N);
  for (int i = 0; i < 3; ++i) q.cw[i] = static_cast<float>(cw[i]);
  q.offset = static_cast<float>(offset);
  const double g0 = 1.0 - 2.0 * side;
  q.taps = Taps{static_cast<float>(g0), static_cast<float>(side), static_cast<float>(g0 * side),
                static_cast<float>(side * side)};
  for (int i = 0; i < NB; ++i) q.weight[i] = weights[i];
  q.reduce = reduce;

  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  char* const scratch = static_cast<char*>(work);
  q.maps = reinterpret_cast<float*>(scratch + at[0]);
  q.samples = reinterpret_cast<float*>(scratch + at[1]);
  q.bracket = reinterpret_cast<float*>(scratch + at[2]);
  q.part = reinterpret_cast<Part*>(scratch + at[3]);
  q.pooled = reinterpret_cast<double*>(scratch + at[4]);
  q.arrived = reinterpret_cast<int*>(scratch + at[5]);
  q.out = out;
  const dim3 grid(div_up(wb, TW), div_up(hb, TH), static_cast<unsigned>(planes));
  FA_IQA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    const bool al = rows_aligned<scalar_t>(x, y, q.s);
    auto* fn = rgb ? (al ? similarity_kernel<scalar_t, true, true>
                         : similarity_kernel<scalar_t, true, false>)
                   : (al ? similarity_kernel<scalar_t, false, true>
                         : similarity_kernel<scalar_t, false, false>);
    fn<<<grid, NT, 0, st>>>(xp, yp, q);
  })
  FA_LAUNCH_CHECK();
  pool_kernel<<<static_cast<unsigned>(lists * q.parts), PT, 0, st>>>(q);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
