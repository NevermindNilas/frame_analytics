// FSIM / FSIMc on CUDA: six kernels, columns and rows once per chunk.
//
//   front    colour transform and decimation straight from the input
//   spectra  the half spectrum of every luma row
//   columns  a block owns the column pair +-fx of one image: forward FFT, the
//            four log-Gabor scales of each orientation, inverse FFTs
//   rows     a block owns a row: inverse FFTs, phase energy and amplitude per
//            orientation, power of the finest scale and a sample of it
//   select   the exact medians of that power -> noise thresholds
//   pool     phase congruency, gradients, similarity, weighted sums
//
// The complex responses (16 per image, the only big thing here) pass from
// columns to rows through one buffer that holds a chunk of orientations.

#include "spectral_cuda.h"

namespace fa {
namespace iqa {
namespace {

constexpr int NS = 4, NO = 4;                // scales, orientations
constexpr float T1 = 0.85f, T2 = 160.0f, T3 = 200.0f, LAMBDA = 0.03f, PC_EPS = 1e-4f;
constexpr float COS_PI_LAMBDA = 0.99556196460308f;

// Which values of a map the bracket of its median comes from: `across` in every
// row, `step` apart. n: how many, 0 if the map is small.
struct Sample { int step, across, n; };

struct Dims {
  int pairs, h, w, hw;       // hw = w / 2 + 1 stored frequencies per row
  int chroma;
  __host__ __device__ int64_t px() const { return static_cast<int64_t>(h) * w; }
};

// --------------------------------------------------------------------------
// spectra: the half spectrum of every luma row, two rows' worth per block
// --------------------------------------------------------------------------

template <class FFT>
__global__ void spectra_kernel(const float* __restrict__ planes, int P, Dims d, FftPlan pw,
                               const float2* __restrict__ tw, float2* __restrict__ spec) {
  extern __shared__ float2 smem[];
  constexpr int L = 4;
  float2 *S = smem, *S2 = smem + L * d.w;
  const int im = blockIdx.y, y0 = blockIdx.x * L;
  const float* p = planes + static_cast<int64_t>(im) * P * d.px();
  const float ref = plane_level(p, d.h, d.w);    // the filters have no DC response
  const auto load = [&](int l, int i) {
    const int y = y0 + l;
    return float2{y < d.h ? p[static_cast<int64_t>(y) * d.w + i] - ref : 0.0f, 0.0f};
  };
  FFT::template run<false, L>(pw, tw, S, S2, load, KeepInShared{});
  for (int e = threadIdx.x; e < L * d.hw; e += blockDim.x) {
    const int y = y0 + e % L, fx = e / L;
    if (y < d.h) spec[(static_cast<int64_t>(im) * d.hw + fx) * d.h + y] = S[e];
  }
}

// --------------------------------------------------------------------------
// columns: X(fy, +-fx) * H -> inverse along y
// --------------------------------------------------------------------------

// Filter tables cover the quarter plane |fy|, |fx| (|fy| fastest): radial has
// one value per scale, spread one per direction k * 45 degrees, from which
// every orientation of every quadrant is a relabelling.
// L: 8 lines (both columns at once) or 4, if shared memory is short.
template <class FFT, int L>
__global__ void __launch_bounds__(FFT::max_threads(L), FFT::min_blocks(L))
columns_kernel(const float2* __restrict__ spec, Dims d, FftPlan ph, const float2* __restrict__ tw,
               const float* __restrict__ radial, const float* __restrict__ spread, int im0, int o0,
               int no, int cells, float2* __restrict__ Z) {
  extern __shared__ float2 smem[];
  const int h = d.h, w = d.w, hq = h / 2 + 1;
  const int fx = blockIdx.x, im = blockIdx.y;
  float2 *X = smem, *S = X + h, *S2 = S + static_cast<int64_t>(L) * h;
  float* rad = reinterpret_cast<float*>(S + static_cast<int64_t>(L) * cells);
  float* spr = rad + hq * NS;
  for (int i = threadIdx.x; i < hq * NS; i += blockDim.x) rad[i] = radial[static_cast<int64_t>(fx) * hq * NS + i];
  for (int i = threadIdx.x; i < hq * 8; i += blockDim.x) spr[i] = spread[static_cast<int64_t>(fx) * hq * 8 + i];
  const float2* src = spec + (static_cast<int64_t>(im0 + im) * d.hw + fx) * h;
  FFT::template run<false, 1>(ph, tw, S, S2, [&](int, int i) { return src[i]; }, KeepInShared{});
  for (int i = threadIdx.x; i < h; i += blockDim.x) X[i] = S[i];
  __syncthreads();
  const bool twin = fx != 0 && 2 * fx != w;  // -fx is another column
  for (int o = o0; o < o0 + no; ++o) {
    for (int g0 = 0; g0 < (twin ? 2 : 1); g0 += L / 4) {
      float2* out = Z + (static_cast<int64_t>(im) * no + (o - o0)) * d.px() * NS;
      const auto load = [&](int l, int i) {
        const int s = l & 3, g = twin ? g0 + (l >> 2) : 0;
        const bool neg_y = 2 * i >= h + (h & 1);        // i >= (h + 1) / 2
        const bool neg_x = g || 2 * fx == w;
        const int ay = 2 * i > h ? h - i : i;
        // direction index of orientation o seen from this quadrant
        const int k = neg_x ? (neg_y ? 4 - o : o + 4) : (neg_y ? o : (8 - o) & 7);
        const int k0 = i == 0 ? (neg_x ? 4 - o : o) : k; // fy = 0 counts as "up"
        const float a = rad[ay * NS + s] * spr[ay * 8 + k0];
        const float2 v = X[g ? (i ? h - i : 0) : i];
        return float2{a * v.x, g ? -a * v.y : a * v.y};
      };
      const auto store = [&](int l, int i, float2 v) {
        const int g = g0 + (l >> 2);
        if (g && !twin) return;
        out[(static_cast<int64_t>(i) * w + (g ? w - fx : fx)) * NS + (l & 3)] = v;
      };
      FFT::template run<true, L>(ph, tw, S, S2, load, store);
      __syncthreads();
    }
  }
}

// --------------------------------------------------------------------------
// rows: inverse along x, then the phase energy
// --------------------------------------------------------------------------

// More threads than the FFT has butterflies: they share the phase energy, half
// of the arithmetic here.
template <class FFT> constexpr int rows_threads() { const int t = 2 * FFT::max_threads(NS); return t < 1024 ? t : 1024; }

template <class FFT>
__global__ void __launch_bounds__(rows_threads<FFT>())
rows_kernel(const float2* __restrict__ Z, Dims d, FftPlan pw, const float2* __restrict__ tw, int im0,
            int o0, int no, float* __restrict__ energy, float* __restrict__ amp,
            float* __restrict__ fine, Sample sm, float* __restrict__ sample) {
  extern __shared__ float2 smem[];
  const int w = d.w, y = blockIdx.x, im = blockIdx.y, tid = threadIdx.x;
  float* amps = reinterpret_cast<float*>(smem);     // amplitude so far
  float2 *S = smem + (w + 1) / 2, *S2 = S + NS * w;
  const int64_t row = static_cast<int64_t>(y) * w, at = static_cast<int64_t>(im0 + im) * d.px() + row;
  for (int o = o0; o < o0 + no; ++o) {
    const float2* in = Z + ((static_cast<int64_t>(im) * no + (o - o0)) * d.px() + row) * NS;
    FFT::template run<true, NS>(pw, tw, S, S2, [&](int l, int i) { return in[i * NS + l]; },
                                KeepInShared{});
    const int64_t plane = static_cast<int64_t>(im0 + im) * NO + o;
    for (int i = tid; i < w; i += blockDim.x) {
      float2 r[NS];
      float2 sum = {0.0f, 0.0f};
      float an = 0.0f, q0 = 0.0f;
#pragma unroll
      for (int s = 0; s < NS; ++s) {
        r[s] = S[i * NS + s];
        sum = sum + r[s];
        const float q = r[s].x * r[s].x + r[s].y * r[s].y;
        if (s == 0) q0 = q;
        an += fast_sqrt(q);
      }
      const float m2 = sum.x * sum.x + sum.y * sum.y;
      const float inv = fast_rcp(fast_sqrt(m2) + PC_EPS);
      const float me = sum.x * inv, mo = sum.y * inv;
      float cross = 0.0f;
#pragma unroll
      for (int s = 0; s < NS; ++s) cross += fabsf(r[s].x * mo - r[s].y * me);
      energy[plane * d.px() + row + i] = m2 * inv - cross;
      if (o > o0) an += amps[i];
      else if (o > 0) an += amp[at + i];
      if (o + 1 < o0 + no) amps[i] = an;
      else amp[at + i] = an;
      fine[plane * d.px() + row + i] = q0;
    }
    if (sm.n)
      for (int k = tid; k < sm.across; k += blockDim.x) {
        const int i = y * 7 % sm.step + k * sm.step;
        const float2 r = S[(i < w ? i : i - w) * NS];
        sample[plane * sm.n + y * sm.across + k] = r.x * r.x + r.y * r.y;
      }
    __syncthreads();
  }
}

// --------------------------------------------------------------------------
// select: exact medians
//
// A stratified sample brackets the median between two of its order statistics;
// one pass over the map counts what lies below the bracket and collects what
// lies in it, and the block that finishes the map picks the middle two there.
// The count proves the answer. Should the bracket miss or overflow the list,
// the finisher selects from the whole map, digit by digit. The first tickets
// (see draw_ticket) do the sampling, while the others fetch their part.
// --------------------------------------------------------------------------

struct Bracket {              // one per map
  float lo, hi;
  int below, in, blocks, pad; // counters, zero before `select`
};

constexpr int DIGITS = 2048;

// Rank r (0-based) within hist[0 .. DIGITS): bin -> res[0], entries before it
// -> res[1]. blockDim.x <= DIGITS, a multiple of 32.
__device__ __forceinline__ void find_rank(const unsigned int* hist, unsigned int r,
                                          unsigned int* warp_sum, unsigned int* res) {
  const int tid = threadIdx.x, per = DIGITS / blockDim.x, wid = tid >> 5, lane = tid & 31;
  unsigned int own = 0;
  for (int i = 0; i < per; ++i) own += hist[tid * per + i];
  unsigned int inc = own;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const unsigned int v = __shfl_up_sync(0xffffffffu, inc, off);
    if (lane >= off) inc += v;
  }
  if (lane == 31) warp_sum[wid] = inc;
  if (tid == 0) res[0] = res[1] = 0;
  __syncthreads();
  for (int i = 0; i < wid; ++i) inc += warp_sum[i];
  unsigned int before = inc - own;
  if (r >= before && r < inc) {
    int b = tid * per;
    while (r >= before + hist[b]) before += hist[b++];
    res[0] = b;
    res[1] = before;
  }
  __syncthreads();
}

struct Digits {               // shared scratch of a selection
  unsigned int hist[DIGITS], warp[32], res[2];
  float2 least[32];
};

__device__ __forceinline__ float2 min_max(float2 v, float2* smem) {      // block-wide, on every thread
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v.x = fminf(v.x, __shfl_down_sync(0xffffffffu, v.x, off));
    v.y = fmaxf(v.y, __shfl_down_sync(0xffffffffu, v.y, off));
  }
  if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = v;
  __syncthreads();
  for (int i = 0; i < static_cast<int>(blockDim.x >> 5); ++i) v = {fminf(v.x, smem[i].x), fmaxf(v.y, smem[i].y)};
  __syncthreads();
  return v;
}

// Values to select from: up to KEPT for each thread to hold (NaN: none), or an
// array to read again in every pass.
constexpr int SEL_T = 256, SEL_G = 16, KEPT = 32;   // threads, loads in flight per thread
struct Kept {
  float v[KEPT];
  template <class F> __device__ __forceinline__ void each(const F& f) const {
#pragma unroll
    for (int g = 0; g < KEPT; ++g) f(v[g]);
  }
};
struct Stored {
  const volatile float* p;
  int n;
  template <class F> __device__ __forceinline__ void each(const F& f) const {
    for (int i = threadIdx.x; i < n; i += SEL_T) f(p[i]);
  }
};
template <class Get>
__device__ __forceinline__ void keep(Kept& k, int n, const Get& get) {
#pragma unroll
  for (int g = 0; g < KEPT; ++g) {
    const int i = threadIdx.x + g * SEL_T;
    k.v[g] = i < n ? get(i) : __int_as_float(0x7fc00000);
  }
}

// Histogram of the values in [lo, hi], as many leading bits of their distance
// from lo as fit (values >= 0 order like their bit patterns).
template <class Values>
__device__ __forceinline__ int digit_histogram(const Values& values, unsigned int lo, unsigned int hi, Digits& s) {
  const int shift = max(0, 32 - __clz(hi - lo) - 11);
  for (int i = threadIdx.x; i < DIGITS; i += SEL_T) s.hist[i] = 0;
  __syncthreads();
  values.each([&](float v) {
    const unsigned int u = __float_as_uint(v);
    if (u >= lo && u <= hi) atomicAdd(&s.hist[(u - lo) >> shift], 1u);
  });
  __syncthreads();
  return shift;
}

// The value of rank r among `values`, all of them in [lo, hi], and the one of
// rank r + 1 (which exists).
template <class Values>
__device__ __forceinline__ float2 select_rank(const Values& values, unsigned int r, float flo, float fhi,
                                              Digits& s) {
  unsigned int lo = __float_as_uint(flo), hi = __float_as_uint(fhi), below = 0;
  for (;;) {
    const int shift = digit_histogram(values, lo, hi, s);
    find_rank(s.hist, r - below, s.warp, s.res);
    lo += s.res[0] << shift;
    hi = lo + ((1u << shift) - 1u);
    below += s.res[1];
    if (shift == 0) break;
  }
  const float at = __uint_as_float(lo);
  if (r + 1 < below + s.hist[s.res[0]]) return {at, at};       // a tie
  float best = __int_as_float(0x7f800000);
  values.each([&](float v) { if (v > at && v < best) best = v; });
  return {at, min_max({best, 0.0f}, s.least).x};
}

constexpr int SAMPLE = KEPT * SEL_T, SPREAD = 181;    // +-4 standard deviations of the sample median's rank

// Capacity of the candidate list of a map of px samples.
// The bracket holds 2 * SPREAD / SAMPLE = 4.4% of it, give or take.
__host__ __device__ __forceinline__ int list_cap(int64_t px) {
  return static_cast<int>(px < KEPT * SEL_T ? px : KEPT * SEL_T + px / 12);
}

__device__ __forceinline__ void bracket_task(const float* __restrict__ sample, int m, Bracket* __restrict__ br,
                                             Digits& dig) {
  float lo = 0.0f, hi = __int_as_float(0x7f800000);
  if (m > 0) {                                 // else the list takes the whole map
    Kept k;
    keep(k, m, [&](int i) { return sample[i]; });
    float2 mm = {hi, 0.0f};
    k.each([&](float v) { mm = {fminf(mm.x, v), fmaxf(mm.y, v)}; });
    mm = min_max(mm, dig.least);
    const unsigned int first = __float_as_uint(mm.x);
    const int shift = digit_histogram(k, first, __float_as_uint(mm.y), dig);
    find_rank(dig.hist, max(m / 2 - SPREAD, 0), dig.warp, dig.res);
    lo = __uint_as_float(first + (dig.res[0] << shift));
    find_rank(dig.hist, min(m / 2 + SPREAD, m - 1), dig.warp, dig.res);
    hi = __uint_as_float(first + ((dig.res[0] + 1u) << shift) - 1u);
  }
  if (threadIdx.x == 0) *br = {lo, hi, 0, 0, 0, 0};
}

// counters: ticket, brackets done; zero before
__global__ void __launch_bounds__(SEL_T, 4)
select_kernel(const float* __restrict__ fine, const float* __restrict__ sample, int sampled, Dims d,
              const double4 noise, int* counters,
              Bracket* br, float* __restrict__ lists, float* __restrict__ thresh) {
  __shared__ Digits dig;
  __shared__ int count, first, flag;
  const int tid = threadIdx.x, n = static_cast<int>(d.px()), maps = 2 * d.pairs * NO;
  const int parts = (n + SEL_T * SEL_G - 1) / (SEL_T * SEL_G);
  int task = draw_ticket(counters, &first);
  if (task < maps) {
    bracket_task(sample + static_cast<int64_t>(task) * sampled, sampled, br + task, dig);
    end_step(counters + 1);
    return;
  }
  task -= maps;
  const int map = task / parts, cap = list_cap(d.px());
  const float* q = fine + map * d.px();
  float* list = lists + static_cast<int64_t>(map) * cap;
  float v[SEL_G];
  const int base = task % parts * SEL_T * SEL_G + tid * SEL_G;
#pragma unroll
  for (int g = 0; g < SEL_G; ++g) v[g] = base + g < n ? q[base + g] : __int_as_float(0x7fc00000);
  if (tid == 0) count = 0;
  wait_step(counters + 1, maps);
  const float lo = br[map].lo, hi = br[map].hi;
  int below = 0, mine = 0;
#pragma unroll
  for (int g = 0; g < SEL_G; ++g) {
    below += v[g] < lo;
    mine += v[g] >= lo && v[g] <= hi;
  }
  // places in the list: within the warp, of the warp in the block, of the block
  int upto = mine;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, upto, off);
    if ((tid & 31) >= off) upto += t;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) below += __shfl_down_sync(0xffffffffu, below, off);
  if ((tid & 31) == 0 && below) atomicAdd(&br[map].below, below);
  int at = (tid & 31) == 31 ? atomicAdd(&count, upto) : 0;
  at = __shfl_sync(0xffffffffu, at, 31) + upto - mine;
  __syncthreads();
  if (tid == 0) first = atomicAdd(&br[map].in, count);
  __syncthreads();
  at += first;
#pragma unroll
  for (int g = 0; g < SEL_G; ++g)
    if (v[g] >= lo && v[g] <= hi) {
      if (at < cap) list[at] = v[g];
      ++at;
    }
  __syncthreads();
  if (!last_block(&br[map].blocks, parts, &flag)) return;

  const volatile Bracket* b = br + map;
  const int under = b->below, in = b->in;
  const int k1 = (n - 1) / 2, k2 = n / 2;
  float2 mid;
  if (k1 >= under && k2 < under + in && in <= cap) {
    const volatile float* l = list;
    if (in <= KEPT * SEL_T) {
      Kept k;
      keep(k, in, [&](int i) { return static_cast<float>(l[i]); });
      mid = select_rank(k, k1 - under, lo, hi, dig);
    } else {
      mid = select_rank(Stored{l, in}, k1 - under, lo, hi, dig);
    }
  } else {
    mid = select_rank(Stored{q, n}, k1, 0.0f, __int_as_float(0x7fffffff), dig);
  }
  if (tid == 0) {
    if (k2 == k1) mid.y = mid.x;
    const int o = map % NO;
    const double k = o == 0 ? noise.x : o == 1 ? noise.y : o == 2 ? noise.z : noise.w;
    thresh[map] = static_cast<float>(k * sqrt(0.5 * (static_cast<double>(mid.x) + static_cast<double>(mid.y))));
  }
}

// --------------------------------------------------------------------------
// pool
// --------------------------------------------------------------------------

// Few enough threads that all blocks of the usual sizes run at once, with all
// loads of a block in flight together: the latency of memory is paid once.
constexpr int BW = 32, BH = 16, SW = BW + 2, SH = BH + 2;
constexpr int POOL_T = 256, ROUNDS = BW * BH / POOL_T;

template <int P>
__global__ void __launch_bounds__(POOL_T, 4)
pool_kernel(const float* __restrict__ planes, const float* __restrict__ energy, const float* __restrict__ amp,
            const float* __restrict__ thresh, Dims d, volatile float* partial, int* counter,
            double* __restrict__ out) {
  __shared__ float ys[2 * SH * SW];
  __shared__ float2 smem[2 * 32];
  __shared__ int flag;
  const int n = blockIdx.z, tid = threadIdx.x;
  const int x0 = blockIdx.x * BW, y0 = blockIdx.y * BH;
  const int64_t px = d.px();
  const float* pl = planes + INT64_C(2) * n * P * px;
  constexpr int HALO = (2 * SH * SW + POOL_T - 1) / POOL_T;
  float v[HALO], en[ROUNDS][2 * NO], an[ROUNDS][2], c[ROUNDS][4], th[2 * NO];
#pragma unroll
  for (int j = 0; j < HALO; ++j) {
    const int e = tid + j * POOL_T, side = e >= SH * SW, i = e - side * SH * SW;
    const int gy = y0 + i / SW - 1, gx = x0 + i % SW - 1;
    const bool in = i < SH * SW && gy >= 0 && gx >= 0 && gy < d.h && gx < d.w;
    v[j] = in ? pl[side * P * px + static_cast<int64_t>(gy) * d.w + gx] : 0.0f;
  }
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const int64_t at = static_cast<int64_t>(min(y0 + tid / BW + j * (POOL_T / BW), d.h - 1)) * d.w
                    + min(x0 + tid % BW, d.w - 1);
#pragma unroll
    for (int o = 0; o < 2 * NO; ++o) en[j][o] = energy[(INT64_C(2) * n * NO + o) * px + at];
    an[j][0] = amp[INT64_C(2) * n * px + at];
    an[j][1] = amp[(INT64_C(2) * n + 1) * px + at];
    if (P == 3) {
      c[j][0] = pl[px + at];
      c[j][1] = pl[4 * px + at];
      c[j][2] = pl[2 * px + at];
      c[j][3] = pl[5 * px + at];
    }
  }
#pragma unroll
  for (int o = 0; o < 2 * NO; ++o) th[o] = thresh[2 * n * NO + o];
#pragma unroll
  for (int j = 0; j < HALO; ++j) if (tid + j * POOL_T < 2 * SH * SW) ys[tid + j * POOL_T] = v[j];
  __syncthreads();
  FF num = {0.0f, 0.0f}, den = {0.0f, 0.0f};
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const int r = tid / BW + j * (POOL_T / BW), x = tid % BW;
    if (y0 + r >= d.h || x0 + x >= d.w) continue;
    float pc[2];
#pragma unroll
    for (int side = 0; side < 2; ++side) {
      float e = 0.0f;
#pragma unroll
      for (int o = 0; o < NO; ++o) e += fmaxf(en[j][side * NO + o] - th[side * NO + o], 0.0f);
      pc[side] = an[j][side] > 0.0f ? e * fast_rcp(an[j][side]) : 0.0f;
    }
    const float* q = ys + r * SW + x;
    float s = similar(pc[0], pc[1], T1) * similar(scharr<SW>(q), scharr<SW>(q + SH * SW), T2);
    if (P == 3) {
      const float b = similar(c[j][0], c[j][1], T3) * similar(c[j][2], c[j][3], T3);
      const float m = expf(LAMBDA * logf(fabsf(b)));
      s *= b < 0.0f ? m * COS_PI_LAMBDA : m;
    }
    const float pcm = fmaxf(pc[0], pc[1]);
    num.add_prod(s, pcm);
    den.add(pcm);
  }
  FF sum[2] = {num, den};
  const int blocks = gridDim.x * gridDim.y;
  if (reduce_blocks(sum, partial + INT64_C(4) * n * blocks, blockIdx.y * gridDim.x + blockIdx.x, blocks,
                    counter + n, smem, &flag) && tid == 0)
    out[n] = sum[1].hi > 0.0f ? sum[0].value() / sum[1].value() : __longlong_as_double(0x7ff8000000000000LL);
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// First radix of the fixed-size FFT of length n (its table layout), 0 if none.
FA_API int fa_iqa_cuda_fsim_radix(int n) {
  using namespace fa::iqa;
  FA_FFT_DISPATCH(n, return FFT::R1;)
}

// The decimated size is ceil(H / f) x ceil(W / f). k: 12 host doubles, the
// rows (r, g, b, constant) giving Y, I, Q on the 0..255 scale. noise: 4 host
// doubles, threshold = noise[o] * sqrt(median |finest response|^2).
// radial, spread, twh, tww: device tables (see _native_tables in fsim.py).
// orients: orientations per chunk (1, 2, 4). out: N device doubles.
FA_API int fa_iqa_cuda_fsim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                            int64_t sn, int64_t sc, int64_t sh, int f, int chroma, int orients,
                            int images, const double* k, const double* noise, const float* radial,
                            const float* spread, const float* twh, const float* tww, double* out,
                            void* work, int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || H < 1 || W < 1 || f < 1 || (C != 1 && C != 3) || (chroma && C != 3)) return FA_E_SHAPE;
  Dims d;
  d.pairs = N;
  d.h = (H + f - 1) / f;
  d.w = (W + f - 1) / f;
  d.hw = d.w / 2 + 1;
  d.chroma = chroma;
  const FftPlan ph = fft_plan(d.h), pw = fft_plan(d.w);
  if (ph.stages < 0 || pw.stages < 0 || 2 * N > 16383 || d.px() > (1 << 30)) return FA_E_SHAPE;
  const int I = 2 * N, P = chroma ? 3 : 1;
  images = images < I ? images : I;
  const int64_t px = d.px();

  // shared memory per block: 48 KB is what every device gives without asking
  int ch = 0, cw = 0;                                     // cells of scratch per line
  FA_FFT_DISPATCH(d.h, ch = FFT::cells(ph);)
  FA_FFT_DISPATCH(d.w, cw = FFT::cells(pw);)
  const int64_t quarter = (d.h / 2 + 1) * INT64_C(12) * 4;
  const auto col_bytes = [&](int64_t lines) { return (d.h + lines * ch) * 8 + quarter; };
  const int lines = col_bytes(8) <= 48 * 1024 ? 8 : 4;
  const int64_t sm_col = col_bytes(lines), sm_row = INT64_C(4) * cw * 8 + (d.w + INT64_C(1)) * 4;
  if (sm_col > 48 * 1024 || sm_row > 48 * 1024 || ph.span > 1024 || pw.span > 1024) return FA_E_SHAPE;

  const int gx = div_up(d.w, BW), gy = div_up(d.h, BH);
  const int64_t n_part = INT64_C(2) * N * gx * gy;
  const int64_t n_zero = N + 2;
  Sample sm{1, d.w, 0};
  if (px > SAMPLE) {                           // (shared memory keeps h far below SAMPLE)
    while (static_cast<int64_t>(d.h) * sm.across > SAMPLE) sm.across = div_up(d.w, ++sm.step);
    sm.n = d.h * sm.across;
  }
  int64_t at = 0;
  const auto take = [&](int64_t bytes) { const int64_t o = at; at += (bytes + 255) / 256 * 256; return o; };
  const int64_t o_part = take(n_part * 8), o_zero = take(n_zero * 4), o_thr = take(I * NO * INT64_C(4));
  const int64_t o_br = take(I * NO * static_cast<int64_t>(sizeof(Bracket)));
  const int64_t o_sample = take(I * NO * INT64_C(4) * sm.n);
  const int64_t o_list = take(I * NO * INT64_C(4) * list_cap(px));
  const int64_t o_planes = take(static_cast<int64_t>(I) * P * px * 4);
  const int64_t o_spec = take(static_cast<int64_t>(I) * d.hw * d.h * 8);
  const int64_t o_en = take(static_cast<int64_t>(I) * NO * px * 4), o_amp = take(static_cast<int64_t>(I) * px * 4);
  const int64_t o_fine = take(static_cast<int64_t>(I) * NO * px * 4);
  const int64_t o_z = take(static_cast<int64_t>(images) * orients * NS * px * 8);
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = at;
    return FA_OK;
  }
  if (!x || !y || !k || !noise || !radial || !spread || !twh || !tww || !out) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  char* base = static_cast<char*>(work);
  const auto fp = [&](int64_t o) { return reinterpret_cast<float*>(base + o); };
  int* zero = reinterpret_cast<int*>(base + o_zero);
  float2* spec = reinterpret_cast<float2*>(base + o_spec);
  float2* Z = reinterpret_cast<float2*>(base + o_z);
  const float2* th = reinterpret_cast<const float2*>(twh);
  const float2* tw = reinterpret_cast<const float2*>(tww);

  const Shape s{N, C, H, W, sn, sc, sh};
  const Front F = make_front(s, f, f - 1 - f / 2, EDGE_ZERO, d.h, d.w, P, k);
  FA_IQA_DISPATCH(dtype, {
    const scalar_t* xp = static_cast<const scalar_t*>(x);
    const scalar_t* yp = static_cast<const scalar_t*>(y);
    const dim3 grid(div_up(d.w, FRONT_W), div_up(d.h, FRONT_H), I);
    if (chroma)
      front_kernel<scalar_t, 3><<<grid, FRONT_W * FRONT_H, 0, st>>>(xp, yp, F, fp(o_planes), zero, n_zero);
    else
      front_kernel<scalar_t, 1><<<grid, FRONT_W * FRONT_H, 0, st>>>(xp, yp, F, fp(o_planes), zero, n_zero);
  })
  FA_LAUNCH_CHECK();
  FA_FFT_DISPATCH(d.w, {
    const int T = FFT::threads(pw, 4);
    spectra_kernel<FFT><<<dim3(div_up(d.h, 4), I), T, sm_row, st>>>(fp(o_planes), P, d, pw, tw, spec);
  })
  FA_LAUNCH_CHECK();
  for (int i = 0; i < I; i += images) {
    const int ni = min(images, I - i);
    for (int o = 0; o < NO; o += orients) {
      FA_FFT_DISPATCH(d.h, {
        const int T = FFT::threads(ph, lines);
        if (lines == 8)
          columns_kernel<FFT, 8><<<dim3(d.hw, ni), T, sm_col, st>>>(spec, d, ph, th, radial, spread, i, o,
                                                                    orients, ch, Z);
        else
          columns_kernel<FFT, 4><<<dim3(d.hw, ni), T, sm_col, st>>>(spec, d, ph, th, radial, spread, i, o,
                                                                    orients, ch, Z);
      })
      FA_LAUNCH_CHECK();
      FA_FFT_DISPATCH(d.w, {
        const int t = 2 * FFT::threads(pw, NS), T = t < rows_threads<FFT>() ? t : rows_threads<FFT>();
        rows_kernel<FFT><<<dim3(d.h, ni), T, sm_row, st>>>(Z, d, pw, tw, i, o, orients, fp(o_en), fp(o_amp),
                                                           fp(o_fine), sm, fp(o_sample));
      })
      FA_LAUNCH_CHECK();
    }
  }
  Bracket* br = reinterpret_cast<Bracket*>(base + o_br);
  const int64_t parts = div_up(static_cast<int>(px), SEL_T * SEL_G);
  select_kernel<<<(1 + parts) * I * NO, SEL_T, 0, st>>>(
      fp(o_fine), fp(o_sample), sm.n, d, make_double4(noise[0], noise[1], noise[2], noise[3]), zero + N, br,
      fp(o_list), fp(o_thr));
  FA_LAUNCH_CHECK();
  float* part = fp(o_part);
  if (chroma)
    pool_kernel<3><<<dim3(gx, gy, N), POOL_T, 0, st>>>(fp(o_planes), fp(o_en), fp(o_amp), fp(o_thr), d,
                                                    part, zero, out);
  else
    pool_kernel<1><<<dim3(gx, gy, N), POOL_T, 0, st>>>(fp(o_planes), fp(o_en), fp(o_amp), fp(o_thr), d,
                                                    part, zero, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
