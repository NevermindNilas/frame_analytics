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
struct Noise { double k[NO]; };              // threshold = k * sqrt(median)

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
// The luma is real, so column -fx is the conjugate of the transform of the same
// samples under the filter turned upside down.
// L: 8 lines (both columns at once) or 4, if shared memory is short. ahead: for
// how many orientations it holds the direction factors.
template <class FFT, int L>
__global__ void __launch_bounds__(FFT::max_threads(L), FFT::min_blocks(L))
columns_kernel(const float2* __restrict__ spec, Dims d, FftPlan ph, const float2* __restrict__ tw,
               const float* __restrict__ radial, const float* __restrict__ spread, int im0, int o0,
               int no, int cells, int ahead, float2* __restrict__ Z) {
  extern __shared__ float2 smem[];
  const int h = d.h, w = d.w, hq = h / 2 + 1, tid = threadIdx.x;
  const int fx = blockIdx.x, im = blockIdx.y;
  float2 *X = smem, *S = X + h, *S2 = S + static_cast<int64_t>(L) * h;
  float* rad = reinterpret_cast<float*>(S + static_cast<int64_t>(L) * cells);
  float* dir = rad + hq * NS;                // [orientation][+-fx][fy]
  for (int i = tid; i < hq * NS; i += blockDim.x) rad[i] = radial[static_cast<int64_t>(fx) * hq * NS + i];
  const float* sp = spread + static_cast<int64_t>(fx) * hq * 8;
  const auto directions = [&](int first) {
    for (int i = tid; i < h; i += blockDim.x) {
      const int ay = 2 * i > h ? h - i : i;
      for (int j = 0; j < 2 * ahead; ++j) {
        const int o = first + (j >> 1), g = j & 1;
        const bool neg_x = g || 2 * fx == w;
        const bool neg_y = g ? 2 * i <= h : 2 * i >= h + (h & 1);        // the Nyquist frequency is one
        // direction index of orientation o seen from this quadrant; fy = 0 counts as "up"
        const int k = i == 0 ? (neg_x ? 4 - o : o) : neg_x ? (neg_y ? 4 - o : o + 4) : (neg_y ? o : (8 - o) & 7);
        dir[j * h + i] = sp[ay * 8 + k];
      }
    }
  };
  directions(o0);
  const float2* src = spec + (static_cast<int64_t>(im0 + im) * d.hw + fx) * h;
  FFT::template run<false, 1>(ph, tw, S, S2, [&](int, int i) { return src[i]; }, KeepInShared{});
  for (int i = tid; i < h; i += blockDim.x) X[i] = S[i];
  __syncthreads();
  const bool twin = fx != 0 && 2 * fx != w;  // -fx is another column
  for (int j = 0; j < no; ++j) {
    if (j && j % ahead == 0) {
      directions(o0 + j);
      __syncthreads();
    }
    for (int g0 = 0; g0 < (twin ? 2 : 1); g0 += L / 4) {
      float2* out = Z + (static_cast<int64_t>(im) * no + j) * d.px() * NS;
      const auto load = [&](int l, int i) {
        const float a = rad[min(i, h - i) * NS + (l & 3)] * dir[(2 * (j % ahead) + g0 + (l >> 2)) * h + i];
        const float2 v = X[i];
        return float2{a * v.x, a * v.y};
      };
      const auto store = [&](int l, int i, float2 v) {
        const int g = g0 + (l >> 2);
        if (g && !twin) return;
        out[(static_cast<int64_t>(i) * w + (g ? w - fx : fx)) * NS + (l & 3)] = {v.x, g ? -v.y : v.y};
      };
      FFT::template run<true, L>(ph, tw, S, S2, load, store);
      __syncthreads();
    }
  }
}

// --------------------------------------------------------------------------
// rows: inverse along x, then the phase energy
// --------------------------------------------------------------------------

// Histogram of a sample of the finest scale's power, which brackets its median:
// 64 bins to an octave of 2^-40 ... 2^24, the outer ones take the rest.
constexpr int BINS = 4096, BIN_SHIFT = 17, BIN_FIRST = (127 - 40) << 6;
__device__ __forceinline__ int bin_of(float q) {
  return min(max(static_cast<int>(__float_as_uint(q) >> BIN_SHIFT) - BIN_FIRST, 0), BINS - 1);
}
__device__ __forceinline__ float bin_low(int b) { return __uint_as_float(b ? (BIN_FIRST + b) << BIN_SHIFT : 0); }
__device__ __forceinline__ float bin_high(int b) {
  return __uint_as_float(b < BINS - 1 ? ((BIN_FIRST + b + 1) << BIN_SHIFT) - 1 : 0x7f800000);
}

// More threads than the FFT has butterflies: they share the phase energy, half
// of the arithmetic here. Four blocks of 128 threads and 128 registers fill a
// multiprocessor.
template <class FFT> constexpr int rows_threads() {
  static_assert(!FFT::FIXED || FFT::max_threads(NS) <= 128, "");
  return FFT::FIXED ? 128 : 1024;
}

// Drop what the L2 cache holds of [p, p + bytes) without writing it back to
// memory. Nobody else may use the 128-byte lines that lie wholly inside.
__device__ __forceinline__ void discard_lines(const void* p, int64_t bytes) {
#if __CUDA_ARCH__ >= 800 && (__CUDACC_VER_MAJOR__ > 11 || __CUDACC_VER_MINOR__ >= 4)
  const uintptr_t a = reinterpret_cast<uintptr_t>(p), end = (a + bytes) & ~static_cast<uintptr_t>(127);
  for (uintptr_t q = ((a + 127) & ~static_cast<uintptr_t>(127)) + 128 * threadIdx.x; q < end; q += 128 * blockDim.x)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(q));
#endif
}

// The orientations go backwards: the last one written is still in the cache.
template <class FFT>
__global__ void __launch_bounds__(rows_threads<FFT>())
rows_kernel(const float2* __restrict__ Z, Dims d, FftPlan pw, const float2* __restrict__ tw, int im0,
            int o0, int no, float* __restrict__ energy, float* __restrict__ amp,
            float* __restrict__ fine, Sample sm, unsigned int* __restrict__ hist) {
  extern __shared__ float2 smem[];
  const int w = d.w, y = blockIdx.x, im = blockIdx.y, tid = threadIdx.x;
  float* amps = reinterpret_cast<float*>(smem);     // amplitude so far
  float2 *S = smem + (w + 3) / 4 * 2, *S2 = S + NS * w;       // S: 16-byte aligned
  const int64_t row = static_cast<int64_t>(y) * w, at = static_cast<int64_t>(im0 + im) * d.px() + row;
  for (int j = no - 1; j >= 0; --j) {
    const int o = o0 + j;
    const float2* in = Z + ((static_cast<int64_t>(im) * no + j) * d.px() + row) * NS;
    FFT::template run<true, NS>(pw, tw, S, S2, [&](int l, int i) { return in[i * NS + l]; },
                                KeepInShared{});
    discard_lines(in, static_cast<int64_t>(w) * NS * 8);
    const int64_t plane = static_cast<int64_t>(im0 + im) * NO + o;
    for (int i = tid; i < w; i += blockDim.x) {
      const float4 lo = reinterpret_cast<const float4*>(S + i * NS)[0], hi = reinterpret_cast<const float4*>(S + i * NS)[1];
      const float2 r[NS] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
      float2 sum = {0.0f, 0.0f};
      float an = 0.0f, q0 = 0.0f;
#pragma unroll
      for (int s = 0; s < NS; ++s) {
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
      if (j < no - 1) an += amps[i];
      else if (o0 > 0) an += amp[at + i];
      if (j > 0) amps[i] = an;
      else amp[at + i] = an;
      fine[plane * d.px() + row + i] = q0;
    }
    if (sm.n)
      for (int k = tid; k < sm.across; k += blockDim.x) {
        const int i = y * 7 % sm.step + k * sm.step;
        const float2 r = S[(i < w ? i : i - w) * NS];
        atomicAdd(hist + plane * BINS + bin_of(r.x * r.x + r.y * r.y), 1u);
      }
    __syncthreads();
  }
}

// --------------------------------------------------------------------------
// select: exact medians
//
// The histogram the rows left of a sample brackets the median between two of its
// order statistics; one pass over the map counts what lies below the bracket and
// collects what lies in it, and the block that finishes the map picks the middle
// two there. The count proves the answer. Should the bracket miss or overflow
// the list, that block selects from the whole map, digit by digit.
// --------------------------------------------------------------------------

constexpr int DIGITS = 2048;
struct Found {                // one per map
  int below, in, blocks;      // counters, zero before
  float lo, hi;               // the bracket
};

// Ranks r <= t (0-based) within a histogram of which every thread holds PER bins,
// in order: bins -> res[0], res[1], entries before that of r -> res[2], entries
// in it -> res[3].
template <int PER>
__device__ __forceinline__ void find_ranks(const unsigned int (&hist)[PER], unsigned int r, unsigned int t,
                                           unsigned int* warp_sum, unsigned int* res) {
  const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
  unsigned int own = 0;
#pragma unroll
  for (int i = 0; i < PER; ++i) own += hist[i];
  unsigned int inc = own;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const unsigned int v = __shfl_up_sync(0xffffffffu, inc, off);
    if (lane >= off) inc += v;
  }
  if (lane == 31) warp_sum[wid] = inc;
  if (tid == 0) res[0] = res[1] = res[2] = res[3] = 0;
  __syncthreads();
  for (int i = 0; i < wid; ++i) inc += warp_sum[i];
  unsigned int before = inc - own;
  if ((r >= before && r < inc) || (t >= before && t < inc)) {
#pragma unroll
    for (int i = 0; i < PER; ++i) {
      const unsigned int next = before + hist[i];
      if (r >= before && r < next) {
        res[0] = tid * PER + i;
        res[2] = before;
        res[3] = hist[i];
      }
      if (t >= before && t < next) res[1] = tid * PER + i;
      before = next;
    }
  }
  __syncthreads();
}

constexpr int FEW = 64;       // so many are compared each with each
struct Digits {               // shared scratch of a selection
  unsigned int hist[DIGITS], warp[32], res[4];
  int gathered;
  float few[FEW];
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

// Values to select from, read again in every pass. The fence of the ticket that
// made this block the last one lets it see what the others wrote.
constexpr int SEL_T = 256, SEL_G = 16;       // threads, loads in flight per thread
struct Stored {
  const float* p;
  int n;
  template <class F> __device__ __forceinline__ void each(const F& f) const {
    for (int64_t i = threadIdx.x; i < n; i += SEL_T * SEL_G) {
      float v[SEL_G];
#pragma unroll
      for (int g = 0; g < SEL_G; ++g) v[g] = i + g * SEL_T < n ? p[i + g * SEL_T] : __int_as_float(0x7fc00000);
#pragma unroll
      for (int g = 0; g < SEL_G; ++g) f(v[g]);
    }
  }
};

// Histogram of the values in [lo, hi], as many leading bits of their distance
// from lo as fit (values >= 0 order like their bit patterns).
__device__ __forceinline__ int digit_histogram(const Stored& values, unsigned int lo, unsigned int hi, Digits& s) {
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
__device__ __forceinline__ float2 select_rank(const Stored& values, unsigned int r, float flo, float fhi,
                                              Digits& s) {
  constexpr int PER = DIGITS / SEL_T;
  const int tid = threadIdx.x;
  unsigned int lo = __float_as_uint(flo), hi = __float_as_uint(fhi);
  for (;;) {                                 // until few are left, or equal ones only
    const int shift = digit_histogram(values, lo, hi, s);
    unsigned int bins[PER];
#pragma unroll
    for (int i = 0; i < PER; ++i) bins[i] = s.hist[tid * PER + i];
    find_ranks(bins, r, r, s.warp, s.res);
    lo += s.res[0] << shift;
    hi = lo + ((1u << shift) - 1u);
    r -= s.res[2];
    if (shift == 0 || s.res[3] <= FEW) break;
  }
  const unsigned int left = s.res[3];
  __syncthreads();
  float2 at = {__uint_as_float(lo), __uint_as_float(lo)};
  if (lo != hi) {
    if (tid == 0) s.gathered = 0;
    __syncthreads();
    values.each([&](float v) {
      const unsigned int u = __float_as_uint(v);
      if (u >= lo && u <= hi) s.few[atomicAdd(&s.gathered, 1) & (FEW - 1)] = v;
    });
    __syncthreads();
    if (tid < static_cast<int>(left)) {
      const float v = s.few[tid];
      unsigned int less = 0, upto = 0;
      for (unsigned int i = 0; i < left; ++i) {
        less += s.few[i] < v;
        upto += s.few[i] <= v;
      }
      if (r >= less && r < upto) s.least[0].x = v;
      if (r + 1 >= less && r + 1 < upto) s.least[0].y = v;
    }
    __syncthreads();
    at = s.least[0];
    __syncthreads();
  }
  if (r + 1 < left) return at;
  const float top = __uint_as_float(hi);
  float best = __int_as_float(0x7f800000);
  values.each([&](float v) { if (v > top && v < best) best = v; });
  return {at.x, min_max({best, 0.0f}, s.least).x};
}

constexpr int SAMPLE = 8192, SPREAD = 181;    // +-4 standard deviations of the sample median's rank

// n words another block has just written, into shared memory: one request to the
// L2 cache a word, not one from every warp of every block waiting for them.
__device__ __forceinline__ void fetch_shared(float* smem, const float* p, int n) {
  if (threadIdx.x < n) smem[threadIdx.x] = const_cast<const volatile float*>(p)[threadIdx.x];
  __syncthreads();
}

// Capacity of the candidate list of a map of px samples.
__host__ __device__ __forceinline__ int list_cap(int64_t px) {     // (the bracket holds some 6%)
  return static_cast<int>(px < SAMPLE ? px : SAMPLE + px / 12);
}

struct Finish {
  int* counters;             // ticket, brackets done; per pair: thresholds done, tiles done. Zero before
  Found* found;
  const unsigned int* hist;
  float *lists, *thresh;
  volatile float* partial;
  double* out;
  Noise noise;
};

__device__ __forceinline__ void bracket_task(int map, int sampled, const Finish& f, Digits& dig) {
  constexpr int PER = BINS / SEL_T;
  float lo = 0.0f, hi = __int_as_float(0x7f800000);          // of a small map: the list takes it all
  if (sampled) {
    unsigned int bins[PER];
#pragma unroll
    for (int g = 0; g < PER; ++g) bins[g] = f.hist[static_cast<int64_t>(map) * BINS + threadIdx.x * PER + g];
    find_ranks(bins, sampled / 2 - SPREAD, sampled / 2 + SPREAD, dig.warp, dig.res);
    lo = bin_low(dig.res[0]);
    hi = bin_high(dig.res[1]);
  }
  if (threadIdx.x == 0) {
    f.found[map].lo = lo;
    f.found[map].hi = hi;
  }
}

// One part of a map; the last one of a map writes its threshold.
__device__ __forceinline__ void select_task(int map, int part, int parts, int maps, const float* __restrict__ fine,
                                            const Dims& d, const Finish& f, Digits& dig, int& count, int& first,
                                            int& flag) {
  const int tid = threadIdx.x, n = static_cast<int>(d.px()), cap = list_cap(d.px());
  const float* q = fine + map * d.px();
  float* list = f.lists + static_cast<int64_t>(map) * cap;
  float v[SEL_G];
  const int base = part * SEL_T * SEL_G + tid * SEL_G;
#pragma unroll
  for (int g = 0; g < SEL_G; ++g) v[g] = base + g < n ? q[base + g] : __int_as_float(0x7fc00000);
  if (tid == 0) count = 0;
  wait_step(f.counters + 1, maps);
  fetch_shared(&dig.least[0].x, &f.found[map].lo, 2);
  const float lo = dig.least[0].x, hi = dig.least[0].y;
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
  if ((tid & 31) == 0 && below) atomicAdd(&f.found[map].below, below);
  int at = (tid & 31) == 31 ? atomicAdd(&count, upto) : 0;
  at = __shfl_sync(0xffffffffu, at, 31) + upto - mine;
  __syncthreads();
  if (tid == 0) first = count ? atomicAdd(&f.found[map].in, count) : 0;
  __syncthreads();
  at += first;
#pragma unroll
  for (int g = 0; g < SEL_G; ++g)
    if (v[g] >= lo && v[g] <= hi) {
      if (at < cap) list[at] = v[g];
      ++at;
    }
  __syncthreads();
  if (!last_block(&f.found[map].blocks, parts, &flag)) return;

  const volatile Found* found = f.found + map;
  const int under = found->below, in = found->in;
  const int k1 = (n - 1) / 2, k2 = n / 2;
  float2 mid;
  if (k1 >= under && k2 < under + in && in <= cap) {
    mid = select_rank(Stored{list, in}, k1 - under, lo, hi, dig);
  } else {
    mid = select_rank(Stored{q, n}, k1, 0.0f, __int_as_float(0x7fffffff), dig);
  }
  if (tid == 0) {
    if (k2 == k1) mid.y = mid.x;
    const double median = 0.5 * (static_cast<double>(mid.x) + static_cast<double>(mid.y));
    const int o = map % NO;                                    // (indexing the constants takes a stack)
    const double k = o < 2 ? (o == 0 ? f.noise.k[0] : f.noise.k[1]) : (o == 2 ? f.noise.k[2] : f.noise.k[3]);
    f.thresh[map] = static_cast<float>(k * sqrt(median));
  }
  end_step(f.counters + 2 + map / (2 * NO));
}

// --------------------------------------------------------------------------
// pool
// --------------------------------------------------------------------------

// Few enough threads that all blocks of the usual sizes run at once, with all
// loads of a block in flight together: the latency of memory is paid once.
constexpr int BW = 32, BH = 16, SW = BW + 2, SH = BH + 2;
constexpr int POOL_T = 256, ROUNDS = BW * BH / POOL_T;

template <int P>
__device__ __forceinline__ void pool_task(int n, int tile, int gx, int blocks, const float* __restrict__ planes,
                                          const float* __restrict__ energy, const float* __restrict__ amp,
                                          const Dims& d, const Finish& f, float* ys, float2* smem, int& flag) {
  const int tid = threadIdx.x;
  const int x0 = tile % gx * BW, y0 = tile / gx * BH;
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
  for (int j = 0; j < HALO; ++j) if (tid + j * POOL_T < 2 * SH * SW) ys[tid + j * POOL_T] = v[j];
  __syncthreads();
  float s[ROUNDS], ra[ROUNDS][2];            // similarity but for the phase congruency, 1 / amplitude
#pragma unroll
  for (int j = 0; j < ROUNDS; ++j) {
    const float* q = ys + (tid / BW + j * (POOL_T / BW)) * SW + tid % BW;
    s[j] = similar(scharr<SW>(q), scharr<SW>(q + SH * SW), T2);
    if (P == 3) {
      const float b = similar(c[j][0], c[j][1], T3) * similar(c[j][2], c[j][3], T3);
      const float m = expf(LAMBDA * logf(fabsf(b)));
      s[j] *= b < 0.0f ? m * COS_PI_LAMBDA : m;
    }
#pragma unroll
    for (int side = 0; side < 2; ++side) ra[j][side] = an[j][side] > 0.0f ? fast_rcp(an[j][side]) : 0.0f;
  }
  wait_step(f.counters + 2 + n, 2 * NO);
  fetch_shared(ys, f.thresh + 2 * n * NO, 2 * NO);
#pragma unroll
  for (int o = 0; o < 2 * NO; ++o) th[o] = ys[o];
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
      pc[side] = e * ra[j][side];
    }
    const float pcm = fmaxf(pc[0], pc[1]);
    num.add_prod(similar(pc[0], pc[1], T1) * s[j], pcm);
    den.add(pcm);
  }
  FF sum[2] = {num, den};
  if (reduce_blocks(sum, f.partial + INT64_C(4) * n * blocks, tile, blocks, f.counters + 2 + d.pairs + n, smem, &flag)
      && tid == 0)
    f.out[n] = sum[1].hi > 0.0f ? sum[0].value() / sum[1].value() : __longlong_as_double(0x7ff8000000000000LL);
}

// The steps of the last launch, by ticket: brackets, parts of the maps, tiles of
// the pool. Tiles fetch their samples while the thresholds are under way.
template <int P>
__global__ void __launch_bounds__(SEL_T, 4)
finish_kernel(const float* __restrict__ planes, const float* __restrict__ energy, const float* __restrict__ amp,
              const float* __restrict__ fine, int sampled, Dims d, Finish f) {
  static_assert(POOL_T == SEL_T, "");
  __shared__ union {
    Digits dig;
    struct { float ys[2 * SH * SW]; float2 sums[2 * 32]; } tile;
  } mem;
  __shared__ int count, first, flag;
  const int maps = 2 * d.pairs * NO, parts = static_cast<int>((d.px() + SEL_T * SEL_G - 1) / (SEL_T * SEL_G));
  const int gx = (d.w + BW - 1) / BW, tiles = gx * ((d.h + BH - 1) / BH);
  int task = draw_ticket(f.counters, &first);
  if (task < maps) {
    bracket_task(task, sampled, f, mem.dig);
    end_step(f.counters + 1);
    return;
  }
  task -= maps;
  if (task < maps * parts) {
    select_task(task / parts, task % parts, parts, maps, fine, d, f, mem.dig, count, first, flag);
    return;
  }
  task -= maps * parts;
  pool_task<P>(task / tiles, task % tiles, gx, tiles, planes, energy, amp, d, f, mem.tile.ys, mem.tile.sums, flag);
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
  const auto col_bytes = [&](int64_t lines, int64_t ahead) {
    return (d.h + lines * ch) * 8 + (d.h / 2 + 1) * INT64_C(4) * NS + ahead * 2 * d.h * 4;
  };
  const int lines = col_bytes(8, 1) <= 48 * 1024 ? 8 : 4;
  // two thirds of that let three blocks share a multiprocessor
  const int ahead = col_bytes(lines, orients) <= 32 * 1024 ? orients : 1;
  const int64_t sm_col = col_bytes(lines, ahead), sm_row = INT64_C(4) * cw * 8 + (d.w + INT64_C(3)) / 4 * 16;
  if (sm_col > 48 * 1024 || sm_row > 48 * 1024 || ph.span > 1024 || pw.span > 1024) return FA_E_SHAPE;

  const int gx = div_up(d.w, BW), gy = div_up(d.h, BH);
  const int64_t n_part = INT64_C(2) * N * gx * gy;
  const int64_t n_count = 2 + INT64_C(2) * N, n_zero = n_count + I * NO * static_cast<int64_t>(sizeof(Found) / 4) + I * NO * static_cast<int64_t>(BINS);
  Sample sm{1, d.w, 0};
  if (px > SAMPLE) {                           // (shared memory keeps h far below SAMPLE)
    while (static_cast<int64_t>(d.h) * sm.across > SAMPLE) sm.across = div_up(d.w, ++sm.step);
    sm.n = d.h * sm.across;
  }
  int64_t at = 0;
  const auto take = [&](int64_t bytes) { const int64_t o = at; at += (bytes + 255) / 256 * 256; return o; };
  const int64_t o_part = take(n_part * 8), o_zero = take(n_zero * 4), o_thr = take(I * NO * INT64_C(4));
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
  unsigned int* hist = reinterpret_cast<unsigned int*>(zero + n_count + I * NO * static_cast<int64_t>(sizeof(Found) / 4));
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
                                                                    orients, ch, ahead, Z);
        else
          columns_kernel<FFT, 4><<<dim3(d.hw, ni), T, sm_col, st>>>(spec, d, ph, th, radial, spread, i, o,
                                                                    orients, ch, ahead, Z);
      })
      FA_LAUNCH_CHECK();
      FA_FFT_DISPATCH(d.w, {
        const int t = 2 * FFT::threads(pw, NS), T = FFT::FIXED || t > rows_threads<FFT>() ? rows_threads<FFT>() : t;
        rows_kernel<FFT><<<dim3(d.h, ni), T, sm_row, st>>>(Z, d, pw, tw, i, o, orients, fp(o_en), fp(o_amp),
                                                           fp(o_fine), sm, hist);
      })
      FA_LAUNCH_CHECK();
    }
  }
  const Finish fin{zero, reinterpret_cast<Found*>(zero + n_count), hist, fp(o_list), fp(o_thr), fp(o_part), out,
                   Noise{{noise[0], noise[1], noise[2], noise[3]}}};
  const int64_t parts = div_up(static_cast<int>(px), SEL_T * SEL_G);
  const int64_t blocks = (1 + parts) * I * NO + static_cast<int64_t>(gx) * gy * N;
  if (blocks > 0x7fffffff) return FA_E_SHAPE;
  if (chroma)
    finish_kernel<3><<<static_cast<unsigned int>(blocks), SEL_T, 0, st>>>(fp(o_planes), fp(o_en), fp(o_amp), fp(o_fine),
                                                                          sm.n, d, fin);
  else
    finish_kernel<1><<<static_cast<unsigned int>(blocks), SEL_T, 0, st>>>(fp(o_planes), fp(o_en), fp(o_amp), fp(o_fine),
                                                                          sm.n, d, fin);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // extern "C"
