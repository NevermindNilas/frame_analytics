// ColorVideoVDP on CUDA. Four kinds of kernel:
//
//   reduce_kernel   display model + DKL (+ temporal filters) + the first
//                   pyramid step, straight from the input; then each further
//                   step while the level is large, and tail_kernel for the rest
//   score_kernel    contrast, CSF, masking blur, masking and pooling, one
//                   launch over the tiles of every level
//   final_kernel    block sums + the baseband -> the pooled difference
//
// An image's level 0 is never stored: both kernels that need it run the
// display model on the input again, which costs less than a trip through
// DRAM. A clip's costs a frame per filter tap, so there reduce_kernel does
// NF frames at once, which share most of their taps, and leaves level 0 in a
// ring of rows that slab after slab of score blocks reads and frees again.
//
// A score block owns 2 BW columns, two per thread, six on either side being
// the blur's halo, and slides down a strip of rows, two at a time. A thread
// keeps its columns' state in registers: three rows of the coarser level
// (already expanded horizontally) and the vertical blur as twelve partial
// sums. Shared memory has six rows of |difference| waiting for their blurred
// mask, and two of mutual contrast at a time, for the horizontal blur.
//
// Identical images: test and reference go through the same instructions, so
// the difference is exactly 0 in every band.

#include "iqa_cuda.h"
#include "cvvdp_params.h"

namespace fa {
namespace iqa {
namespace {

constexpr int R = CV_R;
constexpr int NF = 4;              // clip frames per group
constexpr int MAX_TAPS = 65;       // 256 fps
constexpr int MAX_M = MAX_TAPS + NF - 1;   // frames one launch may read
constexpr int MAX_L = CV_MAX_BANDS + 1;

#if defined(_MSC_VER)
#define CV_UNROLL __pragma(unroll)
#else
#define CV_UNROLL _Pragma("unroll")
#endif
#define CV_FOR(I, N) CV_UNROLL for (int I = 0; I < (N); ++I)

// --------------------------------------------------------------------------
// small maths
// --------------------------------------------------------------------------

// The hardware's approximations, without the subnormal handling that __log2f,
// exp2f and __fdividef wrap around them: 2^-22 relative (absolute in
// (0.5, 2)), 2 ulp and 1 ulp. Every argument and result here is normal.
__device__ __forceinline__ float lg2(float x) {
  float r;
  asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float rcp(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
__device__ __forceinline__ float fpow(float x, float y) { return ex2(y * lg2(x)); }   // x > 0

// these keep a NaN, unlike fminf/fmaxf
__device__ __forceinline__ float at_least(float x, float lo) { return x < lo ? lo : x; }
__device__ __forceinline__ float at_most(float x, float hi) { return x > hi ? hi : x; }
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return at_most(at_least(x, lo), hi); }

__device__ __forceinline__ int mirror(int i, int n) {       // -1 -> 0, n -> n - 1
  i = i < 0 ? -1 - i : i;
  i = i >= n ? 2 * n - 1 - i : i;
  return max(i, 0);
}

// --------------------------------------------------------------------------
// level 0: code values -> luminance -> DKL (-> temporal channels)
// --------------------------------------------------------------------------

struct Front {
  const void* img[2];              // test, reference
  const void* past[2];
  int64_t sn, sc, sh, pn, pc, ph;  // element strides of either
  const float* lut;                // uint8: code -> luminance (HLG: scene light)
  float dkl[9];
  float inv_l, gamma, exposure, peak, gain, base, lin_lo, reflected;
  int eotf;
  // clips: frame m of the window is img frame src[m], or past slot -1 - src[m]
  int newest;                      // the window entry of output frame 0 itself
  int src[MAX_M];
};
struct Taps {
  int n;
  float w[MAX_TAPS + 2 * NF - 2][4];   // by age + NF - 1, zeros on either side
  float head[NF][4];               // output frame -> weight of window entry 0, which
};                                 // stands for all frames before a clip's first

__device__ __forceinline__ void hlg_ootf(const Front& fr, float (&v)[3]) {
  const float ys = 0.2627f * v[0] + 0.6780f * v[1] + 0.0593f * v[2];
  const float g = fpow(at_least(ys, 1e-12f), fr.gamma);
  CV_FOR(c, 3) {
    v[c] *= g;
    if (fr.exposure != 1.0f) v[c] = clampf(v[c] * fr.exposure, 0.0f, 1.0f);
    v[c] = fr.gain * v[c] + fr.base;
  }
}

__device__ __forceinline__ float emit(const Front& fr, float v) {
  if (fr.eotf == CV_LINEAR) return clampf(v * fr.exposure, fr.lin_lo, fr.peak) + fr.reflected;
  v = clampf(v, 0.0f, 1.0f);
  float rel;
  if (fr.eotf == CV_SRGB) {
    rel = v <= 0.04045f ? v * (1.0f / 12.92f) : fpow((v + 0.055f) * (1.0f / 1.055f), 2.4f);
  } else if (fr.eotf == CV_PQ) {
    // t = v^(1/m) is close to 1: carry t - 1, or float32 loses a digit
    const float t1 = expm1f(logf(at_least(v, 1e-30f)) * (1.0f / 78.84375f));
    const float r = at_least(t1 + 0.1640625f, 0.0f) / (0.1640625f - 18.6875f * t1);
    const float lum = 10000.0f * powf(r, 1.0f / 0.1593017578125f);
    return clampf(lum * fr.exposure, 0.005f, fr.peak) + fr.base;
  } else if (fr.eotf == CV_HLG) {
    constexpr float a = 0.17883277f, b = 0.28466892f, c = 0.55991073f;
    return v <= 0.5f ? v * v * (1.0f / 3.0f) : (expf((v - c) * (1.0f / a)) + b) * (1.0f / 12.0f);
  } else {
    rel = powf(v, fr.gamma);
  }
  if (fr.exposure != 1.0f) rel = clampf(rel * fr.exposure, 0.0f, 1.0f);
  return fr.gain * rel + fr.base;
}

// Loading a code and turning it into light are separate steps, so that a
// kernel can issue all its loads before it waits for the first.
template <typename T>
struct Code {
  typedef float raw;
  static __device__ __forceinline__ raw load(const T* p, unsigned x) { return ld(p, x); }
  static __device__ __forceinline__ float light(const Front& fr, const float*, raw v) {
    return emit(fr, v * fr.inv_l);
  }
};
template <>
struct Code<unsigned char> {
  typedef unsigned raw;
  static __device__ __forceinline__ raw load(const unsigned char* p, unsigned x) { return p[x]; }
  static __device__ __forceinline__ float light(const Front&, const float* lut, raw v) { return lut[v]; }
};

// Codes of columns x and x1 on row y of frame `s` of the call, or of past
// slot -1 - s: [column][image][RGB].
template <typename T, int N>
__device__ __forceinline__ void load_codes(const Front& fr, int s, int y, unsigned x, unsigned x1,
                                           typename Code<T>::raw (&v)[N][2][3]) {
  const int64_t off = s >= 0 ? s * fr.sn + y * fr.sh : (-1 - s) * fr.pn + y * fr.ph;
  const int64_t sc = s >= 0 ? fr.sc : fr.pc;
  CV_FOR(im, 2) CV_FOR(c, 3) {
    const T* p = static_cast<const T*>(s >= 0 ? fr.img[im] : fr.past[im]) + off + c * sc;
    v[0][im][c] = Code<T>::load(p, x);
    if (N == 2) v[N - 1][im][c] = Code<T>::load(p, x1);
  }
}

// ... to linear RGB
template <typename T, int N>
__device__ __forceinline__ void to_light(const Front& fr, const float* lut,
                                         const typename Code<T>::raw (&v)[N][2][3],
                                         float (&o)[N][2][3]) {
  CV_FOR(i, N) CV_FOR(im, 2) CV_FOR(c, 3) o[i][im][c] = Code<T>::light(fr, lut, v[i][im][c]);
  if (fr.eotf == CV_HLG) CV_FOR(i, N) CV_FOR(im, 2) hlg_ootf(fr, o[i][im]);
}
__device__ __forceinline__ void to_dkl(const Front& fr, const float (&v)[3], float (&o)[3]) {
  CV_FOR(c, 3) o[c] = fr.dkl[3 * c] * v[0] + fr.dkl[3 * c + 1] * v[1] + fr.dkl[3 * c + 2] * v[2];
}

// The temporal channels of N pixels (rows y[]) of column x, for output frames
// f0 .. f0 + F - 1. The codes of the next two frames are on their way while one is
// worked on.
template <typename T, int N, int F>
__device__ __forceinline__ void temporal(const Front& fr, const Taps& taps, const float* lut,
                                         int f0, const int (&y)[N], unsigned x,
                                         float (&out)[N][F][4][2]) {
  CV_FOR(i, N) CV_FOR(f, F) CV_FOR(c, 4) CV_FOR(im, 2) out[i][f][c][im] = 0.0f;
  const int last = fr.newest + f0 + F - 1;
  int m = max(fr.newest + f0 - (taps.n - 1), 0);
  typename Code<T>::raw v[N][1][2][3], u[N][1][2][3], t[N][1][2][3];
  CV_FOR(i, N) load_codes<T, 1>(fr, fr.src[m], y[i], x, x, v[i]);
  if (m < last) CV_FOR(i, N) load_codes<T, 1>(fr, fr.src[m + 1], y[i], x, x, u[i]);
  for (; m <= last; ++m) {
    if (m + 1 < last) CV_FOR(i, N) load_codes<T, 1>(fr, fr.src[m + 2], y[i], x, x, t[i]);
    float w[F][4];
    CV_FOR(f, F) CV_FOR(c, 4)
      w[f][c] = m ? taps.w[fr.newest + f0 + f - m + NF - 1][c] : taps.head[f0 + f][c];
    CV_FOR(i, N) {
      float l[1][2][3];
      to_light<T, 1>(fr, lut, v[i], l);
      CV_FOR(im, 2) {
        float o[3];
        to_dkl(fr, l[0][im], o);
        CV_FOR(f, F) CV_FOR(c, 4) out[i][f][c][im] = fmaf(w[f][c], o[c % 3], out[i][f][c][im]);
      }
    }
    CV_FOR(i, N) CV_FOR(im, 2) CV_FOR(c, 3) {
      v[i][0][im][c] = u[i][0][im][c];
      u[i][0][im][c] = t[i][0][im][c];
    }
  }
}

template <typename T>
__device__ __forceinline__ void stage_lut(const Front& fr, float* lut) {
  if (sizeof(T) == 1)
    for (int i = threadIdx.x; i < 256; i += blockDim.x) lut[i] = fr.lut[i];
}

// --------------------------------------------------------------------------
// one pyramid step
// --------------------------------------------------------------------------

// Levels are stored [frame][y][channel][x] as (test, reference) pairs: a
// warp's load of one channel is then one contiguous piece. The pitch p is even,
// which lets two columns be read as one float4. at, p: in pairs.
struct Lvl {
  int h, w, p;
  int64_t at;
  __device__ __forceinline__ int64_t row(int ch, int f, int y) const {
    return at + (static_cast<int64_t>(f) * h + y) * ch * p;
  }
};

constexpr int RW = 128;                // threads = input columns, two of halo a side
constexpr int RO = (RW - 4) / 2;       // output columns

// Level 0 of a clip, in DKL and filtered in time: a ring of `cap` rows a frame.
struct Slab {
  float2* at;
  int cap;
};

// Rows k0 .. k1 - 1 of level `dst`. FIRST: from the input, F frames at a time,
// and a clip's level 0 is kept in `slab`. Otherwise from level `src`. Images
// are filtered as linear RGB and change to DKL on the way out, which has a
// quarter of the pixels.
struct ReduceP { Lvl src, dst; int k0, k1, sh; };

template <typename T, int CH, int F, bool FIRST>
__global__ __launch_bounds__(RW) void reduce_kernel(Front fr, Taps taps, ReduceP p, Slab slab,
                                                    float2* lev) {
  __shared__ float lut[FIRST && sizeof(T) == 1 ? 256 : 1];
  __shared__ float row[2][F][CH][2][RW + 1];     // odd pitch: no bank conflicts below
  const int tid = threadIdx.x;
  if (FIRST) stage_lut<T>(fr, lut);
  const Lvl src = p.src, dst = p.dst;
  const int x0 = blockIdx.x * RO, f0 = blockIdx.z * F;
  const int H = src.h, W = src.w, xi = 2 * x0 - 2 + tid;
  const unsigned x = min(mirror(xi, W), W - 1);
  const int k0 = p.k0 + blockIdx.y * p.sh, k1 = min(p.k1, k0 + p.sh);
  const int xo = tid >> 1, im_o = tid & 1;       // the thread's output column and image
  const bool store = xo < RO && x0 + xo < dst.w;
  const bool keep = FIRST && CH == 4 && tid >= 2 && tid < 2 + 2 * RO && xi < W;
  __syncthreads();

  auto fetch = [&](int ya, int yb, float (&v)[2][F][CH][2]) {
    const int y[2] = {mirror(ya, H), mirror(yb, H)};
    if (FIRST && CH == 3) {
      typename Code<T>::raw u[2][1][2][3];
      CV_FOR(r, 2) load_codes<T, 1>(fr, f0, y[r], x, x, u[r]);
      CV_FOR(r, 2) {
        float t[1][2][3];
        to_light<T, 1>(fr, lut, u[r], t);
        CV_FOR(c, CH) CV_FOR(i, 2) v[r][0][c][i] = t[0][i][c % 3];
      }
    } else if (FIRST) {
      temporal<T, 2, F>(fr, taps, lut, f0, y, x, reinterpret_cast<float(&)[2][F][4][2]>(v));
    } else {
      float2 u[2][F][CH];
      CV_FOR(r, 2) CV_FOR(f, F) {
        const float2* t = lev + src.row(CH, f0 + f, y[r]) + x;
        CV_FOR(c, CH) u[r][f][c] = t[c * src.p];
      }
      CV_FOR(r, 2) CV_FOR(f, F) CV_FOR(c, CH) { v[r][f][c][0] = u[r][f][c].x; v[r][f][c][1] = u[r][f][c].y; }
    }
  };
  auto retain = [&](int y, const float (&v)[F][CH][2]) {
    if (keep && y < H) CV_FOR(f, F) {
      float2* q = slab.at + (static_cast<int64_t>(f0 + f) * slab.cap + y % slab.cap) * CH * src.p + xi;
      CV_FOR(c, CH) q[c * src.p] = make_float2(v[f][c][0], v[f][c][1]);
    }
  };

  // out(k) = .05 v(2k-2) + .25 v(2k-1) + .4 v(2k) + .25 v(2k+1) + .05 v(2k+2)
  float b[F][CH][2], s[F][CH][2];                // b: row 2k, s: the sum up to it
  {
    float v[2][F][CH][2], u[2][F][CH][2];
    fetch(2 * k0 - 2, 2 * k0 - 1, v);
    fetch(2 * k0, 2 * k0, u);
    CV_FOR(f, F) CV_FOR(c, CH) CV_FOR(i, 2) {
      b[f][c][i] = u[0][f][c][i];
      s[f][c][i] = 0.05f * v[0][f][c][i] + 0.25f * v[1][f][c][i] + 0.4f * b[f][c][i];
    }
    retain(2 * k0, b);
  }
  for (int k = k0; k < k1; ++k) {
    float v[2][F][CH][2];
    fetch(2 * k + 1, 2 * k + 2, v);
    retain(2 * k + 1, v[0]);
    if (k + 1 < k1) retain(2 * k + 2, v[1]);
    auto& r = row[k & 1];
    CV_FOR(f, F) CV_FOR(c, CH) CV_FOR(i, 2) {
      const float t = fmaf(0.25f, v[0][f][c][i], s[f][c][i]);
      r[f][c][i][tid] = fmaf(0.05f, v[1][f][c][i], t);
      s[f][c][i] = fmaf(0.05f, b[f][c][i], fmaf(0.25f, v[0][f][c][i], 0.4f * v[1][f][c][i]));
      b[f][c][i] = v[1][f][c][i];
    }
    __syncthreads();
    if (store) {
      CV_FOR(f, F) {
        float o[CH];
        CV_FOR(c, CH) {
          const float* q = &r[f][c][im_o][2 * xo];
          o[c] = 0.05f * (q[0] + q[4]) + 0.25f * (q[1] + q[3]) + 0.4f * q[2];
        }
        if (FIRST && CH == 3) {
          float d[3];
          to_dkl(fr, reinterpret_cast<const float(&)[3]>(o), d);
          CV_FOR(c, 3) o[c] = d[c];
        }
        float* d = reinterpret_cast<float*>(lev + dst.row(CH, f0 + f, k) + x0) + tid;
        CV_FOR(c, CH) d[2 * c * dst.p] = o[c];
      }
    }
  }
}

// The small levels have too few pixels for rounding errors to average out: rows
// first, then the column, as one running sum over the 25 taps gathers more.
__device__ __forceinline__ float2 tap5(const float2 (&v)[5]) {
  return make_float2(0.05f * (v[0].x + v[4].x) + 0.25f * (v[1].x + v[3].x) + 0.4f * v[2].x,
                     0.05f * (v[0].y + v[4].y) + 0.25f * (v[1].y + v[3].y) + 0.4f * v[2].y);
}

// One block per frame and channel.
struct TailP { int from, last; Lvl lvl[MAX_L]; };

template <int CH>
__global__ void tail_kernel(TailP p, float2* lev) {
  const int f = blockIdx.x / CH, c = blockIdx.x % CH;
  for (int l = p.from; l < p.last; ++l) {
    const int H = p.lvl[l].h, W = p.lvl[l].w, Hn = p.lvl[l + 1].h, Wn = p.lvl[l + 1].w;
    const Lvl &a = p.lvl[l], &b = p.lvl[l + 1];
    const float2* s = lev + a.row(CH, f, 0) + c * a.p;
    float2* d = lev + b.row(CH, f, 0) + c * b.p;
    for (int i = threadIdx.x; i < Hn * Wn; i += blockDim.x) {
      const int y = i / Wn, x = i - y * Wn;
      int xs[5];
      CV_FOR(j, 5) xs[j] = mirror(2 * x + j - 2, W);
      float2 r[5];
      CV_FOR(j, 5) {
        const float2* q = s + mirror(2 * y + j - 2, H) * CH * a.p;
        float2 v[5];
        CV_FOR(k, 5) v[k] = q[xs[k]];
        r[j] = tap5(v);
      }
      d[y * CH * b.p + x] = tap5(r);
    }
    __syncthreads();
  }
}

// --------------------------------------------------------------------------
// contrast, masking, pooling
// --------------------------------------------------------------------------

constexpr int BW = 128;                // threads, each with two columns
constexpr int OW = 2 * BW - 2 * R;     // output columns: R of halo a side
constexpr int RESIDENT = 2;            // score blocks an SM has the registers for

// Sum K float-float values over the block's 128 threads; valid on thread 0.
template <int K>
__device__ __forceinline__ void block_sum_ff(FF (&v)[K], float2* smem) {
  const int tid = threadIdx.x;
  CV_FOR(k, K) {
    for (int off = 16; off > 0; off >>= 1) {
      const float hi = __shfl_down_sync(0xffffffffu, v[k].hi, off);
      const float lo = __shfl_down_sync(0xffffffffu, v[k].lo, off);
      if (tid & off) continue;
      v[k].add(hi);
      v[k].lo += lo;
    }
    if ((tid & 31) == 0) smem[k * 32 + (tid >> 5)] = {v[k].hi, v[k].lo};
  }
  __syncthreads();
  if (tid == 0)
    CV_FOR(k, K)
      for (int i = 1; i < (static_cast<int>(blockDim.x) + 31) >> 5; ++i) {
        v[k].add(smem[k * 32 + i].x);
        v[k].lo += smem[k * 32 + i].y;
      }
}

struct ScoreP {
  int bands, frames;
  int first[MAX_L], nx[CV_MAX_BANDS], sh[CV_MAX_BANDS];   // level -> first block, tiles
                                       // across, rows per strip (even)
  int from, ty0, tys;                  // the launch: all blocks from `from` on, or with
                                       // tys strips ty0 .. ty0 + tys - 1 of level 0
  Lvl lvl[MAX_L];
  const float2* csf;                   // [band][node][channel] (value, step), log2
  float axis_a, axis_b;                // log2(luminance) -> node
  float q[4], epsq[4], cross[16], p, d_max, k;
  float bh[R + 1], bv[R + 1];          // blur taps by distance; bh includes k
  float far[4 * R + 8];                // far[R + d] = bv[d], 0 beyond R (and below 0)
};

// Images (CH = 3) read level 0 from the input, clips (T unused) from the slab.
template <typename T, int CH>
__global__ __launch_bounds__(BW, RESIDENT)
void score_kernel(Front fr, ScoreP p, Slab slab, const float2* __restrict__ lev,
                  float2* __restrict__ partial) {
  __shared__ float lut[CH == 3 && sizeof(T) == 1 ? 256 : 1];
  __shared__ float2 csf[CV_NODES][CH];
  __shared__ float2 row[2][2][CH][BW], ring[R / 2][2][CH][BW];
  const int tid = threadIdx.x;
  int l = 0, blk = p.from + blockIdx.x;
  if (p.tys) {
    const int n = p.nx[0] * p.tys, fi = blockIdx.x / n;
    blk = fi * (p.first[1] / p.frames) + p.ty0 * p.nx[0] + (blockIdx.x - fi * n);
  }
  const int id = blk;
  while (blk >= p.first[l + 1]) ++l;
  blk -= p.first[l];
  const int H = p.lvl[l].h, W = p.lvl[l].w, Hn = p.lvl[l + 1].h, Wn = p.lvl[l + 1].w;
  const int nx = p.nx[l], per = (p.first[l + 1] - p.first[l]) / p.frames;
  const int f = blk / per, tile = blk - f * per, ty = tile / nx, tx = tile - ty * nx;
  if (CH == 3 && l == 0) stage_lut<T>(fr, lut);
  if (tid < CV_NODES * CH) csf[0][tid] = p.csf[l * CV_NODES * CH + tid];

  const int x0 = tx * OW - R, x = x0 + 2 * tid;  // this thread: columns x, x + 1
  const bool in = x >= 0 && x < W, two = x + 1 < W;
  const bool mine = tid >= R / 2 && tid < BW - R / 2 && x < W;
  const bool blur = min(H, W) > R, edge = blur && (tx == 0 || x0 + 2 * BW > W);
  const int y0 = ty * p.sh[l], y1 = min(H, y0 + p.sh[l]);
  const bool ringed = CH == 4 && l == 0;
  const int cap = ringed ? slab.cap : H, gp = p.lvl[l].p, ep = p.lvl[l + 1].p;
  const float2* g = (ringed ? slab.at + static_cast<int64_t>(f) * cap * CH * gp : lev + p.lvl[l].row(CH, f, 0)) +
                    max(x, 0);
  const float2* e = lev + p.lvl[l + 1].row(CH, f, 0);
  const int j = x >> 1;                          // the coarser level's column
  const unsigned ia = max(j - 1, 0), ic = max(j, 0), ib = min(j + 1, Wn - 1);
  constexpr float eps = static_cast<float>(CV_EPS);
  const float epsp = fpow(eps, p.p);             // so that no difference gives exactly 0

  float ea[CH][2][2], eb[CH][2][2], ec[CH][2][2];  // coarse rows k - 1, k, k + 1: [channel][column][image]
  float acc[CH][2][2 * R], run[CH];
  FF sum[CH];
  auto coarse_load = [&](int k, float2 (&v)[CH][3]) {
    const float2* q = e + min(max(k, 0), Hn - 1) * CH * ep;
    CV_FOR(c, CH) {
      const float2* t = q + c * ep;
      v[c][0] = t[ia];
      v[c][1] = t[ic];
      v[c][2] = t[ib];
    }
  };
  auto coarse_expand = [&](const float2 (&v)[CH][3]) {
    CV_FOR(c, CH) {
      ec[c][0][0] = fmaf(0.1f, v[c][0].x + v[c][2].x, 0.8f * v[c][1].x);
      ec[c][0][1] = fmaf(0.1f, v[c][0].y + v[c][2].y, 0.8f * v[c][1].y);
      ec[c][1][0] = 0.5f * (v[c][1].x + v[c][2].x);
      ec[c][1][1] = 0.5f * (v[c][1].y + v[c][2].y);
    }
  };
  CV_FOR(c, CH) {
    CV_FOR(i, 2) CV_FOR(t, 2 * R) acc[c][i][t] = 0.0f;
    CV_FOR(t, R / 2) CV_FOR(r, 2) ring[t][r][c][tid] = {0.0f, 0.0f};
    run[c] = 0.0f;
    sum[c] = {0.0f, 0.0f};
  }
  const int ys = max(0, y0 - R);
  if (in) {
    for (int k = ys / 2 - 1; k <= ys / 2; ++k) {
      float2 v[CH][3];
      coarse_load(k, v);
      coarse_expand(v);
      CV_FOR(c, CH) CV_FOR(i, 2) CV_FOR(im, 2) { ea[c][i][im] = eb[c][i][im]; eb[c][i][im] = ec[c][i][im]; }
    }
  }
  int slot = 0;
  __syncthreads();

  for (int y = ys; y < y1 + R; y += 2) {         // rows y, y + 1
    const int k = y >> 1, nr = min(H - y, 2);    // nr <= 0: below the image, only flushing
    auto& rw = row[k & 1];
    float2 late[2][CH];
    CV_FOR(r, 2) CV_FOR(c, CH) late[r][c] = ring[slot][r][c][tid];
    if (in && nr > 0) {
      // Everything is done for the four pixels together, loads first: the
      // compiler does not move a load across a store to shared memory, and
      // pixel after pixel this is one long chain of latencies.
      const int ylast = min(y + 1, H - 1);
      const unsigned x1 = min(x + 1, W - 1);
      float px[2][2][CH][2];                     // [row][column][channel][image]
      float2 cv[CH][3];
      coarse_load(k + 1, cv);
      if (l == 0 && CH == 3) {
        typename Code<T>::raw u[2][2][2][3];
        float t[2][2][2][3];
        CV_FOR(r, 2) load_codes<T, 2>(fr, f, r ? ylast : y, x, x1, u[r]);
        CV_FOR(r, 2) to_light<T, 2>(fr, lut, u[r], t[r]);
        CV_FOR(r, 2) CV_FOR(i, 2) CV_FOR(im, 2) {
          float o[3];
          to_dkl(fr, t[r][i][im], o);
          CV_FOR(c, CH) px[r][i][c][im] = o[c % 3];
        }
      } else {
        float4 u[2][CH];                         // x is even
        CV_FOR(r, 2) {
          const float2* t = g + static_cast<int64_t>((r ? ylast : y) % cap) * CH * gp;
          CV_FOR(c, CH) u[r][c] = *reinterpret_cast<const float4*>(t + c * gp);
        }
        CV_FOR(r, 2) CV_FOR(c, CH) {
          px[r][0][c][0] = u[r][c].x;
          px[r][0][c][1] = u[r][c].y;
          px[r][1][c][0] = u[r][c].z;
          px[r][1][c][1] = u[r][c].w;
        }
      }
      coarse_expand(cv);
      float inv[2][2][2], pos[2][2];
      CV_FOR(r, 2) CV_FOR(i, 2) {
        // px - expanded coarse level; the background is the latter's channel 0
        float bg[2];
        CV_FOR(c, CH) CV_FOR(im, 2) {
          const float ex = r ? 0.5f * (eb[c][i][im] + ec[c][i][im])
                             : fmaf(0.1f, ea[c][i][im] + ec[c][i][im], 0.8f * eb[c][i][im]);
          px[r][i][c][im] -= ex;
          if (c == 0) bg[im] = fmaxf(ex, 0.01f);
        }
        CV_FOR(im, 2) inv[r][i][im] = rcp(bg[im]);
        pos[r][i] = fminf(fmaxf(fmaf(lg2(bg[1]), p.axis_a, p.axis_b), 0.0f), 31.0f);
      }
      float2 t[2][2][CH];
      CV_FOR(r, 2) CV_FOR(i, 2) {
        const int node = min(static_cast<int>(pos[r][i]), CV_NODES - 2);
        pos[r][i] -= static_cast<float>(node);
        CV_FOR(c, CH) t[r][i][c] = csf[node][c];
      }
      float2 mutual[2][CH], diff[2][CH];
      CV_FOR(r, 2) CV_FOR(c, CH) CV_FOR(i, 2) {
        const float s = ex2(fmaf(pos[r][i], t[r][i][c].y, t[r][i][c].x));
        const float ct = fminf(px[r][i][c][0] * inv[r][i][0], 1000.0f);
        const float cr = fminf(px[r][i][c][1] * inv[r][i][1], 1000.0f);
        (i ? mutual[r][c].y : mutual[r][c].x) = fminf(fabsf(ct), fabsf(cr)) * s;
        (i ? diff[r][c].y : diff[r][c].x) = fabsf(ct - cr) * s;
      }
      CV_FOR(r, 2) CV_FOR(c, CH) {
        ring[slot][r][c][tid] = diff[r][c];
        if (two) rw[r][c][tid] = mutual[r][c];
        else rw[r][c][tid].x = mutual[r][c].x;
      }
      if (edge)                                  // the reflected columns
        CV_FOR(i, 2) {
          const int xi = x + i, d = 2 * (W - 1) - xi;
          if (xi >= 1 && xi <= R && tx == 0)
            CV_FOR(r, 2) CV_FOR(c, CH) (&rw[r][c][0].x)[R - xi] = i ? mutual[r][c].y : mutual[r][c].x;
          if (d >= W && d < W + R && d - x0 < 2 * BW)
            CV_FOR(r, 2) CV_FOR(c, CH) (&rw[r][c][0].x)[d - x0] = i ? mutual[r][c].y : mutual[r][c].x;
        }
      CV_FOR(c, CH) CV_FOR(i, 2) CV_FOR(im, 2) { ea[c][i][im] = eb[c][i][im]; eb[c][i][im] = ec[c][i][im]; }
    }
    slot = slot == R / 2 - 1 ? 0 : slot + 1;
    __syncthreads();
    if (!mine) continue;

    // horizontal blur of both rows
    float h[2][CH][2];
    CV_FOR(r, 2) CV_FOR(c, CH) {
      h[r][c][0] = h[r][c][1] = 0.0f;
      if (r >= nr) continue;
      const float2* q = rw[r][c] + tid;
      if (blur) {
        float v[2 * R + 2];                      // columns x - R .. x + R + 1
        CV_FOR(t, R + 1) { const float2 u = q[t - R / 2]; v[2 * t] = u.x; v[2 * t + 1] = u.y; }
        CV_FOR(i, 2) {
          float a = p.bh[0] * v[R + i];
          CV_FOR(t, R) a = fmaf(p.bh[t + 1], v[R + i - 1 - t] + v[R + i + 1 + t], a);
          h[r][c][i] = a;
        }
      } else {
        h[r][c][0] = p.k * q->x;
        h[r][c][1] = p.k * q->y;
      }
    }
    // vertical blur: acc[t] is the sum so far of output row y - R + t
    float m[2][CH][2];
    if (blur) {
      CV_FOR(c, CH) CV_FOR(i, 2) {
        const float h0 = h[0][c][i], h1 = h[1][c][i];
        float (&a)[2 * R] = acc[c][i];
        m[0][c][i] = fmaf(p.bv[R], h0, a[0]);
        m[1][c][i] = fmaf(p.bv[R], h1, fmaf(p.bv[R - 1], h0, a[1]));
        CV_FOR(t, 2 * R)
          a[t] = fmaf(p.bv[t < R ? R - 1 - t : t - R + 1], h1,
                      t == 2 * R - 1 ? 0.0f : fmaf(p.bv[t < R - 1 ? R - 2 - t : t - R + 2 > R ? R : t - R + 2], h0,
                                                   t + 2 < 2 * R ? a[t + 2] : 0.0f));
      }
      if (y <= R || y + 1 >= H - 1 - R) {        // add the reflected rows' share
        CV_FOR(r, 2) CV_FOR(s, 2) {
          const int yy = y + r, z = s ? H - 1 - yy : yy;     // distance from the border
          if (z < 1 || z > R) continue;
          const float* w = p.far + R + 2 * z;    // row -z to output row o: z + o = 2 z + (o - y)
          CV_FOR(c, CH) CV_FOR(i, 2) {
            const float a = h[r][c][i];
            if (!s) {
              if (!r) m[0][c][i] = fmaf(w[-R], a, m[0][c][i]);
              m[1][c][i] = fmaf(w[1 - r - R], a, m[1][c][i]);
              CV_FOR(t, 2 * R) acc[c][i][t] = fmaf(w[2 - r + t - R], a, acc[c][i][t]);
            } else {
              CV_FOR(t, 2 * R) acc[c][i][t] = fmaf(w[R - 2 + r - t], a, acc[c][i][t]);
            }
          }
        }
      }
    } else {
      CV_FOR(c, CH) CV_FOR(i, 2) {
        m[0][c][i] = acc[c][i][0];
        m[1][c][i] = acc[c][i][1];
        CV_FOR(t, R) acc[c][i][t] = t < R - 2 ? acc[c][i][t + 2] : h[t - R + 2][c][i];
      }
    }

    CV_FOR(r, 2) {
      if (y + r - R < y0 || y + r - R >= y1) continue;
      CV_FOR(i, 2) {
        if (i && !two) break;
        float n[CH];
        CV_FOR(c, CH) n[c] = fpow(m[r][c][i] + eps, p.q[c]) - p.epsq[c];
        CV_FOR(c, CH) {
          float pool = 1.0f;
          CV_FOR(t, CH) pool = fmaf(n[t], p.cross[4 * t + c], pool);
          const float d = fpow((i ? late[r][c].y : late[r][c].x) + eps, p.p) - epsp;
          const float v = p.d_max * d * rcp(fmaf(p.d_max, pool, d));
          run[c] = fmaf(v, v + 2.0f * eps, run[c]);
        }
      }
    }
    if ((k & 3) == 3)                            // short float runs, then float-float
      CV_FOR(c, CH) { sum[c].add(run[c]); run[c] = 0.0f; }
  }
  __shared__ float2 smem[CH * 32];
  CV_FOR(c, CH) sum[c].add(run[c]);
  block_sum_ff(sum, smem);
  if (tid == 0) CV_FOR(c, CH) partial[id * CH + c] = {sum[c].hi, sum[c].lo};
}

// --------------------------------------------------------------------------
// pooling
// --------------------------------------------------------------------------

struct FinalP {
  int bands, frames, clip;             // clip: leave the pooled difference, not the JOD
  int first[MAX_L];
  Lvl lvl[MAX_L];
  const float2* csf;
  float axis_a, axis_b;
  double base_w[4], ch_w[4], image_int, jod_a, jod_exp, jod_lin;
};

__device__ __forceinline__ double pos0(double x) { return x < 0.0 ? 0.0 : x; }   // keeps a NaN
__device__ __forceinline__ double quart(double x) {             // (x + eps)^4 - eps^4
  x += CV_EPS;
  x *= x;
  return x * x - CV_EPS * CV_EPS * (CV_EPS * CV_EPS);
}
__device__ __forceinline__ double root4(double s) {
  return sqrt(sqrt(pos0(s) + CV_EPS)) - sqrt(sqrt(CV_EPS));
}
__device__ __forceinline__ double jod(double q, double lin, double a, double e) {
  return 10.0 - (q <= 0.1 ? lin * q : a * pow(q, e));
}

constexpr int FT = 128;                // threads: enough for one per (band, channel)

// float64 costs one warp the same for 1 thread as for 32, so every (band,
// channel) gets its own thread wherever it is needed.
template <int CH>
__global__ __launch_bounds__(FT) void final_kernel(FinalP p, const float2* __restrict__ lev,
                                                   const float2* __restrict__ partial,
                                                   double* __restrict__ out) {
  __shared__ float2 smem[CH * 32];
  __shared__ float2 part[FT];
  __shared__ double pooled[FT];
  __shared__ float mean[2];
  const int f = blockIdx.x, tid = threadIdx.x;

  // the baseband: contrast against the image mean, no masking
  const Lvl& b = p.lvl[p.bands];
  const int n = b.h * b.w;
  const auto at = [&](int j, int c) { return lev[b.row(CH, f, j / b.w) + c * b.p + j % b.w]; };
  FF mu[2] = {{0.0f, 0.0f}, {0.0f, 0.0f}};
  for (int j = tid; j < n; j += FT) {
    const float2 v = at(j, 0);
    mu[0].add(at_least(v.x, 0.01f));
    mu[1].add(at_least(v.y, 0.01f));
  }
  block_sum_ff(mu, smem);
  if (tid == 0) CV_FOR(i, 2) mean[i] = (mu[i].hi + mu[i].lo) / static_cast<float>(n);
  __syncthreads();
  const float lr = mean[1], it = 1.0f / mean[0], ir = 1.0f / lr;
  const float pos = fminf(fmaxf(log2f(lr) * p.axis_a + p.axis_b, 0.0f), 31.0f);
  const int node = min(static_cast<int>(pos), CV_NODES - 2);
  FF v[CH];
  CV_FOR(c, CH) {
    const float2 t = p.csf[(p.bands * CV_NODES + node) * CH + c];
    const float sens = exp2f(t.x + (pos - node) * t.y);
    v[c] = {0.0f, 0.0f};
    for (int j = tid; j < n; j += FT) {
      const float2 u = at(j, c);
      const float d = fabsf(at_most(u.x * it, 1000.0f) - at_most(u.y * ir, 1000.0f)) * sens;
      v[c].add(d * (d + static_cast<float>(2.0 * CV_EPS)));
    }
  }
  __syncthreads();                     // smem is used again
  block_sum_ff(v, smem);

  // the other bands: threads tid, tid + S, ... share (band, channel) tid % S
  const int S = p.bands * CH, s = tid % S, share = (FT - 1 - s) / S + 1;
  const int l = s / CH, c = s - l * CH, per = (p.first[l + 1] - p.first[l]) / p.frames;
  const float2* q = partial + (static_cast<int64_t>(p.first[l]) + static_cast<int64_t>(f) * per) * CH + c;
  FF a = {0.0f, 0.0f};
  for (int i = tid / S; i < per; i += share) {
    const float2 u = q[static_cast<int64_t>(i) * CH];
    a.add(u.x);
    a.lo += u.y;
  }
  part[tid] = {a.hi, a.lo};
  __syncthreads();
  if (tid < S) {
    for (int i = tid + S; i < FT; i += S) { a.add(part[i].x); a.lo += part[i].y; }
    const double m = a.value() / (static_cast<double>(p.lvl[l].h) * p.lvl[l].w);
    pooled[tid] = quart(m / (sqrt(m + CV_EPS) + sqrt(CV_EPS)) * p.ch_w[c]);
  }
  __syncthreads();
  if (tid == 0) CV_FOR(i, CH) part[i] = {v[i].hi, v[i].lo};
  __syncthreads();
  if (tid >= 32) return;
  double band = 0.0;
  if (tid < CH) {
    const double m = (static_cast<double>(part[tid].x) + static_cast<double>(part[tid].y)) / n;
    band = quart(m / (sqrt(m + CV_EPS) + sqrt(CV_EPS)) * p.base_w[tid] * p.ch_w[tid]);
    for (int i = 0; i < p.bands; ++i) band += pooled[i * CH + tid];
    band = quart(root4(band));
  }
  double r = band;
  for (int i = 1; i < CH; ++i) r += __shfl_down_sync(0xffffffffu, band, i);
  if (tid == 0) {
    r = root4(r);
    out[f] = p.clip ? r : jod(r * p.image_int, p.jod_lin, p.jod_a, p.jod_exp);
  }
}

// --------------------------------------------------------------------------
// host
// --------------------------------------------------------------------------

constexpr int MIN_STRIP = 24;
constexpr int64_t TAIL_PX = 12000;     // levels this small go to tail_kernel

// Clips keep level 0, 32 bytes a pixel a frame, for one slab of rows at a time:
// this many pixels in all frames, cut into the strips that fill 82 SMs.
constexpr int64_t SLAB_PX = int64_t{1} << 21;
constexpr int SLAB_BLOCKS = 160;

// How a full group of frames is laid out in the scratch memory; a shorter last
// one just leaves some of it unused.
struct Plan {
  int tail;                            // first level tail_kernel reads
  int slabs, tys, sh0, cap;            // strips per slab, rows per strip, ring rows
  Lvl lvl[MAX_L];
  int64_t pairs, blocks, bytes;        // bytes: all the scratch
};

inline bool make_plan(int H, int W, int bands, int group, int ch, Plan& p) {
  p.tail = bands;
  p.pairs = p.blocks = 0;
  p.slabs = p.tys = p.sh0 = p.cap = 0;
  if (ch == 4) {
    p.slabs = static_cast<int>((static_cast<int64_t>(group) * H * W + SLAB_PX - 1) / SLAB_PX);
    p.slabs = min(p.slabs, div_up(H, 2 * MIN_STRIP));
    const int most = max(H / (p.slabs * MIN_STRIP), 1);
    p.tys = min(max(SLAB_BLOCKS / (group * div_up(W, OW)), 1), most);
    p.sh0 = max((div_up(H, p.slabs * p.tys) + 1) & ~1, MIN_STRIP);
    p.slabs = div_up(H, p.sh0 * p.tys);
    p.cap = p.slabs > 1 ? p.sh0 * p.tys + 2 * R + 2 : H;
  }
  int h = H, w = W;
  for (int l = 0; l <= bands; ++l) {
    if (h < 2 || w < 2) return false;
    p.lvl[l] = {h, w, (w + 1) & ~1, l ? p.pairs : 0};
    if (l) p.pairs += static_cast<int64_t>(group) * ch * h * p.lvl[l].p;
    if (l < bands) p.blocks += static_cast<int64_t>(group) * div_up(w, OW) * div_up(h, MIN_STRIP);
    if (l && l < p.tail && static_cast<int64_t>(h) * w <= TAIL_PX) p.tail = l;
    h = (h + 1) / 2;
    w = (w + 1) / 2;
  }
  p.blocks = (p.blocks * ch + 1) & ~int64_t{1};      // the levels start on 16 bytes
  p.bytes = 8 * (p.blocks + p.pairs + static_cast<int64_t>(group) * ch * p.cap * p.lvl[0].p);
  return true;
}

// Strip height that fills `slots` concurrent blocks best: the wave count times
// the rows a block walks.
template <typename Count>
inline int pick_strip(int H, int lo, int halo, int slots, const Count& blocks) {
  int best = lo;
  double cost = 1e300;
  for (int s = lo; ; s += 2) {
    const int64_t waves = (blocks(s) + slots - 1) / slots;
    const double c = static_cast<double>(waves) * (s + halo);
    if (c < cost) { cost = c; best = s; }
    if (s >= H || waves <= 1) break;
  }
  return best;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// x: reference, y: test, (N, C, H, W) on common element strides, C = 1 or 3.
// ntaps == 0: N images, out = N JODs. Otherwise a clip, taps[age][channel]:
// out = N pooled per-frame differences. The frames before x[0] are in dense rings of `past_cap`
// slots, the oldest of the `past_n` present in slot `past_at`; before the clip
// starts (past_n < ntaps - 1), its first frame has always been there.
// csf: device float[bands + 1][32][channels][2], lut: device float[256] (uint8).
FA_API int fa_iqa_cuda_cvvdp(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                             int64_t sn, int64_t sc, int64_t sh, int bands, const double* params,
                             const float* csf, const float* lut, int ntaps, const double* taps,
                             const void* past_x, const void* past_y, int past_cap, int past_at,
                             int past_n, double* out, void* work, int64_t* work_bytes,
                             int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || (C != 1 && C != 3) || H < 4 || W < 4 || bands < 1 || bands > CV_MAX_BANDS)
    return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  const int ch = ntaps ? 4 : 3;
  const int64_t area = static_cast<int64_t>(H) * W;
  if (ntaps > MAX_TAPS) return FA_E_WINDOW;
  int group = ntaps ? NF : static_cast<int>((int64_t{1} << 22) / area);
  group = group < 1 ? 1 : group > 64 ? 64 : group;
  if (group > N) group = N;
  Plan pl;
  if (!make_plan(H, W, bands, group, ch, pl)) return FA_E_SHAPE;
  if (!work) {
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = pl.bytes;
    return FA_OK;
  }
  if (!x || !y || !params || !csf || !out || (dtype == FA_U8 && !lut) || (ntaps && !taps) ||
      (past_n > 0 && (!past_x || !past_y)))
    return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  int dev = 0, sms = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (sms < 1) sms = 1;
  float2* partial = static_cast<float2*>(work);
  float2* lev = partial + pl.blocks;
  const Slab slab = {lev + pl.pairs, pl.cap};

  CvParams P;
  for (int i = 0; i < CV_PARAMS; ++i) reinterpret_cast<double*>(&P)[i] = params[i];
  if (P.eotf == CV_DKL || P.past_eotf != P.eotf) return FA_E_ARG;
  const double ln2 = 0.693147180559945309;

  Front fr{};
  for (int i = 0; i < 9; ++i) fr.dkl[i] = static_cast<float>(P.dkl[i]);
  fr.lut = lut;
  fr.inv_l = static_cast<float>(P.inv_l);
  fr.gamma = static_cast<float>(P.gamma);
  fr.exposure = static_cast<float>(P.exposure);
  fr.peak = static_cast<float>(P.peak);
  fr.gain = static_cast<float>(P.gain);
  fr.base = static_cast<float>(P.base);
  fr.lin_lo = static_cast<float>(P.lin_lo);
  fr.reflected = static_cast<float>(P.reflected);
  fr.eotf = static_cast<int>(P.eotf);
  fr.sn = sn;
  fr.sc = C == 1 ? 0 : sc;
  fr.sh = sh;
  fr.ph = W;
  fr.pc = C == 1 ? 0 : area;
  fr.pn = C * area;
  fr.past[0] = past_y;
  fr.past[1] = past_x;

  ScoreP sp{};
  sp.bands = bands;
  sp.csf = reinterpret_cast<const float2*>(csf);
  sp.axis_a = static_cast<float>(P.axis_scale * ln2);
  sp.axis_b = static_cast<float>(-P.axis_lo * P.axis_scale);
  for (int c = 0; c < 4; ++c) {
    sp.q[c] = static_cast<float>(P.q[c]);
    sp.epsq[c] = static_cast<float>(pow(CV_EPS, P.q[c]));
  }
  for (int i = 0; i < 16; ++i) sp.cross[i] = static_cast<float>(P.cross[i]);
  sp.p = static_cast<float>(P.p);
  sp.d_max = static_cast<float>(P.d_max);
  sp.k = static_cast<float>(P.k);
  for (int i = 0; i <= R; ++i) {
    sp.bh[i] = static_cast<float>(P.blur[i] * P.k);
    sp.bv[i] = sp.far[R + i] = static_cast<float>(P.blur[i]);
  }

  FinalP fp{};
  fp.bands = bands;
  fp.clip = ntaps != 0;
  fp.csf = sp.csf;
  fp.axis_a = sp.axis_a;
  fp.axis_b = sp.axis_b;
  for (int c = 0; c < 4; ++c) { fp.base_w[c] = P.base_w[c]; fp.ch_w[c] = P.ch_w[c]; }
  fp.image_int = P.image_int;
  fp.jod_a = P.jod_a;
  fp.jod_exp = P.jod_exp;
  fp.jod_lin = P.jod_a * pow(0.1, P.jod_exp - 1.0);

  for (int n0 = 0; n0 < N; n0 += group) {
    const int frames = N - n0 < group ? N - n0 : group;
    Taps tp{};
    int first = n0;
    if (ntaps) {
      const int lo = n0 - (ntaps - 1) > -past_n ? n0 - (ntaps - 1) : -past_n;
      const bool start = past_n < ntaps - 1 && lo == -past_n;   // frame lo opens the clip
      for (int m = 0; lo + m < n0 + frames; ++m) {
        const int s = lo + m;
        fr.src[m] = s >= 0 ? s : -1 - (past_at + past_n + s) % past_cap;
      }
      fr.newest = n0 - lo;
      tp.n = ntaps;
      for (int c = 0; c < 4; ++c) {
        for (int a = 0; a < ntaps; ++a) tp.w[a + NF - 1][c] = static_cast<float>(taps[4 * a + c]);
        for (int f = 0; f < frames; ++f) {
          double w = 0.0;
          for (int a = n0 + f - lo; a < (start ? ntaps : min(ntaps, n0 + f - lo + 1)); ++a)
            w += taps[4 * a + c];
          tp.head[f][c] = static_cast<float>(w);
        }
      }
      first = 0;
    }
    sp.frames = fp.frames = frames;
    int total = 0;
    const int from = ch == 4;                      // clips: level 0 goes slab by slab
    const auto blocks = [&](int s) {
      int64_t b = 0;
      for (int l = from; l < bands; ++l)
        b += static_cast<int64_t>(frames) * div_up(pl.lvl[l].w, OW) * div_up(pl.lvl[l].h, s);
      return b;
    };
    const int sh = pick_strip(pl.lvl[min(from, bands - 1)].h, MIN_STRIP, 2 * R,
                              sms * RESIDENT, blocks);
    for (int l = 0; l <= bands; ++l) {
      sp.lvl[l] = fp.lvl[l] = pl.lvl[l];
      sp.first[l] = fp.first[l] = total;
      if (l == bands) break;
      sp.nx[l] = div_up(pl.lvl[l].w, OW);
      sp.sh[l] = l < from ? pl.sh0 : sh;
      total += frames * sp.nx[l] * div_up(pl.lvl[l].h, sp.sh[l]);
    }

    FA_IQA_DISPATCH(dtype, {
      const scalar_t* yp = static_cast<const scalar_t*>(y);
      const scalar_t* xp = static_cast<const scalar_t*>(x);
      fr.img[0] = yp + first * sn;
      fr.img[1] = xp + first * sn;
      // One step of the pyramid, rows k0 .. k1 - 1 of level l + 1.
      const auto grid = [&](int l, int k0, int k1, int nz, ReduceP& r, int resident = 4) {
        const int nx = div_up(pl.lvl[l + 1].w, RO);
        r.src = pl.lvl[l];
        r.dst = pl.lvl[l + 1];
        r.k0 = k0;
        r.k1 = k1;
        r.sh = pick_strip(k1 - k0, 8, 2, sms * resident, [&](int s) {
          return static_cast<int64_t>(nz) * nx * div_up(k1 - k0, s); });
        return dim3(nx, div_up(k1 - k0, r.sh), nz);
      };
      ReduceP rp;
      if (ch == 3) {
        const dim3 g = grid(0, 0, pl.lvl[1].h, frames, rp);
        reduce_kernel<scalar_t, 3, 1, true><<<g, RW, 0, st>>>(fr, tp, rp, slab, lev);
        FA_LAUNCH_CHECK();
      } else {
        const int Hn = pl.lvl[1].h, rows = pl.sh0 * pl.tys, strips = div_up(H, pl.sh0);
        sp.from = 0;
        for (int s = 0, k = 0; s < pl.slabs; ++s) {
          // the slab's score reads up to R rows, and a coarse row, past its end
          const int k1 = s + 1 == pl.slabs ? Hn : min(Hn, ((s + 1) * rows + R) / 2 + 1);
          if (k1 > k) {
            const dim3 g = grid(0, k, k1, frames == NF ? 1 : frames, rp, frames == NF ? 2 : 4);
            if (frames == NF) reduce_kernel<scalar_t, 4, NF, true><<<g, RW, 0, st>>>(fr, tp, rp, slab, lev);
            else reduce_kernel<scalar_t, 4, 1, true><<<g, RW, 0, st>>>(fr, tp, rp, slab, lev);
            FA_LAUNCH_CHECK();
          }
          k = k1;
          sp.ty0 = s * pl.tys;
          sp.tys = min(pl.tys, strips - sp.ty0);
          score_kernel<float, 4><<<frames * sp.nx[0] * sp.tys, BW, 0, st>>>(fr, sp, slab, lev, partial);
          FA_LAUNCH_CHECK();
        }
        sp.tys = 0;
        sp.from = sp.first[1];
      }
      for (int l = 1; l < pl.tail; ++l) {
        const dim3 g = grid(l, 0, pl.lvl[l + 1].h, frames, rp);
        if (ch == 3) reduce_kernel<float, 3, 1, false><<<g, RW, 0, st>>>(fr, tp, rp, slab, lev);
        else reduce_kernel<float, 4, 1, false><<<g, RW, 0, st>>>(fr, tp, rp, slab, lev);
        FA_LAUNCH_CHECK();
      }
      if (max(pl.tail, 1) < bands) {
        TailP t;
        t.from = max(pl.tail, 1);
        t.last = bands;
        for (int l = 0; l <= bands; ++l) t.lvl[l] = pl.lvl[l];
        if (ch == 3) tail_kernel<3><<<3 * frames, 256, 0, st>>>(t, lev);
        else tail_kernel<4><<<4 * frames, 256, 0, st>>>(t, lev);
        FA_LAUNCH_CHECK();
      }
      if (ch == 3)
        score_kernel<scalar_t, 3><<<total, BW, 0, st>>>(fr, sp, slab, lev, partial);
      else if (total > sp.from)
        score_kernel<float, 4><<<total - sp.from, BW, 0, st>>>(fr, sp, slab, lev, partial);
      FA_LAUNCH_CHECK();
    })
    if (ch == 3) final_kernel<3><<<frames, FT, 0, st>>>(fp, lev, partial, out + n0);
    else final_kernel<4><<<frames, FT, 0, st>>>(fp, lev, partial, out + n0);
    FA_LAUNCH_CHECK();
  }
  return FA_OK;
}

}  // extern "C"
