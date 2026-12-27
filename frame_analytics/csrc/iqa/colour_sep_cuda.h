// The separable-filter engine under scielab and flip on CUDA: one kernel from
// the input pair to the pooled error, no intermediate in device memory.
//
// Both metrics filter three opponent planes of either image with a handful of
// Gaussians (or derivatives) and compare the results pixel by pixel. A block
// owns a strip of BW columns and marches down SEG rows of it, S rows a step:
//
//   slide   move the history of each of the NC column buffers to its start
//   stage   decode the next S rows, BW + 2R wide, into shared memory
//   rows    the NC row filters of them, appended to the column buffers
//   cols    the column filters, Q output rows per thread, and the metric's
//           epilogue straight into the thread's accumulator
//
// so a source row is decoded and row-filtered once per strip. The buffers fill
// the shared memory of an SM: one block runs there at a time and nothing else
// hides its stalls, and that memory's bandwidth is as scarce as arithmetic.
// Hence
//   * the staged rows live in the very space their filtered rows will take: a
//     thread keeps its results in registers until all have read their input.
//     That leaves room for 32 rows a step, so few barriers and full warps;
//   * the two images travel as one float2: wide loads, and both see exactly
//     the same instructions (identical images then score exactly 0);
//   * a thread filters PX neighbouring columns, or Q neighbouring rows, from
//     one window held in registers: 2r + Q loads for Q outputs, not Q (2r + 1);
//   * any eight consecutive lanes touch all 32 banks (see `lane` below);
//   * input is read four pixels at a time, a whole step ahead of its use.
//
// The metric M supplies (all static constexpr where possible):
//   R, BW, S            lead radius, strip width, rows per step
//   NT, PX              threads, columns each of them row-filters at once (2 or 4)
//   NC, src(c), rad(c), kind(c)   row filters: source plane, radius, Kind
//   NF, vsrc(f), out(f), vkind(f), first(f)   column filters: row filter they
//                       read, output they add to, Kind, first to add?
//   NOUT, REFLECT       outputs per image; reflect or replicate at the border
//   Par                 its constants, with float h[NC][R + 1], v[NF][R + 1]
//   front(r, g, b, par, out[3]), error(const float2 (&)[NOUT], par)

#ifndef FRAME_ANALYTICS_COLOUR_SEP_CUDA_H
#define FRAME_ANALYTICS_COLOUR_SEP_CUDA_H

#include "colour_cuda.h"

#include <utility>

namespace fa {
namespace iqa {
namespace sep {

#define FA_HDC static __host__ __device__ constexpr

template <class M>
struct Layout {
  static constexpr int BW = M::BW, S = M::S, R = M::R, NT = M::NT, PX = M::PX;
  static constexpr int Q = S * BW / NT;          // output rows per thread
  // column buffers, offsets in float2: hist(c) rows of history, then S new ones
  FA_HDC int hist(int c) { return R + M::rad(c); }
  FA_HDC int hists(int c) { int h = 0; for (int i = 0; i < c; ++i) h += hist(i); return h; }
  FA_HDC int off(int c) { return (hists(c) + c * S) * BW; }
  FA_HDC int fresh(int c) { return off(c) + hist(c) * BW; }
  // Stage: plane p has a halo of ra(p) columns. The rows of the three planes,
  // end to end, are cut into pieces of BW columns; piece k lies in the new rows
  // of buffer k, and what is left over behind the last buffer.
  // Odd rows are 16 bytes to the right: PX columns apart, the lanes of one row
  // only reach every other 16 bytes.
  FA_HDC int plane_rad(int p) {
    int r = 0;
    for (int c = 0; c < M::NC; ++c) if (M::src(c) == p && M::rad(c) > r) r = M::rad(c);
    return r;
  }
  FA_HDC int ra(int p) { return (plane_rad(p) + 1) & ~1; }
  FA_HDC int start(int p) { int o = 0; for (int i = 0; i < p; ++i) o += BW + 2 * ra(i) + 2; return o; }
  static constexpr int REST = start(3) > M::NC * BW ? (start(3) - M::NC * BW + 3) & ~3 : 0;
  FA_HDC int piece(int k) { return k < M::NC ? fresh(k) : off(M::NC); }
  FA_HDC int pitch(int k) { return k < M::NC ? BW : REST; }
  static constexpr int RA = (R + 3) & ~3, GW = (BW + 2 * RA) / 4;   // quads across the widest
  static constexpr int ROUNDS = (S * GW + NT - 1) / NT;             // quads per thread
  static constexpr int LUT = off(M::NC) + REST * S;
  static constexpr int BYTES = (LUT + 128) * 8;
  static_assert(BW <= 32 && S + 2 * R <= 256, "");   // the masks of a REDO, in the table's place
  static_assert((PX == 2 || PX == 4) && BW * S <= NT * PX && Q * NT == S * BW && S % 2 == 0 && NT % (BW / 2) == 0, "");
};

__device__ __forceinline__ float2 fma2(float k, float2 a, float2 b) {
  return make_float2(fmaf(k, a.x, b.x), fmaf(k, a.y, b.y));
}
__device__ __forceinline__ float2 mul2(float k, float2 a) { return make_float2(k * a.x, k * a.y); }
__device__ __forceinline__ float2 add2(float2 a, float2 b) {
  return make_float2(__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y));
}
__device__ __forceinline__ float2 sub2(float2 a, float2 b) {
  return make_float2(__fsub_rn(a.x, b.x), __fsub_rn(a.y, b.y));
}

// A filter is symmetric (EVEN), antisymmetric (ODD), or symmetric with taps that
// sum to zero (LEVEL). The last runs on differences to the centre, so that a
// flat area gives 0 and not a rounding error, of which FLIP takes the root.
enum Kind { EVEN, ODD, LEVEL };
template <Kind K>
__device__ __forceinline__ float2 pair2(float2 a, float2 b, float2 c) {   // the taps at -j, +j; twice the centre
  return K == ODD ? sub2(b, a) : K == EVEN ? add2(a, b) : sub2(add2(a, b), c);
}

// k[0..r] on a window centred at w[0]
template <int r, Kind K>
__device__ __forceinline__ float2 fir(const float* k, const float2* w) {
  const float2 c = add2(w[0], w[0]);
  float2 s = K == EVEN ? mul2(k[0], w[0]) : mul2(k[1], pair2<K>(w[-1], w[1], c));
  #pragma unroll
  for (int j = K == EVEN ? 1 : 2; j <= r; ++j) s = fma2(k[j], pair2<K>(w[-j], w[j], c), s);
  return s;
}

// Where columns col, col + 1 (col even) of row r of plane P are staged, given
// that LO <= col <= HI at compile time.
template <class M, int K, int LAST>
__device__ __forceinline__ int piece_at(int r, int g) {
  using L = Layout<M>;
  constexpr int BASE = L::piece(K) - (K < M::NC ? K : M::NC) * L::BW;
  const int here = BASE + r * L::pitch(K);
  if constexpr (K >= LAST) return here;
  else return g < (K + 1) * L::BW ? here : piece_at<M, K + 1, LAST>(r, g);
}
template <class M, int P, int LO, int HI>
__device__ __forceinline__ float4* staged(float2* buf, int r, int col) {
  using L = Layout<M>;
  constexpr int A = (L::start(P) + LO) / L::BW, B = (L::start(P) + HI + 2) / L::BW;
  constexpr int FIRST = A < M::NC ? A : M::NC, LAST = B < M::NC ? B : M::NC;
  const int g = L::start(P) + col + 2 * (r & 1);
  return reinterpret_cast<float4*>(buf + g + piece_at<M, FIRST, LAST>(r, g));
}

template <class M, int C, int P>
__device__ __forceinline__ void row_filter(const typename M::Par& par, const float2* ctr,
                                           float2 (&v)[M::NC][Layout<M>::PX]) {
  if constexpr (M::src(C) == P) {
    #pragma unroll
    for (int q = 0; q < Layout<M>::PX; ++q) v[C][q] = fir<M::rad(C), M::kind(C)>(par.h[C], ctr + q);
  }
}

template <class M, int P, int... I>
__device__ __forceinline__ void load_window(float2* buf, int r, int x, float2* w,
                                            std::integer_sequence<int, I...>) {
  const auto put = [w](int i, float4 t) {
    w[2 * i] = make_float2(t.x, t.y);
    w[2 * i + 1] = make_float2(t.z, t.w);
  };
  (put(I, *staged<M, P, 2 * I, 2 * I + Layout<M>::BW - Layout<M>::PX>(buf, r, x + 2 * I)), ...);
}

// every row filter of plane P for stage row r and PX columns from x
template <class M, int P, int... C>
__device__ __forceinline__ void row_plane(const typename M::Par& par, float2* buf, int r, int x,
                                          float2 (&v)[M::NC][Layout<M>::PX], std::integer_sequence<int, C...>) {
  using L = Layout<M>;
  constexpr int RP = L::plane_rad(P), SH = L::ra(P) - RP, N4 = (SH + 2 * RP + L::PX + 1) / 2;
  float2 w[2 * N4];
  load_window<M, P>(buf, r, x, w, std::make_integer_sequence<int, N4>());
  (row_filter<M, C, P>(par, w + SH + RP, v), ...);
}

// append them to the column buffers; with PX = 4, odd rows start with the
// second half, for the same rhythm as the stage
template <class M, int... C>
__device__ __forceinline__ void row_store(float2* buf, int r, int x, const float2 (&v)[M::NC][Layout<M>::PX],
                                          std::integer_sequence<int, C...>) {
  using L = Layout<M>;
  const int s = L::PX == 4 ? r & 1 : 0;
  const auto put = [&](float2* to, const float2* u) {
    float4* t = reinterpret_cast<float4*>(to);
    #pragma unroll
    for (int i = 0; i < L::PX / 2; ++i) {
      const float2 a = s ? u[2 - 2 * i] : u[2 * i], b = s ? u[3 - 2 * i] : u[2 * i + 1];
      t[s ? 1 - i : i] = make_float4(a.x, a.y, b.x, b.y);
    }
  };
  (put(buf + L::fresh(C) + r * L::BW + x, v[C]), ...);
}

// four neighbouring pixels of plane P into stage row r; gx: their column
// relative to the strip
template <class M, int P>
__device__ __forceinline__ void put_quad(float2* buf, int r, int gx, const float2 (&v)[4]) {
  using L = Layout<M>;
  #pragma unroll
  for (int i = 0; i < 4; i += 2) {
    const int c = gx + L::ra(P) + i;
    if (c >= 0 && c < L::BW + 2 * L::ra(P))
      *staged<M, P, 0, L::BW + 2 * L::ra(P) - 2>(buf, r, c) = make_float4(v[i].x, v[i].y, v[i + 1].x, v[i + 1].y);
  }
}

template <class M, int C, int F>
__device__ __forceinline__ void col_filter(const typename M::Par& par, const float2* w,
                                           float2 (&acc)[Layout<M>::Q][M::NOUT]) {
  if constexpr (M::vsrc(F) == C) {
    #pragma unroll
    for (int q = 0; q < Layout<M>::Q; ++q) {
      const float2 v = fir<M::rad(C), M::vkind(F)>(par.v[F], w + M::rad(C) + q);
      acc[q][M::out(F)] = M::first(F) ? v : make_float2(acc[q][M::out(F)].x + v.x,
                                                        acc[q][M::out(F)].y + v.y);
    }
  }
}

template <class M, int C, int... F>
__device__ __forceinline__ void col_buffer(const typename M::Par& par, const float2* buf, int x, int row,
                                           float2 (&acc)[Layout<M>::Q][M::NOUT],
                                           std::integer_sequence<int, F...>) {
  using L = Layout<M>;
  constexpr int N = 2 * M::rad(C) + L::Q;
  const float2* src = buf + row * L::BW + x;
  float2 w[N];
  #pragma unroll
  for (int i = 0; i < N; ++i) w[i] = src[L::off(C) + i * L::BW];
  (col_filter<M, C, F>(par, w, acc), ...);
}

template <class M, int... C>
__device__ __forceinline__ void all_cols(const typename M::Par& par, const float2* buf, int x, int row,
                                         float2 (&acc)[Layout<M>::Q][M::NOUT],
                                         std::integer_sequence<int, C...>) {
  (col_buffer<M, C>(par, buf, x, row, acc, std::make_integer_sequence<int, M::NF>()), ...);
}

// the buffer that a row of the list of all histories belongs to
template <class M, int... K>
__device__ __forceinline__ int buffer_of(int row, std::integer_sequence<int, K...>) {
  return ((row >= std::integral_constant<int, Layout<M>::hists(K + 1)>::value) + ...);
}

// Move the last hist(c) rows of every buffer to its start. The rows of all
// buffers are dealt out as one list, so that each thread has the same share.
// The barrier inside is also what lets the caller reuse the new rows' space.
template <class M>
__device__ __forceinline__ void slide(float2* buf, int tid) {
  using L = Layout<M>;
  constexpr int W4 = L::BW / 2, PER = L::NT / W4;       // float4 per row, rows per round
  constexpr int ROWS = L::hists(M::NC), ROUNDS = (ROWS + PER - 1) / PER;
  const int x = tid % W4, g = tid / W4;
  float4* to[ROUNDS];
  float4 v[ROUNDS];
  #pragma unroll
  for (int i = 0; i < ROUNDS; ++i) {
    // past the end: the last row again, by a thread that has no other share
    const int row = i + 1 < ROUNDS ? g + i * PER : min(g + i * PER, ROWS - 1);
    const int c = buffer_of<M>(row, std::make_integer_sequence<int, M::NC - 1>());
    to[i] = reinterpret_cast<float4*>(buf) + (row + c * L::S) * W4 + x;
    v[i] = to[i][L::S * W4];
  }
  __syncthreads();
  #pragma unroll
  for (int i = 0; i < ROUNDS; ++i) *to[i] = v[i];
}

template <bool REFLECT>
__device__ __forceinline__ int border(int i, int n) {
  if (REFLECT) {
    i = i < 0 ? -i : i;
    i = i >= n ? 2 * (n - 1) - i : i;
  }
  return min(max(i, 0), n - 1);     // the clamp also covers taps that are zero
}

struct Input {
  const void* x;
  const void* y;
  int dtype;
  float inv_l;
  Shape s;
  bool aligned;      // whole quads can be read at once
  int reach;         // radius of the widest filter, at most M::R
};

// Four neighbouring pixels of both images as they come from memory.
template <bool U8> struct Raw;
template <> struct Raw<true> { unsigned int w[6]; };
template <> struct Raw<false> { float4 v[6]; };

// PLAIN: an aligned quad inside the image
template <bool REFLECT, bool PLAIN>
__device__ __forceinline__ void load_quad(const Input& in, int64_t row, int gx, Raw<true>& raw) {
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    const unsigned char* p = static_cast<const unsigned char*>(i < 3 ? in.x : in.y) + row + (i % 3) * in.s.sc;
    if (PLAIN) {
      raw.w[i] = *reinterpret_cast<const unsigned int*>(p + gx);
    } else {
      unsigned int w = 0;
      #pragma unroll
      for (int j = 0; j < 4; ++j) w |= static_cast<unsigned int>(p[border<REFLECT>(gx + j, in.s.w)]) << (8 * j);
      raw.w[i] = w;
    }
  }
}

template <class T, bool REFLECT>
__device__ __forceinline__ void load_floats(const Input& in, int64_t row, int gx, Raw<false>& raw) {
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    const T* p = static_cast<const T*>(i < 3 ? in.x : in.y) + row + (i % 3) * in.s.sc;
    raw.v[i] = make_float4(ld(p, border<REFLECT>(gx, in.s.w)), ld(p, border<REFLECT>(gx + 1, in.s.w)),
                           ld(p, border<REFLECT>(gx + 2, in.s.w)), ld(p, border<REFLECT>(gx + 3, in.s.w)));
  }
}

template <bool REFLECT, bool PLAIN>
__device__ __forceinline__ void load_quad(const Input& in, int64_t row, int gx, Raw<false>& raw) {
  if (PLAIN) {
    #pragma unroll
    for (int i = 0; i < 6; ++i)
      raw.v[i] = *reinterpret_cast<const float4*>(static_cast<const float*>(i < 3 ? in.x : in.y) + row +
                                                  (i % 3) * in.s.sc + gx);
  } else if (in.dtype == FA_F32) {
    load_floats<float, REFLECT>(in, row, gx, raw);
  } else if (in.dtype == FA_F16) {
    load_floats<half_t, REFLECT>(in, row, gx, raw);
  } else {
    load_floats<bf16_t, REFLECT>(in, row, gx, raw);
  }
}

__device__ __forceinline__ bool has_nan(const Raw<true>&) { return false; }
__device__ __forceinline__ bool has_nan(const Raw<false>& raw) {
  bool bad = false;
  #pragma unroll
  for (int i = 0; i < 6; ++i) {
    const float4 v = raw.v[i];
    bad |= v.x != v.x || v.y != v.y || v.z != v.z || v.w != v.w;   // two instructions
  }
  return bad;
}

// Set the bits of the strip's columns whose filters reach a NaN of this quad.
// (A repeated or reflected pixel past the border reaches no column that the
// pixel itself does not.)
__device__ __forceinline__ void mark_nan(const Raw<true>&, int, int, int, unsigned int*) {}
__device__ __forceinline__ void mark_nan(const Raw<false>& raw, int gx, int reach, int width, unsigned int* columns) {
  unsigned int mask = 0;
  #pragma unroll 1
  for (int j = 0; j < 4; ++j) {
    bool bad = false;
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
      const float4 t = raw.v[i];
      const float v = j == 0 ? t.x : j == 1 ? t.y : j == 2 ? t.z : t.w;
      bad |= v != v;
    }
    const int lo = max(gx + j - reach, 0), hi = min(gx + j + reach, width - 1);
    if (bad && lo <= hi) mask |= (0xffffffffu >> (31 - (hi - lo))) << lo;
  }
  if (mask) atomicOr(columns, mask);
}

// scaled linear light of the four pixels, channel i (x: 0..2, y: 3..5)
__device__ __forceinline__ float4 value(const Raw<true>& raw, int i, float, const float* lut) {
  const unsigned int w = raw.w[i];
  return make_float4(lut[w & 255u], lut[(w >> 8) & 255u], lut[(w >> 16) & 255u], lut[w >> 24]);
}
__device__ __forceinline__ float4 value(const Raw<false>& raw, int i, float inv_l, const float*) {
  const float4 v = raw.v[i];
  return make_float4(srgb_eotf(__saturatef(v.x * inv_l)), srgb_eotf(__saturatef(v.y * inv_l)),
                     srgb_eotf(__saturatef(v.z * inv_l)), srgb_eotf(__saturatef(v.w * inv_l)));
}

template <class M, bool U8>
__device__ __forceinline__ void stage_quad(float2* buf, const Raw<U8>& raw, int r, int gx, float inv_l,
                                           const float* lut, const typename M::Par& par) {
  float4 v[6];
  #pragma unroll
  for (int i = 0; i < 6; ++i) v[i] = value(raw, i, inv_l, lut);
  float2 o[3][4];
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const auto at = [j](const float4& t) { return j == 0 ? t.x : j == 1 ? t.y : j == 2 ? t.z : t.w; };
    float a[3], b[3];
    M::front(at(v[0]), at(v[1]), at(v[2]), par, a);
    M::front(at(v[3]), at(v[4]), at(v[5]), par, b);
    #pragma unroll
    for (int k = 0; k < 3; ++k) o[k][j] = make_float2(a[k], b[k]);
  }
  put_quad<M, 0>(buf, r, gx, o[0]);
  put_quad<M, 1>(buf, r, gx, o[1]);
  put_quad<M, 2>(buf, r, gx, o[2]);
}

// One strip segment; the caller's threads return their share of its error. bad:
// did this one read a NaN (which counts as 0 on its way through the filters)?
// SKIP: leave out every pixel whose filters reach one; `reached` then holds a
// mask of the strip's columns for each of the last S + 2R rows.
template <class M, bool U8, bool PLAIN, bool SKIP>
__device__ __forceinline__ FF march(const Input& in, int x0, int y0, int rows, int64_t base,
                                    const typename M::Par& par, float2* buf, const float* lut,
                                    unsigned int* reached, bool& bad) {
  using L = Layout<M>;
  const auto cs = std::make_integer_sequence<int, M::NC>();
  const Shape& s = in.s;
  const int tid = threadIdx.x;
  // `lane`: with PX = 4, four lanes of one row, then four of the next
  constexpr int PR = L::BW / L::PX;              // threads per row
  const int hr = L::PX == 4 ? tid / (2 * PR) * 2 + (tid / 4) % 2 : tid / PR;
  const int hx = L::PX * (L::PX == 4 ? tid % 4 + tid % (2 * PR) / 8 * 4 : tid % PR);
  const int x = tid % L::BW, row = tid / L::BW * L::Q;
  FF sum = {0.0f, 0.0f};
  // row y0 + r of the image, r >= -R
  const auto columns = [=](int r) { return reached + (r + M::R) % (L::S + 2 * M::R); };

  int next = y0 - M::R;                          // the next row to read
  Raw<U8> raw[L::ROUNDS];
  const auto read = [&]() {
    #pragma unroll
    for (int i = 0; i < L::ROUNDS; ++i) {
      const int k = tid + i * L::NT, r = k / L::GW;
      if (r < L::S)
        load_quad<M::REFLECT, PLAIN>(in, base + border<M::REFLECT>(next + r, s.h) * s.sh,
                                     x0 - L::RA + 4 * (k % L::GW), raw[i]);
    }
    next += L::S;
  };
  read();

  // `top`: the output row that slot 0 of this step computes, relative to y0
  __syncthreads();                               // the table is written
  for (int top = -2 * M::R; top < rows; top += L::S) {
    if (SKIP) {
      __syncthreads();                           // the last step's pixels are done
      if (tid < L::S) *columns(top + M::R + tid) = 0;
    }
    slide<M>(buf, tid);
    #pragma unroll
    for (int i = 0; i < L::ROUNDS; ++i) {
      const int k = tid + i * L::NT, r = k / L::GW;
      if (r < L::S) {
        // (not in `read`: that would wait for the load)
        if (SKIP) mark_nan(raw[i], 4 * (k % L::GW) - L::RA, in.reach, L::BW, columns(top + M::R + r));
        else bad |= has_nan(raw[i]);
        stage_quad<M, U8>(buf, raw[i], r, 4 * (k % L::GW) - L::RA, in.inv_l, lut, par);
      }
    }
    __syncthreads();
    float2 v[M::NC][Layout<M>::PX];
    if (hr < L::S) {
      row_plane<M, 0>(par, buf, hr, hx, v, cs);
      row_plane<M, 1>(par, buf, hr, hx, v, cs);
      row_plane<M, 2>(par, buf, hr, hx, v, cs);
    }
    __syncthreads();
    if (hr < L::S) row_store<M>(buf, hr, hx, v, cs);
    __syncthreads();
    // (a barrier would wait for these; and with wide filters they would take
    // the registers that the column windows need)
    if (L::ROUNDS <= 2 && top + L::S < rows) read();
    if (x0 + x < s.w && top + row + L::Q > 0 && top + row < rows) {
      float2 acc[L::Q][M::NOUT];
      all_cols<M>(par, buf, x, row, acc, cs);
      #pragma unroll
      for (int q = 0; q < L::Q; ++q) {
        const float e = M::error(acc[q], par);
        const int o = top + row + q;
        bool count = o >= 0 && o < rows;
        if (SKIP && count) {
          unsigned int mask = 0;
          for (int j = o - in.reach; j <= o + in.reach; ++j) mask |= *columns(j);
          count = !(mask >> x & 1u);
        }
        if (count) sum.add(e);
      }
    }
    if (L::ROUNDS > 2 && top + L::S < rows) read();
  }
  return sum;
}

// How a strip is cut: `count` segments of `steps` steps, the first `longer` of
// them one step more. Each spends 2R rows on filling its histories.
struct Cut {
  int count, longer, steps;
  __host__ __device__ int start(int i, int S, int R) const { return i * (steps * S - 2 * R) + min(i, longer) * S; }
};

// The PyTorch path lets a NaN spread and then counts the pixels it reached as 0.
// Here a block that reads one, which costs next to nothing to notice, leaves NaN
// for its sum, and a second launch (REDO) does those blocks again.
template <class M, bool U8, bool REDO>
__global__ __launch_bounds__(M::NT) void strip_kernel(Input in, Cut cut, typename M::Par par, SrgbTable tab,
                                                   double* __restrict__ partial) {
  using L = Layout<M>;
  extern __shared__ __align__(16) float2 sm[];
  double* const result =
      partial + (static_cast<int64_t>(blockIdx.z) * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
  if (REDO && *result == *result) return;
  float* const lut = reinterpret_cast<float*>(sm + L::LUT);
  const Shape& s = in.s;
  const int x0 = blockIdx.x * L::BW, y0 = cut.start(blockIdx.y, L::S, L::R);
  const int rows = min(cut.start(blockIdx.y + 1, L::S, L::R), s.h) - y0;
  const int64_t base = blockIdx.z * s.sn;
  if (U8)
    for (int i = threadIdx.x; i < 256; i += L::NT) lut[i] = tab.lin[i];
  const bool plain = !REDO && in.aligned && x0 >= L::RA && x0 + L::BW + L::RA <= s.w;
  unsigned int* const reached = reinterpret_cast<unsigned int*>(lut);     // (REDO is never U8)
  bool bad = false;
  const FF sum = plain ? march<M, U8, true, false>(in, x0, y0, rows, base, par, sm, lut, reached, bad)
                       : march<M, U8, false, REDO>(in, x0, y0, rows, base, par, sm, lut, reached, bad);
  // only thread 0 of block_sum has the result, but any of its terms may be NaN
  double v[1] = {bad ? nan("") : sum.value()};
  __syncthreads();
  block_sum(v, reinterpret_cast<double*>(sm));
  if (threadIdx.x == 0) *result = v[0];
}

static inline bool aligned_quads(const void* x, const void* y, int dtype, const Shape& s) {
  const int size = dtype == FA_U8 ? 1 : 4;
  return (dtype == FA_U8 || dtype == FA_F32) &&
         ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(y)) & (4 * size - 1)) == 0 &&
         ((s.sn | s.sc | s.sh) & 3) == 0;
}

// More segments than this are never tried.
template <class M>
static inline int max_count(int H) { return min(64, div_up(H, M::S)); }

// the cut with the least steps times waves of blocks over the SMs
template <class M>
static inline Cut cut_strips(int N, int H, int W, int sms) {
  const int64_t strips = static_cast<int64_t>(N) * div_up(W, M::BW);
  Cut best = {0, 0, 0};
  double cost = 0.0;
  for (int k = 1; k <= max_count<M>(H); ++k) {
    const int total = max(div_up(H + 2 * M::R * k, M::S), k * div_up(2 * M::R + 1, M::S));
    const double c = static_cast<double>((strips * k + sms - 1) / sms) * total / k;
    if (!best.count || c < cost) { best = {k, total % k, total / k}; cost = c; }
  }
  return best;
}

template <class M>
static inline int run(const Input& in, const typename M::Par& par, double inv_range, double* out,
                      void* work, int64_t* work_bytes, cudaStream_t st) {
  const Shape& s = in.s;
  const int strips = div_up(s.w, M::BW);
  if (!work) {        // (the same on every device: the caller keeps it per shape)
    if (!work_bytes) return FA_E_ARG;
    *work_bytes = static_cast<int64_t>(sizeof(double)) * s.n * strips * max_count<M>(s.h);
    return FA_OK;
  }
  if (!in.x || !in.y || !out) return FA_E_ARG;
  int dev = 0, room = 0, sms = 1;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&room, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
  if (room < Layout<M>::BYTES) return FA_E_SHAPE;      // before Ampere
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  const Cut cut = cut_strips<M>(s.n, s.h, s.w, sms);
  const dim3 grid(strips, cut.count, s.n);
  double* partial = static_cast<double*>(work);
  const auto launch = [&](auto kernel) {
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Layout<M>::BYTES);
    kernel<<<grid, M::NT, Layout<M>::BYTES, st>>>(in, cut, par, srgb_table(inv_range), partial);
  };
  if (in.dtype == FA_U8) {
    launch(strip_kernel<M, true, false>);
  } else {
    launch(strip_kernel<M, false, false>);
    launch(strip_kernel<M, false, true>);
  }
  FA_LAUNCH_CHECK();
  mean_rows_kernel<<<s.n + 1, 128, 0, st>>>(partial, static_cast<int>(grid.x * grid.y), s.n,
                                            static_cast<double>(s.h) * s.w, out);
  FA_LAUNCH_CHECK();
  return FA_OK;
}

}  // namespace sep
}  // namespace iqa
}  // namespace fa

#endif
