// The separable-filter engine under scielab and flip on the CPU.
//
// Both metrics filter three opponent planes of either image with seven row
// filters, those with seven or eight column filters, and compare the results
// pixel by pixel. A task owns a tile column of TW pixels and marches down a
// band of it, S rows a step. Per step the tile's rows are decoded into the
// three planes; then, one row filter at a time, its S new rows join the last
// 2R of the previous step and the column filters over that buffer run while it
// is still in L1. Nothing is ever stored at image size: a thread's whole
// working set stays inside L2.

#ifndef FRAME_ANALYTICS_COLOUR_SEP_CPU_H
#define FRAME_ANALYTICS_COLOUR_SEP_CPU_H

#include "colour_cpu.h"

namespace fa {
namespace iqa {
namespace sep {

constexpr int TW = 128, S = 32, BAND = 96;   // tile width, rows per step, rows per task
constexpr int MAX_COMP = 7, MAX_COL = 8, MAX_OUT = 7;

// Row filters that share a source plane and hence their pair sums: `sym`
// symmetric ones, then an antisymmetric one if `odd`; zero-extended to r.
struct RowGroup { int src, r, sym; bool odd; int comp[4]; };

struct ColFilter { int comp, r, out; bool add; };   // add: to an earlier filter's output

struct Plan {
  int R = 0, nout = 0;
  bool reflect = false;
  int ngroup = 0, ncomp = 0, ncol = 0;
  RowGroup group[MAX_COMP];
  int rad[MAX_COMP];             // reach of the column filters over each buffer
  ColFilter col[MAX_COL];
  Buf<float> row_taps, col_taps; // [comp][0..R] from the centre; [col][0..2R] in full

  const float* rt(int c) const { return row_taps.data() + c * (R + 1); }
  const float* ct(int f) const { return col_taps.data() + f * (2 * R + 1); }

  // taps: ncomp row then ncol column filters, R + 1 taps each from the centre out
  void set_taps(const double* taps, unsigned odd_cols) {
    row_taps.resize(static_cast<size_t>(ncomp) * (R + 1));
    col_taps.resize(static_cast<size_t>(ncol) * (2 * R + 1));
    for (int i = 0; i < ncomp * (R + 1); ++i) row_taps[i] = static_cast<float>(taps[i]);
    taps += ncomp * (R + 1);
    for (int f = 0; f < ncol; ++f) {
      float* t = col_taps.data() + f * (2 * R + 1) + R;
      const bool odd = (odd_cols >> f) & 1u;
      for (int j = 0; j <= R; ++j) {
        const float v = static_cast<float>(taps[f * (R + 1) + j]);
        t[-j] = odd ? -v : v;
        t[j] = v;
      }
      if (odd) t[0] = 0.0f;
    }
  }
};

// One row through SYM symmetric filters and, if ODD, an antisymmetric one.
// p: the first output's centre. Writes n rounded up to whole vectors.
template <int SYM, bool ODD>
FA_INLINE void filter_row(const float* FA_RESTRICT p, int n, int r, const float* const* taps,
                          float* const* dst) {
  constexpr int K = SYM + (ODD ? 1 : 0);
  for (int x = 0; x < n; x += VL) {
    vf acc[K];
    const vf c = vf::load(p + x);
    for (int k = 0; k < SYM; ++k) acc[k] = vf(taps[k][0]) * c;
    if (ODD) acc[K - 1] = vf(0.0f);
    for (int j = 1; j <= r; ++j) {
      const vf lo = vf::load(p + x - j), hi = vf::load(p + x + j);
      const vf s = lo + hi;
      for (int k = 0; k < SYM; ++k) acc[k] = fmadd(vf(taps[k][j]), s, acc[k]);
      if (ODD) acc[K - 1] = fmadd(vf(taps[K - 1][j]), hi - lo, acc[K - 1]);
    }
    for (int k = 0; k < K; ++k) acc[k].store(dst[k] + x);
  }
}

// Q output rows of a column filter of 2r + 1 taps, 16 columns at a time; b: the
// first tap's row of the first output.
template <int Q, bool ADD>
FA_INLINE void filter_cols(const float* FA_RESTRICT b, int stride, int n, int r, const float* FA_RESTRICT taps,
                           float* FA_RESTRICT dst) {
  for (int x = 0; x < n; x += 2 * VL) {
    vf acc[Q][2];
    for (int q = 0; q < Q; ++q)
      for (int k = 0; k < 2; ++k)
        acc[q][k] = ADD ? vf::load(dst + q * stride + x + k * VL) : vf(0.0f);
    for (int i = 0; i < 2 * r + Q; ++i) {
      const vf u = vf::load(b + i * stride + x), v = vf::load(b + i * stride + x + VL);
      for (int q = 0; q < Q; ++q) {
        const int j = i - q;
        if (j < 0 || j > 2 * r) continue;
        const vf t(taps[j]);
        acc[q][0] = fmadd(t, u, acc[q][0]);
        acc[q][1] = fmadd(t, v, acc[q][1]);
      }
    }
    for (int q = 0; q < Q; ++q)
      for (int k = 0; k < 2; ++k) acc[q][k].store(dst + q * stride + x + k * VL);
  }
}

FA_INLINE int border(int i, int n, bool reflect) {
  if (reflect) {
    i = i < 0 ? -i : i;
    i = i >= n ? 2 * (n - 1) - i : i;
  }
  return std::min(std::max(i, 0), n - 1);   // the clamp also covers taps that are zero
}

struct Scratch { };

// front(r, g, b, plane[3], n): decoded rows of one image to its three planes
// (the last two arguments: where, and how many values).
// error(o1, o2, n, sum): one row of both images' outputs, folded into sum.
template <typename T, class Front, class Error>
void tile(const T* px, const T* py, int64_t sc, int64_t sh, int H, int W, int x0, int y0, int rows,
          const Plan& P, float inv_range, const SrgbTable& tab, const Front& front, const Error& error,
          VSum& sum) {
  const int R = P.R, w = std::min(TW, W - x0);
  const int n = (w + 2 * VL - 1) / (2 * VL) * (2 * VL);     // filtered width
  const int stride = TW + 2 * VL;                           // off the 4 KiB aliases
  const int pw = TW + 2 * R + 2 * VL;                       // staged width
  const size_t plane_sz = static_cast<size_t>(S) * pw, buf_sz = static_cast<size_t>(2 * R + S) * stride;
  float* mem = thread_scratch<Scratch, float>(2 * 3 * plane_sz + 2 * P.ncomp * buf_sz +
                                              2 * P.nout * static_cast<size_t>(S) * stride + 3 * pw);
  float* const planes = mem;
  float* const bufs = planes + 6 * plane_sz;
  float* const outs = bufs + 2 * P.ncomp * buf_sz;
  float* const rgb = outs + 2 * P.nout * static_cast<size_t>(S) * stride;
  const int gx0 = std::max(0, x0 - R), gx1 = std::min(W, x0 + w + R);   // what exists of the row
  const int lead = gx0 - (x0 - R), have = gx1 - gx0, want = n + 2 * R;

  // rows gy .. gy + nr of both images through the row filters, to buffer row `at`
  const auto rows_in = [&](int gy, int nr, int at) {
    for (int im = 0; im < 2; ++im) {
      const T* src = im ? py : px;
      float* pl = planes + im * 3 * plane_sz;
      for (int i = 0; i < nr; ++i) {
        const int64_t o = border(gy + i, H, P.reflect) * sh + gx0;
        for (int c = 0; c < 3; ++c) {
          float* d = rgb + c * pw;
          decode_row(src + o + c * sc, have, inv_range, tab, d + lead);
          for (int k = 0; k < lead; ++k)
            d[k] = d[lead + border(x0 - R + k, W, P.reflect) - gx0];
          for (int k = lead + have; k < want; ++k) {
            const int g = x0 - R + k;       // zeros past what the last pixel's filter reaches
            d[k] = g < x0 + w + R ? d[lead + std::max(border(g, W, P.reflect) - gx0, 0)] : 0.0f;
          }
        }
        float* const to[3] = {pl + i * pw, pl + plane_sz + i * pw, pl + 2 * plane_sz + i * pw};
        front(rgb, rgb + pw, rgb + 2 * pw, to, want);
      }
      for (int g = 0; g < P.ngroup; ++g) {
        const RowGroup& G = P.group[g];
        const int k = G.sym + (G.odd ? 1 : 0);
        const float* taps[4];
        for (int c = 0; c < k; ++c) taps[c] = P.rt(G.comp[c]);
        for (int i = 0; i < nr; ++i) {
          const float* s = pl + G.src * plane_sz + i * pw + R;
          float* d[4];
          for (int c = 0; c < k; ++c)
            d[c] = bufs + (im * P.ncomp + G.comp[c]) * buf_sz + static_cast<size_t>(at + i) * stride;
          if (G.odd) filter_row<3, true>(s, n, G.r, taps, d);
          else if (G.sym == 2) filter_row<2, false>(s, n, G.r, taps, d);
          else filter_row<1, false>(s, n, G.r, taps, d);
        }
      }
    }
  };

  for (int i = 0; i < 2 * R; i += S) rows_in(y0 - R + i, std::min(S, 2 * R - i), i);
  for (int top = 0; top < rows; top += S) {
    const int nr = std::min(S, rows - top);
    rows_in(y0 + top + R, nr, 2 * R);
    for (int im = 0; im < 2; ++im) {
      for (int f = 0; f < P.ncol; ++f) {
        const ColFilter& F = P.col[f];
        const float* b = bufs + (im * P.ncomp + F.comp) * buf_sz + static_cast<size_t>(R - F.r) * stride;
        const float* t = P.ct(f) + (R - F.r);
        float* d = outs + (im * P.nout + F.out) * static_cast<size_t>(S) * stride;
        int q = 0;
        for (; q + 4 <= nr; q += 4) {
          if (F.add) filter_cols<4, true>(b + q * stride, stride, n, F.r, t, d + q * stride);
          else filter_cols<4, false>(b + q * stride, stride, n, F.r, t, d + q * stride);
        }
        for (; q < nr; ++q) {
          if (F.add) filter_cols<1, true>(b + q * stride, stride, n, F.r, t, d + q * stride);
          else filter_cols<1, false>(b + q * stride, stride, n, F.r, t, d + q * stride);
        }
      }
      if (top + S < rows) {        // keep the rows the next step still reaches
        for (int c = 0; c < P.ncomp; ++c) {
          float* b = bufs + (im * P.ncomp + c) * buf_sz;
          const int from = R - P.rad[c];
          for (int i = from; i < 2 * R; ++i)
            std::memcpy(b + i * stride, b + (i + S) * stride, sizeof(float) * n);
        }
      }
    }
    for (int q = 0; q < nr; ++q) {
      const float *o1[MAX_OUT], *o2[MAX_OUT];
      for (int o = 0; o < P.nout; ++o) {
        o1[o] = outs + (o * static_cast<size_t>(S) + q) * stride;
        o2[o] = o1[o] + P.nout * static_cast<size_t>(S) * stride;
      }
      error(o1, o2, w, sum);
    }
  }
}

// out: N per-image means, then their mean.
template <class Front, class Error>
int run(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn, int64_t sc, int64_t sh,
        double inv_range, const Plan& P, const Front& front, const Error& error, double* out) {
  const SrgbTable tab(inv_range);
  const int tx = (W + TW - 1) / TW, ty = (H + BAND - 1) / BAND;
  const int64_t per = static_cast<int64_t>(tx) * ty;
  Buf<double> sums(static_cast<size_t>(N * per));
  const int rc = parallel_for(N * per, [&](int64_t t) {
    const int64_t off = (t / per) * sn;
    const int i = static_cast<int>(t % per), y0 = i / tx * BAND;
    VSum acc;
    FA_IQA_DISPATCH(dtype, {
      tile(static_cast<const scalar_t*>(x) + off, static_cast<const scalar_t*>(y) + off, sc, sh, H, W,
           i % tx * TW, y0, std::min(BAND, H - y0), P, static_cast<float>(inv_range), tab, front, error,
           acc);
    })
    sums[t] = acc.sum();
    return FA_OK;
  });
  if (rc != FA_OK) return rc;
  double total = 0.0;
  for (int n = 0; n < N; ++n) {
    double s = 0.0;
    for (int64_t i = 0; i < per; ++i) s += sums[n * per + i];
    out[n] = s / (static_cast<double>(H) * W);
    total += out[n];
  }
  out[N] = total / N;
  return FA_OK;
}

}  // namespace sep
}  // namespace iqa
}  // namespace fa

#endif
