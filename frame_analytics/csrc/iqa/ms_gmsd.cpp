// MS-GMSD on the CPU: every scale of a band of rows in one task.
//
// A task owns some rows of the first scale and, through them, rows of every
// coarser one. A scale keeps its last four rows of either image; one that is
// missing is pooled from the scale below, or the input, on demand. The Prewitt
// window looks two rows ahead, so a band pools a few rows that the next one
// pools again; in exchange there is a single parallel section and nothing is
// stored but those rows. As on CUDA, the deviation is accumulated on
// d = 1 - GMS, exactly 0 for identical images.

#include "pyramid_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_SCALES = 16;
constexpr int ROWS = 4;            // rows a scale keeps
constexpr int PAD = 2 * VL;        // vectors read past a row's end

struct Params {
  bool down;
  int m;
  int h[MAX_SCALES], w[MAX_SCALES];
  float T, eps;
};

struct Rows { };                   // thread_scratch tag

template <typename T>
struct Band {
  const Params& p;
  const T* src[2];
  int64_t stride;
  float *ring[MAX_SCALES], *line;  // ring: [ROWS][2][width]
  int pitch[MAX_SCALES];
  int tag[MAX_SCALES][ROWS];
  RunSum s1[MAX_SCALES], s2[MAX_SCALES];

  Band(const Params& q, const T* x, const T* y, int64_t sh) : p(q), stride(sh) {
    src[0] = x;
    src[1] = y;
    size_t n = 0;
    for (int s = 0; s < p.m; ++s) {
      pitch[s] = (p.w[s] + PAD + VL - 1) / VL * VL;
      n += static_cast<size_t>(2 * ROWS) * pitch[s];
    }
    float* b = thread_scratch<Rows, float>(n + static_cast<size_t>(4) * pitch[0]);
    line = b;
    b += static_cast<size_t>(4) * pitch[0];
    for (int s = 0; s < p.m; ++s) {
      ring[s] = b;
      b += static_cast<size_t>(2 * ROWS) * pitch[s];
      for (int i = 0; i < ROWS; ++i) tag[s][i] = -1;
    }
  }
  float* row(int s, int y, int im) {
    return ring[s] + static_cast<size_t>(2 * (y % ROWS) + im) * pitch[s];
  }
  // make row y of scale s resident, both images
  void need(int s, int y) {
    int& t = tag[s][y % ROWS];
    if (t == y) return;
    t = y;
    if (s) {
      need(s - 1, 2 * y);
      need(s - 1, 2 * y + 1);
    }
    for (int im = 0; im < 2; ++im) {
      float* o = row(s, y, im);
      if (s) pool2_row<float>(row(s - 1, 2 * y, im), row(s - 1, 2 * y + 1, im), p.w[s], o);
      else if (p.down) pool2_row<T>(src[im] + 2 * y * stride, src[im] + (2 * y + 1) * stride, p.w[0], o);
      else load_row(src[im] + y * stride, p.w[0], 1.0f, o);
    }
  }
  // the Prewitt windows whose first row is y
  void score(int s, int y) {
    for (int j = 0; j < 3; ++j) need(s, y + j);
    const int n = p.w[s] - 2;
    float *sum[2], *dif[2];                  // over the window's rows: sum, first - last
    for (int im = 0; im < 2; ++im) {
      sum[im] = line + static_cast<size_t>(2 * im) * pitch[0];
      dif[im] = sum[im] + pitch[0];
      const float *a = row(s, y, im), *b = row(s, y + 1, im), *c = row(s, y + 2, im);
      for (int i = 0; i < n + 2; i += VL) {
        const vf u = vf::load(a + i), v = vf::load(c + i);
        (u + vf::load(b + i) + v).store(sum[im] + i);
        (u - v).store(dif[im] + i);
      }
    }
    const vf T9(9.0f * p.T), e9(9.0f * p.eps);   // the taps are 1/3: (3 g)^2
    const auto grad2 = [&](int im, int i) {
      const vf dx = vf::load(sum[im] + i) - vf::load(sum[im] + i + 2);
      const vf dy = vf::load(dif[im] + i) + vf::load(dif[im] + i + 1) + vf::load(dif[im] + i + 2);
      return fmadd(dx, dx, fmadd(dy, dy, e9));
    };
    for (int i = 0; i < n; i += VL) {
      const vf a = grad2(0, i), b = grad2(1, i);
      const vf df = vsqrt(a) - vsqrt(b);
      vf d = df * df / (a + b + T9);
      if (i + VL > n) d = mask_and(first_n(n - i), d);
      s1[s].add(d);
      s2[s].add(d * d);
    }
  }
  // Rows m0 .. m1 - 1 of the first scale; row y of scale s goes with row
  // y << s, but waits until the rows it looks at have been pooled anyway.
  void run(int m0, int m1, double* sums) {
    int next[MAX_SCALES], end[MAX_SCALES];
    for (int s = 0; s < p.m; ++s) {
      const int64_t up = (int64_t(1) << s) - 1;
      next[s] = static_cast<int>((m0 + up) >> s);
      end[s] = std::min(static_cast<int>((m1 + up) >> s), p.h[s] - 2);
    }
    while (next[0] < end[0]) {
      score(0, next[0]++);
      for (int s = 1; s < p.m && next[s] < end[s] && 2 * next[s] + 3 < next[s - 1]; ++s) score(s, next[s]++);
    }
    for (int s = 1; s < p.m; ++s)
      while (next[s] < end[s]) score(s, next[s]++);
    for (int s = 0; s < p.m; ++s) {
      sums[2 * s] = s1[s].sum();
      sums[2 * s + 1] = s2[s].sum();
    }
  }
};

int run(const void* x, const void* y, int dtype, int N, int C, int64_t sn, int64_t sc, int64_t sh,
        const Params& p, const double* weights, double* out) {
  const int64_t planes = static_cast<int64_t>(N) * C;
  const int step = std::max(band_rows(planes, p.h[0], 2 << std::min(p.m - 1, 3), 64), 1);
  const int nb = (p.h[0] + step - 1) / step, per = 2 * p.m;
  Buf<double> sums(static_cast<size_t>(planes * nb * per));
  const auto task = [&](int64_t t) {
    const int64_t pl = t / nb, off = (pl / C) * sn + (pl % C) * sc;
    const int m0 = static_cast<int>(t % nb) * step, m1 = std::min(p.h[0], m0 + step);
    FA_IQA_DISPATCH(dtype, {
      Band<scalar_t>(p, static_cast<const scalar_t*>(x) + off, static_cast<const scalar_t*>(y) + off,
                     sh).run(m0, m1, sums.data() + t * per);
    })
    return FA_OK;
  };
  const int rc = parallel_for(planes * nb, task);
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    const double* q = sums.data() + static_cast<int64_t>(n) * C * nb * per;
    double acc = 0.0;
    for (int s = 0; s < p.m; ++s) {
      const double cnt = static_cast<double>(C) * (p.h[s] - 2) * (p.w[s] - 2);
      double a = 0.0, b = 0.0;
      for (int64_t t = 0; t < static_cast<int64_t>(C) * nb; ++t) {
        a += q[t * per + 2 * s];
        b += q[t * per + 2 * s + 1];
      }
      const double mean = a / cnt;
      // a single sample has no deviation, whatever its square rounds to
      acc += weights[s] * (cnt > 1.0 ? std::max(b / cnt - mean * mean, 0.0) : a - a);
    }
    out[n] = std::sqrt(acc);
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// weights: m doubles summing to 1. out: N doubles.
FA_API int fa_iqa_cpu_ms_gmsd(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                              int64_t sn, int64_t sc, int64_t sh, double Tc, double eps, int down,
                              int m, const double* weights, double* out) {
  if (!x || !y || !weights || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || m < 1 || m > fa::iqa::MAX_SCALES) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  fa::iqa::Params p{};
  p.down = down != 0;
  p.m = m;
  p.T = static_cast<float>(Tc);
  p.eps = static_cast<float>(eps);
  for (int s = 0, h = down ? H / 2 : H, w = down ? W / 2 : W; s < m; ++s, h /= 2, w /= 2) {
    if (h < 3 || w < 3) return FA_E_SHAPE;
    p.h[s] = h;
    p.w[s] = w;
  }
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, C, sn, sc, sh, p, weights, out);)
}

}  // extern "C"
