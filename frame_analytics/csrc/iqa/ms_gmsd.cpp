// MS-GMSD on the CPU: bands of rows per plane, one pass per scale.
//
// Each band keeps three pooled rows of either image and slides the Prewitt
// window over them, writing the next level as the rows go by. The first level
// is pooled straight from the input, so nothing larger than the second level
// (a sixteenth of the input's pixels) is stored. As on CUDA, the deviation is
// accumulated on d = 1 - GMS, exactly 0 for identical images.

#include "iqa_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int BAND = 32;   // rows; even, so a band owns whole rows of the next level

FA_INLINE vf grad_mag(const float* const* r, int c, vf eps) {
  const vf third(1.0f / 3.0f);
  const vf a0 = vf::load(r[0] + c), a1 = vf::load(r[0] + c + 1), a2 = vf::load(r[0] + c + 2);
  const vf b0 = vf::load(r[1] + c), b2 = vf::load(r[1] + c + 2);
  const vf c0 = vf::load(r[2] + c), c1 = vf::load(r[2] + c + 1), c2 = vf::load(r[2] + c + 2);
  const vf dx = ((a0 - a2) + (b0 - b2) + (c0 - c2)) * third;
  const vf dy = ((a0 - c0) + (a1 - c1) + (a2 - c2)) * third;
  return vsqrt(fmadd(dx, dx, fmadd(dy, dy, eps)));
}

struct Row { };

// one band of one plane; rows of the level are y0..y1, plus two of halo
template <typename T>
void band(const T* px, const T* py, int64_t stride, bool down, int H, int W, int y0, int y1,
          float Tc, float eps, float* nx, float* ny, double* sums) {
  const int pad = W + 2 * VL;                         // vector reads run past the row's end
  float* ring = thread_scratch<Row, float>(static_cast<size_t>(6) * pad);
  const auto fetch = [&](const T* p, int y, float* out) {
    if (down) pool2_row(p + 2 * y * stride, p + (2 * y + 1) * stride, W, out);
    else load_row(p + y * stride, W, 1.0f, out);
  };
  VSum s1, s2;
  const int last = std::min(y1 + 2, H);
  for (int y = y0; y < last; ++y) {
    float* rx = ring + (y % 3) * pad;
    float* ry = ring + (3 + y % 3) * pad;
    fetch(px, y, rx);
    fetch(py, y, ry);
    if (nx && (y & 1) && y < y1) {
      const int Wn = W / 2;
      pool2_row(ring + ((y - 1) % 3) * pad, rx, Wn, nx + static_cast<int64_t>(y / 2) * Wn);
      pool2_row(ring + (3 + (y - 1) % 3) * pad, ry, Wn, ny + static_cast<int64_t>(y / 2) * Wn);
    }
    if (y < y0 + 2) continue;
    const float* a[3] = {ring + ((y - 2) % 3) * pad, ring + ((y - 1) % 3) * pad, rx};
    const float* b[3] = {ring + (3 + (y - 2) % 3) * pad, ring + (3 + (y - 1) % 3) * pad, ry};
    const int n = W - 2;
    for (int c = 0; c < n; c += VL) {
      const vf g1 = grad_mag(a, c, vf(eps)), g2 = grad_mag(b, c, vf(eps));
      const vf df = g1 - g2;
      vf d = df * df / (g1 * g1 + g2 * g2 + vf(Tc));
      if (c + VL > n) d = mask_and(first_n(n - c), d);
      s1.add(d);
      s2.add(d * d);
    }
  }
  sums[0] = s1.sum();
  sums[1] = s2.sum();
}

int run(const void* x, const void* y, int dtype, int N, int C, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, float Tc, float eps, int down, int m, const double* weights, double* out) {
  const int planes = N * C;
  Buf<float> level[2];
  Buf<double> sums;
  int h = down ? H / 2 : H, w = down ? W / 2 : W;
  for (int i = 0; i < N; ++i) out[i] = 0.0;

  for (int i = 0; i < m; ++i) {
    if (h < 3 || w < 3) return FA_E_SHAPE;
    const int bands = (h + BAND - 1) / BAND;
    const int64_t tasks = static_cast<int64_t>(planes) * bands;
    const int64_t next = static_cast<int64_t>(h / 2) * (w / 2);
    sums.resize(2 * tasks);
    float* nxt = nullptr;
    if (i + 1 < m) {
      level[(i + 1) & 1].resize(2 * planes * next);
      nxt = level[(i + 1) & 1].data();
    }
    const float* cur = level[i & 1].data();
    const int64_t cur_sz = static_cast<int64_t>(h) * w;
    const auto task = [&](int64_t t) {
      const int p = static_cast<int>(t / bands), b = static_cast<int>(t % bands);
      const int y0 = b * BAND, y1 = std::min(h, y0 + BAND);
      float* nx = nxt ? nxt + p * next : nullptr;
      float* ny = nxt ? nxt + (planes + p) * next : nullptr;
      if (i == 0) {
        const int64_t off = (p / C) * sn + (p % C) * sc;
        FA_IQA_DISPATCH(dtype, {
          band(static_cast<const scalar_t*>(x) + off, static_cast<const scalar_t*>(y) + off, sh,
               down != 0, h, w, y0, y1, Tc, eps, nx, ny, &sums[2 * t]);
        })
      } else {
        band(cur + p * cur_sz, cur + (planes + p) * cur_sz, w, false, h, w, y0, y1, Tc, eps, nx, ny,
             &sums[2 * t]);
      }
      return FA_OK;
    };
    const int rc = parallel_for(tasks, task);
    if (rc != FA_OK) return rc;
    for (int n = 0; n < N; ++n) {
      double a = 0.0, b = 0.0;
      for (int64_t t = static_cast<int64_t>(n) * C * bands, e = t + C * bands; t < e; ++t) {
        a += sums[2 * t];
        b += sums[2 * t + 1];
      }
      const double cnt = static_cast<double>(C) * (h - 2) * (w - 2);
      const double mean = a / cnt;
      out[n] += weights[i] * std::max(b / cnt - mean * mean, 0.0);
    }
    h /= 2;
    w /= 2;
  }
  for (int n = 0; n < N; ++n) out[n] = std::sqrt(out[n]);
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
  if (N < 1 || C < 1 || m < 1) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, C, H, W, sn, sc, sh, (float)Tc, (float)eps, down,
                                 m, weights, out);)
}

}  // extern "C"
