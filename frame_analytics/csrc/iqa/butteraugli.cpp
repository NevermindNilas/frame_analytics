// Butteraugli on the CPU: one pass over tiles, no image-sized buffer at all.
//
// A tile streams its rows (and the margin the blurs need, 37 pixels in all)
// through the whole model. Every stage keeps just the rows the next one looks
// back at, in rings that together stay in the L2 cache; each lags its input by
// its radius:
//
//   row r       linear light, cone mixes
//   r - 2       local adaptation, XYB; blurred along the row (33 taps)
//   r - 18      minus the low band; 15 taps along the row
//   r - 25      split at the middle band; 7 taps along the row
//   r - 28      the two upper bands, activity; 13 taps along the row
//   r - 32      line filter
//   r - 34      blurred activity
//   r - 37      masking, the map
//
// A task scores its tile at half size first, then at full size.
//
// Only the difference of the images' B is ever needed: everything done to it is
// linear up to the comparison.

#include <vector>

#include "percept_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int R_LF = 16, R_HF = 7, R_UHF = 3, R_MASK = 6;
constexpr int PAD = 48;                 // buffer columns left and right of a tile
constexpr int LAG = 37;                 // of the output behind the input

// Half of a truncated Gaussian, centre first, and the mass that is lost with
// 0, 1, .. taps outside the image: these blurs renormalise at the border.
struct Blur {
  int r = 0;
  float w[R_LF + 1];
  double miss[R_LF + 2];
  void init(int radius, double sigma) {
    r = radius;
    double k[R_LF + 1], sum = 0.0, lost = 0.0;
    for (int i = 0; i <= r; ++i) {
      k[i] = std::exp(-i * i / (2.0 * sigma * sigma));
      sum += i ? 2.0 * k[i] : k[i];
    }
    for (int i = 0; i <= r; ++i) {
      w[i] = static_cast<float>(k[i] / sum);
      miss[i] = lost;
      lost += k[r - i] / sum;
    }
    miss[r + 1] = lost;
  }
  float gain(int i, int n) const {
    const int a = std::min(std::max(r - i, 0), r + 1), b = std::min(std::max(i + r - (n - 1), 0), r + 1);
    return static_cast<float>(1.0 / (1.0 - miss[a] - miss[b]));
  }
};

struct Malta {
  float w0, w1, n1;
  void init(double w, double norm1, double up, double down, double mulli) {
    const double k = mulli / (3.75 * 2.0 + 1.0) * norm1;
    w0 = static_cast<float>(k * std::sqrt(0.5 * w * up));
    w1 = static_cast<float>(k * std::sqrt(0.33 * w * down));
    n1 = static_cast<float>(norm1);
  }
};

struct Rect { int x0, x1, y0, y1; };

struct Grid {                 // tiles; the borders between them are even
  int h, w, nx, ny;
  static int cut(int i, int n, int size) {
    return i >= n ? size : static_cast<int>(static_cast<int64_t>(size) * i / n) & ~15;
  }
  Rect tile(int64_t t) const {
    const int i = static_cast<int>(t % nx), j = static_cast<int>(t / nx);
    return {cut(i, nx, w), cut(i + 1, nx, w), cut(j, ny, h), cut(j + 1, ny, h)};
  }
};

struct Job {
  int H, W;                   // the image
  int64_t sc, sh;
  float scale;
  bool linear;
  const float* lut;
  float mix[3][3], bias[3], w5[3];
  Blur lf, hf, uhf, mask;
  float wdc[3], wmf[3], l2[2][2], xmul, pw;
  Malta mal[6];               // uhf x, uhf y, hf x, hf y, mf x, mf y
};

constexpr float C_BY = 0.362267051518f;      // of Y in the low band's B

// The last n rows of a set of planes.
struct Ring {
  float* d = nullptr;
  int n = 0, planes = 0;
  int64_t s = 0;
  float* at(int p, int y) const { return d + (static_cast<int64_t>((y + 1024 * n) % n) * planes + p) * s; }
};

struct Scratch { };
struct HalfMap { };

// natural log for x > 0 and normal, ~1 ulp, no division (Cephes' logf)
FA_INLINE vf vlog_mul(vf x) {
  const vi off(0x3f3504f3);
  const vi ix = as_int(x) - off;
  const vf e = to_float(sar<23>(ix));
  const vf f = as_float((ix & vi(0x007fffff)) + off) - vf(1.0f);
  const vf z = f * f;
  vf p = fmadd(vf(7.0376836292e-2f), f, vf(-1.1514610310e-1f));
  p = fmadd(p, f, vf(1.1676998740e-1f));
  p = fmadd(p, f, vf(-1.2420140846e-1f));
  p = fmadd(p, f, vf(1.4249322787e-1f));
  p = fmadd(p, f, vf(-1.6668057665e-1f));
  p = fmadd(p, f, vf(2.0000714765e-1f));
  p = fmadd(p, f, vf(-2.4999993993e-1f));
  p = fmadd(p, f, vf(3.3333331174e-1f));
  vf y = fnmadd(e, vf(2.12194440e-4f), p * f * z);
  y = fnmadd(vf(0.5f), z, y);
  return fmadd(e, vf(0.693359375f), f + y);
}

template <int R>
FA_INLINE void blur_row(const float* FA_RESTRICT p, const float* w, int a, int b, float* FA_RESTRICT o) {
  for (int i = a; i < b; i += VL) {
    vf t = vf(w[0]) * vf::load(p + i);
    for (int k = 1; k <= R; ++k) t = fmadd(vf(w[k]), vf::load(p + i - k) + vf::load(p + i + k), t);
    t.store(o + i);
  }
}
template <int R>
FA_INLINE vf blur_col(const float* const* r, int i, const float* w) {
  vf t = vf(w[0]) * vf::load(r[R] + i);
  for (int k = 1; k <= R; ++k) t = fmadd(vf(w[k]), vf::load(r[R - k] + i) + vf::load(r[R + k] + i), t);
  return t;
}

FA_INLINE vf remove0(vf x, float w) { return vmax(x - vf(w), vf(0.0f)) + vmin(x + vf(w), vf(0.0f)); }
FA_INLINE vf amplify0(vf x, float w) { return x + vclamp(x, -w, w); }
FA_INLINE vf soft_clamp(vf x, float m) {
  const vf c = vclamp(x, -m, m);
  return fmadd(x - c, vf(0.724216145665f), c);
}
// v with its sign flipped where s has its sign bit set
FA_INLINE vf flip(vf v, vf s) { return as_float(as_int(v) + as_int(mask_and(vf(-0.0f), s))); }
// see butteraugli.py (_half_open, _malta_diff); both sides are odd in r0
FA_INLINE vf half_open(vf r0, vf r1, float lo, float hi) {
  const vf a = vabs(r0), t = flip(r1, r0);
  return flip(vmax(vf(lo) * a - t, vf(0.0f)) - vmax(t - vf(hi) * a, vf(0.0f)), r0);
}
FA_INLINE vf malta_diff(vf r0, vf r1, const Malta& m) {
  const vf den = fmadd(vf(0.5f), vabs(r0) + vabs(r1), vf(m.n1));
  return fmadd(vf(m.w0), r0 - r1, vf(m.w1) * half_open(r0, r1, 0.55f, 1.05f)) / den;
}
FA_INLINE vf l2_asym(vf r0, vf r1, const float* w) {
  const vf d = r0 - r1, v = half_open(r0, r1, 0.4f, 1.0f);
  return fmadd(vf(w[0]), d * d, vf(w[1]) * (v * v));
}

// Sum over the lines through a pixel of (sum along the line)^2, r[4] being its
// row. Lines are symmetric about the pixel, so they are built from pairs of
// opposite samples; pairs and partial sums that several lines share are added
// once.
struct Lines {
  const float* const* r;
  int i;
  vf t;
  // the samples dy rows and dx columns away, on both sides
  FA_INLINE vf operator()(int dy, int dx) const {
    return vf::load(r[4 + dy] + i + dx) + vf::load(r[4 - dy] + i - dx);
  }
  FA_INLINE void add(vf e) { t = fmadd(e, e, t); }
};
template <bool DENSE>
FA_INLINE vf malta(const float* const* r, int i) {
  Lines P{r, i, vf(0.0f)};
  const vf v = vf::load(r[4] + i);
  if (DENSE) {
    const vf h1 = v + P(0, 1), v1 = v + P(1, 0);
    // the four lines that count twice first
    P.add(v1 + (P(2, -1) + P(3, -1) + P(4, -1)));
    P.add(v1 + (P(2, 1) + P(3, 1) + P(4, 1)));
    P.add(h1 + (P(1, 2) + P(1, 3) + P(1, 4)));
    P.add(h1 + (P(-1, 2) + P(-1, 3) + P(-1, 4)));
    P.t = P.t + P.t;
    P.add(h1 + (P(0, 2) + P(0, 3) + P(0, 4)));
    P.add(v1 + (P(2, 0) + P(3, 0) + P(4, 0)));
    const vf a = v + P(1, 1), b = v + P(1, -1);
    P.add(a + (P(2, 2) + P(3, 3)));
    P.add(b + (P(2, -2) + P(3, -3)));
    P.add(a + (P(2, 1) + P(3, 2)));
    P.add(b + (P(2, -1) + P(3, -2)));
    P.add(a + (P(1, 2) + P(2, 3)));
    P.add(b + (P(1, -2) + P(2, -3)));
  } else {
    P.add(v + (P(0, 2) + P(0, 4)));
    P.add(v + (P(2, 0) + P(4, 0)));
    P.add(v + (P(2, 2) + P(3, 3)));
    P.add(v + (P(2, -2) + P(3, -3)));
    const vf a = v + P(2, -1), b = v + P(2, 1), e = v + P(1, 2), f = v + P(-1, 2);
    P.add(a + P(4, -1));
    P.add(a + P(3, -2));
    P.add(a + P(4, -2));
    P.add(b + P(4, 1));
    P.add(b + P(3, 2));
    P.add(b + P(4, 2));
    P.add(e + P(1, 4));
    P.add(e + P(2, 3));
    P.add(e + P(2, 4));
    P.add(f + P(-1, 4));
    P.add(f + P(2, -3));
    P.add(f + P(-2, 4));
  }
  return P.t;
}

// four samples, each twice
FA_INLINE vf twice(const float* p) {
#if defined(FA_AVX2)
  return _mm256_permutevar8x32_ps(_mm256_castps128_ps256(_mm_loadu_ps(p)),
                                  _mm256_setr_epi32(0, 0, 1, 1, 2, 2, 3, 3));
#else
  const float t[VL] = {p[0], p[0], p[1], p[1], p[2], p[2], p[3], p[3]};
  return vf::load(t);
#endif
}

struct Out {
  float* map = nullptr;       // of this tile, rows `stride` apart
  int64_t stride = 0;
  double sum[3] = {0.0, 0.0, 0.0};    // without a map: the sums, or the maximum in sum[0]
};

// One tile of one scale. half: the tile's half-size map, for the full scale.
template <typename T>
void tile(const Job& J, bool halved, const Rect& q, const T* const* src, const float* half,
          int64_t half_stride, Out& out) {
  const int H = halved ? (J.H + 1) / 2 : J.H, W = halved ? (J.W + 1) / 2 : J.W;
  const int x0 = q.x0, x1 = q.x1, y0 = q.y0, y1 = q.y1;
  const int64_t S = (x1 - x0 + 2 * PAD + VL - 1) / VL * VL + VL;

  // rings, each as long as its readers look back
  Ring lin, xyb, bl, rest, bm, up, bu, mu, mm, ba, act, sum;
  Ring* const all[] = {&lin, &xyb, &bl, &rest, &bm, &up, &bu, &mu, &mm, &ba, &act, &sum};
  const int dims[][2] = {{6, 5}, {5, 17}, {5, 33}, {4, 8}, {5, 15}, {4, 4},
                         {4, 7}, {4, 9}, {2, 12}, {2, 13}, {1, 7}, {2, 20}};
  constexpr int NTMP = 20;
  int rows = NTMP + 6;
  for (const auto& d : dims) rows += d[0] * d[1];
  // (the two input rows behind a half-size one are twice as long)
  float* mem = thread_scratch<Scratch, float>(static_cast<size_t>(rows + 12) * S);
  float* const zero = mem;
  std::memset(zero, 0, sizeof(float) * S);
  float* const inf = mem + S;
  std::fill(inf, inf + S, INFINITY);
  float* const g_lf = mem + 2 * S;               // column gains
  float *const g_hf = g_lf + S, *const g_uhf = g_hf + S, *const g_mask = g_uhf + S;
  float* const tmp = g_mask + S;
  const auto TMP = [&](int i) { return tmp + i * S; };
  float* const line = tmp + NTMP * S;            // 6 double rows
  float* next = line + 12 * S;
  for (size_t i = 0; i < sizeof(all) / sizeof(all[0]); ++i) {
    all[i]->d = next;
    all[i]->planes = dims[i][0];
    all[i]->n = dims[i][1];
    all[i]->s = S;
    next += static_cast<int64_t>(dims[i][0]) * dims[i][1] * S;
  }
  // rows outside the image are zero
  const auto look = [&](const Ring& r, int p, int y, int radius, const float** v) {
    for (int k = -radius; k <= radius; ++k) v[k + radius] = y + k < 0 || y + k >= H ? zero : r.at(p, y + k);
  };
  // buffer columns [lo, hi) within e of the tile and inside the image
  const auto lo = [&](int e) { return std::max(0, x0 - e) - x0 + PAD; };
  const auto hi = [&](int e) { return std::min(W, x1 + e) - x0 + PAD; };
  const int im0 = PAD - x0, im1 = W - x0 + PAD;  // the image's first and end column
  // v outside the image, as far as a blur can see
  const auto fence = [&](float* r, int reach, float v) {
    if (im0 >= 0)
      for (int i = std::max(0, im0 - reach); i < im0; ++i) r[i] = v;
    if (im1 < S)
      for (int i = im1, e = std::min<int64_t>(S, im1 + reach + VL); i < e; ++i) r[i] = v;
  };
  for (int i = 0; i < S; ++i) {
    const int x = std::min(std::max(i - PAD + x0, 0), W - 1);
    g_lf[i] = J.lf.gain(x, W);
    g_hf[i] = J.hf.gain(x, W);
    g_uhf[i] = J.uhf.gain(x, W);
    g_mask[i] = J.mask.gain(x, W);
  }

  VSum total[2];
  vf top(0.0f), fine = vf(0.0f) <= vf(0.0f);
  const float* v[2 * R_LF + 1];
  const auto in = [&](int y, int e) { return y >= std::max(0, y0 - e) && y < std::min(H, y1 + e); };
  constexpr float inv_s = (float)(1.0 / (17.83 * 0.79079917404));

  for (int r = std::max(y0 - LAG, -2), re = std::min(y1 + LAG, H + LAG); r < re; ++r) {
    int y = r;
    // ---- linear light, cone mixes; mirrored at the border, edge pixel repeated
    if (y < H + 2) {
      const int a = lo(37), b = hi(37), n = b - a, xa = a - PAD + x0;
      const int my = std::max(0, std::min(H - 1, y < 0 ? -1 - y : y >= H ? 2 * H - 1 - y : y));
      for (int img = 0; img < 2; ++img) {
        const float* c[3];
        for (int k = 0; k < 3; ++k) {
          float* o = line + 2 * k * S;
          c[k] = o;
          const T* p = src[img] + k * J.sc;
          if (!halved) {
            linear_row(p + my * J.sh + xa, n, J.scale, J.lut, J.linear, o);
          } else {
            // 2x2 means, an odd last row or column of the image repeated
            float* q = line + (6 + 2 * (k & 1)) * S;
            const int m = std::min(J.W, 2 * (xa + n)) - 2 * xa;
            const int64_t dy = 2 * my + 1 < J.H ? J.sh : 0;
            linear_row(p + 2 * my * J.sh + 2 * xa, m, J.scale, J.lut, J.linear, o);
            linear_row(p + 2 * my * J.sh + dy + 2 * xa, m, J.scale, J.lut, J.linear, q);
            const float last = 0.5f * (o[m - 1] + q[m - 1]);
            float* h = TMP(k);
            pool2_row<float>(o, q, m / 2, h);
            if (m & 1) h[m / 2] = last;
            c[k] = h;
          }
        }
        for (int k = 0; k < 3; ++k) {
          float* o = lin.at(img * 3 + k, y);
          const vf m0(J.mix[k][0]), m1(J.mix[k][1]), m2(J.mix[k][2]);
          for (int i = 0; i < n; i += VL)
            fmadd(m0, vf::load(c[0] + i), fmadd(m1, vf::load(c[1] + i), m2 * vf::load(c[2] + i))).store(o + a + i);
          if (a == im0) {
            o[a - 1] = o[a];
            o[a - 2] = o[a + 1];
          }
          if (b == im1) {
            o[b] = o[b - 1];
            o[b + 1] = o[b - 2];
          }
        }
      }
    }
    // ---- adaptation and XYB
    y = r - 2;
    if (in(y, 35)) {
      const int a = lo(35), b = hi(35);
      for (int img = 0; img < 2; ++img) {
        for (int k = 0; k < 3; ++k) {
          const float* q[5];
          for (int j = 0; j < 5; ++j) q[j] = lin.at(img * 3 + k, y - 2 + j);
          float *t = TMP(0), *o = TMP(1 + k);
          const vf w0(J.w5[0]), w1(J.w5[1]), w2(J.w5[2]), bias(J.bias[k]);
          for (int i = a - 2; i < b + 2; i += VL)
            fmadd(w2, vf::load(q[0] + i) + vf::load(q[4] + i),
                  fmadd(w1, vf::load(q[1] + i) + vf::load(q[3] + i), w0 * vf::load(q[2] + i))).store(t + i);
          for (int i = a; i < b; i += VL) {
            const vf m = fmadd(w2, vf::load(t + i - 2) + vf::load(t + i + 2),
                               fmadd(w1, vf::load(t + i - 1) + vf::load(t + i + 1), w0 * vf::load(t + i)));
            const vf pre = vmax(m, vf(0.0f)) + bias;
            const vf g = fmadd(vf(19.245013259874995f), vlog_mul(pre + vf(9.9710635769299145f)),
                               vf(-23.16046239805755f));
            const vf sens = vmax(g / pre, vf(1e-4f));
            // (NaN is what vmax returns when its second argument is one)
            vmax(bias, (vf::load(q[2] + i) + bias) * sens).store(o + i);
          }
        }
        float *ox = xyb.at(2 * img, y), *oy = xyb.at(2 * img + 1, y), *ob = xyb.at(4, y);
        const float *c0 = TMP(1), *c1 = TMP(2), *c2 = TMP(3);
        for (int i = a; i < b; i += VL) {
          const vf p = vf::load(c0 + i), q = vf::load(c1 + i);
          (p - q).store(ox + i);
          (p + q).store(oy + i);
        }
        if (img == 0) std::memcpy(ob + a, c2 + a, sizeof(float) * (b - a));
        else
          for (int i = a; i < b; i += VL) (vf::load(ob + i) - vf::load(c2 + i)).store(ob + i);
      }
      for (int p = 0; p < 5; ++p) {
        float* o = xyb.at(p, y);
        fence(o, R_LF, 0.0f);
        const int e = p < 4 ? 19 : 7;
        blur_row<R_LF>(o, J.lf.w, lo(e), hi(e), bl.at(p, y));
      }
    }
    // ---- what the low band leaves
    y = r - 18;
    if (in(y, 19)) {
      const vf gy(J.lf.gain(y, H));
      const bool core = y >= y0 && y < y1;
      for (int p = 0; p < 5; ++p) {
        if (p == 4 && !in(y, 7)) break;
        const int e = p < 4 ? 19 : 7, a = lo(e), b = hi(e);
        look(bl, p, y, R_LF, v);
        const float* c = xyb.at(p, y);
        float *o = p < 4 ? rest.at(p, y) : TMP(0), *l = TMP(1 + p);
        for (int i = a; i < b; i += VL) {
          const vf low = blur_col<R_LF>(v, i, J.lf.w) * (gy * vf::load(g_lf + i));
          low.store(l + i);
          (vf::load(c + i) - low).store(o + i);
        }
        fence(o, R_HF, 0.0f);
        const int f = p < 4 ? 12 : 0;
        blur_row<R_HF>(o, J.hf.w, lo(f), hi(f), bm.at(p, y));
      }
      if (core) {
        const float *l0 = TMP(1), *l1 = TMP(2), *l2 = TMP(3), *l3 = TMP(4), *l4 = TMP(5);
        float* o = sum.at(1, y);
        for (int i = PAD, b = hi(0); i < b; i += VL) {
          const vf dx = vf::load(l0 + i) - vf::load(l2 + i), dy = vf::load(l1 + i) - vf::load(l3 + i);
          const vf db = fnmadd(vf(C_BY), dy, vf::load(l4 + i));
          fmadd(vf(J.wdc[0]), dx * dx, fmadd(vf(J.wdc[1]), dy * dy, vf(J.wdc[2]) * (db * db))).store(o + i);
        }
      }
    }
    // ---- the middle band and what is above it
    y = r - 25;
    if (in(y, 12)) {
      const vf gy(J.hf.gain(y, H));
      const int a = lo(12), b = hi(12);
      for (int p = 0; p < 4; ++p) {
        look(bm, p, y, R_HF, v);
        float* m = TMP(p);
        for (int i = a; i < b; i += VL) (blur_col<R_HF>(v, i, J.hf.w) * (gy * vf::load(g_hf + i))).store(m + i);
      }
      for (int img = 0; img < 2; ++img) {
        float *mx = TMP(2 * img), *my = TMP(2 * img + 1);
        const float *cx = rest.at(2 * img, y), *cy = rest.at(2 * img + 1, y);
        float *hx = up.at(2 * img, y), *hy = up.at(2 * img + 1, y);
        constexpr float s = 0.653020556257f;
        for (int i = a; i < b; i += VL) {
          const vf lx = vf::load(mx + i), ly = vf::load(my + i);
          const vf ux = vf::load(cx + i) - lx, uy = vf::load(cy + i) - ly;
          const vf sup = fmadd(vf(46.0f) / fmadd(uy, uy, vf(46.0f)), vf(1.0f - s), vf(s));
          (ux * sup).store(hx + i);
          uy.store(hy + i);
          remove0(lx, 0.29f).store(mx + i);
          amplify0(ly, 0.1f).store(my + i);
        }
        fence(hx, R_UHF, 0.0f);
        fence(hy, R_UHF, 0.0f);
        const int f0 = lo(9), f1 = hi(9);
        blur_row<R_UHF>(hx, J.uhf.w, f0, f1, bu.at(2 * img, y));
        blur_row<R_UHF>(hy, J.uhf.w, f0, f1, bu.at(2 * img + 1, y));
      }
      if (in(y, 4))
        for (int c = 0; c < 2; ++c) {
          float* o = mm.at(c, y);
          for (int i = lo(4), e = hi(4); i < e; i += VL)
            malta_diff(vf::load(TMP(c) + i), vf::load(TMP(2 + c) + i), J.mal[4 + c]).store(o + i);
          fence(o, 4, 0.0f);
        }
      if (y >= y0 && y < y1) {
        look(bm, 4, y, R_HF, v);
        float* o = sum.at(0, y);
        for (int i = PAD, e = hi(0); i < e; i += VL) {
          const vf db = blur_col<R_HF>(v, i, J.hf.w) * (gy * vf::load(g_hf + i));
          const vf dx = vf::load(TMP(0) + i) - vf::load(TMP(2) + i);
          const vf dy = vf::load(TMP(1) + i) - vf::load(TMP(3) + i);
          fmadd(vf(J.wmf[0]), dx * dx, fmadd(vf(J.wmf[1]), dy * dy, vf(J.wmf[2]) * (db * db))).store(o + i);
        }
      }
    }
    // ---- the upper bands and the activity in them
    y = r - 28;
    if (in(y, 9)) {
      const vf gy(J.uhf.gain(y, H));
      const int a = lo(9), b = hi(9);
      for (int img = 0; img < 2; ++img) {
        const float* q[2 * R_UHF + 1];
        look(bu, 2 * img, y, R_UHF, v);
        look(bu, 2 * img + 1, y, R_UHF, q);
        const float *cx = up.at(2 * img, y), *cy = up.at(2 * img + 1, y);
        float *t = TMP(4 * img), *ac = TMP(8 + img);
        for (int i = a; i < b; i += VL) {
          const vf g = gy * vf::load(g_uhf + i);
          const vf lx = blur_col<R_UHF>(v, i, J.uhf.w) * g;
          const vf ly = soft_clamp(blur_col<R_UHF>(q, i, J.uhf.w) * g, 28.4691806922f);
          const vf ux = remove0(vf::load(cx + i) - lx, 0.04f);
          const vf uy = soft_clamp(vf::load(cy + i) - ly, 5.19175294647f) * vf(2.69313763794f);
          const vf hx = remove0(lx, 1.5f), hy = amplify0(ly * vf(2.155f), 0.132f);
          ux.store(t + i);
          uy.store(t + S + i);
          hx.store(t + 2 * S + i);
          hy.store(t + 3 * S + i);
          // sqrt(e + off) - sqrt(off), without the cancellation
          const vf xd = (ux + hx) * vf(2.5f), yd = (uy + hy) * vf(0.4f);
          const vf e = vf(6.19424080439f) * vsqrt(fmadd(xd, xd, yd * yd));
          (e / (vsqrt(e + vf((float)(6.19424080439 * 12.61050594197))) + vf(8.838128222070164f))).store(ac + i);
        }
        fence(ac, R_MASK, 0.0f);
        const int f = img ? 0 : 3;
        blur_row<R_MASK>(ac, J.mask.w, lo(f), hi(f), ba.at(img, y));
      }
      if (in(y, 4))
        for (int c = 0; c < 4; ++c) {
          float* o = mu.at(c, y);
          for (int i = lo(4), e = hi(4); i < e; i += VL)
            malta_diff(vf::load(TMP(c) + i), vf::load(TMP(4 + c) + i), J.mal[c]).store(o + i);
          fence(o, 4, 0.0f);
        }
      if (y >= y0 && y < y1) {
        float* o = sum.at(0, y);
        for (int i = PAD, e = hi(0); i < e; i += VL)
          (vf::load(o + i) + (l2_asym(vf::load(TMP(2) + i), vf::load(TMP(6) + i), J.l2[0]) +
                              l2_asym(vf::load(TMP(3) + i), vf::load(TMP(7) + i), J.l2[1]))).store(o + i);
      }
    }
    // ---- line filter
    y = r - 32;
    if (y >= y0 && y < y1) {
      float* o = sum.at(0, y);
      for (int c = 0; c < 6; ++c) {
        const vf wt((c & 1) ? 1.0f : J.xmul);
        look(c < 4 ? mu : mm, c < 4 ? c : c - 4, y, 4, v);
        if (c < 2)
          for (int i = PAD, e = hi(0); i < e; i += VL) fmadd(wt, malta<true>(v, i), vf::load(o + i)).store(o + i);
        else
          for (int i = PAD, e = hi(0); i < e; i += VL) fmadd(wt, malta<false>(v, i), vf::load(o + i)).store(o + i);
      }
    }
    // ---- blurred activity
    y = r - 34;
    if (in(y, 3)) {
      const vf gy(J.mask.gain(y, H));
      float* o = act.at(0, y);
      look(ba, 0, y, R_MASK, v);
      for (int i = lo(3), e = hi(3); i < e; i += VL)
        (blur_col<R_MASK>(v, i, J.mask.w) * (gy * vf::load(g_mask + i))).store(o + i);
      fence(o, 3, INFINITY);         // never wins a minimum
      if (y >= y0 && y < y1) {
        // rounded before the difference is taken: equal images must cancel, and
        // a fused multiply-add would keep one side's rounding error
        float *q = sum.at(0, y), *t = TMP(0);
        look(ba, 1, y, R_MASK, v);
        for (int i = PAD, e = hi(0); i < e; i += VL)
          (blur_col<R_MASK>(v, i, J.mask.w) * (gy * vf::load(g_mask + i))).store(t + i);
        for (int i = PAD, e = hi(0); i < e; i += VL) {
          const vf d = vf::load(o + i) - vf::load(t + i);
          fmadd(vf(10.0f), d * d, vf::load(q + i)).store(q + i);
        }
      }
    }
    // ---- masking and the map
    y = r - LAG;
    if (y < y0) continue;
    const float* e0 = y - 3 >= 0 ? act.at(0, y - 3) : inf;
    const float *e1 = act.at(0, y), *e2 = y + 3 < H ? act.at(0, y + 3) : inf;
    const float *ac = sum.at(0, y), *dc = sum.at(1, y);
    const float* hm = half ? half + ((y - y0) >> 1) * half_stride : nullptr;
    float* o = out.map ? out.map + (y - y0) * out.stride : nullptr;
    for (int i = PAD, e = hi(0); i < e; i += VL) {
      // the smallest three of {v, 2v, 2v, the eight neighbours 3 pixels away}
      const vf mid = vf::load(e1 + i);
      vf m0 = mid, m1 = mid + mid, m2 = m1;
      const float* const nb[8] = {e0 + i - 3, e0 + i, e0 + i + 3, e1 + i - 3, e1 + i + 3,
                                  e2 + i - 3, e2 + i, e2 + i + 3};
      for (int k = 0; k < 8; ++k) {
        const vf q = vf::load(nb[k]);
        const vf q1 = vmax(m0, q);
        m0 = vmin(m0, q);
        const vf q2 = vmax(m1, q1);
        m1 = vmin(m1, q1);
        m2 = vmin(m2, q2);
      }
      const vf mask = fmadd(vf(0.45f), m0, fmadd(vf(0.3f), m1, vf(0.25f) * m2));
      const vf g_ac = fmadd(vf(inv_s), vf(2.5485944793f) / fmadd(vf(0.451936922203f), mask, vf(0.829591754942f)), vf(inv_s));
      const vf g_dc = fmadd(vf(inv_s), vf(0.505054525019f) / fmadd(vf(3.87449418804f), mask, vf(0.20025578522f)), vf(inv_s));
      vf d = vsqrt(fmadd(vf::load(dc + i), g_dc * g_dc, vf::load(ac + i) * (g_ac * g_ac)));
      if (hm) d = fmadd(vf(0.85f), d, vf(0.5f) * twice(hm + (i - PAD) / 2));
      const int left = e - i;
      if (o) {
        if (left >= VL) d.store(o + (i - PAD));
        else store_n(d, o + (i - PAD), left);
        continue;
      }
      if (left < VL) d = mask_and(first_n(left), d);
      if (J.pw == 0.0f) {
        top = vmax(top, d);
        fine = mask_and(fine, d >= vf(0.0f));
      } else {
        const vf p1 = J.pw == 3.0f ? d * d * d
                                   : select(d > vf(0.0f), vpow(vmax(d, vf(1e-30f)), vf(J.pw)), d);   // 0, NaN stay
        const vf p2 = p1 * p1;
        total[0].add(p1);
        total[1].add(p2);
        out.sum[2] += hsum(p2 * p2);      // a sum may not fit float32 where its terms do
      }
    }
  }
  if (out.map) return;
  if (J.pw == 0.0f) {
    float t[VL];
    top.store(t);
    out.sum[0] = *std::max_element(t, t + VL);
    if (movemask(fine) != (1 << VL) - 1) out.sum[0] = NAN;
  } else {
    for (int k = 0; k < 2; ++k) out.sum[k] = total[k].sum();
  }
}

// About as many tiles as go around twice, or four times for n images, squarish:
// every tile pays for a margin of tens of pixels.
Grid make_grid(int h, int w, int n) {
  const double px = static_cast<double>(h) * w;
  const double share = std::max(px / 2.0, px * n / 4.0) / num_threads();
  const double area = std::min(std::max(share, 12000.0), 384.0 * 384.0);
  const double side = std::sqrt(area);
  Grid g;
  g.h = h;
  g.w = w;
  g.nx = std::max(1, static_cast<int>(w / side + 0.5));
  while (w / g.nx > 440) ++g.nx;
  g.ny = std::max(1, static_cast<int>(px / area / g.nx + 0.5));
  return g;
}

int run(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, double inv_l, int linear, const float* lut, double intensity, double asym,
        double xmul, double pw, int want_map, void* out) {
  static const double mix[3][3] = {{0.29956550340058319, 0.63373087833825936, 0.077705617820981968},
                                   {0.22158691104574774, 0.69391388044116142, 0.0987313588422},
                                   {0.02, 0.02, 0.20480129041026129}};
  static const double bias[3] = {1.7557483643287353, 1.7557483643287353, 12.226454707163354};
  const Grid G = make_grid(H, W, N);
  const int64_t nt = static_cast<int64_t>(G.nx) * G.ny;

  // The small tiles of a small image are mostly margin, and each would decode
  // its share of the sRGB curve again: do that once, for up to half a megapixel.
  if (dtype != FA_U8 && !linear && nt > 1 && static_cast<int64_t>(N) * H * W <= (1 << 19)) {
    constexpr int ROWS = 64;
    const int64_t s1 = (W + VL - 1) / VL * VL, s2 = s1 * H, s3 = 3 * s2;
    Buf<float> light(static_cast<size_t>(2 * N * s3));
    const int parts = (H + ROWS - 1) / ROWS;
    const int rc = parallel_for(static_cast<int64_t>(6) * N * parts, [&](int64_t t) {
      const int64_t plane = t / parts, n = plane / 3, k = plane % 3;      // x's images, then y's
      const int y0 = static_cast<int>(t % parts) * ROWS, y1 = std::min(H, y0 + ROWS);
      FA_IQA_DISPATCH(dtype, {
        const scalar_t* p = static_cast<const scalar_t*>(n < N ? x : y) + n % N * sn + k * sc;
        for (int r = y0; r < y1; ++r)
          linear_row(p + r * sh, W, static_cast<float>(inv_l), lut, false,
                     light.data() + plane * s2 + r * s1);
      })
      return FA_OK;
    });
    if (rc != FA_OK) return rc;
    return run(light.data(), light.data() + N * s3, FA_F32, N, H, W, s3, s2, s1, 1.0, 1, nullptr,
               intensity, asym, xmul, pw, want_map, out);
  }

  Job J{};
  J.H = H;
  J.W = W;
  J.sc = sc;
  J.sh = sh;
  J.scale = static_cast<float>(inv_l);
  J.linear = linear != 0;
  J.lut = lut;
  J.pw = static_cast<float>(pw);
  J.xmul = static_cast<float>(xmul);
  for (int i = 0; i < 3; ++i) {
    J.bias[i] = static_cast<float>(bias[i]);
    for (int j = 0; j < 3; ++j) J.mix[i][j] = static_cast<float>(mix[i][j] * intensity);
  }
  Blur b5;
  b5.init(2, 1.2);
  for (int i = 0; i < 3; ++i) J.w5[i] = b5.w[i];
  J.lf.init(R_LF, 7.15593339443);
  J.hf.init(R_HF, 3.22489901262);
  J.uhf.init(R_UHF, 1.56416327805);
  J.mask.init(R_MASK, 2.7);
  J.wdc[0] = static_cast<float>(xmul * 29.2353797994 * 33.832837186260 * 33.832837186260);
  J.wdc[1] = static_cast<float>(0.844626970982 * 14.458268100570 * 14.458268100570);
  J.wdc[2] = static_cast<float>(0.703646627719 * 49.87984651440 * 49.87984651440);
  J.wmf[0] = static_cast<float>(xmul * 2150.0);
  J.wmf[1] = 10.6195433239f;
  J.wmf[2] = 16.2176043152f;
  const double whf[2] = {xmul * 400.0, 1.50815703118};
  for (int i = 0; i < 2; ++i) {
    J.l2[i][0] = static_cast<float>(0.8 * whf[i] * asym);
    J.l2[i][1] = static_cast<float>(0.8 * whf[i] / asym);
  }
  const double dense = 0.39905817637, sparse = 0.611612573796, ra = std::sqrt(asym);
  J.mal[0].init(173.5, 5.0, asym, 1.0 / asym, dense);
  J.mal[1].init(1.10039032555, 71.7800275169, asym, 1.0 / asym, dense);
  J.mal[2].init(6923.99476109, 8051.15833247, ra, 1.0 / ra, sparse);
  J.mal[3].init(18.7237414387, 4498534.45232, ra, 1.0 / ra, sparse);
  J.mal[4].init(8246.75321353, 1009002.70582, 1.0, 1.0, sparse);
  J.mal[5].init(37.0819870399, 130262059.556, 1.0, 1.0, sparse);

  const bool two = std::min(H, W) >= 15;
  std::vector<double> part(static_cast<size_t>(nt) * 3 * N);
  const int rc = parallel_for(nt * N, [&](int64_t t) {
    const int64_t i = t / nt;
    const Rect q = G.tile(t % nt);
    if (q.x0 >= q.x1 || q.y0 >= q.y1) return FA_OK;
    // (the full scale reads its rows by whole vectors)
    const Rect hq = {q.x0 / 2, (q.x1 + 1) / 2, q.y0 / 2, (q.y1 + 1) / 2};
    const int64_t hs = hq.x1 - hq.x0 + VL;
    FA_IQA_DISPATCH(dtype, {
      const scalar_t* src[2] = {static_cast<const scalar_t*>(x) + i * sn,
                                static_cast<const scalar_t*>(y) + i * sn};
      Out o;
      if (two) {
        o.map = thread_scratch<HalfMap, float>(static_cast<size_t>(hs) * (hq.y1 - hq.y0));
        o.stride = hs;
        tile(J, true, hq, src, nullptr, 0, o);
      }
      const float* half = o.map;
      o.map = want_map ? static_cast<float*>(out) + (i * H + q.y0) * W + q.x0 : nullptr;
      o.stride = W;
      tile(J, false, q, src, half, hs, o);
      for (int k = 0; k < 3; ++k) part[t * 3 + k] = o.sum[k];
    })
    return FA_OK;
  });
  if (rc != FA_OK || want_map) return rc;
  for (int n = 0; n < N; ++n) {
    const double* v = &part[n * nt * 3];
    double r = 0.0;
    if (pw == 0.0) {
      for (int64_t b = 0; b < nt && r == r; ++b)
        if (!(v[3 * b] <= r)) r = v[3 * b];           // NaN included
    } else {
      for (int k = 0; k < 3; ++k) {
        double sum = 0.0;
        for (int64_t b = 0; b < nt; ++b) sum += v[3 * b + k];
        r += std::pow(sum / (static_cast<double>(H) * W), 1.0 / (pw * (1 << k))) / 3.0;
      }
    }
    static_cast<double*>(out)[n] = r;
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// linear: the input is linear light already. lut: 256 floats, uint8 -> linear
// light in either case (uint8 input only). pw: 0 for the maximum of the map,
// else the exponent of the norm. out: N doubles, or, with want_map, N x H x W
// floats.
FA_API int fa_iqa_cpu_butteraugli(const void* x, const void* y, int dtype, int N, int H, int W,
                                  int64_t sn, int64_t sc, int64_t sh, double inv_l, int linear,
                                  const void* lut, double intensity, double asym, double xmul,
                                  double pw, int want_map, void* out) {
  if (!x || !y || !out || (dtype == FA_U8 && !lut)) return FA_E_ARG;
  if (N < 1 || H < 8 || W < 8) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, H, W, sn, sc, sh, inv_l, linear,
                                 static_cast<const float*>(lut), intensity, asym, xmul, pw, want_map,
                                 out);)
}

}  // extern "C"
