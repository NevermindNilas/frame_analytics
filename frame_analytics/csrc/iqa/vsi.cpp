// VSI on the CPU.
//
//   front     decimated L, M, N planes straight from the input
//   rows      eight rows of the 256 x 256 picture SDSP saliency works on, both
//             images: bilinear samples, CIE Lab, row FFTs
//   columns   FFT, log-Gabor filter, inverse FFT along y
//   saliency  inverse row FFTs, centre and colour bias; the rows of the map,
//             resized to the decimated width
//   extrema   of the map at full size: a bilinear patch has them at the outer
//             ones of the samples that fall into it
//   pool      resize along y, gradients, similarity, weighted sums
//
// The filter is real and even, so the real and imaginary part of a complex
// picture pass it separately: L + i A of either image, and B of the first +
// i B of the second. It ends at a quarter of the sampling rate: 129 of the 256
// frequencies either way.

#include "spectral_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int S = 256, B = 64, KG = (2 * B + 1 + 7) / 8;     // map size, band limit, column groups
constexpr int LINES = 3;                                     // complex pictures per pair
constexpr float C_VS = 1.27f, C_GM = 386.0f, C_CH = 130.0f, ALPHA = 0.40f, LAMBDA = 0.020f;
constexpr float COS_PI_LAMBDA = 0.998026728428271561953f, SIGMA_C2 = 1e-6f;
constexpr int PAD = 8;

struct FrontTag { };
struct FftTag { };
struct RowTag { };

// Per-axis tables and filters, see _tables in vsi.py.
struct Tables {
  const float *lg, *centre, *cell_y, *cell_x, *dec_y, *dec_x;
};
static Tables split_tables(const float* t, int h) {
  Tables r;
  r.lg = t + 2 * S;                          // [|ky|][|kx|], 65 x 65; the FFT roots before it are CUDA's
  r.centre = r.lg + (B + 1) * (B + 1);       // [256]
  r.cell_y = r.centre + S;                   // [255][first, last]
  r.cell_x = r.cell_y + 2 * (S - 1);
  r.dec_y = r.cell_x + 2 * (S - 1);          // [h][first node, 4 weights]
  r.dec_x = r.dec_y + 5 * static_cast<int64_t>(h);
  return r;
}

struct Job {
  int N, C, H, W, h, w;
  int64_t sn, sc, sh, pitch, wp;
  float q[3][4];             // input channels -> r, g, b in 0 ... 1
  Tables t;
  const Fft* fft;
  float* planes;             // [image][L, M, N][y + 1][PAD + x], zero border
  float* ab;                 // [image][A, B][256][256]
  float* map;                // [image][256][256]
  float* wide;               // [image][256][wp]
  cv* X;                     // [pair][line][group][256]: lanes are kx + 64
  float* row(int im, int p, int y) const {
    return planes + ((static_cast<int64_t>(im) * 3 + p) * (h + 2) + y + 1) * pitch + PAD;
  }
};

struct Lab { vf l, a, b; };

FA_INLINE vf linear_light(vf c) {
  const vf low = c <= vf(0.04045f);
  const vf u = select(low, vf(1.0f), (c + vf(0.055f)) * vf(1.0f / 1.055f));
  return select(low, c * vf(1.0f / 12.92f), u * u * vexp(vf(0.4f) * vlog(u)));
}
FA_INLINE vf lab_curve(vf t) {
  const vf high = t > vf(0.008856f);
  return select(high, vcbrt(select(high, t, vf(1.0f))), fmadd(t, vf(903.3f / 116.0f), vf(16.0f / 116.0f)));
}
// X, Y and Z relative to the white point, from linear r, g, b
constexpr double XYZ[3][3] = {{0.4124564 / 0.9642, 0.3575761 / 0.9642, 0.1804375 / 0.9642},
                              {0.2126729, 0.7151522, 0.0721750},
                              {0.0193339 / 0.8251, 0.1191920 / 0.8251, 0.9503041 / 0.8251}};
FA_INLINE Lab to_lab(vf r, vf g, vf b) {
  r = linear_light(r);
  g = linear_light(g);
  b = linear_light(b);
  const auto mix = [&](const double (&k)[3]) FA_INLINE_LAMBDA {
    return fmadd(r, vf(static_cast<float>(k[0])), fmadd(g, vf(static_cast<float>(k[1])), b * vf(static_cast<float>(k[2]))));
  };
  // lab_curve(p) - lab_curve(q) for p = mix(kp), q = mix(kq), fp and fq their
  // curves. Subtracting those leaves grey pictures few digits, and their colour
  // saliency hangs on the smallest a and b: take the difference before the cube root.
  const auto step = [&](const double (&kp)[3], const double (&kq)[3], vf p, vf q, vf fp, vf fq) FA_INLINE_LAMBDA {
    const double dr = kp[0] - kq[0], dg = kp[1] - kq[1], db = kp[2] - kq[2];
    const vf d = fmadd(r - g, vf(static_cast<float>(dr)),
                       fmadd(b - g, vf(static_cast<float>(db)), g * vf(static_cast<float>(dr + dg + db))));
    const vf lo = vmin(p, q), hi = vmax(p, q), eps(0.008856f);
    return select(lo > eps, d / fmadd(fp, fp + fq, fq * fq),
                  select(hi <= eps, d * vf(903.3f / 116.0f), fp - fq));
  };
  const vf x = mix(XYZ[0]), y = mix(XYZ[1]), z = mix(XYZ[2]);
  const vf fx = lab_curve(x), fy = lab_curve(y), fz = lab_curve(z);
  return {select(y <= vf(0.008856f), y * vf(903.3f), fmadd(fy, vf(116.0f), vf(-16.0f))),
          vf(500.0f) * step(XYZ[0], XYZ[1], x, y, fx, fy),
          vf(200.0f) * step(XYZ[1], XYZ[2], y, z, fy, fz)};
}

// Sample d of a bilinear resize from `in` to 256: nodes i, j and weight of j.
struct Tap { int i, j; float t; };
Tap sample_tap(int d, int in) {
  const int64_t num = std::max<int64_t>(static_cast<int64_t>(2 * d + 1) * in - S, 0), den = 2 * S;
  Tap r;
  r.i = static_cast<int>(std::min<int64_t>(num / den, in - 1));
  r.j = std::min(r.i + 1, in - 1);
  r.t = static_cast<float>(static_cast<double>(num % den) / static_cast<double>(den));
  return r;
}

// Row d of the 256 x 256 picture: r, g, b in 0 ... 1.
template <typename T>
void sample_row(const Job& J, const T* p, int d, const Tap* tx, float (&out)[3][S]) {
  const Tap ty = sample_tap(d, J.H);
  float v[3][S];
  for (int c = 0; c < J.C; ++c) {
    const T *a = p + c * J.sc + ty.i * J.sh, *b = p + c * J.sc + ty.j * J.sh;
    for (int x = 0; x < S; ++x) {
      const int i = tx[x].i, j = tx[x].j;
      const float t = tx[x].t, a0 = a[i], a1 = a[j], b0 = b[i], b1 = b[j];
      const float u = a0 + t * (a1 - a0), w = b0 + t * (b1 - b0);
      v[c][x] = u + ty.t * (w - u);
    }
  }
  for (int o = 0; o < 3; ++o)
    for (int x = 0; x < S; ++x)
      out[o][x] = J.C == 1 ? J.q[o][0] * v[0][x] + J.q[o][3]
                           : J.q[o][0] * v[0][x] + (J.q[o][1] * v[1][x] + (J.q[o][2] * v[2][x] + J.q[o][3]));
}

struct Levels { float v[2][3]; };            // of L, A, B

// Constants most of the picture is near (the filter drops them): the median of
// the centre and the quarter points. Without them the FFTs round less.
template <typename T>
Levels levels(const Job& J, const T* x, const T* y, const Tap* tx) {
  Levels r;
  for (int side = 0; side < 2; ++side) {
    float rgb[3][8] = {{0}}, lab[3][8];
    for (int i = 0; i < 5; ++i) {
      float line[3][S];
      sample_row(J, side ? y : x, i == 4 ? S / 2 : (i & 1 ? 3 : 1) * S / 4, tx, line);
      for (int c = 0; c < 3; ++c) rgb[c][i] = line[c][i == 4 ? S / 2 : (i & 2 ? 3 : 1) * S / 4];
    }
    const Lab q = to_lab(vf::load(rgb[0]), vf::load(rgb[1]), vf::load(rgb[2]));
    q.l.store(lab[0]);
    q.a.store(lab[1]);
    q.b.store(lab[2]);
    for (int c = 0; c < 3; ++c) {
      r.v[side][c] = median5(lab[c]);
    }
  }
  return r;
}

struct Range {
  float lo, hi;
  void add(vf l, vf h) {
    float a[VL], b[VL];
    l.store(a);
    h.store(b);
    lo = *std::min_element(a, a + VL);
    hi = *std::max_element(b, b + VL);
  }
  void add(const Range& o) { lo = std::min(lo, o.lo); hi = std::max(hi, o.hi); }
};
const Range EMPTY = {3.4e38f, -3.4e38f};

template <typename T>
void rows(const Job& J, const T* x, const T* y, int n, int g, const Tap* tx, const Levels& lv, Range (&ext)[2][2]) {
  cv* in = reinterpret_cast<cv*>(thread_scratch<FftTag, float>(static_cast<size_t>(5) * S * 2 * VL));
  cv *a = in + LINES * S, *b = a + S;
  for (int side = 0; side < 2; ++side) {
    float lab[3][8][S];
    vf lo[2] = {vf(3.4e38f), vf(3.4e38f)}, hi[2] = {vf(-3.4e38f), vf(-3.4e38f)};
    for (int r = 0; r < 8; ++r) {
      float rgb[3][S];
      sample_row(J, side ? y : x, 8 * g + r, tx, rgb);
      float* ab = J.ab + (static_cast<int64_t>(2 * n + side) * 2 * S + 8 * g + r) * S;
      for (int i = 0; i < S; i += 8) {
        const Lab q = to_lab(vf::load(rgb[0] + i), vf::load(rgb[1] + i), vf::load(rgb[2] + i));
        q.l.store(lab[0][r] + i);
        q.a.store(lab[1][r] + i);
        q.b.store(lab[2][r] + i);
        q.a.store(ab + i);
        q.b.store(ab + static_cast<int64_t>(S) * S + i);
        lo[0] = vmin(lo[0], q.a); hi[0] = vmax(hi[0], q.a);
        lo[1] = vmin(lo[1], q.b); hi[1] = vmax(hi[1], q.b);
      }
    }
    for (int c = 0; c < 2; ++c) ext[side][c].add(lo[c], hi[c]);
    for (int c = 0; c < 3; ++c) {
      const vf level(lv.v[side][c]);
      cv* line = in + (c == 2 ? 2 : side) * S;
      const bool im = c == 2 ? side == 1 : c == 1;
      for (int i = 0; i < S; i += 8) {
        vf m[8];
        for (int r = 0; r < 8; ++r) m[r] = vf::load(lab[c][r] + i);
        transpose8(m);
        for (int l = 0; l < 8; ++l) (im ? line[i + l].i : line[i + l].r) = m[l] - level;
      }
    }
  }
  for (int line = 0; line < LINES; ++line) {
    const cv* src = in + line * S;
    const cv* r = J.fft->run<false>([src](int i) -> const cv& { return src[i]; }, a, b);
    for (int k = 0; k < KG; ++k) {
      vf re[8], im[8];
      for (int l = 0; l < 8; ++l) {
        const bool on = 8 * k + l <= 2 * B;
        const cv& v = r[(8 * k + l - B) & (S - 1)];
        re[l] = on ? v.r : vf(0.0f);
        im[l] = on ? v.i : vf(0.0f);
      }
      transpose8(re);
      transpose8(im);
      cv* o = J.X + (static_cast<int64_t>(n * LINES + line) * KG + k) * S + 8 * g;
      for (int l = 0; l < 8; ++l) o[l] = {re[l], im[l]};
    }
  }
}

void columns(const Job& J, int line, int k) {
  cv* a = reinterpret_cast<cv*>(thread_scratch<FftTag, float>(static_cast<size_t>(5) * S * 2 * VL));
  cv *b = a + S, *mid = b + S;
  cv* X = J.X + (static_cast<int64_t>(line) * KG + k) * S;
  const cv* f = J.fft->run<false>([X](int i) -> const cv& { return X[i]; }, a, b);
  for (int i = 0; i < S; ++i) mid[i] = {vf(0.0f), vf(0.0f)};
  for (int ky = -B; ky <= B; ++ky) {
    float g[VL];
    for (int l = 0; l < 8; ++l) {
      const int kx = std::abs(8 * k + l - B);
      g[l] = kx <= B ? J.t.lg[std::abs(ky) * (B + 1) + kx] : 0.0f;
    }
    const vf w = vf::load(g);
    const int i = ky & (S - 1);
    mid[i] = {f[i].r * w, f[i].i * w};
  }
  const cv* r = J.fft->run<true>([mid](int i) -> const cv& { return mid[i]; }, a, b);
  std::memcpy(X, r, sizeof(cv) * S);
}

void saliency(const Job& J, int n, int g, const Range (&ext)[2][2]) {
  cv* in = reinterpret_cast<cv*>(thread_scratch<FftTag, float>(static_cast<size_t>(5) * S * 2 * VL));
  cv *a = in + S, *b = a + S;
  vf* power = reinterpret_cast<vf*>(b + S);       // [2][256]: |response|^2, lanes are rows
  vf* wide = reinterpret_cast<vf*>(thread_scratch<RowTag, float>(static_cast<size_t>(J.wp) * VL));
  for (int i = 0; i < S; ++i) in[i] = {vf(0.0f), vf(0.0f)};
  for (int line = 0; line < LINES; ++line) {
    for (int k = 0; k < KG; ++k) {
      const cv* s = J.X + (static_cast<int64_t>(n * LINES + line) * KG + k) * S + 8 * g;
      vf re[8], im[8];
      for (int l = 0; l < 8; ++l) { re[l] = s[l].r; im[l] = s[l].i; }
      transpose8(re);
      transpose8(im);
      for (int l = 0; l < 8 && 8 * k + l <= 2 * B; ++l) in[(8 * k + l - B) & (S - 1)] = {re[l], im[l]};
    }
    const cv* r = J.fft->run<true>([in](int i) -> const cv& { return in[i]; }, a, b);
    if (line < 2) {
      for (int x = 0; x < S; ++x) power[line * S + x] = fmadd(r[x].r, r[x].r, r[x].i * r[x].i);
    } else {
      for (int x = 0; x < S; ++x) {
        power[x] = fmadd(r[x].r, r[x].r, power[x]);
        power[S + x] = fmadd(r[x].i, r[x].i, power[S + x]);
      }
    }
  }
  const vf cy = vf::load(J.t.centre + 8 * g) * vf(1.0f / (static_cast<float>(S) * S));   // the inverse FFT's scale
  for (int side = 0; side < 2; ++side) {
    const int64_t im = 2 * n + side;
    vf bias[2], inv[2];
    for (int c = 0; c < 2; ++c) {
      bias[c] = vf(ext[side][c].lo);
      inv[c] = vf(1.0f / std::max(ext[side][c].hi - ext[side][c].lo, 1e-12f));
    }
    vf* p = power + side * S;
    for (int x = 0; x < S; x += 8) {
      vf m[2][8], t[8];
      for (int c = 0; c < 2; ++c) {
        for (int r = 0; r < 8; ++r)
          m[c][r] = (vf::load(J.ab + ((im * 2 + c) * S + 8 * g + r) * S + x) - bias[c]) * inv[c];
        transpose8(m[c]);
      }
      for (int l = 0; l < 8; ++l) {
        const vf warm = vf(1.0f) - vexp(fmadd(m[0][l], m[0][l], m[1][l] * m[1][l]) * vf(-1.0f / SIGMA_C2));
        t[l] = p[x + l] = vsqrt(p[x + l]) * (cy * vf(J.t.centre[x + l])) * warm;
      }
      transpose8(t);
      for (int r = 0; r < 8; ++r) t[r].store(J.map + (im * S + 8 * g + r) * S + x);
    }
    for (int x = 0; x < J.w; ++x) {
      const float* d = J.t.dec_x + 5 * static_cast<int64_t>(x);
      const vf* q = p + static_cast<int>(d[0]);
      wide[x] = fmadd(q[0], vf(d[1]), fmadd(q[1], vf(d[2]), fmadd(q[2], vf(d[3]), q[3] * vf(d[4]))));
    }
    for (int x = 0; x < J.w; x += 8) {
      vf m[8];
      for (int l = 0; l < 8; ++l) m[l] = x + l < J.w ? wide[x + l] : vf(0.0f);
      transpose8(m);
      for (int r = 0; r < 8; ++r) m[r].store(J.wide + (im * S + 8 * g + r) * J.wp + x);
    }
  }
}

Range extrema(const Job& J, int im, int i0, int i1) {
  vf lo(3.4e38f), hi(-3.4e38f);
  // the cells of a row, as columns: first and last sample position
  float u0[S + 8] = {0}, u1[S + 8] = {0}, on[S + 8] = {0};
  for (int j = 0; j < S - 1; ++j) {
    u0[j] = J.t.cell_x[2 * j];
    u1[j] = J.t.cell_x[2 * j + 1];
    on[j] = u0[j] <= u1[j] ? 1.0f : 0.0f;
  }
  const float* map = J.map + static_cast<int64_t>(im) * S * S;
  for (int i = i0; i < std::min(i1, S - 1); ++i) {
    if (J.t.cell_y[2 * i] > J.t.cell_y[2 * i + 1]) continue;
    const float *a = map + i * S, *b = a + S;
    for (int e = 0; e < 2; ++e) {
      const vf t(J.t.cell_y[2 * i + e]);
      for (int j = 0; j < S - 1; j += 8) {
        const int left = std::min(8, S - 1 - j);
        const vf p = vf::load(a + j), q = left == 8 ? vf::load(a + j + 1) : load_n(a + j + 1, left);
        const vf r = vf::load(b + j), s = left == 8 ? vf::load(b + j + 1) : load_n(b + j + 1, left);
        const vf c0 = fmadd(t, r - p, p), c1 = fmadd(t, s - q, q);
        const vf v0 = fmadd(vf::load(u0 + j), c1 - c0, c0), v1 = fmadd(vf::load(u1 + j), c1 - c0, c0);
        const vf m = vf::load(on + j) > vf(0.0f);
        lo = select(m, vmin(lo, vmin(v0, v1)), lo);
        hi = select(m, vmax(hi, vmax(v0, v1)), hi);
      }
    }
  }
  Range r;
  r.add(lo, hi);
  return r;
}

void pool(const Job& J, int n, int y0, int y1, const Range* ext, double* sums) {
  VSum num, den;
  for (int y = y0; y < y1; ++y) {
    const float* d = J.t.dec_y + 5 * static_cast<int64_t>(y);
    for (int x = 0; x < J.w; x += VL) {
      vf s[2], g[2];
      for (int side = 0; side < 2; ++side) {
        const int im = 2 * n + side;
        const float* q = J.wide + (static_cast<int64_t>(im) * S + static_cast<int>(d[0])) * J.wp + x;
        const vf v = fmadd(vf::load(q), vf(d[1]), fmadd(vf::load(q + J.wp), vf(d[2]),
                           fmadd(vf::load(q + 2 * J.wp), vf(d[3]), vf::load(q + 3 * J.wp) * vf(d[4]))));
        const vf u = (v - vf(ext[im].lo)) / vf((ext[im].hi - ext[im].lo) + 1.1920928955078125e-7f);
        s[side] = vmin(vf(1.0f), vmax(vf(0.0f), u));        // in this order NaN stays
        const float* l = J.row(im, 0, y) + x;
        g[side] = grad_mag(l - J.pitch, l, l + J.pitch);
      }
      const auto chroma = [&](int p) FA_INLINE_LAMBDA {
        return similar(vf::load(J.row(2 * n, p, y) + x), vf::load(J.row(2 * n + 1, p, y) + x), C_CH);
      };
      const vf c = chroma(1) * chroma(2), m = vabs(c), on = m > vf(1e-37f);
      const vf sg = similar(g[0], g[1], C_GM);
      const vf e = fmadd(vf(ALPHA), vlog(sg), vf(LAMBDA) * vlog(select(on, m, vf(1.0f))));
      vf q = similar(s[0], s[1], C_VS) * mask_and(on, vexp(e));
      q = select(c < vf(0.0f), q * vf(COS_PI_LAMBDA), q);
      q = fmadd(sg + c, vf(0.0f), q);                  // vlog and vexp drop NaN
      vf w = vmax(s[0], s[1]);
      if (x + VL > J.w) w = mask_and(first_n(J.w - x), w);
      num.add(q * w);
      den.add(w);
    }
  }
  sums[0] = num.sum();
  sums[1] = den.sum();
}

int run(const void* xv, const void* yv, int dtype, int N, int C, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, int f, const double* k, const double* q, const float* tables, double* out) {
  Job J{};
  J.N = N; J.C = C; J.H = H; J.W = W; J.sn = sn; J.sc = sc; J.sh = sh;
  J.h = H / f;
  J.w = W / f;
  J.wp = (J.w + 7) / 8 * 8;
  J.pitch = J.wp + 2 * PAD;
  for (int i = 0; i < 12; ++i) J.q[i / 4][i % 4] = static_cast<float>(q[i]);
  J.t = split_tables(tables, J.h);
  const std::shared_ptr<const Fft> fft = Fft::get(S);
  J.fft = fft.get();
  const Front F = make_front(C, H, W, sc, sh, f, 0, EDGE_CLAMP, J.h, J.w, 3, k);
  std::vector<Tap> tx;
  for (int d = 0; d < S; ++d) tx.push_back(sample_tap(d, W));

  const size_t I = static_cast<size_t>(2) * N, map = static_cast<size_t>(S) * S;
  const size_t nx = static_cast<size_t>(N) * LINES * KG * S * 2 * VL, np = I * 3 * (J.h + 2) * J.pitch;
  Buf<float> mem(nx + I * (3 * map + S * static_cast<size_t>(J.wp)) + np);
  float* at = mem.data();
  J.X = reinterpret_cast<cv*>(at); at += nx;
  J.ab = at; at += I * 2 * map;
  J.map = at; at += I * map;
  J.wide = at; at += I * S * J.wp;
  J.planes = at;

  const int ROWS = 8, groups = (J.h + ROWS - 1) / ROWS, G = S / 8, EG = 8;
  struct Ext { Range r[2][2]; };
  std::vector<Levels> lv(N);
  std::vector<Ext> part(static_cast<size_t>(N) * G), ab(N);
  std::vector<Range> ep(I * EG), ext(I, EMPTY);
  std::vector<double> sums(static_cast<size_t>(N) * groups * 2);
  Steps steps;
  steps.add(static_cast<int64_t>(I) * groups, [&](int64_t t) {
    const int im = static_cast<int>(t / groups), g = static_cast<int>(t % groups);
    float* scratch = thread_scratch<FrontTag, float>(F.scratch());
    for (int r = ROWS * g; r < std::min(J.h, ROWS * (g + 1)); ++r) {
      float* o[3];
      for (int p = 0; p < 3; ++p) {
        o[p] = J.row(im, p, r);
        std::memset(o[p] - PAD, 0, sizeof(float) * PAD);
        std::memset(o[p] + J.w, 0, sizeof(float) * (J.pitch - PAD - J.w));
      }
      FA_IQA_DISPATCH(dtype, {
        box_row(static_cast<const scalar_t*>(im & 1 ? yv : xv) + (im / 2) * sn, F, r, scratch, o);
      })
    }
    if (g == 0)
      for (int p = 0; p < 3; ++p) {
        std::memset(J.row(im, p, -1) - PAD, 0, sizeof(float) * J.pitch);
        std::memset(J.row(im, p, J.h) - PAD, 0, sizeof(float) * J.pitch);
      }
    return FA_OK;
  });
  steps.add(N, [&](int64_t n) {
    FA_IQA_DISPATCH(dtype, {
      lv[n] = levels(J, static_cast<const scalar_t*>(xv) + n * sn, static_cast<const scalar_t*>(yv) + n * sn, tx.data());
    })
    return FA_OK;
  });
  steps.add(static_cast<int64_t>(N) * G, [&](int64_t t) {
    const int n = static_cast<int>(t / G), g = static_cast<int>(t % G);
    FA_IQA_DISPATCH(dtype, {
      rows(J, static_cast<const scalar_t*>(xv) + n * sn, static_cast<const scalar_t*>(yv) + n * sn, n, g,
           tx.data(), lv[n], part[t].r);
    })
    return FA_OK;
  });
  steps.add(N, [&](int64_t n) {
    for (int e = 0; e < 4; ++e) {
      Range& r = ab[n].r[e / 2][e % 2];
      r = EMPTY;
      for (int g = 0; g < G; ++g) r.add(part[n * G + g].r[e / 2][e % 2]);
    }
  });
  steps.add(static_cast<int64_t>(N) * LINES * KG, [&](int64_t t) {
    columns(J, static_cast<int>(t / KG), static_cast<int>(t % KG));
  });
  steps.add(static_cast<int64_t>(N) * G, [&](int64_t t) {
    saliency(J, static_cast<int>(t / G), static_cast<int>(t % G), ab[t / G].r);
  });
  steps.add(static_cast<int64_t>(I) * EG, [&](int64_t t) {
    const int g = static_cast<int>(t % EG);
    ep[t] = extrema(J, static_cast<int>(t / EG), g * S / EG, (g + 1) * S / EG);
  });
  steps.add(static_cast<int64_t>(I), [&](int64_t im) {
    for (int g = 0; g < EG; ++g) ext[im].add(ep[im * EG + g]);
  });
  steps.add(static_cast<int64_t>(N) * groups, [&](int64_t t) {
    const int g = static_cast<int>(t % groups);
    pool(J, static_cast<int>(t / groups), ROWS * g, std::min(J.h, ROWS * (g + 1)), ext.data(), &sums[2 * t]);
  });
  const int rc = steps.run();
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    double a = 2.220446049250313e-16, b = 2.220446049250313e-16;
    for (int g = 0; g < groups; ++g) {
      a += sums[2 * (static_cast<size_t>(n) * groups + g)];
      b += sums[2 * (static_cast<size_t>(n) * groups + g) + 1];
    }
    out[n] = a / b;
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// Arguments as fa_iqa_cuda_vsi's.
FA_API int fa_iqa_cpu_vsi(const void* x, const void* y, int dtype, int N, int C, int H, int W, int64_t sn,
                          int64_t sc, int64_t sh, int f, const double* k, const double* q,
                          const float* tables, double* out) {
  if (!x || !y || !k || !q || !tables || !out) return FA_E_ARG;
  if (N < 1 || H < f || W < f || f < 1 || f > 256 || (C != 1 && C != 3)) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  using namespace fa::iqa;
  const size_t px = static_cast<size_t>(H / f) * (W / f);
  FA_IQA_TRY(return in_chunks(N, (size_t(4) << 20) + 24 * px, [&](int n, int m) {
    return run(image_at(x, dtype, sn, n), image_at(y, dtype, sn, n), dtype, m, C, H, W, sn, sc, sh, f, k, q,
               tables, out + n);
  });)
}

}  // extern "C"
