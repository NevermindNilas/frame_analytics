// SR-SIM / SR-SIMc on the CPU.
//
//   front      decimation straight from the input, colour transform included
//   saliency   one task per image, its spectra are tiny: bicubic quarter-size
//              luma, FFT, log amplitude minus its 3 x 3 mean, inverse FFT,
//              squared magnitude, blur, normalisation, resize along x
//   pool       per output row: resize along y, gradients, similarity, sums
//
// The 3 x 3 mean repeats the spectrum's edges instead of wrapping around, so
// next to them it is not symmetric: the inverse transform is a complex one.
//
// The way to the spectrum is float64. Pictures of flat areas have coefficients
// that are zero, and log(1e-8 + |X|) sees float32 rounding noise in their place.
// The luma has some of it too: if a coefficient turns out that small, which none
// of an ordinary picture is, the spectrum is made again from a float64 luma.

#include "spectral_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int WIN = 10, WPAD = WIN / 2;        // even: the blurred map is one larger
constexpr float LOG_EPS = 1e-8f, C1 = 0.40f;
constexpr int PAD = 8;                         // floats left (and more right) of a plane row

struct FrontTag { };
struct SalTag { };
struct RowTag { };

struct Taps {
  int i[4];                                    // clamped
  double w[4];
};

// Output d of a resize from `in` to `out` samples, corners not aligned.
Taps resize_taps(int d, int in, int out, bool cubic) {
  Taps r;
  const int64_t den = static_cast<int64_t>(2) * out, num = static_cast<int64_t>(2 * d + 1) * in - out;
  const int64_t q = (num + den) / den - 1;     // floor: num > -den
  const double t = static_cast<double>(num - q * den) / static_cast<double>(den), u = 1.0 - t, A = -0.75;
  const double w[4] = {cubic ? A * t * u * u : 0.0,
                       cubic ? ((A + 2.0) * t - (A + 3.0)) * t * t + 1.0 : u,
                       cubic ? ((A + 2.0) * u - (A + 3.0)) * u * u + 1.0 : t,
                       cubic ? A * u * t * t : 0.0};
  for (int k = 0; k < 4; ++k) {
    r.i[k] = static_cast<int>(std::min<int64_t>(std::max<int64_t>(q - 1 + k, 0), in - 1));
    r.w[k] = w[k];
  }
  return r;
}

struct Job {
  int I, P, h, w, hs, ws;
  int64_t pitch, spitch;                       // floats per row of `planes`, of `sal`
  const float* win;
  const FftD *dh, *dw;                         // forward
  const Fft *fh, *fw;                          // back
  std::vector<Taps> down_y, down_x, up_y, up_x;
  const void *x, *y;                           // the input, for exact_luma
  int dtype;
  int64_t sn;
  Front F;
  double k[4];                                 // luma: r, g, b, constant
  float* planes;                               // [image][plane][y][PAD + x], edges repeated once
  float* sal;                                  // [image][hs + 1][x], normalised
  float* row(int im, int p, int y) const {
    return planes + ((static_cast<int64_t>(im) * P + p) * h + y) * pitch + PAD;
  }
};

int64_t round8(int64_t n) { return (n + 7) / 8 * 8; }

// eight rows of a plane from row y0 on, n of them real: lanes = rows
FA_INLINE void lanes_of(const float* p, int64_t pitch, int n, int x, vf (&m)[8]) {
  for (int l = 0; l < 8; ++l) m[l] = l < n ? vf::load(p + l * pitch + x) : vf(0.0f);
  transpose8(m);
}
FA_INLINE void rows_from(vf (&m)[8], float* p, int64_t pitch, int n, int x) {
  transpose8(m);
  for (int l = 0; l < n; ++l) m[l].store(p + l * pitch + x);
}

// Resize the rows of a plane along x, n <= 8 of them, given and returned with
// the rows as lanes.
template <class V>
FA_INLINE void resize_lanes(const V* FA_RESTRICT in, const std::vector<Taps>& taps, V* FA_RESTRICT out) {
  typedef typename Scalar<V>::type S;
  const int n = static_cast<int>(taps.size());
  for (int x = 0; x < n; ++x) {
    const Taps& t = taps[x];
    out[x] = fmadd(in[t.i[0]], V(static_cast<S>(t.w[0])), fmadd(in[t.i[1]], V(static_cast<S>(t.w[1])),
                   fmadd(in[t.i[2]], V(static_cast<S>(t.w[2])), in[t.i[3]] * V(static_cast<S>(t.w[3])))));
  }
}

// The decimated luma in float64, straight from the input: out[y][x].
template <typename T>
void exact_luma(const T* p, const Front& F, const double* k, double* FA_RESTRICT out) {
  typedef typename std::conditional<std::is_same<T, unsigned char>::value, uint32_t, double>::type A;
  const int f = F.f;
  Buf<A> sums(static_cast<size_t>(F.w) * f);
  A* FA_RESTRICT acc = sums.data();
  for (int y = 0; y < F.h; ++y, out += F.w) {
    for (int x = 0; x < F.w; ++x) out[x] = k[3];
    for (int c = 0; c < F.c; ++c) {
      const double kc = k[c] / (static_cast<double>(f) * f);
      for (int x = 0; x < F.W; ++x) acc[x] = 0;
      for (int j = 0; j < f; ++j) {
        const T* FA_RESTRICT r = p + c * F.sc + std::min(y * f + j, F.H - 1) * F.sh;
        for (int x = 0; x < F.W; ++x) acc[x] = static_cast<A>(acc[x] + r[x]);
      }
      for (int x = F.W; x < F.w * f; ++x) acc[x] = acc[F.W - 1];
      for (int x = 0; x < F.w; ++x) {
        A s = 0;
        for (int i = 0; i < f; ++i) s += acc[x * f + i];
        out[x] += kc * static_cast<double>(s);
      }
    }
  }
}

// The half spectrum of the quarter-size luma: |X| in amp, X / |X| in Fr, Fi [y][k].
// exact: the luma to take instead of the plane, or null. True if there are
// coefficients that may be the plane's rounding noise.
bool spectrum(const Job& J, int im, const double* exact, vd* tmp, int64_t wp, float* Fr, float* Fi, float* amp) {
  const int hs = J.hs, ws = J.ws, hw = ws / 2 + 1, n1 = std::max(hs, ws);
  // a level most samples are near goes, and returns as the DC coefficient
  float lv[5];
  for (int i = 0; i < 5; ++i)
    lv[i] = J.row(im, 0, i == 4 ? J.h / 2 : (1 + 2 * (i & 1)) * J.h / 4)[i == 4 ? J.w / 2 : (1 + (i & 2)) * J.w / 4];
  const float mid = median5(lv);
  const vd level(static_cast<double>(mid));

  // tmp: luma lanes, small lanes (two sets), FFT work, half spectrum [k / 8][y]
  vd *line = tmp, *re = line + J.w, *ie = re + ws;
  cd *a = reinterpret_cast<cd*>(ie + ws), *b = a + n1, *half = b + n1;
  double sq = 0.0;
  for (int y = 0; y < hs; y += 16) {           // sixteen real rows per batch, pairs as re and im
    for (int part = 0; part < 2; ++part) {
      const Taps* t[8];
      for (int l = 0; l < 8; ++l) t[l] = y + 2 * l + part < hs ? &J.down_y[y + 2 * l + part] : nullptr;
      for (int x = 0; exact && x < J.w; ++x) {
        double v[VL] = {0.0};
        for (int l = 0; l < 8; ++l)
          for (int k = 0; t[l] && k < 4; ++k)
            v[l] += t[l]->w[k] * (exact[static_cast<int64_t>(t[l]->i[k]) * J.w + x] - mid);
        line[x] = vd::load(v);
      }
      for (int x = 0; !exact && x < J.w; x += 8) {
        vd v[8];
        for (int i = 0; i < 8; ++i) v[i] = vd(0.0);
        for (int k = 0; k < 4; ++k) {
          vf m[8];
          double w[VL];
          for (int l = 0; l < 8; ++l) {
            m[l] = t[l] ? vf::load(J.row(im, 0, t[l]->i[k]) + x) : vf(mid);
            w[l] = t[l] ? t[l]->w[k] : 0.0;
          }
          transpose8(m);
          const vd wk = vd::load(w);
          for (int i = 0; i < 8; ++i) v[i] = fmadd(vd(m[i]) - level, wk, v[i]);
        }
        for (int i = 0; i < std::min(8, J.w - x); ++i) line[x + i] = v[i];
      }
      resize_lanes(line, J.down_x, part ? ie : re);
    }
    vd e(0.0);
    for (int x = 0; x < ws; ++x) e = fmadd(re[x], re[x], fmadd(ie[x], ie[x], e));
    sq += e.sum();
    const cd* r = J.dw->run<false>([&](int i) FA_INLINE_LAMBDA { return cd{re[i], ie[i]}; }, a, b);
    const vd h(0.5);
    for (int k = 0; k < hw; k += 8) {          // transposed: lanes become frequencies
      double er[8][VL], ei[8][VL], fr[8][VL], fi[8][VL];
      for (int l = 0; l < 8; ++l) {
        const int q = std::min(k + l, hw - 1);
        const cd &u = r[q], &v = r[q ? ws - q : 0];
        (h * (u.r + v.r)).store(er[l]);
        (h * (u.i - v.i)).store(ei[l]);
        (h * (u.i + v.i)).store(fr[l]);
        (h * (v.r - u.r)).store(fi[l]);
      }
      cd* o = half + static_cast<int64_t>(k / 8) * hs;
      for (int l = 0; l < 16 && y + l < hs; ++l) {
        double p[VL], q[VL];
        for (int i = 0; i < 8; ++i) { p[i] = (l & 1 ? fr : er)[i][l / 2]; q[i] = (l & 1 ? fi : ei)[i][l / 2]; }
        o[y + l] = {vd::load(p), vd::load(q)};
      }
    }
  }
  // Below this a coefficient is float64 rounding noise, and its phase is that
  // of zero. Far below 1e-8, so the amplitude does not matter.
  const vf noise(static_cast<float>(std::min(1e-9, 1e-14 * std::sqrt(sq))));
  vf least(3.4e38f);
  for (int k = 0; k < hw; k += 8) {
    const cd* in = half + static_cast<int64_t>(k / 8) * hs;
    const cd* r = J.dh->run<false>([in](int i) -> const cd& { return in[i]; }, a, b);
    for (int y = 0; y < hs; ++y) {
      cd v = r[y];
      if (k == 0 && y == 0) v.r = v.r + vd::first(static_cast<double>(mid) * hs * ws);
      const vd a = vsqrt(fmadd(v.r, v.r, v.i * v.i));
      const vf m = a.narrow(), on = m > noise;
      least = vmin(least, m);
      mask_and(on, m).store(amp + y * wp + k);
      select(on, (v.r / a).narrow(), vf(1.0f)).store(Fr + y * wp + k);      // of zero: (1, 0)
      mask_and(on, (v.i / a).narrow()).store(Fi + y * wp + k);
    }
  }
  // The plane's rounding error in a coefficient is some 2^-24 of the root of this.
  // Those of pictures, blurred ones included, stay above 256 times as much.
  const double all = sq + static_cast<double>(mid) * mid * hs * ws;
  float l8[VL];
  least.store(l8);
  return sq > 0.0 && *std::min_element(l8, l8 + VL) < std::sqrt(all) * (256.0 / (1 << 24));
}

void saliency(const Job& J, int im) {
  const int hs = J.hs, ws = J.ws, hw = ws / 2 + 1, n1 = std::max(hs, ws);
  const int64_t wp = round8(ws + 1) + 16;      // slack for full vectors on both sides
  const size_t plane = static_cast<size_t>(round8(hs + 1)) * wp;
  const size_t fwd = 2 * static_cast<size_t>(J.w + 2 * ws + 4 * n1 + 2 * hs * ((hw + 7) / 8));   // in vf
  const size_t vecs = std::max(fwd, static_cast<size_t>(std::max(J.w, ws + 1)) * 2 + 6 * static_cast<size_t>(n1) + 32);
  const size_t need = 7 * plane + vecs * VL + 64;
  Buf<float> big;
  if (need > (1u << 19)) big.resize(need);
  float* at = big.size() ? big.data() : thread_scratch<SalTag, float>(need);
  const auto take = [&](size_t n) { float* p = at; at += n; return p; };
  float* tmp = take(vecs * VL);
  float *small = take(plane) + 8, *Fr = take(plane) + 8, *Fi = take(plane) + 8, *la = take(plane) + 8;
  float *Vr = take(plane) + 8, *Vi = take(plane) + 8, *blur = take(plane) + 8;
  float* amp = small;
  if (spectrum(J, im, nullptr, reinterpret_cast<vd*>(tmp), wp, Fr, Fi, amp)) {
    Buf<double> luma(static_cast<size_t>(J.h) * J.w);
    switch (J.dtype) {
#define FA_CASE(CODE, T) \
      case CODE: exact_luma(static_cast<const T*>(im & 1 ? J.y : J.x) + (im / 2) * J.sn, J.F, J.k, luma.data()); break;
      FA_CASE(FA_U8, unsigned char) FA_CASE(FA_F16, half_t) FA_CASE(FA_BF16, bf16_t) FA_CASE(FA_F32, float)
#undef FA_CASE
    }
    spectrum(J, im, luma.data(), reinterpret_cast<vd*>(tmp), wp, Fr, Fi, amp);
  }
  cv *a = reinterpret_cast<cv*>(tmp), *b = a + n1, *c = b + n1;
  for (int y = 0; y < hs; ++y)
    for (int k = 0; k < hw; k += 8)
      vlog(vf::load(amp + y * wp + k) + vf(LOG_EPS)).store(la + y * wp + k);
  // the other half of the spectrum by symmetry
  const auto mirror = [&](float* p, float sign) {
    for (int y = 0; y < hs; ++y) {
      const float* FA_RESTRICT s = p + (y ? hs - y : 0) * wp;
      float* FA_RESTRICT d = p + y * wp;
      for (int x = hw; x < ws; ++x) d[x] = sign * s[ws - x];
    }
  };
  mirror(Fr, 1.0f); mirror(Fi, -1.0f); mirror(amp, 1.0f); mirror(la, 1.0f);

  const float scale = static_cast<float>(1.0 / (static_cast<double>(hs) * ws));
  float* sum = tmp + 8;
  for (int y = 0; y < hs; ++y) {
    const float *l0 = la + std::max(y - 1, 0) * wp, *l1 = la + y * wp, *l2 = la + std::min(y + 1, hs - 1) * wp;
    for (int x = 0; x < ws; ++x) sum[x] = l0[x] + l1[x] + l2[x];
    sum[-1] = sum[0];
    sum[ws] = sum[ws - 1];
    for (int x = 0; x < ws; x += 8) {
      const vf avg = (vf::load(sum + x - 1) + vf::load(sum + x) + vf::load(sum + x + 1)) * vf(1.0f / 9.0f);
      // exp(log(m + eps) - avg)
      const vf g = vexp(vf(0.0f) - avg) * vf(scale) * (vf::load(amp + y * wp + x) + vf(LOG_EPS));
      (vf::load(Fr + y * wp + x) * g).store(Vr + y * wp + x);
      (vf::load(Fi + y * wp + x) * g).store(Vi + y * wp + x);
    }
  }

  // back: columns, then rows; squared magnitude, blurred along x
  for (int k = 0; k < ws; k += 8) {
    const cv* r = J.fh->run<true>([&](int i) FA_INLINE_LAMBDA {
      return cv{vf::load(Vr + i * wp + k), vf::load(Vi + i * wp + k)}; }, a, b);
    for (int y = 0; y < hs; ++y) { r[y].r.store(Vr + y * wp + k); r[y].i.store(Vi + y * wp + k); }
  }
  for (int y = 0; y < hs; y += 8) {
    const int n = std::min(8, hs - y);
    for (int x = 0; x < ws; x += 8) {
      vf re[8], ie[8];
      lanes_of(Vr + y * wp, wp, n, x, re);
      lanes_of(Vi + y * wp, wp, n, x, ie);
      for (int l = 0; l < 8; ++l) c[x + l] = {re[l], ie[l]};
    }
    const cv* r = J.fw->run<true>([c](int i) -> const cv& { return c[i]; }, a, b);
    vf* p = reinterpret_cast<vf*>(c);
    for (int x = 0; x < ws; ++x) p[x] = fmadd(r[x].r, r[x].r, r[x].i * r[x].i);
    for (int x = 0; x <= ws; x += 8) {
      vf m[8];
      for (int l = 0; l < 8; ++l) {
        m[l] = vf(0.0f);
        if (x + l > ws) continue;
        for (int k = 0; k < WIN; ++k)
          m[l] = fmadd(vf(J.win[k]), p[std::min(std::max(x + l + k - WPAD, 0), ws - 1)], m[l]);
      }
      rows_from(m, blur + y * wp, wp, n, x);
    }
  }
  // along y; extrema; normalised and resized to the full width
  vf lo(3.4e38f), hi(-3.4e38f);
  for (int y = 0; y <= hs; ++y)
    for (int x = 0; x <= ws; x += 8) {
      vf s(0.0f);
      for (int k = 0; k < WIN; ++k)
        s = fmadd(vf(J.win[k]), vf::load(blur + std::min(std::max(y + k - WPAD, 0), hs - 1) * wp + x), s);
      s.store(small + y * wp + x);
      const vf on = first_n(std::min(8, ws + 1 - x));
      lo = vmin(lo, select(on, s, lo));
      hi = vmax(hi, select(on, s, hi));
    }
  float l8[VL], h8[VL];
  lo.store(l8);
  hi.store(h8);
  const float mn = *std::min_element(l8, l8 + VL), mx = *std::max_element(h8, h8 + VL);
  const vf inv(1.0f / std::max(mx - mn, 1e-12f));
  for (int y = 0; y <= hs; ++y)
    for (int x = 0; x <= ws; x += 8)
      ((vf::load(small + y * wp + x) - vf(mn)) * inv).store(small + y * wp + x);
  vf *lanes = reinterpret_cast<vf*>(tmp), *wide = lanes + ws + 1;
  for (int y = 0; y <= hs; y += 8) {
    const int n = std::min(8, hs + 1 - y);
    for (int x = 0; x <= ws; x += 8) {
      vf m[8];
      lanes_of(small + y * wp, wp, n, x, m);
      for (int l = 0; l < std::min(8, ws + 1 - x); ++l) lanes[x + l] = m[l];
    }
    resize_lanes(lanes, J.up_x, wide);
    float* out = J.sal + (static_cast<int64_t>(im) * (hs + 1) + y) * J.spitch;
    for (int x = 0; x < J.w; x += 8) {
      vf m[8];
      for (int l = 0; l < 8; ++l) m[l] = x + l < J.w ? wide[x + l] : vf(0.0f);
      rows_from(m, out, J.spitch, n, x);
    }
  }
}

void pool(const Job& J, int n, int y0, int y1, float c2, float c3, float lambda, double* sums) {
  VSum num, den;
  for (int y = y0; y < y1; ++y) {
    const Taps& t = J.up_y[y];
    const float *s[2][4], *g[2][3];
    for (int side = 0; side < 2; ++side) {
      const int im = 2 * n + side;
      for (int k = 0; k < 4; ++k) s[side][k] = J.sal + (static_cast<int64_t>(im) * (J.hs + 1) + t.i[k]) * J.spitch;
      for (int k = 0; k < 3; ++k) g[side][k] = J.row(im, 0, std::min(std::max(y - 1 + k, 0), J.h - 1));
    }
    const auto w = [&](int k) { return vf(static_cast<float>(t.w[k])); };
    const vf w0 = w(0), w1 = w(1), w2 = w(2), w3 = w(3);
    for (int x = 0; x < J.w; x += VL) {
      vf v[2], m[2];
      for (int side = 0; side < 2; ++side) {
        const float* const* q = s[side];
        v[side] = fmadd(vf::load(q[0] + x), w0, fmadd(vf::load(q[1] + x), w1,
                        fmadd(vf::load(q[2] + x), w2, vf::load(q[3] + x) * w3)));
        m[side] = grad_mag(g[side][0] + x, g[side][1] + x, g[side][2] + x);
      }
      vf q = similar(v[0], v[1], C1) * vsqrt(similar(m[0], m[1], c2));
      if (J.P == 3 && lambda != 0.0f) {
        const vf si = similar(vf::load(J.row(2 * n, 1, y) + x), vf::load(J.row(2 * n + 1, 1, y) + x), c3);
        const vf sq = similar(vf::load(J.row(2 * n, 2, y) + x), vf::load(J.row(2 * n + 1, 2, y) + x), c3);
        const vf sc = si * sq, on = sc > vf(1e-37f);
        q = q * mask_and(on, vexp(vf(lambda) * vlog(select(on, sc, vf(1.0f)))));
      }
      vf wgt = vmax(v[0], v[1]);
      if (x + VL > J.w) {
        const vf on = first_n(J.w - x);
        wgt = mask_and(on, wgt);
        q = mask_and(on, q);
      }
      num.add(q * wgt);
      den.add(wgt);
    }
  }
  sums[0] = num.sum();
  sums[1] = den.sum();
}

int run(const void* x, const void* y, int dtype, int N, int C, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, int f, int hs, int ws, bool cubic, const double* k, double c2, double c3,
        double lambda, const float* win, double* out) {
  Job J{};
  J.I = 2 * N;
  J.P = lambda >= 0.0 && C == 3 ? 3 : 1;
  J.h = (H + f - 1) / f;
  J.w = (W + f - 1) / f;
  J.hs = hs;
  J.ws = ws;
  if (J.h == 1 && J.w == 1) return FA_E_SHAPE;        // PyTorch pairs a 2 x 2 saliency map with it
  J.pitch = round8(J.w) + 2 * PAD;
  J.spitch = round8(J.w);
  J.win = win;
  const std::shared_ptr<const Fft> fh = Fft::get(hs), fw = Fft::get(ws);
  const std::shared_ptr<const FftD> dh = FftD::get(hs), dw = FftD::get(ws);
  J.dh = dh.get();
  J.dw = dw.get();
  J.fh = fh.get();
  J.fw = fw.get();
  for (int d = 0; d < hs; ++d) J.down_y.push_back(resize_taps(d, J.h, hs, cubic));
  for (int d = 0; d < ws; ++d) J.down_x.push_back(resize_taps(d, J.w, ws, cubic));
  for (int d = 0; d < J.h; ++d) J.up_y.push_back(resize_taps(d, hs + 1, J.h, cubic));
  for (int d = 0; d < J.w; ++d) J.up_x.push_back(resize_taps(d, ws + 1, J.w, cubic));
  const Front F = make_front(C, H, W, sc, sh, f, 0, EDGE_CLAMP, J.h, J.w, J.P, k);
  J.x = x;
  J.y = y;
  J.dtype = dtype;
  J.sn = sn;
  J.F = F;
  std::copy(k, k + 4, J.k);

  const size_t np = static_cast<size_t>(J.I) * J.P * J.h * J.pitch;
  Buf<float> mem(np + static_cast<size_t>(J.I) * (hs + 1) * J.spitch);
  J.planes = mem.data();
  J.sal = J.planes + np;

  const int ROWS = 8, groups = (J.h + ROWS - 1) / ROWS;
  std::vector<double> sums(static_cast<size_t>(N) * groups * 2);
  Steps steps;
  steps.add(static_cast<int64_t>(J.I) * groups, [&](int64_t t) {
    const int im = static_cast<int>(t / groups), g = static_cast<int>(t % groups);
    float* scratch = thread_scratch<FrontTag, float>(F.scratch());
    for (int r = ROWS * g; r < std::min(J.h, ROWS * (g + 1)); ++r) {
      float* o[3];
      for (int p = 0; p < J.P; ++p) o[p] = J.row(im, p, r);
      FA_IQA_DISPATCH(dtype, {
        box_row(static_cast<const scalar_t*>(im & 1 ? y : x) + (im / 2) * sn, F, r, scratch, o);
      })
      for (int p = 0; p < J.P; ++p) {
        o[p][-1] = o[p][0];
        for (int64_t i = J.w; i < J.pitch - PAD; ++i) o[p][i] = o[p][J.w - 1];
      }
    }
    return FA_OK;
  });
  steps.add(J.I, [&](int64_t im) { saliency(J, static_cast<int>(im)); });
  steps.add(static_cast<int64_t>(N) * groups, [&](int64_t t) {
    const int g = static_cast<int>(t % groups);
    pool(J, static_cast<int>(t / groups), ROWS * g, std::min(J.h, ROWS * (g + 1)), static_cast<float>(c2),
         static_cast<float>(c3), static_cast<float>(lambda), &sums[2 * t]);
  });
  const int rc = steps.run();
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    double a = 0.0, b = 0.0;
    for (int g = 0; g < groups; ++g) {
      a += sums[2 * (static_cast<size_t>(n) * groups + g)];
      b += sums[2 * (static_cast<size_t>(n) * groups + g) + 1];
    }
    out[n] = b <= 0.0 && a == a ? 1.0 : a / b;         // NaN stays
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// Arguments as fa_iqa_cuda_srsim's.
FA_API int fa_iqa_cpu_srsim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                            int64_t sn, int64_t sc, int64_t sh, int f, int hs, int ws, int cubic,
                            const double* k, double c2, double c3, double lambda, const float* win,
                            double* out) {
  if (!x || !y || !k || !win || !out) return FA_E_ARG;
  if (N < 1 || H < 1 || W < 1 || f < 1 || f > 256 || hs < 1 || ws < 1 || (C != 1 && C != 3)) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, C, H, W, sn, sc, sh, f, hs, ws, cubic != 0, k, c2, c3,
                                 lambda, win, out);)
}

}  // extern "C"
