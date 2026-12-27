// FSIM / FSIMc on the CPU.
//
//   front     per output row: decimation straight from the input (colour
//             transform included); eight rows at a time: half spectrum
//   columns   eight adjacent columns and their mirror images: forward FFT
//             (once), then one orientation's four log-Gabor scales back
//   rows      eight rows: inverse FFTs, phase energy, amplitude
//   select    the exact median of the finest scale's energy
//   pool      phase congruency, gradients, similarity, weighted sums
//
// Columns and rows alternate, two orientations at a time, so the complex
// responses of only half the sixteen filters exist at once. Everything the
// FFTs touch is stored in vectors of eight: lanes are columns in `X` (the
// spectra) and image rows everywhere else.

#include "spectral_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int NS = 4, NO = 4;                  // scales, orientations
constexpr int OP = 2;                          // orientations per pass over the image
constexpr int BINS = 2048, KEY_SHIFT = 18;     // 32 bins per octave of |response|^2 ...
constexpr int KEY_BASE = (127 - 46) << 5;      // ... from 2^-46 up
constexpr float T1 = 0.85f, T2 = 160.0f, T3 = 200.0f, LAMBDA = 0.03f, PC_EPS = 1e-4f;
constexpr float COS_PI_LAMBDA = 0.99556196460308f;
constexpr int PAD = 8;                         // zero columns left (and more right) of a plane row

struct FrontTag { };
struct FftTag { };
struct RowTag { };

FA_INLINE vi key_of(vf q) {
  const vf k = to_float(sar<KEY_SHIFT>(as_int(q)) - vi(KEY_BASE));
  return to_int(vclamp(k, 0.0f, static_cast<float>(BINS - 1)));
}

struct Job {
  int I, P, h, w, hw;           // images, planes per image, small size, w / 2 + 1
  int hg, fg;                   // groups of eight rows / columns
  int64_t pitch;                // floats per row of `planes`
  const float *radial, *spread; // [scale or direction][|fy|][|fx|]
  const Fft *fh, *fw;
  float* planes;                // [image][plane][row + 1][PAD + x], zero borders
  cv *X, *Z;                    // [image][fx / 8][y]; [image][o % OP][scale][y / 8][fx]
  vf *en, *amp, *fine;          // [image][orient][y / 8][x]; [image][..]; [image][o % OP][..]
  uint16_t* hist;               // [image][o % OP][y / 8][BINS]
  float thresh[NO];

  float* plane(int im, int p) const { return planes + (static_cast<int64_t>(im) * P + p) * (h + 2) * pitch; }
  const float* row(int im, int p, int y) const { return plane(im, p) + (y + 1) * pitch + PAD; }
  int64_t gpx() const { return static_cast<int64_t>(hg) * w; }
  cv* response(int im, int o, int s) const { return Z + ((static_cast<int64_t>(im) * OP + o % OP) * NS + s) * gpx(); }
  vf* finest(int im, int o) const { return fine + (static_cast<int64_t>(im) * OP + o % OP) * gpx(); }
  uint16_t* counts(int im, int o, int yg) const { return hist + ((static_cast<int64_t>(im) * OP + o % OP) * hg + yg) * BINS; }
};

// eight image rows, lanes = rows, x and x + 1 ... x + 7
FA_INLINE void rows_to_lanes(const Job& J, int im, int p, int y0, int x, vf (&m)[8]) {
  for (int l = 0; l < 8; ++l) m[l] = y0 + l < J.h ? vf::load(J.row(im, p, y0 + l) + x) : vf(0.0f);
  transpose8(m);
}

template <typename T>
void front(const Job& J, const Front& F, const T* px, int im, int g) {
  float* scratch = thread_scratch<FrontTag, float>(F.scratch());
  for (int y = 8 * g; y < std::min(J.h, 8 * g + 8); ++y) {
    float* out[3];
    for (int p = 0; p < J.P; ++p) {
      float* r = J.plane(im, p) + (y + 1) * J.pitch;
      std::memset(r, 0, sizeof(float) * PAD);
      std::memset(r + PAD + J.w, 0, sizeof(float) * (J.pitch - PAD - J.w));
      out[p] = r + PAD;
    }
    box_row(px, F, y, scratch, out);
  }
  const vf ref(plane_level(px, F));         // the filters have no DC response
  const int n = (J.w + 7) / 8 * 8;
  cv* a = reinterpret_cast<cv*>(thread_scratch<FftTag, float>(static_cast<size_t>(3) * n * 2 * VL));
  cv *b = a + n, *in = b + n;
  for (int x = 0; x < J.w; x += 8) {
    vf m[8];
    rows_to_lanes(J, im, 0, 8 * g, x, m);
    for (int l = 0; l < 8; ++l) in[x + l] = {m[l] - ref, vf(0.0f)};
  }
  const cv* r = J.fw->run<false>([in](int i) -> const cv& { return in[i]; }, a, b);
  for (int fx = 0; fx < J.hw; fx += 8) {
    vf re[8], imv[8];
    for (int l = 0; l < 8; ++l) {
      const bool on = fx + l < J.hw;
      re[l] = on ? r[fx + l].r : vf(0.0f);
      imv[l] = on ? r[fx + l].i : vf(0.0f);
    }
    transpose8(re);
    transpose8(imv);
    cv* o = J.X + (static_cast<int64_t>(im) * J.fg + fx / 8) * (8 * J.hg) + 8 * g;
    for (int l = 0; l < 8; ++l) o[l] = {re[l], imv[l]};
  }
}

void columns(const Job& J, int im, int g, int o) {
  const int h = J.h, w = J.w, wq = J.hw, hq = h / 2 + 1, h8 = 8 * J.hg;
  cv* X = J.X + (static_cast<int64_t>(im) * J.fg + g) * h8;
  cv* a = reinterpret_cast<cv*>(thread_scratch<FftTag, float>(static_cast<size_t>(2) * h8 * 2 * VL));
  cv* b = a + h8;
  if (o == 0) {
    const cv* r = J.fh->run<false>([X](int i) -> const cv& { return X[i]; }, a, b);
    std::memcpy(static_cast<void*>(X), r, sizeof(cv) * h);
  }
  for (int s = 0; s < NS; ++s) {
    const float* rad = J.radial + static_cast<int64_t>(s) * hq * wq + 8 * g;
    cv* Z = J.response(im, o, s);
    for (int mirror = 0; mirror < 2; ++mirror) {
      // direction index of orientation o seen from the quadrant (fx, fy);
      // column w / 2 of an even width is a negative frequency
      const float* up = J.spread + static_cast<int64_t>(mirror ? 4 - o : o) * hq * wq + 8 * g;
      const float* dn = J.spread + static_cast<int64_t>(mirror ? o + 4 : (8 - o) & 7) * hq * wq + 8 * g;
      const float* nup = J.spread + static_cast<int64_t>(4 - o) * hq * wq + 8 * g;
      const float* ndn = J.spread + static_cast<int64_t>(o + 4) * hq * wq + 8 * g;
      const int nyq = !mirror && w % 2 == 0 && w / 2 / 8 == g ? w / 2 % 8 : -1;
      float lane[VL];
      for (int l = 0; l < VL; ++l) lane[l] = l == nyq ? 1.0f : 0.0f;
      const vf is_nyq = vf::load(lane) > vf(0.5f);
      const auto load = [&](int i) FA_INLINE_LAMBDA {
        const bool neg_y = 2 * i >= h + (h & 1) || i == 0;          // fy = 0 goes with "up"
        const int64_t at = static_cast<int64_t>(2 * i > h ? h - i : i) * wq;
        vf sp = vf::load((neg_y ? up : dn) + at);
        if (nyq >= 0) sp = select(is_nyq, vf::load((neg_y ? nup : ndn) + at), sp);
        const vf f = vf::load(rad + at) * sp;
        const cv& v = X[mirror && i ? h - i : i];
        return cv{v.r * f, mirror ? fnmadd(v.i, f, vf(0.0f)) : v.i * f};
      };
      const cv* r = J.fh->run<true>(load, a, b);
      for (int yg = 0; yg < J.hg; ++yg) {
        vf re[8], imv[8];
        for (int l = 0; l < 8; ++l) {
          const bool on = 8 * yg + l < h;
          re[l] = on ? r[8 * yg + l].r : vf(0.0f);
          imv[l] = on ? r[8 * yg + l].i : vf(0.0f);
        }
        transpose8(re);
        transpose8(imv);
        cv* out = Z + static_cast<int64_t>(yg) * w;
        for (int l = 0; l < 8; ++l) {
          const int fx = 8 * g + l;
          if (fx >= J.hw || (mirror && (fx == 0 || 2 * fx == w))) continue;
          out[mirror ? w - fx : fx] = {re[l], imv[l]};
        }
      }
    }
  }
}

void rows(const Job& J, int im, int yg, int o) {
  const int w = J.w;
  cv* a = reinterpret_cast<cv*>(thread_scratch<FftTag, float>(static_cast<size_t>(NS + 1) * w * 2 * VL));
  cv* spare = a + static_cast<int64_t>(NS) * w;
  const cv* r[NS];
  for (int s = 0; s < NS; ++s) {
    const cv* in = J.response(im, o, s) + static_cast<int64_t>(yg) * w;
    cv* own = a + static_cast<int64_t>(s) * w;
    cv* res = J.fw->run<true>([in](int i) -> const cv& { return in[i]; }, own, spare);
    if (res == spare) spare = own;                  // keep the result, recycle the other
    r[s] = res;
  }
  vf* en = J.en + (static_cast<int64_t>(im) * NO + o) * J.gpx() + static_cast<int64_t>(yg) * w;
  vf* am = J.amp + static_cast<int64_t>(im) * J.gpx() + static_cast<int64_t>(yg) * w;
  vf* fine = J.finest(im, o) + static_cast<int64_t>(yg) * w;
  uint16_t* hist = J.counts(im, o, yg);
  std::memset(hist, 0, sizeof(uint16_t) * BINS);
  const int lanes = std::min(8, J.h - 8 * yg);
  for (int x = 0; x < w; ++x) {
    const cv r0 = r[0][x], r1 = r[1][x], r2 = r[2][x], r3 = r[3][x];
    const vf q0 = fmadd(r0.r, r0.r, r0.i * r0.i), q1 = fmadd(r1.r, r1.r, r1.i * r1.i);
    const vf q2 = fmadd(r2.r, r2.r, r2.i * r2.i), q3 = fmadd(r3.r, r3.r, r3.i * r3.i);
    const vf an = (vsqrt(q0) + vsqrt(q1)) + (vsqrt(q2) + vsqrt(q3));
    const vf e = (r0.r + r1.r) + (r2.r + r3.r), d = (r0.i + r1.i) + (r2.i + r3.i);
    const vf m2 = fmadd(e, e, d * d);
    const vf inv = vf(1.0f) / (vsqrt(m2) + vf(PC_EPS));
    const vf me = e * inv, mo = d * inv;
    const vf cross = (vabs(r0.r * mo - r0.i * me) + vabs(r1.r * mo - r1.i * me)) +
                     (vabs(r2.r * mo - r2.i * me) + vabs(r3.r * mo - r3.i * me));
    en[x] = m2 * inv - cross;
    am[x] = o == 0 ? an : am[x] + an;
    fine[x] = q0;
    const vi kv = key_of(q0);
    int32_t key[VL];
    std::memcpy(key, &kv, sizeof key);
    for (int l = 0; l < lanes; ++l) ++hist[key[l]];
  }
}

// Exact median of a `fine` map (mean of the middle two if even).
double median(const Job& J, int im, int o) {
  const int64_t n = static_cast<int64_t>(J.h) * J.w, k1 = (n - 1) / 2, k2 = n / 2;
  std::vector<uint32_t> hist(BINS, 0u);
  for (int g = 0; g < J.hg; ++g) {
    const uint16_t* h = J.counts(im, o, g);
    for (int b = 0; b < BINS; ++b) hist[b] += h[b];
  }
  int64_t below = 0;
  int b1 = 0;
  while (b1 < BINS - 1 && below + hist[b1] <= k1) below += hist[b1++];
  int b2 = b1;
  for (int64_t c = below + hist[b1]; b2 < BINS - 1 && c <= k2;) c += hist[++b2];
  std::vector<float> list;
  list.reserve(static_cast<size_t>(hist[b1]) + hist[b2]);
  const vf lo(static_cast<float>(b1)), hi(static_cast<float>(b2));
  const vf* fine = J.finest(im, o);
  for (int g = 0; g < J.hg; ++g) {
    const int all = (1 << std::min(8, J.h - 8 * g)) - 1;
    for (int x = 0; x < J.w; ++x) {
      const vf v = fine[static_cast<int64_t>(g) * J.w + x], k = to_float(key_of(v));
      int m = movemask(mask_and(v >= vf(0.0f), mask_and(k >= lo, k <= hi))) & all;     // no NaN
      if (!m) continue;
      float t[VL];
      v.store(t);
      for (int l = 0; m; ++l, m >>= 1) if (m & 1) list.push_back(t[l]);
    }
  }
  if (list.empty()) return 0.0;
  const size_t r1 = static_cast<size_t>(std::min<int64_t>(k1 - below, static_cast<int64_t>(list.size()) - 1));
  std::nth_element(list.begin(), list.begin() + r1, list.end());
  const double v1 = list[r1];
  double v2 = v1;
  if (k2 != k1 && r1 + 1 < list.size()) v2 = *std::min_element(list.begin() + r1 + 1, list.end());
  return 0.5 * (v1 + v2);
}

void pool(const Job& J, const float* thresh, int n, int yg, double* sums) {
  const int w = J.w, w8 = (w + 7) / 8 * 8;
  float* pc = thread_scratch<RowTag, float>(static_cast<size_t>(16) * w8);
  for (int side = 0; side < 2; ++side) {
    const int im = 2 * n + side;
    const int64_t at = static_cast<int64_t>(yg) * w;
    const vf* am = J.amp + static_cast<int64_t>(im) * J.gpx() + at;
    const vf* en = J.en + static_cast<int64_t>(im) * NO * J.gpx() + at;
    for (int x = 0; x < w; x += 8) {
      vf m[8];
      for (int l = 0; l < 8; ++l) {
        if (x + l >= w) { m[l] = vf(0.0f); continue; }
        vf e(0.0f);
        for (int o = 0; o < NO; ++o)
          e += vmax(en[o * J.gpx() + x + l] - vf(thresh[im * NO + o]), vf(0.0f));
        const vf a = am[x + l], on = a > vf(0.0f);
        m[l] = mask_and(on, e / select(on, a, vf(1.0f)));
      }
      transpose8(m);
      for (int l = 0; l < 8; ++l) m[l].store(pc + static_cast<int64_t>(8 * side + l) * w8 + x);
    }
  }
  VSum num, den;
  for (int y = 8 * yg; y < std::min(J.h, 8 * yg + 8); ++y) {
    const float *p1 = pc + static_cast<int64_t>(y - 8 * yg) * w8, *p2 = p1 + static_cast<int64_t>(8) * w8;
    const float *a = J.row(2 * n, 0, y), *b = J.row(2 * n + 1, 0, y);
    for (int x = 0; x < w; x += VL) {
      const vf c1 = vf::load(p1 + x), c2 = vf::load(p2 + x);
      const vf g1 = grad_mag(a + x - J.pitch, a + x, a + x + J.pitch);
      const vf g2 = grad_mag(b + x - J.pitch, b + x, b + x + J.pitch);
      vf s = similar(c1, c2, T1) * similar(g1, g2, T2);
      if (J.P == 3) {
        const vf si = similar(vf::load(J.row(2 * n, 1, y) + x), vf::load(J.row(2 * n + 1, 1, y) + x), T3);
        const vf sq = similar(vf::load(J.row(2 * n, 2, y) + x), vf::load(J.row(2 * n + 1, 2, y) + x), T3);
        const vf q = si * sq, m = vabs(q), on = m > vf(1e-37f);
        const vf t = mask_and(on, vexp(vf(LAMBDA) * vlog(select(on, m, vf(1.0f)))));
        s = s * select(q < vf(0.0f), t * vf(COS_PI_LAMBDA), t);
      }
      vf wgt = vmax(c1, c2);                       // zero past the row's end
      if (x + VL > w) wgt = mask_and(first_n(w - x), wgt);
      num.add(s * wgt);
      den.add(wgt);
    }
  }
  sums[0] = num.sum();
  sums[1] = den.sum();
}

int run(const void* x, const void* y, int dtype, int N, int C, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, int f, int chroma, const double* k, const double* noise, const float* radial,
        const float* spread, double* out) {
  Job J{};
  J.I = 2 * N;
  J.P = chroma ? 3 : 1;
  J.h = (H + f - 1) / f;
  J.w = (W + f - 1) / f;
  J.hw = J.w / 2 + 1;
  J.hg = (J.h + 7) / 8;
  J.fg = (J.hw + 7) / 8;
  J.pitch = (J.w + 7) / 8 * 8 + 2 * PAD;
  J.radial = radial;
  J.spread = spread;
  const std::shared_ptr<const Fft> fh = Fft::get(J.h), fw = Fft::get(J.w);
  J.fh = fh.get();
  J.fw = fw.get();
  const Front F = make_front(C, H, W, sc, sh, f, f - 1 - f / 2, EDGE_ZERO, J.h, J.w, J.P, k);

  // one allocation: malloc then keeps it between calls instead of unmapping
  const size_t np = static_cast<size_t>(J.I) * J.P * (J.h + 2) * J.pitch;
  const size_t nx = static_cast<size_t>(J.I) * J.fg * J.hg * 8 * 2 * VL;
  const size_t nz = static_cast<size_t>(J.I) * OP * NS * J.gpx() * 2 * VL, nm = static_cast<size_t>(J.I) * J.gpx() * VL;
  const size_t nh = static_cast<size_t>(J.I) * OP * J.hg * BINS / 2;
  Buf<float> mem((np + 15) / 16 * 16 + nx + nz + (NO + 1 + OP) * nm + nh);
  float* at = mem.data();
  const auto take = [&](size_t n) { float* p = at; at += n; return p; };
  J.X = reinterpret_cast<cv*>(take(nx));
  J.Z = reinterpret_cast<cv*>(take(nz));
  J.en = reinterpret_cast<vf*>(take(NO * nm));
  J.amp = reinterpret_cast<vf*>(take(nm));
  J.fine = reinterpret_cast<vf*>(take(OP * nm));
  J.hist = reinterpret_cast<uint16_t*>(take(nh));
  J.planes = take(np);
  for (int im = 0; im < J.I; ++im)
    for (int p = 0; p < J.P; ++p) {
      std::memset(J.plane(im, p), 0, sizeof(float) * J.pitch);
      std::memset(J.plane(im, p) + (J.h + 1) * J.pitch, 0, sizeof(float) * J.pitch);
    }

  std::vector<float> thresh(static_cast<size_t>(J.I) * NO);
  std::vector<double> sums(static_cast<size_t>(N) * J.hg * 2);
  Steps steps;
  steps.add(static_cast<int64_t>(J.I) * J.hg, [&](int64_t t) {
    const int im = static_cast<int>(t / J.hg), g = static_cast<int>(t % J.hg);
    FA_IQA_DISPATCH(dtype, {
      front(J, F, static_cast<const scalar_t*>(im & 1 ? y : x) + (im / 2) * sn, im, g);
    })
    return FA_OK;
  });
  const auto threshold = [&](int o0, int64_t t) {
    const int im = static_cast<int>(t / OP), o = o0 + static_cast<int>(t % OP);
    thresh[static_cast<size_t>(im) * NO + o] = static_cast<float>(noise[o] * std::sqrt(median(J, im, o)));
  };
  for (int o0 = 0; o0 < NO; o0 += OP) {
    // the medians of a pass go with the columns of the next
    const int64_t before = o0 ? static_cast<int64_t>(J.I) * OP : 0;
    steps.add(before + static_cast<int64_t>(J.I) * J.fg, [&, o0, before](int64_t t) {
      if (t < before) return threshold(o0 - OP, t);
      t -= before;
      for (int o = o0; o < o0 + OP; ++o) columns(J, static_cast<int>(t / J.fg), static_cast<int>(t % J.fg), o);
    });
    steps.add(static_cast<int64_t>(J.I) * J.hg, [&, o0](int64_t t) {
      for (int o = o0; o < o0 + OP; ++o) rows(J, static_cast<int>(t / J.hg), static_cast<int>(t % J.hg), o);
    });
  }
  steps.add(static_cast<int64_t>(J.I) * OP, [&](int64_t t) { threshold(NO - OP, t); });
  steps.add(static_cast<int64_t>(N) * J.hg, [&](int64_t t) {
    pool(J, thresh.data(), static_cast<int>(t / J.hg), static_cast<int>(t % J.hg), &sums[2 * t]);
  });
  const int rc = steps.run();
  if (rc != FA_OK) return rc;
  for (int n = 0; n < N; ++n) {
    double a = 0.0, b = 0.0;
    for (int g = 0; g < J.hg; ++g) {
      a += sums[2 * (static_cast<size_t>(n) * J.hg + g)];
      b += sums[2 * (static_cast<size_t>(n) * J.hg + g) + 1];
    }
    out[n] = b > 0.0 ? a / b : std::nan("");
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// Arguments as fa_iqa_cuda_fsim's; radial is [scale][|fy|][|fx|] and spread
// [direction][|fy|][|fx|], (h/2+1) x (w/2+1) each plus 8 floats of slack.
FA_API int fa_iqa_cpu_fsim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                           int64_t sn, int64_t sc, int64_t sh, int f, int chroma, const double* k,
                           const double* noise, const float* radial, const float* spread, double* out) {
  if (!x || !y || !k || !noise || !radial || !spread || !out) return FA_E_ARG;
  if (N < 1 || H < 1 || W < 1 || f < 1 || f > 256 || (C != 1 && C != 3) || (chroma && C != 3)) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  if ((W + f - 1) / f > 8191) return FA_E_SHAPE;       // uint16 histogram counts
  using namespace fa::iqa;
  const size_t px = static_cast<size_t>((H + f - 1) / f) * ((W + f - 1) / f);
  FA_IQA_TRY(return in_chunks(N, 2 * px * (chroma ? 112 : 104) + 1, [&](int n, int m) {
    return run(image_at(x, dtype, sn, n), image_at(y, dtype, sn, n), dtype, m, C, H, W, sn, sc, sh, f, chroma,
               k, noise, radial, spread, out + n);
  });)
}

}  // extern "C"
