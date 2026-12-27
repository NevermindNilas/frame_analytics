// VIFp on the CPU: column strips, everything between the input and the sums in
// L1.
//
// A task owns a strip of columns of one plane and slides down it. A row's
// horizontal sums of the five moments go into a ring of KW rows a strip wide
// (22 KiB for the 17-tap window); the vertical taps and the GSM fit then read
// only that ring. The next scale's prefilter shares the loaded rows, so the
// planes written are the pyramid levels below the first.
//
// Same arithmetic as vifp.cu: exact differences of uncentred float32 moments
// through one FMA, and the logarithms folded into products.

#include "vifiw_cpu.h"
#include "vifiw_taps.h"

#include <cfloat>

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_SCALES = 4;
constexpr int M = 2;                 // vectors per filter step

template <int K> struct VifTap {      // no lambda: MSVC will not pass a local constant on as K
  FA_INLINE vf operator()(int j) const { return vf(vif_tap<K>(j)); }
};
template <int KW> struct Strip { static constexpr int W = KW >= 17 ? 64 : 128; };

// Vertical taps ending on ring slot I. The slots' addresses are then constant
// offsets from one base register; 17 row pointers would not fit the register
// file.
template <int KW, int I>
void vertical(const float* FA_RESTRICT ring, int n, float* FA_RESTRICT out) {
  constexpr int SW = Strip<KW>::W, ROW = 5 * SW;
  for (int q = 0; q < 5; ++q) {
    const float* b = ring + q * SW;
    float* o = out + q * SW;
    for (int c = 0; c < n; c += M * VL) {
      vf s[M];
      fir<KW, M>(s, [&](int j, int i) { return vf::load(b + ((I + 1 + j) % KW) * ROW + c + i * VL); },
                 VifTap<KW>());
      for (int i = 0; i < M; ++i) s[i].store(o + c + i * VL);
    }
  }
}
typedef void (*vertical_fn)(const float*, int, float*);
template <int KW, size_t... I>
const vertical_fn* vertical_table(std::index_sequence<I...>) {
  static const vertical_fn t[] = {&vertical<KW, static_cast<int>(I)>...};
  return t;
}

// VL positions of which some have variances too large for the products in
// fit_row: a power of two f brings D to [1/4, 1/2), and the logarithms of large
// terms are summed factor by factor.
void far_fit(const float* m, int stride, vf outside, const VifUnit& k, LogSum& num, LogSum& den) {
  const vf scale(k.scale), zero(0.0f), one(1.0f), big(VIF_BIG), most(FLT_MAX);
  const vf mx = vf::load(m), my = vf::load(m + stride);
  const vf exx = vf::load(m + 2 * stride), eyy = vf::load(m + 3 * stride), exy = vf::load(m + 4 * stride);
  const vf e = fmadd(vf(k.e_rel), exx, vf(k.e_abs));
  const vf sxx = fnmadd(mx, mx, exx) * scale;
  const vf syy = fnmadd(my, my, eyy) * scale;
  const vf sxy = fnmadd(mx, my, exy) * scale;
  const vf D = sxx + e;
  const vf f = as_float(vi(0x7e000000) - (as_int(D) & vi(0x7f800000)));
  const vf d = D * f, g = sxy * f;
  const vf dM = d * fmadd(vf(k.noise), d, vmax(fnmadd(g, sxy, syy * d), e * d));
  const vf ggs = g * (g * sxx);
  const vf no_x = mask_or(sxx < e, outside);
  const vf a = mask_out(no_x, sxx * vf(k.inv_noise));
  const vf b = mask_out(mask_or(no_x, mask_or(syy < e, sxy < zero)), ggs / dM);
  const vf big_a = a > big, big_b = b > big;
  den.renorm();
  den.mul(select(big_a, vmin(sxx, most), one));
  den.mul(select(big_a, vf(k.inv_noise), one));
  den.add(mask_out(big_a, a));
  num.renorm();
  num.mul(select(big_b, ggs, one));
  num.mul(select(big_b, one / dM, one));
  num.add(mask_out(big_b, b));
  // the squares themselves left float32: the score is NaN
  num.q = select(mask_or(mask_and(big_a, sxx > most), mask_and(big_b, ggs > most)), vf(NAN), num.q);
}

// The GSM fit for one row of moments. n positions; `m` holds five rows of
// `stride` floats, readable to a multiple of 4 VL.
FA_INLINE void fit_row(const float* FA_RESTRICT m, int stride, int n, const VifConsts& k,
                       LogSum& num_, LogSum& den_) {
  LogSum num = num_, den = den_;
  const vf scale(k.low.scale), e_abs(k.low.e_abs), e_rel(k.low.e_rel), zero(0.0f);
  const vf noise(k.low.noise), inv_noise(k.low.inv_noise), limit(k.limit);
  for (int c0 = 0; c0 < n; c0 += 4 * VL) {
    vf a[4], b[4], top = limit;
    for (int i = 0; i < 4; ++i) {
      const int c = c0 + i * VL;
      const vf mx = vf::load(m + c), my = vf::load(m + stride + c);
      const vf exx = vf::load(m + 2 * stride + c), eyy = vf::load(m + 3 * stride + c);
      const vf exy = vf::load(m + 4 * stride + c);
      const vf e = fmadd(e_rel, exx, e_abs);
      const vf sxx = fnmadd(mx, mx, exx) * scale;
      const vf syy = fnmadd(my, my, eyy) * scale;
      const vf sxy = fnmadd(mx, my, exy) * scale;
      // NaN counts, as in the definition
      const vf outside = from_n(n - c), no_x = mask_or(sxx < e, outside);
      const vf no_xy = mask_or(no_x, mask_or(syy < e, sxy < zero));
      // g = sxy / D, sv = max(syy - g sxy, e), a = g^2 sxx / (sv + noise)
      const vf D = sxx + e, s2 = sxy * sxy;
      const vf M = fmadd(noise, D, vmax(fnmadd(sxy, sxy, syy * D), e * D));
      a[i] = mask_out(no_x, sxx * inv_noise);
      b[i] = mask_out(no_xy, s2 * sxx / (D * M));
      top = vmax(mask_out(outside, vmax(syy, sxx)), top);      // skips NaN
    }
    if (movemask(top > limit) == 0) {
      for (int i = 0; i < 4; ++i) {
        den.add(a[i]);
        num.add(b[i]);
      }
    } else {
      LogSum p = num, q = den;                        // num and den stay in registers
      for (int i = 0; i < 4; ++i) {
        const int c = c0 + i * VL;
        far_fit(m + c, stride, from_n(n - c), k.high, p, q);
      }
      num = p;
      den = q;
    }
    den.renorm();
    num.renorm();
  }
  num_ = num;
  den_ = den;
}

// Columns [c0, c1), rows [y0, y1) of one plane, both even at the start. Hn, Wn:
// the next level's size, 0 for none.
template <typename T, int KW>
void strip(const T* px, const T* py, int64_t stride, int H, int W, int c0, int c1, int y0,
           int y1, const VifConsts& k, float* nx, float* ny, int Hn, int Wn, double* sums) {
  constexpr int SW = Strip<KW>::W, HALO = KW - 1, KD = KW > 3 ? KW / 2 + 1 : 3;
  constexpr int LINE = SW + HALO + M * VL;          // vector reads run past the end
  constexpr int DW = SW / 2, HL = DW + 2 * VL + M * VL;   // HL: a line's even (odd) samples
  constexpr int ROW = 5 * LINE + 4 * HL;            // x, y, xx, yy, xy; x and y split
  struct Tag {};
  float* mem = thread_scratch<Tag, float>(static_cast<size_t>(KW) * 5 * SW + 2 * ROW + 5 * SW +
                                          KD * 2 * DW);
  float* ring = mem;
  float* rows = ring + static_cast<size_t>(KW) * 5 * SW;
  float* mom = rows + 2 * ROW;
  float* dring = mom + 5 * SW;
  const vertical_fn* vt = vertical_table<KW>(std::make_index_sequence<KW>());
  const VifTap<KW> tap;
  const VifTap<KD> dtap;

  const int cols = std::min(c1, W - HALO) - c0;      // moment positions; may be <= 0
  const int dcols = nx ? std::min((c1 + 1) / 2, Wn) - c0 / 2 : 0;
  const int in = std::min(SW + HALO, W - c0);
  LogSum num, den;
  std::memset(rows, 0, sizeof(float) * 2 * ROW);

  // Load row r, then filter row r - 1: the filters' unaligned loads must not
  // meet stores that are still on their way to L1.
  const int end = std::min(y1 + HALO, H);
  for (int r = y0, slot = 0, ds = 0; r <= end; ++r) {
    if (r < end) {
      const T* rx = px + r * stride + c0;
      const T* ry = py + r * stride + c0;
      for (int b = 0; b < in * static_cast<int>(sizeof(T)) + 63; b += 64) {   // a strip defeats the stream prefetcher
        FA_PREFETCH(reinterpret_cast<const char*>(rx + 6 * stride) + b);
        FA_PREFETCH(reinterpret_cast<const char*>(ry + 6 * stride) + b);
      }
      float* line = rows + (r & 1) * ROW;
      row_f32(rx, in, line);
      row_f32(ry, in, line + LINE);
      if (cols > 0)
        for (int c = 0; c < cols + HALO; c += VL) {
          const vf x = vf::load(line + c), y = vf::load(line + LINE + c);
          (x * x).store(line + 2 * LINE + c);
          (y * y).store(line + 3 * LINE + c);
          (x * y).store(line + 4 * LINE + c);
        }
      if (dcols > 0)
        for (int q = 0; q < 2; ++q)
          for (int c = 0; c < dcols + KD / 2; c += VL) {
            float* half = line + 5 * LINE + 2 * q * HL;
            vf even, odd;
            split2(line + q * LINE + 2 * c, even, odd);
            even.store(half + c);
            odd.store(half + HL + c);
          }
    }
    if (r == y0) continue;
    const float* line = rows + ((r - 1) & 1) * ROW;
    if (cols > 0) {
      for (int q = 0; q < 5; ++q) {
        const float* p = line + q * LINE;
        float* o = ring + (slot * 5 + q) * SW;
        for (int c = 0; c < cols; c += M * VL) {
          vf s[M];
          fir<KW, M>(s, [&](int j, int i) { return vf::load(p + c + j + i * VL); }, tap);
          for (int i = 0; i < M; ++i) s[i].store(o + c + i * VL);
        }
      }
      if (r - 1 >= y0 + HALO) {
        vt[slot](ring, cols, mom);
        fit_row(mom, SW, cols, k, num, den);
      }
    }
    if (dcols > 0) {
      // prefilter for the next scale, only the samples it keeps
      for (int q = 0; q < 2; ++q) {
        const float* p = line + 5 * LINE + 2 * q * HL;
        float* o = dring + (ds * 2 + q) * DW;
        for (int c = 0; c < dcols; c += M * VL) {
          vf s[M];
          fir<KD, M>(s, [&](int j, int i) {
            return vf::load(p + (j & 1) * HL + c + j / 2 + i * VL);
          }, dtap);
          for (int i = 0; i < M; ++i) s[i].store(o + c + i * VL);
        }
      }
      const int first = r - 1 - (KD - 1);
      if (first >= y0 && first < y1 && !(first & 1) && first / 2 < Hn) {
        for (int q = 0; q < 2; ++q) {
          const float* d[KD];
          for (int j = 0; j < KD; ++j) d[j] = dring + (((ds + 1 + j) % KD) * 2 + q) * DW;
          float* o = (q ? ny : nx) + static_cast<int64_t>(first / 2) * Wn + c0 / 2;
          for (int c = 0; c < dcols; c += M * VL) {
            vf s[M];
            fir<KD, M>(s, [&](int j, int i) { return vf::load(d[j] + c + i * VL); }, dtap);
            for (int i = 0; i < M && c + i * VL < dcols; ++i) {
              if (c + (i + 1) * VL <= dcols) s[i].store(o + c + i * VL);
              else store_n(s[i], o + c + i * VL, dcols - c - i * VL);
            }
          }
        }
      }
      ds = ds + 1 == KD ? 0 : ds + 1;
    }
    slot = slot + 1 == KW ? 0 : slot + 1;
  }
  sums[0] = num.sum();
  sums[1] = den.sum();
}

template <typename T>
bool same(const T* a, const T* b, int64_t n) {
  for (int64_t i = 0; i < n; ++i)
    if (!(static_cast<float>(a[i]) == static_cast<float>(b[i]))) return false;
  return true;
}

int div_up(int a, int b) { return (a + b - 1) / b; }

struct View { int N, C, H, W; int64_t sn, sc, sh; };

// Both only ever run to the end for an image pair that needs them: the first
// stops at the first difference, the second is for images without variance or
// with NaN.
template <typename T>
bool identical(const T* x, const T* y, const View& v, int n) {
  for (int c = 0; c < v.C; ++c)
    for (int r = 0; r < v.H; ++r) {
      const int64_t o = n * v.sn + c * v.sc + r * v.sh;
      if (!same(x + o, y + o, v.W)) return false;
    }
  return true;
}
template <typename T>
double mean_difference(const T* x, const T* y, const View& v, int n) {
  double s = 0.0;
  for (int c = 0; c < v.C; ++c)
    for (int r = 0; r < v.H; ++r) {
      const int64_t o = n * v.sn + c * v.sc + r * v.sh;
      for (int i = 0; i < v.W; ++i)
        s += static_cast<double>(static_cast<float>(x[o + i])) - static_cast<float>(y[o + i]);
    }
  return s / (static_cast<double>(v.C) * v.H * v.W);
}

template <typename T>
void scale_task(int kw, const T* x, const T* y, int64_t stride, int H, int W, int c0, int c1, int y0,
                int y1, const VifConsts& k, float* nx, float* ny, int Hn, int Wn, double* sums) {
  if (kw == 17) strip<T, 17>(x, y, stride, H, W, c0, c1, y0, y1, k, nx, ny, Hn, Wn, sums);
  else if (kw == 9) strip<T, 9>(x, y, stride, H, W, c0, c1, y0, y1, k, nx, ny, Hn, Wn, sums);
  else if (kw == 5) strip<T, 5>(x, y, stride, H, W, c0, c1, y0, y1, k, nx, ny, Hn, Wn, sums);
  else strip<T, 3>(x, y, stride, H, W, c0, c1, y0, y1, k, nullptr, nullptr, 0, 0, sums);
}

template <typename T>
int run(const T* x, const T* y, const View& v, const VifConsts& k, double L, int m, double* out) {
  Buf<int> live(v.N);
  int nl = 0;
  for (int n = 0; n < v.N; ++n) {
    if (identical(x, y, v, n)) out[n] = 1.0;
    else live[nl++] = n;
  }
  if (!nl) return FA_OK;
  Buf<double> num(nl), den(nl), sums;
  for (int i = 0; i < nl; ++i) num[i] = den[i] = 0.0;
  Buf<float> level[2];
  const int planes = nl * v.C;
  double terms = 0.0;
  int h = v.H, w = v.W;
  for (int s = 0; s < m; ++s) {
    const int kw = (1 << (m - s)) + 1;
    if (h < kw || w < kw) return FA_E_SHAPE;
    terms += static_cast<double>(v.C) * (h - kw + 1) * (w - kw + 1);
    const int kd = kw / 2 + 1, sw = kw >= 17 ? 64 : 128;
    const int hn = s + 1 < m ? (h - kd) / 2 + 1 : 0, wn = s + 1 < m ? (w - kd) / 2 + 1 : 0;
    const int64_t cur = static_cast<int64_t>(h) * w, next = static_cast<int64_t>(hn) * wn;
    float* nxt = nullptr;
    if (next) {
      level[(s + 1) & 1].resize(2 * planes * next);
      nxt = level[(s + 1) & 1].data();
    }
    const float* lev = level[s & 1].data();
    // Strips are cut into segments only for the sake of an even load; a cut
    // repeats the horizontal pass of kw - 1 rows.
    const int strips = (w + sw - 1) / sw;
    int segs = 1;
    while (planes * strips * segs < 12 * num_threads() && h / (segs + 1) >= 3 * kw) ++segs;
    const int seg = (div_up(h, segs) + 1) & ~1, tiles = strips * segs;
    sums.resize(2 * static_cast<size_t>(planes) * tiles);
    const int rc = parallel_for(static_cast<int64_t>(planes) * tiles, [&](int64_t t) {
      const int p = static_cast<int>(t / tiles), i = static_cast<int>(t % tiles);
      const int c0 = i / segs * sw, c1 = std::min(w, c0 + sw);
      const int y0 = i % segs * seg, y1 = std::min(h, y0 + seg);
      if (y0 >= y1) { sums[2 * t] = sums[2 * t + 1] = 0.0; return; }
      float* nx = nxt ? nxt + p * next : nullptr;
      float* ny = nxt ? nxt + (planes + p) * next : nullptr;
      if (s == 0) {
        const int64_t o = live[p / v.C] * v.sn + (p % v.C) * v.sc;
        scale_task(kw, x + o, y + o, v.sh, h, w, c0, c1, y0, y1, k, nx, ny, hn, wn, &sums[2 * t]);
      } else {
        scale_task(kw, lev + p * cur, lev + (planes + p) * cur, w, h, w, c0, c1, y0, y1, k, nx, ny,
                   hn, wn, &sums[2 * t]);
      }
    });
    if (rc != FA_OK) return rc;
    for (int64_t t = 0; t < static_cast<int64_t>(planes) * tiles; ++t) {
      num[t / tiles / v.C] += sums[2 * t];
      den[t / tiles / v.C] += sums[2 * t + 1];
    }
    h = hn;
    w = wn;
  }
  const double tiny = 1e-12 * terms, inv_ln2 = 1.4426950408889634;
  for (int i = 0; i < nl; ++i) {
    const double a = num[i] * inv_ln2, b = den[i] * inv_ln2;
    if (b > tiny) out[live[i]] = a / b;
    else if (std::isnan(b) && mean_difference(x, x, v, live[i]) == 0.0) out[live[i]] = NAN;     // x is finite, x^2 is not
    else out[live[i]] = a <= tiny && std::fabs(mean_difference(x, y, v, live[i])) <= 1e-6 * L ? 1.0 : 0.0;
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// sn, e_abs: noise variance and absolute floor in the input's units squared.
// out: N doubles.
FA_API int fa_iqa_cpu_vifp(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                           int64_t sn_, int64_t sc, int64_t sh, double sn, double e_abs, double e_rel,
                           double L, int num_scales, double* out) {
  using namespace fa::iqa;
  if (!x || !y || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || num_scales < 1 || num_scales > MAX_SCALES) return FA_E_SHAPE;
  const View v{N, C, H, W, sn_, sc, sh};
  VifConsts k;
  if (!vif_consts(sn, e_abs, e_rel, k)) return FA_E_ARG;
  FA_IQA_TRY(FA_IQA_DISPATCH(dtype, {
    return run(static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), v, k, L, num_scales, out);
  }) return FA_OK;)
}

}  // extern "C"
