// IW-SSIM on the CPU (block-GSM information weights, 3x3 blocks plus parent).
//
//   reduce   lo[i+1] from lo[i]; lo[0] is the input
//   parent   the reference's detail bands that serve as a parent, stored
//   cov      covariance of the reference's neighbourhood vectors
//   solve    its eigenvalues and pseudo-inverse
//   score    contrast-structure times information weight, summed
//
// The detail bands hi[i] = lo[i] - up(lo[i+1]) are formed row by row where they
// are needed; cov and score work in column strips whose rings stay in L1.
//
// Same arithmetic as iw_ssim.cu: moments of x + y and d = x - y, dyadic pyramid
// taps, and the quadratic form through a triangular factor.

#include "vifiw_cpu.h"

#include <cfloat>
#include <iterator>

namespace fa {
namespace iqa {
namespace {

constexpr int MAX_SCALES = 8;
constexpr int KW = 11, HALO = KW - 1;
constexpr int M = 2;                              // vectors per filter step
constexpr int SW = 128;                           // columns per score strip
constexpr int CW = 480;                           // columns per covariance strip
constexpr int NC = 55;                            // upper triangle of the 10 x 10 covariance
constexpr int NLAG = 13;
constexpr float EPS = 1.1920928955078125e-07f;    // the definition's guards, for float32

struct Level {
  int h, w;
  Buf<float> lo[2];                               // x, y; all planes
  Buf<float> par;                                 // x's detail band, if it is a parent
};

struct Gsm {
  float tri[NC], lam[10], top;
  bool parent;
};

struct Consts {
  float tap[KW / 2 + 1];                          // tap |j - 5| = d of the Gaussian
  float c2, isn;                                  // 2 C2; 1 / noise variance
  double c1, c2d, sn;
};

int div_up(int a, int b) { return (a + b - 1) / b; }
int reflect(int i, int n) {
  i = i < 0 ? -i : i;
  return i >= n ? 2 * (n - 1) - i : i;
}
// a coarse index as the zero-insertion upsampling sees it: reflected at the
// start, repeated at the end
int coarse_index(int i, int n) { return std::min(i < 0 ? -i : i, n - 1); }
int tri_at(int a, int b) { return a * (19 - a) / 2 + b; }             // a <= b < 10

// --------------------------------------------------------------------------
// pyramid
// --------------------------------------------------------------------------

// Output rows [r0, r1) of one plane's next level.
template <typename T>
void reduce_rows(const T* p, int64_t stride, int h, int w, int r0, int r1, float* out) {
  const int wn = (w + 1) / 2, L = (wn + 2 + 3 * VL) / VL * VL;
  struct Tag {};
  float* mem = thread_scratch<Tag, float>(static_cast<size_t>(5) * L + 2 * L + 2 * L + 4 * VL);
  float *ring = mem, *even = ring + 5 * L, *odd = even + L, *line = odd + L + VL;
  const vf four(4.0f), six(6.0f), k(1.0f / 128.0f);
  for (int r = 2 * r0 - 2; r <= 2 * (r1 - 1) + 2; ++r) {
    // one sample of padding in front, so that even[c + 1] is sample 2 c
    row_f32(p + reflect(r, h) * stride, w, line + 2);
    line[0] = line[4];
    line[1] = line[3];
    for (int i = 0; i < 4; ++i) line[2 + w + i] = i < 2 ? line[2 + reflect(w + i, w)] : 0.0f;
    for (int c = 0; c < wn + 2; c += VL) {
      vf e, o;
      split2(line + 2 * c, e, o);
      e.store(even + c);
      o.store(odd + c);
    }
    float* dst = ring + (r + 10) % 5 * L;
    for (int c = 0; c < wn; c += VL) {
      const vf e = vf::load(even + c) + vf::load(even + c + 2), o = vf::load(odd + c) + vf::load(odd + c + 1);
      fmadd(six, vf::load(even + c + 1), fmadd(four, o, e)).store(dst + c);
    }
    if (r < 2 * r0 + 2 || (r & 1)) continue;
    const float* t[5];
    for (int j = 0; j < 5; ++j) t[j] = ring + (r - 4 + j + 10) % 5 * L;
    float* q = out + static_cast<int64_t>(r / 2 - 1) * wn;
    for (int c = 0; c < wn; c += VL) {
      const vf e = vf::load(t[0] + c) + vf::load(t[4] + c), o = vf::load(t[1] + c) + vf::load(t[3] + c);
      const vf v = fmadd(six, vf::load(t[2] + c), fmadd(four, o, e)) * k;
      if (c + VL <= wn) v.store(q + c);
      else store_n(v, q + c, wn - c);
    }
  }
}

// Rows of a detail band, columns [c0, c0 + n), c0 even, requested in order.
template <typename T>
class Detail {
 public:
  static int scratch(int n) { return 4 * pitch(n) + 4 * VL; }
  Detail(const T* p, int64_t stride, int h, int w, const float* lo, int c0, int n, float* mem)
      : p_(p + c0), lo_(lo), stride_(stride), h_(h), hn_((h + 1) / 2), wn_((w + 1) / 2), j0_(c0 / 2), n_(n),
        n2_((n + 1) / 2), L_(pitch(n)), up_(mem), src_(mem + 3 * L_) {}

  // out: writable up to a multiple of 2 VL
  FA_INLINE void row(int r, float* FA_RESTRICT out) {
    const T* q = p_ + r * stride_;
    const int i = r >> 1;
    while (have_ < i + 1) coarse(have_ < i - 2 ? have_ = i - 1 : ++have_);
    const float* a = up_ + (i + 2) % 3 * L_;                          // row i - 1
    const float* b = up_ + i % 3 * L_;
    const float* c = up_ + (i + 1) % 3 * L_;
    const vf k(-1.0f / 128.0f), four(4.0f), six(6.0f);
    load(q, out);
    if (r & 1)
      for (int x = 0; x < n_; x += VL)
        fmadd(k, four * (vf::load(b + x) + vf::load(c + x)), vf::load(out + x)).store(out + x);
    else
      for (int x = 0; x < n_; x += VL)
        fmadd(k, fmadd(six, vf::load(b + x), vf::load(a + x) + vf::load(c + x)), vf::load(out + x)).store(out + x);
  }

 private:
  static int pitch(int n) { return (n + 4 * VL) / (2 * VL) * (2 * VL) + 2 * VL; }
  FA_INLINE void load(const T* FA_RESTRICT q, float* FA_RESTRICT out) const { row_f32(q, n_, out); }
  // the horizontal half of the upsampling, for coarse row i
  void coarse(int i) {
    const float* q = lo_ + static_cast<int64_t>(coarse_index(i, hn_)) * wn_;
    float* s = src_ + VL;                                             // s[j]: sample j0 + j
    const int lead = j0_ ? 0 : 1, body = std::min(n2_ + 1, wn_ - j0_);
    std::memcpy(s - 1 + lead, q + j0_ - 1 + lead, sizeof(float) * (body + 1 - lead));
    if (lead) s[-1] = q[coarse_index(-1, wn_)];
    for (int j = body; j < n2_ + 1; ++j) s[j] = q[wn_ - 1];
    float* o = up_ + (i + 3) % 3 * L_;
    const vf four(4.0f), six(6.0f);
    for (int j = 0; j < n2_; j += VL) {
      const vf l = vf::load(s + j - 1), m = vf::load(s + j), r = vf::load(s + j + 1);
      zip2(fmadd(six, m, l + r), four * (m + r), o + 2 * j);
    }
  }
  const T* p_;
  const float* lo_;
  int64_t stride_;
  int h_, hn_, wn_, j0_, n_, n2_, L_;
  float *up_, *src_;
  int have_ = -1000;                                                  // last coarse row in the ring
};

// --------------------------------------------------------------------------
// the enlarged parent band
// --------------------------------------------------------------------------

// Bilinear at (2 r - 1/2) hp / (4 hp - 3) - 1/2, split so that float32 keeps
// the fraction exact to the last bit whatever the image size.
struct Lerp { int i; float f; };
Lerp parent_at(int r, int hp) {
  const int e = 4 * r - 5;
  const float f = (e & 7) * 0.125f + 0.375f * static_cast<float>(4 * r - 1) / static_cast<float>(4 * hp - 3);
  const int c = f >= 1.0f;
  Lerp p{(e >> 3) + c, f - c};
  if (p.i < 0) p = Lerp{0, 0.0f};
  return p;
}

// Rows of the parent on its child's grid, columns [c0, c0 + n) of it.
class Parent {
 public:
  static int pitch(int n) { return (n + VL - 1) / VL * VL; }
  static int scratch(int n) { return 5 * pitch(n) + pitch(n) / VL; }
  Parent(const float* band, int hp, int wp, int c0, int n, float* mem)
      : band_(band), hp_(hp), wp_(wp), n_(n), L_(pitch(n)), row_(mem), fx_(mem + 2 * L_),
        i0_(reinterpret_cast<int32_t*>(mem + 3 * L_)), i1_(i0_ + L_), base_(i1_ + L_) {
    for (int c = 0; c < L_; c += VL) {
      const int first = parent_at(std::min(c0 + c, 2 * wp - 2), wp).i;
      base_[c / VL] = first;
      for (int l = 0; l < VL; ++l) {
        const Lerp p = parent_at(std::min(c0 + c + l, 2 * wp - 2), wp);
        fx_[c + l] = p.f;
        i0_[c + l] = p.i - first;                                     // at most 5
        i1_[c + l] = std::min(p.i + 1, wp - 1) - first;
      }
    }
  }
  void row(int r, float* FA_RESTRICT out) {
    const Lerp p = parent_at(r, hp_);
    const float *a = line(p.i), *b = line(std::min(p.i + 1, hp_ - 1));
    const vf f(p.f);
    for (int c = 0; c < n_; c += VL) {
      const vf u = vf::load(a + c);
      fmadd(f, vf::load(b + c) - u, u).store(out + c);
    }
  }

 private:
  const float* line(int i) {
    float* o = row_ + (i & 1) * L_;
    if (at_[i & 1] == i) return o;
    at_[i & 1] = i;
    const float* q = band_ + static_cast<int64_t>(i) * wp_;
    for (int c = 0; c < n_; c += VL) {
      const vf s = vf::load(q + base_[c / VL]);                       // the band has VL floats of padding
      const vf u = pick(s, i0_ + c), v = pick(s, i1_ + c);
      fmadd(vf::load(fx_ + c), v - u, u).store(o + c);
    }
    return o;
  }
  const float* band_;
  int hp_, wp_, n_, L_;
  float *row_, *fx_;
  int32_t *i0_, *i1_, *base_;
  int at_[2] = {-1, -1};
};

// --------------------------------------------------------------------------
// covariance
// --------------------------------------------------------------------------

// The 45 products between the nine neighbours x(p + a), x(p + b) depend on p
// and on the lag b - a. Summed over every p for which either lies in the image
// (x = 0 outside) only the lag is left: 13 sums. What the block grid does not
// have -- the centres on the image's edge and one beyond -- is subtracted
// afterwards, see frame().
struct CovSums {
  double lag[NLAG], par[10];
};

FA_INLINE int lag_index(int a, int b) {                               // a <= b, raster order
  const int dr = b / 3 - a / 3, dc = b % 3 - a % 3;
  return dr == 0 ? dc : dr == 1 ? 5 + dc : 10 + dc;
}

// Products whose later row is in [y0, y1) and whose earlier sample (for the
// parent: the centre) is in columns [c0, c1).
template <typename T>
void cov_tile(const T* p, int64_t stride, const Level& l, const float* lo, const Level* up, const float* band,
              int c0, int c1, int y0, int y1, CovSums& out) {
  constexpr int PAD = VL, L = CW + 4 * VL + 2 * PAD;
  struct Tag {};
  const int a0 = std::max(c0 - 2, 0), a1 = std::min(c1 + 2, l.w), n = c1 - c0;
  float* mem = thread_scratch<Tag, float>(static_cast<size_t>(4) * L + Detail<T>::scratch(CW + 4) +
                                          Parent::scratch(CW) + 2 * VL);
  float *ring = mem, *pr = mem + 3 * L;
  Detail<T> band_rows(p, stride, l.h, l.w, lo, a0, a1 - a0, mem + 4 * L);
  std::memset(ring, 0, sizeof(float) * 4 * L);
  const int k0 = std::max(c0, 1), k1 = std::min(c1, l.w - 1);         // centres
  Parent parent(band, up ? up->h : 2, up ? up->w : 2, k0, up ? k1 - k0 : 1, mem + 4 * L + Detail<T>::scratch(CW + 4));
  const int whole = n / VL * VL;
  vf lag[NLAG], par[10];
  for (vf& v : lag) v = vf(0.0f);
  for (vf& v : par) v = vf(0.0f);
  std::memset(&out, 0, sizeof out);

  for (int r = std::max(y0 - 2, 0); r < y1; ++r) {
    float* row = ring + r % 3 * L + PAD;                              // row[c]: column c0 + c
    band_rows.row(r, row + (a0 - c0));
    for (int c = a1 - c0; c < a1 - c0 + 2 * VL && c < L - PAD; ++c) row[c] = 0.0f;
    if (r < y0) continue;
    const float* p1 = ring + (r + 2) % 3 * L + PAD;
    const float* p2 = ring + (r + 1) % 3 * L + PAD;
    const auto step = [&](int c, vf keep, bool all) {
      vf a = vf::load(row + c), b = vf::load(p1 + c), d = vf::load(p2 + c);
      if (!all) { a = mask_and(keep, a); b = mask_and(keep, b); d = mask_and(keep, d); }
      lag[0] = fmadd(a, vf::load(row + c), lag[0]);
      lag[1] = fmadd(a, vf::load(row + c + 1), lag[1]);
      lag[2] = fmadd(a, vf::load(row + c + 2), lag[2]);
      lag[3] = fmadd(b, vf::load(row + c - 2), lag[3]);
      lag[4] = fmadd(b, vf::load(row + c - 1), lag[4]);
      lag[5] = fmadd(b, vf::load(row + c), lag[5]);
      lag[6] = fmadd(b, vf::load(row + c + 1), lag[6]);
      lag[7] = fmadd(b, vf::load(row + c + 2), lag[7]);
      lag[8] = fmadd(d, vf::load(row + c - 2), lag[8]);
      lag[9] = fmadd(d, vf::load(row + c - 1), lag[9]);
      lag[10] = fmadd(d, vf::load(row + c), lag[10]);
      lag[11] = fmadd(d, vf::load(row + c + 1), lag[11]);
      lag[12] = fmadd(d, vf::load(row + c + 2), lag[12]);
    };
    for (int c = 0; c < whole; c += VL) step(c, vf(0.0f), true);
    if (whole < n) step(whole, first_n(n - whole), false);

    if (up && r >= 2) {
      parent.row(r - 1, pr);
      const float *q0 = p2 + (k0 - c0), *q1 = p1 + (k0 - c0), *q2 = row + (k0 - c0);
      const int m = k1 - k0;
      for (int c = 0; c < m; c += VL) {
        vf u = vf::load(pr + c);
        if (c + VL > m) u = mask_and(first_n(m - c), u);
        par[0] = fmadd(u, vf::load(q0 + c - 1), par[0]);
        par[1] = fmadd(u, vf::load(q0 + c), par[1]);
        par[2] = fmadd(u, vf::load(q0 + c + 1), par[2]);
        par[3] = fmadd(u, vf::load(q1 + c - 1), par[3]);
        par[4] = fmadd(u, vf::load(q1 + c), par[4]);
        par[5] = fmadd(u, vf::load(q1 + c + 1), par[5]);
        par[6] = fmadd(u, vf::load(q2 + c - 1), par[6]);
        par[7] = fmadd(u, vf::load(q2 + c), par[7]);
        par[8] = fmadd(u, vf::load(q2 + c + 1), par[8]);
        par[9] = fmadd(u, u, par[9]);
      }
    }
    if ((r & 7) == 7 || r == y1 - 1) {                                // before float32 runs out of digits
      for (int k = 0; k < NLAG; ++k) { out.lag[k] += hsum(lag[k]); lag[k] = vf(0.0f); }
      for (int k = 0; k < 10; ++k) { out.par[k] += hsum(par[k]); par[k] = vf(0.0f); }
    }
  }
}

double dot(const float* a, const float* b, int n) {
  double s = 0.0;
  for (int c = 0; c < n; c += 64 * VL) {
    const int e = std::min(n, c + 64 * VL);
    vf t(0.0f);
    int i = c;
    for (; i + VL <= e; i += VL) t = fmadd(vf::load(a + i), vf::load(b + i), t);
    if (i < e) t = fmadd(load_n(a + i, e - i), load_n(b + i, e - i), t);
    s += hsum(t);
  }
  return s;
}

// The products of the centres that are not on the block grid: a ring two wide,
// on the image's edge and one beyond. e: upper triangle, neighbours only.
template <typename T>
void frame(const T* p, int64_t stride, const Level& l, const float* lo, double* e) {
  const int h = l.h, w = l.w, Lr = w + 8 * VL, Lc = h + 2 * VL;
  Buf<float> rows(static_cast<size_t>(4) * Lr), cols(static_cast<size_t>(4) * Lc), mem(Detail<T>::scratch(w) + 6 * VL);
  std::memset(rows.data(), 0, sizeof(float) * 4 * Lr);
  float* rw[4];                                                       // rows 0, 1, h - 2, h - 1
  {
    const int at[4] = {0, 1, h - 2, h - 1};
    for (int k = 0; k < 4; ++k) rw[k] = rows.data() + static_cast<size_t>(k) * Lr + VL;
    Detail<T> top(p, stride, h, w, lo, 0, w, mem.data());
    for (int k = 0; k < 2; ++k) top.row(at[k], rw[k]);
    Detail<T> bottom(p, stride, h, w, lo, 0, w, mem.data());
    for (int k = 2; k < 4; ++k) bottom.row(at[k], rw[k]);
    for (float* q : rw) std::memset(q + w, 0, sizeof(float) * 2 * VL);
  }
  float* cl[4];                                                       // columns 0, 1, w - 2, w - 1
  for (int k = 0; k < 4; ++k) cl[k] = cols.data() + static_cast<size_t>(k) * Lc;
  for (int side = 0; side < 2; ++side) {
    const int c0 = side ? (w - 2) & ~1 : 0, n = side ? w - c0 : 2, at = side ? w - 2 - c0 : 0;
    float line[4 * VL];
    Detail<T> d(p, stride, h, w, lo, c0, n, mem.data());
    for (int r = 0; r < h; ++r) {
      d.row(r, line);
      cl[2 * side][r] = line[at];
      cl[2 * side + 1][r] = line[at + 1];
    }
  }
  for (int k = 0; k < 45; ++k) e[k] = 0.0;
  const auto add = [&](const float* const (&v)[9], int n) {
    for (int a = 0, k = 0; a < 9; ++a)
      for (int b = a; b < 9; ++b, ++k)
        if (v[a] && v[b]) e[k] += dot(v[a], v[b], n);
  };
  // rows -1, 0, h - 1, h, columns -1 .. w; q[c] below is column c - 1 + (b - 1)
  for (int k = 0; k < 4; ++k) {
    const float* v[9] = {};
    const float* r0 = k == 0 ? nullptr : k == 1 ? nullptr : k == 2 ? rw[2] : rw[3];
    const float* r1 = k == 0 ? nullptr : k == 1 ? rw[0] : k == 2 ? rw[3] : nullptr;
    const float* r2 = k == 0 ? rw[0] : k == 1 ? rw[1] : nullptr;
    for (int b = 0; b < 3; ++b) {
      v[b] = r0 ? r0 - 2 + b : nullptr;
      v[3 + b] = r1 ? r1 - 2 + b : nullptr;
      v[6 + b] = r2 ? r2 - 2 + b : nullptr;
    }
    add(v, w + 2);
  }
  // columns -1, 0, w - 1, w, rows 1 .. h - 2
  for (int k = 0; k < 4; ++k) {
    const float* v[9] = {};
    const float* c0 = k == 2 ? cl[2] : k == 3 ? cl[3] : nullptr;
    const float* c1 = k == 1 ? cl[0] : k == 2 ? cl[3] : nullptr;
    const float* c2 = k == 0 ? cl[0] : k == 1 ? cl[1] : nullptr;
    for (int a = 0; a < 3; ++a) {
      v[3 * a] = c0 ? c0 + a : nullptr;
      v[3 * a + 1] = c1 ? c1 + a : nullptr;
      v[3 * a + 2] = c2 ? c2 + a : nullptr;
    }
    add(v, h - 2);
  }
}

// --------------------------------------------------------------------------
// eigenvalues and pseudo-inverse
// --------------------------------------------------------------------------

void solve(const CovSums& s, const double* ring, double nexp, int n, double sn, Gsm& g) {
  constexpr int N = 10;
  double A[N][N], V[N][N], lam[N];
  for (int a = 0, k = 0; a < 9; ++a)
    for (int b = a; b < 9; ++b, ++k) A[a][b] = A[b][a] = (s.lag[lag_index(a, b)] - ring[k]) / nexp;
  for (int a = 0; a < 10; ++a) A[a][9] = A[9][a] = s.par[a] / nexp;
  double trace = 0.0;
  for (int a = 0; a < N; ++a) trace += A[a][a];
  g.parent = n == 10;
  g.top = 0.0f;
  // Nothing the noise would not hide: the weights only depend on y. Or so much,
  // or NaN, that score_tile's sums overflow: no weight, no score. (trace nexp
  // bounds the square of every sample of the blocks.)
  if (!(trace * nexp > 1e-10 * n * sn) || !(trace * nexp < 1e36)) {
    const float v = trace * nexp < 1e36 ? 0.0f : NAN;
    std::fill(std::begin(g.tri), std::end(g.tri), v);
    std::fill(std::begin(g.lam), std::end(g.lam), v);
    return;
  }
  for (int a = 0; a < N; ++a)
    for (int b = 0; b < N; ++b) V[a][b] = a == b;
  for (int sweep = 0; sweep < 30; ++sweep) {                          // cyclic Jacobi
    double off = 0.0;
    for (int u = 0; u < N; ++u)
      for (int v = u + 1; v < N; ++v) {
        const double e = A[u][v];
        off = std::max(off, std::fabs(e));
        if (std::fabs(e) <= 1e-18 * trace) continue;
        const double th = (A[v][v] - A[u][u]) / (2.0 * e);
        const double t = std::copysign(1.0, th) / (std::fabs(th) + std::sqrt(th * th + 1.0));
        const double c = 1.0 / std::sqrt(t * t + 1.0), d = t * c;
        for (int k = 0; k < N; ++k) {
          const double a = A[u][k], b = A[v][k];
          A[u][k] = c * a - d * b;
          A[v][k] = d * a + c * b;
        }
        for (int k = 0; k < N; ++k) {
          const double a = A[k][u], b = A[k][v];
          A[k][u] = c * a - d * b;
          A[k][v] = d * a + c * b;
          const double p = V[k][u], q = V[k][v];
          V[k][u] = c * p - d * q;
          V[k][v] = d * p + c * q;
        }
      }
    if (off <= 1e-15 * trace) break;
  }
  // Negative eigenvalues (rounding) are dropped and the rest rescaled to the
  // same trace; the pseudo-inverse ignores what is below n eps of the largest.
  double sum = 0.0, pos = 0.0, top = 0.0;
  for (int k = 0; k < N; ++k) {
    lam[k] = A[k][k];
    sum += lam[k];
    pos += std::max(lam[k], 0.0);
    top = std::max(top, lam[k]);
  }
  const double scale = sum / pos, cut = n * 1.1920928955078125e-07 * top;
  double W[N][N];                                                     // W' W = C^+ / (n sn), for (2 x, parent)
  for (int k = 0; k < N; ++k) {
    g.lam[k] = static_cast<float>(std::max(lam[k], 0.0) * scale);
    g.top = std::max(g.top, g.lam[k]);
    for (int c = 0; c < N; ++c)
      W[k][c] = lam[k] > cut ? V[c][k] / std::sqrt(lam[k] * scale * n * sn) * (c < 9 ? 0.5 : 1.0) : 0.0;
  }
  for (int k = 0; k < N; ++k) {                                       // W = Q R, modified Gram-Schmidt
    double n2 = 0.0;
    for (int r = 0; r < N; ++r) n2 += W[r][k] * W[r][k];
    for (int c = N - 1; c >= k; --c) {
      double d = 0.0;
      for (int r = 0; r < N; ++r) d += W[r][k] * W[r][c];
      g.tri[tri_at(k, c)] = n2 > 0.0 ? static_cast<float>(d / std::sqrt(n2)) : 0.0f;
      if (n2 > 0.0 && c > k)
        for (int r = 0; r < N; ++r) W[r][c] -= d / n2 * W[r][k];
    }
  }
}

// --------------------------------------------------------------------------
// score
// --------------------------------------------------------------------------

// Vertical taps ending on ring slot I: constant offsets from one base register.
template <int I>
void vertical(const float* FA_RESTRICT ring, int n, const Consts& k, float* FA_RESTRICT out) {
  constexpr int ROW = 4 * SW;
  for (int q = 0; q < 4; ++q) {
    const float* b = ring + q * SW;
    float* o = out + q * SW;
    for (int c = 0; c < n; c += M * VL) {
      vf s[M];
      fir<KW, M>(s, [&](int j, int i) { return vf::load(b + ((I + 1 + j) % KW) * ROW + c + i * VL); },
                 [&](int j) { return vf(k.tap[KW / 2 - j]); });
      for (int i = 0; i < M; ++i) s[i].store(o + c + i * VL);
    }
  }
}
typedef void (*vertical_fn)(const float*, int, const Consts&, float*);
template <size_t... I>
const vertical_fn* vertical_table(std::index_sequence<I...>) {
  static const vertical_fn t[] = {&vertical<static_cast<int>(I)>...};
  return t;
}

// Triangular form: sum over a of (sum over c >= a of tri[a, c] v[c])^2.
template <int A, size_t... J>
FA_INLINE vf tri_row(const vf* t, const vf (&v)[10], std::index_sequence<J...>) {
  vf s = t[tri_at(A, A)] * v[A];
  ((s = fmadd(t[A * (19 - A) / 2 + A + 1 + static_cast<int>(J)], v[A + 1 + static_cast<int>(J)], s)), ...);
  return s;
}
template <int A>
FA_INLINE void tri_add(vf& s, const vf* t, const vf (&v)[10]) {
  const vf r = tri_row<A>(t, v, std::make_index_sequence<9 - A>());
  s = fmadd(r, r, s);
}
template <size_t... A>
FA_INLINE vf tri_form(const vf* t, const vf (&v)[10], std::index_sequence<A...>) {
  vf s(0.0f);
  (tri_add<static_cast<int>(A)>(s, t, v), ...);
  return s;
}

FA_INLINE void split_exponent(vf v, vi& e, vf& m) {                   // v > 0, normal
  const vi b = as_int(v);
  e = e + sar<23>(b);
  m = m * as_float((b & vi(0x007fffff)) | vi(0x3f800000));
}

// The detail band of y at one position.
template <typename T>
struct Spot {
  const T* p;
  int64_t stride;
  const float* lo;
  int hn, wn;
  float across(int i, int c) const {
    const float* q = lo + static_cast<int64_t>(coarse_index(i, hn)) * wn;
    const int j = c >> 1;
    const float m = q[j], r = q[coarse_index(j + 1, wn)];
    return c & 1 ? 4.0f * (m + r) : 6.0f * m + (q[coarse_index(j - 1, wn)] + r);
  }
  float operator()(int r, int c) const {
    const int i = r >> 1;
    const float b = across(i, c), a = across(i + 1, c);
    const float up = r & 1 ? 4.0f * (b + a) : 6.0f * b + (across(i - 1, c) + a);
    return static_cast<float>(p[r * stride + c]) - up * (1.0f / 128.0f);
  }
};

// Gain and residual variance of the fit over the block centred on (r, c), for
// lanes where x dwarfs y and y = x - d has lost its digits. x: as in info_row.
template <typename T>
void fit_small_y(const Spot<T>& y, int r, int c, const float* const (&x)[3], int at, int lanes, vf& gain, vf& res) {
  float g[VL], v[VL];
  gain.store(g);
  res.store(v);
  for (int l = 0; l < VL; ++l) {
    if (!(lanes >> l & 1)) continue;
    double a = 0.0, b = 0.0, aa = 0.0, bb = 0.0, ab = 0.0;
    for (int j = 0; j < 3; ++j)
      for (int i = 0; i < 3; ++i) {
        const double p = 0.5 * x[j][at + l + i - 1], q = y(r + j - 1, c + l + i - 1);
        a += p;
        b += q;
        aa += p * p;
        bb += q * q;
        ab += p * q;
      }
    const double sxx = (9.0 * aa - a * a) / 81.0, syy = (9.0 * bb - b * b) / 81.0, sxy = (9.0 * ab - a * b) / 81.0;
    const double t = sxx < EPS || syy < EPS ? 0.0 : sxy / (sxx + EPS);
    g[l] = static_cast<float>(t);
    v[l] = syy < EPS ? 0.0f : static_cast<float>(std::max(syy - t * sxy, 0.0));
  }
  gain = vf::load(g);
  res = vf::load(v);
}

// One row of information weights, whose first block is centred on (r, c0). x:
// the reference's rows, times 2, at the centre column; pr: the parent's row.
template <typename T>
FA_INLINE void info_row(const Spot<T>& y, int r, int c0, const float* const (&x)[3], const float* const (&box)[3],
                        int stride, const float* pr, const vf* tri, const vf* lam, const Gsm& g, const Consts& k, int n,
                        float* FA_RESTRICT out) {
  const vf one(1.0f), zero(0.0f), eps(EPS), nine(9.0f), isn(k.isn);
  for (int c = 0; c < n; c += VL) {
    const auto sum3 = [&](int q) {
      return vf::load(box[0] + q * stride + c) + vf::load(box[1] + q * stride + c) + vf::load(box[2] + q * stride + c);
    };
    const vf s0 = sum3(0), s1 = sum3(1), s2 = sum3(2), s3 = sum3(3), s4 = sum3(4);
    const vf sxx = vmax(fnmadd(s0, s0, nine * s2) * vf(1.0f / 324.0f), zero);
    const vf sdd = fnmadd(s1, s1, nine * s3) * vf(1.0f / 81.0f);
    const vf sxd = fnmadd(s0, s1, nine * s4) * vf(1.0f / 162.0f);
    const vf syy = vmax(sxx - (sxd + sxd) + sdd, zero);
    // y = g x + noise of variance vv, fitted over the block
    const vf u = sxd + eps, t = u / (sxx + eps);
    const vf has_x = sxx >= eps, has_y = syy >= eps;
    vf gain = mask_and(mask_and(has_x, has_y), one - t);
    vf res = mask_and(has_y, select(has_x, vmax(fnmadd(t, u, sdd + eps), zero), syy));
    vf P = fmadd(res, isn, one);
    const int used = (1 << std::min(VL, n - c)) - 1;                  // the lanes above hold anything
    const int lost = movemask(sdd * isn > vf(4e4f) * P) & used;       // the rounding of sdd shows in P
    if (lost) {
      fit_small_y(y, r, c0 + c, x, c, lost, gain, res);
      P = fmadd(res, isn, one);
    }

    const vf v[10] = {vf::load(x[0] + c - 1), vf::load(x[0] + c), vf::load(x[0] + c + 1),
                      vf::load(x[1] + c - 1), vf::load(x[1] + c), vf::load(x[1] + c + 1),
                      vf::load(x[2] + c - 1), vf::load(x[2] + c), vf::load(x[2] + c + 1), vf::load(pr + c)};
    const vf ss = tri_form(tri, v, std::make_index_sequence<10>());
    const vf Q = fmadd(gain, gain, P) * ss;

    // sum of log2(P + Q lam): mantissas multiplied, exponents added
    vi e(0);
    vf m(1.0f), info;
    if ((movemask(fmadd(Q, vf(g.top), P) < vf(1.152921504606847e18f)) & used) == used) {
      for (int a = 0; a < 5; ++a) {
        const vf f0 = fmadd(Q, lam[2 * a], P);
        split_exponent(a == 4 && !g.parent ? f0 : f0 * fmadd(Q, lam[2 * a + 1], P), e, m);
      }
      info = vlog2(m) + to_float(e - vi(5 * 127));
    } else {                                                          // Q lam is of second order in the variances
      const vf down(5.421010862427522e-20f);                          // 2^-64
      const vf ps = P * down, qs = Q * down;
      for (int a = 0; a < (g.parent ? 10 : 9); ++a) split_exponent(fmadd(qs, lam[a], ps), e, m);
      info = vlog2(m) + to_float(e - vi((g.parent ? 10 : 9) * (127 - 64)));
      info = select(fmadd(qs, vf(g.top), ps) <= vf(FLT_MAX), info, vf(NAN));
    }
    select(info < eps, zero, info).store(out + c);                    // NaN stays
  }
}

// Output columns [c0, c1), rows [y0, y1); c0 and y0 even. The output position
// (r, c) of the 11 x 11 window goes with the 3 x 3 block centred on
// (r + 5, c + 5). sums: w, w (1 - cs), 1 - cs.
template <typename T>
void score_tile(const T* px, const T* py, int64_t stride, const Level& l, const float* lx, const float* ly,
                const Level* up, const float* band, const Gsm& g, const Consts& k, int c0, int c1, int y0, int y1,
                double* sums) {
  constexpr int LINE = SW + HALO + 6 + M * VL, BP = SW + VL;
  constexpr int ROW = 6 * LINE;                                       // u, d, uu, dd, 2 x, 2 x d
  struct Tag {};
  const int n = c1 - c0, in = n + HALO;
  const int dsz = Detail<T>::scratch(SW + HALO);
  float* mem = thread_scratch<Tag, float>(static_cast<size_t>(KW) * 4 * SW + 2 * ROW + 3 * LINE + 15 * BP + 5 * BP +
                                          4 * SW + BP + 2 * dsz + Parent::scratch(SW));
  float* ring = mem;
  float* rows = ring + KW * 4 * SW;
  float* xs = rows + 2 * ROW;                                         // three rows of 2 x
  float* box = xs + 3 * LINE;                                         // three rows of five sums of three
  float* late = box + 15 * BP;                                        // five rows of weights
  float* mom = late + 5 * BP;
  float* pr = mom + 4 * SW;
  float* dm = pr + BP;
  Detail<T> dx(px, stride, l.h, l.w, lx, c0, in, dm), dy(py, stride, l.h, l.w, ly, c0, in, dm + dsz);
  Parent parent(band, up ? up->h : 2, up ? up->w : 2, c0 + 5, up ? n : 1, dm + 2 * dsz);
  const Spot<T> sy{py, stride, ly, (l.h + 1) / 2, (l.w + 1) / 2};
  std::memset(rows, 0, sizeof(float) * 2 * ROW);
  std::memset(pr, 0, sizeof(float) * BP);
  const vertical_fn* vt = vertical_table(std::make_index_sequence<KW>());
  const auto tap = [&](int j) { return vf(k.tap[KW / 2 - j]); };
  vf tri[NC], lam[10];
  for (int i = 0; i < NC; ++i) tri[i] = vf(g.tri[i]);
  for (int i = 0; i < 10; ++i) lam[i] = vf(g.lam[i]);

  // Form row r, then filter row r - 1: the filters' unaligned loads must not
  // meet stores that are still on their way to L1.
  const int rn = y1 - y0 + HALO;
  for (int r = 0, slot = 0; r <= rn; ++r) {
    if (r < rn) {
      float* line = rows + (r & 1) * ROW;
      float *u = line, *d = line + LINE;
      const T *qx = px + (y0 + r + 6) * stride + c0, *qy = py + (y0 + r + 6) * stride + c0;
      for (int b = 0; b < in * static_cast<int>(sizeof(T)) + 63; b += 64) {      // a strip defeats the stream prefetcher
        FA_PREFETCH(reinterpret_cast<const char*>(qx) + b);
        FA_PREFETCH(reinterpret_cast<const char*>(qy) + b);
      }
      dx.row(y0 + r, u);
      dy.row(y0 + r, d);
      for (int c = 0; c < in; c += VL) {
        const vf a = vf::load(u + c), b = vf::load(d + c), s = a + b, t = a - b, x2 = a + a;
        s.store(u + c);
        t.store(d + c);
        (s * s).store(line + 2 * LINE + c);
        (t * t).store(line + 3 * LINE + c);
        x2.store(line + 4 * LINE + c);
        (x2 * t).store(line + 5 * LINE + c);
      }
    }
    if (r == 0) continue;
    const int q = r - 1;                                              // the row to filter
    const float* line = rows + (q & 1) * ROW;
    for (int e = 0; e < 4; ++e) {
      const float* p = line + e * LINE;
      float* o = ring + (slot * 4 + e) * SW;
      for (int c = 0; c < n; c += M * VL) {
        vf s[M];
        fir<KW, M>(s, [&](int j, int i) { return vf::load(p + c + j + i * VL); }, tap);
        for (int i = 0; i < M; ++i) s[i].store(o + c + i * VL);
      }
    }
    if (q >= 4 && q < y1 - y0 + 6) {                                  // rows of this tile's blocks
      const float *u2 = line + 4 * LINE + 4, *d = line + LINE + 4, *dd = line + 3 * LINE + 4, *xd = line + 5 * LINE + 4;
      float *x = xs + q % 3 * LINE, *b = box + q % 3 * 5 * BP;
      std::memcpy(x, u2, sizeof(float) * (n + 2));
      for (int c = 0; c < n; c += VL) {
        const vf xa = vf::load(u2 + c), xb = vf::load(u2 + c + 1), xc = vf::load(u2 + c + 2);
        (xa + xb + xc).store(b + c);
        (vf::load(d + c) + vf::load(d + c + 1) + vf::load(d + c + 2)).store(b + BP + c);
        fmadd(xa, xa, fmadd(xb, xb, xc * xc)).store(b + 2 * BP + c);
        (vf::load(dd + c) + vf::load(dd + c + 1) + vf::load(dd + c + 2)).store(b + 3 * BP + c);
        (vf::load(xd + c) + vf::load(xd + c + 1) + vf::load(xd + c + 2)).store(b + 4 * BP + c);
      }
      if (q >= 6) {
        if (up) parent.row(y0 + q - 1, pr);
        const float* const xr[3] = {xs + (q - 2) % 3 * LINE + 1, xs + (q - 1) % 3 * LINE + 1, xs + q % 3 * LINE + 1};
        const float* const br[3] = {box + (q - 2) % 3 * 5 * BP, box + (q - 1) % 3 * 5 * BP, box + q % 3 * 5 * BP};
        info_row(sy, y0 + q - 1, c0 + 5, xr, br, BP, pr, tri, lam, g, k, n, late + (q - 6) % 5 * BP);
      }
    }
    if (q >= HALO) {
      vt[slot](ring, n, k, mom);
      const float* w = late + (q - HALO) % 5 * BP;
      const vf c2(k.c2);
      vf sw(0.0f), swe(0.0f), se(0.0f);
      for (int c = 0; c < n; c += VL) {
        const vf mu = vf::load(mom + c), md = vf::load(mom + SW + c);
        const vf su = fnmadd(mu, mu, vf::load(mom + 2 * SW + c)), sd = fnmadd(md, md, vf::load(mom + 3 * SW + c));
        vf e = (sd + sd) / (su + sd + c2), wt = vf::load(w + c);      // e = 1 - cs
        if (c + VL > n) { const vf in_ = first_n(n - c); e = mask_and(in_, e); wt = mask_and(in_, wt); }
        sw += wt;
        swe = fmadd(wt, e, swe);
        se += e;
      }
      sums[0] += hsum(sw);
      sums[1] += hsum(swe);
      sums[2] += hsum(se);
    }
    slot = slot + 1 == KW ? 0 : slot + 1;
  }
}

// SSIM of the last low-pass level, whose values reach 2^(s-1) times the data
// range: moments about each window's centre pixel. Tiny, so not separable.
// Images without anything in common come close to 0 here and the exponent then
// magnifies the error, so a small ssim is summed for what it is.
// Returns the sum of 1 - ssim over output rows [r0, r1).
double coarse_rows(const float* x, const float* y, int w, const Consts& k, int r0, int r1) {
  const int n = w - HALO;
  double total = 0.0;
  for (int r = r0; r < r1; ++r) {
    vf se(0.0f), whole(0.0f);
    for (int c = 0; c < n; c += VL) {
      const int m = std::min(VL, n - c);
      const auto at = [&](const float* p, int j, int i) {
        const float* q = p + static_cast<int64_t>(r + j) * w + c + i;
        return m == VL ? vf::load(q) : load_n(q, m);
      };
      const vf x0 = at(x, 5, 5), y0 = at(y, 5, 5), d0 = x0 - y0;
      vf ma(0.0f), mb(0.0f), md(0.0f), saa(0.0f), sbb(0.0f), sdd(0.0f), sab(0.0f);
      for (int j = 0; j < KW; ++j) {
        vf ha(0.0f), hb(0.0f), hd(0.0f), haa(0.0f), hbb(0.0f), hdd(0.0f), hab(0.0f);
        for (int i = 0; i < KW; ++i) {
          const vf t(k.tap[std::abs(i - 5)]), a = at(x, j, i), b = at(y, j, i);
          const vf u = a - x0, v = b - y0, d = (a - b) - d0;
          const vf tu = t * u, tv = t * v, td = t * d;
          ha += tu;
          hb += tv;
          hd += td;
          haa = fmadd(tu, u, haa);
          hbb = fmadd(tv, v, hbb);
          hdd = fmadd(td, d, hdd);
          hab = fmadd(tu, v, hab);
        }
        const vf t(k.tap[std::abs(j - 5)]);
        ma = fmadd(t, ha, ma);
        mb = fmadd(t, hb, mb);
        md = fmadd(t, hd, md);
        saa = fmadd(t, haa, saa);
        sbb = fmadd(t, hbb, sbb);
        sdd = fmadd(t, hdd, sdd);
        sab = fmadd(t, hab, sab);
      }
      const vf va = fnmadd(ma, ma, saa), vb = fnmadd(mb, mb, sbb), vd = fnmadd(md, md, sdd);
      const vf mx = ma + x0, my = mb + y0, dm = md + d0;
      const vf c1(static_cast<float>(k.c1)), c2(static_cast<float>(k.c2d)), one(1.0f), two(2.0f), zero(0.0f);
      const vf dl = fmadd(mx, mx, my * my) + c1, dc = va + vb + c2;
      const vf el = dm * dm / dl, ec = vd / dc, e = fnmadd(el, ec, el + ec);     // 1 - (1 - el)(1 - ec)
      const vf ssim = fmadd(two * mx, my, c1) / dl * (fmadd(two, fnmadd(ma, mb, sab), c2) / dc);
      const vf low = e > vf(0.5f), in_ = first_n(m);
      whole += mask_and(mask_and(in_, low), one);
      se += mask_and(in_, select(low, zero - ssim, e));
    }
    total += hsum(whole) + hsum(se);
  }
  return total;
}

// --------------------------------------------------------------------------
// the whole metric
// --------------------------------------------------------------------------

struct View { int N, C, H, W; int64_t sn, sc, sh; };
struct Tile { int level, plane, c0, c1, y0, y1; };

// Tiles of [0, h) x [0, w) for one level: strips `sw` wide, cut into row
// segments only for the sake of an even load.
void add_tiles(Buf<Tile>& t, int& n, int level, int planes, int h, int w, int sw, int least, int want) {
  const int strips = div_up(w, sw);
  int segs = 1;
  while (planes * strips * segs < want && h / (segs + 1) >= least) ++segs;
  const int seg = (div_up(h, segs) + 1) & ~1;
  for (int p = 0; p < planes; ++p)
    for (int y = 0; y < h; y += seg)
      for (int c = 0; c < w; c += sw)
        t[n++] = Tile{level, p, c, std::min(w, c + sw), y, std::min(h, y + seg)};
}

template <typename T>
int run(const T* x, const T* y, const View& v, const Consts& k, int S, const double* weights, double* out) {
  Level l[MAX_SCALES];
  const int planes = v.N * v.C, threads = num_threads();
  for (int i = 0, h = v.H, w = v.W; i < S; ++i, h = (h + 1) / 2, w = (w + 1) / 2) {
    if (h < KW || w < KW) return FA_E_SHAPE;
    l[i].h = h;
    l[i].w = w;
    const size_t size = static_cast<size_t>(planes) * h * w + VL;
    if (i) { l[i].lo[0].resize(size); l[i].lo[1].resize(size); }
    if (i && i < S - 1) l[i].par.resize(size);
  }
  const auto plane = [&](const T* p, int i) { return p + (i / v.C) * v.sn + (i % v.C) * v.sc; };
  const auto lo = [&](int i, int e, int p) { return l[i].lo[e].data() + static_cast<int64_t>(p) * l[i].h * l[i].w; };
  const auto band = [&](int i, int p) { return l[i].par.data() + static_cast<int64_t>(p) * l[i].h * l[i].w; };

  for (int i = 0; i + 1 < S; ++i) {
    const int hn = l[i + 1].h, step = std::max(8, div_up(hn * 2 * planes, 6 * threads)), parts = div_up(hn, step);
    const int rc = parallel_for(static_cast<int64_t>(2) * planes * parts, [&](int64_t t) {
      const int e = static_cast<int>(t / parts) & 1, p = static_cast<int>(t / parts) >> 1;
      const int r0 = static_cast<int>(t % parts) * step, r1 = std::min(hn, r0 + step);
      if (i) reduce_rows(lo(i, e, p), l[i].w, l[i].h, l[i].w, r0, r1, lo(i + 1, e, p));
      else reduce_rows(plane(e ? y : x, p), v.sh, v.H, v.W, r0, r1, lo(1, e, p));
    });
    if (rc != FA_OK) return rc;
  }

  // The reference's bands at levels 1 .. S - 2, each the parent of the one above.
  Buf<Tile> tiles;
  int nt = 0;
  {
    size_t most = 0;
    for (int i = 0; i < S; ++i) most += static_cast<size_t>(planes) * (div_up(l[i].w, SW) + 1) * (l[i].h / 16 + 2);
    tiles.resize(most);
  }
  for (int i = 1; i + 1 < S; ++i) add_tiles(tiles, nt, i, planes, l[i].h, l[i].w, l[i].w, 32, 4 * threads);
  int rc = parallel_for(nt, [&](int64_t t) {
    const Tile& q = tiles[t];
    const Level& m = l[q.level];
    struct Tag {};
    float* mem = thread_scratch<Tag, float>(Detail<float>::scratch(m.w) + m.w + 2 * VL);
    float* line = mem + Detail<float>::scratch(m.w);
    Detail<float> d(lo(q.level, 0, q.plane), m.w, m.h, m.w, lo(q.level + 1, 0, q.plane), 0, m.w, mem);
    for (int r = q.y0; r < q.y1; ++r) {
      d.row(r, line);
      std::memcpy(band(q.level, q.plane) + static_cast<int64_t>(r) * m.w, line, sizeof(float) * m.w);
    }
  });
  if (rc != FA_OK) return rc;

  // Covariances: strips first, then one frame per plane and scale.
  const int mats = planes * (S - 1);
  nt = 0;
  for (int i = 0; i + 1 < S; ++i) add_tiles(tiles, nt, i, planes, l[i].h, l[i].w, CW, 32, 6 * threads);
  Buf<CovSums> part(nt), cov(mats);
  Buf<double> rings(static_cast<size_t>(mats) * 45);
  Buf<Gsm> gsm(mats);
  const auto parent_of = [&](int i) { return i < S - 2 ? &l[i + 1] : nullptr; };
  rc = parallel_for(nt + mats, [&](int64_t t) {
    if (t >= nt) {
      const int at = static_cast<int>(t - nt), i = at % (S - 1), p = at / (S - 1);
      if (i) frame(static_cast<const float*>(lo(i, 0, p)), l[i].w, l[i], lo(i + 1, 0, p), &rings[45 * at]);
      else frame(plane(x, p), v.sh, l[0], lo(1, 0, p), &rings[45 * at]);
      return;
    }
    const Tile& q = tiles[t];
    const int i = q.level;
    const Level* up = parent_of(i);
    const float* b = up ? band(i + 1, q.plane) : nullptr;
    if (i) cov_tile(static_cast<const float*>(lo(i, 0, q.plane)), l[i].w, l[i], lo(i + 1, 0, q.plane), up, b, q.c0, q.c1,
                    q.y0, q.y1, part[t]);
    else cov_tile(plane(x, q.plane), v.sh, l[0], lo(1, 0, q.plane), up, b, q.c0, q.c1, q.y0, q.y1, part[t]);
  });
  if (rc != FA_OK) return rc;
  std::memset(cov.data(), 0, sizeof(CovSums) * mats);
  for (int t = 0; t < nt; ++t) {
    CovSums& c = cov[tiles[t].plane * (S - 1) + tiles[t].level];
    for (int a = 0; a < NLAG; ++a) c.lag[a] += part[t].lag[a];
    for (int a = 0; a < 10; ++a) c.par[a] += part[t].par[a];
  }
  rc = parallel_for(mats, [&](int64_t t) {
    const int i = static_cast<int>(t % (S - 1));
    solve(cov[t], &rings[45 * t], static_cast<double>(l[i].h - 2) * (l[i].w - 2), parent_of(i) ? 10 : 9, k.sn, gsm[t]);
  });
  if (rc != FA_OK) return rc;

  // Scores: the last scale's rows go along as tiles of their own.
  nt = 0;
  for (int i = 0; i < S; ++i) {
    const int h = l[i].h - HALO, w = l[i].w - HALO;
    if (i + 1 < S) add_tiles(tiles, nt, i, planes, h, w, SW, 40, 12 * threads);
    else add_tiles(tiles, nt, i, planes, h, w, w, 8, 2 * threads);
  }
  Buf<double> sums(static_cast<size_t>(3) * nt), all(static_cast<size_t>(3) * planes * S);
  rc = parallel_for(nt, [&](int64_t t) {
    const Tile& q = tiles[t];
    const int i = q.level, p = q.plane;
    double* s = &sums[3 * t];
    s[0] = s[1] = s[2] = 0.0;
    if (i + 1 == S) {
      s[2] = coarse_rows(lo(i, 0, p), lo(i, 1, p), l[i].w, k, q.y0, q.y1);
      return;
    }
    const Level* up = parent_of(i);
    const float* b = up ? band(i + 1, p) : nullptr;
    const Gsm& g = gsm[p * (S - 1) + i];
    if (i) score_tile(static_cast<const float*>(lo(i, 0, p)), static_cast<const float*>(lo(i, 1, p)), l[i].w, l[i],
                      lo(i + 1, 0, p), lo(i + 1, 1, p), up, b, g, k, q.c0, q.c1, q.y0, q.y1, s);
    else score_tile(plane(x, p), plane(y, p), v.sh, l[0], lo(1, 0, p), lo(1, 1, p), up, b, g, k, q.c0, q.c1, q.y0,
                    q.y1, s);
  });
  if (rc != FA_OK) return rc;
  for (int j = 0; j < 3 * planes * S; ++j) all[j] = 0.0;
  for (int t = 0; t < nt; ++t)
    for (int j = 0; j < 3; ++j) all[3 * (tiles[t].plane * S + tiles[t].level) + j] += sums[3 * t + j];
  for (int n = 0; n < v.N; ++n) {
    double total = 0.0;
    for (int c = 0; c < v.C; ++c) {
      double prod = 1.0;
      for (int i = 0; i < S; ++i) {
        const double* a = &all[3 * ((n * v.C + c) * S + i)];
        const double npx = static_cast<double>(l[i].h - HALO) * (l[i].w - HALO);
        const double t = a[0] == 0.0 ? 1.0 - a[2] / npx : 1.0 - a[1] / a[0];
        prod *= std::pow(t < 0.0 ? 0.0 : t, weights[i]);
      }
      total += prod;
    }
    out[n] = total / v.C;
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// c1, c2, sn: SSIM constants and noise variance in the input's units squared.
// weights: num_scales doubles. out: N doubles.
FA_API int fa_iqa_cpu_iw_ssim(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                              int64_t sn_, int64_t sc, int64_t sh, double sigma, double c1, double c2,
                              double sn, int num_scales, const double* weights, double* out) {
  using namespace fa::iqa;
  if (!x || !y || !weights || !out) return FA_E_ARG;
  if (N < 1 || C < 1 || num_scales < 2 || num_scales > MAX_SCALES) return FA_E_SHAPE;
  Consts k{};
  double g[KW / 2 + 1], sum = 0.0;
  for (int d = 0; d <= KW / 2; ++d) {
    g[d] = std::exp(-static_cast<double>(d * d) / (2.0 * sigma * sigma));
    sum += d ? 2.0 * g[d] : g[d];
  }
  for (int d = 0; d <= KW / 2; ++d) k.tap[d] = static_cast<float>(g[d] / sum);
  k.c1 = c1;
  k.c2d = c2;
  k.c2 = static_cast<float>(2.0 * c2);
  k.sn = sn;
  k.isn = static_cast<float>(1.0 / sn);
  const View v{N, C, H, W, sn_, sc, sh};
  FA_IQA_TRY(FA_IQA_DISPATCH(dtype, {
    return run(static_cast<const scalar_t*>(x), static_cast<const scalar_t*>(y), v, k, num_scales, weights, out);
  }) return FA_OK;)
}

}  // extern "C"
