// SSIMULACRA 2 on the CPU: tiles that stay in the L2 cache, two parallel
// passes.
//
// The first pass walks the image: a tile turns its pixels (plus the blur's
// halo) into centred XYB, scores scale 0 and box-averages the same linear rows
// into its part of levels 1..5. The second pass scores all of those levels at
// once. Only the linear pyramid from half size down is ever stored.
//
// Within a tile each channel is a stream of rows: products, horizontal blur
// into a ring of nine rows that fits in L1, vertical blur, maps, sums.
//
// Centring, the border terms and the nine (not eleven) taps are as in
// ssimulacra2.cu.

#include "percept_cpu.h"

namespace fa {
namespace iqa {
namespace {

constexpr int NS = 6;                   // scales
constexpr int R = 4;                    // blur radius
constexpr int TW = 128, TH = 64;         // largest tile; multiples of 2^(NS-1)
constexpr int SW = TW + 2 * R + VL;     // stride of the tile buffers, slack included
constexpr float CEN[3] = {0.42f, 0.45f, 0.55f};
constexpr double BIAS = 0.0037930732552754493, BIAS_CBRT = 0.15595420054924863;

struct Level {
  int h, w, tx, ty;       // size, tiles
  int64_t first;          // its first tile, within an image
  int64_t off;            // of the linear planes, in floats (levels >= 1)
};

struct Job {
  int n, scales, th;      // th: rows per tile, TH or half of it
  Level lv[NS];
  int64_t tiles;          // per image, all scales
  float w[R + 1];         // folded taps, centre first
  float miss[R + 1];      // filter mass lost with k taps outside
  float scale;
  const float* lut;
  float* lin;
  int64_t plane(int k, int img, int c, int i) const {
    const Level& L = lv[k];
    return L.off + ((static_cast<int64_t>(i) * 2 + img) * 3 + c) * L.h * L.w;
  }
};

struct Scratch { };

// centred XYB of n linear pixels
FA_INLINE void xyb_row(const float* r, const float* g, const float* b, int n, float* x, float* y,
                       float* z) {
  const vf bias((float)BIAS);
  for (int i = 0; i < n; i += VL) {
    const vf vr = vf::load(r + i), vg = vf::load(g + i), vb = vf::load(b + i);
    const vf t = fmadd(vf(0.078f), vb, bias);
    const vf c0 = vcbrt_pos(fmadd(vf(0.30f), vr, fmadd(vf(0.622f), vg, t)));
    const vf c1 = vcbrt_pos(fmadd(vf(0.23f), vr, fmadd(vf(0.692f), vg, t)));
    const vf c2 = vcbrt_pos(fmadd(vf(0.24342268924547819f), vr,
                                  fmadd(vf(0.20476744424496821f), vg,
                                        fmadd(vf(0.55180986650955360f), vb, bias))));
    const vf l = vf(0.5f) * (c0 + c1);
    (vf(7.0f) * (c0 - c1)).store(x + i);
    (l - vf((float)(BIAS_CBRT - 0.01 + 0.45))).store(y + i);
    (c2 - l).store(z + i);
  }
}

FA_INLINE vf blur_h(const float* p, const float* w) {
  vf t = vf(w[0]) * vf::load(p);
  for (int j = 1; j <= R; ++j) t = fmadd(vf(w[j]), vf::load(p - j) + vf::load(p + j), t);
  return t;
}
FA_INLINE vf blur_v(const float* const* r, int64_t o, const float* w) {
  vf t = vf(w[0]) * vf::load(r[R] + o);
  for (int j = 1; j <= R; ++j) t = fmadd(vf(w[j]), vf::load(r[R - j] + o) + vf::load(r[R + j] + o), t);
  return t;
}

// One output row of one channel: vertical blur, the three maps, six sums.
// See ssimulacra2.py (_scale_maps) for the rearrangement.
template <bool EDGE>
void map_row(const float* const* ring, const float* x1, const float* x2, int w, const float* taps,
             const float* miss_x, float miss_y, float cen, VSum* sums) {
  vf a0(0.0f), a1(0.0f), a2(0.0f), a3(0.0f), a4(0.0f), a5(0.0f);
  for (int i = 0; i < w; i += VL) {
    const vf m1 = blur_v(ring, i, taps), m2 = blur_v(ring, SW + i, taps);
    const vf sp = blur_v(ring, 2 * SW + i, taps), sd = blur_v(ring, 3 * SW + i, taps);
    const vf dm = m1 - m2;
    const vf q = dm * dm;
    vf den = fnmadd(m1, m1, fnmadd(m2, m2, sp)) + vf(0.0009f);
    vf t1 = vf::load(x1 + i) - m1, t2 = vf::load(x2 + i) - m2;
    if (EDGE) {
      const vf mx = vf::load(miss_x + i);
      const vf miss = mx + vf(miss_y) - mx * vf(miss_y);
      const vf k = miss * vf(cen);
      den = fmadd(k + k, fmadd(vf(cen), vf(1.0f) - miss, m1 + m2), den);
      t1 = t1 + k;
      t2 = t2 + k;
    }
    const vf num = (den - sd) + q;
    const vf e1 = vabs(t1);
    const vf den2 = vf(1.0f) + e1;
    const vf inv = vf(1.0f) / (den * den2);       // one division for two quotients
    vf d = vmax(vf(0.0f), fmadd(q, num, sd - q) * (den2 * inv));      // in this order NaN stays
    vf e = (vabs(t2) - e1) * (den * inv);
    if (i + VL > w) {
      const vf m = first_n(w - i);
      d = mask_and(m, d);
      e = mask_and(m, e);
    }
    const vf up = vmax(vf(0.0f), e), dn = vmax(vf(0.0f), vf(0.0f) - e);
    const vf d2 = d * d, u2 = up * up, n2 = dn * dn;
    a0 += d;
    a1 = fmadd(d2, d2, a1);
    a2 += up;
    a3 = fmadd(u2, u2, a3);
    a4 += dn;
    a5 = fmadd(n2, n2, a5);
  }
  sums[0].add(a0);
  sums[1].add(a1);
  sums[2].add(a2);
  sums[3].add(a3);
  sums[4].add(a4);
  sums[5].add(a5);
}

// The tile's part of levels 1.. from its linear rows of level k-1 in `src`
// (stride TW/2^(k-1)); an odd last row or column is averaged with itself.
void mip(const Job& J, int k, int img, int c, int x0, int y0, float* buf) {
  int ow = TW >> 1;
  for (; k + 1 < J.scales; ++k, ow >>= 1) {        // buf holds level k, stride TW / 2
    const Level &A = J.lv[k], &B = J.lv[k + 1];
    const int ax = x0 >> k, ay = y0 >> k;
    const int aw = std::min(A.w - ax, ow), ah = std::min(A.h - ay, J.th >> k);
    const int bw = (aw + 1) / 2, bh = (ah + 1) / 2;
    float* dst = J.lin + J.plane(k + 1, img, c, J.n) + static_cast<int64_t>(ay / 2) * B.w + ax / 2;
    for (int y = 0; y < bh; ++y) {
      const float* p = buf + 2 * y * (TW / 2);
      const float* q = 2 * y + 1 < ah ? p + TW / 2 : p;
      float* o = buf + y * (TW / 2);
      for (int x = 0; x < bw; ++x) {
        const int e = 2 * x + 1 < aw ? 2 * x + 1 : 2 * x;
        o[x] = 0.25f * ((p[2 * x] + p[e]) + (q[2 * x] + q[e]));
      }
      std::memcpy(dst + static_cast<int64_t>(y) * B.w, o, sizeof(float) * bw);
    }
  }
}

// x, y: channel 0 of the pair at this level, channel and row strides given.
template <typename T>
void tile(const Job& J, int k, const T* const* src, int64_t sc, int64_t sh, int bx, int by,
          double* out) {
  const Level& L = J.lv[k];
  const int x0 = bx * TW, y0 = by * J.th;
  const int w = std::min(TW, L.w - x0), h = std::min(J.th, L.h - y0);
  const int xa = std::max(0, x0 - R), xb = std::min(L.w, x0 + w + R);
  const int ya = std::max(0, y0 - R), yb = std::min(L.h, y0 + h + R);
  const int lead = xa - (x0 - R), n = xb - xa;
  constexpr int ROWS = TH + 2 * R;

  float* mem = thread_scratch<Scratch, float>(
      static_cast<size_t>(6) * ROWS * SW + (9 * 4 + 2 + 7) * SW + 6 * (TH / 2) * (TW / 2));
  float* u = mem;                               // [img][c][row][SW]
  float* ring = u + static_cast<size_t>(6) * ROWS * SW;
  float* prod = ring + 9 * 4 * SW;              // two rows
  float* line = prod + 2 * SW;                  // six linear rows, and one more
  float* half = line + 7 * SW;                  // the tile's level 1, if this is level 0
  const auto U = [&](int img, int c, int y) { return u + ((img * 3 + c) * ROWS + (y - (y0 - R))) * SW; };

  const bool down = k == 0 && J.scales > 1;
  for (int img = 0; img < 2; ++img) {
    for (int y = ya; y < yb; ++y) {
      const float* lr[3];
      for (int c = 0; c < 3; ++c) {
        const T* p = src[img] + c * sc + y * sh + xa;
        float* o = line + (c + 3 * (y & 1)) * SW;
        linear_row(p, n, k ? 1.0f : J.scale, J.lut, k > 0, o);
        lr[c] = o;
        if (down && y >= y0 && y < y0 + h && ((y & 1) || y + 1 == y0 + h)) {
          const float* hi = line + c * SW + (x0 - xa);
          const float* lo = (y & 1) ? o + (x0 - xa) : hi;
          pool2_row(hi, lo, w / 2, half + ((img * 3 + c) * (TH / 2) + (y - y0) / 2) * (TW / 2));
          if (w & 1)
            half[((img * 3 + c) * (TH / 2) + (y - y0) / 2) * (TW / 2) + w / 2] =
                0.5f * (hi[w - 1] + lo[w - 1]);
        }
      }
      float* o[3];
      for (int c = 0; c < 3; ++c) o[c] = U(img, c, y) + lead;
      xyb_row(lr[0], lr[1], lr[2], n, o[0], o[1], o[2]);
      for (int c = 0; c < 3; ++c) {
        for (int i = 0; i < lead; ++i) o[c][i - lead] = 0.0f;
        for (int i = n; i < w + 2 * R + VL - lead; ++i) o[c][i] = 0.0f;
      }
    }
  }
  if (down)
    for (int img = 0; img < 2; ++img)
      for (int c = 0; c < 3; ++c) {
        float* hb = half + (img * 3 + c) * (TH / 2) * (TW / 2);
        const Level& B = J.lv[1];
        float* dst = J.lin + J.plane(1, img, c, J.n) + static_cast<int64_t>(y0 / 2) * B.w + x0 / 2;
        for (int y = 0; y < (h + 1) / 2; ++y)
          std::memcpy(dst + static_cast<int64_t>(y) * B.w, hb + y * (TW / 2), sizeof(float) * ((w + 1) / 2));
        mip(J, 1, img, c, x0, y0, hb);
      }

  // filter mass missing per column; the whole tile shares it
  float miss_x[TW + VL] = {0.0f};
  const bool edge_x = x0 < R || x0 + w + R > L.w;
  if (edge_x)
    for (int i = 0; i < w; ++i)
      miss_x[i] = J.miss[std::max(0, R - (x0 + i))] + J.miss[std::max(0, x0 + i + R - (L.w - 1))];

  for (int c = 0; c < 3; ++c) {
    VSum sums[6];
    for (int y = y0 - R; y < y0 + h + R; ++y) {
      float* r = ring + static_cast<size_t>((y - (y0 - R)) % 9) * 4 * SW;
      if (y < 0 || y >= L.h) {
        std::memset(r, 0, sizeof(float) * 4 * SW);
      } else {
        const float *a = U(0, c, y), *b = U(1, c, y);
        for (int i = 0; i < w + 2 * R; i += VL) {
          const vf va = vf::load(a + i), vb = vf::load(b + i), d = va - vb;
          fmadd(va, va, vb * vb).store(prod + i);
          (d * d).store(prod + SW + i);
        }
        for (int i = 0; i < w; i += VL) {
          blur_h(a + R + i, J.w).store(r + i);
          blur_h(b + R + i, J.w).store(r + SW + i);
          blur_h(prod + R + i, J.w).store(r + 2 * SW + i);
          blur_h(prod + SW + R + i, J.w).store(r + 3 * SW + i);
        }
      }
      const int oy = y - R;
      if (oy < y0) continue;
      const float* rows[9];
      for (int j = 0; j < 9; ++j) rows[j] = ring + static_cast<size_t>((oy - y0 + j) % 9) * 4 * SW;
      const float *a = U(0, c, oy) + R, *b = U(1, c, oy) + R;
      if (edge_x || oy < R || oy + R >= L.h)
        map_row<true>(rows, a, b, w, J.w, miss_x,
                      J.miss[std::max(0, R - oy)] + J.miss[std::max(0, oy + R - (L.h - 1))], CEN[c], sums);
      else
        map_row<false>(rows, a, b, w, J.w, miss_x, 0.0f, CEN[c], sums);
    }
    for (int i = 0; i < 6; ++i) out[c * 6 + i] = sums[i].sum();
  }
}

int run(const void* x, const void* y, int dtype, int N, int H, int W, int64_t sn, int64_t sc,
        int64_t sh, double inv_l, const float* lut, const double* taps, const double* weights,
        double* out) {
  Job J{};
  J.scale = static_cast<float>(inv_l);
  J.lut = lut;
  double m = 0.0;
  for (int j = 0; j <= R; ++j) {
    J.w[j] = static_cast<float>(taps[R + 1 + j]);
    J.miss[j] = static_cast<float>(m);           // the j outermost of the nine
    m += taps[1 + j];
  }
  // enough tiles to go round
  J.th = static_cast<int64_t>(H) * W >= static_cast<int64_t>(4) * num_threads() * TW * TH ? TH : TH / 2;
  int64_t nf = 0;
  for (int k = 0, h = H, w = W; k < NS; ++k) {
    if (k) {
      if (h < 8 || w < 8) break;                 // upstream tests the scale above
      h = (h + 1) / 2;
      w = (w + 1) / 2;
    }
    Level& L = J.lv[k];
    L.h = h;
    L.w = w;
    L.tx = (w + TW - 1) / TW;
    L.ty = (h + J.th - 1) / J.th;
    L.first = J.tiles;
    J.tiles += static_cast<int64_t>(L.tx) * L.ty;
    L.off = nf;
    if (k) nf += static_cast<int64_t>(6) * h * w;
    J.scales = k + 1;
  }
  Buf<float> lin(static_cast<size_t>(nf) + 1);
  Buf<double> part(static_cast<size_t>(J.tiles) * 18);
  J.lin = lin.data();
  J.n = 0;                                       // the pyramid holds one image pair

  for (int n = 0; n < N; ++n) {
    const Level& L0 = J.lv[0];
    int rc = parallel_for(static_cast<int64_t>(L0.tx) * L0.ty, [&](int64_t t) {
      FA_IQA_DISPATCH(dtype, {
        const scalar_t* src[2] = {static_cast<const scalar_t*>(x) + n * sn,
                                  static_cast<const scalar_t*>(y) + n * sn};
        tile(J, 0, src, sc, sh, static_cast<int>(t % L0.tx), static_cast<int>(t / L0.tx),
             &part[18 * t]);
      })
      return FA_OK;
    });
    if (rc != FA_OK) return rc;
    const int64_t n0 = static_cast<int64_t>(L0.tx) * L0.ty;
    rc = parallel_for(J.tiles - n0, [&](int64_t i) {
      const int64_t t = i + n0;
      int k = 1;
      while (k + 1 < J.scales && t >= J.lv[k + 1].first) ++k;
      const Level& L = J.lv[k];
      const int b = static_cast<int>(t - L.first);
      const float* src[2] = {J.lin + J.plane(k, 0, 0, 0), J.lin + J.plane(k, 1, 0, 0)};
      tile(J, k, src, static_cast<int64_t>(L.h) * L.w, L.w, b % L.tx, b / L.tx, &part[18 * t]);
    });
    if (rc != FA_OK) return rc;

    double s = 0.0;
    const double* wt = weights;
    for (int c = 0; c < 3; ++c)
      for (int k = 0; k < J.scales; ++k) {
        const Level& L = J.lv[k];
        const double inv = 1.0 / (static_cast<double>(L.h) * L.w);
        double v[6] = {0.0};
        for (int64_t t = L.first, e = t + static_cast<int64_t>(L.tx) * L.ty; t < e; ++t)
          for (int i = 0; i < 6; ++i) v[i] += part[18 * t + c * 6 + i];
        for (int norm = 0; norm < 2; ++norm)
          for (int map = 0; map < 3; ++map) {
            const double a = v[2 * map + norm] * inv;
            s += *wt++ * std::fabs(norm ? std::sqrt(std::sqrt(a)) : a);
          }
      }
    s *= 0.9562382616834844;
    s = 2.326765642916932 * s - 0.020884521182843837 * s * s + 6.248496625763138e-05 * s * s * s;
    out[n] = s <= 0.0 ? 100.0 : 100.0 - 10.0 * std::pow(s, 0.6276336467831387);
  }
  return FA_OK;
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: the 11 filter taps; weights: 108 doubles; lut: 256 floats, uint8 ->
// linear light (uint8 input only). out: N doubles.
FA_API int fa_iqa_cpu_ssimulacra2(const void* x, const void* y, int dtype, int N, int H, int W,
                                  int64_t sn, int64_t sc, int64_t sh, double inv_l, const void* lut,
                                  const double* taps, const double* weights, double* out) {
  if (!x || !y || !taps || !weights || !out || (dtype == FA_U8 && !lut)) return FA_E_ARG;
  if (N < 1 || H < 8 || W < 8) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  FA_IQA_TRY(return fa::iqa::run(x, y, dtype, N, H, W, sn, sc, sh, inv_l,
                                 static_cast<const float*>(lut), taps, weights, out);)
}

}  // extern "C"
