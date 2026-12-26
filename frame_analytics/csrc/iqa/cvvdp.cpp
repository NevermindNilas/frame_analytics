// ColorVideoVDP on the CPU: level by level, each level one pass over 2-D tiles.
//
// A tile walks down its rows once and does everything on the way: the display
// model (level 0) or a copy of the stored level, the next level's rows, the
// contrast against them, the masking blur and the pooling. Rows live in small
// rings per thread, so level 0 is never stored and only the level being read
// and the one being written exist in memory. What a tile computes outside its
// own area (ten rows and columns of level 0, six of contrast) is computed
// again by its neighbours.
//
// Clips do the same for up to CF frames together, which share the display
// model of the frames their temporal filters have in common.
//
// Identical images: both go through the same instructions, so the difference
// is exactly 0 in every band.

#include "iqa_cpu.h"
#include "cvvdp_params.h"

#include <thread>
#include <vector>

namespace fa {
namespace iqa {
namespace {

constexpr int R = CV_R;
constexpr int CF = 4;                  // clip frames per group
constexpr int PAD = 2 * VL;            // vector reads and writes may run this far past a row

#define CV_FOR(I, N) for (int I = 0; I < (N); ++I)

// --------------------------------------------------------------------------
// maths
// --------------------------------------------------------------------------

// round(t) = as_float(r) - ROUND, and the low bits of r are the integer (|t| < 2^22)
constexpr float ROUND = 12582912.0f;

// 2^(t) from r = t + ROUND and the remainder f = t - round(t); 1 ulp
FA_INLINE vf exp2_parts(vf r, vf f) {
  vf y = fmadd(f, vf(0.00015403512225020677f), vf(0.0013390735257416964f));
  y = fmadd(f, y, vf(0.009618237614631653f));
  y = fmadd(f, y, vf(0.05550357326865196f));
  y = fmadd(f, y, vf(0.24022649228572845f));
  y = fmadd(f, y, vf(0.6931471824645996f));
  y = fmadd(f, y, vf(1.0f));
  return y * as_float(shl<23>(as_int(r) + vi(127)));
}
FA_INLINE vf exp2v(vf x) {
  const vf r = x + vf(ROUND);
  return exp2_parts(r, x - (r - vf(ROUND)));
}
// log2(x) = e + l for normal x > 0 (a NaN does not survive)
FA_INLINE void log2_parts(vf x, vf& e, vf& l) {
  const vi off(0x3f3504f3);
  const vi ix = as_int(x) - off;
  e = to_float(sar<23>(ix));
  const vf f = as_float((ix & vi(0x007fffff)) + off) - vf(1.0f);
  const vf f2 = f * f;
  // even and odd powers side by side: a shorter chain than Horner's
  vf a = fmadd(f2, vf(0.12583698332309723f), vf(0.21571561694145203f));
  vf b = fmadd(f2, vf(-0.20726972818374634f), vf(-0.23894482851028442f));
  a = fmadd(f2, a, vf(0.28791624307632446f));
  b = fmadd(f2, b, vf(-0.3607036769390106f));
  a = fmadd(f2, a, vf(0.48091062903404236f));
  b = fmadd(f2, b, vf(-0.7213473320007324f));
  a = fmadd(f2, a, vf(1.4426950216293335f));
  l = f * fmadd(f, b, a);
}
FA_INLINE vf log2v(vf x) {
  vf e, l;
  log2_parts(x, e, l);
  return e + l;
}
// x^y for normal x > 0 and a normal result. The integer part of y log2(x) is
// taken off before the rounding of the sum can cost anything.
FA_INLINE vf powv(vf x, vf y) {
  vf e, l;
  log2_parts(x, e, l);
  const vf r = fmadd(y, e, y * l) + vf(ROUND);
  const vf f = fmadd(y, l, fmadd(y, e, vf(ROUND) - r));
  return exp2_parts(r, f);
}
// e^x - 1 on [-1.12, 0]
FA_INLINE vf expm1v(vf x) {
  vf y = fmadd(x, vf(1.6680958196957363e-06f), vf(2.2690453988616355e-05f));
  y = fmadd(x, y, vf(0.00019609414448495954f));
  y = fmadd(x, y, vf(0.001387372612953186f));
  y = fmadd(x, y, vf(0.008332743309438229f));
  y = fmadd(x, y, vf(0.04166653752326965f));
  y = fmadd(x, y, vf(0.1666666567325592f));
  y = fmadd(x, y, vf(0.5f));
  return x * fmadd(x, y, vf(1.0f));
}
// With the constant first these keep a NaN in x.
FA_INLINE vf at_least(vf x, float lo) { return vmax(vf(lo), x); }
FA_INLINE vf at_most(vf x, float hi) { return vmin(vf(hi), x); }
FA_INLINE vf clampv(vf x, float lo, float hi) { return at_most(at_least(x, lo), hi); }

inline int reflect(int i, int n) { return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i; }     // -1 -> 1
inline int mirror(int i, int n) { return i < 0 ? -1 - i : i >= n ? 2 * n - 1 - i : i; }    // -1 -> 0

// --------------------------------------------------------------------------
// the model, in float32
// --------------------------------------------------------------------------

struct Model {
  float dkl[9], inv_l, gamma, exposure, peak, gain, base, lin_lo, reflected;
  float dark;                          // CV_GAMMA: codes whose power is 0, or not normal
  int eotf, past_eotf;
  float axis_a, axis_b;                // log2(luminance) -> node
  float q[4], epsq[4], cross[16], p, epsp, d_max, k;
  float bh[R + 1], bv[R + 1];          // blur taps by distance; bh includes k
  const float *csf, *lut;

  Model(const CvParams& P, const float* csf_, const float* lut_) : csf(csf_), lut(lut_) {
    CV_FOR(i, 9) dkl[i] = static_cast<float>(P.dkl[i]);
    inv_l = static_cast<float>(P.inv_l);
    eotf = static_cast<int>(P.eotf);
    past_eotf = static_cast<int>(P.past_eotf);
    gamma = static_cast<float>(P.gamma);
    dark = std::max(1e-30f, static_cast<float>(std::exp2(-126.0 / P.gamma)));
    exposure = static_cast<float>(P.exposure);
    peak = static_cast<float>(P.peak);
    gain = static_cast<float>(P.gain);
    base = static_cast<float>(P.base);
    lin_lo = static_cast<float>(P.lin_lo);
    reflected = static_cast<float>(P.reflected);
    axis_a = static_cast<float>(P.axis_scale * 0.693147180559945309);
    axis_b = static_cast<float>(-P.axis_lo * P.axis_scale);
    // the powers of eps come from the same code as the pixels', so that no
    // difference gives exactly 0
    float t[VL];
    const vf eps(static_cast<float>(CV_EPS));
    CV_FOR(c, 4) {
      q[c] = static_cast<float>(P.q[c]);
      powv(eps, vf(q[c])).store(t);
      epsq[c] = t[0];
    }
    CV_FOR(i, 16) cross[i] = static_cast<float>(P.cross[i]);
    p = static_cast<float>(P.p);
    powv(eps, vf(p)).store(t);
    epsp = t[0];
    d_max = static_cast<float>(P.d_max);
    k = static_cast<float>(P.k);
    CV_FOR(i, R + 1) {
      bh[i] = static_cast<float>(P.blur[i] * P.k);
      bv[i] = static_cast<float>(P.blur[i]);
    }
  }
};

// Code value / L -> cd/m^2 (HLG: scene light, the OOTF still to come)
FA_INLINE vf emit(const Model& m, vf v) {
  if (m.eotf == CV_LINEAR) return clampv(v * vf(m.exposure), m.lin_lo, m.peak) + vf(m.reflected);
  v = clampv(v, 0.0f, 1.0f);
  const vf nan = v - v;                          // 0, or the input's NaN
  vf rel;
  if (m.eotf == CV_SRGB) {
    const vf hi = powv(fmadd(v, vf(1.0f / 1.055f), vf(0.055f / 1.055f)), vf(2.4f));
    rel = select(v <= vf(0.04045f), v * vf(1.0f / 12.92f), hi);
  } else if (m.eotf == CV_PQ) {
    // t = v^(1/m) is close to 1: carry t - 1, or float32 loses a digit
    const vf t1 = expm1v(vlog(at_least(v, 1e-30f)) * vf(1.0f / 78.84375f));
    const vf r = at_least(t1 + vf(0.1640625f), 0.0f) / fnmadd(vf(18.6875f), t1, vf(0.1640625f));
    const vf y = powv(at_least(r, 1e-6f), vf(1.0f / 0.1593017578125f));
    const vf lum = vf(10000.0f) * mask_and(r > vf(1e-6f), y);     // below it: < 1e-33
    return clampv(lum * vf(m.exposure), 0.005f, m.peak) + vf(m.base) + nan;
  } else if (m.eotf == CV_HLG) {
    const vf e = vexp((v - vf(0.55991073f)) * vf(1.0f / 0.17883277f));
    return select(v <= vf(0.5f), v * v * vf(1.0f / 3.0f), (e + vf(0.28466892f)) * vf(1.0f / 12.0f)) + nan;
  } else {
    rel = mask_and(v > vf(m.dark), powv(at_least(v, m.dark), vf(m.gamma)));
  }
  if (m.exposure != 1.0f) rel = clampv(rel * vf(m.exposure), 0.0f, 1.0f);
  return fmadd(rel, vf(m.gain), vf(m.base)) + nan;
}
FA_INLINE void hlg_ootf(const Model& m, vf (&v)[3]) {
  const vf ys = fmadd(vf(0.2627f), v[0], fmadd(vf(0.6780f), v[1], vf(0.0593f) * v[2]));
  const vf g = powv(at_least(ys, 1e-12f), vf(m.gamma));
  CV_FOR(c, 3) {
    vf t = v[c] * g;
    if (m.exposure != 1.0f) t = clampv(t * vf(m.exposure), 0.0f, 1.0f);
    v[c] = fmadd(t, vf(m.gain), vf(m.base));
  }
}

// n codes -> light
template <typename T>
FA_INLINE void light_row(const Model& m, const T* p, int n, float* out) {
  load_row(p, n, m.inv_l, out);
  for (int i = 0; i < n; i += VL) emit(m, vf::load(out + i)).store(out + i);
}
template <>
FA_INLINE void light_row<uint8_t>(const Model& m, const uint8_t* p, int n, float* out) {
  CV_FOR(i, n) out[i] = m.lut[p[i]];
}

// n pixels of an RGB row -> DKL; eotf: the model's, or CV_DKL for a row that is
// DKL already. As everywhere here, short loops: a power is one long chain of
// latencies, and only a small body lets many overlap.
template <typename T>
void front_row(const Model& m, int eotf, const T* const (&rgb)[3], int n, float* const (&out)[3]) {
  if (eotf == CV_DKL) {
    CV_FOR(c, 3) load_row(rgb[c], n, 1.0f, out[c]);
    return;
  }
  light_row(m, rgb[0], n, out[0]);
  const float* in[3] = {out[0], out[0], out[0]};
  for (int c = 1; c < 3; ++c)
    if (rgb[c] != rgb[0]) {
      light_row(m, rgb[c], n, out[c]);
      in[c] = out[c];
    }
  vf w[9];
  CV_FOR(i, 9) w[i] = vf(m.dkl[i]);
  for (int i = 0; i < n; i += VL) {
    vf v[3] = {vf::load(in[0] + i), vf::load(in[1] + i), vf::load(in[2] + i)};
    if (m.eotf == CV_HLG) hlg_ootf(m, v);
    CV_FOR(c, 3) fmadd(w[3 * c], v[0], fmadd(w[3 * c + 1], v[1], w[3 * c + 2] * v[2])).store(out[c] + i);
  }
}

// --------------------------------------------------------------------------
// the input of one group of frames
// --------------------------------------------------------------------------

struct Input {
  const void* img[2];                  // test, reference
  const void* past[2];
  int64_t sn, sc, sh, pn, pc, ph;
  int frames;                          // to be scored together; 1 for an image
  int first;                           // images: the image. Clips: 0
  // clips: entry m of the window is frame src[m] of the call, or past slot -1 - src[m]
  int entries;
  std::vector<int> src;
  std::vector<float> w;                // [entry][frame][channel]
};

struct Level {
  int h, w, p;                         // p: pitch
  size_t size() const { return static_cast<size_t>(h) * p; }
};

// Everything one level's tiles share.
struct Job {
  const Model& m;
  const Input& in;
  Level a, b;                          // this level and the next
  const float* cur;                    // [frame][image][channel][y][x]; null: level 0
  float* next;
  const float* tab;                    // [channel][value, step][node]
};

template <typename T>
FA_INLINE const T* code_row(const Input& in, int im, int s, int c, int y) {
  return s >= 0 ? static_cast<const T*>(in.img[im]) + s * in.sn + c * in.sc + y * in.sh
                : static_cast<const T*>(in.past[im]) + (-1 - s) * in.pn + c * in.pc + y * in.ph;
}

// Table look-up between nodes. Neighbouring pixels are mostly within a few
// nodes of each other, which one permute per table then covers.
struct Nodes {
#if defined(FA_AVX2)
  __m256i idx;
  int base;
  FA_INLINE explicit Nodes(vf pos, vf& frac) {
    __m256i n = _mm256_cvttps_epi32(pos.v);      // a NaN gives INT_MIN
    n = _mm256_min_epi32(_mm256_max_epi32(n, _mm256_setzero_si256()), _mm256_set1_epi32(CV_NODES - 2));
    frac = pos - vf(_mm256_cvtepi32_ps(n));
    base = _mm_cvtsi128_si32(_mm256_castsi256_si128(n)) - 3;
    base = base < 0 ? 0 : base > CV_NODES - 8 ? CV_NODES - 8 : base;
    const __m256i d = _mm256_sub_epi32(n, _mm256_set1_epi32(base));
    if (_mm256_testz_si256(d, _mm256_set1_epi32(~7))) {
      idx = d;
    } else {
      idx = n;
      base = -1;
    }
  }
  FA_INLINE vf at(const float* t) const {
    return base >= 0 ? _mm256_permutevar8x32_ps(_mm256_loadu_ps(t + base), idx)
                     : _mm256_i32gather_ps(t, idx, 4);
  }
#else
  int idx[VL];
  FA_INLINE explicit Nodes(vf pos, vf& frac) {
    float p[VL], n[VL];
    pos.store(p);
    CV_FOR(i, VL) {
      const float c = p[i] > 0.0f ? p[i] : 0.0f;
      idx[i] = static_cast<int>(c < CV_NODES - 2 ? c : CV_NODES - 2.0f);
      n[i] = static_cast<float>(idx[i]);
    }
    frac = pos - vf::load(n);
  }
  FA_INLINE vf at(const float* t) const {
    float r[VL];
    CV_FOR(i, VL) r[i] = t[idx[i]];
    return vf::load(r);
  }
#endif
};

// a, b: 16 elements -> the even and the odd ones
FA_INLINE void split(vf a, vf b, vf& even, vf& odd) {
#if defined(FA_AVX2)
  even = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a.v, b.v, 0x88)), 0xD8));
  odd = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(_mm256_shuffle_ps(a.v, b.v, 0xDD)), 0xD8));
#else
  float p[2 * VL], e[VL], o[VL];
  a.store(p);
  b.store(p + VL);
  CV_FOR(i, VL) { e[i] = p[2 * i]; o[i] = p[2 * i + 1]; }
  even = vf::load(e);
  odd = vf::load(o);
#endif
}
FA_INLINE void interleave(vf even, vf odd, float* p) {
#if defined(FA_AVX2)
  const __m256 a = _mm256_unpacklo_ps(even.v, odd.v), b = _mm256_unpackhi_ps(even.v, odd.v);
  _mm256_storeu_ps(p, _mm256_permute2f128_ps(a, b, 0x20));
  _mm256_storeu_ps(p + 8, _mm256_permute2f128_ps(a, b, 0x31));
#else
  float e[VL], o[VL];
  even.store(e);
  odd.store(o);
  CV_FOR(i, VL) { p[2 * i] = e[i]; p[2 * i + 1] = o[i]; }
#endif
}

// --------------------------------------------------------------------------
// one tile
// --------------------------------------------------------------------------

struct Rings { };

template <typename T, int CH>
void tile(const Job& J, int x0, int x1, int y0, int y1, double* sums) {
  const Model& M = J.m;
  const int H = J.a.h, W = J.a.w, Hn = J.b.h, Wn = J.b.w, F = J.in.frames;
  const bool blur = std::min(H, W) > R;
  // columns: contrast on [xa, xb), the coarser level on [ca, cb), this one on [fa, fb)
  const int xa = std::max(0, x0 - R), xb = std::min(W, x1 + R);
  const int ca = std::max(0, xa / 2 - 1), cb = std::min(Wn, (xb - 1) / 2 + 2);
  const int fa = std::max(0, 2 * ca - 2), fb = std::min(W, 2 * cb + 1);
  const int nx = xb - xa, nc = cb - ca;

  // rings of rows, [slot][frame][...]; the pitches leave room for the halos
  const int fp = (fb - fa + 4 + PAD + 15) & ~15, cp = (2 * nc + 4 + 2 * PAD + 15) & ~15;
  const int mp = (nx + 2 * R + PAD + 15) & ~15, ep = (nc + 2 + PAD + 15) & ~15;
  const int entries = J.cur ? 0 : J.in.entries;
  const size_t planes = static_cast<size_t>(F) * CH;
  const size_t fine_n = 8 * 2 * planes * fp, up_n = 4 * 2 * planes * cp, diff_n = 8 * planes * mp;
  const size_t mut_n = 16 * planes * mp, front_n = static_cast<size_t>(entries) * 6 * fp;
  const size_t line_n = static_cast<size_t>(CH) * mp, split_n = 2 * static_cast<size_t>(ep);
  float* const fine = thread_scratch<Rings, float>(fine_n + up_n + diff_n + mut_n + front_n + cp + line_n + split_n);
  float* const up = fine + fine_n;
  float* const diff = up + up_n;
  float* const mut = diff + diff_n;
  float* const front = mut + mut_n;
  float* const coarse = front + front_n;         // one row, a column of halo a side
  float* const line = coarse + cp;               // one row of mutual contrast
  float* const apart = line + line_n;            // scratch of reduce()
  const auto fine_at = [&](int y, int f, int im, int c) {
    return fine + static_cast<size_t>((((y & 7) * F + f) * 2 + im) * CH + c) * fp + 2;
  };
  const auto up_at = [&](int k, int f, int im, int c) {
    return up + static_cast<size_t>((((k & 3) * F + f) * 2 + im) * CH + c) * cp;
  };
  const auto diff_at = [&](int y, int f, int c) {
    return diff + static_cast<size_t>(((y & 7) * F + f) * CH + c) * mp;
  };
  const auto mut_at = [&](int y, int f, int c) {
    return mut + static_cast<size_t>(((y & 15) * F + f) * CH + c) * mp;
  };

  // --- row y of this level, columns fa .. fb - 1 plus two mirrored ones a side
  const auto load = [&](int y) {
    const int n = fb - fa;
    if (J.cur) {
      CV_FOR(f, F) CV_FOR(im, 2) CV_FOR(c, CH)
        std::memcpy(fine_at(y, f, im, c),
                    J.cur + ((f * 2 + im) * CH + c) * J.a.size() + static_cast<size_t>(y) * J.a.p + fa,
                    sizeof(float) * n);
    } else if (CH == 3) {
      CV_FOR(im, 2) {
        const T* const rgb[3] = {code_row<T>(J.in, im, J.in.first, 0, y) + fa,
                                 code_row<T>(J.in, im, J.in.first, 1, y) + fa,
                                 code_row<T>(J.in, im, J.in.first, 2, y) + fa};
        float* const out[3] = {fine_at(y, 0, im, 0), fine_at(y, 0, im, 1), fine_at(y, 0, im, 2)};
        front_row(M, M.eotf, rgb, n, out);
      }
    } else {
      CV_FOR(m, entries) CV_FOR(im, 2) {
        const int s = J.in.src[m];
        const T* const rgb[3] = {code_row<T>(J.in, im, s, 0, y) + fa,
                                 code_row<T>(J.in, im, s, 1, y) + fa,
                                 code_row<T>(J.in, im, s, 2, y) + fa};
        float* const o = front + (static_cast<size_t>(im) * entries * 3 + m * 3) * fp;
        float* const out[3] = {o, o + fp, o + 2 * fp};
        front_row(M, s < 0 ? M.past_eotf : M.eotf, rgb, n, out);
      }
      CV_FOR(f, F) CV_FOR(im, 2) CV_FOR(c, CH) {
        // the entries this frame's filter covers
        const float* w = J.in.w.data();
        int m0 = 0, m1 = entries;
        while (m0 < m1 && w[(m0 * F + f) * 4 + c] == 0.0f) ++m0;
        while (m1 > m0 && w[((m1 - 1) * F + f) * 4 + c] == 0.0f) --m1;
        const float* o = front + (static_cast<size_t>(im) * entries * 3 + c % 3) * fp;
        float* d = fine_at(y, f, im, c);
        for (int i = 0; i < n; i += VL) {
          vf a(0.0f);
          for (int m = m0; m < m1; ++m)
            a = fmadd(vf(w[(m * F + f) * 4 + c]), vf::load(o + static_cast<size_t>(3 * m) * fp + i), a);
          a.store(d + i);
        }
      }
    }
    if (fa == 0 || fb == W)
      CV_FOR(f, F) CV_FOR(im, 2) CV_FOR(c, CH) {
        float* d = fine_at(y, f, im, c);
        if (fa == 0) { d[-1] = d[0]; d[-2] = d[std::min(1, W - 1)]; }
        if (fb == W) { d[n] = d[n - 1]; d[n + 1] = d[std::max(n - 2, 0)]; }
      }
  };

  // --- row k of the next level: written out where this tile owns it, and
  // expanded along x to this level's columns 2 ca ...
  const int own0 = x0 / 2, own1 = (x1 + 1) / 2;
  const auto reduce = [&](int k) {
    const bool own = k >= y0 / 2 && k < (y1 + 1) / 2;
    int ys[5];
    CV_FOR(j, 5) ys[j] = mirror(2 * k + j - 2, H);
    CV_FOR(f, F) CV_FOR(im, 2) CV_FOR(c, CH) {
      const float* r[5];
      CV_FOR(j, 5) r[j] = fine_at(ys[j], f, im, c) - fa + 2 * ca - 2;     // column 2 ca - 2
      float *d = coarse + 1, *ev = apart, *od = ev + ep;
      for (int i = 0; i < nc + 2; i += VL) {     // columns 2 ca - 2 ..., even and odd apart
        const auto column = [&](int j) {
          const vf t = fmadd(vf(0.25f), vf::load(r[1] + j) + vf::load(r[3] + j), vf(0.4f) * vf::load(r[2] + j));
          return fmadd(vf(0.05f), vf::load(r[0] + j) + vf::load(r[4] + j), t);
        };
        vf e, o;
        split(column(2 * i), column(2 * i + VL), e, o);
        e.store(ev + i);
        o.store(od + i);
      }
      for (int i = 0; i < nc; i += VL) {
        const vf t = fmadd(vf(0.25f), vf::load(od + i) + vf::load(od + i + 1), vf(0.4f) * vf::load(ev + i + 1));
        fmadd(vf(0.05f), vf::load(ev + i) + vf::load(ev + i + 2), t).store(d + i);
      }
      if (own && J.next)
        std::memcpy(J.next + ((f * 2 + im) * CH + c) * J.b.size() + static_cast<size_t>(k) * J.b.p + own0,
                    d + own0 - ca, sizeof(float) * (own1 - own0));
      if (ca == 0) d[-1] = d[0];
      if (cb == Wn) d[nc] = d[nc - 1];
      float* u = up_at(k, f, im, c);
      for (int i = 0; i < nc; i += VL) {
        const vf a = vf::load(d + i - 1), b = vf::load(d + i), g = vf::load(d + i + 1);
        interleave(fmadd(vf(0.1f), a + g, vf(0.8f) * b), vf(0.5f) * (b + g), u + 2 * i);
      }
    }
  };

  // --- contrast of row y: |difference| into its ring, mutual contrast blurred along x
  const auto contrast = [&](int y) {
    const int k = y >> 1, odd = y & 1, off = xa - 2 * ca;
    const int kp = std::max(k - 1, 0), kn = std::min(k + 1, Hn - 1);
    CV_FOR(f, F) {
      const float *px[2][CH], *e0[2][CH], *e1[2][CH], *e2[2][CH];
      float *df[CH], *mu[CH];
      CV_FOR(c, CH) {
        CV_FOR(im, 2) {
          px[im][c] = fine_at(y, f, im, c) + xa - fa;
          e0[im][c] = up_at(kp, f, im, c) + off;
          e1[im][c] = up_at(k, f, im, c) + off;
          e2[im][c] = up_at(kn, f, im, c) + off;
        }
        df[c] = diff_at(y, f, c);
        mu[c] = line + c * mp + R;
      }
      for (int i = 0; i < nx; i += VL) {
        vf d[2][CH], inv[2], pos;
        CV_FOR(im, 2) CV_FOR(c, CH) {
          vf ex = odd ? vf(0.5f) * (vf::load(e1[im][c] + i) + vf::load(e2[im][c] + i))
                      : fmadd(vf(0.1f), vf::load(e0[im][c] + i) + vf::load(e2[im][c] + i),
                              vf(0.8f) * vf::load(e1[im][c] + i));
          if (c == 0) {                          // the background luminance
            const vf bg = at_least(ex, 0.01f);
            inv[im] = vf(1.0f) / bg;
            if (im == 1) pos = clampv(fmadd(log2v(bg), vf(M.axis_a), vf(M.axis_b)), 0.0f, CV_NODES - 1.0f);
          }
          d[im][c] = vf::load(px[im][c] + i) - ex;
        }
        vf frac;
        const Nodes n(pos, frac);
        CV_FOR(c, CH) {
          const float* t = J.tab + 2 * CV_NODES * c;
          const vf s = exp2v(fmadd(frac, n.at(t + CV_NODES), n.at(t)));
          const vf ct = at_most(d[0][c] * inv[0], 1000.0f), cr = at_most(d[1][c] * inv[1], 1000.0f);
          (vabs(ct - cr) * s).store(df[c] + i);
          (vmin(vabs(ct), vabs(cr)) * s).store(mu[c] + i);
        }
      }
      CV_FOR(c, CH) {
        float *m = mu[c] + x0 - xa, *o = mut_at(y, f, c);
        const int n = x1 - x0;
        if (!blur) {
          for (int i = 0; i < n; i += VL) (vf(M.k) * vf::load(m + i)).store(o + i);
          continue;
        }
        if (xa == 0) CV_FOR(t, R - x0) mu[c][-1 - t] = mu[c][1 + t];
        if (xb == W) for (int t = 1; t <= x1 + R - W; ++t) mu[c][nx - 1 + t] = mu[c][nx - 1 - t];
        for (int i = 0; i < n; i += VL) {
          vf a = vf(M.bh[0]) * vf::load(m + i);
          for (int t = 1; t <= R; ++t) a = fmadd(vf(M.bh[t]), vf::load(m + i - t) + vf::load(m + i + t), a);
          a.store(o + i);
        }
      }
    }
  };

  // --- masking and pooling of row y. Short loops on purpose: a power is one
  // long chain of latencies, and only a small body lets many of them overlap.
  const auto pool = [&](int y) {
    const int n = x1 - x0;
    int ys[2 * R + 1];
    CV_FOR(t, 2 * R + 1) ys[t] = blur ? reflect(y + t - R, H) : y;
    const vf eps(static_cast<float>(CV_EPS)), one(1.0f), dm(M.d_max);
    CV_FOR(f, F) {
      float *mask[CH], *df[CH];
      CV_FOR(c, CH) {
        const vf q(M.q[c]), epsq(M.epsq[c]), p(M.p), epsp(M.epsp);
        const float* r[2 * R + 1];
        CV_FOR(t, 2 * R + 1) r[t] = mut_at(ys[t], f, c);
        float* m = mask[c] = line + static_cast<size_t>(c) * mp;
        if (blur) {
          vf w[R + 1];
          CV_FOR(t, R + 1) w[t] = vf(M.bv[t]);
          for (int i = 0; i < n; i += VL) {
            vf a = w[0] * vf::load(r[R] + i);
            for (int t = 1; t <= R; ++t) a = fmadd(w[t], vf::load(r[R - t] + i) + vf::load(r[R + t] + i), a);
            (powv(a + eps, q) - epsq).store(m + i);
          }
        } else {
          for (int i = 0; i < n; i += VL) (powv(vf::load(r[R] + i) + eps, q) - epsq).store(m + i);
        }
        float* d = df[c] = diff_at(y, f, c) + x0 - xa;
        for (int i = 0; i < n; i += VL) (powv(vf::load(d + i) + eps, p) - epsp).store(d + i);
      }
      CV_FOR(c, CH) {
        vf w[CH], sum(0.0f);
        CV_FOR(t, CH) w[t] = vf(M.cross[4 * t + c]);
        for (int i = 0; i < n; i += VL) {
          vf by = one;
          CV_FOR(t, CH) by = fmadd(vf::load(mask[t] + i), w[t], by);
          const vf d = vf::load(df[c] + i);
          const vf v = dm * d / fmadd(dm, by, d);
          sum += mask_and(first_n(std::min(n - i, VL)), v * (v + eps + eps));
        }
        sums[f * CH + c] += hsum(sum);
      }
    }
  };

  CV_FOR(i, F * CH) sums[i] = 0.0;
  const int ka = std::max(0, y0 - R) / 2, yb = std::min(H, y1 + R);
  int k = std::max(0, ka - 1), y = std::max(0, 2 * k - 2), at = 2 * ka, done = y0;
  for (int kk = ka; 2 * kk < yb; ++kk) {
    for (; k <= std::min(kk + 1, Hn - 1); ++k) {
      for (; y <= std::min(2 * k + 2, H - 1); ++y) load(y);
      reduce(k);
    }
    for (; at < std::min(2 * kk + 2, yb); ++at) contrast(at);
    for (; done < y1 && (at == H || !blur ? done < at : done + R < at); ++done) pool(done);
  }
}

// --------------------------------------------------------------------------
// all tiles of all levels, as one parallel loop
// --------------------------------------------------------------------------

// Difference of one frame by channel and band.
typedef double Bands[4][CV_MAX_BANDS + 1];

inline double root(double m) { return m / (std::sqrt(m + CV_EPS) + std::sqrt(CV_EPS)); }     // of a mean square
inline double quart(double x) { return std::pow(x + CV_EPS, 4.0) - std::pow(CV_EPS, 4.0); }
inline double root4(double s) { return std::pow((s < 0.0 ? 0.0 : s) + CV_EPS, 0.25) - std::pow(CV_EPS, 0.25); }

// 4-norm over the bands, then over the channels
inline double pool_bands(const CvParams& P, const Bands& q, int ch, int bands) {
  double r = 0.0;
  CV_FOR(c, ch) {
    double s = 0.0;
    for (int l = 0; l <= bands; ++l) s += quart(q[c][l] * P.ch_w[c] * (l == bands ? P.base_w[c] : 1.0));
    r += quart(root4(s));
  }
  return root4(r);
}

// The baseband, against the image mean and without masking. g: [image][channel][y][x]
template <int CH>
void baseband(const Model& M, const Level& a, const float* g, int bands, Bands& q) {
  const float *t = g, *r = g + CH * a.size();
  double mt = 0.0, mr = 0.0;
  CV_FOR(y, a.h) CV_FOR(x, a.w) {
    const float vt = t[static_cast<size_t>(y) * a.p + x], vr = r[static_cast<size_t>(y) * a.p + x];
    mt += vt < 0.01f ? 0.01f : vt;
    mr += vr < 0.01f ? 0.01f : vr;
  }
  const double n = static_cast<double>(a.h) * a.w;
  mt /= n;
  mr /= n;
  double pos = std::log2(mr) * M.axis_a + M.axis_b;
  pos = pos > 0.0 ? std::min(pos, CV_NODES - 1.0) : 0.0;
  const int node = std::min(static_cast<int>(pos), CV_NODES - 2);
  CV_FOR(c, CH) {
    const float* e = M.csf + ((bands * CV_NODES + node) * CH + c) * 2;
    const double s = std::exp2(e[0] + (pos - node) * e[1]);
    double sum = 0.0;
    CV_FOR(y, a.h) CV_FOR(x, a.w) {
      const size_t j = c * a.size() + static_cast<size_t>(y) * a.p + x;
      const double ct = t[j] / mt, cr = r[j] / mr;
      const double d = std::fabs((ct > 1000.0 ? 1000.0 : ct) - (cr > 1000.0 ? 1000.0 : cr)) * s;
      sum += d * (d + 2.0 * CV_EPS);
    }
    q[c][bands] = root(sum / n);
  }
}

struct Step {
  Level a, b;
  int tw, th, nx, ny;                  // tiles
  int first;                           // number of the first
  size_t next;                         // level b in a slot
  float tab[4 * 2 * CV_NODES];
};

// Tiles for one level: enough to balance fast and slow cores, large enough to
// be worth a task, and of the shape that computes least twice.
inline void tiling(Step& s, int frames, int most) {
  const double px = static_cast<double>(s.a.h) * s.a.w * frames;
  most = static_cast<int>(std::min(std::max(px / 4096.0, 1.0), static_cast<double>(most)));
  double best = 1e300;
  for (int nx = 1; nx <= most; ++nx) {
    const int ny = (most + nx - 1) / nx;
    const int w = std::min(s.a.w, ((s.a.w + nx - 1) / nx + 31) & ~31);
    const int h = std::min(s.a.h, ((s.a.h + ny - 1) / ny + 1) & ~1);
    const double cost = (w + 16.0) * (h + 14.0) / (static_cast<double>(w) * h) + (w > 400 ? 1.0 : 0.0);
    if (cost < best) { best = cost; s.tw = w; s.th = h; }
  }
  s.nx = (s.a.w + s.tw - 1) / s.tw;
  s.ny = (s.a.h + s.th - 1) / s.th;
}

// Another thread is working on it: tasks are handed out in order and wait for
// earlier ones only.
FA_INLINE void wait_for(const std::atomic<bool>& done) {
  for (int i = 0; !done.load(std::memory_order_acquire); ++i)
    if (i > 100) std::this_thread::yield();
}

// Scores `sets` images (or groups of clip frames); finish(set, frame, bands).
// `slots` sets are in memory at a time. One loop runs over every tile of every
// level: level by level for the sets that share the memory, then the next ones.
// A tile waits for the tiles it reads from, a set for the slot of planes it
// inherits, so no core idles at the end of a level or an image.
template <typename T, int CH, typename Finish>
int score(const Model& M, const Input* in, int sets, int slots, int H, int W, int bands, const Finish& finish) {
  const int F = in[0].frames;                    // the largest of all sets
  std::vector<Step> steps(bands);
  Level a = {H, W, 0};
  size_t slot = 0;
  int tiles = 0;
  CV_FOR(l, bands) {
    if (a.h < 2 || a.w < 2) return FA_E_SHAPE;
    Step& s = steps[l];
    s.a = a;
    s.b = {(a.h + 1) / 2, (a.w + 1) / 2, 0};
    s.b.p = (s.b.w + 15) & ~15;
    tiling(s, F, (5 * num_threads() + slots - 1) / slots);
    s.first = tiles;
    tiles += s.nx * s.ny;
    s.next = slot;
    slot += static_cast<size_t>(F) * 2 * CH * s.b.size();
    CV_FOR(c, CH) CV_FOR(n, CV_NODES) CV_FOR(i, 2)
      s.tab[(2 * c + i) * CV_NODES + n] = M.csf[((l * CV_NODES + n) * CH + c) * 2 + i];
    a = s.b;
  }
  Buf<float> planes(slot * slots);
  std::vector<double> part(static_cast<size_t>(sets) * tiles * F * CH);
  std::vector<std::atomic<bool>> done(static_cast<size_t>(sets) * (tiles + 1));    // the last: the set
  for (auto& d : done) d.store(false, std::memory_order_relaxed);

  const auto work = [&](int l, int set, int i) {
    const std::atomic<bool>* mine = &done[static_cast<size_t>(set) * (tiles + 1)];
    float* const lev = planes.data() + slot * (set % slots);
    double* const sums = &part[static_cast<size_t>(set) * tiles * F * CH];
    const int frames = in[set].frames;
    if (i == tiles) {
      CV_FOR(j, tiles) wait_for(mine[j]);
      CV_FOR(f, frames) {
        Bands q;
        CV_FOR(l, bands) CV_FOR(c, CH) {
          const Step& s = steps[l];
          double v = 0.0;
          CV_FOR(j, s.nx * s.ny) v += sums[(static_cast<size_t>(s.first + j) * frames + f) * CH + c];
          q[c][l] = root(v / (static_cast<double>(s.a.h) * s.a.w));
        }
        baseband<CH>(M, a, lev + steps[bands - 1].next + static_cast<size_t>(f) * 2 * CH * a.size(), bands, q);
        finish(set, f, q);
      }
      return;
    }
    const Step& s = steps[l];
    const int ty = (i - s.first) / s.nx, tx = (i - s.first) % s.nx;
    const int x0 = tx * s.tw, x1 = std::min(s.a.w, x0 + s.tw), y0 = ty * s.th, y1 = std::min(s.a.h, y0 + s.th);
    if (l) {
      const Step& p = steps[l - 1];              // whose tiles hold twice the pixels
      const int h = 2 * (R + 4);                 // what a tile reads around itself
      const int u0 = std::max(2 * x0 - h, 0) / p.tw, u1 = std::min((2 * x1 + h - 1) / p.tw, p.nx - 1);
      const int v0 = std::max(2 * y0 - h, 0) / p.th, v1 = std::min((2 * y1 + h - 1) / p.th, p.ny - 1);
      for (int v = v0; v <= v1; ++v)
        for (int u = u0; u <= u1; ++u)
          wait_for(mine[p.first + v * p.nx + u]);
    } else if (set >= slots) {
      wait_for(done[static_cast<size_t>(set - slots + 1) * (tiles + 1) - 1]);
    }
    const Job J = {M, in[set], s.a, s.b, l ? lev + steps[l - 1].next : nullptr, lev + s.next, s.tab};
    tile<T, CH>(J, x0, x1, y0, y1, sums + static_cast<size_t>(i) * frames * CH);
  };
  std::atomic<int> bad{FA_OK};
  const int64_t round = static_cast<int64_t>(slots) * (tiles + 1);
  const int rc = parallel_for((sets + slots - 1) / slots * round, [&](int64_t n) {
    int i = static_cast<int>(n % round), l = 0;
    while (l < bands && i >= slots * (steps[l].first + steps[l].nx * steps[l].ny)) ++l;
    const int first = l < bands ? steps[l].first : tiles, count = l < bands ? steps[l].nx * steps[l].ny : 1;
    i -= slots * first;
    const int set = static_cast<int>(n / round) * slots + i / count;
    if (set >= sets) return;
    i = first + i % count;
    // whatever happens, the others must not wait for ever
    try { work(l, set, i); } catch (...) { bad = FA_E_NOMEM; }
    done[static_cast<size_t>(set) * (tiles + 1) + i].store(true, std::memory_order_release);
  });
  return rc ? rc : bad.load();
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// The CUDA entry point's arguments (cvvdp.cu), less the scratch and the stream.
FA_API int fa_iqa_cpu_cvvdp(const void* x, const void* y, int dtype, int N, int C, int H, int W,
                            int64_t sn, int64_t sc, int64_t sh, int bands, const double* params,
                            const float* csf, const float* lut, int ntaps, const double* taps,
                            const void* past_x, const void* past_y, int past_cap, int past_at,
                            int past_n, double* out) {
  using namespace fa::iqa;
  if (N < 1 || (C != 1 && C != 3) || H < 4 || W < 4 || bands < 1 || bands > CV_MAX_BANDS) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  if (!x || !y || !params || !csf || !out || (dtype == FA_U8 && !lut) || (ntaps && !taps) ||
      (past_n > 0 && (!past_x || !past_y)))
    return FA_E_ARG;
  FA_IQA_TRY({
    CvParams P;
    std::memcpy(&P, params, sizeof P);
    const Model M(P, csf, lut);
    Input base;
    base.img[0] = y;
    base.img[1] = x;
    base.past[0] = past_y;
    base.past[1] = past_x;
    base.sn = sn;
    base.sc = C == 1 ? 0 : sc;
    base.sh = sh;
    base.ph = W;
    base.pc = C == 1 ? 0 : static_cast<int64_t>(H) * W;
    base.pn = static_cast<int64_t>(C) * H * W;
    base.first = base.entries = 0;
    base.frames = 1;
    // Planes for as many images or groups as make a megapixel: more would not
    // keep the cores busier.
    const auto slots = [&](int sets, int frames) {
      const int64_t px = static_cast<int64_t>(H) * W * frames;
      return static_cast<int>(std::min<int64_t>(sets, ((1 << 20) + px - 1) / px));
    };
    int rc = FA_OK;
    FA_IQA_DISPATCH(dtype, {
      if (!ntaps) {
        std::vector<Input> in(N, base);
        CV_FOR(i, N) in[i].first = i;
        rc = score<scalar_t, 3>(M, in.data(), N, slots(N, 1), H, W, bands, [&](int i, int, const Bands& v) {
          const double q = pool_bands(P, v, 3, bands) * P.image_int;
          const double slope = q <= 0.1 ? std::pow(0.1, P.jod_exp - 1.0) : std::pow(q, P.jod_exp - 1.0);
          out[i] = 10.0 - P.jod_a * slope * q;
        });
      } else {
        const int sets = (N + CF - 1) / CF;
        std::vector<Input> in(sets, base);
        CV_FOR(g, sets) {
          Input& t = in[g];
          const int n0 = g * CF;
          t.frames = std::min(CF, N - n0);
          const int lo = std::max(n0 - (ntaps - 1), -past_n);
          const bool start = past_n < ntaps - 1 && lo == -past_n;      // frame lo opens the clip
          t.entries = n0 + t.frames - lo;
          t.src.resize(t.entries);
          t.w.assign(static_cast<size_t>(t.entries) * t.frames * 4, 0.0f);
          CV_FOR(m, t.entries) {
            const int s = lo + m;
            t.src[m] = s >= 0 ? s : -1 - (past_at + past_n + s) % past_cap;
            CV_FOR(f, t.frames) CV_FOR(c, 4) {
              const int age = n0 + f - s;
              if (age < 0) continue;
              double w = age < ntaps ? taps[4 * age + c] : 0.0;
              if (start && m == 0)               // ... and has always been there
                for (int a = age + 1; a < ntaps; ++a) w += taps[4 * a + c];
              t.w[(static_cast<size_t>(m) * t.frames + f) * 4 + c] = static_cast<float>(w);
            }
          }
        }
        rc = score<scalar_t, 4>(M, in.data(), sets, slots(sets, CF), H, W, bands,
                                [&](int g, int f, const Bands& v) { out[g * CF + f] = pool_bands(P, v, 4, bands); });
      }
    })
    return rc;
  })
}

// Copies one frame of each image to slot `slot` of the rings a stream keeps:
// as it is, or (params, float32 RGB only) as DKL. Torch's own copy runs on
// OpenMP threads, which would have to share the cores with the pool's while
// those are still spinning after the kernel.
FA_API int fa_iqa_cpu_cvvdp_keep(const void* x, const void* y, void* past_x, void* past_y,
                                 int slot, int size, int C, int H, int W, int64_t sc, int64_t sh,
                                 const double* params) {
  using namespace fa::iqa;
  if (!x || !y || !past_x || !past_y) return FA_E_ARG;
  if (slot < 0 || size < 1 || C < 1 || H < 1 || W < 1) return FA_E_SHAPE;
  if (params && (size != sizeof(float) || C != 3)) return FA_E_DTYPE;
  constexpr int ROWS = 64;                       // a task's
  const int parts = (H + ROWS - 1) / ROWS;
  const size_t row = static_cast<size_t>(W) * size, plane = row * H, frame = plane * C;
  if (params) {
    CvParams P;
    std::memcpy(&P, params, sizeof P);
    const Model M(P, nullptr, nullptr);
    const size_t pitch = static_cast<size_t>(W + PAD);
    return parallel_for(static_cast<int64_t>(2) * parts, [&](int64_t n) {
      const int part = static_cast<int>(n % parts);
      const float* const from = static_cast<const float*>(n >= parts ? y : x);
      char* const to = static_cast<char*>(n >= parts ? past_y : past_x) + slot * frame;
      float* const t = thread_scratch<Rings, float>(3 * pitch);
      float* const out[3] = {t, t + pitch, t + 2 * pitch};
      for (int r = part * ROWS; r < std::min(H, (part + 1) * ROWS); ++r) {
        const float* const rgb[3] = {from + r * sh, from + r * sh + sc, from + r * sh + 2 * sc};
        front_row(M, M.eotf, rgb, W, out);
        CV_FOR(c, 3) std::memcpy(to + c * plane + r * row, out[c], row);
      }
    });
  }
  return parallel_for(static_cast<int64_t>(2) * C * parts, [&](int64_t n) {
    const int part = static_cast<int>(n % parts), c = static_cast<int>(n / parts) % C;
    const bool second = n >= static_cast<int64_t>(C) * parts;
    const char* const from = static_cast<const char*>(second ? y : x) + c * sc * size;
    char* const to = static_cast<char*>(second ? past_y : past_x) + slot * frame + c * plane;
    for (int r = part * ROWS; r < std::min(H, (part + 1) * ROWS); ++r)
      std::memcpy(to + r * row, from + r * sh * size, row);
  });
}

}  // extern "C"
