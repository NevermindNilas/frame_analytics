// CAMBI (libvmaf 3.2 src/feature/cambi.c), CPU.
//
// A frame goes through these stages, each split into row bands or tiles:
//
//   prep   raw rows -> 10 bit / encode size / anti-dither, spatial mask and
//          scale 0's mode filter, streamed through a few row buffers; leaves
//          the masked pixels as runs of equal grey level, and the 2x decimated
//          image (with the mask in its top bit)
//   scale  the same for scales 1..4, from the decimated image
//   cval   libvmaf's sliding histograms, hist[level][column], on tiles whose
//          live levels stay in the L2 cache.  A run of a row changes a range
//          of columns at once, and the pixels of a run read contiguous
//          histogram entries, so both sides are vector loops
//   pool   the sum of the c-values, or of the k largest when more than k
//          pixels have a positive one
//
// Counts are integers and the one float step -- (float)(w * p0 * pm) times
// 1.0f / (p0 + pm) -- rounds as libvmaf's, so the c-values are bit-identical.
// They are multiples of 2^-24, which makes every pooled sum an exact integer.

#ifndef FRAME_ANALYTICS_VIDEO_CAMBI_CPU_H
#define FRAME_ANALYTICS_VIDEO_CAMBI_CPU_H

#include "fa_abi.h"
#include "fa_video_pool.h"
#include "fa_video_xpsnr_cpu.h"   // sample types and float quantisation

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace {
namespace cbc {

constexpr int kScales = 5;
constexpr int kSlack = 32;                  // spare entries around every row
constexpr int kMargin = 32;                 // zero levels around the histogram
constexpr uint16_t kNone = 0xFFFF;          // not counted
constexpr uint16_t kMaskBit = 0x8000;

struct Cfg {
  const unsigned char* src;                 // the frame
  int dt;
  int in_h, in_w;
  int64_t rs;                               // row stride, in samples
  const int *iy, *ix;                       // decimation to the encode size
  int up, down, mx;                         // to 10 bits
  bool dither, speedup;
  int pad, nd, vlt, base, size, mask_index;
  int tvi[32], wt[32];
  double topk;
};

// masked pixels [s, e) of one row, all of one level (counted from `base`)
struct Run {
  uint16_t s, e, level;
};

struct Band {
  std::vector<Run> runs;
  int64_t px = 0;                           // pixels in them
};

// one scale of a frame
struct Plane {
  int h = 0, w = 0, st = 0;
  std::vector<uint16_t> store;              // scales >= 1: value | mask bit
  uint16_t* img = nullptr;
  int bands = 0, band_rows = 0;
  std::vector<Band> band;
  int tiles = 0, tw = 0, rows = 0;          // c-value tiles
  std::vector<uint32_t> at;                 // [row][tile]: first run it needs
  int64_t px = 0;
  const Run* runs(int r) const { return band[(size_t)(r / band_rows)].runs.data(); }
  const uint32_t* index(int r) const { return &at[(size_t)r * (tiles + 1)]; }
};

// The c-values of a frame's tasks, for the selection of the k largest.  Not
// a vector: the pages are first touched by the threads that fill them.
struct Arena {
  std::unique_ptr<float[]> p;
  size_t cap = 0;
  void reserve(size_t n) {
    if (n <= cap) return;
    p.reset();
    cap = 0;
    p.reset(new float[n]);
    cap = n;
  }
};

struct Pooled {
  std::mutex mu;
  uint64_t sum = 0;                         // in units of 2^-24
  int64_t nnz = 0;
  int step = 0;                             // of the sample: 4 values in every `step`
  std::vector<uint32_t> sample;             // keys of positive ones
};

struct Task {
  int scale, tile, r0, r1;
  size_t at;                                // its c-values in the arena
  size_t n;                                 // and their number
};

struct Frame {
  Plane p[kScales];
  Pooled pool[kScales];
  std::vector<Task> tasks;
  Arena vals;
};

// ---- row primitives ---------------------------------------------------------------

inline uint16_t mode3(uint16_t a, uint16_t b, uint16_t c) {
  uint16_t m = a < b ? a : b;
  m = m < c ? m : c;
  m = b == c ? b : m;
  return a == b || a == c ? a : m;
}

#if defined(__AVX2__)
inline __m256i load(const uint16_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
inline void store(uint16_t* p, __m256i v) { _mm256_storeu_si256((__m256i*)p, v); }
inline __m256i mode3(__m256i a, __m256i b, __m256i c) {
  __m256i m = _mm256_min_epu16(_mm256_min_epu16(a, b), c);
  m = _mm256_blendv_epi8(m, b, _mm256_cmpeq_epi16(b, c));
  return _mm256_blendv_epi8(m, a, _mm256_or_si256(_mm256_cmpeq_epi16(a, b),
                                                  _mm256_cmpeq_epi16(a, c)));
}
#endif

// horizontal mode of a row of `value | mask bit`; every row here may be read
// one entry before its start and written up to kSlack past its end
inline void hmode_row(const uint16_t* x, int w, uint16_t* o) {
#if defined(__AVX2__)
  const __m256i m = _mm256_set1_epi16(0x7FFF);
  for (int j = 0; j < w; j += 16)
    store(o + j, mode3(_mm256_and_si256(load(x + j - 1), m), _mm256_and_si256(load(x + j), m),
                       _mm256_and_si256(load(x + j + 1), m)));
#else
  for (int j = 1; j < w - 1; j++)
    o[j] = mode3((uint16_t)(x[j - 1] & 0x7FFF), (uint16_t)(x[j] & 0x7FFF),
                 (uint16_t)(x[j + 1] & 0x7FFF));
#endif
  o[0] = (uint16_t)(x[0] & 0x7FFF);
  o[w - 1] = (uint16_t)(x[w - 1] & 0x7FFF);
}

inline void vmode_row(const uint16_t* a, const uint16_t* b, const uint16_t* c, int w,
                      uint16_t* o) {
#if defined(__AVX2__)
  for (int j = 0; j < w; j += 16) store(o + j, mode3(load(a + j), load(b + j), load(c + j)));
#else
  for (int j = 0; j < w; j++) o[j] = mode3(a[j], b[j], c[j]);
#endif
}

// one row of samples -> 10 bits; returns the OR of the samples
template <typename T>
inline uint32_t convert_row(const Cfg& C, const T* p, int w, uint16_t* o) {
  T any = 0;
  const int up = C.up, down = C.down;
  if (C.ix) {
    for (int j = 0; j < w; j++) {
      const T v = p[C.ix[j]];
      any = (T)(any | v);
      o[j] = down ? (uint16_t)(((v >> (down - 1)) + 1) >> 1) : (uint16_t)(v << up);
    }
  } else if (down == 0) {
    for (int j = 0; j < w; j++) {
      any = (T)(any | p[j]);
      o[j] = (uint16_t)((uint16_t)p[j] << up);
    }
  } else {                                  // (v + half) >> down, in 16 bits
    for (int j = 0; j < w; j++) {
      any = (T)(any | p[j]);
      const uint16_t v = (uint16_t)((uint16_t)p[j] >> (down - 1));
      o[j] = (uint16_t)((v >> 1) + (v & 1));
    }
  }
  return (uint32_t)any;
}

// 2x2 means of 10-bit rows a (above) and b; the last column has no neighbour
inline void dither_row(const uint16_t* a, const uint16_t* b, int w, uint16_t* o) {
#if defined(__AVX2__)
  for (int j = 0; j < w; j += 16)
    store(o + j, _mm256_srli_epi16(_mm256_add_epi16(_mm256_add_epi16(load(a + j), load(a + j + 1)),
                                                    _mm256_add_epi16(load(b + j), load(b + j + 1))),
                                   2));
#else
  for (int j = 0; j < w - 1; j++) o[j] = (uint16_t)((a[j] + a[j + 1] + b[j] + b[j + 1]) >> 2);
#endif
  o[w - 1] = (uint16_t)((a[w - 1] + b[w - 1]) >> 1);
}

// z = 1 where row a equals its right neighbour and the row below (if any)
inline void zero_row(const uint16_t* a, const uint16_t* b, int w, uint8_t* z) {
  if (!b) b = a;
#if defined(__AVX2__)
  const __m256i one = _mm256_set1_epi8(1);
  auto eq = [&](int j) {
    const __m256i v = load(a + j);
    return _mm256_and_si256(_mm256_cmpeq_epi16(v, load(a + j + 1)),
                            _mm256_cmpeq_epi16(v, load(b + j)));
  };
  for (int j = 0; j < w; j += 32) {
    const __m256i m = _mm256_permute4x64_epi64(_mm256_packs_epi16(eq(j), eq(j + 16)), 0xD8);
    _mm256_storeu_si256((__m256i*)(z + j), _mm256_and_si256(m, one));
  }
#else
  for (int j = 0; j < w - 1; j++) z[j] = (uint8_t)((a[j] == a[j + 1]) & (a[j] == b[j]));
#endif
  z[w - 1] = a[w - 1] == b[w - 1];
  std::memset(z + w, 0, kSlack);
}

// m = 0xFF where the 7 column sums around it exceed `least`; false: nowhere
inline bool mask_row(const uint8_t* cs, int w, int least, uint8_t* m) {
#if defined(__AVX2__)
  const __m256i lim = _mm256_set1_epi8((char)least);
  __m256i any = _mm256_setzero_si256();
  auto at = [&](int j) { return _mm256_loadu_si256((const __m256i*)(cs + j)); };
  for (int j = 0; j < w; j += 32) {
    const __m256i a = _mm256_add_epi8(_mm256_add_epi8(at(j - 3), at(j - 2)), at(j - 1));
    const __m256i b = _mm256_add_epi8(_mm256_add_epi8(at(j + 3), at(j + 2)), at(j + 1));
    const __m256i r = _mm256_cmpgt_epi8(_mm256_add_epi8(_mm256_add_epi8(a, b), at(j)), lim);
    any = _mm256_or_si256(any, r);
    _mm256_storeu_si256((__m256i*)(m + j), r);
  }
  return !_mm256_testz_si256(any, any);
#else
  uint8_t any = 0;
  for (int j = 0; j < w; j++) {
    const int s = cs[j - 3] + cs[j - 2] + cs[j - 1] + cs[j] + cs[j + 1] + cs[j + 2] + cs[j + 3];
    m[j] = s > least ? 0xFF : 0;
    any |= m[j];
  }
  return any != 0;
#endif
}

// cs += z - old
inline void slide_sums(uint8_t* cs, const uint8_t* z, const uint8_t* old, int w) {
  for (int j = 0; j < w; j++) cs[j] = (uint8_t)(cs[j] + z[j] - old[j]);
}

// the even columns of v (| mask) -> o; m null: nothing is masked
inline void halve_row(const uint16_t* v, const uint8_t* m, int w, uint16_t* o) {
  int j = 0;
#if defined(__AVX2__)
  const __m256i lo = _mm256_set1_epi32(0xFFFF);
  for (; j < w; j += 32) {
    const __m256i a = _mm256_and_si256(load(v + j), lo), b = _mm256_and_si256(load(v + j + 16), lo);
    __m256i r = _mm256_packus_epi32(a, b);
    if (m) {
      const __m256i q = _mm256_loadu_si256((const __m256i*)(m + j));
      // byte 2i of the mask to the top bit of word i, in packus order
      const __m256i e = _mm256_and_si256(q, _mm256_set1_epi16(0x00FF));     // even columns
      const __m256i u = _mm256_slli_epi16(e, 8);                            // word per column pair
      store(o + (j >> 1), _mm256_or_si256(_mm256_permute4x64_epi64(r, 0xD8),
                                          _mm256_and_si256(u, _mm256_set1_epi16((short)0x8000))));
    } else {
      store(o + (j >> 1), _mm256_permute4x64_epi64(r, 0xD8));
    }
  }
#else
  for (; j < w; j += 2) o[j >> 1] = (uint16_t)(v[j] | (m && m[j] ? kMaskBit : 0));
#endif
}

// levels of the masked pixels of a row that count, kNone elsewhere, one kNone
// before and after
inline void level_row(const uint16_t* v, const uint8_t* m, int w, int base, int size,
                      uint16_t* o) {
#if defined(__AVX2__)
  const __m256i b = _mm256_set1_epi16((short)base), top = _mm256_set1_epi16((short)(size - 1));
  const __m256i none = _mm256_set1_epi16(-1);
  for (int j = 0; j < w; j += 16) {
    const __m256i d = _mm256_sub_epi16(load(v + j), b);
    const __m256i on = _mm256_and_si256(
        _mm256_cmpeq_epi16(_mm256_min_epu16(d, top), d),
        _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(m + j))));
    store(o + j, _mm256_blendv_epi8(none, d, on));
  }
#else
  for (int j = 0; j < w; j++) {
    const uint16_t d = (uint16_t)(v[j] - base);
    o[j] = m[j] && d < (uint16_t)size ? d : kNone;
  }
#endif
  o[-1] = kNone;
  for (int j = 0; j < 17; j++) o[w + j] = kNone;
}

// runs of a level row -> out (room for w + 1); returns their number
inline int find_runs(const uint16_t* v, int w, Run* out) {
  int n = 0;
  uint16_t cur = kNone;
  auto edge = [&](int j) {
    if (cur != kNone) out[n++].e = (uint16_t)j;
    cur = v[j];
    if (cur != kNone) {
      out[n].s = (uint16_t)j;
      out[n].level = cur;
    }
  };
#if defined(__AVX2__)
  for (int j = 0; j <= w; j += 16) {
    const __m256i same = _mm256_cmpeq_epi16(load(v + j), load(v + j - 1));
    uint32_t bits = ~(uint32_t)_mm256_movemask_epi8(same) & 0x55555555u;
    while (bits) {
#if defined(_MSC_VER) && !defined(__clang__)
      unsigned long b;
      _BitScanForward(&b, bits);
#else
      const int b = __builtin_ctz(bits);
#endif
      edge(j + (int)(b >> 1));
      bits &= bits - 1;
    }
  }
#else
  for (int j = 0; j <= w; j++)
    if (v[j] != cur) edge(j);
#endif
  return n;
}

// ---- prep and scale ------------------------------------------------------------------

struct RowScratch {
  std::vector<uint16_t> w16;
  std::vector<uint8_t> w8;
  std::vector<Run> runs;
  std::vector<uint16_t> quant;
};
inline RowScratch& row_scratch() {
  static thread_local RowScratch s;
  return s;
}

// row r's masked levels -> runs, with the index each tile needs
inline void put_runs(const Cfg& C, Plane& P, Band& B, int r, const uint16_t* v, const uint8_t* m,
                     uint16_t* lev, std::vector<Run>& tmp) {
  uint32_t* at = &P.at[(size_t)r * (P.tiles + 1)];
  const uint32_t first = (uint32_t)B.runs.size();
  int n = 0;
  if (m) {
    level_row(v, m, P.w, C.base, C.size, lev);
    n = find_runs(lev, P.w, tmp.data());
  }
  if (n == 0) {
    for (int k = 0; k <= P.tiles; k++) at[k] = first;
    return;
  }
  int i = 0;
  for (int k = 0; k < P.tiles; k++) {
    while (i < n && tmp[(size_t)i].e <= k * P.tw - C.pad) i++;
    at[k] = first + (uint32_t)i;
  }
  at[P.tiles] = first + (uint32_t)n;
  for (int k = 0; k < n; k++) B.px += tmp[(size_t)k].e - tmp[(size_t)k].s;
  B.runs.insert(B.runs.end(), tmp.data(), tmp.data() + n);
}

// rows [r0, r1) of scale 0 (r0 even).  False: a sample exceeds the bit depth.
template <typename T>
bool prep_band(const Cfg& C, Plane& P, Plane& N, int r0, int r1, Band& B) {
  const int h = P.h, w = P.w;
  const size_t st = (size_t)w + 2 * kSlack;
  RowScratch& S = row_scratch();
  // rows y of the converted samples (2), the image (8), its horizontal modes
  // (8), the filtered row and its levels
  if (S.w16.size() < 20 * st) S.w16.resize(20 * st);
  if (S.w8.size() < 10 * st) S.w8.resize(10 * st);
  std::memset(S.w8.data(), 0, 10 * st);
  if (S.runs.size() < (size_t)w + 2) S.runs.resize((size_t)w + 2);
  uint16_t* const w16 = S.w16.data() + kSlack;
  uint8_t* const w8 = S.w8.data() + kSlack;
  auto conv = [&](int y) { return w16 + (size_t)(y & 1) * st; };
  auto img = [&](int y) { return w16 + (size_t)(2 + (y & 7)) * st; };
  auto hmd = [&](int y) { return w16 + (size_t)(10 + (y & 7)) * st; };
  auto zer = [&](int y) { return w8 + (size_t)(y & 7) * st; };
  uint16_t *const out = w16 + 18 * st, *const lev = w16 + 19 * st;
  uint8_t *const sums = w8 + 8 * st, *const mask = w8 + 9 * st;
  uint32_t any = 0;
  auto convert = [&](int y, uint16_t* o) {
    const T* p = (const T*)C.src + (int64_t)(C.iy ? C.iy[y] : y) * C.rs;
    if constexpr (std::is_same<T, float>::value) {
      if (S.quant.size() < (size_t)C.in_w) S.quant.resize((size_t)C.in_w);
      any |= xps::quant_row(p, C.in_w, C.mx, S.quant.data());
      convert_row(C, S.quant.data(), w, o);
    } else {
      any |= convert_row(C, p, w, o);
    }
  };
  const int y0 = std::max(r0 - 3, 0), y1 = std::min(r1 + 3, h - 1);
  if (C.dither) convert(y0, conv(y0));
  for (int y = y0; y <= r1 + 3; y++) {
    if (y <= y1) {                          // the image's row y
      uint16_t* x = img(y);
      if (!C.dither) {
        convert(y, x);
      } else if (y + 1 < h) {
        convert(y + 1, conv(y + 1));
        dither_row(conv(y), conv(y + 1), w, x);
      } else {
        dither_row(conv(y), conv(y), w, x);
      }
      if (y >= r0 - 1 && y <= r1) hmode_row(x, w, hmd(y));
    }
    // zero derivatives of row y - 1 come in, those of row y - 8 leave
    const int z = y - 1, r = y - 4;
    if (z >= y0) {
      if (z < h)
        zero_row(img(z), z + 1 < h ? img(z + 1) : nullptr, w, zer(z));
      else
        std::memset(zer(z), 0, (size_t)w);
      slide_sums(sums, zer(z), zer(z + 1), w);
    }
    if (r < r0 || r >= r1) continue;
    const bool on = mask_row(sums, w, C.mask_index, mask);
    const bool runs = on && !C.speedup, half = !(r & 1);
    const uint16_t* v = img(r);
    if (!C.speedup && r > 0 && r < h - 1 && (runs || half)) {
      vmode_row(hmd(r - 1), hmd(r), hmd(r + 1), w, out);
      v = out;
    }
    if (half) halve_row(v, on ? mask : nullptr, w, N.img + (size_t)(r >> 1) * N.st);
    if (!C.speedup) put_runs(C, P, B, r, v, runs ? mask : nullptr, lev, S.runs);
  }
  return any <= (uint32_t)C.mx;
}

inline bool prep_rows(const Cfg& C, Plane& P, Plane& N, int r0, int r1, Band& B) {
  switch (C.dt) {
    case xps::DT_U8: return prep_band<uint8_t>(C, P, N, r0, r1, B);
    case xps::DT_U16: return prep_band<uint16_t>(C, P, N, r0, r1, B);
    case xps::DT_I32: return prep_band<uint32_t>(C, P, N, r0, r1, B);
    default: return prep_band<float>(C, P, N, r0, r1, B);
  }
}

// input row y holds nothing but legal samples (a resize skips some of them)
inline bool legal_row(const Cfg& C, int y) {
  const unsigned char* p = C.src + (int64_t)y * C.rs * xps::elem_size(C.dt);
  std::vector<uint16_t>& q = row_scratch().quant;
  if (q.size() < (size_t)C.in_w) q.resize((size_t)C.in_w);
  uint32_t any;
  switch (C.dt) {
    case xps::DT_U8: any = xps::or_row((const uint8_t*)p, C.in_w); break;
    case xps::DT_U16: any = xps::or_row((const uint16_t*)p, C.in_w); break;
    case xps::DT_I32: any = xps::quant_row((const uint32_t*)p, C.in_w, C.mx, q.data()); break;
    default: any = xps::quant_row((const float*)p, C.in_w, C.mx, q.data());
  }
  return any <= (uint32_t)C.mx;
}

// rows [r0, r1) of a decimated scale; N null for the last one
inline void scale_rows(const Cfg& C, Plane& P, Plane* N, int r0, int r1, Band& B) {
  const int h = P.h, w = P.w;
  const size_t st = (size_t)w + 2 * kSlack;
  RowScratch& S = row_scratch();
  if (S.w16.size() < 20 * st) S.w16.resize(20 * st);
  if (S.w8.size() < 10 * st) S.w8.resize(10 * st);
  if (S.runs.size() < (size_t)w + 2) S.runs.resize((size_t)w + 2);
  uint16_t* const w16 = S.w16.data() + kSlack;
  uint8_t* const mask = S.w8.data() + kSlack;
  auto hmd = [&](int y) { return w16 + (size_t)(y & 3) * st; };
  uint16_t *const out = w16 + 4 * st, *const lev = w16 + 5 * st;
  auto row = [&](int y) { return P.img + (size_t)y * P.st; };
  if (r0 > 0) hmode_row(row(r0 - 1), w, hmd(r0 - 1));
  hmode_row(row(r0), w, hmd(r0));
  for (int r = r0; r < r1; r++) {
    if (r + 1 < h) hmode_row(row(r + 1), w, hmd(r + 1));
    const uint16_t* x = row(r);
    // the mask bit as bytes
    bool on = false;
    int j = 0;
#if defined(__AVX2__)
    __m256i any = _mm256_setzero_si256();
    for (; j < w; j += 32) {
      const __m256i a = _mm256_srai_epi16(load(x + j), 15), b = _mm256_srai_epi16(load(x + j + 16), 15);
      const __m256i q = _mm256_permute4x64_epi64(_mm256_packs_epi16(a, b), 0xD8);
      _mm256_storeu_si256((__m256i*)(mask + j), q);
      any = _mm256_or_si256(any, q);
    }
    on = !_mm256_testz_si256(any, any);
#endif
    for (; j < w; j++) {
      mask[j] = x[j] & kMaskBit ? 0xFF : 0;
      on |= mask[j] != 0;
    }
    const bool half = N && !(r & 1);
    if (on || half) {
      if (r > 0 && r < h - 1)
        vmode_row(hmd(r - 1), hmd(r), hmd(r + 1), w, out);
      else
        for (int i = 0; i < w; i++) out[i] = (uint16_t)(x[i] & 0x7FFF);
    }
    if (half) halve_row(out, on ? mask : nullptr, w, N->img + (size_t)(r >> 1) * N->st);
    put_runs(C, P, B, r, out, on ? mask : nullptr, lev, S.runs);
  }
}

// ---- c-values ------------------------------------------------------------------------

constexpr int kTileStride = 768;            // tiles have at most 720 columns

struct Hist {
  std::vector<uint16_t> a;                  // [level + kMargin][column], all zero between tasks
  std::vector<uint8_t> seen;
  std::vector<int> live;
  std::vector<float> row;
  uint16_t* at(int level) { return a.data() + (size_t)(level + kMargin) * kTileStride; }
  uint16_t* use(int level) {
    if (!seen[(size_t)(level + kMargin)]) {
      seen[(size_t)(level + kMargin)] = 1;
      live.push_back(level);
    }
    return at(level);
  }
  void clear() {
    for (int l : live) {
      std::memset(at(l), 0, kTileStride * sizeof(uint16_t));
      seen[(size_t)(l + kMargin)] = 0;
    }
    live.clear();
  }
};
inline Hist& hist_scratch() {
  static thread_local Hist h;
  return h;
}

// h[c] += SIGN * (how many of the columns [s, e) lie within pad of c), for the
// tile's columns c in [0, tw)
template <int SIGN>
inline void count_run(uint16_t* h, int s, int e, int tw, int pad) {
  s = std::max(s, -pad);
  e = std::min(e, tw + pad);
  const int lo = std::max(s - pad, 0), hi = std::min(e + pad, tw);
#if defined(__AVX2__)
  const __m256i S = _mm256_set1_epi16((short)s), E = _mm256_set1_epi16((short)e);
  const __m256i step = _mm256_set1_epi16(16), zero = _mm256_setzero_si256();
  const __m256i iota =
      _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m256i r = _mm256_add_epi16(iota, _mm256_set1_epi16((short)(lo + pad + 1)));
  __m256i l = _mm256_add_epi16(iota, _mm256_set1_epi16((short)(lo - pad)));
  for (int c = lo; c < hi; c += 16) {
    const __m256i n = _mm256_max_epi16(
        _mm256_sub_epi16(_mm256_min_epi16(E, r), _mm256_max_epi16(S, l)), zero);
    const __m256i v = load(h + c);
    store(h + c, SIGN > 0 ? _mm256_add_epi16(v, n) : _mm256_sub_epi16(v, n));
    r = _mm256_add_epi16(r, step);
    l = _mm256_add_epi16(l, step);
  }
#else
  for (int c = lo; c < hi; c++) {
    const int n = std::min(e, c + pad + 1) - std::max(s, c - pad);
    h[c] = (uint16_t)(h[c] + SIGN * n);
  }
#endif
}

// the run [s, e) enters while [s2, e2) of the same level leaves
inline void count_pair(uint16_t* h, int s, int e, int s2, int e2, int tw, int pad) {
#if defined(__AVX2__)
  s = std::max(s, -pad);
  e = std::min(e, tw + pad);
  s2 = std::max(s2, -pad);
  e2 = std::min(e2, tw + pad);
  const int lo = std::max(std::min(s, s2) - pad, 0), hi = std::min(std::max(e, e2) + pad, tw);
  const __m256i S = _mm256_set1_epi16((short)s), E = _mm256_set1_epi16((short)e);
  const __m256i S2 = _mm256_set1_epi16((short)s2), E2 = _mm256_set1_epi16((short)e2);
  const __m256i step = _mm256_set1_epi16(16), zero = _mm256_setzero_si256();
  const __m256i iota =
      _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  __m256i r = _mm256_add_epi16(iota, _mm256_set1_epi16((short)(lo + pad + 1)));
  __m256i l = _mm256_add_epi16(iota, _mm256_set1_epi16((short)(lo - pad)));
  for (int c = lo; c < hi; c += 16) {
    const __m256i n = _mm256_max_epi16(
        _mm256_sub_epi16(_mm256_min_epi16(E, r), _mm256_max_epi16(S, l)), zero);
    const __m256i m = _mm256_max_epi16(
        _mm256_sub_epi16(_mm256_min_epi16(E2, r), _mm256_max_epi16(S2, l)), zero);
    store(h + c, _mm256_add_epi16(load(h + c), _mm256_sub_epi16(n, m)));
    r = _mm256_add_epi16(r, step);
    l = _mm256_add_epi16(l, step);
  }
#else
  count_run<1>(h, s, e, tw, pad);
  count_run<-1>(h, s2, e2, tw, pad);
#endif
}

struct Sum {
  uint64_t fix = 0;                         // in units of 2^-24
  int64_t nnz = 0;
};

// c-values of n columns of one level: p0 its counts, up[i] / dn[i] those of
// the levels wt[i]'s contrast step away
inline void run_cvalues(const uint16_t* p0, const uint16_t* const* up, const uint16_t* const* dn,
                        const int* wt, int steps, int n, float* out) {
#if defined(__AVX2__)
  const __m256 one = _mm256_set1_ps(1.0f);
  for (int j = 0; j < n; j += 8) {
    const __m256 own =
        _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(p0 + j))));
    __m256 best = _mm256_setzero_ps();
    for (int i = 0; i < steps; i++) {
      const __m128i m = _mm_max_epu16(_mm_loadu_si128((const __m128i*)(up[i] + j)),
                                      _mm_loadu_si128((const __m128i*)(dn[i] + j)));
      if (_mm_testz_si128(m, m)) continue;
      const __m256 pm = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(m));
      // w * p0 is exact, so this rounds once, like the integer's conversion
      const __m256 num = _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps((float)wt[i]), own), pm);
      best = _mm256_max_ps(best, _mm256_mul_ps(num, _mm256_div_ps(one, _mm256_add_ps(pm, own))));
    }
    _mm256_storeu_ps(out + j, best);
  }
#else
  for (int j = 0; j < n; j++) {
    float best = 0.0f;
    for (int i = 0; i < steps; i++) {
      const int pm = std::max(up[i][j], dn[i][j]);
      const float r = 1.0f / (float)(pm + p0[j]);
      const float v = (float)(wt[i] * (int)p0[j] * pm) * r;
      if (v > best) best = v;
    }
    out[j] = best;
  }
#endif
}

// adds up a row of c-values: partial sums of 2^15 of them are exact doubles
inline void add_up(const float* v, int n, Sum& S) {
  constexpr double k = 16777216.0;
  for (int a = 0; a < n; a += 32768) {
    const int b = std::min(n, a + 32768);
    int j = a;
#if defined(__AVX2__)
    __m256d s0 = _mm256_setzero_pd(), s1 = s0;
    int64_t nz = 0;
    for (; j + 8 <= b; j += 8) {
      const __m256 x = _mm256_loadu_ps(v + j);
      nz += _mm_popcnt_u32((unsigned)_mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_setzero_ps(),
                                                                       _CMP_GT_OQ)));
      s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(x)));
      s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)));
    }
    alignas(32) double t[4];
    _mm256_store_pd(t, _mm256_add_pd(s0, s1));
    S.fix += (uint64_t)((t[0] + t[1] + t[2] + t[3]) * k);
    S.nnz += nz;
#endif
    double s = 0.0;
    for (; j < b; j++) {
      s += v[j];
      S.nnz += v[j] > 0.0f;
    }
    S.fix += (uint64_t)(s * k);
  }
}

// Positive c-values are at least 1/2 and below 2^15: their float bits minus
// those of 1/2 are an order-preserving 27-bit key.
inline uint32_t key_of(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return u - 0x3F000000u;
}
inline uint64_t fixed_of_key(uint32_t key) {
  return (uint64_t)((key & 0x7FFFFFu) | 0x800000u) << (key >> 23);
}

inline void cval_task(const Cfg& C, const Plane& P, Task& T, Pooled& out, float* keep) {
  Hist& H = hist_scratch();
  const int c0 = T.tile * P.tw, tw = std::min(P.tw, P.w - c0), pad = C.pad, k = T.tile;
  H.clear();                                // in case an exception ended the last task
  if (H.seen.size() < (size_t)(C.size + 2 * kMargin)) {
    H.seen.resize((size_t)(C.size + 2 * kMargin));
    H.a.resize((size_t)(C.size + 2 * kMargin) * kTileStride);
    H.row.resize(kTileStride);
  }
  T.n = 0;
  // the runs of row r that reach the tile's window
  auto span = [&](int r, const Run*& a, const Run*& e) {
    const uint32_t* at = P.index(r);
    const Run* base = P.runs(r);
    a = base + at[k];
    e = base + at[P.tiles];
  };
  const int reach = c0 + tw + pad;          // runs from here on are out of it
  auto slide = [&](int add, int sub) {
    const Run *a = nullptr, *ae = nullptr, *b = nullptr, *be = nullptr;
    if (add >= 0) span(add, a, ae);
    if (sub >= 0) span(sub, b, be);
    for (;;) {
      const bool ha = a != ae && a->s < reach, hb = b != be && b->s < reach;
      if (!ha && !hb) break;
      if (ha && hb && a->level == b->level && a->s < b->e + pad && b->s < a->e + pad) {
        if (a->s != b->s || a->e != b->e)
          count_pair(H.use(a->level), a->s - c0, a->e - c0, b->s - c0, b->e - c0, tw, pad);
        a++;
        b++;
      } else if (ha && (!hb || a->s <= b->s)) {
        count_run<1>(H.use(a->level), a->s - c0, a->e - c0, tw, pad);
        a++;
      } else {
        count_run<-1>(H.at(b->level), b->s - c0, b->e - c0, tw, pad);
        b++;
      }
    }
  };
  static thread_local std::vector<uint32_t> sample;
  sample.clear();
  size_t next = 0;                          // value to sample
  int lo = 0, hi = 0;                       // rows the histogram holds
  Sum S;
  for (int r = T.r0; r < T.r1; r++) {
    const Run *a, *e;
    span(r, a, e);
    while (a != e && a->e <= c0) a++;
    if (a == e || a->s >= c0 + tw) continue;
    const int nlo = std::max(r - pad, 0), nhi = std::min(r + pad + 1, P.h);
    if (nlo >= hi) {
      H.clear();
      lo = hi = nlo;
    }
    while (hi < nhi || lo < nlo) {
      slide(hi < nhi ? hi : -1, lo < nlo ? lo : -1);
      hi += hi < nhi;
      lo += lo < nlo;
    }
    int n = 0;                              // c-values in H.row
    for (; a != e && a->s < c0 + tw; a++) {
      const int s = std::max(a->s - c0, 0), t = std::min(a->e - c0, tw), v = a->level;
      const int value = v + C.base + C.nd;
      const uint16_t *up[32], *dn[32];
      int wt[32], steps = 0;
      for (int d = 0; d < C.nd; d++)
        if (value <= C.tvi[d] && value + d + 1 > C.vlt) {
          // a level that never came up counts 0 everywhere
          const int hi_l = H.seen[(size_t)(v + d + 1 + kMargin)] ? v + d + 1 : v - d - 1;
          const int lo_l = H.seen[(size_t)(v - d - 1 + kMargin)] ? v - d - 1 : hi_l;
          if (!H.seen[(size_t)(hi_l + kMargin)]) continue;
          up[steps] = H.at(hi_l) + s;
          dn[steps] = H.at(lo_l) + s;
          wt[steps++] = C.wt[d];
        }
      if (steps) {
        run_cvalues(H.at(v) + s, up, dn, wt, steps, t - s, H.row.data() + n);
        n += t - s;
      }
    }
    add_up(H.row.data(), n, S);
    if (keep) {
      std::memcpy(keep + T.n, H.row.data(), (size_t)n * sizeof(float));
      T.n += (size_t)n;
      for (; next + 4 <= T.n; next += (size_t)out.step)
        for (size_t j = next; j < next + 4; j++)
          if (keep[j] > 0.0f) sample.push_back(key_of(keep[j]));
    }
  }
  H.clear();
  std::lock_guard<std::mutex> g(out.mu);
  out.sum += S.fix;
  out.nnz += S.nnz;
  out.sample.insert(out.sample.end(), sample.begin(), sample.end());
}

// c-values against two keys lo <= hi: how many exceed hi (and their sum), how
// many equal either, and a list of those in between
struct Split {
  uint64_t fix = 0;
  int64_t above = 0, at_hi = 0, at_lo = 0;
  std::vector<uint32_t> in;
};
inline void split_at(const float* p, size_t n, uint32_t lo, uint32_t hi, Split& S) {
  size_t j = 0;
#if defined(__AVX2__)
  // positive floats order like their bits
  const __m256i vlo = _mm256_set1_epi32((int)(lo + 0x3F000000u));
  const __m256i vhi = _mm256_set1_epi32((int)(hi + 0x3F000000u));
  while (j + 8 <= n) {
    const size_t end = std::min(n - 7, j + 131072);
    __m256d s0 = _mm256_setzero_pd(), s1 = s0;
    __m256i na = _mm256_setzero_si256(), nh = na, nl = na;
    for (; j < end; j += 8) {
      const __m256 x = _mm256_loadu_ps(p + j);
      const __m256i u = _mm256_castps_si256(x);
      const __m256i above = _mm256_cmpgt_epi32(u, vhi);
      const __m256 y = _mm256_and_ps(x, _mm256_castsi256_ps(above));
      na = _mm256_sub_epi32(na, above);
      nh = _mm256_sub_epi32(nh, _mm256_cmpeq_epi32(u, vhi));
      nl = _mm256_sub_epi32(nl, _mm256_cmpeq_epi32(u, vlo));
      s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm256_castps256_ps128(y)));
      s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm256_extractf128_ps(y, 1)));
      unsigned m = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(
          _mm256_and_si256(_mm256_cmpgt_epi32(u, vlo), _mm256_cmpgt_epi32(vhi, u))));
      for (int i = 0; m; i++, m >>= 1)
        if (m & 1) S.in.push_back(key_of(p[j + (size_t)i]));
    }
    alignas(32) double t[8];
    alignas(32) int32_t c[24];
    _mm256_store_pd(t, s0);
    _mm256_store_pd(t + 4, s1);
    _mm256_store_si256((__m256i*)c, na);
    _mm256_store_si256((__m256i*)(c + 8), nh);
    _mm256_store_si256((__m256i*)(c + 16), nl);
    for (double q : t) S.fix += (uint64_t)(q * 16777216.0);
    for (int i = 0; i < 8; i++) {
      S.above += c[i];
      S.at_hi += c[8 + i];
      S.at_lo += c[16 + i];
    }
  }
#endif
  for (; j < n; j++) {
    if (!(p[j] > 0.0f)) continue;
    const uint32_t q = key_of(p[j]);
    if (q > hi) {
      S.fix += fixed_of_key(q);
      S.above++;
    } else {
      S.at_hi += q == hi;
      S.at_lo += q == lo;
      if (q > lo && q < hi) S.in.push_back(q);
    }
  }
}

constexpr int kBins = 2048;                 // of a key's upper 11 bits

// the keys of the given ranks (from 1, counted from the largest)
inline void keys_at(const std::vector<uint32_t>& v, const int64_t* rank, uint32_t* key, int n) {
  uint32_t bins[kBins] = {0};
  for (uint32_t u : v) bins[u >> 16]++;
  for (int i = 0; i < n; i++) {
    int64_t r = rank[i];
    int b = kBins - 1;
    for (; bins[b] < r; b--) r -= bins[b];
    std::vector<uint32_t> in(bins[b] + 1);
    size_t m = 0;
    for (uint32_t u : v) {
      in[m] = u;
      m += (int)(u >> 16) == b;
    }
    std::nth_element(in.begin(), in.begin() + (r - 1), in.begin() + (std::ptrdiff_t)m,
                     std::greater<uint32_t>());
    key[i] = in[(size_t)r - 1];
  }
}

// sum of the k largest of the keys, all within [lo, hi]
inline uint64_t sum_keys(const std::vector<uint32_t>& v, uint32_t lo, uint32_t hi, int64_t k) {
  int shift = 0;
  while (((hi - lo) >> shift) >= (uint32_t)kBins) shift++;
  uint32_t bins[kBins] = {0};
  for (uint32_t u : v) bins[(u - lo) >> shift]++;
  int b = kBins - 1;
  for (; bins[b] < k; b--) k -= bins[b];
  std::vector<uint32_t> last(bins[b] + 1);
  size_t m = 0;
  uint64_t sum = 0;
  for (uint32_t u : v) {
    const int q = (int)((u - lo) >> shift);
    last[m] = u;
    m += q == b;
    sum += q > b ? fixed_of_key(u) : 0;
  }
  std::nth_element(last.begin(), last.begin() + (k - 1), last.begin() + (std::ptrdiff_t)m,
                   std::greater<uint32_t>());
  for (int64_t i = 0; i < k; i++) sum += fixed_of_key(last[(size_t)i]);
  return sum;
}

// ---- a frame -----------------------------------------------------------------------------

template <typename Fn>
void run_all(int n, bool parallel, const Fn& f) {
  if (parallel && n > 1)
    fav::pool().run(n, f);
  else
    for (int i = 0; i < n; i++) f(i);
}

inline void shape_plane(Plane& P, const Cfg& C, int h, int w, bool image, bool parallel,
                        int threads) {
  P.h = h;
  P.w = w;
  P.st = w + 2 * kSlack;
  if (image) {
    P.store.resize((size_t)(h + 1) * P.st);
    P.img = P.store.data() + kSlack;
  }
  // at least 32 rows a band: each one re-reads seven
  const int many = parallel ? std::min(2 * threads, std::max(1, (int)((int64_t)h * w / 32768))) : 1;
  P.band_rows = std::max((h + many - 1) / many, 32);
  P.band_rows += P.band_rows & 1;
  P.bands = (h + P.band_rows - 1) / P.band_rows;
  if (P.band.size() < (size_t)P.bands) P.band.resize((size_t)P.bands);
  for (auto& b : P.band) {
    b.runs.clear();
    b.px = 0;
  }
  // tiles of ~480 columns; a tile re-counts a window of rows before its first
  const int ws = 2 * C.pad + 1, width = parallel && (int64_t)h * w < 300000 ? 240 : 480;
  P.tiles = std::max(1, (w + width / 2) / width);
  P.tw = (w + P.tiles - 1) / P.tiles;
  P.tw = std::max(P.tw, 1);
  P.tiles = (w + P.tw - 1) / P.tw;
  const int parts = parallel ? std::max(1, h / std::max(3 * ws, 64)) : 1;
  P.rows = (h + parts - 1) / parts;
  P.at.resize((size_t)h * (P.tiles + 1));
}

inline void add_tasks(Frame& F, int s) {
  Plane& P = F.p[s];
  P.px = 0;
  for (int b = 0; b < P.bands; b++) P.px += P.band[(size_t)b].px;
  if (P.px == 0) return;
  for (int r = 0; r < P.h; r += P.rows)
    for (int k = 0; k < P.tiles; k++)
      F.tasks.push_back({s, k, r, std::min(r + P.rows, P.h), 0, 0});
}

// Sums of the k largest c-values of the scales in `todo`.  A sample brackets
// the k-th; one pass adds up what lies above the bracket and lists what lies
// inside.  A bracket that misses is made wider.
inline void sum_largest(Frame& F, std::vector<int> todo, const int64_t* k, bool parallel,
                        uint64_t* sums) {
  uint32_t lo[kScales], hi[kScales];
  for (double width = 0.01; !todo.empty(); width *= 5.0) {
    run_all((int)todo.size(), parallel, [&](int i) {
      const int s = todo[(size_t)i];
      const std::vector<uint32_t>& v = F.pool[s].sample;
      const double n = (double)v.size(), at = (double)k[s] / (double)F.pool[s].nnz * n;
      const double slack = width * n + 16.0;
      int64_t rank[2] = {0, 0};
      uint32_t key[2];
      int m = 0;
      if (at + slack < n) rank[m++] = (int64_t)(at + slack);
      if (at - slack >= 1.0) rank[m++] = (int64_t)(at - slack);
      keys_at(v, rank, key, m);
      lo[s] = at + slack < n ? key[0] : 0;
      hi[s] = at - slack >= 1.0 ? key[m - 1] : 0x7FFFFFFu;
    });
    std::vector<const Task*> mine;
    for (const Task& T : F.tasks)
      if (T.n && std::find(todo.begin(), todo.end(), T.scale) != todo.end()) mine.push_back(&T);
    std::vector<Split> part(mine.size());
    run_all((int)mine.size(), parallel, [&](int i) {
      const Task& T = *mine[(size_t)i];
      split_at(F.vals.p.get() + T.at, T.n, lo[T.scale], hi[T.scale], part[(size_t)i]);
    });
    bool hit[kScales] = {false};
    run_all((int)todo.size(), parallel, [&](int t) {
      const int s = todo[(size_t)t];
      Split a;
      for (size_t i = 0; i < mine.size(); i++) {
        if (mine[i]->scale != s) continue;
        const Split& q = part[i];
        a.fix += q.fix;
        a.above += q.above;
        a.at_hi += q.at_hi;
        a.at_lo += q.at_lo;
        a.in.insert(a.in.end(), q.in.begin(), q.in.end());
      }
      if (hi[s] == lo[s]) a.at_lo = 0;
      const int64_t in = (int64_t)a.in.size();
      int64_t need = k[s] - a.above;
      hit[s] = need >= 0 && need <= a.at_hi + in + a.at_lo;
      if (!hit[s]) return;
      int64_t m = std::min(need, a.at_hi);
      uint64_t sum = a.fix + (uint64_t)m * fixed_of_key(hi[s]);
      need -= m;
      m = std::min(need, in);
      if (m) sum += sum_keys(a.in, lo[s], hi[s], m);
      need -= m;
      sums[s] = sum + (uint64_t)need * fixed_of_key(lo[s]);
    });
    todo.erase(std::remove_if(todo.begin(), todo.end(), [&](int s) { return hit[s]; }), todo.end());
  }
}

inline Frame& frame_scratch() {
  static thread_local Frame F;
  return F;
}

// the frame's per-scale means of the k largest c-values
inline bool cambi_frame(const Cfg& C, int h, int w, bool parallel, int threads, Frame& F,
                        double* scores) {
  int sh = C.speedup ? (h + 1) >> 1 : h, sw = C.speedup ? (w + 1) >> 1 : w;
  Plane whole;                              // the input, when scale 0 is decimated
  int64_t k[kScales];
  for (int s = 0; s < kScales; s++) {
    shape_plane(F.p[s], C, sh, sw, s > 0 || C.speedup, parallel, threads);
    const int64_t num = (int64_t)sh * sw;
    k[s] = std::min(std::max((int64_t)(C.topk * (double)num), (int64_t)1), num);
    F.pool[s].sum = 0;
    F.pool[s].nnz = 0;
    sh = (sh + 1) >> 1;
    sw = (sw + 1) >> 1;
  }
  if (C.speedup) shape_plane(whole, C, h, w, false, parallel, threads);
  std::atomic<bool> bad{false};
  if (C.iy) {
    run_all(C.in_h, parallel, [&](int y) {
      if (!legal_row(C, y)) bad.store(true);
    });
    if (bad.load()) return false;
  }
  {
    Plane& P = C.speedup ? whole : F.p[0];
    Plane& N = C.speedup ? F.p[0] : F.p[1];
    run_all(P.bands, parallel, [&](int b) {
      const int r0 = b * P.band_rows;
      if (!prep_rows(C, P, N, r0, std::min(r0 + P.band_rows, P.h), P.band[(size_t)b]))
        bad.store(true);
    });
    if (bad.load()) return false;
  }
  auto scale_band = [&](int s, int b) {
    Plane& P = F.p[s];
    const int r0 = b * P.band_rows;
    scale_rows(C, P, s + 1 < kScales ? &F.p[s + 1] : nullptr, r0,
               std::min(r0 + P.band_rows, P.h), P.band[(size_t)b]);
  };
  for (int s = C.speedup ? 0 : 1; s < kScales; s++)
    run_all(F.p[s].bands, parallel, [&](int b) { scale_band(s, b); });

  // Where more pixels than the top k may have a c-value, all are kept.  The
  // smallest scales come first: they are few tasks, with the most levels.
  F.tasks.clear();
  size_t room = 0;
  for (int s = kScales - 1; s >= 0; s--) {
    const size_t from = F.tasks.size();
    add_tasks(F, s);
    F.pool[s].sample.clear();
    if (F.p[s].px <= k[s]) continue;
    // odd, so that it does not fall into step with the tiles
    const int groups = (int)(F.p[s].px / 16384);
    F.pool[s].step = groups > 1 ? 4 * groups + 1 : 4;
    for (size_t i = from; i < F.tasks.size(); i++) {
      F.tasks[i].at = room;
      room += (size_t)(F.tasks[i].r1 - F.tasks[i].r0) * F.p[s].tw + 8;
    }
  }
  F.vals.reserve(room);
  run_all((int)F.tasks.size(), parallel, [&](int i) {
    Task& T = F.tasks[(size_t)i];
    const bool sel = F.p[T.scale].px > k[T.scale];
    cval_task(C, F.p[T.scale], T, F.pool[T.scale], sel ? F.vals.p.get() + T.at : nullptr);
  });

  uint64_t sums[kScales];
  std::vector<int> todo;
  for (int s = 0; s < kScales; s++) {
    sums[s] = F.pool[s].sum;
    if (F.pool[s].nnz > k[s]) todo.push_back(s);
  }
  if (!todo.empty()) sum_largest(F, todo, k, parallel, sums);
  for (int s = 0; s < kScales; s++)
    scores[s] = (double)sums[s] * (1.0 / 16777216.0) / (double)k[s];
  return true;
}

}  // namespace cbc
}  // namespace

extern "C" {

// The CPU twin of fav_cuda_cambi: n frames (in_h, in_w), strides in samples;
// dtype 0 = uint8, 1 = uint16 (or int16 bits), 2 = int32, 3 = float32 in
// [0, 1]; max_val: the largest legal sample (2^k - 1).  iy / ix:
// nearest-neighbour source rows / columns of the (h, w) working size, or NULL
// when that is the input size.  scores: (n, 5) float64, each scale's mean of
// the topk largest c-values.  FA_E_ARG when a sample is illegal.
FA_API int fav_cpu_cambi(const void* src, int dtype, int n, int in_h, int in_w, int64_t fs,
                         int64_t rs, int bit_depth, int max_val, int h, int w, const int* iy,
                         const int* ix, int anti_dither, int window_size, int mask_index,
                         int speedup, int num_diffs, const int* tvi_adj, int vlt,
                         const int* weights, int band_base, int band_size, double topk,
                         double* scores) {
  using namespace cbc;
  try {
    if (!src || !scores || !tvi_adj || !weights) return FA_E_ARG;
    if (n <= 0 || h <= 0 || w <= 0 || in_h <= 0 || in_w <= 0) return FA_E_SHAPE;
    if (w > 65535 || in_w > 65535 || (iy == nullptr) != (ix == nullptr)) return FA_E_SHAPE;
    if (dtype < 0 || dtype > 3) return FA_E_DTYPE;
    if (num_diffs < 1 || num_diffs > kMargin || bit_depth < 1 || bit_depth > 16) return FA_E_ARG;
    if (band_size <= 0 || band_size > 4096) return FA_E_ARG;
    if (window_size < 1 || window_size > 65) return FA_E_WINDOW;
    Cfg C;
    C.dt = dtype;
    C.in_h = in_h;
    C.in_w = in_w;
    C.rs = rs;
    C.iy = iy;
    C.ix = ix;
    C.up = bit_depth < 10 ? 10 - bit_depth : 0;
    C.down = bit_depth > 10 ? bit_depth - 10 : 0;
    C.mx = max_val;
    C.dither = anti_dither != 0;
    C.speedup = speedup != 0;
    C.pad = window_size >> 1;
    C.nd = num_diffs;
    C.vlt = vlt;
    C.base = band_base;
    C.size = band_size;
    C.mask_index = mask_index;
    for (int d = 0; d < num_diffs; d++) {
      C.tvi[d] = tvi_adj[d];
      C.wt[d] = weights[d];
    }
    C.topk = topk;
    const int64_t bytes = xps::elem_size(dtype);
    const int threads = std::max(1, fav::pool().threads());
    // threads share a frame when it is large, and take one each otherwise
    const bool inside = threads > 1 && (int64_t)h * w >= 100000 &&
                        (n < threads || (int64_t)h * w >= 1000000);
    std::atomic<bool> bad{false};
    auto one = [&](int f) {
      Frame& F = frame_scratch();
      Cfg D = C;
      D.src = (const unsigned char*)src + (int64_t)f * fs * bytes;
      if (!cambi_frame(D, h, w, inside, threads, F, scores + (size_t)f * kScales)) bad.store(true);
    };
    if (inside)
      for (int f = 0; f < n; f++) one(f);
    else
      run_all(n, threads > 1, one);
    // keep the buffers for the next call, unless they are big
    if (frame_scratch().vals.cap > 4000000) frame_scratch().vals = Arena();
    return bad.load() ? FA_E_ARG : FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"

#endif
