// frame_analytics -- CPU kernels for the video-coding metrics (CAMBI, XPSNR).
//
// A separate library from fa_cpu.cpp (fa_video_cpu), loaded by
// frame_analytics/_video_native.py.  Same C-ABI conventions as fa_abi.h: int
// status, caller-owned buffers.  Built WITHOUT -ffast-math: CAMBI's one float
// operation per contrast step must round exactly as libvmaf's does.
//
// CAMBI (libvmaf 3.2.0 src/feature/cambi.c), from the raw samples on: 10-bit
// conversion / encode-size decimation / anti-dithering, spatial mask, then per
// scale decimate / mode filter / c-values / top-k pooling.  The c-value stage
// keeps libvmaf's sliding histograms (hist[level][column], range increments
// over the window width, band restriction, unchanged-pixel skip); what changes
// is the work split -- L2-sized column tiles and, when frames x tiles cannot
// fill the threads, row bands, each tile/band seeding its histogram from the
// window above its first row.  Every count, and so every c-value, is
// bit-identical to libvmaf's.
//
// XPSNR (FFmpeg libavfilter/vf_xpsnr.c): the per-block integer statistics
// (spatial and temporal activity, SSE); the weighting stays in Python.

#include "fa_abi.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define FAV_ABI_VERSION 1
#define CAMBI_NUM_SCALES 5
#define CAMBI_LUT_SIZE 4226
#define CAMBI_MASK_FILTER 7

namespace {

// --------------------------------------------------------------------------
// a tiny persistent pool: run(n, f) calls f(0..n-1) across the workers and
// the calling thread, returns when all are done
// --------------------------------------------------------------------------

class Pool {
 public:
  ~Pool() { shutdown(); }

  void set_threads(int n) {
    std::lock_guard<std::mutex> g(cfg_);
    if (n < 1) n = 1;
    if (n == want_) return;
    shutdown();
    want_ = n;
  }
  int threads() const { return want_; }

  void run(int n, const std::function<void(int)>& f) {
    if (n <= 0) return;
    if (n == 1 || want_ <= 1) {
      for (int i = 0; i < n; i++) f(i);
      return;
    }
    std::lock_guard<std::mutex> g(cfg_);   // one run at a time
    start();
    {
      std::unique_lock<std::mutex> lk(m_);
      job_ = &f;
      njobs_ = n;
      next_.store(0);
      pending_ = (int)workers_.size();
      gen_++;
    }
    cv_.notify_all();
    work();
    std::unique_lock<std::mutex> lk(m_);
    done_.wait(lk, [&] { return pending_ == 0; });
    job_ = nullptr;
  }

 private:
  void work() {
    for (;;) {
      int i = next_.fetch_add(1);
      if (i >= njobs_) break;
      (*job_)(i);
    }
  }
  void start() {
    if (!workers_.empty()) return;
    stop_ = false;
    for (int t = 1; t < want_; t++) {
      workers_.emplace_back([this] {
        uint64_t seen = 0;
        for (;;) {
          {
            std::unique_lock<std::mutex> lk(m_);
            cv_.wait(lk, [&] { return stop_ || gen_ != seen; });
            if (stop_) return;
            seen = gen_;
          }
          work();
          std::lock_guard<std::mutex> lk(m_);
          if (--pending_ == 0) done_.notify_all();
        }
      });
    }
  }
  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(m_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
    workers_.clear();
  }

  std::mutex cfg_, m_;
  std::condition_variable cv_, done_;
  std::vector<std::thread> workers_;
  const std::function<void(int)>* job_ = nullptr;
  std::atomic<int> next_{0};
  int njobs_ = 0, pending_ = 0, want_ = 1;
  uint64_t gen_ = 0;
  bool stop_ = false;
};

Pool& pool() {
  static Pool p;
  return p;
}

float g_recip[CAMBI_LUT_SIZE];
struct LutInit {
  LutInit() {
    g_recip[0] = 0.0f;
    for (int i = 1; i < CAMBI_LUT_SIZE; i++) g_recip[i] = 1.0f / (float)i;
  }
} g_lut_init;

struct CambiParams {
  int ws, pad, num_diffs, vlt;
  int tvi[32];
  int weights[32];
  int band_base, band_size;
  double topk;
};

// --------------------------------------------------------------------------
// stages
// --------------------------------------------------------------------------

// zero-derivative 7x7 box count > mask_index (libvmaf get_spatial_mask)
void spatial_mask(const uint16_t* img, uint8_t* mask, int h, int w, int mask_index,
                  std::vector<uint32_t>& sat) {
  const int pad = CAMBI_MASK_FILTER >> 1;
  const int W1 = w + 1;
  sat.assign((size_t)(h + 1) * W1, 0);
  for (int r = 0; r < h; r++) {
    const uint16_t* row = img + (size_t)r * w;
    const uint16_t* nxt = (r + 1 < h) ? row + w : nullptr;
    uint32_t run = 0;
    uint32_t* s = &sat[(size_t)(r + 1) * W1];
    const uint32_t* sp = &sat[(size_t)r * W1];
    s[0] = 0;
    for (int c = 0; c < w; c++) {
      bool hz = (c == w - 1) || row[c] == row[c + 1];
      bool vt = (nxt == nullptr) || row[c] == nxt[c];
      run += (hz && vt) ? 1u : 0u;
      s[c + 1] = sp[c + 1] + run;
    }
  }
  for (int r = 0; r < h; r++) {
    int r0 = std::max(r - pad, 0), r1 = std::min(r + pad + 1, h);
    const uint32_t* a = &sat[(size_t)r0 * W1];
    const uint32_t* b = &sat[(size_t)r1 * W1];
    uint8_t* m = mask + (size_t)r * w;
    for (int c = 0; c < w; c++) {
      int c0 = std::max(c - pad, 0), c1 = std::min(c + pad + 1, w);
      uint32_t v = b[c1] - b[c0] - a[c1] + a[c0];
      m[c] = v > (uint32_t)mask_index ? 1 : 0;
    }
  }
}

// in-place 2x subsample, stride stays at the old width
template <typename T>
void decimate(T* data, int stride, int w, int h) {
  for (int i = 0; i < h; i++)
    for (int j = 0; j < w; j++) data[(size_t)i * stride + j] = data[(size_t)(2 * i) * stride + 2 * j];
}

inline uint16_t min3(uint16_t a, uint16_t b, uint16_t c) {
  if (a <= b && a <= c) return a;
  if (b <= c) return b;
  return c;
}
inline uint16_t mode3(uint16_t a, uint16_t b, uint16_t c) {
  if (a == b || a == c) return a;
  if (b == c) return b;
  return min3(a, b, c);
}

// libvmaf filter_mode: horizontal mode3 into a 3-row ring, vertical mode3 out
void filter_mode(uint16_t* data, int stride, int w, int h, std::vector<uint16_t>& buf) {
  buf.resize((size_t)3 * w);
  int curr = 0;
  for (int i = 0; i < h; i++) {
    uint16_t* b = &buf[(size_t)curr * w];
    const uint16_t* row = data + (size_t)i * stride;
    b[0] = row[0];
    for (int j = 1; j < w - 1; j++) b[j] = mode3(row[j - 1], row[j], row[j + 1]);
    b[w - 1] = row[w - 1];
    if (i > 1) {
      uint16_t* out = data + (size_t)(i - 1) * stride;
      const uint16_t *b0 = &buf[0], *b1 = &buf[w], *b2 = &buf[2 * (size_t)w];
      for (int j = 0; j < w; j++) out[j] = mode3(b0[j], b1[j], b2[j]);
    }
    curr = (curr + 1 == 3) ? 0 : curr + 1;
  }
}

#if defined(__AVX2__)
// lanes [0, 16) all-ones then zeros: loading at (16 - rem) masks the first rem
alignas(32) const int16_t g_tail_mask[32] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                             -1, -1, -1, -1, 0,  0,  0,  0,  0,  0,  0,  0,
                                             0,  0,  0,  0,  0,  0,  0,  0};
#endif

// a[l..r) += D.  The AVX2 tail is a masked full-width read-modify-write, so
// every histogram buffer carries 16 spare halfwords at its end.
template <int D>
inline void add_range(uint16_t* a, int l, int r) {
#if defined(__AVX2__)
  const __m256i v = _mm256_set1_epi16((short)D);
  int i = l;
  for (; i + 16 <= r; i += 16) {
    const __m256i x = _mm256_loadu_si256((const __m256i*)(a + i));
    _mm256_storeu_si256((__m256i*)(a + i), _mm256_add_epi16(x, v));
  }
  const int rem = r - i;
  if (rem > 0) {
    const __m256i m = _mm256_loadu_si256((const __m256i*)(g_tail_mask + 16 - rem));
    const __m256i x = _mm256_loadu_si256((const __m256i*)(a + i));
    _mm256_storeu_si256((__m256i*)(a + i), _mm256_add_epi16(x, _mm256_and_si256(v, m)));
  }
#else
  for (int i = l; i < r; i++) a[i] = (uint16_t)(a[i] + D);
#endif
}
inline void inc_range(uint16_t* a, int l, int r) { add_range<1>(a, l, r); }
inline void dec_range(uint16_t* a, int l, int r) { add_range<-1>(a, l, r); }

// A tile of output columns [c0, c1): its histogram row for level L is
// hist[L * tw + (col - c0)].  Pixels from [c0 - pad, c1 + pad) touch it, each
// over the clipped range of window columns -- exactly the counts libvmaf's
// full-width histogram holds for these columns.  Narrow tiles keep the
// histogram in L2.
struct Tile {
  int c0, c1, tw, jl, jr;
};

// remove row `sub` (or -1) and add row `add` (or -1); skip pixels whose level
// did not change (libvmaf's uh_slide)
void hist_slide(uint16_t* hist, const uint16_t* img, const uint8_t* mask, int stride,
                const Tile& t, int pad, int base, int size, int sub, int add) {
  const uint16_t* vs = sub >= 0 ? img + (size_t)sub * stride : nullptr;
  const uint8_t* ms = sub >= 0 ? mask + (size_t)sub * stride : nullptr;
  const uint16_t* va = add >= 0 ? img + (size_t)add * stride : nullptr;
  const uint8_t* ma = add >= 0 ? mask + (size_t)add * stride : nullptr;
  for (int j = t.jl; j < t.jr; j++) {
    bool sin = false, ain = false;
    uint16_t v_sub = 0, v_add = 0;
    if (vs && ms[j]) {
      v_sub = vs[j];
      sin = (uint16_t)(v_sub - base) < (uint16_t)size;
    }
    if (va && ma[j]) {
      v_add = va[j];
      ain = (uint16_t)(v_add - base) < (uint16_t)size;
    }
    if (sin == ain && (!sin || v_sub == v_add)) continue;
    const int l = std::max(j - pad, t.c0) - t.c0;
    const int r = std::min(j + pad + 1, t.c1) - t.c0;
    if (sin) dec_range(hist + (size_t)(v_sub - base) * t.tw, l, r);
    if (ain) inc_range(hist + (size_t)(v_add - base) * t.tw, l, r);
  }
}

void c_values_row(float* out, const uint16_t* hist, const uint16_t* img, const uint8_t* mask,
                  const Tile& t, const CambiParams& P) {
  const int nd = P.num_diffs;
  const int base = P.band_base, size = P.band_size;
  for (int col = t.c0; col < t.c1; col++) {
    if (!mask[col]) {
      out[col] = 0.0f;
      continue;
    }
    const int raw = img[col];
    const int cv = raw - base;
    if ((unsigned)cv >= (unsigned)size) {
      out[col] = 0.0f;
      continue;
    }
    const int value = raw + nd;
    const uint16_t* hc = hist + (col - t.c0);
    const uint32_t p0 = hc[(size_t)cv * t.tw];
    float c = 0.0f;
    for (int d = 0; d < nd; d++) {
      if (value <= P.tvi[d] && value + d + 1 > P.vlt) {
        const int i1 = cv + d + 1, i2 = cv - d - 1;
        const uint32_t p1 = hc[(size_t)i1 * t.tw];
        const uint32_t p2 = i2 >= 0 ? hc[(size_t)i2 * t.tw] : 0;
        const uint32_t pm = p1 > p2 ? p1 : p2;
        const float val = (float)(int)(P.weights[d] * p0 * pm) * g_recip[pm + p0];
        if (val > c) c = val;
      }
    }
    out[col] = c;
  }
}

// c-values for rows [r0, r1) x columns [c0, c1) of one image (row stride
// `stride`, size w x h); `cv` has row stride w
void c_values_tile(float* cv, const uint16_t* img, const uint8_t* mask, int stride, int w,
                   int h, int r0, int r1, int c0, int c1, const CambiParams& P,
                   std::vector<uint16_t>& hist) {
  const int pad = P.pad;
  Tile t;
  t.c0 = c0;
  t.c1 = c1;
  t.tw = c1 - c0;
  t.jl = std::max(c0 - pad, 0);
  t.jr = std::min(c1 + pad, w);
  hist.assign((size_t)P.band_size * t.tw + 16, 0);
  for (int r = std::max(r0 - pad, 0); r < std::min(r0 + pad, h); r++)
    hist_slide(hist.data(), img, mask, stride, t, pad, P.band_base, P.band_size, -1, r);
  for (int r = r0; r < r1; r++) {
    const int sub = (r > r0 && r - pad - 1 >= 0) ? r - pad - 1 : -1;
    const int add = (r + pad < h) ? r + pad : -1;
    hist_slide(hist.data(), img, mask, stride, t, pad, P.band_base, P.band_size, sub, add);
    c_values_row(cv + (size_t)r * w, hist.data(), img + (size_t)r * stride,
                 mask + (size_t)r * stride, t, P);
  }
}

// Mean of the top-k values.  Pass 1 sums everything and, for the positive
// values, histograms the top 12 bits of the float bit pattern (non-negative
// floats order like their bit patterns).  When at most k values are positive
// that sum is the answer -- the usual case.  Otherwise pass 2 sums the values
// in bins above the one holding the k-th largest and nth_element()s only that
// bin's members.  The multiset summed is libvmaf's (it quick-selects the whole
// array); only the order of the double additions differs (relative ~1e-16).
double pool_topk(const float* c, int n, double topk, std::vector<uint32_t>& cnt,
                 std::vector<float>& cand) {
  long long kk = (long long)(topk * (double)n);
  const int k = (int)std::min<long long>(std::max<long long>(kk, 1), n);
  const uint32_t* u = reinterpret_cast<const uint32_t*>(c);
  cnt.assign(4096, 0);
  // eight partial sums: one double accumulator would be a latency chain
  double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int nnz = 0;
  for (int i = 0; i < n; i++) {
    acc[i & 7] += c[i];
    if (u[i]) {
      nnz++;
      cnt[u[i] >> 20]++;
    }
  }
  const double all =
      ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
  if (nnz <= k) return all / k;   // every positive value is in the top k
  int need = k, bin = 4095;
  for (; bin > 0; bin--) {
    if ((int)cnt[bin] >= need) break;
    need -= (int)cnt[bin];
  }
  double s8[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  cand.clear();
  for (int i = 0; i < n; i++) {
    const uint32_t top = u[i] >> 20;
    if (top > (uint32_t)bin)
      s8[i & 7] += c[i];
    else if (top == (uint32_t)bin)
      cand.push_back(c[i]);
  }
  std::nth_element(cand.begin(), cand.begin() + (need - 1), cand.end(), std::greater<float>());
  double sc = 0.0;
  for (int i = 0; i < need; i++) sc += cand[i];
  return (((s8[0] + s8[1]) + (s8[2] + s8[3])) + ((s8[4] + s8[5]) + (s8[6] + s8[7])) + sc) / k;
}

// 10-bit conversion + nearest-neighbour resize + anti-dithering, as libvmaf's
// cambi_preprocessing.  Returns false when a sample exceeds the bit depth.
template <typename S>
bool preprocess(const S* src, int in_h, int in_w, int bd, uint16_t* dst, int h, int w,
                const int* iy, const int* ix, bool anti_dither) {
  const uint32_t mx = (1u << bd) - 1u;
  if (bd < 8 * (int)sizeof(S)) {
    const size_t nin = (size_t)in_h * in_w;
    uint32_t m = 0;
    for (size_t i = 0; i < nin; i++) m = std::max<uint32_t>(m, (uint32_t)src[i]);
    if (m > mx) return false;
  }
  const int up = bd < 10 ? 10 - bd : 0;
  const int down = bd > 10 ? bd - 10 : 0;
  const uint32_t rnd = down ? (1u << (down - 1)) : 0u;
  for (int i = 0; i < h; i++) {
    const S* row = src + (size_t)(iy ? iy[i] : i) * in_w;
    uint16_t* o = dst + (size_t)i * w;
    if (ix) {
      for (int j = 0; j < w; j++) o[j] = (uint16_t)(((((uint32_t)row[ix[j]]) << up) + rnd) >> down);
    } else {
      for (int j = 0; j < w; j++) o[j] = (uint16_t)(((((uint32_t)row[j]) << up) + rnd) >> down);
    }
  }
  if (anti_dither) {
    for (int i = 0; i < h - 1; i++) {
      uint16_t* a = dst + (size_t)i * w;
      const uint16_t* b = a + w;
      for (int j = 0; j < w - 1; j++) a[j] = (uint16_t)((a[j] + a[j + 1] + b[j] + b[j + 1]) >> 2);
      a[w - 1] = (uint16_t)((a[w - 1] + b[w - 1]) >> 1);
    }
    uint16_t* a = dst + (size_t)(h - 1) * w;
    for (int j = 0; j < w - 1; j++) a[j] = (uint16_t)((a[j] + a[j + 1]) >> 1);
  }
  return true;
}

}  // namespace

extern "C" {

FA_API int fav_cpu_abi_version(void) { return FAV_ABI_VERSION; }

FA_API int fav_cpu_set_num_threads(int n) {
  pool().set_threads(n);
  return FA_OK;
}

// src: (n, in_h, in_w) samples of `bit_depth` bits, dtype 0 = uint8,
// 1 = uint16 (or int16 bits), 2 = int32.  iy / ix: nearest-neighbour source
// rows / columns for the (h, w) working size, or NULL when it is the input
// size.  scores: (n, 5) float64 -- the pooled c-value of each scale (the
// caller weights and normalises them).  FA_E_ARG when a sample exceeds the
// bit depth (libvmaf refuses such input too).
FA_API int fav_cpu_cambi(const void* src, int dtype, int n, int in_h, int in_w,
                         int bit_depth, int h, int w, const int* iy, const int* ix,
                         int anti_dither, int window_size, int mask_index, int speedup,
                         int num_diffs, const int* tvi_adj, int vlt, const int* diff_weights,
                         int band_base, int band_size, double topk, double* scores) {
  if (!src || !scores || !tvi_adj || !diff_weights) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || in_h <= 0 || in_w <= 0) return FA_E_SHAPE;
  if (num_diffs < 1 || num_diffs > 32 || dtype < 0 || dtype > 2) return FA_E_ARG;
  if (bit_depth < 1 || bit_depth > 16) return FA_E_ARG;
  if (window_size < 1 || window_size * window_size >= CAMBI_LUT_SIZE) return FA_E_WINDOW;
  if (band_size <= 0) return FA_E_ARG;
  CambiParams P;
  P.ws = window_size;
  P.pad = window_size >> 1;
  P.num_diffs = num_diffs;
  P.vlt = vlt;
  for (int d = 0; d < num_diffs; d++) {
    P.tvi[d] = tvi_adj[d];
    P.weights[d] = diff_weights[d];
  }
  P.band_base = band_base;
  P.band_size = band_size;
  P.topk = topk;

  const size_t hw = (size_t)h * w;
  const size_t in_hw = (size_t)in_h * in_w;
  std::vector<uint16_t> im(hw * n);
  std::vector<uint8_t> mk(hw * n);
  std::vector<float> cv(hw * n);

  Pool& pl = pool();
  const int T = std::max(1, pl.threads());
  std::atomic<int> bad{0};

  pl.run(n, [&](int f) {
    bool ok;
    if (dtype == 0)
      ok = preprocess((const uint8_t*)src + f * in_hw, in_h, in_w, bit_depth, &im[f * hw], h, w,
                      iy, ix, anti_dither != 0);
    else if (dtype == 1)
      ok = preprocess((const uint16_t*)src + f * in_hw, in_h, in_w, bit_depth, &im[f * hw], h,
                      w, iy, ix, anti_dither != 0);
    else
      ok = preprocess((const uint32_t*)src + f * in_hw, in_h, in_w, bit_depth, &im[f * hw], h,
                      w, iy, ix, anti_dither != 0);
    if (!ok) {
      bad.store(1);
      return;
    }
    std::vector<uint32_t> sat;
    spatial_mask(&im[f * hw], &mk[f * hw], h, w, mask_index, sat);
  });
  if (bad.load()) return FA_E_ARG;

  // column tiles with ~256 KiB of histogram each, so it stays in L2
  const int tile_w = std::max(64, std::min(w, (int)(131072 / std::max(1, P.band_size))));
  int sw = w, sh = h;
  for (int scale = 0; scale < CAMBI_NUM_SCALES; scale++) {
    const bool dec = scale > 0 || speedup;
    if (dec) {
      sw = (sw + 1) >> 1;
      sh = (sh + 1) >> 1;
    }
    pl.run(n, [&](int f) {
      if (dec) {
        decimate(&im[f * hw], w, sw, sh);
        decimate(&mk[f * hw], w, sw, sh);
      }
      std::vector<uint16_t> buf;
      filter_mode(&im[f * hw], w, sw, sh, buf);
    });
    const int tiles = (sw + tile_w - 1) / tile_w;
    const int tw = (sw + tiles - 1) / tiles;
    // row bands only when frames x tiles cannot fill the pool; each band
    // re-seeds a window's worth of rows, so none shorter than ~2 windows
    int bands = std::max(1, (2 * T + n * tiles - 1) / (n * tiles));
    bands = std::min(bands, std::max(1, sh / std::max(16, 2 * P.ws)));
    const int rows = (sh + bands - 1) / bands;
    pl.run(n * tiles * bands, [&](int task) {
      const int f = task / (tiles * bands);
      const int rem = task % (tiles * bands);
      const int ti = rem / bands, bi = rem % bands;
      const int r0 = bi * rows, r1 = std::min(sh, r0 + rows);
      const int c0 = ti * tw, c1 = std::min(sw, c0 + tw);
      if (r0 >= r1 || c0 >= c1) return;
      thread_local std::vector<uint16_t> hist;
      c_values_tile(&cv[f * hw], &im[f * hw], &mk[f * hw], w, sw, sh, r0, r1, c0, c1, P, hist);
    });
    pl.run(n, [&](int f) {
      thread_local std::vector<uint32_t> cnt;
      thread_local std::vector<float> cand;
      scores[(size_t)f * CAMBI_NUM_SCALES + scale] =
          pool_topk(&cv[f * hw], sw * sh, P.topk, cnt, cand);
    });
  }
  return FA_OK;
}

}  // extern "C"

// ---------------------------------------------------------------------------
// XPSNR (ffmpeg libavfilter/vf_xpsnr.c): per-block integer statistics.  The
// double-precision weighting and the final sums stay in Python, in ffmpeg's
// order; everything here is exact integer arithmetic.
// ---------------------------------------------------------------------------

namespace {

template <typename T>
struct Plane {
  const T* p;
  int h, w;
  // ffmpeg reads one sample past an odd edge in its 2x2 gathers; 0 here
  inline int at(int y, int x) const {
    return (y >= 0 && y < h && x >= 0 && x < w) ? (int)p[(size_t)y * w + x] : 0;
  }
  inline int raw(int y, int x) const { return (int)p[(size_t)y * w + x]; }
};

template <typename T>
inline int hp_ds(const Plane<T>& o, int y, int x, bool safe) {
  auto g = [&](int yy, int xx) { return safe ? o.raw(yy, xx) : o.at(yy, xx); };
  return 12 * (g(y, x) + g(y, x + 1) + g(y + 1, x) + g(y + 1, x + 1))
         - 3 * (g(y - 1, x) + g(y - 1, x + 1) + g(y + 2, x) + g(y + 2, x + 1))
         - 3 * (g(y, x - 1) + g(y, x + 2) + g(y + 1, x - 1) + g(y + 1, x + 2))
         - 2 * (g(y - 1, x - 1) + g(y - 1, x + 2) + g(y + 2, x - 1) + g(y + 2, x + 2))
         - (g(y - 2, x - 1) + g(y - 2, x) + g(y - 2, x + 1) + g(y - 2, x + 2)
            + g(y + 3, x - 1) + g(y + 3, x) + g(y + 3, x + 1) + g(y + 3, x + 2)
            + g(y - 1, x - 2) + g(y, x - 2) + g(y + 1, x - 2) + g(y + 2, x - 2)
            + g(y - 1, x + 3) + g(y, x + 3) + g(y + 1, x + 3) + g(y + 2, x + 3));
}

template <typename T>
inline int sum2(const Plane<T>& o, int y, int x, bool safe) {
  if (safe) return o.raw(y, x) + o.raw(y, x + 1) + o.raw(y + 1, x) + o.raw(y + 1, x + 1);
  return o.at(y, x) + o.at(y, x + 1) + o.at(y + 1, x) + o.at(y + 1, x + 1);
}

template <typename T>
void xpsnr_luma_block(const Plane<T>& o, const Plane<T>& p1, const Plane<T>& p2,
                      const Plane<T>& r, int bx, int by, int bw, int bh, int b_val,
                      int order, int temporal, int64_t* sa_out, int64_t* ta_out,
                      int64_t* sse_out) {
  const int W = o.w, H = o.h;
  int64_t sse = 0;
  for (int y = by; y < by + bh; y++) {
    const T* a = o.p + (size_t)y * W;
    const T* c = r.p + (size_t)y * W;
    for (int x = bx; x < bx + bw; x++) {
      const int64_t d = (int64_t)a[x] - (int64_t)c[x];
      sse += d * d;
    }
  }
  *sse_out = sse;
  const int x_act = bx > 0 ? 0 : b_val, y_act = by > 0 ? 0 : b_val;
  const int w_act = bx + bw < W ? bw : bw - b_val;
  const int h_act = by + bh < H ? bh : bh - b_val;
  int64_t sa = 0, ta = 0;
  if (!(w_act <= x_act || h_act <= y_act)) {
    if (b_val > 1) {
      // interior blocks never read past the plane
      const bool safe = bx >= 2 && by >= 2 && bx + bw + 4 <= W && by + bh + 4 <= H;
      for (int y = y_act; y < h_act; y += 2)
        for (int x = x_act; x < w_act; x += 2) {
          const int f = hp_ds(o, by + y, bx + x, safe);
          sa += f < 0 ? -f : f;
        }
      if (temporal) {
        const bool even = !(bw & 1) && !(bh & 1);
        for (int y = 0; y < bh; y += 2)
          for (int x = 0; x < bw; x += 2) {
            const int s0 = sum2(o, by + y, bx + x, even);
            const int t = order == 1
                              ? s0 - sum2(p1, by + y, bx + x, even)
                              : s0 - 2 * sum2(p1, by + y, bx + x, even) + sum2(p2, by + y, bx + x, even);
            ta += t < 0 ? -t : t;
          }
      }
    } else {
      for (int y = by + y_act; y < by + h_act; y++) {
        const T* m = o.p + (size_t)y * W;
        const T* u = m - W;
        const T* d = m + W;
        for (int x = bx + x_act; x < bx + w_act; x++) {
          const int f = 12 * (int)m[x] - 2 * ((int)m[x - 1] + (int)m[x + 1] + (int)u[x] + (int)d[x])
                        - ((int)u[x - 1] + (int)u[x + 1] + (int)d[x - 1] + (int)d[x + 1]);
          sa += f < 0 ? -f : f;
        }
      }
      if (temporal) {
        for (int y = by; y < by + bh; y++) {
          const T* a = o.p + (size_t)y * W;
          const T* q = p1.p + (size_t)y * W;
          const T* s = p2.p + (size_t)y * W;
          for (int x = bx; x < bx + bw; x++) {
            const int t = order == 1 ? (int)a[x] - (int)q[x]
                                     : (int)a[x] - 2 * (int)q[x] + (int)s[x];
            ta += t < 0 ? -t : t;
          }
        }
      }
    }
  }
  *sa_out = sa;
  *ta_out = ta * 2;   // XPSNR_GAMMA
}

template <typename T>
int64_t sse_block(const T* a, const T* c, int stride, int bx, int by, int bw, int bh) {
  int64_t s = 0;
  for (int y = by; y < by + bh; y++)
    for (int x = bx; x < bx + bw; x++) {
      const int64_t d = (int64_t)a[(size_t)y * stride + x] - (int64_t)c[(size_t)y * stride + x];
      s += d * d;
    }
  return s;
}

template <typename T>
void xpsnr_block_row(const T* seq, const T* rec, int f, int j, int h, int w, int b, int ds,
                     int order, int temporal, int64_t* sa, int64_t* ta, int64_t* sse) {
  const size_t hw = (size_t)h * w;
  Plane<T> o{seq + (size_t)(f + 2) * hw, h, w};
  Plane<T> p1{seq + (size_t)(f + 1) * hw, h, w};
  Plane<T> p2{seq + (size_t)f * hw, h, w};
  Plane<T> r{rec + (size_t)f * hw, h, w};
  const int nbx = (w + b - 1) / b;
  const int b_val = ds ? 2 : 1;
  const int by = j * b;
  for (int i = 0; i < nbx; i++) {
    const int bx = i * b;
    const int k = j * nbx + i;
    xpsnr_luma_block(o, p1, p2, r, bx, by, std::min(b, w - bx), std::min(b, h - by), b_val,
                     order, temporal, &sa[k], &ta[k], &sse[k]);
  }
}

}  // namespace

extern "C" {

// Luma: seq (n + 2, h, w) = [x_{-2}, x_{-1}, x_0 .. x_{n-1}] of the original,
// rec (n, h, w); outputs sa / ta / sse (n, nby * nbx) int64 in raster order.
// dtype 0 = uint8, 1 = uint16.
FA_API int fav_cpu_xpsnr_luma(const void* seq, const void* rec, int dtype, int n, int h, int w,
                              int b, int ds, int order, int temporal, int64_t* sa, int64_t* ta,
                              int64_t* sse) {
  if (!seq || !rec || !sa || !ta || !sse) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || b < 4) return FA_E_SHAPE;
  const int nby = (h + b - 1) / b;
  const size_t nblk = (size_t)((w + b - 1) / b) * nby;
  // one task per (frame, block row)
  pool().run(n * nby, [&](int t) {
    const int f = t / nby, j = t % nby;
    if (dtype == 0)
      xpsnr_block_row((const uint8_t*)seq, (const uint8_t*)rec, f, j, h, w, b, ds, order,
                      temporal, sa + f * nblk, ta + f * nblk, sse + f * nblk);
    else
      xpsnr_block_row((const uint16_t*)seq, (const uint16_t*)rec, f, j, h, w, b, ds, order,
                      temporal, sa + f * nblk, ta + f * nblk, sse + f * nblk);
  });
  return FA_OK;
}

// One chroma plane: org / rec (n, h, w); bx x by blocks in raster order ->
// sse (n, nby * nbx) int64.
FA_API int fav_cpu_xpsnr_sse(const void* org, const void* rec, int dtype, int n, int h, int w,
                             int bx, int by, int64_t* sse) {
  if (!org || !rec || !sse) return FA_E_ARG;
  if (n <= 0 || h <= 0 || w <= 0 || bx <= 0 || by <= 0) return FA_E_SHAPE;
  const int nbx = (w + bx - 1) / bx, nby = (h + by - 1) / by;
  const size_t hw = (size_t)h * w;
  pool().run(n * nby, [&](int t) {
    const int f = t / nby, j = t % nby;
    for (int i = 0; i < nbx; i++) {
        const int x = i * bx, y = j * by;
        const int bw = std::min(bx, w - x), bh = std::min(by, h - y);
        int64_t s;
        if (dtype == 0)
          s = sse_block((const uint8_t*)org + f * hw, (const uint8_t*)rec + f * hw, w, x, y, bw, bh);
        else
          s = sse_block((const uint16_t*)org + f * hw, (const uint16_t*)rec + f * hw, w, x, y,
                        bw, bh);
        sse[(size_t)f * nbx * nby + (size_t)j * nbx + i] = s;
      }
  });
  return FA_OK;
}

}  // extern "C"
