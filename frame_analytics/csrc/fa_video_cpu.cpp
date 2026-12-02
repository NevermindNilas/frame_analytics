// frame_analytics -- CPU kernels for the video-coding metrics (CAMBI, XPSNR, VMAF).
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
//
// VMAF (libvmaf 3.2 float_vif / float_adm / float_motion): the per-frame
// accumulators, in libvmaf's float arithmetic and summation order (see the
// section at the end of the file).

#include "fa_abi.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <new>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#define FAV_ABI_VERSION 2
#ifndef FA_E_NOMEM
#define FA_E_NOMEM 8   // out of host memory (bad_alloc)
#endif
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
    std::exception_ptr err;
    {
      std::unique_lock<std::mutex> lk(m_);
      done_.wait(lk, [&] { return pending_ == 0; });
      job_ = nullptr;
      err = err_;
      err_ = nullptr;
    }
    // a task that threw (bad_alloc on a huge clip) must not reach a worker
    // thread's top level -- that is std::terminate -- so it is carried here
    // and rethrown on the calling thread, where the entry point turns it
    // into a status code
    if (err) std::rethrow_exception(err);
  }

 private:
  void work() {
    for (;;) {
      int i = next_.fetch_add(1);
      if (i >= njobs_) break;
      try {
        (*job_)(i);
      } catch (...) {
        std::lock_guard<std::mutex> lk(m_);
        if (!err_) err_ = std::current_exception();
        next_.store(njobs_);   // skip the rest of the job
      }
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
  std::exception_ptr err_;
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
  try {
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
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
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
  try {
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
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

// One chroma plane: org / rec (n, h, w); bx x by blocks in raster order ->
// sse (n, nby * nbx) int64.
FA_API int fav_cpu_xpsnr_sse(const void* org, const void* rec, int dtype, int n, int h, int w,
                             int bx, int by, int64_t* sse) {
  try {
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
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"

// ===========================================================================
// VMAF (libvmaf 3.2 float_vif / float_adm / float_motion): per-frame
// accumulators.  Everything per pixel is libvmaf's float arithmetic in
// libvmaf's operation order -- no FMA contraction (pragmas below, plus
// -ffp-contract=off on the command line), double where libvmaf promotes to
// double, the SSE reciprocal estimate where libvmaf divides with rcp_s (x86).
// The sums are libvmaf's too: per row, left to right, in float, then the row
// sums top to bottom.  A sum along a row is one dependency chain, so eight
// rows are summed at once, one per vector lane (8x8 transposes).
//
// The caller (frame_analytics/vmaf.py) turns the raw accumulators into
// features: VIF num/den, ADM's powf and noise floor, motion's mean.
// ===========================================================================

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(_MSC_VER)
#pragma fp_contract(off)
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <xmmintrin.h>
#include <emmintrin.h>
#define FAV_X86 1
#else
#define FAV_X86 0
#endif

#include <cmath>
#include <memory>

#if defined(_MSC_VER)
#define FAV_INLINE __forceinline
#else
#define FAV_INLINE inline __attribute__((always_inline))
#endif

namespace {
namespace vmf {

// libvmaf's double-precision constants (adm_tools.c: no 'f' suffix, so the
// products they enter are formed in double)
constexpr double kOneBy30 = 0.0333333351;
constexpr double kOneBy15 = 0.0666666701;

// --------------------------------------------------------------------------
// 8-lane float vectors: AVX2, or plain arrays the compiler may vectorise
// --------------------------------------------------------------------------

#if defined(__AVX2__)

struct F8 { __m256 v; };
struct M8 { __m256 v; };

FAV_INLINE F8 ld(const float* p) { return {_mm256_loadu_ps(p)}; }
FAV_INLINE void st(float* p, F8 a) { _mm256_storeu_ps(p, a.v); }
FAV_INLINE F8 bc(float x) { return {_mm256_set1_ps(x)}; }
FAV_INLINE F8 zero() { return {_mm256_setzero_ps()}; }
FAV_INLINE F8 add(F8 a, F8 b) { return {_mm256_add_ps(a.v, b.v)}; }
FAV_INLINE F8 sub(F8 a, F8 b) { return {_mm256_sub_ps(a.v, b.v)}; }
FAV_INLINE F8 mul(F8 a, F8 b) { return {_mm256_mul_ps(a.v, b.v)}; }
FAV_INLINE F8 dvd(F8 a, F8 b) { return {_mm256_div_ps(a.v, b.v)}; }
// MAXPS / MINPS are exactly C's  a > b ? a : b  /  a < b ? a : b
FAV_INLINE F8 cmax(F8 a, F8 b) { return {_mm256_max_ps(a.v, b.v)}; }
FAV_INLINE F8 cmin(F8 a, F8 b) { return {_mm256_min_ps(a.v, b.v)}; }
FAV_INLINE F8 vabs(F8 a) { return {_mm256_andnot_ps(_mm256_set1_ps(-0.0f), a.v)}; }
FAV_INLINE M8 lt(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_LT_OQ)}; }
FAV_INLINE M8 gt(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GT_OQ)}; }
FAV_INLINE M8 ge(F8 a, F8 b) { return {_mm256_cmp_ps(a.v, b.v, _CMP_GE_OQ)}; }
FAV_INLINE M8 mand(M8 a, M8 b) { return {_mm256_and_ps(a.v, b.v)}; }
FAV_INLINE F8 sel(M8 m, F8 t, F8 f) { return {_mm256_blendv_ps(f.v, t.v, m.v)}; }

// log2f_approx (vif_tools.c): exponent + Horner polynomial on the mantissa
FAV_INLINE F8 log2_approx(F8 x, const float* poly) {
  const __m256i u = _mm256_castps_si256(x.v);
  const __m256i e = _mm256_sub_epi32(
      _mm256_srli_epi32(_mm256_and_si256(u, _mm256_set1_epi32(0x7F800000)), 23),
      _mm256_set1_epi32(127));
  const F8 base = {_mm256_cvtepi32_ps(e)};
  const F8 rem = {_mm256_castsi256_ps(_mm256_or_si256(
      _mm256_and_si256(u, _mm256_set1_epi32(0x007FFFFF)), _mm256_set1_epi32(0x3F800000)))};
  const F8 t = sub(rem, bc(1.0f));
  F8 var = zero();
  for (int i = 0; i < 9; i++) var = add(mul(var, t), bc(poly[i]));
  return add(base, var);
}

FAV_INLINE __m256 join(__m128 lo, __m128 hi) {
  return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

// (float)(1.0 + (double)a / ((double)b + c))
FAV_INLINE F8 d_one_plus_div(F8 a, F8 b, double c) {
  const __m256d one = _mm256_set1_pd(1.0), cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  const __m256d blo = _mm256_cvtps_pd(_mm256_castps256_ps128(b.v));
  const __m256d bhi = _mm256_cvtps_pd(_mm256_extractf128_ps(b.v, 1));
  const __m256d rlo = _mm256_add_pd(one, _mm256_div_pd(alo, _mm256_add_pd(blo, cc)));
  const __m256d rhi = _mm256_add_pd(one, _mm256_div_pd(ahi, _mm256_add_pd(bhi, cc)));
  return {join(_mm256_cvtpd_ps(rlo), _mm256_cvtpd_ps(rhi))};
}

// (float)(1.0 + (double)a / c)
FAV_INLINE F8 d_one_plus_divc(F8 a, double c) {
  const __m256d one = _mm256_set1_pd(1.0), cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  return {join(_mm256_cvtpd_ps(_mm256_add_pd(one, _mm256_div_pd(alo, cc))),
               _mm256_cvtpd_ps(_mm256_add_pd(one, _mm256_div_pd(ahi, cc))))};
}

// (float)(c * (double)a)
FAV_INLINE F8 d_mulc(F8 a, double c) {
  const __m256d cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  return {join(_mm256_cvtpd_ps(_mm256_mul_pd(cc, alo)), _mm256_cvtpd_ps(_mm256_mul_pd(cc, ahi)))};
}

// (float)((double)s + c * (double)a)
FAV_INLINE F8 d_add_mulc(F8 s, F8 a, double c) {
  const __m256d cc = _mm256_set1_pd(c);
  const __m256d alo = _mm256_cvtps_pd(_mm256_castps256_ps128(a.v));
  const __m256d ahi = _mm256_cvtps_pd(_mm256_extractf128_ps(a.v, 1));
  const __m256d slo = _mm256_cvtps_pd(_mm256_castps256_ps128(s.v));
  const __m256d shi = _mm256_cvtps_pd(_mm256_extractf128_ps(s.v, 1));
  return {join(_mm256_cvtpd_ps(_mm256_add_pd(slo, _mm256_mul_pd(cc, alo))),
               _mm256_cvtpd_ps(_mm256_add_pd(shi, _mm256_mul_pd(cc, ahi))))};
}

// libvmaf's DIVS: n * rcp_s(d) on x86 (one Newton step on the estimate)
FAV_INLINE F8 divs(F8 n, F8 d, bool rcp) {
  if (rcp) {
    const __m256 xi = _mm256_rcp_ps(d.v);
    const __m256 r = _mm256_add_ps(
        xi, _mm256_mul_ps(xi, _mm256_sub_ps(_mm256_set1_ps(1.0f), _mm256_mul_ps(d.v, xi))));
    return {_mm256_mul_ps(n.v, r)};
  }
  return dvd(n, d);
}

#else  // portable lanes

struct F8 { float v[8]; };
struct M8 { bool v[8]; };

#define FAV_L for (int i = 0; i < 8; i++)
FAV_INLINE F8 ld(const float* p) { F8 r; FAV_L r.v[i] = p[i]; return r; }
FAV_INLINE void st(float* p, F8 a) { FAV_L p[i] = a.v[i]; }
FAV_INLINE F8 bc(float x) { F8 r; FAV_L r.v[i] = x; return r; }
FAV_INLINE F8 zero() { return bc(0.0f); }
FAV_INLINE F8 add(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] + b.v[i]; return r; }
FAV_INLINE F8 sub(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] - b.v[i]; return r; }
FAV_INLINE F8 mul(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] * b.v[i]; return r; }
FAV_INLINE F8 dvd(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] / b.v[i]; return r; }
FAV_INLINE F8 cmax(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] > b.v[i] ? a.v[i] : b.v[i]; return r; }
FAV_INLINE F8 cmin(F8 a, F8 b) { F8 r; FAV_L r.v[i] = a.v[i] < b.v[i] ? a.v[i] : b.v[i]; return r; }
FAV_INLINE F8 vabs(F8 a) { F8 r; FAV_L r.v[i] = std::fabs(a.v[i]); return r; }
FAV_INLINE M8 lt(F8 a, F8 b) { M8 r; FAV_L r.v[i] = a.v[i] < b.v[i]; return r; }
FAV_INLINE M8 gt(F8 a, F8 b) { M8 r; FAV_L r.v[i] = a.v[i] > b.v[i]; return r; }
FAV_INLINE M8 ge(F8 a, F8 b) { M8 r; FAV_L r.v[i] = a.v[i] >= b.v[i]; return r; }
FAV_INLINE M8 mand(M8 a, M8 b) { M8 r; FAV_L r.v[i] = a.v[i] && b.v[i]; return r; }
FAV_INLINE F8 sel(M8 m, F8 t, F8 f) { F8 r; FAV_L r.v[i] = m.v[i] ? t.v[i] : f.v[i]; return r; }

FAV_INLINE F8 log2_approx(F8 x, const float* poly) {
  F8 r;
  FAV_L {
    uint32_t u;
    std::memcpy(&u, &x.v[i], 4);
    const uint32_t ur = (u & 0x007FFFFFu) | 0x3F800000u;
    float rem;
    std::memcpy(&rem, &ur, 4);
    const float base = (float)((int32_t)((u & 0x7F800000u) >> 23) - 127);
    const float t = rem - 1.0f;
    float var = 0.0f;
    for (int k = 0; k < 9; k++) {
      var = var * t;
      var = var + poly[k];
    }
    r.v[i] = base + var;
  }
  return r;
}
FAV_INLINE F8 d_one_plus_div(F8 a, F8 b, double c) {
  F8 r; FAV_L r.v[i] = (float)(1.0 + (double)a.v[i] / ((double)b.v[i] + c)); return r;
}
FAV_INLINE F8 d_one_plus_divc(F8 a, double c) {
  F8 r; FAV_L r.v[i] = (float)(1.0 + (double)a.v[i] / c); return r;
}
FAV_INLINE F8 d_mulc(F8 a, double c) { F8 r; FAV_L r.v[i] = (float)(c * (double)a.v[i]); return r; }
FAV_INLINE F8 d_add_mulc(F8 s, F8 a, double c) {
  F8 r; FAV_L r.v[i] = (float)((double)s.v[i] + c * (double)a.v[i]); return r;
}
FAV_INLINE F8 divs(F8 n, F8 d, bool rcp) {
#if FAV_X86
  if (rcp) {
    F8 r;
    FAV_L {
      const float x = d.v[i];
      const float xi = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
      const float t = x * xi;
      const float u = 1.0f - t;
      const float w = xi * u;
      r.v[i] = n.v[i] * (xi + w);
    }
    return r;
  }
#endif
  (void)rcp;
  return dvd(n, d);
}
#undef FAV_L

#endif

// --------------------------------------------------------------------------
// libvmaf's float sums: eight rows at once, each lane one row, left to right
// --------------------------------------------------------------------------

// rows[0..8): row pointers (unused ones may repeat a real row); n columns.
// out[r] = the row's sum -- float accumulation (exact) or double.
template <bool EXACT>
void rowsum8(const float* const* rows, int n, double* out) {
#if defined(__AVX2__)
  if (EXACT) {
    __m256 acc = _mm256_setzero_ps();
    int j = 0;
    for (; j + 8 <= n; j += 8) {
      __m256 r0 = _mm256_loadu_ps(rows[0] + j), r1 = _mm256_loadu_ps(rows[1] + j);
      __m256 r2 = _mm256_loadu_ps(rows[2] + j), r3 = _mm256_loadu_ps(rows[3] + j);
      __m256 r4 = _mm256_loadu_ps(rows[4] + j), r5 = _mm256_loadu_ps(rows[5] + j);
      __m256 r6 = _mm256_loadu_ps(rows[6] + j), r7 = _mm256_loadu_ps(rows[7] + j);
      const __m256 t0 = _mm256_unpacklo_ps(r0, r1), t1 = _mm256_unpackhi_ps(r0, r1);
      const __m256 t2 = _mm256_unpacklo_ps(r2, r3), t3 = _mm256_unpackhi_ps(r2, r3);
      const __m256 t4 = _mm256_unpacklo_ps(r4, r5), t5 = _mm256_unpackhi_ps(r4, r5);
      const __m256 t6 = _mm256_unpacklo_ps(r6, r7), t7 = _mm256_unpackhi_ps(r6, r7);
      const __m256 s0 = _mm256_shuffle_ps(t0, t2, 0x44), s1 = _mm256_shuffle_ps(t0, t2, 0xEE);
      const __m256 s2 = _mm256_shuffle_ps(t1, t3, 0x44), s3 = _mm256_shuffle_ps(t1, t3, 0xEE);
      const __m256 s4 = _mm256_shuffle_ps(t4, t6, 0x44), s5 = _mm256_shuffle_ps(t4, t6, 0xEE);
      const __m256 s6 = _mm256_shuffle_ps(t5, t7, 0x44), s7 = _mm256_shuffle_ps(t5, t7, 0xEE);
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s0, s4, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s1, s5, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s2, s6, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s3, s7, 0x20));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s0, s4, 0x31));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s1, s5, 0x31));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s2, s6, 0x31));
      acc = _mm256_add_ps(acc, _mm256_permute2f128_ps(s3, s7, 0x31));
    }
    for (; j < n; j++)
      acc = _mm256_add_ps(acc, _mm256_set_ps(rows[7][j], rows[6][j], rows[5][j], rows[4][j],
                                             rows[3][j], rows[2][j], rows[1][j], rows[0][j]));
    alignas(32) float o[8];
    _mm256_store_ps(o, acc);
    for (int r = 0; r < 8; r++) out[r] = (double)o[r];
    return;
  }
#endif
  if (EXACT) {
    float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < n; j++)
      for (int r = 0; r < 8; r++) a[r] = a[r] + rows[r][j];
    for (int r = 0; r < 8; r++) out[r] = (double)a[r];
  } else {
    double a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < n; j++)
      for (int r = 0; r < 8; r++) a[r] += (double)rows[r][j];
    for (int r = 0; r < 8; r++) out[r] = a[r];
  }
}

// row sums [0, nr) of 8-row term block `buf` (row stride `ts`) -> out[0, nr)
void sum_block(const float* buf, int ts, int nr, int n, bool exact, double* out) {
  const float* rows[8];
  for (int r = 0; r < 8; r++) rows[r] = buf + (size_t)(r < nr ? r : 0) * ts;
  double tmp[8];
  if (exact)
    rowsum8<true>(rows, n, tmp);
  else
    rowsum8<false>(rows, n, tmp);
  for (int r = 0; r < nr; r++) out[r] = tmp[r];
}

// sum of row sums, top to bottom, as libvmaf: float (exact) or double
double sum_rows(const double* rows, int n, bool exact) {
  if (exact) {
    float a = 0.0f;
    for (int i = 0; i < n; i++) a = a + (float)rows[i];
    return (double)a;
  }
  double a = 0.0;
  for (int i = 0; i < n; i++) a += rows[i];
  return a;
}

// --------------------------------------------------------------------------
// inputs and parameters
// --------------------------------------------------------------------------

struct Prm {
  float vf[4][17];
  int vfw[4];
  float mf[5];
  float lo[4], hi[4];
  float rf[4][2];
  float cos1, adm_eps, vif_eps, smi, vif_egl_f;
  float poly[9];
  double nsq, adm_egl;
  bool egl_is_float, rcp, exact;
};

// one luma plane source: libvmaf's picture_copy, (float)code / scaler - 128
struct Src {
  const unsigned char* base;
  int dtype;  // 0 u8, 1 u16, 2 i16, 3 i32, 4 f32 (already in units)
  int64_t fs, rs;  // strides in elements
  float div;
  int h, w;

  template <typename T>
  FAV_INLINE void conv(const T* p, float* dst) const {
    if (div != 1.0f) {
      for (int j = 0; j < w; j++) {
        float x = (float)p[j];
        x = x / div;
        dst[j] = x + -128.0f;
      }
    } else {
      for (int j = 0; j < w; j++) dst[j] = (float)p[j] + -128.0f;
    }
  }
  void row(int f, int y, float* dst) const {
    const int64_t off = (int64_t)f * fs + (int64_t)y * rs;
    switch (dtype) {
      case 0: conv((const uint8_t*)base + off, dst); break;
      case 1: conv((const uint16_t*)base + off, dst); break;
      case 2: conv((const int16_t*)base + off, dst); break;
      case 3: conv((const int32_t*)base + off, dst); break;
      default: std::memcpy(dst, (const float*)base + off, sizeof(float) * (size_t)w); break;
    }
    for (int j = w; j < w + 16; j++) dst[j] = 0.0f;
  }
};

// internal float image, row stride w; every buffer carries >= 16 floats of
// zeroed slack so 8-wide loads may run past a row's end
struct Img {
  float* p;
  int h, w;
};

FAV_INLINE int mir_vif(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - i - 2 : i); }
FAV_INLINE int mir_dwt(int i, int n) { return i < 0 ? -i : (i >= n ? 2 * n - i - 1 : i); }

// pointers to the logical rows [l0, l1) (mirrored into [0, h)) of a raw
// frame (converted into `scr`) or of an internal image
template <int (*MIR)(int, int)>
void rows_of(const Src* s, int f, const Img* im, int h, int w, int l0, int l1,
             std::vector<float>& scr, std::vector<const float*>& out) {
  out.resize((size_t)(l1 - l0));
  if (im) {
    for (int l = l0; l < l1; l++) out[l - l0] = im->p + (size_t)MIR(l, h) * w;
    return;
  }
  const size_t stride = (size_t)w + 16;
  scr.resize((size_t)(l1 - l0) * stride);
  for (int l = l0; l < l1; l++) {
    float* d = &scr[(size_t)(l - l0) * stride];
    s->row(f, MIR(l, h), d);
    out[l - l0] = d;
  }
}

// mirror R samples each side of a row stored at buf + R (libvmaf's
// convolution_edge_s: -c -> c, w-1+c -> w-1-c)
FAV_INLINE void pad_mirror(float* buf, int w, int R) {
  for (int c = 1; c <= R; c++) {
    buf[R - c] = buf[R + c];
    buf[R + w - 1 + c] = buf[R + w - 1 - c];
  }
}

// --------------------------------------------------------------------------
// float_vif
// --------------------------------------------------------------------------

struct Scratch {
  std::vector<float> a, b, c, d, e;
  std::vector<const float*> pa, pb;
};
Scratch& scratch() {
  thread_local Scratch s;
  return s;
}

// vif_statistic_s for 8 pixels
FAV_INLINE void vif_stat(F8 mu1, F8 mu2, F8 xx, F8 yy, F8 xy, const Prm& P, F8& num, F8& den) {
  const F8 z = zero();
  const F8 eps = bc(P.vif_eps);
  F8 s1 = sub(xx, mul(mu1, mu1));
  F8 s2 = sub(yy, mul(mu2, mu2));
  const F8 s12 = sub(xy, mul(mu1, mu2));
  s1 = cmax(s1, z);
  s2 = cmax(s2, z);
  F8 g = dvd(s12, add(s1, eps));
  F8 sv = sub(s2, mul(g, s12));
  const M8 m1 = lt(s1, eps);
  g = sel(m1, z, g);
  sv = sel(m1, s2, sv);
  s1 = sel(m1, z, s1);
  const M8 m2 = lt(s2, eps);
  g = sel(m2, z, g);
  sv = sel(m2, z, sv);
  const M8 m3 = lt(g, z);
  sv = sel(m3, s2, sv);
  g = sel(m3, z, g);
  sv = cmax(sv, eps);
  g = cmin(g, bc(P.vif_egl_f));
  F8 n = log2_approx(d_one_plus_div(mul(mul(g, g), s1), sv, P.nsq), P.poly);
  F8 d = log2_approx(d_one_plus_divc(s1, P.nsq), P.poly);
  n = sel(lt(s12, z), z, n);
  // sigma1_sq < vif_sigma_nsq: a double comparison, exact for float s1
  const M8 low = lt(s1, bc((float)P.nsq));
  n = sel(low, sub(bc(1.0f), mul(s2, bc(P.smi))), n);
  d = sel(low, bc(1.0f), d);
  num = n;
  den = d;
}

// one output row: vertical pass of x, y, x^2, y^2, xy (rows px[0..FW),
// py[0..FW)), mirrored, horizontal pass, statistic -> tn, td
template <int FW>
void vif_row(const float* const* px, const float* const* py, int w, const Prm& P,
             const float* f, float* vb, int vs, float* tn, float* td) {
  constexpr int R = FW / 2;
  F8 fk[FW];
  for (int k = 0; k < FW; k++) fk[k] = bc(f[k]);
  float* v1 = vb;
  float* v2 = vb + vs;
  float* v3 = vb + 2 * vs;
  float* v4 = vb + 3 * vs;
  float* v5 = vb + 4 * vs;
  for (int j = 0; j < w; j += 8) {
    F8 a1 = zero(), a2 = zero(), a3 = zero(), a4 = zero(), a5 = zero();
    for (int k = 0; k < FW; k++) {
      const F8 x = ld(px[k] + j), y = ld(py[k] + j);
      a1 = add(a1, mul(fk[k], x));
      a2 = add(a2, mul(fk[k], y));
      a3 = add(a3, mul(fk[k], mul(x, x)));
      a4 = add(a4, mul(fk[k], mul(y, y)));
      a5 = add(a5, mul(fk[k], mul(x, y)));
    }
    st(v1 + R + j, a1);
    st(v2 + R + j, a2);
    st(v3 + R + j, a3);
    st(v4 + R + j, a4);
    st(v5 + R + j, a5);
  }
  pad_mirror(v1, w, R);
  pad_mirror(v2, w, R);
  pad_mirror(v3, w, R);
  pad_mirror(v4, w, R);
  pad_mirror(v5, w, R);
  for (int j = 0; j < w; j += 8) {
    F8 m1 = zero(), m2 = zero(), xx = zero(), yy = zero(), xy = zero();
    for (int k = 0; k < FW; k++) {
      m1 = add(m1, mul(fk[k], ld(v1 + j + k)));
      m2 = add(m2, mul(fk[k], ld(v2 + j + k)));
      xx = add(xx, mul(fk[k], ld(v3 + j + k)));
      yy = add(yy, mul(fk[k], ld(v4 + j + k)));
      xy = add(xy, mul(fk[k], ld(v5 + j + k)));
    }
    F8 n, d;
    vif_stat(m1, m2, xx, yy, xy, P, n, d);
    st(tn + j, n);
    st(td + j, d);
  }
}

// VIF statistic sums of rows [r0, r1) of one frame at one scale
template <int FW>
void vif_stats(const Src* sr, const Src* sd, const Img* ir, const Img* id, int f, int h, int w,
               int r0, int r1, const float* filt, const Prm& P, double* row_num,
               double* row_den) {
  constexpr int R = FW / 2;
  Scratch& S = scratch();
  const int vs = w + 2 * R + 16;
  const int ts = w + 16;
  S.c.assign((size_t)5 * vs, 0.0f);
  S.d.resize((size_t)16 * ts);
  float* tn = S.d.data();
  float* td = tn + (size_t)8 * ts;
  for (int sb = r0; sb < r1; sb += 32) {
    const int se = std::min(sb + 32, r1);
    rows_of<mir_vif>(sr, f, ir, h, w, sb - R, se + R, S.a, S.pa);
    rows_of<mir_vif>(sd, f, id, h, w, sb - R, se + R, S.b, S.pb);
    for (int i0 = sb; i0 < se; i0 += 8) {
      const int nr = std::min(8, se - i0);
      for (int k = 0; k < nr; k++) {
        const int i = i0 + k;
        vif_row<FW>(&S.pa[i - sb], &S.pb[i - sb], w, P, filt, S.c.data(), vs,
                    tn + (size_t)k * ts, td + (size_t)k * ts);
      }
      sum_block(tn, ts, nr, w, P.exact, row_num + i0);
      sum_block(td, ts, nr, w, P.exact, row_den + i0);
    }
  }
}

// vif_dec2_s(filter(img)): output rows [o0, o1) of the next scale
template <int FW>
void vif_down(const Src* s, const Img* im, int f, int h, int w, int o0, int o1, const float* filt,
              Img out) {
  constexpr int R = FW / 2;
  Scratch& S = scratch();
  const int ow = w / 2;
  const int vs = w + 2 * R + 16;
  S.c.assign((size_t)vs, 0.0f);
  S.e.assign((size_t)2 * (ow + R + 16), 0.0f);
  float* E = S.e.data();
  float* O = E + (ow + R + 16);
  F8 fk[FW];
  for (int k = 0; k < FW; k++) fk[k] = bc(filt[k]);
  rows_of<mir_vif>(s, f, im, h, w, 2 * o0 - R, 2 * (o1 - 1) + R + 1, S.a, S.pa);
  std::vector<float>& tmp = S.d;
  tmp.resize((size_t)ow + 16);
  float* vb = S.c.data();
  for (int i = o0; i < o1; i++) {
    const float* const* px = &S.pa[(size_t)2 * (i - o0)];
    for (int j = 0; j < w; j += 8) {
      F8 a = zero();
      for (int k = 0; k < FW; k++) a = add(a, mul(fk[k], ld(px[k] + j)));
      st(vb + R + j, a);
    }
    pad_mirror(vb, w, R);
    const int nq = ow + R;
    for (int q = 0; q < nq; q++) {
      E[q] = vb[2 * q];
      O[q] = vb[2 * q + 1];
    }
    for (int j = 0; j < ow; j += 8) {
      F8 a = zero();
      for (int k = 0; k < FW; k++) a = add(a, mul(fk[k], ld(((k & 1) ? O : E) + j + k / 2)));
      st(tmp.data() + j, a);
    }
    std::memcpy(out.p + (size_t)i * ow, tmp.data(), sizeof(float) * (size_t)ow);
  }
}

// --------------------------------------------------------------------------
// float_motion: 5-tap blur (convolution_f32_c_s) and SAD
// --------------------------------------------------------------------------

void blur_rows(const Src* s, int f, int h, int w, int i0, int i1, const float* mf, float* out) {
  constexpr int R = 2;
  Scratch& S = scratch();
  const int vs = w + 2 * R + 16;
  S.c.assign((size_t)vs, 0.0f);
  S.d.resize((size_t)w + 16);
  F8 fk[5];
  for (int k = 0; k < 5; k++) fk[k] = bc(mf[k]);
  rows_of<mir_vif>(s, f, nullptr, h, w, i0 - R, i1 + R, S.a, S.pa);
  float* vb = S.c.data();
  for (int i = i0; i < i1; i++) {
    const float* const* px = &S.pa[(size_t)(i - i0)];
    for (int j = 0; j < w; j += 8) {
      F8 a = zero();
      for (int k = 0; k < 5; k++) a = add(a, mul(fk[k], ld(px[k] + j)));
      st(vb + R + j, a);
    }
    pad_mirror(vb, w, R);
    for (int j = 0; j < w; j += 8) {
      F8 a = zero();
      for (int k = 0; k < 5; k++) a = add(a, mul(fk[k], ld(vb + j + k)));
      st(S.d.data() + j, a);
    }
    std::memcpy(out + (size_t)i * w, S.d.data(), sizeof(float) * (size_t)w);
  }
}

// vmaf_image_sad_c row sums of |a - b| for rows [i0, i1)
void sad_rows(const float* a, const float* b, int w, int i0, int i1, bool exact, double* rows) {
  Scratch& S = scratch();
  const int ts = w + 16;
  S.d.assign((size_t)8 * ts, 0.0f);
  float* t = S.d.data();
  for (int r0 = i0; r0 < i1; r0 += 8) {
    const int nr = std::min(8, i1 - r0);
    for (int k = 0; k < nr; k++) {
      const float* pa = a + (size_t)(r0 + k) * w;
      const float* pb = b + (size_t)(r0 + k) * w;
      float* o = t + (size_t)k * ts;
      int j = 0;
      for (; j + 8 <= w; j += 8) st(o + j, vabs(sub(ld(pa + j), ld(pb + j))));
      for (; j < w; j++) o[j] = std::fabs(pa[j] - pb[j]);
    }
    sum_block(t, ts, nr, w, exact, rows + r0);
  }
}

// --------------------------------------------------------------------------
// float_adm
// --------------------------------------------------------------------------

// adm_dwt2_s output rows [o0, o1) of one image -> a, v, h, d planes (ho x wo)
void dwt_rows(const Src* s, const Img* im, int f, int h, int w, int o0, int o1, const Prm& P,
              float* A, float* V, float* H, float* D) {
  Scratch& S = scratch();
  const int wo = (w + 1) / 2;
  const int qs = wo + 16;
  S.c.resize((size_t)2 * (w + 16));
  S.e.assign((size_t)4 * qs, 0.0f);
  S.d.resize((size_t)4 * qs);
  float* tlo = S.c.data();
  float* thi = tlo + (w + 16);
  float* El = S.e.data();
  float* Ol = El + qs;
  float* Eh = Ol + qs;
  float* Oh = Eh + qs;
  float* oa = S.d.data();
  float* ov = oa + qs;
  float* oh = ov + qs;
  float* od = oh + qs;
  const F8 L0 = bc(P.lo[0]), L1 = bc(P.lo[1]), L2 = bc(P.lo[2]), L3 = bc(P.lo[3]);
  const F8 H0 = bc(P.hi[0]), H1 = bc(P.hi[1]), H2 = bc(P.hi[2]), H3 = bc(P.hi[3]);
  rows_of<mir_dwt>(s, f, im, h, w, 2 * o0 - 1, 2 * o1 + 1, S.a, S.pa);
  for (int i = o0; i < o1; i++) {
    const float* const* rp = &S.pa[(size_t)2 * (i - o0)];
    const float *s0 = rp[0], *s1 = rp[1], *s2 = rp[2], *s3 = rp[3];
    for (int j = 0; j < w; j += 8) {
      const F8 a0 = ld(s0 + j), a1 = ld(s1 + j), a2 = ld(s2 + j), a3 = ld(s3 + j);
      F8 lo = zero(), hi = zero();
      lo = add(lo, mul(L0, a0));
      lo = add(lo, mul(L1, a1));
      lo = add(lo, mul(L2, a2));
      lo = add(lo, mul(L3, a3));
      hi = add(hi, mul(H0, a0));
      hi = add(hi, mul(H1, a1));
      hi = add(hi, mul(H2, a2));
      hi = add(hi, mul(H3, a3));
      st(tlo + j, lo);
      st(thi + j, hi);
    }
    // Ev[q] = t[m(2q)], Od[q] = t[m(2q - 1)], q in [0, wo]
    for (int q = 0; q <= wo; q++) {
      const int e = mir_dwt(2 * q, w), o = mir_dwt(2 * q - 1, w);
      El[q] = tlo[e];
      Ol[q] = tlo[o];
      Eh[q] = thi[e];
      Oh[q] = thi[o];
    }
    for (int j = 0; j < wo; j += 8) {
      const F8 l0 = ld(Ol + j), l1 = ld(El + j), l2 = ld(Ol + j + 1), l3 = ld(El + j + 1);
      const F8 h0 = ld(Oh + j), h1 = ld(Eh + j), h2 = ld(Oh + j + 1), h3 = ld(Eh + j + 1);
      F8 a = zero(), v = zero(), hh = zero(), d = zero();
      a = add(a, mul(L0, l0));
      a = add(a, mul(L1, l1));
      a = add(a, mul(L2, l2));
      a = add(a, mul(L3, l3));
      v = add(v, mul(H0, l0));
      v = add(v, mul(H1, l1));
      v = add(v, mul(H2, l2));
      v = add(v, mul(H3, l3));
      hh = add(hh, mul(L0, h0));
      hh = add(hh, mul(L1, h1));
      hh = add(hh, mul(L2, h2));
      hh = add(hh, mul(L3, h3));
      d = add(d, mul(H0, h0));
      d = add(d, mul(H1, h1));
      d = add(d, mul(H2, h2));
      d = add(d, mul(H3, h3));
      st(oa + j, a);
      st(ov + j, v);
      st(oh + j, hh);
      st(od + j, d);
    }
    const size_t off = (size_t)i * wo, nb = sizeof(float) * (size_t)wo;
    std::memcpy(A + off, oa, nb);
    std::memcpy(V + off, ov, nb);
    std::memcpy(H + off, oh, nb);
    std::memcpy(D + off, od, nb);
  }
}

FAV_INLINE int adm_border(int n) { return (int)(n * 0.1 - 0.5); }

// MIN / MAX(rst * egl, t) with egl a double (adm_decouple_s)
FAV_INLINE float egl_min(float rst, double egl, float t) {
  const double p = (double)rst * egl;
  return (float)(p < (double)t ? p : (double)t);
}
FAV_INLINE float egl_max(float rst, double egl, float t) {
  const double p = (double)rst * egl;
  return (float)(p > (double)t ? p : (double)t);
}

// adm_decouple_s restored component, gain-limited where the angles agree
FAV_INLINE F8 restore(F8 k, F8 o, F8 t, M8 flag, const Prm& P) {
  const F8 z = zero();
  k = sel(lt(k, z), z, sel(gt(k, bc(1.0f)), bc(1.0f), k));
  F8 rst = mul(k, o);
  if (P.egl_is_float) {
    // egl * rst is exact in double, so rounding it to float first and
    // comparing in float picks the same value
    const F8 g = bc((float)P.adm_egl);
    rst = sel(mand(flag, gt(rst, z)), cmin(mul(rst, g), t), rst);
    rst = sel(mand(flag, lt(rst, z)), cmax(mul(rst, g), t), rst);
  } else {
    alignas(32) float rr[8], tt[8];
    alignas(32) float ff[8];
    st(rr, rst);
    st(tt, t);
    st(ff, sel(flag, bc(1.0f), z));
    for (int i = 0; i < 8; i++) {
      if (ff[i] != 0.0f && rr[i] > 0.0f) rr[i] = egl_min(rr[i], P.adm_egl, tt[i]);
      if (ff[i] != 0.0f && rr[i] < 0.0f) rr[i] = egl_max(rr[i], P.adm_egl, tt[i]);
    }
    rst = ld(rr);
  }
  return rst;
}

// band planes of one image at one level
struct Bands {
  const float *a, *v, *h, *d;
};

// One ADM level, region rows [r0, r1) of one frame: adm_decouple_s ->
// adm_csf_s -> adm_cm_s (num h/v/d) and adm_csf_den_scale_s (den h/v/d)
// row sums -> rows[k * hb + i], k = 0..5.
void adm_cm_sub(const Bands& o, const Bands& t, int hb, int wb, int level, int r0, int r1,
                const Prm& P, double* rows) {
  Scratch& S = scratch();
  const int L = adm_border(wb);
  const int Rt = wb - L;
  const int cr0 = std::max(r0 - 1, 0), cr1 = std::min(r1 + 1, hb);
  const int cc0 = std::max(L - 1, 0), cc1 = std::min(Rt + 1, wb);
  const int cw = cc1 - cc0;
  const int ps = cw + 2 + 16;     // padded csf row: [1 + c - cc0]
  const int nrow = cr1 - cr0;
  const int rw = Rt - L;          // region width
  const int ts = rw + 16;
  // per stored row: csf_a h/v/d, flt h/v/d (padded), xr h/v/d (unpadded, from col cc0)
  S.c.assign((size_t)nrow * 9 * ps, 0.0f);
  S.d.resize((size_t)6 * 8 * ts);
  const float rfh = P.rf[level][0], rfd = P.rf[level][1];
  const F8 rf[3] = {bc(rfh), bc(rfh), bc(rfd)};
  const F8 eps = bc(P.adm_eps), cos1 = bc(P.cos1), z = zero();
  alignas(32) float tmp[9][8];
  for (int y = cr0; y < cr1; y++) {
    float* base = &S.c[(size_t)(y - cr0) * 9 * ps];
    const size_t ro = (size_t)y * wb;
    for (int j = cc0; j < cc1; j += 8) {
      const int nv = std::min(8, cc1 - j);
      F8 oh, ov, od, th, tv, td;
      if (nv == 8) {
        oh = ld(o.h + ro + j); ov = ld(o.v + ro + j); od = ld(o.d + ro + j);
        th = ld(t.h + ro + j); tv = ld(t.v + ro + j); td = ld(t.d + ro + j);
      } else {
        float b6[6][8] = {};
        for (int q = 0; q < nv; q++) {
          b6[0][q] = o.h[ro + j + q]; b6[1][q] = o.v[ro + j + q]; b6[2][q] = o.d[ro + j + q];
          b6[3][q] = t.h[ro + j + q]; b6[4][q] = t.v[ro + j + q]; b6[5][q] = t.d[ro + j + q];
        }
        oh = ld(b6[0]); ov = ld(b6[1]); od = ld(b6[2]);
        th = ld(b6[3]); tv = ld(b6[4]); td = ld(b6[5]);
      }
      const F8 kh = divs(th, add(oh, eps), P.rcp);
      const F8 kv = divs(tv, add(ov, eps), P.rcp);
      const F8 kd = divs(td, add(od, eps), P.rcp);
      const F8 ot_dp = add(mul(oh, th), mul(ov, tv));
      const F8 o_mag = add(mul(oh, oh), mul(ov, ov));
      const F8 t_mag = add(mul(th, th), mul(tv, tv));
      const M8 flag = mand(ge(ot_dp, z), ge(mul(ot_dp, ot_dp), mul(mul(cos1, o_mag), t_mag)));
      const F8 rh = restore(kh, oh, th, flag, P);
      const F8 rv = restore(kv, ov, tv, flag, P);
      const F8 rd = restore(kd, od, td, flag, P);
      const F8 ah = mul(rf[0], sub(th, rh));
      const F8 av = mul(rf[1], sub(tv, rv));
      const F8 ad = mul(rf[2], sub(td, rd));
      st(tmp[0], ah); st(tmp[1], av); st(tmp[2], ad);
      st(tmp[3], d_mulc(vabs(ah), kOneBy30));
      st(tmp[4], d_mulc(vabs(av), kOneBy30));
      st(tmp[5], d_mulc(vabs(ad), kOneBy30));
      st(tmp[6], mul(rh, rf[0])); st(tmp[7], mul(rv, rf[1])); st(tmp[8], mul(rd, rf[2]));
      for (int b = 0; b < 9; b++)
        std::memcpy(base + (size_t)b * ps + 1 + (j - cc0), tmp[b], sizeof(float) * (size_t)nv);
    }
    // mirrored neighbour columns (-1 -> 1, wb -> wb - 1) where the region
    // touches the band edge
    for (int b = 0; b < 6; b++) {
      float* r = base + (size_t)b * ps;
      if (cc0 == 0) r[0] = r[2];
      if (cc1 == wb) r[1 + cw] = r[cw];
    }
  }
  float* terms = S.d.data();
  for (int i0 = r0; i0 < r1; i0 += 8) {
    const int nr = std::min(8, r1 - i0);
    for (int k = 0; k < nr; k++) {
      const int i = i0 + k;
      const int yu = (i - 1 < 0 ? 1 : i - 1), yd = (i + 1 >= hb ? hb - 1 : i + 1);
      const float* ru = &S.c[(size_t)(yu - cr0) * 9 * ps];
      const float* rc = &S.c[(size_t)(i - cr0) * 9 * ps];
      const float* rdn = &S.c[(size_t)(yd - cr0) * 9 * ps];
      const size_t ro = (size_t)i * wb;
      for (int j = L; j < Rt; j += 8) {
        const int c = j - cc0;  // padded index of column j-1 is c, of j is c + 1
        F8 thr = zero();
        for (int b = 0; b < 3; b++) {
          const float* fu = ru + (size_t)(3 + b) * ps + c;
          const float* fc = rc + (size_t)(3 + b) * ps + c;
          const float* fd = rdn + (size_t)(3 + b) * ps + c;
          const float* ac = rc + (size_t)b * ps + c;
          F8 sum = zero();
          sum = add(sum, ld(fu));
          sum = add(sum, ld(fu + 1));
          sum = add(sum, ld(fu + 2));
          sum = add(sum, ld(fc));
          sum = d_add_mulc(sum, vabs(ld(ac + 1)), kOneBy15);
          sum = add(sum, ld(fc + 2));
          sum = add(sum, ld(fd));
          sum = add(sum, ld(fd + 1));
          sum = add(sum, ld(fd + 2));
          thr = add(thr, sum);
        }
        float* to = terms + (size_t)k * ts + (j - L);
        for (int b = 0; b < 3; b++) {
          F8 x = sub(vabs(ld(rc + (size_t)(6 + b) * ps + c + 1)), thr);
          x = sel(lt(x, zero()), zero(), x);
          st(to + (size_t)b * 8 * ts, mul(mul(x, x), x));
        }
        // den: |rf * o|^3 (o read straight from the band; past Rt is junk
        // that the sum never reads)
        const F8 dh = vabs(mul(rf[0], ld(o.h + ro + j)));
        const F8 dv = vabs(mul(rf[1], ld(o.v + ro + j)));
        const F8 dd = vabs(mul(rf[2], ld(o.d + ro + j)));
        st(to + (size_t)3 * 8 * ts, mul(mul(dh, dh), dh));
        st(to + (size_t)4 * 8 * ts, mul(mul(dv, dv), dv));
        st(to + (size_t)5 * 8 * ts, mul(mul(dd, dd), dd));
      }
    }
    for (int b = 0; b < 6; b++)
      sum_block(terms + (size_t)b * 8 * ts, ts, nr, rw, P.exact, rows + (size_t)b * hb + i0);
  }
}

// in sub-bands of 16 rows, so the csf rows stay in L2
void adm_cm_rows(const Bands& o, const Bands& t, int hb, int wb, int level, int r0, int r1,
                 const Prm& P, double* rows) {
  for (int sb = r0; sb < r1; sb += 16)
    adm_cm_sub(o, t, hb, wb, level, sb, std::min(sb + 16, r1), P, rows);
}

// --------------------------------------------------------------------------
// workspace: large buffers are reused across calls (fresh pages cost more
// than the work at 1080p)
// --------------------------------------------------------------------------

std::mutex g_ws_mutex;
std::vector<std::unique_ptr<float[]>> g_ws_free;
std::vector<size_t> g_ws_size;

struct Buf {
  std::unique_ptr<float[]> p;
  size_t n = 0;
  float* get(size_t want) {
    if (n < want) {
      {
        std::lock_guard<std::mutex> g(g_ws_mutex);
        for (size_t i = 0; i < g_ws_free.size(); i++) {
          if (g_ws_size[i] >= want) {
            p = std::move(g_ws_free[i]);
            n = g_ws_size[i];
            g_ws_free.erase(g_ws_free.begin() + i);
            g_ws_size.erase(g_ws_size.begin() + i);
            break;
          }
        }
      }
      if (n < want) {
        p.reset(new float[want]);
        n = want;
      }
    }
    return p.get();
  }
  ~Buf() {
    if (!p) return;
    std::lock_guard<std::mutex> g(g_ws_mutex);
    if (g_ws_free.size() < 16) {
      g_ws_free.push_back(std::move(p));
      g_ws_size.push_back(n);
    }
  }
};

}  // namespace vmf
}  // namespace

extern "C" {

// out[i] = powf(x[i], y): the C library's powf, which is what libvmaf pools
// ADM with (glibc's is not correctly rounded, so a rounded double pow differs
// in the last bit now and then).
FA_API int fav_cpu_powf(const float* x, int n, float y, float* out) {
  try {
    if ((!x || !out) && n > 0) return FA_E_ARG;
    for (int i = 0; i < n; i++) out[i] = powf(x[i], y);
    return FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

// Host reciprocal estimate as a table, for the CUDA kernels.  Finds the
// smallest k (<= 23) such that rcpss of an input in [1, 2) depends only on
// its top k mantissa bits, writes the 2^k result bit patterns to `table`
// (room for 2^23 entries is never needed when k is small; the caller passes
// 1 << max_bits entries), and checks the exponent-scaling emulation over a
// sweep of all float inputs.  *bits = k, or -1 (no SSE, or not reproducible).
FA_API int fav_cpu_rcp_table(int max_bits, uint32_t* table, int* bits) {
  if (!table || !bits || max_bits < 1 || max_bits > 23) return FA_E_ARG;
  *bits = -1;
#if FAV_X86
  auto rcp = [](uint32_t u) {
    float x;
    std::memcpy(&x, &u, 4);
    const float r = _mm_cvtss_f32(_mm_rcp_ss(_mm_set_ss(x)));
    uint32_t o;
    std::memcpy(&o, &r, 4);
    return o;
  };
  int k = -1;
  for (int kk = 8; kk <= max_bits && k < 0; kk++) {
    const uint32_t grp = 1u << (23 - kk);
    bool ok = true;
    for (uint32_t m = 0; m < (1u << 23) && ok; m += grp) {
      const uint32_t r0 = rcp(0x3F800000u | m);
      for (uint32_t t = 1; t < grp; t++)
        if (rcp(0x3F800000u | (m + t)) != r0) {
          ok = false;
          break;
        }
    }
    if (ok) k = kk;
  }
  if (k < 0) return FA_OK;
  for (uint32_t q = 0; q < (1u << k); q++) table[q] = rcp(0x3F800000u | (q << (23 - k)));
  // emulation check, the same rules as the CUDA kernels
  for (uint64_t uu = 0; uu < 0x100000000ull; uu += 997) {
    const uint32_t u = (uint32_t)uu;
    const uint32_t s = u & 0x80000000u, E = (u >> 23) & 255u, m = u & 0x7FFFFFu;
    uint32_t want;
    if (E == 0) {
      want = s | 0x7F800000u;
    } else if (E == 255) {
      if (m) continue;  // NaN in, NaN out
      want = s;
    } else {
      const uint32_t r = table[m >> (23 - k)];
      const int er = (int)((r >> 23) & 255u) - ((int)E - 127);
      want = er <= 0 ? s : (s | ((uint32_t)er << 23) | (r & 0x7FFFFFu));
    }
    if (rcp(u) != want) return FA_OK;
  }
  *bits = k;
#else
  (void)table;
#endif
  return FA_OK;
}

// VMAF accumulators of n frames (h x w).  ref / dist: luma planes, dtype
// 0 = uint8, 1 = uint16, 2 = int16, 3 = int32 (code values; units =
// (float)code / in_div - 128), 4 = float32 already in units; frame / row
// strides in elements.  flags: 1 VIF, 2 ADM, 4 motion, 8 exact (float sums
// as libvmaf; else double), 16 divide instead of rcp_s.  params: see
// vmaf.py (_native_params).  Outputs (double): vif (n, 4, 2) num/den sums,
// adm (n, 4, 6) num h/v/d + den h/v/d cube sums, sad (n) row-wise |blur
// difference| sums (frame 0 against prev_blur, or 0 without it); blur_last
// (h x w) the last frame's blurred plane.
FA_API int fav_cpu_vmaf(const void* ref, const void* dist, int dtype, int n, int h, int w,
                        int64_t fstride, int64_t rstride, float in_div, int flags,
                        const float* params, double vif_sigma_nsq, double adm_egl,
                        const float* prev_blur, float* blur_last, double* vif_out,
                        double* adm_out, double* sad_out) {
  try {
    using namespace vmf;
    const bool do_vif = flags & 1, do_adm = flags & 2, do_mot = flags & 4;
    if (!ref || !params) return FA_E_ARG;
    if ((do_vif || do_adm) && !dist) return FA_E_ARG;
    if ((do_vif && !vif_out) || (do_adm && !adm_out) || (do_mot && !sad_out)) return FA_E_ARG;
    if (n <= 0 || h < 16 || w < 16) return FA_E_SHAPE;
    if (dtype < 0 || dtype > 4) return FA_E_DTYPE;
    Prm P;
    {
      int o = 0;
      const int fws[4] = {17, 9, 5, 3};
      for (int s = 0; s < 4; s++) {
        P.vfw[s] = fws[s];
        for (int k = 0; k < fws[s]; k++) P.vf[s][k] = params[o++];
      }
      for (int k = 0; k < 5; k++) P.mf[k] = params[o++];
      for (int k = 0; k < 4; k++) P.lo[k] = params[o++];
      for (int k = 0; k < 4; k++) P.hi[k] = params[o++];
      for (int s = 0; s < 4; s++) {
        P.rf[s][0] = params[o++];
        P.rf[s][1] = params[o++];
      }
      P.cos1 = params[o++];
      P.adm_eps = params[o++];
      P.vif_eps = params[o++];
      P.smi = params[o++];
      P.vif_egl_f = params[o++];
      for (int k = 0; k < 9; k++) P.poly[k] = params[o++];
    }
    P.nsq = vif_sigma_nsq;
    P.adm_egl = adm_egl;
    P.egl_is_float = (double)(float)adm_egl == adm_egl;
    P.exact = (flags & 8) != 0;
    P.rcp = FAV_X86 && !(flags & 16);
  
    Src sr{(const unsigned char*)ref, dtype, fstride, rstride, in_div, h, w};
    Src sd{(const unsigned char*)dist, dtype, fstride, rstride, in_div, h, w};
  
    Pool& pl = pool();
    const int T = std::max(1, pl.threads());
    auto band = [&](int rows) {  // rows per task, a multiple of 8
      int b = (int)(((int64_t)rows * n + 3 * T - 1) / (3 * T));
      b = (b + 7) & ~7;
      return std::max(8, std::min(64, b));
    };
  
    // sizes
    int vh[4], vw[4];
    vh[0] = h;
    vw[0] = w;
    for (int s = 1; s < 4; s++) {
      vh[s] = vh[s - 1] / 2;
      vw[s] = vw[s - 1] / 2;
    }
    int ah[5], aw[5];  // ADM level inputs (0 = frame), ah[l+1] = band size of level l
    ah[0] = h;
    aw[0] = w;
    for (int l = 1; l < 5; l++) {
      ah[l] = (ah[l - 1] + 1) / 2;
      aw[l] = (aw[l - 1] + 1) / 2;
    }
  
    // buffers
    Buf vimg[4], vrows[4], aband[4], arows[4], blur, srows;
    float* vimg_p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t vimg_sz[4] = {0, 0, 0, 0};
    double* vrow_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (do_vif) {
      for (int s = 0; s < 4; s++) {
        if (s > 0) {
          vimg_sz[s] = (size_t)vh[s] * vw[s] + 16;
          vimg_p[s] = vimg[s].get(vimg_sz[s] * 2 * n);
          for (int q = 0; q < 2 * n; q++)
            std::fill(vimg_p[s] + q * vimg_sz[s] + (vimg_sz[s] - 16), vimg_p[s] + (q + 1) * vimg_sz[s],
                      0.0f);
        }
        vrow_p[s] = (double*)vrows[s].get((size_t)n * vh[s] * 2 * 2);
      }
    }
    float* aband_p[4] = {nullptr, nullptr, nullptr, nullptr};
    size_t aband_sz[4] = {0, 0, 0, 0};
    double* arow_p[4] = {nullptr, nullptr, nullptr, nullptr};
    if (do_adm) {
      for (int l = 0; l < 4; l++) {
        aband_sz[l] = (size_t)ah[l + 1] * aw[l + 1] + 16;
        aband_p[l] = aband[l].get(aband_sz[l] * 8 * n);
        for (size_t q = 0; q < (size_t)8 * n; q++)
          std::fill(aband_p[l] + q * aband_sz[l] + (aband_sz[l] - 16),
                    aband_p[l] + (q + 1) * aband_sz[l], 0.0f);
        arow_p[l] = (double*)arows[l].get((size_t)n * 6 * ah[l + 1] * 2);
      }
    }
    const size_t fsz = (size_t)h * w + 16;
    float* blur_p = nullptr;
    double* srow_p = nullptr;
    if (do_mot) {
      blur_p = blur.get(fsz * n);
      srow_p = (double*)srows.get((size_t)n * h * 2);
    }
    auto vim = [&](int s, int f, int img) {  // VIF image of scale s >= 1
      return Img{vimg_p[s] + (size_t)(2 * f + img) * vimg_sz[s], vh[s], vw[s]};
    };
    auto bandp = [&](int l, int f, int img, int b) {  // b: 0 a, 1 v, 2 h, 3 d
      return aband_p[l] + (size_t)((f * 2 + img) * 4 + b) * aband_sz[l];
    };
  
    std::vector<std::function<void()>> tasks;
    auto run = [&]() {
      pl.run((int)tasks.size(), [&](int i) { tasks[i](); });
      tasks.clear();
    };
  
    auto add_vif_stats = [&](int s) {
      const int rows = band(vh[s]);
      for (int f = 0; f < n; f++)
        for (int r0 = 0; r0 < vh[s]; r0 += rows) {
          const int r1 = std::min(vh[s], r0 + rows);
          tasks.push_back([&, s, f, r0, r1]() {
            const Src* a = s == 0 ? &sr : nullptr;
            const Src* b = s == 0 ? &sd : nullptr;
            Img ir{}, id{};
            if (s > 0) {
              ir = vim(s, f, 0);
              id = vim(s, f, 1);
            }
            double* rn = vrow_p[s] + (size_t)f * vh[s] * 2;
            double* rd = rn + vh[s];
            const float* filt = P.vf[s];
            const Img* pr = s ? &ir : nullptr;
            const Img* pd = s ? &id : nullptr;
            switch (P.vfw[s]) {
              case 17: vif_stats<17>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
              case 9: vif_stats<9>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
              case 5: vif_stats<5>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
              default: vif_stats<3>(a, b, pr, pd, f, vh[s], vw[s], r0, r1, filt, P, rn, rd); break;
            }
          });
        }
    };
    auto add_vif_down = [&](int s) {  // scale s -> s + 1, filter of scale s + 1
      const int oh = vh[s + 1];
      const int rows = band(oh);
      for (int f = 0; f < n; f++)
        for (int img = 0; img < 2; img++)
          for (int o0 = 0; o0 < oh; o0 += rows) {
            const int o1 = std::min(oh, o0 + rows);
            tasks.push_back([&, s, f, img, o0, o1]() {
              const Src* src = s == 0 ? (img ? &sd : &sr) : nullptr;
              Img in{};
              if (s > 0) in = vim(s, f, img);
              const Img* pin = s ? &in : nullptr;
              const Img out = vim(s + 1, f, img);
              const float* filt = P.vf[s + 1];
              switch (P.vfw[s + 1]) {
                case 9: vif_down<9>(src, pin, f, vh[s], vw[s], o0, o1, filt, out); break;
                case 5: vif_down<5>(src, pin, f, vh[s], vw[s], o0, o1, filt, out); break;
                default: vif_down<3>(src, pin, f, vh[s], vw[s], o0, o1, filt, out); break;
              }
            });
          }
    };
    auto add_dwt = [&](int l) {
      const int oh = ah[l + 1];
      const int rows = band(oh);
      for (int f = 0; f < n; f++)
        for (int img = 0; img < 2; img++)
          for (int o0 = 0; o0 < oh; o0 += rows) {
            const int o1 = std::min(oh, o0 + rows);
            tasks.push_back([&, l, f, img, o0, o1]() {
              const Src* src = l == 0 ? (img ? &sd : &sr) : nullptr;
              Img in{};
              if (l > 0) in = Img{bandp(l - 1, f, img, 0), ah[l], aw[l]};
              dwt_rows(src, l ? &in : nullptr, f, ah[l], aw[l], o0, o1, P, bandp(l, f, img, 0),
                       bandp(l, f, img, 1), bandp(l, f, img, 2), bandp(l, f, img, 3));
            });
          }
    };
    auto add_cm = [&](int l) {
      const int hb = ah[l + 1], wb = aw[l + 1];
      const int T0 = adm_border(hb);
      const int B0 = hb - T0;
      const int rows = band(B0 - T0);
      for (int f = 0; f < n; f++)
        for (int r0 = T0; r0 < B0; r0 += rows) {
          const int r1 = std::min(B0, r0 + rows);
          tasks.push_back([&, l, f, r0, r1, hb, wb]() {
            const Bands o{bandp(l, f, 0, 0), bandp(l, f, 0, 1), bandp(l, f, 0, 2), bandp(l, f, 0, 3)};
            const Bands t{bandp(l, f, 1, 0), bandp(l, f, 1, 1), bandp(l, f, 1, 2), bandp(l, f, 1, 3)};
            adm_cm_rows(o, t, hb, wb, l, r0, r1, P, arow_p[l] + (size_t)f * 6 * hb);
          });
        }
    };
  
    // stage 1: everything that reads the input
    if (do_vif) {
      add_vif_stats(0);
      add_vif_down(0);
    }
    if (do_adm) add_dwt(0);
    if (do_mot) {
      const int rows = band(h);
      for (int f = 0; f < n; f++)
        for (int i0 = 0; i0 < h; i0 += rows) {
          const int i1 = std::min(h, i0 + rows);
          tasks.push_back([&, f, i0, i1]() { blur_rows(&sr, f, h, w, i0, i1, P.mf, blur_p + f * fsz); });
        }
    }
    run();
    // stage 2
    if (do_vif) {
      add_vif_stats(1);
      add_vif_down(1);
    }
    if (do_adm) {
      add_cm(0);
      add_dwt(1);
    }
    if (do_mot) {
      const int rows = band(h);
      for (int f = 0; f < n; f++) {
        if (f == 0 && !prev_blur) continue;
        for (int i0 = 0; i0 < h; i0 += rows) {
          const int i1 = std::min(h, i0 + rows);
          tasks.push_back([&, f, i0, i1]() {
            const float* a = f ? blur_p + (f - 1) * fsz : prev_blur;
            sad_rows(a, blur_p + f * fsz, w, i0, i1, P.exact, srow_p + (size_t)f * h);
          });
        }
      }
    }
    run();
    // stages 3 and 4
    for (int s = 2; s < 4; s++) {
      if (do_vif) {
        add_vif_stats(s);
        if (s < 3) add_vif_down(s);
      }
      if (do_adm) {
        add_cm(s - 1);
        add_dwt(s);
      }
      run();
    }
    if (do_adm) {
      add_cm(3);
      run();
    }
  
    // the per-frame sums, top to bottom
    for (int f = 0; f < n; f++) {
      if (do_vif)
        for (int s = 0; s < 4; s++) {
          const double* rn = vrow_p[s] + (size_t)f * vh[s] * 2;
          vif_out[(f * 4 + s) * 2 + 0] = sum_rows(rn, vh[s], P.exact);
          vif_out[(f * 4 + s) * 2 + 1] = sum_rows(rn + vh[s], vh[s], P.exact);
        }
      if (do_adm)
        for (int l = 0; l < 4; l++) {
          const int hb = ah[l + 1];
          const int T0 = adm_border(hb);
          const double* rr = arow_p[l] + (size_t)f * 6 * hb;
          for (int k = 0; k < 6; k++)
            adm_out[(f * 4 + l) * 6 + k] = sum_rows(rr + (size_t)k * hb + T0, hb - 2 * T0, P.exact);
        }
      if (do_mot)
        sad_out[f] = (f == 0 && !prev_blur) ? 0.0 : sum_rows(srow_p + (size_t)f * h, h, P.exact);
    }
    if (do_mot && blur_last)
      std::memcpy(blur_last, blur_p + (n - 1) * fsz, sizeof(float) * (size_t)h * w);
    return FA_OK;
  } catch (const std::bad_alloc&) {
    return FA_E_NOMEM;
  } catch (...) {
    return FA_E_INTERNAL;
  }
}

}  // extern "C"
