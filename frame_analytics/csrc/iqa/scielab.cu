// S-CIELAB on CUDA: the strip engine of colour_sep_cuda.h with the CSF's seven
// Gaussians and a CIE76 epilogue.

#include "colour_sep_cuda.h"

namespace fa {
namespace iqa {
namespace {

template <int R_, int R0, int R3, int R5, int BW_, int S_, int NT_, int PX_>
struct Scielab {
  static constexpr int R = R_, BW = BW_, S = S_, NT = NT_, PX = PX_;
  static constexpr bool REFLECT = true;
  // three Gaussians on the achromatic plane, two each on RG and BY; the first
  // of each plane is narrow, the others reach the full radius
  static constexpr int NC = 7, NF = 7, NOUT = 3;
  FA_HDC int src(int c) { return c < 3 ? 0 : c < 5 ? 1 : 2; }
  FA_HDC int rad(int c) { return c == 0 ? R0 : c == 3 ? R3 : c == 5 ? R5 : R_; }
  FA_HDC sep::Kind kind(int) { return sep::EVEN; }
  FA_HDC int vsrc(int f) { return f; }
  FA_HDC int out(int f) { return src(f); }
  FA_HDC sep::Kind vkind(int) { return sep::EVEN; }
  FA_HDC bool first(int f) { return f == 0 || f == 3 || f == 5; }

  struct Par { float h[NC][R_ + 1], v[NF][R_ + 1]; };

  static __device__ __forceinline__ void front(float r, float g, float b, const Par&, float* o) {
    o[0] = fmaf(23.425071285127462f, r,
                fmaf(53.04469588888001f, g, 0.09969009971800666f * b));
    o[1] = fmaf(-10.724878094585648f, r,
                fmaf(4.923159170872798f, g, 1.1667062784998605f * b));
    o[2] = fmaf(-7.063609620653893f, r,
                fmaf(-29.15042689356271f, g, 39.50688054803167f * b));
  }

  struct Side { float L, a, b; };

  static __device__ __forceinline__ float f(float t) {
    return t > 0.008856f ? q_cbrt(t) : fmaf(t, 7.787f, 16.0f / 116.0f);
  }

  static __device__ __forceinline__ Side side(float o0, float o1, float o2) {
    const float tx = fmaxf(fmaf(0.010306114260343275f, o0,
                          fmaf(-0.016146404011219792f, o1, 0.0046775133435494375f * o2)), 0.0f);
    const float ty = fmaxf(fmaf(0.011889779067423238f, o0,
                          fmaf(0.007643549575179939f, o1, 0.0013512574791125836f * o2)), 0.0f);
    const float tz = fmaxf(fmaf(0.011313678489389504f, o0,
                          fmaf(0.010682946911863075f, o1, 0.019088974915511175f * o2)), 0.0f);
    const float fx = f(tx), fy = f(ty), fz = f(tz);
    // __fmul_rn: a product contracted into the difference of the two images
    // would leave a residue for equal ones
    return {ty > 0.008856f ? __fmul_rn(116.0f, fy) : __fmaf_rn(903.3f, ty, 16.0f),
            __fmul_rn(500.0f, fx - fy), __fmul_rn(200.0f, fy - fz)};
  }

  static __device__ __forceinline__ float error(const float2 (&o)[NOUT], const Par&) {
    const Side s = side(o[0].x, o[1].x, o[2].x), t = side(o[0].y, o[1].y, o[2].y);
    const float dL = s.L - t.L, da = s.a - t.a, db = s.b - t.b;
    return q_sqrt(fmaf(dL, dL, fmaf(da, da, db * db)));
  }
};

// by pixels per degree: up to 30 (the default), 47, 66
typedef Scielab<14, 2, 3, 5, 32, 32, 256, 4> Scielab30;
typedef Scielab<22, 4, 6, 9, 32, 16, 256, 4> Scielab47;
typedef Scielab<32, 6, 9, 13, 16, 24, 192, 2> Scielab66;

template <class M>
int launch(const sep::Input& in, int R, const double* taps, double inv_range, double* out, void* work,
           int64_t* work_bytes, cudaStream_t st) {
  static thread_local typename M::Par p;
  if (work) {
    memset(&p, 0, sizeof p);
    for (int c = 0; c < M::NC + M::NF; ++c)
      for (int j = 0; j <= min(R, M::R); ++j)
        (c < M::NC ? p.h[c] : p.v[c - M::NC])[j] = static_cast<float>(taps[c * (R + 1) + j]);
  }
  return sep::run<M>(in, p, inv_range, out, work, work_bytes, st);
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: 7 row then 7 column filters (these times their weight), each its R + 1
// taps from the centre out (host doubles, zero-extended); r0, r3, r5: radii of
// the narrow filter of each plane. out: N per-image means, then their mean.
// work == null: only report its size.
FA_API int fa_iqa_cuda_scielab(const void* x, const void* y, int dtype, int N, int H, int W,
                               int64_t sn, int64_t sc, int64_t sh, double inv_range, int R, int r0,
                               int r3, int r5, const double* taps, double* out, void* work,
                               int64_t* work_bytes, int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || H < 1 || W < 1 || N > 65535) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  if (!taps) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const Shape s{N, 3, H, W, sn, sc, sh};
  const sep::Input in{x, y, dtype, (float)inv_range, s, sep::aligned_quads(x, y, dtype, s), R};
  if (R <= 14 && r0 <= 2 && r3 <= 3 && r5 <= 5)
    return launch<Scielab30>(in, R, taps, inv_range, out, work, work_bytes, st);
  if (R <= 22 && r0 <= 4 && r3 <= 6 && r5 <= 9)
    return launch<Scielab47>(in, R, taps, inv_range, out, work, work_bytes, st);
  if (R <= 32 && r0 <= 6 && r3 <= 9 && r5 <= 13)
    return launch<Scielab66>(in, R, taps, inv_range, out, work, work_bytes, st);
  return FA_E_SHAPE;   // wider than any configuration
}

}  // extern "C"
