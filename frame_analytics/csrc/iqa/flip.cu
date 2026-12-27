// FLIP on CUDA: the strip engine of colour_sep_cuda.h with FLIP's filters and
// epilogue.
//
// The filters are linear and the Gaussians have unit mass, so the affine parts
// of YCxCz cancel against the way back to RGB: the planes filtered are
// y, x - y and y - z (white-normalised XYZ), and the achromatic plane also
// feeds the edge and point detectors unchanged.

#include "colour_sep_cuda.h"

namespace fa {
namespace iqa {
namespace {

template <int R_, int RN, int RF, int BW_, int S_, int NT_, int PX_>
struct Flip {
  static constexpr int R = R_, BW = BW_, S = S_, NT = NT_, PX = PX_;
  static constexpr bool REFLECT = false;
  // row filters: A, RG, the two Gaussians of BY, then on y the edge and point
  // derivatives and their Gaussian
  static constexpr int NC = 7, NF = 8, NOUT = 7;
  FA_HDC int src(int c) { return c == 1 ? 1 : c == 2 || c == 3 ? 2 : 0; }
  FA_HDC int rad(int c) { return c < 2 ? RN : c < 4 ? R_ : RF; }
  FA_HDC sep::Kind kind(int c) { return c == 4 ? sep::ODD : c == 5 ? sep::LEVEL : sep::EVEN; }
  // column filters: outputs A, RG, BY, edge x, point x, edge y, point y
  FA_HDC int vsrc(int f) { return f < 7 ? f : 6; }
  FA_HDC int out(int f) { return f < 3 ? f : f - 1; }
  FA_HDC sep::Kind vkind(int f) { return f == 6 ? sep::ODD : f == 7 ? sep::LEVEL : sep::EVEN; }
  FA_HDC bool first(int f) { return f != 3; }

  struct Par {
    float h[NC][R_ + 1], v[NF][R_ + 1];
    float gain, eps;
    float lo, hi, knee, bias;     // the remap: lo * p below the knee, hi * p + bias above
  };

  static __device__ __forceinline__ void front(float r, float g, float b, const Par& p, float* o) {
    if (p.gain != 1.0f) {
      r = fminf(r * p.gain, static_cast<float>(LIN_SCALE));
      g = fminf(g * p.gain, static_cast<float>(LIN_SCALE));
      b = fminf(b * p.gain, static_cast<float>(LIN_SCALE));
    }
    o[0] = fmaf(0.1869961086464462f, r,
                fmaf(0.6289429719628747f, g, 0.06347638079280919f * b));
    o[1] = fmaf(0.19457819566465345f, r,
                fmaf(-0.298069620272465f, g, 0.10349140326991878f * b));
    o[2] = fmaf(0.17138435313411737f, r,
                fmaf(0.5326772049137579f, g, -0.7040615645452647f * b));
  }

  struct Side { float fy, a, b, edge, point; };

  static __device__ __forceinline__ float f(float t) {
    return t > 0.008856451679035631f ? q_cbrt(t)
                                     : fmaf(t, 7.787037037037037f, 0.13793103448275862f);
  }

  // filtered planes of one image -> Hunt-adjusted Lab (L* as fy) and features
  static __device__ __forceinline__ Side side(float y, float cx, float cz, float ex, float px, float ey,
                                              float py) {
    const float r = __saturatef(fmaf(0.9999999986768993f, y,
                         fmaf(3.080341987058016f, cx, 0.5429430188923317f * cz)));
    const float g = __saturatef(fmaf(1.0000000003739613f, y,
                         fmaf(-0.9211783957995505f, cx, -0.045248412478336185f * cz)));
    const float b = __saturatef(fmaf(1.0000000001924227f, y,
                         fmaf(0.052881292854557095f, cx, -1.1511299134617756f * cz)));
    const float fx = f(fmaf(0.43389537830358577f, r,
                          fmaf(0.3762423634932106f, g, 0.18986223393948112f * b)));
    const float fy = f(fmaf(0.21263682167732384f, r,
                          fmaf(0.7151829818412507f, g, 0.07218019648142547f * b)));
    const float fz = f(fmaf(0.01775242328289024f, r,
                          fmaf(0.10946562947123055f, g, 0.872781954634184f * b)));
    const float L = fmaf(116.0f, fy, -16.0f);
    // __fmul_rn: a product contracted into the difference of the two images
    // would leave a residue for equal ones
    return {fy, __fmul_rn(5.0f * L, fx - fy), __fmul_rn(2.0f * L, fy - fz),
            q_sqrt(fmaf(ex, ex, ey * ey)), q_sqrt(fmaf(px, px, py * py))};
  }

  static __device__ __forceinline__ float error(const float2 (&o)[NOUT], const Par& p) {
    const Side s = side(o[0].x, o[1].x, o[2].x, o[3].x, o[4].x, o[5].x, o[6].x);
    const Side t = side(o[0].y, o[1].y, o[2].y, o[3].y, o[4].y, o[5].y, o[6].y);
    const float da = s.a - t.a, db = s.b - t.b;
    const float hyab = fmaf(fabsf(s.fy - t.fy), 116.0f, q_sqrt(fmaxf(fmaf(da, da, db * db), p.eps)));
    const float pw = q_ex2(0.7f * q_lg2(hyab));          // 0 for 0
    const float dc = pw < p.knee ? p.lo * pw : fmaf(p.hi, pw, p.bias);
    const float df = fmaxf(fmaxf(fabsf(s.edge - t.edge), fabsf(s.point - t.point)), p.eps);
    const float ex = 1.0f - q_sqrt(0.7071067811865476f * df);
    return dc > 0.0f ? __saturatef(q_ex2(ex * q_lg2(dc))) : 0.0f;
  }
};

// by pixels per degree: up to 71 (the default is 67), up to 148
typedef Flip<10, 6, 9, 32, 32, 256, 4> Flip71;
typedef Flip<20, 15, 19, 32, 16, 256, 2> Flip148;

template <class M>
int launch(const sep::Input& in, double gain, double eps, double cmax, double pc, double pt, int R,
           const double* taps, double inv_range, double* out, void* work, int64_t* work_bytes,
           cudaStream_t st) {
  static thread_local typename M::Par p;
  if (work) {
    memset(&p, 0, sizeof p);
    for (int c = 0; c < M::NC + M::NF; ++c)
      for (int j = 0; j <= min(R, M::R); ++j)
        (c < M::NC ? p.h[c] : p.v[c - M::NC])[j] = static_cast<float>(taps[c * (R + 1) + j]);
    const double knee = pc * cmax, hi = (1.0 - pt) / (cmax - knee);
    p.gain = (float)gain;
    p.eps = (float)eps;
    p.lo = (float)(pt / knee);
    p.hi = (float)hi;
    p.knee = (float)knee;
    p.bias = (float)(pt - knee * hi);
  }
  return sep::run<M>(in, p, inv_range, out, work, work_bytes, st);
}

}  // namespace
}  // namespace iqa
}  // namespace fa

extern "C" {

// taps: 7 row then 8 column filters, each its R + 1 taps from the centre out
// (host doubles, zero-extended); rn, rf: radii that hold the narrow (A, RG)
// and the feature filters. out: N per-image means, then their mean.
// work == null: only report its size.
FA_API int fa_iqa_cuda_flip(const void* x, const void* y, int dtype, int N, int H, int W,
                            int64_t sn, int64_t sc, int64_t sh, double inv_range, double gain,
                            double eps, double cmax, double pc, double pt, int R, int rn, int rf,
                            const double* taps, double* out, void* work, int64_t* work_bytes,
                            int device, void* stream) {
  using namespace fa::iqa;
  if (N < 1 || H < 1 || W < 1 || N > 65535) return FA_E_SHAPE;
  if (dtype < FA_U8 || dtype > FA_F32) return FA_E_DTYPE;
  if (!taps) return FA_E_ARG;
  FA_DEVICE_SCOPE(device);
  const cudaStream_t st = static_cast<cudaStream_t>(stream);
  const Shape s{N, 3, H, W, sn, sc, sh};
  const sep::Input in{x, y, dtype, (float)inv_range, s, sep::aligned_quads(x, y, dtype, s), R};
  if (R <= 10 && rn <= 6 && rf <= 9)
    return launch<Flip71>(in, gain, eps, cmax, pc, pt, R, taps, inv_range, out, work, work_bytes, st);
  if (R <= 20 && rn <= 15 && rf <= 19)
    return launch<Flip148>(in, gain, eps, cmax, pc, pt, R, taps, inv_range, out, work, work_bytes, st);
  return FA_E_SHAPE;   // wider than any configuration
}

}  // extern "C"
