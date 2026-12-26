// frame_analytics -- stable C ABI.
//
// Nothing in this header mentions libtorch, pybind11 or Python.  That is the
// entire point of it: a shared library built against this boundary links only
// against the C runtime (and, for the CUDA half, a statically linked cudart
// that dlopens the driver), so one binary per platform is valid for every
// Python version and every torch version.  A torch C++ extension is ABI-locked
// to the exact {python} x {torch} x {CUDA} build it was compiled against, and a
// wheel filename has no field in which to encode that -- which is why the
// extension route cannot be shipped on PyPI at all.
//
// Conventions
// -----------
//   * every entry point returns an int status; FA_OK means success
//   * negative values are CUDA runtime errors, negated (see
//     fa_cuda_error_string)
//   * the caller owns every buffer.  Outputs are allocated on the Python side
//     (through torch, so they come from the caching allocator and remain legal
//     inside a CUDA graph capture) and passed in as raw pointers
//   * shapes travel as ints, dtypes as an int code, streams as an opaque handle
//   * nothing here allocates device memory, and nothing synchronises

#ifndef FRAME_ANALYTICS_ABI_H
#define FRAME_ANALYTICS_ABI_H

#include <stdint.h>

#if defined(_WIN32)
#define FA_API __declspec(dllexport)
#else
#define FA_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Bumped whenever a signature in this header changes meaning.  The loader
// checks it after dlopen/LoadLibrary, so a stale prebuilt binary sitting next
// to newer Python sources is rejected loudly instead of corrupting results.
#define FA_ABI_VERSION 5

// dtype codes -- mirrors frame_analytics.backend._DTYPE_CODE
#define FA_U8    0
#define FA_F16   1
#define FA_BF16  2
#define FA_F32   3
#define FA_F64   4

// pixel-loss selector -- mirrors functional._OP_*
#define FA_OP_MSE    0
#define FA_OP_L1     1
#define FA_OP_CHARB  2   /* param = eps^2   */
#define FA_OP_HUBER  3   /* param = delta   */

// status codes.  Negative returns are -(cudaError_t).
#define FA_OK          0
#define FA_E_DTYPE     1
#define FA_E_SHAPE     2
#define FA_E_WINDOW    3
#define FA_E_OP        4
#define FA_E_ARG       5
#define FA_E_INTERNAL  6
#define FA_E_NOCUDA    7
#define FA_E_NOMEM     8   /* host allocation failed */

// "not an MSE reduction, skip the dB conversion"
#define FA_PSNR_NONE (-1.0e300)

// Largest supported Gaussian window (the kernels are instantiated for odd
// widths 3..11).
#define FA_MAX_WIN 11

// ------------------------------------------------------------------------- //
// CPU
// ------------------------------------------------------------------------- //

FA_API int fa_cpu_abi_version(void);

// Does *this* binary's host CPU support AVX2?  Always compiled into the
// baseline library, which is safe to load anywhere; the loader uses the answer
// to decide whether the AVX2 sibling may be used instead.
FA_API int fa_cpu_has_avx2(void);

// The task pool is created on first use.  Call this before then (the loader
// does, with torch.get_num_threads()); afterwards it is a no-op.  Returns the
// pool size actually in effect, counting the calling thread.
FA_API int fa_cpu_set_num_threads(int n);
FA_API int fa_cpu_num_threads(void);

// Runs fn(ctx, 0..ntasks-1) on this library's pool, the calling thread
// included. The fa_iqa_cpu library is handed this pointer at load time, so the
// process has one pool however many kernel libraries it loads. (ABI 4)
typedef void (*fa_task_fn)(void* ctx, int64_t i);
FA_API int fa_cpu_pool_run(int64_t ntasks, fa_task_fn fn, void* ctx);

// out: n_images doubles when per_image, otherwise exactly one.
FA_API int fa_cpu_pixel_reduce(const void* a, const void* b, int dtype,
                               int64_t n_images, int64_t n_per_image,
                               int op, double param, double psnr_bias,
                               int per_image, double* out);

// out_per_plane: N*C doubles, the *sum* of each plane's SSIM map (not divided).
// map_out: optional, [N, C, H-K+1, W-K+1] float32.
FA_API int fa_cpu_ssim(const void* x, const void* y, int dtype,
                       int N, int C, int H, int W,
                       const float* win, int K,
                       double shift, double C1, double C2,
                       float* map_out, double* out_per_plane);

// out_ssim / out_cs: N*C doubles each, already divided by the map area.
FA_API int fa_cpu_ssim_cs(const void* x, const void* y, int dtype,
                          int N, int C, int H, int W,
                          const float* win, int K,
                          double shift, double C1, double C2,
                          double* out_ssim, double* out_cs);

// MS-SSIM, whole pyramid: pooling, per-scale (ssim, cs) and the weighted
// product. weights: n_scales host doubles. out_per_image: N doubles, out_total:
// one; either may be null. (ABI 2)
FA_API int fa_cpu_ms_ssim(const void* x, const void* y, int dtype,
                          int N, int C, int H, int W,
                          const float* win, int K,
                          double shift, double C1, double C2,
                          int n_scales, const double* weights,
                          double* out_per_image, double* out_total);

// out_mean / out_std: N doubles each.
FA_API int fa_cpu_gmsd(const void* x, const void* y, int dtype,
                       int N, int C, int H, int W,
                       double Tc, double eps, int downsample,
                       double* out_mean, double* out_std);

// As fa_cuda_luma_pair, on the host (ABI 3).
FA_API int fa_cpu_luma_pair(const void* x, const void* y, int dtype,
                            int N, int Hc, int Wc,
                            int64_t sN, int64_t sC, int64_t sH,
                            double cr, double cg, double cb, double off,
                            int out_dtype, void* out_x, void* out_y);

// ------------------------------------------------------------------------- //
// CUDA
//
// Every entry point takes the device ordinal and an opaque stream handle
// (cast a torch.cuda.Stream's cuda_stream to void*).  Passing the device
// explicitly rather than relying on the ambient current device is what
// replaces at::cuda::CUDAGuard.
//
// The *_workspace queries exist because the block counts these kernels use are
// a property of the kernel, not of the shapes alone -- but the scratch buffer
// has to come from torch's allocator to stay capture-safe, so Python has to be
// told how big it is.
// ------------------------------------------------------------------------- //

FA_API int fa_cuda_abi_version(void);
FA_API const char* fa_cuda_error_string(int code);
FA_API int fa_cuda_device_count(int* out_count);

FA_API int fa_cuda_pixel_workspace(int64_t n_images, int64_t n_per_image,
                                   int device, int* out_bpi);

// partial: [n_images, bpi] float64 scratch.
// out_psnr_* may be null when psnr_bias == FA_PSNR_NONE.
FA_API int fa_cuda_pixel_reduce(const void* a, const void* b, int dtype,
                                int64_t n_images, int64_t n_per_image,
                                int op, double param, double psnr_bias,
                                double* partial, int bpi,
                                double* out_per_image, double* out_total,
                                double* out_psnr_per_image,
                                double* out_psnr_total,
                                int device, void* stream);

// Gradient of a pixel-loss reduction (ABI 2): d/da = g * f'(a - b) / count,
// d/db = -d/da, written in the inputs' dtype. g is one float64 (per_image ==
// 0) or n_images of them, on the device. da / db may each be null.
FA_API int fa_cuda_pixel_backward(const void* a, const void* b, int dtype,
                                  int64_t n_images, int64_t n_per_image,
                                  int op, double param, const double* g,
                                  int per_image, void* da, void* db,
                                  int device, void* stream);

// The most strips the forward kernels cut a plane into.
FA_API int fa_cuda_ssim_workspace(int H, int W, int K, int* out_bpp);

// partial: [N*C, bpp] float64.  out_per_image: N.  out_total: 1.
// win: K floats on the *host* (ABI 5), here and in the two forward entry
// points below; the backward ones read theirs on the device.
FA_API int fa_cuda_ssim(const void* x, const void* y, int dtype,
                        int N, int C, int H, int W,
                        const float* win, int K,
                        double shift, double C1, double C2,
                        float* map_out,
                        double* partial, int bpp,
                        double* out_per_image, double* out_total,
                        int device, void* stream);

// out_s / out_cs: N*C doubles each, per-plane means.
FA_API int fa_cuda_ssim_cs(const void* x, const void* y, int dtype,
                           int N, int C, int H, int W,
                           const float* win, int K,
                           double shift, double C1, double C2,
                           double* partial, double* partial_cs, int bpp,
                           double* out_s, double* out_cs,
                           int device, void* stream);

// aux: (dy ? 4 : 3) * N*C * (H-K+1) * (W-K+1) floats of scratch.
// Exactly one of dL_dmap (a full map) and grad_scalar (a 1-element *device*
// tensor) must be non-null; the scalar form is what keeps a training step free
// of device->host syncs. dtype (ABI 3): FA_F16, FA_BF16 or FA_F32; x, y, dx
// and dy are all of that dtype.
FA_API int fa_cuda_ssim_backward(const void* x, const void* y, int dtype,
                                 const float* dL_dmap,
                                 const float* grad_scalar,
                                 const float* win, int K,
                                 int N, int C, int H, int W,
                                 double shift, double C1, double C2,
                                 float* aux, void* dx, void* dy,
                                 int device, void* stream);

// gs / gcs: N*C floats each, on the device. dtype as fa_cuda_ssim_backward.
FA_API int fa_cuda_ssim_cs_backward(const void* x, const void* y, int dtype,
                                    const float* gs, const float* gcs,
                                    const float* win, int K,
                                    int N, int C, int H, int W,
                                    double shift, double C1, double C2,
                                    float* aux, void* dx, void* dy,
                                    const float* up_dx, const float* up_dy,
                                    int device, void* stream);
// up_dx / up_dy (ABI 3, may be null): float32 [N*C][H/2][W/2] gradients of the
// next-coarser MS-SSIM level; each pixel of dx / dy additionally receives a
// quarter of its 2x2 parent's, i.e. avg_pool2d's adjoint is folded in.

// 2x2 floor-mode mean of an (x, y) pair of [planes][H][W] planes, into
// float32 [planes][H/2][W/2] (ABI 3) -- the pyramid step of MS-SSIM, in the
// order ATen's avg_pool2d sums, so bit-identical to it.
FA_API int fa_cuda_pool2_pair(const void* x, const void* y, int dtype,
                              int planes, int H, int W, float* out_x,
                              float* out_y, int device, void* stream);

// Zero-padded 'same' separable blur of `planes` independent float32 HxW
// planes with the K taps in `taps` (device floats), horizontal then vertical
// (ABI 3). Only K == 11 is instantiated: SSIMULACRA 2's recursive Gaussian.
FA_API int fa_cuda_blur_same(const float* src, float* dst, int planes, int H,
                             int W, const float* taps, int K, int device,
                             void* stream);

// MS-SSIM, whole pyramid (ABI 2; reworked in 5). `pyr` holds the pooled levels:
// *out_pyr_elems elements, float32, or uint16 for FA_U8 input (it may be null
// when that is 0). At most 5 scales for FA_U8, 16 otherwise. `partial` is
// [C_planes, max_bpp] doubles; partial_cs is unused and may be null. s_all /
// cs_all are [n_scales, N*C] doubles of scratch. win: host floats. weights:
// n_scales *device* doubles. out_per_image (N) and out_total (1) may each be
// null.
FA_API int fa_cuda_ms_ssim_workspace(int H, int W, int K, int C_planes,
                                     int n_scales, int64_t* out_pyr_elems,
                                     int* out_max_bpp);
FA_API int fa_cuda_ms_ssim(const void* x, const void* y, int dtype,
                           int N, int C, int H, int W,
                           const float* win, int K,
                           double shift, double C1, double C2,
                           int n_scales, const double* weights,
                           float* pyr, double* partial, double* partial_cs,
                           int max_bpp, double* s_all, double* cs_all,
                           double* out_per_image, double* out_total,
                           int device, void* stream);

FA_API int fa_cuda_gmsd_workspace(int H, int W, int downsample, int* out_bpp);

// d(per-image mean of the GMS map)/d(x, y); FA_F16 / FA_BF16 / FA_F32 input,
// gradients in the same dtype (ABI 3). g: N float64 upstream gradients on the
// device. dx / dy may each be null (not both); every element of a non-null one
// is written.
FA_API int fa_cuda_gms_backward(const void* x, const void* y, int dtype,
                                const double* g, int N, int C, int H, int W,
                                double Tc, double eps, int downsample,
                                void* dx, void* dy, int device, void* stream);

// RGB -> luma of both frames in one pass (ABI 3). x / y point at channel 0 of
// an [N, 3, Hc, Wc] view with element strides (sN, sC, sH, 1) -- typically a
// border crop of a larger frame, so not contiguous. Writes contiguous
// [N, Hc, Wc] planes of out_dtype (FA_F32 or FA_F64):
// ((cr*R + cg*G) + cb*B) + off, every step rounded in out_dtype.
FA_API int fa_cuda_luma_pair(const void* x, const void* y, int dtype,
                             int N, int Hc, int Wc,
                             int64_t sN, int64_t sC, int64_t sH,
                             double cr, double cg, double cb, double off,
                             int out_dtype, void* out_x, void* out_y,
                             int device, void* stream);

// fa_cuda_pixel_reduce over the float32 luma of the same strided view, without
// materialising it (ABI 3): luma as fa_cuda_luma_pair, then op / param /
// psnr_bias / sinks as fa_cuda_pixel_reduce, with n_per_image = Hc*Wc and
// bpi from fa_cuda_pixel_workspace(N, Hc*Wc).
FA_API int fa_cuda_luma_pixel_reduce(const void* x, const void* y, int dtype,
                                     int N, int Hc, int Wc,
                                     int64_t sN, int64_t sC, int64_t sH,
                                     double cr, double cg, double cb, double off,
                                     int op, double param, double psnr_bias,
                                     double* partial, int bpi,
                                     double* out_per_image, double* out_total,
                                     double* out_psnr_per_image,
                                     double* out_psnr_total,
                                     int device, void* stream);

// psum / psumsq: [N*C, bpp] float64 each.  out_mean / out_std: N each.
FA_API int fa_cuda_gmsd(const void* x, const void* y, int dtype,
                        int N, int C, int H, int W,
                        double Tc, double eps, int downsample,
                        double* psum, double* psumsq, int bpp,
                        double* out_mean, double* out_std,
                        int device, void* stream);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // FRAME_ANALYTICS_ABI_H
