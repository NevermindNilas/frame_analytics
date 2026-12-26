// frame_analytics -- CUDA kernels for the video-coding metrics: VMAF here, CAMBI in
// fa_video_cambi_cuda.h, XPSNR in fa_video_xpsnr_cuda.h.
//
// A separate library from fa_cuda.cu (fa_video_cuda), loaded by
// frame_analytics/_video_native.py.  Same C-ABI conventions as fa_abi.h.

#include "fa_abi.h"
#include "fa_video_cambi_cuda.h"
#include "fa_video_vmaf_cuda.h"
#include "fa_video_xpsnr_cuda.h"

#include <cuda_runtime.h>
#include <stdint.h>

#define FAV_ABI_VERSION 4

extern "C" {

FA_API int fav_cuda_abi_version(void) { return FAV_ABI_VERSION; }

FA_API const char* fav_cuda_error_string(int code) {
  return cudaGetErrorString((cudaError_t)(code < 0 ? -code : code));
}

}  // extern "C"
