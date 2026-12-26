// frame_analytics -- CPU kernels for the video-coding metrics (CAMBI, XPSNR, VMAF).
//
// A separate library from fa_cpu.cpp (fa_video_cpu), loaded by
// frame_analytics/_video_native.py.  Same C-ABI conventions as fa_abi.h: int
// status, caller-owned buffers.  Built WITHOUT -ffast-math: every float
// operation must round exactly as libvmaf's does.
//
// CAMBI (libvmaf src/feature/cambi.c): fa_video_cambi_cpu.h.
//
// XPSNR (FFmpeg libavfilter/vf_xpsnr.c): fa_video_xpsnr_cpu.h.
//
// VMAF (libvmaf 3.2 float_vif / float_adm / float_motion): fa_video_vmaf_cpu.h.

#include "fa_abi.h"

#include "fa_video_cambi_cpu.h"
#include "fa_video_pool.h"
#include "fa_video_vmaf_cpu.h"
#include "fa_video_xpsnr_cpu.h"

#define FAV_ABI_VERSION 4

extern "C" {

FA_API int fav_cpu_abi_version(void) { return FAV_ABI_VERSION; }

FA_API int fav_cpu_set_num_threads(int n) {
  fav::pool().set_threads(n);
  return FA_OK;
}

}  // extern "C"
