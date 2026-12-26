// The CUDA image-metric library's housekeeping entry points.

#include "iqa_cuda.h"

extern "C" {

FA_API int fa_iqa_cuda_abi_version(void) { return FA_IQA_ABI_VERSION; }

FA_API const char* fa_iqa_cuda_error_string(int code) {
  return cudaGetErrorString(static_cast<cudaError_t>(code < 0 ? -code : code));
}

}  // extern "C"
