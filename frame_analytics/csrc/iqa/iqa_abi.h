// frame_analytics -- image-metric kernels: shared ABI bits.
//
// Same conventions as ../fa_abi.h: int status (FA_OK, positive library codes,
// negated CUDA errors), caller-owned buffers, no libtorch, no Python. One
// translation unit per metric (<metric>.cpp / <metric>.cu); the prototypes
// live next to the Python that calls them, in frame_analytics/<metric>.py.
//
// CUDA entry points end in `int device, void* stream`, allocate nothing and
// never synchronise: every buffer comes from torch's allocator, which keeps
// them legal inside a CUDA graph capture.

#ifndef FRAME_ANALYTICS_IQA_ABI_H
#define FRAME_ANALYTICS_IQA_ABI_H

#include "../fa_abi.h"

#define FA_IQA_ABI_VERSION 1

#endif
