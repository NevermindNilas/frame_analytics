// The CPU image-metric library's shared state: its ABI version and the task
// pool, borrowed from fa_cpu so the process keeps a single one.

#include "iqa_cpu.h"

namespace fa {
namespace iqa {
pool_run_fn g_pool_run = nullptr;
std::atomic<int> g_threads{1};
}  // namespace iqa
}  // namespace fa

extern "C" {

FA_API int fa_iqa_cpu_abi_version(void) { return FA_IQA_ABI_VERSION; }

// pool_run: fa_cpu_pool_run of the loaded fa_cpu library; threads: its size.
// Called again when the size changes.
FA_API int fa_iqa_cpu_init(void* pool_run, int threads) {
  fa::iqa::g_pool_run = reinterpret_cast<fa::iqa::pool_run_fn>(pool_run);
  fa::iqa::g_threads.store(threads, std::memory_order_relaxed);
  return FA_OK;
}

}  // extern "C"
