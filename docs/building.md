# Installing and building

```bash
pip install frame-analytics
```

Needs torch ≥ 2.0 and numpy — and nothing else. Only numpy is installed
automatically: torch is left alone on purpose, so pip never swaps an existing
CUDA build for the CPU-only PyPI wheel. If torch is missing, `import
frame_analytics` says so and points at
[pytorch.org](https://pytorch.org/get-started/locally/); if the PyPI wheel is
what you want, `pip install frame-analytics[torch]` pulls it explicitly.

No `torchvision`, and nothing is fetched at first call: the LPIPS weights are
inside the wheel. It is 64 MiB (0.10: 9.7), of which about 9 is those weights
and the rest the kernels, most of it the CUDA image library, built for five GPU
generations. Installed it takes about 150 MiB.

The kernels arrive **precompiled**, one wheel per platform and no version
matrix — the same wheel works on every Python and every torch build.

That is not the usual arrangement, because the usual arrangement cannot be
published. A torch C++ extension is ABI-locked to the exact {python} × {torch} ×
{CUDA} it was compiled against, and a wheel filename has nowhere to record
"torch 2.6": pip would match on Python and platform alone and hand you an
`undefined symbol` ImportError. So the kernels sit behind a plain C ABI instead
— raw pointers, an int dtype code, a stream handle, int return codes — and the
binaries link neither libtorch nor libpython. On Windows they import exactly one
library, `KERNEL32.dll`; on Linux, glibc. An NVIDIA driver at runtime is the
only external requirement, and only for the CUDA half.

Install on a platform with no wheel and the sources — which ship too — compile
on first call (about a minute for the CUDA image library, less for the others;
cached thereafter). No compiler at all and every native
kernel still has a portable PyTorch fallback returning the same numbers.
`fa.backend_status()` reports which tier is live and where its binary came from;
`FA_NATIVE=0` in the environment turns the kernels off, and `backend_hint="torch"` /
`"native"` forces either on the metrics that take it (see [API](api.md#signatures)).
On Windows the MSVC build environment is located automatically.

To compile from source at install time instead:

```bash
FA_BUILD_EXT=1 FA_CUDA_ARCHS="8.6 9.0+PTX" pip install frame-analytics
```

From a checkout:

```bash
pip install -e .
python tests/validate.py           # accuracy gate
python bench/bench.py              # speed + accuracy tables
python bench/bench_versus.py cuda  # PSNR, L1, SSIM, MS-SSIM, GMSD vs other libraries
python bench/perf10x.py --metrics all --device cpu  # every metric: ms, memory, first call
python bench/check10x.py --metrics all --device cpu  # native kernels against float64
python bench/bench_training.py     # MS-SSIM / GMSD / pixel losses
python bench/bench_memory.py       # peak memory, forward and loss step
python bench/bench_fused_ssim.py   # head-to-head vs fused-ssim
python bench/bench_lpips.py        # LPIPS vs lpips / torchmetrics / piq
python bench/bench_ssimulacra2.py  # SSIMULACRA 2, one fresh process per case
python bench/bench_perceptual_vdp.py  # Butteraugli, ColorVideoVDP (--pycvvdp: vs upstream)
python bench/bench_vapoursynth.py  # end-to-end fps through the VapourSynth filter
python bench/bench_vmaf.py         # VMAF vs the vmaf CLI / ffmpeg libvmaf
python bench/bench_cambi_xpsnr.py  # CAMBI vs libvmaf, XPSNR vs ffmpeg
python bench/validate_vmaf.py      # VMAF features against libvmaf (needs a float build)
python bench/validate_cambi_xpsnr.py  # CAMBI / XPSNR against vmaf and ffmpeg output
python -m pytest tests             # unit tests
```

The LPIPS weight blob is checked in, not generated at install time — building
it needs `torchvision` and `lpips`, which no CI runner has. To rebuild it:

```bash
pip install torchvision lpips
python tools/build_lpips_weights.py
```
