# Accuracy

Defaults reproduce `ssim_index.m`: 11×11 Gaussian, σ=1.5, K=(0.01, 0.03),
`valid` support. Every kernel is gated against a float64 transcription of the
paper (`python tests/validate.py`).

| implementation | SSIM abs. error |
|---|---:|
| **frame_analytics** (CUDA / CPU / portable) | **2.8e-09 / 5.1e-09 / 1.4e-08** |
| pytorch-msssim | 1.0e-07 |
| fused-ssim (`padding="valid"`) | 3.3e-06 |
| kornia | 2.1e-05 |
| torchmetrics | 2.2e-05 |
| scikit-image (defaults) | 1.1e-03 |
| fused-ssim (`padding="same"`, its default) | 3.0e-03 |
| piq (defaults) | 8.8e-03 |

The bottom entries aren't bugs — different windows, MATLAB-style downsampling,
zero padding. Defensible defaults, different metric.

MSE and PSNR sum in float64 whatever the input is typed as — a 4K frame has
8.3M residuals, and summing those in float32 would lose ~4 significant digits
straight into the dB figure. Squaring the residual is a separate question from
summing it, and the two backends answer it differently:

- uint8, and float64 input, are **exact** on both backends — an integer
  accumulator for the first, a float64 residual for the second.
- float16/float32 input is exact on CPU, and squared in float32 on CUDA. That
  costs at most one float32 ulp on the term, ~6e-08 relative worst case and
  ~1e-10 on real frames, so CPU and CUDA MSE agree to about 1e-08 rather than
  bit-for-bit. It buys up to 2x: a GA102 retires float64 at 1/64 the float
  rate, and a float64 residual left the kernel 2-3x over its DRAM floor with
  fp16 input no faster than fp32.

Worst abs. error vs float64 reference, over CPU and CUDA, native and portable:

| metric | error |
|---|---:|
| MS-SSIM | 2.7e-08 |
| GMSD | 3.4e-09 |
| L1, Huber (uint8) | 8.9e-16 — exact, integer accumulator |
| MSE, PSNR (uint8, float64) | exact |
| MSE, PSNR (float16/32, CUDA) | 2.4e-08 relative — 1.0e-07 dB |
| Charbonnier | 4.2e-08 |
| LPIPS | 1.2e-08 (float32) / 3.1e-10 (float64) |

GMSD's similarity map is float32, so deviations below ~1e-7 measure rounding,
not the images (`gmsd(x, x)` is exactly 0 from the native kernels, ≈ 3e-08
from the portable path). A typical GMSD is ~0.03.

## SSIMULACRA 2 against libjxl

Same gate — a float64 transcription of `tools/ssimulacra2.cc`, agreeing to
4e-11 of a score point — but the interesting comparison is against the
canonical implementation, which does *not* agree with itself:

| on `rust-av/ssimulacra2`'s own test pair | score |
|---|---:|
| **frame_analytics**, float32 / float64 | **17.5070 / 17.50983** |
| libjxl's recursion in float64 | 17.50983 |
| `rust-av/ssimulacra2` (float32, its test vector) | 17.3853 |
| libjxl's recursion in float32, our transcription | 17.2765 |

libjxl blurs with a marginally-stable recursive filter (Charalampidis's
truncated cosines) in float32, and the rounding it accumulates along a 1448-px
row is worth ~0.1–0.25 of a score point — which is why the reference port's own
test allows ±0.25 and its CI "gives different results across different runs".
That recursion's impulse response is finite, radius 5 with the ±5 taps exactly
zero, so we convolve the 11 taps instead: same filter, no drift, and float32
lands 0.003 from float64 rather than 0.23. Zero-padded borders, the odd-size
downsample clamp and the weight indexing on images too small for six scales all
follow upstream exactly.
