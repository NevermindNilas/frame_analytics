# Performance

## Speed

Every metric, one 1080p RGB uint8 pair, against version 0.10 on the same
machine, the two timed alternately (RTX 3090; i7-13700K, 16 threads). *Extra
MiB* is the peak above the input, 0.10's in brackets. The last four rows are
8 frames per call, VMAF, CAMBI and XPSNR on the luma plane alone.

| 1080p RGB uint8 | CUDA ms | vs 0.10 | extra MiB (0.10) | CPU ms | vs 0.10 | extra MiB (0.10) |
|---|---:|---:|---:|---:|---:|---:|
| `psnr` | 0.031 | 1.1× | 0 (0) | 0.025 | 1.5× | 0 (0) |
| `mse` | 0.030 | 1.1× | 0 (0) | 0.022 | 1.8× | 0 (0) |
| `l1` | 0.031 | 1.1× | 0 (0) | 0.025 | 5.0× | 0 (0) |
| `charbonnier` | 0.033 | 1.2× | 0 (0) | 0.140 | 2.2× | 0 (0) |
| `huber` | 0.032 | 1.1× | 0 (0) | 0.035 | 7.8× | 0 (0) |
| `ssim` | 0.090 | 1.8× | 0 (0) | 1.25 | 1.6× | 0 (0) |
| `ms_ssim` | 0.168 | 2.0× | 8.2 (15) | 1.68 | 2.1× | 4.3 (16) |
| `gmsd` | 0.047 | 1.2× | 0 (0) | 0.093 | 2.3× | 0 (0) |
| `gms` | 0.047 | 1.2× | 0 (0) | 0.116 | 2.0× | 0 (0) |
| `ms_gmsd` | 0.052 | 17× | 3.0 (24) | 0.396 | 15× | 0 (26) |
| `vifp` | 0.297 | 13× | 16 (284) | 3.16 | 11× | 16 (280) |
| `iw_ssim` | 0.639 | 19× | 24 (632) | 6.52 | 18× | 24 (808) |
| `dss` | 0.055 | 15× | 2.8 (56) | 0.299 | 45× | 2.6 (102) |
| `nlpd` | 0.144 | 23× | 15 (204) | 1.19 | 52× | 9.3 (511) |
| `mdsi` | 0.037 | 7.9× | 0.5 (57) | 0.103 | 74× | 0 (72) |
| `haarpsi` | 0.047 | 13× | 0 (96) | 0.284 | 49× | 0 (105) |
| `adm_like` | 0.045 | 17× | 0.8 (132) | 0.238 | 37× | 0 (92) |
| `psnr_hvs` | 0.035 | 11× | 0 (104) | 0.170 | 35× | 0 (118) |
| `psnr_hvs_m` | 0.041 | 15× | 0 (104) | 0.414 | 20× | 0 (122) |
| `ciede2000` | 0.066 | 8.9× | 0 (120) | 1.36 | 38× | 0 (119) |
| `scielab` | 0.210 | 12× | 0 (153) | 3.51 | 20× | 0 (260) |
| `flip` | 0.209 | 11× | 0 (184) | 3.88 | 22× | 0 (306) |
| `lpips` | 1.75 | 4.3× | 110 (227) | 19.6 | 9.5× | 0 (286) |
| `ssimulacra2` | 0.212 | 13× | 16 (286) | 3.13 | 19× | 16 (522) |
| `butteraugli` | 0.772 | 9.4× | 80 (415) | 14.5 | 21× | 0 (699) |
| `cvvdp` | 0.259 | 21× | 16 (163) | 4.27 | 15× | 16 (281) |
| `fsim` | 0.176 | 9.2× | 28 (93) | 1.82 | 13× | 26 (151) |
| `fsimc` | 0.180 | 14× | 30 (125) | 1.90 | 17× | 29 (152) |
| `srsim` | 0.060 | 9.8× | 1.4 (80) | 0.249 | 32× | 3.0 (97) |
| `srsimc` | 0.064 | 18× | 3.4 (100) | 0.277 | 42× | 3.9 (111) |
| `vsi` | 0.073 | 10× | 6.5 (96) | 0.433 | 31× | 7.1 (141) |
| `vmaf` ×8 | 1.50 | 2.7× | 96 (416) | 19.4 | 1.8× | 19 (71) |
| `cambi` ×8 | 0.332 | 8.8× | 74 (319) | 1.08 | 17× | 0 (123) |
| `xpsnr` ×8 | 0.254 | 24× | 0.1 (645) | 0.555 | 20× | 0.2 (33) |
| `cvvdp(fps=24)` ×8 | 3.08 | 13× | 152 (988) | 57.9 | 18× | 82 (1324) |

The rows near 1× were native already, and on the GPU they cost what it takes to
read two frames. float32 input is 4× the bytes, so there the fastest metrics
meet the same limit and gain less: all sizes and dtypes are in
[`bench/NATIVE_KERNELS.md`](../bench/NATIVE_KERNELS.md), and
`python bench/perf10x.py --ref <other checkout>` repeats the comparison.

Speedup over other libraries, RGB, 512² → 1080p ×8 (4K ×8 on CUDA where the
library fits), `python bench/bench_versus.py`:

| | SSIM | MS-SSIM | GMSD | PSNR | L1 |
|---|---|---|---|---|---|
| pytorch-msssim, CUDA | 27–56× | 24–42× | — | — | — |
| kornia, CUDA | 39–64× | — | — | 3.7–8.2× | — |
| torchmetrics, CUDA | 39–80× | — | — | 6.1–12× | — |
| piq, CUDA | 42–75× | 28–59× | 20–90× | 11–29× | — |
| torch `F.l1_loss`, CUDA | — | — | — | — | 3.6–18× |
| pytorch-msssim, CPU | 85–95× | 48–87× | — | — | — |
| kornia, CPU | 31–41× | — | — | 3.0–50× | — |
| torchmetrics, CPU | 77–94× | — | — | 5.3–79× | — |
| piq, CPU | 65–83× | 57–83× | 39–89× | 16–174× | — |
| scikit-image, CPU | — | — | — | 36–346× | — |
| `cv2.PSNR`, CPU | — | — | — | 0.7–7.3× | — |
| torch `F.l1_loss`, CPU | — | — | — | — | 40–240× |

The absolute numbers behind it, ms/call:

| CUDA, RGB uint8 in | 512² | 1080p | 1080p ×8 | 4K ×8 |
|---|---:|---:|---:|---:|
| SSIM | 0.020 | 0.075 | 0.577 | 2.28 |
| PSNR | 0.012 | 0.021 | 0.115 | 0.436 |
| MS-SSIM | 0.051 | 0.150 | 1.08 | 4.11 |
| GMSD | 0.017 | 0.032 | 0.185 | 0.665 |
| L1 | 0.010 | 0.020 | 0.114 | 0.437 |

PSNR at 4K ×8 reads its frames at 912 GB/s — 97% of the card's theoretical
bandwidth, the ceiling for anything that must read both. These are calls issued
back to back; the first table on this page waits for each result, which adds
about 10 µs.

| CPU, uint8 in, ms/call | 512² | 1080p | 1080p ×8 | 4K ×8 |
|---|---:|---:|---:|---:|
| **PSNR**, 1 channel | **0.008** | **0.017** | **0.089** | **1.31** |
| `cv2.PSNR`, per frame | 0.006 | 0.053 | 0.647 | 3.02 |
| kornia | 0.025 | 0.184 | 4.43 | 16.7 |
| torchmetrics | 0.044 | 0.313 | 7.01 | 26.8 |
| scikit-image | 0.297 | 5.75 | 29.9 | 187 |
| | | | | |
| **L1**, RGB | **0.007** | **0.023** | **0.810** | — |
| `F.l1_loss` | 0.842 | 5.48 | 32.3 | — |

Streaming 1080p RGB via CUDA graphs, host uint8 in, python float out (MSE, PSNR
and SSIM together): **1 330 fps** — the upload is most of it; the same three on
resident tensors run at 10 400 fps.

### Where it doesn't win

- `cv2.PSNR` on one sub-megapixel single-channel frame: 0.006 ms against our
  0.008. Not the kernel — that runs the same 262 144 pixels in 3.8 µs, less than
  `cv2.PSNR` takes for the whole call — but the ~4 µs of Python in front of it,
  which is a fixed cost and so only visible when there is nothing else to pay
  for. One frame bigger, or one channel wider, and it inverts: 3.2× at 1080p,
  7.3× at 1080p ×8.
- **Without the compiled extension** the portable PyTorch fallback is only ~1.1×
  faster than `pytorch-msssim` and uses *more* memory. The speed claims are
  claims about the kernels; the fallback exists to be correct, not to win.

- **LPIPS, VMAF, SSIM and MS-SSIM on CUDA** gained 2–4× over 0.10, not 10×. LPIPS
  is bound by the memory traffic of its AlexNet; VMAF must add its float32 sums
  in libvmaf's order without FMA to stay bit-identical; the other two already
  ran in one or a few native kernels.
- **Training** is as fast as it was: the new kernels only score.

## Memory

Peak allocation *above the two input frames*, RTX 3090, 3-channel, MiB per
call. Nothing here is the frames themselves — those you already have:

| CUDA, forward | 1080p | 1080p ×8 | 4K ×8 |
|---|---:|---:|---:|
| **SSIM** | **0.04** | **0.35** | **0.70** |
| pytorch-msssim | 288 | 2253 | 9048 |
| piq | 336 | 2633 | 10568 |
| kornia | 360 | 2850 | 11397 |
| torchmetrics | 550 | 4388 | 17509 |
| | | | |
| **MS-SSIM**, uint8 in | **8.2** | **64.5** | **254** |
| **MS-SSIM**, fp32 in | 14.9 | 119 | 476 |
| pytorch-msssim | 288 | 2253 | 9048 |
| piq | 336 | 2633 | 10568 |
| | | | |
| **GMSD** | **0.05** | **0.38** | **0.70** |
| piq | 80 | 768 | 3048 |
| | | | |
| **PSNR / MSE / L1 / Charbonnier** | **0.006** | **0.006** | **0.006** |
| torchmetrics, kornia, `F.l1_loss` | 48 | 380 | 1520 |

A fused kernel has nowhere to put an intermediate. What is left for SSIM and
GMSD is the per-block partial sums — sized by the tile grid, so 4K ×8 costs
0.7 MiB where the alternatives cost 9–17 GiB — and for the pixel metrics, the
output scalar. The libraries above are not doing anything wrong; five or six
frame-shaped temporaries is what the textbook formulation asks for, and 2253
MiB at 1080p ×8 is almost exactly 6× the 380 MiB input.

MS-SSIM must materialise something: the downsampled copies of both frames. From
float input that geometric series sums to a third of a frame each — 119 MiB at
1080p ×8, where the frame pair itself is 380 — and about half of that from
uint8. The perceptual metrics that need scratch are in the table under
[Speed](#speed): most now take between nothing and 30 MiB per 1080p pair where
they took 50–630; LPIPS (110) and Butteraugli (80) take the most.

The CPU story is the same one. There is no `max_memory_allocated` for host
memory, so these are peak process footprints, each measured in its own
interpreter — how much more memory the OS had to hand over, which is the
number that decides whether the box swaps (ours: `bench/perf10x.py`, which
returns freed memory to the OS first; the others: `bench/bench_memory.py`):

| CPU, forward | 1080p | 1080p ×8 |
|---|---:|---:|
| **SSIM** | **<0.1** | **<0.1** |
| pytorch-msssim | 399 | 2697 |
| piq | 376 | 2893 |
| kornia | 239 | 1900 |
| torchmetrics | 807 | 6446 |
| | | |
| **MS-SSIM** | **5.0** | **31** |
| pytorch-msssim | 361 | 2696 |
| piq | 377 | 2893 |
| | | |
| **GMSD** | **<0.1** | **<0.1** |
| piq | 96 | 759 |
| | | |
| **PSNR / MSE / L1** | **<0.01** | **<0.01** |
| kornia (PSNR) | 3.0 | 190 |
| torchmetrics, `F.l1_loss` | 27–28 | 380 |

The pixel metrics reduce two buffers to a scalar and allocate nothing at all;
SSIM and GMSD work in a few rows per thread, and MS-SSIM needs its pyramid. A
process that has scored something holds on to about 6 MiB more than before.

| CUDA, loss step (fwd + bwd, fp32) | 1080p | 1080p ×8 | 4K ×8 |
|---|---:|---:|---:|
| **SSIM** | **94** | **752** | **3022** |
| pytorch-msssim | 480 | 3763 | 15098 |
| piq | 456 | 3579 | 14350 |
| | | | |
| **MS-SSIM** | **116** | **927** | **3718** |
| pytorch-msssim | 480 | 3763 | 15098 |
| piq | 456 | 3579 | 14350 |
| | | | |
| **GMSD** | **77** | **616** | **2465** |
| piq | 79 | 768 | 3048 |
| | | | |
| **L1** | **24** | **190** | **760** |
| `F.l1_loss` | 96 | 760 | 3040 |

Every row includes the gradient with respect to the prediction — 24 MiB at
1080p, 760 at 4K ×8 — which is unavoidable and which every implementation
pays. For `fa.l1` it is the *entire* figure: the backward writes the gradient
and allocates nothing else. SSIM costs three more planes on top of it and
MS-SSIM four, at every size — the fused backward recomputes the local moments
instead of saving them, while the autograd implementations keep the forward's
activations, which is where the 15 GiB comes from.

`StreamingMetrics` at 1080p RGB holds **12 MiB** — the two device frames — and allocates **nothing** per frame, whether
it is scoring one metric or nine.

Without the compiled extension the portable path allocates like the rest of
the field, and slightly worse than the best of it: 2830 MiB for SSIM at
1080p ×8, and 4.5–4.7 GiB as a loss step depending on what `torch.compile`
managed to fuse.

Full tables: `python bench/bench_memory.py`.
