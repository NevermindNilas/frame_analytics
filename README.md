# frame_analytics

Thirty-two image and video quality metrics for PyTorch — CPU and CUDA — at
float64-reference accuracy: the pixel and structural classics, the perceptual
and colour metrics the IQA literature reports, LPIPS, SSIMULACRA 2, Butteraugli
and ColorVideoVDP, and libvmaf's VMAF and CAMBI and ffmpeg's XPSNR reproduced
bit for bit. Fused
kernels for forward and backward, so the same code works as an evaluation
metric and as a training loss. [The full list is below](#metrics).

```bash
pip install frame-analytics        # uses the torch you already have
```

Requires an existing PyTorch ≥ 2.0 — deliberately not installed automatically,
so your CUDA build is never replaced by the CPU wheel from PyPI. No torch yet?
Grab the right build from [pytorch.org](https://pytorch.org/get-started/locally/),
or accept the PyPI wheel with `pip install frame-analytics[torch]`.

```python
import torch, frame_analytics as fa

a = torch.randint(0, 256, (8, 3, 1080, 1920), dtype=torch.uint8, device="cuda")
b = torch.randint(0, 256, (8, 3, 1080, 1920), dtype=torch.uint8, device="cuda")

fa.mse(a, b)
fa.psnr(a, b, data_range=255.0)
fa.ssim(a, b, data_range=255.0)      # Wang et al. 2004, exactly
fa.ms_ssim(a, b, data_range=255.0)   # Wang et al. 2003
fa.gmsd(a, b, data_range=255.0)      # Xue et al. 2014
fa.lpips(a, b, data_range=255.0)     # Zhang et al. 2018, weights included
fa.ssimulacra2(a, b, data_range=255.0)   # Sneyers 2022/2023, libjxl's metric
fa.butteraugli(a, b)                 # libjxl's distance; pnorm=3 for its 3-norm
fa.cvvdp(a, b)                       # ColorVideoVDP in JOD, on a 4K monitor
fa.l1(a, b); fa.charbonnier(a, b); fa.huber(a, b)
fa.vifp(a, b); fa.fsim(a, b); fa.haarpsi(a, b); fa.ciede2000(a, b)   # ...and the rest of the table

fa.ssim(a, b, reduction="none")      # per-image, (8,)
fa.ssim(a, b, return_map=True)       # (8, 3, 1070, 1910)

# the convention the super-resolution literature reports
fa.psnr(a, b, data_range=255.0, luma="matlab", crop_border=4)

# video metrics take a clip, N = time
fa.vmaf(ref_y, dist_y)                       # libvmaf float VMAF, luma planes
fa.cambi(dist_y, bit_depth=10)               # libvmaf banding index, no reference
fa.xpsnr(ref_yuv, dist_yuv, fps=24)          # ffmpeg's XPSNR, per plane
fa.cvvdp(ref_rgb, dist_rgb, fps=24)          # ColorVideoVDP, one JOD for the clip
```

Accepts `(H,W)` / `(C,H,W)` / `(N,C,H,W)`, uint8 through float64. uint8 stays
uint8 into the kernel — 2 bytes/pixel of bandwidth instead of 8.

## Metrics

Every image metric is `fa.<name>(x, y, ...)`, with the reference (original)
first, on CPU and CUDA, from uint8 through float64, and differentiable. Each has
a module form too (`fa.SSIM(...)`), most with a `.loss()`. ↑ higher is better,
↓ lower is better.

| metric | function | module | score | notes |
|---|---|---|---|---|
| **Pixel** | | | | |
| MSE | `mse` | `MSE` | ↓ 0 = identical | float64 accumulation; exact for uint8 |
| PSNR | `psnr` | `PSNR` | ↑ dB, ∞ = identical | `eps=` for a finite value on identical pairs |
| L1 | `l1` | `L1` | ↓ 0 | |
| Charbonnier | `charbonnier` | `Charbonnier` | ↓ `eps` | mean √(d² + ε²) |
| Huber | `huber` | `Huber` | ↓ 0 | matches `torch.nn.HuberLoss` |
| **Structural** | | | | |
| SSIM | `ssim` | `SSIM` | ↑ 1 | Wang et al. 2004, `ssim_index.m` exactly; fused kernel + backward |
| MS-SSIM | `ms_ssim` | `MSSSIM` | ↑ 1 | Wang et al. 2003; fused kernel + backward |
| IW-SSIM | `iw_ssim` | `IWSSIM` | ↑ 1 | Wang & Li 2011, full GSM information weighting; ≥ 176 px a side |
| DSS | `dss` | `DSS` | ↑ 0–1 | Balanov et al. 2015, 8×8 DCT subbands |
| **Gradient and feature** | | | | |
| GMSD | `gmsd` | `GMSD` | ↓ 0 | Xue et al. 2014; fused kernel + backward |
| GMS | `gms` | — | ↑ 1 | mean of GMSD's similarity map |
| MS-GMSD | `ms_gmsd` | `MS_GMSD` | ↓ 0 | Zhang et al. 2017 |
| MDSI | `mdsi` | `MDSI` | ↓ 0 | Nafchi et al. 2016, gradient + chromaticity |
| FSIM / FSIMc | `fsim`, `fsimc` | `FSIM` | ↑ 1 | Zhang et al. 2011, phase congruency; `chromatic=True` is FSIMc |
| SR-SIM / SR-SIMc | `srsim`, `srsimc` | `SRSIM` | ↑ 1 | Zhang & Li 2012, spectral-residual saliency |
| VSI | `vsi` | `VSI` | ↑ 1 | Zhang, Shen & Li 2014, SDSP saliency (`sdsp_saliency`) |
| HaarPSI | `haarpsi` | `HAARPSI` | ↑ 1 | Reisenhofer et al. 2018 |
| **Information and pyramid** | | | | |
| VIFp | `vifp` | `VIFP` | ↑ 1 = identical | Sheikh & Bovik 2006, pixel domain (LIVE `vifp_mscale.m`) |
| NLPD | `nlpd` | `NLPD` | ↓ 0 | Laparra et al. 2016, Hepburn et al. 2020 weights |
| ADM-like | `adm_like` | `ADM_LIKE` | ↑ 1 | ADM-*inspired* detail loss, **not** VMAF's ADM — that is `vmaf_adm` |
| **DCT / HVS** | | | | |
| PSNR-HVS | `psnr_hvs` | `PSNR_HVS` | ↑ dB | Egiazarian et al. 2006, CSF-weighted 8×8 DCT (`mse_hvs`) |
| PSNR-HVS-M | `psnr_hvs_m` | `PSNR_HVS_M` | ↑ dB | Ponomarenko et al. 2007, adds contrast masking (`mse_hvs_m`) |
| **Colour** — sRGB, 3 channels | | | | |
| CIEDE2000 | `ciede2000` | `CIEDE2000` | ↓ ΔE₀₀, ~1 = just noticeable | Sharma et al. 2005; `srgb_to_lab`, `delta_e_00` |
| S-CIELAB | `scielab` | `SCIELAB` | ↓ ΔE | Zhang & Wandell 1996, spatial CSF; `ppd=30` |
| FLIP | `flip` | `FLIP` | ↓ 0–1 | Andersson et al. 2020 (NVIDIA, LDR); `ppd=67` |
| **Learned and perceptual** | | | | |
| LPIPS | `lpips` | `LPIPS` | ↓ 0 | Zhang et al. 2018, AlexNet weights bundled — see [LPIPS](#lpips) |
| SSIMULACRA 2 | `ssimulacra2` | `SSIMULACRA2` | ↑ ≤ 100 | Sneyers 2022/2023, libjxl's metric; sRGB in, not symmetric — see [SSIMULACRA 2](#ssimulacra-2) |
| Butteraugli | `butteraugli` | `BUTTERAUGLI` | ↓ 0, ~1 = just noticeable | libjxl's distance (max-norm; `pnorm=3` for its 3-norm); sRGB in, not symmetric — see [Butteraugli and ColorVideoVDP](#butteraugli-and-colorvideovdp) |
| ColorVideoVDP | `cvvdp` | `CVVDP` | ↑ JOD, 10 = identical | Mantiuk et al. 2024; models a named display, images or clips (`fps=`) — see [Butteraugli and ColorVideoVDP](#butteraugli-and-colorvideovdp) |
| **Video** — clips, `N` = time | | | | |
| VMAF | `vmaf` | `VMAF` | ↑ 0–100 | libvmaf float VMAF, features bit-identical; `vmaf_vif`, `vmaf_adm`, `vmaf_motion`, `vmaf_features` — see [VMAF](#vmaf) |
| CAMBI | `cambi`, `cambi_full_reference` | `CAMBI` | ↓ 0 = no banding | libvmaf's banding index, no-reference; luma — see [CAMBI and XPSNR](#cambi-and-xpsnr--video-coding-metrics) |
| XPSNR | `xpsnr` | `XPSNR` | ↑ dB, per plane | ffmpeg's `xpsnr` filter, bit-identical; streaming module |

Where they run:

- **Native fused kernels** (C ABI, CPU and CUDA) score all thirty-two, from
  uint8, float16, bfloat16 and float32 input, at any frame size and with no
  `torch.compile` step. Every one has a portable PyTorch path that
  returns the same numbers to float rounding; it also serves float64 input,
  difference maps, and the few parameter ranges a kernel does not cover.
- **Gradients**: every image metric. SSIM, MS-SSIM, GMSD and the pixel losses
  have a native backward on CUDA; the others go through autograd over the
  PyTorch path, `torch.compile`d, at a one-off compile cost per input shape —
  see the last caveat under [Training](#training). VMAF, CAMBI and XPSNR are
  scoring-only.
- **`StreamingMetrics`** (one CUDA-graph replay per frame) takes any of the 29
  image metrics; **VapourSynth** exposes all thirty-two — see the
  [feature table](#vapoursynth).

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
[`bench/NATIVE_KERNELS.md`](bench/NATIVE_KERNELS.md), and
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
back to back; the table above waits for each result, which adds about 10 µs.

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

## Accuracy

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

### SSIMULACRA 2 against libjxl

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

## LPIPS

PSNR, SSIM and MS-SSIM all reward blur, so a model trained on them alone
converges to something smooth. LPIPS (Zhang et al. 2018) is the term that
punishes that, and the third number every super-resolution and restoration
paper reports.

```python
fa.lpips(a, b, data_range=255.0)          # lower is better, 0 is identical
crit = fa.LPIPS(data_range=1.0)
loss = fa.L1()(pred, target) + 0.1 * crit.loss(pred, target)
```

**The weights ship in the wheel.** 9.4 MiB, float32, no download, no
`torchvision` dependency, works with no network at all. Every other library
pulls the trunk from `torchvision.models` at first call, which means a
**233 MiB** download for AlexNet (528 MiB for VGG) into the torch hub cache.
That checkpoint is ~94% classifier head; LPIPS taps five post-ReLU activations
out of the conv trunk and discards the rest, so what actually gets used is
2.47M parameters. Only those ship. See
[`frame_analytics/weights/`](frame_analytics/weights/) for provenance and the
upstream BSD notices, and `tools/build_lpips_weights.py` for the extraction.

The `alex` trunk is the one the literature reports and the only one bundled.
VGG is deliberately absent — 56 MiB for the training-loss variant. Point
`FA_LPIPS_WEIGHTS` at a blob of the same layout to supply your own.

### Accuracy and speed

`torch.backends.cudnn.allow_tf32` defaults to **True**, so on Ampere and later
every LPIPS implementation that leaves it alone runs its convolutions with a
10-bit mantissa. Measured against a float64 transcription of the forward:

| | worst abs. error |
|---|---:|
| **frame_analytics** | **1.2e-08** |
| frame_analytics, `allow_tf32=True` | 1.5e-05 |
| `lpips` (the reference package) | 1.5e-05 |
| torchmetrics | 1.5e-05 |

1.5e-05 is the fourth decimal — the decimal LPIPS is printed to. We turn TF32
off by default; `allow_tf32=True` is there if you measure that you need it. It
concerns the PyTorch path (gradients, maps, GPUs before Ampere): scores come from
native kernels that hold float32 accuracy and ignore it.

RTX 3090, ms/call, fp32 in. Scores come from our own convolution kernels; the
second row is the PyTorch path that serves gradients and maps. That row and the
packages were timed earlier, for 0.10, on the same card:

| forward | 1×256² | 1×512² | 1×1080p | 8×256² | 8×512² |
|---|---:|---:|---:|---:|---:|
| **frame_analytics** | **0.20** | **0.46** | **1.9** | **0.68** | **2.3** |
| frame_analytics, PyTorch path | 1.31 | 1.50 | 10.4 | 2.40 | 8.34 |
| `lpips` package | 1.91 | 3.25 | 15.8 | 4.84 | 16.2 |
| torchmetrics | 2.58 | 4.10 | 17.2 | 5.77 | 17.6 |
| piq (VGG trunk — a different metric) | 6.32 | 21.6 | 146 | 37.1 | 138 |

**7–10× faster than the reference package while being 1000× closer to the
reference forward.** The convolutions are FFT and Winograd tiles rather than
direct, on tensor cores with each operand split in two so that float32 accuracy
survives, and the tail — unit-normalise, square the difference, apply the
channel weights, reduce — is folded into them with the ReLUs and the pools, so
no activation is stored that the next layer does not read. On the CPU a 1080p
pair takes 20 ms on 16 threads, 9.5× less than 0.10.

| peak MiB above the input pair | 1×512² | 1×1080p | 8×256² | 8×512² |
|---|---:|---:|---:|---:|
| **frame_analytics** | **28** | **110** | **52** | **124** |
| `lpips` package, torchmetrics | 65.1 | 520 | 127 | 514 |
| piq (VGG trunk) | 430 | 3403 | 860 | 3440 |

As a loss step (forward + backward), 1080p: **17.9 ms / 445 MiB** against the
reference package's 25.0 ms / 616 MiB.

Full tables: `python bench/bench_lpips.py`.

Caveats:

- LPIPS has no paper formula to be correct against — it *is* its weights. It is
  gated two independent ways: against `richzhang/PerceptualSimilarity` itself
  (agreement to 3e-08, i.e. float32 rounding), and against a float64 numpy
  transcription of the forward in `reference.py` that shares no code with the
  torch path.
- `allow_tf32` covers the forward only. The backward's convolutions run under
  whatever cuDNN setting is live when `.backward()` is called — deliberate, in
  that the reported number is what has to survive to four decimals and a loss
  gradient does not.
- 3-channel RGB is the calibrated case. 1-channel input is replicated to three,
  which is what the field does with grayscale but is not something the human
  judgements behind the weights ever covered.
- Minimum 32×32 after cropping; the stride-4 conv and two max-pools leave
  nothing behind below that.

## SSIMULACRA 2

libjxl's metric (Sneyers 2022/2023): six scales, three XYB channels, three
error maps, two norms — 108 sub-scores, a fitted weight vector, a cubic and a
power law. It is the number the image-compression world reports, and it exists
here because it answers a question SSIM cannot: SSIM sees a blur and a ringing
artefact of the same magnitude as the same damage, and this does not.

```python
fa.ssimulacra2(orig, dist, data_range=255.0)   # 100 = identical, ~90 = visually lossless
```

RTX 3090, uint8 sRGB in, ms/call:

| CUDA | 512² | 720p | 1080p | 1080p ×4 | 4K |
|---|---:|---:|---:|---:|---:|
| **frame_analytics** | **0.074** | **0.130** | **0.213** | **0.702** | **0.695** |
| Mpixel/s | 3540 | 7090 | 9740 | 11800 | 11900 |

4 700 fps at 1080p, 1 440 at 4K. There is no other GPU implementation to put in
this table: what exists is libjxl's C++ tool, the Rust port behind
`ssimulacra2_rs`, and vship's CUDA/HIP kernels, none of which take a torch
tensor. For scale, the Rust port scores its own 1448×1080 test pair in **322 ms**
on this machine's CPU (single-threaded, the crate's default).

| CPU, 16 threads | 512² | 720p | 1080p |
|---|---:|---:|---:|
| **frame_analytics** | **0.47** | **1.5** | **3.1** |
| `ssimulacra2` (the PyPI numpy/scipy package) | 226 | — | 1814 |

The numpy package is not computing quite the same metric — it blurs with
scipy's mirrored-border Gaussian rather than libjxl's zero-padded recursive
filter, which is worth ~0.3 of a score point — so read that row as scale, not
as a head-to-head.

Memory is **16 MiB above the input pair at 1080p** on either device; 0.10 took
286 on CUDA and 522 on the CPU. The only planes the kernels store are the
linear-light pyramid from half size down; XYB, the blurs, the error maps and the
norms happen in passing.

`dtype=torch.float64` runs in PyTorch (about 24 ms at 1080p on CUDA) and buys
~2e-4 of a score point; it exists for the accuracy gate, not for reporting.
Gradients use the PyTorch path too. That one is `torch.compile`d and fastest at
**one resolution per process**: six pyramid shapes against Dynamo's recompile
limit of 8 means a second resolution finishes in eager — still correct, ~2.5×
slower, and it says so in a warning. Scoring has no such limit.

Full tables: `python bench/bench_ssimulacra2.py`.

## Butteraugli and ColorVideoVDP

```python
fa.butteraugli(orig, dist)               # libjxl's "distance": the map's maximum
fa.butteraugli(orig, dist, pnorm=3)      # its 3-norm, the other number butteraugli_main prints
fa.butteraugli(orig, dist, return_map=True)          # (N, 1, H, W)

fa.cvvdp(ref, dist)                                  # N images, on a 30" 4K monitor
fa.cvvdp(ref, dist, display="standard_fhd", fps=24)  # one clip, N = time
```

**Butteraugli** is the distance `cjxl --distance` is specified in: 0 is
identical, about 1 is just noticeable. Its default is the *worst pixel* of a
difference map; as a loss use the 3-norm, which is what `BUTTERAUGLI().loss()`
does. `intensity_target` is the brightness of white in nits, 80 by default as in
`butteraugli_main`; scores rise with it.

**ColorVideoVDP** scores what a viewer would see on a particular screen, in JOD:
10 is identical, and one unit down is a difference 75% of viewers would pick
out. The display is part of the result, so quote it. `available_cvvdp_displays()`
lists upstream's; `cvvdp_display()` also takes your own as a dict, HDR (PQ, HLG,
linear) included, and `ppd=` overrides the viewing geometry. With `fps=` the
batch is one clip and flicker counts too. Long clips go in chunks:

```python
m = fa.CVVDP(display="standard_fhd", fps=24)
for ref, dist in chunks:          # (n, 3, H, W), any n
    m.update(ref, dist)
m.compute()                       # the same number as scoring the clip whole
```

Two differences from calling `pycvvdp`: the **reference comes first** here
(upstream's `predict` takes the test image first), and a 1-channel image is
scored as R = G = B, where upstream copies the plane into its colour-difference
channels too and reports something else.

Both are checked against the originals, not only against our own reading of them:

| largest difference in the score | images | vs upstream |
|---|---|---:|
| Butteraugli reference (float64) vs libjxl's C++ | 12 pairs × 3 settings | 3e-4, 1e-3 at 250 nits |
| cvvdp reference (float64) vs `pycvvdp` 0.5.8 | 12 pairs × 6 displays, 4 clips | 1e-6, 2e-5 on the PQ display |

The PyTorch code then matches those references to 1e-10 in float64. In float32,
the default, it is within 2e-4 (Butteraugli) and 5e-6 (cvvdp; 3e-5 on PQ
displays) — `python tests/validate.py`.

RTX 3090, one uint8 pair, ms/call:

| CUDA | 512² | 720p | 1080p | 4K | peak memory, 1080p |
|---|---:|---:|---:|---:|---:|
| **`butteraugli`** | **0.20** | **0.43** | **0.78** | **2.8** | 80 MiB |
| **`cvvdp`**, images | **0.11** | **0.16** | **0.26** | **0.76** | 16 MiB |
| `pycvvdp` 0.5.8 (timed with 0.9) | 10.3 | 14.3 | 21.3 | 59.6 | 397 MiB |

An 8-frame 1080p clip takes `cvvdp` 3.1 ms on CUDA with 152 MiB, and 58 ms on 16
CPU threads.

On the CPU, 1080p on 16 threads, `butteraugli` takes 14.5 ms and `cvvdp` 4.3;
libjxl's hand-vectorised C++ Butteraugli takes about 405 ms on one thread.

Scores compile nothing. Gradients and difference maps still go through
`torch.compile`: 15–25 s for the first call at a new resolution, while inputs
under about 60,000 pixels skip that and run eagerly. `python
bench/bench_perceptual_vdp.py` times both metrics.

## Training

Every image metric is differentiable, and the SSIM family has a fused CUDA
backward rather than autograd over the portable path — which is where the memory goes:

```python
crit_ms = fa.MSSSIM(data_range=1.0)
crit_l1 = fa.L1()
loss = 0.84 * crit_ms.loss(pred, target) + 0.16 * crit_l1(pred, target)
loss.backward()
```

That mix is Zhao et al., *Loss Functions for Image Restoration with Neural
Networks* (2016) — the reason MS-SSIM is here at all. Both terms still reward
blur; add [LPIPS](#lpips) if that matters for what you are training.

```python
loss = 0.84 * crit_ms.loss(pred, target) + 0.16 * crit_l1(pred, target) \
     + 0.10 * fa.LPIPS(data_range=1.0).loss(pred, target)
```

`fa.LPIPS` holds its 2.47M trunk weights as buffers, not parameters, so
`.parameters()` and `.state_dict()` are both empty: it cannot leak frozen
ImageNet weights into your optimiser or your checkpoint. The weights are also
shared process-wide per (trunk, device, dtype), so constructing several costs
nothing after the first.

MS-SSIM loss step, 1080p ×8, float32 RGB: **7.0 ms / 927 MiB** against
pytorch-msssim's 77.2 ms / 3763 MiB — **11× faster on 4.1× less memory**. The
fused backward recomputes the local moments instead of storing them, so nothing
full-resolution survives the forward pass at any of the five scales, and the
whole pyramid is one autograd node: each scale's pooling adjoint is folded into
the next-finer scale's backward kernel instead of running as its own pass.
Both figures include the 190 MiB gradient neither implementation can avoid;
see [Memory](#memory).

Gradients are verified two independent ways — against autograd over the portable
path, and against central differences on the float64 reference forward — both to
~1e-6 relative. The scalar-reduction backward issues no device→host sync, so it
does not stall the training pipeline.

Caveats:

- `GMSD.loss()` returns `1 − mean(GMS)`, not the deviation. `d√var/dvar` is
  unbounded as the variance goes to zero, which is exactly where a converging
  model lives; the mean is the well-behaved objective from the same map.
  `fa.gmsd()` still gives you the published metric.
- MS-SSIM's per-scale factors are clamped at zero, so on anti-correlated content
  the value **and its gradient** are exactly zero. Standard formulation, every
  implementation clamps — but MS-SSIM alone cannot pull a diverged model back.
  The L1 term above removes the dead zone.
- The native backward is CUDA, for float32, float16 and bfloat16 input — half
  frames are read as they are and get their gradient back in their own dtype,
  so a mixed-precision step pays no float32 copy (SSIM on float16 1080p ×8:
  4.0 ms / 657 MiB, against 51.5 ms / 4518 MiB through autograd). CPU,
  float64, uint8 and `downsample=True` fall back to autograd over the portable
  path.
- The fused backward is a kernel, not a graph, so `create_graph=True` (gradient
  penalties, HVPs, `torch.func.hessian`) raises rather than silently returning
  zeros. For a second derivative use `backend_hint="torch"` with
  `fa.set_compile_enabled(False)`.
- The gradients of the perceptual metrics (VIFp, IW-SSIM, NLPD, FSIM, MDSI,
  HaarPSI, FLIP, S-CIELAB, ...) run as `torch.compile`d regions; their native
  kernels only score. The price is paid once per input shape: the first
  VIFp/IW-SSIM loss step in a fresh process takes ~25-75 s on an RTX 3090.
  Inductor's on-disk cache makes later processes far cheaper. For a few
  gradients only, call `fa.set_compile_enabled(False)` first: the eager path
  gives the same numbers to float rounding, immediately.

## Reporting conventions

`luma=` and `crop_border=` are on every image metric where they mean something
— all but the sRGB colour metrics (CIEDE2000, S-CIELAB, FLIP), PSNR-HVS(-M) and
`adm_like`; SSIMULACRA 2, Butteraugli and ColorVideoVDP take
`crop_border` only. Nearly every super-resolution
and restoration paper reports PSNR/SSIM on the luma plane of a border-cropped
frame, so a library without them produces right-looking numbers that quietly
disagree with the literature.

```python
fa.psnr(a, b, data_range=255.0, luma="matlab", crop_border=scale)   # Y-PSNR
fa.ssim(a, b, data_range=255.0, luma="matlab", crop_border=scale)   # Y-SSIM
```

`"matlab"` is the studio-range Y′ of MATLAB's `rgb2ycbcr`, i.e. what BasicSR's
`test_y_channel=True` computes. `"bt601"` and `"bt709"` are the full-range
definitions. The crop is a view, so it costs nothing.

Neither does the luma, much. On CUDA, Y-PSNR / Y-MSE / Y-L1 compute it inside
the reduction, straight off the cropped RGB view, and never hold a luma plane:
0.56 ms for 4K ×8 uint8, where converting first cost 12.2 ms and 1.7 GiB. The
other metrics (and the CPU) get both luma planes from one native pass rather
than five torch kernels per frame — Y-SSIM at 4K ×8 is 2.6 ms, from 12.4. The
values are `rgb_to_luma`'s, bit for bit on CUDA.

## VapourSynth

`frame_analytics.vapoursynth` is
[VapourSynth-VMAF](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-VMAF)'s
`vmaf.Metric` — same signature, same feature numbering, same frame-property
names — with these kernels underneath:

```python
import vapoursynth as vs
from frame_analytics import vapoursynth as fa_vs

core = vs.core
ref  = core.lsmas.LWLibavSource("source.mkv")
enc  = core.lsmas.LWLibavSource("encode.mkv")

enc = fa_vs.Metric(ref, enc, [0, 2, 3])       # psnr, ssim, ms_ssim
enc.set_output()                              # vspipe -p . out.vpy
```

```bash
pip install frame-analytics[vapoursynth]
```

Every score lands in a frame property, so `vspipe`, `vspreview`, an
`akarin.Text` overlay or a `std.FrameEval` decision all read it the usual way.

| id | feature | frame properties |
|---:|---|---|
| 0 | `psnr` | `psnr_y`, `psnr_cb`, `psnr_cr` |
| 1 | `psnr_hvs` | `psnr_hvs` |
| 2 | `ssim` | `float_ssim` |
| 3 | `ms_ssim` | `float_ms_ssim` |
| 4 | `ciede2000` | `ciede2000` — RGB clips |
| 5–10 | `gmsd`, `gms`, `mse`, `l1`, `charbonnier`, `huber` | `gmsd`, `gms`, `mse_y`… |
| 11 | `lpips` | `lpips` — RGB clips |
| 12 | `ssimulacra2` | `ssimulacra2` — RGB clips |
| 13–14 | `adm_like`, `psnr_hvs_m` | `adm_like`, `psnr_hvs_m` |
| 15–24 | `ms_gmsd`, `vifp`, `iw_ssim`, `dss`, `nlpd`, `fsim`, `srsim`, `vsi`, `mdsi`, `haarpsi` | same name per feature |
| 25–26 | `flip`, `scielab` | `flip`, `scielab` — RGB clips |
| 27 | `vmaf` | `vmaf`, `adm2`, `motion2`, `vif_scale0`…`3` — GRAY/YUV; see [VMAF](#vmaf) |
| 28 | `cambi` | `cambi` (+ `cambi_source`, `cambi_full_reference` with `full_ref`) — GRAY/YUV |
| 29 | `xpsnr` | `xpsnr_y`, `xpsnr_u`, `xpsnr_v` — GRAY/YUV integer; reads the two previous reference frames |
| 30 | `butteraugli` | `butteraugli`, `butteraugli_3norm` — RGB clips |
| 31 | `cvvdp` | `cvvdp`, each frame as a still — RGB clips; `options={"cvvdp": {"display": "standard_fhd"}}` |

Ids 0–4 are libvmaf's own numbering; everything from 5 up is an extension,
and every feature can be named instead —
`fa_vs.Metric(ref, enc, ["psnr", "ssim"])` — which is the form worth writing.
`fa_vs.SSIM(ref, enc)`, `fa_vs.SSIMULACRA2(ref, enc)` and the rest are the
one-metric spellings.

Where it is wider than the plugin: GRAY/YUV/**RGB**, 8–16 bit integer **and
32-bit float**, against the plugin's YUV-integer-only. The per-plane metrics
run on each plane at its own resolution and the single-value ones on luma,
which is what libvmaf does — `float_ssim` is a luma number there too. On an RGB
clip they use all three channels instead.

RTX 3090, 24-thread host, VapourSynth R78, YUV420P8 (RGB24 for the last two),
end-to-end frames per second through `vspipe` — frame request, host→device
copy, kernel, frame properties:

| | 720p | 1080p | 4K |
|---|---:|---:|---:|
| `psnr` | 1102 | 775 | 389 |
| `ssim` | 1736 | 1324 | 552 |
| `ms_ssim` | 769 | 772 | 267 |
| `gmsd` | 1214 | 1110 | 448 |
| all four at once | 458 | 468 | 143 |
| `lpips` | 120 | 83 | 14 |
| `ssimulacra2` | 174 | 130 | 22 |

For scale: `ssimulacra2_rs` scores a 1448×1080 pair in 322 ms on this machine's
CPU. `python bench/bench_vapoursynth.py` regenerates this; `--device cpu` is
the other half of the picture.

Two things need saying:

- **LPIPS and SSIMULACRA 2 want real RGB** and refuse YUV rather than guess a
  matrix: `enc.resize.Bicubic(format=vs.RGBS, matrix_in_s="709")` first.
  SSIMULACRA 2 additionally wants sRGB-encoded values, which is what that
  conversion of ordinary video gives you, and it is **not symmetric** — the
  reference clip goes first.
- **This is a Python module, not a native plugin.** There is no `core.fa`
  namespace, because the metric behind it takes a torch tensor and a VapourSynth
  plugin cannot hand it one. Everything else about it behaves like a filter.

Logging is on `Metric` itself, in the plugin's four formats — 0 XML, 1 JSON,
2 CSV, 3 subtitle (MicroDVD, as libvmaf writes it) — written once the clip has
been read through, with the
per-frame scores and libvmaf's four pools (min, max, mean, shifted harmonic
mean):

```python
enc = fa_vs.Metric(ref, enc, ["psnr", "ssim"], log_path="scores.json", log_format=1)
```

Or skip the file and get the pools directly, which is the whole-encode case:

```python
fa_vs.pooled_scores(fa_vs.Metric(ref, enc, "ssim"))["float_ssim"]["mean"]
```

Pick where it runs with `accelerator`:

```python
fa_vs.Metric(ref, enc, "ssim")                        # auto: GPU if present
fa_vs.Metric(ref, enc, "ssim", accelerator="cpu")     # force CPU
fa_vs.Metric(ref, enc, "ssim", accelerator="gpu")     # require a GPU
fa_vs.Metric(ref, enc, "ssim", device="cuda:1")       # second card, or "mps"
```

`"gpu"` raises when there is no CUDA device rather than quietly falling back —
a script whose timings assume a card should stop, not run 40× slower. `device`
takes a torch device for what a word cannot express and wins over
`accelerator` when both are given. `bench/bench_vapoursynth.py` has the same
`--accelerator` switch.

`Metric` also takes `dtype`, `data_range`, `crop_border`,
`backend_hint`, and an `options` dict that forwards per-metric keywords —
`options={"ssim": {"win_size": 7}}`, or `{"psnr": {"eps": 1e-10}}` if a finite
number for an identical pair suits you better than `inf`.

## VMAF

`fa.vmaf` is libvmaf's **float** VMAF (`vmaf_float_v0.6.1` and friends),
transcribed from libvmaf 3.2 rather than approximated: the same filters and
mirror rules, the same float32 arithmetic in the same order, the same
`log2f` approximation, the same ADM border regions, the same float32
row-by-row accumulation, and the libsvm nu-SVR on top. It is not `adm_like`
(which is ADM-*inspired*); this one is the real thing. Every feature comes
out **bit-identical** to libvmaf's, on CPU and on CUDA (below).

The feature extraction runs in native kernels — the `fa_video_cpu` /
`fa_video_cuda` libraries CAMBI and XPSNR use, built without fast-math or
FMA contraction — one call per chunk of frames, multi-threaded (torch's
thread count) on the CPU. Wheels ship them prebuilt; a source install
compiles them once on first use (~13 s for the CPU library, ~25 s for the
CUDA one) and caches them under `FA_BUILD_DIR`. There is no `torch.compile`
and no per-frame-size compilation. Without a native library (`FA_NATIVE=0`,
or no compiler and no prebuilt binary) a plain PyTorch path computes the
same features, much more slowly (~4 fps at 1080p on the CPU).

```python
import frame_analytics as fa

# (N, 1, H, W) Y planes, N = time (frame 0 first) -- VMAF is a video metric:
# motion2 compares each reference frame with its neighbours.
score = fa.vmaf(ref_y, dist_y)                          # clip mean, like libvmaf's pooled mean
per_frame = fa.vmaf(ref_y, dist_y, reduction="none")    # (N,) float64
s, feats = fa.vmaf(ref_y, dist_y, return_features=True) # adm2, motion2, vif_scale0..3, ...

fa.vmaf(ref10, dist10, bit_depth=10)                    # uint16/int32 10-bit code values
fa.vmaf(ref_yuv444, dist_yuv444, yuv=True)              # (N, 3, H, W): channel 0 is Y
fa.vmaf(r, d, model="vmaf_float_4k_v0.6.1")             # or "vmaf_float_v0.6.1neg", or a .json path

# a batch of *unrelated* pairs (e.g. deduplication): score each pair as a
# one-frame clip of its own -- motion 0, nothing computed across the batch
fa.vmaf(refs, dists, data_range=255.0, pairs=True, reduction="none")

m = fa.VMAF(bit_depth=10)                               # streaming: carries the motion state
for r, d in chunks:                                     # any chunk length, incl. 1 frame
    m.update(r, d)                                      # scores of the frames that became final
m.flush(); m.compute()                                  # == fa.vmaf(all_r, all_d, reduction="none")
```

The features are public too: `fa.vmaf_vif` (`float_vif`, `vif_scale0..3`),
`fa.vmaf_adm` (`float_adm`: `adm2`, `adm_scale0..3`), `fa.vmaf_motion`
(`float_motion`: `motion2`, or raw `motion`), `fa.vmaf_features` (all of
them). In VapourSynth it is feature **27**:
`fa_vs.Metric(ref, dist, "vmaf")` writes `vmaf`, `adm2`, `motion2` and
`vif_scale0`…`3` to each frame, requesting the neighbouring reference frames
itself, so frame *n* gets exactly the score the whole clip would give it.

Input is the luma plane, read the way libvmaf's `picture_copy` reads it:
`Y / 2**(bit_depth-8) - 128` in float32, so 10-bit is scored in 8-bit units
as the `vmaf` CLI does. `bit_depth` defaults to 8 for `uint8` and is
required for wider integer types; float input is code values when
`bit_depth` is given, `0..data_range` (default 1.0) otherwise. RGB input
needs `luma="bt709"` (or `"bt601"`) and is then *not* what libvmaf scores
for a YUV encode. Frames must be at least 32×32. Long clips are processed in
chunks of ~8 1080p frames, so memory stays bounded.

The three libvmaf float models ship in the wheel
(`frame_analytics/weights/vmaf/`, BSD+Patent, Netflix — see
`weights/LICENSE.vmaf`); any other libvmaf `LIBSVMNUSVR` JSON model loads by
path. `enable_transform=` / `disable_clip=` are the CLI's model switches.

### Accuracy against libvmaf

Reference: libvmaf 3.2.1 built with `-Denable_float=true` (distribution
builds, including the `vmaf` CLI and ffmpeg's `libvmaf`, usually leave the
float extractors out), through its C API for full double precision, plus the
`vmaf` CLI on the same y4m files. `bench/validate_vmaf.py`: gradients+noise,
natural content (+noise, blur, JPEG-like 8×8 DCT blocking, sharpening),
white noise, flat frames, identical pairs; 97×131 (odd), 144×176, 240×352,
720×1280, 1080p and 2160p; 8 and 10 bit; all three models. Max |error| over
every frame of every clip (62 clips × 3 models), CPU and CUDA alike:

| | vif s0..s3 | adm2 | adm s0..s3 | motion, motion2 | VMAF (3 models) | vs the CLI |
|---|---|---|---|---|---|---|
| 0.9 (`torch.compile` path) | 0 | 7.4e-08 | 1.7e-07 | 0 | 1.6e-05 | 1.6e-05 |
| **now (native kernels)** | **0** | **0** | **0** | **0** | **7.1e-12** | 5.0e-07 |

Every feature of every frame is the same float as libvmaf's. The VMAF score
differs by ~1e-11 only because the SVM's double-precision sums are added in a
different order; the CLI column is the CLI's 6-decimal printing.

What it takes, besides libvmaf's own operation order and float32 row-by-row
sums: no FMA anywhere (`-ffp-contract=off`, `-fmad=false`, and the CUDA code
spells out every rounding with `__fmul_rn`-style intrinsics); double
precision exactly where libvmaf's C promotes to double (VIF's log arguments,
ADM's gain limit, and its `0.0333333351` / `0.0666666701` masking constants,
which are double literals); ADM's pooling through the C library's `powf`,
which in glibc is not correctly rounded; and ADM's `DIVS`, which on x86 is
`n * rcp_s(d)` — the SSE reciprocal *estimate* plus one Newton step. The CPU
kernels use that same instruction. The CUDA kernels use a copy of the host
CPU's estimate table (it depends on the top 11 mantissa bits on Intel; the
library checks the emulation against the instruction over a sweep of all
floats at first use and divides if it does not hold). Since the estimate is
vendor-specific, libvmaf's own ADM differs between Intel and AMD machines in
the last bit; the kernels match libvmaf run on the same machine. (On non-x86
hosts libvmaf divides, and so do the kernels.)

GA102-class GPUs run FP64 at 1/64 rate, so the CUDA kernels evaluate those
double expressions as float-float pairs and fall back to real doubles only
when the result lies within 2^-40 of a float rounding midpoint — checked
bit-exact against the double expressions on 4.3 billion inputs.

The torch fallback reproduces everything except `rcp_s` (it multiplies by an
exact `1/d`) and glibc's `powf` when the CPU library is missing: VIF and
motion stay exact, `adm*` within ~2e-7, VMAF within ~2e-5. `exact=False` sums
in float64 instead: closer to the true value, further from libvmaf (up to
~2e-5 on `vif_scale0` of large flat frames).

### Speed

1080p and 2160p, 8-bit, natural content with DCT blocking, input already
decoded and resident; `bench/bench_vmaf.py`. RTX 3090; i7-13700K (8P+8E,
24 threads). The libvmaf numbers are the same 3.2.1 float build as above
(meson defaults, `--threads 24`); the integer model is a different, cheaper
computation, listed for scale.

| | 1080p fps | 2160p fps |
|---|---:|---:|
| **frame_analytics CUDA**, 8 frames per call | **3820** | **1100** |
| frame_analytics CUDA, 1 frame per call (`VMAF.update`) | 1480 | |
| **frame_analytics CPU**, 16 threads | **394** | **73** |
| frame_analytics CPU, 1 frame per call | 313 | |
| `vmaf` CLI, float model, 24 threads † | 66 | 12.3 |
| ffmpeg `libvmaf`, float model, 24 threads † | 46 | |
| `vmaf` CLI, *integer* model (default), 24 threads † | 147 | |
| *0.10: CUDA, 8 frames per call* | *1980* | *470* |
| *0.10: CPU, 16 threads †* | *233* | *55* |
| *0.9 (`torch.compile` path): CUDA, 8 frames per call* | *586* | *143* |
| *0.9: CPU, 16 threads †* | *30* | |

† measured for 0.10, while another session's build loaded the CPU (load average
4–8). Our own rows are new and ran on a mostly idle machine, so compare them
with those only roughly. Alternated with 0.10 on a quiet machine, 8 frames of
1080p take 1.50 ms instead of 4.05 on CUDA (2.7×) and 19.4 instead of 34.7 on
the CPU (1.8×). torch's default 16 threads beat 24 on this hybrid CPU.

First-call latency, 8 frames of 1080p in a new process:

| | fresh caches | warm caches | another frame size |
|---|---:|---:|---:|
| **now, CPU** | 13 s (library build, once) | under 0.2 s | no extra cost |
| **now, CUDA** | 25 s (library build, once) | under 0.2 s | no extra cost |
| 0.9, CPU (`torch.compile`) | 48.5 s | 13.2 s | recompiles |
| 0.9, CUDA (`torch.compile`) | 41 s | 13.6 s | +39 s per size |

With a prebuilt wheel the "fresh" column is the "warm" one.

## CAMBI and XPSNR — video-coding metrics

Two metrics from encoder tuning, each a transcription of the implementation
people actually report numbers from, and reproducing it:

```python
fa.cambi(y, bit_depth=10, reduction="none")              # libvmaf 3.2.0 `cambi`
fa.cambi_full_reference(ref_y, dist_y, bit_depth=10)     # `cambi` with full_ref=true
fa.xpsnr([Y, U, V], [Y2, U2, V2], bit_depth=10, fps=50)  # ffmpeg `xpsnr` filter
```

**CAMBI** (Netflix's banding index, `libvmaf/src/feature/cambi.c`) takes the
luma plane, `(N, 1, H, W)`, `N` frames. Every libvmaf option is a keyword —
`enc_width`/`enc_height` (score an upscaled encode at the resolution it was
coded at: libvmaf's nearest-neighbour decimation, float32 position
accumulator included), `enc_bitdepth` (below 10 turns on the anti-dithering
filter), `window_size`, `topk`, `tvi_threshold`, `vis_lum_threshold`,
`max_log_contrast`, `eotf` (`"bt1886"`/`"pq"`), `max_val`, `high_res_speedup`;
`cambi_full_reference(..., src_width=, src_height=, return_components=True)`
gives libvmaf's three outputs, `cambi`, `cambi_source`, `cambi_full_reference`.
uint8 is 8-bit; other integer dtypes need `bit_depth`; float input is `[0, 1]`
quantised to `bit_depth`.

**XPSNR** (Helmrich et al., `libavfilter/vf_xpsnr.c`) takes `(N, C, H, W)` or
a list of per-plane `(N, 1, h, w)` tensors (subsampled chroma), where `N` is
**time**: each frame's temporal activity comes from the original's previous one
(below 32 fps) or two (32 fps and up, as ffmpeg decides from the integer frame
rate). The first argument is the original — ffmpeg's *first* input — whose
activity weights the error. It returns per-frame `xpsnr_y/u/v`;
`return_pooled=True` adds ffmpeg's end-of-run averages and its `minimum`
across planes. `fa.XPSNR(bit_depth=, fps=)` is the streaming form: chunks of a
clip give exactly the one-pass numbers, and `.pooled()` is the end-of-run line.
`temporal=False` is the spatial-only form for single images.

### Accuracy

Checked by `bench/validate_cambi_xpsnr.py`, which writes synthetic y4m clips,
runs `vmaf --feature cambi` (libvmaf 3.2.0) and `ffmpeg -lavfi xpsnr`
(FFmpeg n9.1), parses their per-frame output and compares it with what this
library prints for the same frames — as strings, at the precision the tools
print:

| | cases | content | agreement |
|---|---:|---|---|
| CAMBI, CPU kernel | 133 | banded / smooth / dithered ramps, dark bands, radial bands, sky gradients, texture, noise, flat; 8/10/12/16-bit; 217×333 … 3840×2160; every option; encode-resolution decimation; full reference | **133/133 identical** to vmaf's 6 decimals (max \|Δ\| 4.9e-7 = print rounding) |
| CAMBI, CUDA kernel | 133 | same | **133/133 identical** |
| XPSNR, CPU and CUDA | 55 | texture, banded, noise; 8/10/12-bit; 4:2:0, 4:2:2, 4:4:4; 64×48 … 3840×2160 (both high-pass modes), odd sizes, 24–60 fps (both temporal orders), identical frames | **55/55 identical** to ffmpeg's per-frame metadata (`%f` of a float32), its stats file (`%.4f`) and its sequence averages |

CAMBI's histogram and c-value stages are integer arithmetic plus one float32
multiply, done the way libvmaf does them, so the per-scale c-value maps are
bit-identical; the only freedom left is the order of the float64 top-k sum
(libvmaf's follows its quick-select), worth ~1e-16. XPSNR's block statistics
are integers and its weights the same double expressions in ffmpeg's order.

Reproduced on purpose, because they are what the tools compute: XPSNR's
frame 0 sees an all-zero previous frame (so it is weighted by its own
magnitude); above 2048×1152 a border block whose active width is ≤ 12 gets no
spatial activity (ffmpeg discards its scalar fallback's result); CAMBI never
upscales to `enc_width`. Not reproduced: above 2048×1152 with an odd width or
height, ffmpeg's 2×2 gathers read one sample past the plane, where it holds
whatever the frame buffer's padding holds — 0 here.

### Speed

`python bench/bench_cambi_xpsnr.py` — 8 resident frames per call against the
CLI tools on a y4m of the same content (dusk-sky gradient with 8-bit banding
over a textured horizon), RTX 3090 / 24-thread CPU, frames per second:

| fps, 8 frames per call | CAMBI 1080p | CAMBI 4K | XPSNR 1080p | XPSNR 4K |
|---|---:|---:|---:|---:|
| **frame_analytics, CUDA** | **23 900** | **5 900** | **22 100** | **9 200** |
| **frame_analytics, CPU**, 16 threads | **2 290** | **1 100** | **5 520** | **1 130** |
| frame_analytics, CPU, 1 thread | 1 210 | 288 | 1 810 | 181 |
| libvmaf 3.2.0 `vmaf --threads 24` ¹ | 283–362 | 58–88 | — | — |
| libvmaf `--threads 1` ¹ | 79–127 | 27–29 | — | — |
| ffmpeg n9.1 `-lavfi xpsnr` (single-threaded filter) ¹ | — | — | 166–241 | 39–63 |

¹ measured for 0.10, while another workload shared the machine; each range spans
separate runs. The tools also read their y4m, a small part of their time.

The CUDA rows are medians of 200 calls (`--rounds 200`): with the default five
the 1080p figures came out 5× lower, most likely because the card was still
raising its clocks. CAMBI's speed
depends on the content, since only pixels in smooth areas get a c-value.

On CUDA, CAMBI is one pass per scale (conversion, spatial mask and mode filter
together), one launch for the c-values of every scale and frame, and a radix
selection for the pooled maximum. libvmaf slides one histogram per image column;
here a warp slides 32 of them, and updates them by popcounts of bit masks. The
CPU kernel is libvmaf's algorithm with whole runs of equal pixels entering and
leaving the histograms at once. XPSNR is a single launch per plane without any
intermediate. Without either library, a portable torch path computes the same
numbers, far more slowly.

## Install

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
`backend_hint="torch"` / `"native"` forces either. On Windows the MSVC build
environment is located automatically.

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

## API

Every metric takes `reduction` (`"mean"` → scalar, `"none"` → per-image `(N,)`)
and `data_range`; most take `dtype`, `luma` and `crop_border` (see
[Reporting conventions](#reporting-conventions)), and those with a kernel
`backend_hint`.

```python
mse        (x, y, *, reduction="mean", dtype=None, out_dtype=torch.float64,
            luma=None, crop_border=0)
psnr       (x, y, *, data_range=None, eps=0.0, ...)
ssim       (x, y, *, data_range=None, win_size=11, sigma=1.5, K=(0.01, 0.03),
            return_map=False, downsample=False, backend_hint="auto", ...)
ms_ssim    (x, y, *, data_range=None, win_size=11, sigma=1.5, K=(0.01, 0.03),
            weights=MS_SSIM_WEIGHTS, backend_hint="auto", ...)
gmsd       (x, y, *, data_range=None, T=None, eps=None, downsample=True,
            return_map=False, backend_hint="auto", ...)
gms        (x, y, ...)                      # mean of the same map
lpips      (x, y, *, net="alex", data_range=None, return_map=False,
            allow_tf32=False, ...)
ssimulacra2(orig, dist, *, data_range=None, reduction="mean", dtype=None,
            crop_border=0)               # sRGB in, 0..100 out, higher is better
butteraugli(orig, dist, *, data_range=None, pnorm=None, intensity_target=80.0,
            hf_asymmetry=1.0, xmul=1.0, linear=False, return_map=False, ...)
cvvdp      (ref, dist, *, display="standard_4k", ppd=None, fps=None,
            data_range=None, ...)        # fps=None: N images; fps: one clip
l1         (x, y, ...)
charbonnier(x, y, *, eps=1e-3, ...)         # mean sqrt(d^2 + eps^2)
huber      (x, y, *, delta=1.0, ...)        # matches torch.nn.HuberLoss
ms_gmsd    (x, y, ...)                      # multi-scale GMSD (Zhang et al. 2017)
vifp       (x, y, ...)                      # visual information fidelity, pixel domain
iw_ssim    (x, y, ...)                      # information-weighted SSIM (Wang & Li 2011)
dss        (x, y, ...)                      # DCT subband similarity (Balanov et al. 2015)
nlpd       (x, y, ...)                      # normalized Laplacian pyramid distance
fsim       (x, y, *, chromatic=False, return_map=False, ...)  # feature similarity (Zhang et al. 2011)
fsimc      (x, y, ...)                      # fsim(..., chromatic=True)
srsim      (x, y, *, downsample=True, ...)  # spectral-residual similarity, luma
srsimc     (x, y, *, chroma_weight=..., ...)  # SR-SIM with a YIQ chroma term
vsi        (x, y, ...)                      # visual saliency-induced index
mdsi       (x, y, ...)                      # mean deviation similarity (lower is better)
haarpsi    (x, y, ...)                      # Haar wavelet similarity
adm_like   (x, y, *, wavelet="haar", ...)   # detail-loss style score (not VMAF)
psnr_hvs   (x, y, *, data_range=None, eps=0.0, reduction="mean")  # PSNR-HVS (Egiazarian et al.)
psnr_hvs_m (x, y, ...)                      # PSNR-HVS-M (Ponomarenko et al.)
mse_hvs, mse_hvs_m (x, y, ...)              # the CSF-weighted MSE inside each
ciede2000  (x, y, *, kL=1, kC=1, kH=1, return_map=False, ...)  # CIEDE2000 (sRGB in)
flip       (x, y, *, ppd=67.0, ...)         # FLIP difference evaluator (sRGB in)
scielab    (x, y, *, ppd=30.0, ...)         # spatial CIELAB difference (sRGB in)
rgb_to_luma(t, mode="bt601", *, data_range=None, dtype=None)

# video: (N, C, H, W) with N = time
vmaf       (ref, dist, *, model="vmaf_float_v0.6.1", bit_depth=None, yuv=False,
            luma=None, data_range=None, reduction="mean", enable_transform=False,
            disable_clip=False, return_features=False, exact=True, pairs=False)
vmaf_features(ref, dist, ...)               # every float VMAF feature, {name: (N,)}
vmaf_vif   (ref, dist, ...)                 # (N, 4) vif_scale0..3
vmaf_adm   (ref, dist, *, return_scales=False, ...)   # adm2 (+ adm_scale0..3)
vmaf_motion(ref, *, motion2=True, ...)      # motion of the reference alone
cambi      (x, *, bit_depth=None, enc_width=None, enc_height=None,
            enc_bitdepth=None, window_size=65, eotf="bt1886", ...)  # no-reference
cambi_full_reference(ref, dist, *, src_width=None, src_height=None,
            return_components=False, ...)
xpsnr      (ref, dist, *, bit_depth=None, fps=None, temporal=True,
            state=None, return_pooled=False)   # {"xpsnr_y": (N,), ...}

# helpers
srgb_to_lab, delta_e_00, sdsp_saliency, gcs_map, effective_depth,
available_cvvdp_displays, cvvdp_display,
available_nets, lpips_weights_path, available_vmaf_models, load_vmaf_model,
set_compile_enabled, backend_status
```

`lpips` has no `backend_hint`: scores come from a native kernel where there is
one, gradients and maps from cuDNN convolutions plus a `torch.compile`d tail.
`fa.available_nets()` lists the trunks
present in the install and `fa.lpips_weights_path()` says where they came from.

`data_range` defaults to 255 for integer input, 1.0 for float. `downsample=True`
on `ssim` applies MATLAB `ssim.m`'s automatic box-downsample (off by default, as
in `ssim_index.m` and every PyTorch library); on `gmsd` it is the paper's 2×
prefilter and is *on* by default.

`ssimulacra2` is the odd one out on two counts: it takes **sRGB-encoded** input
(it linearises and converts to XYB itself, so linear-light data scores
something else), and it is *not symmetric* — the first argument is the
original, because two of its three error maps distinguish "the distortion added
an edge" from "the distortion removed one". No `luma` (it needs all three
channels) and no `backend_hint` yet.

Every metric has a module form (the table in [Metrics](#metrics) names them)
that caches what it can. All of them expose `.loss()` except `MSE` and `PSNR`
(use `L1`, or `MSE` itself), `PSNR_HVS`/`PSNR_HVS_M`, `SSIMULACRA2`, whose final
power law has an unbounded derivative at the perfect-match point, and the
scoring-only `VMAF`, `CAMBI` and `XPSNR`, which instead carry state across
calls so a clip can be fed in chunks:

```python
crit = fa.SSIM(data_range=1.0)
loss = crit.loss(pred, target)     # 1 - SSIM, fused backward on CUDA float32
loss.backward()

sm = fa.StreamingMetrics((1, 3, 1080, 1920), device="cuda", dtype=torch.uint8,
                         metrics=("psnr", "ssim", "ms_ssim", "gmsd"))
for ref, dist in frames:
    out = sm.update(ref, dist)     # one graph replay, all four metrics
```

`StreamingMetrics` accepts any of the image metrics — `mse`, `psnr`, `ssim`,
`ms_ssim`, `gmsd`, `gms`, `l1`, `charbonnier`, `huber`, `lpips`,
`ssimulacra2`, `ms_gmsd`, `vifp`, `iw_ssim`, `dss`, `nlpd`, `fsim`, `srsim`,
`vsi`, `mdsi`, `haarpsi`, `adm_like`, `psnr_hvs`, `psnr_hvs_m`, `ciede2000`,
`flip`, `scielab`, `butteraugli`, `butteraugli_3norm`, `cvvdp` (per frame); they all capture into the same CUDA graph, so scoring a
frame on ten metrics is still one replay. LPIPS is
capturable because the trunk is loaded and moved to the device during the
pre-capture warm-up, leaving kernels and nothing else inside the captured
region.

## License

Apache 2.0 — except the bundled LPIPS weights, which carry their upstream BSD
terms; see [`frame_analytics/weights/`](frame_analytics/weights/). The bundled
libvmaf VMAF models are BSD+Patent (Netflix), `weights/LICENSE.vmaf`; the
ColorVideoVDP parameters and display models are MIT, `weights/LICENSE.cvvdp`;
`butteraugli.py` is ported from libjxl, BSD-3-Clause, `weights/LICENSE.libjxl`.

Mantiuk, Hanji, Ashraf, Asano, Chapiro. *ColorVideoVDP: A visual difference
predictor for image, video and display distortions.* ACM TOG 43(4), 2024.

Wang, Bovik, Sheikh, Simoncelli. *Image Quality Assessment: From Error
Visibility to Structural Similarity.* IEEE TIP 13(4), 2004.

Zhang, Isola, Efros, Shechtman, Wang. *The Unreasonable Effectiveness of Deep
Features as a Perceptual Metric.* CVPR 2018.

