# frame_analytics

**Thirty-two image and video quality metrics for PyTorch, each with its own
native CUDA and CPU kernel.** PSNR, SSIM, LPIPS, SSIMULACRA 2, Butteraugli,
ColorVideoVDP, VMAF and [25 more](#every-metric), behind one import.

```bash
pip install frame-analytics        # uses the PyTorch you already have
```

```python
import frame_analytics as fa

fa.ssim(a, b)            # (N, C, H, W) tensors, CPU or CUDA, uint8 to float64
fa.ssimulacra2(a, b)
fa.vmaf(ref_y, dist_y)   # clips: N is time
```

![Speedup of every metric over version 0.10, with frames per second](https://raw.githubusercontent.com/NevermindNilas/frame_analytics/main/bench/figures/speedup.png)

## Why this one

- **Fast.** At 1080p, SSIM runs 54× faster than pytorch-msssim on the GPU and
  95× on the CPU. On the GPU, SSIMULACRA 2 scores 4,700 frames a second,
  ColorVideoVDP 3,900, and VMAF 5,300 in batches of eight.
- **Tiny.** SSIM on eight 1080p frames needs 0.35 MiB of GPU memory beyond its
  input, where pytorch-msssim, piq, kornia and torchmetrics need 2,250 to 4,390. Most metrics need under
  30 MiB per 1080p pair.
- **Accurate.** In our accuracy test SSIM on CUDA is within 3e-9 of a float64
  reference; the nearest PyTorch library, pytorch-msssim, is at 1e-7. VMAF's
  features match libvmaf bit for bit, and CAMBI and XPSNR match libvmaf and
  ffmpeg to every digit they print.
- **Complete.** Pixel, structural, perceptual, colour, learned and video metrics
  behind one import and one calling style, instead of a package for each.
- **Easy to install.** No compiler, no torchvision, no download on first use: the
  kernels and the LPIPS weights are in the wheel, and each platform's one wheel
  fits every Python and PyTorch version.
- **Trains too.** Every image metric is differentiable. SSIM, MS-SSIM, GMSD and
  the pixel losses have a native CUDA backward.

### Against other libraries

1080p RGB, ms per call issued back to back, fastest of five runs, on an RTX 3090
and an i7-13700K with 16 threads. In brackets, how many times longer it takes
than frame_analytics.

frame_analytics reads the frames as uint8, the others as float32, converted
beforehand. That matters most for PSNR on the GPU, where our own float32 time is
about twice our uint8 time.

| CUDA | SSIM | MS-SSIM | GMSD | PSNR |
|---|---:|---:|---:|---:|
| **frame_analytics** | **0.075** | **0.150** | **0.032** | **0.021** |
| pytorch-msssim | 4.09 (54×) | 5.96 (40×) | — | — |
| kornia | 4.75 (63×) | — | — | 0.127 (6×) |
| torchmetrics | 5.77 (77×) | — | — | 0.208 (10×) |
| piq | 5.57 (74×) | 7.94 (53×) | 1.13 (36×) | 0.487 (24×) |

| CPU | SSIM | MS-SSIM | GMSD | PSNR, 1 channel |
|---|---:|---:|---:|---:|
| **frame_analytics** | **1.16** | **1.58** | **0.112** | **0.017** |
| pytorch-msssim | 111 (95×) | 133 (84×) | — | — |
| kornia | 45.1 (39×) | — | — | 0.184 (11×) |
| torchmetrics | 90.1 (78×) | — | — | 0.313 (19×) |
| piq | 96.7 (83×) | 128 (81×) | 7.96 (71×) | 0.783 (47×) |
| OpenCV | — | — | — | 0.053 (3×) |

| | frame_analytics | reference tool | |
|---|---:|---:|---|
| LPIPS, CUDA | 1.9 ms | 15.8 ms | `lpips` package ¹ |
| ColorVideoVDP, CUDA | 0.26 ms | 21.3 ms | `pycvvdp` ¹ |
| VMAF, CPU | 394 fps | 66 fps | `vmaf` CLI, float model, 24 threads ¹ |
| CAMBI, CPU | 2,290 fps | 283–362 fps | `vmaf` CLI, 24 threads ¹ |
| XPSNR, CPU | 5,520 fps | 166–241 fps | ffmpeg, single-threaded filter ¹ |

¹ The reference tool was timed for an earlier release on the same hardware, the
CPU ones while the machine was also busy, so read those ratios as approximate.
The command-line tools' times include starting up and reading the clip; our frames
were in memory. `vmaf`'s default integer model, a cheaper computation, ran at
147 fps. These clips differ from those of the table below, and XPSNR is scored on
all three planes here, so our figures differ too.

`python bench/bench_versus.py cuda` repeats the first table, and `cpu` the second.

The closest rival is [fused-ssim](https://github.com/rahul-goel/fused-ssim), a CUDA
SSIM loss that is also a single kernel. On float32 frames we score 1.5–3.5× faster
than it (0.043 ms against 0.115 for one 1080p channel), and a training step is
1.4–1.9× faster, except on a single 512×512 frame, where fused-ssim wins.

[vship](https://codeberg.org/Line-fr/Vship) is the fast GPU library for the
perceptual metrics. Frames per second against vship 5.1.2 (CUDA), uint8 RGB frames in
host memory, upload included, each at its best thread count, vship timed by its own
C++ speed test:

| | 1080p | vship | | 4K | vship | |
|---|---:|---:|---:|---:|---:|---:|
| SSIMULACRA 2 | **1,920** | 1,190 | 1.6× | **482** | 239 | 2.0× |
| Butteraugli | **1,360** | 189 | 7.2× | **356** | 45 | 7.9× |
| ColorVideoVDP, clip | **874** | 309 | 2.8× | **244** | 50 | 4.9× |

With one caller each and the frames already on the GPU, as a decoder or a model leaves
them, the lead is 4–10×. At these speeds vship's process takes 1.6 to 6 times our VRAM,
and ours takes 3.7 to 4.4 times its RAM: 0.9–1.2 GiB, most of it PyTorch. vship also
runs on AMD and Intel GPUs, which we don't. `bench/bench_vship.py` has the
comparison.

## Every metric

Frames scored per second at 1080p, uint8, frames already decoded and in the
device's own memory (CUDA figures leave out the upload).
Image metrics score one RGB pair per call, waiting for each result. VMAF, CAMBI
and XPSNR score the luma plane. "vs 0.10" is the speedup over version 0.10,
measured alternately on the same machine. ↑ higher is better, ↓ lower is better.

| Metric | Function | Better | CUDA fps | vs 0.10 | CPU fps | vs 0.10 | GPU memory, MiB (0.10) |
|---|---|:-:|---:|---:|---:|---:|---:|
| **Pixel** | | | | | | | |
| MSE | `mse` | ↓ | **32,800** | 1.1× | **46,200** | 1.8× | 0 (0) |
| PSNR | `psnr` | ↑ | **31,900** | 1.1× | **40,500** | 1.5× | 0 (0) |
| L1 | `l1` | ↓ | **31,900** | 1.1× | **40,100** | 5.0× | 0 (0) |
| Charbonnier | `charbonnier` | ↓ | **30,500** | 1.2× | **7,160** | 2.2× | 0 (0) |
| Huber | `huber` | ↓ | **31,400** | 1.1× | **28,500** | 7.8× | 0 (0) |
| **Structural** | | | | | | | |
| SSIM | `ssim` | ↑ | **11,100** | 1.8× | **801** | 1.6× | 0 (0) |
| MS-SSIM | `ms_ssim` | ↑ | **5,950** | 2.0× | **594** | 2.1× | 8.2 (15) |
| IW-SSIM | `iw_ssim` | ↑ | **1,570** | 19× | **153** | 18× | 24 (632) |
| DSS | `dss` | ↑ | **18,100** | 15× | **3,340** | 45× | 2.8 (56) |
| **Gradient and feature** | | | | | | | |
| GMSD | `gmsd` | ↓ | **21,500** | 1.2× | **10,700** | 2.3× | 0 (0) |
| GMS | `gms` | ↑ | **21,500** | 1.2× | **8,600** | 2.0× | 0 (0) |
| MS-GMSD | `ms_gmsd` | ↓ | **19,300** | 17× | **2,520** | 15× | 3.0 (24) |
| MDSI | `mdsi` | ↓ | **26,900** | 7.9× | **9,690** | 74× | 0.5 (57) |
| FSIM | `fsim` | ↑ | **5,680** | 9.2× | **551** | 13× | 28 (93) |
| FSIMc | `fsimc` | ↑ | **5,560** | 14× | **526** | 17× | 30 (125) |
| SR-SIM | `srsim` | ↑ | **16,600** | 9.8× | **4,010** | 32× | 1.4 (80) |
| SR-SIMc | `srsimc` | ↑ | **15,600** | 18× | **3,610** | 42× | 3.4 (100) |
| VSI | `vsi` | ↑ | **13,700** | 10× | **2,310** | 31× | 6.5 (96) |
| HaarPSI | `haarpsi` | ↑ | **21,500** | 13× | **3,520** | 49× | 0 (96) |
| **Information and pyramid** | | | | | | | |
| VIFp | `vifp` | ↑ | **3,370** | 13× | **317** | 11× | 16 (284) |
| NLPD | `nlpd` | ↓ | **6,940** | 23× | **840** | 52× | 15 (204) |
| ADM-like | `adm_like` | ↑ | **22,200** | 17× | **4,200** | 37× | 0.8 (132) |
| **DCT / HVS** | | | | | | | |
| PSNR-HVS | `psnr_hvs` | ↑ | **28,300** | 11× | **5,870** | 35× | 0 (104) |
| PSNR-HVS-M | `psnr_hvs_m` | ↑ | **24,100** | 15× | **2,410** | 20× | 0 (104) |
| **Colour** | | | | | | | |
| CIEDE2000 | `ciede2000` | ↓ | **15,200** | 8.9× | **737** | 38× | 0 (120) |
| S-CIELAB | `scielab` | ↓ | **4,760** | 12× | **285** | 20× | 0 (153) |
| FLIP | `flip` | ↓ | **4,780** | 11× | **258** | 22× | 0 (184) |
| **Learned and perceptual** | | | | | | | |
| LPIPS | `lpips` | ↓ | **573** | 4.3× | **51** | 9.5× | 110 (227) |
| SSIMULACRA 2 | `ssimulacra2` | ↑ | **4,720** | 13× | **319** | 19× | 16 (286) |
| Butteraugli | `butteraugli` | ↓ | **1,290** | 9.4× | **69** | 21× | 80 (415) |
| ColorVideoVDP | `cvvdp` | ↑ | **3,860** | 21× | **234** | 15× | 16 (163) |
| **Video, 8 frames per call** | | | | | | | |
| ColorVideoVDP, clip | `cvvdp(fps=)` | ↑ | **2,600** | 13× | **138** | 18× | 152 (988) |
| VMAF | `vmaf` | ↑ | **5,340** | 2.7× | **412** | 1.8× | 96 (416) |
| CAMBI | `cambi` | ↓ | **24,100** | 8.8× | **7,380** | 17× | 74 (319) |
| XPSNR | `xpsnr` | ↑ | **31,500** | 24× | **14,400** | 20× | 0.1 (645) |

The ones near 1× were native already, and on the GPU their time is spent reading
the frames. CAMBI's speed depends on the content: this clip has no banding, and a
banded sky ran at 2,290 fps on the CPU. Other sizes and float32 are in
[`bench/NATIVE_KERNELS.md`](https://github.com/NevermindNilas/frame_analytics/blob/main/bench/NATIVE_KERNELS.md); definitions, ranges
and papers are in [Metrics](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/metrics.md).

## Using it

```python
import torch, frame_analytics as fa

a = torch.randint(0, 256, (8, 3, 1080, 1920), dtype=torch.uint8, device="cuda")
b = torch.randint(0, 256, (8, 3, 1080, 1920), dtype=torch.uint8, device="cuda")

fa.psnr(a, b)                          # mean over the batch
fa.ssim(a, b, reduction="none")        # one score per image, (8,)
fa.ssim(a, b, return_map=True)         # the map, (8, 3, 1070, 1910)
fa.lpips(a, b)                         # weights included
fa.butteraugli(a, b, pnorm=3)          # reference first, sRGB in

# the luma, border-cropped convention of the super-resolution literature
fa.psnr(a, b, luma="matlab", crop_border=4)
```

**As a loss**

```python
crit = fa.MSSSIM(data_range=1.0)
loss = 0.84 * crit.loss(pred, target) + 0.16 * fa.l1(pred, target)
loss.backward()
```

**On video**

```python
fa.vmaf(ref_y, dist_y)                       # libvmaf's float VMAF
fa.cambi(dist_y)                             # banding, no reference needed
fa.xpsnr(ref_yuv, dist_yuv, fps=24)          # ffmpeg's XPSNR, per plane
fa.cvvdp(ref_rgb, dist_rgb, fps=24)          # one JOD score for the clip

m = fa.StreamingMetrics((1, 3, 1080, 1920), device="cuda", dtype=torch.uint8,
                        metrics=("psnr", "ssim", "ssimulacra2"))
for ref, dist in frames:
    scores = m.update(ref, dist)             # one CUDA graph replay per frame
```

There is a [VapourSynth filter](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/vapoursynth.md) with every metric too:
`fa_vs.Metric(ref, enc, ["psnr", "ssim", "vmaf"])`.

## Good to know

- `data_range` defaults to 255 for integer input and 1.0 for float.
- SSIMULACRA 2, Butteraugli and ColorVideoVDP are not symmetric: the reference
  goes first.
- The new kernels only score. Gradients of the perceptual metrics run through
  `torch.compile`, which takes a while on the first step at each size. For a few
  gradients, call `fa.set_compile_enabled(False)` first.
- Scores are computed in float32. float64 input stays float64 and, outside the
  pixel metrics, runs in PyTorch.
- Without a matching wheel, the kernels compile on first use; without a compiler,
  the same scores come from PyTorch, more slowly. On GPUs before Ampere (RTX 20
  series and older) LPIPS, S-CIELAB and FLIP also run in PyTorch.
- `cv2.PSNR` is still faster on a single small frame: 0.006 ms against 0.008 for
  one 512×512 channel.
- PyTorch ≥ 2.0 is required but not installed for you, so an existing CUDA build
  is never replaced. `pip install frame-analytics[torch]` takes the one from PyPI.

## Documentation

| | |
|---|---|
| [Metrics](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/metrics.md) | what each one measures, its range and paper; LPIPS, SSIMULACRA 2, Butteraugli and ColorVideoVDP in depth |
| [API](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/api.md) | every signature, module forms, streaming, reporting conventions |
| [Video](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/video.md) | VMAF, CAMBI and XPSNR against libvmaf and ffmpeg |
| [Training](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/training.md) | losses, mixed precision, second derivatives |
| [Performance](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/performance.md) | speed and memory against other libraries, and where it doesn't win |
| [Accuracy](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/accuracy.md) | errors against float64 references |
| [VapourSynth](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/vapoursynth.md) | the filter, its features and logging |
| [Building](https://github.com/NevermindNilas/frame_analytics/blob/main/docs/building.md) | wheels, compiling from source, benchmarks and tests |

## License

Apache 2.0 — except the bundled LPIPS weights, which carry their upstream BSD
terms; see [`frame_analytics/weights/`](https://github.com/NevermindNilas/frame_analytics/blob/main/frame_analytics/weights/). The bundled
libvmaf VMAF models are BSD+Patent (Netflix), `weights/LICENSE.vmaf`; the
ColorVideoVDP parameters and display models are MIT, `weights/LICENSE.cvvdp`;
`butteraugli.py` is ported from libjxl, BSD-3-Clause, `weights/LICENSE.libjxl`.

Mantiuk, Hanji, Ashraf, Asano, Chapiro. *ColorVideoVDP: A visual difference
predictor for image, video and display distortions.* ACM TOG 43(4), 2024.

Wang, Bovik, Sheikh, Simoncelli. *Image Quality Assessment: From Error
Visibility to Structural Similarity.* IEEE TIP 13(4), 2004.

Zhang, Isola, Efros, Shechtman, Wang. *The Unreasonable Effectiveness of Deep
Features as a Perceptual Metric.* CVPR 2018.
