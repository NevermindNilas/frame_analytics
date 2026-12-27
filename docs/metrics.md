# Metrics

## The list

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
| VMAF | `vmaf` | `VMAF` | ↑ 0–100 | libvmaf float VMAF, features bit-identical; `vmaf_vif`, `vmaf_adm`, `vmaf_motion`, `vmaf_features` — see [VMAF](video.md#vmaf) |
| CAMBI | `cambi`, `cambi_full_reference` | `CAMBI` | ↓ 0 = no banding | libvmaf's banding index, no-reference; luma — see [CAMBI and XPSNR](video.md#cambi-and-xpsnr--video-coding-metrics) |
| XPSNR | `xpsnr` | `XPSNR` | ↑ dB, per plane | ffmpeg's `xpsnr` filter, bit-identical; streaming module |

Where they run:

- **Native fused kernels** (C ABI, CPU and CUDA) score all thirty-two, from
  uint8, float16, bfloat16 and float32 input (the pixel metrics from float64
  too), with no `torch.compile` step. Every one has a portable PyTorch path that
  returns the same numbers to float rounding; it also serves other float64 input,
  difference maps, and the few parameters, frame sizes and older GPUs a kernel
  does not cover, listed in [`bench/NATIVE_KERNELS.md`](../bench/NATIVE_KERNELS.md).
- **Gradients**: every image metric. SSIM, MS-SSIM, GMSD and the pixel losses
  have a native backward on CUDA; the others go through autograd over the
  PyTorch path, `torch.compile`d, at a one-off compile cost per input shape —
  see the last caveat under [Training](training.md). VMAF, CAMBI and XPSNR are
  scoring-only.
- **`StreamingMetrics`** (one CUDA-graph replay per frame) takes any of the 29
  image metrics; **VapourSynth** exposes all thirty-two — see the
  [feature table](vapoursynth.md).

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
[`frame_analytics/weights/`](../frame_analytics/weights/) for provenance and the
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
