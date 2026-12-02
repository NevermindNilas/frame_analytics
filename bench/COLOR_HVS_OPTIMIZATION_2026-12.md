# Colour / HVS metric optimization, 2026-12-01

## Scope and measurement

Modules: `adm.py` (`adm_like`, Haar and `db2_like`), `psnrhvs.py`
(PSNR-HVS / -M), `ciede2000.py`, `flip.py`, `scielab.py`, and the
VapourSynth filter plumbing in `vapoursynth.py`. Baseline is the 0.8.0
tree (`5545fcf`); every number below is a paired A/B against the pristine
modules of that commit, loaded side by side in one process with separate
compile caches (`bench/ab_color_hvs.py`, built on
`bench_perf_metrics.load_snapshot`).

Machine: CachyOS, Python 3.14.6, PyTorch 2.15.0+cu132, RTX 3090 (shared with
other sessions, serialized by `gpu_coord.lock`), 8 PyTorch CPU threads.
Protocol: inputs from `bench_perf_metrics.make_inputs`, float32, warm
(3 warm-up calls per arm), 15 samples per arm, each sample ~20 ms of
back-to-back calls of one arm, arm order shuffled per sample (seeded).
Reported: per-arm median, median of the per-sample ratios new/ref and its 95%
bootstrap CI (2000 resamples). `bwd` = forward + `backward()` w.r.t. the
distorted image. Peak = extra CUDA `max_memory_allocated` of one call. Each
final CUDA row ran in a fresh process with one shape (no recompile
interaction).

**CPU numbers were measured under load**: another session ran an Android
emulator plus Gradle/C++ builds for most of this work. They are paired and
interleaved, decisions rest on the paired ratio, and absolute milliseconds
are inflated and not comparable with the 2026-09 reports.

## Identity fix, 2026-12-02 (supersedes the CUDA numbers below)

The CIEDE2000, FLIP and S-CIELAB changes broke an invariant on CUDA: the
same image as reference and distorted no longer scored exactly 0
(`scielab(x, x)` ≈ 2e-6 for 64×64 float RGB, failing `test_identity`).
A sweep over 5 shapes × uint8/float32/float16 × 3 seeds × {mean, none, map,
autograd} found 165/165 non-zero S-CIELAB cases, 165/165 FLIP, 71/165
CIEDE2000 on CUDA; 0.8.0 and the CPU paths were exactly 0.

Cause: the fused tails computed both images' per-pixel quantities (Lab,
Hunt-Lab, feature magnitudes) inside the kernel that differences them, as
two expression trees. Triton compiles with FP contraction on, so
`a*b - c` became an fma on one side of a difference and not the other
(e.g. `a1 - a2` with `a = 500*(fx - fy)`). A second, rarer source showed
up on CPU in a first fix attempt that ran the per-image region once over the
`[ref; dist]` stack: Inductor's CPU vector loop ends in a scalar remainder
whose `pow` can differ from the vectorised one by an ulp, so pixels of the
two images falling in different parts of one loop could differ (1 of 45
S-CIELAB CPU configurations).

Fix (two rules, documented at the top of each fused section): per-image
quantities are the *output* of a compiled region (materialised) before a
second region differences them; on CPU those regions are called once per
image (same loop for both), on CUDA once over the stack (Triton runs the
same instructions for every element). Multi-plane results are returned as
tuples: a concatenated output made Inductor recompute shared work per
plane (S-CIELAB's Lab region re-ran all seven column filters per output,
7.5 ms per image at 1080p, until the opponent sums got their own region).

`tests/test_new_metrics.py::test_colour_identity_is_exactly_zero` asserts
`count_nonzero == 0` for all three metrics on CPU and CUDA, compiled and
eager, uint8/float32/float16, four shapes, mean/none/map and autograd. It
fails on the pre-fix code (6 S-CIELAB/FLIP and 2 CIEDE2000 CUDA cases) and
passes after (36/36). After the fix: CPU suites (new_metrics,
new_metric_regressions, perf_regressions, vapoursynth, metrics) 177 passed,
36 skipped; CUDA `test_new_metrics -k cuda` 62 passed, and
regressions/perf_regressions/vapoursynth 157 passed (the environment-only
VapourSynth subprocess test deselected, as before). Accuracy against float64 and the 0.8.0 modules is
unchanged (`truth_quantiles` identical bands; `check_perf_metrics` CPU
ciede2000/scielab 64/0, flip as before).

Cost on CUDA, paired A/B, ratio fixed/pre-fix (95% CI) and fixed/0.8.0:

| CUDA | fixed vs pre-fix | fixed vs 0.8.0 | fixed ms | peak MiB (fixed) |
| --- | --- | --- | ---: | ---: |
| ciede2000 256² fwd | 1.093 (1.091–1.722) | 0.367 | 0.247–0.416 | 2.2 |
| ciede2000 256² fwd+bwd | 1.363 (1.312–1.399) | 0.916 | 0.364 | 3.0 |
| ciede2000 1080p fwd | ~1.25 (pre-fix 0.43 ms) | 0.157 (0.155–0.159) | 0.537 | 71.5 |
| ciede2000 1080p fwd+bwd | 1.068 (1.067–1.106) | 0.099 | 1.250 | 95.8 |
| ciede2000 4×512² fwd | 1.172 (1.171–1.214) | 0.194 | 0.393 | 36.0 |
| ciede2000 4×512² fwd+bwd | 1.054 (1.053–1.057) | 0.125 | 0.841 | 48.0 |
| flip 256² fwd | 1.285 (0.980–1.305) | 0.305 | 0.237 | 7.0 |
| flip 256² fwd+bwd | 1.298 (0.964–1.312) | 0.404 | 1.097 | 15.1 |
| flip 1080p fwd | 0.800 (0.796–0.801) | 0.259 | 2.269 | 216.5 |
| flip 1080p fwd+bwd | 0.936 (0.935–0.943) | 0.420 | 9.902 | 475.9 |
| flip 4×512² fwd | 0.867 (0.865–0.877) | 0.282 | 1.260 | 110.2 |
| flip 4×512² fwd+bwd | 0.873 (0.873–0.874) | 0.432 | 5.267 | 240.2 |
| scielab 256² fwd | 1.346 (1.008–1.370) | 0.744 | 0.260 | 5.7 |
| scielab 256² fwd+bwd | 1.362 (1.028–1.384) | 0.614 | 0.781 | 11.5 |
| scielab 1080p fwd | 0.989 (0.986–0.990) | 0.539 | 3.164 | 164.0 |
| scielab 1080p fwd+bwd | 1.038 (1.037–1.040) | 0.681 | 9.375 | 327.3 |
| scielab 4×512² fwd | 0.993 (0.988–0.995) | 0.536 | 1.671 | 86.7 |
| scielab 4×512² fwd+bwd | 1.039 (1.038–1.042) | 0.667 | 5.022 | 173.0 |

The fix costs speed where launches dominate (256², +0.05–0.1 ms: extra
regions) and on CIEDE2000 (Lab now written and re-read: +0.1 ms at 1080p);
FLIP at large sizes got faster (tuple outputs fuse better than the old single
tail). Every row is still well ahead of 0.8.0. The ciede2000 1080p fwd
fixed-vs-pre-fix pair was hit by outside GPU load in both runs (both arms
~10 ms); the ~1.25 above is from the clean fixed-vs-0.8.0 run (0.537 ms)
against the pre-fix final run (0.427 ms). The tables below are the pre-fix
measurements; CPU numbers were not re-measured (the CPU tails were already
exact; their per-image calls add two small launches).

## Kept changes

### CIEDE2000 (`62bf292`)

The T/SL/SC/SH/RT block of dE00 ran in float64. On a consumer GPU (FP64 at
1/64 rate) that fused float64 kernel was 90% of the CUDA time (profile:
26.8 of 39.1 ms for three 1080p fwd+bwd calls) and bought nothing: its
inputs (hue, chroma, lightness means) are already float32-rounded. The block
now runs in the working dtype; the `C**7 / (C**7 + 25**7)` ratio is
evaluated as `q**7 / (q**7 + 1)`, `q = C/25` clamped at 1e5 (no overflow for
any chroma; 25**7's own float32 rounding is 4e-9 relative, below float32's
step). Second, the fused RGB->Lab->dE region kept Lab as concatenated
tensors, which made Inductor materialise each image's Lab in separate
kernels; it now passes `(L, a, b)` planes (`_lab_planes`).

| CUDA | ref ms | new ms | ratio (95% CI) | peak MiB |
| --- | ---: | ---: | --- | --- |
| 1x3x256x256 fwd | 0.156 | 0.085 | 0.536 (0.346–0.540) | 3.0 → 1.8 |
| 1x3x256x256 fwd+bwd | 0.401 | 0.265 | 0.662 (0.656–0.719) | 4.4 → 3.8 |
| 1x3x1080x1920 fwd | 3.373 | 0.427 | 0.127 (0.126–0.128) | 95.5 → 55.9 |
| 1x3x1080x1920 fwd+bwd | 12.450 | 1.170 | 0.094 (0.093–0.095) | 141.6 → 119.1 |
| 4x3x512x512 fwd | 1.954 | 0.270 | 0.143 (0.142–0.144) | 48.0 → 28.0 |
| 4x3x512x512 fwd+bwd | 6.677 | 0.771 | 0.115 (0.113–0.116) | 71.0 → 60.0 |

| CPU, under load | ref ms | new ms | ratio (95% CI) |
| --- | ---: | ---: | --- |
| 1x3x256x256 fwd | 3.338 | 2.974 | 0.891 (0.890–0.892) |
| 1x3x256x256 fwd+bwd | 6.300 | 6.708 | 1.068 (1.063–1.086) |
| 1x3x1080x1920 fwd | 77.760 | 58.697 | 0.700 (0.616–0.711) |
| 1x3x1080x1920 fwd+bwd | 75.569 | 68.819 | 0.910 (0.904–0.991) |

The CPU 256x256 backward is 7% slower (1.068, CI 1.063–1.086; an earlier
round measured 0.96–1.06): the float32 compiled backward graph fuses
differently. Every other CPU row gains; kept for the CUDA and large-frame
gains.

Accuracy: error vs a float64 run unchanged in band. `truth_perf_metrics`
(2x3x192x200): score error 6.2e-9 → 7.3e-9 (default), 5.9e-9 → 2.4e-8
(`kL=2, kC=1.5, kH=0.7`), map error 2.04e-6 → 2.04e-6, gradient error
3.1e-5 → 3.1e-5. A 400k-pair `delta_e_00` stress test (random Lab, plus
achromatic, opposite-hue and 1000x-chroma rows) against float64: median
relative error 1.03e-6 → 1.03e-6, q99 1.47e-5 → 1.47e-5, elements above 1e-3
131 → 131 (CPU eager), 167 → 167 (CUDA compiled); no non-finite values or
gradients. The large-error tail is the same in both arms: hue-branch flips
at the 180° wrap, which float32 rounding decides either way.
`check_perf_metrics` (32 cases, CPU and CUDA): worst score/map 7.0e-7 rel,
worst gradient 1.3e-5 rel; float64 inputs bit-identical scores.

### FLIP (`93419aa`)

All CSF filters (A, RG, two BY terms) and all feature filters (edge/point,
x/y) filter the same replicate-padded frame. The call is now: one compiled
front (sRGB → padded `[A, RG, BY, Y]`, written per plane, no 3x3 GEMM), one
row stage (7 filters), one column stage (8 filters), one compiled tail
(back-transform, Hunt, HyAB, feature magnitudes, remap — per plane, no
`cat`), float64 pooling outside. Kernels are zero-extended to the shared
support; the shifted path skips the zero taps.

* CUDA, compiled: the filters are compiled shifted multiply-adds, each stage
  its own `dynamic=True` region.
* CPU, compile off, or any Dynamo eager fallback: two depthwise
  convolutions (oneDNN channels-last on CPU; backward via `_PlaneCorr`,
  which saves only the bank). The choice is made inside the region with
  `torch.compiler.is_compiling()`, so a region that Dynamo stops compiling
  (recompile limit) runs the convolution form, never ~150 eager kernels.
* `FLIP_SEPARABLE=0` keeps the reference per-filter path.

| CUDA | ref ms | new ms | ratio (95% CI) | peak MiB |
| --- | ---: | ---: | --- | --- |
| 1x3x256x256 fwd | 0.798 | 0.213 | 0.269 (0.263–0.329) | 15.6 → 6.5 |
| 1x3x256x256 fwd+bwd | 2.796 | 0.953 | 0.341 (0.322–0.506) | 33.8 → 16.4 |
| 1x3x1080x1920 fwd | 8.758 | 2.843 | 0.325 (0.323–0.326) | 426.3 → 200.7 |
| 1x3x1080x1920 fwd+bwd | 23.635 | 10.671 | 0.452 (0.451–0.453) | 1058.8 → 497.9 |
| 4x3x512x512 fwd | 4.439 | 1.424 | 0.320 (0.315–0.322) | 214.0 → 102.2 |
| 4x3x512x512 fwd+bwd | 12.074 | 6.049 | 0.501 (0.499–0.502) | 535.8 → 255.2 |

| CPU, under load | ref ms | new ms | ratio (95% CI) |
| --- | ---: | ---: | --- |
| 1x3x256x256 fwd | 6.847 | 3.208 | 0.466 (0.452–0.477) |
| 1x3x256x256 fwd+bwd | 17.018 | 8.183 | 0.479 (0.472–0.489) |
| 1x3x1080x1920 fwd | 236.480 | 70.285 | 0.421 (0.414–0.437) |
| 1x3x1080x1920 fwd+bwd | 906.797 | 346.461 | 0.443 (0.364–0.462) |

Accuracy: float64 inputs match the reference to 1.7e-14 (score/map) and
9.6e-13 (gradient) — the arithmetic is the same. In float32 the score error
against float64 is unchanged in band (1.4e-8 → 2.3e-8; map 1.0e-5 → 1.0e-5).
FLIP's float32 *gradient* is ill-conditioned at its branch points
(`maximum` of edge/point differences, clamps, `sqrt` near zero): any
reordering of float32 arithmetic moves a few pixels across a branch.
`bench/truth_quantiles.py` (three seeds, 2x3x192x200) shows the gradient
error distribution unchanged — median 2.1e-7 → 2.1e-7, q99 4.5e-6 → 3.9e-6
— while the count of elements above 1e-3 of the scale moves either way
between seeds (0 → 0, 0 → 76, 295 → 73 compiled): the pristine code itself
has 295 such elements on seed 9. `check_perf_metrics`' 2e-4 gradient gate
compares two float32 runs and fails on those pixels (6–7 of its 16 float32
FLIP cases, worst 1.1e-1); it is not an accuracy regression. The pristine
code fails the same gate against *itself* when the distorted input is nudged
by one ulp (`torch.nextafter`): gradient differences up to 3.7e-2 on the
same 12 cases (8 of 12 above 2e-4), while its eager and compiled runs agree
to 6e-6.

### S-CIELAB (`ae04be2`)

Same structure as FLIP: the seven CSF components (3 achromatic, 2 RG, 2 BY)
filter one reflect-padded opponent frame in one row stage and one column
stage (kernels zero-extended to the widest support, width-1 deltas as unit
taps, zero taps skipped on the shifted path); per-plane compiled front and
tail (component sums, XYZ, Lab, ΔE), pooling outside; shifted adds on CUDA,
depthwise convolutions elsewhere, `is_compiling()` guard. `SCIELAB_FUSED=0`
keeps the reference per-component path.

| CUDA | ref ms | new ms | ratio (95% CI) | peak MiB |
| --- | ---: | ---: | --- | --- |
| 1x3x256x256 fwd | 0.366 | 0.204 | 0.564 (0.555–0.680) | 14.1 → 5.7 |
| 1x3x256x256 fwd+bwd | 4.739 | 3.331 | 0.625 (0.479–0.704) | 21.5 → 11.5 |
| 1x3x1080x1920 fwd | 5.831 | 3.263 | 0.558 (0.557–0.560) | 223.7 → 169.9 |
| 1x3x1080x1920 fwd+bwd | 13.833 | 9.129 | 0.659 (0.658–0.661) | 427.2 → 327.3 |
| 4x3x512x512 fwd | 3.228 | 1.762 | 0.562 (0.558–0.568) | 116.1 → 88.0 |
| 4x3x512x512 fwd+bwd | 7.473 | 4.859 | 0.650 (0.649–0.650) | 227.0 → 173.0 |

| CPU, under load | ref ms | new ms | ratio (95% CI) |
| --- | ---: | ---: | --- |
| 1x3x256x256 fwd | 5.044 | 2.990 | 0.595 (0.584–0.613) |
| 1x3x256x256 fwd+bwd | 15.285 | 9.818 | 0.654 (0.612–0.661) |
| 1x3x1080x1920 fwd | 126.788 | 48.205 | 0.380 (0.378–0.381) |
| 1x3x1080x1920 fwd+bwd | 765.924 | 299.535 | 0.365 (0.352–0.396) |

Accuracy: all 32 `check_perf_metrics` cases pass on CPU (eager and
compiled) and CUDA; worst score/map 1.9e-6 rel, worst gradient 1.1e-4 rel
(float32; float64 cases agree to rounding).

### PSNR-HVS / PSNR-HVS-M, CPU (`94e7ed1`)

The CPU block cores no longer gather 8x8 blocks (`unfold` + `reshape` copy):
the image is viewed as `(N, C, H/8, 8, W/8, 8)`, the row DCT is one long
`(N*H*W/8, 8) @ C^T` GEMM, the column DCT one `C @ (8, W)` GEMM per block
row, and the per-block reductions (energies, masking, quadrant variances)
are over dims (3, 5) of that view. CUDA keeps the 64-wide Kronecker GEMM.

| CPU, under load | ref ms | new ms | ratio (95% CI) |
| --- | ---: | ---: | --- |
| psnr_hvs 1x3x256x256 fwd | 0.141 | 0.088 | 0.624 (0.614–0.628) |
| psnr_hvs 1x3x256x256 fwd+bwd | 0.418 | 0.278 | 0.666 (0.656–0.667) |
| psnr_hvs 1x3x1080x1920 fwd | 5.110 | 3.793 | 0.747 (0.735–0.754) |
| psnr_hvs 1x3x1080x1920 fwd+bwd | 12.816 | 7.792 | 0.602 (0.574–0.616) |
| psnr_hvs_m 1x3x256x256 fwd | 0.313 | 0.188 | 0.600 (0.599–0.604) |
| psnr_hvs_m 1x3x256x256 fwd+bwd | 0.929 | 0.708 | 0.760 (0.733–0.765) |
| psnr_hvs_m 1x3x1080x1920 fwd | 9.264 | 4.689 | 0.502 (0.500–0.506) |
| psnr_hvs_m 1x3x1080x1920 fwd+bwd | 20.516 | 12.147 | 0.591 (0.564–0.602) |

CUDA is unchanged (all 12 rows 0.995–1.000).

Accuracy: `check_perf_metrics` 52 cases, worst score 8.4e-8 rel, worst
gradient 3.5e-6 rel; psnr_hvs_m compiled score vs float64-input run 3.3e-9 →
5.7e-9 (the module computes in float32 regardless of input dtype).

### ADM-like (`83fb66d`, `1481f97`)

* `db2_like`: each level is one compiled `dynamic=True` region — the strided
  4-tap passes as shifted multiply-adds, the reflect pad written as
  edge-slice concatenation (its gradient is a few border adds; Inductor's
  `reflection_pad2d_backward` had been the largest backward kernel), and the
  LH/HL/HH restoration ratios; float64 means eager. PyTorch's native
  depthwise kernels for the stride-2 convolutions were two thirds of the
  CUDA time. Eager calls keep the grouped convolutions.
* Haar (default), CPU inference only: pool, nearest upsample, residual and
  ratio of one level in one `dynamic=True` pointwise region.

| CUDA db2_like | ref ms | new ms | ratio (95% CI) | peak MiB |
| --- | ---: | ---: | --- | --- |
| 1x3x256x256 fwd | 0.402 | 0.413 | 1.027 (1.008–1.035) | 6.0 → 4.5 |
| 1x3x256x256 fwd+bwd | 1.238 | 1.024 | 0.831 (0.820–0.840) | 9.1 → 4.8 |
| 1x3x1080x1920 fwd | 1.822 | 1.359 | 0.746 (0.744–0.748) | 192.0 → 144.0 |
| 1x3x1080x1920 fwd+bwd | 5.682 | 4.426 | 0.780 (0.767–0.791) | 287.7 → 153.7 |
| 4x3x512x512 fwd | 0.927 | 0.699 | 0.771 (0.768–0.777) | 96.3 → 72.3 |
| 4x3x512x512 fwd+bwd | 3.229 | 2.085 | 0.658 (0.654–0.662) | 145.4 → 78.0 |

The 256x256 forward is 3% slower (launch-bound; one more compiled call per
level than the two convolutions); every other row gains. CUDA Haar is
unchanged (ratio 1.000 on all six rows).

| CPU, under load | ref ms | new ms | ratio (95% CI) |
| --- | ---: | ---: | --- |
| adm 1x3x256x256 fwd | 0.495 | 0.312 | 0.629 (0.626–0.635) |
| adm 1x3x256x256 fwd+bwd | 1.153 | 1.150 | 0.997 (0.986–1.000) |
| adm 1x3x1080x1920 fwd | 7.578 | 6.643 | 0.866 (0.862–0.881) |
| adm 1x3x1080x1920 fwd+bwd | 20.681 | 20.912 | 1.000 (0.982–1.053) |
| adm_db2 1x3x256x256 fwd | 1.028 | 0.569 | 0.554 (0.552–0.559) |
| adm_db2 1x3x256x256 fwd+bwd | 3.580 | 2.347 | 0.651 (0.639–0.675) |
| adm_db2 1x3x1080x1920 fwd | 30.714 | 20.225 | 0.664 (0.643–0.671) |
| adm_db2 1x3x1080x1920 fwd+bwd | 110.988 | 57.160 | 0.513 (0.511–0.523) |

Haar backward is the unchanged eager path (ratios 0.997 / 1.000).

Accuracy: Haar fused path exact (`check_perf_metrics` worst 0 / 1.1e-7);
db2 compiled worst score 8.8e-8, gradient 1.1e-4 rel; against float64 the
gradient error distribution is unchanged (median 1.8e-7 → 1.5e-7, max
1.9e-5 → 2.1e-5 and 4.1e-5 → 3.7e-5 on two seeds).

### VapourSynth plumbing (`4dad51b`)

VapourSynth R81 (system install, abi3 module loaded into the venv through a
`PYTHONPATH` entry — not installed into the venv). Changes, all structural
(feature table untouched):

* CUDA frames are copied into per-thread reused pinned buffers (torch
  `copy_`, which releases the GIL — `np.copyto` did not and measured slower
  with 24 workers) and uploaded `non_blocking`; planes of one shape (RGB,
  4:4:4) go up as one transfer and the RGB image is a view of it, not a
  `torch.cat`. A per-buffer CUDA event guards reuse.
* Only planes some requested feature reads are uploaded (luma alone for
  image metrics on GRAY/YUV).
* All of a frame's scores come back in one device→host transfer, not one
  `float()` sync per feature and plane.

`bench/ab_vapoursynth.py` builds a fresh node per pass (VapourSynth caches
produced frames, so re-reading a node times nothing). Thread sweep, 1080p
YUV420P8, 120 frames x 3 passes, median fps:

| feature | threads | ref fps | new fps |
| --- | ---: | ---: | ---: |
| psnr | 1 | 1046 | 1349 |
| psnr | 2 | 1093 | 1380 |
| psnr | 4 | 1050 | 1265 |
| psnr | 8 | 995 | 1312 |
| psnr | 24 | 985 | 1205 |
| psnr_hvs | 1 | 660 | 699 |
| psnr_hvs | 24 | 754 | 756 |

Plumbing-bound features gain 22–29%; compute-bound ones are unchanged.
Single-thread paired A/B (`ab_vapoursynth.py`, 7 rounds x 60 frames, time
ratio new/ref): RGB24 ciede2000+psnr+ssim 0.953 (0.926–0.972),
psnr_hvs+psnr_hvs_m 0.966 (0.953–0.997), psnr 0.936 (0.782–1.046), ssim
0.974 (0.962–1.094). At 24 threads the paired A/B (fresh node per 100-frame
pass) is too noisy to resolve (CIs span 0.4–1.5); the longer thread sweep
above is the better estimate there.
Scores identical (max |Δ| 0).

## Rejected or not attempted

| Candidate | Result |
| --- | --- |
| FLIP / S-CIELAB filters as depthwise convolutions on CUDA | PyTorch's native depthwise kernel: FLIP 1080p fwd only 0.84, S-CIELAB 1080p fwd 1.25 (slower). Kept only for CPU/eager. |
| FLIP whole pipeline in one compiled graph | Inductor inlined the colour front into every filter tap: 1080p fwd 7.9 ms (ratio 0.90) vs 2.8 ms with stage boundaries. |
| Static-shape (`dynamic=None/False`) filter regions | After a few shape/mode variants Dynamo's recompile limit sent regions to eager: S-CIELAB 4x512 `reduction="none"` 3.9x slower, FLIP map 1.08x slower. Fixed by `dynamic=True` pointwise regions (pooling outside) plus the `is_compiling()` convolution fallback. |
| FLIP CPU shifted adds vs convolutions | No clear difference under load (fwd 0.32–0.40 vs 0.36–0.36, bwd 0.31–0.48 vs 0.30–0.39); CPU keeps oneDNN convolutions. |
| ADM Haar fused level on CUDA | fwd 0.78 (256) but 1.05 (1080p), bwd 1.18 / 0.94 / 0.96: no consistent gain. A `dynamic=False` variant hit the recompile limit (4x512 1.85x slower). |
| ADM Haar fused level with autograd on CPU | bwd 1.17–1.49 (slower compiled pool/upsample backward); fused level is CPU inference only. |
| PSNR-HVS block view on CUDA | psnr_hvs fwd 1.06–1.14, psnr_hvs_m fwd+bwd 1.16–1.20 (slower) vs the 64-wide Kronecker GEMM. |
| VapourSynth staging with `np.copyto` | Holds the GIL; with 24 workers 0.9–1.45 (unresolved, noisy). Replaced by torch `copy_`. |
| FFT convolution for S-CIELAB / FLIP CSFs | Not attempted: supports are ≤29 taps (S-CIELAB is capped at one degree; FLIP at ppd 67 is 21 taps), separable direct filtering is a few hundred µs. |
| Native fused PSNR-HVS DCT kernel | Not attempted: CUDA PSNR-HVS(-M) 1080p is 0.31 / 0.53 ms and host dispatch 79 / 112 µs; the remaining gain did not justify a native kernel plus backward. |
| Batching several VapourSynth frames per GPU call | Not attempted: `ModifyFrame` hands the selector one frame; batching needs look-ahead frame requests inside the filter, a behavioural change. Per-thread CUDA streams were also left out. |

## Validation

* `bench/check_perf_metrics.py --ref <0.8.0 modules>` over adm, ciede2000,
  flip, scielab, psnrhvs (float32 / float64 / uint8, scores, per-image,
  maps, both input gradients). CPU: 192 cases, 6 failures, all FLIP float32
  gradients (see FLIP above); every score/map within 1.2e-5 rel. CUDA, per
  module: adm 44 cases / 0 failures (worst score 3.9e-8, gradient 3.7e-5),
  psnrhvs 52 / 0 (bit-identical; its CUDA path is unchanged), ciede2000
  32 / 0 (6.7e-7, 8.3e-6), scielab 32 / 0 (2.5e-6, 6.4e-5), flip 32 / 7
  (all float32 gradients; worst score/map 1.8e-5, gradient 1.1e-1).
* `truth_perf_metrics` / `truth_quantiles` against float64 runs: per module
  above.
* Tests, CPU (`CUDA_VISIBLE_DEVICES=`): `test_new_metrics.py`,
  `test_new_metric_regressions.py`, `test_perf_regressions.py`,
  `test_vapoursynth.py`, `test_metrics.py`: 159 passed, 36 skipped, 1 failed
  — `test_no_readonly_warning_on_stderr`, which launches a subprocess with
  `PYTHONPATH` set to the checkout only and so cannot import the system
  VapourSynth module in this environment (`ModuleNotFoundError`, unrelated to
  the change). Its script, run by hand with VapourSynth on the path for CPU
  and CUDA, GRAY8 and RGB24, prints no "not writable" warning.
* Tests, CUDA (under `gpu_coord.lock`): `test_new_metrics.py` +
  `test_new_metric_regressions.py` 175 passed, 4 skipped;
  `test_perf_regressions.py` + `test_vapoursynth.py` 72 passed, 1 skipped
  (same subprocess test deselected).
* `git diff --check` clean; all touched files keep CRLF.

## Artifacts

* `bench/ab_color_hvs.py` — paired A/B with bootstrap CI and peak memory.
* `bench/truth_quantiles.py` — float32 error distribution vs float64.
* `bench/ab_vapoursynth.py` — paired VapourSynth filter A/B.
* Raw JSONL logs of all runs were kept in the session scratch directory
  (`final_cuda.jsonl`, `final_cpu.jsonl` and the exploratory rounds); they
  are not committed.
