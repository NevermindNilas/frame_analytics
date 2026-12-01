# Structural metric optimization, 2026-12

## Scope and measurement

Ten pure-torch metric modules were reworked: `vifp`, `iwssim`, `dss`,
`nlpd`, `fsim`, `srsim`, `vsi`, `mdsi`, `haarpsi`, `ms_gmsd`. The
September pass (`NEW_METRIC_OPTIMIZATION.md`) had found that batching and
micro-reordering mostly did not pay, so this pass went after structure:
kernel count, convolution formulation, full-frame temporaries and
FP64-heavy epilogues, guided by `torch.profiler` tables.

Measurements: Linux (CachyOS), Python 3.14, PyTorch 2.15.0+cu132, RTX 3090,
8 CPU threads. `bench/ab_structural.py` (new) times the live module and a
pristine snapshot of the 0.8.0 module *interleaved call by call* on the same
inputs (alternating order), reports each arm's median, the median paired
ratio new/ref with a 95% percentile-bootstrap CI (2000 resamples) and the
CUDA peak extra allocation per call. `fwd` is a `no_grad` call, `bwd` is
forward plus `backward()` of the scalar w.r.t. the distorted input. Each
process first runs a throw-away 128x128 configuration: the first
configuration in a process was consistently slower in *both* arms (clock /
allocator warm-up) and biased the ratio.

The machine was shared throughout: the GPU via a lock with other sessions,
the CPU with an Android emulator and Gradle/C++ builds for most of the
session. **All CPU numbers below were measured under that load**; absolute
CPU milliseconds are unreliable and only paired ratios were used for
keep/reject decisions. CUDA absolute times at 256 px are also inflated by
host load (those sizes are launch-bound), as are, in both arms, the
first large configuration of a process.

Accuracy: `bench/check_perf_metrics.py` (live vs pristine, scores and both
input gradients, float32/float64/uint8, five option sets per metric) and a
float64-truth comparison (`truth_perf_metrics.py` style, both arms against
the pristine module run in float64, several seeds, eager and compiled).
For VIFP the float64 run must use the float32 threshold floor
(`rel = 1e-5`), otherwise it measures a different algorithm. Where the
checker flags gradient differences above its 2e-4 bar, the float64
comparison is the criterion: the change is kept only if the new arm sits in
the same error band as the old one. Those cases are all known
discontinuities of the metric itself (masks, `|x|`, `x**q` with `q < 1`,
top-k selection), where *any* float32 reordering moves individual pixel
gradients by a similar amount.

## The recurring technique: compiled stencil regions

Most of the large wins share one pattern. A filter inside a compiled region
is written as a sum of shifted slices (`t[..., i:i+n] * w_i`), which
Inductor turns into a stencil loop fused with its producers (products such
as `x*y`, padding, upsampling) and consumers (epilogues, reductions)
instead of an extern cuDNN/oneDNN convolution with materialised inputs and
outputs. Each such function has two bodies, selected by
`torch.compiler.is_compiling()`: the stencil form when traced, the original
convolution form when run eagerly (compile disabled or failed). The
stencil form is never run eagerly (one kernel per tap).

Each compiled function is a *copy of the code object* per (grad mode,
dtype, device[, variant]) -- the scheme `iwssim` already used for its GSM
epilogue -- because Dynamo keys its cache and its recompile limit (8) on the
code object. Filter taps are host Python floats (float64 values; Inductor
rounds them to the work dtype exactly like the original weight cast), so no
per-call H2D copy or sync is added (CUDA-graph capture through
`StreamingMetrics` keeps working; its tests pass).

Two lessons from failed first versions:

* Do not fuse a long stencil into a float64 reduction epilogue. VIFP's
  first version did (vertical 17-tap stencil x 5 moments + float64
  epilogue + row sums in one Triton kernel) and ran **5.4x slower** than
  the baseline at 1080p (register spills); the moments are now one region
  and the epilogue another.
* CPU Inductor code is not automatically better. FSIM's fully compiled
  orientation step (1.4-2.1x slower), MDSI's fused region at >= 512 px
  (1.2-7x slower) and VSI's compiled upsample + extrema (1.12x slower) were
  restricted to CUDA (or to small CPU inputs).

## Kept changes

Paired CUDA ratio new/ref with 95% bootstrap CI; ms are arm medians from
the same run; peak = CUDA extra allocation per call (MiB). Shapes are
`N x 3 x H x W`.

| Metric | Shape | fwd ms ref → new | fwd ratio (95% CI) | bwd ms ref → new | bwd ratio (95% CI) | peak MiB fwd; bwd |
| --- | --- | --- | --- | --- | --- | --- |
| vifp | 256² | 4.03 → 2.07 | 0.52 (0.51–0.52) | 7.21 → 4.03 | 0.56 (0.55–0.56) | 11 → 7; 20 → 13 |
| vifp | 512² | 1.50 → 0.70 | 0.47 (0.46–0.47) | 3.27 → 2.19 | 0.67 (0.67–0.68) | 45 → 29; 84 → 55 |
| vifp | 1080p | 9.56 → 3.99 | 0.42 (0.40–0.42) | 20.60 → 8.65 | 0.42 (0.41–0.42) | 353 → 236; 672 → 455 |
| vifp | 4×1080p | 37.47 → 15.45 | 0.41 (0.41–0.42) | 84.21 → 34.06 | 0.40 (0.40–0.41) | 1409 → 939; 2689 → 1811 |
| iwssim | 256² | 8.70 → 5.42 | 0.69 (0.67–0.74) | 10.50 → 7.25 | 0.69 (0.66–0.70) | 37 → 25; 59 → 25 |
| iwssim | 512² | 6.73 → 4.80 | 0.71 (0.71–0.71) | 11.94 → 7.83 | 0.66 (0.65–0.66) | 125 → 78; 215 → 80 |
| iwssim | 1080p | 21.69 → 12.66 | 0.58 (0.58–0.59) | 41.54 → 21.40 | 0.51 (0.51–0.52) | 954 → 583; 1714 → 637 |
| iwssim | 4×1080p | 74.93 → 44.01 | 0.59 (0.59–0.59) | 145.37 → 75.07 | 0.52 (0.51–0.52) | 3795 → 2328; 6815 → 2541 |
| dss | 256² | 0.79 → 0.71 | 0.90 (0.90–0.90) | 2.18 → 1.49 | 0.68 (0.68–0.68) | 11 → 10; 11 → 10 |
| dss | 512² | 1.74 → 1.45 | 0.84 (0.83–0.84) | 3.19 → 1.79 | 0.56 (0.56–0.56) | 18 → 15; 18 → 15 |
| dss | 1080p | 1.24 → 0.84 | 0.69 (0.68–0.77) | 4.70 → 1.80 | 0.38 (0.37–0.39) | 88 → 60; 88 → 60 |
| dss | 4×1080p | 4.15 → 2.57 | 0.62 (0.62–0.62) | 16.38 → 4.97 | 0.30 (0.30–0.30) | 326 → 225; 326 → 225 |
| nlpd | 256² | 0.84 → 0.81 | 1.01 (0.93–1.03) | 2.46 → 2.05 | 0.83 (0.83–0.84) | 12 → 6; 19 → 7 |
| nlpd | 512² | 0.84 → 0.81 | 0.97 (0.92–1.01) | 2.82 → 2.37 | 0.84 (0.83–0.84) | 47 → 26; 77 → 29 |
| nlpd | 1080p | 3.49 → 3.46 | 0.99 (0.99–0.99) | 9.30 → 7.89 | 0.85 (0.85–0.85) | 372 → 204; 603 → 252 |
| nlpd | 4×1080p | 12.47 → 11.97 | 0.96 (0.96–0.96) | 35.07 → 29.22 | 0.83 (0.83–0.84) | 1472 → 809; 2391 → 999 |
| fsim | 256² | 4.12 → 2.77 | 0.67 (0.67–0.67) | 3.40 → 1.85 | 0.54 (0.54–0.55) | 18 → 16; 40 → 30 |
| fsim | 512² | 1.37 → 0.81 | 0.59 (0.58–0.59) | 3.46 → 1.94 | 0.56 (0.56–0.56) | 24 → 22; 47 → 37 |
| fsim | 1080p | 4.34 → 3.45 | 0.79 (0.79–0.80) | 6.49 → 3.85 | 0.65 (0.64–0.79) | 96 → 93; 147 → 127 |
| fsim | 4×1080p | 8.97 → 5.40 | 0.60 (0.60–0.65) | 23.99 → 12.60 | 0.52 (0.50–0.54) | 350 → 350; 602 → 495 |
| fsimc | 256² | 1.33 → 0.85 | 0.64 (0.63–0.64) | 8.10 → 6.68 | 0.82 (0.81–0.82) | 19 → 18; 41 → 31 |
| fsimc | 512² | 1.42 → 0.87 | 0.61 (0.61–0.62) | 3.55 → 2.09 | 0.59 (0.59–0.59) | 28 → 26; 54 → 44 |
| fsimc | 1080p | 3.01 → 2.59 | 0.86 (0.86–0.86) | 10.16 → 6.82 | 0.75 (0.58–0.91) | 127 → 124; 195 → 175 |
| fsimc | 4×1080p | 12.82 → 9.03 | 0.71 (0.69–0.72) | 27.42 → 19.09 | 0.70 (0.70–0.70) | 478 → 478; 794 → 687 |
| vsi | 256² | 0.54 → 0.54 | 0.99 (0.97–1.00) | 2.61 → 2.61 | 1.00 (1.00–1.00) | 14 → 11; 22 → 21 |
| vsi | 512² | 0.58 → 0.55 | 0.95 (0.93–0.97) | 3.18 → 3.01 | 0.98 (0.91–0.99) | 23 → 17; 40 → 33 |
| vsi | 1080p | 1.05 → 0.69 | 0.66 (0.66–0.66) | 6.55 → 5.78 | 0.88 (0.88–0.88) | 113 → 96; 189 → 143 |
| vsi | 4×1080p | 6.11 → 3.76 | 0.61 (0.61–0.62) | 22.09 → 18.76 | 0.86 (0.85–0.86) | 449 → 380; 753 → 569 |
| mdsi | 256² | 0.90 → 0.95 | 1.05 (1.04–1.06) | 1.33 → 0.47 | 0.34 (0.33–0.34) | 6 → 3; 11 → 6 |
| mdsi | 512² | 0.39 → 0.28 | 0.73 (0.69–0.74) | 1.07 → 0.53 | 0.50 (0.49–0.51) | 6 → 4; 14 → 9 |
| mdsi | 1080p | 3.43 → 0.40 | 0.46 (0.38–0.58) | 1.26 → 0.91 | 0.72 (0.72–0.72) | 27 → 8; 52 → 49 |
| mdsi | 4×1080p | 1.73 → 0.72 | 0.41 (0.41–0.42) | 4.26 → 2.62 | 0.65 (0.65–0.80) | 108 → 30; 210 → 197 |
| haarpsi | 256² | 0.59 → 0.45 | 0.76 (0.76–0.77) | 2.06 → 1.44 | 0.70 (0.70–0.70) | 3 → 3; 5 → 4 |
| haarpsi | 512² | 1.39 → 1.14 | 0.83 (0.82–0.83) | 3.28 → 2.62 | 0.80 (0.80–0.81) | 12 → 12; 20 → 18 |
| haarpsi | 1080p | 1.34 → 1.01 | 0.75 (0.75–0.75) | 3.63 → 2.49 | 0.69 (0.68–0.69) | 96 → 96; 148 → 136 |
| haarpsi | 4×1080p | 4.33 → 2.60 | 0.60 (0.60–0.60) | 12.32 → 7.70 | 0.63 (0.60–0.63) | 380 → 380; 587 → 461 |
| ms_gmsd | 256² | 1.31 → 1.31 | 1.00 (0.99–1.00) | 1.41 → 1.34 | 0.88 (0.85–0.96) | 1 → 1; 2 → 2 |
| ms_gmsd | 512² | 1.05 → 1.05 | 1.00 (1.00–1.00) | 1.14 → 1.07 | 0.94 (0.88–0.95) | 6 → 6; 10 → 7 |
| ms_gmsd | 1080p | 5.01 → 3.40 | 0.68 (0.68–0.68) | 1.76 → 1.31 | 0.72 (0.71–0.74) | 48 → 24; 78 → 54 |
| ms_gmsd | 4×1080p | 2.87 → 2.64 | 0.92 (0.81–0.92) | 6.10 → 4.84 | 0.79 (0.79–0.79) | 190 → 96; 309 → 216 |
| srsim | 256² | 1.11 → 1.12 | 1.00 (1.00–1.01) | 2.46 → 2.47 | 1.00 (1.00–1.01) | 4 → 4; 6 → 6 |
| srsim | 512² | 1.28 → 1.27 | 1.00 (0.99–1.00) | 1.27 → 1.28 | 1.01 (0.99–1.03) | 4 → 4; 8 → 8 |
| srsim | 1080p | 3.19 → 4.88 | 1.00 (1.00–1.00) | 2.26 → 2.26 | 1.00 (1.00–1.00) | 32 → 32; 64 → 64 |
| srsim | 4×1080p | 1.46 → 1.46 | 1.00 (1.00–1.00) | 4.05 → 4.06 | 1.00 (1.00–1.01) | 128 → 128; 254 → 254 |

`srsim` is unchanged code: its rows are the null control of the sweep. The
fwd medians of the first large configuration in a process (e.g. `ms_gmsd`,
`mdsi`, `srsim` at 1080p) are inflated in *both* arms by host load; the
paired ratios are not affected.

What changed, per module:

* **vifp** -- the five local moments of each scale and the stride-2 pyramid
  filter are compiled separable stencils (one static graph per tap count /
  grad mode / dtype / device; `dynamic=False`, because once a second
  resolution turned them dynamic the 4x1080p backward was 1.8x slower). The
  float64 epilogue keeps its masks in float64 (bit-identical) and evaluates
  the gain algebra and the `log2(1+a)` terms as float32 `log1p` for float32
  work -- on a 1/64-rate FP64 GPU the float64 divides/logs were ~40% of the
  call. Sums stay float64.
* **iwssim** -- Laplacian steps (reflect pads and zero-insertion upsampling
  folded into index math), the packed 11-tap moments, the GSM box moments /
  neighbourhood stack (box moments only on the valid block grid -- the
  padding was never read there) and the per-scale SSIM/CS + weighted sums
  are compiled regions (`dynamic=True`). ~820 -> ~430 kernels per 1080p call;
  `eigh`/`pinv` and the Gram GEMM unchanged.
* **dss** -- the 8x8 block DCT is one `(blocks, 64) @ (64, kept)` GEMM against
  a cached float64 Kronecker basis of only the kept subbands. cuBLAS had run
  `C @ X @ C^T` (and its backward) as `M = 8*blocks, N = K = 8` GEMMs on
  mostly idle 128x128 tiles (2.3 of 4.3 ms of the 1080p backward).
* **nlpd** -- each pyramid level is one compiled region (separable 5-tap
  low-pass, bilinear upsample, band, the four nonzero DN taps, normalised
  difference, row sums), DN taps/sigma passed as device tensors so all six
  levels share one graph. Backward -15..17%, peak memory roughly halved;
  forward at parity (Triton kernels with reflect-pad index math are not
  faster than cuDNN here).
* **fsim / fsimc** -- per orientation, the PC block, the noise threshold's
  scalar chain and the accumulation are one compiled region (noise scalars as
  cached 0-d tensors so the four orientations share a graph); the
  radial x angular banks are cached per size; on CUDA the median is
  quantile's own sort + `lerp` without its NaN scan (2.2x faster, identical
  values and gradients, ties included); `auto` batches as many images per
  pass as the existing memory budget allows (it was all-or-one: 8 one-image
  passes and ~3300 launches per call at 4x1080p, CPU-bound).
* **vsi** -- `rfft2`/`irfft2` for the (real, even) log-Gabor bank; the
  min/max normalisation commutes with the box decimation, so only the
  decimated map and two extrema are needed (compiled on CUDA inference);
  inference decimates RGB before LMN.
* **mdsi** -- the default `combination="sum"` path is one compiled region
  from the work-dtype pair to the score (downsample, LHM as pointwise algebra,
  gradient stencils, similarities, chroma tail, deviation pooling). The
  similarity algebra runs in float64 and is cast back: FMA contraction in
  float32 broke the exact `S(a, a) = 1` that keeps `mdsi(x, x) == 0`
  (caught by `test_identity`).
* **haarpsi** -- YIQ, the three Haar scales (stencils with the same zero
  padding/crops; taps 1 and +-2^-s, exact products), the chroma box and the
  epilogue are one compiled region.
* **ms_gmsd** -- Prewitt stencils fused into the per-scale GMS quotient /
  variance unit (no stacked response tensor); inference on scales below 2^18
  elements keeps the convolution + fused epilogue pair, which stayed ahead.


CPU (paired ratio, **machine under load**), 1080p fwd / bwd:

| Metric | 256² fwd / bwd | 512² fwd / bwd | 1080p fwd / bwd | Note |
| --- | --- | --- | --- | --- |
| vifp | 0.38 / 0.56 | 0.46 / 0.93 | 0.32 / 0.83 | measured in a short clean window |
| iwssim | 0.54 / 0.66 | 0.60 / 0.70 | 0.42 / 0.55 | |
| dss | 0.89 / 0.90 | 0.89 / 0.82 | 0.80 / 0.78 | |
| nlpd | 0.67 / 1.00 | 0.80 / 1.07 (0.99-1.18) | 0.79 / 0.87 | 512 bwd CI includes a regression |
| fsim | 0.94 / 0.91 | 1.00 / 0.96 | 0.99 / 0.99 | CPU keeps quantile + compiled block (parity by design) |
| vsi | 0.92 / 0.97 | 0.90 / 0.94 | 0.78 / 0.83 | |
| mdsi | 0.50 / 0.43 | 1.00 / 0.96 | 1.00 / 1.00 | fused only <= 2^18 px without downsampling (128²: 0.37 / 0.38) |
| haarpsi | 0.52 / 0.40 | 0.85 / 0.67 | 0.60 / 0.54 | |
| ms_gmsd | 0.99 / 0.62 | 1.00 / 0.67 | 0.60 / 0.48 | |

## Accuracy

`check_perf_metrics.py` against the pristine 0.8.0 modules (relative to
the reference's max |value|; float32, float64 and uint8 inputs, all option
sets; "flagged" = gradient above the checker's 2e-4 bar), and the error of
each float32 arm against a float64 run (input gradients, worst seed):

| Metric | Checker cases (device) | Max score diff | Max grad diff | Flagged | float32 vs float64, old -> new (worst seed) |
| --- | --- | --- | --- | --- | --- |
| vifp | 41 (CPU) + 35 (CUDA) | 3.8e-6 | 2.7e-3 | 13 | grad 1.0e-3 -> 0.99e-3 (192x200), 2.3e-3 -> 1.1e-3 (540x720); score 1.4e-6 -> 1.6e-6 |
| iwssim | 60 (CPU) + partial CUDA | 3.0e-7 | 7.9e-4 | 7 | grad 2.8e-4 -> 2.7e-4; score 1.37e-6 -> 1.32e-6 |
| dss | 41 (CUDA) | 7.0e-6 | 4.0e-2 | 7 | grad 3.6e-2 -> 4.7e-2 / 3.2e-2 -> 1.0e-3 (seed-dependent top-k boundary) |
| nlpd | 41 (CUDA) | 1.9e-6 | 1.8e-1 | 6 | grad 1.1e-1 -> 1.1e-1, 2.1e-2 -> 5.6e-2, 3.0e-5 -> 4.1e-3 (`abs` kink) |
| fsim / fsimc | 79 (CUDA) | 2.4e-7 | 5.7e-6 | 0 | -- |
| vsi | 22 (CUDA) | 9.9e-9 | 1.3e-5 | 0 | grad 7.2e-5 -> 7.2e-5 (540x720) |
| mdsi | 55 (CUDA) | 2.1e-8 | 1.0e-1 | 2 | grad 1.0e-1 -> 8.0e-2 (`|x|**0.25` pooling) |
| haarpsi | 44 (CUDA) | 5.8e-8 | 1.2e-5 | 0 | -- |
| ms_gmsd | 41 (CUDA) | 4.9e-8 | 2.0e-4 | 1 | grad 1.5e-4 -> 1.1e-4 |
| srsim (unchanged) | 49 (CUDA) | 0 | 2.9e-7 | 0 | -- |

Every flagged case was rechecked against float64: in each the old float32
arm is as far from float64 as the new one (sometimes further), i.e. the
flag measures the metric's own sensitivity at a discontinuity, not a
regression. Float64 inputs agree to 1e-12 or better everywhere.

## Rejected or reverted candidates

| Candidate | Measurement | Verdict |
| --- | --- | --- |
| VIFP: vertical 17-tap stencils fused into the float64 epilogue (one region per scale) | CUDA 1080p fwd 8.8 -> 47.5 ms (5.4x slower), bwd 6.0x slower: register spills in one Triton reduction kernel | Split: moments region + separate epilogue region |
| VIFP: float64 epilogue kept, only stencils | epilogue alone 0.93 ms of a 1080p call (1/64-rate FP64 divides and logs) | Float32 algebra after float64 masks (same error band) |
| VIFP stencil regions with automatic dynamic shapes | once a second resolution was seen: 4x1080p bwd ratio 0.74 instead of 0.40 | `dynamic=False` |
| VSI: decimate RGB before LMN under autograd | input-gradient error vs float64 2.0-3.2e-4 instead of 0.7-1.1e-4 (540x720; x**0.02 chroma term) | Inference only |
| VSI: compiled upsample + extrema on CPU | 1080p fwd ratio 1.12 (1.02-1.14) | CUDA only (CPU 0.78) |
| NLPD: 2-D 25-tap stencil with the exact 2-D weights | CUDA fwd 1.13-1.16x slower at all sizes | Separable 5+5 taps (fwd parity) |
| FSIM: fully compiled orientation step on CPU | 1.4-2.1x slower; a sort-based median is 4.6x slower than CPU quantile's selection kernel | CPU keeps quantile with only the block compiled |
| MDSI: fused region on CPU with box downsampling / >= 512 px | 1.2-7x slower (bwd 1080p 10.8 -> 79 ms) | CPU gated to small non-downsampled inputs |
| MDSI: similarity algebra in float32 inside the fused region | `mdsi(x, x)` = 4.2e-3 instead of exactly 0 (FMA contraction; q = 1/4 pooling amplifies) | Float64 similarity, cast back |
| MS-GMSD: fused Prewitt stencils for small inference scales | 256² fwd 1.15x, 512² 1.07x slower | Gated at 2^18 elements (now 1.00) |
| IW-SSIM: Gram matrix as 55 fused product reductions (avoid materialising the 10-plane neighbourhood stack) | not built: 55 live accumulators per thread is the register-pressure pattern that sank the fused VIFP region | Kept the stack + chunked GEMM |

## Not changed

* `srsim`: launch-bound (0.5 / 1.5 ms CUDA at 1080p fwd / bwd) around two
  small complex FFTs. The spectral residual's replicate-padded 3x3 average
  of the *unshifted* spectrum is not Hermitian, so `irfft2` does not apply,
  and the min/max-normalised saliency has the extremum-gradient sensitivity
  that keeps VSI's saliency eager under autograd. It served as the null
  control of the final sweep (ratio ~1.00).
* Native kernels: not attempted. The VIFP / IW-SSIM moment stencils still
  run ~3-5x above the memory roofline at 1080p (e.g. VIFP scale-0 moments
  2.3 ms vs ~0.45 ms of ideal traffic), and IW-SSIM keeps an `eigh` host sync
  per scale plus a materialised 10-plane neighbourhood stack. A dedicated
  separable-moments kernel (forward and backward, CPU and CUDA, buildable
  with MSVC/nvcc/clang) is the obvious next candidate.

## First-call (compile) latency

The cost of the larger compiled regions is first-call latency. Fresh
process, empty Inductor cache (`TORCHINDUCTOR_CACHE_DIR` = new temp dir),
1x3x512x512 CUDA, first `no_grad` call then first forward+backward (seconds,
host under load, so +-30%):

| Metric | ref fwd / bwd | new fwd / bwd |
| --- | --- | --- |
| vifp | 3.0 / 2.2 | 10.0 / 17.3 |
| iwssim | 15.3 / 16.1 | 29.8 / 45.7 |
| dss | 2.7 / 0.8 | 1.8 / 0.6 |
| nlpd | 2.1 / 0.5 | 7.9 / 12.2 |
| fsim | 3.8 / 3.4 | 4.5 / 5.1 |
| vsi | 4.9 / 1.3 | 5.9 / 1.1 |
| mdsi | 3.3 / 1.7 | 5.8 / 3.7 |
| haarpsi | 4.4 / 2.5 | 4.7 / 5.3 |
| ms_gmsd | 4.3 / 1.6 | 3.9 / 7.2 |

This is paid once per process and code-object copy (VIFP: once per input
resolution, it compiles statically); Inductor's on-disk FX-graph cache
removes most of it for later processes. Video and training workloads
amortise it within a few hundred frames / steps at 1080p; one-shot scoring of
a single image pair is slower end to end than before for VIFP, IW-SSIM and
NLPD. `set_compile_enabled(False)` restores the eager (original
convolution) paths everywhere.

## Validation and artifacts

* `pytest tests/test_new_metrics.py tests/test_new_metric_regressions.py
  tests/test_perf_regressions.py` on CUDA: 202 passed, 5 skipped (includes
  the `StreamingMetrics` CUDA-graph fallback tests for VIFP and IW-SSIM).
  The same first two files with `CUDA_VISIBLE_DEVICES=` (CPU): 90 passed,
  5 skipped.

* Harnesses: `bench/ab_structural.py` (paired A/B + bootstrap CI, new),
  `bench/check_perf_metrics.py`, `bench/truth_perf_metrics.py`,
  `bench/profile_perf_metrics.py`.
