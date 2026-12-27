# Video metrics: VMAF, CAMBI, XPSNR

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
the CPU (1.8×). That is a single `fa.vmaf` call; the table streams a 48-frame clip
through `fa.VMAF`, on other content, which is why its rates are lower. torch's
default 16 threads beat 24 on this hybrid CPU.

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
over a textured horizon), RTX 3090 / 24-thread CPU, frames per second. XPSNR scores
all three 4:2:0 planes here; [Performance](performance.md#speed) has it for luma
alone, on another clip:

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
