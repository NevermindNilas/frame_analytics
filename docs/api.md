# API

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

## Signatures

Images are `(H, W)`, `(C, H, W)` or `(N, C, H, W)` tensors, uint8 through float64;
the colour metrics need three channels. Pass uint8 frames as they are: they stay
uint8 into the kernel, a quarter of the bytes of float32.

Every metric takes `reduction` (`"mean"` → scalar, `"none"` → per-image `(N,)`)
and `data_range`; most take `dtype`, `luma` and `crop_border` (see
[Reporting conventions](#reporting-conventions)). `ssim`, `ms_ssim`, `gmsd`, `gms`,
`l1`, `charbonnier` and `huber` also take `backend_hint` (`"auto"`, `"torch"` or
`"native"`); `cambi`, `cambi_full_reference` and `xpsnr` call it `backend`.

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

Every metric has a module form (the table in [Metrics](metrics.md#the-list) names them)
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
