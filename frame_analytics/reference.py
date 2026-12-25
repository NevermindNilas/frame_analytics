"""Ground-truth reference implementations.

Deliberately slow, deliberately obvious. These follow the source papers
literally and run in float64. Every fast kernel in this package is validated
against these.

References
----------
Wang, Bovik, Sheikh, Simoncelli, "Image Quality Assessment: From Error
Visibility to Structural Similarity", IEEE TIP 13(4), 2004.
Canonical implementation: ``ssim_index.m`` (Wang's original MATLAB release).

Wang, Simoncelli, Bovik, "Multiscale Structural Similarity for Image Quality
Assessment", Asilomar 2003. Canonical implementation: ``msssim.m``.

Xue, Zhang, Mou, Bovik, "Gradient Magnitude Similarity Deviation: A Highly
Efficient Perceptual Image Quality Index", IEEE TIP 23(2), 2014.

Sneyers, "SSIMULACRA 2", Cloudinary 2022 (updated April 2023).  Canonical
implementation: ``tools/ssimulacra2.cc`` in libjxl.  Like LPIPS this has no
paper to transcribe -- the metric *is* that file plus its 108 fitted weights --
so the transcription below follows the C++ statement for statement, including
its recursive Gaussian, its zero-padded borders and its weight-indexing quirk
on images too small for six scales.

Alakuijala et al., "Butteraugli".  Canonical implementation:
``lib/jxl/butteraugli/butteraugli.cc`` in libjxl; transcribed the same way, and
checked against that file compiled (see the Butteraugli section below).

Mantiuk, Hanji, Ashraf, Asano, Chapiro, "ColorVideoVDP: A visual difference
predictor for image, video and display distortions", ACM TOG 43(4), 2024.
Canonical implementation: ``pycvvdp`` 0.5.8, whose fitted parameters, contrast
sensitivity table and display models are bundled in ``weights/cvvdp``.

Zhang, Isola, Efros, Shechtman, Wang, "The Unreasonable Effectiveness of Deep
Features as a Perceptual Metric", CVPR 2018.  Canonical implementation:
``richzhang/PerceptualSimilarity``.  LPIPS is the one metric here whose
definition is a set of weights rather than a formula, so this transcription
pins the *forward*; agreement with the reference package itself is asserted
separately in ``tests/test_lpips.py``.

  window   = fspecial('gaussian', 11, 1.5)   (normalised to sum 1)
  C1       = (K1 * L)^2,  K1 = 0.01
  C2       = (K2 * L)^2,  K2 = 0.03
  mu_x     = filter2(window, x, 'valid')
  sigma_x2 = filter2(window, x.*x, 'valid') - mu_x.^2
  sigma_xy = filter2(window, x.*y, 'valid') - mu_x.*mu_y
  map      = ((2*mu_x*mu_y + C1) * (2*sigma_xy + C2)) /
             ((mu_x^2 + mu_y^2 + C1) * (sigma_x2 + sigma_y2 + C2))
  mssim    = mean(map)
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = [
    "gaussian_window_2d",
    "mse_reference",
    "psnr_reference",
    "ssim_reference",
    "ms_ssim_reference",
    "gmsd_reference",
    "l1_reference",
    "charbonnier_reference",
    "huber_reference",
    "rgb_to_luma_reference",
    "lpips_reference",
    "ssimulacra2_reference",
    "butteraugli_reference",
    "butteraugli_pnorm_reference",
    "cvvdp_reference",
    "load_lpips_weights",
    "LUMA_COEFFS",
    "MS_SSIM_WEIGHTS",
]

# Multi-scale weights from Wang et al. 2003, table 1 (beta_i = gamma_i).
MS_SSIM_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)

# (r, g, b, offset).  The offset is expressed as a fraction of the data range,
# so the whole conversion is scale-equivariant: it means the same thing for
# uint8 0..255 input and for float 0..1 input.
#
#   bt601   full-range luma, ITU-R BT.601 (the plain 0.299/0.587/0.114)
#   bt709   full-range luma, ITU-R BT.709 (HD primaries)
#   matlab  studio-range Y' of MATLAB's rgb2ycbcr, i.e. what BasicSR's
#           `test_y_channel=True` computes.  This is the convention behind
#           essentially every published Y-PSNR / Y-SSIM number in the
#           super-resolution literature.
LUMA_COEFFS = {
    "bt601": (0.299, 0.587, 0.114, 0.0),
    "bt709": (0.2126, 0.7152, 0.0722, 0.0),
    "matlab": (65.481 / 255.0, 128.553 / 255.0, 24.966 / 255.0, 16.0 / 255.0),
}


def gaussian_window_2d(win_size: int = 11, sigma: float = 1.5) -> np.ndarray:
    """``fspecial('gaussian', win_size, sigma)`` in float64, sum-normalised."""
    r = (win_size - 1) / 2.0
    coords = np.arange(win_size, dtype=np.float64) - r
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    h = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))
    # MATLAB's fspecial zeroes entries below eps*max before normalising.
    h[h < np.finfo(np.float64).eps * h.max()] = 0.0
    s = h.sum()
    if s != 0:
        h /= s
    return h


def _valid_correlate2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """'valid' correlation, the operation MATLAB's ``filter2`` performs."""
    kh, kw = kernel.shape
    h, w = img.shape
    oh, ow = h - kh + 1, w - kw + 1
    if oh <= 0 or ow <= 0:
        raise ValueError(f"image {img.shape} smaller than window {kernel.shape}")
    out = np.zeros((oh, ow), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            k = kernel[i, j]
            if k != 0.0:
                out += k * img[i : i + oh, j : j + ow]
    return out


def mse_reference(x: np.ndarray, y: np.ndarray) -> float:
    d = x.astype(np.float64) - y.astype(np.float64)
    return float(np.mean(d * d))


def psnr_reference(x: np.ndarray, y: np.ndarray, data_range: float = 255.0) -> float:
    m = mse_reference(x, y)
    if m == 0.0:
        return float("inf")
    return float(10.0 * np.log10((data_range * data_range) / m))


def _ssim_maps(x, y, data_range, win_size, sigma, K1, K2):
    """Return ``(ssim_map, cs_map)``.

    ``cs_map`` is the contrast-structure factor alone -- the second half of the
    SSIM product.  It is what multi-scale SSIM accumulates at every scale but
    the coarsest.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")

    w = gaussian_window_2d(win_size, sigma)
    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    mu_x = _valid_correlate2d(x, w)
    mu_y = _valid_correlate2d(y, w)
    mu_xx = mu_x * mu_x
    mu_yy = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_xx = _valid_correlate2d(x * x, w) - mu_xx
    sigma_yy = _valid_correlate2d(y * y, w) - mu_yy
    sigma_xy = _valid_correlate2d(x * y, w) - mu_xy

    cs_map = (2.0 * sigma_xy + C2) / (sigma_xx + sigma_yy + C2)
    l_map = (2.0 * mu_xy + C1) / (mu_xx + mu_yy + C1)
    return l_map * cs_map, cs_map


def ssim_reference(
    x: np.ndarray,
    y: np.ndarray,
    data_range: float = 255.0,
    win_size: int = 11,
    sigma: float = 1.5,
    K1: float = 0.01,
    K2: float = 0.03,
    return_map: bool = False,
):
    """Single-channel SSIM, exactly as ``ssim_index.m`` computes it."""
    ssim_map, _ = _ssim_maps(x, y, data_range, win_size, sigma, K1, K2)
    if return_map:
        return float(ssim_map.mean()), ssim_map
    return float(ssim_map.mean())


# --------------------------------------------------------------------------- #
# pixel losses
# --------------------------------------------------------------------------- #


def l1_reference(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(x.astype(np.float64) - y.astype(np.float64))))


def charbonnier_reference(x: np.ndarray, y: np.ndarray, eps: float = 1e-3) -> float:
    """``mean sqrt(d^2 + eps^2)`` -- the LapSRN / Charbonnier penalty.

    Note the ``eps`` is squared inside the root.  Some implementations add a
    bare ``eps``; ours is the one where ``eps`` has the units of the residual,
    so the default is meaningful for 0..1 data as written.
    """
    d = x.astype(np.float64) - y.astype(np.float64)
    return float(np.mean(np.sqrt(d * d + float(eps) ** 2)))


def huber_reference(x: np.ndarray, y: np.ndarray, delta: float = 1.0) -> float:
    """Matches ``torch.nn.HuberLoss``: quadratic inside ``delta``, linear out."""
    d = np.abs(x.astype(np.float64) - y.astype(np.float64))
    delta = float(delta)
    quad = 0.5 * d * d
    lin = delta * (d - 0.5 * delta)
    return float(np.mean(np.where(d <= delta, quad, lin)))


# --------------------------------------------------------------------------- #
# luma
# --------------------------------------------------------------------------- #


def rgb_to_luma_reference(img: np.ndarray, mode: str = "bt601",
                          data_range: float = 255.0) -> np.ndarray:
    """``(3, H, W)`` RGB -> ``(H, W)`` luma, in the same units as the input."""
    img = np.asarray(img, dtype=np.float64)
    if img.shape[0] != 3:
        raise ValueError(f"expected a 3-channel image, got {img.shape}")
    try:
        cr, cg, cb, off = LUMA_COEFFS[mode]
    except KeyError:
        raise ValueError(f"unknown luma mode {mode!r}; "
                         f"expected one of {sorted(LUMA_COEFFS)}") from None
    return cr * img[0] + cg * img[1] + cb * img[2] + off * float(data_range)


# --------------------------------------------------------------------------- #
# MS-SSIM
# --------------------------------------------------------------------------- #


def _avg_pool2(x: np.ndarray) -> np.ndarray:
    """Non-overlapping 2x2 mean; an odd trailing row/column is dropped.

    This is ``F.avg_pool2d(x, 2)``, which is what every PyTorch MS-SSIM does.
    Wang's ``msssim.m`` instead runs a 2x2 box filter with MATLAB's ``'same'``
    zero padding and then keeps the odd-indexed samples, which differs at the
    borders and by a half-pixel phase.  We follow the PyTorch convention.
    """
    h, w = x.shape[-2] // 2 * 2, x.shape[-1] // 2 * 2
    v = x[..., :h, :w]
    return v.reshape(*v.shape[:-2], h // 2, 2, w // 2, 2).mean(axis=(-3, -1))


def ms_ssim_reference(
    x: np.ndarray,
    y: np.ndarray,
    data_range: float = 255.0,
    win_size: int = 11,
    sigma: float = 1.5,
    K1: float = 0.01,
    K2: float = 0.03,
    weights: Sequence[float] = MS_SSIM_WEIGHTS,
) -> float:
    """Single-channel MS-SSIM (Wang et al. 2003).

    ``prod_j cs_j^{w_j}`` over every scale but the last, times the full SSIM of
    the coarsest scale raised to its own weight.  Negative factors are clamped
    to zero before exponentiation -- a fractional power of a negative number is
    not real, and every implementation in circulation clamps the same way.
    """
    weights = list(weights)
    cx = np.asarray(x, dtype=np.float64)
    cy = np.asarray(y, dtype=np.float64)
    out = 1.0
    for i, wi in enumerate(weights):
        if i:
            cx, cy = _avg_pool2(cx), _avg_pool2(cy)
        if min(cx.shape[-2:]) < win_size:
            raise ValueError(
                f"image too small for {len(weights)} scales: scale {i} is "
                f"{cx.shape[-2:]} against an {win_size}x{win_size} window"
            )
        s_map, cs_map = _ssim_maps(cx, cy, data_range, win_size, sigma, K1, K2)
        v = float(s_map.mean()) if i == len(weights) - 1 else float(cs_map.mean())
        out *= max(v, 0.0) ** wi
    return out


# --------------------------------------------------------------------------- #
# GMSD
# --------------------------------------------------------------------------- #

# Prewitt pair from the GMSD paper, scaled by 1/3 as in the released code.
_PREWITT_X = np.array([[1.0, 0.0, -1.0]] * 3, dtype=np.float64) / 3.0
_PREWITT_Y = _PREWITT_X.T.copy()


def gmsd_reference(
    x: np.ndarray,
    y: np.ndarray,
    data_range: float = 255.0,
    T: Optional[float] = None,
    downsample: bool = True,
    eps: float = 0.0,
) -> float:
    """Gradient magnitude similarity deviation (Xue et al. 2014). Lower = better.

    Two deliberate deviations from the released MATLAB, both documented in the
    package README:

    * the 2x downsample is a clean non-overlapping 2x2 mean (``avg_pool2d``)
      rather than MATLAB's ``conv2(...,'same')`` + odd-index subsample, which
      is half a pixel out of phase and zero-pads the border;
    * the Prewitt pair is applied with ``'valid'`` support rather than
      zero-padded ``'same'``.  Zero padding invents a full-amplitude edge all
      the way round the frame, and the score is a *standard deviation*, so
      those fake edges move the number.

    ``T`` defaults to the paper's 170 rescaled to the data range; it has the
    units of a squared gradient, hence the ``L^2`` scaling.

    ``eps`` is added inside the gradient-magnitude root. The paper has no such
    term, and at the default it shifts the score by ~1e-9 relative -- but it is
    what keeps ``d|g|/dg`` finite on a flat patch, so the fast paths always
    carry one and the reference has to be able to reproduce it exactly.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    if T is None:
        T = 170.0 * (float(data_range) / 255.0) ** 2

    if downsample:
        x, y = _avg_pool2(x), _avg_pool2(y)

    gx1 = _valid_correlate2d(x, _PREWITT_X)
    gy1 = _valid_correlate2d(x, _PREWITT_Y)
    gx2 = _valid_correlate2d(y, _PREWITT_X)
    gy2 = _valid_correlate2d(y, _PREWITT_Y)
    g1 = np.sqrt(gx1 * gx1 + gy1 * gy1 + eps)
    g2 = np.sqrt(gx2 * gx2 + gy2 * gy2 + eps)

    q = (2.0 * g1 * g2 + T) / (g1 * g1 + g2 * g2 + T)
    return float(np.sqrt(((q - q.mean()) ** 2).mean()))


# --------------------------------------------------------------------------- #
# LPIPS (Zhang et al. 2018)
#
# Deliberately naive: an explicit tap-by-tap convolution and an explicit
# max-pool, both in float64. The point is not speed -- the gate runs it on
# 64x64 patches -- it is that this shares no code with the torch path, so a
# misplaced pool, a stride, or an epsilon on the wrong side of a square root
# shows up as a disagreement rather than as two implementations being wrong
# together.
# --------------------------------------------------------------------------- #

# The reference implementation's ScalingLayer: ImageNet mean/std expressed in
# [-1, 1] units.  Its normalize_tensor() adds eps to the *norm*, not to the
# sum of squares, which is a different function near zero.
_LPIPS_SHIFT = np.array([-0.030, -0.088, -0.188], dtype=np.float64).reshape(1, 3, 1, 1)
_LPIPS_SCALE = np.array([0.458, 0.448, 0.450], dtype=np.float64).reshape(1, 3, 1, 1)
_LPIPS_NORM_EPS = 1e-10


def load_lpips_weights(net: str = "alex") -> dict:
    """The shipped weight blob as float64 numpy arrays.

    Imports torch lazily: this module is otherwise numpy-only, and the blob is
    a torch archive because that is what both upstream projects publish.
    """
    import torch

    from .perceptual import lpips_weights_path

    path = lpips_weights_path(net)
    try:
        blob = torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        blob = torch.load(path, map_location="cpu")
    return {
        "channels": list(blob["channels"]),
        "pool_before": list(blob["pool_before"]),
        "trunk": [
            {
                "weight": t["weight"].double().numpy(),
                "bias": t["bias"].double().numpy(),
                "stride": int(t["stride"]),
                "padding": int(t["padding"]),
            }
            for t in blob["trunk"]
        ],
        "lin": [w.double().numpy() for w in blob["lin"]],
    }


def _conv2d_reference(x: np.ndarray, w: np.ndarray, b: np.ndarray,
                      stride: int, pad: int) -> np.ndarray:
    """(N,C,H,W) * (O,C,kh,kw) -> (N,O,oh,ow), summed tap by tap."""
    if pad:
        x = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    kh, kw = w.shape[2], w.shape[3]
    oh = (x.shape[2] - kh) // stride + 1
    ow = (x.shape[3] - kw) // stride + 1
    if oh <= 0 or ow <= 0:
        raise ValueError(f"input {x.shape} too small for a {kh}x{kw} kernel")
    out = np.zeros((x.shape[0], w.shape[0], oh, ow), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            patch = x[:, :, i:i + stride * oh:stride, j:j + stride * ow:stride]
            out += np.einsum("nchw,oc->nohw", patch, w[:, :, i, j])
    return out + b.reshape(1, -1, 1, 1)


def _maxpool2d_reference(x: np.ndarray, k: int = 3, stride: int = 2) -> np.ndarray:
    oh = (x.shape[2] - k) // stride + 1
    ow = (x.shape[3] - k) // stride + 1
    out = np.full((x.shape[0], x.shape[1], oh, ow), -np.inf, dtype=np.float64)
    for i in range(k):
        for j in range(k):
            np.maximum(out, x[:, :, i:i + stride * oh:stride,
                              j:j + stride * ow:stride], out=out)
    return out


def lpips_reference(x: np.ndarray, y: np.ndarray, data_range: float = 255.0,
                    weights: Optional[dict] = None) -> np.ndarray:
    """LPIPS per image, ``(N,)``. Lower is better; 0 is identical.

    ``x``/``y`` are ``(N,3,H,W)`` (or ``(3,H,W)``) in ``[0, data_range]``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    if x.ndim == 3:
        x, y = x[None], y[None]
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"expected (N,3,H,W), got {x.shape}")
    if weights is None:
        weights = load_lpips_weights()

    def taps(img: np.ndarray) -> list:
        h = (img * (2.0 / float(data_range)) - 1.0 - _LPIPS_SHIFT) / _LPIPS_SCALE
        out = []
        for layer, pool in zip(weights["trunk"], weights["pool_before"]):
            if pool:
                h = _maxpool2d_reference(h)
            h = _conv2d_reference(h, layer["weight"], layer["bias"],
                                  layer["stride"], layer["padding"])
            h = np.maximum(h, 0.0)
            out.append(h)
        return out

    total = np.zeros(x.shape[0], dtype=np.float64)
    for f0, f1, lin in zip(taps(x), taps(y), weights["lin"]):
        n0 = f0 / (np.sqrt((f0 ** 2).sum(axis=1, keepdims=True)) + _LPIPS_NORM_EPS)
        n1 = f1 / (np.sqrt((f1 ** 2).sum(axis=1, keepdims=True)) + _LPIPS_NORM_EPS)
        d = (n0 - n1) ** 2
        total += np.einsum("nchw,oc->n", d, lin[:, :, 0, 0]) / (d.shape[2] * d.shape[3])
    return total


# --------------------------------------------------------------------------- #
# SSIMULACRA 2 (Sneyers 2022/2023)
#
# Deliberately literal.  In particular the blur here is the *recursive* filter
# libjxl actually runs -- three coupled second-order IIR sections marched along
# each row and then each column, reading zero outside the image -- rather than
# the equivalent 11-tap FIR the torch path convolves with.  That equivalence is
# the one non-obvious claim in the fast implementation, so the gate must not
# assume it.
# --------------------------------------------------------------------------- #

_S2_C2 = 0.0009
_S2_NUM_SCALES = 6

# lib/jxl/cms/opsin_params.h
_S2_OPSIN = np.array([
    [0.30, 1.0 - 0.078 - 0.30, 0.078],
    [0.23, 1.0 - 0.078 - 0.23, 0.078],
    [0.24342268924547819, 0.20476744424496821,
     1.0 - 0.24342268924547819 - 0.20476744424496821],
], dtype=np.float64)
_S2_BIAS = 0.0037930732552754493

# tools/ssimulacra2.cc, Msssim::Score()
SSIMULACRA2_WEIGHTS = (
    0.0, 0.0007376606707406586, 0.0,
    0.0, 0.0007793481682867309, 0.0,
    0.0, 0.0004371155730107379, 0.0,
    1.1041726426657346, 0.00066284834129271, 0.00015231632783718752,
    0.0, 0.0016406437456599754, 0.0,
    1.8422455520539298, 11.441172603757666, 0.0,
    0.0007989109436015163, 0.000176816438078653, 0.0,
    1.8787594979546387, 10.94906990605142, 0.0,
    0.0007289346991508072, 0.9677937080626833, 0.0,
    0.00014003424285435884, 0.9981766977854967, 0.00031949755934435053,
    0.0004550992113792063, 0.0, 0.0,
    0.0013648766163243398, 0.0, 0.0,
    0.0, 0.0, 0.0,
    7.466890328078848, 0.0, 17.445833984131262,
    0.0006235601634041466, 0.0, 0.0,
    6.683678146179332, 0.00037724407979611296, 1.027889937768264,
    225.20515300849274, 0.0, 0.0,
    19.213238186143016, 0.0011401524586618361, 0.001237755635509985,
    176.39317598450694, 0.0, 0.0,
    24.43300999870476, 0.28520802612117757, 0.0004485436923833408,
    0.0, 0.0, 0.0,
    34.77906344483772, 44.835625328877896, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0008680556573291698, 0.0,
    0.0, 0.0, 0.0,
    0.0, 0.0005313191874358747, 0.0,
    0.00016533814161379112, 0.0, 0.0,
    0.0, 0.0, 0.0,
    0.0004179171803251336, 0.0017290828234722833, 0.0,
    0.0020827005846636437, 0.0, 0.0,
    8.826982764996862, 23.19243343998926, 0.0,
    95.1080498811086, 0.9863978034400682, 0.9834382792465353,
    0.0012286405048278493, 171.2667255897307, 0.9807858872435379,
    0.0, 0.0, 0.0,
    0.0005130064588990679, 0.0, 0.00010854057858411537,
)


def _s2_recursive_gaussian(sigma: float = 1.5):
    """``CreateRecursiveGaussian``: returns ``(radius, n2, d1)``.

    Charalampidis 2016.  Equation numbers are the ones libjxl cites.
    """
    radius = float(np.round(3.2795 * sigma + 0.2546))          # (57)
    pi_div_2r = np.pi / (2.0 * radius)
    omega = np.array([pi_div_2r, 3.0 * pi_div_2r, 5.0 * pi_div_2r])

    p = np.array([+1.0 / np.tan(0.5 * omega[0]),               # (37)
                  -1.0 / np.tan(0.5 * omega[1]),
                  +1.0 / np.tan(0.5 * omega[2])])
    r = np.array([+p[0] * p[0] / np.sin(omega[0]),             # (44)
                  -p[1] * p[1] / np.sin(omega[1]),
                  +p[2] * p[2] / np.sin(omega[2])])
    rho = np.exp(-0.5 * sigma * sigma * omega * omega) / radius  # (50)

    d13 = p[0] * r[1] - r[0] * p[1]                            # (52)
    zeta_15 = (p[1] * r[2] - r[1] * p[2]) / d13
    zeta_35 = (p[2] * r[0] - r[2] * p[0]) / d13

    a = np.array([p, r, [zeta_15, zeta_35, 1.0]])              # (56)
    gamma = np.array([1.0, radius * radius - sigma * sigma,    # (55)
                      zeta_15 * rho[0] + zeta_35 * rho[1] + rho[2]])
    beta = np.linalg.solve(a, gamma)                           # (53)

    n2 = -beta * np.cos(omega * (radius + 1.0))                # (33)
    d1 = -2.0 * np.cos(omega)
    return int(radius), n2, d1


def _s2_blur_axis(img: np.ndarray, axis: int, rg) -> np.ndarray:
    """``FastGaussian1D`` along one axis, vectorised over the other.

    ``y_k[n] = n2_k * (in[n-N-1] + in[n+N-1]) - d1_k * y_k[n-1] - y_k[n-2]``,
    started from a zero state at ``n = -N+1`` and reading zero outside the
    image -- exactly the scan in ``tools/gauss_blur.cc``.
    """
    n_rad, n2, d1 = rg
    v = np.moveaxis(img, axis, 0)
    size = v.shape[0]
    zero = np.zeros(v.shape[1:], dtype=np.float64)
    out = np.zeros_like(v)
    prev = [zero.copy() for _ in range(3)]
    prev2 = [zero.copy() for _ in range(3)]
    for n in range(-n_rad + 1, size):
        left = n - n_rad - 1
        right = n + n_rad - 1
        s = (v[left] if left >= 0 else zero) + (v[right] if right < size else zero)
        acc = zero.copy()
        for k in range(3):
            cur = n2[k] * s - d1[k] * prev[k] - prev2[k]
            prev2[k] = prev[k]
            prev[k] = cur
            acc = acc + cur
        if n >= 0:
            out[n] = acc
    return np.moveaxis(out, 0, axis)


def _s2_blur(img: np.ndarray, rg) -> np.ndarray:
    """``Blur::operator()``: horizontal scan, then vertical, on ``(3,H,W)``."""
    return _s2_blur_axis(_s2_blur_axis(img, 2, rg), 1, rg)


def _s2_srgb_to_linear(v: np.ndarray) -> np.ndarray:
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def _s2_xyb_positive(lin: np.ndarray) -> np.ndarray:
    """Linear sRGB ``(3,H,W)`` -> ``MakePositiveXYB(ToXYB(...))``."""
    mixed = np.einsum("ji,ihw->jhw", _S2_OPSIN, lin) + _S2_BIAS
    mixed = np.maximum(mixed, 0.0)
    mixed = np.cbrt(mixed) - np.cbrt(_S2_BIAS)
    x = 0.5 * (mixed[0] - mixed[1])
    y = 0.5 * (mixed[0] + mixed[1])
    b = mixed[2]
    return np.stack([x * 14.0 + 0.42, y + 0.01, (b - y) + 0.55])


def _s2_downsample(img: np.ndarray, f: int = 2) -> np.ndarray:
    """``Downsample()``: box mean with the source index clamped to the edge."""
    c, h, w = img.shape
    oh, ow = (h + f - 1) // f, (w + f - 1) // f
    out = np.zeros((c, oh, ow), dtype=np.float64)
    for iy in range(f):
        ys = np.minimum(np.arange(oh) * f + iy, h - 1)
        for ix in range(f):
            xs = np.minimum(np.arange(ow) * f + ix, w - 1)
            out += img[:, ys][:, :, xs]
    return out / (f * f)


def _s2_norms(v: np.ndarray):
    """1-norm and 4-norm per channel, as ``SSIMMap``/``EdgeDiffMap`` take them."""
    one = v.mean(axis=(1, 2))
    four = np.sqrt(np.sqrt((v ** 4).mean(axis=(1, 2))))
    return one, four


def ssimulacra2_reference(x: np.ndarray, y: np.ndarray,
                          data_range: float = 255.0) -> float:
    """SSIMULACRA 2 of one sRGB image pair. Higher is better; 100 is identical.

    ``x`` is the original and ``y`` the distorted image, ``(3, H, W)``, sRGB
    encoded in ``[0, data_range]``.  The metric is not symmetric in its
    arguments: two of its three error maps distinguish "the distortion added
    an edge" from "the distortion removed one".
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    if x.ndim != 3 or x.shape[0] != 3:
        raise ValueError(f"expected (3,H,W) sRGB, got {x.shape}")
    if min(x.shape[1:]) < 8:
        raise ValueError(f"SSIMULACRA 2 needs at least 8x8, got {x.shape[1:]}")

    rg = _s2_recursive_gaussian(1.5)
    lin1 = _s2_srgb_to_linear(x / float(data_range))
    lin2 = _s2_srgb_to_linear(y / float(data_range))

    per_scale = []
    prev_shape = lin1.shape[1:]
    for scale in range(_S2_NUM_SCALES):
        # The C++ tests the previous scale's dimensions: it shrinks its buffers
        # after this check, not before it.
        if min(prev_shape) < 8:
            break
        if scale:
            lin1 = _s2_downsample(lin1)
            lin2 = _s2_downsample(lin2)
        img1 = _s2_xyb_positive(lin1)
        img2 = _s2_xyb_positive(lin2)

        mu1 = _s2_blur(img1, rg)
        mu2 = _s2_blur(img2, rg)
        s11 = _s2_blur(img1 * img1, rg)
        s22 = _s2_blur(img2 * img2, rg)
        s12 = _s2_blur(img1 * img2, rg)

        num_m = 1.0 - (mu1 - mu2) * (mu1 - mu2)
        num_s = 2.0 * (s12 - mu1 * mu2) + _S2_C2
        den_s = (s11 - mu1 * mu1) + (s22 - mu2 * mu2) + _S2_C2
        d = np.maximum(1.0 - num_m * num_s / den_s, 0.0)

        e = (1.0 + np.abs(img2 - mu2)) / (1.0 + np.abs(img1 - mu1)) - 1.0
        ssim1, ssim4 = _s2_norms(d)
        art1, art4 = _s2_norms(np.maximum(e, 0.0))
        lost1, lost4 = _s2_norms(np.maximum(-e, 0.0))
        per_scale.append((ssim1, ssim4, art1, art4, lost1, lost4))
        prev_shape = lin1.shape[1:]

    # Msssim::Score(): channel-major, then scale, then norm, then the three
    # maps.  With fewer than six scales the weight index simply keeps counting,
    # which is upstream's behaviour and not a transcription slip.
    total = 0.0
    i = 0
    for c in range(3):
        for ssim1, ssim4, art1, art4, lost1, lost4 in per_scale:
            for norm, (s_v, a_v, l_v) in enumerate(
                    ((ssim1, art1, lost1), (ssim4, art4, lost4))):
                total += SSIMULACRA2_WEIGHTS[i] * abs(s_v[c]); i += 1
                total += SSIMULACRA2_WEIGHTS[i] * abs(a_v[c]); i += 1
                total += SSIMULACRA2_WEIGHTS[i] * abs(l_v[c]); i += 1

    s = total * 0.9562382616834844
    s = (2.326765642916932 * s - 0.020884521182843837 * s * s
         + 6.248496625763138e-05 * s * s * s)
    if s > 0:
        return float(100.0 - 10.0 * s ** 0.6276336467831387)
    return 100.0


# --------------------------------------------------------------------------- #
# Butteraugli
# --------------------------------------------------------------------------- #
#
# lib/jxl/butteraugli/butteraugli.cc (libjxl), statement for statement, in
# float64.  ``ButteraugliComparator`` path: ``OpsinDynamicsImage`` ->
# ``SeparateFrequencies`` -> ``DiffmapPsychoImage``, once at full and once at
# half resolution.  The only deliberate differences from the C++ are the
# precision and ``log`` where it calls ``FastLog2f`` (a rational approximation
# good to ~3e-7).

_BA_MIX = np.array([
    [0.29956550340058319, 0.63373087833825936, 0.077705617820981968],
    [0.22158691104574774, 0.69391388044116142, 0.0987313588422],
    [0.02, 0.02, 0.20480129041026129],
])
_BA_BIAS = np.array([1.7557483643287353, 1.7557483643287353, 12.226454707163354])
_BA_WMUL = (400.0, 1.50815703118, 0.0,
            2150.0, 10.6195433239, 16.2176043152,
            29.2353797994, 0.844626970982, 0.703646627719)
_BA_GLOBAL_SCALE = 1.0 / (17.83 * 0.79079917404)

# (dy, dx) of every tap of the 16 line kernels, MaltaUnit(MaltaTag) ...
_BA_MALTA_HF = (
    ((0, -4), (0, -3), (0, -2), (0, -1), (0, 0), (0, 1), (0, 2), (0, 3), (0, 4)),
    ((-4, 0), (-3, 0), (-2, 0), (-1, 0), (0, 0), (1, 0), (2, 0), (3, 0), (4, 0)),
    ((-3, -3), (-2, -2), (-1, -1), (0, 0), (1, 1), (2, 2), (3, 3)),
    ((-3, 3), (-2, 2), (-1, 1), (0, 0), (1, -1), (2, -2), (3, -3)),
    ((-4, 1), (-3, 1), (-2, 1), (-1, 0), (0, 0), (1, 0), (2, -1), (3, -1), (4, -1)),
    ((-4, -1), (-3, -1), (-2, -1), (-1, 0), (0, 0), (1, 0), (2, 1), (3, 1), (4, 1)),
    ((-1, -4), (-1, -3), (-1, -2), (0, -1), (0, 0), (0, 1), (1, 2), (1, 3), (1, 4)),
    ((1, -4), (1, -3), (1, -2), (0, -1), (0, 0), (0, 1), (-1, 2), (-1, 3), (-1, 4)),
    ((-3, -2), (-2, -1), (-1, -1), (0, 0), (1, 1), (2, 1), (3, 2)),
    ((-3, 2), (-2, 1), (-1, 1), (0, 0), (1, -1), (2, -1), (3, -2)),
    ((-2, -3), (-1, -2), (-1, -1), (0, 0), (1, 1), (1, 2), (2, 3)),
    ((-2, 3), (-1, 2), (-1, 1), (0, 0), (1, -1), (1, -2), (2, -3)),
    ((1, -4), (1, -3), (1, -2), (0, -1), (0, 0), (0, 1), (-1, 2), (-1, 3), (-1, 4)),
    ((-1, -4), (-1, -3), (-1, -2), (0, -1), (0, 0), (0, 1), (1, 2), (1, 3), (1, 4)),
    ((-4, -1), (-3, -1), (-2, -1), (-1, 0), (0, 0), (1, 0), (2, 1), (3, 1), (4, 1)),
    ((-4, 1), (-3, 1), (-2, 1), (-1, 0), (0, 0), (1, 0), (2, -1), (3, -1), (4, -1)),
)
# ... and MaltaUnit(MaltaTagLF), five taps each.
_BA_MALTA_LF = (
    ((0, -4), (0, -2), (0, 0), (0, 2), (0, 4)),
    ((-4, 0), (-2, 0), (0, 0), (2, 0), (4, 0)),
    ((-3, -3), (-2, -2), (0, 0), (2, 2), (3, 3)),
    ((-3, 3), (-2, 2), (0, 0), (2, -2), (3, -3)),
    ((-4, 1), (-2, 1), (0, 0), (2, -1), (4, -1)),
    ((-4, -1), (-2, -1), (0, 0), (2, 1), (4, 1)),
    ((-1, -4), (-1, -2), (0, 0), (1, 2), (1, 4)),
    ((1, -4), (1, -2), (0, 0), (-1, 2), (-1, 4)),
    ((-3, -2), (-2, -1), (0, 0), (2, 1), (3, 2)),
    ((-3, 2), (-2, 1), (0, 0), (2, -1), (3, -2)),
    ((-2, -3), (-1, -2), (0, 0), (1, 2), (2, 3)),
    ((-2, 3), (-1, 2), (0, 0), (1, -2), (2, -3)),
    ((2, -4), (1, -2), (0, 0), (-1, 2), (-2, 4)),
    ((-2, -4), (-1, -2), (0, 0), (1, 2), (2, 4)),
    ((-4, -2), (-2, -1), (0, 0), (2, 1), (4, 2)),
    ((-4, 2), (-2, 1), (0, 0), (2, -1), (4, -2)),
)


def _ba_kernel(sigma: float) -> np.ndarray:
    """``ComputeKernel``: a Gaussian truncated at ``int(2.25 * sigma)``."""
    r = max(1, int(2.25 * abs(sigma)))
    t = np.arange(-r, r + 1, dtype=np.float64)
    return np.exp(-t * t / (2.0 * sigma * sigma))


def _ba_blur_axis(img: np.ndarray, k: np.ndarray, axis: int) -> np.ndarray:
    v = np.moveaxis(img, axis, 0)
    n, r = v.shape[0], len(k) // 2
    out = np.zeros_like(v)
    if len(k) == 5:                       # Separable5: mirrored border
        k = k / k.sum()
        for t in range(-r, r + 1):
            i = np.arange(n) + t
            i = np.where(i < 0, -i - 1, i)
            i = np.where(i >= n, 2 * n - 1 - i, i)
            out += k[t + r] * v[i]
    else:                                 # truncated and renormalised border
        for i in range(n):
            lo, hi = max(0, i - r), min(n - 1, i + r)
            w = k[lo - i + r:hi - i + r + 1]
            out[i] = np.tensordot(w, v[lo:hi + 1], axes=(0, 0)) / w.sum()
    return np.moveaxis(out, 0, axis)


def _ba_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    k = _ba_kernel(sigma)
    return _ba_blur_axis(_ba_blur_axis(img, k, -1), k, -2)


def _ba_opsin(rgb: np.ndarray, intensity_target: float) -> np.ndarray:
    """``OpsinDynamicsImage``: linear RGB -> Butteraugli's XYB."""
    def absorb(v):
        return np.einsum("ji,ihw->jhw", _BA_MIX, v) + _BA_BIAS[:, None, None]

    def gamma(v):
        return 19.245013259874995 * np.log(np.maximum(v, 0.0) + 9.9710635769299145) \
            - 23.16046239805755

    pre = np.maximum(absorb(_ba_blur(rgb, 1.2) * intensity_target),
                     _BA_BIAS[:, None, None])
    pre = np.maximum(pre, 1e-4)
    sens = np.maximum(gamma(pre) / pre, 1e-4)
    cur = np.maximum(absorb(rgb * intensity_target) * sens, _BA_BIAS[:, None, None])
    return np.stack([cur[0] - cur[1], cur[0] + cur[1], cur[2]])


def _ba_remove_around_zero(x, w):
    return np.where(x > w, x - w, np.where(x < -w, x + w, 0.0))


def _ba_amplify_around_zero(x, w):
    return np.where(x > w, x + w, np.where(x < -w, x - w, x + x))


def _ba_maximum_clamp(v, m):
    mul = 0.724216145665
    return np.where(v >= m, (v - m) * mul + m,
                    np.where(v < -m, (v + m) * mul - m, v))


def _ba_separate(xyb: np.ndarray):
    """``SeparateFrequencies``: ``(lf[3], mf[3], hf[2], uhf[2])``."""
    lf = _ba_blur(xyb, 7.15593339443)
    mf = xyb - lf
    lf = np.stack([lf[0] * 33.832837186260, lf[1] * 14.458268100570,
                   (lf[2] - 0.362267051518 * lf[1]) * 49.87984651440])

    low = _ba_blur(mf, 3.22489901262)
    hf = mf[:2] - low[:2]
    mf = np.stack([_ba_remove_around_zero(low[0], 0.29),
                   _ba_amplify_around_zero(low[1], 0.1), low[2]])
    s = 0.653020556257                                     # SuppressXByY
    hf[0] = hf[0] * (46.0 / (hf[1] * hf[1] + 46.0) * (1.0 - s) + s)

    low = _ba_blur(hf, 1.56416327805)
    uhf_x = _ba_remove_around_zero(hf[0] - low[0], 0.04)
    hf_x = _ba_remove_around_zero(low[0], 1.5)
    hf_y = _ba_maximum_clamp(low[1], 28.4691806922)
    uhf_y = _ba_maximum_clamp(hf[1] - hf_y, 5.19175294647) * 2.69313763794
    hf_y = _ba_amplify_around_zero(hf_y * 2.155, 0.132)
    return lf, mf, np.stack([hf_x, hf_y]), np.stack([uhf_x, uhf_y])


def _ba_half_open(r0, r1, small, big):
    """Signed distance of ``r1`` outside ``[small, big] * |r0|``, on r0's side."""
    a = np.abs(r0)
    s = np.where(r0 < 0, -1.0, 1.0)
    t = s * r1
    return s * (np.maximum(small * a - t, 0.0) - np.maximum(t - big * a, 0.0))


def _ba_malta(r0, r1, w_0gt1, w_0lt1, norm1, lf: bool) -> np.ndarray:
    """``MaltaDiffMap`` / ``MaltaDiffMapLF``."""
    mulli = 0.611612573796 if lf else 0.39905817637
    length = 3.75
    w0 = mulli * np.sqrt(0.5 * w_0gt1) / (length * 2 + 1) * norm1
    w1 = mulli * np.sqrt(0.33 * w_0lt1) / (length * 2 + 1) * norm1
    den = norm1 + 0.5 * (np.abs(r0) + np.abs(r1))
    diffs = w0 / den * (r0 - r1) + w1 / den * _ba_half_open(r0, r1, 0.55, 1.05)

    h, w = diffs.shape
    p = np.pad(diffs, 4)
    out = np.zeros_like(diffs)
    for line in (_BA_MALTA_LF if lf else _BA_MALTA_HF):
        acc = np.zeros_like(diffs)
        for dy, dx in line:
            acc += p[4 + dy:4 + dy + h, 4 + dx:4 + dx + w]
        out += acc * acc
    return out


def _ba_l2_asymmetric(r0, r1, w_0gt1, w_0lt1):
    d = r0 - r1
    v = _ba_half_open(r0, r1, 0.4, 1.0)
    return 0.8 * w_0gt1 * d * d + 0.8 * w_0lt1 * v * v


def _ba_fuzzy_erosion(v: np.ndarray) -> np.ndarray:
    h, w = v.shape
    p = np.pad(v, 3, constant_values=np.inf)
    cand = [v, 2 * v, 2 * v]
    for dy in (-3, 0, 3):
        for dx in (-3, 0, 3):
            if dy or dx:
                cand.append(p[3 + dy:3 + dy + h, 3 + dx:3 + dx + w])
    m = np.sort(np.stack(cand), axis=0)
    return 0.45 * m[0] + 0.3 * m[1] + 0.25 * m[2]


def _ba_diffmap(rgb0, rgb1, intensity_target, hf_asymmetry, xmul) -> np.ndarray:
    lf0, mf0, hf0, uhf0 = _ba_separate(_ba_opsin(rgb0, intensity_target))
    lf1, mf1, hf1, uhf1 = _ba_separate(_ba_opsin(rgb1, intensity_target))
    a = hf_asymmetry
    ra = np.sqrt(a)
    w = _BA_WMUL

    ac_x = (_ba_malta(uhf0[0], uhf1[0], 173.5 * a, 173.5 / a, 5.0, False)
            + _ba_malta(hf0[0], hf1[0], 6923.99476109 * ra, 6923.99476109 / ra,
                        8051.15833247, True)
            + _ba_malta(mf0[0], mf1[0], 8246.75321353, 8246.75321353,
                        1009002.70582, True)
            + _ba_l2_asymmetric(hf0[0], hf1[0], w[0] * a, w[0] / a)
            + w[3] * (mf0[0] - mf1[0]) ** 2)
    ac_y = (_ba_malta(uhf0[1], uhf1[1], 1.10039032555 * a, 1.10039032555 / a,
                      71.7800275169, False)
            + _ba_malta(hf0[1], hf1[1], 18.7237414387 * ra, 18.7237414387 / ra,
                        4498534.45232, True)
            + _ba_malta(mf0[1], mf1[1], 37.0819870399, 37.0819870399,
                        130262059.556, True)
            + _ba_l2_asymmetric(hf0[1], hf1[1], w[1] * a, w[1] / a)
            + w[4] * (mf0[1] - mf1[1]) ** 2)
    ac_b = w[5] * (mf0[2] - mf1[2]) ** 2
    dc = [w[6 + c] * (lf0[c] - lf1[c]) ** 2 for c in range(3)]

    def activity(hf, uhf):
        xd = (uhf[0] + hf[0]) * 2.5
        yd = uhf[1] * 0.4 + hf[1] * 0.4
        m = np.sqrt(xd * xd + yd * yd)
        mul = 6.19424080439
        bias = mul * 12.61050594197
        return _ba_blur(np.sqrt(mul * m + bias) - np.sqrt(bias), 2.7)

    act0, act1 = activity(hf0, uhf0), activity(hf1, uhf1)
    ac_y = ac_y + 10.0 * (act0 - act1) ** 2
    mask = _ba_fuzzy_erosion(act0)

    def curve(v, offset, scaler, mul):
        return (_BA_GLOBAL_SCALE * (1.0 + mul / (scaler * v + offset))) ** 2

    m_ac = curve(mask, 0.829591754942, 0.451936922203, 2.5485944793)
    m_dc = curve(mask, 0.20025578522, 3.87449418804, 0.505054525019)
    return np.sqrt((dc[0] * xmul + dc[1] + dc[2]) * m_dc
                   + (ac_x * xmul + ac_y + ac_b) * m_ac)


def butteraugli_reference(x: np.ndarray, y: np.ndarray, data_range: float = 255.0,
                          *, intensity_target: float = 80.0,
                          hf_asymmetry: float = 1.0, xmul: float = 1.0,
                          linear: bool = False) -> np.ndarray:
    """Butteraugli's ``(H, W)`` difference map of one sRGB pair, ``(3, H, W)``.

    ``x`` is the original.  The score libjxl calls *the* Butteraugli distance
    is ``map.max()``; :func:`butteraugli_pnorm_reference` is the other number
    ``butteraugli_main`` prints.  ``linear=True`` skips the sRGB decoding.
    """
    x = np.asarray(x, dtype=np.float64) / float(data_range)
    y = np.asarray(y, dtype=np.float64) / float(data_range)
    if x.shape != y.shape or x.ndim != 3 or x.shape[0] != 3:
        raise ValueError(f"expected two (3,H,W) images, got {x.shape} / {y.shape}")
    if not linear:
        x, y = _s2_srgb_to_linear(x), _s2_srgb_to_linear(y)

    h, w = x.shape[1:]
    if h < 8 or w < 8:                    # ButteraugliDiffmapSmall<8>
        bh, bw = max(8 - h, 0), max(8 - w, 0)
        pad = ((0, 0), (bh // 2, bh - bh // 2), (bw // 2, bw - bw // 2))
        d = butteraugli_reference(
            np.pad(x, pad, "edge"), np.pad(y, pad, "edge"), 1.0,
            intensity_target=intensity_target, hf_asymmetry=hf_asymmetry,
            xmul=xmul, linear=True)
        return d[bh // 2:bh // 2 + h, bw // 2:bw // 2 + w]

    args = (intensity_target, hf_asymmetry, xmul)
    d = _ba_diffmap(x, y, *args)
    if (h + 1) // 2 >= 8 and (w + 1) // 2 >= 8:
        sub = _ba_diffmap(_s2_downsample(x), _s2_downsample(y), *args)
        up = np.repeat(np.repeat(sub, 2, 0), 2, 1)[:h, :w]
        d = d * (1.0 - 0.3 * 0.5) + 0.5 * up               # AddSupersampled2x
    return d


def butteraugli_pnorm_reference(diffmap: np.ndarray, p: float = 3.0) -> float:
    """``ComputeDistanceP``: the mean of the p-, 2p- and 4p-norms."""
    d = np.asarray(diffmap, dtype=np.float64)
    return float(np.mean([np.mean(d ** (p * k)) ** (1.0 / (p * k)) for k in (1, 2, 4)]))


# --------------------------------------------------------------------------- #
# ColorVideoVDP
# --------------------------------------------------------------------------- #
#
# pycvvdp 0.5.8 (gfxdisp/ColorVideoVDP), the base ``cvvdp`` model with its
# shipped parameter file, in float64 numpy: display model -> DKL opponent
# colour -> temporal channels -> Weber-contrast Laplacian pyramid ->
# castleCSF sensitivity -> mutual masking -> pooling -> JOD.  Function names
# follow upstream's.

_CV_XYZ_TO_LMS2006 = np.array([
    [0.187596268556126, 0.585168649077728, -0.026384263306304],
    [-0.133397430663221, 0.405505777260049, 0.034502127690364],
    [0.000244379021663, -0.000542995890619, 0.019406849066323]])
_CV_LMS2006_TO_DKLD65 = np.array([
    [1.0, 1.0, 0.0],
    [1.0, -2.311130179947035, 0.0],
    [-1.0, -1.0, 50.977571328718781]])


def _cv_json(name: str) -> dict:
    import json
    from pathlib import Path

    p = Path(__file__).resolve().parent / "weights" / "cvvdp" / (name + ".json")
    return json.loads(p.read_text(encoding="utf-8"))


def _cv_display(name: str):
    """``(v01 -> absolute linear RGB, RGB -> DKL matrix, pixels per degree)``."""
    m = _cv_json("display_models")[name]
    cs = _cv_json("color_spaces")[m.get("colorspace", "sRGB")]
    peak = float(m["max_luminance"])
    contrast = (peak / m["min_luminance"] if "min_luminance" in m
                else m.get("contrast", 500))
    amb, expo = m.get("E_ambient", 0), m.get("exposure", 1)
    black = peak / contrast
    refl = amb / np.pi * m.get("k_refl", 0.005)
    eotf = cs["EOTF"]

    def pq(v):
        t = v ** (1.0 / 78.84375)
        return 10000.0 * (np.maximum(t - 0.8359375, 0.0)
                          / (18.8515625 - 18.6875 * t)) ** (1.0 / 0.1593017578125)

    def hlg(v):
        g = 1.2
        if peak > 1000:
            g = (1.2 + 0.42 * np.log10(peak / 1000)
                 - 0.07623 * np.log10(max(amb, 0.001) / 5))
        a = 0.17883277
        b, c = 1 - 4 * a, 0.5 - a * np.log(4 * a)
        s = np.where(v <= 0.5, v * v / 3.0, (np.exp((v - c) / a) + b) / 12.0)
        ys = 0.2627 * s[:, 0] + 0.6780 * s[:, 1] + 0.0593 * s[:, 2]
        return ys[:, None] ** (g - 1.0) * s

    def forward(v):
        if eotf == "linear":
            return np.clip(v * expo, max(0.005, black), peak) + refl
        v = np.clip(v, 0.0, 1.0)
        if eotf == "PQ":
            return np.clip(pq(v) * expo, 0.005, peak) + black + refl
        rel = (_s2_srgb_to_linear(v) if eotf == "sRGB"
               else hlg(v) if eotf == "HLG" else v ** float(eotf))
        if expo != 1 or eotf not in ("sRGB", "HLG"):
            rel = np.clip(rel * expo, 0.0, 1.0)
        return (peak - black) * rel + black + refl

    if "pixels_per_degree" in m:
        ppd = m["pixels_per_degree"]
    else:
        w, h = m["resolution"]
        ar = w / h
        dist = m.get("viewing_distance_meters",
                     m.get("viewing_distance_inches", 0) * 0.0254)
        if "fov_diagonal" in m:
            px = np.hypot(w, h) / (2.0 * np.tan(np.radians(m["fov_diagonal"] * 0.5)))
            height = 2 * (h / 2 / px) * dist
        else:
            diag = (m["diagonal_size_meters"] / 0.0254 if "diagonal_size_meters" in m
                    else m["diagonal_size_inches"])
            height = np.sqrt((diag * 25.4) ** 2 / (1 + ar ** 2)) / 1000
        ppd = 1.0 / (2 * np.degrees(np.arctan(0.5 * (ar * height) / w / dist)))

    rgb2xyz = np.array([cs["RGB2X"], cs["RGB2Y"], cs["RGB2Z"]], dtype=np.float64)
    return forward, _CV_LMS2006_TO_DKLD65 @ _CV_XYZ_TO_LMS2006 @ rgb2xyz, float(ppd)


def _cv_safe_pow(x, p):
    return (x + 1e-5) ** p - 1e-5 ** p


def _cv_lp_norm(x, p, axis, normalize):
    n = 1.0
    if normalize:
        n = np.prod([x.shape[a] for a in np.atleast_1d(axis)])
    return _cv_safe_pow(_cv_safe_pow(x, p).sum(axis=axis) / n, 1.0 / p)


def _cv_temporal_filters(fps: float, par: dict) -> np.ndarray:
    """``get_temporal_filters``: ``(4, N)`` -- Y sust., rg, yv, Y transient."""
    n = int(np.ceil(0.250 * fps / 2) * 2) + 1
    om = np.linspace(0, fps / 2, n // 2 + 1)
    s, b = par["sigma_tf"], par["beta_tf"]
    r = [np.exp(-om ** b[c] / s[c]) for c in range(3)]
    r.append(np.exp(-(om ** b[3] - 5.0 ** b[3]) ** 2 / s[3]))
    return np.stack([np.fft.fftshift(np.fft.irfft(v, n=n)) for v in r])


def _cv_reduce_axis(x: np.ndarray, axis: int) -> np.ndarray:
    k = (0.05, 0.25, 0.4, 0.25, 0.05)
    v = np.moveaxis(x, axis, 0)
    p = np.concatenate([v[1::-1], v, v[:-3:-1]])           # symmetric padding
    n = (v.shape[0] + 1) // 2
    return np.moveaxis(sum(k[t] * p[t:t + 2 * n - 1:2] for t in range(5)), 0, axis)


def _cv_expand_axis(x: np.ndarray, size: int, axis: int) -> np.ndarray:
    k = (0.05, 0.25, 0.4, 0.25, 0.05)
    v = np.moveaxis(x, axis, 0)
    z = np.zeros((size + 4,) + v.shape[1:])
    z[2:-2:2] = v                                          # interleave zeros
    z[0] = v[0]
    z[-2 + size % 2] = v[-1]
    return np.moveaxis(sum(2 * k[t] * z[t:t + size] for t in range(5)), 0, axis)


def _cv_blur(m: np.ndarray) -> np.ndarray:
    """torchvision ``GaussianBlur(13, 3)``: reflected border."""
    t = np.arange(-6, 7, dtype=np.float64)
    k = np.exp(-0.5 * (t / 3.0) ** 2)
    k /= k.sum()
    for ax in (-2, -1):
        v = np.moveaxis(m, ax, 0)
        p = np.concatenate([v[6:0:-1], v, v[-2:-8:-1]])
        m = np.moveaxis(sum(k[i] * p[i:i + v.shape[0]] for i in range(13)), 0, ax)
    return m


def cvvdp_reference(x: np.ndarray, y: np.ndarray, data_range: float = 255.0,
                    *, display: str = "standard_4k",
                    fps: Optional[float] = None) -> float:
    """ColorVideoVDP quality in JOD of one image or clip. 10 is identical.

    ``x`` is the reference and ``y`` the test -- upstream's ``predict`` takes
    them the other way round.  ``(3, H, W)`` is an image; ``(T, 3, H, W)`` with
    ``fps`` is a clip.  A one-frame clip is an image, as upstream.
    """
    par = _cv_json("cvvdp_parameters")
    lut = _cv_json("csf_lut_weber_fixed_size")
    forward, m_dkl, ppd = _cv_display(display)

    x = np.asarray(x, dtype=np.float64) / float(data_range)
    y = np.asarray(y, dtype=np.float64) / float(data_range)
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {x.shape} vs {y.shape}")
    if x.ndim == 3:
        x, y = x[None], y[None]
    frames = x.shape[0]
    if frames > 1 and not fps:
        raise ValueError("a clip needs fps")

    def dkl(v):
        return np.einsum("ji,tihw->tjhw", m_dkl, forward(v))

    test, refr = dkl(y), dkl(x)
    if frames > 1:
        f = _cv_temporal_filters(fps, par)
        n = f.shape[1]

        def temporal(v):
            p = np.concatenate([np.repeat(v[:1], n - 1, axis=0), v])
            return np.stack([sum(f[c][j] * p[n - 1 - j:len(p) - j, 0 if c == 3 else c]
                                 for j in range(n)) for c in range(4)], axis=1)
        test, refr = temporal(test), temporal(refr)
    nch = test.shape[1]

    # pyramid height and band frequencies (lpyr_dec.__init__)
    h, w = x.shape[-2:]
    max_levels = int(np.floor(np.log2(min(h, w)))) - 1
    bands = np.concatenate([[1.0], 2.0 ** -np.arange(0.0, 14.0) * 0.3228]) * ppd / 2.0
    height = int(np.clip(np.nonzero(bands <= 0.2)[0][0] + 1, 0, max_levels))
    freqs = np.array([1.0] + [0.3228 * 2.0 ** -k for k in range(height)]) * ppd / 2.0
    freqs[-1] = 0.1

    def gaussian(v):
        out = [v]
        for _ in range(height):
            out.append(_cv_reduce_axis(_cv_reduce_axis(out[-1], -2), -1))
        return out

    gt, gr = gaussian(test), gaussian(refr)

    log_l = np.log10(lut["L_bkg"])
    log_rho = np.log10(lut["rho"])
    table = [np.array(lut[k]) for k in ("o0_c1", "o0_c2", "o0_c3", "o5_c1")]
    corr = 10.0 ** (par["sensitivity_correction"] / 20.0)

    def sensitivity(rho, log_bkg):                          # -> (T, nch, h, w)
        r = np.log10(rho)
        i = int(np.clip(np.searchsorted(log_rho, r) - 1, 0, len(log_rho) - 2))
        out = []
        for c in range(nch):
            t = table[c]
            line = t[:, i] + (t[:, i + 1] - t[:, i]) / (log_rho[i + 1] - log_rho[i]) \
                * (r - log_rho[i])
            pos = np.clip((log_bkg - log_l[0]) / (log_l[-1] - log_l[0])
                          * (len(log_l) - 1), 0, len(log_l) - 1)
            lo = pos.astype(np.int64)
            hi = np.minimum(lo + 1, len(log_l) - 1)
            fr = pos - lo
            out.append(10.0 ** (line[lo] * (1 - fr) + line[hi] * fr) * corr)
        return np.concatenate(out, axis=1)

    p = par["mask_p"]
    q = np.array(par["mask_q"])[:nch].reshape(1, nch, 1, 1)
    gain = np.array([1.0, 1.45, 1.0, 1.0])[:nch].reshape(1, nch, 1, 1)
    xcm = (2.0 ** np.array(par["xcm_weights"])).reshape(4, 4)[:nch, :nch]
    d_max = 10.0 ** par["d_max"]

    q_band = np.zeros((nch, frames, height + 1))
    for b in range(height + 1):
        if b == height:
            lt = np.maximum(gt[b][:, :1], 0.01).mean(axis=(-1, -2), keepdims=True)
            lr = np.maximum(gr[b][:, :1], 0.01).mean(axis=(-1, -2), keepdims=True)
            ct, cr = gt[b], gr[b]
        else:
            size = gt[b].shape[-2:]
            et, er = (_cv_expand_axis(_cv_expand_axis(g[b + 1], size[0], -2), size[1], -1)
                      for g in (gt, gr))
            lt, lr = np.maximum(et[:, :1], 0.01), np.maximum(er[:, :1], 0.01)
            ct, cr = gt[b] - et, gr[b] - er
        mul = 1.0 if b in (0, height) else 2.0             # get_band()
        ct = np.minimum(ct / lt, 1000.0) * mul
        cr = np.minimum(cr / lr, 1000.0) * mul
        s = sensitivity(freqs[b], np.log10(lr))
        if b == height:
            d = np.abs(ct - cr) * s
        else:
            tp, rp = ct * s * gain, cr * s * gain
            mm = np.minimum(np.abs(tp), np.abs(rp))
            if min(mm.shape[-2:]) > int(par["pu_dilate"] * 2):
                mm = _cv_blur(mm)
            mm = _cv_safe_pow(np.abs(mm * 10.0 ** par["mask_c"]), q)
            m = np.einsum("tihw,ij->tjhw", mm, xcm)
            du = _cv_safe_pow(np.abs(tp - rp), p) / (1.0 + m)
            d = d_max * du / (d_max + du)
        q_band[:, :, b] = _cv_lp_norm(d, par["beta"], (-2, -1), True).T

    ch_w = np.array([1.0, par["ch_chrom_w"], par["ch_chrom_w"], par["ch_trans_w"]])[:nch]
    band_w = np.ones((nch, height + 1))
    band_w[:, -1] = np.array(par["baseband_weight"])[:nch]
    q_sc = _cv_lp_norm(q_band * (ch_w[:, None] * band_w)[:, None], par["beta_sch"], 2, False)
    q_tc = _cv_lp_norm(q_sc, par["beta_tch"], 0, False)
    score = (q_tc[0] * par["image_int"] if frames == 1
             else _cv_lp_norm(q_tc, par["beta_t"], 0, True))
    a, e = par["jod_a"], par["jod_exp"]
    if score <= 0.1:                                       # met2jod
        return float(10.0 - a * 0.1 ** (e - 1.0) * score)
    return float(10.0 - a * score ** e)
