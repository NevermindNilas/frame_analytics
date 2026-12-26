"""Stateful wrappers.

The functional API is stateless and re-derives the Gaussian window, the
constants and (under ``torch.compile``) the guard checks on every call.  That
is irrelevant for a 4K frame and very relevant for a 256x256 patch in a
training loop, where launch overhead dominates.

``SSIM``/``MSE``/``PSNR`` cache what they can.  ``StreamingMetrics`` goes
further: for a fixed frame shape it captures the whole computation into a CUDA
graph, so scoring a frame is one graph replay -- a handful of microseconds of
CPU time regardless of how many kernels are involved.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import torch
import torch.nn as nn

from .functional import (
    MS_SSIM_WEIGHTS,
    _infer_data_range,
    charbonnier,
    gms,
    gmsd,
    huber,
    l1,
    ms_ssim,
    mse,
    psnr,
    ssim,
)
from .perceptual import lpips
from .ssimulacra2 import ssimulacra2
from .ms_gmsd import ms_gmsd as _ms_gmsd
from .vifp import vifp as _vifp
from .iwssim import _runs_native as _iw_ssim_runs_native, iw_ssim as _iw_ssim
from .dss import dss as _dss
from .nlpd import nlpd as _nlpd
from .fsim import fsim as _fsim, fsimc as _fsimc
from .srsim import srsim as _srsim, srsimc as _srsimc
from .vsi import vsi as _vsi
from .mdsi import mdsi as _mdsi
from .haarpsi import haarpsi as _haarpsi
from .adm import adm_like as _adm_like
from .psnrhvs import psnr_hvs as _psnr_hvs, psnr_hvs_m as _psnr_hvs_m
from .ciede2000 import ciede2000 as _ciede2000
from .flip import flip as _flip
from .scielab import scielab as _scielab
from .butteraugli import _max_and_3norm as _butteraugli_both, butteraugli as _butteraugli
from .cvvdp import (CVVDPState as _CVVDPState, _push_clip as _cvvdp_push,
                    cvvdp as _cvvdp, cvvdp_display as _cvvdp_display)

__all__ = ["MSE", "PSNR", "SSIM", "MSSSIM", "GMSD", "L1", "Charbonnier",
           "Huber", "LPIPS", "SSIMULACRA2", "MS_GMSD", "VIFP", "IWSSIM",
           "DSS", "NLPD", "FSIM", "SRSIM", "VSI", "MDSI", "HAARPSI",
           "ADM_LIKE", "PSNR_HVS", "PSNR_HVS_M", "CIEDE2000", "FLIP",
           "SCIELAB", "BUTTERAUGLI", "CVVDP", "StreamingMetrics"]


class MSE(nn.Module):
    def __init__(self, reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 out_dtype: torch.dtype = torch.float64, luma=None,
                 crop_border: int = 0):
        super().__init__()
        self.reduction = reduction
        self.dtype_ = dtype
        self.out_dtype = out_dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return mse(x, y, reduction=self.reduction, dtype=self.dtype_,
                   out_dtype=self.out_dtype, luma=self.luma,
                   crop_border=self.crop_border)


class PSNR(nn.Module):
    """``PSNR(luma="matlab", crop_border=scale)`` is the Y-PSNR of the
    super-resolution literature."""

    def __init__(self, data_range: Optional[float] = None, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None,
                 out_dtype: torch.dtype = torch.float64, eps: float = 0.0,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.out_dtype = out_dtype
        self.eps = eps
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return psnr(x, y, data_range=self.data_range, reduction=self.reduction,
                    dtype=self.dtype_, out_dtype=self.out_dtype, eps=self.eps,
                    luma=self.luma, crop_border=self.crop_border)


class SSIM(nn.Module):
    """SSIM as a module. Differentiable through the portable PyTorch path.

    Note the native kernels are inference-only; when ``x.requires_grad`` the
    dispatcher automatically falls back to the autograd-capable path.
    """

    def __init__(self, data_range: Optional[float] = None, win_size: int = 11,
                 sigma: float = 1.5, K: Sequence[float] = (0.01, 0.03),
                 reduction: str = "mean", return_map: bool = False,
                 dtype: Optional[torch.dtype] = None, downsample: bool = False,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.win_size = win_size
        self.sigma = sigma
        self.K = tuple(K)
        self.reduction = reduction
        self.return_map = return_map
        self.dtype_ = dtype
        self.downsample = downsample
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return ssim(x, y, data_range=self.data_range, win_size=self.win_size,
                    sigma=self.sigma, K=self.K, reduction=self.reduction,
                    return_map=self.return_map, dtype=self.dtype_,
                    downsample=self.downsample, luma=self.luma,
                    crop_border=self.crop_border)

    def loss(self, x, y):
        """``1 - SSIM``, for use as a training objective."""
        return 1.0 - self.forward(x, y)


class MSSSIM(nn.Module):
    """Multi-scale SSIM. ``.loss()`` gives ``1 - MS-SSIM``.

    The usual restoration objective is a mix, e.g.
    ``0.84 * MSSSIM().loss(p, t) + 0.16 * L1()(p, t)`` (Zhao et al. 2016).
    """

    def __init__(self, data_range: Optional[float] = None, win_size: int = 11,
                 sigma: float = 1.5, K: Sequence[float] = (0.01, 0.03),
                 weights: Optional[Sequence[float]] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.win_size = win_size
        self.sigma = sigma
        self.K = tuple(K)
        self.weights = tuple(weights) if weights is not None else MS_SSIM_WEIGHTS
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return ms_ssim(x, y, data_range=self.data_range, win_size=self.win_size,
                       sigma=self.sigma, K=self.K, weights=self.weights,
                       reduction=self.reduction, dtype=self.dtype_,
                       luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class GMSD(nn.Module):
    """Gradient magnitude similarity. ``forward`` is the deviation (the metric).

    ``.loss()`` is ``1 - mean(GMS)`` rather than the deviation itself: the
    deviation's derivative blows up as the two images converge, which is
    exactly where a training run lives.
    """

    def __init__(self, data_range: Optional[float] = None,
                 T: Optional[float] = None, eps: Optional[float] = None,
                 downsample: bool = True, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None, luma=None,
                 crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.T = T
        self.eps = eps
        self.downsample = downsample
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def _kwargs(self):
        return dict(data_range=self.data_range, T=self.T, eps=self.eps,
                    downsample=self.downsample, reduction=self.reduction,
                    dtype=self.dtype_, luma=self.luma,
                    crop_border=self.crop_border)

    def forward(self, x, y):
        return gmsd(x, y, **self._kwargs())

    def loss(self, x, y):
        return 1.0 - gms(x, y, **self._kwargs())


class _PixelLoss(nn.Module):
    """Shared plumbing for the three pointwise losses.

    ``forward`` and ``loss`` are the same thing here -- unlike SSIM, these are
    already penalties -- but both names exist so the modules are drop-in for
    each other in a training script.
    """

    _fn = None

    def __init__(self, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None,
                 out_dtype: torch.dtype = torch.float64, luma=None,
                 crop_border: int = 0):
        super().__init__()
        self.reduction = reduction
        self.dtype_ = dtype
        self.out_dtype = out_dtype
        self.luma = luma
        self.crop_border = crop_border
        self.extra = {}

    def forward(self, x, y):
        return type(self)._fn(x, y, reduction=self.reduction, dtype=self.dtype_,
                              out_dtype=self.out_dtype, luma=self.luma,
                              crop_border=self.crop_border, **self.extra)

    def loss(self, x, y):
        return self.forward(x, y)


class L1(_PixelLoss):
    """Mean absolute error."""

    _fn = staticmethod(l1)


class Charbonnier(_PixelLoss):
    """Charbonnier penalty; ``eps`` is the width of the quadratic region."""

    _fn = staticmethod(charbonnier)

    def __init__(self, eps: float = 1e-3, **kwargs):
        super().__init__(**kwargs)
        self.extra = {"eps": float(eps)}


class Huber(_PixelLoss):
    """Huber loss, matching ``torch.nn.HuberLoss``."""

    _fn = staticmethod(huber)

    def __init__(self, delta: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.extra = {"delta": float(delta)}


class LPIPS(nn.Module):
    """Learned perceptual similarity (Zhang et al. 2018). Lower is better.

    ``forward`` and ``.loss()`` are the same thing -- LPIPS is already a
    penalty -- but both names exist so this is drop-in for the other modules.

    The usual reason to reach for it: PSNR, SSIM and MS-SSIM all reward blur,
    so a model trained on them alone converges to something smooth. A small
    LPIPS term is what removes that incentive.

    >>> perc = fa.LPIPS(data_range=1.0)
    >>> loss = fa.L1()(pred, target) + 0.1 * perc.loss(pred, target)

    The 2.5M trunk weights are buffers, not parameters, so ``.parameters()``
    is empty: this module cannot leak frozen ImageNet weights into the
    caller's optimiser or checkpoint. They are also shared process-wide per
    (trunk, device, dtype), so constructing several of these costs nothing
    beyond the first.
    """

    def __init__(self, net: str = "alex", data_range: Optional[float] = None,
                 reduction: str = "mean", return_map: bool = False,
                 allow_tf32: bool = False, dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.net = net
        self.data_range = data_range
        self.reduction = reduction
        self.return_map = return_map
        self.allow_tf32 = allow_tf32
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return lpips(x, y, net=self.net, data_range=self.data_range,
                     reduction=self.reduction, return_map=self.return_map,
                     allow_tf32=self.allow_tf32, dtype=self.dtype_,
                     luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return self.forward(x, y)


class SSIMULACRA2(nn.Module):
    """SSIMULACRA 2 (Sneyers 2022/2023). Higher is better; 100 is identical.

    ``forward(orig, dist)`` -- the argument order matters here, unlike SSIM:
    the metric distinguishes an added edge from a lost one, so it is not
    symmetric.

    Inputs are **sRGB-encoded** RGB; the metric linearises them itself. There
    is no ``.loss()``: the final ``100 - 10*s^0.628`` has an unbounded
    derivative as the pair converges, so it is a reporting metric rather than
    an objective.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.crop_border = crop_border

    def forward(self, x, y):
        return ssimulacra2(x, y, data_range=self.data_range,
                           reduction=self.reduction, dtype=self.dtype_,
                           crop_border=self.crop_border)


class MS_GMSD(nn.Module):
    """Multi-scale GMSD. ``forward`` is the deviation (lower is better).

    ``.loss()`` is the deviation itself, like the pixel losses.
    """

    def __init__(self, data_range: Optional[float] = None,
                 weights: Optional[Sequence[float]] = None,
                 num_scales: Optional[int] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.weights = tuple(weights) if weights is not None else None
        self.num_scales = num_scales
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _ms_gmsd(x, y, data_range=self.data_range,
                        weights=self.weights, num_scales=self.num_scales,
                        reduction=self.reduction, dtype=self.dtype_,
                        luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return self.forward(x, y)


class VIFP(nn.Module):
    """Visual Information Fidelity, pixel domain. Higher is better, 1 is identical.

    ``.loss()`` is ``1 - VIFp``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _vifp(x, y, data_range=self.data_range,
                     reduction=self.reduction, dtype=self.dtype_,
                     luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class IWSSIM(nn.Module):
    """Information-weighted SSIM. Higher is better, 1 is identical.

    ``.loss()`` is ``1 - IW-SSIM``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _iw_ssim(x, y, data_range=self.data_range,
                        reduction=self.reduction, dtype=self.dtype_,
                        luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class DSS(nn.Module):
    """DCT subband similarity. Higher is better, 1 is identical.

    ``.loss()`` is ``1 - DSS``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _dss(x, y, data_range=self.data_range,
                    reduction=self.reduction, dtype=self.dtype_,
                    luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class NLPD(nn.Module):
    """Normalized Laplacian pyramid distance. Lower is better, 0 is identical.

    ``forward`` and ``.loss()`` are the same thing -- NLPD is already a penalty.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _nlpd(x, y, data_range=self.data_range,
                     reduction=self.reduction, dtype=self.dtype_,
                     luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return self.forward(x, y)


class FSIM(nn.Module):
    """Feature similarity. Higher is better, 1 is identical.

    ``chromatic=True`` gives FSIMc on 3-channel input. ``.loss()`` is ``1 - FSIM``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 chromatic: bool = False, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None, luma=None,
                 crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.chromatic = chromatic
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        if self.chromatic:
            return _fsimc(x, y, data_range=self.data_range,
                          reduction=self.reduction, dtype=self.dtype_,
                          crop_border=self.crop_border)
        return _fsim(x, y, data_range=self.data_range,
                     reduction=self.reduction, dtype=self.dtype_,
                     luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class SRSIM(nn.Module):
    """Spectral-residual similarity. Higher is better, 1 is identical.

    ``chromatic=True`` gives SR-SIMc. ``.loss()`` is ``1 - SR-SIM``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 chromatic: bool = False, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None, luma=None,
                 crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.chromatic = chromatic
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        if self.chromatic:
            return _srsimc(x, y, data_range=self.data_range,
                           reduction=self.reduction, dtype=self.dtype_,
                           crop_border=self.crop_border)
        return _srsim(x, y, data_range=self.data_range,
                      reduction=self.reduction, dtype=self.dtype_,
                      luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class VSI(nn.Module):
    """Visual saliency-induced index. Higher is better, 1 is identical.

    ``.loss()`` is ``1 - VSI``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _vsi(x, y, data_range=self.data_range,
                    reduction=self.reduction, dtype=self.dtype_,
                    luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class MDSI(nn.Module):
    """Mean deviation similarity. Lower is better, 0 is identical.

    ``forward`` and ``.loss()`` are the same thing -- MDSI is already a penalty.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _mdsi(x, y, data_range=self.data_range,
                     reduction=self.reduction, dtype=self.dtype_,
                     luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return self.forward(x, y)


class HAARPSI(nn.Module):
    """Haar wavelet similarity. Higher is better, 1 is identical.

    ``.loss()`` is ``1 - HaarPSI``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 luma=None, crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.luma = luma
        self.crop_border = crop_border

    def forward(self, x, y):
        return _haarpsi(x, y, data_range=self.data_range,
                        reduction=self.reduction, dtype=self.dtype_,
                        luma=self.luma, crop_border=self.crop_border)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class ADM_LIKE(nn.Module):
    """Detail-loss style score (Haar/DB2). Higher is better, 1 is identical.

    Explicitly not VMAF-compatible; see :func:`frame_analytics.adm_like`.
    ``.loss()`` is ``1 - adm_like``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 wavelet: str = "haar", reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.data_range = data_range
        self.wavelet = wavelet
        self.reduction = reduction
        self.dtype_ = dtype

    def forward(self, x, y):
        return _adm_like(x, y, data_range=self.data_range,
                         wavelet=self.wavelet, reduction=self.reduction,
                         dtype=self.dtype_)

    def loss(self, x, y):
        return 1.0 - self.forward(x, y)


class PSNR_HVS(nn.Module):
    """PSNR-HVS (Egiazarian et al.). Higher is better, in dB.

    Reporting metric; no ``.loss()`` (dB scale, ``inf`` on identical input).
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", eps: float = 0.0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.eps = eps

    def forward(self, x, y):
        return _psnr_hvs(x, y, data_range=self.data_range,
                         reduction=self.reduction, eps=self.eps)


class PSNR_HVS_M(nn.Module):
    """PSNR-HVS-M with contrast masking. Higher is better, in dB.

    Reporting metric; no ``.loss()``.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean", eps: float = 0.0):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.eps = eps

    def forward(self, x, y):
        return _psnr_hvs_m(x, y, data_range=self.data_range,
                           reduction=self.reduction, eps=self.eps)


class CIEDE2000(nn.Module):
    """CIEDE2000 colour difference on sRGB input. Lower is better, 0 is identical.

    ``forward`` and ``.loss()`` are the same thing.
    """

    def __init__(self, data_range: Optional[float] = None,
                 reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype

    def forward(self, x, y):
        return _ciede2000(x, y, data_range=self.data_range,
                          reduction=self.reduction, dtype=self.dtype_)

    def loss(self, x, y):
        return self.forward(x, y)


class FLIP(nn.Module):
    """FLIP difference evaluator. Lower is better, 0 is identical.

    ``forward`` and ``.loss()`` are the same thing. Takes sRGB-encoded RGB.
    """

    def __init__(self, data_range: Optional[float] = None,
                 ppd: Optional[float] = None, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.data_range = data_range
        self.ppd = ppd
        self.reduction = reduction
        self.dtype_ = dtype

    def forward(self, x, y):
        return _flip(x, y, data_range=self.data_range, ppd=self.ppd,
                     reduction=self.reduction, dtype=self.dtype_)

    def loss(self, x, y):
        return self.forward(x, y)


class SCIELAB(nn.Module):
    """Spatial CIELAB difference. Lower is better, 0 is identical.

    ``forward`` and ``.loss()`` are the same thing. Takes sRGB-encoded RGB.
    """

    def __init__(self, data_range: Optional[float] = None,
                 ppd: float = 30.0, reduction: str = "mean",
                 dtype: Optional[torch.dtype] = None):
        super().__init__()
        self.data_range = data_range
        self.ppd = ppd
        self.reduction = reduction
        self.dtype_ = dtype

    def forward(self, x, y):
        return _scielab(x, y, data_range=self.data_range, ppd=self.ppd,
                        reduction=self.reduction, dtype=self.dtype_)

    def loss(self, x, y):
        return self.forward(x, y)


class BUTTERAUGLI(nn.Module):
    """Butteraugli distance (libjxl). Lower is better, 0 is identical.

    ``forward(orig, dist)`` -- not symmetric. ``pnorm=None`` is the maximum of
    the difference map, ``pnorm=3`` libjxl's 3-norm; ``.loss()`` is the p-norm
    either way (3 unless given), since the maximum has a gradient at one pixel
    only. Takes sRGB-encoded RGB; see :func:`frame_analytics.butteraugli`.
    """

    def __init__(self, data_range: Optional[float] = None,
                 pnorm: Optional[float] = None, intensity_target: float = 80.0,
                 hf_asymmetry: float = 1.0, xmul: float = 1.0, linear: bool = False,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 crop_border: int = 0):
        super().__init__()
        self.data_range = data_range
        self.pnorm = pnorm
        self.intensity_target = intensity_target
        self.hf_asymmetry = hf_asymmetry
        self.xmul = xmul
        self.linear = linear
        self.reduction = reduction
        self.dtype_ = dtype
        self.crop_border = crop_border

    def _run(self, x, y, pnorm):
        return _butteraugli(x, y, data_range=self.data_range, pnorm=pnorm,
                            intensity_target=self.intensity_target,
                            hf_asymmetry=self.hf_asymmetry, xmul=self.xmul,
                            linear=self.linear, reduction=self.reduction,
                            dtype=self.dtype_, crop_border=self.crop_border)

    def forward(self, x, y):
        return self._run(x, y, self.pnorm)

    def loss(self, x, y):
        return self._run(x, y, 3.0 if self.pnorm is None else self.pnorm)


class CVVDP(nn.Module):
    """ColorVideoVDP, as a module and as a stream. JOD, 10 is identical.

    ``forward(ref, dist)`` is :func:`frame_analytics.cvvdp` with the
    constructor's arguments: independent images, or one clip when ``fps`` is
    set. ``.loss()`` is ``10 - JOD``.

    With ``fps``, ``update(ref, dist)`` scores a clip chunk by chunk, carrying
    the temporal filters' history across calls; ``compute()`` is the JOD of
    everything since ``reset()`` and equals scoring the clip in one go.

    >>> m = fa.CVVDP(display="standard_fhd", fps=24)
    >>> for r, d in chunks:            # (n, 3, H, W), any n >= 1
    ...     m.update(r, d)
    >>> m.compute()                    # == fa.cvvdp(all_ref, all_dist, fps=24, ...)
    """

    def __init__(self, display="standard_4k", ppd: Optional[float] = None,
                 fps: Optional[float] = None, data_range: Optional[float] = None,
                 reduction: str = "mean", dtype: Optional[torch.dtype] = None,
                 crop_border: int = 0):
        super().__init__()
        self.display = _cvvdp_display(display, ppd=ppd)
        self.fps = fps
        self.data_range = data_range
        self.reduction = reduction
        self.dtype_ = dtype
        self.crop_border = crop_border
        self._state = None if fps is None else _CVVDPState(fps, self.display.ppd)

    def forward(self, x, y):
        return _cvvdp(x, y, display=self.display, fps=self.fps,
                      data_range=self.data_range, reduction=self.reduction,
                      dtype=self.dtype_, crop_border=self.crop_border)

    def loss(self, x, y):
        return 10.0 - self.forward(x, y)

    def _stream(self):
        if self._state is None:
            raise RuntimeError("streaming a clip needs fps: CVVDP(fps=...)")
        return self._state

    def reset(self) -> None:
        self._stream().reset()

    @torch.no_grad()
    def update(self, ref, dist) -> None:
        st = self._stream()
        if ref.ndim == 3 and dist.ndim == 3:
            ref, dist = ref.unsqueeze(0), dist.unsqueeze(0)
        _cvvdp_push(st, ref, dist, self.display, self.data_range, self.dtype_,
                    self.crop_border)

    def compute(self) -> torch.Tensor:
        return self._stream().score()


class StreamingMetrics:
    """Fixed-shape video scorer with CUDA-graph replay and pinned staging.

    Intended for the "score every frame of a stream" workload, where per-call
    CPU overhead, not GPU work, is usually the bottleneck.

    >>> sm = StreamingMetrics((1, 3, 1080, 1920), device="cuda", dtype=torch.uint8)
    >>> for ref, dist in frames:            # numpy / cpu tensors
    ...     out = sm.update(ref, dist)      # {"mse":..., "psnr":..., "ssim":...}

    ``metrics`` may name any of ``mse``, ``psnr``, ``ssim``, ``ms_ssim``,
    ``gmsd``, ``gms``, ``l1``, ``charbonnier``, ``huber``, ``lpips``,
    ``ssimulacra2``, ``ms_gmsd``, ``vifp``, ``iw_ssim``, ``dss``, ``nlpd``,
    ``fsim``, ``srsim``, ``vsi``, ``mdsi``, ``haarpsi``, ``adm_like``,
    ``psnr_hvs``, ``psnr_hvs_m``, ``ciede2000``, ``flip``, ``scielab``,
    ``butteraugli`` (max-norm), ``butteraugli_3norm``, ``cvvdp`` (each frame as
    an image; :class:`CVVDP` scores a clip). They all
    share one CUDA graph when capturable, so scoring a frame on ten metrics
    can still be one replay. With IW-SSIM among them that takes its CUDA kernel:
    without it (no compiler, float64 frames) every metric is scored eagerly,
    because the eigenvalue calculation synchronizes with the host.

    ``lpips`` is capturable because the trunk weights are loaded and moved to
    the device during the pre-capture warm-up, so the captured region contains
    convolutions and nothing else -- no allocation, no host->device copy.
    """

    _KNOWN = ("mse", "psnr", "ssim", "ms_ssim", "gmsd", "gms", "l1",
              "charbonnier", "huber", "lpips", "ssimulacra2",
              "ms_gmsd", "vifp", "iw_ssim", "dss", "nlpd", "fsim",
              "srsim", "vsi", "mdsi", "haarpsi", "adm_like",
              "psnr_hvs", "psnr_hvs_m", "ciede2000", "flip", "scielab",
              "butteraugli", "butteraugli_3norm", "cvvdp")

    def __init__(self, shape, device="cuda", dtype=torch.uint8,
                 data_range: Optional[float] = None, metrics=("mse", "psnr", "ssim"),
                 use_cuda_graph: bool = True, pinned_staging: bool = True):
        self.device = torch.device(device)
        self.dtype = dtype
        self.shape = tuple(shape)
        self.metrics = tuple(metrics)
        unknown = [m for m in self.metrics if m not in self._KNOWN]
        if unknown:
            raise ValueError(f"unknown metric(s) {unknown}; "
                             f"expected any of {list(self._KNOWN)}")
        self.data_range = data_range

        self.ref = torch.empty(self.shape, dtype=dtype, device=self.device)
        self.dist = torch.empty(self.shape, dtype=dtype, device=self.device)
        self._L = float(data_range) if data_range is not None else _infer_data_range(self.ref)

        self._host = None
        if pinned_staging and self.device.type == "cuda":
            try:
                self._host = (
                    torch.empty(self.shape, dtype=dtype, pin_memory=True),
                    torch.empty(self.shape, dtype=dtype, pin_memory=True),
                )
            except RuntimeError:
                self._host = None

        self._graph = None
        self._static_out = None
        self._static_vec = None
        if use_cuda_graph and self.device.type == "cuda":
            self._try_capture()

    # -- internals ---------------------------------------------------------- #

    def _compute(self):
        out = {}
        if "mse" in self.metrics or "psnr" in self.metrics:
            m = mse(self.ref, self.dist)
            if "mse" in self.metrics:
                out["mse"] = m
            if "psnr" in self.metrics:
                # constant folded on the host: materialising L^2 as a device
                # tensor would be an H2D copy, which graph capture rejects
                out["psnr"] = math.log10(self._L ** 2) * 10.0 - 10.0 * torch.log10(m)
        if "ssim" in self.metrics:
            out["ssim"] = ssim(self.ref, self.dist, data_range=self._L)
        if "ms_ssim" in self.metrics:
            out["ms_ssim"] = ms_ssim(self.ref, self.dist, data_range=self._L)
        if "gmsd" in self.metrics:
            out["gmsd"] = gmsd(self.ref, self.dist, data_range=self._L)
        if "gms" in self.metrics:
            out["gms"] = gms(self.ref, self.dist, data_range=self._L)
        if "lpips" in self.metrics:
            out["lpips"] = lpips(self.ref, self.dist, data_range=self._L)
        if "ssimulacra2" in self.metrics:
            # ref is the original, dist the distorted -- the one metric here
            # that is not symmetric in its two arguments.
            out["ssimulacra2"] = ssimulacra2(self.ref, self.dist,
                                             data_range=self._L)
        if "ms_gmsd" in self.metrics:
            out["ms_gmsd"] = _ms_gmsd(self.ref, self.dist, data_range=self._L)
        if "vifp" in self.metrics:
            out["vifp"] = _vifp(self.ref, self.dist, data_range=self._L)
        if "iw_ssim" in self.metrics:
            out["iw_ssim"] = _iw_ssim(self.ref, self.dist, data_range=self._L)
        if "dss" in self.metrics:
            out["dss"] = _dss(self.ref, self.dist, data_range=self._L)
        if "nlpd" in self.metrics:
            out["nlpd"] = _nlpd(self.ref, self.dist, data_range=self._L)
        if "fsim" in self.metrics:
            out["fsim"] = _fsim(self.ref, self.dist, data_range=self._L)
        if "srsim" in self.metrics:
            out["srsim"] = _srsim(self.ref, self.dist, data_range=self._L)
        if "vsi" in self.metrics:
            out["vsi"] = _vsi(self.ref, self.dist, data_range=self._L)
        if "mdsi" in self.metrics:
            out["mdsi"] = _mdsi(self.ref, self.dist, data_range=self._L)
        if "haarpsi" in self.metrics:
            out["haarpsi"] = _haarpsi(self.ref, self.dist, data_range=self._L)
        if "adm_like" in self.metrics:
            out["adm_like"] = _adm_like(self.ref, self.dist, data_range=self._L)
        if "psnr_hvs" in self.metrics:
            from .psnrhvs import mse_hvs as _mse_hvs

            _m = _mse_hvs(self.ref, self.dist, data_range=self._L)
            out["psnr_hvs"] = (math.log10(self._L ** 2) * 10.0
                               - 10.0 * torch.log10(_m))
        if "psnr_hvs_m" in self.metrics:
            from .psnrhvs import mse_hvs_m as _mse_hvs_m

            _mm = _mse_hvs_m(self.ref, self.dist, data_range=self._L)
            out["psnr_hvs_m"] = (math.log10(self._L ** 2) * 10.0
                                 - 10.0 * torch.log10(_mm))
        if "ciede2000" in self.metrics:
            out["ciede2000"] = _ciede2000(self.ref, self.dist,
                                          data_range=self._L)
        if "flip" in self.metrics:
            out["flip"] = _flip(self.ref, self.dist, data_range=self._L)
        if "scielab" in self.metrics:
            out["scielab"] = _scielab(self.ref, self.dist, data_range=self._L)
        if "butteraugli" in self.metrics or "butteraugli_3norm" in self.metrics:
            both = _butteraugli_both(self.ref, self.dist, data_range=self._L)
            for name, v in zip(("butteraugli", "butteraugli_3norm"), both):
                if name in self.metrics:
                    out[name] = v
        if "cvvdp" in self.metrics:
            out["cvvdp"] = _cvvdp(self.ref, self.dist, data_range=self._L)
        for name, fn in (("l1", l1), ("charbonnier", charbonnier),
                         ("huber", huber)):
            if name in self.metrics:
                out[name] = fn(self.ref, self.dist)
        return out

    def _try_capture(self):
        try:
            # Outside its CUDA kernel IW-SSIM needs torch.linalg.eigh, which
            # synchronizes with the host. Attempting to capture that can
            # invalidate the CUDA stream before the fallback runs.
            if "iw_ssim" in self.metrics and not _iw_ssim_runs_native(
                    self.ref, self.dist, data_range=self._L):
                return
            # Preload capturability hazards *before* the side stream so the
            # captured region holds convolutions/kernels only. NOTE: must NOT
            # run under inference_mode — caches (windows, weights, compiled
            # artifacts) would become inference tensors and poison later
            # autograd tests (inference tensors cannot be saved for backward).
            if "lpips" in self.metrics:
                from .perceptual import _load_net
                _load_net("alex", self.ref.device, torch.float32)
            if "ssimulacra2" in self.metrics:
                from .ssimulacra2 import _blur_window, _opsin_cols
                _blur_window(1.5, self.ref.device, torch.float32)
                _opsin_cols(self.ref.device, torch.float32)
            self._compute()
            self.ref.zero_()
            self.dist.zero_()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):          # warm up allocator + kernels
                    self._compute()
            torch.cuda.current_stream().wait_stream(side)
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                self._static_out = self._compute()
                self._static_vec = self._pack(self._static_out)
            self._graph = g
        except Exception:
            self._graph = None
            self._static_out = None
            self._static_vec = None

    @staticmethod
    def _pack(out):
        """Every scalar result in one float64 vector, or ``None``.

        ``update`` hands back python floats, and ``float()`` on a device
        scalar is a blocking device->host copy -- one per metric. Packed (and,
        under a CUDA graph, packed *inside* the captured region), the whole
        frame comes back in a single copy. The widening is exact, so the
        floats are the same ones ``float(v)`` would give.
        """
        vals = list(out.values())
        if not vals or any(v.numel() != 1 for v in vals):
            return None
        return torch.stack([v.reshape(()).to(torch.float64) for v in vals])

    def _stage(self, buf: torch.Tensor, src, host_slot: int) -> None:
        if not torch.is_tensor(src):
            src = torch.from_numpy(src)
        if src.shape != self.shape:
            src = src.reshape(self.shape)
        if src.is_cuda:
            buf.copy_(src, non_blocking=True)
            return
        if self._host is not None:
            if src.is_pinned() and src.is_contiguous():
                buf.copy_(src, non_blocking=True)
                return
            h = self._host[host_slot]
            h.copy_(src)
            buf.copy_(h, non_blocking=True)
        else:
            buf.copy_(src)

    # -- API ---------------------------------------------------------------- #

    def update(self, ref, dist, *, as_float: bool = True):
        """Score one frame pair. Returns a dict of metric -> value."""
        self._stage(self.ref, ref, 0)
        self._stage(self.dist, dist, 1)
        if self._graph is not None:
            self._graph.replay()
            out = self._static_out
            vec = self._static_vec
        else:
            out = self._compute()
            vec = self._pack(out) if as_float else None
        if as_float:
            if vec is not None:
                return dict(zip(out.keys(), vec.tolist()))
            return {k: float(v) for k, v in out.items()}
        return {k: v.clone() for k, v in out.items()}

    @property
    def graph_captured(self) -> bool:
        return self._graph is not None


# =========================================================================== #
# video-coding metrics: CAMBI (libvmaf) and XPSNR (ffmpeg)
# =========================================================================== #

from .cambi import cambi as _cambi, cambi_full_reference as _cambi_full_reference  # noqa: E402
from .xpsnr import XPSNRState as _XPSNRState, xpsnr as _xpsnr  # noqa: E402

__all__ += ["CAMBI", "XPSNR"]


class CAMBI(nn.Module):
    """CAMBI banding index (libvmaf). Lower is better; 0 is band-free.

    ``forward(x)`` is the no-reference score of ``x``;
    ``forward(ref, dist)`` the full-reference one, ``max(0, cambi(dist) -
    cambi(ref))``. Inputs are luma planes, ``(N, 1, H, W)``. Every keyword of
    :func:`frame_analytics.cambi` is accepted. No ``.loss()``: the score is
    piecewise constant in the input.
    """

    def __init__(self, bit_depth: Optional[int] = None, reduction: str = "mean",
                 **options):
        super().__init__()
        self.bit_depth = bit_depth
        self.reduction = reduction
        self.options = options

    def forward(self, x, y=None):
        if y is None:
            return _cambi(x, bit_depth=self.bit_depth, reduction=self.reduction,
                          **self.options)
        return _cambi_full_reference(x, y, bit_depth=self.bit_depth,
                                     reduction=self.reduction, **self.options)


class XPSNR(nn.Module):
    """XPSNR (ffmpeg ``xpsnr``), streaming. Higher is better, in dB.

    Each ``forward(ref, dist)`` scores the next frames of a clip (``N`` is
    time) and returns ffmpeg's per-frame values, ``{"xpsnr_y": (N,), ...}``;
    the temporal activity carries over between calls, so feeding a clip in
    chunks gives the numbers one pass gives. ``pooled()`` is ffmpeg's
    end-of-run summary; ``reset()`` starts a new clip.
    """

    def __init__(self, bit_depth: Optional[int] = None, fps: Optional[float] = None,
                 temporal: bool = True):
        super().__init__()
        self.bit_depth = bit_depth
        self.fps = fps
        self.temporal = temporal
        self.state = _XPSNRState()

    def forward(self, ref, dist):
        return _xpsnr(ref, dist, bit_depth=self.bit_depth, fps=self.fps,
                      temporal=self.temporal, state=self.state)

    def pooled(self):
        return self.state.pooled()

    def reset(self):
        self.state.reset()


# --- VMAF (libvmaf float VMAF, streaming) -------------------------------- #
import importlib as _importlib  # noqa: E402

# the module, not the function `frame_analytics.vmaf` that shadows it
_vmaf_mod = _importlib.import_module(__package__ + ".vmaf")

__all__ += ["VMAF"]


class VMAF(nn.Module):
    """libvmaf float VMAF, as a module and as a stream.

    ``forward(ref, dist)`` scores a whole clip (leading dim = time) and is
    :func:`frame_analytics.vmaf` with the constructor's arguments.

    ``update(ref, dist)`` scores a clip chunk by chunk and carries the
    previous blurred reference frame across calls, so the result is the same
    as scoring the concatenated clip in one go. ``motion2`` of a frame needs
    the *next* frame, so each call returns the scores of the frames that
    became final (all but the last frame seen so far); ``flush()`` returns
    the last one and ends the clip (a later ``update()`` starts a new clip,
    whose scores ``compute()`` appends). ``compute()`` is every final score
    so far, ``(N,)`` float64; ``reset()`` starts a new clip.

    >>> m = fa.VMAF(bit_depth=10).cuda()
    >>> for r, d in chunks:            # (n, 1, H, W) Y planes, any n >= 1
    ...     m.update(r, d)
    >>> m.flush(); m.compute().mean()  # == fa.vmaf(all_ref, all_dist)

    ``pairs=True`` makes ``forward`` score independent (ref, dist) pairs
    (see :func:`frame_analytics.vmaf`); ``update`` always streams a clip.

    Higher is better (0..100). Not differentiable; there is no ``.loss()``.
    """

    def __init__(self, model="vmaf_float_v0.6.1", bit_depth: Optional[int] = None,
                 yuv: bool = False, luma=None, data_range: Optional[float] = None,
                 enable_transform: bool = False, disable_clip: bool = False,
                 reduction: str = "mean", exact: bool = True, pairs: bool = False):
        super().__init__()
        self.model = _vmaf_mod.load_vmaf_model(model)
        self.exact = exact
        self.pairs = pairs
        self.bit_depth = bit_depth
        self.yuv = yuv
        self.luma = luma
        self.data_range = data_range
        self.enable_transform = enable_transform
        self.disable_clip = disable_clip
        self.reduction = reduction
        self.reset()

    def _kw(self):
        return dict(bit_depth=self.bit_depth, yuv=self.yuv, luma=self.luma,
                    data_range=self.data_range)

    def forward(self, ref, dist):
        return _vmaf_mod.vmaf(ref, dist, model=self.model, reduction=self.reduction,
                              enable_transform=self.enable_transform,
                              disable_clip=self.disable_clip, exact=self.exact,
                              pairs=self.pairs, **self._kw())

    def reset(self) -> None:
        self._prev_blur = None
        self._pending = None          # features of the last frame seen
        self._scores = []
        self._frames = 0

    def _predict(self, feats):
        return self.model.predict(feats, enable_transform=self.enable_transform,
                                  disable_clip=self.disable_clip)

    @torch.no_grad()
    def update(self, ref, dist) -> torch.Tensor:
        if ref.ndim == 4 and ref.shape[0] == 0 and dist.shape == ref.shape:
            return torch.zeros(0, dtype=torch.float64)   # an empty chunk: nothing final
        r, d = _vmaf_mod._prep_pair(ref, dist, **self._kw())
        if self._prev_blur is not None and (
                self._prev_blur.shape[-2:] != r.shape[-2:]
                or self._prev_blur.device != r.device):
            raise ValueError("frame size / device changed mid-clip; call reset()")
        f = _vmaf_mod._features(r, d, adm_egl=self.model.adm_egl,
                                vif_egl=self.model.vif_egl,
                                prev_blur=self._prev_blur, exact=self.exact)
        self._prev_blur = f.pop("_blur_last")
        f.pop("motion2")
        if self._pending is not None:
            f = {k: torch.cat([self._pending[k], v]) for k, v in f.items()}
        m = f["motion"]
        done = {k: v[:-1] for k, v in f.items()}
        self._pending = {k: v[-1:] for k, v in f.items()}
        self._frames += r.shape[0]
        if m.shape[0] < 2:
            return m.new_zeros(0)
        done["motion2"] = torch.minimum(m[:-1], m[1:])
        s = self._predict(done)
        self._scores.append(s)
        return s

    @torch.no_grad()
    def flush(self) -> torch.Tensor:
        if self._pending is None:
            return torch.zeros(0, dtype=torch.float64)
        last = dict(self._pending)
        last["motion2"] = last["motion"]
        s = self._predict(last)
        self._scores.append(s)
        self._pending = None
        self._prev_blur = None      # the clip has ended: a later update() starts a new one
        return s

    def compute(self) -> torch.Tensor:
        if not self._scores:
            return torch.zeros(0, dtype=torch.float64)
        return torch.cat(self._scores)
# --- end VMAF ------------------------------------------------------------ #
