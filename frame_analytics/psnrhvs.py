"""PSNR-HVS and PSNR-HVS-M (Egiazarian et al.).

Closes the ``vapoursynth`` id-1 gap at the algorithm level. Forward scoring
runs a fused kernel on CUDA and on the CPU (``csrc/iqa/psnr_hvs.*``) that holds
one 8x8 block at a time and stores nothing per pixel. Gradients, float64 input
and builds without the kernels take the PyTorch code below.

References
----------
* K. Egiazarian, J. Astola, N. Ponomarenko, V. Lukin, F. Battisti, M. Carli,
  "New full-reference quality metrics based on HVS", VPQM-06 (PSNR-HVS:
  8x8 DCT + CSF weighting).
* N. Ponomarenko, F. Silvestri, K. Egiazarian, M. Carli, J. Astola, V. Lukin,
  "On between-coefficient contrast masking of DCT basis functions", VPQM-07
  (PSNR-HVS-M: adds between-coefficient masking).
* Reference implementation ``psnrhvsm.m`` (Ponomarenko, 2006); the ``CSF``
  and ``MASK`` tables below are transcribed from it verbatim.

Algorithm (per 8x8 non-overlapping block, DC excluded from masking)
-------------------------------------------------------------------
1. ``A_dct = dct2(A)``, ``B_dct = dct2(B)`` (orthonormal DCT-II, as MATLAB).
2. PSNR-HVS: ``MSE_JND = mean((|A-B| * CSF)^2)`` over all coefficients of
   all blocks, then ``PSNR = 10*log10(L^2 / MSE_JND)``.
3. PSNR-HVS-M: masking energy per block ``Emax = max(maskeff(A),
   maskeff(B))`` with ``maskeff = sqrt(sum_AC(dct^2 * MaskCof) * pop) / 32``
   where ``pop`` is the quadrant-to-whole variance ratio (edge correction);
   each non-DC error is reduced ``u -> max(0, u - Emax / MaskCof)`` before
   the CSF weighting in step 2.

Input conventions follow :mod:`frame_analytics.functional` (helpers reused):
``(H,W)`` / ``(C,H,W)`` / ``(N,C,H,W)``; channels scored as independent
planes and averaged per image; ``data_range`` defaults to 255 for integer
input and 1.0 for float. Border pixels that do not fill an 8x8 block are
dropped, as in ``psnrhvsm.m``. Compute in float32, final per-image reduction
in float64. The PyTorch block cores run through
:func:`functional._maybe_compile` with its permanent eager fallback.
"""

from __future__ import annotations

import math
from typing import Optional

import torch

from . import _iqa_native
from . import functional as _F
from .functional import set_compile_enabled

__all__ = ["psnr_hvs", "psnr_hvs_m", "mse_hvs", "mse_hvs_m", "set_compile_enabled"]

_COMPUTE = torch.float32   # block math dtype

#: Per device type: run the block cores on the in-place block view
#: (``_dct6``) instead of gathered ``(B, 8, 8)`` blocks.
_BLOCK_VIEW = {"cpu": True, "cuda": False}
_ACCUM = torch.float64     # final per-image reduction dtype

# --------------------------------------------------------------------------- #
# tables from psnrhvsm.m (CSFCof, MaskCof), indexed [vertical][horizontal]
# --------------------------------------------------------------------------- #

CSF = (
    (1.608443, 2.339554, 2.573509, 1.608443, 1.072295, 0.643377, 0.504610, 0.421887),
    (2.144591, 2.144591, 1.838221, 1.354478, 0.989811, 0.443708, 0.428918, 0.467911),
    (1.838221, 1.979622, 1.608443, 1.072295, 0.643377, 0.451493, 0.372972, 0.459555),
    (1.838221, 1.513829, 1.169777, 0.887417, 0.504610, 0.295806, 0.321689, 0.415082),
    (1.429727, 1.169777, 0.695543, 0.459555, 0.378457, 0.236102, 0.249855, 0.334222),
    (1.072295, 0.735288, 0.467911, 0.402111, 0.317717, 0.247453, 0.227744, 0.279729),
    (0.525206, 0.402111, 0.329937, 0.295806, 0.249855, 0.212687, 0.214459, 0.254803),
    (0.357432, 0.279729, 0.270896, 0.262603, 0.229778, 0.257351, 0.249855, 0.259950),
)

MASK = (
    (0.390625, 0.826446, 1.000000, 0.390625, 0.173611, 0.062500, 0.038447, 0.026874),
    (0.694444, 0.694444, 0.510204, 0.277008, 0.147929, 0.029727, 0.027778, 0.033058),
    (0.510204, 0.591716, 0.390625, 0.173611, 0.062500, 0.030779, 0.021004, 0.031888),
    (0.510204, 0.346021, 0.206612, 0.118906, 0.038447, 0.013212, 0.015625, 0.026015),
    (0.308642, 0.206612, 0.073046, 0.031888, 0.021626, 0.008417, 0.009426, 0.016866),
    (0.173611, 0.081633, 0.033058, 0.024414, 0.015242, 0.009246, 0.007831, 0.011815),
    (0.041649, 0.024414, 0.016437, 0.013212, 0.009426, 0.006830, 0.006944, 0.009803),
    (0.019290, 0.011815, 0.011080, 0.010412, 0.007972, 0.010000, 0.009426, 0.010203),
)


class _Tables:
    """Per-device constants: ``C``/``CT`` DCT basis, ``W = CSF^2`` weight,
    ``MW`` masking energy weight (DC zeroed), ``IW = 1/MASK`` (DC zeroed)."""

    __slots__ = ("C", "CT", "KT", "W", "MW", "IW")


_TBL_CACHE: dict = {}


@torch.inference_mode(False)
def _tables(device) -> _Tables:
    key = str(device)
    t = _TBL_CACHE.get(key)
    if t is None:
        t = _Tables()
        n = torch.arange(8, dtype=_COMPUTE)
        k = n.view(-1, 1)
        # Orthonormal DCT-II basis (dct2 convention, as MATLAB).
        c = torch.cos(math.pi * (2.0 * n + 1.0) * k / 16.0) * 0.5
        c[0] *= 1.0 / math.sqrt(2.0)
        t.C = c.to(device=device)
        t.CT = t.C.T.contiguous()
        # 2-D DCT of every block as ONE (B, 64) x (64, 64) GEMM:
        # vec(C X C^T) = (C kron C) vec(X) for row-major vec. Batched 8x8
        # bmm is a poor fit for BLAS (half the GPU time of PSNR-HVS-M).
        # Built in float64 from the same basis, rounded once.
        c64 = torch.cos(math.pi * (2.0 * n.double() + 1.0) * k.double() / 16.0) * 0.5
        c64[0] *= 1.0 / math.sqrt(2.0)
        t.KT = torch.kron(c64, c64).T.contiguous().to(dtype=_COMPUTE, device=device)
        csf = torch.tensor(CSF, dtype=_COMPUTE, device=device)
        msk = torch.tensor(MASK, dtype=_COMPUTE, device=device)
        t.W = csf * csf
        t.MW = msk.clone()
        t.MW[0, 0] = 0.0
        t.IW = msk.reciprocal()
        t.IW[0, 0] = 0.0
        _TBL_CACHE[key] = t
    return t


def _dct_matrix(device) -> torch.Tensor:
    """Orthonormal 8x8 DCT-II basis (``dct2`` convention), cached, float32."""
    return _tables(device).C


def _prep(x, y, data_range):
    x4, y4 = _F._check_pair(x, y)
    L = float(data_range) if data_range is not None else _F._infer_data_range(x4)
    h, w = x4.shape[-2], x4.shape[-1]
    hc, wc = (h // 8) * 8, (w // 8) * 8
    if hc == 0 or wc == 0:
        raise ValueError(f"image {h}x{w} is smaller than one 8x8 block")
    if h != hc or w != wc:
        x4, y4 = x4[..., :hc, :wc], y4[..., :hc, :wc]
    return x4, y4, L


# --------------------------------------------------------------------------- #
# compiled cores: (B,8,8) float32 blocks in, (B,) float32 per-block MSE out
# --------------------------------------------------------------------------- #

def _fp32_matmul_exact() -> bool:
    """True unless float32 GEMMs are allowed to use TF32 (or anything coarser).

    Asked through the new ``fp32_precision`` API where it exists: once a
    program has touched it, reading the legacy ``allow_tf32`` /
    ``get_float32_matmul_precision`` raises. Every legacy setter is mirrored
    into it, and so is the global ``torch.backends.fp32_precision``. Anything
    unreadable counts as inexact -- the slower path is the safe one.
    """
    try:
        mm = torch.backends.cuda.matmul
        if hasattr(mm, "fp32_precision"):
            return mm.fp32_precision in ("ieee", "none")
        return (not mm.allow_tf32
                and torch.get_float32_matmul_precision() == "highest")
    except Exception:
        return False


def _dct8x8(blocks, C, CT, KT):
    """Orthonormal 2-D DCT-II of ``(B, 8, 8)`` blocks.

    CUDA: one ``(B, 64) @ (C kron C)^T`` GEMM -- batched 8x8 bmm was half of
    PSNR-HVS-M's GPU time. CPU keeps ``C @ X @ C^T`` (the GEMM form measured
    -9%..+10% there, so not worth changing CPU results). ``KT is None`` also
    selects ``C @ X @ C^T``: the caller passes that whenever float32 matmuls may
    run on TF32 tensor cores, where the 64-wide GEMM's 10-bit mantissa moved
    PSNR-HVS-M by 0.13 dB (the masked variant subtracts two separately rounded
    transforms, so nothing cancels).
    """
    if KT is not None and blocks.is_cuda:
        return (blocks.reshape(-1, 64) @ KT).view(-1, 8, 8)
    return C @ blocks @ CT


def _hvs_core(db, C, CT, KT, W):
    """CSF-weighted error energy of DCT *difference* blocks (DCT is linear)."""
    D = _dct8x8(db, C, CT, KT)
    return ((D * D) * W).sum(dim=(1, 2)) * (1.0 / 64.0)


def _hvsm_core(xb, yb, C, CT, KT, W, MW, IW):
    """Masked variant: between-coefficient masking before CSF weighting."""
    Xd = _dct8x8(xb, C, CT, KT)
    Yd = _dct8x8(yb, C, CT, KT)
    u = (Xd - Yd).abs()

    Qx = Xd * Xd
    Qy = Yd * Yd
    # AC energy (DC excluded) doubles as the masking sum's base and, via
    # Parseval, as the whole-block spatial variance -- no second pixel pass.
    xac = Qx.sum(dim=(1, 2)) - Qx[:, 0, 0]
    yac = Qy.sum(dim=(1, 2)) - Qy[:, 0, 0]
    mX = (Qx * MW).sum(dim=(1, 2))
    mY = (Qy * MW).sum(dim=(1, 2))
    wholeX = xac * (64.0 / 63.0)
    wholeY = yac * (64.0 / 63.0)

    qsumX = torch.zeros_like(wholeX)
    qsumY = torch.zeros_like(wholeY)
    for qx, qy in ((xb[:, :4, :4], yb[:, :4, :4]),
                   (xb[:, :4, 4:], yb[:, :4, 4:]),
                   (xb[:, 4:, :4], yb[:, 4:, :4]),
                   (xb[:, 4:, 4:], yb[:, 4:, 4:])):
        mx = qx.mean(dim=(1, 2), keepdim=True)
        my = qy.mean(dim=(1, 2), keepdim=True)
        qsumX = qsumX + ((qx - mx) ** 2).sum(dim=(1, 2)) * (16.0 / 15.0)
        qsumY = qsumY + ((qy - my) ** 2).sum(dim=(1, 2)) * (16.0 / 15.0)
    popX = torch.where(wholeX > 0, qsumX / wholeX, 0.0)
    popY = torch.where(wholeY > 0, qsumY / wholeY, 0.0)
    eX = torch.sqrt(mX * popX) * (1.0 / 32.0)
    eY = torch.sqrt(mY * popY) * (1.0 / 32.0)

    emax = torch.maximum(eX, eY)
    um = torch.relu(u - emax.view(-1, 1, 1) * IW)  # DC threshold is 0
    return ((um * um) * W).sum(dim=(1, 2)) * (1.0 / 64.0)


# --------------------------------------------------------------------------- #
# in-place block layout: (N, C, H/8, 8, W/8, 8) views, no block gather
#
# ``unfold(...).reshape(-1, 8, 8)`` copies every pixel into a block-major
# buffer before the DCT. Here the image stays where it is: splitting H and W
# into (blocks, 8) is a view, the row DCT is one ``(N*H*W/8, 8) @ C^T`` GEMM
# and the column DCT one ``C @ (8, W)`` GEMM per block row -- both long, BLAS-
# friendly products instead of a batch of 8x8 ones -- and every per-block
# reduction is a reduction over dims (3, 5) of the same layout.
# --------------------------------------------------------------------------- #

def _dct6(t6: torch.Tensor, C: torch.Tensor, CT: torch.Tensor) -> torch.Tensor:
    """2-D DCT of every 8x8 tile of a ``(N, C, A, 8, B, 8)`` block view."""
    n, c, a, _, b, _ = t6.shape
    rows = (t6.reshape(-1, 8) @ CT).view(n * c * a, 8, b * 8)
    return torch.matmul(C, rows).view(n, c, a, 8, b, 8)


def _hvs_core6(d6, C, CT, W):
    """``_hvs_core`` on the block view: per-block CSF-weighted energy (N,C,A,B)."""
    D = _dct6(d6, C, CT)
    return ((D * D) * W.view(8, 1, 8)).sum(dim=(3, 5)) * (1.0 / 64.0)


def _hvsm_core6(x6, y6, C, CT, W, MW, IW):
    """``_hvsm_core`` on the block view, per-block result ``(N, C, A, B)``."""
    Xd = _dct6(x6, C, CT)
    Yd = _dct6(y6, C, CT)
    u = (Xd - Yd).abs()
    Qx = Xd * Xd
    Qy = Yd * Yd
    xac = Qx.sum(dim=(3, 5)) - Qx[:, :, :, 0, :, 0]
    yac = Qy.sum(dim=(3, 5)) - Qy[:, :, :, 0, :, 0]
    MWv = MW.view(8, 1, 8)
    mX = (Qx * MWv).sum(dim=(3, 5))
    mY = (Qy * MWv).sum(dim=(3, 5))
    wholeX = xac * (64.0 / 63.0)
    wholeY = yac * (64.0 / 63.0)

    qsumX = torch.zeros_like(wholeX)
    qsumY = torch.zeros_like(wholeY)
    for r0, c0 in ((0, 0), (0, 4), (4, 0), (4, 4)):
        qx = x6[:, :, :, r0:r0 + 4, :, c0:c0 + 4]
        qy = y6[:, :, :, r0:r0 + 4, :, c0:c0 + 4]
        mx = qx.mean(dim=(3, 5), keepdim=True)
        my = qy.mean(dim=(3, 5), keepdim=True)
        qsumX = qsumX + ((qx - mx) ** 2).sum(dim=(3, 5)) * (16.0 / 15.0)
        qsumY = qsumY + ((qy - my) ** 2).sum(dim=(3, 5)) * (16.0 / 15.0)
    popX = torch.where(wholeX > 0, qsumX / wholeX, 0.0)
    popY = torch.where(wholeY > 0, qsumY / wholeY, 0.0)
    eX = torch.sqrt(mX * popX) * (1.0 / 32.0)
    eY = torch.sqrt(mY * popY) * (1.0 / 32.0)

    emax = torch.maximum(eX, eY)
    um = torch.relu(u - emax[:, :, :, None, :, None] * IW.view(8, 1, 8))
    return ((um * um) * W.view(8, 1, 8)).sum(dim=(3, 5)) * (1.0 / 64.0)


def _blocks6(t: torch.Tensor) -> torch.Tensor:
    n, c, h, w = t.shape
    return t.reshape(n, c, h // 8, 8, w // 8, 8)


def _mse_jnd_per_image(x4, y4, masking: bool) -> torch.Tensor:
    """Perceptual MSE per batch element, ``(N,)`` float64 on the input device."""
    n = x4.shape[0]
    T = _tables(x4.device)
    # Decided here, outside the compiled region, so each setting gets its own
    # graph rather than whichever one was traced first.
    KT = T.KT if _fp32_matmul_exact() else None
    # Per-device-type keys: a CPU-Inductor failure must not poison CUDA.
    dts = x4.device.type
    if _BLOCK_VIEW.get(dts, False):
        X6 = _blocks6(x4.to(_COMPUTE))
        Y6 = _blocks6(y4.to(_COMPUTE))
        if masking:
            core = _F._maybe_compile(_hvsm_core6, f"psnrhvs:hvsm6:{dts}")
            with _F._no_autocast(X6):
                pb = core(X6, Y6, T.C, T.CT, T.W, T.MW, T.IW)
        else:
            core = _F._maybe_compile(_hvs_core6, f"psnrhvs:hvs6:{dts}")
            with _F._no_autocast(X6):
                pb = core(X6 - Y6, T.C, T.CT, T.W)
        return pb.to(_ACCUM).view(n, -1).mean(dim=1)
    if masking:
        Xb = x4.to(_COMPUTE).unfold(2, 8, 8).unfold(3, 8, 8).reshape(-1, 8, 8)
        Yb = y4.to(_COMPUTE).unfold(2, 8, 8).unfold(3, 8, 8).reshape(-1, 8, 8)
        core = _F._maybe_compile(_hvsm_core, f"psnrhvs:hvsm:{dts}")
        with _F._no_autocast(Xb):
            pb = core(Xb, Yb, T.C, T.CT, KT, T.W, T.MW, T.IW)
    else:
        Xf = x4.to(_COMPUTE)
        Yf = y4.to(_COMPUTE)
        # one DCT of the difference instead of two (linearity), one block copy
        Db = (Xf.unfold(2, 8, 8).unfold(3, 8, 8)
              - Yf.unfold(2, 8, 8).unfold(3, 8, 8)).reshape(-1, 8, 8)
        core = _F._maybe_compile(_hvs_core, f"psnrhvs:hvs:{dts}")
        with _F._no_autocast(Db):
            pb = core(Db, T.C, T.CT, KT, T.W)
    return pb.to(_ACCUM).view(n, -1).mean(dim=1)


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/psnr_hvs.cu, csrc/iqa/psnr_hvs.cpp
# --------------------------------------------------------------------------- #

def _native(x4, y4, masking: bool, reduction: str, L: Optional[float] = None,
            eps: float = 0.0) -> Optional[torch.Tensor]:
    """The metric from the fused kernel, or None if it cannot take this call.
    ``L`` given: in dB, as :func:`_psnr_from_jnd`; otherwise the MSE."""
    if not _iqa_native.usable(x4, y4):
        return None
    try:
        x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
        scalar = n == 1 and reduction == "mean"
        out = torch.empty(() if scalar else n, dtype=_ACCUM, device=x4.device)
        bias = 0.0 if L is None else 10.0 * math.log10(L * L)
        run = _iqa_native.call_ws if x4.is_cuda else _iqa_native.call
        run(x4, "psnr_hvs", "ppi iiii lll ii dd p", x4, y4, code, n, c, h // 8, w // 8, *strides,
            int(masking), int(L is not None), bias, eps, out)
    except _iqa_native.Declined as exc:
        _iqa_native.warn_once("PSNR-HVS", exc)
        return None
    return out if scalar or reduction == "none" else out.mean()


def _mse_jnd(x, y, masking: bool, data_range, reduction: str) -> torch.Tensor:
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    x4, y4, _ = _prep(x, y, data_range)
    out = _native(x4, y4, masking, reduction)
    if out is not None:
        return out
    per_image = _mse_jnd_per_image(x4, y4, masking)
    return per_image if reduction == "none" else per_image.mean()


def _psnr_from_jnd(x, y, masking: bool, data_range, reduction: str, eps: float) -> torch.Tensor:
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if eps < 0:
        raise ValueError(f"eps must be >= 0, got {eps}")
    x4, y4, L = _prep(x, y, data_range)
    out = _native(x4, y4, masking, reduction, L, eps)
    if out is not None:
        return out
    m = _mse_jnd_per_image(x4, y4, masking)
    if eps:
        m = m.clamp_min(eps)
    bias = 10.0 * math.log10(L * L)
    out = bias - 10.0 * torch.log10(m)  # m == 0 -> +inf, as functional.psnr
    return out if reduction == "none" else out.mean()


def mse_hvs(x: torch.Tensor, y: torch.Tensor, *, data_range: Optional[float] = None,
            reduction: str = "mean") -> torch.Tensor:
    """CSF-weighted MSE (the ``MSE_JND`` inside PSNR-HVS), input units squared."""
    return _mse_jnd(x, y, masking=False, data_range=data_range, reduction=reduction)


def mse_hvs_m(x: torch.Tensor, y: torch.Tensor, *, data_range: Optional[float] = None,
              reduction: str = "mean") -> torch.Tensor:
    """Masked CSF-weighted MSE (the ``MSE_JND`` inside PSNR-HVS-M)."""
    return _mse_jnd(x, y, masking=True, data_range=data_range, reduction=reduction)


def psnr_hvs(x: torch.Tensor, y: torch.Tensor, *, data_range: Optional[float] = None,
             reduction: str = "mean", eps: float = 0.0) -> torch.Tensor:
    """PSNR-HVS in dB; identical inputs give ``+inf`` unless ``eps`` is set."""
    return _psnr_from_jnd(x, y, masking=False, data_range=data_range,
                          reduction=reduction, eps=eps)


def psnr_hvs_m(x: torch.Tensor, y: torch.Tensor, *, data_range: Optional[float] = None,
               reduction: str = "mean", eps: float = 0.0) -> torch.Tensor:
    """PSNR-HVS-M in dB; identical inputs give ``+inf`` unless ``eps`` is set."""
    return _psnr_from_jnd(x, y, masking=True, data_range=data_range,
                          reduction=reduction, eps=eps)
