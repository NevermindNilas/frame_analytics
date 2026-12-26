"""FLIP difference evaluator (Andersson et al. 2020).

Input conventions follow :mod:`frame_analytics.functional` (helpers reused).

Pipeline: sRGB EOTF decode -> linear RGB -> XYZ (D65) -> YCxCz (linearised
CIELAB) -> per-channel CSF spatial filtering -> back to linear RGB, clamped
to the unit cube -> CIELAB -> Hunt adjustment -> HyAB distance -> ``^qc``
(``qc=0.7``) -> piecewise remap via ``(pc, pt) = (0.4, 0.95)`` normalised by
``cmax``. Feature: normalised achromatic channel -> separable 1st/2nd
derivative Gaussian responses (``w = 0.082``), ``((1/sqrt2) * df)^qf``.
Final error: ``delta_c^(1 - delta_f)``; mean-pooled. Lower is better, 0 for
identical inputs (exactly), saturates at 1.

A no-grad call at float32 precision runs the whole pipeline in one native
kernel (``csrc/iqa/flip.{cpp,cu}``; on CUDA up to about 148 pixels per degree).
Everything else takes the PyTorch path below.
"""

from __future__ import annotations

import ctypes
from typing import Optional

import torch
import torch.nn.functional as F

from . import _iqa_native
from . import functional as _F
from ._metric_utils import _PlaneCorr, per_image_pair, plane_conv
from .functional import set_compile_enabled

__all__ = ["flip", "set_compile_enabled"]

#: FLIP paper / NVlabs torch-port constants (fitted, not tuned here).
_QC, _QF, _PC, _PT = 0.7, 0.5, 0.4, 0.95

#: D65 white point (NVlabs torch port) and its inverse for normalisation.
_WHITE = (0.950428545, 1.0, 1.088900371)
_INV_WHITE = (1.052156925, 1.0, 0.918357670)

#: CSF Gaussian parameters per channel: (a1, b1, a2, b2). A/RG are single
#: Gaussians (a2 == 0); BY is a sum of two (NVlabs torch port).
_CSF = {
    "A": (1.0, 0.0047, 0.0, 1e-5),
    "RG": (1.0, 0.0053, 0.0, 1e-5),
    "BY": (34.1, 0.04, 13.5, 0.025),
}
_CSF_MAX_B = 0.04  # max b over channels: shared kernel radius per ppd

#: Feature-detection edge width in degrees (2x std of the human edge filter).
_W_EDGE_DEG = 0.082


def _use_separable() -> bool:
    """Env kill-switch: ``FLIP_SEPARABLE=0`` forces full-2-D convolutions."""
    import os

    return os.environ.get("FLIP_SEPARABLE", "1") != "0"


def _maybe(fn, key: str, device_type: str):
    """Per-(stage, device-type) wrapper over :func:`functional._maybe_compile`."""
    return _F._maybe_compile(fn, f"flip:{key}:{device_type}")


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    """Exact piecewise sRGB EOTF decode; input in [0, 1]."""
    lo = c / 12.92
    hi = ((c.clamp_min(0.0) + 0.055) / 1.055).pow(2.4)
    return torch.where(c <= 0.04045, lo, hi)


def _rgb_xyz_mats(device, dtype):
    """linRGB<->XYZ D65 matrices (NVlabs rational coefficients, float64-built)."""
    fwd = torch.tensor(
        [[10135552 / 24577794, 8788810 / 24577794, 4435075 / 24577794],
         [2613072 / 12288897, 8788810 / 12288897, 887015 / 12288897],
         [1425312 / 73733382, 8788810 / 73733382, 70074185 / 73733382]],
        device=device, dtype=torch.float64,
    )
    return fwd.to(dtype=dtype), torch.linalg.inv(fwd).to(dtype=dtype)


_mat_cache: dict = {}


@torch.inference_mode(False)
def _mats(device, dtype):
    """linRGB<->XYZ matrices + white points, cached per (device, dtype)."""
    key = (str(device), str(dtype))
    hit = _mat_cache.get(key)
    if hit is not None:
        return hit
    m, mi = _rgb_xyz_mats(device, dtype)
    out = (m, mi,
           torch.tensor(_INV_WHITE, device=device, dtype=dtype),
           torch.tensor(_WHITE, device=device, dtype=dtype))
    _mat_cache[key] = out
    return out


def _fwd_matrix_input(x01: torch.Tensor, mat, inv_w, exposure_gain: float):
    """Fused sRGB[0,1] -> YCxCz (decode, gain, XYZ, white-norm, lin-Lab)."""
    lin = _srgb_to_linear(x01)
    if exposure_gain != 1.0:
        lin = (lin * exposure_gain).clamp(0.0, 1.0)
    n, _, h, w = lin.shape
    xyz = (mat @ lin.reshape(n, 3, -1)).reshape(n, 3, h, w)
    x = xyz[:, 0:1] * inv_w[0]
    y = xyz[:, 1:2] * inv_w[1]
    z = xyz[:, 2:3] * inv_w[2]
    return torch.cat([116.0 * y - 16.0, 500.0 * (x - y), 200.0 * (y - z)], dim=1)


def _back_matrix_input(o: torch.Tensor, inv_mat, white):
    """Fused YCxCz -> linear RGB clamped to the unit cube."""
    y = (o[:, 0:1] + 16.0) / 116.0
    cx = o[:, 1:2] / 500.0
    cz = o[:, 2:3] / 200.0
    xyz = torch.cat([y + cx, y, y - cz], dim=1)
    xyz = xyz * white.view(1, 3, 1, 1).to(xyz.dtype)
    n, _, h, w = xyz.shape
    lin = (inv_mat @ xyz.reshape(n, 3, -1)).reshape(n, 3, h, w)
    return lin.clamp(0.0, 1.0)


def _lab_hunt(lin: torch.Tensor, mat, inv_w):
    """Fused linear RGB -> XYZ -> CIELAB -> Hunt-adjusted Lab."""
    n, _, h, w = lin.shape
    xyz = (mat @ lin.reshape(n, 3, -1)).reshape(n, 3, h, w)
    t = xyz * inv_w.view(1, 3, 1, 1).to(xyz.dtype)
    delta = 6.0 / 29.0
    cube = delta ** 3
    f = torch.where(t > cube, t.clamp_min(cube).pow(1.0 / 3.0),
                    (t / (3.0 * delta * delta)) + (4.0 / 29.0))
    Lv = 116.0 * f[:, 1:2] - 16.0
    av = 500.0 * (f[:, 0:1] - f[:, 1:2])
    bv = 200.0 * (f[:, 1:2] - f[:, 2:3])
    hunt = 0.01 * Lv
    return torch.cat([Lv, hunt * av, hunt * bv], dim=1)


def _cmax_qc() -> float:
    """``HyAB(Hunt(green), Hunt(blue))^qc`` as a python float (import-time)."""
    with torch.no_grad():
        dev = torch.device("cpu")
        m, _ = _rgb_xyz_mats(dev, torch.float64)
        iw = torch.tensor(_INV_WHITE, dtype=torch.float64)
        g = torch.zeros(1, 3, 1, 1, dtype=torch.float64)
        b = torch.zeros(1, 3, 1, 1, dtype=torch.float64)
        g[0, 1, 0, 0] = 1.0
        b[0, 2, 0, 0] = 1.0
        d = _lab_hunt(g, m, iw) - _lab_hunt(b, m, iw)
        hyab = d[:, 0:1].abs() + torch.sqrt((d[:, 1:3] ** 2).sum(dim=1,
                                                                keepdim=True))
        return float(hyab.pow(_QC).item())


_CMAX_QC = _cmax_qc()

_kernel_cache: dict = {}


def _csf_radius(ppd: float) -> int:
    """Shared kernel radius: ``ceil(3*sqrt(max_b/(2*pi^2))*ppd)`` (reference)."""
    import math

    return int(math.ceil(3.0 * math.sqrt(_CSF_MAX_B / (2.0 * math.pi ** 2))
                         * ppd))


@torch.inference_mode(False)
def _csf_1d(ppd: float, channel: str, device, dtype):
    """``(kernels, radius)``: one normalized 1-D kernel per Gaussian term."""
    import math

    key = ("csf", round(ppd, 6), channel, str(device), str(dtype))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    a1, b1, a2, b2 = _CSF[channel]
    r = _csf_radius(ppd)
    xs = torch.arange(-r, r + 1, device=device, dtype=torch.float64) / ppd
    terms, masses = [], []
    for a, b in ((a1, b1), (a2, b2)):
        if a == 0:
            continue
        u = math.sqrt(a * math.sqrt(math.pi / b)) * torch.exp(
            -(math.pi ** 2) * xs * xs / b)
        masses.append(float(u.sum()) ** 2)  # 2-D mass of this Gaussian term
        terms.append((u / u.sum()).to(dtype=dtype))
    out = (terms, masses, r)
    _kernel_cache[key] = out
    return out


# Single-plane filtering goes through ``plane_conv``: on CUDA it avoids
# cuDNN, whose heuristics picked TF32 tensor-core dgrad kernels for these
# (2N, 1, H, W) batches -- ~1e-4 gradient error and 8-13x slower backward.
def _conv_rows(p: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    r = k.numel() // 2
    with _F._no_autocast(p):
        p = F.pad(p, (r, r, 0, 0), mode="replicate")
        return plane_conv(p, k.view(1, 1, 1, -1))


def _conv_cols(p: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    r = k.numel() // 2
    with _F._no_autocast(p):
        p = F.pad(p, (0, 0, r, r), mode="replicate")
        return plane_conv(p, k.view(1, 1, -1, 1))


def _sep2(p: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Separable 2-D pass (full 2-D outer product under FLIP_SEPARABLE=0)."""
    if _use_separable():
        return _conv_cols(_conv_rows(p, k), k)
    r = k.numel() // 2
    k2 = (k[:, None] * k[None, :]).unsqueeze(0).unsqueeze(0)
    with _F._no_autocast(p):
        p = F.pad(p, (r, r, r, r), mode="replicate")
        return plane_conv(p, k2)


def _filter_channel(p: torch.Tensor, ppd: float, channel: str) -> torch.Tensor:
    """CSF-filter one stacked ``(2N,1,H,W)`` channel (BY sums two terms)."""
    terms, masses, _ = _csf_1d(ppd, channel, p.device, p.dtype)
    if len(terms) == 1:
        return _sep2(p, terms[0])
    acc = masses[0] * _sep2(p, terms[0])
    for m, k in zip(masses[1:], terms[1:]):
        acc = acc + m * _sep2(p, k)
    return acc / sum(masses)


@torch.inference_mode(False)
def _feature_1d(ppd: float, kind: str, device, dtype):
    """``(d, g, radius)`` 1-D feature kernels with reference normalisation."""
    import math

    key = ("feat", round(ppd, 6), kind, str(device), str(dtype))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    sd = 0.5 * _W_EDGE_DEG * ppd
    r = int(math.ceil(3.0 * sd))
    xs = torch.arange(-r, r + 1, device=device, dtype=torch.float64)
    g = torch.exp(-(xs * xs) / (2.0 * sd * sd))
    if kind == "edge":
        d = -xs * g
        d = d / (-float(d[d < 0].sum()))
    else:
        s = (xs * xs / (sd * sd) - 1.0) * g
        pos, neg = s.clamp_min(0.0), s.clamp_max(0.0)
        d = pos / float(pos.sum()) + neg / (-float(neg.sum()))
    g = g / g.sum()
    out = (d.to(dtype=dtype), g.to(dtype=dtype), r)
    _kernel_cache[key] = out
    return out


def _feature_mag(yy: torch.Tensor, ppd: float, kind: str) -> torch.Tensor:
    """Gradient-style magnitude of edge/point responses, ``(2N,1,H,W)``."""
    d, g, _ = _feature_1d(ppd, kind, yy.device, yy.dtype)
    if _use_separable():
        fx = _conv_cols(_conv_rows(yy, d), g)
        fy = _conv_cols(_conv_rows(yy, g), d)
    else:
        r = d.numel() // 2
        k2 = (d[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
        with _F._no_autocast(yy):
            yp = F.pad(yy, (r, r, r, r), mode="replicate")
            fx = plane_conv(yp, k2)
            fy = plane_conv(yp, k2.transpose(-1, -2))
    return _F._safe_sqrt(fx * fx + fy * fy)


def _epilogue(p: torch.Tensor, cmax: float, pc: float, pt: float):
    """Remap ``HyAB^qc`` to [0, 1]: [0, pc*cmax] -> [0, pt], rest -> (pt, 1]."""
    pccmax = pc * cmax
    return torch.where(p < pccmax, (pt / pccmax) * p,
                       pt + ((p - pccmax) / (cmax - pccmax)) * (1.0 - pt))


def _finish(dc: torch.Tensor, df: torch.Tensor) -> torch.Tensor:
    """``dc^(1-df)`` with zero-colour-error defined as 0, clamped to [0, 1]."""
    return _F._safe_positive_power(dc, 1.0 - df).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# fused path (default)
#
# The CSF (A, RG and both BY terms) and the feature responses (edge and point,
# x and y) are all separable, and all of them filter the same replicate-padded
# frame: the opponent planes ``[A, RG, BY]`` and the normalised achromatic
# ``Y = (A + 16) / 116``. So the call becomes
#
#   front   sRGB -> padded ``[A, RG, BY, Y]`` (one compiled region),
#   rows    7 row filters  ``[A, RG, BY1, BY2, Y*d_edge, Y*d_point, Y*g]``,
#   cols    8 column filters ``[A, RG, BY1, BY2, rows_de*g, rows_dp*g,
#           rows_g*d_edge, rows_g*d_point]``,
#   tail    colour back-transform, Hunt-Lab and feature magnitudes of each
#           image (one compiled region with the column stage, plane
#           arithmetic: no 3x3 GEMM to split the fusion), then HyAB, feature
#           difference and remap (a second region; see "Identical inputs"
#           below for why they are two); the float64 pooling follows.
#
# Compiled on CUDA, the filters are shifted multiply-adds in their own
# regions (see _filt). Otherwise -- CPU, compile off, or any eager fallback --
# they are depthwise convolutions (oneDNN channels-last on CPU), and only the
# pointwise front and tail are compiled. Kernels shorter than the shared
# support are zero-extended to it; the replicate pad of the larger radius
# contains every smaller one and zero taps add exact zeros, so every output is
# the per-filter path's sum (float rounding only from summation order).
# --------------------------------------------------------------------------- #

# Identical inputs score exactly 0, which takes two rules here:
# * every per-image quantity the two images are compared on comes out of
#   the same compiled kernel run the same way for each image, so every
#   region is called once per image, never on the ``[ref; dist]`` stack --
#   on CPU Inductor's vector loop ends in a scalar remainder whose pow/cbrt
#   can differ from the vectorised ones by an ulp, and on CUDA the two
#   halves of one stacked call were measured an ulp apart too (scielab's
#   Lab stage at odd sizes, FLIP's column features under autograd);
# * those quantities are materialised (a compiled region's output) before
#   they are differenced: inlined as two expression trees into one kernel,
#   Triton contracts ``a*b - c`` into an fma on one side of a difference and
#   not the other (measured ~2e-6 for identical 64x64 images).

#: Front planes feeding each row filter, and row outputs feeding each column
#: filter (see the layout above).
_ROW_SRC = (0, 1, 2, 2, 3, 3, 3)
_COL_SRC = (0, 1, 2, 3, 4, 5, 6, 6)


@torch.inference_mode(False)
def _fused_banks(ppd: float, device, dtype):
    """``(rows (7, K), cols (8, K), R, (m0, m1, m0 + m1), (row, col spans))``."""
    key = ("fused", round(ppd, 6), str(device), str(dtype))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    ta, _, _ = _csf_1d(ppd, "A", device, torch.float64)
    trg, _, _ = _csf_1d(ppd, "RG", device, torch.float64)
    tby, mby, _ = _csf_1d(ppd, "BY", device, torch.float64)
    de, g, _ = _feature_1d(ppd, "edge", device, torch.float64)
    dp, _, _ = _feature_1d(ppd, "point", device, torch.float64)
    # fx = rows d / cols g and fy = rows g / cols d, as in _feature_mag
    rows = [ta[0], trg[0], tby[0], tby[1], de, dp, g]
    cols = [ta[0], trg[0], tby[0], tby[1], g, g, de, dp]
    R = max(k.numel() for k in rows + cols) // 2

    def ext(ks):
        return torch.stack([F.pad(k, (R - k.numel() // 2,) * 2) for k in ks]).to(dtype)

    spans = tuple(tuple((R - k.numel() // 2, R + k.numel() // 2) for k in ks)
                  for ks in (rows, cols))
    out = (ext(rows), ext(cols), R, (mby[0], mby[1], sum(mby)), spans)
    _kernel_cache[key] = out
    return out


def _fused_front(both: torch.Tensor, L: float, mat, inv_w, exposure_gain: float,
                 R: int):
    """sRGB stack -> replicate-padded ``[A, RG, BY, Y]`` planes."""
    c = (both / L).clamp(0.0, 1.0)
    lin = [_srgb_to_linear(c[:, i:i + 1]) for i in range(3)]
    if exposure_gain != 1.0:
        lin = [(v * exposure_gain).clamp(0.0, 1.0) for v in lin]
    xyz = [mat[i, 0] * lin[0] + mat[i, 1] * lin[1] + mat[i, 2] * lin[2]
           for i in range(3)]
    x = xyz[0] * inv_w[0]
    y = xyz[1] * inv_w[1]
    z = xyz[2] * inv_w[2]
    a_ = 116.0 * y - 16.0
    st = torch.cat([a_, 500.0 * (x - y), 200.0 * (y - z), (a_ + 16.0) / 116.0], dim=1)
    return F.pad(st, (R, R, R, R), mode="replicate")


def _filt(x: torch.Tensor, k: torch.Tensor, src: tuple, spans: tuple, dim: int,
          cat: bool):
    """Valid correlation of plane ``x[:, src[c]]`` with ``k[c]`` along ``dim``
    (-1 rows, -2 columns), for every ``c``; a tensor if ``cat`` else planes.
    ``spans[c] = (lo, hi)``: the taps of ``k[c]`` that are not zero extension.

    Inside a compiled region (and where enabled for the device): ``K``
    shifted multiply-adds per plane, which Inductor fuses into one pass.
    Anywhere else -- compile off or failed, or Dynamo falling back to eager
    after its recompile limit -- a depthwise convolution: the shifted form
    run eagerly would be ~K full-frame kernels per plane.
    """
    C, K = k.shape
    if torch.compiler.is_compiling() and _FUSE_SHIFTS.get(x.device.type, False):
        n_out = x.shape[dim] - K + 1
        outs = []
        for c, s in enumerate(src):
            # zero-extension taps are skipped: adding exact zeros changes
            # nothing but costs a load and a multiply-add per output
            lo, hi = spans[c]
            p = x[:, s:s + 1]
            acc = k[c, lo] * p.narrow(dim, lo, n_out)
            for j in range(lo + 1, hi + 1):
                acc = acc + k[c, j] * p.narrow(dim, j, n_out)
            outs.append(acc)
        return torch.cat(outs, dim=1) if cat else outs
    xs = x if src == tuple(range(x.shape[1])) else x[:, list(src)]
    if (x.device.type == "cpu" and x.dtype == torch.float32
            and x.shape[-2] * x.shape[-1] >= 128 * 128
            and torch.backends.mkldnn.is_available() and torch.backends.mkldnn.enabled):
        # oneDNN's float32 depthwise kernels want channels-last (see
        # functional._separable_conv); below 128x128 the conversion costs more.
        xs = xs.contiguous(memory_format=torch.channels_last)
    w = k.view(C, 1, 1, K) if dim == -1 else k.view(C, 1, K, 1)
    out = _dw(xs, w)
    if cat:
        return out
    return [out[:, i:i + 1] for i in range(C)]


def _rows_stage(st: torch.Tensor, krows: torch.Tensor, spans: tuple) -> torch.Tensor:
    return _filt(st, krows, _ROW_SRC, spans, -1, True)


def _stack_features(f, inv_mat, white, mat, inv_w, m0: float, m1: float,
                    mtot: float):
    """Eight filtered planes of one image batch -> five ``(B, 1, H, W)``
    planes: Hunt-adjusted Lab and the edge / point magnitudes.

    The arithmetic of ``_filter_channel``'s BY mix, ``_back_matrix_input``,
    ``_lab_hunt`` and ``_feature_mag``'s magnitude, written per plane.
    Returned, not differenced here (see "Identical inputs" above). The planes are returned as a tuple, not
    concatenated: a concatenated output makes Inductor compute each plane in
    its own kernel, repeating the shared power/cube-root chain.
    """
    by = (m0 * f[2] + m1 * f[3]) / mtot
    yv = (f[0] + 16.0) / 116.0
    cx = f[1] / 500.0
    cz = by / 200.0
    xyz = ((yv + cx) * white[0], yv * white[1], (yv - cz) * white[2])
    lin = [(inv_mat[i, 0] * xyz[0] + inv_mat[i, 1] * xyz[1]
            + inv_mat[i, 2] * xyz[2]).clamp(0.0, 1.0) for i in range(3)]
    delta = 6.0 / 29.0
    cube = delta ** 3
    fl = []
    for i in range(3):
        t = (mat[i, 0] * lin[0] + mat[i, 1] * lin[1] + mat[i, 2] * lin[2]) * inv_w[i]
        fl.append(torch.where(t > cube, t.clamp_min(cube).pow(1.0 / 3.0),
                              (t / (3.0 * delta * delta)) + (4.0 / 29.0)))
    Lv = 116.0 * fl[1] - 16.0
    hunt = 0.01 * Lv
    av = hunt * (500.0 * (fl[0] - fl[1]))
    bv = hunt * (200.0 * (fl[1] - fl[2]))
    edge = _F._safe_sqrt(f[4] * f[4] + f[6] * f[6])
    point = _F._safe_sqrt(f[5] * f[5] + f[7] * f[7])
    return Lv, av, bv, edge, point


def _pair_error(s1, s2, eps: float) -> torch.Tensor:
    """Two five-plane feature tuples -> ``(N, 1, H, W)`` error map: the
    HyAB / feature / remap steps of :func:`flip`; exactly 0 where they are
    equal."""
    hyab = (s1[0] - s2[0]).abs() + _F._safe_sqrt(
        (((s1[1] - s2[1]) ** 2) + ((s1[2] - s2[2]) ** 2)).clamp_min(eps))
    dc = _epilogue(_F._safe_positive_power(hyab, _QC), _CMAX_QC, _PC, _PT)
    df = torch.maximum((s1[3] - s2[3]).abs(), (s2[4] - s1[4]).abs())
    if eps:
        df = df.clamp_min(eps)
    df = _F._safe_positive_power(0.7071067811865476 * df, _QF)
    return _finish(dc, df)


def _cols_features(rows_out, kcols, spans: tuple, inv_mat, white, mat, inv_w,
                   m0: float, m1: float, mtot: float):
    return _stack_features(_filt(rows_out, kcols, _COL_SRC, spans, -2, False),
                           inv_mat, white, mat, inv_w, m0, m1, mtot)


def _dw(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Depthwise valid correlation; input-gradient via :class:`_PlaneCorr`.

    ``_PlaneCorr`` saves only the bank, not the (8-channel, padded) input that
    ``F.conv2d``'s autograd node would keep alive until backward.
    """
    c = x.shape[1]
    with _F._no_autocast(x):
        if x.requires_grad and torch.is_grad_enabled():
            return _PlaneCorr.apply(x, w, (0, 0), c)
        return F.conv2d(x, w, groups=c)


#: Per device type: whether compiled regions filter by shifted multiply-adds
#: (else depthwise convolutions, as eager calls always do). CPU: measured
#: no clear difference, so it keeps the oneDNN convolutions (see the report).
_FUSE_SHIFTS = {"cuda": True, "cpu": False}


def _dyn(fn, key: str, device_type: str):
    """Compiled with ``dynamic=True``: these regions are pointwise (the
    pooling stays outside), so a dynamic kernel costs nothing, and a new
    resolution or batch size does not spend one of Dynamo's per-function
    recompiles -- after the limit a region runs eagerly."""
    return _F._maybe_compile(fn, f"flip:{key}:{device_type}", dynamic=True)


def _flip_fused(x4, y4, L: float, ppdv: float, wdt, gain: float, eps: float,
                return_map: bool):
    dev = x4.device
    dts = dev.type
    rows, cols, R, (m0, m1, mtot), (rsp, csp) = _fused_banks(ppdv, dev, wdt)
    mat, inv_mat, iw, wht = _mats(dev, wdt)
    n = x4.shape[0]
    eps = float(eps)
    xw, yw = x4.to(wdt), y4.to(wdt)
    shifts = _FUSE_SHIFTS.get(dts, False)
    front = _dyn(_fused_front, "fused_front", dts)
    # With shifts, three compiled regions rather than one: inside a single
    # graph Inductor inlines each producer into all K taps of its consumer
    # (the colour transform recomputed per tap was 2.2 of 4.2 ms of a 1080p
    # CUDA forward). The boundaries materialise each stage once. Without
    # shifts the filters are convolutions and stay outside compiled regions.
    rstage = _dyn(_rows_stage, "rows", dts) if shifts else _rows_stage
    cf = _dyn(_cols_features, "cols_features", dts) if shifts else None
    sf = None if shifts else _dyn(_stack_features, "features", dts)

    def side(img):
        # One image through every stage. Never a stacked [x; y] call: a
        # compiled region can round the two halves of a stack differently
        # (measured on CPU, and on CUDA under autograd), and then flip(x, x)
        # is not 0 and its gradient not 0 at the optimum.
        st = front(img, L, mat, iw, gain, R)
        r = rstage(st, rows, rsp)
        del st
        if shifts:
            return cf(r, cols, csp, inv_mat, wht, mat, iw, m0, m1, mtot)
        f = _filt(r, cols, _COL_SRC, csp, -2, False)
        del r
        return sf(list(f), inv_mat, wht, mat, iw, m0, m1, mtot)

    with _F._no_autocast(xw):
        f1, f2 = per_image_pair(side, xw, yw)
        del xw, yw
        err = _dyn(_pair_error, "pair_error", dts)(f1, f2, eps)
    if return_map:
        return err.to(torch.float64)
    return err.mean(dim=(1, 2, 3), dtype=torch.float64)


@torch.inference_mode(False)
def _native_taps(ppd: float):
    """``(R, rn, rf, taps)`` for the kernels: the fused banks as one-sided host
    doubles, 7 row then 8 column filters, the BY pair times its masses. ``rn``
    leaves out what the narrow A / RG Gaussians have below 2^-28 of their peak,
    a thirtieth of a float32 rounding."""
    key = ("native", round(ppd, 6))
    hit = _kernel_cache.get(key)
    if hit is None:
        rows, cols, R, (m0, m1, mtot), (rsp, _) = _fused_banks(ppd, "cpu", torch.float64)
        half = torch.cat([rows, cols])[:, R:].clone()
        half[7 + 2] *= m0 / mtot
        half[7 + 3] *= m1 / mtot
        rn = max(int((k > k[0] * 2.0 ** -28).nonzero().max()) for k in half[:2])
        flat = half.flatten().tolist()
        hit = (R, rn, (rsp[4][1] - rsp[4][0]) // 2, (ctypes.c_double * len(flat))(*flat))
        _kernel_cache[key] = hit
    return hit


def _native(x4, y4, L: float, ppdv: float, gain: float, eps: float) -> torch.Tensor:
    """The fused kernel: ``(N + 1,)`` float64, the per-image means and their mean."""
    R, rn, rf, taps = _native_taps(ppdv)
    x4, y4, code, (n, _, h, w), strides = _iqa_native.pair(x4, y4)
    out = torch.empty(n + 1, dtype=torch.float64, device=x4.device)
    run = _iqa_native.call_ws if x4.is_cuda else _iqa_native.call
    run(x4, "flip", "ppi iii lll ddd ddd iii pp", x4, y4, code, n, h, w, *strides,
        1.0 / L, gain, eps, _CMAX_QC, _PC, _PT, R, rn, rf, ctypes.addressof(taps), out)
    return out


def flip(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    pixels_per_degree: float = 67.0,
    ppd: Optional[float] = None,
    exposure: float = 0.0,
    reduction: str = "mean",
    return_map: bool = False,
    dtype: Optional[torch.dtype] = None,
    eps: float = 0.0,
) -> torch.Tensor:
    """FLIP difference (Andersson et al. 2020). Lower is better.

    ``0`` for identical inputs (exactly); large differences saturate at 1.
    ``ppd`` is an alias for ``pixels_per_degree`` (viewing condition, must
    be > 0; default 67.0).
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if ppd is not None:
        pixels_per_degree = ppd
    if pixels_per_degree is None or float(pixels_per_degree) <= 0:
        raise ValueError(
            f"pixels_per_degree must be > 0, got {pixels_per_degree!r}")
    ppdv = float(pixels_per_degree)
    x4, y4 = _F._check_pair(x, y)
    if x4.shape[1] != 3:
        raise ValueError(f"flip needs 3-channel RGB, got {x4.shape[1]} channels")
    L = float(data_range) if data_range is not None else _F._infer_data_range(x4)
    if L <= 0:
        raise ValueError(f"data_range must be > 0, got {L!r}")
    wdt = _F._work_dtype(x4, dtype)
    gain = 2.0 ** float(exposure) if exposure else 1.0
    if _use_separable():
        if not return_map and _iqa_native.usable(x4, y4, wdt):
            try:
                out = _native(x4, y4, L, ppdv, gain, float(eps))
                return out[:-1] if reduction == "none" else out[-1]
            except _iqa_native.Declined as exc:
                _iqa_native.warn_once("FLIP", exc)
        out = _flip_fused(x4, y4, L, ppdv, wdt, gain, eps, return_map)
        if return_map:
            return out
        return out if reduction == "none" else out.mean()
    # FLIP_SEPARABLE=0: the reference per-filter pipeline, full 2-D kernels.
    fwd = _maybe(_fwd_matrix_input, "fwd", x4.device.type)
    back = _maybe(_back_matrix_input, "back", x4.device.type)
    lht = _maybe(_lab_hunt, "lab", x4.device.type)
    epi = _maybe(_epilogue, "epi", x4.device.type)

    mat, inv_mat, iw, wht = _mats(x4.device, wdt)

    both = torch.cat([x4.to(wdt), y4.to(wdt)], dim=0) / L
    with _F._no_autocast(both):
        opp = fwd(both.clamp(0.0, 1.0), mat, iw, gain)      # (2N,3,H,W) YCxCz

    filt = torch.cat([_filter_channel(opp[:, 0:1], ppdv, "A"),
                      _filter_channel(opp[:, 1:2], ppdv, "RG"),
                      _filter_channel(opp[:, 2:3], ppdv, "BY")], dim=1)
    with _F._no_autocast(filt):
        lin = back(filt, inv_mat, wht)
        hunt = lht(lin, mat, iw)                            # Hunt-Lab

    n = x4.shape[0]
    h1, h2 = hunt[:n], hunt[n:]
    d = h1 - h2
    hyab = d[:, 0:1].abs() + _F._safe_sqrt(
        ((d[:, 1:2] ** 2) + (d[:, 2:3] ** 2)).clamp_min(eps))
    dc = epi(_F._safe_positive_power(hyab, _QC),
             _CMAX_QC, _PC, _PT)                            # (N,1,H,W)

    yy = (opp[:, 0:1] + 16.0) / 116.0
    if yy.is_cuda:
        edge = _feature_mag(yy, ppdv, "edge")
        point = _feature_mag(yy, ppdv, "point")
        e1, e2 = edge[:n], edge[n:]
        p1, p2 = point[:n], point[n:]
    else:
        e1 = _feature_mag(yy[:n], ppdv, "edge")
        e2 = _feature_mag(yy[n:], ppdv, "edge")
        p1 = _feature_mag(yy[:n], ppdv, "point")
        p2 = _feature_mag(yy[n:], ppdv, "point")
    df = torch.maximum((e1 - e2).abs(), (p2 - p1).abs())
    if eps:
        df = df.clamp_min(eps)
    df = _F._safe_positive_power(0.7071067811865476 * df, _QF)

    err = _finish(dc, df).to(torch.float64)

    if return_map:
        return err
    per_image = err.mean(dim=(1, 2, 3), dtype=torch.float64)
    return per_image if reduction == "none" else per_image.mean()
