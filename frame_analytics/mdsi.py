"""Mean Deviation Similarity Index (MDSI, Nafchi et al. 2016).

Built on :mod:`frame_analytics.functional` helpers. Preserved spec points
from ``proposals/mdsi.py``: LHM Gaussian colour model, 3x3 Prewitt ``/3``
gradient similarity with the fused-image correction, joint H+M
chromaticity similarity, summation (``alpha``) or multiplicative
(``GS^gamma * CS^beta``) combination, and generalised deviation pooling
with complex fractional powers and float64 accumulation.

MDSI is a *distortion*: 0 for identical inputs, larger for worse quality.

Scoring without a gradient in float32 (``combination="sum"``, ``q <= 1``,
``0.1 <= rho <= 2``) runs the native kernels of ``csrc/iqa/mdsi.{cu,cpp}``. The
PyTorch code is their reference and serves gradients, float64, :func:`gcs_map`,
the remaining options and machines without a compiler.
"""

from __future__ import annotations

import ctypes
import math
import types
import warnings
from typing import Optional

import torch
import torch.nn.functional as F

from . import _iqa_native
from . import functional as _fn

__all__ = [
    "mdsi",
    "gcs_map",
    "MDSI",
    "MDSI_DEFAULTS",
]

MDSI_DEFAULTS = {
    "c1": 140.0,
    "c2": 55.0,
    "c3": 550.0,
    "alpha": 0.6,
    "rho": 1.0,
    "q": 0.25,
    "o": 0.25,
}

_LHM_ROWS = ((0.2989, 0.5870, 0.1140),
             (0.30, 0.04, -0.35),
             (0.34, -0.60, 0.17))

_GREY_WARNING = ("MDSI is defined on RGB; the single channel is triplicated "
                 "(chromaticity then measures nothing).")

_lhm_weight_cache: dict = {}


@torch.inference_mode(False)
def _lhm_weight(scale: float, device, dtype) -> torch.Tensor:
    key = (float(scale), str(device), str(dtype))
    w = _lhm_weight_cache.get(key)
    if w is None:
        base = torch.tensor(_LHM_ROWS, dtype=torch.float64)
        w = (base * float(scale)).to(device=device, dtype=dtype)
        w = w.reshape(3, 3, 1, 1).contiguous()
        if len(_lhm_weight_cache) < 32:
            _lhm_weight_cache[key] = w
    return w


_gradient_kernel_cache: dict = {}


@torch.inference_mode(False)
def _gradient_kernels(op: str, device, dtype) -> torch.Tensor:
    key = (op, str(device), str(dtype))
    k = _gradient_kernel_cache.get(key)
    if k is not None:
        return k
    if op == "prewitt":
        hx = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0]]]
        ) / 3.0
    elif op == "sobel":
        hx = torch.tensor(
            [[[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]]
        ) / 4.0
    else:
        raise ValueError(f"gradient must be 'prewitt' or 'sobel', got {op!r}")
    k = torch.stack([hx, hx.transpose(-1, -2)]).to(device=device, dtype=dtype)
    _gradient_kernel_cache[key] = k
    return k


_cis_cache: dict = {}


def _cis(exp: float):
    key = float(exp)
    v = _cis_cache.get(key)
    if v is None:
        v = (math.cos(math.pi * key), math.sin(math.pi * key))
        _cis_cache[key] = v
    return v


def _front_lhm(x4: torch.Tensor, y4: torch.Tensor, L: float,
               wdt: torch.dtype, downsample: bool):
    """Batched RGB->LHM for already-cropped ``(N,3,H,W)`` inputs."""
    n = x4.shape[0]
    x4 = x4.to(wdt)
    y4 = y4.to(wdt)
    if downsample:
        k = max(1, round(min(x4.shape[-2:]) / 256))
        if k > 1:
            pad = [(k - 1) // 2, k // 2, (k - 1) // 2, k // 2]
            x4 = F.avg_pool2d(F.pad(x4, pad), k)
            y4 = F.avg_pool2d(F.pad(y4, pad), k)
    b = torch.cat([x4, y4], dim=0)
    if b.is_cuda:
        b = b.to(memory_format=torch.channels_last)
    with _fn._no_autocast(b):
        lhm = F.conv2d(b, _lhm_weight(255.0 / L, b.device, wdt))
    return lhm[:n], lhm[n:]


def _prepare_pair(x, y, data_range, luma, crop_border, dtype, downsample):
    x4, y4, L, _ = _fn._prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    if x4.shape[1] == 1:
        warnings.warn(_GREY_WARNING, stacklevel=4)
        x4 = x4.repeat(1, 3, 1, 1)
        y4 = y4.repeat(1, 3, 1, 1)
    elif x4.shape[1] != 3:
        raise ValueError(
            f"MDSI needs 1- or 3-channel input, got {x4.shape[1]} channels")
    wdt = _fn._work_dtype(x4, dtype)
    if luma not in (None, False):
        # Score on luma: project then triplicate back so the LHM /
        # chromaticity path runs on achromatic data.
        mode = _fn._resolve_luma(luma)
        lx, ly = _fn._apply_luma(x4, y4, mode, L, wdt)
        x4 = lx.repeat(1, 3, 1, 1)
        y4 = ly.repeat(1, 3, 1, 1)
    xl, yl = _front_lhm(x4, y4, L, wdt, downsample)
    return xl, yl, L, wdt


def _gradients(xl: torch.Tensor, yl: torch.Tensor,
               kernels: torch.Tensor):
    lum = torch.cat([xl[:, 0:1], yl[:, 0:1],
                     0.5 * (xl[:, 0:1] + yl[:, 0:1])], dim=0)
    with _fn._no_autocast(lum):
        g = F.conv2d(lum, kernels, padding=1)
    m = torch.sqrt((g * g).sum(dim=1, keepdim=True))
    n = xl.shape[0]
    return m[:n], m[n:2 * n], m[2 * n:]


def _similarity(a: torch.Tensor, b: torch.Tensor, c: float) -> torch.Tensor:
    return (2.0 * a * b + c) / (a * a + b * b + c)


def _gcs_tail(xl: torch.Tensor, yl: torch.Tensor, gs_hat: torch.Tensor,
              c3: float, alpha: float) -> torch.Tensor:
    wdt = gs_hat.dtype
    xh = xl[:, 1:2].to(torch.float64)
    yh = yl[:, 1:2].to(torch.float64)
    xm = xl[:, 2:3].to(torch.float64)
    ym = yl[:, 2:3].to(torch.float64)
    cs = ((2.0 * (xh * yh + xm * ym) + c3)
          / (xh * xh + yh * yh + xm * xm + ym * ym + c3)).to(wdt)
    return cs + alpha * (gs_hat - cs)


def _pow_real(base: torch.Tensor, exp: float) -> torch.Tensor:
    r = base.abs().pow(exp)
    cosq, sinq = _cis(exp)
    neg = base < 0
    return torch.stack([torch.where(neg, r * cosq, r),
                        torch.where(neg, r * sinq, torch.zeros_like(r))],
                       dim=-1)


def _cmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [a[..., 0] * b[..., 0] - a[..., 1] * b[..., 1],
         a[..., 0] * b[..., 1] + a[..., 1] * b[..., 0]], dim=-1)


def _cpow_complex(z: torch.Tensor, exp: float) -> torch.Tensor:
    r = z.pow(2).sum(dim=-1).sqrt()
    phi = torch.atan2(z[..., 1], z[..., 0])
    rp = r.pow(exp)
    phip = (phi * exp).unsqueeze(-1)
    return torch.cat([rp.unsqueeze(-1) * torch.cos(phip),
                      rp.unsqueeze(-1) * torch.sin(phip)], dim=-1)


def _cabs(z: torch.Tensor) -> torch.Tensor:
    return z.pow(2).sum(dim=-1).sqrt()


def _pool_sum(g: torch.Tensor, q: float, rho: float, o: float) -> torch.Tensor:
    p = g.abs().pow(q)
    cosq, sinq = _cis(q)
    neg = g < 0
    p64 = p.to(torch.float64)
    re = torch.where(neg, p64 * cosq, p64)
    im = torch.where(neg, p64 * sinq, torch.zeros_like(p64))
    ns = p64.shape[1] * p64.shape[2] * p64.shape[3]
    mr = (re.sum(dim=(1, 2, 3)) / ns).view(-1, 1, 1, 1)
    mi = (im.sum(dim=(1, 2, 3)) / ns).view(-1, 1, 1, 1)
    dev = torch.sqrt((re - mr) ** 2 + (im - mi) ** 2)
    if rho == 1:
        s = dev.sum(dim=(1, 2, 3)) / ns
    else:
        s = dev.pow(rho).sum(dim=(1, 2, 3)) / ns
    return s.pow(o / rho)


def _pool_complex(zd: torch.Tensor, rho: float, o: float) -> torch.Tensor:
    mct = zd.mean(dim=(2, 3), keepdim=True)
    dev = _cabs(zd - mct)
    ns = zd.shape[1] * zd.shape[2] * zd.shape[3]
    if rho == 1:
        s = dev.sum(dim=(1, 2, 3)) / ns
    else:
        s = dev.pow(rho).sum(dim=(1, 2, 3)) / ns
    return s.pow(o / rho)


def _compute_gcs(x, y, data_range, c1, c2, c3, alpha, gradient, dtype,
                 luma, crop_border, downsample):
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    for name, c in (("c1", c1), ("c2", c2), ("c3", c3)):
        if not c > 0:
            raise ValueError(f"{name} must be > 0, got {c!r}")
    xl, yl, _, wdt = _prepare_pair(x, y, data_range, luma, crop_border,
                                   dtype, downsample)
    kernels = _gradient_kernels(gradient, xl.device, wdt)
    gx, gy, gf = _gradients(xl, yl, kernels)
    gs_hat = (_similarity(gx, gy, c1)
              + _similarity(gx, gf, c2) - _similarity(gy, gf, c2))
    tail = _fn._maybe_compile(_gcs_tail, "mdsi:tail")
    return tail(xl, yl, gs_hat, float(c3), float(alpha)), xl, yl, wdt


_host_kernel_cache: dict = {}


def _host_kernels(op: str, dtype: torch.dtype):
    """:func:`_gradient_kernels` values as nested Python floats (the same
    float32-built taps, widened), built once on the host."""
    key = (op, dtype)
    k = _host_kernel_cache.get(key)
    if k is None:
        t = _gradient_kernels(op, "cpu", dtype).to(torch.float64)   # (2, 1, 3, 3)
        k = tuple(tuple(tuple(float(v) for v in row) for row in t[i, 0])
                  for i in range(t.shape[0]))
        _host_kernel_cache[key] = k
    return k


def _grad_mag_stencil(lum: torch.Tensor, taps) -> torch.Tensor:
    """``sqrt(sum_k conv2d(lum, kernels, padding=1)[:, k]^2)`` as zero-padded
    shifted-slice sums (compiled regions only; zero taps skipped)."""
    H, W = lum.shape[-2], lum.shape[-1]
    lp = F.pad(lum, (1, 1, 1, 1))
    sq = None
    for plane in taps:
        acc = None
        for a in range(3):
            for b in range(3):
                w = plane[a][b]
                if w == 0.0:
                    continue
                term = lp[..., a:a + H, b:b + W] * w
                acc = term if acc is None else acc + term
        t = acc * acc
        sq = t if sq is None else sq + t
    return torch.sqrt(sq)


def _sum_core(x4: torch.Tensor, y4: torch.Tensor, scale: float,
              downsample: bool, taps, c1: float, c2: float, c3: float,
              alpha: float, q: float, rho: float, o: float) -> torch.Tensor:
    """Default MDSI (``combination="sum"``) from the cropped ``(N,3,H,W)``
    work-dtype pair to per-image scores, as one compiled region: box
    downsample, the LHM projection (pointwise, no 1x1 convolution), the
    three gradient magnitudes as stencils, the similarity maps, the float64
    chroma tail and the deviation pooling. Compiled regions only."""
    if downsample:
        k = max(1, round(min(x4.shape[-2:]) / 256))
        if k > 1:
            pad = [(k - 1) // 2, k // 2, (k - 1) // 2, k // 2]
            x4 = F.avg_pool2d(F.pad(x4, pad), k)
            y4 = F.avg_pool2d(F.pad(y4, pad), k)

    def lhm(t):
        r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
        return [(row[0] * scale) * r + (row[1] * scale) * g + (row[2] * scale) * b
                for row in _LHM_ROWS]

    xl0, xl1, xl2 = lhm(x4)
    yl0, yl1, yl2 = lhm(y4)
    xl = torch.cat([xl0, xl1, xl2], dim=1)
    yl = torch.cat([yl0, yl1, yl2], dim=1)
    gx = _grad_mag_stencil(xl0, taps)
    gy = _grad_mag_stencil(yl0, taps)
    gf = _grad_mag_stencil(0.5 * (xl0 + yl0), taps)
    # The similarity algebra in float64, cast back (as the chroma tail
    # does): compiled code contracts it into FMAs, so in float32 S(a, a)
    # was no longer exactly 1 and mdsi(x, x) no longer exactly 0 (the
    # q = 1/4 power pooling turns a 1e-8 deviation into ~4e-3).
    gx64, gy64, gf64 = gx.double(), gy.double(), gf.double()
    gs_hat = (_similarity(gx64, gy64, c1) + _similarity(gx64, gf64, c2)
              - _similarity(gy64, gf64, c2)).to(gx.dtype)
    g = _gcs_tail(xl, yl, gs_hat, c3, alpha)
    return _pool_sum(g, q, rho, o)


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/mdsi.cu, csrc/iqa/mdsi.cpp
# --------------------------------------------------------------------------- #

class _Args(ctypes.Structure):
    """``FaMdsiArgs`` of csrc/iqa/gradient_args.h."""
    _fields_ = ([(f, ctypes.c_int64) for f in ("sn", "sc", "sh")]
                + [(f, ctypes.c_double) for f in ("scale", "c1", "c2", "c3", "alpha",
                                                  "q", "rho", "o")]
                + [(f, ctypes.c_int32) for f in ("dtype", "n", "c", "h", "w", "k", "sobel")])


# The kernels raise deviations to the power rho in float32, the PyTorch path in
# float64: a larger rho underflows on near-identical images, and a smaller one
# magnifies the rounding by o / rho.
_NATIVE_RHO = (0.1, 2.0)

_plans: dict = {}        # (device type, shape, options) -> (_Args, address, scratch bytes)


def _native(x4, y4, scale, consts, gradient, downsample):
    """Per-image MDSI (``combination="sum"``), ``(N,)`` float64.
    ``consts``: c1, c2, c3, alpha, q, rho, o."""
    x4, y4, code, shape, strides = _iqa_native.pair(x4, y4)
    cuda = x4.is_cuda
    key = (cuda, code, shape, strides, scale, consts, gradient, downsample)
    plan = _plans.get(key)
    if plan is None:
        n, c, h, w = shape
        k = max(1, round(min(h, w) / 256)) if downsample else 1
        args = _Args(*strides, scale, *consts, code, n, c, h, w, k, gradient == "sobel")
        size = ctypes.c_int64(0)
        if cuda:
            _iqa_native.call(x4, "mdsi", "pppppp", None, None, ctypes.addressof(args), None,
                             None, ctypes.addressof(size))
        if len(_plans) >= 1024:
            _plans.clear()
        plan = _plans[key] = (args, ctypes.addressof(args), size.value)
    out = x4.new_empty(shape[0], dtype=torch.float64)
    if cuda:
        _iqa_native.call(x4, "mdsi", "pppppp", x4, y4, plan[1], out,
                         x4.new_empty(plan[2], dtype=torch.uint8), None)
    else:
        _iqa_native.call(x4, "mdsi", "pppp", x4, y4, plan[1], out)
    return out


_core_variants: dict = {}


def _core_variant(grad: bool, dtype: torch.dtype, device_type: str):
    """A compiled copy of :func:`_sum_core` per (grad mode, dtype, device):
    Dynamo keys its cache and recompile limit on the code object."""
    key = (grad, dtype, device_type)
    c = _core_variants.get(key)
    if c is None:
        fn = _sum_core
        name = f"_sum_core_{'g' if grad else 'i'}_{str(dtype)[6:]}_{device_type}"
        code = fn.__code__.replace(co_name=name)
        if hasattr(code, "co_qualname"):
            code = code.replace(co_qualname=name)
        clone = types.FunctionType(code, fn.__globals__, name, fn.__defaults__,
                                   fn.__closure__)
        c = _fn._maybe_compile(clone, "mdsi:" + name)
        _core_variants[key] = c
    return c


def gcs_map(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    c1: float = MDSI_DEFAULTS["c1"],
    c2: float = MDSI_DEFAULTS["c2"],
    c3: float = MDSI_DEFAULTS["c3"],
    alpha: float = MDSI_DEFAULTS["alpha"],
    gradient: str = "prewitt",
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
    downsample: bool = True,
) -> torch.Tensor:
    """Combined gradient-chromaticity similarity map, ``(N,1,H',W')``."""
    g, _, _, _ = _compute_gcs(x, y, data_range, c1, c2, c3, alpha, gradient,
                              dtype, luma, crop_border, downsample)
    return g


def _fused_sum(x, y, data_range, c1, c2, c3, alpha, rho, q, o, gradient,
               dtype, luma, crop_border, downsample):
    """Per-image MDSI through the single compiled :func:`_sum_core`, or None
    when compilation is off (the caller then runs the original pieces)."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha!r}")
    for name, c in (("c1", c1), ("c2", c2), ("c3", c3)):
        if not c > 0:
            raise ValueError(f"{name} must be > 0, got {c!r}")
    taps = _host_kernels(gradient, torch.float32)  # validates ``gradient``
    x4, y4, L, _ = _fn._prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    if x4.shape[1] not in (1, 3):
        raise ValueError(
            f"MDSI needs 1- or 3-channel input, got {x4.shape[1]} channels")
    wdt = _fn._work_dtype(x4, dtype)
    grey, lum = x4.shape[1] == 1, luma not in (None, False)
    if (0.0 < q <= 1.0 and _NATIVE_RHO[0] <= rho <= _NATIVE_RHO[1] and not (grey and lum)
            and _iqa_native.usable(x4, y4, wdt)):
        # one channel stands for three equal ones
        nx, ny = _fn._apply_luma(x4, y4, _fn._resolve_luma(luma), L, wdt) if lum else (x4, y4)
        try:
            out = _native(nx, ny, 255.0 / L,
                          (float(c1), float(c2), float(c3), float(alpha), float(q), float(rho),
                           float(o)), gradient, bool(downsample))
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("MDSI", exc)
        else:
            if grey:
                warnings.warn(_GREY_WARNING, stacklevel=3)
            return out
    grad = torch.is_grad_enabled() and (x4.requires_grad or y4.requires_grad)
    core = _core_variant(grad, wdt, x4.device.type)
    if not core.active:
        return None
    if x4.shape[1] == 1 or luma not in (None, False):
        return None  # rare paths: keep the original front end and warnings
    if not x4.is_cuda:
        # CPU: fused only for small, non-downsampled inputs (256 px: 0.46x
        # fwd, 0.38x bwd). With the box downsample or larger maps, Inductor's
        # CPU code measured 1.3-7x slower than the original pieces.
        h, w = x4.shape[-2], x4.shape[-1]
        k = max(1, round(min(h, w) / 256)) if downsample else 1
        if k > 1 or h * w > (1 << 18):
            return None
    taps = _host_kernels(gradient, wdt)
    return core(x4.to(wdt), y4.to(wdt), 255.0 / L, bool(downsample), taps,
                float(c1), float(c2), float(c3), float(alpha), float(q),
                float(rho), float(o)).to(torch.float64)


def mdsi(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    reduction: str = "mean",
    c1: float = MDSI_DEFAULTS["c1"],
    c2: float = MDSI_DEFAULTS["c2"],
    c3: float = MDSI_DEFAULTS["c3"],
    alpha: float = MDSI_DEFAULTS["alpha"],
    rho: float = MDSI_DEFAULTS["rho"],
    q: float = MDSI_DEFAULTS["q"],
    o: float = MDSI_DEFAULTS["o"],
    combination: str = "sum",
    beta: float = 0.1,
    gamma: float = 0.2,
    gradient: str = "prewitt",
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
    downsample: bool = True,
    return_map: bool = False,
) -> torch.Tensor:
    """Mean Deviation Similarity Index -- a distortion, lower is better.

    ``mdsi(x, x)`` is exactly 0. ``luma``/``crop_border`` follow
    :mod:`frame_analytics.functional`.
    """
    if reduction not in ("mean", "none", "sum"):
        raise ValueError(
            f"reduction must be 'mean', 'none' or 'sum', got {reduction!r}")
    if combination not in ("sum", "mult"):
        raise ValueError(
            f"combination must be 'sum' or 'mult', got {combination!r}")
    if rho <= 0:
        raise ValueError(f"rho must be > 0, got {rho!r}")

    if combination == "sum" and not return_map:
        core = _fused_sum(x, y, data_range, c1, c2, c3, alpha, rho, q, o,
                          gradient, dtype, luma, crop_border, downsample)
        if core is not None:
            per_image = core
        else:
            g, _, _, _ = _compute_gcs(x, y, data_range, c1, c2, c3, alpha,
                                      gradient, dtype, luma, crop_border,
                                      downsample)
            pool = _fn._maybe_compile(_pool_sum, "mdsi:pool")
            per_image = pool(g, float(q), float(rho), float(o)).to(torch.float64)
    elif combination == "sum":
        g, _, _, _ = _compute_gcs(x, y, data_range, c1, c2, c3, alpha,
                                  gradient, dtype, luma, crop_border,
                                  downsample)
        return g
    else:
        if return_map:
            raise ValueError("return_map is only defined for combination='sum'")
        xl, yl, _, _ = _prepare_pair(x, y, data_range, luma, crop_border,
                                     dtype, downsample)
        kernels = _gradient_kernels(gradient, xl.device, xl.dtype)
        gx, gy, gf = _gradients(xl, yl, kernels)
        gs_hat = (_similarity(gx, gy, float(c1))
                  + _similarity(gx, gf, float(c2))
                  - _similarity(gy, gf, float(c2)))
        tail = _fn._maybe_compile(_gcs_tail, "mdsi:tail")
        cs = tail(xl, yl, gs_hat, float(c3), 0.0)
        z = _cmul(_pow_real(gs_hat, float(gamma)), _pow_real(cs, float(beta)))
        z = _cpow_complex(z, float(q))
        per_image = _pool_complex(z.to(torch.float64),
                                  float(rho), float(o)).to(torch.float64)

    if reduction == "none":
        return per_image
    if per_image.shape[0] == 1 and not per_image.requires_grad:
        return per_image.squeeze(0)
    if reduction == "sum":
        return per_image.sum()
    return per_image.mean()


class MDSI(torch.nn.Module):
    """``torch.nn.Module`` wrapper around :func:`mdsi`."""

    def __init__(
        self,
        *,
        data_range: Optional[float] = None,
        reduction: str = "mean",
        c1: float = MDSI_DEFAULTS["c1"],
        c2: float = MDSI_DEFAULTS["c2"],
        c3: float = MDSI_DEFAULTS["c3"],
        alpha: float = MDSI_DEFAULTS["alpha"],
        rho: float = MDSI_DEFAULTS["rho"],
        q: float = MDSI_DEFAULTS["q"],
        o: float = MDSI_DEFAULTS["o"],
        combination: str = "sum",
        beta: float = 0.1,
        gamma: float = 0.2,
        gradient: str = "prewitt",
        downsample: bool = True,
    ) -> None:
        super().__init__()
        self.data_range = data_range
        self.reduction = reduction
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.alpha, self.rho, self.q, self.o = alpha, rho, q, o
        self.combination = combination
        self.beta, self.gamma = beta, gamma
        self.gradient = gradient
        self.downsample = downsample

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return mdsi(
            x, y, data_range=self.data_range, reduction=self.reduction,
            c1=self.c1, c2=self.c2, c3=self.c3, alpha=self.alpha,
            rho=self.rho, q=self.q, o=self.o, combination=self.combination,
            beta=self.beta, gamma=self.gamma, gradient=self.gradient,
            downsample=self.downsample,
        )
