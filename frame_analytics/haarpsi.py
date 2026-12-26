"""HaarPSI (Reisenhofer et al. 2018).

Built on :mod:`frame_analytics.functional` helpers. Preserved spec points
from ``proposals/haarpsi.py``: NTSC RGB->YIQ, 2x2 box-mean subsample,
``2^-j`` box-difference taps (2 orientations x 3 scales; scale 3
weight-only), ``S(a,b,C)`` with ``C=30``, ``(S_I+S_Q)/2`` chroma term, and
the logistic ``l_a`` / inverse-logit-squared pooling with ``alpha=4.2``
and float64 accumulation.

Scoring without a gradient in float32 runs the native kernels of
``csrc/iqa/haarpsi.{cu,cpp}``. The PyTorch code is their reference and serves
gradients, float64, ``alpha > 24`` and machines without a compiler.
"""

from __future__ import annotations

import ctypes
import types
from typing import Optional

import torch
import torch.nn.functional as F

from . import _iqa_native
from . import functional as _fn
from ._metric_utils import depthwise_conv, plane_conv

__all__ = ["haarpsi"]

_REF_C = 30.0
_REF_ALPHA = 4.2
_MIN_SIDE_SUB = 16
_MIN_SIDE_FULL = 8

_YIQ = ((0.299, 0.587, 0.114),
        (0.596, -0.274, -0.322),
        (0.211, -0.523, 0.312))


def _to_yiq(house: torch.Tensor):
    r, g, b = house[:, 0:1], house[:, 1:2], house[:, 2:3]
    m = _YIQ
    y = m[0][0] * r + m[0][1] * g + m[0][2] * b
    i = m[1][0] * r + m[1][1] * g + m[1][2] * b
    q = m[2][0] * r + m[2][1] * g + m[2][2] * b
    return y, i, q


_bank_cache: dict = {}


@torch.inference_mode(False)
def _box_bank(planes: int, device, dtype) -> torch.Tensor:
    key = ("box", planes, str(device), dtype)
    k = _bank_cache.get(key)
    if k is None:
        k = torch.full((planes, 1, 2, 2), 0.25, device=device, dtype=dtype)
        _bank_cache[key] = k
    return k


@torch.inference_mode(False)
def _box_same(device, dtype) -> torch.Tensor:
    key = ("boxsame", str(device), dtype)
    k = _bank_cache.get(key)
    if k is None:
        k = torch.full((1, 1, 2, 2), 0.25, device=device, dtype=dtype)
        _bank_cache[key] = k
    return k


@torch.inference_mode(False)
def _haar_row_bank(scale: int, device, dtype) -> torch.Tensor:
    key = ("hrow", scale, str(device), dtype)
    k = _bank_cache.get(key)
    if k is None:
        s = 2 ** scale
        diff = torch.cat([-torch.ones(s // 2), torch.ones(s // 2)]) * 2.0 ** (-scale)
        ones = torch.ones(s)
        k = torch.stack([ones, diff]).view(2, 1, 1, s).to(device=device, dtype=dtype)
        _bank_cache[key] = k
    return k


@torch.inference_mode(False)
def _haar_col_bank(scale: int, device, dtype) -> torch.Tensor:
    key = ("hcol", scale, str(device), dtype)
    k = _bank_cache.get(key)
    if k is None:
        s = 2 ** scale
        diff = torch.cat([-torch.ones(s // 2), torch.ones(s // 2)]) * 2.0 ** (-scale)
        ones = torch.ones(s)
        k = torch.stack([diff, ones]).view(2, 1, s, 1).to(device=device, dtype=dtype)
        _bank_cache[key] = k
    return k


def _haar_stencil(y: torch.Tensor, scale: int):
    """:func:`_conv_haar_scale` as shifted-slice sums (compiled regions only).

    Same zero padding and crop: ``out[j] = sum_t k[t] * y[j + 1 + t - s/2]``
    along each axis; the taps are 1 and +-2^-scale (exact products)."""
    s = 1 << scale
    half = s // 2
    wgt = 2.0 ** (-scale)
    H, W = y.shape[-2], y.shape[-1]
    yp = F.pad(y, (half, half, 0, 0))
    ro = rd = None
    for t in range(s):
        sl = yp[..., 1 + t:1 + t + W]
        d = sl * (-wgt if t < half else wgt)
        ro = sl if ro is None else ro + sl
        rd = d if rd is None else rd + d
    rop = F.pad(ro, (0, 0, half, half))
    rdp = F.pad(rd, (0, 0, half, half))
    h = v = None
    for t in range(s):
        hd = rop[..., 1 + t:1 + t + H, :] * (-wgt if t < half else wgt)
        vs = rdp[..., 1 + t:1 + t + H, :]
        h = hd if h is None else h + hd
        v = vs if v is None else v + vs
    return h, v


def _box_same_stencil(t: torch.Tensor) -> torch.Tensor:
    """:func:`_conv_box_same` as shifted-slice sums (compiled regions only)."""
    H, W = t.shape[-2], t.shape[-1]
    tp = F.pad(t, (0, 1, 0, 1))
    acc = None
    for a in range(2):
        for b in range(2):
            term = tp[..., a:a + H, b:b + W] * 0.25
            acc = term if acc is None else acc + term
    return acc


def _haar_core(house: torch.Tensor, n: int, rgb: bool, C: float,
               alpha: float, eager_epi: bool):
    """Everything after the input front end: YIQ, the three Haar scales, the
    chroma box filter and the pooled epilogue -> per-image scores.

    Run as one compiled region (shifted-slice stencils for the filters,
    fused with the epilogue and, in training, one generated backward instead
    of ~150 slice / zero-fill / accumulate kernels). Eager (compile off or
    failed): the original convolutions and the separately compiled epilogue.
    """
    compiling = torch.compiler.is_compiling()
    if rgb:
        Y, I, Q = _to_yiq(house)
    else:
        Y, I, Q = house, None, None
    if compiling:
        (h1, v1), (h2, v2), (h3, v3) = (_haar_stencil(Y, 1), _haar_stencil(Y, 2),
                                        _haar_stencil(Y, 3))
    else:
        (h1, v1), (h2, v2), (h3, v3) = (_conv_haar_scale(Y, 1), _conv_haar_scale(Y, 2),
                                        _conv_haar_scale(Y, 3))
    h1x, v1x, h2x, v2x, h3x, v3x = h1[:n], v1[:n], h2[:n], v2[:n], h3[:n], v3[:n]
    h1y, v1y, h2y, v2y, h3y, v3y = h1[n:], v1[n:], h2[n:], v2[n:], h3[n:], v3[n:]
    if rgb:
        iq = torch.cat([I, Q], dim=0)
        chroma = _box_same_stencil(iq) if compiling else _conv_box_same(iq)
        ix, iy, qx, qy = (chroma[0:n], chroma[n:2 * n],
                          chroma[2 * n:3 * n], chroma[3 * n:4 * n])
        epi = (_epilogue_rgb if compiling or not eager_epi
               else _fn._maybe_compile(_epilogue_rgb, "haarpsi:epi:rgb"))
        return epi(h1x, h1y, h2x, h2y, h3x, h3y, v1x, v1y, v2x, v2y, v3x, v3y,
                   ix, iy, qx, qy, C, alpha)
    epi = (_epilogue_gray if compiling or not eager_epi
           else _fn._maybe_compile(_epilogue_gray, "haarpsi:epi:gray"))
    return epi(h1x, h1y, h2x, h2y, h3x, h3y, v1x, v1y, v2x, v2y, v3x, v3y,
               C, alpha)


_core_variants: dict = {}


def _core_variant(t: torch.Tensor, rgb: bool):
    """A compiled copy of :func:`_haar_core` per (grad mode, colour, dtype,
    device): Dynamo keys its cache and recompile limit on the code object."""
    grad = torch.is_grad_enabled() and t.requires_grad
    key = (grad, rgb, t.dtype, t.device.type)
    c = _core_variants.get(key)
    if c is None:
        fn = _haar_core
        name = (f"_haar_core_{'g' if grad else 'i'}_{'rgb' if rgb else 'y'}_"
                f"{str(t.dtype)[6:]}_{t.device.type}")
        code = fn.__code__.replace(co_name=name)
        if hasattr(code, "co_qualname"):
            code = code.replace(co_qualname=name)
        clone = types.FunctionType(code, fn.__globals__, name, fn.__defaults__,
                                   fn.__closure__)
        c = _fn._maybe_compile(clone, "haarpsi:" + name)
        _core_variants[key] = c
    return c


def _conv_haar_scale(y: torch.Tensor, scale: int):
    s = 2 ** scale
    # plane_conv / depthwise_conv: same convolutions, with a faster backward
    # on CPU (oneDNN's ran ~2x its forward). CUDA keeps plain cuDNN: these
    # power-of-two taps are exact, and the native depthwise path measured
    # 3-10% slower here.
    with _fn._no_autocast(y):
        rows = plane_conv(y, _haar_row_bank(scale, y.device, y.dtype),
                          padding=(0, s // 2), cuda_depthwise=False)[..., 1:]
        both = depthwise_conv(rows, _haar_col_bank(scale, y.device, y.dtype),
                              padding=(s // 2, 0))[..., 1:, :]
    return both[:, 0:1], both[:, 1:2]


def _conv_box_same(t: torch.Tensor) -> torch.Tensor:
    with _fn._no_autocast(t):
        return plane_conv(t, _box_same(t.device, t.dtype), padding=1,
                          cuda_depthwise=False)[..., 1:, 1:]


def _subsample(t: torch.Tensor) -> torch.Tensor:
    if t.shape[-2] % 2 == 0 and t.shape[-1] % 2 == 0:
        return F.avg_pool2d(t, 2)
    p = F.pad(t, (0, 1, 0, 1))
    with _fn._no_autocast(p):
        return F.conv2d(p, _box_bank(t.shape[1], t.device, t.dtype),
                        stride=2, groups=t.shape[1])


def _sim(a: torch.Tensor, b: torch.Tensor, C: float) -> torch.Tensor:
    return (2.0 * a * b + C) / (a * a + b * b + C)


def _epilogue_gray(h1x, h1y, h2x, h2y, h3x, h3y,
                   v1x, v1y, v2x, v2y, v3x, v3y,
                   C: float, alpha: float) -> torch.Tensor:
    lsh = (_sim(h1x.abs(), h1y.abs(), C) + _sim(h2x.abs(), h2y.abs(), C)) / 2
    lsv = (_sim(v1x.abs(), v1y.abs(), C) + _sim(v2x.abs(), v2y.abs(), C)) / 2
    wh = torch.maximum(h3x.abs(), h3y.abs())
    wv = torch.maximum(v3x.abs(), v3y.abs())
    sh, sv = torch.sigmoid(alpha * lsh), torch.sigmoid(alpha * lsv)
    num = ((sh * wh).sum(dim=(1, 2, 3), dtype=torch.float64)
           + (sv * wv).sum(dim=(1, 2, 3), dtype=torch.float64))
    den = ((wh + wv).sum(dim=(1, 2, 3), dtype=torch.float64))
    fb = torch.cat([sh, sv], dim=1).mean(dim=(1, 2, 3),
                                         dtype=torch.float64)
    m = torch.where(den > 0, num / den.clamp_min(1e-300), fb)
    return ((torch.log(m / (1.0 - m)) / alpha) ** 2).clamp(0.0, 1.0)


def _epilogue_rgb(h1x, h1y, h2x, h2y, h3x, h3y,
                  v1x, v1y, v2x, v2y, v3x, v3y,
                  ix, iy, qx, qy, C: float, alpha: float) -> torch.Tensor:
    lsh = (_sim(h1x.abs(), h1y.abs(), C) + _sim(h2x.abs(), h2y.abs(), C)) / 2
    lsv = (_sim(v1x.abs(), v1y.abs(), C) + _sim(v2x.abs(), v2y.abs(), C)) / 2
    wh = torch.maximum(h3x.abs(), h3y.abs())
    wv = torch.maximum(v3x.abs(), v3y.abs())
    lsc = (_sim(ix.abs(), iy.abs(), C) + _sim(qx.abs(), qy.abs(), C)) / 2
    wc = (wh + wv) / 2
    sh = torch.sigmoid(alpha * lsh)
    sv = torch.sigmoid(alpha * lsv)
    sc = torch.sigmoid(alpha * lsc)
    num = ((sh * wh).sum(dim=(1, 2, 3), dtype=torch.float64)
           + (sv * wv).sum(dim=(1, 2, 3), dtype=torch.float64)
           + (sc * wc).sum(dim=(1, 2, 3), dtype=torch.float64))
    den = (wh + wv + wc).sum(dim=(1, 2, 3), dtype=torch.float64)
    fb = torch.cat([sh, sv, sc], dim=1).mean(dim=(1, 2, 3),
                                             dtype=torch.float64)
    m = torch.where(den > 0, num / den.clamp_min(1e-300), fb)
    return ((torch.log(m / (1.0 - m)) / alpha) ** 2).clamp(0.0, 1.0)


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/haarpsi.cu, csrc/iqa/haarpsi.cpp
# --------------------------------------------------------------------------- #

# In float32 the logistic is a constant 1 from alpha = 17 on.
_NATIVE_MAX_ALPHA = 24.0


class _Args(ctypes.Structure):
    """``FaHaarpsiArgs`` of csrc/iqa/gradient_args.h."""
    _fields_ = ([(f, ctypes.c_int64) for f in ("sn", "sc", "sh")]
                + [(f, ctypes.c_double) for f in ("scale", "C", "alpha")]
                + [(f, ctypes.c_int32) for f in ("dtype", "n", "c", "h", "w", "subsample")])


_plans: dict = {}        # (device type, shape, options) -> (_Args, address, scratch bytes)


def _native(x4, y4, scale: float, C: float, alpha: float, subsample: bool):
    """Per-image HaarPSI, ``(N,)`` float64."""
    x4, y4, code, shape, strides = _iqa_native.pair(x4, y4)
    cuda = x4.is_cuda
    key = (cuda, code, shape, strides, scale, C, alpha, subsample)
    plan = _plans.get(key)
    if plan is None:
        args = _Args(*strides, scale, C, alpha, code, *shape, subsample)
        size = ctypes.c_int64(0)
        if cuda:
            _iqa_native.call(x4, "haarpsi", "pppppp", None, None, ctypes.addressof(args), None,
                             None, ctypes.addressof(size))
        if len(_plans) >= 1024:
            _plans.clear()
        plan = _plans[key] = (args, ctypes.addressof(args), size.value)
    out = x4.new_empty(shape[0], dtype=torch.float64)
    if cuda:
        _iqa_native.call(x4, "haarpsi", "pppppp", x4, y4, plan[1], out,
                         x4.new_empty(plan[2], dtype=torch.uint8), None)
    else:
        _iqa_native.call(x4, "haarpsi", "pppp", x4, y4, plan[1], out)
    return out


def haarpsi(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    subsample: bool = True,
    C: float = _REF_C,
    alpha: float = _REF_ALPHA,
    reduction: str = "mean",
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
) -> torch.Tensor:
    """Haar wavelet-based perceptual similarity index (higher is better).

    ``luma``/``crop_border`` follow :mod:`frame_analytics.functional`:
    the crop is applied first; ``luma`` projects 3-channel input to luma
    (forcing the grayscale path) instead of the YIQ colour path.
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if not float(alpha) > 0:
        raise ValueError(f"alpha must be > 0, got {alpha}")
    if not float(C) > 0:
        raise ValueError(f"C must be > 0, got {C}")

    x4, y4, L, _ = _fn._prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {L}")
    if x4.shape[1] not in (1, 3):
        raise ValueError(f"expected 1 or 3 channels, got {x4.shape[1]}")
    wdt = _fn._work_dtype(x4, dtype)
    if luma not in (None, False) and x4.shape[1] == 3:
        x4, y4 = _fn._apply_luma(x4, y4, _fn._resolve_luma(luma), L, wdt)
    c = x4.shape[1]
    h0, w0 = x4.shape[-2], x4.shape[-1]
    floor = _MIN_SIDE_SUB if subsample else _MIN_SIDE_FULL
    if min(h0, w0) < floor:
        raise ValueError(
            f"image {(h0, w0)} is smaller than the HaarPSI floor {floor}x{floor} "
            f"(subsample={subsample})")
    rgb = c == 3

    if float(alpha) <= _NATIVE_MAX_ALPHA and _iqa_native.usable(x4, y4, wdt):
        try:
            per_image = _native(x4, y4, 255.0 / L, float(C), float(alpha), bool(subsample))
            if reduction == "none":
                return per_image
            return per_image.squeeze(0) if per_image.shape[0] == 1 else per_image.mean()
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("HaarPSI", exc)

    with _fn._no_autocast(x4):
        house = torch.cat([x4, y4], dim=0).to(wdt) * (255.0 / L)
        if subsample:
            house = _subsample(house)
        n = house.shape[0] // 2
        core = _core_variant(house, rgb)
        per_image = core(house, n, rgb, float(C), float(alpha), True)

    return per_image if reduction == "none" else per_image.mean()
