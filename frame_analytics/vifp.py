"""Visual Information Fidelity, pixel domain (VIFp, Sheikh & Bovik 2006).

Forward scoring runs a fused kernel (``csrc/iqa/vifp.cu``, ``vifp.cpp``). The
PyTorch formulation below is the reference it is tested against, the gradient
and float64 path, and the fallback without a compiler. Shared input front end
comes from :mod:`frame_analytics.functional`. ``torch.compile`` uses the
shared eager-fallback wrapper; :func:`set_compile_enabled` is a passthrough to
``functional``.

Pixel-domain port of the LIVE ``vifp_mscale.m``: a 4-scale Gaussian pyramid
stands in for the steerable-pyramid subbands. Exact per-scale windows
(``sigma = N/5``), ``'valid'`` support everywhere -- one window per scale,
shared by the prefilter and the local moments (``N = 2**(S-s) + 1``, i.e.
``17/9/5/3`` for the default 4 scales). Per-position GSM fit (``M = 1``),
mutual informations summed in float64 with a single division.

Higher is better; 1.0 is identical. Supports gradients in either input.
"""

from __future__ import annotations

import types
from typing import Optional

import torch
import torch.nn.functional as F

from . import _iqa_native
from . import functional as _functional
from .functional import (
    _apply_luma,
    _maybe_compile,
    _no_autocast,
    _prep,
    _work_dtype,
)

__all__ = ["vifp", "set_compile_enabled"]


def set_compile_enabled(flag: bool) -> None:
    """Passthrough to :func:`frame_analytics.functional.set_compile_enabled`."""
    _functional.set_compile_enabled(flag)


# --------------------------------------------------------------------------- #
# windows + separable valid filtering (torch-only, no scipy)
# --------------------------------------------------------------------------- #

_win_cache: dict = {}


@torch.inference_mode(False)
def _gaussian_1d(n: int, *, device, dtype: torch.dtype) -> torch.Tensor:
    """1-D Gaussian taps, ``sigma = n/5`` (exact LIVE rule), sum-normalised."""
    key = (n, str(device), str(dtype))
    w = _win_cache.get(key)
    if w is not None:
        return w
    sigma = n / 5.0
    r = (n - 1) / 2.0
    coords = torch.arange(n, dtype=torch.float64) - r
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    w = g.to(device=device, dtype=dtype)
    _win_cache[key] = w
    return w


_taps_cache: dict = {}


def _gaussian_taps(n: int):
    """:func:`_gaussian_1d` taps as Python floats (float64 values)."""
    t = _taps_cache.get(n)
    if t is None:
        t = tuple(float(v) for v in _gaussian_1d(n, device="cpu", dtype=torch.float64))
        _taps_cache[n] = t
    return t


def _filter_nchw(x: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    """Valid separable filter over ``(N, C, H, W)``.

    Shared helper: batch-folded single-plane convolutions (on CUDA, exactly
    the previous local implementation), channels-last depthwise for large
    float32 CPU inputs, where oneDNN's single-plane kernels are slow.
    """
    return _functional._separable_conv(x, win)


def _filter_down2(x: torch.Tensor, win: torch.Tensor) -> torch.Tensor:
    """``_filter_nchw(x, win)[..., ::2, ::2]`` without the discarded 3/4.

    A stride-2 valid convolution yields exactly the even-indexed outputs
    (``floor((H-k)/2) + 1 == ceil((H-k+1)/2)`` rows/cols): the horizontal
    pass strides along W, the vertical pass along H. CPU only: on CUDA,
    cuDNN's strided single-plane kernels were 1.4-2.3x slower than the
    full filter and changed results well beyond float32 rounding (a
    different algorithm class), so CUDA keeps filter-then-subsample.
    """
    if x.is_cuda:
        return _filter_nchw(x, win)[..., ::2, ::2].contiguous()
    n, c, h, w = x.shape
    flat = x.reshape(n * c, 1, h, w)
    with _no_autocast(flat):
        out = F.conv2d(flat, win.view(1, 1, 1, -1), stride=(1, 2))
        out = F.conv2d(out, win.view(1, 1, -1, 1), stride=(2, 1))
    return out.reshape(n, c, out.shape[-2], out.shape[-1])


def _epi_terms(mux, muy, exx, eyy, exy, sn: float, e_abs: float,
               e_rel: float, low: bool):
    """Per-row ``(num, den)`` float64 sums ``(N, C, H)`` from the five
    filtered moment maps (any float dtype; widened to float64 here).

    LIVE threshold sequence against the per-position floor
    ``e_abs + e_rel * E[x^2]``, in float64 (the variances are exact
    differences of the float32 moments, so every mask matches the float64
    formulation bit for bit). ``low`` (float32 work dtype) then evaluates
    the gain / residual-variance algebra and the two ``log2(1 + a)`` terms
    in float32 (``log1p(a) / ln 2``): on GPUs with 1/64-rate FP64 the
    float64 divides and logs were most of the epilogue, and float32 here is
    accurate to the rounding of the float32 moments it starts from
    (measured: same error band against a float64 run). Sums stay float64.

    The reduction stops at rows; the caller finishes it. A whole-image
    reduction leaves Inductor one reduction per image, and once the
    pyramid's second scale turns this region dynamic, the kernel tuned for
    that size runs every scale (measured 1.3 -> 4.7 ms at 1080p). Row sums
    parallelise over rows whatever the size hint.
    """
    mux = mux.to(torch.float64)
    muy = muy.to(torch.float64)
    exx = exx.to(torch.float64)
    sxx = exx - mux * mux
    syy = eyy.to(torch.float64) - muy * muy
    sxy = exy.to(torch.float64) - mux * muy

    e_map = e_abs + e_rel * exx
    mask_x = sxx < e_map
    mask_y = syy < e_map
    if low:
        # The masks above are the float64 ones; the rest is float32.
        sxx, syy, sxy, e_map = (sxx.to(torch.float32), syy.to(torch.float32),
                                sxy.to(torch.float32), e_map.to(torch.float32))
    zero = torch.zeros((), dtype=sxx.dtype, device=mux.device)
    g = sxy / (sxx + e_map)
    sv = syy - g * sxy
    g = torch.where(mask_x, zero, g)
    sv = torch.where(mask_x, syy, sv)
    sxx = torch.where(mask_x, zero, sxx)
    g = torch.where(mask_y, zero, g)
    sv = torch.where(mask_y, zero, sv)
    neg = g < 0
    g = torch.where(neg, zero, g)
    sv = torch.where(neg, syy, sv)
    sv = sv.clamp_min(e_map)

    a_num = g * g * sxx / (sv + sn)
    a_den = sxx / sn
    if low:
        inv_ln2 = 1.4426950408889634
        num_t = torch.log1p(a_num) * inv_ln2
        den_t = torch.log1p(a_den) * inv_ln2
    else:
        num_t = torch.log2(1.0 + a_num)
        den_t = torch.log2(1.0 + a_den)
    return (num_t.sum(dim=-1, dtype=torch.float64),
            den_t.sum(dim=-1, dtype=torch.float64))


def _epi_chunk(chunk: torch.Tensor, sn: float, e_abs: float, e_rel: float,
               low: bool = False):
    """:func:`_epi_terms` over ``(N, 5, C, H, W)`` stacked moments."""
    return _epi_terms(chunk[:, 0], chunk[:, 1], chunk[:, 2], chunk[:, 3],
                      chunk[:, 4], sn, e_abs, e_rel, low)


def _stencil(t: torch.Tensor, taps, dim: int, n_out: int, step: int = 1):
    """``sum_i taps[i] * t.narrow(dim, i, ...)[::step]``, valid support.

    Only for compiled regions: Inductor turns the shifted slices into one
    stencil loop (and fuses it with its producer and consumers); run eagerly
    it would be one kernel per tap.
    """
    acc = None
    span = (n_out - 1) * step + 1
    for i, w in enumerate(taps):
        sl = t.narrow(dim, i, span)
        if step > 1:
            sl = sl[:, :, ::step] if dim == 2 else sl[..., ::step]
        term = sl * w
        acc = term if acc is None else acc + term
    return acc


def _moments(rx: torch.Tensor, ry: torch.Tensor, win: torch.Tensor, taps):
    """The five filtered local moments of one scale, ``(N, 5, C, H', W')``:
    ``E[x], E[y], E[x^2], E[y^2], E[xy]`` over the valid window.

    Compiled, they are separable stencils straight from ``rx``/``ry`` (the
    products are formed on the fly): no packed ``(N, 5C, H, W)`` input
    planes and no convolution kernels. Eager (compile off or failed), the
    original batch-folded convolution path. The epilogue stays a separate
    compiled region: fused into one kernel with the vertical stencil, the
    float64 epilogue's register pressure made it ~20x slower.
    """
    if torch.compiler.is_compiling():
        k = len(taps)
        ho, wo = rx.shape[-2] - k + 1, rx.shape[-1] - k + 1
        planes = (rx, ry, rx * rx, ry * ry, rx * ry)
        return torch.stack([_stencil(_stencil(p, taps, 3, wo), taps, 2, ho)
                            for p in planes], dim=1)
    nn, cc, hh, ww = rx.shape
    if torch.is_grad_enabled() and (rx.requires_grad or ry.requires_grad):
        pb = torch.cat([rx, ry, rx * rx, ry * ry, rx * ry], dim=1)
    else:
        pb = torch.empty(nn, 5 * cc, hh, ww, dtype=rx.dtype, device=rx.device)
        b0, b1, b2, b3, b4 = pb.split(cc, dim=1)
        b0.copy_(rx)
        b1.copy_(ry)
        torch.mul(rx, rx, out=b2)
        torch.mul(ry, ry, out=b3)
        torch.mul(rx, ry, out=b4)
        del b0, b1, b2, b3, b4
    # (N, 5*C, H, W) -> (N, 5, C, H, W): a view, so backward is one
    # plain gradient for the filtered planes (per-channel slices would each
    # scatter into a full-size zero buffer).
    return _filter_nchw(pb, win).unflatten(1, (5, cc))


def _down_pair(rx: torch.Tensor, ry: torch.Tensor, win: torch.Tensor, taps):
    """``(_filter_down2(rx, win), _filter_down2(ry, win))``; compiled, as
    stride-2 stencils (only the kept outputs are computed)."""
    if torch.compiler.is_compiling():
        k = len(taps)
        ho = (rx.shape[-2] - k) // 2 + 1
        wo = (rx.shape[-1] - k) // 2 + 1
        out = []
        for t in (rx, ry):
            h = _stencil(t, taps, 3, wo, 2)
            out.append(_stencil(h, taps, 2, ho, 2))
        return out[0], out[1]
    return _filter_down2(rx, win), _filter_down2(ry, win)


_variants: dict = {}


def _variant(fn, n_taps: int, t: torch.Tensor, grad: bool):
    """A compiled copy of ``fn`` for this (taps, grad mode, dtype, device).

    Dynamo keys its cache and its recompile limit (8) on the code object;
    one shared function would see four tap counts x train/eval x dtypes x
    devices and fall back to eager. Each copy sees one shape per input
    resolution.
    """
    key = (fn.__name__, n_taps, grad, t.dtype, t.device.type)
    c = _variants.get(key)
    if c is None:
        name = f"{fn.__name__}_k{n_taps}_{'g' if grad else 'i'}_{str(t.dtype)[6:]}_{t.device.type}"
        code = fn.__code__.replace(co_name=name)
        if hasattr(code, "co_qualname"):
            code = code.replace(co_qualname=name)
        clone = types.FunctionType(code, fn.__globals__, name, fn.__defaults__,
                                   fn.__closure__)
        # dynamic=False: one static graph per input resolution. A dynamic
        # graph (what a second resolution would otherwise turn this into)
        # measured 1.8x slower on the 4x1080p backward. Past Dynamo's
        # recompile limit (8 resolutions per copy) the region runs eagerly,
        # i.e. the original convolution path.
        c = _maybe_compile(clone, "vifp:" + name, dynamic=False)
        _variants[key] = c
    return c


def _min_side(num_scales: int) -> int:
    """Shortest side surviving valid-blur + decimation with a 1-px tail."""
    h = 3
    for s in range(num_scales - 1, 0, -1):
        h = 2 * h - 1 + (1 << (num_scales - s))
    return h


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/vifp.cu, csrc/iqa/vifp.cpp
# --------------------------------------------------------------------------- #

_NATIVE_MAX_SCALES = 4


def _mean(v: torch.Tensor) -> torch.Tensor:
    """``v.mean()``; for a single image that is a view, not a kernel."""
    return v.mean() if v.shape[0] > 1 else v[0]


def _native(x4, y4, sn, e_abs, e_rel, L, num_scales):
    """Per-image VIFp, ``(N,)`` float64."""
    x4, y4, code, shape, strides = _iqa_native.pair(x4, y4)
    out = torch.empty(shape[0], dtype=torch.float64, device=x4.device)
    run = _iqa_native.call_ws if x4.is_cuda else _iqa_native.call
    run(x4, "vifp", "ppi iiii lll dddd i p", x4, y4, code, *shape, *strides,
        sn, e_abs, e_rel, L, num_scales, out)
    return out


# --------------------------------------------------------------------------- #
# VIFp
# --------------------------------------------------------------------------- #

def vifp(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    sigma_n_sq: float = 2.0,
    num_scales: int = 4,
    reduction: str = "mean",
    dtype: Optional[torch.dtype] = None,
    eps: float = 1e-10,
    luma=None,
    crop_border: int = 0,
) -> torch.Tensor:
    """Visual Information Fidelity, pixel domain (Sheikh & Bovik, TIP 2006)."""
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if not isinstance(num_scales, int) or num_scales < 1:
        raise ValueError(f"num_scales must be a positive int, got {num_scales!r}")
    if not sigma_n_sq > 0:
        raise ValueError(f"sigma_n_sq must be > 0, got {sigma_n_sq!r}")
    if not eps > 0:
        raise ValueError(f"eps must be > 0, got {eps!r}")

    x4, y4, L, mode = _prep(x, y, luma, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    need = _min_side(num_scales)
    if min(x4.shape[-2], x4.shape[-1]) < need:
        raise ValueError(
            f"image {tuple(x4.shape[-2:])} too small for {num_scales} scales; "
            f"needs at least {need} px on the short side"
        )

    wdt = _work_dtype(x4, dtype)
    x4, y4 = _apply_luma(x4, y4, mode, L, wdt)

    unit = (L / 255.0) ** 2
    sn = float(sigma_n_sq) * unit
    e = float(eps) * unit
    if wdt is torch.float64:
        rel = 1e-12
    elif wdt is torch.float32:
        rel = 1e-5
    else:
        rel = 1e-2

    if num_scales <= _NATIVE_MAX_SCALES and _iqa_native.usable(x4, y4, wdt):
        try:
            out = _native(x4, y4, sn, e, rel, L, num_scales)
            return out if reduction == "none" else _mean(out)
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("VIFp", exc)

    rx, ry = x4.to(wdt), y4.to(wdt)
    dev = rx.device

    wins = [_gaussian_1d((1 << (num_scales - s)) + 1, device=dev, dtype=wdt)
            for s in range(num_scales)]
    taps = [_gaussian_taps((1 << (num_scales - s)) + 1) for s in range(num_scales)]
    low = wdt is torch.float32
    grad = torch.is_grad_enabled() and (rx.requires_grad or ry.requires_grad)

    epi = _maybe_compile(_epi_chunk, "vifp:epi")

    n = rx.shape[0]
    num = torch.zeros(n, dtype=torch.float64, device=dev)
    den = torch.zeros(n, dtype=torch.float64, device=dev)
    terms = 0

    for s in range(num_scales):
        if s:
            rx, ry = _variant(_down_pair, len(taps[s]), rx, grad)(
                rx, ry, wins[s], taps[s])
            if min(rx.shape[-2], rx.shape[-1]) < 3:
                raise ValueError(
                    f"pyramid collapsed at scale {s}: shape {tuple(rx.shape[-2:])}"
                )
        nn, cc, hh, ww = rx.shape
        k = len(taps[s])
        terms += cc * (hh - k + 1) * (ww - k + 1)
        filt = _variant(_moments, k, rx, grad)(rx, ry, wins[s], taps[s])
        nsc, dsc = epi(filt, sn, e, rel, low)
        del filt
        num = num + nsc.sum(dim=(1, 2))
        den = den + dsc.sum(dim=(1, 2))

    tiny = 1e-12 * max(terms, 1)
    mx = x4.to(torch.float64).mean(dim=(1, 2, 3))
    my = y4.to(torch.float64).mean(dim=(1, 2, 3))
    dc_same = (mx - my).abs() <= 1e-6 * L
    one = torch.ones((), dtype=torch.float64, device=dev)
    zero = torch.zeros((), dtype=torch.float64, device=dev)
    safe = den > tiny
    out = torch.where(safe, num / den.clamp_min(tiny),
                      torch.where(dc_same & (num <= tiny), one, zero))
    # Keep this test on-device so it is legal inside CUDA graph capture.
    # The where also retains a zero gradient for identical image pairs.
    identical = (x4 == y4).flatten(start_dim=1).all(dim=1)
    out = torch.where(identical, torch.ones_like(out), out)
    return out if reduction == "none" else out.mean()


if __name__ == "__main__":
    import math as _math

    torch.manual_seed(0)
    H = W = 128
    x = torch.rand(2, 3, H, W, dtype=torch.float64) * 255.0
    sv = vifp(x, x).item()
    print(f"vifp(x, x) = {sv:.12f}")
    assert abs(sv - 1.0) < 1e-6, sv
    y = x[:1]
    b = F.pad(y, (4, 4, 4, 4), mode="replicate")
    print("vifp self-test: OK")
