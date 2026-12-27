"""Butteraugli -- libjxl's perceptual distance.

Lower is better.  0 is a pixel-identical pair, 1.0 is about the threshold of a
just noticeable difference at the viewing conditions it was tuned for, and it
grows without bound.  It is the quantity ``cjxl --distance`` is specified in.

What it actually is
-------------------
Each image goes through an opsin model (cone mixing, then a gain set by the
*blurred* neighbourhood, which is what adaptation does) into an opponent X/Y/B
space, and is then split into four frequency bands:

=====  ==========================  ===========================================
band   what it is                  how the two images are compared
=====  ==========================  ===========================================
LF     blur, sigma 7.16            squared difference
MF     blur, sigma 3.22 of rest    squared difference + sparse Malta filter
HF     blur, sigma 1.56 of rest    asymmetric squared difference + sparse Malta
UHF    the remainder               dense Malta filter
=====  ==========================  ===========================================

The *Malta* filter sums the difference along 16 line orientations and squares
each sum, so an error that lines up into an edge costs far more than the same
energy scattered as noise.  The bands are weighted by a masking term from the
original's local activity, summed, and square-rooted into a difference map.
The whole thing runs at full and half resolution and the maps are mixed.

The two numbers
---------------
``butteraugli_main`` prints both and people quote both, so be explicit:

* ``pnorm=None`` (default): the **maximum** of the map, libjxl's "distance".
* ``pnorm=3``: libjxl's "3-norm", which is the mean of the 3-, 6- and 12-norms
  of the map and not a plain 3-norm.  Far less at the mercy of one bad pixel,
  and the usable one as a loss.

Conventions this follows exactly
--------------------------------
* Input is sRGB-encoded RGB, decoded with the exact piecewise curve;
  ``linear=True`` takes linear light instead.  ``intensity_target`` is the
  luminance of 1.0 in nits, 80 by default as in ``butteraugli_main``.
* The order of the arguments matters: the masking comes from the original
  alone, and adding detail is not penalised like removing it.
* Border handling differs per blur, as upstream: the 5-tap one mirrors, the
  others truncate the kernel at the edge and renormalise.
* Images under 8 pixels a side are edge-extended to 8, scored, and cropped.

Ported from ``lib/jxl/butteraugli/butteraugli.cc`` (libjxl, BSD-3-Clause,
``weights/LICENSE.libjxl``).  The one arithmetic difference is ``log`` where
the C++ uses a rational approximation of it.

Forward float32 scoring runs in ``csrc/iqa/butteraugli.{cu,cpp}``; the PyTorch
formulation below serves gradients, float64 and machines without a compiler.
"""

from __future__ import annotations

import math
import types
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from . import _iqa_native
from ._metric_utils import _no_autocast, per_image_pair
from .functional import (_maybe_compile, _prep, _safe_positive_power,
                         _safe_sqrt, _separable_conv, _work_dtype)
from .ssimulacra2 import (_blur_h, _blur_v, _downsample2, _linear_lut,
                          _linearize_pair)

__all__ = ["butteraugli"]

# OpsinAbsorbance()
_MIX = ((0.29956550340058319, 0.63373087833825936, 0.077705617820981968),
        (0.22158691104574774, 0.69391388044116142, 0.0987313588422),
        (0.02, 0.02, 0.20480129041026129))
_BIAS = (1.7557483643287353, 1.7557483643287353, 12.226454707163354)

_SIGMA_OPSIN = 1.2
_SIGMA_LF = 7.15593339443
_SIGMA_HF = 3.22489901262
_SIGMA_UHF = 1.56416327805
_SIGMA_MASK = 2.7

# wmul[]: HF x/y (asymmetric), MF x/y/b, LF x/y/b
_W_HF = (400.0, 1.50815703118)
_W_MF = (2150.0, 10.6195433239, 16.2176043152)
_W_LF = (29.2353797994, 0.844626970982, 0.703646627719)

# (weight, norm1) of the Malta filters
_MALTA_UHF_X, _MALTA_UHF_Y = (173.5, 5.0), (1.10039032555, 71.7800275169)
_MALTA_HF_X, _MALTA_HF_Y = (6923.99476109, 8051.15833247), (18.7237414387, 4498534.45232)
_MALTA_MF_X, _MALTA_MF_Y = (8246.75321353, 1009002.70582), (37.0819870399, 130262059.556)

_GLOBAL_SCALE = 1.0 / (17.83 * 0.79079917404)


def _half_lines(dense: bool):
    """The 16 Malta orientations as the taps *after* the centre.

    Every line is point-symmetric about the pixel, so half of it says it all.
    ``dense`` is ``MaltaUnit(MaltaTag)`` (every pixel along the line), else
    ``MaltaTagLF`` (every other one).
    """
    if dense:
        a = [((0, 1), (0, 2), (0, 3), (0, 4)), ((1, 0), (2, 0), (3, 0), (4, 0)),
             ((1, 1), (2, 2), (3, 3)), ((1, -1), (2, -2), (3, -3)),
             ((1, 0), (2, -1), (3, -1), (4, -1)), ((1, 0), (2, 1), (3, 1), (4, 1)),
             ((0, 1), (1, 2), (1, 3), (1, 4)), ((0, 1), (-1, 2), (-1, 3), (-1, 4)),
             ((1, 1), (2, 1), (3, 2)), ((1, -1), (2, -1), (3, -2)),
             ((1, 1), (1, 2), (2, 3)), ((1, -1), (1, -2), (2, -3))]
        # upstream lists these four orientations twice
        return tuple(a), (1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 1, 1)
    return (((0, 2), (0, 4)), ((2, 0), (4, 0)), ((2, 2), (3, 3)), ((2, -2), (3, -3)),
            ((2, -1), (4, -1)), ((2, 1), (4, 1)), ((1, 2), (1, 4)), ((-1, 2), (-1, 4)),
            ((2, 1), (3, 2)), ((2, -1), (3, -2)), ((1, 2), (2, 3)), ((1, -2), (2, -3)),
            ((-1, 2), (-2, 4)), ((1, 2), (2, 4)), ((2, 1), (4, 2)), ((2, -1), (4, -2))
            ), (1,) * 16


_DENSE, _DENSE_MUL = _half_lines(True)
_SPARSE, _SPARSE_MUL = _half_lines(False)


# --------------------------------------------------------------------------- #
# cached constants
# --------------------------------------------------------------------------- #


def _taps(sigma: float) -> Tuple[float, ...]:
    """``ComputeKernel``, normalised: a Gaussian cut at ``int(2.25*sigma)``."""
    r = max(1, int(2.25 * sigma))
    k = [math.exp(-i * i / (2.0 * sigma * sigma)) for i in range(-r, r + 1)]
    s = math.fsum(k)
    return tuple(v / s for v in k)


#: Python floats, so that a compiled region bakes them in as literals.
_TAPS = {s: _taps(s) for s in (_SIGMA_OPSIN, _SIGMA_LF, _SIGMA_HF, _SIGMA_UHF,
                               _SIGMA_MASK)}

_const_cache: dict = {}


def _cached(key, build):
    t = _const_cache.get(key)
    if t is None:
        with torch.inference_mode(False):   # must stay usable under autograd
            t = build()
        _const_cache[key] = t
    return t


def _window(sigma: float, device, dtype) -> torch.Tensor:
    return _cached(("win", sigma, device, dtype), lambda: torch.tensor(
        _TAPS[sigma], dtype=torch.float64).to(device=device, dtype=dtype))


def _edge_gain(sigma: float, n: int, device, dtype) -> torch.Tensor:
    """``(n,)``: one over the kernel mass that falls inside the image."""
    def build():
        k = torch.tensor(_TAPS[sigma], dtype=torch.float64)
        ones = torch.ones(1, 1, n, dtype=torch.float64)
        m = F.conv1d(ones, k.view(1, 1, -1), padding=k.numel() // 2)
        return m.reciprocal().view(n).to(device=device, dtype=dtype)
    return _cached(("gain", sigma, n, device, dtype), build)


def _gains(h: int, w: int, device, dtype) -> tuple:
    return tuple((_edge_gain(s, w, device, dtype),
                  _edge_gain(s, h, device, dtype).view(h, 1))
                 for s in (_SIGMA_LF, _SIGMA_HF, _SIGMA_UHF, _SIGMA_MASK))


def _columns(device, dtype) -> tuple:
    """Opsin matrix columns and biases, ``(1,3,1,1)`` each (see
    :func:`frame_analytics.ssimulacra2._opsin_cols` for why columns)."""
    def build():
        rows = [[_MIX[j][i] for j in range(3)] for i in range(3)] + [list(_BIAS)]
        return tuple(torch.tensor(r, dtype=torch.float64).view(1, 3, 1, 1)
                     .to(device=device, dtype=dtype) for r in rows)
    return _cached(("mix", device, dtype), build)


def _malta_bank(dense: bool, device, dtype) -> torch.Tensor:
    """The lines as ``(L, 1, 9, 9)`` filters, for the uncompiled path."""
    def build():
        lines, mul = (_DENSE, _DENSE_MUL) if dense else (_SPARSE, _SPARSE_MUL)
        k = torch.zeros(len(lines), 1, 9, 9, dtype=torch.float64)
        for i, line in enumerate(lines):
            g = math.sqrt(mul[i])
            k[i, 0, 4, 4] = g
            for dy, dx in line:
                k[i, 0, 4 + dy, 4 + dx] = k[i, 0, 4 - dy, 4 - dx] = g
        return k.to(device=device, dtype=dtype)
    return _cached(("malta", dense, device, dtype), build)


# --------------------------------------------------------------------------- #
# pieces that differ between the compiled and the eager path
# --------------------------------------------------------------------------- #


def _blur_fused(x: torch.Tensor, sigma: float, gain) -> torch.Tensor:
    t = _TAPS[sigma]
    return _blur_v(_blur_h(x, t), t) * (gain[0] * gain[1])


def _blur_eager(x: torch.Tensor, sigma: float, gain) -> torch.Tensor:
    win = _window(sigma, x.device, x.dtype)
    return _separable_conv(x, win, padding=win.numel() // 2) * (gain[0] * gain[1])


def _malta_fused(d: torch.Tensor, dense: bool) -> torch.Tensor:
    """Sum over the lines of (sum along the line)^2, zero outside the image."""
    lines, mul = (_DENSE, _DENSE_MUL) if dense else (_SPARSE, _SPARSE_MUL)
    h, w = d.shape[-2], d.shape[-1]
    p = F.pad(d, (4, 4, 4, 4))

    def at(dy, dx):
        return p[..., 4 + dy:4 + dy + h, 4 + dx:4 + dx + w]

    out = None
    for line, m in zip(lines, mul):
        s = d
        for dy, dx in line:
            s = s + (at(dy, dx) + at(-dy, -dx))
        s = s * s if m == 1 else m * (s * s)
        out = s if out is None else out + s
    return out


def _malta_eager(d: torch.Tensor, dense: bool) -> torch.Tensor:
    bank = _malta_bank(dense, d.device, d.dtype)
    n, c, h, w = d.shape
    out = []
    with _no_autocast(d):
        for i in range(n * c):                 # 12-16 maps a plane: one at a time
            r = F.conv2d(d.reshape(n * c, 1, h, w)[i:i + 1], bank, padding=4)
            out.append(r.square().sum(1))
    return torch.stack(out).view(n, c, h, w)


# --------------------------------------------------------------------------- #
# the model
# --------------------------------------------------------------------------- #


def _mirror2(x: torch.Tensor) -> torch.Tensor:
    """Two pixels of edge-repeating mirror on every side (``Separable5``)."""
    x = torch.cat([x[..., 1:2], x[..., 0:1], x, x[..., -1:], x[..., -2:-1]], dim=-1)
    return torch.cat([x[..., 1:2, :], x[..., 0:1, :], x,
                      x[..., -1:, :], x[..., -2:-1, :]], dim=-2)


def _blur5(x: torch.Tensor) -> torch.Tensor:
    a, b, c, _, _ = _TAPS[_SIGMA_OPSIN]
    p = _mirror2(x)
    p = (a * (p[..., :-4] + p[..., 4:]) + b * (p[..., 1:-3] + p[..., 3:-1])
         + c * p[..., 2:-2])
    return (a * (p[..., :-4, :] + p[..., 4:, :])
            + b * (p[..., 1:-3, :] + p[..., 3:-1, :]) + c * p[..., 2:-2, :])


def _opsin(lin: torch.Tensor, it: float, cols) -> torch.Tensor:
    """``OpsinDynamicsImage``: linear RGB ``(B,3,H,W)`` -> XYB."""
    mr, mg, mb, bias = cols

    def absorb(v):
        return mr * v[:, 0:1] + mg * v[:, 1:2] + mb * v[:, 2:3] + bias

    lin = lin * it
    pre = torch.maximum(absorb(_blur5(lin)), bias)
    gamma = 19.245013259874995 * torch.log(pre + 9.9710635769299145) - 23.16046239805755
    sens = (gamma / pre).clamp_min(1e-4)
    cur = torch.maximum(absorb(lin) * sens, bias)
    c0, c1 = cur[:, 0:1], cur[:, 1:2]
    return torch.cat([c0 - c1, c0 + c1, cur[:, 2:3]], dim=1)


def _remove_around_zero(x: torch.Tensor, w: float) -> torch.Tensor:
    return (x - w).clamp_min(0.0) + (x + w).clamp_max(0.0)


def _amplify_around_zero(x: torch.Tensor, w: float) -> torch.Tensor:
    return x + x.clamp(-w, w)


def _maximum_clamp(x: torch.Tensor, m: float) -> torch.Tensor:
    c = x.clamp(-m, m)
    return c + (x - c) * 0.724216145665


def _low(lin: torch.Tensor, it: float, cols, gains, blur):
    """Linear RGB -> ``(xyb, blurred xyb)``.

    A compiled region of its own: with the next blur in the same region,
    Inductor inlines this 33-tap pass into that one's 15 taps, ~500 reads a
    pixel (1080p: 69 ms in that one kernel).
    """
    xyb = _opsin(lin, it, cols)
    return xyb, blur(xyb, _SIGMA_LF, gains[0])


def _bands(xyb: torch.Tensor, lf: torch.Tensor, gains, blur):
    """``-> (lf[3], mf[3], hf[2], uhf[2], activity[1])``."""
    _, g_hf, g_uhf, g_mask = gains
    rest = xyb - lf
    ly = lf[:, 1:2]
    lf = torch.cat([lf[:, 0:1] * 33.832837186260, ly * 14.458268100570,
                    (lf[:, 2:3] - 0.362267051518 * ly) * 49.87984651440], dim=1)

    mf = blur(rest, _SIGMA_HF, g_hf)
    hx = rest[:, 0:1] - mf[:, 0:1]
    hy = rest[:, 1:2] - mf[:, 1:2]
    mf = torch.cat([_remove_around_zero(mf[:, 0:1], 0.29),
                    _amplify_around_zero(mf[:, 1:2], 0.1), mf[:, 2:3]], dim=1)
    s = 0.653020556257                                      # SuppressXByY
    hx = hx * (46.0 / (hy * hy + 46.0) * (1.0 - s) + s)

    low = blur(torch.cat([hx, hy], dim=1), _SIGMA_UHF, g_uhf)
    ux = _remove_around_zero(hx - low[:, 0:1], 0.04)
    ly = _maximum_clamp(low[:, 1:2], 28.4691806922)
    uy = _maximum_clamp(hy - ly, 5.19175294647) * 2.69313763794
    hx = _remove_around_zero(low[:, 0:1], 1.5)
    hy = _amplify_around_zero(ly * 2.155, 0.132)

    # CombineChannelsForMasking + DiffPrecompute + blur
    mul, off = 6.19424080439, 6.19424080439 * 12.61050594197
    xd = (ux + hx) * 2.5
    yd = (uy + hy) * 0.4
    act = torch.sqrt(mul * _safe_sqrt(xd * xd + yd * yd) + off) - math.sqrt(off)
    act = blur(act, _SIGMA_MASK, g_mask)
    return lf, mf, torch.cat([hx, hy], dim=1), torch.cat([ux, uy], dim=1), act


def _half_open(r0: torch.Tensor, r1: torch.Tensor, small: float, big: float):
    """Signed distance of ``r1`` outside ``[small, big] * |r0|``, on r0's side.

    Upstream's four-way branch on the signs, folded over the sign of ``r0``.
    """
    a = r0.abs()
    neg = r0 < 0
    t = torch.where(neg, -r1, r1)
    v = (small * a - t).clamp_min(0.0) - (t - big * a).clamp_min(0.0)
    return torch.where(neg, -v, v)


def _malta_diff(r0: torch.Tensor, r1: torch.Tensor, spec, up: float, down: float,
                mulli: float) -> torch.Tensor:
    """The per-pixel half of ``MaltaDiffMapT``."""
    w, norm1 = spec
    k = mulli / (3.75 * 2 + 1) * norm1
    w0 = k * math.sqrt(0.5 * w * up)
    w1 = k * math.sqrt(0.33 * w * down)
    den = norm1 + 0.5 * (r0.abs() + r1.abs())
    return (w0 * (r0 - r1) + w1 * _half_open(r0, r1, 0.55, 1.05)) / den


def _l2_asym(r0, r1, w: float, a: float) -> torch.Tensor:
    d = r0 - r1
    v = _half_open(r0, r1, 0.4, 1.0)
    return (0.8 * w * a) * (d * d) + (0.8 * w / a) * (v * v)


def _fuzzy_erosion(v: torch.Tensor) -> torch.Tensor:
    """Mix of the three smallest of ``{v, 2v, 2v, 8 neighbours at step 3}``."""
    h, w = v.shape[-2], v.shape[-1]
    p = F.pad(v, (3, 3, 3, 3), value=float("inf"))
    m0, m1, m2 = v, 2.0 * v, 2.0 * v
    for dy in (0, 3, 6):
        for dx in (0, 3, 6):
            if dy == 3 and dx == 3:
                continue
            n = p[..., dy:dy + h, dx:dx + w]
            m0, n = torch.minimum(m0, n), torch.maximum(m0, n)
            m1, n = torch.minimum(m1, n), torch.maximum(m1, n)
            m2 = torch.minimum(m2, n)
    return 0.45 * m0 + 0.3 * m1 + 0.25 * m2


def _combine(s0, s1, asym: float, xmul: float, malta) -> torch.Tensor:
    """``DiffmapPsychoImage``: two band sets -> the difference map, squared."""
    lf0, mf0, hf0, uhf0, act0 = s0
    lf1, mf1, hf1, uhf1, act1 = s1
    ra = math.sqrt(asym)

    def x(t):
        return t[:, 0:1]

    def y(t):
        return t[:, 1:2]

    dense, sparse = 0.39905817637, 0.611612573796           # mulli
    du = torch.cat([
        _malta_diff(x(uhf0), x(uhf1), _MALTA_UHF_X, asym, 1.0 / asym, dense),
        _malta_diff(y(uhf0), y(uhf1), _MALTA_UHF_Y, asym, 1.0 / asym, dense)], dim=1)
    ds = torch.cat([
        _malta_diff(x(hf0), x(hf1), _MALTA_HF_X, ra, 1.0 / ra, sparse),
        _malta_diff(y(hf0), y(hf1), _MALTA_HF_Y, ra, 1.0 / ra, sparse),
        _malta_diff(x(mf0), x(mf1), _MALTA_MF_X, 1.0, 1.0, sparse),
        _malta_diff(y(mf0), y(mf1), _MALTA_MF_Y, 1.0, 1.0, sparse)], dim=1)
    mu = malta(du, True)
    ms = malta(ds, False)

    dm = mf0 - mf1
    dm = dm * dm
    ac_x = (mu[:, 0:1] + ms[:, 0:1] + ms[:, 2:3] + _W_MF[0] * dm[:, 0:1]
            + _l2_asym(x(hf0), x(hf1), _W_HF[0], asym))
    da = act0 - act1
    ac_y = (mu[:, 1:2] + ms[:, 1:2] + ms[:, 3:4] + _W_MF[1] * dm[:, 1:2]
            + _l2_asym(y(hf0), y(hf1), _W_HF[1], asym) + 10.0 * (da * da))
    ac = xmul * ac_x + ac_y + _W_MF[2] * dm[:, 2:3]

    dl = lf0 - lf1
    dl = dl * dl
    dc = (xmul * _W_LF[0]) * dl[:, 0:1] + _W_LF[1] * dl[:, 1:2] + _W_LF[2] * dl[:, 2:3]

    mask = _fuzzy_erosion(act0)
    m_ac = _GLOBAL_SCALE * (1.0 + 2.5485944793 / (0.451936922203 * mask + 0.829591754942))
    m_dc = _GLOBAL_SCALE * (1.0 + 0.505054525019 / (3.87449418804 * mask + 0.20025578522))
    return dc * (m_dc * m_dc) + ac * (m_ac * m_ac)


def _low_fused(lin, it, cols, gains):
    return _low(lin, it, cols, gains, _blur_fused)


def _bands_fused(xyb, lf, gains):
    return _bands(xyb, lf, gains, _blur_fused)


def _combine_fused(s0, s1, asym, xmul):
    return _combine(s0, s1, asym, xmul, _malta_fused)


def _nan_stays(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The ``_safe_*`` roots and powers map NaN to 0, which here would score a
    broken frame as a perfect one."""
    return torch.where(x.isnan(), x, out)


def _finish(full: torch.Tensor, half: Optional[torch.Tensor]) -> torch.Tensor:
    """Root of the full-size map, plus ``AddSupersampled2x`` of the half one."""
    d = _nan_stays(_safe_sqrt(full), full)
    if half is None:
        return d
    h, w = d.shape[-2], d.shape[-1]
    u = _nan_stays(_safe_sqrt(half), half)
    u = u.unsqueeze(-1).expand(*u.shape, 2).flatten(-2)[..., :w]
    u = u.unsqueeze(-2).expand(*u.shape[:-1], 2, w).flatten(-3, -2)[..., :h, :]
    return 0.85 * d + 0.5 * u


#: Pairs with fewer pixels than this (both images, whole batch) run uncompiled:
#: the regions specialise on the shape, which costs ~20 s once.
_COMPILE_MIN_PX = 60_000

_variants: dict = {}


def _compiled_copy(fn, tag, t: torch.Tensor, dynamic: bool = False):
    """A compiled copy of ``fn`` for this (tag, grad mode, dtype, device).

    Dynamo keys its cache and its recompile limit (8) on the code object, so a
    function shared by every pyramid level would exhaust it at the second or
    third resolution.  Each copy sees one shape per input resolution.
    """
    key = (fn.__module__, fn.__name__, tag, torch.is_grad_enabled(), t.dtype, t.device.type)
    c = _variants.get(key)
    if c is None:
        name = f"{fn.__name__}_{len(_variants)}"
        code = fn.__code__.replace(co_name=name)
        if hasattr(code, "co_qualname"):
            code = code.replace(co_qualname=name)
        clone = types.FunctionType(code, fn.__globals__, name, fn.__defaults__,
                                   fn.__closure__)
        c = _variants[key] = _maybe_compile(clone, f"{fn.__module__}:{name}", dynamic=dynamic)
    return c


def _scale(lin0, lin1, scale: int, it: float, asym: float, xmul: float):
    """The squared difference map of one resolution."""
    h, w = lin0.shape[-2], lin0.shape[-1]
    big = 2 * lin0.shape[0] * h * w >= _COMPILE_MIN_PX
    dev, dt = lin0.device, lin0.dtype
    cols, gains = _columns(dev, dt), _gains(h, w, dev, dt)
    low = _compiled_copy(_low_fused, scale, lin0)
    bands = _compiled_copy(_bands_fused, scale, lin0)
    com = _compiled_copy(_combine_fused, scale, lin0)

    def separate(t):
        xyb, lf = (low(t, it, cols, gains) if big and low.active
                   else _low(t, it, cols, gains, _blur_eager))
        return (bands(xyb, lf, gains) if big and bands.active
                else _bands(xyb, lf, gains, _blur_eager))

    if torch.is_grad_enabled() and (lin0.requires_grad or lin1.requires_grad):
        s0, s1 = per_image_pair(separate, lin0, lin1)
    else:
        n = lin0.shape[0]
        both = separate(torch.cat([lin0, lin1]))
        s0, s1 = tuple(t[:n] for t in both), tuple(t[n:] for t in both)
    if big and com.active:
        return com(s0, s1, asym, xmul)
    return _combine(s0, s1, asym, xmul, _malta_eager)


def _pnorm(d: torch.Tensor, p: float) -> torch.Tensor:
    """``ComputeDistanceP`` per image: the mean of the p-, 2p- and 4p-norms."""
    v = d.flatten(2)                           # rows kept: see ssimulacra2._norms
    if p == 3.0:
        a = v * v * v
    else:
        a = _nan_stays(_safe_positive_power(v, p), v)
    b = a * a
    total = 0.0
    for q, t in ((p, a), (2.0 * p, b), (4.0 * p, b * b)):
        m = t.sum(-1, dtype=torch.float64).sum(-1) / (v.shape[1] * v.shape[2])
        total = total + _nan_stays(_safe_positive_power(m, 1.0 / q), m)
    return total / 3.0


def _map(x4, y4, L, linear, wdt, bh, bw, args):
    """The difference map in PyTorch, padding of small images included."""
    big = 2 * x4.shape[0] * x4.shape[2] * x4.shape[3] >= _COMPILE_MIN_PX
    with _no_autocast(x4):
        if linear:
            lin0, lin1 = x4.to(wdt) / L, y4.to(wdt) / L
        else:
            linz = (_compiled_copy(_linearize_pair, wdt, x4, dynamic=True) if big
                    else _linearize_pair)
            lin0, lin1 = linz(x4, y4, 1.0 / L, wdt)

        if bh or bw:
            pad = (bw // 2, bw - bw // 2, bh // 2, bh - bh // 2)
            lin0 = F.pad(lin0, pad, mode="replicate")
            lin1 = F.pad(lin1, pad, mode="replicate")

        full = _scale(lin0, lin1, 0, *args)
        half = None
        if min(lin0.shape[-2:]) >= 15:                      # half size still >= 8
            half = _scale(_downsample2(lin0), _downsample2(lin1), 1, *args)
        return (_compiled_copy(_finish, "", full) if big else _finish)(full, half)


def _native(x4, y4, L, it, asym, xmul, linear, pnorm, want_map):
    """``(N,)`` float64 scores or the ``(N,1,H,W)`` float32 map, sides >= 8."""
    x4, y4, code, (n, _, h, w), strides = _iqa_native.pair(x4, y4)
    dev = x4.device
    if want_map:
        out = torch.empty(n, 1, h, w, dtype=torch.float32, device=dev)
    else:
        out = torch.empty(n, dtype=torch.float64, device=dev)
    lut = None
    if x4.dtype is torch.uint8:
        lut = (_cached(("lut", L, dev), lambda: (torch.arange(256, dtype=torch.float64) / L)
                       .float().to(dev)) if linear else _linear_lut(L, dev))
    run = _iqa_native.call_ws if x4.is_cuda else _iqa_native.call
    run(x4, "butteraugli", "ppi iii lll di p dddd i p", x4, y4, code, n, h, w, *strides,
        1.0 / L, int(linear), lut, it, asym, xmul, pnorm or 0.0, int(want_map), out)
    return out


def butteraugli(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    pnorm: Optional[float] = None,
    intensity_target: float = 80.0,
    hf_asymmetry: float = 1.0,
    xmul: float = 1.0,
    linear: bool = False,
    reduction: str = "mean",
    return_map: bool = False,
    dtype: Optional[torch.dtype] = None,
    crop_border: int = 0,
) -> torch.Tensor:
    """Butteraugli distance (libjxl). Lower is better; 0 is identical.

    Parameters
    ----------
    x, y
        Original and distorted, same shape, ``(3,H,W)`` or ``(N,3,H,W)``, any
        dtype, **sRGB-encoded** unless ``linear=True``.  A 1-channel input is
        replicated to three.
    data_range
        Input scale: 255 for integers, 1.0 for floats unless given.
    pnorm
        ``None`` -> the maximum of the map, the "distance" libjxl reports and
        targets.  A number -> libjxl's p-norm (the mean of the p-, 2p- and
        4p-norms); ``pnorm=3`` is the second number ``butteraugli_main``
        prints.
    intensity_target
        Luminance of 1.0 in nits.  80 is ``butteraugli_main``'s SDR default;
        the encoder itself uses 255 in places, and scores rise with it.
    hf_asymmetry
        ``> 1`` penalises added high frequencies (ringing, noise) more than
        lost ones.  1.0 is neutral.
    xmul
        Extra weight of the red-green channel.
    linear
        The input is already linear light, ``data_range`` being 1.0.
    reduction
        ``"mean"`` -> scalar over the batch. ``"none"`` -> ``(N,)``.
    return_map
        Return the ``(N,1,H,W)`` difference map instead of a score.
    dtype
        Compute dtype, float32 by default, which is what libjxl uses.
    crop_border
        Drop this many pixels from every edge first.

    >>> fa.butteraugli(orig, dist)               # max-norm distance
    >>> fa.butteraugli(orig, dist, pnorm=3)      # libjxl's 3-norm
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if pnorm is not None and not pnorm > 0:
        raise ValueError(f"pnorm must be > 0 or None, got {pnorm!r}")
    if not (intensity_target > 0 and hf_asymmetry > 0):
        raise ValueError("intensity_target and hf_asymmetry must be > 0")
    x4, y4, L, _ = _prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {L!r}")
    wdt = _work_dtype(x4, dtype)
    if wdt not in (torch.float32, torch.float64):
        raise ValueError(f"Butteraugli needs a float32 or float64 compute dtype, got {wdt}")
    c = x4.shape[1]
    if c == 1:
        x4, y4 = x4.expand(-1, 3, -1, -1), y4.expand(-1, 3, -1, -1)
    elif c != 3:
        raise ValueError(f"Butteraugli needs 1- or 3-channel RGB, got {c} channels")

    args = (float(intensity_target), float(hf_asymmetry), float(xmul))
    h, w = x4.shape[-2:]
    bh, bw = max(8 - h, 0), max(8 - w, 0)                   # ButteraugliDiffmapSmall
    d = None
    # (a negative xmul can take the squared map below zero, which only _finish clamps)
    if args[2] >= 0 and _iqa_native.usable(x4, y4, wdt):
        try:
            x8, y8 = x4, y4
            if bh or bw:
                iy = (torch.arange(h + bh, device=x4.device) - bh // 2).clamp(0, h - 1)
                ix = (torch.arange(w + bw, device=x4.device) - bw // 2).clamp(0, w - 1)
                x8, y8 = (t[:, :, iy][..., ix] for t in (x4, y4))
            want_map = return_map or bool(bh or bw)
            d = _native(x8, y8, L, *args, linear, None if pnorm is None else float(pnorm),
                        want_map)
            if not want_map:
                if reduction == "none":
                    return d
                return d[0] if d.shape[0] == 1 else d.mean()
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("Butteraugli", exc)

    if d is None:
        d = _map(x4, y4, L, linear, wdt, bh, bw, args)
    if bh or bw:
        d = d[..., bh // 2:bh // 2 + h, bw // 2:bw // 2 + w]
    if return_map:
        return d
    if pnorm is None:
        score = d.flatten(1).amax(dim=1).to(torch.float64)
    else:
        score = _pnorm(d[:, 0], float(pnorm))
    return score if reduction == "none" else score.mean()


def _max_and_3norm(x: torch.Tensor, y: torch.Tensor, **kw):
    """Both numbers ``butteraugli_main`` prints, off one map (batch means)."""
    d = butteraugli(x, y, return_map=True, **kw)
    return (d.flatten(1).amax(dim=1).to(torch.float64).mean(),
            _pnorm(d[:, 0], 3.0).mean())
