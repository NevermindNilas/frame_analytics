"""ColorVideoVDP (cvvdp) -- a colour video quality metric in JOD units.

Higher is better.  10 is identical; every unit below it is one
*just-objectionable-difference*, i.e. 75% of viewers would pick the better
version.  Mantiuk, Hanji, Ashraf, Asano, Chapiro, ACM TOG 43(4), 2024.

Unlike the other metrics here it models a *display*: how bright the screen is,
how much light the room reflects off it, and how many pixels a degree of
vision covers.  The same pair scores differently on a phone and on a 30-inch
monitor, so a cvvdp number means nothing without naming the display it was
computed for -- ``standard_4k`` unless told otherwise.

Pipeline
--------
1. Display model: code values -> absolute luminance (cd/m^2), plus ambient
   reflections, then the DKL opponent space (achromatic, red-green,
   yellow-violet).
2. Video only: four temporal channels, a sustained one per colour and a
   transient achromatic one (flicker, judder), as causal FIR filters.
3. A Laplacian pyramid of Weber contrast, weighted per band by the castleCSF
   contrast sensitivity at the local background luminance.
4. Masking: contrast present in *both* images hides differences, within and
   across channels.
5. Pooling over pixels, bands, channels and frames, mapped to JOD.

This reproduces ``pycvvdp`` 0.5.8's base ``cvvdp`` model with its shipped
parameters.  Two things to know when comparing:

* **Argument order.**  This package takes the reference first; upstream's
  ``predict(test, reference)`` takes it second.  The metric is not symmetric.
* **Grayscale.**  A 1-channel input is scored as R = G = B.  Upstream copies
  the one plane into all three *opponent* channels, i.e. scores it as if it
  were also strongly coloured, and so reports something else.

Forward scoring in float32 runs in fused native kernels (``csrc/iqa/cvvdp.cu``,
``csrc/iqa/cvvdp.cpp``), images and clips alike.  The PyTorch code below is the
same metric: it does gradients and float64, and is what the kernels are tested
against.

The parameters, sensitivity table and display models in ``weights/cvvdp`` are
upstream's, unmodified (MIT, ``weights/LICENSE.cvvdp``).
"""

from __future__ import annotations

import ctypes
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import List, NamedTuple, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from . import _iqa_native
from ._metric_utils import _no_autocast, per_image_pair
from .butteraugli import _compiled_copy, _mirror2
from .functional import _prep, _separable_conv, _work_dtype
from .ssimulacra2 import _srgb_to_linear

__all__ = ["cvvdp", "cvvdp_display", "available_cvvdp_displays", "CVVDPDisplay",
           "CVVDPState"]

_DATA = Path(__file__).resolve().parent / "weights" / "cvvdp"

_XYZ_TO_LMS2006 = ((0.187596268556126, 0.585168649077728, -0.026384263306304),
                   (-0.133397430663221, 0.405505777260049, 0.034502127690364),
                   (0.000244379021663, -0.000542995890619, 0.019406849066323))
_LMS2006_TO_DKLD65 = ((1.0, 1.0, 0.0),
                      (1.0, -2.311130179947035, 0.0),
                      (-1.0, -1.0, 50.977571328718781))

_EPS = 1e-5                 # safe_pow()
_LN10 = math.log(10.0)
_CH_GAIN = (1.0, 1.45, 1.0, 1.0)
_MIN_SIDE = 4
_BLUR_R = 6                 # GaussianBlur(13, sigma=3), skipped at <= 6 px


@lru_cache(maxsize=None)
def _json(name: str) -> dict:
    return json.loads((_DATA / f"{name}.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- #
# the display
# --------------------------------------------------------------------------- #


class CVVDPDisplay(NamedTuple):
    """A resolved display: what the metric needs to know about the screen."""

    name: str
    eotf: str               #: ``sRGB``, ``PQ``, ``HLG``, ``linear`` or a gamma
    peak: float             #: cd/m^2
    black: float            #: cd/m^2, the panel's own black
    reflected: float        #: cd/m^2 of ambient light bounced off the screen
    exposure: float
    hlg_gamma: float
    rgb_to_dkl: Tuple[Tuple[float, ...], ...]
    ppd: float              #: pixels per degree of visual angle


def available_cvvdp_displays() -> List[str]:
    """Names :func:`cvvdp` accepts for ``display``."""
    return list(_json("display_models"))


def _matmul3(a, b):
    return tuple(tuple(math.fsum(a[i][k] * b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))


def _pixels_per_degree(m: dict) -> float:
    if "pixels_per_degree" in m:
        return float(m["pixels_per_degree"])
    try:
        w, h = m["resolution"]
        if "viewing_distance_meters" in m:
            dist = m["viewing_distance_meters"]
        else:
            dist = m["viewing_distance_inches"] * 0.0254
        ar = w / h
        if "fov_diagonal" in m:
            px = math.hypot(w, h) / (2.0 * math.tan(math.radians(m["fov_diagonal"]) / 2))
            width = ar * 2.0 * (h / 2.0 / px) * dist
        else:
            diag = (m["diagonal_size_meters"] if "diagonal_size_meters" in m
                    else m["diagonal_size_inches"] * 0.0254)
            width = ar * diag / math.sqrt(1.0 + ar * ar)
    except KeyError as e:
        raise ValueError(f"display model lacks {e.args[0]!r}; give 'pixels_per_degree', or "
                         "'resolution' with a viewing distance and a size") from None
    return 1.0 / (2.0 * math.degrees(math.atan(0.5 * width / w / dist)))


def _resolve_display(name: str, m: dict) -> CVVDPDisplay:
    spaces = _json("color_spaces")
    space = m.get("colorspace", "sRGB")
    if space not in spaces or "RGB2X" not in spaces[space]:
        raise ValueError(f"unknown colorspace {space!r}; expected one of "
                         f"{sorted(k for k, v in spaces.items() if 'RGB2X' in v)}")
    cs = spaces[space]
    if "max_luminance" not in m:
        raise ValueError("display model lacks 'max_luminance'")
    peak = float(m["max_luminance"])
    if "min_luminance" in m:
        black = float(m["min_luminance"])
    else:
        black = peak / m.get("contrast", 500)
    ambient = float(m.get("E_ambient", 0))
    gamma = 1.2
    if peak > 1000:
        gamma += (0.42 * math.log10(peak / 1000)
                  - 0.07623 * math.log10(max(ambient, 0.001) / 5))
    return CVVDPDisplay(
        name=name, eotf=str(cs["EOTF"]), peak=peak, black=black,
        reflected=ambient / math.pi * m.get("k_refl", 0.005),
        exposure=float(m.get("exposure", 1)), hlg_gamma=gamma,
        rgb_to_dkl=_matmul3(_LMS2006_TO_DKLD65, _matmul3(
            _XYZ_TO_LMS2006, (cs["RGB2X"], cs["RGB2Y"], cs["RGB2Z"]))),
        ppd=_pixels_per_degree(m))


@lru_cache(maxsize=None)
def _named_display(name: str) -> CVVDPDisplay:
    models = _json("display_models")
    if name not in models:
        raise ValueError(f"unknown display {name!r}; expected one of {sorted(models)}, "
                         "or a dict with the same fields")
    return _resolve_display(name, models[name])


def cvvdp_display(display: Union[str, dict, CVVDPDisplay] = "standard_4k", *,
                  ppd: Optional[float] = None) -> CVVDPDisplay:
    """Resolve a display: a name, a dict of upstream's fields, or one already made.

    The dict takes what ``display_models.json`` takes: ``max_luminance``,
    ``contrast`` or ``min_luminance``, ``E_ambient`` (lux), ``colorspace``
    (which also selects the EOTF), ``exposure``, and either
    ``pixels_per_degree`` or ``resolution`` + ``viewing_distance_meters`` +
    ``diagonal_size_inches``.  ``ppd`` overrides the geometry.

    >>> fa.cvvdp_display("standard_4k").ppd            # 75.4
    >>> tv = fa.cvvdp_display({"max_luminance": 600, "contrast": 5000,
    ...                        "pixels_per_degree": 60, "colorspace": "BT.2020-PQ"})
    """
    if isinstance(display, CVVDPDisplay):
        d = display
    elif isinstance(display, str):
        d = _named_display(display)
    elif isinstance(display, dict):
        m = dict(display)
        if ppd is not None:
            m["pixels_per_degree"] = ppd
        d = _resolve_display(str(m.get("name", "custom")), m)
    else:
        raise TypeError("display must be a name, a dict or a CVVDPDisplay, got "
                        f"{type(display).__name__}")
    if ppd is not None:
        d = d._replace(ppd=float(ppd))
    if not d.ppd > 0:
        raise ValueError(f"pixels per degree must be > 0, got {d.ppd!r}")
    return d


# --------------------------------------------------------------------------- #
# cached constants
# --------------------------------------------------------------------------- #

_const_cache: dict = {}


def _cached(key, build):
    t = _const_cache.get(key)
    if t is None:
        with torch.inference_mode(False):   # must stay usable under autograd
            t = build()
        _const_cache[key] = t
    return t


def _dkl_columns(d: CVVDPDisplay, device, dtype) -> tuple:
    def build():
        return tuple(torch.tensor([d.rgb_to_dkl[j][i] for j in range(3)],
                                  dtype=torch.float64).view(1, 3, 1, 1)
                     .to(device=device, dtype=dtype) for i in range(3))
    return _cached(("dkl", d.rgb_to_dkl, device, dtype), build)


def _levels(h: int, w: int, ppd: float) -> Tuple[float, ...]:
    """Band centre frequencies in cycles/degree, the baseband (0.1) last."""
    cap = int(math.floor(math.log2(min(h, w)))) - 1
    freqs = [ppd / 2.0] + [0.3228 * 2.0 ** -k * ppd / 2.0 for k in range(cap)]
    n = next((i + 1 for i, f in enumerate(freqs) if f <= 0.2), cap)
    n = min(n, cap)
    return tuple(freqs[:n]) + (0.1,)


def _sensitivity_tables(freqs: Tuple[float, ...], device, dtype) -> torch.Tensor:
    """``(bands, 4, 32)``: ln S over log-luminance, one line per channel."""
    def build():
        lut = _json("csf_lut_weber_fixed_size")
        rho = [math.log10(v) for v in lut["rho"]]
        corr = _json("cvvdp_parameters")["sensitivity_correction"] / 20.0
        out = []
        for f in freqs:
            r = math.log10(f)
            i = max(0, min(sum(v < r for v in rho) - 1, len(rho) - 2))
            t = (r - rho[i]) / (rho[i + 1] - rho[i])        # extrapolates, as upstream
            out.append([[(row[i] + (row[i + 1] - row[i]) * t + corr) * _LN10
                         for row in lut[c]]
                        for c in ("o0_c1", "o0_c2", "o0_c3", "o5_c1")])
        return torch.tensor(out, dtype=torch.float64).to(device=device, dtype=dtype)
    return _cached(("csf", freqs, device, dtype), build)


@lru_cache(maxsize=None)
def _luminance_axis() -> Tuple[float, float]:
    """``(offset, scale)``: ln(luminance) -> position in the 32-entry table."""
    lum = _json("csf_lut_weber_fixed_size")["L_bkg"]
    lo, hi = math.log(lum[0]), math.log(lum[-1])
    return lo, (len(lum) - 1) / (hi - lo)


@lru_cache(maxsize=None)
def _mask_constants() -> Tuple[float, float, float]:
    p = _json("cvvdp_parameters")
    return p["mask_p"], 10.0 ** p["mask_c"], 10.0 ** p["d_max"]


def _mask_tensors(nch: int, device, dtype) -> tuple:
    """``(q, gain)`` as ``(1,nch,1,1)`` and the cross-channel weights."""
    def build():
        p = _json("cvvdp_parameters")
        x = torch.tensor(p["xcm_weights"], dtype=torch.float64).view(4, 4)
        return tuple(t.to(device=device, dtype=dtype) for t in (
            torch.tensor(p["mask_q"][:nch], dtype=torch.float64).view(1, nch, 1, 1),
            torch.tensor(_CH_GAIN[:nch], dtype=torch.float64).view(1, nch, 1, 1),
            torch.exp2(x)[:nch, :nch].reshape(nch, 1, nch, 1, 1)))
    return _cached(("mask", nch, device, dtype), build)


_BLUR_TAPS = tuple(math.exp(-0.5 * (t / 3.0) ** 2) for t in range(-_BLUR_R, _BLUR_R + 1))
_BLUR_TAPS = tuple(v / math.fsum(_BLUR_TAPS) for v in _BLUR_TAPS)


def _blur_window(device, dtype) -> torch.Tensor:
    return _cached(("win", device, dtype), lambda: torch.tensor(
        _BLUR_TAPS, dtype=torch.float64).to(device=device, dtype=dtype))


@lru_cache(maxsize=None)
def _temporal_filters(fps: float) -> Tuple[Tuple[float, ...], ...]:
    """Four causal FIRs, Y / rg / yv sustained and Y transient, about 250 ms."""
    p = _json("cvvdp_parameters")
    n = int(math.ceil(0.250 * fps / 2) * 2) + 1
    om = torch.linspace(0, fps / 2, n // 2 + 1, dtype=torch.float64)
    s, b = p["sigma_tf"], p["beta_tf"]
    resp = [torch.exp(-om ** b[c] / s[c]) for c in range(3)]
    resp.append(torch.exp(-(om ** b[3] - 5.0 ** b[3]) ** 2 / s[3]))
    return tuple(tuple(torch.fft.fftshift(torch.fft.irfft(r, n=n)).tolist()) for r in resp)


# --------------------------------------------------------------------------- #
# front end: code values -> DKL
# --------------------------------------------------------------------------- #


def _emit(v: torch.Tensor, d: CVVDPDisplay) -> torch.Tensor:
    """``vvdp_display_photo_eotf.forward``: ``[0,1]`` RGB -> cd/m^2."""
    if d.eotf == "linear":
        return (v * d.exposure).clamp(max(0.005, d.black), d.peak) + d.reflected
    v = v.clamp(0.0, 1.0)
    base = d.black + d.reflected
    if d.eotf == "PQ":
        t = v.pow(1.0 / 78.84375)
        lum = 10000.0 * ((t - 0.8359375).clamp_min(0.0)
                         / (18.8515625 - 18.6875 * t)).pow(1.0 / 0.1593017578125)
        return (lum * d.exposure).clamp(0.005, d.peak) + base
    if d.eotf == "sRGB":
        rel = _srgb_to_linear(v)
    elif d.eotf == "HLG":
        a = 0.17883277
        b, c = 1.0 - 4.0 * a, 0.5 - a * math.log(4.0 * a)
        s = torch.where(v <= 0.5, v * v / 3.0, (torch.exp((v - c) / a) + b) / 12.0)
        ys = 0.2627 * s[:, 0:1] + 0.6780 * s[:, 1:2] + 0.0593 * s[:, 2:3]
        rel = ys.clamp_min(1e-12).pow(d.hlg_gamma - 1.0) * s
    else:
        rel = v.pow(float(d.eotf))
    if d.exposure != 1.0:
        rel = (rel * d.exposure).clamp(0.0, 1.0)
    return (d.peak - d.black) * rel + base


def _to_dkl(x: torch.Tensor, inv_l: float, d: CVVDPDisplay, cols, wdt) -> torch.Tensor:
    lum = _emit(x.to(wdt) * inv_l, d)
    return cols[0] * lum[:, 0:1] + cols[1] * lum[:, 1:2] + cols[2] * lum[:, 2:3]


def _temporal(win: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """``(n,3,H,W)`` window, ``(n,4,1,1)`` time-reversed taps -> ``(1,4,H,W)``."""
    return (torch.cat([win, win[:, 0:1]], dim=1) * taps).sum(0, keepdim=True)


# --------------------------------------------------------------------------- #
# pyramid
# --------------------------------------------------------------------------- #


def _reduce(x: torch.Tensor) -> torch.Tensor:
    """``gausspyr_reduce``: 5-tap binomial-ish blur, keep every other sample."""
    h, w = (x.shape[-2] + 1) // 2 * 2 - 1, (x.shape[-1] + 1) // 2 * 2 - 1
    p = _mirror2(x)
    p = (0.05 * (p[..., 0:h:2, :] + p[..., 4:4 + h:2, :])
         + 0.25 * (p[..., 1:1 + h:2, :] + p[..., 3:3 + h:2, :]) + 0.4 * p[..., 2:2 + h:2, :])
    return (0.05 * (p[..., 0:w:2] + p[..., 4:4 + w:2])
            + 0.25 * (p[..., 1:1 + w:2] + p[..., 3:3 + w:2]) + 0.4 * p[..., 2:2 + w:2])


def _expand(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """``gausspyr_expand``: its transpose, edge samples repeated.

    Written per phase -- even outputs see three samples, odd ones two --
    instead of interleaving zeros and convolving over them.
    """
    p = torch.cat([x[..., 0:1, :], x, x[..., -1:, :]], dim=-2)
    even = 0.1 * (p[..., :-2, :] + p[..., 2:, :]) + 0.8 * x
    odd = 0.5 * (x + p[..., 2:, :])
    x = torch.stack([even, odd], dim=-2).flatten(-3, -2)[..., :h, :]
    p = torch.cat([x[..., 0:1], x, x[..., -1:]], dim=-1)
    even = 0.1 * (p[..., :-2] + p[..., 2:]) + 0.8 * x
    odd = 0.5 * (x + p[..., 2:])
    return torch.stack([even, odd], dim=-1).flatten(-2)[..., :w]


# --------------------------------------------------------------------------- #
# one band
# --------------------------------------------------------------------------- #


def _csf(bkg: torch.Tensor, table: torch.Tensor, nch: int, lo: float, scale: float):
    """Contrast sensitivity at background luminance ``(B,1,h,w)``, per channel."""
    pos = ((torch.log(bkg) - lo) * scale).clamp(0.0, 31.0)
    i = pos.detach().floor().clamp_max(30.0)
    f = pos - i
    i = i.long()
    return torch.exp(torch.cat(
        [table[c][i] * (1.0 - f) + table[c][i + 1] * f for c in range(nch)], dim=1))


def _contrast(gt, gr, nt, nr, table, gain, axis, mul: float):
    """Pyramid level -> perceptually scaled |difference| and mutual contrast.

    The difference is taken *before* the common factor is multiplied in: with
    it inside, a fused multiply-add leaves a rounding residue on identical
    images, and the metric would not say exactly 10.
    """
    h, w = gt.shape[-2], gt.shape[-1]
    et, er = _expand(nt, h, w), _expand(nr, h, w)
    bt, br = et[:, 0:1].clamp_min(0.01), er[:, 0:1].clamp_min(0.01)
    ct = ((gt - et) / bt).clamp_max(1000.0)
    cr = ((gr - er) / br).clamp_max(1000.0)
    s = _csf(br, table, gt.shape[1], *axis) * (gain * mul)
    return (ct - cr).abs() * s, torch.minimum(ct.abs(), cr.abs()) * s


def _pow_eps(x: torch.Tensor, p) -> torch.Tensor:
    """``safe_pow``: ``(x+eps)^p - eps^p``, exactly 0 at 0."""
    e = torch.full_like(x[:1, :1, :1, :1], _EPS)
    return torch.where(x > 0, (x + _EPS).pow(p) - e.pow(p), torch.zeros_like(x))


def _band_mean(d: torch.Tensor) -> torch.Tensor:
    """Mean over pixels of ``safe_pow(d, 2)``, ``(B, nch)`` float64."""
    v = d * (d + 2.0 * _EPS)                   # == (d+eps)^2 - eps^2
    return v.sum(-1, dtype=torch.float64).sum(-1) / (d.shape[-2] * d.shape[-1])


def _masked(diff, mutual, q, cross, p: float, k: float, d_max: float):
    """``apply_masking_model`` (mult-mutual) from the blurred mutual contrast."""
    m = _pow_eps(mutual * k, q)
    # (nch,1,nch,1,1) weights: masker channel first, masked channel third
    pool = (m.transpose(0, 1).unsqueeze(2) * cross).sum(0)
    d = _pow_eps(diff, p) / (1.0 + pool)
    return _band_mean(d_max * d / (d_max + d))


def _blur_fused(m: torch.Tensor) -> torch.Tensor:
    r, t = _BLUR_R, _BLUR_TAPS
    h, w = m.shape[-2], m.shape[-1]
    p = F.pad(m, (r, r, r, r), mode="reflect")
    x = t[r] * p[..., r:r + w]
    for i in range(1, r + 1):
        x = x + t[r - i] * (p[..., r - i:r - i + w] + p[..., r + i:r + i + w])
    y = t[r] * x[..., r:r + h, :]
    for i in range(1, r + 1):
        y = y + t[r - i] * (x[..., r - i:r - i + h, :] + x[..., r + i:r + i + h, :])
    return y


def _masked_fused(diff, mutual, q, cross, p, k, d_max, blur: bool):
    return _masked(diff, _blur_fused(mutual) if blur else mutual, q, cross, p, k, d_max)


#: Levels smaller than this many pixels (batch included) run uncompiled: a
#: compiled region per level costs seconds once and these take microseconds.
_COMPILE_MIN_PX = 60_000


def _score_bands(test: torch.Tensor, ref: torch.Tensor, ppd: float) -> torch.Tensor:
    """``(B, nch, H, W)`` DKL pair -> pooled difference ``(B, nch, bands)``."""
    nch, dev, dt = ref.shape[1], ref.device, ref.dtype
    freqs = _levels(ref.shape[-2], ref.shape[-1], ppd)
    tables = _sensitivity_tables(freqs, dev, dt)
    q, gain, cross = _mask_tensors(nch, dev, dt)
    axis = _luminance_axis()
    p, k, d_max = _mask_constants()

    out = []
    last = len(freqs) - 1
    for b in range(last):
        h, w = ref.shape[-2], ref.shape[-1]
        big = ref.shape[0] * h * w >= _COMPILE_MIN_PX
        blur = min(h, w) > _BLUR_R

        def pick(fn):
            return _compiled_copy(fn, (b, nch), ref) if big else fn

        reduce = pick(_reduce)
        nt, nr = per_image_pair(reduce, test, ref)
        diff, mutual = pick(_contrast)(
            test, ref, nt, nr, tables[b], gain, axis, 1.0 if b == 0 else 2.0)
        mask = pick(_masked_fused)
        if getattr(mask, "active", False):
            out.append(mask(diff, mutual, q, cross, p, k, d_max, blur))
        else:
            if blur:
                r = _BLUR_R
                mutual = _separable_conv(F.pad(mutual, (r, r, r, r), mode="reflect"),
                                         _blur_window(dev, dt))
            out.append(_masked(diff, mutual, q, cross, p, k, d_max))
        test, ref = nt, nr

    # baseband: contrast against the image mean, no masking and no channel gain
    lt = test[:, 0:1].clamp_min(0.01).mean((-1, -2), keepdim=True)
    lr = ref[:, 0:1].clamp_min(0.01).mean((-1, -2), keepdim=True)
    d = ((test / lt).clamp_max(1000.0) - (ref / lr).clamp_max(1000.0)).abs()
    out.append(_band_mean(d * _csf(lr, tables[last], nch, *axis)))
    m = torch.stack(out, dim=-1)
    return m / (torch.sqrt(m + _EPS) + math.sqrt(_EPS))     # safe_pow(m, 1/2)


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/cvvdp.cu, csrc/iqa/cvvdp.cpp
# --------------------------------------------------------------------------- #

_EOTF_CODE = {"linear": 0, "sRGB": 1, "PQ": 2, "HLG": 3}       # else a gamma: 4
_IN_DKL = 5                 # no code values: what the display model made of them
_SIG = "ppi iiii lll i ppp ip pp iii p"


@lru_cache(maxsize=64)
def _native_params(d: CVVDPDisplay, inv_l: float, dkl: bool = False, past_dkl: bool = False):
    """``CvParams`` of ``csrc/iqa/cvvdp_params.h``."""
    p = _json("cvvdp_parameters")
    eotf = _EOTF_CODE.get(d.eotf, 4)
    v = [c for row in d.rgb_to_dkl for c in row]
    v += [inv_l, _IN_DKL if dkl else eotf, _IN_DKL if dkl or past_dkl else eotf,
          float(d.eotf) if eotf == 4 else d.hlg_gamma - 1.0,
          d.exposure, d.peak, d.peak - d.black, d.black + d.reflected,
          max(0.005, d.black), d.reflected]
    v += _luminance_axis()
    v += p["mask_q"] + [2.0 ** x for x in p["xcm_weights"]]
    v += _mask_constants()
    v += _BLUR_TAPS[_BLUR_R:]
    v += p["baseband_weight"] + [1.0, p["ch_chrom_w"], p["ch_chrom_w"], p["ch_trans_w"]]
    v += [p["image_int"], p["jod_a"], p["jod_exp"]]
    return (ctypes.c_double * len(v))(*v)


def _native_csf(freqs: Tuple[float, ...], nch: int, device) -> torch.Tensor:
    """``(bands, 32, nch, 2)``: log2 of sensitivity times channel gain times
    band multiplier at each luminance node, and the step to the next node."""
    def build():
        t = _sensitivity_tables(freqs, torch.device("cpu"), torch.float64)[:, :nch].clone()
        last = len(freqs) - 1
        for c in range(nch):
            t[:last, c] += math.log(_CH_GAIN[c])
        t[1:last] += math.log(2.0)
        t = (t / math.log(2.0)).transpose(1, 2)
        step = torch.cat([t[:, 1:] - t[:, :-1], torch.zeros_like(t[:, :1])], dim=1)
        return torch.stack([t, step], dim=-1).float().contiguous().to(device)
    return _cached(("ncsf", freqs, nch, device), build)


def _native_lut(d: CVVDPDisplay, inv_l: float, device) -> torch.Tensor:
    """uint8 code -> cd/m^2, or for HLG, whose OOTF mixes the channels, -> scene light."""
    def build():
        v = torch.arange(256, dtype=torch.float64) * inv_l
        if d.eotf == "HLG":
            a = 0.17883277
            b, c = 1.0 - 4.0 * a, 0.5 - a * math.log(4.0 * a)
            v = v.clamp(0.0, 1.0)
            t = torch.where(v <= 0.5, v * v / 3.0, (torch.exp((v - c) / a) + b) / 12.0)
        else:
            t = _emit(v, d)
        return t.float().to(device)
    return _cached(("nlut", d, inv_l, device), build)


@lru_cache(maxsize=16)
def _native_taps(fps: float):
    f = _temporal_filters(fps)
    return (ctypes.c_double * (4 * len(f[0])))(*[f[c][i] for i in range(len(f[0]))
                                                 for c in range(4)])


def _kept_as_dkl(t: torch.Tensor) -> bool:
    """Does a stream keep frames like ``t`` as DKL? On the CPU the display model
    of a dozen past frames would cost more than all the rest of a new one; DKL
    takes no more memory than float32 RGB."""
    return t.is_cpu and t.dtype is torch.float32 and t.shape[1] == 3


def _native(x4, y4, L: float, d: CVVDPDisplay, fps: Optional[float] = None,
            past=None, dkl: bool = False) -> torch.Tensor:
    """``x4`` the reference. Images: each one's JOD ``(N,)``. A clip (``fps``):
    each frame's pooled difference ``(N,)``, for :func:`_jod` or
    :func:`_clip_jod`. ``past``, the frames before ``x4[0]``:
    ``(ref ring, test ring, oldest slot, frames present)``. ``dkl``: the pair
    comes out of a :func:`_kept_as_dkl` ring."""
    x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
    dev, inv_l = x4.device, 1.0 / L
    freqs = _levels(h, w, d.ppd)
    d = d._replace(name="", ppd=0.0)
    lut = _native_lut(d, inv_l, dev) if code == 0 else None
    csf = _native_csf(freqs, 3 if fps is None else 4, dev)
    taps = None if fps is None else _native_taps(fps)
    rx, ry, at, have = past or (None, None, 0, 0)
    params = _native_params(d, inv_l, dkl, rx is not None and _kept_as_dkl(rx))
    out = torch.empty(n, dtype=torch.float64, device=dev)
    args = (x4, y4, code, n, c, h, w, *strides, len(freqs) - 1,
            ctypes.addressof(params), csf, lut,
            0 if taps is None else len(taps) // 4,
            None if taps is None else ctypes.addressof(taps),
            rx, ry, 1 if rx is None else rx.shape[0], at, have, out)
    run = _iqa_native.call_ws if x4.is_cuda else _iqa_native.call
    run(x4, "cvvdp", _SIG, *args)
    return out


def _native_keep(x4, y4, L: float, d: CVVDPDisplay, rx, ry, at: int) -> None:
    """Write the last frames of ``x4``, ``y4`` to the rings; ``at``, how many
    frames of the clip came before ``x4[0]``."""
    cap, n = rx.shape[0], x4.shape[0]
    if not x4.is_cuda:
        x4, y4, _, (n, c, h, w), (_, sc, sh) = _iqa_native.pair(x4, y4)
        params = _native_params(d._replace(name="", ppd=0.0), 1.0 / L) if _kept_as_dkl(x4) else None
        for i in range(max(0, n - cap), n):
            _iqa_native.call(x4, "cvvdp_keep", "pppp ii iii ll p", x4[i], y4[i], rx, ry,
                             (at + i) % cap, x4.element_size(), c, h, w, sc, sh,
                             None if params is None else ctypes.addressof(params))
        return
    i = max(0, n - cap)
    while i < n:
        slot = (at + i) % cap
        k = min(n - i, cap - slot)
        rx[slot:slot + k].copy_(x4[i:i + k])
        ry[slot:slot + k].copy_(y4[i:i + k])
        i += k


# --------------------------------------------------------------------------- #
# pooling
# --------------------------------------------------------------------------- #


def _norm4(x: torch.Tensor) -> torch.Tensor:
    """``lp_norm(x, 4)`` over the last axis, not normalised."""
    s = ((x + _EPS).pow(4.0) - _EPS ** 4).sum(-1).clamp_min(0.0)
    return (s + _EPS).pow(0.25) - _EPS ** 0.25


def _pool_channels(q: torch.Tensor) -> torch.Tensor:
    """``(B, nch, bands)`` -> ``(B,)``."""
    p = _json("cvvdp_parameters")
    nch = q.shape[1]
    w = [1.0, p["ch_chrom_w"], p["ch_chrom_w"], p["ch_trans_w"]]
    per = []
    for c in range(nch):
        band = torch.cat([q[:, c, :-1], q[:, c, -1:] * p["baseband_weight"][c]], dim=-1)
        per.append(_norm4(band * w[c]))
    return _norm4(torch.stack(per, dim=-1))


def _jod(q: torch.Tensor) -> torch.Tensor:
    p = _json("cvvdp_parameters")
    a, e = p["jod_a"], p["jod_exp"]
    return 10.0 - torch.where(q <= 0.1, a * 0.1 ** (e - 1.0) * q,
                              a * q.clamp_min(0.1).pow(e))


def _image_jod(test: torch.Tensor, ref: torch.Tensor, ppd: float) -> torch.Tensor:
    q = _pool_channels(_score_bands(test, ref, ppd))
    return _jod(q * _json("cvvdp_parameters")["image_int"])


def _ring_taps(fps: float, device, dtype) -> torch.Tensor:
    """``(n, n, 4, 1, 1)``: taps for a ring of the last ``n`` frames.

    Entry ``[i]`` is for the newest frame sitting in slot ``i``.
    """
    def build():
        f = torch.tensor(_temporal_filters(fps), dtype=torch.float64).t()   # (n, 4)
        n = f.shape[0]
        age = (torch.arange(n).view(n, 1) - torch.arange(n)) % n
        return f[age].reshape(n, n, 4, 1, 1).to(device=device, dtype=dtype)
    return _cached(("taps", fps, device, dtype), build)


def _filter_pair(test: torch.Tensor, ref: torch.Tensor, taps: torch.Tensor):
    """One frame's temporal channels ``(1,4,H,W)`` from each window."""
    big = test.shape[0] * test.shape[-2] * test.shape[-1] >= _COMPILE_MIN_PX
    fir = _compiled_copy(_temporal, test.shape[0], test) if big else _temporal
    return per_image_pair(lambda t: fir(t, taps), test, ref)


#: Frames of a clip are scored in batches of about this many pixels: below it
#: the GPU waits on kernel launches (512x512: 5.5 ms a frame one by one).
_BATCH_PX = 1 << 22


def _batch_frames(h: int, w: int) -> int:
    return max(1, min(16, _BATCH_PX // (h * w)))


def _clip_jod(q: torch.Tensor) -> torch.Tensor:
    """Per-frame differences ``(T,)`` -> the clip's JOD: a mean-square pool."""
    m = (q * (q + 2.0 * _EPS)).mean()
    return _jod(m / (torch.sqrt(m + _EPS) + math.sqrt(_EPS)))


class CVVDPState:
    """The part of a clip's score that carries over between frames.

    ``push`` takes the next frames as DKL tensors, ``push_codes`` as code
    values; ``score()`` is the JOD of everything pushed so far.  Holds the last
    ~250 ms of both clips on the device: as many bytes as they came in where the
    native kernels run (uint8 1080p60: 0.2 GB), else as DKL, 24 a pixel a frame.
    """

    def __init__(self, fps: float, ppd: float):
        if not fps > 0:
            raise ValueError(f"fps must be > 0, got {fps!r}")
        self.fps, self.ppd = float(fps), float(ppd)
        self.reset()

    def reset(self) -> None:
        self._ring: Optional[Tuple[torch.Tensor, torch.Tensor]] = None   # DKL
        self._codes: Optional[tuple] = None         # ref ring, test ring, data range, display
        self._q: List[torch.Tensor] = []
        self.frames = 0

    @torch.no_grad()
    def push_codes(self, x4: torch.Tensor, y4: torch.Tensor, L: float, wdt,
                   d: CVVDPDisplay) -> bool:
        """The next frames, reference first, through the native kernel; False
        (and nothing done) if they need the PyTorch path."""
        if self._ring is not None or not _iqa_native.usable(x4, y4, wdt):
            return False
        cap = len(_native_taps(self.fps)) // 4 - 1
        if self._codes is None:
            rings = None, None
        else:
            *rings, L0, d0 = self._codes
            self._check(rings[0], x4)
            if (rings[0].dtype != x4.dtype or rings[0].shape[1] != x4.shape[1]
                    or L0 != L or d0 != d):
                return False
        have = min(self.frames, cap)
        try:
            q = _native(x4, y4, L, d, self.fps, (*rings, (self.frames - have) % cap, have))
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("cvvdp", exc)
            return False
        if rings[0] is None:
            with torch.inference_mode(False):       # written to by every later call
                rings = [torch.empty((cap,) + tuple(x4.shape[1:]), device=x4.device,
                                     dtype=x4.dtype) for _ in range(2)]
            self._codes = (*rings, L, d)
        _native_keep(x4, y4, L, d, *rings, self.frames)
        self.frames += x4.shape[0]
        self._q.append(q)
        return True

    @staticmethod
    def _check(ring: torch.Tensor, new: torch.Tensor) -> None:
        if ring.shape[-2:] != new.shape[-2:] or ring.device != new.device:
            raise ValueError("frame size, device or dtype changed mid-clip; call reset()")

    def _to_dkl_ring(self) -> None:
        """Carry on in PyTorch from the frames the native kernel left."""
        x, y, L, d = self._codes
        cap, n = x.shape[0], x.shape[0] + 1
        with torch.inference_mode(False):
            ring = tuple(torch.empty((n, 3) + tuple(x.shape[2:]), device=x.device)
                         for _ in range(2))
        for j in range(max(0, self.frames - cap), self.frames):
            k = j % cap
            pair = x[k:k + 1], y[k:k + 1]
            pair = pair[::-1] if _kept_as_dkl(x) else _prepare(*pair, d, L, torch.float32)
            for r, new in zip(ring, pair):
                (r[j % n:j % n + 1] if j else r).copy_(new)
        self._ring, self._codes = ring, None

    @torch.no_grad()
    def push(self, test: torch.Tensor, ref: torch.Tensor) -> None:
        if self._codes is not None:
            self._to_dkl_ring()
        taps = _ring_taps(self.fps, test.device, test.dtype)
        n = taps.shape[0]
        if self._ring is None:
            with torch.inference_mode(False):       # written to by every later call
                self._ring = tuple(torch.empty((n,) + tuple(test.shape[1:]),
                                               device=test.device, dtype=test.dtype)
                                   for _ in range(2))
        self._check(self._ring[0], test)
        if self._ring[0].dtype != test.dtype or self._ring[0].shape[1] != test.shape[1]:
            raise ValueError("frame size, device or dtype changed mid-clip; call reset()")
        # whole batches, then single frames: two shapes to compile, however the
        # caller cuts the clip
        size, total, i = _batch_frames(*test.shape[-2:]), test.shape[0], 0
        while i < total:
            stop = i + (size if total - i >= size else 1)
            out = []
            for j in range(i, stop):
                slot = self.frames % n
                for ring, new in zip(self._ring, (test, ref)):
                    # before the clip starts, its first frame has always been there
                    (ring[slot:slot + 1] if self.frames else ring).copy_(new[j:j + 1])
                out.append(_filter_pair(self._ring[0], self._ring[1], taps[slot]))
                self.frames += 1
            pair = out[0] if len(out) == 1 else tuple(torch.cat(t) for t in zip(*out))
            self._q.append(_pool_channels(_score_bands(*pair, self.ppd)))
            i = stop

    @torch.no_grad()
    def per_frame(self) -> torch.Tensor:
        """Each frame's own JOD, ``(T,)``.  The clip's score is not their mean."""
        if self.frames == 1:                        # upstream scores it as an image
            if self._codes is not None:
                x, y, L, d = self._codes
                return _native(x[:1], y[:1], L, d, dkl=_kept_as_dkl(x))
            return _image_jod(self._ring[0][:1], self._ring[1][:1], self.ppd)
        return _jod(torch.cat(self._q))

    @torch.no_grad()
    def score(self) -> torch.Tensor:
        if not self.frames:
            raise ValueError("no frames yet")
        return self.per_frame()[0] if self.frames == 1 else _clip_jod(torch.cat(self._q))


def _validate(x, y, data_range, dtype, crop_border):
    """``(x4, y4, data range, compute dtype)``, cropped, still code values."""
    x4, y4, L, _ = _prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {L!r}")
    wdt = _work_dtype(x4, dtype)
    if wdt not in (torch.float32, torch.float64):
        raise ValueError(f"cvvdp needs a float32 or float64 compute dtype, got {wdt}")
    if x4.shape[1] not in (1, 3):
        raise ValueError(f"cvvdp needs 1- or 3-channel RGB, got {x4.shape[1]} channels")
    if min(x4.shape[-2:]) < _MIN_SIDE:
        raise ValueError(f"cvvdp needs at least {_MIN_SIDE}x{_MIN_SIDE}, "
                         f"got {tuple(x4.shape[-2:])}")
    return x4, y4, L, wdt


def _prepare(x4, y4, d: CVVDPDisplay, L: float, wdt):
    """``(test, reference)`` DKL tensors of a validated pair; ``x4`` is the reference."""
    if x4.shape[1] == 1:
        x4, y4 = x4.expand(-1, 3, -1, -1), y4.expand(-1, 3, -1, -1)
    cols = _dkl_columns(d, x4.device, wdt)
    fn = _to_dkl
    if x4.shape[0] * x4.shape[2] * x4.shape[3] >= _COMPILE_MIN_PX:
        # elementwise only, so one dynamic entry serves every resolution
        d = d._replace(name="", ppd=0.0)            # neither matters here
        fn = _compiled_copy(_to_dkl, (d, wdt), x4, dynamic=True)
    return per_image_pair(lambda t: fn(t, 1.0 / L, d, cols, wdt), y4, x4)


def _check_clip(x, y) -> None:
    if x.shape != y.shape:
        raise ValueError(f"shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}")
    if x.ndim != 4:
        raise ValueError(f"a clip is (N,C,H,W), got shape {tuple(x.shape)}")


def _push_clip(st: CVVDPState, x, y, d: CVVDPDisplay, data_range, dtype, crop_border):
    """Feed code values to ``st``, never the whole clip in float at once."""
    _check_clip(x, y)
    if x.shape[0] and st.push_codes(*_validate(x, y, data_range, dtype, crop_border), d):
        return
    h, w = (max(1, s - 2 * int(crop_border)) for s in x.shape[-2:])
    n = _batch_frames(h, w)
    with _no_autocast(x):
        for i in range(0, x.shape[0], n):
            v = _validate(x[i:i + n], y[i:i + n], data_range, dtype, crop_border)
            st.push(*_prepare(*v[:2], d, *v[2:]))


def cvvdp(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    display: Union[str, dict, CVVDPDisplay] = "standard_4k",
    ppd: Optional[float] = None,
    fps: Optional[float] = None,
    data_range: Optional[float] = None,
    reduction: str = "mean",
    dtype: Optional[torch.dtype] = None,
    crop_border: int = 0,
) -> torch.Tensor:
    """ColorVideoVDP quality in JOD. Higher is better; 10 is identical.

    Parameters
    ----------
    x, y
        **Reference first**, then the test -- the reverse of ``pycvvdp``.
        ``(3,H,W)`` or ``(N,3,H,W)``, encoded the way the display expects
        (sRGB unless its ``colorspace`` says otherwise).  A 1-channel input is
        replicated to three.
    display
        The screen it is watched on: a name from
        :func:`available_cvvdp_displays`, a dict, or a :class:`CVVDPDisplay`.
        See :func:`cvvdp_display`.
    ppd
        Pixels per degree of visual angle, overriding the display's own.
    fps
        ``None`` -> ``N`` independent images.  A frame rate -> one clip, ``N``
        being time: adds the transient (flicker) channel and temporal pooling.
        Feed a long clip in chunks with :class:`frame_analytics.CVVDP`.
    data_range
        Input scale: 255 for uint8, 1.0 for floats unless given (1023 for
        10-bit code values).  For a *linear* display, the value that means
        1 cd/m^2.
    reduction
        ``"mean"`` -> a scalar: the batch mean, or the clip's score.
        ``"none"`` -> ``(N,)``, per image or per frame.  A clip's score pools
        the frames before the JOD mapping, so it is not the mean of these.
    dtype
        Compute dtype, float32 by default (upstream's).
    crop_border
        Drop this many pixels from every edge first.

    >>> fa.cvvdp(ref, dist)                                  # images, 4K monitor
    >>> fa.cvvdp(ref, dist, fps=24, display="standard_fhd")  # one clip
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if fps is not None and not fps > 0:
        raise ValueError(f"fps must be > 0 or None, got {fps!r}")
    d = cvvdp_display(display, ppd=ppd)
    if fps is None or x.ndim < 4 or x.shape[0] == 1:
        x4, y4, L, wdt = _validate(x, y, data_range, dtype, crop_border)
        if _iqa_native.usable(x4, y4, wdt):
            try:
                score = _native(x4, y4, L, d)
                if reduction == "none":
                    return score
                return score.mean() if score.shape[0] > 1 else score[0]
            except _iqa_native.Declined as exc:
                _iqa_native.warn_once("cvvdp", exc)
        test, ref = _prepare(x4, y4, d, L, wdt)
        with _no_autocast(ref):
            score = _image_jod(test, ref, d.ppd)
        return score if reduction == "none" else score.mean()

    if torch.is_grad_enabled() and (x.requires_grad or y.requires_grad):
        with _no_autocast(x):
            x4, y4, L, wdt = _validate(x, y, data_range, dtype, crop_border)
            both = _prepare(x4, y4, d, L, wdt)
            taps = _ring_taps(float(fps), x.device, both[0].dtype)
            n = taps.shape[0]
            wt, wr = (torch.cat([t[:1].expand(n - 1, -1, -1, -1), t]) for t in both)
            q = torch.cat([_pool_channels(_score_bands(
                *_filter_pair(wt[i:i + n], wr[i:i + n], taps[n - 1]), d.ppd))
                for i in range(x.shape[0])])
        return _jod(q) if reduction == "none" else _clip_jod(q)

    _check_clip(x, y)
    if x.shape[0]:
        x4, y4, L, wdt = _validate(x, y, data_range, dtype, crop_border)
        if _iqa_native.usable(x4, y4, wdt):
            try:
                q = _native(x4, y4, L, d, float(fps))
                return _jod(q) if reduction == "none" else _clip_jod(q)
            except _iqa_native.Declined as exc:
                _iqa_native.warn_once("cvvdp", exc)
    st = CVVDPState(fps, d.ppd)
    _push_clip(st, x, y, d, data_range, dtype, crop_border)
    return st.per_frame() if reduction == "none" else st.score()
