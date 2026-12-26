"""S-CIELab spatial colour difference (Zhang & Wandell 1996).

NCHW pipeline (no SciPy)::

    sRGB (NCHW) -> linear RGB -> XYZ (D65) -> opponent (Poirson & Wandell)
      -> per-channel separable Gaussian CSF filtering (PPD-scaled)
      -> XYZ -> CIELab -> per-pixel CIE76 delta-E -> mean aggregation.

Opponent matrix, CSF spreads (including the 7.0-degree achromatic lobe), the
``gauss.m`` halfwidth parametrisation, and the D65 white / ``xyz2lab.m``
constants follow the 1996 MATLAB implementation (see proposals/scielab.py).
Input conventions and compile policy follow :mod:`frame_analytics.functional`
(helpers reused): NCHW RGB, ``data_range`` inference, ``reduction`` in
``{"mean", "none"}``, float32 work dtype unless the input is float64, float64
final reduction.

A no-grad call at float32 precision runs the whole pipeline in one native
kernel (``csrc/iqa/scielab.{cpp,cu}``; on CUDA up to 66 pixels per degree).
Everything else takes the PyTorch path below.
"""

from __future__ import annotations

import ctypes
import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from . import _iqa_native
from . import functional as _F
from ._metric_utils import _PlaneCorr, per_image_pair, plane_conv
from .functional import set_compile_enabled

__all__ = [
    "scielab",
    "set_compile_enabled",
    "SCIELAB_CSF",
    "SCIELAB_OPP",
    "PPD_DEFAULT",
    "WHITE_D65",
    "SRGB_TO_XYZ",
]

#: Default viewing resolution, in pixels per degree of visual angle.
PPD_DEFAULT = 30.0

#: D65 reference white used by the original ``xyz2lab.m``.
WHITE_D65 = (95.05, 100.0, 108.88)

#: sRGB (linear, D65) -> XYZ, IEC 61966-2-1, for 0..1 inputs to 0..1 outputs
#: (scaled by 100 at use time to match the opponent matrix / Lab convention).
SRGB_TO_XYZ = (
    (0.4123907993, 0.3575843390, 0.1804807884),
    (0.2126390059, 0.7151686788, 0.0721923154),
    (0.0193308187, 0.1191947798, 0.9505321524),
)

#: XYZ (0..100) -> Poirson & Wandell opponent space; ``cmatrix('xyz2opp', 2)``.
#: Rows are (BW achromatic, RG red-green, BY blue-yellow).
SCIELAB_OPP = (
    (0.2787336, 0.7218031, -0.1065520),
    (-0.4487736, 0.2898056, 0.0771569),
    (0.0859513, -0.5899859, 0.5011089),
)

#: Per-opponent-channel CSF as ``(spread_deg, weight)`` pairs (normalised set).
SCIELAB_CSF: Tuple[Tuple[Tuple[float, float], ...], ...] = (
    ((0.05, 1.00327), (0.225, 0.114416), (7.0, -0.117686)),
    ((0.0685, 0.616725), (0.826, 0.383275)),
    ((0.092, 0.567885), (0.6451, 0.432115)),
)

#: ``2*sqrt(2*ln2)``: FWHM-to-sigma divisor for the ``gauss.m`` parametrisation.
_FWHM_TO_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))

_kernel_cache: dict = {}
_mat_cache: dict = {}


@torch.inference_mode(False)
def _colour_mats(dtype, device):
    """``(sRGB->XYZ 0..1, xyz2opp, opp2xyz, white)`` as device tensors."""
    key = (str(dtype), str(device))
    hit = _mat_cache.get(key)
    if hit is not None:
        return hit
    s = torch.tensor(SRGB_TO_XYZ, dtype=torch.float64)
    o = torch.tensor(SCIELAB_OPP, dtype=torch.float64)
    oi = torch.linalg.inv(o)
    wn = torch.tensor(WHITE_D65, dtype=torch.float64)
    mats = (s.to(dtype=dtype, device=device),
            o.to(dtype=dtype, device=device),
            oi.to(dtype=dtype, device=device),
            wn.to(dtype=dtype, device=device))
    _mat_cache[key] = mats
    return mats


def _front_rgb_to_opp(stacked01: torch.Tensor, S: torch.Tensor,
                      O: torch.Tensor) -> torch.Tensor:
    """Linearise (sRGB EOTF) and project to opponent space."""
    lo = stacked01 <= 0.04045
    lin = torch.where(lo, stacked01 / 12.92, ((stacked01 + 0.055) / 1.055).pow(2.4))
    xyz = torch.einsum("ij,njhw->nihw", S, lin) * 100.0
    return torch.einsum("ij,njhw->nihw", O, xyz)


def _use_fused() -> bool:
    """Env kill-switch: ``SCIELAB_FUSED=0`` runs the per-component reference path."""
    import os

    return os.environ.get("SCIELAB_FUSED", "1") != "0"


def _gauss_halfwidth_kernel(halfwidth_px: float, width: int,
                            dtype, device) -> torch.Tensor:
    """1-D Gaussian in the ``gauss.m`` halfwidth parametrisation."""
    alpha = 2.0 * math.sqrt(math.log(2.0)) / (halfwidth_px - 1.0)
    r = (width - 1) / 2.0
    coords = torch.arange(width, dtype=torch.float64, device=device) - r
    g = torch.exp(-(alpha * coords) ** 2)
    return (g / g.sum()).to(dtype=dtype)


def _component_width(halfwidth_px: float, max_width: int) -> int:
    """Odd support for one Gaussian: ``6*sigma`` tails, capped by the window."""
    if halfwidth_px <= 1.0 + 1e-9:
        return 1
    sigma = (halfwidth_px - 1.0) / _FWHM_TO_SIGMA
    w = int(math.ceil(6.0 * sigma)) * 2 + 1
    return max(1, min(w, max_width))


@torch.inference_mode(False)
def _csf_kernels(ppd: float, max_width: int, dtype, device):
    """Per-channel ``[(weight, kernel1d, pad)]`` lists (``pad == 0``: delta)."""
    key = (round(float(ppd), 6), max_width, str(dtype), str(device))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    chans = []
    for pairs in SCIELAB_CSF:
        comps = []
        for _s, _w in pairs:
            w = _component_width(_s * ppd, max_width)
            if w <= 1:
                k = None
            else:
                k = _gauss_halfwidth_kernel(_s * ppd, w, dtype, device)
            comps.append((_w, k, (w - 1) // 2))
        chans.append(comps)
    _kernel_cache[key] = chans
    return chans


def _support_width(ppd: float, h: int, w: int, cap: int = 255) -> int:
    """Odd filter support covering one degree of visual angle."""
    width = int(math.ceil(ppd / 2.0)) * 2 - 1
    width = max(width, 1)
    width = min(width, cap)
    side = min(h, w)
    if width > side:
        width = side if side % 2 else side - 1
    return max(width, 1)


def _separable_crop(padded: torch.Tensor, k: torch.Tensor, trim: int,
                    h: int, w: int) -> torch.Tensor:
    """Horizontal + vertical valid pass, then center-crop ``trim`` px (a view)."""
    kh = k.view(1, 1, 1, -1)
    kv = k.view(1, 1, -1, 1)
    # plane_conv: single-plane batches; cuDNN's backward picked TF32 kernels
    # here (slow, and ~1e-4 gradient error) -- see _metric_utils.
    with _F._no_autocast(padded):
        out = plane_conv(padded, kh)
        out = plane_conv(out, kv)
    if trim:
        out = out.narrow(2, trim, h).narrow(3, trim, w)
    return out


def _filter_stacked(opp: torch.Tensor, ppd: float) -> torch.Tensor:
    """CSF-filter the stacked ``(2N,3,H,W)`` opponent pair, separably."""
    _, _, h, w = opp.shape
    max_width = _support_width(ppd, h, w)
    comps = _csf_kernels(ppd, max_width, opp.dtype, opp.device)
    outs = []
    for c in range(3):
        raw = opp[:, c:c + 1]
        chan = comps[c]
        P = max(p for _, _, p in chan)
        padded = F.pad(raw, (P, P, P, P), mode="reflect") if P else raw
        acc = None
        for weight, k, p in chan:
            if k is None:
                f = raw
            else:
                f = _separable_crop(padded, k, P - p, h, w)
            acc = weight * f if acc is None else acc + weight * f
        outs.append(acc if acc is not None else raw)
    return torch.cat(outs, dim=1)


def _labs_of_pair(f1: torch.Tensor, f2: torch.Tensor, Minv: torch.Tensor,
                  white: torch.Tensor):
    """Filtered opponent halves -> ``(Lab1, Lab2)``; ``xyz2lab.m`` formula."""
    xyz1 = torch.einsum("ij,njhw->nihw", Minv, f1)
    xyz2 = torch.einsum("ij,njhw->nihw", Minv, f2)
    return _to_lab(xyz1, white), _to_lab(xyz2, white)


def _to_lab(xyz: torch.Tensor, white: torch.Tensor) -> torch.Tensor:
    t = (xyz / white.view(1, 3, 1, 1)).clamp_min(0.0)
    thr = 0.008856
    f = torch.where(t > thr, t.clamp_min(thr).pow(1.0 / 3.0),
                    7.787 * t + 16.0 / 116.0)
    fx, fy, fz = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    y = t[:, 1:2]
    L = torch.where(y > thr, 116.0 * fy - 16.0, 903.3 * y)
    return torch.cat([L, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)


def _delta_map(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    return _F._safe_sqrt((lab1 - lab2).pow(2).sum(dim=1, keepdim=True))


def _epi_lab_map(f1, f2, Minv, white):
    lab1, lab2 = _labs_of_pair(f1, f2, Minv, white)
    return _delta_map(lab1, lab2)


def _epi_lab_per_image(f1, f2, Minv, white):
    lab1, lab2 = _labs_of_pair(f1, f2, Minv, white)
    return _delta_map(lab1, lab2).reshape(lab1.shape[0], -1).mean(
        dim=1, dtype=torch.float64)


def _epi_lab_mean(f1, f2, Minv, white):
    lab1, lab2 = _labs_of_pair(f1, f2, Minv, white)
    return _delta_map(lab1, lab2).mean(dtype=torch.float64)


# --------------------------------------------------------------------------- #
# fused path (default): every CSF component of the call in one filter stage
#
# Every component of every opponent channel filters the same reflect-padded
# frame. The compiled front writes the three padded opponent planes once; one
# row stage and one column stage apply the seven 1-D kernels (one per
# component: three for the achromatic channel, two each for RG and BY at the
# default table), each zero-extended to the widest support (a width-1 delta
# becomes a centred unit tap); one compiled region forms the weighted
# component sums, XYZ and Lab of each image, a second the delta-E (see
# "Identical inputs" below for why they are two), and the float64 pooling
# follows, eager.
# The reflect pad of the larger radius starts with every smaller one and zero
# taps add exact zeros,
# so each component is the per-component ``_separable_crop`` sum (float
# rounding only from summation order).
#
# Compiled on CUDA, the filters are shifted multiply-adds in their own
# regions (see _filt). Otherwise -- CPU, compile off, or any eager fallback --
# they are depthwise convolutions over a component-expanded stack (oneDNN
# channels-last on CPU), and only the pointwise front and tail are compiled.
#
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
# --------------------------------------------------------------------------- #

@torch.inference_mode(False)
def _fused_banks(ppd: float, h: int, w: int, dtype, device):
    """``(bank (C, K), P, source channel, weight and tap span per component)``."""
    max_width = _support_width(ppd, h, w)
    key = ("fused", round(float(ppd), 6), max_width, str(dtype), str(device))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    comps = _csf_kernels(ppd, max_width, torch.float64, device)
    P = max(p for chan in comps for _, _, p in chan)
    taps, src, wts, spans = [], [], [], []
    for c, chan in enumerate(comps):
        for weight, k, p in chan:
            if k is None:
                k = torch.ones(1, dtype=torch.float64, device=device)
            taps.append(F.pad(k, (P - p, P - p)))
            src.append(c)
            wts.append(float(weight))
            spans.append((P - p, P + p))
    bank = torch.stack(taps).to(dtype=dtype).contiguous()
    out = (bank, P, tuple(src), tuple(wts), tuple(spans))
    _kernel_cache[key] = out
    return out


def _fused_front(stacked: torch.Tensor, L: float, S: torch.Tensor, O: torch.Tensor,
                 P: int):
    """sRGB stack -> reflect-padded opponent planes.

    ``_front_rgb_to_opp`` per plane: no einsum, which inside a compiled region
    stays an extern batched GEMM and splits the fusion.
    """
    v = (stacked / L).clamp(0.0, 1.0)
    lin = []
    for i in range(3):
        c = v[:, i:i + 1]
        lin.append(torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055).pow(2.4)))
    xyz = [(S[i, 0] * lin[0] + S[i, 1] * lin[1] + S[i, 2] * lin[2]) * 100.0
           for i in range(3)]
    st = torch.cat([O[i, 0] * xyz[0] + O[i, 1] * xyz[1] + O[i, 2] * xyz[2]
                    for i in range(3)], dim=1)
    if P:
        st = F.pad(st, (P, P, P, P), mode="reflect")
    return st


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


def _rows_stage(st: torch.Tensor, bank: torch.Tensor, src: tuple,
                spans: tuple) -> torch.Tensor:
    return _filt(st, bank, src, spans, -1, True)


def _opp_sum(comps, src: tuple, wts: tuple):
    """Filtered component planes -> the three CSF-filtered opponent planes
    (``_filter_stacked``'s weighted accumulation, same order)."""
    opp = []
    for c in range(3):
        acc = None
        for i, (s_, wt) in enumerate(zip(src, wts)):
            if s_ != c:
                continue
            term = wt * comps[i]
            acc = term if acc is None else acc + term
        opp.append(acc)
    return tuple(opp)


def _opp_lab(opp, Minv, white):
    """Filtered opponent planes of one image batch -> CIELab ``(L, a, b)``
    planes (``_labs_of_pair`` and ``_to_lab``, per plane). Returned, not
    differenced here (see "Identical inputs" above).

    Its own region, apart from the column filters: in one region, each of
    the three Lab outputs re-ran all seven 29-tap column filters (7.5 ms per
    image at 1080p instead of ~0.3).
    """
    thr = 0.008856
    t = [((Minv[i, 0] * opp[0] + Minv[i, 1] * opp[1] + Minv[i, 2] * opp[2])
          / white[i]).clamp_min(0.0) for i in range(3)]
    f = [torch.where(ti > thr, ti.clamp_min(thr).pow(1.0 / 3.0),
                     7.787 * ti + 16.0 / 116.0) for ti in t]
    Lv = torch.where(t[1] > thr, 116.0 * f[1] - 16.0, 903.3 * t[1])
    return Lv, 500.0 * (f[0] - f[1]), 200.0 * (f[1] - f[2])


def _lab_delta(lab1, lab2) -> torch.Tensor:
    """Two ``(L, a, b)`` plane triples -> ``(N, 1, H, W)`` CIE76 delta-E map
    (``_delta_map``'s sum order); exactly 0 where they are equal."""
    return _F._safe_sqrt((lab1[0] - lab2[0]).pow(2) + (lab1[1] - lab2[1]).pow(2)
                         + (lab1[2] - lab2[2]).pow(2))


def _cols_opp(rows_out, bank, spans: tuple, src: tuple, wts: tuple):
    comps = _filt(rows_out, bank, tuple(range(bank.shape[0])), spans, -2, False)
    return _opp_sum(comps, src, wts)


def _dw(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Depthwise valid correlation; input-gradient via :class:`_PlaneCorr`
    (saves only the bank, not the padded input ``F.conv2d`` would keep)."""
    c = x.shape[1]
    with _F._no_autocast(x):
        if x.requires_grad and torch.is_grad_enabled():
            return _PlaneCorr.apply(x, w, (0, 0), c)
        return F.conv2d(x, w, groups=c)


#: Per device type: whether compiled regions filter by shifted multiply-adds
#: (else depthwise convolutions, as eager calls always do).
_FUSE_SHIFTS = {"cuda": True, "cpu": False}


def _dyn(fn, key: str, device_type: str):
    """Compiled with ``dynamic=True``: these regions are pointwise (the
    pooling stays outside), so a dynamic kernel costs nothing, and a new
    resolution or batch size does not spend one of Dynamo's per-function
    recompiles -- after the limit a region runs eagerly."""
    return _F._maybe_compile(fn, f"scielab:{key}:{device_type}", dynamic=True)


def _scielab_fused(x4, y4, L: float, ppd: float, wdt, S, O, Minv, white, mode: int):
    dev = x4.device
    dts = dev.type
    n, _, h, w = x4.shape
    bank, P, src, wts, spans = _fused_banks(ppd, h, w, wdt, dev)
    shifts = _FUSE_SHIFTS.get(dts, False)
    front = _dyn(_fused_front, "fused_front", dts)
    xw, yw = x4.to(wdt), y4.to(wdt)
    # With shifts, the row stage is its own compiled region: inside one graph
    # Inductor would inline the front into every tap. Without, the filters
    # are convolutions and stay outside compiled regions.
    rstage = _dyn(_rows_stage, "rows", dts) if shifts else _rows_stage
    lab = _dyn(_opp_lab, "lab", dts)
    cols_opp = _dyn(_cols_opp, "cols_opp", dts) if shifts else None
    osum = None if shifts else _dyn(_opp_sum, "opp", dts)

    def side(img):
        # One image through every stage. Never a stacked [x; y] call: a
        # compiled region can round the two halves of a stack differently
        # (FMA contraction, vector tails -- measured on CPU and on CUDA), and
        # then scielab(x, x) is not 0 and its gradient not 0 at the optimum.
        st = front(img, L, S, O, P)
        r = rstage(st, bank, src, spans)
        del st
        if shifts:
            opp = cols_opp(r, bank, spans, src, wts)
        else:
            comps = _filt(r, bank, tuple(range(bank.shape[0])), spans, -2, False)
            opp = osum(list(comps), src, wts)
        del r
        return lab(opp, Minv, white)

    with _F._no_autocast(xw):
        lab1, lab2 = per_image_pair(side, xw, yw)
        del xw, yw
        d = _dyn(_lab_delta, "delta", dts)(lab1, lab2)
    if mode == 0:
        return d
    if mode == 1:
        return d.reshape(n, -1).mean(dim=1, dtype=torch.float64)
    return d.mean(dtype=torch.float64)


@torch.inference_mode(False)
def _native_taps(ppd: float, h: int, w: int):
    """``(R, r0, r3, r5, taps)`` for the kernels: the fused bank as one-sided host
    doubles, 7 row then 7 column filters, the latter times their weight."""
    key = ("native", round(ppd, 6), _support_width(ppd, h, w))
    hit = _kernel_cache.get(key)
    if hit is None:
        bank, P, src, wts, spans = _fused_banks(ppd, h, w, torch.float64, "cpu")
        if src != (0, 0, 0, 1, 1, 2, 2):
            raise _iqa_native.Declined("scielab: not the standard CSF layout")
        half = bank[:, P:]
        flat = torch.cat([half, half * torch.tensor(wts, dtype=torch.float64)[:, None]])
        flat = flat.flatten().tolist()
        r0, r3, r5 = ((spans[c][1] - spans[c][0]) // 2 for c in (0, 3, 5))
        hit = (P, r0, r3, r5, (ctypes.c_double * len(flat))(*flat))
        _kernel_cache[key] = hit
    return hit


def _native(x4, y4, L: float, ppd: float) -> torch.Tensor:
    """The fused kernel: ``(N + 1,)`` float64, the per-image means and their mean."""
    R, r0, r3, r5, taps = _native_taps(ppd, x4.shape[2], x4.shape[3])
    x4, y4, code, (n, _, h, w), strides = _iqa_native.pair(x4, y4)
    out = torch.empty(n + 1, dtype=torch.float64, device=x4.device)
    run = _iqa_native.call_ws if x4.is_cuda else _iqa_native.call
    run(x4, "scielab", "ppi iii lll d iiii pp", x4, y4, code, n, h, w, *strides,
        1.0 / L, R, r0, r3, r5, ctypes.addressof(taps), out)
    return out


def scielab(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    ppd: float = PPD_DEFAULT,
    pixels_per_degree: Optional[float] = None,
    reduction: str = "mean",
    return_map: bool = False,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """S-CIELab colour difference (Zhang & Wandell 1996). Higher is worse.

    ``ppd`` (alias ``pixels_per_degree``) scales every CSF spread
    (``spread_px = spread_deg * ppd``).
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if pixels_per_degree is not None:
        ppd = pixels_per_degree
    if not ppd or ppd <= 0:
        raise ValueError(f"ppd must be > 0, got {ppd}")
    x4, y4 = _F._check_pair(x, y)
    if x4.shape[1] != 3:
        raise ValueError(f"scielab needs RGB input, got {x4.shape[1]} channels")
    L = float(data_range) if data_range is not None else _F._infer_data_range(x4)
    wdt = _F._work_dtype(x4, dtype)
    if _use_fused() and not return_map and _iqa_native.usable(x4, y4, wdt):
        try:
            out = _native(x4, y4, L, float(ppd))
            return out[:-1] if reduction == "none" else out[-1]
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("S-CIELAB", exc)
    S, O, Minv, white = _colour_mats(wdt, x4.device)
    if _use_fused():
        mode = 0 if return_map else (1 if reduction == "none" else 2)
        out = _scielab_fused(x4, y4, L, float(ppd), wdt, S, O, Minv, white, mode)
        return out if return_map else (out if reduction == "none" else out.mean())

    # SCIELAB_FUSED=0: the reference per-component pipeline.
    stacked = torch.cat([x4, y4], dim=0).to(wdt) / L
    front = _F._maybe_compile(_front_rgb_to_opp, "scielab:front")
    with _F._no_autocast(stacked):
        opp = front(stacked.clamp(0.0, 1.0), S, O)
    filt = _filter_stacked(opp, float(ppd))
    n = x4.shape[0]
    f1, f2 = filt[:n], filt[n:]

    if return_map:
        epi = _F._maybe_compile(_epi_lab_map, "scielab:epi_map")
    elif reduction == "none":
        epi = _F._maybe_compile(_epi_lab_per_image, "scielab:epi_per")
    else:
        epi = _F._maybe_compile(_epi_lab_mean, "scielab:epi_mean")
    with _F._no_autocast(f1):
        out = epi(f1, f2, Minv, white)
    return out if return_map else (out if reduction == "none" else out.mean())
