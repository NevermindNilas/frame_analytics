"""Feature Similarity Index (FSIM / FSIMc), Zhang et al. 2011.

Scoring without gradients runs in one native kernel per device
(``csrc/iqa/fsim.cu``, ``fsim.cpp``). The PyTorch formulation in this module,
built on :mod:`frame_analytics.functional`, is their reference and serves
gradients, float64, ``return_map`` and installations without a compiler.

Spec (preserved from ``proposals/fsim.py``):

* phase-congruency PC2 global ratio (``sum_o Energy_o / sum_o sumAn_o``),
  no per-orientation normalisation, no spread weighting;
* ``F = max(1, floor(min(H,W)/256 + 0.5))`` zero-padded box-mean downsample
  (MATLAB round-half-away) on Y (and I/Q for FSIMc);
* Scharr gradients (``[3,10,3]/16`` separable) on downsampled luma;
* ``T1 = 0.85`` verbatim, ``T2 = 160`` (0..255 units);
* FSIMc chroma term ``real((S_I * S_Q)^lambda)``, ``T3 = T4 = 200``,
  ``lambda = 0.03``;
* flat images (zero PC weight) pool to NaN per spec, never a fallback.

Higher is better, 1.0 is identical (non-flat).
"""

from __future__ import annotations

import ctypes
import functools
import math
import types
from typing import Optional

import torch
import torch.nn.functional as F

from . import _iqa_native
from . import functional as _fn

__all__ = ["fsim", "fsimc"]

_T1 = 0.85
_T2 = 160.0
_T3 = 200.0
_T4 = 200.0
_LAMBDA = 0.03

_LP_CUTOFF = 0.45
_LP_SHARPNESS = 15
_NOISE_K = 2.0
_PC_NOISE_SCALE = 1.7

_NSCALE = 4
_NORIENT = 4
_MIN_WAVE = 6.0
_MULT = 2.0
_SIGMA_ONF = 0.55
_DTHETA_ON_SIGMA = 1.2
_PC_EPS = 1e-4

_YIQ = ((0.299, 0.587, 0.114),
        (0.596, -0.274, -0.322),
        (0.211, -0.523, 0.312))


def _to_yiq(x: torch.Tensor):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    m = _YIQ
    return (m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b)


_scharr1d_cache: dict = {}


@torch.inference_mode(False)
def _scharr1d(device, dtype):
    key = (str(device), dtype)
    k = _scharr1d_cache.get(key)
    if k is None:
        diff = torch.tensor([1.0, 0.0, -1.0], dtype=dtype, device=device)
        smooth = torch.tensor([3.0, 10.0, 3.0], dtype=dtype, device=device) / 16.0
        k = (diff.view(1, 1, 1, 3), smooth.view(1, 1, 1, 3),
             diff.view(1, 1, 3, 1), smooth.view(1, 1, 3, 1))
        _scharr1d_cache[key] = k
    return k


def _gradient_magnitude_stacked(gray: torch.Tensor) -> torch.Tensor:
    hd, hs, vd, vs = _scharr1d(gray.device, gray.dtype)
    with _fn._no_autocast(gray):
        gx = F.conv2d(F.conv2d(gray, vs, padding=(1, 0)), hd, padding=(0, 1))
        gy = F.conv2d(F.conv2d(gray, hs, padding=(0, 1)), vd, padding=(1, 0))
    return torch.sqrt(gx * gx + gy * gy)


_planes_cache: dict = {}
_noise_cache: dict = {}


@torch.inference_mode(False)
def _planes(h: int, w: int, device, dtype):
    key = (h, w, str(device), dtype)
    p = _planes_cache.get(key)
    if p is None:
        fy = torch.fft.fftfreq(h, d=1.0).to(device=device, dtype=dtype)
        fx = torch.fft.fftfreq(w, d=1.0).to(device=device, dtype=dtype)
        yy, xx = torch.meshgrid(fy, fx, indexing="ij")
        radius = torch.sqrt(xx * xx + yy * yy)
        angle = torch.atan2(-yy, xx)
        lp = 1.0 / (1.0 + (radius / _LP_CUTOFF) ** (2 * _LP_SHARPNESS))
        log_radius = torch.log(radius.clamp_min(1e-9))
        log_sigma = math.log(_SIGMA_ONF)
        radial = []
        for s in range(_NSCALE):
            fo = 1.0 / (_MIN_WAVE * (_MULT ** s))
            lg = torch.exp(-((log_radius - math.log(fo)) ** 2)
                           / (2.0 * log_sigma ** 2))
            lg[radius == 0] = 0.0
            radial.append(lg * lp)
        radial = torch.stack(radial)
        theta_sigma = math.pi / _NORIENT / _DTHETA_ON_SIGMA
        spreads = []
        for o in range(_NORIENT):
            orient = o * math.pi / _NORIENT
            delta = angle - orient
            d = torch.atan2(delta.sin(), delta.cos()).abs()
            spreads.append(torch.exp(-(d * d) / (2.0 * theta_sigma * theta_sigma)))
        spreads = torch.stack(spreads)
        p = (radial, spreads)
        _planes_cache[key] = p
    return p


_bank_cache: dict = {}


@torch.inference_mode(False)
def _banks(h: int, w: int, device, dtype):
    """Per-orientation filter banks ``radial * spreads[o]``, ``(NORIENT,
    NSCALE, h, w)``: the same products the per-call code formed, built once
    per size / device / dtype."""
    key = (h, w, str(device), dtype)
    b = _bank_cache.get(key)
    if b is None:
        radial, spreads = _planes(h, w, device, dtype)
        b = torch.stack([radial * spreads[o] for o in range(_NORIENT)])
        _bank_cache[key] = b
    return b


@torch.inference_mode(False)
def _noise_scalars(h: int, w: int, device, dtype):
    key = (h, w, str(device), dtype)
    n = _noise_cache.get(key)
    if n is None:
        radial, spreads = _planes(h, w, device, dtype)
        em, s2, cc = [], [], []
        for o in range(_NORIENT):
            hbank = radial * spreads[o]
            em.append((hbank[0] * hbank[0]).sum())
            # FeatureSIM.m estimates cross-scale noise from the real spatial
            # impulse responses, not the complete frequency-domain energy.
            impulse = torch.fft.ifft2(hbank).real * math.sqrt(h * w)
            s2.append((impulse * impulse).sum())
            g = impulse.reshape(_NSCALE, -1)
            cc.append(((g.sum(dim=0) ** 2).sum() - (g * g).sum()) / 2.0)
        n = (torch.stack(em), torch.stack(s2), torch.stack(cc))
        _noise_cache[key] = n
    return n


def _median_rows(samples: torch.Tensor) -> torch.Tensor:
    """``samples.quantile(0.5, dim=1)`` (MATLAB's median: the mean of the
    two middle values for an even count).

    CUDA: quantile is a full sort plus a per-row NaN scan; the same sort and
    ``lerp`` of the two middle order statistics without the scan measured
    2.2x faster, with identical values and gradients (ties included). A NaN
    anywhere in the map makes every FFT response NaN anyway. CPU keeps
    quantile, whose selection kernel was 4.6x faster than a sort there.
    """
    if not samples.is_cuda:
        return samples.quantile(0.5, dim=1)
    n = samples.shape[1]
    srt = samples.sort(dim=1).values
    lo = srt[:, (n - 1) // 2]
    if n % 2:
        return lo
    return torch.lerp(lo, srt[:, n // 2], 0.5)


def _noise_threshold(a0: torch.Tensor, em: torch.Tensor, s2: torch.Tensor,
                     cc: torch.Tensor, orient: int) -> torch.Tensor:
    m = a0.shape[0]
    samples = (a0 * a0).reshape(m, -1)
    # MATLAB's median averages the middle two values for an even-sized map.
    median_e2 = _median_rows(samples)
    npow = (median_e2 / math.log(2.0)) / em[orient]
    e2 = npow * (2.0 * s2[orient] + 4.0 * cc[orient])
    tau = torch.sqrt(e2 / 2.0)
    emean = tau * math.sqrt(math.pi / 2.0)
    esigma = torch.sqrt((2.0 - math.pi / 2.0) * tau * tau)
    return ((emean + _NOISE_K * esigma) / _PC_NOISE_SCALE).view(m, 1, 1)


def _downsample_factor(h: int, w: int) -> int:
    return max(1, math.floor(min(h, w) / 256.0 + 0.5))


def _matlab_box_down(t: torch.Tensor, f: int) -> torch.Tensor:
    p_top = f - 1 - f // 2
    p_bot = f // 2
    y = F.avg_pool2d(F.pad(t, (p_top, p_bot, p_top, p_bot)), f, stride=1)
    return y[:, :, ::f, ::f]


_PC_BATCHED_MAX_STACKED = 2 * 512 * 512
_PC_CHUNK = 1


def _pc_orient_block(vr: torch.Tensor):
    """One orientation's even/odd responses -> ``(energy, sum_an, a0)``.

    ``vr`` is ``view_as_real`` of the ``(m, NSCALE, h, w)`` complex filter
    responses. One compiled pointwise region (it was ~15 eager kernels per
    orientation); scale sums accumulate in scale order, as before.
    """
    e = vr[..., 0]
    od = vr[..., 1]
    sum_e = e[:, 0] + e[:, 1] + e[:, 2] + e[:, 3]
    sum_o = od[:, 0] + od[:, 1] + od[:, 2] + od[:, 3]
    xenergy = torch.sqrt(sum_e * sum_e + sum_o * sum_o) + _PC_EPS
    mean_e = sum_e / xenergy
    mean_o = sum_o / xenergy
    energy_o = None
    sum_an = None
    a0 = None
    for s in range(_NSCALE):
        es, os = e[:, s], od[:, s]
        t = es * mean_e + os * mean_o - (es * mean_o - os * mean_e).abs()
        an_s = torch.sqrt(es * es + os * os)
        energy_o = t if energy_o is None else energy_o + t
        sum_an = an_s if sum_an is None else sum_an + an_s
        if s == 0:
            a0 = an_s
    return energy_o, sum_an, a0


def _pc_orient_step(vr: torch.Tensor, em: torch.Tensor, s2: torch.Tensor,
                    cc: torch.Tensor, e_acc, a_acc, block=_pc_orient_block):
    """One orientation: responses -> noise-thresholded energy and amplitude
    sums added onto the accumulators (``None`` for the first orientation;
    accumulating from the first term equals accumulating onto zeros, as
    ``0 + t`` is exact). Compiled as one region: the block, the threshold's
    scalar chain and the accumulation were ~25 separate kernels."""
    energy_o, sum_an, a0 = block(vr)
    # em / s2 / cc: this orientation's 0-d noise scalars (tensors, so the
    # four orientations share one compiled graph).
    thresh = _noise_threshold(a0, em.view(1), s2.view(1), cc.view(1), 0)
    term = (energy_o - thresh).clamp_min(0.0)
    if e_acc is None:
        return term, sum_an
    return e_acc + term, a_acc + sum_an


_noise_split_cache: dict = {}


@torch.inference_mode(False)
def _noise_scalars_split(h: int, w: int, device, dtype):
    """:func:`_noise_scalars` as per-orientation, non-view 0-d tensors."""
    key = (h, w, str(device), dtype)
    hit = _noise_split_cache.get(key)
    if hit is None:
        em, s2, cc = _noise_scalars(h, w, device, dtype)
        hit = tuple([t[o].clone() for o in range(_NORIENT)] for t in (em, s2, cc))
        _noise_split_cache[key] = hit
    return hit


_step_variants: dict = {}


def _step_variant(gray: torch.Tensor):
    """A compiled copy of :func:`_pc_orient_step` per (grad mode, dtype,
    device): Dynamo keys its cache and recompile limit on the code object."""
    grad = torch.is_grad_enabled() and gray.requires_grad
    key = (grad, gray.dtype, gray.device.type)
    c = _step_variants.get(key)
    if c is None:
        fn = _pc_orient_step
        name = f"_pc_orient_step_{'g' if grad else 'i'}_{str(gray.dtype)[6:]}_{gray.device.type}"
        code = fn.__code__.replace(co_name=name)
        if hasattr(code, "co_qualname"):
            code = code.replace(co_qualname=name)
        clone = types.FunctionType(code, fn.__globals__, name, fn.__defaults__,
                                   fn.__closure__)
        c = _fn._maybe_compile(clone, "fsim:" + name)
        _step_variants[key] = c
    return c


def _phase_congruency_stacked(gray: torch.Tensor,
                              pc_mode: str = "auto",
                              compile_grad: bool = True) -> torch.Tensor:
    if pc_mode not in ("auto", "batched", "chunked"):
        raise ValueError(f"pc_mode must be 'auto', 'batched' or 'chunked', "
                         f"got {pc_mode!r}")
    m, _, h, w = gray.shape
    # Batch as many images per pass as the memory budget allows (it was
    # all-or-one-at-a-time: 8 one-image passes at 4x1080p, CPU-bound on
    # launches). The per-image work is independent; peak memory stays at
    # the budget that "auto" already allowed for one batched pass.
    per_pass = max(1, _PC_BATCHED_MAX_STACKED // (h * w))
    if pc_mode == "batched":
        per_pass = m
    elif pc_mode == "chunked":
        per_pass = _PC_CHUNK
    banks = _banks(h, w, gray.device, gray.dtype)
    em_o, s2_o, cc_o = _noise_scalars_split(h, w, gray.device, gray.dtype)
    spec = torch.fft.fft2(gray.squeeze(1))

    chunks = [(i, min(i + per_pass, m)) for i in range(0, m, per_pass)]
    # AOT autograd has no double backward. The map path (return_map=True) has
    # always been eager end to end, so gradient penalties through it work;
    # with autograd recording it keeps the eager step (compile_grad=False).
    if (not compile_grad and torch.is_grad_enabled() and gray.requires_grad):
        step = _pc_orient_step
    elif gray.is_cuda:
        step = _step_variant(gray)
    else:
        # CPU: only the pointwise block compiled, as before (quantile has no
        # Inductor lowering; inside a compiled graph it falls back anyway).
        step = functools.partial(
            _pc_orient_step,
            block=_fn._maybe_compile(_pc_orient_block, "fsim:pc_orient"))
    e_parts, a_parts = [], []
    for (lo, hi) in chunks:
        sp = spec[lo:hi].unsqueeze(1)
        e_acc = a_acc = None
        for o in range(_NORIENT):
            # complex * real bank: the same values as multiplying by the bank
            # cast to complex (b*0 terms are exact zeros), minus a cast kernel
            # and a complex temporary per orientation.
            r = torch.fft.ifft2(sp * banks[o].unsqueeze(0))
            e_acc, a_acc = step(torch.view_as_real(r), em_o[o], s2_o[o], cc_o[o],
                                e_acc, a_acc)
        e_parts.append(e_acc)
        a_parts.append(a_acc)
    if len(chunks) == 1:
        energy_all, an_all = e_parts[0], a_parts[0]
    else:
        energy_all, an_all = torch.cat(e_parts), torch.cat(a_parts)
    return (torch.where(an_all > 0, energy_all / an_all,
                        torch.zeros((), device=gray.device,
                                    dtype=gray.dtype)).unsqueeze(1))


def _chroma_factor(si: torch.Tensor, sq: torch.Tensor) -> torch.Tensor:
    base = si * sq
    mag = torch.pow(base.abs(), _LAMBDA)
    return torch.where(base < 0, mag * math.cos(math.pi * _LAMBDA), mag)


def _pool(numer_sum, denom_sum):
    nan = torch.full_like(denom_sum, float("nan"))
    return torch.where(denom_sum > 0, numer_sum / denom_sum.clamp_min(1e-300),
                       nan)


def _epi_gray(pc1, pc2, g1, g2):
    spc = (2.0 * pc1 * pc2 + _T1) / (pc1 * pc1 + pc2 * pc2 + _T1)
    sg = (2.0 * g1 * g2 + _T2) / (g1 * g1 + g2 * g2 + _T2)
    sl = spc * sg
    pcm = torch.maximum(pc1, pc2)
    num = (sl * pcm).sum(dim=(1, 2, 3), dtype=torch.float64)
    den = pcm.sum(dim=(1, 2, 3), dtype=torch.float64)
    return _pool(num, den)


def _epi_chroma(pc1, pc2, g1, g2, i1, i2, q1, q2):
    spc = (2.0 * pc1 * pc2 + _T1) / (pc1 * pc1 + pc2 * pc2 + _T1)
    sg = (2.0 * g1 * g2 + _T2) / (g1 * g1 + g2 * g2 + _T2)
    si = (2.0 * i1 * i2 + _T3) / (i1 * i1 + i2 * i2 + _T3)
    sq = (2.0 * q1 * q2 + _T4) / (q1 * q1 + q2 * q2 + _T4)
    sl = spc * sg * _chroma_factor(si, sq)
    pcm = torch.maximum(pc1, pc2)
    num = (sl * pcm).sum(dim=(1, 2, 3), dtype=torch.float64)
    den = pcm.sum(dim=(1, 2, 3), dtype=torch.float64)
    return _pool(num, den)


def _sim_map_gray(pc1, pc2, g1, g2):
    spc = (2.0 * pc1 * pc2 + _T1) / (pc1 * pc1 + pc2 * pc2 + _T1)
    sg = (2.0 * g1 * g2 + _T2) / (g1 * g1 + g2 * g2 + _T2)
    return spc * sg


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/fsim.cu, csrc/iqa/fsim.cpp
# --------------------------------------------------------------------------- #

def _iqa_fft_roots(n: int, device) -> torch.Tensor:
    """FFT roots ``exp(-2 pi i k / n)``, ``(n, 2)`` float64. On CUDA some
    lengths have a two-radix kernel whose table is laid out by butterfly."""
    k = torch.arange(n, dtype=torch.float64)
    if device.type == "cuda":
        r1 = _iqa_native.raw("cuda", "fft_radix", "i")(n)
        if r1:
            k = (torch.arange(r1).view(-1, 1) * torch.arange(n // r1)).reshape(-1).double()
    a = -2.0 * math.pi * k / n
    return torch.stack([a.cos(), a.sin()], dim=1)


_native_cache: dict = {}


@torch.inference_mode(False)
def _native_tables(h: int, w: int, device):
    """``(radial, spread, twh, tww, noise)`` for an ``h x w`` spectrum.

    The filters on the quarter plane, ``radial[scale, |fy|, |fx|] / (h * w)``
    and ``spread[k, |fy|, |fx|]`` for the eight directions ``k * 45`` degrees
    (axes reversed on CUDA); FFT roots (CUDA); and per orientation the factor
    that takes ``sqrt(median |a0|^2)`` to the noise threshold. Built in
    float64.
    """
    key = (h, w, str(device))
    hit = _native_cache.get(key)
    if hit is not None:
        return hit
    cpu, f64 = torch.device("cpu"), torch.float64
    keep = (h, w, "cpu", f64) in _planes_cache, (h, w, "cpu", f64) in _noise_cache
    radial, _ = _planes(h, w, cpu, f64)
    em, s2, cc = _noise_scalars(h, w, cpu, f64)
    noise = torch.sqrt((2.0 * s2 + 4.0 * cc) / em / math.log(2.0) / 2.0) * (
        math.sqrt(math.pi / 2.0) + _NOISE_K * math.sqrt(2.0 - math.pi / 2.0)) / _PC_NOISE_SCALE
    hq, wq = h // 2 + 1, w // 2 + 1
    radial = radial[:, :hq, :wq] / (h * w)
    fy = torch.arange(hq, dtype=f64).view(-1, 1) / h
    fx = torch.arange(wq, dtype=f64).view(1, -1) / w
    delta = (torch.atan2(fy, fx).unsqueeze(0)
             - torch.arange(2 * _NORIENT, dtype=f64).view(-1, 1, 1) * math.pi / _NORIENT)
    d = torch.atan2(delta.sin(), delta.cos())
    theta_sigma = math.pi / _NORIENT / _DTHETA_ON_SIGMA
    spread = torch.exp(-(d * d) / (2.0 * theta_sigma * theta_sigma))

    if device.type == "cuda":
        tables = (radial.permute(2, 1, 0), spread.permute(2, 1, 0),
                  _iqa_fft_roots(h, device), _iqa_fft_roots(w, device))
    else:                                   # full vectors may be read past a row's end
        tables = tuple(F.pad(t.reshape(-1), (0, 8)) for t in (radial, spread)) + (None, None)
    hit = tuple(None if t is None else t.to(device=device, dtype=torch.float32).contiguous()
                for t in tables) + ((ctypes.c_double * _NORIENT)(*noise.tolist()),)
    for cache, had in zip((_planes_cache, _noise_cache), keep):
        if not had:                         # 24 float64 planes nobody asked for
            cache.pop((h, w, "cpu", f64), None)
    _native_cache[key] = hit
    return hit


def _native(x4, y4, scale: float, luma, L: float, chromatic: bool):
    """Per-image FSIM / FSIMc, ``(N,)`` float64."""
    x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
    f = _downsample_factor(h, w)
    if c == 1:
        rows = ((1.0, 0.0, 0.0, 0.0),)
    elif chromatic:
        rows = tuple(r + (0.0,) for r in _YIQ)
    else:
        r, g, b, off = _fn.LUMA_COEFFS[luma or "bt601"]
        rows = ((r, g, b, off * L),)
    k = (ctypes.c_double * 12)(*[v * scale for r in rows for v in r])
    radial, spread, twh, tww, noise = _native_tables(-(-h // f), -(-w // f), x4.device)
    out = torch.empty(n, dtype=torch.float64, device=x4.device)
    head = (x4, y4, code, n, c, h, w, *strides, f, int(chromatic))
    consts = (ctypes.addressof(k), ctypes.addressof(noise), radial, spread)
    if x4.is_cuda:
        _iqa_native.call_ws(x4, "fsim", "ppi iiii lll ii ii pp pppp p", *head, *_CHUNK, *consts,
                            twh, tww, out)
    else:
        _iqa_native.call(x4, "fsim", "ppi iiii lll ii pp pp p", *head, *consts, out)
    return out


# Orientations and images per launch on CUDA: more would not be faster, and
# their spectra (32 bytes per sample and orientation) are most of the scratch.
_CHUNK = (4, 1)


def fsim(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    chromatic: bool = False,
    reduction: str = "mean",
    return_map: bool = False,
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
    pc_mode: str = "auto",
) -> torch.Tensor:
    """Feature Similarity Index (higher is better, 1.0 is identical).

    ``chromatic=True`` selects FSIMc (Y for structure, I/Q chroma term;
    requires 3-channel input). ``luma``/``crop_border`` follow
    :mod:`frame_analytics.functional`: ``luma`` projects 3-channel input to
    luma first (forcing the grayscale path; mutually exclusive with
    ``chromatic``), ``crop_border`` drops that many pixels per edge first.
    Flat images pool to NaN per spec.
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    x4, y4, L, _ = _fn._prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    wdt = _fn._work_dtype(x4, dtype)
    mode = None
    if luma not in (None, False):
        if chromatic:
            raise ValueError("chromatic=True is mutually exclusive with luma=...")
        if x4.shape[1] == 3:
            mode = _fn._resolve_luma(luma)
    if (not return_map and pc_mode in ("auto", "batched", "chunked")
            and x4.shape[1] in ((3,) if chromatic else (1, 3))
            and _iqa_native.usable(x4, y4, wdt)):
        try:
            per_image = _native(x4, y4, 255.0 / L, mode, L, chromatic)
            if reduction == "none":
                return per_image
            return per_image.mean() if len(per_image) > 1 else per_image.view(())
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("FSIM", exc)
    x4, y4 = _fn._apply_luma(x4, y4, mode, L, wdt)
    c = x4.shape[1]
    if c not in (1, 3):
        raise ValueError(f"expected 1 or 3 channels, got {c}")
    if chromatic and c != 3:
        raise ValueError("chromatic=True (FSIMc) needs a 3-channel input")

    scale = 255.0 / L
    if c == 3:
        xw, yw = x4.to(wdt) * scale, y4.to(wdt) * scale
        if chromatic:
            y1, i1, q1 = _to_yiq(xw)
            y2, i2, q2 = _to_yiq(yw)
        else:
            y1 = _fn.rgb_to_luma(xw, "bt601", data_range=255.0, dtype=wdt)
            y2 = _fn.rgb_to_luma(yw, "bt601", data_range=255.0, dtype=wdt)
            i1 = i2 = q1 = q2 = None
    else:
        y1, y2 = x4.to(wdt) * scale, y4.to(wdt) * scale
        i1 = i2 = q1 = q2 = None

    ds = _downsample_factor(y1.shape[-2], y1.shape[-1])
    if ds > 1:
        y1, y2 = _matlab_box_down(y1, ds), _matlab_box_down(y2, ds)
        if chromatic:
            i1, i2 = _matlab_box_down(i1, ds), _matlab_box_down(i2, ds)
            q1, q2 = _matlab_box_down(q1, ds), _matlab_box_down(q2, ds)

    stacked = torch.cat([y1, y2], dim=0)
    pc = _phase_congruency_stacked(stacked, pc_mode=pc_mode,
                                   compile_grad=not return_map)
    gm = _gradient_magnitude_stacked(stacked)
    pc1, pc2 = pc.chunk(2, dim=0)
    gm1, gm2 = gm.chunk(2, dim=0)

    if return_map:
        s_map = _sim_map_gray(pc1, pc2, gm1, gm2)
        if chromatic:
            si = (2.0 * i1 * i2 + _T3) / (i1 * i1 + i2 * i2 + _T3)
            sq = (2.0 * q1 * q2 + _T4) / (q1 * q1 + q2 * q2 + _T4)
            s_map = s_map * _chroma_factor(si, sq)
        return s_map

    if chromatic:
        epi = _fn._maybe_compile(_epi_chroma, "fsim:epi:chroma")
        per_image = epi(pc1, pc2, gm1, gm2, i1, i2, q1, q2)
    else:
        epi = _fn._maybe_compile(_epi_gray, "fsim:epi:gray")
        per_image = epi(pc1, pc2, gm1, gm2)
    return per_image.mean() if reduction == "mean" else per_image


def fsimc(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    reduction: str = "mean",
    return_map: bool = False,
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
    pc_mode: str = "auto",
) -> torch.Tensor:
    """FSIMc (colour FSIM): ``fsim(..., chromatic=True)``."""
    if luma not in (None, False):
        raise ValueError("fsimc is a colour metric; pass luma=None")
    return fsim(x, y, data_range=data_range, chromatic=True,
                reduction=reduction, return_map=return_map, dtype=dtype,
                luma=None, crop_border=crop_border, pc_mode=pc_mode)
