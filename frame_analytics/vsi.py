"""VSI: visual saliency-induced index (Zhang, Shen & Li, TIP 2014).

Scoring without gradients runs in one native kernel per device
(``csrc/iqa/vsi.cu``, ``vsi.cpp``). The PyTorch formulation in this module,
built on :mod:`frame_analytics.functional`, is their reference and serves
gradients, float64 and installations without a compiler. Preserved spec points
from ``proposals/vsi.py``: full SDSP saliency (256x256, Lab, log-Gabor,
centre + warm-colour bias), LMN opponent colour, Scharr ``/16`` gradient
modulus on decimated L, ``C_VS=1.27`` / ``C_GM=386`` / ``C_CH=130``,
``alpha=0.40`` / ``lambda=0.020`` with sign-aware real chroma power, and
``max(VS1, VS2)`` saliency weighting with float64 pooling.
"""

from __future__ import annotations

import ctypes
import functools
import math
import warnings
from typing import Optional

import torch
import torch.nn.functional as F

from . import _iqa_fft, _iqa_native
from . import functional as _fn

__all__ = ["vsi", "sdsp_saliency"]

_C_VS = 1.27
_C_GM = 386.0
_C_CH = 130.0
_ALPHA = 0.40
_LAMBDA = 0.020
_LAM_COS = math.cos(math.pi * _LAMBDA)
_SALIENCY_SIZE = 256
_OMEGA0 = 0.0210
_SIGMA_F = 1.34
_SIGMA_D = 145.0
_SIGMA_C = 0.001
_LMN = ((0.06, 0.63, 0.27), (0.30, 0.04, -0.35), (0.34, -0.60, 0.17))


def _srgb_to_lab(rgb01: torch.Tensor) -> torch.Tensor:
    r, g, b = rgb01[:, 0:1], rgb01[:, 1:2], rgb01[:, 2:3]

    def _lin(c):
        return torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    rl, gl, bl = _lin(r), _lin(g), _lin(b)
    X = rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375
    Y = rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750
    Z = rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041

    eps, kappa = 0.008856, 903.3

    def _f(t, ref):
        t = t / ref
        return torch.where(t > eps, t.clamp_min(0) ** (1.0 / 3.0), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(X, 0.9642), _f(Y, 1.0), _f(Z, 0.8251)
    return torch.cat([116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)], dim=1)


def _lmn(t: torch.Tensor):
    r, g, b = t[:, 0:1], t[:, 1:2], t[:, 2:3]
    m = _LMN
    return (m[0][0] * r + m[0][1] * g + m[0][2] * b,
            m[1][0] * r + m[1][1] * g + m[1][2] * b,
            m[2][0] * r + m[2][1] * g + m[2][2] * b)


_lg_cache: dict = {}
_sd_cache: dict = {}


@torch.inference_mode(False)
def _log_gabor(device, dtype) -> torch.Tensor:
    key = (str(device), dtype)
    lg = _lg_cache.get(key)
    if lg is None:
        S = _SALIENCY_SIZE
        v = (torch.arange(S, device=device, dtype=dtype) - S // 2) / S
        u1, u2 = torch.meshgrid(v, v, indexing="xy")
        radius = torch.sqrt(u1 * u1 + u2 * u2)
        r = radius * (radius <= 0.25)
        r = torch.fft.ifftshift(r)
        r[0, 0] = 1.0
        lg = torch.exp(-(torch.log(r / _OMEGA0) ** 2) / (2.0 * _SIGMA_F ** 2))
        lg[0, 0] = 0.0
        # Real and even (lg[-u] == lg[u] exactly: radius of exactly negated
        # grid values), so the filtered response of a real image is real and
        # only the rfft2 half-spectrum columns are needed.
        lg = lg[:, : S // 2 + 1].contiguous()
        _lg_cache[key] = lg
    return lg


@torch.inference_mode(False)
def _centre_bias(device, dtype) -> torch.Tensor:
    key = (str(device), dtype)
    sd = _sd_cache.get(key)
    if sd is None:
        S = _SALIENCY_SIZE
        yy = torch.arange(1, S + 1, device=device, dtype=dtype).view(S, 1)
        xx = torch.arange(1, S + 1, device=device, dtype=dtype).view(1, S)
        d2 = (yy - S / 2.0) ** 2 + (xx - S / 2.0) ** 2
        sd = torch.exp(-d2 / (_SIGMA_D ** 2)).view(1, 1, S, S)
        _sd_cache[key] = sd
    return sd


def _lab_and_chroma(ds: torch.Tensor):
    """256x256 sRGB (0..255) -> ``(Lab, chroma saliency)``.

    Compiled for inference (it was ~30 small eager kernels at a fixed 256x256
    size, i.e. pure launch overhead). Same expressions, same order.
    """
    lab = _srgb_to_lab(ds / 255.0)
    A, B = lab[:, 1:2], lab[:, 2:3]
    nA = (A - A.amin(dim=(1, 2, 3), keepdim=True)) / (
        (A.amax(dim=(1, 2, 3), keepdim=True) - A.amin(dim=(1, 2, 3), keepdim=True))
        .clamp_min(1e-12)
    )
    nB = (B - B.amin(dim=(1, 2, 3), keepdim=True)) / (
        (B.amax(dim=(1, 2, 3), keepdim=True) - B.amin(dim=(1, 2, 3), keepdim=True))
        .clamp_min(1e-12)
    )
    sc = 1.0 - torch.exp(-(nA * nA + nB * nB) / (_SIGMA_C ** 2))
    return lab, sc


def _freq_saliency(resp: torch.Tensor, centre: torch.Tensor,
                   sc: torch.Tensor) -> torch.Tensor:
    """Log-Gabor energy x centre bias x chroma saliency (compiled region)."""
    sf = (resp * resp).sum(dim=1, keepdim=True).sqrt()
    return sf * centre * sc


def _sdsp_batch(t255: torch.Tensor, f: int = 1) -> torch.Tensor:
    """SDSP saliency at ``(H, W)``, box-decimated by ``f`` (1: none)."""
    M, _, H, W = t255.shape
    wdt = t255.dtype
    S = _SALIENCY_SIZE
    ds = F.interpolate(t255, size=(S, S), mode="bilinear", align_corners=False)
    # The saliency maps are min/max-normalised, and the gradient of amin/amax
    # lands on the extreme pixel(s). Compiled rounding can move an extremum
    # or create a tie, which moves that gradient (measured: 3 pixels, 34% of
    # the max |grad| on a grey 193x181 input). Scores stay at rounding level,
    # so inference uses the compiled regions; autograd keeps the eager ops.
    grad = t255.requires_grad and torch.is_grad_enabled()
    if grad:
        lab, sc = _lab_and_chroma(ds)
    else:
        lab, sc = _fn._maybe_compile(_lab_and_chroma, "vsi:lab_chroma")(ds)

    # The log-Gabor bank is real and even, so ``ifft2(fft2(lab) * lg).real``
    # is exactly the inverse real FFT of the half spectrum: half the
    # transform work and no complex full-size temporaries.
    spec = torch.fft.rfft2(lab.reshape(M * 3, S, S))
    resp = torch.fft.irfft2(spec * _log_gabor(t255.device, wdt), s=(S, S))
    resp = resp.reshape(M, 3, S, S)
    fs = _freq_saliency if grad else _fn._maybe_compile(
        _freq_saliency, "vsi:freq_saliency")
    sal = fs(resp, _centre_bias(t255.device, wdt), sc)
    return _upsample_normalise(sal, H, W, f, grad)


def _upsample_extrema(sal: torch.Tensor, H: int, W: int, f: int):
    """Full-size bilinear saliency -> ``(box_decimate(vs, f), min, max)``.

    The min/max normalisation is a per-image affine map, so it commutes with
    the box decimation VSI applies afterwards: only the decimated map and the
    two full-size extrema are needed. Compiled (inference), the full-size map
    is never written out.
    """
    vs = F.interpolate(sal, size=(H, W), mode="bilinear", align_corners=False)
    mn = vs.amin(dim=(1, 2, 3), keepdim=True)
    mx = vs.amax(dim=(1, 2, 3), keepdim=True)
    return _box_decimate(vs, f), mn, mx


def _upsample_normalise(sal: torch.Tensor, H: int, W: int, f: int,
                        grad: bool) -> torch.Tensor:
    """Min/max-normalised saliency at ``(H, W)``, box-decimated by ``f``."""
    eps = torch.finfo(sal.dtype).eps
    if f <= 1:
        vs = F.interpolate(sal, size=(H, W), mode="bilinear", align_corners=False)
        vs = (vs - vs.amin(dim=(1, 2, 3), keepdim=True)) / (
            (vs.amax(dim=(1, 2, 3), keepdim=True) - vs.amin(dim=(1, 2, 3), keepdim=True))
            + eps
        )
        return vs.clamp(0.0, 1.0)
    # Eager under autograd (see the amin/amax note in _sdsp_batch).
    # Compiled only on CUDA: Inductor's CPU upsample + reductions ran slower
    # than ATen's (measured +12% on a 1080p VSI call).
    ext = _upsample_extrema if (grad or not sal.is_cuda) else _fn._maybe_compile(
        _upsample_extrema, "vsi:upsample_extrema")
    dec, mn, mx = ext(sal, H, W, f)
    return ((dec - mn) / ((mx - mn) + eps)).clamp(0.0, 1.0)


def sdsp_saliency(
    x: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Full SDSP visual saliency in ``[0, 1]``, shape ``(N, 1, H, W)``."""
    t = _fn._as_nchw(x)
    if t.ndim != 4 or t.shape[1] not in (1, 3):
        raise ValueError(f"VSI needs a 1- or 3-channel image; got {tuple(x.shape)}")
    if t.shape[1] == 1:
        t = t.repeat(1, 3, 1, 1)
    L = float(data_range) if data_range is not None else _fn._infer_data_range(t)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    wdt = _fn._work_dtype(t, dtype)
    return _sdsp_batch(t.to(wdt) * (255.0 / L))


_scharr_cache: dict = {}


@torch.inference_mode(False)
def _scharr_pair(device, dtype) -> torch.Tensor:
    key = (str(device), dtype)
    k = _scharr_cache.get(key)
    if k is None:
        hx = torch.tensor([[3.0, 0.0, -3.0],
                           [10.0, 0.0, -10.0],
                           [3.0, 0.0, -3.0]]) / 16.0
        k = torch.stack([hx, hx.t()]).unsqueeze(1).to(device=device, dtype=dtype)
        _scharr_cache[key] = k
    return k


def _gradient_pair(l1: torch.Tensor, l2: torch.Tensor):
    k = _scharr_pair(l1.device, l1.dtype)
    with _fn._no_autocast(l1):
        g = F.conv2d(torch.cat([l1, l2], dim=0), k, padding=1)
    n = l1.shape[0]
    g1 = torch.sqrt(g[:n, 0:1] ** 2 + g[:n, 1:2] ** 2)
    g2 = torch.sqrt(g[n:, 0:1] ** 2 + g[n:, 1:2] ** 2)
    return g1, g2


def _vsi_epilogue(vs1, vs2, g1, g2, m1, m2, n1, n2):
    s_vs = (2.0 * vs1 * vs2 + _C_VS) / (vs1 * vs1 + vs2 * vs2 + _C_VS)
    s_g = (2.0 * g1 * g2 + _C_GM) / (g1 * g1 + g2 * g2 + _C_GM)
    s_m = (2.0 * m1 * m2 + _C_CH) / (m1 * m1 + m2 * m2 + _C_CH)
    s_n = (2.0 * n1 * n2 + _C_CH) / (n1 * n1 + n2 * n2 + _C_CH)
    prod = s_m * s_n
    chroma = torch.where(prod >= 0, prod.clamp_min(0).pow(_LAMBDA),
                         prod.abs().pow(_LAMBDA) * _LAM_COS)
    return s_vs * s_g.pow(_ALPHA) * chroma, torch.maximum(vs1, vs2)


def _box_decimate(t: torch.Tensor, f: int) -> torch.Tensor:
    return t if f <= 1 else F.avg_pool2d(t, f, stride=f)


def _axis_tables(n: int, f: int):
    """The bilinear resize of the 256 saliency nodes to ``n`` samples, float64.

    ``cells[c]``: first and last sample position between nodes ``c`` and
    ``c + 1`` (first > last: none). ``dec[o]``: the mean of samples ``o * f
    ... o * f + f - 1`` as a first node and the weights of the four from it.
    """
    S = _SALIENCY_SIZE
    num = ((2 * torch.arange(n) + 1) * S - n).clamp_min(0)
    i, t = num // (2 * n), (num % (2 * n)).double() / (2 * n)
    t = torch.where(i >= S - 1, 1.0, t)                   # past the last node: on it
    i = i.clamp_max(S - 2)
    cells = torch.stack([torch.full((S - 1,), 2.0, dtype=torch.float64),
                         torch.full((S - 1,), -1.0, dtype=torch.float64)], dim=1)
    cells[:, 0].scatter_reduce_(0, i, t, "amin")
    cells[:, 1].scatter_reduce_(0, i, t, "amax")
    m = n // f
    i, t = i[:m * f].view(m, f), t[:m * f].view(m, f)
    first = i[:, :1].clamp_max(S - 4)
    if int((i[:, -1:] + 1 - first).max()) > 3:
        raise _iqa_native.Declined("decimation window spans more than four nodes")
    w = torch.zeros(m, 4, dtype=torch.float64)
    w.scatter_add_(1, i - first, (1.0 - t) / f)
    w.scatter_add_(1, i - first + 1, t / f)
    return cells, torch.cat([first.double(), w], dim=1)


@functools.lru_cache(maxsize=64)
@torch.inference_mode(False)
def _plan(code: int, shape: tuple, strides: tuple, device, luma, L: float):
    n, c, h, w = shape
    f = max(1, int(round(min(h, w) / 256.0)))
    if c == 1:
        rows = [(1.0, 0.0, 0.0, 0.0)] * 3
    elif luma is not None:
        r, g, b, off = _fn.LUMA_COEFFS[luma]
        rows = [(r, g, b, off * L)] * 3
    else:
        rows = [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0)]
    lmn = [sum(m[i] * rows[i][j] for i in range(3)) * 255.0 / L for m in _LMN for j in range(4)]
    k = (ctypes.c_double * 12)(*lmn)
    q = (ctypes.c_double * 12)(*[v / L for r in rows for v in r])
    B = _SALIENCY_SIZE // 4
    d = torch.arange(1, _SALIENCY_SIZE + 1, dtype=torch.float64) - _SALIENCY_SIZE / 2.0
    (cells_y, dec_y), (cells_x, dec_x) = _axis_tables(h, f), _axis_tables(w, f)
    cpu = torch.device("cpu")
    tables = torch.cat([t.reshape(-1).double() for t in (
        _iqa_fft.roots(_SALIENCY_SIZE, cpu, 16), _log_gabor(cpu, torch.float64)[:B + 1, :B + 1],
        torch.exp(-(d * d) / _SIGMA_D ** 2), cells_y, cells_x, dec_y, dec_x)])
    return _iqa_fft.Plan("vsi", "i iiii lll i pp p", (code, *shape, *strides, f, k, q,
                                                      tables.to(device=device, dtype=torch.float32)))


def _native(x4, y4, L: float, luma) -> torch.Tensor:
    """Per-image VSI, ``(N,)`` float64 (``csrc/iqa/vsi.*``)."""
    x4, y4, code, shape, strides = _iqa_native.pair(x4, y4)
    return _plan(code, shape, strides, x4.device, luma, L)(x4, y4, shape[0])


def vsi(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    data_range: Optional[float] = None,
    reduction: str = "mean",
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
) -> torch.Tensor:
    """Visual saliency-induced index (Zhang et al. 2014). Higher is better.

    ``1.0`` for identical inputs. ``luma``/``crop_border`` follow
    :mod:`frame_analytics.functional`: the crop is applied first; ``luma``
    projects 3-channel input to luma (replicated back to RGB for the
    saliency path) instead of scoring colour.
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")
    if x is y:
        n = x.shape[0] if x.ndim == 4 else 1
        per_image = torch.ones((n,), device=x.device, dtype=torch.float64)
        return per_image.mean() if reduction == "mean" else per_image
    x4, y4, L, _ = _fn._prep(x, y, None, crop_border, data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    if x4.shape[1] not in (1, 3):
        raise ValueError(f"VSI needs a 1- or 3-channel image; got {tuple(x.shape)}")
    wdt = _fn._work_dtype(x4, dtype)
    mode = None
    if luma not in (None, False) and x4.shape[1] == 3:
        mode = _fn._resolve_luma(luma)
    if x4.shape[1] == 1 or mode is not None:
        warnings.warn(
            "VSI is defined on RGB; the 1-channel input was repeated to 3 channels "
            "(PIQ-style)."
        )
    if _iqa_native.usable(x4, y4, wdt):
        try:
            per_image = _native(x4, y4, L, mode)
            if reduction == "none":
                return per_image
            return per_image.mean() if len(per_image) > 1 else per_image.view(())
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("VSI", exc)
    if mode is not None:
        x4, y4 = _fn._apply_luma(x4, y4, mode, L, wdt)
    if x4.shape[1] == 1:
        x4 = x4.repeat(1, 3, 1, 1)
        y4 = y4.repeat(1, 3, 1, 1)
    n, _, h, w = x4.shape
    scale = 255.0 / L

    both = torch.cat([x4.to(wdt) * scale, y4.to(wdt) * scale], dim=0)
    f = max(1, int(round(min(h, w) / 256.0)))
    vs = _sdsp_batch(both, f)
    vs1, vs2 = vs.split(n)

    # Inference only, as in _sdsp_batch: the chroma term's x**0.02 has an
    # unbounded derivative near 0, so reordered rounding in M/N moves
    # individual input gradients far more than the scores (measured up to
    # 7.7e-2 of the max |grad|; both sides equally far from float64).
    if both.requires_grad and torch.is_grad_enabled():
        x255, y255 = both.split(n)
        L1, M1, N1 = _lmn(x255)
        L2, M2, N2 = _lmn(y255)
        L1, L2 = _box_decimate(L1, f), _box_decimate(L2, f)
        M1, M2 = _box_decimate(M1, f), _box_decimate(M2, f)
        N1, N2 = _box_decimate(N1, f), _box_decimate(N2, f)
    else:
        # LMN is linear, so it commutes with the box decimation: decimate
        # the RGB pair once, then convert only the small planes. (Not under
        # autograd: the reordered M/N rounding moved input gradients 3x
        # further from float64, by the mechanism above.)
        x255, y255 = _box_decimate(both, f).split(n)
        lmn = _fn._maybe_compile(_lmn, "vsi:lmn")
        L1, M1, N1 = lmn(x255)
        L2, M2, N2 = lmn(y255)

    g1, g2 = _gradient_pair(L1, L2)

    epi = _fn._maybe_compile(_vsi_epilogue, "vsi:epilogue")
    local, wgt = epi(vs1, vs2, g1, g2, M1, M2, N1, N2)

    eps = torch.finfo(torch.float64).eps
    num = (local * wgt).sum(dim=(1, 2, 3), dtype=torch.float64)
    den = wgt.sum(dim=(1, 2, 3), dtype=torch.float64)
    per_image = (num + eps) / (den + eps)
    return per_image.mean() if reduction == "mean" else per_image
