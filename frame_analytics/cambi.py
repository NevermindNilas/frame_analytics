"""CAMBI -- Netflix's Contrast Aware Multiscale Banding Index.

A transcription of libvmaf's ``src/feature/cambi.c`` (libvmaf 3.2.0) that
reproduces its numbers: every stage up to the per-pixel c-values is integer
arithmetic plus one float32 multiply, done here the same way, so the c-value
maps are bit-identical. The kernels pool them without rounding (c-values are
multiples of 2^-24), so the CPU and CUDA scores are the same bits; libvmaf's
own top-k sum rounds, which puts its scores within a relative ~1e-9 of these.

Pipeline, per frame (``x`` is the luma plane):

1. **10-bit conversion** -- ``x << (10 - bd)`` below 10 bits,
   ``(x + 2^(bd-11)) >> (bd - 10)`` above.
2. **Resize to the encode resolution** -- only *down*: when ``enc_width`` /
   ``enc_height`` are smaller than the input, libvmaf's nearest-neighbour
   decimation (float32 position accumulator included) brings the frame back
   to the resolution it was encoded at. libvmaf never upscales, so the
   default (``enc_* = input size``) is a no-op.
3. **Anti-dithering** -- a 2x2 mean (``>> 2``) when the encode bit depth is
   below 10.
4. **Spatial mask** -- a pixel is a candidate when more than ``mask_index``
   of the 7x7 neighbourhood has zero right/down derivative.
5. **Five scales** -- at each: 3x3 separable *mode* filter, then the c-value
   map, then 2x decimation (image and mask) for the next one.
6. **c-values** -- per masked pixel of value ``v``, counts ``p0`` of value
   ``v`` and ``p1``/``p2`` of ``v +/- (d+1)`` in a ``window_size`` square
   (scaled from 65 at 4K); for each contrast step ``d`` that is visible at
   ``v`` (the TVI threshold, BT.1886 or PQ), ``w_d * p0 * max(p1, p2) /
   (p0 + max(p1, p2))``; the max over ``d``.
7. **Pooling** -- mean of the top ``topk`` fraction of each scale's c-values,
   weighted 16/8/4/2/1 over the scales, divided by the window area, clipped
   at ``cambi_max_val``.

Two kernels do all of it, ``csrc/fa_video_cambi_{cpu,cuda}.h`` (in a library
of their own, built on first use). Conversion, mask, mode filter and the next
scale's decimation are one pass per scale. The c-values slide libvmaf's column
histograms down the image, but update them per *run* (CPU) or per *level*
(CUDA) of masked pixels instead of per pixel: masked areas are smooth, so a row
has few of either. Pixels outside the mask cost nothing after the first pass.
The top-k mean is a selection, not a sort. The cost therefore depends on the
content: unmasked noise or texture is cheap, a frame that is one big gradient
is the worst case. Without the kernels, a portable PyTorch path computes the
same numbers by box-filtering one indicator plane per grey level in use --
correct, but far slower.

Input conventions: ``(H, W)``, ``(C, H, W)`` or ``(N, C, H, W)`` with ``C ==
1`` (the luma plane); ``N`` is frames. Integer samples (uint8 is 8-bit; any
other integer dtype needs ``bit_depth``), or float in ``[0, 1]`` quantised to
``bit_depth`` (default 10) by rounding. Values above ``2^bit_depth - 1`` are
rejected, as libvmaf rejects them.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["cambi", "cambi_full_reference", "CAMBI_SCALE_WEIGHTS"]

NUM_SCALES = 5
CAMBI_SCALE_WEIGHTS = (16, 8, 4, 2, 1)
_CONTRAST_WEIGHTS = (1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8,
                     8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9)
_MASK_FILTER_SIZE = 7
_MIN_WIDTH_HEIGHT = 216
_RECIPROCAL_LUT_SIZE = 4226
_DEFAULT_TOPK = 0.6
_DEFAULT_EOTF = "bt1886"


# --------------------------------------------------------------------------- #
# luminance model (libvmaf luminance_tools.c) and the derived thresholds
# --------------------------------------------------------------------------- #

def _bt1886_eotf(v: float) -> float:
    lw, lb, g = 300.0, 0.01, 2.4
    a = math.pow(math.pow(lw, 1.0 / g) - math.pow(lb, 1.0 / g), g)
    b = math.pow(lb, 1.0 / g) / (math.pow(lw, 1.0 / g) - math.pow(lb, 1.0 / g))
    return a * math.pow(max(v + b, 0.0), g)


def _pq_eotf(v: float) -> float:
    m_1, m_2 = 0.1593017578125, 78.84375
    c_1, c_2, c_3 = 0.8359375, 18.8515625, 18.6875
    num = math.pow(v, 1.0 / m_2) - c_1
    den = c_2 - c_3 * math.pow(v, 1.0 / m_2)
    return 10000.0 * math.pow(max(num, 0.0) / den, 1.0 / m_1)


_EOTFS = {"bt1886": _bt1886_eotf, "pq": _pq_eotf}

# 10-bit limited range, which is what libvmaf hard-codes for CAMBI
_FOOT, _HEAD = 64, 940


def _luminance(sample: int, eotf) -> float:
    s = min(max(sample, _FOOT), _HEAD)
    return eotf((s - _FOOT) / (_HEAD - _FOOT))


def _tvi_condition(sample, diff, thr, eotf) -> bool:
    mean = _luminance(sample, eotf)
    return _luminance(sample + diff, eotf) - mean > thr * mean


def _tvi_for_diff(diff: int, thr: float, eotf) -> int:
    """Largest 10-bit sample at which a step of ``diff`` is still visible
    (libvmaf's bisection, transcribed including its edge cases)."""
    def hard(s):
        if not _tvi_condition(s, diff, thr, eotf):
            return 1    # too big
        if _tvi_condition(s + 1, diff, thr, eotf):
            return -1   # too small
        return 0
    foot, head = _FOOT, _HEAD - diff - 1
    r = hard(foot)
    if r == 1:
        return 0
    if r == 0:
        return foot
    r = hard(head)
    if r == -1:
        return 1023
    if r == 0:
        return head
    while True:
        mid = foot + (head - foot) // 2
        r = hard(mid)
        if r == 1:
            head = mid
        elif r == -1:
            foot = mid
        else:
            return mid


def _vlt_luma(threshold: float, eotf) -> int:
    s = _FOOT
    while _luminance(s, eotf) < threshold:
        s += 1
    return 0 if s == _FOOT else s


def _adjust_window(ws: int, w: int, h: int, speedup: bool) -> int:
    ws = ((ws * (w + h)) // 375) >> 4
    if speedup:
        ws = (ws + 1) >> 1
    return (ws | 1) & 0xFFFF


def _ceil_log2(n: int) -> int:
    if n == 0:
        return 0
    t, s = n - 1, 0
    while t > 0:
        t >>= 1
        s += 1
    return s


def _mask_index(w: int, h: int) -> int:
    fs = _MASK_FILTER_SIZE
    return (fs * fs + 3 * (_ceil_log2((w >> 6) * (h >> 6)) - 11) - 1) >> 1


class _Params:
    """Everything derived from the options; hashable key for the caches."""

    __slots__ = ("num_diffs", "tvi", "vlt", "weights", "band_base", "band_size",
                 "topk", "key")

    def __init__(self, max_log_contrast, tvi_threshold, vis_lum_threshold, eotf, topk):
        if eotf not in _EOTFS:
            raise ValueError(f"eotf must be one of {sorted(_EOTFS)}, got {eotf!r}")
        if not 0 <= int(max_log_contrast) <= 5:
            raise ValueError(f"max_log_contrast must be in [0, 5], got {max_log_contrast}")
        if not 0.0 < float(topk) <= 1.0:
            raise ValueError(f"topk must be in (0, 1], got {topk}")
        f = _EOTFS[eotf]
        nd = 1 << int(max_log_contrast)
        self.num_diffs = nd
        # adjusted (+num_diffs) as libvmaf stores them
        self.tvi = tuple(_tvi_for_diff(d + 1, float(tvi_threshold), f) + nd for d in range(nd))
        self.vlt = _vlt_luma(float(vis_lum_threshold), f)
        self.weights = _CONTRAST_WEIGHTS[:nd]
        lo = self.vlt - 3 * nd + 1
        self.band_base = lo if lo > 0 else 0
        # empty when no level is both visible and bright enough: one level then,
        # none of whose contrast steps passes the thresholds
        self.band_size = max(1, self.tvi[nd - 1] + 1 - self.band_base)
        self.topk = float(topk)
        self.key = (nd, self.tvi, self.vlt, self.topk)


_PARAM_CACHE: dict = {}


def _params(max_log_contrast, tvi_threshold, vis_lum_threshold, eotf, topk) -> _Params:
    k = (int(max_log_contrast), float(tvi_threshold), float(vis_lum_threshold), eotf,
         float(topk))
    p = _PARAM_CACHE.get(k)
    if p is None:
        p = _Params(*k)
        _PARAM_CACHE[k] = p
    return p


# --------------------------------------------------------------------------- #
# preprocessing
# --------------------------------------------------------------------------- #

_RESIZE_CACHE: dict = {}


def _nn_indices(in_n: int, out_n: int) -> np.ndarray:
    """libvmaf's nearest-neighbour source indices, float32 accumulator and all."""
    key = (in_n, out_n)
    hit = _RESIZE_CACHE.get(key)
    if hit is not None:
        return hit
    f32 = np.float32
    ratio = f32(f32(in_n) / f32(out_n))
    x = f32(float(f32(ratio / f32(2))) - 0.5)
    idx = np.empty(out_n, dtype=np.int64)
    for j in range(out_n):
        idx[j] = int(float(x) + 0.5)
        x = f32(x + ratio)
    _RESIZE_CACHE[key] = idx
    return idx


def _as_frames(x: torch.Tensor, name: str) -> torch.Tensor:
    if x.ndim == 2:
        x = x[None, None]
    elif x.ndim == 3:
        x = x[None]
    elif x.ndim != 4:
        raise ValueError(f"{name}: expected 2/3/4-D tensor, got shape {tuple(x.shape)}")
    if x.shape[1] != 1:
        raise ValueError(
            f"{name}: CAMBI scores the luma plane, so C must be 1; got C={x.shape[1]}. "
            "Pass the Y plane of a YUV frame (or quantised fa.rgb_to_luma output).")
    return x[:, 0]


def _resolve_bit_depth(x: torch.Tensor, bit_depth: Optional[int]) -> int:
    if bit_depth is None:
        if x.dtype == torch.uint8:
            return 8
        if x.is_floating_point():
            return 10
        raise ValueError(f"bit_depth is required for {x.dtype} input (uint8 implies 8)")
    bd = int(bit_depth)
    if not 6 <= bd <= 16:
        raise ValueError(f"bit_depth must be in [6, 16], got {bd}")
    return bd


def _integer_samples(x: torch.Tensor, bd: int) -> torch.Tensor:
    """``(N, H, W)`` int32 samples in ``[0, 2^bd)``, validated."""
    mx = (1 << bd) - 1
    if x.is_floating_point():
        x = torch.round(x.to(torch.float64) * mx)
        if not bool(((x >= 0) & (x <= mx)).all()):      # NaN too
            raise ValueError(f"float input must lie in [0, 1] (bit_depth={bd})")
        return x.to(torch.int32)
    if x.dtype == torch.bool or x.is_complex():
        raise TypeError(f"unsupported dtype {x.dtype}")
    xi = x.to(torch.int32)
    lo, hi = torch.aminmax(xi)
    if int(lo) < 0 or int(hi) > mx:
        raise ValueError(
            f"input contains values outside [0, {mx}], the range of a {bd}-bit format")
    return xi


def _preprocess(x: torch.Tensor, bd: int, out_w: int, out_h: int,
                enc_bitdepth: int) -> torch.Tensor:
    """libvmaf ``cambi_preprocessing``: -> ``(N, out_h, out_w)`` int16 10-bit."""
    if bd <= 8:
        x = x << (10 - bd)
    elif bd == 9:
        x = x << 1
    elif bd > 10:
        sh = bd - 10
        x = (x + (1 << (sh - 1))) >> sh
    n, h, w = x.shape
    if (w, h) != (out_w, out_h):
        iy = torch.from_numpy(_nn_indices(h, out_h)).to(x.device)
        ix = torch.from_numpy(_nn_indices(w, out_w)).to(x.device)
        x = x.index_select(1, iy).index_select(2, ix)
    if enc_bitdepth < 10:
        x = _anti_dither(x)
    return x.to(torch.int16).contiguous()


def _anti_dither(x: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[:, :-1, :-1] = (x[:, :-1, :-1] + x[:, :-1, 1:] + x[:, 1:, :-1] + x[:, 1:, 1:]) >> 2
    out[:, :-1, -1] = (x[:, :-1, -1] + x[:, 1:, -1]) >> 1
    out[:, -1, :-1] = (x[:, -1, :-1] + x[:, -1, 1:]) >> 1
    return out


# --------------------------------------------------------------------------- #
# portable stages (torch)
# --------------------------------------------------------------------------- #

def _box_sum(t: torch.Tensor, pad: int) -> torch.Tensor:
    """Zero-padded ``(2*pad+1)^2`` box sum of an ``(B, H, W)`` int32 tensor."""
    b, h, w = t.shape
    k = 2 * pad + 1
    p = F.pad(t, (pad + 1, pad, pad + 1, pad))          # leading zero row/col
    p = p.cumsum(1, dtype=torch.int32).cumsum(2, dtype=torch.int32)
    return (p[:, k:k + h, k:k + w] - p[:, :h, k:k + w]
            - p[:, k:k + h, :w] + p[:, :h, :w])


def _spatial_mask(img: torch.Tensor, mask_index: int) -> torch.Tensor:
    eq_r = torch.ones_like(img, dtype=torch.bool)
    eq_d = torch.ones_like(img, dtype=torch.bool)
    eq_r[:, :, :-1] = img[:, :, :-1] == img[:, :, 1:]
    eq_d[:, :-1, :] = img[:, :-1, :] == img[:, 1:, :]
    deriv = (eq_r & eq_d).to(torch.int32)
    return _box_sum(deriv, _MASK_FILTER_SIZE >> 1) > mask_index


def _mode3(a, b, c):
    m = torch.minimum(torch.minimum(a, b), c)
    return torch.where((a == b) | (a == c), a, torch.where(b == c, b, m))


def _filter_mode(img: torch.Tensor) -> torch.Tensor:
    n, h, w = img.shape
    hz = img.clone()
    if w > 2:
        hz[:, :, 1:-1] = _mode3(img[:, :, :-2], img[:, :, 1:-1], img[:, :, 2:])
    out = img.clone()
    if h > 2:
        out[:, 1:-1] = _mode3(hz[:, :-2], hz[:, 1:-1], hz[:, 2:])
    return out


_RECIP_CACHE: dict = {}


def _reciprocal_lut(device) -> torch.Tensor:
    key = str(device)
    t = _RECIP_CACHE.get(key)
    if t is None:
        i = np.arange(_RECIPROCAL_LUT_SIZE, dtype=np.float32)
        with np.errstate(divide="ignore"):
            lut = np.float32(1.0) / i
        lut[0] = 0.0
        t = torch.from_numpy(lut).to(device)
        _RECIP_CACHE[key] = t
    return t


def _c_values_torch(img: torch.Tensor, mask: torch.Tensor, ws: int,
                    P: _Params) -> torch.Tensor:
    """c-value map ``(N, H, W)`` float32, one box-filtered indicator per level.

    Exactly libvmaf's numbers: integer counts, ``(float)(w * p0 * pmax)``
    times the float32 reciprocal table.
    """
    n, h, w = img.shape
    pad = ws >> 1
    nd = P.num_diffs
    dev = img.device
    v = img.to(torch.int32)
    base, size = P.band_base, P.band_size
    inband = mask & (v >= base) & (v < base + size)
    query = inband & (v <= P.tvi[nd - 1] - nd) & (v + 2 * nd > P.vlt)
    out = torch.zeros((n, h, w), dtype=torch.float32, device=dev)
    lut = _reciprocal_lut(dev)
    for f in range(n):
        qpos = query[f].flatten().nonzero().squeeze(1)
        if qpos.numel() == 0:
            continue
        vf = v[f].flatten()
        qv = vf[qpos]
        order = torch.argsort(qv, stable=True)
        qpos, qv = qpos[order], qv[order]
        levels = torch.unique(qv)
        need = (levels[:, None] + torch.arange(-nd, nd + 1, device=dev)).flatten().unique()
        need = need[(need >= base) & (need < base + size)]
        # counts[k] at each query pixel for offset k - nd
        counts = torch.zeros((2 * nd + 1, qpos.numel()), dtype=torch.int32, device=dev)
        need_l = need.tolist()
        lev_np = qv.cpu().numpy()
        ind_src = (vf.view(h, w), inband[f])
        chunk = max(1, min(64, (1 << 26) // max(1, h * w)))
        for c0 in range(0, len(need_l), chunk):
            lv = need[c0:c0 + chunk]
            ind = ((ind_src[0][None] == lv[:, None, None]) & ind_src[1][None]).to(torch.int32)
            box = _box_sum(ind, pad).view(len(lv), -1)
            for j, L in enumerate(need_l[c0:c0 + chunk]):
                # query pixels with value in [L - nd, L + nd] want this level
                a = int(np.searchsorted(lev_np, L - nd, "left"))
                b = int(np.searchsorted(lev_np, L + nd, "right"))
                if a == b:
                    continue
                sl_pos = qpos[a:b]
                k = (L - qv[a:b]) + nd
                counts[k, torch.arange(a, b, device=dev)] = box[j, sl_pos]
        p0 = counts[nd].to(torch.int64)
        c = torch.zeros(qpos.numel(), dtype=torch.float32, device=dev)
        for d in range(nd):
            ok = (qv + nd <= P.tvi[d]) & (qv + nd + d + 1 > P.vlt)
            p1 = counts[nd + d + 1].to(torch.int64)
            p2 = counts[nd - d - 1].to(torch.int64)
            pm = torch.maximum(p1, p2)
            num = (P.weights[d] * p0 * pm).to(torch.float32)
            val = num * lut[(pm + p0).clamp_max(_RECIPROCAL_LUT_SIZE - 1)]
            c = torch.where(ok & (val > c), val, c)
        out[f].view(-1)[qpos] = c
    return out


def _pool_topk(c: torch.Tensor, topk: float) -> torch.Tensor:
    """Mean of the ``topk`` fraction of largest values per frame, float64.

    libvmaf quick-selects and sums in the resulting order; the multiset summed
    is the same here, only the order of the float64 additions differs.
    """
    n = c.shape[0]
    flat = c.reshape(n, -1)
    num = flat.shape[1]
    k = int(topk * num)
    k = min(max(k, 1), num)
    total = flat.sum(1, dtype=torch.float64)
    if k == num:
        return total / k
    # Usually fewer than k pixels have a positive c-value, and then the top k
    # are all of them plus zeros. Only frames with more need a selection
    # (one host sync to find out; the sort is over the positives only).
    over = ((flat > 0).sum(1) > k).nonzero().flatten().tolist()
    for i in over:
        vals = flat[i][flat[i] > 0]
        total[i] = torch.sort(vals, descending=True).values[:k].sum(dtype=torch.float64)
    return total / k


def _scores_per_scale_torch(img: torch.Tensor, mask: torch.Tensor, ws: int,
                            P: _Params, speedup: bool) -> torch.Tensor:
    scores = []
    for scale in range(NUM_SCALES):
        if scale > 0 or speedup:
            img = img[:, ::2, ::2]
            mask = mask[:, ::2, ::2]
        img = _filter_mode(img)
        c = _c_values_torch(img, mask, ws, P)
        scores.append(_pool_topk(c, P.topk))
    return torch.stack(scores, 1)


# --------------------------------------------------------------------------- #
# native dispatch
# --------------------------------------------------------------------------- #

def _scores_per_scale(img: torch.Tensor, ws: int, mask_index: int, P: _Params,
                      speedup: bool, backend: str) -> torch.Tensor:
    if backend not in ("auto", "native", "torch"):
        raise ValueError(f"backend must be 'auto', 'native' or 'torch', got {backend!r}")
    if backend != "torch":
        from . import _video_native
        res = _video_native.cambi_scores(img, ws, mask_index, P, speedup,
                                         strict=(backend == "native"))
        if res is not None:
            return res
    mask = _spatial_mask(img, mask_index)
    return _scores_per_scale_torch(img, mask, ws, P, speedup)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

def _resolve_dims(w: int, h: int, enc_width, enc_height):
    ew = int(enc_width) if enc_width else 0
    eh = int(enc_height) if enc_height else 0
    if ew == 0 or eh == 0:
        ew, eh = w, h
    if eh > h or ew > w:     # libvmaf never upscales back to the encode size
        ew, eh = w, h
    return ew, eh


#: Frames per internal chunk = this many pixels / frame size (8 frames of 1080p).
_CHUNK_PIXELS = 8 * 1920 * 1080


def _score_frames(x: torch.Tensor, name: str, *, bit_depth, width, height,
                  enc_bitdepth, window_size, P, speedup_opt, backend) -> torch.Tensor:
    frames = _as_frames(x, name)
    bd = _resolve_bit_depth(frames, bit_depth)
    ebd = int(enc_bitdepth) if enc_bitdepth else bd
    n, h, w = frames.shape
    step = max(1, _CHUNK_PIXELS // max(h * w, width * height))
    if n > step:
        # frames are independent: score a long clip in chunks of ~8 1080p
        # frames so memory stays bounded
        kw = dict(bit_depth=bd, width=width, height=height, enc_bitdepth=enc_bitdepth,
                  window_size=window_size, P=P, speedup_opt=speedup_opt, backend=backend)
        return torch.cat([_score_frames(frames[i:i + step, None], name, **kw)
                          for i in range(0, n, step)])
    if width < _MIN_WIDTH_HEIGHT and height < _MIN_WIDTH_HEIGHT:
        raise ValueError(f"{name}: CAMBI needs a {_MIN_WIDTH_HEIGHT}-pixel side; "
                         f"working size is {width}x{height}")
    speedup = _speedup_active(speedup_opt, width, height)
    ws = _adjust_window(int(window_size), width, height, speedup)
    if ws * ws >= _RECIPROCAL_LUT_SIZE:
        raise ValueError(f"window_size {ws} (after scaling) too large")
    if backend not in ("auto", "native", "torch"):
        raise ValueError(f"backend must be 'auto', 'native' or 'torch', got {backend!r}")
    mask_index = _mask_index(width, height)
    s = None
    if backend != "torch":
        # the native kernels take the raw samples: conversion, resize and
        # anti-dithering happen in their first pass
        from . import _video_native
        s = _video_native.cambi_raw(frames, bd, width, height, ebd < 10, ws,
                                        mask_index, P, speedup,
                                        strict=(backend == "native"))
    if s is None:
        samples = _integer_samples(frames, bd)
        img = _preprocess(samples, bd, width, height, ebd)
        s = _scores_per_scale(img, ws, mask_index, P, speedup, backend)
    odd = 2 * (ws >> 1) + 1
    return _weigh_scales(s, float(odd * odd))


def _weigh_scales(s: torch.Tensor, norm: float) -> torch.Tensor:
    """Weighted sum over the scales, normalised."""
    if s.is_cuda:
        from . import _video_native
        out = _video_native.cambi_pool(s, norm)
        if out is not None:
            return out
    wts = torch.tensor(CAMBI_SCALE_WEIGHTS, dtype=torch.float64, device=s.device)
    return (s * wts).sum(1) / norm


def _speedup_active(opt: int, w: int, h: int) -> bool:
    pix = w * h
    thr = {1080: 1920 * 1080, 1440: 2560 * 1440, 2160: 3840 * 2160}.get(int(opt))
    return thr is not None and pix >= thr


def _reduce(t: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "none":
        return t
    if reduction == "mean":
        return t.mean()
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


def cambi(
    x: torch.Tensor,
    *,
    bit_depth: Optional[int] = None,
    enc_width: Optional[int] = None,
    enc_height: Optional[int] = None,
    enc_bitdepth: Optional[int] = None,
    window_size: int = 65,
    topk: float = _DEFAULT_TOPK,
    tvi_threshold: float = 0.019,
    vis_lum_threshold: float = 0.0,
    max_log_contrast: int = 2,
    eotf: str = _DEFAULT_EOTF,
    max_val: float = 1000.0,
    high_res_speedup: int = 0,
    reduction: str = "mean",
    backend: str = "auto",
) -> torch.Tensor:
    """No-reference CAMBI banding score (libvmaf ``cambi``). 0 is band-free;
    higher is worse; ~5 is where banding becomes annoying.

    Parameters mirror libvmaf's feature options (``cambi_topk`` is ``topk``,
    ``cambi_vis_lum_threshold`` is ``vis_lum_threshold``, ``cambi_eotf`` is
    ``eotf``, ``cambi_max_val`` is ``max_val``, ``cambi_high_res_speedup`` is
    ``high_res_speedup``). ``enc_width``/``enc_height`` name the resolution
    the clip was encoded at, when it has since been upscaled: the frame is
    nearest-neighbour decimated back to it first. ``enc_bitdepth`` (default:
    the input's) below 10 turns on the anti-dithering filter.

    Returns per-frame float64 scores (``reduction="none"``, shape ``(N,)``)
    or their mean.
    """
    P = _params(max_log_contrast, tvi_threshold, vis_lum_threshold, eotf, topk)
    frames_hw = x.shape[-2], x.shape[-1]
    ew, eh = _resolve_dims(frames_hw[1], frames_hw[0], enc_width, enc_height)
    s = _score_frames(x, "x", bit_depth=bit_depth, width=ew, height=eh,
                      enc_bitdepth=enc_bitdepth, window_size=window_size, P=P,
                      speedup_opt=high_res_speedup, backend=backend)
    return _reduce(s.clamp_max(float(max_val)), reduction)


def cambi_full_reference(
    ref: torch.Tensor,
    dist: torch.Tensor,
    *,
    bit_depth: Optional[int] = None,
    enc_width: Optional[int] = None,
    enc_height: Optional[int] = None,
    enc_bitdepth: Optional[int] = None,
    src_width: Optional[int] = None,
    src_height: Optional[int] = None,
    window_size: int = 65,
    topk: float = _DEFAULT_TOPK,
    tvi_threshold: float = 0.019,
    vis_lum_threshold: float = 0.0,
    max_log_contrast: int = 2,
    eotf: str = _DEFAULT_EOTF,
    max_val: float = 1000.0,
    high_res_speedup: int = 0,
    reduction: str = "mean",
    backend: str = "auto",
    return_components: bool = False,
):
    """Full-reference CAMBI (libvmaf ``cambi`` with ``full_ref=true``):
    ``max(0, cambi(dist) - cambi(ref))``, i.e. banding the encode *added*.

    The reference is scored at ``src_width`` x ``src_height`` (default: its
    own size, so no resize) with its own window; the distorted frame as in
    :func:`cambi`. ``return_components=True`` returns a dict with libvmaf's
    three outputs, ``cambi``, ``cambi_source`` and ``cambi_full_reference``.
    """
    if ref.shape != dist.shape:
        raise ValueError(f"shape mismatch: {tuple(ref.shape)} vs {tuple(dist.shape)}")
    P = _params(max_log_contrast, tvi_threshold, vis_lum_threshold, eotf, topk)
    h, w = dist.shape[-2], dist.shape[-1]
    ew, eh = _resolve_dims(w, h, enc_width, enc_height)
    sw = int(src_width) if src_width else 0
    sh = int(src_height) if src_height else 0
    if sw == 0 or sh == 0:
        sw, sh = w, h
    if (sw > ew and sh < eh) or (sw < ew and sh > eh):
        raise ValueError("src and enc resolutions must be ordered the same way in both axes")
    if sw < ew or sh < eh:
        raise ValueError(f"src {sw}x{sh} is smaller than the encode size {ew}x{eh}; "
                         "libvmaf refuses that too")
    common = dict(bit_depth=bit_depth, enc_bitdepth=enc_bitdepth,
                  window_size=window_size, P=P, speedup_opt=high_res_speedup,
                  backend=backend)
    d = _score_frames(dist, "dist", width=ew, height=eh, **common)
    s = _score_frames(ref, "ref", width=sw, height=sh, **common)
    mv = float(max_val)
    full = (d - s).clamp_min(0.0).clamp_max(mv)
    if return_components:
        return {"cambi": _reduce(d.clamp_max(mv), reduction),
                "cambi_source": _reduce(s.clamp_max(mv), reduction),
                "cambi_full_reference": _reduce(full, reduction)}
    return _reduce(full, reduction)
