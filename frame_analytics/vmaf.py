"""VMAF -- libvmaf's *float* VMAF and its elementary features, in PyTorch.

A transcription of libvmaf 3.2 (``libvmaf/src/feature/float_vif.c``,
``vif_tools.c``, ``float_adm.c``, ``adm.c``, ``adm_tools.c``,
``float_motion.c``, ``motion.c``, ``predict.c``, ``svm.cpp``), validated
frame by frame against the ``vmaf`` CLI / ``libvmaf.so`` (see
``bench/validate_vmaf.py``). Unlike :func:`frame_analytics.adm_like`, this is
the real thing: same filters, same border rules, same float32 arithmetic.

Public API
----------
:func:`vmaf`
    Per-frame (``reduction="none"``) or clip-mean VMAF from a libvmaf JSON
    model (``vmaf_float_v0.6.1`` by default; ``vmaf_float_4k_v0.6.1`` and
    ``vmaf_float_v0.6.1neg`` ship too, or pass a path).
:func:`vmaf_features`
    Every feature the model consumes, as a dict of per-frame tensors.
:func:`vmaf_vif`, :func:`vmaf_adm`, :func:`vmaf_motion`
    ``float_vif`` (``vif_scale0..3``), ``float_adm`` (``adm2`` and
    ``adm_scale0..3``), ``float_motion`` (``motion`` / ``motion2``).

Time axis
---------
VMAF is a *video* metric: ``motion2`` compares each reference frame with its
neighbours. The leading dimension ``N`` of a ``(N, C, H, W)`` input is
therefore **time**, frame 0 first -- not a batch of unrelated images. A
``(C, H, W)`` / ``(H, W)`` input is a one-frame clip (``motion2 = 0``, as
libvmaf scores the first frame). To score several independent clips, call
once per clip, or use :class:`frame_analytics.VMAF`, which also streams a
clip chunk by chunk and carries the motion state across calls.

Input
-----
libvmaf scores the luma plane only:

* ``(N, 1, H, W)``: Y planes.
* ``(N, 3, H, W)`` with ``yuv=True``: YUV 4:4:4 planes; channel 0 is used.
  (For 4:2:0 / 4:2:2 just pass the Y plane -- chroma is never read.)
* ``(N, 3, H, W)`` RGB with ``luma="bt709"`` (or ``"bt601"``): converted to
  luma first. That is *not* what libvmaf does to a YUV file, so only use it
  when there is no YUV source.

Sample values follow libvmaf's ``picture_copy``: features are computed on
``Y / 2**(bit_depth - 8) - 128`` in float32, so a 10-bit clip is scored in
8-bit units (``/4``), exactly as the ``vmaf`` CLI does. ``bit_depth``
defaults to 8 for ``uint8``; it is required for 16-bit integer dtypes. Float
input with ``bit_depth`` is read as code values (``0..2**bd-1``); float input
without it is read as ``0..data_range`` (default 1.0) and mapped to 8-bit
units by ``* 255 / data_range``.

Accuracy
--------
Every filter tap, ratio, threshold and constant is computed in float32 in
libvmaf's own operation order (double where libvmaf promotes to double), and
(``exact=True``, the default) every sum is accumulated as libvmaf
accumulates it: float32, row by row. ADM's ``adm_decouple`` multiplies by
libvmaf's ``rcp_s`` -- the x86 reciprocal *estimate* plus one Newton step,
whose table differs between CPU vendors -- and the kernels use that same
instruction on the CPU and a copy of the host's table on CUDA, so on the
machine libvmaf runs on every feature is bit-identical to libvmaf's, on CPU
and on CUDA. (On non-x86 hosts libvmaf divides, and so do the kernels.) ADM
is pooled with the C library's ``powf``, as libvmaf pools it. The score
is a float64 sum of ``exp``: the C library's for CUDA frames, torch's on the
CPU, so the two devices' scores can differ by ~1e-11. Measured
against ``libvmaf.so`` 3.2: docs/video.md ("VMAF") and
``bench/validate_vmaf.py``.

Implementation
--------------
The feature extraction runs in the ``fa_video_cpu`` / ``fa_video_cuda``
native kernels (shared with CAMBI and XPSNR; prebuilt in wheels, otherwise
compiled once and cached) -- one call per chunk of frames, no ``torch.compile``.
They filter, score and add up a band of rows at a time, so no per-pixel map
is kept: 8 frames of 1080p need about 100 MiB on CUDA and next to nothing on
the CPU beyond the images of the next scale.
Without them (``FA_NATIVE=0``, no compiler, no prebuilt binary) a plain
torch path computes the same features, slowly, with an exact ``1/d`` where
libvmaf multiplies by ``rcp_s`` (``adm*`` within ~2e-7 of libvmaf).

Not implemented: libvmaf's integer VMAF (``vmaf_v0.6.1.json`` without
``float``), bootstrap models (``vmaf_b_*``), ``vif_kernelscale`` /
``vif_prescale``, ``adm_csf_mode`` other than Watson97, the ``motion3`` /
AIM / ADM3 features (unused by the shipped models).

Not differentiable in a useful way (clips, thresholds, branches); use it as
a measurement.
"""

from __future__ import annotations

import functools
import json
import math
import pathlib
import platform
import threading
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

from . import functional as _F

__all__ = [
    "vmaf",
    "vmaf_features",
    "vmaf_vif",
    "vmaf_adm",
    "vmaf_motion",
    "load_vmaf_model",
    "available_vmaf_models",
    "VMAF_FEATURE_NAMES",
]

_MODEL_DIR = pathlib.Path(__file__).resolve().parent / "weights" / "vmaf"

#: Feature names as libvmaf's JSON/XML output aliases them.
VMAF_FEATURE_NAMES = (
    "adm2", "adm_scale0", "adm_scale1", "adm_scale2", "adm_scale3",
    "motion", "motion2",
    "vif_scale0", "vif_scale1", "vif_scale2", "vif_scale3",
)

_f32 = np.float32


# --------------------------------------------------------------------------- #
# constants, computed exactly as libvmaf computes them (float32 where C does)
# --------------------------------------------------------------------------- #

def _vif_filter(scale: int) -> Tuple[float, ...]:
    """``vif_get_filter(scale, kernelscale=1)``: float32 Gaussian taps.

    ``get_1d_gaussian_kernel`` in ``vif_tools.c``: size ``2**(4-s)+1``,
    sigma ``size/5`` (float), each tap ``(float)exp(double)`` divided by a
    float ``1/(sigma*sqrt(2pi))``, normalised by a float running sum.
    """
    size = (1 << (4 - scale)) + 1
    stdev = _f32(size / _f32(5.0))
    sd = float(stdev)
    k = (size - 1) // 2
    den = _f32(1.0 / (sd * math.sqrt(2.0 * math.pi)))
    out = []
    acc = _f32(0.0)
    for i in range(size):
        x = float(i - k)
        num = _f32(math.exp(-0.5 * x / sd * x / sd))
        v = _f32(num / den)
        out.append(v)
        acc = _f32(acc + v)
    return tuple(float(_f32(v / acc)) for v in out)


_VIF_FILTERS = tuple(_vif_filter(s) for s in range(4))

#: ``FILTER_5_s`` of ``motion_tools.h``.
_MOTION_FILTER = tuple(float(_f32(v)) for v in (
    0.054488685, 0.244201342, 0.402619947, 0.244201342, 0.054488685))

#: ``dwt2_db2_coeffs_lo_s`` / ``_hi_s`` of ``adm_tools.c`` (float32).
_DB2_LO = tuple(float(_f32(v)) for v in (
    0.482962913144690, 0.836516303737469, 0.224143868041857, -0.129409522550921))
_DB2_HI = tuple(float(_f32(v)) for v in (
    -0.129409522550921, -0.224143868041857, 0.836516303737469, -0.482962913144690))

# double literals in adm_tools.c: the products they enter are formed in double
_ONE_BY_30 = 0.0333333351
_ONE_BY_15 = 0.0666666701
_COS_1DEG_SQ = float(_f32(math.cos(math.pi / 180.0) ** 2))
_ADM_BORDER_FACTOR = 0.1

# log2f_approx (vif_tools.c, VIF_OPT_FAST_LOG2): Horner on the mantissa.
_LOG2_POLY = tuple(float(_f32(v)) for v in (
    -0.012671635276421, 0.064841182402670, -0.157048836463065,
    0.257167726303123, -0.353800560300520, 0.480131410397451,
    -0.721314327952201, 1.442694803896991, 0.0))


def _dwt_quant_step(lam: int, theta: int, nvd: float = 3.0,
                    display_h: int = 1080) -> float:
    """``dwt_quant_step`` (adm_tools.h), Watson et al. 1997, Y channel."""
    a, k, f0 = _f32(0.495), _f32(0.466), _f32(0.401)
    g = (_f32(1.501), _f32(1.0), _f32(0.534), _f32(1.0))[theta]
    amp = (
        (0.62171, 0.67234, 0.72709, 0.67234),
        (0.34537, 0.41317, 0.49428, 0.41317),
        (0.18004, 0.22727, 0.28688, 0.22727),
        (0.091401, 0.11792, 0.15214, 0.11792),
        (0.045943, 0.059758, 0.077727, 0.059758),
        (0.023013, 0.030018, 0.039156, 0.030018),
    )[lam][theta]
    amp = float(_f32(amp))
    r = _f32(nvd * display_h * math.pi / 180.0)
    temp = _f32(math.log10(math.pow(2.0, lam + 1) * float(f0) * float(g) / float(r)))
    # k * temp * temp is float * float * float in C: no promotion to double
    ktt = _f32(_f32(k * temp) * temp)
    q = _f32(2.0 * float(a) * math.pow(10.0, float(ktt)) / amp)
    return float(q)


def _adm_rfactor(scale: int) -> Tuple[float, float, float]:
    """CSF weights ``{h, v, d}`` of ``adm_csf_s`` (Watson97 mode)."""
    f1 = float(_f32(_f32(1.0) / _f32(_dwt_quant_step(scale, 1))))
    f2 = float(_f32(_f32(1.0) / _f32(_dwt_quant_step(scale, 2))))
    return (f1, f1, f2)


_ADM_RFACTORS = tuple(_adm_rfactor(s) for s in range(4))


# --------------------------------------------------------------------------- #
# input front end
# --------------------------------------------------------------------------- #

_MIN_SIDE = 32

_UINT16 = getattr(torch, "uint16", None)


def _check_int(t4: torch.Tensor, bit_depth: Optional[int]):
    """Integer code values: resolve and validate ``bit_depth`` and the sample
    range. Returns ``(samples, bit_depth)``; int16 at 16 bits comes back as
    its uint16 bits in int32."""
    dt = t4.dtype
    if bit_depth is None:
        if dt is torch.uint8:
            bit_depth = 8
        else:
            raise ValueError(f"{dt} input needs bit_depth= (8, 10, 12 or 16)")
    if bit_depth not in (8, 10, 12, 16):
        raise ValueError(f"bit_depth must be 8, 10, 12 or 16, got {bit_depth}")
    if dt is torch.int16 and bit_depth == 16:
        # a 16-bit plane in int16 storage: the bits are uint16 (as CAMBI reads them)
        return t4.to(torch.int32) & 0xFFFF, bit_depth
    if not (dt is torch.uint8 and bit_depth == 8) and not (
            _UINT16 is not None and dt is _UINT16 and bit_depth == 16):
        lo, hi = torch.aminmax(t4 if dt in (torch.int16, torch.int32, torch.int64)
                               else t4.to(torch.int32))
        lo, hi = int(lo), int(hi)
        if lo < 0 or hi >= (1 << bit_depth):
            raise ValueError(f"{bit_depth}-bit input must lie in 0..{(1 << bit_depth) - 1}, "
                             f"got samples in {lo}..{hi}")
    return t4, bit_depth


def _to_luma(t: torch.Tensor, *, bit_depth: Optional[int], yuv: bool, luma,
             data_range: Optional[float]) -> torch.Tensor:
    """Any accepted input -> ``(N, 1, H, W)`` integer or float32 samples, tagged
    with what turns them into libvmaf's units (:func:`_scale_of`); the kernels
    do that themselves, on the fly."""
    t4 = _F._as_nchw(t)
    if t4.shape[0] == 0:
        raise ValueError("VMAF needs at least one frame, got N=0")
    c = t4.shape[1]
    if c == 3:
        if yuv:
            t4 = t4[:, :1]
        elif luma is not None:
            mode = _F._resolve_luma(luma)
            if not t4.dtype.is_floating_point:
                # integer RGB: the same bit-depth and range rules as a Y plane,
                # then luma in code values of that depth
                t4, bit_depth = _check_int(t4, bit_depth)
                t4 = _F.rgb_to_luma(t4, mode, data_range=float((1 << bit_depth) - 1),
                                    dtype=torch.float32)
            else:
                L = (float(data_range) if data_range is not None
                     else float((1 << bit_depth) - 1) if bit_depth is not None else 1.0)
                t4 = _F.rgb_to_luma(t4, mode, data_range=L, dtype=torch.float32)
        else:
            raise ValueError(
                "3-channel input: pass yuv=True for YUV 4:4:4 planes (channel 0 "
                "is Y, as libvmaf scores it), or luma='bt709'/'bt601' to convert "
                "RGB to luma first")
    elif c != 1:
        raise ValueError(f"expected 1 (Y) or 3 (YUV/RGB) channels, got {c}")
    h, w = t4.shape[-2:]
    if min(h, w) < _MIN_SIDE:
        raise ValueError(f"VMAF needs frames of at least {_MIN_SIDE}x{_MIN_SIDE}, "
                         f"got {h}x{w}")

    dt = t4.dtype
    if not dt.is_floating_point:
        t4, bit_depth = _check_int(t4, bit_depth)
        return _raw(t4, bit_depth)
    if bit_depth is not None:
        if bit_depth not in (8, 10, 12, 16):
            raise ValueError(f"bit_depth must be 8, 10, 12 or 16, got {bit_depth}")
        return _raw(t4.to(torch.float32), 0.5 ** (bit_depth - 8))
    L = 1.0 if data_range is None else float(data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    return _raw(t4.to(torch.float32), 255.0 / L)


def _raw(t: torch.Tensor, scale: Union[int, float]) -> torch.Tensor:
    """Samples left as they are; ``scale`` rides along on a fresh tensor object."""
    if t.dtype not in (torch.uint8, torch.int16, torch.int32, torch.float32, _UINT16):
        t = t.to(torch.int32)
    t = t.detach()
    t._fa_scale = scale
    return t


def _scale_of(t: torch.Tensor) -> Union[int, float, None]:
    """The bit depth of integer code values, the factor to 8-bit code values
    of float samples, or ``None``: floats in libvmaf's units (``Y - 128``)."""
    return getattr(t, "_fa_scale", None if t.dtype.is_floating_point else 8)


def _units(t: torch.Tensor, scale: Union[int, float, None]) -> torch.Tensor:
    """``picture_copy``: ``(float)code / 2**(bpc-8) - 128`` in float32 (the
    division is exact: a power of two)."""
    if scale is None:
        return t
    mul = scale if t.dtype.is_floating_point else 0.5 ** (scale - 8)
    y = t.to(torch.float32)
    return (y if mul == 1.0 else y * mul) - 128.0


def _prep_pair(ref, dist, bit_depth, yuv, luma, data_range):
    if ref.shape != dist.shape:
        raise ValueError(f"shape mismatch: {tuple(ref.shape)} vs {tuple(dist.shape)}")
    if ref.device != dist.device:
        raise ValueError(f"device mismatch: {ref.device} vs {dist.device}")
    kw = dict(bit_depth=bit_depth, yuv=yuv, luma=luma, data_range=data_range)
    r, d = _to_luma(ref, **kw), _to_luma(dist, **kw)
    if r.dtype != d.dtype:      # e.g. uint8 ref with an int16 dist
        r, d = _units(r, _scale_of(r)), _units(d, _scale_of(d))
    return r, d


# --------------------------------------------------------------------------- #
# native kernels: fa_video_cpu / fa_video_cuda
# --------------------------------------------------------------------------- #
#
# The whole feature extraction of a chunk -- conversion, VIF's four scales,
# ADM's four DWT levels, the motion blur and SAD -- is one call into the
# fa_video_* library (built without fast-math, like CAMBI's), which returns
# libvmaf's raw accumulators. The torch code further down is the fallback
# for when that library is unavailable (FA_NATIVE=0, no compiler and no
# prebuilt binary): same numbers except ADM's reciprocal, much slower.

_FLAG_VIF, _FLAG_ADM, _FLAG_MOTION, _FLAG_EXACT, _FLAG_DIVIDE = 1, 2, 4, 8, 16

#: ``False`` divides where libvmaf multiplies by its reciprocal estimate
#: (``rcp_s``) -- what libvmaf itself does on non-x86 hosts. For tests.
_USE_RCP = True
_IS_X86 = platform.machine().lower() in ("x86_64", "amd64", "x64", "i386", "i686", "x86")

_params_cache: dict = {}


def _native_params(vif_egl: float) -> np.ndarray:
    """The float32 constants the kernels take, in their order (filters,
    DWT taps, CSF weights, thresholds, the log2 polynomial)."""
    key = float(vif_egl)
    p = _params_cache.get(key)
    if p is None:
        vals = []
        for f in _VIF_FILTERS:
            vals += list(f)
        vals += list(_MOTION_FILTER) + list(_DB2_LO) + list(_DB2_HI)
        for s in range(4):
            vals += [_ADM_RFACTORS[s][0], _ADM_RFACTORS[s][2]]
        sigma_max_inv = float(_f32(_f32(2.0) ** 2 / (255.0 * 255.0)))
        vals += [_COS_1DEG_SQ, float(_f32(1e-30)), float(_f32(1e-10)), sigma_max_inv,
                 float(_f32(key))]
        vals += list(_LOG2_POLY)
        p = np.ascontiguousarray(vals, dtype=np.float32)
        _params_cache[key] = p
    return p


_DTYPE_CODE = {torch.uint8: 0, torch.int16: 2, torch.int32: 3, torch.float32: 4}
if _UINT16 is not None:
    _DTYPE_CODE[_UINT16] = 1


def _native_layout(r: torch.Tensor, d: Optional[torch.Tensor]):
    """Tensors the kernels can read (unit column stride, one shared frame /
    row stride), or ``None``."""
    if r.dtype not in _DTYPE_CODE or (d is not None and d.dtype != r.dtype):
        return None
    ok = r.stride(-1) == 1 and (d is None or d.stride() == r.stride())
    if not ok:
        r = r.contiguous()
        d = None if d is None else d.contiguous()
    return r, d


def _native_acc(r: torch.Tensor, d: Optional[torch.Tensor], scale, flags: int,
                vif_egl: float, adm_egl: float, prev_blur: Optional[torch.Tensor]):
    """Raw accumulators of one chunk from the native kernels, or ``None``."""
    dev = r.device
    if dev.type not in ("cpu", "cuda"):
        return None
    from . import _video_native as vn
    lay = _native_layout(r, d)
    if lay is None:
        return None
    r, d = lay
    n, _, h, w = r.shape
    if prev_blur is not None:
        prev_blur = prev_blur.to(device=dev, dtype=torch.float32).contiguous()
    code = _DTYPE_CODE[r.dtype]
    if code < 4:
        div = float(1 << (scale - 8))
    elif scale is None:
        div = 1.0
    else:
        code, div = 5, float(scale)     # a factor
    if not _USE_RCP:
        flags |= _FLAG_DIVIDE
    params = _native_params(vif_egl)
    try:
        return vn.vmaf_acc(r, d, code, n, h, w, div, flags, params, 2.0, float(adm_egl),
                           prev_blur)
    except MemoryError:
        raise                   # the torch path would need more, not less
    except Exception as exc:  # noqa: BLE001 - KernelError, a failed build
        if vn._loud():
            raise
        import warnings
        warnings.warn(f"native VMAF kernels declined this call ({exc}); using the "
                      "torch path", RuntimeWarning, stacklevel=3)
        return None


# --------------------------------------------------------------------------- #
# libvmaf's accumulation (torch path): float32, row by row, left to right
# --------------------------------------------------------------------------- #
#
# libvmaf sums every per-pixel term in float32: an inner accumulator per row
# (left to right), added to an outer one row by row. On large flat frames
# that rounding moves a feature by up to ~2e-5 -- far more than everything
# else put together, because the per-pixel terms themselves are reproduced
# bit for bit. ``exact=True`` (the default) sums the same way.

try:  # pragma: no cover - depends on the environment
    import triton
    import triton.language as tl

    @triton.jit
    def _seq_rows_kernel(x_ptr, out_ptr, R, W, BLOCK: tl.constexpr):
        # one lane per row, columns in order: the loop-carried float32 add
        # is never reassociated, so this is the C loop exactly
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = rows < R
        base = x_ptr + rows.to(tl.int64) * W
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for j in range(0, W):
            acc += tl.load(base + j, mask=mask, other=0.0)
        tl.store(out_ptr + rows, acc, mask=mask)

    _HAVE_TRITON = True
except Exception:  # noqa: BLE001
    _HAVE_TRITON = False


def _seq_rows(x: torch.Tensor) -> torch.Tensor:
    """``(R, W)`` float32 -> ``(R,)``: each row summed left to right in float32."""
    r, w = x.shape
    if x.device.type == "cpu":
        # numpy's float32 cumsum is a sequential float32 add (torch's CPU
        # cumsum accumulates in double)
        a = np.cumsum(x.contiguous().numpy(), axis=1, dtype=np.float32)
        return torch.from_numpy(np.ascontiguousarray(a[:, -1]))
    if x.is_cuda and _HAVE_TRITON:
        x = x.contiguous()
        out = torch.empty(r, dtype=torch.float32, device=x.device)
        block = 128
        _seq_rows_kernel[(triton.cdiv(r, block),)](x, out, r, w, BLOCK=block)
        return out
    # portable: one vector add per column, across all rows at once
    xt = x.t().contiguous()
    acc = xt[0].clone()
    for j in range(1, w):
        acc.add_(xt[j])
    return acc


def _seq_sum(maps: torch.Tensor) -> torch.Tensor:
    """``(..., H, W)`` float32 -> ``(...)`` float32, libvmaf's order: rows
    left to right, then the row sums top to bottom."""
    lead = maps.shape[:-2]
    h, w = maps.shape[-2:]
    rows = _seq_rows(maps.reshape(-1, w).to(torch.float32))
    return _seq_rows(rows.view(-1, h)).view(lead)


# --------------------------------------------------------------------------- #
# float32 filters in libvmaf's tap order
# --------------------------------------------------------------------------- #

def _taps(src: torch.Tensor, dim: int, coeffs: Sequence[float], n: int,
          stride: int = 1) -> torch.Tensor:
    """``sum_k c_k * src[k + stride*i]`` for ``i < n`` along ``dim``.

    Accumulated left to right from zero, one rounding per multiply and per
    add -- the order of libvmaf's scalar and AVX loops (no FMA: libvmaf
    builds with ``-std=c11``, which turns contraction off).
    """
    acc = None
    for k, c in enumerate(coeffs):
        span = slice(k, k + stride * (n - 1) + 1, stride)
        sl = src[..., span, :] if dim == -2 else src[..., span]
        term = sl * c
        acc = term if acc is None else acc + term
    return acc


def _blur(x: torch.Tensor, coeffs: Sequence[float]) -> torch.Tensor:
    """Separable symmetric filter, vertical pass first, mirror borders.

    The mirror is libvmaf's ``i < 0 ? -i : i >= n ? 2n - i - 2`` -- torch's
    ``reflect`` padding.
    """
    return _filt1d(_filt1d(x, -2, coeffs), -1, coeffs)


def _filt1d(x: torch.Tensor, dim: int, coeffs: Sequence[float]) -> torch.Tensor:
    """One mirrored 1-D pass along ``dim`` (``-2`` or ``-1``), same size out.

    The interior is plain shifted slices of ``x``; only the ``r`` outputs at
    each end read the mirror, from a small padded slab. Padding the whole
    plane first costs as much as the filter itself on CPU, and indexing
    through the mirror everywhere keeps Inductor from vectorising the loads.
    """
    r = len(coeffs) // 2
    n = x.shape[dim]
    if n < 2 * r + 1:
        pad = (0, 0, r, r) if dim == -2 else (r, r, 0, 0)
        return _taps(F.pad(x, pad, mode="reflect"), dim, coeffs, n)
    mid = _taps(x, dim, coeffs, n - 2 * r)
    head = x.narrow(dim, 0, 2 * r + 1)
    tail = x.narrow(dim, n - 2 * r - 1, 2 * r + 1)
    if dim == -2:
        head = F.pad(head, (0, 0, r, 0), mode="reflect")
        tail = F.pad(tail, (0, 0, 0, r), mode="reflect")
    else:
        head = F.pad(head, (r, 0, 0, 0), mode="reflect")
        tail = F.pad(tail, (0, r, 0, 0), mode="reflect")
    top = _taps(head, dim, coeffs, r)
    bottom = _taps(tail, dim, coeffs, r + 1).narrow(dim, 1, r)
    return torch.cat([top, mid, bottom], dim=dim)


# --------------------------------------------------------------------------- #
# float_vif
# --------------------------------------------------------------------------- #

def _log2f_approx(x: torch.Tensor) -> torch.Tensor:
    """``log2f_approx``: exponent + 8-term Horner polynomial on the mantissa.

    Split with bit operations as the C does (``torch.frexp`` would also do,
    but Inductor cannot fuse it). ``x >= 1`` here, so no zero/negative/
    subnormal cases arise.
    """
    bits = x.view(torch.int32)
    expo = ((bits >> 23) & 0xFF) - 127
    remain = ((bits & 0x007FFFFF) | 0x3F800000).view(torch.float32)
    t = remain - 1.0
    var = torch.zeros_like(t)
    for c in _LOG2_POLY:
        var = var * t + c
    return expo.to(torch.float32) + var


def _vif_stat(mu1, mu2, xx, yy, xy, sigma_nsq: float, egl: float):
    """``vif_statistic_s`` per pixel: ``(num, den)`` float32 maps."""
    eps = float(_f32(1e-10))
    sigma_max_inv = float(_f32(_f32(sigma_nsq) ** 2 / (255.0 * 255.0)))
    s1 = xx - mu1 * mu1
    s2 = yy - mu2 * mu2
    s12 = xy - mu1 * mu2
    s1 = s1.clamp_min(0.0)
    s2 = s2.clamp_min(0.0)
    g = s12 / (s1 + eps)
    sv = s2 - g * s12
    zero = torch.zeros((), dtype=s1.dtype, device=s1.device)
    m1 = s1 < eps
    g = torch.where(m1, zero, g)
    sv = torch.where(m1, s2, sv)
    s1 = torch.where(m1, zero, s1)
    m2 = s2 < eps
    g = torch.where(m2, zero, g)
    sv = torch.where(m2, zero, sv)
    neg = g < 0.0
    sv = torch.where(neg, s2, sv)
    g = torch.where(neg, zero, g)
    sv = sv.clamp_min(eps)
    g = g.clamp_max(float(_f32(egl)))
    # the divisor sigma_nsq is a double in C: the quotient and the 1.0f + ...
    # are formed in double and rounded to float on the way into log2f
    s1d = s1.to(torch.float64)
    num_arg = (1.0 + (g * g * s1).to(torch.float64) / (sv.to(torch.float64) + sigma_nsq))
    den_arg = (1.0 + s1d / sigma_nsq)
    num = _log2f_approx(num_arg.to(torch.float32))
    den = _log2f_approx(den_arg.to(torch.float32))
    num = torch.where(s12 < 0.0, zero, num)
    low = s1d < sigma_nsq
    num = torch.where(low, 1.0 - s2 * sigma_max_inv, num)
    den = torch.where(low, torch.ones_like(den), den)
    return num, den


def _blur_dec2(x: torch.Tensor, coeffs: Sequence[float]) -> torch.Tensor:
    """``vif_dec2_s(_blur(x))``: the even rows/columns only, ``floor`` halving.

    Each kept output is computed exactly as the full filter computes it, so
    skipping the discarded three quarters changes nothing but the cost.
    """
    r = len(coeffs) // 2
    h, w = x.shape[-2:]
    xp = F.pad(x, (0, 0, r, r), mode="reflect")
    v = _taps(xp, -2, coeffs, h // 2, stride=2)
    vp = F.pad(v, (r, r, 0, 0), mode="reflect")
    return _taps(vp, -1, coeffs, w // 2, stride=2)


def _vif_level(cur: torch.Tensor, scale: int, sigma_nsq: float, egl: float,
               maps: bool = False):
    """One VIF scale on the stacked ``[ref; dist]`` image.

    Returns ``(num, den)`` per frame, float64 sums of libvmaf's float32
    per-pixel terms.
    """
    f = _VIF_FILTERS[scale]
    n = cur.shape[0] // 2      # from the shape: the batch may be dynamic
    x, y = cur[:n], cur[n:]
    # five separate planes rather than one packed tensor: Inductor then
    # folds the products into the vertical pass and the horizontal pass
    # into the statistic, instead of materialising the pack (-20% on CPU)
    vert = [_filt1d(q, -2, f) for q in (x, y, x * x, y * y, x * y)]
    mu1, mu2, xx, yy, xy = [_filt1d(q, -1, f) for q in vert]
    num, den = _vif_stat(mu1, mu2, xx, yy, xy, sigma_nsq, egl)
    if maps:                   # for _seq_sum: (2, N, H, W)
        return torch.stack([num[:, 0], den[:, 0]])
    return (num.sum(dim=(1, 2, 3), dtype=torch.float64),
            den.sum(dim=(1, 2, 3), dtype=torch.float64))


def _vif_down(cur: torch.Tensor, scale: int) -> torch.Tensor:
    return _blur_dec2(cur, _VIF_FILTERS[scale])


def _vif_acc_torch(r: torch.Tensor, d: torch.Tensor, *, sigma_nsq: float = 2.0,
                   egl: float = 100.0, exact: bool = True) -> torch.Tensor:
    """``(N, 4, 2)`` float64: each scale's num / den sum (torch path)."""
    cur = torch.cat([r, d], dim=0)
    out = []
    for s in range(4):
        if s:
            cur = _vif_down(cur, s)
        if exact:
            num, den = _seq_sum(_vif_level(cur, s, float(sigma_nsq), float(egl), True))
            num, den = num.to(torch.float64), den.to(torch.float64)
        else:
            num, den = _vif_level(cur, s, float(sigma_nsq), float(egl))
        out.append(torch.stack([num, den], dim=1))
    return torch.stack(out, dim=1)


def _vif_finish(acc: np.ndarray) -> np.ndarray:
    """``(N, 4)`` float64 ``vif_scale0..3`` from the accumulators; libvmaf
    keeps each scale's num and den as a float."""
    acc = acc.astype(np.float32).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        return acc[..., 0] / acc[..., 1]


# --------------------------------------------------------------------------- #
# float_adm
# --------------------------------------------------------------------------- #

def _pad_dwt(x: torch.Tensor, dim: int) -> torch.Tensor:
    """libvmaf's DWT extension: ``-1 -> 1``, ``n -> n-1``, ``n+1 -> n-2``."""
    n = x.shape[dim]
    return torch.cat([x.narrow(dim, 1, 1), x, x.narrow(dim, n - 1, 1),
                      x.narrow(dim, n - 2, 1)], dim=dim)


def _dwt2(x: torch.Tensor):
    """``adm_dwt2_s``: one Db2 level -> ``(a, v, h, d)``, ``ceil`` halving.

    Vertical pass first (lo and hi), then horizontal: ``a = lo/lo``,
    ``v = lo/hi``, ``h = hi/lo``, ``d = hi/hi`` (vertical/horizontal).
    (Reading the interior through plain slices and mirroring only the ends,
    as ``_filt1d`` does, measured slower here: 26 -> 35 ms at 8 x 1080p.)
    """
    h, w = x.shape[-2:]
    ho, wo = (h + 1) // 2, (w + 1) // 2
    xp = _pad_dwt(x, -2)
    lo = _taps(xp, -2, _DB2_LO, ho, stride=2)
    hi = _taps(xp, -2, _DB2_HI, ho, stride=2)
    lop = _pad_dwt(lo, -1)
    hip = _pad_dwt(hi, -1)
    a = _taps(lop, -1, _DB2_LO, wo, stride=2)
    v = _taps(lop, -1, _DB2_HI, wo, stride=2)
    hh = _taps(hip, -1, _DB2_LO, wo, stride=2)
    dd = _taps(hip, -1, _DB2_HI, wo, stride=2)
    return a, v, hh, dd


def _region(n: int) -> Tuple[int, int]:
    """``[start, end)`` of the scored region: ``int(n*0.1 - 0.5)`` in from each side."""
    lo = int(n * _ADM_BORDER_FACTOR - 0.5)
    return lo, n - lo


def _decouple(oh, ov, od, th, tv, td, egl: float):
    """``adm_decouple_s`` -> restored ``(rh, rv, rd)``; additive is ``t - r``."""
    eps = float(_f32(1e-30))

    # libvmaf's DIVS: on x86 a multiply by rcp_s(d) -- here by an exact 1/d,
    # the nearest torch has -- elsewhere a division
    recip = _USE_RCP and _IS_X86

    def restore(o, t):
        k = t * (1.0 / (o + eps)) if recip else t / (o + eps)
        k = k.clamp(0.0, 1.0)
        return k * o

    rh, rv, rd = restore(oh, th), restore(ov, tv), restore(od, td)
    ot_dp = oh * th + ov * tv
    o_mag = oh * oh + ov * ov
    t_mag = th * th + tv * tv
    flag = (ot_dp >= 0.0) & (ot_dp * ot_dp >= _COS_1DEG_SQ * o_mag * t_mag)
    if egl == 1.0:
        def lim(rst, t):
            pos = flag & (rst > 0.0)
            negm = flag & (rst < 0.0)
            rst = torch.where(pos, torch.minimum(rst, t), rst)
            return torch.where(negm, torch.maximum(rst, t), rst)
    else:
        g = float(egl)

        def lim(rst, t):
            # MIN(rst * egl, t) with egl a double: the product and the
            # comparison happen in double, the result is rounded to float
            pos = flag & (rst > 0.0)
            negm = flag & (rst < 0.0)
            sc = rst.to(torch.float64) * g
            t64 = t.to(torch.float64)
            lo = torch.where(sc < t64, sc, t64).to(torch.float32)
            hi = torch.where(sc > t64, sc, t64).to(torch.float32)
            return torch.where(pos, lo, torch.where(negm, hi, rst))

    return lim(rh, th), lim(rv, tv), lim(rd, td)


def _cm_pad(x: torch.Tensor) -> torch.Tensor:
    """Neighbour extension of ``ADM_CM_THRESH_S_*``: top/left ``-1 -> 1``,
    bottom/right ``n -> n-1``."""
    h, w = x.shape[-2:]
    x = torch.cat([x[..., 1:2, :], x, x[..., h - 1:h, :]], dim=-2)
    return torch.cat([x[..., 1:2], x, x[..., w - 1:w]], dim=-1)


def _cm_thresh(csf_a: Sequence[torch.Tensor], pad: bool = True) -> torch.Tensor:
    """Masking threshold: per angle, the 8 neighbours of ``|csf_a|/30`` plus
    ``|csf_a|/15`` at the centre, in ``ADM_CM_THRESH_S_I_J``'s order;
    summed over the three angles.

    ``pad=True``: same size as ``csf_a``, mirrored at the edges as
    ``ADM_CM_THRESH_S_*`` do. ``pad=False``: the interior only (one sample
    smaller on every side), whose neighbours are all real samples.
    """
    acc = None
    for a in csf_a:
        f = (a.abs().to(torch.float64) * _ONE_BY_30).to(torch.float32)
        if pad:
            absa = a.abs()
            f = _cm_pad(f)
        else:
            absa = a[..., 1:-1, 1:-1].abs()
        h, w = absa.shape[-2:]

        def nb(dy, dx):
            return f[..., 1 + dy:1 + dy + h, 1 + dx:1 + dx + w]

        s = nb(-1, -1)
        s = s + nb(-1, 0)
        s = s + nb(-1, 1)
        s = s + nb(0, -1)
        s = (s.to(torch.float64) + absa.to(torch.float64) * _ONE_BY_15).to(torch.float32)
        s = s + nb(0, 1)
        s = s + nb(1, -1)
        s = s + nb(1, 0)
        s = s + nb(1, 1)
        acc = s if acc is None else acc + s
    return acc


def _cube(x: torch.Tensor, top: int, bottom: int, left: int, right: int):
    reg = x[..., top:bottom, left:right]
    return reg * reg * reg


def _adm_level(cur: torch.Tensor, scale: int, egl: float, maps: bool = False):
    """One ADM scale on the stacked ``[ref; dist]`` image.

    Returns ``(band_a, acc)``: the next scale's input and the six cube
    accumulators of ``adm_cm_s`` (num h/v/d) and ``adm_csf_den_scale_s``
    (den h/v/d) -- ``(6, N)`` float64 sums, or with ``maps=True`` the
    ``(6, N, h, w)`` float32 terms for :func:`_seq_sum`.
    """
    n = cur.shape[0] // 2      # from the shape: the batch may be dynamic
    a, v, hh, dd = _dwt2(cur)
    h, w = a.shape[-2:]
    top, bottom = _region(h)
    left, right = _region(w)
    interior = top >= 1 and left >= 1
    if interior:
        # Everything outside the scored region +1 is never read: libvmaf does
        # not even compute it. Cropping here also makes the masking
        # neighbours plain slices -- no mirror needed.
        v, hh, dd = (b[..., top - 1:bottom + 1, left - 1:right + 1] for b in (v, hh, dd))
        rt, rb, rl, rr = 1, bottom - top + 1, 1, right - left + 1
    else:
        rt, rb, rl, rr = top, bottom, left, right
    oh, ov, od = hh[:n], v[:n], dd[:n]
    th, tv, td = hh[n:], v[n:], dd[n:]
    rh, rv, rd = _decouple(oh, ov, od, th, tv, td, egl)
    rf = _ADM_RFACTORS[scale]
    csf_a = [(th - rh) * rf[0], (tv - rv) * rf[1], (td - rd) * rf[2]]
    thr = _cm_thresh(csf_a, pad=not interior)
    nums, dens = [], []
    for rst, o, f in ((rh, oh, rf[0]), (rv, ov, rf[1]), (rd, od, rf[2])):
        if interior:              # thr covers exactly the scored region
            rst = rst[..., 1:-1, 1:-1]
            x = ((rst * f).abs() - thr).clamp_min(0.0)
            nums.append(_cube(x, 0, x.shape[-2], 0, x.shape[-1]))
        else:
            x = ((rst * f).abs() - thr).clamp_min(0.0)
            nums.append(_cube(x, top, bottom, left, right))
        dens.append(_cube((o * f).abs(), rt, rb, rl, rr))
    terms = torch.stack([t[:, 0] for t in nums + dens])      # (6, N, h, w)
    if maps:
        return a, terms
    return a, terms.sum(dim=(2, 3), dtype=torch.float64)


def _adm_acc_torch(r: torch.Tensor, d: torch.Tensor, *, egl: float = 100.0,
                   exact: bool = True) -> torch.Tensor:
    """``(N, 4, 6)`` float64: per level the cube sums num h/v/d, den h/v/d
    (torch path)."""
    cur = torch.cat([r, d], dim=0)
    out = []
    for s in range(4):
        if exact:
            cur, terms = _adm_level(cur, s, float(egl), True)
            acc = _seq_sum(terms).to(torch.float64)        # (6, N)
        else:
            cur, acc = _adm_level(cur, s, float(egl))
        out.append(acc.t())
    return torch.stack(out, dim=1)


def _powf(x: np.ndarray, y: float) -> np.ndarray:
    """libvmaf's ``powf``: the C library's (through the native CPU library;
    glibc's is not correctly rounded), else a float64 ``pow`` rounded once."""
    from . import _video_native
    out = None if _video_native._disabled() else _video_native.powf(x, y)
    if out is None:
        out = np.power(np.asarray(x, dtype=np.float64), float(y)).astype(np.float32)
    return out


@functools.lru_cache(maxsize=64)
def _adm_noise(full_h: int, full_w: int, noise_weight: float) -> np.ndarray:
    """``powf(area * noise_weight, 1/3)`` of the scored region per scale."""
    area = []
    h, w = full_h, full_w
    for _ in range(4):
        h, w = (h + 1) // 2, (w + 1) // 2
        top, bottom = _region(h)
        left, right = _region(w)
        area.append((right - left) * (bottom - top) * noise_weight)
    return _powf(np.asarray(area, dtype=np.float32), float(_f32(1.0 / 3.0)))


def _adm_finish(acc: np.ndarray, full_h: int, full_w: int,
                noise_weight: float = 0.03125) -> Tuple[np.ndarray, np.ndarray]:
    """``(adm2 (N,), scales (N, 4))`` float64 from the accumulators, per
    ``compute_adm``."""
    # float accumulators -> powf(accum, 1/3) + noise, summed h + v + d
    q = _powf(acc.astype(np.float32), float(_f32(1.0 / 3.0)))              # (N, 4, 6)
    q = q + _adm_noise(full_h, full_w, noise_weight)[:, None]              # float32
    nums = (q[..., 0] + q[..., 1] + q[..., 2]).astype(np.float64)
    dens = (q[..., 3] + q[..., 4] + q[..., 5]).astype(np.float64)
    limit = 1e-10 * (full_w * full_h) / (1920.0 * 1080.0)
    # one by one: the order of a sum() is numpy's business
    num = nums[:, 0] + nums[:, 1] + nums[:, 2] + nums[:, 3]
    den = dens[:, 0] + dens[:, 1] + dens[:, 2] + dens[:, 3]
    num[num < limit] = 0.0
    den[den < limit] = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        adm2 = num / den
        adm2[den == 0.0] = 1.0
        return adm2, nums / dens


# --------------------------------------------------------------------------- #
# float_motion
# --------------------------------------------------------------------------- #

def _motion_blur(r: torch.Tensor) -> torch.Tensor:
    return _blur(r, _MOTION_FILTER)


def _sad_acc(a: torch.Tensor, b: torch.Tensor, exact: bool = True) -> torch.Tensor:
    """``vmaf_image_sad_c``'s sum of ``|a - b|`` per frame, ``(N,)`` float64
    (a float32 value when ``exact``)."""
    if exact:
        return _seq_sum((a - b).abs()[:, 0]).to(torch.float64)
    return (a - b).abs().sum(dim=(1, 2, 3), dtype=torch.float64)


def _sad_finish(acc: np.ndarray, h: int, w: int) -> np.ndarray:
    """Mean absolute difference: ``(float)(accum / (w * h))``, ``(N,)`` float64."""
    return (acc.astype(np.float32) / _f32(w * h)).astype(np.float64)


def _motion2(m: np.ndarray) -> np.ndarray:
    """``motion2[i] = min(motion[i], motion[i+1])``; the last frame keeps
    ``motion[i]``; frame 0 is 0 (``motion[0]`` is 0)."""
    out = m.copy()
    np.minimum(m[:-1], m[1:], out=out[:-1])
    return out


# --------------------------------------------------------------------------- #
# model: libsvm nu-SVR, RBF kernel
# --------------------------------------------------------------------------- #

class VmafModel:
    """A parsed libvmaf JSON model (``LIBSVMNUSVR`` only)."""

    def __init__(self, path: Union[str, pathlib.Path]):
        path = pathlib.Path(path)
        with open(path, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        md = doc["model_dict"]
        if md.get("model_type") != "LIBSVMNUSVR":
            raise ValueError(f"{path.name}: only LIBSVMNUSVR models are supported, "
                             f"got {md.get('model_type')!r}")
        self.name = path.stem
        self.path = path
        self.feature_names = list(md["feature_names"])
        names = [_FEATURE_ALIASES.get(n) for n in self.feature_names]
        if None in names:
            bad = [n for n, a in zip(self.feature_names, names) if a is None]
            raise ValueError(f"{path.name}: unsupported features {bad} "
                             "(float VMAF features only)")
        self.features = names
        self.norm = md.get("norm_type", "none")
        if self.norm not in ("linear_rescale", "none"):
            raise ValueError(f"{path.name}: unsupported norm_type {self.norm!r}")
        slopes = md.get("slopes") or [1.0] * (len(names) + 1)
        intercepts = md.get("intercepts") or [0.0] * (len(names) + 1)
        self.slope, self.intercept = float(slopes[0]), float(intercepts[0])
        self.feat_slopes = [float(v) for v in slopes[1:]]
        self.feat_intercepts = [float(v) for v in intercepts[1:]]
        clip = md.get("score_clip")
        self.clip = (float(clip[0]), float(clip[1])) if clip else None
        st = md.get("score_transform")
        self.transform = dict(st) if st else None
        self.transform_enabled = bool(st) and bool(st.get("enabled", False))
        opts = md.get("feature_opts_dicts") or [{} for _ in names]
        self.adm_egl = 100.0
        self.vif_egl = 100.0
        for feat, o in zip(names, opts):
            for k, v in (o or {}).items():
                if k == "adm_enhn_gain_limit":
                    self.adm_egl = float(v)
                elif k == "vif_enhn_gain_limit":
                    self.vif_egl = float(v)
                else:
                    raise ValueError(f"{path.name}: unsupported feature option {k!r}")
        self._parse_svm(md["model"])
        self._dev_cache: dict = {}
        self._svr = None            # the native library's copy

    def _parse_svm(self, text: str) -> None:
        lines = text.replace("\r", "").split("\n")
        header = {}
        i = 0
        while i < len(lines) and lines[i].strip() != "SV":
            parts = lines[i].split()
            if parts:
                header[parts[0]] = parts[1:]
            i += 1
        if header.get("svm_type", [""])[0] != "nu_svr" or \
                header.get("kernel_type", [""])[0] != "rbf":
            raise ValueError("only nu_svr with an rbf kernel is supported")
        self.gamma = float(header["gamma"][0])
        self.rho = float(header["rho"][0])
        nf = len(self.features)
        coefs, svs = [], []
        for line in lines[i + 1:]:
            parts = line.split()
            if not parts:
                continue
            coefs.append(float(parts[0]))
            row = [0.0] * nf
            for p in parts[1:]:
                k, v = p.split(":")
                k = int(k)
                if not 1 <= k <= nf:
                    raise ValueError(f"support vector index {k} out of range")
                row[k - 1] = float(v)
            svs.append(row)
        if len(svs) != int(header["total_sv"][0]):
            raise ValueError("support vector count does not match total_sv")
        self.sv = np.asarray(svs, dtype=np.float64)
        self.coef = np.asarray(coefs, dtype=np.float64)

    def _tensors(self, device):
        key = str(device)
        t = self._dev_cache.get(key)
        if t is None:
            t = (torch.from_numpy(self.sv).to(device),
                 torch.from_numpy(self.coef).to(device),
                 torch.tensor(self.feat_slopes, dtype=torch.float64, device=device),
                 torch.tensor(self.feat_intercepts, dtype=torch.float64, device=device))
            self._dev_cache[key] = t
        return t

    def predict(self, feats: Dict[str, torch.Tensor], *, enable_transform: bool = False,
                disable_clip: bool = False) -> torch.Tensor:
        """Per-frame score from a dict of ``(N,)`` float64 feature tensors."""
        dev = feats[self.features[0]].device
        sv, coef, sl, ic = self._tensors(dev)
        x = torch.stack([feats[f].to(torch.float64) for f in self.features], dim=1)
        if self.norm == "linear_rescale":
            x = sl * x + ic
        d = x.unsqueeze(1) - sv.unsqueeze(0)            # (N, nSV, F)
        k = _exp(-self.gamma * (d * d).sum(dim=2))
        return self._score((k * coef).sum(dim=1) - self.rho, enable_transform, disable_clip)

    def _score(self, pred: torch.Tensor, enable_transform: bool,
               disable_clip: bool) -> torch.Tensor:
        """What ``predict.c`` does to the SVM's output."""
        if self.norm == "linear_rescale":
            pred = (pred - self.intercept) / self.slope
        if (self.transform_enabled or enable_transform) and self.transform:
            pred = self._apply_transform(pred)
        if self.clip is not None and not disable_clip:
            pred = pred.clamp(self.clip[0], self.clip[1])
        return pred

    def _predict_table(self, table: torch.Tensor, dev, *, enable_transform: bool = False,
                       disable_clip: bool = False) -> torch.Tensor:
        """:meth:`predict` for the features of frames on ``dev``, as
        :func:`_features` has them; the score is on the host.

        For CUDA frames the SVM runs in the native library (its launches would
        take longer than the few hundred ``exp``), adding up as libsvm does."""
        if dev.type == "cuda":
            from . import _video_native as vn
            if self._svr is None:
                linear = self.norm == "linear_rescale"
                nf = len(self.features)
                self._svr = vn.SvrModel(
                    [VMAF_FEATURE_NAMES.index(f) for f in self.features],
                    self.feat_slopes if linear else [1.0] * nf,
                    self.feat_intercepts if linear else [0.0] * nf,
                    self.sv, self.coef, self.gamma, self.rho)
            pred = vn.vmaf_svr(table, self._svr)
            if pred is not None:
                return self._score(pred, enable_transform, disable_clip)
        return self.predict(dict(zip(VMAF_FEATURE_NAMES, table.unbind(0))),
                            enable_transform=enable_transform, disable_clip=disable_clip)

    def _apply_transform(self, y_in: torch.Tensor) -> torch.Tensor:
        st = self.transform
        poly = [st.get(k) for k in ("p0", "p1", "p2")]
        if any(p is not None for p in poly):
            y = torch.zeros_like(y_in)
            if poly[0] is not None:
                y = y + float(poly[0])
            if poly[1] is not None:
                y = y + float(poly[1]) * y_in
            if poly[2] is not None:
                y = y + float(poly[2]) * y_in * y_in
        else:
            y = y_in
        knots = st.get("knots")
        if knots:
            y = _piecewise_linear(y, [(float(a), float(b)) for a, b in knots])
        if str(st.get("out_lte_in", "false")).lower() == "true":
            y = torch.where(y > y_in, y_in, y)
        if str(st.get("out_gte_in", "false")).lower() == "true":
            y = torch.where(y < y_in, y_in, y)
        return y


def _exp(x: torch.Tensor) -> torch.Tensor:
    """``torch.exp``. On the CPU, MKL opens a parallel region from about 100
    values on, whose threads then spin for milliseconds -- into the next
    frame's kernels. Shorter pieces stay on this thread, same bits."""
    if x.device.type != "cpu" or x.numel() > 4096:
        return torch.exp(x)
    return torch.cat([torch.exp(p) for p in x.reshape(-1).split(96)]).view(x.shape)


def _piecewise_linear(x: torch.Tensor, knots) -> torch.Tensor:
    """``piecewise_linear_mapping`` of predict.c (segments applied in order)."""
    y = torch.zeros_like(x)
    nseg = len(knots) - 1
    for i in range(nseg):
        (x0, y0), (x1, y1) = knots[i], knots[i + 1]
        if y0 == y1:
            fy = torch.full_like(x, y0)
        else:
            if x0 == 0:
                slope = (y1 - y0) / x1
                off = y0
            else:
                slope = (y1 - y0) / (x1 - x0)
                off = y0 - x0 * slope
            fy = slope * x + off
        inside = (x0 <= x) & (x <= x1)
        y = torch.where(inside, fy, y)
        if i == 0:
            y = torch.where(x < x0, fy, y)
        if i == nseg - 1:
            y = torch.where(x > x1, fy, y)
    return y


_FEATURE_ALIASES = {
    "VMAF_feature_adm2_score": "adm2",
    "VMAF_feature_motion2_score": "motion2",
    "VMAF_feature_vif_scale0_score": "vif_scale0",
    "VMAF_feature_vif_scale1_score": "vif_scale1",
    "VMAF_feature_vif_scale2_score": "vif_scale2",
    "VMAF_feature_vif_scale3_score": "vif_scale3",
    "VMAF_feature_adm_scale0_score": "adm_scale0",
    "VMAF_feature_adm_scale1_score": "adm_scale1",
    "VMAF_feature_adm_scale2_score": "adm_scale2",
    "VMAF_feature_adm_scale3_score": "adm_scale3",
    "VMAF_feature_motion_score": "motion",
}

_model_cache: dict = {}
_model_lock = threading.Lock()


def available_vmaf_models() -> Tuple[str, ...]:
    """Names of the libvmaf models shipped with this package."""
    return tuple(sorted(p.stem for p in _MODEL_DIR.glob("*.json")))


def load_vmaf_model(model: Union[str, pathlib.Path, VmafModel] = "vmaf_float_v0.6.1"
                    ) -> VmafModel:
    """A shipped model by name (``"vmaf_float_v0.6.1"``, ``"vmaf_float_4k_v0.6.1"``,
    ``"vmaf_float_v0.6.1neg"``) or any libvmaf ``.json`` model by path."""
    if isinstance(model, VmafModel):
        return model
    key = str(model)
    with _model_lock:
        m = _model_cache.get(key)
        if m is None:
            p = pathlib.Path(key)
            if p.suffix.lower() != ".json" and not p.is_file():
                p = _MODEL_DIR / (key + ".json")
            if not p.is_file():
                raise FileNotFoundError(
                    f"VMAF model {key!r} not found; shipped models: "
                    f"{list(available_vmaf_models())}, or pass a path to a "
                    "libvmaf .json model")
            m = VmafModel(p)
            _model_cache[key] = m
    return m


# --------------------------------------------------------------------------- #
# one chunk: raw accumulators (native or torch) -> features
# --------------------------------------------------------------------------- #

def _accumulate(r, d, bd, *, parts, vif_egl=100.0, adm_egl=100.0, prev_blur=None,
                exact=True) -> Dict[str, torch.Tensor]:
    """libvmaf's raw accumulators of one chunk: ``vif`` (N, 4, 2) num/den
    sums, ``adm`` (N, 4, 6) cube sums, ``sad`` (N,) |blur difference| sums,
    ``blur_last`` (1, 1, H, W) -- from the native kernels when they can take
    the call, else from the torch path."""
    flags = ((_FLAG_VIF if "vif" in parts else 0) | (_FLAG_ADM if "adm" in parts else 0)
             | (_FLAG_MOTION if "motion" in parts else 0) | (_FLAG_EXACT if exact else 0))
    res = _native_acc(r, d, bd, flags, vif_egl, adm_egl, prev_blur)
    if res is not None:
        return res
    out: Dict[str, torch.Tensor] = {}
    ru = _units(r, bd)
    du = None if d is None else _units(d, bd)
    if "vif" in parts:
        out["vif"] = _vif_acc_torch(ru, du, egl=float(vif_egl), exact=exact)
    if "adm" in parts:
        out["adm"] = _adm_acc_torch(ru, du, egl=float(adm_egl), exact=exact)
    if "motion" in parts:
        blur = _motion_blur(ru)
        n = blur.shape[0]
        sad = torch.zeros(n, dtype=torch.float64, device=blur.device)
        if prev_blur is not None:
            chain = torch.cat([prev_blur.to(blur), blur], dim=0)
            sad = _sad_acc(chain[1:], chain[:-1], exact)
        elif n > 1:
            sad[1:] = _sad_acc(blur[1:], blur[:-1], exact)
        out["sad"] = sad
        out["blur_last"] = blur[-1:]
    return out


#: The rows of a feature table, ``VMAF_FEATURE_NAMES``, that a part fills.
_ROWS = {"adm": slice(0, 5), "motion": slice(5, 7), "vif": slice(7, 11)}
_MOTION, _MOTION2 = 5, 6


def _features_chunk(r, d, bd, *, adm_egl=100.0, vif_egl=100.0, prev_blur=None,
                    parts=("adm", "motion", "vif"), exact=True):
    """``(table, blur_last)`` of one chunk; see :func:`_features`."""
    n, _, h, w = r.shape
    acc = _accumulate(r, d, bd, parts=parts, vif_egl=vif_egl, adm_egl=adm_egl,
                      prev_blur=prev_blur, exact=exact)
    blur = acc.get("blur_last")
    # a few dozen numbers per frame: one trip to the host, where powf has to
    # happen and where the rest takes less time than launching it would
    if "raw" in acc:
        from . import _video_native as vn
        return vn.vmaf_finish(acc["raw"].cpu(), n, h, w, [p in parts for p in _ROWS],
                              prev_blur is None), blur
    table = np.zeros((len(VMAF_FEATURE_NAMES), n))
    if "adm" in parts:
        adm2, scales = _adm_finish(acc["adm"].cpu().numpy(), h, w)
        table[0] = adm2
        table[1:5] = scales.T
    if "motion" in parts:
        m = _sad_finish(acc["sad"].cpu().numpy(), h, w)
        if prev_blur is None:
            m[0] = 0.0          # the first frame of a clip
        table[_MOTION] = m
        table[_MOTION2] = _motion2(m)
    if "vif" in parts:
        table[_ROWS["vif"]] = _vif_finish(acc["vif"].cpu().numpy()).T
    return torch.from_numpy(table), blur


def _table_dict(table: torch.Tensor, dev, parts=("adm", "motion", "vif")
                ) -> Dict[str, torch.Tensor]:
    """The features by name, on ``dev`` (one copy for all of them)."""
    rows = table.to(dev).unbind(0)
    return {name: v for p in parts
            for name, v in zip(VMAF_FEATURE_NAMES[_ROWS[p]], rows[_ROWS[p]])}


#: Frames per internal chunk = this many pixels / frame size (8 frames of
#: 1080p). Bounds peak memory on long clips.
_CHUNK_PIXELS = 8 * 1920 * 1080


def _features(r, d, *, adm_egl=100.0, vif_egl=100.0, prev_blur=None, exact=True,
              parts=("adm", "motion", "vif")):
    """Every feature of the clip ``r``/``d`` (from :func:`_prep_pair`), in
    chunks of :data:`_CHUNK_PIXELS`; the motion chain runs across chunks.

    Returns ``(table, blur_last)``: a float64 host tensor with a row per
    name in :data:`VMAF_FEATURE_NAMES` (zeros for the ``parts`` left out) and
    a column per frame; the last blurred frame, on the device, or ``None``."""
    bd = _scale_of(r)
    n, _, h, w = r.shape
    step = max(1, _CHUNK_PIXELS // (h * w))
    kw = dict(adm_egl=adm_egl, vif_egl=vif_egl, parts=parts, exact=exact)
    if n <= step:
        return _features_chunk(r, d, bd, prev_blur=prev_blur, **kw)
    chunks = []
    for i in range(0, n, step):
        t, prev_blur = _features_chunk(r[i:i + step], None if d is None else d[i:i + step], bd,
                                       prev_blur=prev_blur, **kw)
        chunks.append(t)
    table = torch.cat(chunks, dim=1)
    if "motion" in parts:
        table[_MOTION2] = torch.from_numpy(_motion2(table[_MOTION].numpy()))
    return table, prev_blur


def _clip_features(r, d, *, adm_egl, vif_egl, exact, pairs) -> torch.Tensor:
    """:func:`_features`' table of a clip (``pairs=False``, N = time) or of N
    independent one-frame clips (``pairs=True``): there every frame is its
    own clip's first frame, whose ``motion``/``motion2`` libvmaf reports as 0,
    so no motion is computed at all."""
    parts = ("adm", "vif") if pairs else ("adm", "motion", "vif")
    return _features(r, d, adm_egl=adm_egl, vif_egl=vif_egl, exact=exact, parts=parts)[0]


# --------------------------------------------------------------------------- #
# public functions
# --------------------------------------------------------------------------- #

def _reduce(t: torch.Tensor, reduction: str) -> torch.Tensor:
    if reduction == "none":
        return t
    if reduction == "mean":
        return t.mean(dim=0)
    raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")


@torch.no_grad()
def vmaf_vif(ref: torch.Tensor, dist: torch.Tensor, *, bit_depth: Optional[int] = None,
             yuv: bool = False, luma=None, data_range: Optional[float] = None,
             enhn_gain_limit: float = 100.0, reduction: str = "none",
             exact: bool = True) -> torch.Tensor:
    """libvmaf ``float_vif``: ``(N, 4)`` float64 ``vif_scale0..3`` per frame.

    ``enhn_gain_limit`` is ``vif_enhn_gain_limit`` (100 default; 1.0 for the
    NEG models). Frames are independent here, so ``N`` may be any batch.

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (closer to the true value,
    up to ~2e-5 away from libvmaf on large flat frames).
    """
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    if not enhn_gain_limit >= 1.0:
        raise ValueError("enhn_gain_limit must be >= 1")
    f, _ = _features(r, d, vif_egl=float(enhn_gain_limit), exact=exact, parts=("vif",))
    return _reduce(f[_ROWS["vif"]].t().contiguous().to(r.device), reduction)


@torch.no_grad()
def vmaf_adm(ref: torch.Tensor, dist: torch.Tensor, *, bit_depth: Optional[int] = None,
             yuv: bool = False, luma=None, data_range: Optional[float] = None,
             enhn_gain_limit: float = 100.0, return_scales: bool = False,
             reduction: str = "none", exact: bool = True):
    """libvmaf ``float_adm``: ``adm2`` per frame, ``(N,)`` float64.

    ``return_scales=True`` also returns ``(N, 4)`` ``adm_scale0..3``.
    ``enhn_gain_limit`` is ``adm_enhn_gain_limit`` (100 default, 1.0 = NEG).

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (closer to the true value,
    up to ~2e-5 away from libvmaf on large flat frames).
    """
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    if not enhn_gain_limit >= 1.0:
        raise ValueError("enhn_gain_limit must be >= 1")
    f, _ = _features(r, d, adm_egl=float(enhn_gain_limit), exact=exact, parts=("adm",))
    adm2 = f[0].to(r.device)
    if return_scales:
        scales = f[1:5].t().contiguous().to(r.device)
        return _reduce(adm2, reduction), _reduce(scales, reduction)
    return _reduce(adm2, reduction)


@torch.no_grad()
def vmaf_motion(ref: torch.Tensor, *, bit_depth: Optional[int] = None,
                yuv: bool = False, luma=None, data_range: Optional[float] = None,
                motion2: bool = True, reduction: str = "none",
                exact: bool = True) -> torch.Tensor:
    """libvmaf ``float_motion`` over a clip ``(N, C, H, W)``, N = time.

    ``motion2=True`` (default): ``motion2``, the feature VMAF uses,
    ``min(motion[i], motion[i+1])`` with the last frame keeping
    ``motion[N-1]``. ``motion2=False``: raw ``motion``, the mean absolute
    difference of the blurred frame to its predecessor (0 for frame 0).

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (closer to the true value,
    up to ~2e-5 away from libvmaf on large flat frames).
    """
    r = _to_luma(ref, bit_depth=bit_depth, yuv=yuv, luma=luma, data_range=data_range)
    f, _ = _features(r, None, exact=exact, parts=("motion",))
    return _reduce(f[_MOTION2 if motion2 else _MOTION].to(r.device), reduction)


@torch.no_grad()
def vmaf_features(ref: torch.Tensor, dist: torch.Tensor, *,
                  bit_depth: Optional[int] = None, yuv: bool = False, luma=None,
                  data_range: Optional[float] = None, adm_enhn_gain_limit: float = 100.0,
                  vif_enhn_gain_limit: float = 100.0,
                  exact: bool = True, pairs: bool = False) -> Dict[str, torch.Tensor]:
    """Every float VMAF feature of a clip, ``{name: (N,) float64}``.

    Names as libvmaf's output aliases them: ``adm2``, ``adm_scale0..3``,
    ``motion``, ``motion2``, ``vif_scale0..3``. ``N`` is time, unless
    ``pairs=True`` (see :func:`vmaf`).

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (closer to the true value,
    up to ~2e-5 away from libvmaf on large flat frames).
    """
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    return _table_dict(_clip_features(r, d, adm_egl=adm_enhn_gain_limit,
                                      vif_egl=vif_enhn_gain_limit, exact=exact,
                                      pairs=pairs), r.device)


@torch.no_grad()
def vmaf(ref: torch.Tensor, dist: torch.Tensor, *,
         model: Union[str, pathlib.Path, VmafModel] = "vmaf_float_v0.6.1",
         bit_depth: Optional[int] = None, yuv: bool = False, luma=None,
         data_range: Optional[float] = None, reduction: str = "mean",
         enable_transform: bool = False, disable_clip: bool = False,
         return_features: bool = False, exact: bool = True, pairs: bool = False):
    """libvmaf float VMAF of a clip. ``N`` (the leading dim) is **time**.

    ``pairs=True`` scores the ``N`` (ref, dist) pairs as independent
    one-frame clips instead -- what a batch of unrelated pairs (e.g. frame
    deduplication) wants. Each score is then what libvmaf gives that pair
    as a clip of its own (motion 0; every feature bit-identical, the SVM's
    float64 sums to ~1e-12), and nothing is computed across neighbours. With ``pairs=False`` a batch of unrelated pairs gets
    the motion *between* them, which inflates the scores.

    Returns the clip mean (``reduction="mean"``, libvmaf's pooled ``mean``)
    or the per-frame scores ``(N,)`` float64 (``"none"``). With
    ``return_features=True`` returns ``(score, features_dict)``.

    ``model``: ``"vmaf_float_v0.6.1"`` (default), ``"vmaf_float_4k_v0.6.1"``,
    ``"vmaf_float_v0.6.1neg"``, a path to a libvmaf JSON model, or a loaded
    :class:`VmafModel`. ``enable_transform`` / ``disable_clip`` are the
    ``vmaf -m ...:enable_transform=true:disable_clip=true`` switches.

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (closer to the true value,
    up to ~2e-5 away from libvmaf on large flat frames).
    """
    m = load_vmaf_model(model)
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    table = _clip_features(r, d, adm_egl=m.adm_egl, vif_egl=m.vif_egl, exact=exact,
                           pairs=pairs)
    score = _reduce(m._predict_table(table, r.device, enable_transform=enable_transform,
                                     disable_clip=disable_clip), reduction).to(r.device)
    if return_features:
        return score, _table_dict(table, r.device)
    return score


@torch.no_grad()
def _score_with_neighbours(ref, dist, prev_ref=None, next_ref=None, *,
                           model="vmaf_float_v0.6.1", bit_depth=None, yuv=False,
                           luma=None, data_range=None, enable_transform=False,
                           disable_clip=False, exact=True) -> Dict[str, torch.Tensor]:
    """One frame (``ref``/``dist`` ``(1, C, H, W)``) scored with its
    reference neighbours, for frame-at-a-time hosts (VapourSynth).

    ``prev_ref`` is ``None`` for the first frame of the clip (``motion = 0``),
    ``next_ref`` is ``None`` for the last (``motion2 = motion``) -- exactly
    the values the whole clip would give this frame.
    """
    m = load_vmaf_model(model)
    kw = dict(bit_depth=bit_depth, yuv=yuv, luma=luma, data_range=data_range)
    r, d = _prep_pair(ref, dist, **kw)
    table, _ = _features(r, d, adm_egl=m.adm_egl, vif_egl=m.vif_egl, exact=exact,
                         parts=("adm", "vif"))
    bd = _scale_of(r)
    seq = [r]
    if prev_ref is not None:
        seq.insert(0, _to_luma(prev_ref, **kw))
    if next_ref is not None:
        seq.append(_to_luma(next_ref, **kw))
    if any(s.dtype != r.dtype or _scale_of(s) != bd for s in seq):
        seq = [_units(s, _scale_of(s)) for s in seq]
        bd = None
    h, w = r.shape[-2:]
    acc = _accumulate(torch.cat(seq, dim=0), None, bd, parts=("motion",), exact=exact)
    # mot[k]: seq[k] against seq[k - 1]
    mot = _sad_finish(acc["sad"].cpu().numpy(), h, w)
    if prev_ref is not None:
        table[_MOTION] = table[_MOTION2] = float(mot[1])
        if next_ref is not None:
            table[_MOTION2] = float(np.minimum(mot[1], mot[2]))
    out = _table_dict(table, r.device)
    out["vmaf"] = m._predict_table(table, r.device, enable_transform=enable_transform,
                                   disable_clip=disable_clip).to(r.device)
    return out
