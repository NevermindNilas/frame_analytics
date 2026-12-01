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
libvmaf's own operation order, and (``exact=True``, the default) every sum is
accumulated as libvmaf accumulates it: float32, row by row. On CPU that
makes ``vif_scale*`` and ``motion*`` bit-identical to libvmaf, on CPU and on
CUDA (the compiled kernels run with Inductor's strict numerics: no FMA
contraction, IEEE division). ``adm`` divides with an exact ``1/x`` where
libvmaf multiplies by ``rcp_s`` -- a hardware reciprocal *estimate* refined
by one Newton step, whose table differs between CPU vendors -- so a few
pixels per frame can differ in the last bit, which moves ``adm*`` by ~1e-7
at most. Measured against ``libvmaf.so`` 3.2: README ("VMAF") and
``bench/validate_vmaf.py``.

Not implemented: libvmaf's integer VMAF (``vmaf_v0.6.1.json`` without
``float``), bootstrap models (``vmaf_b_*``), ``vif_kernelscale`` /
``vif_prescale``, ``adm_csf_mode`` other than Watson97, the ``motion3`` /
AIM / ADM3 features (unused by the shipped models).

Not differentiable in a useful way (clips, thresholds, branches); use it as
a measurement.
"""

from __future__ import annotations

import json
import math
import pathlib
import threading
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch._dynamo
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

_ONE_BY_30 = float(_f32(0.0333333351))
_ONE_BY_15 = float(_f32(0.0666666701))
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


def _to_luma(t: torch.Tensor, *, bit_depth: Optional[int], yuv: bool, luma,
             data_range: Optional[float]) -> torch.Tensor:
    """Any accepted input -> ``(N, 1, H, W)`` float32, libvmaf units - 128."""
    t4 = _F._as_nchw(t)
    c = t4.shape[1]
    if c == 3:
        if yuv:
            t4 = t4[:, :1]
        elif luma is not None:
            mode = _F._resolve_luma(luma)
            L = (float(data_range) if data_range is not None
                 else float((1 << bit_depth) - 1) if bit_depth is not None
                 else _F._infer_data_range(t4))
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
        if bit_depth is None:
            if dt is torch.uint8:
                bit_depth = 8
            else:
                raise ValueError(f"{dt} input needs bit_depth= (8, 10, 12 or 16)")
        if bit_depth not in (8, 10, 12, 16):
            raise ValueError(f"bit_depth must be 8, 10, 12 or 16, got {bit_depth}")
        return _code_to_units(t4, bit_depth)
    if bit_depth is not None:
        if bit_depth not in (8, 10, 12, 16):
            raise ValueError(f"bit_depth must be 8, 10, 12 or 16, got {bit_depth}")
        return _code_to_units(t4, bit_depth)
    L = 1.0 if data_range is None else float(data_range)
    if not L > 0:
        raise ValueError(f"data_range must be > 0, got {data_range!r}")
    y = t4.to(torch.float32)
    if L != 255.0:
        y = y * (255.0 / L)
    return y - 128.0


def _code_units_impl(t: torch.Tensor, scale: float) -> torch.Tensor:
    y = t.to(torch.float32)
    if scale != 1.0:
        y = y / scale                       # exact (a power of two)
    return y - 128.0


def _code_to_units(t: torch.Tensor, bit_depth: int) -> torch.Tensor:
    """``picture_copy``: ``(float)code / 2**(bpc-8) - 128``."""
    fn = _compiled(_code_units_impl, "vmaf:to_units", t)
    return fn(t, float(1 << (bit_depth - 8)))


def _prep_pair(ref, dist, bit_depth, yuv, luma, data_range):
    if ref.shape != dist.shape:
        raise ValueError(f"shape mismatch: {tuple(ref.shape)} vs {tuple(dist.shape)}")
    if ref.device != dist.device:
        raise ValueError(f"device mismatch: {ref.device} vs {dist.device}")
    kw = dict(bit_depth=bit_depth, yuv=yuv, luma=luma, data_range=data_range)
    return _to_luma(ref, **kw), _to_luma(dist, **kw)


#: Below this many pixels per frame the eager path is used: compiling a
#: specialised kernel set per frame size is not worth it for small frames,
#: whose eager cost is a few milliseconds.
_COMPILE_MIN_PIXELS = 256 * 256


#: Inductor's strict pointwise numerics (what ``numerics="strict_pointwise"``
#: implies): no FMA contraction in Triton, IEEE-rounded float32 division, no
#: flush-to-zero. Without them CUDA is not libvmaf: Triton contracts
#: ``a * b + c`` into an FMA, and VIF's ``E[x^2] - mu^2`` and ADM's angle
#: test are cancellations, where rounding the product first (as libvmaf does)
#: or not moves a variance across the ``sigma_nsq`` threshold -- measured
#: VMAF moved by up to 3e-3. No effect on the CPU (C++) kernels.
_STRICT_NUMERICS = {
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
    "eager_numerics.disable_ftz": True,
}


class _Compiled:
    """``torch.compile`` with the shared eager fallback of
    :class:`frame_analytics.functional._LazyCompiled`, compiled with
    :data:`_STRICT_NUMERICS`."""

    __slots__ = ("_fn", "_key", "_compiled", "_eager_only")

    def __init__(self, fn, key: str):
        self._fn = fn
        self._key = key
        self._compiled = None
        self._eager_only = False

    @property
    def active(self) -> bool:
        return _F._COMPILE_ENABLED and not self._eager_only

    def __call__(self, *args):
        if not self.active:
            return self._fn(*args)
        if self._compiled is None:
            try:
                from . import backend

                backend.ensure_host_compiler()
                self._compiled = torch.compile(
                    self._fn, dynamic=False, options=_STRICT_NUMERICS)
            except Exception:  # noqa: BLE001
                self._eager_only = True
                return self._fn(*args)
        try:
            return self._compiled(*args)
        except Exception as exc:  # noqa: BLE001
            import warnings

            warnings.warn(f"torch.compile failed for {self._key} "
                          f"({type(exc).__name__}); falling back to eager",
                          RuntimeWarning, stacklevel=2)
            self._eager_only = True
            return self._fn(*args)


_compiled_fns: dict = {}


def _compiled(fn, key: str, like: torch.Tensor):
    """``fn`` under ``torch.compile`` (one specialisation per frame size; the
    pyramid hands it several), or plain ``fn`` for small frames.

    Compiling keeps the arithmetic: Inductor preserves the order of the tap
    sums, and :class:`_Compiled` turns FMA contraction off.
    """
    if like.shape[-2] * like.shape[-1] < _COMPILE_MIN_PIXELS:
        return fn
    compiled = _compiled_fns.get(key)
    if compiled is None:
        compiled = _compiled_fns.setdefault(key, _Compiled(fn, key))
    if not compiled.active:
        return compiled

    def call(*args):
        # The frame count varies (chunk remainders, streaming); the spatial
        # sizes are what the kernels are tuned for. A dynamic batch dim keeps
        # one graph per frame size instead of one per (size, frame count),
        # which would also run into Dynamo's recompile limit.
        for a in args:
            if torch.is_tensor(a) and a.dim() == 4:
                torch._dynamo.maybe_mark_dynamic(a, 0)
        return compiled(*args)

    return call


# --------------------------------------------------------------------------- #
# libvmaf's accumulation: float32, row by row, left to right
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


# CPU: eight lines of C. A sequential float sum is one long dependency chain
# per row, which no torch op expresses (CPU cumsum accumulates in double);
# eight rows at a time keeps eight chains in flight. Built on first use with
# the host C compiler -- deliberately without -ffast-math, which would
# reassociate the very sum it exists to reproduce -- and cached next to the
# other JIT builds. Rows are split across threads from Python: ctypes drops
# the GIL for the call.
_SEQ_C_SOURCE = r"""
#include <stdint.h>
void fa_vmaf_seq_rows(const float *x, float *out, int64_t rows, int64_t w)
{
    int64_t r = 0;
    for (; r + 8 <= rows; r += 8) {
        float a[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        const float *p = x + r * w;
        for (int64_t j = 0; j < w; ++j)
            for (int k = 0; k < 8; ++k)
                a[k] += p[k * w + j];
        for (int k = 0; k < 8; ++k)
            out[r + k] = a[k];
    }
    for (; r < rows; ++r) {
        float a = 0;
        const float *p = x + r * w;
        for (int64_t j = 0; j < w; ++j)
            a += p[j];
        out[r] = a;
    }
}
"""
_seq_lib = None
_seq_lib_tried = False
_seq_lib_lock = threading.Lock()


def _seq_c_lib():
    """The compiled helper, or ``None`` (no compiler, Windows, FA_NATIVE=0)."""
    global _seq_lib, _seq_lib_tried
    if _seq_lib_tried:
        return _seq_lib
    with _seq_lib_lock:
        if _seq_lib_tried:
            return _seq_lib
        _seq_lib_tried = True
        try:
            import ctypes
            import hashlib
            import os
            import shutil
            import subprocess
            import sys
            if os.environ.get("FA_NATIVE") == "0" or sys.platform == "win32":
                return None
            cc = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc")
            if cc is None:
                return None
            from ._cabi import build_root
            tag = hashlib.sha256((_SEQ_C_SOURCE + cc).encode()).hexdigest()[:12]
            out = build_root() / f"fa_vmaf_seq_{tag}.so"
            if not out.is_file():
                out.parent.mkdir(parents=True, exist_ok=True)
                src = out.with_suffix(".c")
                src.write_text(_SEQ_C_SOURCE)
                tmp = out.with_name(out.name + f".{os.getpid()}.tmp")
                subprocess.run([cc, "-O2", "-std=c11", "-fPIC", "-shared",
                                "-ffp-contract=off", str(src), "-o", str(tmp)],
                               check=True, capture_output=True)
                os.replace(tmp, out)
            lib = ctypes.CDLL(str(out))
            fn = lib.fa_vmaf_seq_rows
            fn.restype = None
            fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                           ctypes.c_int64]
            _seq_lib = fn
        except Exception:  # noqa: BLE001 - optional accelerator
            _seq_lib = None
        return _seq_lib


_seq_pool = None


def _seq_rows_c(fn, x: torch.Tensor) -> torch.Tensor:
    global _seq_pool
    x = x.contiguous()
    r, w = x.shape
    out = torch.empty(r, dtype=torch.float32)
    threads = max(1, min(torch.get_num_threads(), r // 64))
    if threads == 1 or r * w < (1 << 18):
        fn(x.data_ptr(), out.data_ptr(), r, w)
        return out
    if _seq_pool is None:
        with _seq_lib_lock:          # VapourSynth calls from many threads
            if _seq_pool is None:
                from concurrent.futures import ThreadPoolExecutor
                _seq_pool = ThreadPoolExecutor(
                    max_workers=max(1, torch.get_num_threads()))
    step = -(-r // threads)
    step += -step % 8
    xp, op = x.data_ptr(), out.data_ptr()
    futs = [_seq_pool.submit(fn, xp + i * w * 4, op + i * 4, min(step, r - i), w)
            for i in range(0, r, step)]
    for f in futs:
        f.result()
    return out


def _seq_rows(x: torch.Tensor) -> torch.Tensor:
    """``(R, W)`` float32 -> ``(R,)``: each row summed left to right in float32."""
    r, w = x.shape
    if x.is_cuda and _HAVE_TRITON:
        x = x.contiguous()
        out = torch.empty(r, dtype=torch.float32, device=x.device)
        block = 128
        _seq_rows_kernel[(triton.cdiv(r, block),)](x, out, r, w, BLOCK=block)
        return out
    if x.device.type == "cpu":
        fn = _seq_c_lib()
        if fn is not None:
            return _seq_rows_c(fn, x)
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


def _vif_scores(r: torch.Tensor, d: torch.Tensor, *, sigma_nsq: float = 2.0,
                egl: float = 100.0, exact: bool = True) -> torch.Tensor:
    """``(N, 4)`` float64 ``vif_scale0..3`` (``num/den`` per scale)."""
    level = _compiled(_vif_level, "vmaf:vif_level", r)
    down = _compiled(_vif_down, "vmaf:vif_down", r)
    cur = torch.cat([r, d], dim=0)
    nums, dens = [], []
    for s in range(4):
        if s:
            cur = down(cur, s)
        if exact:
            num, den = _seq_sum(level(cur, s, float(sigma_nsq), float(egl), True))
        else:
            num, den = level(cur, s, float(sigma_nsq), float(egl))
        nums.append(num)
        dens.append(den)
    # libvmaf keeps each scale's num and den as a float
    num = torch.stack(nums, dim=1).to(torch.float32).to(torch.float64)
    den = torch.stack(dens, dim=1).to(torch.float32).to(torch.float64)
    return num / den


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

    def restore(o, t):
        k = t * (1.0 / (o + eps))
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
        f = a.abs() * _ONE_BY_30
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
        s = s + absa * _ONE_BY_15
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


def _adm_scores(r: torch.Tensor, d: torch.Tensor, *, egl: float = 100.0,
                noise_weight: float = 0.03125, exact: bool = True):
    """``(adm2 (N,), scales (N, 4))`` float64, per ``compute_adm``."""
    full_h, full_w = r.shape[-2:]
    level = _compiled(_adm_level, "vmaf:adm_level", r)
    cur = torch.cat([r, d], dim=0)
    third = float(_f32(1.0 / 3.0))
    nums, dens = [], []
    for s in range(4):
        if exact:
            cur, terms = level(cur, s, float(egl), True)
            acc = _seq_sum(terms)                       # (6, N) float32
        else:
            cur, acc = level(cur, s, float(egl))
            acc = acc.to(torch.float32)
        h, w = cur.shape[-2:]
        top, bottom = _region(h)
        left, right = _region(w)
        noise = float(np.power(_f32((right - left) * (bottom - top) * noise_weight),
                               _f32(third)))
        # float accumulators -> powf(accum, 1/3) + noise, summed h + v + d
        # powf(accum, 1/3): rounded once from float64 (float32 torch.pow is
        # SLEEF, 1 ulp)
        p = torch.pow(acc.to(torch.float64), third).to(torch.float32) + noise
        nums.append(p[0] + p[1] + p[2])
        dens.append(p[3] + p[4] + p[5])
    nums = torch.stack(nums, dim=1).to(torch.float64)
    dens = torch.stack(dens, dim=1).to(torch.float64)
    scales = nums / dens
    num = nums.sum(dim=1)
    den = dens.sum(dim=1)
    limit = 1e-10 * (full_w * full_h) / (1920.0 * 1080.0)
    num = torch.where(num < limit, torch.zeros_like(num), num)
    den = torch.where(den < limit, torch.zeros_like(den), den)
    adm2 = torch.where(den == 0.0, torch.ones_like(num), num / den)
    return adm2, scales


# --------------------------------------------------------------------------- #
# float_motion
# --------------------------------------------------------------------------- #

def _motion_blur_impl(r: torch.Tensor) -> torch.Tensor:
    return _blur(r, _MOTION_FILTER)


def _motion_blur(r: torch.Tensor) -> torch.Tensor:
    return _compiled(_motion_blur_impl, "vmaf:motion_blur", r)(r)


def _sad_impl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    h, w = a.shape[-2:]
    acc = (a - b).abs().sum(dim=(1, 2, 3), dtype=torch.float64).to(torch.float32)
    return (acc / float(w * h)).to(torch.float64)


def _absdiff_impl(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a - b).abs()


def _sad(a: torch.Tensor, b: torch.Tensor, exact: bool = True) -> torch.Tensor:
    """``vmaf_image_sad_c``: mean absolute difference, ``(N,)`` float64."""
    if exact:
        h, w = a.shape[-2:]
        diff = _compiled(_absdiff_impl, "vmaf:absdiff", a)(a, b)
        acc = _seq_sum(diff[:, 0])
        # a tensor divisor: eager CUDA divides by a Python scalar as a
        # multiply by its reciprocal, which is not the float division C does
        return (acc / torch.full_like(acc, float(w * h))).to(torch.float64)
    return _compiled(_sad_impl, "vmaf:sad", a)(a, b)


def _motion_from_blurred(blur: torch.Tensor, prev: Optional[torch.Tensor] = None,
                         exact: bool = True):
    """Raw ``motion`` per frame: SAD to the previous blurred frame (0 for the
    first frame of a clip, or ``prev``'s successor when ``prev`` is given)."""
    n = blur.shape[0]
    m = torch.zeros(n, dtype=torch.float64, device=blur.device)
    if prev is not None:
        chain = torch.cat([prev, blur], dim=0)
        return _sad(chain[1:], chain[:-1], exact)
    if n > 1:
        m[1:] = _sad(blur[1:], blur[:-1], exact)
    return m


def _motion2(m: torch.Tensor) -> torch.Tensor:
    """``motion2[i] = min(motion[i], motion[i+1])``; the last frame keeps
    ``motion[i]``; frame 0 is 0 (``motion[0]`` is 0)."""
    out = m.clone()
    if m.shape[0] > 1:
        out[:-1] = torch.minimum(m[:-1], m[1:])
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
        k = torch.exp(-self.gamma * (d * d).sum(dim=2))
        pred = (k * coef).sum(dim=1) - self.rho
        if self.norm == "linear_rescale":
            pred = (pred - self.intercept) / self.slope
        if (self.transform_enabled or enable_transform) and self.transform:
            pred = self._apply_transform(pred)
        if self.clip is not None and not disable_clip:
            pred = pred.clamp(self.clip[0], self.clip[1])
        return pred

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
    the last bit; ``exact=False`` sums in float64 (marginally faster, closer
    to the true value, up to ~2e-5 away from libvmaf on large flat frames).
    """
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    if not enhn_gain_limit >= 1.0:
        raise ValueError("enhn_gain_limit must be >= 1")
    return _reduce(_vif_scores(r, d, egl=float(enhn_gain_limit), exact=exact),
                   reduction)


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
    the last bit; ``exact=False`` sums in float64 (marginally faster, closer
    to the true value, up to ~2e-5 away from libvmaf on large flat frames).
    """
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    if not enhn_gain_limit >= 1.0:
        raise ValueError("enhn_gain_limit must be >= 1")
    adm2, scales = _adm_scores(r, d, egl=float(enhn_gain_limit), exact=exact)
    if return_scales:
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
    the last bit; ``exact=False`` sums in float64 (marginally faster, closer
    to the true value, up to ~2e-5 away from libvmaf on large flat frames).
    """
    r = _to_luma(ref, bit_depth=bit_depth, yuv=yuv, luma=luma, data_range=data_range)
    m = _motion_from_blurred(_motion_blur(r), exact=exact)
    return _reduce(_motion2(m) if motion2 else m, reduction)


@torch.no_grad()
def vmaf_features(ref: torch.Tensor, dist: torch.Tensor, *,
                  bit_depth: Optional[int] = None, yuv: bool = False, luma=None,
                  data_range: Optional[float] = None, adm_enhn_gain_limit: float = 100.0,
                  vif_enhn_gain_limit: float = 100.0,
                  exact: bool = True) -> Dict[str, torch.Tensor]:
    """Every float VMAF feature of a clip, ``{name: (N,) float64}``.

    Names as libvmaf's output aliases them: ``adm2``, ``adm_scale0..3``,
    ``motion``, ``motion2``, ``vif_scale0..3``. ``N`` is time.

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (marginally faster, closer
    to the true value, up to ~2e-5 away from libvmaf on large flat frames).
    """
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    out = _features(r, d, adm_egl=adm_enhn_gain_limit, vif_egl=vif_enhn_gain_limit,
                    exact=exact)
    out.pop("_blur_last", None)
    return out


#: Frames per internal chunk = this many pixels / frame size (8 frames of
#: 1080p). Bounds peak memory on long clips: the VIF stage alone holds ~10
#: float32 planes per frame.
_CHUNK_PIXELS = 8 * 1920 * 1080


def _features(r, d, *, adm_egl=100.0, vif_egl=100.0, prev_blur=None,
              want_motion=True, exact=True):
    """Every feature of the clip ``r``/``d`` (units already converted), in
    chunks of :data:`_CHUNK_PIXELS`; the motion chain runs across chunks."""
    n, _, h, w = r.shape
    step = max(1, _CHUNK_PIXELS // (h * w))
    if n <= step:
        return _features_chunk(r, d, adm_egl=adm_egl, vif_egl=vif_egl,
                               prev_blur=prev_blur, want_motion=want_motion,
                               exact=exact)
    parts = []
    for i in range(0, n, step):
        f = _features_chunk(r[i:i + step], d[i:i + step], adm_egl=adm_egl,
                            vif_egl=vif_egl, prev_blur=prev_blur,
                            want_motion=want_motion, exact=exact)
        if want_motion:
            prev_blur = f.pop("_blur_last")
        parts.append(f)
    out = {k: torch.cat([p[k] for p in parts]) for k in parts[0]}
    if want_motion:
        out["motion2"] = _motion2(out["motion"])
        out["_blur_last"] = prev_blur
    return out


def _features_chunk(r, d, *, adm_egl=100.0, vif_egl=100.0, prev_blur=None,
                    want_motion=True, exact=True):
    out: Dict[str, torch.Tensor] = {}
    adm2, ascales = _adm_scores(r, d, egl=float(adm_egl), exact=exact)
    out["adm2"] = adm2
    for s in range(4):
        out[f"adm_scale{s}"] = ascales[:, s]
    if want_motion:
        blur = _motion_blur(r)
        m = _motion_from_blurred(blur, prev_blur, exact)
        out["motion"] = m
        out["motion2"] = _motion2(m)
        out["_blur_last"] = blur[-1:]
    v = _vif_scores(r, d, egl=float(vif_egl), exact=exact)
    for s in range(4):
        out[f"vif_scale{s}"] = v[:, s]
    return out


@torch.no_grad()
def vmaf(ref: torch.Tensor, dist: torch.Tensor, *,
         model: Union[str, pathlib.Path, VmafModel] = "vmaf_float_v0.6.1",
         bit_depth: Optional[int] = None, yuv: bool = False, luma=None,
         data_range: Optional[float] = None, reduction: str = "mean",
         enable_transform: bool = False, disable_clip: bool = False,
         return_features: bool = False, exact: bool = True):
    """libvmaf float VMAF of a clip. ``N`` (the leading dim) is **time**.

    Returns the clip mean (``reduction="mean"``, libvmaf's pooled ``mean``)
    or the per-frame scores ``(N,)`` float64 (``"none"``). With
    ``return_features=True`` returns ``(score, features_dict)``.

    ``model``: ``"vmaf_float_v0.6.1"`` (default), ``"vmaf_float_4k_v0.6.1"``,
    ``"vmaf_float_v0.6.1neg"``, a path to a libvmaf JSON model, or a loaded
    :class:`VmafModel`. ``enable_transform`` / ``disable_clip`` are the
    ``vmaf -m ...:enable_transform=true:disable_clip=true`` switches.

    ``exact=True`` (default) sums the per-pixel terms the way libvmaf does,
    in float32 row by row, which is what makes the result match libvmaf to
    the last bit; ``exact=False`` sums in float64 (marginally faster, closer
    to the true value, up to ~2e-5 away from libvmaf on large flat frames).
    """
    m = load_vmaf_model(model)
    r, d = _prep_pair(ref, dist, bit_depth, yuv, luma, data_range)
    feats = _features(r, d, adm_egl=m.adm_egl, vif_egl=m.vif_egl, exact=exact)
    feats.pop("_blur_last", None)
    score = _reduce(m.predict(feats, enable_transform=enable_transform,
                              disable_clip=disable_clip), reduction)
    if return_features:
        return score, feats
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
    out = _features(r, d, adm_egl=m.adm_egl, vif_egl=m.vif_egl, want_motion=False,
                    exact=exact)
    seq = [r]
    if prev_ref is not None:
        seq.insert(0, _to_luma(prev_ref, **kw))
    if next_ref is not None:
        seq.append(_to_luma(next_ref, **kw))
    blur = _motion_blur(torch.cat(seq, dim=0))
    i = 1 if prev_ref is not None else 0
    zero = torch.zeros(r.shape[0], dtype=torch.float64, device=r.device)
    motion = (_sad(blur[i:i + 1], blur[i - 1:i], exact) if prev_ref is not None
              else zero)
    if next_ref is not None:
        motion2 = torch.minimum(motion, _sad(blur[i + 1:i + 2], blur[i:i + 1], exact))
    else:
        motion2 = motion
    out["motion"] = motion
    out["motion2"] = motion2
    out["vmaf"] = m.predict(out, enable_transform=enable_transform,
                            disable_clip=disable_clip)
    return out
