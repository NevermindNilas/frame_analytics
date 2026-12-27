"""Bind and call the image-metric kernels (``csrc/iqa/``, one file per metric).

A metric module asks three things of this file::

    if _iqa_native.usable(x4, y4, wdt):
        try:
            return _native(x4, y4, ...)
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("nlpd", exc)      # then the PyTorch path
    ...

``usable`` is the common gate: a uint8/half/bfloat16/float32 pair on the CPU or
one CUDA device, float32 working precision, no gradient wanted, the library
loaded. ``call`` runs ``fa_iqa_{cpu,cuda}_<name>`` with a compact signature
string and turns a non-zero status into ``Declined``. ``pair`` puts both images
on common strides without copying a border crop.

The PyTorch formulation in every metric module stays: it is the reference the
kernels are tested against, the gradient path and the no-compiler fallback.
``disabled()`` forces it, for tests and benchmarks.
"""

from __future__ import annotations

import contextlib
import ctypes
import operator
import os
import threading
import warnings
from typing import Optional

import torch

from . import _cabi, backend
from ._cabi import KernelError

__all__ = ["usable", "available", "pair", "call", "call_ws", "raw", "disabled", "status",
           "warn_once", "Declined"]

IQA_ABI_VERSION = 1

_LOCK = threading.RLock()
_libs: dict = {}          # "cpu" / "cuda" -> CDLL or None
_errors: dict = {}
_fns: dict = {}
_off = threading.local()


class Declined(KernelError):
    """A kernel cannot take this call; the PyTorch path can."""


@contextlib.contextmanager
def disabled():
    """Force the PyTorch path in this thread."""
    prev = getattr(_off, "v", False)
    _off.v = True
    try:
        yield
    finally:
        _off.v = prev


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def _load(kind: str):
    if kind in _libs:
        return _libs[kind]
    with _LOCK:
        if kind in _libs:
            return _libs[kind]
        lib = None
        core = backend.load()          # honours FA_NATIVE, FA_NATIVE_CPU_ONLY
        if core is None or (kind == "cuda" and core.cuda is None):
            _errors[kind] = "core native backend unavailable"
        else:
            try:
                lib = _open(kind, core)
            except Exception as exc:
                _errors[kind] = f"{type(exc).__name__}: {exc}"
                if os.environ.get("FA_NATIVE", "").lower() in ("1", "on", "true", "yes"):
                    raise
                warnings.warn(f"frame_analytics image-metric kernels ({kind}) unavailable "
                              f"({_errors[kind]}); using the slower PyTorch path",
                              RuntimeWarning, stacklevel=4)
        _libs[kind] = lib
        return lib


def _open(kind: str, core):
    if kind == "cuda":
        lib = _cabi._dlopen(_cabi.iqa_library(cuda=True))
        lib.fa_iqa_cuda_error_string.argtypes = [ctypes.c_int]
        lib.fa_iqa_cuda_error_string.restype = ctypes.c_char_p
        version = lib.fa_iqa_cuda_abi_version()
    else:
        lib = _cabi._dlopen(_cabi.iqa_library(avx2=core.cpu_isa == "avx2"))
        version = lib.fa_iqa_cpu_abi_version()
        lib.fa_iqa_cpu_init.argtypes = [ctypes.c_void_p, ctypes.c_int]
        run = ctypes.cast(core.cpu.fa_cpu_pool_run, ctypes.c_void_p)
        lib.fa_iqa_cpu_init(run, core.cpu.fa_cpu_num_threads())
        backend._on_threads.append(lambda size: lib.fa_iqa_cpu_init(run, size))
    if version != IQA_ABI_VERSION:
        raise RuntimeError(f"fa_iqa_{kind} reports ABI version {version}, expected "
                           f"{IQA_ABI_VERSION}; delete it and let it rebuild")
    return lib


def status() -> dict:
    return {"cpu": _load("cpu") is not None,
            "cuda": torch.cuda.is_available() and _load("cuda") is not None,
            "errors": dict(_errors)}


# --------------------------------------------------------------------------- #
# the common gate
# --------------------------------------------------------------------------- #

_CODE = {torch.uint8: 0, torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}


def available(t: torch.Tensor) -> bool:
    """Is there a kernel library for ``t``'s device (and not switched off)?"""
    if getattr(_off, "v", False):
        return False
    if t.is_cuda:
        return _load("cuda") is not None
    if not t.is_cpu or _load("cpu") is None:
        return False
    backend.sync_threads()
    return True


def usable(x: torch.Tensor, y: torch.Tensor, wdt: torch.dtype = torch.float32) -> bool:
    """Can a forward-only float32 kernel serve this ``(N, C, H, W)`` pair?"""
    if wdt is not torch.float32 or x.dtype is not y.dtype or x.dtype not in _CODE:
        return False
    if (x.requires_grad or y.requires_grad) and torch.is_grad_enabled():
        return False
    if x.dim() != 4 or x.shape != y.shape or x.device != y.device or x.numel() == 0:
        return False
    if x.is_neg() or y.is_neg():          # a lazy negation: the memory holds -x
        return False
    return available(x) and backend._plain_autograd(x, y)


def pair(x: torch.Tensor, y: torch.Tensor):
    """``(x, y, dtype_code, (n, c, h, w), (sn, sc, sh))``: both images on the
    same element strides with dense rows. A cropped view passes through."""
    if x.stride(-1) != 1 or y.stride(-1) != 1 or x.stride() != y.stride():
        x, y = x.contiguous(), y.contiguous()
        if x.stride() != y.stride():       # size-1 dimensions: strides are arbitrary
            y = y.clone(memory_format=torch.contiguous_format)
            x = x.clone(memory_format=torch.contiguous_format)
    return x, y, _CODE[x.dtype], tuple(x.shape), tuple(x.stride()[:3])


# --------------------------------------------------------------------------- #
# calling
# --------------------------------------------------------------------------- #

_TYPES = {"p": ctypes.c_void_p, "i": ctypes.c_int, "l": ctypes.c_int64,
          "d": ctypes.c_double, "f": ctypes.c_float}


def raw(kind: str, name: str, sig: str):
    """The bound function ``fa_iqa_<kind>_<name>``; ``sig`` has one letter per
    argument: p(ointer) i(nt) l(int64) d(ouble) f(loat)."""
    fn = _fns.get((kind, name))
    if fn is None:
        try:
            fn = getattr(_load(kind), f"fa_iqa_{kind}_{name}")
        except AttributeError:
            raise Declined(f"{name}: not in this fa_iqa_{kind} build") from None
        fn.argtypes = [_TYPES[c] for c in sig.replace(" ", "")]
        fn.restype = ctypes.c_int
        _fns[(kind, name)] = fn
    return fn


_layouts: dict = {}


def _layout(sig: str):
    """Positions of a signature's pointers, and a getter for everything else."""
    s = sig.replace(" ", "")
    ptrs = tuple(i for i, c in enumerate(s) if c == "p")
    rest = [i for i, c in enumerate(s) if c != "p"]
    r = _layouts[sig] = (ptrs, operator.itemgetter(*rest) if rest else lambda a: ())
    return r


def call(t: torch.Tensor, name: str, sig: str, *args) -> None:
    """Run the kernel for ``t``'s device. Tensors become data pointers, None a
    null one; on CUDA the device index and torch's current stream are appended
    (leave them out of ``sig``)."""
    a = list(args)
    for i in (_layouts.get(sig) or _layout(sig))[0]:
        if isinstance(a[i], torch.Tensor):
            a[i] = a[i].data_ptr()
    if t.is_cuda:
        fn = _fns.get(("cuda", name)) or raw("cuda", name, sig + "ip")
        code = fn(*a, backend._dev(t), backend._stream(t))
    else:
        code = (_fns.get(("cpu", name)) or raw("cpu", name, sig))(*a)
    if code != 0:
        if code == 8:
            raise MemoryError(f"{name}: out of host memory")
        if code < 0:
            msg = _load("cuda").fa_iqa_cuda_error_string(code).decode("utf-8", "replace")
        else:
            msg = _cabi.status_text(code)
        raise Declined(f"{name}: {msg}")


_ws_bytes: dict = {}


def call_ws(t: torch.Tensor, name: str, sig: str, *args) -> None:
    """:func:`call` for a kernel that needs scratch memory. Its last two
    arguments (not in ``sig``) are ``void* work, int64_t* work_bytes``: with a
    null ``work`` it only reports the size, which is cached per shape so that
    a CUDA graph capture never repeats the query."""
    key = (name, t.is_cuda, (_layouts.get(sig) or _layout(sig))[1](args))
    size = _ws_bytes.get(key)
    if size is None:
        need = ctypes.c_int64(0)
        call(t, name, sig + "pp", *args, None, ctypes.addressof(need))
        if len(_ws_bytes) > 4096:
            _ws_bytes.clear()
        size = _ws_bytes[key] = int(need.value)
    work = torch.empty(max(size, 1), dtype=torch.uint8, device=t.device)
    call(t, name, sig + "pp", *args, work, None)


_warned: set = set()


def warn_once(metric: str, exc: Optional[BaseException]) -> None:
    key = f"{metric}: {exc}"
    if key not in _warned:
        _warned.add(key)
        warnings.warn(f"frame_analytics {metric} kernel declined this call ({exc}); "
                      "falling back to the PyTorch path", RuntimeWarning, stacklevel=3)
