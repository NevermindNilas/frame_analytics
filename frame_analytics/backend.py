"""Native backend: load the C-ABI kernel libraries and dispatch to them.

The extension is entirely optional -- if it will not load, every public
function silently keeps using the portable PyTorch path.  Set ``FA_NATIVE=0``
to skip it, ``FA_NATIVE=1`` to make failures loud.

Three tiers, in order:

1. **prebuilt** -- a shared library shipped inside the wheel.  It talks the C
   ABI in ``csrc/fa_abi.h``, so it is not tied to a Python version or a torch
   build and one binary per platform serves everybody.
2. **JIT** -- the same sources compiled on demand by the host's compiler and
   cached, for platforms no wheel was built for.
3. **portable** -- pure PyTorch, in ``functional.py``.  Never fails.

Everything below is the marshalling layer for tiers 1 and 2: shapes and dtypes
become ints, tensors become raw pointers, and every output buffer -- including
scratch -- is allocated here rather than inside the kernel.  That last point is
not tidiness.  ``StreamingMetrics`` captures a CUDA graph, ``cudaMalloc`` is
illegal during capture, and torch's caching allocator is capture-aware; letting
the C side allocate would break graph capture outright.
"""

from __future__ import annotations

import ctypes
import math
import os
import warnings
from typing import Any, Optional

import torch

from ._cabi import KernelError, ensure_host_compiler, status_text  # noqa: F401

_SUPPORTED = (torch.uint8, torch.float16, torch.bfloat16, torch.float32, torch.float64)

_DTYPE_CODE = {
    torch.uint8: 0,
    torch.float16: 1,
    torch.bfloat16: 2,
    torch.float32: 3,
    torch.float64: 4,
}

_PSNR_NONE = -1.0e300
_OP_MSE = 0  # mirrors functional._OP_MSE; duplicated to avoid an import cycle


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #


class _Native:
    """What ``load()`` hands back: the two libraries plus where they came from."""

    def __init__(self) -> None:
        self.cpu: Any = None
        self.cpu_origin: Any = None
        self.cpu_isa: Any = None
        self.cuda: Any = None
        self.cuda_origin: Any = None
        self.cuda_error: Optional[str] = None

    @property
    def has_cuda(self) -> bool:
        return self.cuda is not None


_ext: Optional[_Native] = None
_load_attempted = False
_load_error: Optional[str] = None


_threads = 0
_on_threads: list = []      # told the pool's new size when it changes


def _set_threads(cpu, n: int) -> None:
    global _threads
    size = cpu.fa_cpu_set_num_threads(int(n))
    _threads = n
    for told in _on_threads:
        told(size)


def sync_threads() -> None:
    """Follow ``torch.set_num_threads``."""
    n = torch.get_num_threads()
    if n != _threads and _ext is not None:
        _set_threads(_ext.cpu, n)


def load(force: bool = False) -> Optional[_Native]:
    """Load (building first if necessary) and return the native libraries."""
    global _ext, _load_attempted, _load_error
    if _ext is not None and not force:
        sync_threads()
        return _ext
    if _load_attempted and not force:
        return None
    _load_attempted = True

    mode = os.environ.get("FA_NATIVE", "auto").lower()
    loud = mode in ("1", "on", "true", "yes")
    if mode in ("0", "off", "false", "no"):
        _load_error = "disabled via FA_NATIVE"
        return None

    from . import _cabi

    cpu_only = os.environ.get("FA_NATIVE_CPU_ONLY", "0").lower() in ("1", "on", "true", "yes")
    want_cuda = not cpu_only and torch.cuda.is_available()
    native = _Native()
    try:
        _cabi.start_builds(cuda=want_cuda)
        native.cpu, native.cpu_origin, native.cpu_isa = _cabi.load_cpu()
        # there is no ATen to ask for the thread count across a C boundary
        _set_threads(native.cpu, torch.get_num_threads())
        _load_error = None
    except Exception as exc:  # pragma: no cover - environment dependent
        _ext = None
        _load_error = f"{type(exc).__name__}: {exc}"
        if loud:
            raise
        warnings.warn(f"frame_analytics native backend unavailable ({_load_error}); "
                      "using the portable PyTorch path", RuntimeWarning, stacklevel=2)
        return None

    # CUDA is a separate library and a separate failure: a machine with no
    # toolkit, or macOS, still gets the CPU kernels.
    if want_cuda:
        try:
            native.cuda, native.cuda_origin = _cabi.load_cuda()
        except Exception as exc:  # pragma: no cover - environment dependent
            native.cuda = None
            native.cuda_error = f"{type(exc).__name__}: {exc}"
            if loud:
                raise
            warnings.warn(
                f"frame_analytics CUDA kernels unavailable ({native.cuda_error}); "
                "CUDA calls will use the portable PyTorch path", RuntimeWarning,
                stacklevel=2)

    _ext = native
    return _ext


def status() -> dict:
    ext = load()
    return {
        "available": ext is not None,
        "cuda": bool(ext is not None and ext.has_cuda),
        "error": _load_error,
        "cpu_source": None if ext is None else ext.cpu_origin,
        "cpu_isa": None if ext is None else ext.cpu_isa,
        "cuda_source": None if ext is None else ext.cuda_origin,
        "cuda_error": None if ext is None else ext.cuda_error,
    }


# --------------------------------------------------------------------------- #
# marshalling helpers
# --------------------------------------------------------------------------- #


def _f64(device, *shape) -> torch.Tensor:
    """Uninitialised float64 output/scratch on ``device``.

    Every buffer the kernels write, scratch included, is allocated here.  Doing
    it on the C side would mean cudaMalloc, which is illegal inside the CUDA
    graph capture that StreamingMetrics performs; torch's caching allocator is
    capture-aware, so this route stays legal.
    """
    return torch.empty(shape, device=device, dtype=torch.float64)


def _contig(t: torch.Tensor) -> torch.Tensor:
    """``t.contiguous()`` without paying the dispatcher when it is a no-op.

    The overwhelmingly common case is an already-contiguous frame, and
    ``is_contiguous()`` is a direct attribute read where ``contiguous()`` is a
    full ATen dispatch.
    """
    return t if t.is_contiguous() else t.contiguous()


def _ptr(t: Optional[torch.Tensor]):
    """A tensor's data pointer, as a plain int.

    ctypes accepts an int wherever the prototype says ``c_void_p``, and skipping
    the wrapper object matters more than it looks: the smallest calls here are
    ~10 us end to end and mostly Python, so three object constructions per call
    is a percent or two of PSNR on a sub-megapixel frame.
    """
    return None if t is None else t.data_ptr()


def _dev(t: torch.Tensor) -> int:
    i = t.device.index
    return torch.cuda.current_device() if i is None else int(i)


def _stream_public(t: torch.Tensor):
    return torch.cuda.current_stream(t.device).cuda_stream


try:
    # The raw handle of the current stream, as an int, without constructing a
    # torch.cuda.Stream wrapper: 0.05 us against 1.6 us for the public route,
    # paid on every CUDA call. Private, but it is what Inductor's generated
    # code calls for the same reason; if a torch build lacks it, fall back.
    _raw_stream = torch._C._cuda_getCurrentRawStream
except AttributeError:  # pragma: no cover - depends on the torch build
    _raw_stream = None


def _stream(t: torch.Tensor):
    if _raw_stream is not None:
        return _raw_stream(_dev(t))
    return _stream_public(t)


def _check(code: int, ext: _Native) -> None:
    if code != 0:
        raise KernelError(status_text(code, ext.cuda))


_win_cache: dict = {}


def _unit_taps(vals):
    """Float32 taps, as a ctypes array, that sum to 1 as exactly as float32 can.

    Rounding a normalised window tap by tap leaves its sum off by a few 1e-8.
    Over a constant area ``v`` that turns the variance into ``v^2`` times the
    error instead of 0, and SSIM divides it by a small constant: enough to bias
    the score of clipped or flat content. The residue is handed from the centre
    outwards, each tap taking what its own precision can hold, so none moves by
    more than the residue itself, about the rounding of the centre tap.
    """
    f32 = lambda v: ctypes.c_float(v).value
    k = len(vals)
    w = [f32(v) for v in vals]
    rest = 1.0 - math.fsum(w)
    if w == w[::-1] and abs(rest) < 1e-6:
        for j in range((k - 1) // 2, -1, -1):
            pair = 1 if j == k - 1 - j else 2
            new = f32(w[j] + rest / pair)
            rest -= pair * (new - w[j])
            w[j] = w[k - 1 - j] = new
    return (ctypes.c_float * k)(*w)


def _host_taps(win: torch.Tensor):
    """Address of the window's taps as host float32, which the forward kernels
    read (the CUDA ones pass them on as launch parameters).

    ``gaussian_window_1d`` attaches its values when it builds the window, so nothing
    is read back from the device here -- a sync, and illegal in a CUDA graph
    capture. Any other window is read once and remembered on the tensor.
    """
    taps = getattr(win, "_fa_taps", None)
    if taps is None:
        vals = getattr(win, "_fa_host", None) or win.detach().tolist()
        taps = win._fa_taps = _unit_taps(vals)
    return ctypes.addressof(taps)


@torch.inference_mode(False)  # cached: must stay usable under autograd
def _win_f32(win: torch.Tensor) -> torch.Tensor:
    """The window as contiguous float32, without recasting it every call.

    ``gaussian_window_1d`` caches its windows for the lifetime of the process,
    so keying on identity is safe and keeps the (device-side) cast off the hot
    path -- and out of a CUDA graph capture.
    """
    if win.dtype == torch.float32:
        return win if win.is_contiguous() else win.contiguous()
    key = (id(win), win.device)
    hit = _win_cache.get(key)
    if hit is not None and hit[0] is win:
        return hit[1]
    w = win.to(torch.float32).contiguous()
    _win_cache[key] = (win, w)
    return w


_warned: set = set()

# gridDim.y / gridDim.z cap: the tile kernels put one plane per z-block.
_MAX_GRID_YZ = 65535

# Inputs the fused SSIM / MS-SSIM / GMS backwards read directly. All compute in
# float32 -- the portable path's working dtype for these -- so a half or
# bfloat16 pair takes the same arithmetic without a float32 copy of either
# frame, and gets its gradient back in its own dtype.
_FUSED_GRAD_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

try:  # private, but the only way to see a functorch wrapper without unwrapping it
    from torch._C._functorch import is_functorch_wrapped_tensor as _ft_wrapped
except Exception:  # pragma: no cover - depends on the torch build
    def _ft_wrapped(t):  # type: ignore[misc]
        return False

import torch.autograd.forward_ad as _fwAD


def _plain_autograd(*ts: torch.Tensor) -> bool:
    """Can a native kernel serve these tensors?

    The kernels read raw device pointers: under ``torch.func`` (grad / vmap /
    jacrev ...) the inputs are functorch wrappers they cannot see through, and
    under forward-mode AD they would drop the tangent. Both must take the
    portable, all-torch path, which supports them.
    """
    for t in ts:
        if _ft_wrapped(t):
            return False
    if _fwAD._current_level >= 0 and any(
            _fwAD.unpack_dual(t).tangent is not None for t in ts):
        return False
    return True


def _gms_shape_ok(h: int, w: int, downsample: bool) -> bool:
    """The Prewitt window needs 3x3 after the optional 2x pool; smaller input
    is the portable path's to reject with its own ValueError."""
    if downsample:
        h, w = h // 2, w // 2
    return h >= 3 and w >= 3


def _warn_once(exc: BaseException) -> None:
    """A native-kernel failure is silently survivable -- the caller falls back
    to the PyTorch path -- but it should never be *invisible*, or a genuine bug
    just looks like a mysterious slowdown."""
    key = f"{type(exc).__name__}: {exc}"
    if key in _warned:
        return
    _warned.add(key)
    warnings.warn(f"frame_analytics native kernel declined this call ({key}); "
                  "falling back to the PyTorch path", RuntimeWarning, stacklevel=3)


def _usable(x: torch.Tensor, y: torch.Tensor) -> bool:
    """Only the CUDA SSIM paths have a native backward; everything else is
    inference-only and defers to autograd when a gradient is actually wanted.

    "Actually wanted" is the operative word: ``requires_grad`` alone is not
    enough. The ordinary evaluation shape is ``pred = model(x)`` outside a
    ``no_grad`` block and the scoring inside one, which leaves ``requires_grad``
    set on a tensor that will never be differentiated. Testing the flag on its
    own turned every such call away from the native kernel -- an 8x slowdown on
    the single most common way anybody uses this library.
    """
    grad_wanted = ((x.requires_grad or y.requires_grad)
                   and torch.is_grad_enabled())
    return (
        x.dtype in _SUPPORTED
        and x.dtype == y.dtype
        and not grad_wanted
        and x.numel() > 0
        and _plain_autograd(x, y)
    )


def try_luma_pair(x: torch.Tensor, y: torch.Tensor, coeffs, L: float,
                  wdt: torch.dtype):
    """``(luma_x, luma_y)``, each a contiguous ``(N, 1, H, W)`` plane of
    ``wdt``, from an ``(N, 3, H, W)`` pair -- strided views (a border crop)
    welcome. ``None`` when no kernel applies, so the caller runs
    :func:`functional.rgb_to_luma` instead; the values are the same.
    """
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    if wdt not in (torch.float32, torch.float64):
        return None
    if (x.dim() != 4 or x.shape != y.shape or x.shape[1] != 3
            or x.stride() != y.stride() or x.stride(-1) != 1):
        return None
    n, _, h, w = (int(s) for s in x.shape)
    if n == 0 or h == 0 or w == 0:
        return None
    sn, sc, sh, _ = (int(s) for s in x.stride())
    cr, cg, cb, off = coeffs
    try:
        ox = torch.empty((n, 1, h, w), device=x.device, dtype=wdt)
        oy = torch.empty((n, 1, h, w), device=x.device, dtype=wdt)
        args = (_ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, h, w, sn, sc, sh,
                float(cr), float(cg), float(cb), float(off * L) if off else 0.0,
                _DTYPE_CODE[wdt], _ptr(ox), _ptr(oy))
        if x.is_cuda:
            if not (ext.has_cuda and y.is_cuda and x.device == y.device):
                return None
            _check(ext.cuda.fa_cuda_luma_pair(*args, _dev(x), _stream(x)), ext)
        elif x.is_cpu and y.is_cpu:
            _check(ext.cpu.fa_cpu_luma_pair(*args), ext)
        else:
            return None
    except Exception as exc:
        _warn_once(exc)
        return None
    return ox, oy


def try_luma_pixel(x: torch.Tensor, y: torch.Tensor, coeffs, L: float, *,
                   op: int, param: float, per_image: bool,
                   psnr_bias: Optional[float] = None) -> Optional[torch.Tensor]:
    """A pixel reduction (MSE / PSNR / L1 / ...) of the float32 luma of an
    ``(N, 3, H, W)`` pair -- strided views welcome -- in one CUDA pass, with
    no luma plane in memory. ``None`` if it does not apply; the caller then
    takes :func:`try_luma_pair` plus the ordinary reduction, which sums the
    same terms.
    """
    ext = load()
    if ext is None or not ext.has_cuda or not _usable(x, y):
        return None
    if not (x.is_cuda and y.is_cuda and x.device == y.device):
        return None
    if x.dtype == torch.float64:
        return None   # the working dtype is float64 there: the two-pass path
    if (x.dim() != 4 or x.shape != y.shape or x.shape[1] != 3
            or x.stride() != y.stride() or x.stride(-1) != 1):
        return None
    n, _, h, w = (int(s) for s in x.shape)
    if n == 0 or h == 0 or w == 0:
        return None
    sn, sc, sh, _ = (int(s) for s in x.stride())
    cr, cg, cb, off = coeffs
    try:
        dev = _dev(x)
        bpi = _pixel_workspace(ext, n, h * w, dev)
        partial = _f64(x.device, n, bpi)
        bias = psnr_bias if psnr_bias is not None else _PSNR_NONE
        want_psnr = bias != _PSNR_NONE
        out = _f64(x.device, n) if per_image else _f64(x.device)
        sinks: list = [None, None, None, None]
        sinks[(2 if want_psnr else 0) + (0 if per_image else 1)] = out
        _check(ext.cuda.fa_cuda_luma_pixel_reduce(
            _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, h, w, sn, sc, sh,
            float(cr), float(cg), float(cb), float(off * L) if off else 0.0,
            int(op), float(param), float(bias), _ptr(partial), bpi,
            _ptr(sinks[0]), _ptr(sinks[1]), _ptr(sinks[2]), _ptr(sinks[3]),
            dev, _stream(x)), ext)
    except Exception as exc:
        _warn_once(exc)
        return None
    return out


# Block counts are a property of the kernel, so Python has to ask for them --
# but the answer only depends on the shape, and asking is a CUDA runtime call.
# Caching it keeps the query out of a graph capture entirely, since the warm-up
# iteration has already populated the entry the captured one needs.
_ws_cache: dict = {}


def _pixel_workspace(ext: _Native, n_images: int, n_per_image: int, dev: int) -> int:
    key = ("pix", n_images, n_per_image, dev)
    hit = _ws_cache.get(key)
    if hit is None:
        out = ctypes.c_int(0)
        _check(ext.cuda.fa_cuda_pixel_workspace(n_images, n_per_image, dev,
                                                ctypes.byref(out)), ext)
        hit = int(out.value)
        _ws_cache[key] = hit
    return hit


def _ssim_workspace(ext: _Native, h: int, w: int, k: int) -> int:
    key = ("ssim", h, w, k)
    hit = _ws_cache.get(key)
    if hit is None:
        out = ctypes.c_int(0)
        _check(ext.cuda.fa_cuda_ssim_workspace(h, w, k, ctypes.byref(out)), ext)
        hit = int(out.value)
        _ws_cache[key] = hit
    return hit


def _gmsd_workspace(ext: _Native, h: int, w: int, downsample: bool) -> int:
    key = ("gmsd", h, w, bool(downsample))
    hit = _ws_cache.get(key)
    if hit is None:
        out = ctypes.c_int(0)
        _check(ext.cuda.fa_cuda_gmsd_workspace(h, w, int(downsample),
                                               ctypes.byref(out)), ext)
        hit = int(out.value)
        _ws_cache[key] = hit
    return hit


# --------------------------------------------------------------------------- #
# pixel losses
# --------------------------------------------------------------------------- #


def _pixel_cuda(ext: _Native, x: torch.Tensor, y: torch.Tensor, *, op: int,
                param: float, n: int, per_image: bool,
                psnr_bias: float) -> torch.Tensor:
    per = x.numel() // n
    dev = _dev(x)
    bpi = _pixel_workspace(ext, n, per, dev)
    partial = _f64(x.device, n, bpi)

    # Exactly one output tensor is allocated: the finalize kernel skips every
    # null sink, and at 512x512 an extra empty() plus its wrapper was a
    # measurable slice of the whole call.
    want_psnr = psnr_bias != _PSNR_NONE
    out = _f64(x.device, n) if per_image else _f64(x.device)
    sinks: list = [None, None, None, None]
    sinks[(2 if want_psnr else 0) + (0 if per_image else 1)] = out

    _check(ext.cuda.fa_cuda_pixel_reduce(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, per, op, float(param),
        float(psnr_bias), _ptr(partial), bpi,
        _ptr(sinks[0]), _ptr(sinks[1]), _ptr(sinks[2]), _ptr(sinks[3]),
        dev, _stream(x)), ext)
    return out


def _pixel_cpu(ext: _Native, x: torch.Tensor, y: torch.Tensor, *, op: int,
               param: float, n: int, per_image: bool,
               psnr_bias: float) -> torch.Tensor:
    per = x.numel() // n
    out = torch.empty((n,) if per_image else (), dtype=torch.float64)
    _check(ext.cpu.fa_cpu_pixel_reduce(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, per, op, float(param),
        float(psnr_bias), int(per_image), _ptr(out)), ext)
    return out


def try_mse(x: torch.Tensor, y: torch.Tensor, *, per_image: bool,
            dtype: torch.dtype,
            psnr_bias: Optional[float] = None) -> Optional[torch.Tensor]:
    """Squared-error reduction.

    ``psnr_bias`` is ``10*log10(L^2)``; when given, the dB conversion happens
    inside the same device kernel and the PSNR is returned instead of the MSE.
    That removes two kernel launches from every PSNR call, which is most of the
    cost at small frame sizes.
    """
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    bias = psnr_bias if psnr_bias is not None else _PSNR_NONE
    try:
        x, y = _contig(x), _contig(y)
        n = int(x.shape[0])
        if x.is_cuda:
            if not ext.has_cuda:
                return None
            return _pixel_cuda(ext, x, y, op=_OP_MSE, param=0.0, n=n,
                               per_image=per_image, psnr_bias=bias)
        return _pixel_cpu(ext, x, y, op=_OP_MSE, param=0.0, n=n,
                          per_image=per_image, psnr_bias=bias)
    except Exception as exc:
        _warn_once(exc)
        return None


def try_mse_flat(x: torch.Tensor, y: torch.Tensor, *, per_image: bool,
                 psnr_bias: Optional[float] = None) -> Optional[torch.Tensor]:
    """Squared-error reduction with no shape normalisation at all.

    ``functional.mse``/``functional.psnr`` call this before ``_prep``: for the
    no-luma / no-crop case the kernel only needs ``(n_images, n_per_image)``
    and a base pointer, so the 4-D view that ``_prep`` builds is four ATen
    dispatches spent on nothing.  That prep was ~4.5 us of the ~10.6 us a
    256x256 PSNR cost -- more than three times the kernel itself -- and is why
    ``cv2.PSNR`` (a ~0.5 us pybind11 binding) beat this library outright below
    720p.

    Every guard below is a cheap attribute read, and any miss returns ``None``
    so the ordinary path can produce its usual error message or fallback; this
    function must never raise on bad input, only decline.
    """
    ext = load()
    if ext is None:
        return None
    if x.dtype is not y.dtype:
        return None
    code = _DTYPE_CODE.get(x.dtype)
    if code is None:
        return None
    if x.shape != y.shape:
        return None
    nd = x.dim()
    if nd < 2 or nd > 4:
        return None
    if not (x.is_contiguous() and y.is_contiguous()):
        return None
    if (x.requires_grad or y.requires_grad) and torch.is_grad_enabled():
        return None
    if not _plain_autograd(x, y):
        return None
    # For the scalar mean the split into images cancels out of sum/(n*per), so
    # n=1 is always right; only a per-image reduction needs the real batch.
    n = x.size(0) if (per_image and nd == 4) else 1
    bias = psnr_bias if psnr_bias is not None else _PSNR_NONE
    try:
        # is_cpu/is_cuda are attribute reads; comparing .device objects would
        # construct two of them per call, a measurable slice at 256x256
        if x.is_cpu and y.is_cpu:
            return _pixel_cpu(ext, x, y, op=_OP_MSE, param=0.0, n=n,
                              per_image=per_image, psnr_bias=bias)
        if x.is_cuda and y.is_cuda and ext.has_cuda and x.device == y.device:
            return _pixel_cuda(ext, x, y, op=_OP_MSE, param=0.0, n=n,
                               per_image=per_image, psnr_bias=bias)
        return None
    except Exception as exc:
        if x.numel():   # an empty batch is no failure
            _warn_once(exc)
        return None


def try_pixel(x: torch.Tensor, y: torch.Tensor, *, op: int, param: float,
              per_image: bool, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """L1 / Charbonnier / Huber reduction; ``None`` if no kernel applies."""
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    try:
        x, y = _contig(x), _contig(y)
        n = int(x.shape[0])
        if x.is_cuda:
            if not ext.has_cuda:
                return None
            out = _pixel_cuda(ext, x, y, op=op, param=param, n=n,
                              per_image=per_image, psnr_bias=_PSNR_NONE)
        else:
            out = _pixel_cpu(ext, x, y, op=op, param=param, n=n,
                             per_image=per_image, psnr_bias=_PSNR_NONE)
        return out.to(dtype)
    except Exception as exc:
        _warn_once(exc)
        return None


_GRAD_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def pixel_autograd_available(x: torch.Tensor, y: torch.Tensor,
                             wdt: torch.dtype) -> bool:
    """Can the fused (native forward + native backward) pixel loss take this?

    CUDA only, floating input, both tensors on the same device, and a working
    precision the kernels actually use: float32 for half/bfloat16/float32
    input, float64 for float64 input.
    """
    ext = load()
    if ext is None or not ext.has_cuda:
        return False
    if not (x.is_cuda and y.is_cuda and x.device == y.device):
        return False
    if x.dtype != y.dtype or x.dtype not in _GRAD_DTYPES or x.shape != y.shape:
        return False
    if x.numel() == 0:   # the portable path's nan / empty gradient
        return False
    want = torch.float64 if x.dtype == torch.float64 else torch.float32
    return (wdt == want and not torch.cuda.is_current_stream_capturing()
            and _plain_autograd(x, y))


def pixel_forward(x, y, op: int, param: float, per_image: bool):
    """The native reduction for the fused pixel loss (inputs contiguous)."""
    ext = load()
    n = int(x.shape[0])
    return _pixel_cuda(ext, x, y, op=op, param=param, n=n,
                       per_image=per_image, psnr_bias=_PSNR_NONE)


def pixel_backward(x, y, g, op: int, param: float, per_image: bool,
                   need_dx: bool, need_dy: bool):
    ext = load()
    n = int(x.shape[0])
    per = x.numel() // n
    gd = g.to(torch.float64)
    gd = gd if gd.is_contiguous() else gd.contiguous()
    dx = torch.empty_like(x) if need_dx else None
    dy = torch.empty_like(y) if need_dy else None
    _check(ext.cuda.fa_cuda_pixel_backward(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, per, op, float(param),
        _ptr(gd), int(per_image), _ptr(dx), _ptr(dy), _dev(x), _stream(x)), ext)
    return dx, dy


# --------------------------------------------------------------------------- #
# SSIM
# --------------------------------------------------------------------------- #


def ssim_autograd_available(x: torch.Tensor, y: torch.Tensor, win_size: int) -> bool:
    """Can the differentiable native SSIM path handle this call?"""
    ext = load()
    return (
        ext is not None
        and ext.has_cuda
        and x.is_cuda
        and x.dtype in _FUSED_GRAD_DTYPES
        and y.dtype is x.dtype
        and x.shape == y.shape
        and x.dim() == 4
        and win_size in (3, 5, 7, 9, 11)
        and 0 < x.shape[0] * x.shape[1] <= _MAX_GRID_YZ
        and not torch.cuda.is_current_stream_capturing()
        and _plain_autograd(x, y)
    )


def ssim_fused(x: torch.Tensor, y: torch.Tensor, win: torch.Tensor,
               shift: float, C1: float, C2: float, want_map: bool):
    """Forward half of the differentiable native SSIM.

    Returns ``[per_image, total]``, plus the map when asked for it.
    """
    ext = load()
    x, y = _contig(x), _contig(y)
    n, c, h, w = x.shape
    k = int(win.numel())
    hout, wout = h - k + 1, w - k + 1
    bpp = _ssim_workspace(ext, h, w, k)

    partial = _f64(x.device, n * c, bpp)
    per_image = _f64(x.device, n)
    total = _f64(x.device)
    smap = torch.empty((n, c, hout, wout), device=x.device,
                       dtype=torch.float32) if want_map else None

    _check(ext.cuda.fa_cuda_ssim(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w, _host_taps(win), k,
        float(shift), float(C1), float(C2), _ptr(smap), _ptr(partial), bpp,
        _ptr(per_image), _ptr(total), _dev(x), _stream(x)), ext)
    return [per_image, total, smap] if want_map else [per_image, total]


def ssim_backward(x, y, dL_dmap, grad_scalar, win, shift, C1, C2,
                  need_dx, need_dy):
    ext = load()
    x, y = _contig(x), _contig(y)
    winf = _win_f32(win)
    n, c, h, w = x.shape
    k = int(winf.numel())
    hout, wout = h - k + 1, w - k + 1
    planes = n * c

    has_map = dL_dmap is not None and dL_dmap.numel() > 0
    dmap = dL_dmap.to(torch.float32).contiguous() if has_map else None
    gscalar = None
    if not has_map:
        gscalar = grad_scalar.to(torch.float32).contiguous().reshape(1)

    naux = 4 if need_dy else 3
    aux = torch.empty((naux, planes, hout, wout), device=x.device,
                      dtype=torch.float32)
    dx = torch.empty_like(x) if need_dx else None
    dy = torch.empty_like(y) if need_dy else None

    _check(ext.cuda.fa_cuda_ssim_backward(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], _ptr(dmap), _ptr(gscalar), _ptr(winf), k,
        n, c, h, w, float(shift), float(C1), float(C2),
        _ptr(aux), _ptr(dx), _ptr(dy), _dev(x), _stream(x)), ext)
    return dx, dy


def try_ssim(x: torch.Tensor, y: torch.Tensor, *, win_size: int, sigma: float,
             shift: float, C1: float, C2: float, reduction: str,
             return_map: bool, dtype: torch.dtype) -> Optional[torch.Tensor]:
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    # the native kernels are instantiated for odd windows up to 11 (the paper's
    # 11 is the default; anything else falls through to the PyTorch path)
    if win_size not in (3, 5, 7, 9, 11) or dtype == torch.float64:
        return None

    from .functional import gaussian_window_1d

    # Cached: nothing here may touch the device, or the call would be illegal
    # inside a CUDA graph capture.
    win = _win_f32(gaussian_window_1d(win_size, sigma, device=x.device,
                                      dtype=torch.float32))
    n, c = int(x.shape[0]), int(x.shape[1])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    hout, wout = h - win_size + 1, w - win_size + 1
    npix = hout * wout

    try:
        x, y = _contig(x), _contig(y)
        if x.is_cuda:
            if not ext.has_cuda:
                return None
            bpp = _ssim_workspace(ext, h, w, win_size)
            partial = _f64(x.device, n * c, bpp)
            smap = None
            per_image = total = None
            if return_map:
                smap = torch.empty((n, c, hout, wout), device=x.device,
                                   dtype=torch.float32)
            elif reduction == "none":
                per_image = _f64(x.device, n)
            else:
                total = _f64(x.device)
            _check(ext.cuda.fa_cuda_ssim(
                _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w,
                _host_taps(win), win_size, float(shift), float(C1), float(C2),
                _ptr(smap), _ptr(partial), bpp, _ptr(per_image), _ptr(total),
                _dev(x), _stream(x)), ext)
            if return_map:
                return smap.to(dtype)
            return per_image if reduction == "none" else total

        per_plane = (ctypes.c_double * (n * c))()
        smap = torch.empty((n, c, hout, wout),
                           dtype=torch.float32) if return_map else None
        _check(ext.cpu.fa_cpu_ssim(
            _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w,
            _host_taps(win), win_size, float(shift), float(C1), float(C2),
            _ptr(smap), ctypes.addressof(per_plane)), ext)
    except Exception as exc:
        _warn_once(exc)
        return None

    if return_map:
        return smap.to(dtype)
    # Scalar reductions stay in float64 to match the portable path. Plain Python
    # arithmetic: torch ops on a few numbers cost more than a small frame does.
    per_image = [sum(per_plane[i:i + c]) / (npix * c) for i in range(0, n * c, c)]
    if reduction == "none":
        return torch.tensor(per_image, dtype=torch.float64)
    return torch.tensor(sum(per_image) / n, dtype=torch.float64)


# --------------------------------------------------------------------------- #
# MS-SSIM's per-scale primitive
# --------------------------------------------------------------------------- #


def ssim_cs_autograd_available(x: torch.Tensor, y: torch.Tensor,
                               win_size: int) -> bool:
    """Can the differentiable native MS-SSIM primitive handle this call?"""
    ext = load()
    return (
        ext is not None
        and ext.has_cuda
        and x.is_cuda
        and x.dtype in _FUSED_GRAD_DTYPES
        and y.dtype is x.dtype
        and x.shape == y.shape
        and x.dim() == 4
        and win_size in (3, 5, 7, 9, 11)
        and 0 < x.shape[0] * x.shape[1] <= _MAX_GRID_YZ
        and not torch.cuda.is_current_stream_capturing()
        and _plain_autograd(x, y)
    )


def _ssim_cs_cuda(ext: _Native, x, y, win, shift, C1, C2):
    n, c, h, w = x.shape
    k = int(win.numel())
    planes = n * c
    bpp = _ssim_workspace(ext, h, w, k)
    partial = _f64(x.device, planes, bpp)
    partial_cs = _f64(x.device, planes, bpp)
    out_s = _f64(x.device, planes)
    out_cs = _f64(x.device, planes)
    _check(ext.cuda.fa_cuda_ssim_cs(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w, _host_taps(win), k,
        float(shift), float(C1), float(C2), _ptr(partial), _ptr(partial_cs),
        bpp, _ptr(out_s), _ptr(out_cs), _dev(x), _stream(x)), ext)
    return out_s, out_cs


def ssim_cs_forward(x, y, win, shift, C1, C2):
    """``(ssim, cs)`` plane means from the differentiable native path."""
    ext = load()
    return _ssim_cs_cuda(ext, x.contiguous(), y.contiguous(), win,
                         shift, C1, C2)


def ssim_cs_backward(x, y, gs, gcs, win, shift, C1, C2, need_dx, need_dy,
                     up_dx=None, up_dy=None):
    """``(dx, dy)`` of the per-plane ``(ssim, cs)`` means.

    ``up_dx`` / ``up_dy``: optional float32 gradients w.r.t. the next-coarser
    MS-SSIM level (``x`` pooled 2x2); the kernel adds their avg_pool2d
    adjoint into ``dx`` / ``dy`` in the same pass.
    """
    ext = load()
    x, y = _contig(x), _contig(y)
    winf = _win_f32(win)
    n, c, h, w = x.shape
    k = int(winf.numel())
    hout, wout = h - k + 1, w - k + 1
    planes = n * c

    gsf = gs.to(torch.float32).contiguous().reshape(-1)
    gcsf = gcs.to(torch.float32).contiguous().reshape(-1)
    naux = 4 if need_dy else 3
    aux = torch.empty((naux, planes, hout, wout), device=x.device,
                      dtype=torch.float32)
    dx = torch.empty_like(x) if need_dx else None
    dy = torch.empty_like(y) if need_dy else None

    _check(ext.cuda.fa_cuda_ssim_cs_backward(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], _ptr(gsf), _ptr(gcsf), _ptr(winf), k,
        n, c, h, w, float(shift), float(C1), float(C2),
        _ptr(aux), _ptr(dx), _ptr(dy),
        _ptr(up_dx if need_dx else None), _ptr(up_dy if need_dy else None),
        _dev(x), _stream(x)), ext)
    return dx, dy


def blur_same_available(t: torch.Tensor, ntaps: int) -> bool:
    """Can :func:`blur_same` take this tensor (no autograd, CUDA float32)?"""
    ext = load()
    return (ext is not None and ext.has_cuda and t.is_cuda
            and t.dtype == torch.float32 and t.dim() == 4 and ntaps == 11
            and 0 < t.shape[0] * t.shape[1] <= _MAX_GRID_YZ
            and not (t.requires_grad and torch.is_grad_enabled()))


def blur_same(t: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """Zero-padded 'same' separable blur of every plane of a CUDA float32
    ``(N, P, H, W)`` tensor (SSIMULACRA 2's), horizontal then vertical."""
    ext = load()
    t = _contig(t)
    out = torch.empty_like(t)
    n, p, h, w = (int(s) for s in t.shape)
    win = _win_f32(taps)
    _check(ext.cuda.fa_cuda_blur_same(_ptr(t), _ptr(out), n * p, h, w,
                                      _ptr(win), int(win.numel()), _dev(t),
                                      _stream(t)), ext)
    return out


def pool2_pair(x: torch.Tensor, y: torch.Tensor):
    """2x2 floor-mode mean of a CUDA ``(N, C, H, W)`` pair into float32, in
    ATen's summation order (bit-identical to ``F.avg_pool2d(x.float(), 2)``).
    """
    ext = load()
    x, y = _contig(x), _contig(y)
    n, c, h, w = (int(s) for s in x.shape)
    ox = torch.empty((n, c, h // 2, w // 2), device=x.device, dtype=torch.float32)
    oy = torch.empty((n, c, h // 2, w // 2), device=x.device, dtype=torch.float32)
    _check(ext.cuda.fa_cuda_pool2_pair(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n * c, h, w, _ptr(ox), _ptr(oy),
        _dev(x), _stream(x)), ext)
    return ox, oy


def try_ssim_cs(x: torch.Tensor, y: torch.Tensor, *, win: torch.Tensor,
                shift: float, C1: float, C2: float):
    """``(ssim, cs)`` per plane, shaped ``(N, C)``; ``None`` if unavailable."""
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    k = int(win.numel())
    if x.dtype == torch.float64 or k not in (3, 5, 7, 9, 11):
        return None
    if x.shape[-2] < k or x.shape[-1] < k:
        return None
    n, c = int(x.shape[0]), int(x.shape[1])
    try:
        x, y = _contig(x), _contig(y)
        if x.is_cuda:
            if not ext.has_cuda:
                return None
            s, cs = _ssim_cs_cuda(ext, x, y, win, shift, C1, C2)
        else:
            h, w = int(x.shape[-2]), int(x.shape[-1])
            s = torch.empty((n * c,), dtype=torch.float64)
            cs = torch.empty((n * c,), dtype=torch.float64)
            _check(ext.cpu.fa_cpu_ssim_cs(
                _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w,
                _host_taps(win), k, float(shift), float(C1), float(C2),
                _ptr(s), _ptr(cs)), ext)
    except Exception as exc:
        _warn_once(exc)
        return None
    return s.view(n, c), cs.view(n, c)


# --------------------------------------------------------------------------- #
# MS-SSIM, whole pyramid
# --------------------------------------------------------------------------- #


def _ms_workspace(ext: _Native, code: int, h: int, w: int, k: int, planes: int, m: int):
    key = ("ms", code, h, w, k, planes, m)
    hit = _ws_cache.get(key)
    if hit is None:
        pf = ctypes.c_int64(0)
        mb = ctypes.c_int(0)
        _check(ext.cuda.fa_cuda_ms_ssim_workspace(code, h, w, k, planes, m,
                                                  ctypes.byref(pf),
                                                  ctypes.byref(mb)), ext)
        hit = (int(pf.value), int(mb.value))
        _ws_cache[key] = hit
    return hit


def try_ms_ssim(x: torch.Tensor, y: torch.Tensor, *, win: torch.Tensor,
                shift: float, C1: float, C2: float, weights: tuple,
                weights_t: torch.Tensor, per_image: bool):
    """MS-SSIM in one native call -- pyramid, per-scale (ssim, cs) and the
    weighted product. ``None`` when this call needs the per-scale path.

    ``weights_t`` is the cached float64 device copy of ``weights`` (the CUDA
    combine reads it on the device); the CPU kernel takes the host tuple.
    Inference only: a wanted gradient goes through the per-scale autograd
    path, as before.
    """
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    k = int(win.numel())
    if x.dtype == torch.float64 or k not in (3, 5, 7, 9, 11):
        return None
    m = len(weights)
    if not 1 <= m <= 16:
        return None
    n, c = int(x.shape[0]), int(x.shape[1])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    try:
        x, y = _contig(x), _contig(y)
        code = _DTYPE_CODE[x.dtype]
        if x.is_cuda:
            if not ext.has_cuda:
                return None
            planes = n * c
            u8 = x.dtype == torch.uint8
            if u8 and m > 5:
                return None  # the fixed-point pyramid holds four pooled levels
            pf, mb = _ms_workspace(ext, code, h, w, k, planes, m)
            pyr = (torch.empty((pf,), device=x.device,
                               dtype=torch.int16 if u8 else torch.float32)
                   if pf else None)
            # partial, s_all, cs_all: one float64 allocation, carved up by
            # pointer arithmetic rather than three tensors
            nb = planes * mb
            scratch = _f64(x.device, nb + 2 * m * planes)
            base = scratch.data_ptr()
            out = _f64(x.device, n) if per_image else _f64(x.device)
            if weights_t.dtype != torch.float64 or not weights_t.is_contiguous():
                return None
            _check(ext.cuda.fa_cuda_ms_ssim(
                _ptr(x), _ptr(y), code, n, c, h, w, _host_taps(win), k,
                float(shift), float(C1), float(C2), m, _ptr(weights_t),
                _ptr(pyr), base, None, mb,
                base + 8 * nb, base + 8 * nb + 8 * m * planes,
                _ptr(out) if per_image else None,
                None if per_image else _ptr(out),
                _dev(x), _stream(x)), ext)
            return out
        out = torch.empty((n,) if per_image else (), dtype=torch.float64)
        wts = (ctypes.c_double * m)(*weights)
        _check(ext.cpu.fa_cpu_ms_ssim(
            _ptr(x), _ptr(y), code, n, c, h, w, _host_taps(win), k,
            float(shift), float(C1), float(C2), m, ctypes.addressof(wts),
            _ptr(out) if per_image else None,
            None if per_image else _ptr(out)), ext)
        return out
    except Exception as exc:
        _warn_once(exc)
        return None


# --------------------------------------------------------------------------- #
# GMSD
# --------------------------------------------------------------------------- #


def gms_autograd_available(x: torch.Tensor, y: torch.Tensor, eps: float,
                           downsample: bool = False) -> bool:
    """Can the fused GMS (native forward + native backward) take this call?

    CUDA float32 4-D pairs only, as for SSIM; and ``eps > 0``, without which a
    flat patch has a zero gradient magnitude and the derivative divides by it.
    """
    ext = load()
    return (
        ext is not None
        and ext.has_cuda
        and x.is_cuda and y.is_cuda and x.device == y.device
        and x.dtype in _FUSED_GRAD_DTYPES and y.dtype is x.dtype
        and x.shape == y.shape and x.dim() == 4
        and eps > 0
        and 0 < x.shape[0] * x.shape[1] <= _MAX_GRID_YZ
        and _gms_shape_ok(int(x.shape[-2]), int(x.shape[-1]), downsample)
        and not torch.cuda.is_current_stream_capturing()
        and _plain_autograd(x, y)
    )


def gms_forward(x, y, T: float, eps: float, downsample: bool):
    """Per-image GMS mean from the inference kernel (inputs contiguous)."""
    ext = load()
    n, c = int(x.shape[0]), int(x.shape[1])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    bpp = _gmsd_workspace(ext, h, w, downsample)
    scratch = _f64(x.device, 2 * n * c * bpp + n)
    base = scratch.data_ptr()
    mean = _f64(x.device, n)
    _check(ext.cuda.fa_cuda_gmsd(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w, float(T),
        float(eps), int(downsample), base, base + 8 * n * c * bpp, bpp,
        _ptr(mean), base + 16 * n * c * bpp, _dev(x), _stream(x)), ext)
    return mean


def gms_backward(x, y, g, T: float, eps: float, downsample: bool,
                 need_dx: bool, need_dy: bool):
    ext = load()
    n, c = int(x.shape[0]), int(x.shape[1])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    gd = g.to(torch.float64)
    gd = gd if gd.is_contiguous() else gd.contiguous()
    dx = torch.empty_like(x) if need_dx else None
    dy = torch.empty_like(y) if need_dy else None
    _check(ext.cuda.fa_cuda_gms_backward(
        _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], _ptr(gd), n, c, h, w, float(T), float(eps),
        int(downsample), _ptr(dx), _ptr(dy), _dev(x), _stream(x)), ext)
    return dx, dy


def try_gmsd(x: torch.Tensor, y: torch.Tensor, *, T: float, eps: float,
             downsample: bool):
    """``(gms_mean, gmsd)`` per image, float64; ``None`` if unavailable."""
    ext = load()
    if ext is None or not _usable(x, y):
        return None
    n, c = int(x.shape[0]), int(x.shape[1])
    h, w = int(x.shape[-2]), int(x.shape[-1])
    if not _gms_shape_ok(h, w, downsample):
        return None   # not a kernel failure: let the portable path raise
    try:
        x, y = _contig(x), _contig(y)
        if x.is_cuda:
            if not ext.has_cuda:
                return None
            bpp = _gmsd_workspace(ext, h, w, downsample)
            psum = _f64(x.device, n * c, bpp)
            psumsq = _f64(x.device, n * c, bpp)
            mean = _f64(x.device, n)
            dev = _f64(x.device, n)
            _check(ext.cuda.fa_cuda_gmsd(
                _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w,
                float(T), float(eps), int(downsample), _ptr(psum),
                _ptr(psumsq), bpp, _ptr(mean), _ptr(dev),
                _dev(x), _stream(x)), ext)
        else:
            mean = torch.empty((n,), dtype=torch.float64)
            dev = torch.empty((n,), dtype=torch.float64)
            _check(ext.cpu.fa_cpu_gmsd(
                _ptr(x), _ptr(y), _DTYPE_CODE[x.dtype], n, c, h, w,
                float(T), float(eps), int(downsample), _ptr(mean),
                _ptr(dev)), ext)
    except Exception as exc:
        _warn_once(exc)
        return None
    return mean, dev
