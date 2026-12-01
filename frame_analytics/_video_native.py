"""Native kernels for the video-coding metrics: ``fa_video_cpu`` / ``fa_video_cuda``.

A library of its own, next to ``fa_cpu`` / ``fa_cuda``: same C-ABI conventions
(``csrc/fa_abi.h``), same three tiers (prebuilt in ``lib/``, JIT-built and
cached under ``FA_BUILD_DIR``, or the portable torch path), same switches
(``FA_NATIVE=0`` disables it, ``FA_NATIVE=1`` makes failures loud). Kept apart
so a build problem here can never take the core kernels down with it, and so
it is compiled without ``-ffast-math`` -- CAMBI's c-values must round exactly
as libvmaf's.

Loaded lazily, on the first CAMBI call that can use it.
"""

from __future__ import annotations

import ctypes
import os
import sys
import warnings
from typing import Optional

import torch

from . import _cabi

FAV_ABI_VERSION = 1

_cpu = None
_cuda = None
_cpu_tried = False
_cuda_tried = False
_errors: dict = {}
_threads_set = -1


def _mode() -> str:
    return os.environ.get("FA_NATIVE", "auto").lower()


def _disabled() -> bool:
    return _mode() in ("0", "off", "false", "no")


def _loud() -> bool:
    return _mode() in ("1", "on", "true", "yes")


def _precise(cmd):
    """The shared compile line, minus fast-math."""
    out = []
    for c in cmd:
        if c == "-ffast-math":
            continue
        if c == "/fp:fast":
            c = "/fp:precise"
        out.append(c)
    return out


def _host_avx2() -> bool:
    if not _cabi._is_x86():
        return False
    try:
        from . import backend
        ext = backend.load()
        return ext is not None and ext.cpu_isa == "avx2"
    except Exception:
        return False


_P = ctypes.c_void_p
_I = ctypes.c_int
_D = ctypes.c_double


def _bind_cpu(lib):
    sig = {
        "fav_cpu_abi_version": ([], _I),
        "fav_cpu_set_num_threads": ([_I], _I),
        "fav_cpu_cambi": ([_P, _I, _I, _I, _I, _I, _I, _I, _P, _P, _I, _I, _I, _I, _I, _P, _I,
                           _P, _I, _I, _D, _P], _I),
        "fav_cpu_xpsnr_luma": ([_P, _P, _I, _I, _I, _I, _I, _I, _I, _I, _P, _P, _P], _I),
        "fav_cpu_xpsnr_sse": ([_P, _P, _I, _I, _I, _I, _I, _I, _P], _I),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    if lib.fav_cpu_abi_version() != FAV_ABI_VERSION:
        raise RuntimeError("fa_video_cpu ABI version mismatch; delete it and let it rebuild")
    return lib


def _bind_cuda(lib):
    sig = {
        "fav_cuda_abi_version": ([], _I),
        "fav_cuda_error_string": ([_I], ctypes.c_char_p),
        "fav_cuda_cambi_cvalues": ([_P, _P, _I, _I, _I, _I, _I, _P, _I, _P, _I, _I, _I, _I, _P],
                                   _I),
        "fav_cuda_cambi_preprocess": ([_P, _I, _I, _I, _I, _I, _I, _I, _P, _P, _I, _P, _P], _I),
        "fav_cuda_cambi_mask": ([_P, _I, _I, _I, _I, _P, _P, _P], _I),
        "fav_cuda_cambi_scale": ([_P, _I, _I, _I, _I, _P, _I, _I, _I, _P, _P, _I, _I, _I, _I,
                                  _P], _I),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    if lib.fav_cuda_abi_version() != FAV_ABI_VERSION:
        raise RuntimeError("fa_video_cuda ABI version mismatch; delete it and let it rebuild")
    return lib


def _fail(key: str, exc: BaseException):
    _errors[key] = f"{type(exc).__name__}: {exc}"
    if _loud():
        raise exc
    warnings.warn(f"frame_analytics {key} kernels unavailable ({_errors[key]}); "
                  "CAMBI uses the (much slower) PyTorch path", RuntimeWarning, stacklevel=3)


def load_cpu():
    global _cpu, _cpu_tried
    if _cpu is not None or _cpu_tried or _disabled():
        return _cpu
    _cpu_tried = True
    src = _cabi._CSRC / "fa_video_cpu.cpp"
    try:
        avx2 = _host_avx2()
        stem = "fa_video_cpu_avx2" if avx2 else "fa_video_cpu"
        path = _cabi._prebuilt(stem)
        if path is None:
            if os.environ.get("FA_DISABLE_JIT", "0").lower() in ("1", "on", "true", "yes"):
                raise RuntimeError("no prebuilt fa_video_cpu and FA_DISABLE_JIT=1")
            _cabi.ensure_host_compiler()
            path = _cabi._build_cached(
                stem, [src, _cabi._CSRC / "fa_abi.h"],
                lambda out, objdir: _precise(_cabi.cpu_compile_command(src, out, avx2, objdir)))
        _cpu = _bind_cpu(_cabi._dlopen(path))
    except Exception as exc:  # pragma: no cover - environment dependent
        _cpu = None
        _fail("fa_video_cpu", exc)
    return _cpu


def load_cuda():
    global _cuda, _cuda_tried
    if _cuda is not None or _cuda_tried or _disabled():
        return _cuda
    _cuda_tried = True
    if sys.platform == "darwin" or not torch.cuda.is_available():
        return None
    src = _cabi._CSRC / "fa_video_cuda.cu"
    try:
        path = _cabi._prebuilt("fa_video_cuda")
        if path is None:
            if os.environ.get("FA_DISABLE_JIT", "0").lower() in ("1", "on", "true", "yes"):
                raise RuntimeError("no prebuilt fa_video_cuda and FA_DISABLE_JIT=1")
            _cabi.ensure_host_compiler()
            path = _cabi._build_cached(
                "fa_video_cuda", [src, _cabi._CSRC / "fa_abi.h"],
                lambda out, objdir: _cabi.cuda_compile_command(src, out))
        _cuda = _bind_cuda(_cabi._dlopen(path))
    except Exception as exc:  # pragma: no cover - environment dependent
        _cuda = None
        _fail("fa_video_cuda", exc)
    return _cuda


def status() -> dict:
    return {"cpu": _cpu is not None, "cuda": _cuda is not None, "errors": dict(_errors)}


def _check(code: int, what: str):
    if code != 0:
        raise _cabi.KernelError(f"{what}: {_cabi.status_text(code)}")


# --------------------------------------------------------------------------- #
# CAMBI
# --------------------------------------------------------------------------- #

def _int_array(vals):
    return (ctypes.c_int * len(vals))(*vals)


_SRC_CODE = {torch.uint8: 0, torch.int16: 1, torch.int32: 2}
if hasattr(torch, "uint16"):
    _SRC_CODE[torch.uint16] = 1
_IDX_CACHE: dict = {}


def _nn_index_array(in_n: int, out_n: int):
    key = (in_n, out_n)
    hit = _IDX_CACHE.get(key)
    if hit is None:
        from .cambi import _nn_indices
        idx = _nn_indices(in_n, out_n)
        hit = (ctypes.c_int * out_n)(*[int(i) for i in idx])
        _IDX_CACHE[key] = hit
    return hit


def _call_cpu(lib, src, dtype_code, bd, width, height, anti_dither, ws, mask_index, P,
              speedup):
    global _threads_set
    nt = int(torch.get_num_threads())
    if nt != _threads_set:
        lib.fav_cpu_set_num_threads(nt)
        _threads_set = nt
    n, h, w = src.shape
    iy = _nn_index_array(h, height) if (w, h) != (width, height) else None
    ix = _nn_index_array(w, width) if (w, h) != (width, height) else None
    out = torch.empty((n, 5), dtype=torch.float64)
    code = lib.fav_cpu_cambi(
        src.data_ptr(), dtype_code, n, h, w, int(bd), int(height), int(width), iy, ix,
        int(bool(anti_dither)), int(ws), int(mask_index), int(bool(speedup)),
        P.num_diffs, _int_array(P.tvi), P.vlt, _int_array(P.weights),
        P.band_base, P.band_size, float(P.topk), out.data_ptr())
    if code == 5:   # FA_E_ARG: a sample exceeds the bit depth
        raise ValueError(f"input contains values outside [0, {(1 << bd) - 1}], the range "
                         f"of a {bd}-bit format")
    _check(code, "fav_cpu_cambi")
    return out


def _cambi_cpu(lib, img, ws, mask_index, P, speedup):
    """Already-preprocessed 10-bit int16 frames."""
    img = img.contiguous()
    n, h, w = img.shape
    return _call_cpu(lib, img, 1, 10, w, h, False, ws, mask_index, P, speedup)


def cambi_raw(frames: torch.Tensor, bd: int, width: int, height: int, anti_dither: bool,
              ws: int, mask_index: int, P, speedup: bool,
              strict: bool = False) -> Optional[torch.Tensor]:
    """Native CAMBI from raw ``(N, H, W)`` samples on the CPU or a CUDA device;
    ``None`` when no kernel can take it (the caller then uses torch)."""
    if frames.is_cuda:
        lib = load_cuda()
        if lib is None:
            if strict:
                raise RuntimeError(f"fa_video_cuda unavailable: {_errors.get('fa_video_cuda')}")
            return None
        from . import _video_cuda
        try:
            with torch.cuda.device(frames.device):
                return _video_cuda.cambi_scores_raw(lib, frames, bd, width, height, anti_dither,
                                                    ws, mask_index, P, speedup)
        except _cabi.KernelError as exc:
            if strict:
                raise
            warnings.warn(f"native CAMBI kernel declined this call ({exc}); using the torch "
                          "path", RuntimeWarning, stacklevel=3)
            return None
    if frames.device.type != "cpu":
        if strict:
            raise RuntimeError(f"no native CAMBI kernel for {frames.device}")
        return None
    return cambi_cpu_raw(frames, bd, width, height, anti_dither, ws, mask_index, P, speedup,
                         strict)


def cambi_cpu_raw(frames: torch.Tensor, bd: int, width: int, height: int, anti_dither: bool,
                  ws: int, mask_index: int, P, speedup: bool,
                  strict: bool = False) -> Optional[torch.Tensor]:
    """CPU kernel from raw ``(N, H, W)`` samples; ``None`` when unavailable."""
    lib = load_cpu()
    if lib is None:
        if strict:
            raise RuntimeError(f"fa_video_cpu unavailable: {_errors.get('fa_video_cpu')}")
        return None
    code = _SRC_CODE.get(frames.dtype)
    if code is None:
        from .cambi import _integer_samples
        frames = _integer_samples(frames, bd)
        code = 2
    try:
        return _call_cpu(lib, frames.contiguous(), code, bd, width, height, anti_dither, ws,
                         mask_index, P, speedup)
    except _cabi.KernelError as exc:
        if strict:
            raise
        warnings.warn(f"native CAMBI kernel declined this call ({exc}); using the torch path",
                      RuntimeWarning, stacklevel=3)
        return None


def cambi_scores(img: torch.Tensor, ws: int, mask_index: int, P, speedup: bool,
                 strict: bool = False) -> Optional[torch.Tensor]:
    """``(N, 5)`` per-scale pooled c-values, or ``None`` to use the torch path."""
    try:
        if img.is_cuda:
            lib = load_cuda()
            if lib is None:
                if strict:
                    raise RuntimeError(f"fa_video_cuda unavailable: {_errors.get('fa_video_cuda')}")
                return None
            from . import _video_cuda
            return _video_cuda.cambi_scores(lib, img, ws, mask_index, P, speedup)
        if img.device.type != "cpu":
            if strict:
                raise RuntimeError(f"no native CAMBI kernel for {img.device}")
            return None
        lib = load_cpu()
        if lib is None:
            if strict:
                raise RuntimeError(f"fa_video_cpu unavailable: {_errors.get('fa_video_cpu')}")
            return None
        return _cambi_cpu(lib, img, ws, mask_index, P, speedup)
    except _cabi.KernelError as exc:
        if strict:
            raise
        warnings.warn(f"native CAMBI kernel declined this call ({exc}); using the torch path",
                      RuntimeWarning, stacklevel=3)
        return None
