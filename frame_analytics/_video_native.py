"""Native kernels for the video-coding metrics: ``fa_video_cpu`` / ``fa_video_cuda``.

A library of its own, next to ``fa_cpu`` / ``fa_cuda``: same C-ABI conventions
(``csrc/fa_abi.h``), same three tiers (prebuilt in ``lib/``, JIT-built and
cached under ``FA_BUILD_DIR``, or the portable torch path), same switches
(``FA_NATIVE=0`` disables it, ``FA_NATIVE=1`` makes failures loud). Kept apart
so a build problem here can never take the core kernels down with it, and so
it is compiled without ``-ffast-math`` and without FMA contraction
(``-ffp-contract=off``, nvcc ``-fmad=false``) -- CAMBI's c-values and every
VMAF feature must round exactly as libvmaf's.

Loaded lazily, on the first CAMBI / XPSNR / VMAF call that can use it.
"""

from __future__ import annotations

import contextlib
import ctypes
import os
import sys
import threading
import warnings
from typing import Optional

import torch

from . import _cabi

FAV_ABI_VERSION = 4

_cpu = None
_cuda = None
_cpu_tried = False
_cuda_tried = False
_errors: dict = {}
# First use builds (or dlopens) the library; every other thread waits for
# that instead of seeing "tried, nothing loaded" and silently taking the
# torch path (VapourSynth scores its first frames on several threads).
_load_lock = threading.RLock()
_threads_set = -1
_NULL = contextlib.nullcontext()


def _mode() -> str:
    return os.environ.get("FA_NATIVE", "auto").lower()


def _disabled() -> bool:
    return _mode() in ("0", "off", "false", "no")


def _loud() -> bool:
    return _mode() in ("1", "on", "true", "yes")


def _precise(cmd):
    """The shared compile line, minus fast-math and FMA contraction (GCC
    already keeps ``-std=c++17`` code uncontracted; Clang contracts within an
    expression by default, MSVC is told by a pragma in the source)."""
    out = []
    for c in cmd:
        if c == "-ffast-math":
            out.append("-ffp-contract=off")
            continue
        if c == "/fp:fast":
            c = "/fp:precise"
        out.append(c)
    return out


def _cuda_command(src, out, archs=None):
    """The shared nvcc line plus ``-fmad=false``: the VMAF kernels spell out
    every rounding with intrinsics, this keeps the compiler from fusing
    anything they missed."""
    cmd = _cabi.cuda_compile_command(src, out, archs)
    return [cmd[0], "-fmad=false"] + list(cmd[1:])


def _sources(src):
    """What a library's build stamp covers: its source and every header."""
    return [src, _cabi._CSRC / "fa_abi.h"] + sorted(_cabi._CSRC.glob("fa_video_*.h"))


def _host_avx2() -> bool:
    """Can this host run the AVX2 (+FMA) build?  torch's own dispatch already
    asked the CPU; asking the core library instead would build it (and the
    core CUDA library) first, minutes on a fresh cache."""
    if not (_cabi._is_x86() and _cabi._wants_avx2()):
        return False
    try:
        return torch.backends.cpu.get_cpu_capability() in ("AVX2", "AVX512")
    except Exception:
        pass
    try:
        from . import backend
        ext = backend.load()
        return ext is not None and ext.cpu_isa == "avx2"
    except Exception:
        return False


_P = ctypes.c_void_p
_I = ctypes.c_int
_D = ctypes.c_double
_L = ctypes.c_int64
_F = ctypes.c_float

# the CUDA twins take a stream on top
_XPSNR_LUMA = [_P, _P, _P, _P, _I, _I, _I, _I, _L, _L, _L, _L, _I, _I, _I, _I, _P]
_XPSNR_SSE = [_P, _P, _I, _I, _I, _I, _L, _L, _L, _L, _I, _I, _I, _P]
_XPSNR_FINISH = [_P, _I, _I, _I, _I, _I, _I, _D, _I, _P, _P, _P]


def _bind_cpu(lib):
    # before the symbols: an older library may lack some of them
    if lib.fav_cpu_abi_version() != FAV_ABI_VERSION:
        raise RuntimeError("fa_video_cpu ABI version mismatch; delete it and let it rebuild")
    sig = {
        "fav_cpu_abi_version": ([], _I),
        "fav_cpu_set_num_threads": ([_I], _I),
        "fav_cpu_cambi": ([_P, _I, _I, _I, _I, _L, _L, _I, _I, _I, _I, _P, _P, _I, _I, _I, _I,
                           _I, _P, _I, _P, _I, _I, _D, _P], _I),
        "fav_cpu_xpsnr_luma": (_XPSNR_LUMA, _I),
        "fav_cpu_xpsnr_sse": (_XPSNR_SSE, _I),
        "fav_cpu_xpsnr_finish": (_XPSNR_FINISH, _I),
        "fav_cpu_rcp_table": ([_I, _P, _P], _I),
        "fav_cpu_powf": ([_P, _I, _F, _P], _I),
        "fav_cpu_vmaf": ([_P, _P, _I, _I, _I, _I, _L, _L, _F, _I, _P, _D, _D, _P, _P, _P, _P,
                          _P], _I),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    return lib


def _bind_cuda(lib):
    # before the symbols: an older library may lack some of them
    if lib.fav_cuda_abi_version() != FAV_ABI_VERSION:
        raise RuntimeError("fa_video_cuda ABI version mismatch; delete it and let it rebuild")
    sig = {
        "fav_cuda_abi_version": ([], _I),
        "fav_cuda_error_string": ([_I], ctypes.c_char_p),
        "fav_cuda_cambi_workspace": ([_I, _I, _I, _I, _D, _I, _P], _I),
        "fav_cuda_cambi": ([_P, _I, _I, _I, _I, _L, _L, _I, _I, _I, _I, _P, _P, _I, _I, _I, _I,
                            _I, _P, _I, _P, _I, _I, _D, _P, _P, _I, _I, _P, _P], _I),
        "fav_cuda_cambi_pool": ([_P, _I, _D, _P, _P], _I),
        "fav_cuda_xpsnr_luma": (_XPSNR_LUMA + [_P], _I),
        "fav_cuda_xpsnr_sse": (_XPSNR_SSE + [_P], _I),
        "fav_cuda_xpsnr_finish": (_XPSNR_FINISH, _I),
        "fav_cuda_vmaf_workspace": ([_I, _I, _I, _I, _P], _I),
        "fav_cuda_vmaf_finish": ([_P, _I, _I, _I, _I, _I, _P], None),
        "fav_cuda_vmaf_svr": ([_P, _I, _P, _P, _P, _I, _P, _P, _I, _D, _D, _P], None),
        "fav_cuda_vmaf": ([_P, _P, _I, _I, _I, _I, _L, _L, _F, _I, _P, _D, _D, _P, _P, _P, _P,
                           _P, _P, _I, _P, _P], _I),
    }
    for name, (args, res) in sig.items():
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = res
    return lib


def _fail(key: str, exc: BaseException):
    _errors[key] = f"{type(exc).__name__}: {exc}"
    if _loud():
        raise exc
    warnings.warn(f"frame_analytics {key} kernels unavailable ({_errors[key]}); "
                  "CAMBI, XPSNR and VMAF use the (much slower) PyTorch path", RuntimeWarning,
                  stacklevel=3)


def load_cpu():
    if _cpu is not None or _cpu_tried or _disabled():
        return _cpu
    with _load_lock:
        return _load_cpu_locked()


def _load_cpu_locked():
    global _cpu, _cpu_tried
    if _cpu is not None or _cpu_tried:
        return _cpu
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
                stem, _sources(src),
                lambda out, objdir: _precise(_cabi.cpu_compile_command(src, out, avx2, objdir)))
        _cpu = _bind_cpu(_cabi._dlopen(path))
    except Exception as exc:  # pragma: no cover - environment dependent
        _cpu = None
        _fail("fa_video_cpu", exc)
    _cpu_tried = True
    return _cpu


def load_cuda():
    if _cuda is not None or _cuda_tried or _disabled():
        return _cuda
    with _load_lock:
        return _load_cuda_locked()


def _load_cuda_locked():
    global _cuda, _cuda_tried
    if _cuda is not None or _cuda_tried:
        return _cuda
    if sys.platform == "darwin" or not torch.cuda.is_available():
        _cuda_tried = True
        return None
    src = _cabi._CSRC / "fa_video_cuda.cu"
    try:
        path = _cabi._prebuilt("fa_video_cuda")
        if path is None:
            if os.environ.get("FA_DISABLE_JIT", "0").lower() in ("1", "on", "true", "yes"):
                raise RuntimeError("no prebuilt fa_video_cuda and FA_DISABLE_JIT=1")
            _cabi.ensure_host_compiler()
            path = _cabi._build_cached(
                "fa_video_cuda", _sources(src),
                lambda out, objdir: _cuda_command(src, out))
        _cuda = _bind_cuda(_cabi._dlopen(path))
    except Exception as exc:  # pragma: no cover - environment dependent
        _cuda = None
        _fail("fa_video_cuda", exc)
    _cuda_tried = True
    return _cuda


def status() -> dict:
    return {"cpu": _cpu is not None, "cuda": _cuda is not None, "errors": dict(_errors)}


def _check(code: int, what: str):
    if code == 8:       # FA_E_NOMEM: the kernel caught a bad_alloc
        raise MemoryError(f"{what}: out of host memory")
    if code != 0:
        raise _cabi.KernelError(f"{what}: {_cabi.status_text(code)}")


# --------------------------------------------------------------------------- #
# CAMBI
# --------------------------------------------------------------------------- #

def _int_array(vals):
    return (ctypes.c_int * len(vals))(*vals)


_SRC_CODE = {torch.uint8: 0, torch.int16: 1, torch.int32: 2, torch.float32: 3}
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


def _sync_threads(lib):
    """The pool follows torch's thread setting."""
    global _threads_set
    nt = int(torch.get_num_threads())
    if nt != _threads_set:
        lib.fav_cpu_set_num_threads(nt)
        _threads_set = nt


def _cambi_cpu(lib, src, code, bd, width, height, anti_dither, ws, mask_index, P, speedup):
    _sync_threads(lib)
    n, h, w = src.shape
    iy = _nn_index_array(h, height) if (w, h) != (width, height) else None
    ix = _nn_index_array(w, width) if (w, h) != (width, height) else None
    mx = (1 << bd) - 1
    out = torch.empty((n, 5), dtype=torch.float64)
    code = lib.fav_cpu_cambi(
        src.data_ptr(), code, n, h, w, src.stride(0), src.stride(1), int(bd),
        min(mx, 32767) if src.dtype == torch.int16 else mx, int(height), int(width), iy, ix,
        int(bool(anti_dither)), int(ws), int(mask_index), int(bool(speedup)),
        P.num_diffs, _int_array(P.tvi), P.vlt, _int_array(P.weights),
        P.band_base, P.band_size, float(P.topk), out.data_ptr())
    if code == 5:   # FA_E_ARG: a sample exceeds the bit depth
        if src.is_floating_point():
            raise ValueError(f"float input must lie in [0, 1] (bit_depth={bd})")
        raise ValueError(f"input contains values outside [0, {mx}], the range of a {bd}-bit "
                         "format")
    _check(code, "fav_cpu_cambi")
    return out


def cambi_raw(frames: torch.Tensor, bd: int, width: int, height: int, anti_dither: bool,
              ws: int, mask_index: int, P, speedup: bool,
              strict: bool = False) -> Optional[torch.Tensor]:
    """Native CAMBI from raw ``(N, H, W)`` samples on the CPU or a CUDA device;
    ``None`` when no kernel can take it (the caller then uses torch)."""
    if frames.stride(-1) != 1:
        frames = frames.contiguous()    # the kernels take a frame and a row stride only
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


def cambi_pool(scores: torch.Tensor, norm: float) -> Optional[torch.Tensor]:
    """Frame scores ``(N,)`` of CUDA per-scale means ``(N, 5)``; ``None``
    without the kernel library."""
    lib = load_cuda()
    if lib is None:
        return None
    s = scores.contiguous()
    out = torch.empty(s.shape[0], dtype=torch.float64, device=s.device)
    with torch.cuda.device(s.device):
        code = lib.fav_cuda_cambi_pool(s.data_ptr(), s.shape[0], float(norm), out.data_ptr(),
                                       torch.cuda.current_stream(s.device).cuda_stream)
    return out if code == 0 else None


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
        return _cambi_cpu(lib, frames, code, bd, width, height, anti_dither, ws, mask_index, P,
                          speedup)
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
        n, h, w = img.shape
        return _cambi_cpu(lib, img, 1, 10, w, h, False, ws, mask_index, P, speedup)
    except _cabi.KernelError as exc:
        if strict:
            raise
        warnings.warn(f"native CAMBI kernel declined this call ({exc}); using the torch path",
                      RuntimeWarning, stacklevel=3)
        return None


# --------------------------------------------------------------------------- #
# XPSNR
# --------------------------------------------------------------------------- #

def _xpsnr_source(p: torch.Tensor, bd: int):
    """``(tensor, dtype code, largest legal sample)`` of a plane ``(N, h, w)``
    as the XPSNR kernels read it: integers as they are, floats quantised by
    the kernel."""
    mx = (1 << bd) - 1
    dt = p.dtype
    if dt == torch.uint8:
        return p, 0, min(mx, 255)
    if dt == torch.int16:
        return p, 1, min(mx, 32767)
    if dt == getattr(torch, "uint16", None):
        return p, 1, mx
    if dt == torch.float16 or dt == torch.bfloat16:
        return p.to(torch.float32), 3, mx
    if dt == torch.float32:
        return p, 3, mx
    if dt != torch.int32:
        from .xpsnr import _to_int
        p = _to_int(p, bd)
    return p, 2, mx


def _xpsnr_history(m, like: torch.Tensor, bd: int):
    """A state's history frame, dense, in the dtype of the current frames."""
    if m is None:
        return None
    if m.dtype != like.dtype:
        if like.is_floating_point():
            if not m.is_floating_point():
                m = m.to(torch.float64) / ((1 << bd) - 1)
            m = m.to(like.dtype)
        else:
            from .xpsnr import _to_int
            m = _to_int(m, bd).to(like.dtype)
    return m.to(like.device).contiguous()


def xpsnr_wsse(rp, dp, m1, m2, b: int, ds: bool, order: int, bd: int, avg_act: float,
               strict: bool = False):
    """Each frame's weighted SSE per plane, ``(N, planes)`` uint64 numpy, or
    ``None`` when no kernel can take the call.  ``rp`` / ``dp``: planes
    ``(N, h, w)`` of any dtype and stride; ``m1`` / ``m2``: the original's two
    previous luma frames or ``None``; ``order`` 0 drops the temporal term;
    ``b < 4`` (tiny frames) means plain SSE."""
    import numpy as np
    dev = rp[0].device
    cuda = dev.type == "cuda"
    if not cuda and dev.type != "cpu":
        if strict:
            raise RuntimeError(f"no native XPSNR kernel for {dev}")
        return None
    lib = load_cuda() if cuda else load_cpu()
    if lib is None:
        if strict:
            name = "fa_video_cuda" if cuda else "fa_video_cpu"
            raise RuntimeError(f"{name} kernels unavailable: {_errors.get(name)}")
        return None
    n, h, w = rp[0].shape
    plain = b < 4
    jobs, sizes = [], []
    for c, (r, d) in enumerate(zip(rp, dp)):
        r, code, mx = _xpsnr_source(r, bd)
        d, code_d, mx_d = _xpsnr_source(d, bd)
        if code_d != code or mx_d != mx:
            from .xpsnr import _to_int
            r, d = _to_int(r, bd).to(torch.int32), _to_int(d, bd).to(torch.int32)
            code, mx = 2, (1 << bd) - 1
        r = r if r.stride(-1) == 1 or r.shape[-1] == 1 else r.contiguous()
        d = d if d.stride(-1) == 1 or d.shape[-1] == 1 else d.contiguous()
        hc, wc = r.shape[1:]
        if plain:
            bh, bw = hc, wc
        elif c == 0:
            bh = bw = b
        else:
            bh, bw = (b * hc) // h, (b * wc) // w
        nblk = ((hc + bh - 1) // bh) * ((wc + bw - 1) // bw)
        jobs.append((r, d, code, mx, hc, wc, bh, bw, nblk))
        sizes.append(n * nblk * (3 if c == 0 and not plain else 1))
    if not plain and any(j[8] > jobs[0][8] for j in jobs[1:]):
        raise ValueError("chroma block grid larger than luma's; ffmpeg reads past its "
                         "weight buffer here")
    if order:
        m1 = _xpsnr_history(m1, jobs[0][0], bd)
        m2 = _xpsnr_history(m2, jobs[0][0], bd) if order == 2 else None
    else:
        m1 = m2 = None
    if not cuda:
        _sync_threads(lib)
    out = torch.empty(sum(sizes), dtype=torch.int64, device=dev)
    with torch.cuda.device(dev) if cuda else _NULL:
        tail = (torch.cuda.current_stream(dev).cuda_stream,) if cuda else ()
        base = out.data_ptr()
        for c, (r, d, code, mx, hc, wc, bh, bw, nblk) in enumerate(jobs):
            st = (r.stride(0), r.stride(1), d.stride(0), d.stride(1))
            if c == 0 and not plain:
                fn = lib.fav_cuda_xpsnr_luma if cuda else lib.fav_cpu_xpsnr_luma
                code_ = fn(r.data_ptr(), d.data_ptr(), None if m1 is None else m1.data_ptr(),
                           None if m2 is None else m2.data_ptr(), code, n, hc, wc, *st, b,
                           int(ds), order, mx, base, *tail)
            else:
                fn = lib.fav_cuda_xpsnr_sse if cuda else lib.fav_cpu_xpsnr_sse
                code_ = fn(r.data_ptr(), d.data_ptr(), code, n, hc, wc, *st, bh, bw, mx, base,
                           *tail)
            if code_ == 5 and not cuda:   # FA_E_ARG: a sample exceeds the bit depth
                raise ValueError(f"samples outside [0, {mx}] for bit_depth={bd}")
            _check(code_, "xpsnr kernel")
            base += 8 * sizes[c]
    res = out.cpu().numpy().view(np.uint64)
    if cuda and int(np.bitwise_or.reduce(res)) >> 63:
        raise ValueError(f"samples outside [0, {(1 << bd) - 1}] for bit_depth={bd}")
    if plain:
        return res.reshape(len(rp), n).T
    nc = len(rp) - 1
    ptrs, off = (_P * max(1, nc))(), sizes[0]
    for c in range(nc):
        ptrs[c] = res.ctypes.data + 8 * off
        off += sizes[c + 1]
    wsse = np.empty((n, nc + 1), dtype=np.uint64)
    fin = lib.fav_cuda_xpsnr_finish if cuda else lib.fav_cpu_xpsnr_finish
    _check(fin(res.ctypes.data, n, h, w, b, int(ds), bd, avg_act, nc, ptrs,
               _int_array([j[8] for j in jobs[1:]] or [0]), wsse.ctypes.data), "xpsnr finish")
    return wsse


# --------------------------------------------------------------------------- #
# VMAF
# --------------------------------------------------------------------------- #

_RCP_TABLES: dict = {}


def rcp_table():
    """``(table uint32 numpy array, bits)``: the host CPU's ``rcpss`` as a
    table for the CUDA kernels (``bits = -1``: not reproducible, divide)."""
    hit = _RCP_TABLES.get("host")
    if hit is None:
        with _load_lock:
            hit = _RCP_TABLES.get("host")
            if hit is None:
                hit = _RCP_TABLES["host"] = _build_rcp_table()
    return hit


def _build_rcp_table():
    import platform

    import numpy as np
    lib = load_cpu()
    # up to the full 23 mantissa bits: a CPU whose estimate depends on more
    # bits than usual (11 on recent Intel) still gets a table, at worst
    # 32 MiB here and on the device
    table = np.zeros(1 << 23, dtype=np.uint32)
    bits = ctypes.c_int(-1)
    if lib is not None:
        _check(lib.fav_cpu_rcp_table(23, table.ctypes.data, ctypes.byref(bits)),
               "fav_cpu_rcp_table")
    k = bits.value
    if k < 0 and lib is not None and platform.machine().lower() in (
            "x86_64", "amd64", "i386", "i686", "x86"):
        warnings.warn(
            "VMAF: this CPU's reciprocal estimate could not be reproduced on the "
            "GPU; CUDA ADM divides exactly instead, so its scores can differ from "
            "libvmaf (and from this library's CPU path) by ~1e-7", RuntimeWarning,
            stacklevel=4)
    return (table[:1 << k].copy() if k > 0 else table[:1].copy(), k)


def powf(x, y: float):
    """``powf`` of the C library elementwise on a float32 numpy array, or
    ``None`` without the CPU library."""
    import numpy as np
    lib = load_cpu()
    if lib is None:
        return None
    x = np.ascontiguousarray(x, dtype=np.float32)
    out = np.empty_like(x)
    _check(lib.fav_cpu_powf(x.ctypes.data, x.size, float(y), out.ctypes.data), "fav_cpu_powf")
    return out


def vmaf_acc(r, d, dtype_code, n, h, w, div, flags, params, sigma_nsq, adm_egl, prev_blur):
    """libvmaf's raw VMAF accumulators of one chunk (see ``fav_cpu_vmaf``) as
    a dict of tensors on ``r``'s device; ``None`` when no kernel can take it."""
    dev = r.device
    if dev.type == "cuda":
        lib = load_cuda()
        if lib is None:
            return None
        from . import _video_cuda
        with torch.cuda.device(dev):
            return _video_cuda.vmaf_acc(lib, r, d, dtype_code, n, h, w, div, flags, params,
                                        sigma_nsq, adm_egl, prev_blur)
    if dev.type != "cpu":
        return None
    lib = load_cpu()
    if lib is None:
        return None
    _sync_threads(lib)
    f64 = dict(dtype=torch.float64)
    vif = torch.zeros((n, 4, 2), **f64)
    adm = torch.zeros((n, 4, 6), **f64)
    sad = torch.zeros(n, **f64)
    blur = torch.empty((1, 1, h, w), dtype=torch.float32) if flags & 4 else None
    code = lib.fav_cpu_vmaf(
        r.data_ptr(), None if d is None else d.data_ptr(), dtype_code, n, h, w, r.stride(0),
        r.stride(-2), div, flags, params.ctypes.data, sigma_nsq, adm_egl,
        None if prev_blur is None else prev_blur.data_ptr(),
        None if blur is None else blur.data_ptr(), vif.data_ptr(), adm.data_ptr(),
        sad.data_ptr())
    _check(code, "fav_cpu_vmaf")
    return {"vif": vif, "adm": adm, "sad": sad, "blur_last": blur}


def vmaf_finish(raw: torch.Tensor, n: int, h: int, w: int, parts, first: bool) -> torch.Tensor:
    """The features (``vmaf._features``' table) from the raw sums of
    ``fav_cuda_vmaf``, on the host.  ``parts``: whether ADM, motion, VIF were
    asked for; ``first``: frame 0 has no predecessor."""
    adm, motion, vif = parts
    out = torch.zeros((11, n), dtype=torch.float64)
    load_cuda().fav_cuda_vmaf_finish(raw.data_ptr(), n, h, w, vif | adm << 1 | motion << 2,
                                     first, out.data_ptr())
    return out


class SvrModel:
    """A VMAF model's SVM as ``fav_cuda_vmaf_svr`` takes it."""

    def __init__(self, rows, slopes, intercepts, sv, coef, gamma: float, rho: float):
        f64 = dict(dtype=torch.float64)
        self._keep = (torch.tensor(rows, dtype=torch.int32), torch.tensor(slopes, **f64),
                      torch.tensor(intercepts, **f64), torch.tensor(sv, **f64),
                      torch.tensor(coef, **f64))
        p = [t.data_ptr() for t in self._keep]
        self.args = (p[0], p[1], p[2], len(rows), p[3], p[4], len(coef), gamma, rho)


def vmaf_svr(table: torch.Tensor, model: SvrModel) -> Optional[torch.Tensor]:
    """The SVM's output per column of a contiguous feature table, or ``None``
    without the CUDA library (whose frames alone are scored here: the CPU's
    keep to torch's ``exp``)."""
    lib = load_cuda()
    if lib is None:
        return None
    out = torch.empty(table.shape[1], dtype=torch.float64)
    lib.fav_cuda_vmaf_svr(table.data_ptr(), table.shape[1], *model.args, out.data_ptr())
    return out
