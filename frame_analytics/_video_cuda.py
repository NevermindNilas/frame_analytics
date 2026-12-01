"""CUDA drivers for CAMBI and VMAF (``fa_video_cuda``).

Per call: one preprocessing kernel (10-bit conversion, encode-size decimation,
anti-dithering), two for the spatial mask, then per scale one kernel for
decimate + mode filter + histogram-row encoding and one for the c-values.
Only the top-k pooling is torch (a sum, plus a sort of the positive c-values
for the frames where more than ``topk`` of the pixels have one).

Every buffer comes from torch's caching allocator; nothing here synchronises
except the pooling's "does any frame need a selection" check.
"""

from __future__ import annotations

import ctypes
import os

import torch

from . import _cabi
from .cambi import NUM_SCALES, _nn_indices, _pool_topk

_SM_COUNT: dict = {}
_IDX_CACHE: dict = {}
_SRC_CODE = {torch.uint8: 0, torch.int16: 1, torch.int32: 2}
if hasattr(torch, "uint16"):
    _SRC_CODE[torch.uint16] = 1

# Tuned on an RTX 3090 (sky / texture content, 1080p and 4K, 8 frames): a
# 96-level histogram window keeps ~16 blocks resident per SM, and 96-row bands
# keep each block's level range narrow enough that most need one pass.
_DEFAULT_CAP = 96
_DEFAULT_ROWS = 96


def _sm_count(dev) -> int:
    i = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SM_COUNT.get(i)
    if n is None:
        n = torch.cuda.get_device_properties(i).multi_processor_count
        _SM_COUNT[i] = n
    return n


def _rows_per_band(n: int, h: int, w: int, ws: int, dev) -> int:
    """Short bands keep each block's level range (so its pass count) small;
    each band also re-seeds a window's worth of rows, so not much shorter
    than the window."""
    env = os.environ.get("FA_CAMBI_ROWS")
    if env:
        return max(1, min(h, int(env)))
    return max(1, min(h, max(_DEFAULT_ROWS, ws)))


def _cap(P) -> int:
    env = os.environ.get("FA_CAMBI_CAP")
    cap = int(env) if env else _DEFAULT_CAP
    return max(cap, 2 * P.num_diffs + 32)


def _dev_index(in_n: int, out_n: int, dev) -> torch.Tensor:
    key = (in_n, out_n, str(dev))
    t = _IDX_CACHE.get(key)
    if t is None:
        t = torch.from_numpy(_nn_indices(in_n, out_n)).to(torch.int32).to(dev)
        _IDX_CACHE[key] = t
    return t


def _check(code: int, what: str):
    if code != 0:
        raise _cabi.KernelError(f"{what} failed ({code})")


def cambi_scores_raw(lib, frames: torch.Tensor, bd: int, width: int, height: int,
                     anti_dither: bool, ws: int, mask_index: int, P, speedup: bool):
    """``(N, 5)`` float64 per-scale pooled c-values from raw ``(N, H, W)`` samples."""
    dev = frames.device
    code = _SRC_CODE.get(frames.dtype)
    if code is None:
        from .cambi import _integer_samples
        frames = _integer_samples(frames, bd)
        code = 2
    elif not (code == 0 and bd >= 8) and not (code == 1 and bd == 16):
        mx = (1 << bd) - 1
        v = frames.view(torch.int16).to(torch.int32) & 0xFFFF if code == 1 else frames
        lo, hi = torch.aminmax(v)
        if int(lo) < 0 or int(hi) > mx:
            raise ValueError(f"input contains values outside [0, {mx}], the range of a "
                             f"{bd}-bit format")
    frames = frames.contiguous()
    n, h, w = frames.shape
    stream = torch.cuda.current_stream(dev).cuda_stream
    resize = (w, h) != (width, height)
    iy = _dev_index(h, height, dev) if resize else None
    ix = _dev_index(w, width, dev) if resize else None
    img = torch.empty((n, height, width), dtype=torch.int16, device=dev)
    _check(lib.fav_cuda_cambi_preprocess(
        frames.data_ptr(), code, n, h, w, int(bd), height, width,
        None if iy is None else iy.data_ptr(), None if ix is None else ix.data_ptr(),
        int(bool(anti_dither)), img.data_ptr(), stream), "fav_cuda_cambi_preprocess")
    return _scores(lib, img, ws, mask_index, P, speedup, stream)


def cambi_scores(lib, img: torch.Tensor, ws: int, mask_index: int, P, speedup: bool):
    """Same, from already-preprocessed 10-bit int16 frames."""
    img = img.to(torch.int16).contiguous()
    stream = torch.cuda.current_stream(img.device).cuda_stream
    return _scores(lib, img, ws, mask_index, P, speedup, stream)


def _scores(lib, img, ws, mask_index, P, speedup, stream):
    n, H, W = img.shape
    dev = img.device
    scratch = torch.empty((n, H, W), dtype=torch.uint8, device=dev)
    mask = torch.empty((n, H, W), dtype=torch.uint8, device=dev)
    _check(lib.fav_cuda_cambi_mask(img.data_ptr(), n, H, W, int(mask_index),
                                   scratch.data_ptr(), mask.data_ptr(), stream),
           "fav_cuda_cambi_mask")
    del scratch
    tvi = (ctypes.c_int * len(P.tvi))(*P.tvi)
    wts = (ctypes.c_int * len(P.weights))(*P.weights)
    cap = _cap(P)
    prev, ph, pw = img, H, W
    shift = 0
    scores = []
    for scale in range(NUM_SCALES):
        dec = 1 if (scale > 0 or speedup) else 0
        h, w = ((ph + 1) >> 1, (pw + 1) >> 1) if dec else (ph, pw)
        shift += dec
        filt = torch.empty((n, h, w), dtype=torch.int16, device=dev)
        vm = torch.empty((n, h, w), dtype=torch.int16, device=dev)
        _check(lib.fav_cuda_cambi_scale(prev.data_ptr(), n, ph, pw, dec, mask.data_ptr(), H, W,
                                        shift, filt.data_ptr(), vm.data_ptr(), h, w,
                                        P.band_base, P.band_size, stream),
               "fav_cuda_cambi_scale")
        out = torch.empty((n, h, w), dtype=torch.float32, device=dev)
        _check(lib.fav_cuda_cambi_cvalues(vm.data_ptr(), out.data_ptr(), n, h, w, int(ws),
                                          P.num_diffs, tvi, P.vlt, wts, P.band_base,
                                          P.band_size, _rows_per_band(n, h, w, ws, dev), cap,
                                          stream),
               "fav_cuda_cambi_cvalues")
        scores.append(_pool_topk(out, P.topk))
        prev, ph, pw = filt, h, w
    return torch.stack(scores, 1)


# --------------------------------------------------------------------------- #
# VMAF
# --------------------------------------------------------------------------- #

_RCP_DEV: dict = {}


def _rcp_table(dev):
    """The host CPU's reciprocal-estimate table on ``dev`` (or ``None`` and
    0: the kernels then divide)."""
    key = str(dev)
    hit = _RCP_DEV.get(key)
    if hit is None:
        from . import _video_native
        table, bits = _video_native.rcp_table()
        if bits > 0:
            t = torch.from_numpy(table.view("int32")).to(dev)
            hit = (t, bits)
        else:
            hit = (None, 0)
        _RCP_DEV[key] = hit
    return hit


def vmaf_acc(lib, r, d, dtype_code, n, h, w, div, flags, params, sigma_nsq, adm_egl,
             prev_blur):
    """``fav_cuda_vmaf`` on ``r``'s device and current stream: the raw
    accumulators as device tensors, no synchronisation."""
    dev = r.device
    stream = torch.cuda.current_stream(dev).cuda_stream
    nbytes = ctypes.c_int64(0)
    _check(lib.fav_cuda_vmaf_workspace(n, h, w, flags, ctypes.byref(nbytes)),
           "fav_cuda_vmaf_workspace")
    ws = torch.empty(max(1, nbytes.value), dtype=torch.uint8, device=dev)
    f64 = dict(dtype=torch.float64, device=dev)
    vif = torch.zeros((n, 4, 2), **f64)
    adm = torch.zeros((n, 4, 6), **f64)
    sad = torch.zeros(n, **f64)
    blur = torch.empty((1, 1, h, w), dtype=torch.float32, device=dev) if flags & 4 else None
    tab, bits = _rcp_table(dev)
    code = lib.fav_cuda_vmaf(
        r.data_ptr(), None if d is None else d.data_ptr(), dtype_code, n, h, w, r.stride(0),
        r.stride(-2), div, flags, params.ctypes.data, sigma_nsq, adm_egl,
        None if prev_blur is None else prev_blur.data_ptr(),
        None if blur is None else blur.data_ptr(), vif.data_ptr(), adm.data_ptr(),
        sad.data_ptr(), None if tab is None else tab.data_ptr(), bits, ws.data_ptr(), stream)
    _check(code, "fav_cuda_vmaf")
    return {"vif": vif, "adm": adm, "sad": sad, "blur_last": blur}
