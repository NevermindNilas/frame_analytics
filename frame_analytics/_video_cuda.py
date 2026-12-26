"""CUDA drivers for CAMBI and VMAF (``fa_video_cuda``).

CAMBI is one library call: masking, mode filters, c-values and the top-k
pooling of a few frames at a time, in one workspace from torch's caching
allocator. The only host synchronisation is the check that no sample exceeds
the bit depth, where the dtype allows such samples.
"""

from __future__ import annotations

import ctypes
import os

import numpy as np
import torch

from . import _cabi
from .cambi import NUM_SCALES, _nn_indices

_IDX_CACHE: dict = {}
_SRC_CODE = {torch.uint8: 0, torch.int16: 1, torch.int32: 2, torch.float32: 3}
if hasattr(torch, "uint16"):
    _SRC_CODE[torch.uint16] = 1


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


# Tuned on an RTX 3090, 1080p and 4K: rows per c-value block (each block
# re-reads a window of rows, but short blocks balance better), and how many
# pixels are scored at a time (memory against launches).
_ROWS = int(os.environ.get("FA_CAMBI_ROWS", 0))
_GROUP_PIXELS = int(os.environ.get("FA_CAMBI_GROUP", 4 * 1920 * 1080))


def cambi_scores_raw(lib, frames: torch.Tensor, bd: int, width: int, height: int,
                     anti_dither: bool, ws: int, mask_index: int, P, speedup: bool):
    """``(N, 5)`` float64 per-scale pooled c-values from raw ``(N, H, W)`` samples."""
    dev = frames.device
    n, h, w = frames.shape
    resize = (w, h) != (width, height)
    code = _SRC_CODE.get(frames.dtype)
    mx = (1 << bd) - 1
    legal = (code == 0 and bd >= 8) or (frames.dtype == getattr(torch, "uint16", None)
                                        and bd == 16)
    if code is None or (resize and not legal):
        # a resize skips samples, and those have to be legal as well
        from .cambi import _integer_samples
        frames, code, legal = _integer_samples(frames, bd), 2, True
    if frames.dtype == torch.int16:
        mx = min(mx, 32767)
    iy = _dev_index(h, height, dev) if resize else None
    ix = _dev_index(w, width, dev) if resize else None
    group = min(n, max(1, _GROUP_PIXELS // (height * width)))
    rows = _ROWS or 32
    nbytes = ctypes.c_int64(0)
    _check(lib.fav_cuda_cambi_workspace(group, height, width, int(speedup), float(P.topk),
                                        rows, ctypes.byref(nbytes)), "fav_cuda_cambi_workspace")
    work = torch.empty(nbytes.value, dtype=torch.uint8, device=dev)
    out = torch.empty((n, NUM_SCALES), dtype=torch.float64, device=dev)
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    tvi = (ctypes.c_int * len(P.tvi))(*P.tvi)
    wts = (ctypes.c_int * len(P.weights))(*P.weights)
    _check(lib.fav_cuda_cambi(
        frames.data_ptr(), code, n, h, w, frames.stride(0), frames.stride(1), int(bd), mx,
        height, width, None if iy is None else iy.data_ptr(),
        None if ix is None else ix.data_ptr(), int(bool(anti_dither)), int(ws),
        int(mask_index), int(speedup), P.num_diffs, tvi, P.vlt, wts, P.band_base, P.band_size,
        float(P.topk), out.data_ptr(), bad.data_ptr(), group, rows, work.data_ptr(),
        torch.cuda.current_stream(dev).cuda_stream), "fav_cuda_cambi")
    if not legal and int(bad):
        if code == 3:
            raise ValueError(f"float input must lie in [0, 1] (bit_depth={bd})")
        raise ValueError(f"input contains values outside [0, {(1 << bd) - 1}], the range of a "
                         f"{bd}-bit format")
    return out


def cambi_scores(lib, img: torch.Tensor, ws: int, mask_index: int, P, speedup: bool):
    """Same, from already-preprocessed 10-bit int16 frames."""
    n, h, w = img.shape
    return cambi_scores_raw(lib, img.to(torch.int16), 10, w, h, False, ws, mask_index, P,
                            speedup)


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
            if bits == 11:
                # Intel's table: the kernel computes it instead (kIntelRcp)
                mid = 1.0 + (np.arange(2048) + 0.5) / 2048.0
                if np.array_equal(table.view("float32"), np.rint(8192.0 / mid) / 8192.0):
                    bits = 64
            hit = (t, bits)
        else:
            hit = (None, 0)
        _RCP_DEV[key] = hit
    return hit


def vmaf_acc(lib, r, d, dtype_code, n, h, w, div, flags, params, sigma_nsq, adm_egl,
             prev_blur):
    """``fav_cuda_vmaf`` on ``r``'s device and current stream: the raw
    accumulators in one device tensor, no synchronisation."""
    dev = r.device
    if dtype_code == 3 or (dtype_code == 0 and div != 1.0):
        # validated code values: they fit 16 bits
        r, d = (t if t is None else t.to(torch.int16).contiguous() for t in (r, d))
        dtype_code = 1
    stream = torch.cuda.current_stream(dev).cuda_stream
    nbytes = ctypes.c_int64(0)
    _check(lib.fav_cuda_vmaf_workspace(n, h, w, flags, ctypes.byref(nbytes)),
           "fav_cuda_vmaf_workspace")
    ws = torch.empty(max(1, nbytes.value), dtype=torch.uint8, device=dev)
    # per frame 4 x 2 VIF sums, 4 x 6 ADM sums, the SAD; those not asked for are not written
    raw = torch.empty((n, 33), dtype=torch.float64, device=dev)
    p = raw.data_ptr()
    blur = torch.empty((1, 1, h, w), dtype=torch.float32, device=dev) if flags & 4 else None
    tab, bits = _rcp_table(dev)
    code = lib.fav_cuda_vmaf(
        r.data_ptr(), None if d is None else d.data_ptr(), dtype_code, n, h, w, r.stride(0),
        r.stride(-2), div, flags, params.ctypes.data, sigma_nsq, adm_egl,
        None if prev_blur is None else prev_blur.data_ptr(),
        None if blur is None else blur.data_ptr(), p, p + 64, p + 256, None if tab is None else tab.data_ptr(), bits, ws.data_ptr(), stream)
    _check(code, "fav_cuda_vmaf")
    out = {"raw": raw, "blur_last": blur}
    if flags & 1:
        out["vif"] = raw[:, :8].view(n, 4, 2)
    if flags & 2:
        out["adm"] = raw[:, 8:32].view(n, 4, 6)
    if flags & 4:
        out["sad"] = raw[:, 32]
    return out
