"""XPSNR -- extended perceptually weighted PSNR (Helmrich et al.).

A transcription of FFmpeg's ``libavfilter/vf_xpsnr.c`` (FFmpeg 7.1-9.x) that
reproduces its numbers: all per-pixel work is integer, the per-block weights
use the same double-precision expressions in the same order, and the final
weighted sum runs sequentially over blocks as ffmpeg's loop does.

Per frame, on the *original* (first input to ffmpeg's filter):

* the luma plane is cut into ``b x b`` blocks, ``b = 4 * round(32 *
  sqrt(W*H / 3840*2160))`` (128 at 4K, 64 at 1080p);
* each block gets a spatial activity -- mean ``|high-pass|`` of a 3x3 (HD and
  below) or 2x-downsampled 6x6 (above 2048x1152) filter -- plus a temporal
  one, ``2 * mean |x_t - x_{t-1}|`` below 32 fps or ``2 * mean |x_t -
  2 x_{t-1} + x_{t-2}|`` at 32 fps and up;
* weight ``= 1 / max(activity, 2^(bd-6))``, min-smoothed over neighbours for
  frames up to 640x480;
* every plane's block SSE is weighted by its luma block's weight; ``XPSNR =
  10 log10(W H (2^bd-1)^2 / round(sum w*SSE * sqrt(a_pic)))``.

Reproduced quirks (each is what ffmpeg computes, not a choice made here):

* the temporal history of the first frame is all zeros, so frame 0 is
  weighted by its own magnitude (``XPSNRState`` lets a stream carry real
  history in);
* above 2048x1152, a border block whose active width is <= 12 gets zero
  spatial activity (ffmpeg discards the result of its scalar fallback);
* chroma blocks index the luma weights in their own raster order.

Not reproduced: above 2048x1152 with an odd width or height, ffmpeg's 2x2
gathers read one sample past the plane edge (into the next row, or past the
buffer); here that sample is 0. And 16-bit input with samples >= 32768:
ffmpeg 9.1's numbers then differ, consistent with it reading the samples
as signed 16-bit; here they are read as the unsigned values they are.

The per-block integer statistics come from the native kernels
(``csrc/fa_video_xpsnr_{cpu,cuda}.h``: one pass over the planes, nothing stored
but the block sums), or, without them, from a portable PyTorch path with the
same numbers.

API: ``xpsnr(ref, dist)`` with ``ref``/``dist`` either one tensor ``(N, C, H,
W)`` -- ``C`` planes at one resolution (Y or Y/U/V 4:4:4) -- or a sequence of
per-plane tensors ``(N, 1, h, w)`` / ``(N, h, w)`` for subsampled chroma. ``N``
is *time*: frames are processed in order, each one's temporal activity taken
from the ones before it. ``ref`` is the original, which drives the weighting.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

__all__ = ["xpsnr", "XPSNRState"]

_GAMMA = 2
_PLANE_NAMES = ("y", "u", "v")


class XPSNRState:
    """Streaming state: the original's previous luma frames and pooled sums.

    Pass the same object to successive :func:`xpsnr` calls to score a clip in
    chunks with exactly the numbers a single pass gives. ``pooled()`` returns
    ffmpeg's end-of-stream averages.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.m1: Optional[torch.Tensor] = None      # the previous frame, (1, h, w)
        self.m2: Optional[torch.Tensor] = None      # the one before it
        self._own: List[torch.Tensor] = []          # history buffers made here
        self._spare: Optional[torch.Tensor] = None
        self.num_frames = 0
        self.sum_wdist: List[float] = []
        self.sum_xpsnr: List[float] = []
        self.geometry = None

    def _push(self, o: torch.Tensor, order: int) -> None:
        """Keep the last frame(s) of the luma clip ``o`` as the history of the
        next call: copies, since a streaming caller reuses its buffers."""
        def keep(frame):
            buf, self._spare = self._spare, None
            if (buf is None or buf.shape != frame.shape or buf.dtype != frame.dtype
                    or buf.device != frame.device
                    or buf.is_inference() != torch.is_inference_mode_enabled()):
                buf = frame.clone(memory_format=torch.contiguous_format)
                self._own.append(buf)
                return buf
            return buf.copy_(frame)

        m1 = keep(o[-1:])
        if order == 2:
            self.m2 = keep(o[-2:-1]) if o.shape[0] >= 2 else self.m1
        self.m1 = m1
        # the buffer that just dropped out of the history takes the next frame
        used = [t for t in self._own if t is self.m1 or t is self.m2]
        free = [t for t in self._own if t is not self.m1 and t is not self.m2]
        self._spare = free[-1] if free else None
        self._own = used + free[-1:]

    def pooled(self) -> Dict[str, float]:
        """``{"xpsnr_y": ..., "xpsnr_u": ..., "xpsnr_v": ..., "xpsnr_min": ...}``
        as ffmpeg prints them at the end of a run."""
        if self.geometry is None or self.num_frames == 0:
            return {}
        sizes, maxerr = self.geometry
        out = {}
        for c, (h, w) in enumerate(sizes):
            out[f"xpsnr_{_PLANE_NAMES[c]}"] = _avg_xpsnr(
                self.sum_wdist[c], self.sum_xpsnr[c], w, h, maxerr, self.num_frames)
        if len(sizes) > 1:
            out["xpsnr_min"] = min(out[f"xpsnr_{_PLANE_NAMES[c]}"] for c in range(len(sizes)))
        return out


def _avg_xpsnr(sqrt_wsse: float, sum_xpsnr: float, w: int, h: int, maxerr: int,
               n: int) -> float:
    """ffmpeg ``get_avg_xpsnr``."""
    if n == 0:
        return math.inf
    if sqrt_wsse >= float(n):
        avg = sqrt_wsse / float(n)
        num64 = (w * h * maxerr) & 0xFFFFFFFFFFFFFFFF
        return 10.0 * math.log10(float(num64) / (avg * avg))
    return sum_xpsnr / float(n)


# --------------------------------------------------------------------------- #
# input handling
# --------------------------------------------------------------------------- #

def _planes(x, name: str) -> List[torch.Tensor]:
    if isinstance(x, torch.Tensor):
        if x.ndim == 2:
            x = x[None, None]
        elif x.ndim == 3:
            x = x[None]
        if x.ndim != 4:
            raise ValueError(f"{name}: expected (N, C, H, W), got {tuple(x.shape)}")
        if not 1 <= x.shape[1] <= 3:
            raise ValueError(f"{name}: 1-3 planes, got C={x.shape[1]}")
        return [x[:, c] for c in range(x.shape[1])]
    planes = list(x)
    if not 1 <= len(planes) <= 3:
        raise ValueError(f"{name}: 1-3 planes, got {len(planes)}")
    out = []
    for p in planes:
        if p.ndim == 4:
            if p.shape[1] != 1:
                raise ValueError(f"{name}: per-plane tensors must be (N, 1, h, w)")
            p = p[:, 0]
        elif p.ndim == 2:
            p = p[None]
        elif p.ndim != 3:
            raise ValueError(f"{name}: per-plane tensors must be (N, 1, h, w) or (N, h, w)")
        out.append(p)
    return out


def _to_int(p: torch.Tensor, bd: int) -> torch.Tensor:
    """uint8 stays uint8 (the native kernel reads it as is); everything else
    becomes int32 samples."""
    if p.dtype == torch.uint8:
        return p
    mx = (1 << bd) - 1
    if p.is_floating_point():
        p = torch.round(p.to(torch.float64) * mx)
    return p.to(torch.int32)


def _resolve_bd(p: torch.Tensor, bit_depth: Optional[int]) -> int:
    if bit_depth is None:
        if p.dtype == torch.uint8:
            return 8
        raise ValueError(f"bit_depth is required for {p.dtype} input (uint8 implies 8)")
    bd = int(bit_depth)
    if not 6 <= bd <= 16:
        raise ValueError(f"bit_depth must be in [6, 16], got {bd}")
    return bd


# --------------------------------------------------------------------------- #
# per-block integer statistics (device side)
# --------------------------------------------------------------------------- #

def _block_sum(t: torch.Tensor, bh: int, bw: int, nby: int, nbx: int) -> torch.Tensor:
    """``(N, h, w)`` -> ``(N, nby, nbx)`` int64 sums over ``bh x bw`` tiles."""
    n, h, w = t.shape
    ph, pw = nby * bh - h, nbx * bw - w
    if ph < 0 or pw < 0:
        t = t[:, :nby * bh, :nbx * bw]
        ph, pw = max(ph, 0), max(pw, 0)
    if ph or pw:
        t = torch.nn.functional.pad(t, (0, pw, 0, ph))
    return t.reshape(n, nby, bh, nbx, bw).sum(dim=(2, 4), dtype=torch.int64)


def _highpass_full(o: torch.Tensor) -> torch.Tensor:
    """|3x3 high-pass| at every interior pixel, 0 on the 1-pixel border."""
    c = o[:, 1:-1, 1:-1]
    f = (12 * c
         - 2 * (o[:, 1:-1, :-2] + o[:, 1:-1, 2:] + o[:, :-2, 1:-1] + o[:, 2:, 1:-1])
         - (o[:, :-2, :-2] + o[:, :-2, 2:] + o[:, 2:, :-2] + o[:, 2:, 2:]))
    return torch.nn.functional.pad(f.abs(), (1, 1, 1, 1))


def _highpass_ds(o: torch.Tensor) -> torch.Tensor:
    """|downsampling high-pass| at even (y, x) in [2, H-2) x [2, W-2), as a
    half-resolution map (0 elsewhere); positions ffmpeg reads past an odd
    edge read 0 here."""
    n, h, w = o.shape
    hh, wh = (h + 1) // 2, (w + 1) // 2
    out = torch.zeros((n, hh, wh), dtype=torch.int32, device=o.device)
    ny = len(range(2, h - 2, 2))
    nx = len(range(2, w - 2, 2))
    if ny <= 0 or nx <= 0:
        return out
    op = torch.nn.functional.pad(o, (0, 4, 0, 4))      # zeros past the edge

    def s(dy, dx):
        y0, x0 = 2 + dy, 2 + dx
        return op[:, y0:y0 + 2 * ny:2, x0:x0 + 2 * nx:2]

    f = (12 * (s(0, 0) + s(0, 1) + s(1, 0) + s(1, 1))
         - 3 * (s(-1, 0) + s(-1, 1) + s(2, 0) + s(2, 1))
         - 3 * (s(0, -1) + s(0, 2) + s(1, -1) + s(1, 2))
         - 2 * (s(-1, -1) + s(-1, 2) + s(2, -1) + s(2, 2))
         - (s(-2, -1) + s(-2, 0) + s(-2, 1) + s(-2, 2)
            + s(3, -1) + s(3, 0) + s(3, 1) + s(3, 2)
            + s(-1, -2) + s(0, -2) + s(1, -2) + s(2, -2)
            + s(-1, 3) + s(0, 3) + s(1, 3) + s(2, 3)))
    out[:, 1:1 + ny, 1:1 + nx] = f.abs()
    return out


def _sum2x2(t: torch.Tensor) -> torch.Tensor:
    n, h, w = t.shape
    t = torch.nn.functional.pad(t, (0, w & 1, 0, h & 1))
    return t[:, 0::2, 0::2] + t[:, 0::2, 1::2] + t[:, 1::2, 0::2] + t[:, 1::2, 1::2]


def _luma_block_stats(o, p1, p2, b, ds, order):
    """Per-block sa (int64), ta (int64), plane SSEs; all ``(N, nby, nbx)``."""
    n, h, w = o.shape
    nby, nbx = (h + b - 1) // b, (w + b - 1) // b
    if ds:
        sa = _block_sum(_highpass_ds(o), b // 2, b // 2, nby, nbx)
        so = _sum2x2(o)
        d = so - _sum2x2(p1) if order == 1 else so - 2 * _sum2x2(p1) + _sum2x2(p2)
        ta = _block_sum(d.abs(), b // 2, b // 2, nby, nbx) * _GAMMA
    else:
        sa = _block_sum(_highpass_full(o), b, b, nby, nbx)
        d = o - p1 if order == 1 else o - 2 * p1 + p2
        ta = _block_sum(d.abs(), b, b, nby, nbx) * _GAMMA
    return sa, ta


def _sse_blocks(org: torch.Tensor, rec: torch.Tensor, bh: int, bw: int) -> torch.Tensor:
    n, h, w = org.shape
    d = (org - rec).to(torch.int64)
    return _block_sum(d * d, bh, bw, (h + bh - 1) // bh, (w + bw - 1) // bw)


# --------------------------------------------------------------------------- #
# per-frame double-precision finish (host side, ffmpeg's order)
# --------------------------------------------------------------------------- #

def _block_geometry(h: int, w: int, b: int, b_val: int):
    """Per-block (bw, bh, area_act, small, narrow) as numpy arrays."""
    nby, nbx = (h + b - 1) // b, (w + b - 1) // b
    xs = np.arange(nbx) * b
    ys = np.arange(nby) * b
    bw = np.minimum(b, w - xs)
    bh = np.minimum(b, h - ys)
    x_act = np.where(xs > 0, 0, b_val)
    y_act = np.where(ys > 0, 0, b_val)
    w_act = np.where(xs + bw < w, bw, bw - b_val)
    h_act = np.where(ys + bh < h, bh, bh - b_val)
    small = (w_act[None, :] <= x_act[None, :]) | (h_act[:, None] <= y_act[:, None])
    area = (w_act - x_act).astype(np.float64)[None, :] * (h_act - y_act).astype(np.float64)[:, None]
    narrow = np.broadcast_to((w_act <= 12)[None, :], small.shape)
    full = bw.astype(np.float64)[None, :] * bh.astype(np.float64)[:, None]
    return small, area, narrow, full


def _smooth(wts: np.ndarray, h: int, w: int, b: int) -> None:
    """ffmpeg's in-line min-smoothing (frames <= 640x480), in place, ``(N, nblk)``."""
    nbx = (w + b - 1) // b
    nblk = wts.shape[1]
    for idx in range(nblk):
        x = (idx % nbx) * b
        y = (idx // nbx) * b
        if x == 0:
            prev = wts[:, idx - 2].copy() if idx > 1 else np.zeros(wts.shape[0])
        else:
            prev = np.maximum(wts[:, idx - 2], wts[:, idx]) if x > b else wts[:, idx].copy()
        if idx > nbx:
            prev = np.maximum(prev, wts[:, idx - 1 - nbx])
        if idx > 0:
            np.minimum(wts[:, idx - 1], prev, out=wts[:, idx - 1])
        if x + b >= w and y + b >= h and idx > nbx:
            prev = np.maximum(wts[:, idx - 1], wts[:, idx - nbx])
            np.minimum(wts[:, idx], prev, out=wts[:, idx])


def _seq_sum(a: np.ndarray) -> np.ndarray:
    """Row-wise left-to-right float64 sum (ffmpeg's loop order)."""
    if a.shape[1] == 0:
        return np.zeros(a.shape[0])
    return np.cumsum(a, axis=1)[:, -1]


def _wsse64(v: np.ndarray, avg_act: float) -> np.ndarray:
    out = np.zeros(v.shape, dtype=np.uint64)
    pos = v > 0.0
    out[pos] = (v[pos] * avg_act + 0.5).astype(np.uint64)
    return out


# --------------------------------------------------------------------------- #
# portable path (torch block statistics, numpy finish)
# --------------------------------------------------------------------------- #

def _wsse_torch(rp, dp, st: XPSNRState, b: int, order: int, temporal: bool, bd: int,
                avg_act: float) -> np.ndarray:
    """Each frame's weighted SSE per plane, ``(N, planes)`` uint64; the same
    numbers as :func:`_video_native.xpsnr_wsse`. Advances ``st``'s history."""
    n, h, w = rp[0].shape
    mx = (1 << bd) - 1
    rp = [_to_int(p, bd) for p in rp]
    dp = [_to_int(p, bd) for p in dp]
    for p in rp + dp:
        if p.dtype == torch.uint8 and bd >= 8:
            continue
        lo, hi = torch.aminmax(p)
        if int(lo) < 0 or int(hi) > mx:
            raise ValueError(f"samples outside [0, {mx}] for bit_depth={bd}")
    if b < 4:
        sums = [((x.to(torch.int64) - y.to(torch.int64)) ** 2).sum(dim=(1, 2)).cpu().numpy()
                for x, y in zip(rp, dp)]
        return np.stack(sums, 1).astype(np.uint64)

    ds = w * h > 2048 * 1152
    o = rp[0].to(torch.int32)
    if temporal:
        def hist(m):
            if m is None:
                return torch.zeros((1, h, w), dtype=torch.int32, device=o.device)
            return _to_int(m, bd).to(device=o.device, dtype=torch.int32)
        m1, m2 = hist(st.m1), hist(st.m2)
        prev1 = torch.cat([m1, o[:-1]], 0)
        prev2 = torch.cat([m2, m1, o[:-2]], 0)[:n] if order == 2 else prev1
        sa, ta = _luma_block_stats(o, prev1, prev2, b, ds, order)
    else:
        sa, ta = _luma_block_stats(o, o, o, b, ds, 1)
        ta = torch.zeros_like(ta)
    sse = [_sse_blocks(o, dp[0].to(torch.int32), b, b)]
    for c in range(1, len(rp)):
        hc, wc = rp[c].shape[1:]
        sse.append(_sse_blocks(rp[c].to(torch.int32), dp[c].to(torch.int32),
                               (b * hc) // h, (b * wc) // w))
    sa = sa.cpu().numpy().reshape(n, -1)
    ta = ta.cpu().numpy().reshape(n, -1)
    sse = [s.cpu().numpy().reshape(n, -1) for s in sse]
    if temporal:
        st._push(o, order)

    small, area, narrow, full = _block_geometry(h, w, b, 2 if ds else 1)
    small, area, narrow, full = (a.reshape(-1) for a in (small, area, narrow, full))
    if ds:
        sa = np.where(narrow[None], 0, sa)
    # small blocks have area 0; their weight is overwritten with 1 below
    area = np.where(small, 1.0, area)
    ms = sa.astype(np.float64) / area[None] + ta.astype(np.float64) / full[None]
    floor = float(1 << (bd - 6))
    ms = np.where(ms < floor, floor, ms)
    ms = ms * ms
    wts = 1.0 / np.sqrt(ms)
    wts = np.where(small[None], 1.0, wts)
    if w * h <= 640 * 480:
        wts = np.ascontiguousarray(wts)
        _smooth(wts, h, w, b)
    out = [_wsse64(_seq_sum(sse[0].astype(np.float64) * wts), avg_act)]
    for c in range(1, len(rp)):
        k = sse[c].shape[1]
        if k > wts.shape[1]:
            raise ValueError("chroma block grid larger than luma's; ffmpeg reads "
                             "past its weight buffer here")
        out.append(_wsse64(_seq_sum(sse[c].astype(np.float64) * wts[:, :k]), avg_act))
    return np.stack(out, 1)


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #

#: Frames per internal chunk of the portable path = this many pixels / frame
#: size (8 frames of 1080p). The native kernels need no memory per frame.
_CHUNK_PIXELS = 8 * 1920 * 1080


def xpsnr(
    ref: Union[torch.Tensor, Sequence[torch.Tensor]],
    dist: Union[torch.Tensor, Sequence[torch.Tensor]],
    *,
    bit_depth: Optional[int] = None,
    fps: Optional[float] = None,
    temporal: bool = True,
    state: Optional[XPSNRState] = None,
    return_pooled: bool = False,
    backend: str = "auto",
) -> Dict[str, torch.Tensor]:
    """Per-frame XPSNR of each plane, in dB, as ffmpeg's ``xpsnr`` filter.

    Parameters
    ----------
    ref, dist
        ``(N, C, H, W)`` (``C`` = 1 or 3 planes of one size), or a list of
        per-plane ``(N, 1, h, w)`` tensors for subsampled chroma. Plane 0 is
        luma and drives the weighting. ``N`` is time. ``ref`` is the original
        -- ffmpeg's *first* input.
    bit_depth
        Sample bit depth; uint8 implies 8. Float input is taken as ``[0, 1]``
        and quantised to it.
    fps
        Frame rate. ffmpeg truncates it to an integer and uses the second
        temporal difference at 32 and above, the first below. ``None``: first.
    temporal
        ``False`` drops the temporal activity term (single images).
        ``True`` reproduces ffmpeg, whose history before the first frame is
        zeros unless ``state`` carries real frames.
    state
        :class:`XPSNRState` to continue a stream across calls (updated in place).
    backend
        ``"auto"`` uses the native block-statistics kernels (CPU and CUDA) when
        they build; ``"torch"`` forces the portable path (same numbers),
        ``"native"`` raises instead of falling back to it.
    return_pooled
        Also return ffmpeg's end-of-run averages over these frames (and any
        earlier ones in ``state``): ``xpsnr_<p>_avg`` and ``xpsnr_min``.

    Returns
    -------
    ``{"xpsnr_y": (N,), "xpsnr_u": (N,), "xpsnr_v": (N,)}`` float64 on the CPU
    (one key per plane given); ``inf`` for an identical plane.
    """
    rp = _planes(ref, "ref")
    dp = _planes(dist, "dist")
    if len(rp) != len(dp):
        raise ValueError(f"plane count mismatch: {len(rp)} vs {len(dp)}")
    for a, c in zip(rp, dp):
        if a.shape != c.shape:
            raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(c.shape)}")
        if a.device != rp[0].device or c.device != rp[0].device:
            raise ValueError("all planes must be on one device")
    if any(p.shape[0] != rp[0].shape[0] for p in rp):
        raise ValueError("all planes need the same number of frames")
    bd = _resolve_bd(rp[0], bit_depth)
    n, h, w = rp[0].shape
    if n == 0:
        raise ValueError("no frames")
    if backend not in ("auto", "native", "torch"):
        raise ValueError(f"backend must be 'auto', 'native' or 'torch', got {backend!r}")
    mx = (1 << bd) - 1
    maxerr = mx * mx
    order = 2 if (fps is not None and int(fps) >= 32) else 1

    st = state if state is not None else XPSNRState()
    geom = ([tuple(p.shape[1:]) for p in rp], maxerr)
    if st.geometry is not None and st.geometry != geom:
        raise ValueError("XPSNRState was used with a different geometry; reset() it")

    r = float(w * h) / (3840.0 * 2160.0)
    b = max(1, 4 * int(32.0 * math.sqrt(r) + 0.5))
    avg_act = math.sqrt(16.0 * float(1 << (2 * bd - 9)) / math.sqrt(max(0.00001, r)))

    wsse = None
    with torch.no_grad():
        if backend != "torch":
            from . import _cabi, _video_native
            try:
                wsse = _video_native.xpsnr_wsse(
                    rp, dp, st.m1, st.m2, b, w * h > 2048 * 1152, order if temporal else 0, bd,
                    avg_act, strict=(backend == "native"))
            except _cabi.KernelError as exc:
                if backend == "native":
                    raise
                warnings.warn(f"native XPSNR kernel declined this call ({exc}); using the "
                              "torch path", RuntimeWarning, stacklevel=2)
        if wsse is not None:
            if temporal and b >= 4 and state is not None:
                st._push(rp[0], order)
        else:
            step = max(1, _CHUNK_PIXELS // (h * w))
            if n > step:
                # a long clip in chunks of ~8 1080p frames, the history carried
                # in the state: bounded memory, the numbers of one pass
                kw = dict(bit_depth=bd, fps=fps, temporal=temporal, state=st, backend="torch")
                parts = [xpsnr([p[i:i + step] for p in rp], [p[i:i + step] for p in dp],
                               return_pooled=return_pooled and i + step >= n, **kw)
                         for i in range(0, n, step)]
                out = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
                out.update({k: v for k, v in parts[-1].items() if k not in parts[0]})
                return out
            wsse = _wsse_torch(rp, dp, st, b, order, temporal, bd, avg_act)

    if st.geometry is None:
        st.geometry = geom
        st.sum_wdist = [0.0] * len(rp)
        st.sum_xpsnr = [0.0] * len(rp)

    out: Dict[str, torch.Tensor] = {}
    for c in range(len(rp)):
        hc, wc = rp[c].shape[1:]
        vals = []
        for i in range(n):
            sq = math.sqrt(float(wsse[i, c]))
            v = _avg_xpsnr(sq, math.inf, wc, hc, maxerr, 1)
            st.sum_wdist[c] += sq
            st.sum_xpsnr[c] += v
            vals.append(v)
        out[f"xpsnr_{_PLANE_NAMES[c]}"] = torch.tensor(vals, dtype=torch.float64)
    st.num_frames += n
    if return_pooled:
        pooled = st.pooled()
        for k, v in pooled.items():
            key = k if k == "xpsnr_min" else k + "_avg"
            out[key] = torch.tensor(v, dtype=torch.float64)
    return out
