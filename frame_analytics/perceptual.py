"""LPIPS -- the learned perceptual metric of Zhang et al. 2018.

Unlike everything else in this package there is no float64 transcription of a
paper to be correct against: LPIPS *is* its weights, so the definition of
correct is "agrees with ``richzhang/PerceptualSimilarity``".  The gate in
:mod:`frame_analytics.reference` is still a float64 transcription of the
*forward*, which catches an algorithmic slip; the tests in
``tests/test_lpips.py`` pin the result against the reference package itself
when it is installed.

Why it is here at all: PSNR and SSIM both reward blur, so a model trained on
them converges to something smooth.  LPIPS is the term that punishes that, and
it is the third number every super-resolution and restoration paper reports.

Weights
-------
``weights/lpips_alex_v0.1.pt`` ships inside the wheel: 9.4 MiB, float32, no
download and no ``torchvision`` dependency.  It holds the five conv layers
LPIPS taps out of AlexNet plus the five 1x1 calibration convs -- see
``tools/build_lpips_weights.py`` for how it is built and why the 233 MiB
torchvision checkpoint shrinks that far (the classifier head is ~94% of it and
LPIPS discards it).

The VGG trunk is deliberately *not* shipped: 56 MiB for the variant used as a
training loss rather than the one papers report.

Memory
------
The tail -- unit-normalise, square the difference, apply the channel weights,
reduce -- is where the frame-shaped temporaries live, so it is fused into one
``torch.compile``d region per layer rather than five separate ones.  AlexNet's
first conv has stride 4, so nothing downstream of it is full resolution; this
is much cheaper than the VGG trunk, where ``relu1_2`` alone is 506 MiB per
image at 1080p.

Native kernels
--------------
A score without gradients in float32 does not go through PyTorch at all but
through ``csrc/iqa/lpips.cu`` or ``lpips.cpp``: the same network, evaluated with
fast convolution algorithms, the taps and max-pools fused into the inverse
transforms, in strips of the image and parts of the batch: the scratch on CUDA is
110 MiB for any number of 1080p pairs, 235 MiB for 4K ones.

* CUDA (Ampere and later): FP16 tensor-core products of operands split into a
  high and a low half, which together carry float32's precision -- not the
  10-bit mantissa ``allow_tf32`` is about. conv1 direct, conv2 as 16x16 FFTs,
  conv3..5 as Winograd F(6x6, 3x3).
* CPU: Winograd throughout, with smaller tiles for small images. Channels that
  are zero all over a group of tiles are skipped, so the time depends a little
  on the content.

Rounding errors of a transform spread over its tile, relative to the largest value
in it. That is no worse than PyTorch's float32 up to samples of a thousand times
``data_range`` amid ordinary ones; with a lone sample of 1e4 the score is off by
up to 6e-7, with one of 1e6 by up to 5e-4. ``dtype=torch.float64`` is there for
such data.

Both keep the trunk in the transform domain, built on first use and shared by all
threads: 70 MiB of GPU memory, or 25 MiB of RAM for small images and 62 MiB for
large ones. The CPU kernel also keeps up to 80 MiB of activation buffers between
calls, one set for the process, and a megabyte per thread.

Gradients, float64, ``return_map=True``, other trunks via ``FA_LPIPS_WEIGHTS``
and older GPUs use the PyTorch path below.
"""

from __future__ import annotations

import ctypes
import math
import os
import pathlib
import threading
from typing import Optional, cast

import torch
import torch.nn.functional as F

from . import _iqa_native
from .functional import _maybe_compile, _prep, _work_dtype, rgb_to_luma

__all__ = ["lpips", "lpips_weights_path", "available_nets"]

_WEIGHTS_DIR = pathlib.Path(__file__).resolve().parent / "weights"
_FILES = {"alex": "lpips_alex_v0.1.pt"}

# ScalingLayer of the reference implementation: the ImageNet mean/std the
# trunk was trained under, expressed in [-1, 1] units.
_SHIFT = (-0.030, -0.088, -0.188)
_SCALE = (0.458, 0.448, 0.450)

# normalize_tensor()'s epsilon. It is added to the norm, not to its square,
# which matters: the reference is x / (||x|| + 1e-10), not x / sqrt(|x|^2+eps).
_NORM_EPS = 1e-10

_cache: dict = {}
_cache_lock = threading.Lock()


class _no_tf32:
    """Force full float32 convolutions for the duration of the block.

    ``torch.backends.cudnn.allow_tf32`` defaults to *True*, so on Ampere and
    later every convolution here would otherwise run with a 10-bit mantissa.
    Measured on an RTX 3090 that moves LPIPS by ~7e-05 against the float64
    reference -- the fourth decimal, which is the decimal papers print. The
    convolutions are a rounding error inside a training step anyway, so the
    default is accuracy and ``allow_tf32=True`` is there for whoever measures
    otherwise.

    Restoring rather than using ``torch.backends.cudnn.flags`` is deliberate:
    that helper's signature defaults ``enabled=False``, so calling it to set
    one field quietly turns cuDNN off entirely.
    """

    __slots__ = ("_prev_cudnn", "_prev_matmul")

    def __init__(self, active: bool):
        self._prev_cudnn = self._prev_matmul = None
        if active:
            self._prev_cudnn = torch.backends.cudnn.allow_tf32
            try:
                self._prev_matmul = torch.backends.cuda.matmul.allow_tf32
            except Exception:
                self._prev_matmul = None

    def __enter__(self):
        if self._prev_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = False
            if self._prev_matmul is not None:
                torch.backends.cuda.matmul.allow_tf32 = False
        return self

    def __exit__(self, *exc):
        if self._prev_cudnn is not None:
            torch.backends.cudnn.allow_tf32 = self._prev_cudnn
            if self._prev_matmul is not None:
                torch.backends.cuda.matmul.allow_tf32 = self._prev_matmul
        return False


def available_nets() -> tuple:
    """Trunks with weights present in this install. Currently ``("alex",)``."""
    return tuple(sorted(n for n, f in _FILES.items() if (_WEIGHTS_DIR / f).is_file()))


def lpips_weights_path(net: str = "alex") -> pathlib.Path:
    """Locate the weight blob, or explain precisely what is missing.

    ``FA_LPIPS_WEIGHTS`` overrides the search with an explicit file, which is
    how you point at a trunk this package does not ship.
    """
    override = os.environ.get("FA_LPIPS_WEIGHTS")
    if override:
        p = pathlib.Path(override)
        if not p.is_file():
            raise FileNotFoundError(
                f"FA_LPIPS_WEIGHTS={override!r} does not point at a file")
        return p
    if net not in _FILES:
        raise ValueError(f"unknown LPIPS trunk {net!r}; this package ships "
                         f"{sorted(_FILES)}")
    p = _WEIGHTS_DIR / _FILES[net]
    if not p.is_file():
        raise FileNotFoundError(
            f"LPIPS weights missing: {p}\n"
            "They ship inside the wheel, so this is either a source checkout "
            "that has not run tools/build_lpips_weights.py, or an install that "
            "stripped package data. Point FA_LPIPS_WEIGHTS at a blob to "
            "override.")
    return p


class _LpipsNet(torch.nn.Module):
    """Trunk + calibration, as buffers rather than parameters.

    Buffers, deliberately: an ``fa.LPIPS()`` dropped into a training script
    must not put 2.5M frozen ImageNet weights into the caller's optimiser, and
    must not have them show up in the checkpoint of the model being trained.
    ``.to(device)`` still moves them, which is the only thing we need.
    """

    def __init__(self, blob: dict):
        super().__init__()
        self.channels = list(blob["channels"])
        self.pool_before = list(blob["pool_before"])
        self.strides = [int(t["stride"]) for t in blob["trunk"]]
        self.paddings = [int(t["padding"]) for t in blob["trunk"]]
        self.n_layers = len(self.channels)
        for i, t in enumerate(blob["trunk"]):
            self.register_buffer(f"w{i}", t["weight"], persistent=False)
            self.register_buffer(f"b{i}", t["bias"], persistent=False)
        for i, w in enumerate(blob["lin"]):
            self.register_buffer(f"lin{i}", w, persistent=False)
        self.register_buffer(
            "shift", torch.tensor(_SHIFT).view(1, 3, 1, 1), persistent=False)
        self.register_buffer(
            "scale", torch.tensor(_SCALE).view(1, 3, 1, 1), persistent=False)

    def buf(self, name: str) -> torch.Tensor:
        """Registered buffers by generated name, typed. ``.to()`` rebinds the
        attribute, so they have to be fetched rather than held in a list."""
        return cast(torch.Tensor, getattr(self, name))

    def features(self, x: torch.Tensor) -> list:
        """The five post-ReLU taps, on input already in [-1, 1]."""
        h = (x - self.buf("shift")) / self.buf("scale")
        out = []
        for i in range(self.n_layers):
            if self.pool_before[i]:
                h = F.max_pool2d(h, kernel_size=3, stride=2)
            h = F.relu(F.conv2d(h, self.buf(f"w{i}"), self.buf(f"b{i}"),
                                stride=self.strides[i], padding=self.paddings[i]))
            out.append(h)
        return out


def _lpips_layer_map(f0: torch.Tensor, f1: torch.Tensor, lin: torch.Tensor):
    """Unit-normalise, square the difference, apply channel weights.

    One fused region: the two normalised copies and the squared difference are
    all feature-map-shaped, and materialising them separately is most of what
    the textbook formulation costs.
    """
    n0 = f0 / (f0.mul(f0).sum(dim=1, keepdim=True).sqrt() + _NORM_EPS)
    n1 = f1 / (f1.mul(f1).sum(dim=1, keepdim=True).sqrt() + _NORM_EPS)
    d = n0 - n1
    d = d * d
    return F.conv2d(d, lin)


def _lpips_layer_mean(f0, f1, lin):
    return _lpips_layer_map(f0, f1, lin).mean(dim=(2, 3))


def _key(net: str, *rest) -> tuple:
    """Cache key of something made from ``net``'s weights: another
    ``FA_LPIPS_WEIGHTS`` is another trunk, for every path alike."""
    return (net, os.environ.get("FA_LPIPS_WEIGHTS"), *rest)


def _read_net(net: str) -> _LpipsNet:
    path = lpips_weights_path(net)
    try:
        try:
            blob = torch.load(path, map_location="cpu", weights_only=True,
                              mmap=True)
        except TypeError:
            blob = torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):
        # torch<2.6 rejects some of the plain-python entries under
        # weights_only; the file is our own package data either way.
        blob = torch.load(path, map_location="cpu")
    if int(blob.get("format_version", 0)) != 1:
        raise RuntimeError(
            f"{path} has format_version {blob.get('format_version')!r}, "
            "expected 1 -- stale package data next to newer sources")
    return _LpipsNet(blob)


@torch.inference_mode(False)  # cached: must stay usable under autograd
def _load_net(net: str, device: torch.device, dtype: torch.dtype) -> _LpipsNet:
    key = _key(net, device, dtype)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            return hit
        model = _read_net(net).to(device=device, dtype=dtype).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _cache[key] = model
        return model


# --------------------------------------------------------------------------- #
# native kernels: csrc/iqa/lpips.cu, csrc/iqa/lpips.cpp
# --------------------------------------------------------------------------- #

# Transform-domain memory of one layer on CUDA; larger images go in strips. Half
# of it costs a 1080p pair 7% more time, twice as much gains nothing.
_CUDA_STRIP_BYTES = 72 << 20

_ALEX = ((64, 3, 11, 11), (192, 64, 5, 5), (384, 192, 3, 3), (256, 384, 3, 3),
         (256, 256, 3, 3))

# F(6x6, 3x3) at 0, +-1, +-2, +-1/2, inf: the data and output transforms the
# kernels hard-code. The weight transform is derived from them, see _wino_weights.
_WINO_B = (
    (1, 0, -5.25, 0, 5.25, 0, -1, 0),
    (0, 1, 1, -4.25, -4.25, 1, 1, 0),
    (0, -1, 1, 4.25, -4.25, -1, 1, 0),
    (0, .5, .25, -2.5, -1.25, 2, 1, 0),
    (0, -.5, .25, 2.5, -1.25, -2, 1, 0),
    (0, 2, 4, -2.5, -5, .5, 1, 0),
    (0, -2, 4, 2.5, -5, -.5, 1, 0),
    (0, -1, 0, 5.25, 0, -5.25, 0, 1))
_WINO_A = (
    (1, 1, 1, 1, 1, 32, 32, 0),
    (0, 1, -1, 2, -2, 16, -16, 0),
    (0, 1, 1, 4, 4, 8, 8, 0),
    (0, 1, -1, 8, -8, 4, -4, 0),
    (0, 1, 1, 16, 16, 2, 2, 0),
    (0, 1, -1, 32, -32, 1, -1, 1))
# CUDA's smaller ones: F(2x2, 3x3) at 0, +-1, inf
_WINO_B4 = ((1, 0, -1, 0), (0, 1, 1, 0), (0, -1, 1, 0), (0, -1, 0, 1))
_WINO_A4 = ((1, 1, 1, 0), (0, 1, -1, 1))
# the CPU's smaller tiles: F(3x3, 3x3) at 0, +-1, 2, inf and F(2x2, 5x5) at 0, +-1, +-2, inf
_WINO_B5 = ((2, -1, -2, 1, 0), (0, -2, -1, 1, 0), (0, 2, -3, 1, 0), (0, -1, 0, 1, 0),
            (0, 2, -1, -2, 1))
_WINO_A5 = ((1, 1, 1, 1, 0), (0, 1, -1, 2, 0), (0, 1, 1, 4, 1))
_WINO_B6 = ((4, 0, -5, 0, 1, 0), (0, -4, -4, 1, 1, 0), (0, 4, -4, -1, 1, 0),
            (0, -2, -1, 2, 1, 0), (0, 2, -1, -2, 1, 0), (0, 4, 0, -5, 0, 1))
_WINO_A6 = ((1, 1, 1, 1, 1, 0), (0, 1, -1, 2, -2, 1))


def _wino_weights(w: torch.Tensor, a, b) -> torch.Tensor:
    """``(O, K, r, r)`` weights as ``(points, K, O)`` in the Winograd domain. The
    1-D weight transform is the ``G`` for which ``sum_p A[i,p] G[p,j] B[p,l] ==
    (l == i + j)``, i.e. exact correlation."""
    r, q = w.shape[-1], len(b)
    m = q + 1 - r
    a = torch.tensor(a, dtype=torch.float64)[:m].clone()
    a[:, q - 1] = 0.0
    a[m - 1, q - 1] = 1.0                                    # the point at infinity
    b = torch.tensor(b, dtype=torch.float64)
    rhs = torch.zeros(m, q, r, dtype=torch.float64)
    for i in range(m):
        for j in range(r):
            rhs[i, i + j, j] = 1.0
    g = torch.linalg.lstsq(torch.einsum("ip,pl->ilp", a, b).reshape(-1, q),
                           rhs.reshape(-1, r)).solution
    g = (g * 92160).round() / 92160                          # 90 x 1024: exactly
    # sums in a fixed order, not einsum's: the result often lies half way between two
    # float32s, and which one it becomes must not depend on the number of threads
    for _ in range(2):
        w = sum(g[:, j].view(-1, 1, 1, 1) * w[..., j] for j in range(r))
    return w.transpose(2, 3).flatten(0, 1)                   # was (p, q, O, K)


def _fft_points(w: torch.Tensor, n: int) -> torch.Tensor:
    """conv2's ``(O, K, 5, 5)`` weights in the ``n x n`` frequency domain, ``(points,
    K, 2 O)`` with real parts first: the point order of lpips.cu."""
    f = torch.fft.fft2(w, s=(n, n)).conj() / (2.0 * n * n)   # 1/n^2 ifft, 1/2 split
    h = n // 2
    uv = ([(u, v) for v in range(1, h) for u in range(n)]
          + [(u, 0) for u in range(1, h)] + [(u, h) for u in range(1, h)]
          + [(0, 0), (0, h), (h, 0), (h, h)])
    idx = torch.tensor(uv)
    c = f.permute(2, 3, 1, 0)[idx[:, 0], idx[:, 1]]          # (points, K, O)
    return torch.cat([c.real, c.imag], dim=2)


def _pack_mma(w: torch.Tensor):
    """``(P, K, O)`` float64 -> ``(packed, scale)``: hi/lo halves in the operand
    order of a 16x8x16 tensor-core product, ``[p][k/16][o/8][lane][4 words]``."""
    p, k, o = w.shape
    scale = 2.0 ** (14 - int(torch.ceil(torch.log2(w.abs().max()))))
    w = w * scale
    hi = w.half()
    lo = (w - hi.double()).half()
    # (p, k16, half of k16, q, 2, o8, group) -> (p, k16, o8, group, q, half, 2)
    parts = [t.reshape(p, k // 16, 2, 4, 2, o // 8, 8).permute(0, 1, 5, 6, 3, 2, 4)
             for t in (hi, lo)]
    return torch.stack(parts, dim=5).contiguous(), scale


@torch.inference_mode(False)
def _cuda_consts(net: str, device: torch.device, fine: bool):
    """The trunk as the CUDA kernels want it, for small tiles or large ones:
    ``(tensors, pointers, scales)``, or None when ``FA_LPIPS_WEIGHTS`` names
    something that is not this AlexNet."""
    key = _key(net, device, "native", fine)
    if key in _cache:
        return _cache[key]
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        n64 = _read_net(net).to(torch.float64)
        if not _is_alex(n64):
            _cache[key] = None
            return None
        packed, tables, scales = [], [], []
        for i in range(5):
            w, b, lin = n64.buf(f"w{i}"), n64.buf(f"b{i}"), n64.buf(f"lin{i}").reshape(-1)
            tab = [b, lin]
            if i == 0:
                w = w * (2.0 / n64.buf("scale"))             # input units x data_range
                rows = w.permute(1, 2, 3, 0).reshape(33, 11, 64)   # tap order: see lpips.cu
                m = torch.zeros(1, 368, 64, dtype=torch.float64)
                m[0, :330] = rows[:, :10].reshape(330, 64)
                m[0, 330:363] = rows[:, 10]
            elif i == 1:
                m = _fft_points(w, 8 if fine else 16)
            else:
                m = _wino_weights(w, *((_WINO_A4, _WINO_B4) if fine else (_WINO_A, _WINO_B)))
            h, s = _pack_mma(m)
            if i == 0:
                tab.append((w.sum(dim=(2, 3)).t() * s).reshape(-1))
            packed.append(h.to(device))
            tables.append(torch.cat(tab).float().to(device))
            scales.append(s)
        tensors = packed + tables
        ptrs = (ctypes.c_void_p * 10)(*[t.data_ptr() for t in tensors])
        _cache[key] = (tensors, ptrs, (ctypes.c_double * 5)(*scales))
        return _cache[key]


# how many more transformed tiles (of conv3, in units of 16 points) small tiles
# may cost before the 52 MiB of weights they save stop paying for them; measured
_CUDA_FINE = 80


def _cuda_fine(n: int, h: int, w: int) -> bool:
    """Small tiles on CUDA? They multiply over twice as much where large ones are
    full, but not in small images, where a large tile is mostly padding."""
    def tiles(t):
        return -(-((h - 15) // 16) // t) * -(-((w - 15) // 16) // t)
    n = min(n, max(1, (1 << 21) // (h * w)))                 # images per pass, see lpips.cu
    return n * (tiles(2) - 4 * tiles(6)) <= _CUDA_FINE


def _cpu_tiles(n: int, h: int, w: int) -> tuple:
    """Outputs per axis of a tile on the CPU: 3 or 6 in conv1, 2 or 4 in conv2, 3 or
    6 in conv3..5. Large tiles multiply less and are less accurate, which shows
    where few positions are averaged. conv2's always pay; from 128x128 on the
    network is then still closer to float64 than direct convolution in float32.
    conv3..5's read 35 MiB more weights per pass, worth about 0.3 GMAC: too much
    for a small image."""
    if h * w < 128 * 128:
        return 3, 2, 3
    if h * w < 256 * 256:
        return 3, 4, 3
    n = min(n, max(1, (1 << 21) // (h * w)))                 # images per pass, see lpips.cpp

    def tiles(t):
        return -(-((h - 15) // 16) // t) * -(-((w - 15) // 16) // t)
    # 192 x 384 + 384 x 256 + 256 x 256 channels, two images
    extra = 2 * 237568 * n * (25 * tiles(3) - 64 * tiles(6))
    return (3, 4, 3) if extra < 300e6 else (6, 4, 6)


@torch.inference_mode(False)
def _cpu_consts(net: str, tiles: tuple):
    """:func:`_cuda_consts` for lpips.cpp: every layer in the Winograd domain, for
    ``tiles[i]`` outputs per axis. Sets of tiles share the layers they agree on."""
    key = _key(net, "native", tiles)
    if key in _cache:
        return _cache[key]
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        n64 = _read_net(net).to(torch.float64)
        if not _is_alex(n64):
            _cache[key] = None
            return None
        packed, tables = [], []
        for i, tile in enumerate(tiles):
            part = _key(net, "native layer", i, tile)
            if part not in _cache:
                w, b, lin = n64.buf(f"w{i}"), n64.buf(f"b{i}"), n64.buf(f"lin{i}").reshape(-1)
                if i == 0:
                    # stride 4: a tap 4 j + phase belongs to channel (colour, phase)
                    w = F.pad(w, (0, 1, 0, 1)).reshape(64, 3, 3, 4, 3, 4)
                    w = w.permute(0, 1, 3, 5, 2, 4).reshape(64, 48, 3, 3)
                m = _wino_weights(w, *{2: (_WINO_A6, _WINO_B6), 3: (_WINO_A5, _WINO_B5)}.get(
                    tile, (_WINO_A, _WINO_B)))
                p, k, o = m.shape
                _cache[part] = (m.reshape(p, k, o // 16, 16).permute(0, 2, 1, 3).float().contiguous(),
                                torch.cat([b, lin]).float())
            packed.append(_cache[part][0])
            tables.append(_cache[part][1])
        tensors = packed + tables
        ptrs = (ctypes.c_void_p * 10)(*[t.data_ptr() for t in tensors])
        _cache[key] = (tensors, ptrs)
        return _cache[key]


def _is_alex(net: _LpipsNet) -> bool:
    return (net.n_layers == 5 and net.strides == [4, 1, 1, 1, 1]
            and net.paddings == [2, 2, 1, 1, 1]
            and [bool(p) for p in net.pool_before] == [False, True, True, False, False]
            and all(tuple(net.buf(f"w{i}").shape) == s for i, s in enumerate(_ALEX))
            and all(bool((net.buf(f"lin{i}") >= 0).all()) for i in range(5)))


def _native(x4, y4, net, L):
    """Per-image LPIPS, ``(N,)`` float32, or None when there is no kernel for
    this device or trunk."""
    if not x4.is_cuda:
        m1, m2, m3 = _cpu_tiles(x4.shape[0], x4.shape[2], x4.shape[3])
        host = _cpu_consts(net, (m1, m2, m3, m3, m3))
        if host is None:
            return None
        x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
        out = torch.empty(n, dtype=torch.float32)
        _iqa_native.call(x4, "lpips", "ppi iiii lll di pp", x4, y4, code, n, c, h, w, *strides, L,
                         100 * m1 + 10 * m2 + m3, ctypes.addressof(host[1]), out)
        return out
    if torch.cuda.get_device_capability(x4.device)[0] < 8:   # mma.m16n8k16
        return None
    fine = _cuda_fine(*x4.shape[::2], x4.shape[3])
    consts = _cuda_consts(net, x4.device, fine)
    if consts is None:
        return None
    x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
    out = torch.empty(n, dtype=torch.float32, device=x4.device)
    _iqa_native.call_ws(x4, "lpips", "ppi iiii lll dil ppp", x4, y4, code, n, c, h, w, *strides,
                        L, fine, _CUDA_STRIP_BYTES, ctypes.addressof(consts[1]),
                        ctypes.addressof(consts[2]), out)
    return out


def lpips(
    x: torch.Tensor,
    y: torch.Tensor,
    *,
    net: str = "alex",
    data_range: Optional[float] = None,
    reduction: str = "mean",
    return_map: bool = False,
    allow_tf32: bool = False,
    dtype: Optional[torch.dtype] = None,
    luma=None,
    crop_border: int = 0,
) -> torch.Tensor:
    """Learned Perceptual Image Patch Similarity (Zhang et al. 2018).

    Lower is better; 0 is identical. Typical values run 0.0-0.7.

    Parameters
    ----------
    x, y
        Same-shape tensors, ``(H,W)`` / ``(C,H,W)`` / ``(N,C,H,W)``, any dtype.
        3-channel RGB is the calibrated case; 1-channel input is replicated to
        three, which is what the field does with grayscale but is not something
        the human judgements behind the weights ever covered.
    net
        Trunk. ``"alex"`` is the only one shipped, and is the variant reported
        in the literature.
    data_range
        Input scale, as everywhere else in this package: 255 for integers, 1.0
        for floats unless given. Inputs are mapped to the ``[-1, 1]`` the trunk
        expects.
    reduction
        ``"mean"`` -> scalar. ``"none"`` -> ``(N,)``.
    return_map
        Return the spatial map, ``(N,1,H,W)``, instead of a number: each
        layer's contribution bilinearly resampled to the input resolution and
        summed. This is the reference implementation's ``spatial=True``.
    allow_tf32
        Let cuDNN use TF32 convolutions. Off by default, unlike the rest of
        PyTorch: TF32's 10-bit mantissa costs ~7e-05 against the float64
        reference, which is the fourth decimal and therefore the one papers
        print. Turn it on only if you have measured that you need the speed.
        Scores without gradients come from the native kernels, which do not
        use TF32 and ignore this.
    luma, crop_border
        As elsewhere. ``crop_border`` is the usual literature convention;
        ``luma`` collapses to one channel and therefore hits the grayscale
        path above, so it is accepted but not recommended for LPIPS.

    Notes
    -----
    Both inputs are differentiable, so this works directly as a perceptual
    loss. The trunk is frozen and registered as buffers, so it neither enters
    the caller's optimiser nor the caller's checkpoint.

    ``allow_tf32`` covers the forward only -- the backward's convolutions run
    under whatever cuDNN setting is live when ``.backward()`` is called, which
    is a deliberate asymmetry: the *reported number* is what has to survive to
    four decimals, and a loss gradient does not.

    >>> import frame_analytics as fa
    >>> fa.lpips(a, b, data_range=255.0)
    """
    if reduction not in ("mean", "none"):
        raise ValueError(f"reduction must be 'mean' or 'none', got {reduction!r}")

    x4, y4, L, mode = _prep(x, y, luma, crop_border, data_range)
    wdt = _work_dtype(x4, dtype)
    if wdt not in (torch.float32, torch.float64):
        raise ValueError(f"LPIPS needs a floating compute dtype, got {wdt}")

    if mode is not None:
        x4 = rgb_to_luma(x4, mode, data_range=L, dtype=wdt)
        y4 = rgb_to_luma(y4, mode, data_range=L, dtype=wdt)

    c = x4.shape[1]
    if c == 1:
        x4 = x4.expand(-1, 3, -1, -1)
        y4 = y4.expand(-1, 3, -1, -1)
    elif c != 3:
        raise ValueError(f"LPIPS needs 1- or 3-channel input, got {c} channels")

    h, w = x4.shape[-2], x4.shape[-1]
    if h < 32 or w < 32:
        raise ValueError(
            f"LPIPS needs at least 32x32 after cropping, got {h}x{w}: the "
            "trunk's stride-4 conv and two max-pools leave nothing behind")

    # 0, inf and nan as data_range are the PyTorch path's to reject or to spread
    if not return_map and 0 < abs(L) < math.inf and _iqa_native.usable(x4, y4, wdt):
        try:
            per_image = _native(x4, y4, net, L)
            if per_image is not None:
                return per_image if reduction == "none" else per_image.mean()
        except _iqa_native.Declined as exc:
            _iqa_native.warn_once("LPIPS", exc)

    net_mod = _load_net(net, x4.device, wdt)

    # Both images go through the trunk as one 2N batch when they need the same
    # treatment from autograd: half the convolution launches (and the bias /
    # ReLU / pool kernels around them), which at 256x256 is 1.6x on the whole
    # metric and still a few percent at 1080p, with the very same per-image
    # arithmetic -- the results are bit-identical. Not when exactly one side
    # wants a gradient (LPIPS as a loss against a fixed target): a batched
    # trunk would then compute input gradients for the target's half too.
    grad_on = torch.is_grad_enabled()
    batched = (x4.requires_grad and grad_on) == (y4.requires_grad and grad_on)

    with _no_tf32(active=x4.is_cuda and not allow_tf32 and wdt == torch.float32):
        # [0, L] -> [-1, 1]. Written as one affine map so a float input with
        # data_range=1.0 reduces to the reference's exact `2 * x - 1`.
        if batched:
            n = x4.shape[0]
            both = torch.cat([x4, y4]).to(wdt) * (2.0 / L) - 1.0
            feats = net_mod.features(both)
            f0 = [t[:n] for t in feats]
            f1 = [t[n:] for t in feats]
            del both, feats
        else:
            f0 = net_mod.features(x4.to(wdt) * (2.0 / L) - 1.0)
            f1 = net_mod.features(y4.to(wdt) * (2.0 / L) - 1.0)

        # Keyed per layer, not per function: the five taps have five different
        # channel counts, so one shared compiled callable would need five
        # specialisations and blow through Dynamo's default cache_size_limit of
        # 8 as soon as a second dtype or resolution showed up -- at which point
        # it gives up and runs eager for the rest of the process.
        if return_map:
            maps = [
                F.interpolate(
                    _maybe_compile(_lpips_layer_map, f"lpips_map{i}")(
                        f0[i], f1[i], net_mod.buf(f"lin{i}")),
                    size=(h, w), mode="bilinear", align_corners=False)
                for i in range(net_mod.n_layers)
            ]
            acc = maps[0]
            for m in maps[1:]:
                acc.add_(m)
            return acc

        per_layer = [
            _maybe_compile(_lpips_layer_mean, f"lpips_mean{i}")(
                f0[i], f1[i], net_mod.buf(f"lin{i}"))
            for i in range(net_mod.n_layers)
        ]
    total = per_layer[0]
    for v in per_layer[1:]:
        total = total + v
    per_image = total.squeeze(1)              # (N,1) -> (N,)
    return per_image if reduction == "none" else per_image.mean()
