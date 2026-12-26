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
transforms, in strips so that memory stays bounded for any image and batch.

* CUDA (Ampere and later): FP16 tensor-core products of operands split into a
  high and a low half, which together carry float32's precision -- not the
  10-bit mantissa ``allow_tf32`` is about. conv1 direct, conv2 as 16x16 FFTs,
  conv3..5 as Winograd F(6x6, 3x3).
* CPU: Winograd throughout, with smaller tiles for small images. Channels that
  are zero all over a group of tiles are skipped, so the time depends a little
  on the content.

Both keep the trunk in the transform domain, built on first use: 70 MiB of GPU
memory, or 62 MiB of RAM (27 MiB while only small images are scored). The CPU
kernel also keeps up to 80 MiB of activation buffers between calls.

Gradients, float64, ``return_map=True``, other trunks via ``FA_LPIPS_WEIGHTS``
and older GPUs use the PyTorch path below.
"""

from __future__ import annotations

import ctypes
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


@torch.inference_mode(False)  # cached: must stay usable under autograd
def _load_net(net: str, device: torch.device, dtype: torch.dtype) -> _LpipsNet:
    key = (net, device, dtype)
    hit = _cache.get(key)
    if hit is not None:
        return hit
    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            return hit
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
        model = _LpipsNet(blob).to(device=device, dtype=dtype).eval()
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
# F(3x3, 3x3) at 0, +-1, 2, inf
_WINO_B5 = ((2, -1, -2, 1, 0), (0, -2, -1, 1, 0), (0, 2, -3, 1, 0), (0, -1, 0, 1, 0),
            (0, 2, -1, -2, 1))
_WINO_A5 = ((1, 1, 1, 1, 0), (0, 1, -1, 2, 0), (0, 1, 1, 4, 1))


def _wino_weights(w: torch.Tensor, a=_WINO_A, b=_WINO_B) -> torch.Tensor:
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
    return torch.einsum("pi,qj,okij->pqko", g, g, w).reshape(q * q, w.shape[1], w.shape[0])


def _fft_points(w: torch.Tensor) -> torch.Tensor:
    """conv2's ``(O, K, 5, 5)`` weights in the 16x16 frequency domain, ``(130, K,
    2 O)`` with real parts first: the point order of lpips.cu."""
    f = torch.fft.fft2(w, s=(16, 16)).conj() / 512.0        # 1/256 ifft, 1/2 split
    uv = ([(u, v) for v in range(1, 8) for u in range(16)]
          + [(u, 0) for u in range(1, 8)] + [(u, 8) for u in range(1, 8)]
          + [(0, 0), (0, 8), (8, 0), (8, 8)])
    idx = torch.tensor(uv)
    c = f.permute(2, 3, 1, 0)[idx[:, 0], idx[:, 1]]          # (130, K, O)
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
def _cuda_consts(net: str, device: torch.device):
    """The trunk as the CUDA kernels want it: ``(tensors, pointers, scales)``,
    or None when ``FA_LPIPS_WEIGHTS`` names something that is not this AlexNet."""
    key = (net, device, "native")
    if key in _cache:
        return _cache[key]
    n64 = _net64(net)
    with _cache_lock:
        if key in _cache:
            return _cache[key]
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
                m = _fft_points(w)
            else:
                m = _wino_weights(w)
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


def _cpu_tile(n: int, h: int, w: int) -> int:
    """Outputs per axis of a conv3..5 tile on the CPU, 3 or 6. The larger tile
    multiplies less but reads 35 MiB more weights per pass, worth about 0.35
    GMAC: too much for a small image on its own."""
    def cells(v):
        return (((v - 7) // 4 - 2) // 2 - 1) // 2 + 1

    def points(m):
        return (25 if m == 3 else 64) * -(-cells(h) // m) * -(-cells(w) // m)
    n = min(n, max(1, (1 << 21) // (h * w)))                 # images per pass, see lpips.cpp
    return 3 if n * (points(3) - points(6)) < 700 else 6


@torch.inference_mode(False)
def _cpu_consts(net: str, tile: int):
    """:func:`_cuda_consts` for lpips.cpp: every layer in the Winograd domain,
    conv3..5 for ``tile`` outputs per axis."""
    key = (net, "native", tile)
    if key in _cache:
        return _cache[key]
    n64 = _net64(net)
    other = _cache.get((net, "native", 9 - tile))
    with _cache_lock:
        if key in _cache:
            return _cache[key]
        if not _is_alex(n64):
            _cache[key] = None
            return None
        packed, tables = [], []
        for i in range(5):
            if other is not None and i < 2:                  # the same for both
                packed.append(other[0][i])
                tables.append(other[0][5 + i])
                continue
            w, b, lin = n64.buf(f"w{i}"), n64.buf(f"b{i}"), n64.buf(f"lin{i}").reshape(-1)
            if i == 0:
                # stride 4: a tap 4 j + phase belongs to channel (colour, phase)
                w = F.pad(w, (0, 1, 0, 1)).reshape(64, 3, 3, 4, 3, 4)
                w = w.permute(0, 1, 3, 5, 2, 4).reshape(64, 48, 3, 3)
            m = _wino_weights(w, _WINO_A5, _WINO_B5) if i > 1 and tile == 3 else _wino_weights(w)
            p, k, o = m.shape
            packed.append(m.reshape(p, k, o // 16, 16).permute(0, 2, 1, 3).float().contiguous())
            tables.append(torch.cat([b, lin]).float())
        tensors = packed + tables
        ptrs = (ctypes.c_void_p * 10)(*[t.data_ptr() for t in tensors])
        _cache[key] = (tensors, ptrs)
        return _cache[key]


def _net64(net: str) -> _LpipsNet:
    """The float64 trunk the kernels' weights are derived from; not cached on
    their account."""
    dev = torch.device("cpu")
    key = (net, dev, torch.float64)
    kept = key in _cache
    model = _load_net(net, dev, torch.float64)
    if not kept:
        _cache.pop(key, None)
    return model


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
        tile = _cpu_tile(x4.shape[0], x4.shape[2], x4.shape[3])
        host = _cpu_consts(net, tile)
        if host is None:
            return None
        x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
        out = torch.empty(n, dtype=torch.float32)
        _iqa_native.call(x4, "lpips", "ppi iiii lll di pp", x4, y4, code, n, c, h, w, *strides, L,
                         tile, ctypes.addressof(host[1]), out)
        return out
    if torch.cuda.get_device_capability(x4.device)[0] < 8:   # mma.m16n8k16
        return None
    consts = _cuda_consts(net, x4.device)
    if consts is None:
        return None
    x4, y4, code, (n, c, h, w), strides = _iqa_native.pair(x4, y4)
    out = torch.empty(n, dtype=torch.float32, device=x4.device)
    _iqa_native.call_ws(x4, "lpips", "ppi iiii lll dl ppp", x4, y4, code, n, c, h, w, *strides,
                        L, _CUDA_STRIP_BYTES, ctypes.addressof(consts[1]),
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

    if not return_map and _iqa_native.usable(x4, y4, wdt):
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
