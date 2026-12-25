"""VapourSynth bindings -- the ``vmaf.Metric`` API, backed by these kernels.

    >>> import vapoursynth as vs
    >>> from frame_analytics import vapoursynth as fa_vs
    >>> dist = fa_vs.Metric(ref, dist, [0, 2, 3])     # psnr, ssim, ms_ssim
    >>> dist.set_output()

The signature, the feature numbering and the frame-property names follow
`VapourSynth-VMAF <https://github.com/HomeOfVapourSynthEvolution/VapourSynth-VMAF>`_
so a script written against that plugin keeps working:

====  =============  ==============================================
id    feature        frame properties
====  =============  ==============================================
0     psnr           ``psnr_y``, ``psnr_cb``, ``psnr_cr``
1     psnr_hvs       ``psnr_hvs``
2     ssim           ``float_ssim``
3     ms_ssim        ``float_ms_ssim``
4     ciede2000      ``ciede2000``      *(RGB clips only)*
5     gmsd           ``gmsd``
6     gms            ``gms``
7     mse            ``mse_y``, ``mse_cb``, ``mse_cr``
8     l1             ``l1_y``, ``l1_cb``, ``l1_cr``
9     charbonnier    ``charbonnier_y``, ...
10    huber          ``huber_y``, ...
11    lpips          ``lpips``          *(RGB clips only)*
12    ssimulacra2    ``ssimulacra2``    *(RGB clips only)*
13    adm_like       ``adm_like``
14    psnr_hvs_m     ``psnr_hvs_m``
15    ms_gmsd        ``ms_gmsd``
16    vifp           ``vifp``
17    iw_ssim        ``iw_ssim``
18    dss            ``dss``
19    nlpd           ``nlpd``
20    fsim           ``fsim``
21    srsim          ``srsim``
22    vsi            ``vsi``
23    mdsi           ``mdsi``
24    haarpsi        ``haarpsi``
25    flip           ``flip``           *(RGB clips only)*
26    scielab        ``scielab``        *(RGB clips only)*
27    vmaf           ``vmaf`` + features *(GRAY/YUV, temporal)*
28    cambi          ``cambi`` (+ ``cambi_source``, ``cambi_full_reference``)
29    xpsnr          ``xpsnr_y``, ``xpsnr_u``, ``xpsnr_v``
30    butteraugli    ``butteraugli``, ``butteraugli_3norm`` *(RGB clips only)*
31    cvvdp          ``cvvdp``          *(RGB clips only)*
====  =============  ==============================================

Ids 0–4 follow libvmaf's own numbering; everything from 5 up is an
extension (ids 5–12 predate this release, 13–26 are new here), and every
feature can also be named as a string --
``Metric(ref, dist, ["psnr", "ssim"])`` -- which is the readable form.

Feature 27 is libvmaf's float VMAF (``vmaf_float_v0.6.1`` unless
``options={"vmaf": {"model": ...}}`` says otherwise), scored on the luma
plane, with libvmaf's own feature names as extra properties: ``vmaf``,
``adm2``, ``motion2``, ``vif_scale0`` .. ``vif_scale3``. It is temporal --
``motion2`` needs the previous and next reference frames, which the filter
requests itself -- so frame *n* gets the score the whole clip would give it.

Differences from the plugin, all of them widenings:

* **Formats.**  GRAY, YUV and RGB; 8-16 bit integer and 32-bit float.  The
  plugin is YUV-integer only.
* **Planes.**  The per-plane metrics run on each plane at its own resolution,
  as libvmaf does.  The single-value metrics (SSIM, MS-SSIM, GMSD, GMS) run on
  the luma plane of a GRAY/YUV clip -- again matching libvmaf, whose
  ``float_ssim`` is luma-only -- and on all three channels of an RGB clip.
* **LPIPS, SSIMULACRA 2, Butteraugli and cvvdp** need real RGB, so they reject YUV input rather
  than guess a matrix.  Convert first::

      rgb = clip.resize.Bicubic(format=vs.RGBS, matrix_in_s="709")

  SSIMULACRA 2 additionally wants **sRGB-encoded** values, which is what a
  normal ``matrix_in_s`` conversion of normal video gives you.  So does
  Butteraugli, and cvvdp for an SDR display.
* **cvvdp scores each frame as a still image** here, for the display named in
  ``options={"cvvdp": {"display": "standard_fhd"}}``.  Its video mode gives one
  number per clip, not per frame: that is :class:`frame_analytics.CVVDP`.
* **Logging** is available on ``Metric`` itself (the plugin only logs from
  ``vmaf.VMAF``), in the same four formats.

The work happens on the GPU when there is one; ``accelerator="cpu"`` forces
otherwise, and ``accelerator="gpu"`` refuses to run at all without one, which
is what you want in a script whose timings assume a card.  ``device=`` takes a
torch device for the cases a word cannot express (``"cuda:1"``, ``"mps"``) and
wins over ``accelerator`` when both are given.  Frames are converted through
the buffer protocol, so a plane costs one host->device copy and nothing else.

Threads
-------
VapourSynth calls the selector from ``core.num_threads`` workers at once, which
is free parallelism on CUDA -- the copies and launches from different threads
overlap.  On ``accelerator="cpu"`` it collides with torch's own intra-op pool:
24 workers each asking for 24 threads is 576 threads fighting over 24 cores.
Either ``torch.set_num_threads(1)`` and let VapourSynth do the parallelism, or
``core.num_threads = 2`` and let torch do it; the first is usually faster for
frame-sized work.
"""

from __future__ import annotations

import atexit
import json
import math
import re
import threading
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

try:
    import vapoursynth as vs
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "frame_analytics.vapoursynth needs the VapourSynth Python module "
        "(pip install vapoursynth, plus the VapourSynth runtime on Linux)"
    ) from exc

from . import functional as _F
from .perceptual import lpips as _lpips
from .ssimulacra2 import ssimulacra2 as _ssimulacra2
from .adm import adm_like as _adm_like
from .psnrhvs import psnr_hvs as _psnr_hvs, psnr_hvs_m as _psnr_hvs_m
from .ciede2000 import ciede2000 as _ciede2000
from .ms_gmsd import ms_gmsd as _ms_gmsd
from .vifp import vifp as _vifp
from .iwssim import iw_ssim as _iw_ssim
from .dss import dss as _dss
from .nlpd import nlpd as _nlpd
from .fsim import fsim as _fsim
from .srsim import srsim as _srsim
from .vsi import vsi as _vsi
from .mdsi import mdsi as _mdsi
from .haarpsi import haarpsi as _haarpsi
from .flip import flip as _flip
from .butteraugli import _max_and_3norm as _butteraugli_both
from .cvvdp import cvvdp as _cvvdp
from .scielab import scielab as _scielab


def _crop_apply(x, y, crop_border):
    if crop_border:
        b = int(crop_border)
        x = _F._crop_border(x, b)
        y = _F._crop_border(y, b)
    return x, y


def _adm_like_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):
    x, y = _crop_apply(x, y, crop_border)
    return _adm_like(x, y, data_range=data_range, dtype=dtype, **options)


def _psnr_hvs_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):  # noqa: ARG001
    x, y = _crop_apply(x, y, crop_border)
    return _psnr_hvs(x, y, data_range=data_range, **options)


def _psnr_hvs_m_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):  # noqa: ARG001
    x, y = _crop_apply(x, y, crop_border)
    return _psnr_hvs_m(x, y, data_range=data_range, **options)


def _ciede2000_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):
    x, y = _crop_apply(x, y, crop_border)
    return _ciede2000(x, y, data_range=data_range, dtype=dtype, **options)


def _flip_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):
    x, y = _crop_apply(x, y, crop_border)
    return _flip(x, y, data_range=data_range, dtype=dtype, **options)


def _scielab_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):
    x, y = _crop_apply(x, y, crop_border)
    return _scielab(x, y, data_range=data_range, dtype=dtype, **options)


#: Frame properties written by feature 30: libjxl's max-norm and 3-norm.
_BUTTERAUGLI_PROPS = ("butteraugli", "butteraugli_3norm")


def _butteraugli_vs(x, y, dtype=None, data_range=None, crop_border=0, **options):
    """``{prop: value}``; both norms come off the same difference map."""
    bad = {"pnorm", "return_map", "reduction"} & set(options)
    if bad:
        raise ValueError(f"butteraugli always reports its max-norm and 3-norm; "
                         f"option(s) {sorted(bad)} do not apply")
    return dict(zip(_BUTTERAUGLI_PROPS, _butteraugli_both(
        x, y, data_range=data_range, dtype=dtype, crop_border=crop_border, **options)))


# --- VMAF (feature 27) --------------------------------------------------- #
from .vmaf import _score_with_neighbours as _vmaf_neighbours  # noqa: E402

#: Frame properties written by feature 27, libvmaf's names.
_VMAF_PROPS = ("vmaf", "adm2", "motion2", "vif_scale0", "vif_scale1",
               "vif_scale2", "vif_scale3")


def _vmaf_vs(x, y, prev, nxt, dtype=None, data_range=None, crop_border=0,
             bit_depth=None, **options):  # noqa: ARG001
    """``{prop: value}`` for one frame; ``prev``/``nxt`` are the neighbouring
    reference planes (``None`` at the clip's ends)."""
    if crop_border:
        b = int(crop_border)
        x, y = _F._crop_border(x, b), _F._crop_border(y, b)
        prev = None if prev is None else _F._crop_border(prev, b)
        nxt = None if nxt is None else _F._crop_border(nxt, b)
    out = _vmaf_neighbours(x, y, prev, nxt, bit_depth=bit_depth,
                           data_range=None if bit_depth else data_range, **options)
    return {k: float(out[k]) for k in _VMAF_PROPS}
# --- end VMAF ------------------------------------------------------------ #

__all__ = [
    "ACCELERATORS",
    "Metric",
    "PSNR",
    "SSIM",
    "MSSSIM",
    "GMSD",
    "GMS",
    "MSE",
    "L1",
    "Charbonnier",
    "Huber",
    "LPIPS",
    "SSIMULACRA2",
    "ADM_LIKE",
    "PSNR_HVS",
    "PSNR_HVS_M",
    "CIEDE2000",
    "MS_GMSD",
    "VIFP",
    "IWSSIM",
    "DSS",
    "NLPD",
    "FSIM",
    "SRSIM",
    "VSI",
    "MDSI",
    "HAARPSI",
    "FLIP",
    "SCIELAB",
    "VMAF",
    "BUTTERAUGLI",
    "CVVDP",
    "available_features",
    "resolve_device",
    "pooled_scores",
]

core = vs.core

# ``np.asarray`` on a frame's memoryview gives a read-only array, and
# ``torch.from_numpy`` warns about exactly that on every call.  We never write
# through the tensor -- the copy to the compute device, or the dtype cast, is
# what materialises it -- so the warning carries no information here.  Scoped to
# this module by name so nobody else's from_numpy goes quiet.
warnings.filterwarnings(
    "ignore",
    message="The given NumPy array is not writable",
    category=UserWarning,
    module=re.escape(__name__),
)


# --------------------------------------------------------------------------- #
# feature table
# --------------------------------------------------------------------------- #

class _Feature:
    """One entry of the ``feature`` argument.

    ``kind`` decides what gets fed to ``fn``:

    ``per_plane``
        every plane on its own, at its own resolution; the property name gets
        a plane suffix.
    ``image``
        luma of a GRAY/YUV clip, all three channels of an RGB clip.
    ``rgb``
        all three channels, RGB clips only.

    A tuple ``prop`` means ``fn`` returns a ``{property: value}`` dict.
    """

    __slots__ = ("id", "name", "kind", "prop", "fn", "data_range", "backend_hint")

    def __init__(self, id_, name, kind, prop, fn, data_range=True, backend_hint=False):
        self.id = id_
        self.name = name
        self.kind = kind
        self.prop = prop
        self.fn = fn
        self.data_range = data_range      # does fn take data_range=?
        self.backend_hint = backend_hint  # does fn take backend_hint=?


_FEATURE_LIST = (
    _Feature(0, "psnr", "per_plane", "psnr", _F.psnr),
    _Feature(1, "psnr_hvs", "image", "psnr_hvs", _psnr_hvs_vs),
    _Feature(2, "ssim", "image", "float_ssim", _F.ssim, backend_hint=True),
    _Feature(3, "ms_ssim", "image", "float_ms_ssim", _F.ms_ssim, backend_hint=True),
    _Feature(4, "ciede2000", "rgb", "ciede2000", _ciede2000_vs),
    _Feature(5, "gmsd", "image", "gmsd", _F.gmsd, backend_hint=True),
    _Feature(6, "gms", "image", "gms", _F.gms, backend_hint=True),
    _Feature(7, "mse", "per_plane", "mse", _F.mse, data_range=False),
    _Feature(8, "l1", "per_plane", "l1", _F.l1, data_range=False, backend_hint=True),
    _Feature(9, "charbonnier", "per_plane", "charbonnier", _F.charbonnier,
             data_range=False, backend_hint=True),
    _Feature(10, "huber", "per_plane", "huber", _F.huber,
             data_range=False, backend_hint=True),
    _Feature(11, "lpips", "rgb", "lpips", _lpips),
    _Feature(12, "ssimulacra2", "rgb", "ssimulacra2", _ssimulacra2),
    _Feature(13, "adm_like", "image", "adm_like", _adm_like_vs),
    _Feature(14, "psnr_hvs_m", "image", "psnr_hvs_m", _psnr_hvs_m_vs),
    _Feature(15, "ms_gmsd", "image", "ms_gmsd", _ms_gmsd),
    _Feature(16, "vifp", "image", "vifp", _vifp),
    _Feature(17, "iw_ssim", "image", "iw_ssim", _iw_ssim),
    _Feature(18, "dss", "image", "dss", _dss),
    _Feature(19, "nlpd", "image", "nlpd", _nlpd),
    _Feature(20, "fsim", "image", "fsim", _fsim),
    _Feature(21, "srsim", "image", "srsim", _srsim),
    _Feature(22, "vsi", "image", "vsi", _vsi),
    _Feature(23, "mdsi", "image", "mdsi", _mdsi),
    _Feature(24, "haarpsi", "image", "haarpsi", _haarpsi),
    _Feature(25, "flip", "rgb", "flip", _flip_vs),
    _Feature(26, "scielab", "rgb", "scielab", _scielab_vs),
)

# --- VMAF (feature 27) --------------------------------------------------- #
# kind "temporal": fed the luma plane plus the neighbouring reference frames,
# returns a dict of properties (see _Runner.scores / Metric).
_FEATURE_LIST = _FEATURE_LIST + (
    _Feature(27, "vmaf", "temporal", _VMAF_PROPS, _vmaf_vs),
)
# --- end VMAF ------------------------------------------------------------ #

# 28 and 29 are added by the video-coding section at the end of the module.
_FEATURE_LIST = _FEATURE_LIST + (
    _Feature(30, "butteraugli", "rgb", _BUTTERAUGLI_PROPS, _butteraugli_vs),
    _Feature(31, "cvvdp", "rgb", "cvvdp", _cvvdp),
)

_BY_NAME = {f.name: f for f in _FEATURE_LIST}
_BY_ID = {f.id: f for f in _FEATURE_LIST}

# Formerly libvmaf-only ids; both are implemented now, so this stays empty
# as a compatibility hook for the error message in _resolve_features.
_LIBVMAF_ONLY: dict = {}

_SUFFIX = {
    vs.GRAY: ("_y",),
    vs.YUV: ("_y", "_cb", "_cr"),
    vs.RGB: ("_r", "_g", "_b"),
}


def available_features() -> Dict[str, int]:
    """``{feature name: id}`` for everything this module can compute."""
    return {f.name: f.id for f in _FEATURE_LIST}


def _resolve_features(feature) -> List[_Feature]:
    if feature is None:
        raise ValueError(
            "feature is required; pass an id or a name, e.g. 0 / \"psnr\" / "
            f"[0, 2, 3]. Available: {sorted(_BY_NAME)}"
        )
    # np.integer alongside int: a numpy scalar is not a Python int, and one
    # arriving on its own would otherwise be rejected while the same value
    # inside a list is accepted.
    if isinstance(feature, (str, int, np.integer)) and not isinstance(feature, bool):
        feature = [feature]
    if not isinstance(feature, Iterable):
        raise TypeError(f"feature must be an int, a str or a sequence of them, "
                        f"got {type(feature).__name__}")

    out: List[_Feature] = []
    for item in feature:
        if isinstance(item, str):
            key = item.strip().lower().replace("-", "_")
            if key not in _BY_NAME:
                raise ValueError(f"unknown feature {item!r}; "
                                 f"expected one of {sorted(_BY_NAME)}")
            f = _BY_NAME[key]
        elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            i = int(item)
            if i in _LIBVMAF_ONLY:
                raise ValueError(
                    f"feature {i} ({_LIBVMAF_ONLY[i]}) is a libvmaf feature with "
                    "no frame_analytics implementation; use vmaf.Metric for it"
                )
            if i not in _BY_ID:
                raise ValueError(f"unknown feature id {i}; expected one of "
                                 f"{sorted(_BY_ID)} (see available_features())")
            f = _BY_ID[i]
        else:
            raise TypeError(f"feature entries must be int or str, got "
                            f"{type(item).__name__}")
        if f not in out:
            out.append(f)
    if not out:
        raise ValueError("feature is empty; nothing to compute")
    return out


# --------------------------------------------------------------------------- #
# frame -> tensor
# --------------------------------------------------------------------------- #

def _plane_to_tensor(frame, plane: int, device: torch.device) -> torch.Tensor:
    """One plane of a VS frame as a ``(1, 1, H, W)`` tensor on ``device``.

    8-bit stays ``uint8`` all the way into the kernel -- that is the path the
    native backends are fastest on.  10/12/16-bit arrives as ``uint16``, which
    torch can hold but barely operate on, so it becomes float32 on the far side
    of the copy (on the GPU, where the widening is free).
    """
    arr = np.asarray(frame[plane])
    if arr.dtype == np.uint16 and getattr(torch, "uint16", None) is None:
        arr = arr.astype(np.float32)          # torch < 2.3 has no uint16 dtype
    t = torch.from_numpy(arr)
    if not t.is_contiguous():                 # padded stride
        t = t.contiguous()
    t = t.to(device)
    if t.dtype == getattr(torch, "uint16", None):
        t = t.to(torch.float32)
    return t.unsqueeze_(0).unsqueeze_(0)


class _Staging:
    """Per-thread pinned host buffers for the host->device frame copies.

    A pageable ``tensor.to("cuda")`` makes the driver stage the bytes through
    its own pinned bounce buffer and blocks the calling thread until the copy
    is done. Copying the plane into a reused pinned buffer instead lets the
    upload run as a real asynchronous DMA, queued behind the previous frame's
    kernels, and keeps the 3 planes of an RGB frame in one transfer.

    Buffers are per thread (VapourSynth calls the selector from several
    workers at once) and per ``(shape, dtype)``. Each one remembers the CUDA
    event recorded after its last upload, and the next writer waits on it --
    normally long since complete, because every frame ends with a sync when
    its scores are read back.
    """

    def __init__(self):
        self._tls = threading.local()

    def upload(self, arrays, device: torch.device) -> torch.Tensor:
        """``arrays`` (same shape and dtype) -> one ``(len, H, W)`` device tensor."""
        a0 = arrays[0]
        key = (len(arrays),) + a0.shape + (a0.dtype.str,)
        bufs = getattr(self._tls, "bufs", None)
        if bufs is None:
            bufs = self._tls.bufs = {}
        hit = bufs.get(key)
        if hit is None:
            host = torch.from_numpy(np.empty((len(arrays),) + a0.shape, a0.dtype))
            hit = [host.pin_memory(), None]
            bufs[key] = hit
        host, event = hit
        if event is not None:
            event.synchronize()
        for i, arr in enumerate(arrays):
            # torch's copy releases the GIL (numpy's does not), so the other
            # VapourSynth workers keep running; strided (padded) rows are fine
            host[i].copy_(torch.from_numpy(arr))
        dev = host.to(device, non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(device))
        hit[1] = ev
        return dev


_STAGING = _Staging()


def _planes_to_device(frame, planes: Sequence[int], device: torch.device):
    """``(planes, whole)``: planes of one VS frame as ``(1, 1, H, W)`` tensors
    on ``device``, and ``(1, C, H, W)`` of all of them when that is free.

    CUDA: through :class:`_Staging`; planes of one shape (all of an RGB or
    4:4:4 frame) share one upload, come back as views of it, and ``whole``
    is that upload. Elsewhere, or for uint16 on a torch without a uint16
    dtype: :func:`_plane_to_tensor` per plane, and ``whole`` is None.
    """
    if device.type != "cuda":
        return [_plane_to_tensor(frame, p, device) for p in planes], None
    arrs = [np.asarray(frame[p]) for p in planes]
    u16 = getattr(torch, "uint16", None)
    if arrs[0].dtype == np.uint16 and u16 is None:
        return [_plane_to_tensor(frame, p, device) for p in planes], None
    out: List[Optional[torch.Tensor]] = [None] * len(planes)
    groups: Dict[tuple, List[int]] = {}
    for i, a in enumerate(arrs):
        groups.setdefault(a.shape, []).append(i)
    whole = None
    for idx in groups.values():
        dev = _STAGING.upload([arrs[i] for i in idx], device)
        if dev.dtype == u16:
            dev = dev.to(torch.float32)
        for j, i in enumerate(idx):
            out[i] = dev[j:j + 1].unsqueeze(0)
        if len(idx) == len(planes):
            whole = dev.unsqueeze(0)
    return out, whole


def _data_range(fmt) -> float:
    if fmt.sample_type == vs.FLOAT:
        return 1.0
    return float((1 << fmt.bits_per_sample) - 1)


# --------------------------------------------------------------------------- #
# the scorer
# --------------------------------------------------------------------------- #

def _to_floats(vals: Sequence[Any]) -> List[float]:
    """Scores -> Python floats with one device->host transfer, not one each.

    ``float()`` of a CUDA scalar synchronises the stream; per feature and per
    plane that was a full pipeline drain each. Every value is widened to
    float64 first, which is exact, so the floats are the ones ``float(v)``
    would give.
    """
    idx = [i for i, v in enumerate(vals) if isinstance(v, torch.Tensor)]
    out = [float(v) if not isinstance(v, torch.Tensor) else 0.0 for v in vals]
    by_dev: Dict[torch.device, List[int]] = {}
    for i in idx:
        by_dev.setdefault(vals[i].device, []).append(i)
    for dev, ii in by_dev.items():
        flat = torch.stack([vals[i].detach().reshape(()).to(torch.float64) for i in ii])
        for i, v in zip(ii, flat.tolist()):
            out[i] = v
    return out


class _Runner:
    """Everything about a ``Metric`` call that does not change per frame."""

    def __init__(self, feats, fmt, device, dtype, data_range, crop_border,
                 backend_hint, options):
        self.feats = feats
        self.device = device
        self.n_planes = fmt.num_planes
        self.suffix = _SUFFIX[fmt.color_family]
        self.is_rgb = fmt.color_family == vs.RGB
        self.data_range = float(data_range) if data_range is not None else _data_range(fmt)

        base = {"dtype": dtype, "crop_border": int(crop_border)}
        self.kwargs = {}
        for f in feats:
            kw = dict(base)
            if f.data_range:
                kw["data_range"] = self.data_range
            if f.backend_hint:
                kw["backend_hint"] = backend_hint
            # --- VMAF: libvmaf reads integer clips as code values ---
            if f.kind == "temporal":
                kw["bit_depth"] = (fmt.bits_per_sample
                                   if fmt.sample_type == vs.INTEGER else None)
            # --- end VMAF ---
            kw.update((options or {}).get(f.name, {}))
            self.kwargs[f.name] = kw

    @property
    def prop_names(self) -> List[str]:
        names = []
        for f in self.feats:
            if f.kind == "per_plane":
                names.extend(f.prop + s for s in self.suffix[:self.n_planes])
            elif isinstance(f.prop, tuple):     # VMAF, Butteraugli: several
                names.extend(f.prop)
            else:
                names.append(f.prop)
        return names

    @property
    def temporal(self) -> bool:
        """Whether a feature needs the neighbouring reference frames (VMAF)."""
        return any(f.kind == "temporal" for f in self.feats)

    def scores(self, fref, fdist, fprev=None, fnext=None) -> Dict[str, float]:
        # Upload only the planes some feature reads: every plane for a
        # per-plane metric or an RGB image, else luma alone.
        if self.is_rgb or any(f.kind == "per_plane" for f in self.feats):
            need = list(range(self.n_planes))
        else:
            need = [0]
        with torch.inference_mode():
            xs, xw = _planes_to_device(fref, need, self.device)
            ys, yw = _planes_to_device(fdist, need, self.device)
            planes = dict(zip(need, zip(xs, ys)))
            image = None
            names: List[str] = []
            vals: list = []
            for f in self.feats:
                kw = self.kwargs[f.name]
                if f.kind == "per_plane":
                    for p in range(self.n_planes):
                        x, y = planes[p]
                        names.append(f.prop + self.suffix[p])
                        vals.append(f.fn(x, y, **kw))
                elif f.kind == "temporal":      # VMAF: luma + neighbours
                    x, y = planes[0]
                    prev = (None if fprev is None
                            else _plane_to_tensor(fprev, 0, self.device))
                    nxt = (None if fnext is None
                           else _plane_to_tensor(fnext, 0, self.device))
                    for k, v in f.fn(x, y, prev, nxt, **kw).items():
                        names.append(k)
                        vals.append(v)
                else:
                    if image is None:
                        if self.is_rgb:
                            image = (xw if xw is not None else torch.cat(xs, 1),
                                     yw if yw is not None else torch.cat(ys, 1))
                        else:
                            image = planes[0]
                    got = f.fn(image[0], image[1], **kw)
                    if not isinstance(f.prop, tuple):
                        got = {f.prop: got}
                    names.extend(got)
                    vals.extend(got.values())
            return dict(zip(names, _to_floats(vals)))


# --------------------------------------------------------------------------- #
# logging
# --------------------------------------------------------------------------- #

_LOG_FORMATS = {0: "xml", 1: "json", 2: "csv", 3: "sub"}


def _pool(values: Sequence[float]) -> Dict[str, float]:
    """min / max / mean / harmonic mean, the four libvmaf pools.

    The harmonic mean is libvmaf's shifted one, ``1 / mean(1/(v+1)) - 1``,
    which stays finite for a score of zero.
    """
    n = len(values)
    if not n:
        nan = float("nan")
        return {"min": nan, "max": nan, "mean": nan, "harmonic_mean": nan}
    hm = float("nan")
    if all(v > -1.0 for v in values):
        s = math.fsum(1.0 / (v + 1.0) for v in values)
        hm = (n / s) - 1.0 if s > 0.0 else float("inf")
    return {
        "min": min(values),
        "max": max(values),
        "mean": math.fsum(values) / n,
        "harmonic_mean": hm,
    }


def _fmt(v: float) -> str:
    if math.isnan(v):
        return "nan"
    if math.isinf(v):
        return "inf" if v > 0 else "-inf"
    return f"{v:.6f}"


class _Logger:
    """Collects per-frame scores and writes them once the clip has been read.

    The plugin writes its log when the filter is freed.  There is no such hook
    here, so the log goes out as soon as every frame has reported, and an
    ``atexit`` handler covers the run that is cut short -- a partial log rather
    than none.
    """

    def __init__(self, path: str, fmt: int, props: Sequence[str], clip):
        if fmt not in _LOG_FORMATS:
            raise ValueError(f"log_format must be one of {_LOG_FORMATS}, got {fmt}")
        self.path = str(path)
        self.fmt = _LOG_FORMATS[fmt]
        self.props = list(props)
        self.num_frames = clip.num_frames
        self.rows: Dict[int, Dict[str, float]] = {}
        self.lock = threading.Lock()
        self.written = False
        atexit.register(self.flush)

    def add(self, n: int, scores: Dict[str, float]) -> None:
        with self.lock:
            self.rows[n] = scores
            done = len(self.rows) >= self.num_frames
        if done:
            self.flush()

    def flush(self) -> None:
        with self.lock:
            if self.written or not self.rows:
                return
            self.written = True
            rows = [(n, self.rows[n]) for n in sorted(self.rows)]
        text = getattr(self, "_as_" + self.fmt)(rows)
        with open(self.path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)

    def _pooled(self, rows):
        return {p: _pool([r[p] for _, r in rows if p in r]) for p in self.props}

    def _as_xml(self, rows) -> str:
        from . import __version__

        out = ['<?xml version="1.0" encoding="utf-8"?>',
               f'<frame_analytics version="{__version__}">',
               "  <frames>"]
        for n, r in rows:
            attrs = " ".join(f'{p}="{_fmt(r[p])}"' for p in self.props if p in r)
            out.append(f'    <frame frameNum="{n}" {attrs}/>')
        out.append("  </frames>")
        out.append("  <pooled_metrics>")
        for p, s in self._pooled(rows).items():
            stats = " ".join(f'{k}="{_fmt(v)}"' for k, v in s.items())
            out.append(f'    <metric name="{p}" {stats}/>')
        out.append("  </pooled_metrics>")
        out.append("</frame_analytics>")
        return "\n".join(out) + "\n"

    def _as_json(self, rows) -> str:
        from . import __version__

        doc = {
            "version": __version__,
            "frames": [{"frameNum": n, "metrics": r} for n, r in rows],
            "pooled_metrics": self._pooled(rows),
        }
        # inf is what an identical frame pair scores on PSNR; JSON has no
        # literal for it, so it goes out as a string rather than as the
        # `Infinity` token, which is not valid JSON.
        def clean(o):
            if isinstance(o, float) and not math.isfinite(o):
                return _fmt(o)
            if isinstance(o, dict):
                return {k: clean(v) for k, v in o.items()}
            if isinstance(o, list):
                return [clean(v) for v in o]
            return o

        return json.dumps(clean(doc), indent=2) + "\n"

    def _as_csv(self, rows) -> str:
        out = ["frameNum," + ",".join(self.props)]
        for n, r in rows:
            out.append(str(n) + "," + ",".join(_fmt(r[p]) if p in r else ""
                                               for p in self.props))
        return "\n".join(out) + "\n"

    def _as_sub(self, rows) -> str:
        """MicroDVD, which is what libvmaf's format 3 actually writes.

        ``{start}{end}`` are frame numbers, not timestamps, so the file needs
        no frame rate and cannot disagree with the clip's -- and the fields
        within a line are pipe-separated, MicroDVD's own line break.
        """
        out = []
        for n, r in rows:
            body = "".join(f"{p}: {_fmt(r[p])}|" for p in self.props if p in r)
            out.append(f"{{{n}}}{{{n + 1}}}frame: {n}|{body}")
        return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------- #

def _check_clips(reference, distorted, feats):
    for name, clip in (("reference", reference), ("distorted", distorted)):
        if not isinstance(clip, vs.VideoNode):
            raise vs.Error(f"Metric: {name} must be a clip, got "
                           f"{type(clip).__name__}")
        if clip.format is None or clip.width == 0 or clip.height == 0:
            raise vs.Error(f"Metric: {name} must have a constant format and "
                           "constant dimensions")
        if clip.format.color_family not in _SUFFIX:
            raise vs.Error(f"Metric: {name} must be GRAY, YUV or RGB, got "
                           f"{clip.format.color_family.name}")
        if clip.format.sample_type == vs.INTEGER and clip.format.bits_per_sample > 16:
            raise vs.Error(f"Metric: {name} has {clip.format.bits_per_sample}-bit "
                           "integer samples; 8-16 bit integer or 32-bit float only")

    if reference.format.id != distorted.format.id:
        raise vs.Error("Metric: reference and distorted must have the same format "
                       f"({reference.format.name} vs {distorted.format.name})")
    if (reference.width, reference.height) != (distorted.width, distorted.height):
        raise vs.Error("Metric: reference and distorted must have the same "
                       f"dimensions ({reference.width}x{reference.height} vs "
                       f"{distorted.width}x{distorted.height})")
    if reference.num_frames != distorted.num_frames:
        raise vs.Error("Metric: reference and distorted must have the same number "
                       f"of frames ({reference.num_frames} vs "
                       f"{distorted.num_frames})")

    # --- VMAF: luma-only, like libvmaf ---
    temporal = [f.name for f in feats if f.kind == "temporal"]
    if temporal and reference.format.color_family == vs.RGB:
        raise vs.Error(
            f"Metric: {', '.join(temporal)} scores the luma plane of a GRAY/YUV "
            f"clip, got {reference.format.name}; convert to YUV first")
    # --- end VMAF ---

    rgb_only = [f.name for f in feats if f.kind == "rgb"]
    if rgb_only and reference.format.color_family != vs.RGB:
        raise vs.Error(
            f"Metric: {', '.join(rgb_only)} needs RGB input, got "
            f"{reference.format.name}. Convert first, e.g. "
            'clip.resize.Bicubic(format=vs.RGBS, matrix_in_s="709")'
        )


#: What ``accelerator`` accepts.  ``"gpu"`` is the word a VapourSynth script
#: reaches for; the torch spelling works too, and ``device`` is still there for
#: the cases a word cannot express, like a second card.
ACCELERATORS = ("auto", "gpu", "cuda", "cpu")


def resolve_device(accelerator="auto", device=None) -> torch.device:
    """Turn ``accelerator``/``device`` into one torch device.

    ``device`` wins when both are given: it is the more specific of the two,
    and the only way to name ``cuda:1`` or a backend this list has never heard
    of.  Asking for ``"gpu"`` without one present is an error rather than a
    silent fall back to the CPU -- a run that quietly went 40x slower is worse
    than one that stopped.
    """
    if device is not None:
        dev = torch.device(device)
        if dev.type == "cuda" and not torch.cuda.is_available():
            raise vs.Error("Metric: device='cuda' but torch reports no CUDA device")
        return dev

    acc = str(accelerator).strip().lower()
    if acc == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if acc == "cpu":
        return torch.device("cpu")
    if acc in ("gpu", "cuda"):
        if not torch.cuda.is_available():
            raise vs.Error(
                f"Metric: accelerator={accelerator!r} but torch reports no CUDA "
                "device. Use accelerator=\"cpu\", or accelerator=\"auto\" to take "
                "whichever is present; other torch backends are reachable as "
                'device="mps" and so on.'
            )
        return torch.device("cuda")
    raise vs.Error(f"Metric: accelerator must be one of {list(ACCELERATORS)}, "
                   f"got {accelerator!r}")


# --------------------------------------------------------------------------- #
# the filter
# --------------------------------------------------------------------------- #

def Metric(
    reference: vs.VideoNode,
    distorted: vs.VideoNode,
    feature: Union[int, str, Sequence[Union[int, str]], None] = None,
    *,
    accelerator: str = "auto",
    device: Union[str, torch.device, None] = None,
    dtype: Optional[torch.dtype] = None,
    data_range: Optional[float] = None,
    crop_border: int = 0,
    backend_hint: str = "auto",
    options: Optional[Dict[str, Dict[str, Any]]] = None,
    log_path: Optional[str] = None,
    log_format: int = 0,
) -> vs.VideoNode:
    """Score every frame pair and attach the scores as frame properties.

    Returns ``distorted`` with the properties added -- the same clip the
    plugin's ``vmaf.Metric`` returns, so ``.set_output()`` on the result gives
    you the distorted video and the numbers together.

    Parameters
    ----------
    reference, distorted
        Same format, same dimensions, same length.  GRAY/YUV/RGB, 8-16 bit
        integer or 32-bit float.  Argument order matters for SSIMULACRA 2,
        Butteraugli and cvvdp, which are not symmetric.
    feature
        Ids or names, one or a list; see the table at the top of the module and
        :func:`available_features`.
    accelerator
        ``"auto"`` (GPU when there is one, else CPU), ``"gpu"``/``"cuda"``, or
        ``"cpu"``.  ``"gpu"`` raises when no CUDA device is present rather than
        quietly running 40x slower on the CPU.
    device
        A specific torch device, for what a word cannot say -- ``"cuda:1"``,
        ``"mps"``.  Overrides ``accelerator`` when both are given.
    dtype
        Compute dtype.  Default float32 (float64 for float64 input).
    data_range
        Peak value.  Default ``(1 << bits) - 1`` for integer clips and 1.0 for
        float, i.e. full-range.  Pass 219*2**(bits-8) to treat limited-range
        luma as such.
    crop_border
        Drop this many pixels from every edge first -- the convention the
        super-resolution literature reports.
    backend_hint
        ``"auto"``, ``"native"`` or ``"torch"``, for the metrics with a C-ABI
        kernel behind them.
    options
        Per-feature keyword overrides, e.g.
        ``{"ssim": {"win_size": 7}, "gmsd": {"downsample": False}}``.
    log_path, log_format
        Write every frame's scores to a file when the clip has been read
        through.  Formats: 0 XML, 1 JSON, 2 CSV, 3 subtitle (MicroDVD, as
        libvmaf writes it) -- the plugin's numbering.  Frames that are never
        requested never appear.

    Notes
    -----
    A PSNR of ``inf`` is what an identical frame pair scores.  Pass
    ``options={"psnr": {"eps": 1e-10}}`` for a large finite number instead.
    """
    feats = _resolve_features(feature)
    _check_clips(reference, distorted, feats)
    dev = resolve_device(accelerator, device)

    runner = _Runner(feats, distorted.format, dev, dtype, data_range,
                     crop_border, backend_hint, options)
    logger = _Logger(log_path, log_format, runner.prop_names, distorted) \
        if log_path is not None else None

    # --- VMAF: neighbouring reference frames for motion2 ---
    clips = [reference, distorted]
    last = reference.num_frames - 1
    if runner.temporal:
        if last > 0:
            clips += [reference[0] + reference[:-1], reference[1:] + reference[-1]]
        else:
            clips += [reference, reference]
    # --- end VMAF ---

    def _selector(n: int, f: Sequence[vs.VideoFrame]) -> vs.VideoFrame:
        if runner.temporal:
            scores = runner.scores(f[0], f[1], f[2] if n > 0 else None,
                                   f[3] if n < last else None)
        else:
            scores = runner.scores(f[0], f[1])
        out = f[1].copy()
        for name, value in scores.items():
            out.props[name] = value
        if logger is not None:
            logger.add(n, scores)
        return out

    return core.std.ModifyFrame(clip=distorted, clips=clips,
                                selector=_selector)


def _wrapper(name):
    def filt(reference, distorted, **kwargs):
        return Metric(reference, distorted, name, **kwargs)

    filt.__name__ = name
    filt.__qualname__ = name
    filt.__doc__ = (f"``Metric(reference, distorted, {name!r})``. "
                    "Takes every keyword :func:`Metric` takes.")
    return filt


#: One-metric spellings of :func:`Metric`, for scripts that want one number.
PSNR = _wrapper("psnr")
PSNR_HVS = _wrapper("psnr_hvs")
PSNR_HVS_M = _wrapper("psnr_hvs_m")
SSIM = _wrapper("ssim")
MSSSIM = _wrapper("ms_ssim")
CIEDE2000 = _wrapper("ciede2000")
GMSD = _wrapper("gmsd")
GMS = _wrapper("gms")
MSE = _wrapper("mse")
L1 = _wrapper("l1")
Charbonnier = _wrapper("charbonnier")
Huber = _wrapper("huber")
LPIPS = _wrapper("lpips")
SSIMULACRA2 = _wrapper("ssimulacra2")
ADM_LIKE = _wrapper("adm_like")
MS_GMSD = _wrapper("ms_gmsd")
VIFP = _wrapper("vifp")
IWSSIM = _wrapper("iw_ssim")
DSS = _wrapper("dss")
NLPD = _wrapper("nlpd")
FSIM = _wrapper("fsim")
SRSIM = _wrapper("srsim")
VSI = _wrapper("vsi")
MDSI = _wrapper("mdsi")
HAARPSI = _wrapper("haarpsi")
FLIP = _wrapper("flip")
SCIELAB = _wrapper("scielab")
VMAF = _wrapper("vmaf")   # feature 27
BUTTERAUGLI = _wrapper("butteraugli")
CVVDP = _wrapper("cvvdp")


def pooled_scores(clip: vs.VideoNode,
                  props: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, float]]:
    """Read ``clip`` through and pool every float property it carries.

    The batch counterpart to :func:`Metric`: score a whole encode and get one
    number per metric, without a log file or an output target.

    >>> scored = fa_vs.Metric(ref, dist, ["psnr", "ssim"])
    >>> pooled_scores(scored)["float_ssim"]["mean"]

    ``props`` restricts the properties collected; by default it takes every
    float-valued property that is not one of VapourSynth's own ``_``-prefixed
    ones.
    """
    keep = set(props) if props is not None else None
    acc: Dict[str, List[float]] = {}
    for frame in clip.frames(close=True):
        for name, value in frame.props.items():
            if keep is not None:
                if name not in keep:
                    continue
            elif name.startswith("_"):
                continue
            if isinstance(value, float):
                acc.setdefault(name, []).append(value)
    return {name: _pool(values) for name, values in acc.items()}


# =========================================================================== #
# video-coding metrics: CAMBI (id 28) and XPSNR (id 29)
#
# Self-contained extension of the table and the filter above. Both need more
# than the per-frame (reference, distorted) pair the base runner hands a
# feature -- XPSNR's temporal activity reads the reference's previous two
# frames, full-reference CAMBI reports three properties -- so they get a runner
# of their own, and Metric() routes through it when one of them is requested
# (everything else still goes through the base runner, in the same pass).
#
#   28  cambi   ``cambi``; with options={"cambi": {"full_ref": True}} also
#               ``cambi_source`` and ``cambi_full_reference`` (libvmaf names)
#   29  xpsnr   ``xpsnr_y``, ``xpsnr_u``, ``xpsnr_v`` (ffmpeg's per-plane
#               XPSNR; GRAY clips get ``xpsnr_y`` only)
#
# Both take GRAY/YUV clips (luma drives both metrics). XPSNR additionally needs
# integer samples, and takes its frame rate from the clip (ffmpeg's rule:
# integer fps >= 32 selects the second temporal difference) unless
# options={"xpsnr": {"fps": ...}} says otherwise. Frame 0's history is zeros,
# as in ffmpeg. CAMBI options are fa.cambi's keywords (enc_width, eotf, ...).
# =========================================================================== #

from .cambi import cambi as _cambi, cambi_full_reference as _cambi_full_reference  # noqa: E402
from .xpsnr import XPSNRState as _XPSNRState, xpsnr as _xpsnr  # noqa: E402

_VIDEO_FEATURES = (
    _Feature(28, "cambi", "video", "cambi", None, data_range=False),
    _Feature(29, "xpsnr", "video", "xpsnr", None, data_range=False),
)
_FEATURE_LIST = _FEATURE_LIST + _VIDEO_FEATURES
_BY_NAME.update({f.name: f for f in _VIDEO_FEATURES})
_BY_ID.update({f.id: f for f in _VIDEO_FEATURES})


def _int_plane(frame, plane: int, device, is_float: bool) -> torch.Tensor:
    """A plane as an integer tensor (the base loader widens >8-bit to float32)."""
    t = _plane_to_tensor(frame, plane, device)
    if not is_float and t.is_floating_point():
        t = t.to(torch.int32)
    return t


class _VideoRunner:
    """CAMBI / XPSNR for one Metric() call."""

    def __init__(self, feats, reference, device, crop_border, options):
        fmt = reference.format
        self.feats = feats
        self.device = device
        self.crop = int(crop_border)
        self.n_planes = fmt.num_planes
        self.is_float = fmt.sample_type == vs.FLOAT
        self.bits = None if self.is_float else fmt.bits_per_sample
        opts = options or {}
        self.cambi_opts = dict(opts.get("cambi", {}))
        self.cambi_full = bool(self.cambi_opts.pop("full_ref", False))
        self.xpsnr_opts = dict(opts.get("xpsnr", {}))
        self.extra_clips: List[vs.VideoNode] = []
        self.want = {f.name for f in feats}
        if "xpsnr" in self.want:
            if self.is_float:
                raise vs.Error("Metric: xpsnr is defined on integer samples; got a float clip")
            if "fps" not in self.xpsnr_opts:
                num, den = reference.fps.numerator, reference.fps.denominator
                self.xpsnr_opts["fps"] = (num // den) if den else 0
            blank = core.std.BlankClip(reference, length=2, color=[0] * self.n_planes)
            n = reference.num_frames
            prev1 = blank[:1] + reference[:n - 1] if n > 1 else blank[:1]
            prev2 = blank + reference[:n - 2] if n > 2 else blank[:n]
            self.extra_clips = [prev1, prev2]

    @property
    def prop_names(self) -> List[str]:
        names = []
        for f in self.feats:
            if f.name == "cambi":
                names.append("cambi")
                if self.cambi_full:
                    names += ["cambi_source", "cambi_full_reference"]
            elif f.name == "xpsnr":
                names += ["xpsnr_" + c for c in "yuv"[:self.n_planes]]
        return names

    def _plane(self, frame, p):
        t = _int_plane(frame, p, self.device, self.is_float)
        if self.crop:
            t = _F._crop_border(t, self.crop)
        return t

    def scores(self, frames) -> Dict[str, float]:
        out: Dict[str, float] = {}
        with torch.inference_mode():
            for f in self.feats:
                if f.name == "cambi":
                    kw = dict(self.cambi_opts)
                    kw.setdefault("bit_depth", self.bits)
                    dist = self._plane(frames[1], 0)
                    if self.cambi_full:
                        res = _cambi_full_reference(self._plane(frames[0], 0), dist,
                                                    reduction="none", return_components=True,
                                                    **kw)
                        for k, v in res.items():
                            out[k] = float(v[0])
                    else:
                        out["cambi"] = float(_cambi(dist, reduction="none", **kw)[0])
                elif f.name == "xpsnr":
                    kw = dict(self.xpsnr_opts)
                    kw.setdefault("bit_depth", self.bits)
                    ref = [self._plane(frames[0], p) for p in range(self.n_planes)]
                    dist = [self._plane(frames[1], p) for p in range(self.n_planes)]
                    st = _XPSNRState()
                    st.m1 = self._plane(frames[2], 0)[:, 0].to(torch.int32)
                    st.m2 = self._plane(frames[3], 0)[:, 0].to(torch.int32)
                    res = _xpsnr(ref, dist, state=st, **kw)
                    for k, v in res.items():
                        out[k] = float(v[0])
        return out


_metric_base = Metric


def Metric(  # noqa: F811 -- extends the definition above
    reference: vs.VideoNode,
    distorted: vs.VideoNode,
    feature: Union[int, str, Sequence[Union[int, str]], None] = None,
    *,
    accelerator: str = "auto",
    device: Union[str, torch.device, None] = None,
    dtype: Optional[torch.dtype] = None,
    data_range: Optional[float] = None,
    crop_border: int = 0,
    backend_hint: str = "auto",
    options: Optional[Dict[str, Dict[str, Any]]] = None,
    log_path: Optional[str] = None,
    log_format: int = 0,
) -> vs.VideoNode:
    feats = _resolve_features(feature)
    video = [f for f in feats if f.kind == "video"]
    if not video:
        return _metric_base(reference, distorted, feature, accelerator=accelerator,
                            device=device, dtype=dtype, data_range=data_range,
                            crop_border=crop_border, backend_hint=backend_hint,
                            options=options, log_path=log_path, log_format=log_format)
    _check_clips(reference, distorted, feats)
    if reference.format.color_family == vs.RGB:
        raise vs.Error(f"Metric: {', '.join(f.name for f in video)} needs a GRAY or YUV clip "
                       "(luma drives it), got RGB")
    dev = resolve_device(accelerator, device)
    base = [f for f in feats if f.kind != "video"]
    runner = (_Runner(base, distorted.format, dev, dtype, data_range, crop_border,
                      backend_hint, options) if base else None)
    vrun = _VideoRunner(video, reference, dev, crop_border, options)
    props = (runner.prop_names if runner else []) + vrun.prop_names
    logger = _Logger(log_path, log_format, props, distorted) if log_path is not None else None

    clips = [reference, distorted] + vrun.extra_clips
    temporal = runner is not None and runner.temporal
    last = reference.num_frames - 1
    t0 = len(clips)                      # VMAF's previous / next reference frames
    if temporal:
        if last > 0:
            clips += [reference[0] + reference[:-1], reference[1:] + reference[-1]]
        else:
            clips += [reference, reference]

    def _selector(n: int, f: Sequence[vs.VideoFrame]) -> vs.VideoFrame:
        if runner is None:
            scores = {}
        elif temporal:
            scores = runner.scores(f[0], f[1], f[t0] if n > 0 else None,
                                   f[t0 + 1] if n < last else None)
        else:
            scores = runner.scores(f[0], f[1])
        scores.update(vrun.scores(f))
        out = f[1].copy()
        for name, value in scores.items():
            out.props[name] = value
        if logger is not None:
            logger.add(n, scores)
        return out

    return core.std.ModifyFrame(clip=distorted, clips=clips, selector=_selector)


Metric.__doc__ = _metric_base.__doc__

CAMBI = _wrapper("cambi")
XPSNR = _wrapper("xpsnr")
__all__ += ["CAMBI", "XPSNR"]
