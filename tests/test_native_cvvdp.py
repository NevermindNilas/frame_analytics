"""The native cvvdp kernels against the PyTorch path in float64."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import _iqa_native as nat
from frame_analytics import functional

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = 4e-6              # JOD; on a few pixels the PyTorch path in float32 is as far off


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setattr(functional, "_COMPILE_ENABLED", False)


@pytest.fixture(params=DEVICES)
def dev(request):
    if not nat.available(torch.empty(1, device=request.param)):
        pytest.skip("no native library")
    return request.param


@pytest.fixture
def calls(monkeypatch):
    """How often a kernel ran (and was not declined)."""
    n, orig = [0], nat.call

    def counted(*a, **k):
        orig(*a, **k)
        n[0] += 1

    monkeypatch.setattr(nat, "call", counted)
    return n


def pair(n, c, h, w, dtype=torch.uint8, dev="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(n * 1.0).view(n, 1, 1, 1) * 0.4 + torch.arange(c * 1.0).view(1, c, 1, 1)
    x = (0.5 + 0.35 * torch.sin(torch.arange(w) * 0.2 + torch.arange(h).view(h, 1) * 0.1 + t)
         + 0.15 * torch.rand((n, c, h, w), generator=g)).clamp(0, 1)
    y = (x + 0.05 * torch.randn(x.shape, generator=g) * (1 + torch.sin(t))).clamp(0, 1)
    if dtype == torch.uint8:
        x, y = (x * 255).round(), (y * 255).round()
    return x.to(dtype).to(dev), y.to(dtype).to(dev)


def exact(x, y, **kw):
    with nat.disabled():
        return fa.cvvdp(x, y, dtype=torch.float64, **kw)


def close(a, b, tol=TOL):
    assert a.shape == b.shape and a.dtype == b.dtype == torch.float64
    assert float((a - b).abs().max()) <= tol, (a, b)


@pytest.mark.parametrize("shape", [(1, 3, 4, 4), (2, 3, 4, 9), (1, 3, 5, 200), (2, 3, 7, 6),
                                   (3, 3, 97, 131), (1, 1, 64, 61), (1, 3, 301, 518)])
def test_images_match_float64(dev, calls, shape):
    x, y = pair(*shape, dev=dev)
    got = fa.cvvdp(x, y, reduction="none")
    assert calls[0] > 0
    close(got, exact(x, y, reduction="none"))
    close(fa.cvvdp(x, y), got.mean(), 1e-12)
    for i in range(shape[0]):
        close(fa.cvvdp(x[i], y[i]), got[i], 1e-8)


@pytest.mark.parametrize("display", ["standard_phone", "standard_hdr_pq", "standard_hdr_hlg",
                                     "standard_hdr_linear"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_displays_and_dtypes(dev, calls, display, dtype):
    x, y = pair(2, 3, 70, 93, dtype, dev)
    kw = dict(display=display, reduction="none")
    if display == "standard_hdr_linear":
        kw["data_range"] = 1.0 if dtype == torch.uint8 else 0.005
    got = fa.cvvdp(x, y, **kw)
    assert calls[0] > 0
    close(got, exact(x, y, **kw))


def test_ordinary_gamma_and_exposure(dev):
    x, y = pair(1, 3, 66, 81, torch.float32, dev)
    for d in ({"max_luminance": 300, "contrast": 500, "pixels_per_degree": 50, "colorspace": "sRGB"},
              fa.cvvdp_display("standard_fhd")._replace(eotf="2.2"),
              fa.cvvdp_display("standard_fhd")._replace(exposure=0.5),
              fa.cvvdp_display("standard_hdr_hlg")._replace(exposure=2.0)):
        close(fa.cvvdp(x, y, display=d), exact(x, y, display=d))


def test_identity_crop_and_strides(dev):
    x, y = pair(2, 3, 83, 102, torch.float32, dev)
    assert torch.all(fa.cvvdp(x, x.clone(), reduction="none") == 10.0)
    assert float(fa.cvvdp(x, x.clone(), fps=50)) == 10.0
    crop = x[..., 5:-5, 5:-5], y[..., 5:-5, 5:-5]
    want = fa.cvvdp(*(t.contiguous() for t in crop), reduction="none")
    assert torch.equal(fa.cvvdp(x, y, crop_border=5, reduction="none"), want)
    assert torch.equal(fa.cvvdp(*crop, reduction="none"), want)
    last = [t.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2) for t in (x, y)]
    assert torch.equal(fa.cvvdp(*last, reduction="none"), fa.cvvdp(x, y, reduction="none"))


def test_nan_is_not_hidden(dev):
    x, y = pair(1, 3, 40, 52, torch.float32, dev)
    y[0, 1, 20, 30] = float("nan")
    assert torch.isnan(fa.cvvdp(x, y)) and torch.isnan(fa.cvvdp(y, x))


def test_the_pytorch_path_keeps_its_cases(dev, calls):
    x, y = pair(1, 3, 32, 40, torch.float32, dev)
    y.requires_grad_(True)
    fa.cvvdp(x, y).backward()
    assert torch.isfinite(y.grad).all()
    fa.cvvdp(x, y.detach(), dtype=torch.float64)
    fa.cvvdp(x.double(), y.detach().double())
    with nat.disabled():
        fa.cvvdp(x, y.detach())
    assert calls[0] == 0


@pytest.mark.parametrize("n,fps,shape,dtype,display", [
    (2, 10, (3, 8, 9), torch.uint8, "standard_4k"),
    (9, 24, (3, 61, 96), torch.uint8, "standard_fhd"),
    (23, 60, (3, 45, 40), torch.uint8, "standard_4k"),
    (5, 120, (1, 50, 65), torch.float32, "standard_hdr_hlg"),
    (7, 240, (3, 40, 51), torch.float16, "standard_hdr_pq"),
])
def test_clips_match_float64_however_they_are_cut(dev, calls, n, fps, shape, dtype, display):
    x, y = pair(n, *shape, dtype, dev)
    kw = dict(fps=fps, display=display)
    whole = fa.cvvdp(x, y, **kw)
    assert calls[0] > 0
    close(whole, exact(x, y, **kw))
    close(fa.cvvdp(x, y, reduction="none", **kw), exact(x, y, reduction="none", **kw), 5e-6)
    m = fa.CVVDP(**kw)
    for sizes in ((1,), (3,), (2, 1, 6), (n,)):
        m.reset()
        i = j = 0
        while i < n:
            k = sizes[j % len(sizes)]
            m.update(x[i:i + k], y[i:i + k])
            i, j = i + k, j + 1
        assert m._state._ring is None           # stayed with the kernel
        close(m.compute(), whole, 1e-6)


def test_a_large_clip_runs_in_slabs(dev):
    """CUDA keeps level 0 in a ring of rows; the last group of frames is short."""
    x, y = pair(5, 3, 601, 1500, dev=dev)
    kw = dict(fps=24, reduction="none")
    close(fa.cvvdp(x, y, **kw), exact(x, y, **kw), 1e-6)


def test_stream_changes_path_midway(dev):
    """PyTorch carries on from the code values the kernel left behind."""
    x, y = pair(24, 3, 33, 47, dev=dev)
    whole = fa.cvvdp(x, y, fps=60)
    for cut in (1, 5, 19):
        m = fa.CVVDP(fps=60)
        m.update(x[:cut], y[:cut])
        with nat.disabled():
            m.update(x[cut:cut + 2], y[cut:cut + 2])
        m.update(x[cut + 2:].float() / 255, y[cut + 2:].float() / 255)
        close(m.compute(), whole, 1e-5)


def test_stream_errors_and_one_frame(dev):
    x, y = pair(3, 3, 40, 48, dev=dev)
    m = fa.CVVDP(fps=30, crop_border=2)
    m.update(x[0], y[0])
    close(m.compute(), fa.cvvdp(x[0], y[0], crop_border=2), 0.0)
    with pytest.raises(ValueError, match="mid-clip"):
        m.update(x[..., :30], y[..., :30])
    m.update(x[1:], y[1:])
    close(m.compute(), fa.cvvdp(x, y, fps=30, crop_border=2), 1e-6)
