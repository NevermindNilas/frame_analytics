"""ColorVideoVDP: accuracy, contract, displays and clip streaming.

The pins are scores of upstream ``pycvvdp`` 0.5.8 (commit 5be82dc) on a
deterministic pair, so they do not depend on this package's transcription.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import frame_analytics as fa
from frame_analytics import functional
from frame_analytics import reference as ref
from test_butteraugli import make_pair, tensors

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

IMAGE_PINS = [
    ("standard_4k", (96, 128, 1), 9.907633),
    ("standard_4k", (61, 47, 3), 9.151565),
    ("standard_fhd", (96, 128, 1), 9.768494),
    ("standard_hdr_pq", (96, 128, 1), 9.751822),
    ("standard_hdr_hlg", (96, 128, 1), 9.874830),
    ("standard_phone", (96, 128, 6), 9.006804),
]
CLIP_PINS = [((6, 64, 80), 24, 9.715174), ((20, 64, 80), 60, 9.809973)]


def make_clip(t, h, w):
    """A panning pattern whose distortion cycles through three strengths."""
    f = [make_pair(h, w, 1 + (i % 3), shift=3 * i) for i in range(t)]
    return np.stack([p[0] for p in f]), np.stack([p[1] for p in f])


@pytest.fixture
def eager(monkeypatch):
    monkeypatch.setattr(functional, "_COMPILE_ENABLED", False)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("display,size,want", IMAGE_PINS)
def test_image_matches_upstream(dev, display, size, want, eager):
    x, y = tensors(*make_pair(*size), dev=dev)
    # PQ's exponent of 78.84 costs float32 a digit, upstream's as much as ours
    tol = 5e-5 if display == "standard_hdr_pq" else 5e-6
    assert float(fa.cvvdp(x, y, display=display)) == pytest.approx(want, abs=tol)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size,fps,want", CLIP_PINS)
def test_clip_matches_upstream(dev, size, fps, want, eager):
    x, y = tensors(*make_clip(*size), dev=dev)
    assert float(fa.cvvdp(x, y, fps=fps)) == pytest.approx(want, abs=5e-6)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size", [(8, 8, 2), (15, 33, 2), (5, 23, 2), (61, 47, 3)])
def test_float64_matches_reference(dev, size, eager):
    a, b = make_pair(*size)
    x, y = tensors(a, b, dev=dev)
    for display in ("standard_4k", "standard_hdr_pq", "standard_hdr_hlg"):
        assert float(fa.cvvdp(x, y, display=display, dtype=torch.float64)) == pytest.approx(
            ref.cvvdp_reference(a, b, display=display), abs=1e-11)


@pytest.mark.parametrize("name", fa.available_cvvdp_displays())
def test_every_display_resolves_as_the_reference_does(name):
    d = fa.cvvdp_display(name)
    _, dkl, ppd = ref._cv_display(name)
    assert d.ppd == pytest.approx(ppd, rel=1e-12) and d.peak > d.black >= 0
    assert np.allclose(np.array(d.rgb_to_dkl), dkl, rtol=1e-12)


@pytest.mark.parametrize("dev", DEVICES)
def test_compiled_path_matches_reference_and_identity(dev):
    """Big enough for the first level to compile; one shape, it is slow."""
    pairs = [make_pair(181, 193, amp) for amp in (1, 4)]
    x, y = tensors(np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]), dev=dev)
    got = fa.cvvdp(x, y, reduction="none")
    for g, (a, b) in zip(got.tolist(), pairs):
        assert g == pytest.approx(ref.cvvdp_reference(a, b), abs=1e-5)
    assert torch.all(fa.cvvdp(x, x.clone(), reduction="none") == 10.0)
    z = (x.float() / 255).requires_grad_(True)       # the training graph too
    score = fa.cvvdp(x.float() / 255, z)
    score.backward()
    assert float(score) == 10.0 and torch.count_nonzero(z.grad) == 0


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.float16, torch.float64])
@pytest.mark.parametrize("dev", DEVICES)
def test_identity_is_exactly_ten(dev, dtype, eager):
    for shape in ((1, 3, 17, 23), (5, 3, 33, 37), (3, 3, 97, 131), (2, 3, 4, 9)):
        x = torch.rand(shape, generator=torch.Generator().manual_seed(shape[-1]))
        x = ((x * 255).round().to(dtype) if dtype == torch.uint8 else x.to(dtype)).to(dev)
        assert torch.all(fa.cvvdp(x, x.clone(), reduction="none") == 10.0)
        assert float(fa.cvvdp(x, x.clone(), fps=24)) == 10.0


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("fps", [24, 60])
def test_streaming_a_clip_equals_scoring_it_whole(dev, fps, eager):
    """More frames than the 60 fps filter is long (17), so the ring wraps."""
    x, y = tensors(*make_clip(23, 32, 40), dev=dev)
    whole = float(fa.cvvdp(x, y, fps=fps))
    m = fa.CVVDP(fps=fps)
    with torch.inference_mode():                      # must not poison later calls
        m.update(x[0], y[0])
    m.update(x[1:9], y[1:9])
    m.update(x[9:], y[9:])
    # frames are batched differently, which moves a float32 reduction's last bits
    assert float(m.compute()) == pytest.approx(whole, abs=1e-6)
    assert float(m(x, y)) == whole
    m.reset()
    m.update(x, y)
    assert float(m.compute()) == whole
    want = ref.cvvdp_reference(x.cpu().numpy(), y.cpu().numpy(), fps=fps)
    assert whole == pytest.approx(want, abs=5e-6)
    # the autograd path windows the clip instead of keeping a ring
    d = (y.double() / 255).requires_grad_(True)
    g = fa.cvvdp(x.double() / 255, d, fps=fps)
    g.backward()
    assert float(g) == pytest.approx(want, abs=1e-10)
    assert torch.isfinite(d.grad).all() and d.grad.abs().sum() > 0


def test_one_frame_clip_is_an_image(eager):
    x, y = tensors(*make_clip(1, 40, 48))
    m = fa.CVVDP(fps=30)
    m.update(x, y)
    assert float(m.compute()) == pytest.approx(float(fa.cvvdp(x, y)), abs=1e-12)
    assert float(fa.cvvdp(x, y, fps=30)) == float(fa.cvvdp(x, y))


def test_reductions_and_arguments(eager):
    x, y = tensors(*make_clip(4, 40, 48))
    per = fa.cvvdp(x, y, reduction="none")
    assert per.shape == (4,) and per.dtype == torch.float64
    assert float(fa.cvvdp(x, y)) == pytest.approx(float(per.mean()), abs=1e-12)
    assert fa.cvvdp(x, y, fps=24, reduction="none").shape == (4,)
    assert float(fa.CVVDP().loss(x, y)) == pytest.approx(10.0 - float(per.mean()), abs=1e-12)
    # more pixels per degree hide more
    assert float(fa.cvvdp(x, y, ppd=120)) > float(fa.cvvdp(x, y, ppd=30))
    assert float(fa.cvvdp(x, y, ppd=fa.cvvdp_display("standard_4k").ppd)) == float(fa.cvvdp(x, y))
    g = x[:, :1], y[:, :1]
    assert float(fa.cvvdp(*g)) == pytest.approx(
        float(fa.cvvdp(*(t.expand(-1, 3, -1, -1) for t in g))), abs=1e-6)
    assert float(fa.cvvdp(x, y, crop_border=3)) == pytest.approx(
        float(fa.cvvdp(x[..., 3:-3, 3:-3], y[..., 3:-3, 3:-3])), abs=1e-6)


def test_custom_display():
    d = fa.cvvdp_display({"max_luminance": 600, "contrast": 5000, "pixels_per_degree": 60,
                          "colorspace": "BT.2020-PQ"})
    assert (d.ppd, d.eotf, d.peak) == (60.0, "PQ", 600.0) and d.black == pytest.approx(0.12)
    assert fa.cvvdp_display(d) is d and fa.cvvdp_display(d, ppd=30).ppd == 30.0


def test_gradient_matches_finite_differences(eager):
    a, b = (torch.from_numpy(t).double() / 255 for t in make_pair(24, 31, 2))
    v = torch.randn(b.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    y = b.clone().requires_grad_(True)
    fa.cvvdp(a, y).backward()
    with torch.no_grad():
        fd = (fa.cvvdp(a, b + 1e-6 * v) - fa.cvvdp(a, b - 1e-6 * v)) / 2e-6
    assert float((y.grad * v).sum()) == pytest.approx(float(fd), rel=1e-5)


def test_rejects_bad_arguments():
    x, y = tensors(*make_pair(16, 16))
    for kw in ({"reduction": "sum"}, {"fps": 0}, {"ppd": -1}, {"data_range": 0},
               {"display": "no_such_display"}, {"dtype": torch.float16},
               {"display": {"max_luminance": 100}}, {"display": {"pixels_per_degree": 60}},
               {"display": {"max_luminance": 100, "pixels_per_degree": 60,
                            "colorspace": "nope"}}):
        with pytest.raises(ValueError):
            fa.cvvdp(x, y, **kw)
    with pytest.raises(TypeError):
        fa.cvvdp(x, y, display=4)
    with pytest.raises(ValueError, match="channels"):
        fa.cvvdp(x[:2], y[:2])
    with pytest.raises(ValueError, match="at least"):
        fa.cvvdp(x[:, :3], y[:, :3])
    with pytest.raises(RuntimeError, match="fps"):
        fa.CVVDP().update(x, y)
    m = fa.CVVDP(fps=24)
    with pytest.raises(ValueError, match="no frames"):
        m.compute()
    m.update(x, y)
    with pytest.raises(ValueError, match="mid-clip"):
        m.update(x[:, :12], y[:, :12])
