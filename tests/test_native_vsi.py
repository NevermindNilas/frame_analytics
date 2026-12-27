"""VSI kernels against the PyTorch formulation in float64."""

from __future__ import annotations

import warnings

import pytest
import torch

import native_spectral as ns
from frame_analytics import vsi


@pytest.fixture(params=ns.DEVICES)
def device(request):
    return request.param


@pytest.fixture
def calls(monkeypatch, device):
    return ns.Calls(monkeypatch, device)


# the 256 x 256 saliency map is resized down, up, or (a side of 1) sampled once
@pytest.mark.parametrize("hw", [(256, 256), (47, 61), (90, 700), (300, 190), (16, 9), (1, 9), (9, 1), (1, 1)])
def test_sizes(calls, device, hw):
    ns.check(calls, vsi, (2, 3) + hw, device)


# The colour saliency saturates within 0.1% of the picture's range of a and b.
# Where that decides the score (a few pixels, grey pictures), float32 is good
# for a few 1e-6, the PyTorch path as much as the kernels.
COARSE = 2e-6


def test_few_pixels(calls, device):
    ns.check(calls, vsi, (2, 3, 2, 3), device, tol=COARSE)


@pytest.mark.parametrize("hw", [(386, 401), (650, 643), (1079, 1917)])    # box mean by 2, 3, 4: tails dropped
def test_downsampled(calls, device, hw):
    ns.check(calls, vsi, (1, 3) + hw, device, torch.uint8)


@pytest.mark.parametrize("hw", [(1537, 1799), (2305, 2311)])     # by 6 and 9: other pieces of the window
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_large_windows(calls, device, hw, dtype):
    ns.check(calls, vsi, (1, 3) + hw, device, dtype)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_dtypes(calls, device, dtype):
    ns.check(calls, vsi, (1, 3, 70, 66), device, dtype)


def test_luma(calls, device):
    # repeated to three channels, with a warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for luma in ("bt601", "bt709", "matlab"):
            x, y, L = ns.make_pair((1, 3, 60, 77), device, torch.uint8)
            want = ns.reference(calls, vsi, x, y, data_range=L, luma=luma, crop_border=3)
            before = calls.n
            got = vsi(x, y, data_range=L, luma=luma, crop_border=3, reduction="none")
            assert calls.n > before
            assert torch.allclose(got, want, rtol=0, atol=COARSE)
    x, y, L = ns.make_pair((2, 1, 60, 77), device)
    with pytest.warns(UserWarning, match="repeated to 3 channels"):
        got = vsi(x, y, data_range=L, reduction="none")
    with pytest.warns(UserWarning, match="repeated to 3 channels"):
        want = ns.reference(calls, vsi, x, y, data_range=L)
    assert torch.allclose(got, want, rtol=0, atol=COARSE)


def test_grey_in_colour(calls, device):
    """Equal channels: a and b of Lab are what the XYZ matrix leaves of a difference."""
    x, y, L = ns.make_pair((3, 1, 24, 31), device)
    x, y = x.repeat(1, 3, 1, 1), y.repeat(1, 3, 1, 1)
    got = calls.native(vsi, x, y, data_range=L, reduction="none")
    want = ns.reference(calls, vsi, x, y, data_range=L)
    assert torch.allclose(got, want, rtol=0, atol=1e-6)


def test_batch(calls, device):
    ns.check_batch(calls, vsi, (5, 3, 60, 52), device)


def test_views(calls, device):
    ns.check_views(calls, vsi, device)


def test_identity_and_flat(calls, device):
    x, _, _ = ns.make_pair((2, 3, 80, 75), device)
    ones = torch.ones(2, dtype=torch.float64, device=device)
    assert torch.equal(calls.native(vsi, x, x.clone(), data_range=1.0, reduction="none"), ones)
    flat = torch.full((2, 3, 80, 75), 0.5, device=device)      # no saliency at all
    assert torch.equal(calls.native(vsi, flat, flat.clone(), data_range=1.0, reduction="none"), ones)
    before = calls.n
    with torch.no_grad():
        assert float(vsi(x, x)) == 1.0
    assert calls.n == before


def test_opposed_chroma(calls, device):
    """Negative chroma products take the real part of a complex power."""
    x = torch.zeros(1, 3, 64, 64, device=device)
    y = torch.zeros(1, 3, 64, 64, device=device)
    x[:, 0], y[:, 2] = 1.0, 1.0
    x[..., 20:40, 20:40], y[..., 22:42, 20:40] = 0.6, 0.3
    got = calls.native(vsi, x, y, data_range=1.0)
    want = ns.reference(calls, vsi, x, y, data_range=1.0)
    assert abs(float(got) - float(want)) < 1e-6


def test_fallbacks(calls, device):
    ns.check_fallbacks(calls, vsi, device)


def test_nonfinite(calls, device):
    ns.check_nonfinite(calls, vsi, device)


def test_threads(calls, device):
    ns.check_threads(calls, vsi, device)


@pytest.mark.skipif("cuda" not in ns.DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("shape", [(1, 3, 300, 280), (3, 3, 97, 113)])
def test_work_memory_and_graph(calls, monkeypatch, device, shape):
    ns.check_work_memory(calls, monkeypatch, vsi, shape)
    ns.check_graph(calls, vsi, shape)
