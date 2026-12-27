"""SR-SIM / SR-SIMc kernels against the PyTorch formulation in float64."""

from __future__ import annotations

import pytest
import torch

import native_spectral as ns
from frame_analytics import srsim, srsimc

BOTH = pytest.mark.parametrize("fn", [srsim, srsimc])


@pytest.fixture(params=ns.DEVICES)
def device(request):
    return request.param


@pytest.fixture
def calls(monkeypatch, device):
    return ns.Calls(monkeypatch, device)


# saliency maps of 64 x 64, with prime, composite and odd sides; the bilinear
# resize of tiny pictures; one row, one column
@BOTH
@pytest.mark.parametrize("hw", [(256, 256), (47, 61), (122, 150), (90, 700), (13, 16), (12, 15), (3, 9),
                                (2, 2), (1, 9), (9, 1), (24, 404)])
def test_sizes(calls, device, fn, hw):
    ns.check(calls, fn, (2, 3) + hw, device)


@BOTH
# box mean by 2, 4 and 5, edges repeated: by 5 a window can end four columns past the picture
@pytest.mark.parametrize("hw", [(401, 386), (1078, 1917), (1300, 1301)])
def test_downsampled(calls, device, fn, hw):
    ns.check(calls, fn, (1, 3) + hw, device, torch.uint8)


@BOTH
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_dtypes(calls, device, fn, dtype):
    ns.check(calls, fn, (1, 3, 70, 66), device, dtype)


@BOTH
def test_no_downsample(calls, device, fn):
    ns.check(calls, fn, (1, 3, 400, 420), device, torch.uint8, downsample=False)


@BOTH
def test_gray_and_luma(calls, device, fn):
    ns.check(calls, fn, (2, 1, 60, 77), device, torch.uint8)
    for luma in ("bt601", "bt709", "matlab"):
        ns.check(calls, fn, (1, 3, 60, 77), device, torch.uint8, luma=luma, crop_border=3)
        ns.check(calls, fn, (1, 3, 60, 77), device, luma=luma)


@pytest.mark.parametrize("weight", [0.0, 0.4, 2.0])
def test_chroma_weight(calls, device, weight):
    x, y, L, got = ns.check(calls, srsimc, (1, 3, 80, 77), device, torch.uint8, chroma_weight=weight)
    plain = calls.native(srsim, x, y, data_range=L, reduction="none")
    assert (abs(float(got) - float(plain)) < 1e-12) == (weight == 0.0)


def test_chroma_weight_nan(calls, device):
    x, y, L = ns.make_pair((1, 3, 40, 44), device)
    with torch.no_grad():
        assert srsimc(x, y, data_range=L, chroma_weight=float("nan")).isnan()


# spectra whose squares leave the range of float32; almost nothing but C in one image
@BOTH
@pytest.mark.parametrize("gains, tol", [((1e-40, 1e-40), 3e-4), ((1e18, 1e18), 1e-6), ((1.0, 1e4), 1e-6)])
def test_gain(calls, device, fn, gains, tol):
    x, y, L = ns.make_pair((1, 3, 90, 110), device)
    x, y = x * gains[0], y * gains[1]
    got = calls.native(fn, x, y, data_range=L)
    want = ns.reference(calls, fn, x, y, data_range=L)
    assert abs(float(got) - float(want)) < tol


@BOTH
def test_batch(calls, device, fn):
    ns.check_batch(calls, fn, (5, 3, 60, 52), device)


@BOTH
def test_views(calls, device, fn):
    ns.check_views(calls, fn, device)


@BOTH
def test_identity(calls, device, fn):
    x, _, _ = ns.make_pair((2, 3, 80, 75), device)
    ones = torch.ones(2, dtype=torch.float64, device=device)
    assert torch.equal(calls.native(fn, x, x.clone(), data_range=1.0, reduction="none"), ones)
    flat = torch.full((2, 3, 80, 75), 0.5, device=device)
    assert torch.equal(calls.native(fn, flat, flat.clone(), data_range=1.0, reduction="none"), ones)


def test_one_pixel_and_fallbacks(calls, device):
    ns.check_fallbacks(calls, srsim, device)
    ns.check_fallbacks(calls, srsimc, device)
    x, y, L = ns.make_pair((1, 3, 1, 1), device)              # PyTorch's, silently or not
    with pytest.warns(RuntimeWarning, match="SR-SIM"), torch.no_grad():
        got = srsim(x, y, data_range=L)
    assert float(got) == float(calls.torch(srsim, x, y, data_range=L))


@BOTH
def test_nonfinite(calls, device, fn):
    ns.check_nonfinite(calls, fn, device)


def test_threads(calls, device):
    ns.check_threads(calls, srsim, device)


@pytest.mark.skipif("cuda" not in ns.DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("shape", [(1, 3, 1080, 1920), (3, 3, 97, 113)])
def test_work_memory_and_graph(calls, monkeypatch, device, shape):
    ns.check_work_memory(calls, monkeypatch, srsimc, shape)
    ns.check_graph(calls, srsimc, shape)
