"""NLPD's native kernels (csrc/iqa/nlpd.cu, .cpp) against the PyTorch path."""

import math

import pytest
import torch
from _pyramid_native import (DEVICES, DTYPES, Kernel, check_capture, check_dispatch,
                             check_odd_pixels, images, peak)

# small images clamp the number of levels, with a warning
pytestmark = pytest.mark.filterwarnings("ignore:nlpd:RuntimeWarning")


@pytest.fixture(params=DEVICES)
def k(request, monkeypatch):
    return Kernel("nlpd", request.param, monkeypatch)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [
    (1, 3, 128, 160), (2, 3, 97, 131), (3, 1, 66, 201), (1, 1, 203, 90)])
def test_matches_float64(k, shape, dtype):
    x, y = images(*shape, dtype, k.device)
    k.check(x, y, data_range=peak(x))


@pytest.mark.parametrize("scales", [1, 2, 6])
@pytest.mark.parametrize("size", [(8, 8), (8, 9), (9, 8), (9, 9), (15, 17), (16, 40)])
def test_small_sides(k, size, scales):
    x, y = images(1, 3, *size, device=k.device)
    k.check(x, y, data_range=1.0, scales=scales)


@pytest.mark.parametrize("width", [246, 251, 256, 258, 494, 501, 515])
def test_tile_seams(k, width):
    # the CUDA tiles own 244 columns each, the last one a few more
    x, y = images(1, 1, 70, width, torch.uint8, k.device)
    k.check(x, y, data_range=255.0, scales=3)


def test_identical_is_zero(k):
    for dtype in DTYPES:
        x, _ = images(2, 3, 97, 130, dtype, k.device)
        s = k.native(x, x.clone(), data_range=peak(x), reduction="none")
        assert torch.equal(s, torch.zeros_like(s))


@pytest.mark.parametrize("size", [(64, 64), (67, 71), (150, 530)])
def test_odd_pixels(k, size):
    s = check_odd_pixels(k, *size)
    assert s.isnan().all()
    # far out of range: neither the pixel nor its neighbourhood swamps the rest
    s = check_odd_pixels(k, *size, values=(300.0, 1e12, -3e30), tol=1e-4)
    assert torch.isfinite(s).all()


def test_nearly_identical(k):
    x, _ = images(1, 1, 96, 130, device=k.device)
    y = x + 1e-6 * torch.randn(x.shape, generator=torch.Generator().manual_seed(1)).to(k.device)
    assert 0 < k.check(x, y, tol=1e-2, data_range=1.0) < 1e-3
    y = x.clone()                     # one ulp in one pixel
    y[..., 40, 40] = torch.nextafter(y[..., 40, 40], y.new_tensor(2.0))
    assert 0 < k.native(x, y, data_range=1.0) < 1e-6


@pytest.mark.parametrize("data_range", [math.inf, 1e-40, 1e39])
def test_data_range_beyond_float32(k, data_range):
    x, y = images(1, 1, 64, 64, device=k.device)
    s = k.metric(x, y, data_range=data_range)
    assert k.calls == 0
    torch.testing.assert_close(s, k.torch(x, y, data_range=data_range), equal_nan=True)


def test_crop_and_luma(k):
    x, y = images(2, 3, 120, 141, torch.uint8, k.device)
    k.check(x, y, data_range=255.0, crop_border=5)
    k.check(x, y, data_range=255.0, crop_border=4, luma="matlab")


def test_dispatch(k):
    x, y = images(3, 3, 101, 120, torch.uint8, k.device)
    check_dispatch(k, x, y)


def test_side_under_eight_is_left_to_pytorch(k):
    x, y = images(1, 3, 7, 40, device=k.device)
    out = k.metric(x, y, data_range=1.0)
    assert k.calls == 0 and torch.isfinite(out)


def test_graph_capture(k):
    check_capture(k, *images(3, 3, 101, 520, torch.uint8, k.device))
