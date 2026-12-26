"""NLPD's native kernels (csrc/iqa/nlpd.cu, .cpp) against the PyTorch path."""

import pytest
import torch
from _pyramid_native import DEVICES, DTYPES, Kernel, check_capture, check_dispatch, images, peak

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
