"""MS-GMSD's native kernels (csrc/iqa/ms_gmsd.cu, .cpp) against the PyTorch path."""

import pytest
import torch
from _pyramid_native import (DEVICES, DTYPES, Kernel, check_capture, check_dispatch,
                             check_odd_pixels, images, peak)


@pytest.fixture(params=DEVICES)
def k(request, monkeypatch):
    return Kernel("ms_gmsd", request.param, monkeypatch)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [
    (1, 3, 128, 160), (2, 3, 97, 131), (3, 1, 68, 202), (1, 1, 203, 90)])
def test_matches_float64(k, shape, dtype):
    x, y = images(*shape, dtype, k.device)
    k.check(x, y, data_range=peak(x))


@pytest.mark.parametrize("downsample", [True, False])
@pytest.mark.parametrize("scales", [1, 2, 3, 5])
def test_every_side_parity(k, scales, downsample):
    # from the smallest side a scale count allows; few samples, so the
    # deviation is worse conditioned than on an image
    lo = 3 * (2 if downsample else 1) << (scales - 1)
    w = [0.3, 0.9, 0.5, 0.2, 0.7][:scales]
    for i in range(6):
        x, y = images(1, 1, lo + i, lo + (3 * i) % 7, device=k.device, seed=i)
        k.check(x, y, tol=5e-5, data_range=1.0, weights=w, downsample=downsample)


@pytest.mark.parametrize("width", [502, 504, 505, 508, 509, 511])
def test_tile_seams(k, width):
    # the CUDA tiles own 504 columns each
    x, y = images(1, 1, 70, width, torch.uint8, k.device)
    k.check(x, y, data_range=255.0)


def test_options(k):
    x, y = images(2, 3, 90, 109, device=k.device)
    k.check(x, y, data_range=1.0, T=0.01, eps=1e-8)
    k.check(x, y, data_range=1.0, eps=0.0)


def test_identical_is_zero(k):
    for dtype in DTYPES:
        x, _ = images(2, 3, 97, 130, dtype, k.device)
        s = k.native(x, x.clone(), data_range=peak(x), reduction="none")
        assert torch.equal(s, torch.zeros_like(s))


def test_single_sample_has_no_deviation(k):
    x, y = images(2, 1, 6, 6, device=k.device)
    s = k.native(x, y, data_range=1.0, weights=(1.0,), reduction="none")
    assert torch.equal(s, torch.zeros_like(s))


@pytest.mark.parametrize("size", [(64, 64), (67, 71), (150, 530)])
def test_nonfinite_pixels(k, size):
    # not a perfect 0, from neither path; an odd side's last row is never read
    s = check_odd_pixels(k, *size)
    assert s.isnan().all() if size[0] % 2 == 0 else s.isnan().any()
    assert check_odd_pixels(k, *size, downsample=False).isnan().all()


def test_huge_samples(k):
    # squared gradients just inside float32
    x = (images(1, 1, 24, 24, device=k.device)[0] > 0.5).float().repeat_interleave(4, -1) * 3e18
    y = x.roll(1, -1) * 0.5
    k.check(x, y, data_range=3e18, weights=(1.0,), downsample=False)


@pytest.mark.parametrize("kw", [dict(T=0.0, eps=0.0), dict(eps=-1.0), dict(T=1e60)])
def test_undefined_constants(k, kw):
    # 0 / 0, no root, out of range: a NaN, like the PyTorch path
    x = torch.zeros((1, 1, 64, 64), device=k.device)
    assert k.metric(x, x.clone(), data_range=1.0, **kw).isnan()


def test_crop_and_luma(k):
    x, y = images(2, 3, 120, 141, torch.uint8, k.device)
    k.check(x, y, data_range=255.0, crop_border=5)
    k.check(x, y, data_range=255.0, crop_border=4, luma="matlab")


def test_dispatch(k):
    x, y = images(3, 3, 101, 120, torch.uint8, k.device)
    check_dispatch(k, x, y)


def test_graph_capture(k):
    check_capture(k, *images(3, 3, 101, 520, torch.uint8, k.device))
