"""adm_like's native kernels (csrc/iqa/adm_like.cu, .cpp) against the PyTorch path."""

import pytest
import torch
from _pyramid_native import (DEVICES, DTYPES, Kernel, check_capture, check_dispatch,
                             check_odd_pixels, images, peak)

from frame_analytics import adm

WAVELETS = ["haar", "db2_like"]


@pytest.fixture(params=DEVICES)
def k(request, monkeypatch):
    return Kernel("adm_like", request.param, monkeypatch)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [
    (1, 3, 128, 160), (2, 3, 97, 131), (3, 1, 68, 202), (1, 1, 203, 90)])
def test_matches_float64(k, shape, dtype, wavelet):
    x, y = images(*shape, dtype, k.device)
    k.check(x, y, data_range=peak(x), wavelet=wavelet)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("scales", [1, 2, 3, 5])
def test_every_side_parity(k, scales, wavelet):
    # from the smallest side a scale count allows
    lo = 1 << scales
    for i in range(9):
        x, y = images(1, 1, lo + i, lo + (5 * i) % 9, device=k.device, seed=i)
        k.check(x, y, data_range=1.0, scales=scales, wavelet=wavelet)


@pytest.mark.parametrize("width", [492, 500, 501, 503, 504, 511])
def test_tile_seams(k, width):
    # the db2 CUDA tiles own 500 columns each
    x, y = images(1, 1, 70, width, torch.uint8, k.device)
    k.check(x, y, data_range=255.0, wavelet="db2_like")


@pytest.mark.parametrize("wavelet", WAVELETS)
def test_options(k, wavelet):
    x, y = images(2, 3, 90, 109, device=k.device)
    k.check(x, y, data_range=1.0, wavelet=wavelet, scales=3, thresholds=[0.01, 0.03, 0.002],
            weights=[0.2, 0.5, 0.9], csf=(0.2, 0.5, 0.9))
    k.check(x, y, data_range=1.0, wavelet=wavelet, thresholds=0.02, weights=2.0)


@pytest.mark.parametrize("wavelet", WAVELETS)
def test_identical_is_one(k, wavelet):
    for dtype in DTYPES:
        x, _ = images(2, 3, 97, 130, dtype, k.device)
        s = k.native(x, x.clone(), data_range=peak(x), wavelet=wavelet, reduction="none")
        assert torch.equal(s, torch.ones_like(s))


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("size", [(64, 64), (67, 71), (150, 530)])
def test_nonfinite_pixels(k, size, wavelet):
    # an infinity in x has lost everything around it; a NaN of y counts only
    # where x has detail to lose
    check_odd_pixels(k, *size, wavelet=wavelet)


def test_huge_pixels(k):
    # detail above 2^126, where 1 / v is a subnormal
    check_odd_pixels(k, 67, 71, values=(1e38, -1.5e38), tol=1e-5)


@pytest.mark.parametrize("wavelet", WAVELETS)
def test_tiny_data_range(k, wavelet):
    # an eps below float32's normal range
    x = images(1, 1, 64, 70, device=k.device)[0] * 1e-37
    kw = dict(data_range=1e-37, wavelet=wavelet)
    assert k.metric(x, x.clone(), **kw) == 1
    torch.testing.assert_close(k.metric(x, x * 0.5, **kw), k.torch(x, x * 0.5, **kw))


def test_csf_is_for_db2_alone(k):
    x, y = images(1, 1, 64, 70, device=k.device)
    assert k.native(x, y, data_range=1.0, csf=(1, 2)) == k.native(x, y, data_range=1.0)
    with pytest.raises(ValueError, match="csf needs 3"):
        k.metric(x, y, data_range=1.0, csf=(1, 2), wavelet="db2_like")


def test_module_constants_may_change(k, monkeypatch):
    x, y = images(1, 1, 64, 70, device=k.device)
    for wavelet in WAVELETS:
        k.check(x, y, data_range=1.0, wavelet=wavelet)
    monkeypatch.setattr(adm, "ADM_LIKE_WEIGHTS", (0.7, 0.1, 0.2, 0.4))
    for wavelet in WAVELETS:
        k.check(x, y, data_range=1.0, wavelet=wavelet)
    before = k.metric(x, y, data_range=1.0, wavelet="db2_like")
    monkeypatch.setattr(adm, "DB2_DEC_LO", (0.0, 0.5, 0.5, 0.0))
    after = k.metric(x, y, data_range=1.0, wavelet="db2_like")
    assert abs(after - before) > 1e-3
    assert after == k.torch(x, y, data_range=1.0, wavelet="db2_like")


@pytest.mark.parametrize("wavelet", WAVELETS)
def test_dispatch(k, wavelet):
    x, y = images(3, 3, 101, 120, torch.uint8, k.device)
    check_dispatch(k, x, y, wavelet=wavelet)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("size", [(101, 520), (96, 544)])
def test_graph_capture(k, wavelet, size):
    check_capture(k, *images(3, 3, *size, torch.uint8, k.device), wavelet=wavelet)
