"""adm_like's native kernels (csrc/iqa/adm_like.cu, .cpp) against the PyTorch path."""

import pytest
import torch
from _pyramid_native import DEVICES, DTYPES, Kernel, check_capture, check_dispatch, images, peak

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
def test_dispatch(k, wavelet):
    x, y = images(3, 3, 101, 120, torch.uint8, k.device)
    check_dispatch(k, x, y, wavelet=wavelet)


@pytest.mark.parametrize("wavelet", WAVELETS)
@pytest.mark.parametrize("size", [(101, 520), (96, 544)])
def test_graph_capture(k, wavelet, size):
    check_capture(k, *images(3, 3, *size, torch.uint8, k.device), wavelet=wavelet)
