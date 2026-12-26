"""The LPIPS kernels (csrc/iqa/lpips.cu, lpips.cpp) against the PyTorch path in
float64, and which calls they may and may not serve."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import _iqa_native, perceptual

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = 1.7e-07          # float32 PyTorch is within 1e-7 of float64 on these
TOL_TINY = 5e-07       # few positions to average over: the documented tolerance


def _pair(n, h, w, c=3, seed=0, sigma=0.05):
    g = torch.Generator().manual_seed(seed)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    ramp = 7 * torch.linspace(0, 1, w).view(1, 1, 1, w) + 4 * torch.linspace(0, 1, h).view(1, 1, h, 1)
    x = 0.5 + 0.3 * torch.sin(ramp + ph) + 0.15 * torch.rand((n, c, h, w), generator=g)
    x = x.clamp_(0, 1)
    return x, (x + sigma * torch.randn((n, c, h, w), generator=g)).clamp_(0, 1)


def _u8(*ts):
    return [(t * 255).round().byte() for t in ts]


def _truth(x, y, **kw):
    with _iqa_native.disabled():
        return fa.lpips(x.double().cpu(), y.double().cpu(), dtype=torch.float64,
                        reduction="none", **kw)


@pytest.fixture(params=DEVICES)
def dev(request):
    if not _iqa_native.available(torch.empty(1, device=request.param)):
        pytest.skip("no kernel library")
    if request.param == "cuda" and torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("needs FP16 tensor cores that take FP32 sums")
    return request.param


@pytest.fixture
def only_native(monkeypatch):
    def no(self, x):
        raise AssertionError("fell back to PyTorch")
    monkeypatch.setattr(perceptual._LpipsNet, "features", no)


@pytest.fixture
def never_native(monkeypatch):
    def no(*a):
        raise AssertionError("called the kernel")
    monkeypatch.setattr(perceptual, "_native", no)


def _check(dev, x, y, **kw):
    """The kernel's scores for x, y are the float64 ones."""
    want = _truth(x, y, **kw)
    seen = []
    real = perceptual._native
    try:
        perceptual._native = lambda *a: seen.append(real(*a)) or seen[-1]
        got = fa.lpips(x.to(dev), y.to(dev), reduction="none", **kw)
    finally:
        perceptual._native = real
    assert len(seen) == 1 and seen[0] is not None, "the kernel did not run"
    assert got.dtype == torch.float32 and got.device.type == dev and got.shape == want.shape
    tol = TOL if min(x.shape[-2:]) - 2 * kw.get("crop_border", 0) >= 80 else TOL_TINY
    assert (got.double().cpu() - want).abs().max() < tol
    return got


# minimum size, sizes around the 4-, 6- and 12-cell tiles, thin images
@pytest.mark.parametrize("h,w", [(32, 32), (33, 47), (35, 64), (64, 35), (97, 131), (103, 200),
                                 (224, 224), (257, 391), (40, 900), (900, 40)])
def test_sizes(dev, h, w):
    _check(dev, *_u8(*_pair(1, h, w, seed=h * w)), data_range=255.0)


@pytest.mark.parametrize("h,w", [(32, 32), (40, 48), (64, 64)])
def test_many_tiny_images(dev, h, w):
    """Strong blur on noise is the hardest case for the split and transformed
    sums; no image of a large batch may leave the tolerance."""
    x, _ = _pair(100, h, w, seed=3)
    y = torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    _check(dev, *_u8(x, y), data_range=255.0)


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_dtypes(dev, dtype):
    x, y = _pair(2, 120, 151)
    if dtype == torch.uint8:
        _check(dev, *_u8(x, y), data_range=255.0)
    else:
        _check(dev, x.to(dtype), y.to(dtype), data_range=1.0)


@pytest.mark.parametrize("scale", [1e-3, 40.0, 1e4])
def test_values_outside_the_range(dev, scale):
    """Nothing in the split-precision products may overflow or lose digits."""
    x, y = _pair(1, 96, 110)
    want = _truth(x * scale, y * scale, data_range=1.0)
    with _iqa_native.disabled():
        ref = fa.lpips((x * scale).to(dev), (y * scale).to(dev), data_range=1.0, reduction="none")
    got = fa.lpips((x * scale).to(dev), (y * scale).to(dev), data_range=1.0, reduction="none")
    err = float((ref.double().cpu() - want).abs().max())
    assert (got.double().cpu() - want).abs().max() < max(TOL, 4 * err)


def test_options(dev):
    x, y = _u8(*_pair(2, 140, 133))
    _check(dev, x, y, data_range=255.0, crop_border=7)
    _check(dev, x, y, data_range=255.0, luma="matlab")
    _check(dev, x[:, :1], y[:, :1], data_range=255.0)


def test_views(dev):
    """Strided and permuted views are read in place or copied, never misread."""
    x, y = _u8(*_pair(2, 100, 120))
    _check(dev, x[:, :, 3:91, 5:111], y[:, :, 3:91, 5:111], data_range=255.0)
    hwc = [t.permute(0, 2, 3, 1).contiguous().permute(0, 3, 1, 2) for t in (x, y)]
    _check(dev, *hwc, data_range=255.0)
    _check(dev, x.flip(1), y.flip(1), data_range=255.0)


def test_identical_is_zero(dev, only_native):
    x, y = _pair(2, 130, 99)
    for t in (x, _u8(x)[0], torch.zeros_like(x), torch.ones_like(x)):
        L = 255.0 if t.dtype == torch.uint8 else 1.0
        assert fa.lpips(t.to(dev), t.clone().to(dev), data_range=L, reduction="none").tolist() == [0.0, 0.0]


def test_batch_matches_single(dev, only_native):
    """More images than one pass takes: every score is the image's own."""
    n = 40
    x, y = (t.to(dev) for t in _u8(*_pair(n, 256, 256)))
    many = fa.lpips(x, y, data_range=255.0, reduction="none")
    one = torch.cat([fa.lpips(x[i:i + 1], y[i:i + 1], data_range=255.0, reduction="none")
                     for i in (0, 1, 17, n - 1)])
    assert (many[[0, 1, 17, n - 1]] - one).abs().max() < TOL


def test_large_image_in_bands(dev):
    """Taller than what is processed at a time, on either device."""
    x, y = _u8(*_pair(1, 2900, 2200))
    with _iqa_native.disabled():
        want = fa.lpips(x.to(dev), y.to(dev), data_range=255.0)
    got = fa.lpips(x.to(dev), y.to(dev), data_range=255.0)
    assert abs(float(got) - float(want)) < 2 * TOL


def test_reductions(dev, only_native):
    x, y = (t.to(dev) for t in _u8(*_pair(3, 80, 90)))
    each = fa.lpips(x, y, data_range=255.0, reduction="none")
    mean = fa.lpips(x, y, data_range=255.0)
    assert each.shape == (3,) and mean.shape == ()
    assert float(mean) == pytest.approx(float(each.mean()), abs=1e-7)


def test_concurrent_callers(dev, only_native):
    """The CPU kernel keeps one buffer between calls; two callers never share it."""
    from concurrent.futures import ThreadPoolExecutor
    pairs = [[t.to(dev) for t in _u8(*_pair(1, 200 + 8 * i, 300, seed=i))] for i in range(4)]
    want = [float(fa.lpips(x, y, data_range=255.0)) for x, y in pairs]
    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(lambda i: float(fa.lpips(*pairs[i % 4], data_range=255.0)), range(40)))
    assert got == [want[i % 4] for i in range(40)]


def test_nan_reaches_the_score(dev, only_native):
    x, y = _pair(1, 96, 96)
    x[0, 1, 40, 50] = float("nan")
    assert torch.isnan(fa.lpips(x.to(dev), y.to(dev), data_range=1.0))


def test_calls_left_to_pytorch(dev, never_native):
    x, y = (t.to(dev) for t in _pair(1, 64, 72))
    fa.lpips(x.double(), y.double(), data_range=1.0)
    fa.lpips(x, y, data_range=1.0, dtype=torch.float64)
    assert fa.lpips(x, y, data_range=1.0, return_map=True).shape == (1, 1, 64, 72)
    x.requires_grad_(True)
    fa.lpips(x, y, data_range=1.0).backward()
    assert x.grad is not None and bool(x.grad.abs().sum() > 0)
    with torch.no_grad(), _iqa_native.disabled():
        fa.lpips(x, y, data_range=1.0)


def test_other_weights_use_pytorch(dev, monkeypatch, tmp_path):
    """FA_LPIPS_WEIGHTS may name a trunk of another shape."""
    blob = torch.load(fa.lpips_weights_path(), weights_only=False)
    blob["channels"] = blob["channels"][:4]
    for k in ("pool_before", "trunk", "lin"):
        blob[k] = blob[k][:4]
    torch.save(blob, tmp_path / "w.pt")
    monkeypatch.setenv("FA_LPIPS_WEIGHTS", str(tmp_path / "w.pt"))
    monkeypatch.setattr(perceptual, "_cache", {})
    x, y = _pair(1, 64, 64)
    got = fa.lpips(x.to(dev), y.to(dev), data_range=1.0)
    want = fa.lpips(x.double().to(dev), y.double().to(dev), data_range=1.0)
    assert abs(float(got) - float(want)) < 5e-7
