"""GMSD / GMS kernels against the portable float64 path."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_analytics as fa
from frame_analytics import backend

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
U8, F16, BF16, F32 = torch.uint8, torch.float16, torch.bfloat16, torch.float32

pytestmark = pytest.mark.skipif(backend.load() is None, reason="no native kernels")


def pair(shape, dtype, device, seed=0, noise=0.05):
    g = torch.Generator().manual_seed(seed)
    x = torch.rand(shape, generator=g)
    x[..., : shape[-1] // 3] = 0.25          # a flat patch: zero gradient
    y = (x + noise * torch.randn(shape, generator=g)).clamp(0, 1)
    y[..., : shape[-1] // 6] = 0.25
    if dtype == U8:
        x, y = (x * 255).round(), (y * 255).round()
    return x.to(dtype).to(device), y.to(dtype).to(device), 255.0 if dtype == U8 else 1.0


def check(fn, x, y, L, tol, **kw):
    got = fn(x, y, data_range=L, backend_hint="native", **kw).cpu()
    want = fn(x.cpu().double(), y.cpu().double(), data_range=L, backend_hint="torch", **kw)
    assert got.dtype == torch.float64 and got.shape == want.shape
    assert float((got - want).abs().max()) <= tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32])
@pytest.mark.parametrize("shape", [(1, 3, 96, 128), (2, 1, 67, 131), (3, 2, 6, 6), (1, 1, 7, 41),
                                   (2, 3, 40, 2091), (1, 1, 300, 23)])
def test_matches_portable(device, dtype, shape):
    x, y, L = pair(shape, dtype, device)
    for down in (True, False):
        for red in ("mean", "none"):
            check(fa.gms, x, y, L, 1e-7, downsample=down, reduction=red)
            check(fa.gmsd, x, y, L, 3e-7, downsample=down, reduction=red)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, F32])
def test_every_width(device, dtype):
    for w in range(3, 36):
        x, y, L = pair((1, 1, 5, w), dtype, device, w)
        check(fa.gmsd, x, y, L, 3e-7, downsample=False)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32])
def test_identical_images(device, dtype):
    x, _, L = pair((2, 3, 91, 1111), dtype, device)
    # sizes N for which N * (1 / N) is not 1 in float64
    for v in (x, torch.zeros_like(x), x[:1, :, :64, :700], x[:1, :, :, :320], x[:1, :, :90, :333]):
        for down in (True, False):
            assert float(fa.gmsd(v, v.clone(), data_range=L, downsample=down)) == 0.0
            assert float(fa.gms(v, v.clone(), data_range=L, downsample=down)) == 1.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F32])
def test_batch_views_and_reporting_options(device, dtype):
    x, y, L = pair((3, 3, 93, 142), dtype, device)
    both = fa.gmsd(x, y, data_range=L, reduction="none")
    one = torch.stack([fa.gmsd(x[i:i + 1], y[i:i + 1], data_range=L) for i in range(3)])
    assert float((both - one).abs().max()) < 1e-10
    a, b = x[:1, :1], y[:1, :1]
    a1, b1 = (torch.cat([t.new_zeros(1), t.reshape(-1)])[1:].view_as(t) for t in (a, b))
    assert float(fa.gmsd(a1, b1, data_range=L)) == float(fa.gmsd(a.clone(), b.clone(), data_range=L))
    check(fa.gmsd, x[..., 5:-5, 5:-5], y[..., 5:-5, 5:-5], L, 3e-7)
    got = fa.gmsd(x, y, data_range=L, crop_border=5)
    assert float(got) == float(fa.gmsd(x[..., 5:-5, 5:-5], y[..., 5:-5, 5:-5], data_range=L))
    got = fa.gmsd(x, y, data_range=L, luma="bt601", crop_border=5)
    want = fa.gmsd(x, y, data_range=L, luma="bt601", crop_border=5, dtype=torch.float64)
    assert abs(float(got) - float(want)) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_extreme_ranges(device):
    x, y, _ = pair((1, 1, 40, 60), F32, device)
    for s in (1e-6, 1e3, 3e10):       # the last overflows a product of squares
        check(fa.gmsd, x * s, y * s, s, 1e-6)
    for kw in (dict(T=0.0), dict(eps=0.0), dict(T=1e-20, eps=1e-8)):
        check(fa.gms, x + 0.1 * torch.rand_like(x), y, 1.0, 1e-6, **kw)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_non_finite_image_scores_nan(device, bad):
    """It used to score 0, as if the images were equal."""
    x, y, _ = pair((3, 1, 70, 90), F32, device)
    x[1, 0, 33, 41] = bad
    for fn in (fa.gmsd, fa.gms):
        for down in (True, False):
            v = fn(x, y, downsample=down, reduction="none")
            assert v.isnan().tolist() == [False, True, False]
            assert fn(x, y, downsample=down).isnan()


@pytest.mark.parametrize("device", DEVICES)
def test_samples_far_outside_the_range(device):
    """The product of two squared gradients overflows float32."""
    x, y, _ = pair((3, 1, 70, 90), F32, device)
    x[1, 0, 33, 41] = 1e19
    y[2, 0, 10, 11] = x[2, 0, 10, 11] = 1e12
    for down in (True, False):
        for red in ("mean", "none"):
            check(fa.gms, x, y, 1.0, 1e-7, downsample=down, reduction=red)
            check(fa.gmsd, x, y, 1.0, 3e-7, downsample=down, reduction=red)
        # squares of the gradients still fit, their sums over 12 samples do not
        check(fa.gmsd, 6e18 * x[:1], 6e18 * y[:1], 1.0, 3e-7, downsample=down)


@pytest.mark.parametrize("device", DEVICES)
def test_float64_gradient_and_small_input(device):
    x, y, L = pair((1, 3, 48, 57), F32, device)
    want = fa.gms(x.cpu().double(), y.cpu().double(), data_range=L)
    assert abs(float(fa.gms(x.double(), y.double(), data_range=L)) - float(want)) < 1e-12
    a = y.clone().requires_grad_()
    fa.gms(x, a, data_range=L).backward()
    b = y.cpu().double().requires_grad_()
    fa.gms(x.cpu().double(), b, data_range=L, backend_hint="torch").backward()
    assert float((a.grad.cpu() - b.grad).abs().max()) < 1e-6 * max(1.0, float(b.grad.abs().max()) * 10)
    with pytest.raises(ValueError):
        fa.gmsd(x[..., :5, :5], y[..., :5, :5])
