"""MSE, PSNR, L1, Charbonnier and Huber kernels against exact float64 sums."""
from __future__ import annotations

import math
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


def pair(shape, dtype, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    if dtype == U8:      # every difference up to 255 occurs
        x = torch.randint(0, 256, shape, generator=g)
        y = torch.where(torch.rand(shape, generator=g) < 0.7,
                        (x + torch.randint(-6, 7, shape, generator=g)).clamp(0, 255),
                        torch.randint(0, 256, shape, generator=g))
    else:
        x = torch.rand(shape, generator=g)
        y = x + 0.2 * torch.randn(shape, generator=g)
    return x.to(dtype).to(device), y.to(dtype).to(device)


def huber(d, delta):
    return torch.where(d <= delta, 0.5 * d * d, delta * (d - 0.5 * delta))


CASES = {
    "mse": (fa.mse, {}, lambda d: d * d),
    "l1": (fa.l1, {}, lambda d: d),
    "charbonnier": (fa.charbonnier, {}, lambda d: (d * d + 1e-6).sqrt()),
    "charbonnier_wide": (fa.charbonnier, {"eps": 2.5}, lambda d: (d * d + 6.25).sqrt()),
    "huber": (fa.huber, {}, lambda d: huber(d, 1.0)),
    "huber_7.3": (fa.huber, {"delta": 7.3}, lambda d: huber(d, 7.3)),
    "huber_0.05": (fa.huber, {"delta": 0.05}, lambda d: huber(d, 0.05)),
    "huber_90": (fa.huber, {"delta": 90.0}, lambda d: huber(d, 90.0)),
    "huber_300": (fa.huber, {"delta": 300.0}, lambda d: huber(d, 300.0)),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32, torch.float64])
@pytest.mark.parametrize("name", CASES)
def test_matches_exact_sum(device, dtype, name):
    fn, kw, term = CASES[name]
    for shape in ((2, 3, 97, 131), (1, 1, 1, 1), (3, 1, 7, 9), (1, 3, 256, 257)):
        x, y = pair(shape, dtype, device)
        want = term((x.cpu().double() - y.cpu().double()).abs()).mean(dim=(1, 2, 3))
        got = fn(x, y, reduction="none", **kw).cpu()
        assert got.shape == want.shape
        assert float(((got - want) / want.clamp_min(1e-12)).abs().max()) < 1e-6
        got = fn(x, y, **kw).cpu()
        assert abs(float(got) - float(want.mean())) <= 1e-6 * float(want.mean()) + 1e-12


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32])
def test_any_start_address(device, dtype):
    """Images that start and end off the kernels' 16-byte load boundary."""
    for n, size in ((1, 5), (3, 11), (2, 16), (3, 4099), (70, 33)):
        x, y = pair((n, 1, 1, size), dtype, device, size)
        for ox, oy in ((0, 0), (1, 1), (7, 7), (15, 15), (16, 0), (3, 8)):
            a, b = (torch.cat([t.new_zeros(o), t.reshape(-1)])[o:].view_as(t)
                    for t, o in ((x, ox), (y, oy)))
            for fn, kw, term in CASES.values():
                want = term((x.cpu().double() - y.cpu().double()).abs()).mean(dim=(1, 2, 3))
                got = fn(a, b, reduction="none", **kw).cpu()
                assert float(((got - want) / want.clamp_min(1e-12)).abs().max()) < 1e-6


@pytest.mark.parametrize("device", DEVICES)
def test_uint8_sums_are_exact(device):
    x, y = pair((1, 3, 541, 963), U8, device)
    d = (x.cpu().long() - y.cpu().long()).abs()
    n = d.numel()
    assert float(fa.mse(x, y)) == int((d * d).sum()) / n
    assert float(fa.l1(x, y)) == int(d.sum()) / n
    if device == "cpu":
        want = (0.5 * int((d[d <= 3] ** 2).sum()) + 3.0 * int(d[d > 3].sum()) - 4.5 * int((d > 3).sum())) / n
        assert float(fa.huber(x, y, delta=3.0)) == want


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, F32])
def test_identical_and_portable_agree(device, dtype):
    x, _ = pair((2, 3, 65, 77), dtype, device)
    assert float(fa.mse(x, x.clone())) == float(fa.l1(x, x.clone())) == float(fa.huber(x, x.clone())) == 0.0
    assert math.isinf(float(fa.psnr(x, x.clone(), data_range=255.0)))
    a = x.float()
    portable = float(torch.sqrt((a - a) ** 2 + 1e-6).sum(dtype=torch.float64) / a.numel())
    assert float(fa.charbonnier(x, x.clone())) == pytest.approx(portable, rel=1e-15)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F32])
def test_views_and_reporting_options(device, dtype):
    x, y = pair((2, 3, 83, 91), dtype, device)
    for fn in (fa.mse, fa.l1, fa.charbonnier, fa.huber):
        a, b = x[:1, :1], y[:1, :1]
        a1, b1 = (torch.cat([t.new_zeros(1), t.reshape(-1)])[1:].view_as(t) for t in (a, b))
        assert float(fn(a1, b1)) == pytest.approx(float(fn(a.clone(), b.clone())), rel=1e-12)
        assert float(fn(x, y, crop_border=3)) == pytest.approx(
            float(fn(x[..., 3:-3, 3:-3].clone(), y[..., 3:-3, 3:-3].clone())), rel=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_infinite_and_nan_samples(device):
    """An infinite error is infinite, not NaN, and stays in its own image."""
    x, y = pair((4, 1, 40, 50), F32, device)
    x[1, 0, 7, 9], y[2, 0, 7, 9] = float("inf"), float("nan")
    for fn in (fa.mse, fa.l1, fa.charbonnier, fa.huber):
        v = fn(x, y, reduction="none")
        assert v.isinf().tolist() == [False, True, False, False]
        assert v.isnan().tolist() == [False, False, True, False]
        assert float(fn(x[:2], y[:2])) == math.inf
    assert float(fa.psnr(x[1:2], y[1:2], data_range=1.0)) == -math.inf
    rgb, other = pair((1, 3, 40, 50), F32, device)
    rgb[0, 1, 5, 5] = float("inf")
    assert float(fa.mse(rgb, other, luma="bt601")) == math.inf


@pytest.mark.parametrize("device", DEVICES)
def test_out_dtype(device):
    x, y = pair((2, 3, 20, 30), F32, device)
    for fn in (fa.mse, fa.psnr, fa.l1, fa.charbonnier, fa.huber):
        for a, b in ((x, y), (x[..., 1:], y[..., 1:])):      # and a view
            for dt in (F32, torch.float64):
                assert fn(a, b, out_dtype=dt).dtype == dt
                assert fn(a, b, out_dtype=dt, reduction="none").dtype == dt


@pytest.mark.parametrize("device", DEVICES)
def test_empty_batch_is_quiet(device, monkeypatch):
    monkeypatch.setattr(backend, "_warn_once", lambda exc: pytest.fail(repr(exc)))
    x = torch.zeros(0, 3, 32, 32, device=device)
    for fn in (fa.mse, fa.psnr, fa.l1, fa.ssim):
        assert fn(x, x).isnan()


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_still_flow(device):
    x, y = pair((1, 3, 33, 37), F32, device)
    for fn in (fa.mse, fa.l1, fa.charbonnier, fa.huber):
        a = y.clone().requires_grad_()
        fn(x, a).backward()
        b = y.cpu().double().requires_grad_()
        fn(x.cpu().double(), b).backward()
        assert float((a.grad.cpu() - b.grad).abs().max()) < 1e-6 / 100
