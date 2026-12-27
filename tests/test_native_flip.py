"""The native FLIP kernels against the PyTorch path in float64."""

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = 3e-6


@pytest.fixture(params=DEVICES)
def dev(request):
    if not _iqa_native.available(torch.zeros(1, device=request.param)):
        pytest.skip("no image-metric kernels")
    return request.param


@pytest.fixture(autouse=True)
def eager(monkeypatch):
    """No torch.compile for the reference: every shape here is a new one."""
    monkeypatch.setattr(fa.functional, "_COMPILE_ENABLED", False)


@pytest.fixture
def kernel_calls(monkeypatch):
    """Names of the kernels that ran."""
    seen, call = [], _iqa_native.call

    def counted(t, name, sig, *args):
        call(t, name, sig, *args)
        seen.append(name)

    monkeypatch.setattr(_iqa_native, "call", counted)
    return seen


def images(shape, seed=0, dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    n, c, h, w = shape
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    x = 0.5 + 0.35 * torch.sin(9 * xx + 7 * yy + 2 * ph)
    x = (x + 0.1 * torch.rand(shape, generator=g)).clamp(0, 1)
    y = (0.95 * x + 0.05 * torch.randn(shape, generator=g)).clamp(0, 1)
    if dtype is torch.uint8:
        x, y = (x * 255).round().byte(), (y * 255).round().byte()
    return x.to(device, dtype), y.to(device, dtype)


def ref(x, y, **kw):
    """The PyTorch path in float64."""
    with _iqa_native.disabled():
        return fa.flip(x, y, dtype=torch.float64, **kw)


def check(x, y, tol=TOL, **kw):
    kw = dict(dict(data_range=1.0 if x.is_floating_point() else 255.0, reduction="none"), **kw)
    out, want = fa.flip(x, y, **kw), ref(x, y, **kw)
    assert out.shape == want.shape and out.dtype == want.dtype == torch.float64
    assert out.device == x.device
    assert ((out - want).abs() <= tol * want.abs().clamp_min(0.01)).all(), (out, want)
    return out


# smallest, one strip and its neighbours, odd, wide, tall
@pytest.mark.parametrize("hw", [(1, 1), (1, 40), (40, 1), (2, 3), (5, 70), (31, 33), (32, 64), (33, 95), (150, 97), (301, 34)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_sizes(dev, kernel_calls, hw, dtype):
    check(*images((2, 3, *hw), sum(hw), dtype, dev))
    assert set(kernel_calls) == {"flip"}


# each radius class of the CUDA kernel, and past the last one
@pytest.mark.parametrize("ppd", [20.0, 67.0, 80.0, 110.0, 140.0, 200.0])
def test_viewing_distance(dev, kernel_calls, ppd):
    check(*images((1, 3, 200, 219), 4, torch.uint8, dev), pixels_per_degree=ppd)
    assert kernel_calls or (dev == "cuda" and ppd > 148)


@pytest.mark.parametrize("kw", [dict(exposure=1.5), dict(exposure=-2.0), dict(eps=1e-6),
                                dict(data_range=200.0)], ids=str)
def test_options(dev, kernel_calls, kw):
    check(*images((1, 3, 120, 91), 4, torch.uint8, dev), **kw)
    assert set(kernel_calls) == {"flip"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half(dev, kernel_calls, dtype):
    check(*images((1, 3, 90, 131), 3, dtype, dev))
    assert set(kernel_calls) == {"flip"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["f32", "f16"])
@pytest.mark.parametrize("ppd", [67.0, 130.0])
def test_nan(dev, kernel_calls, ppd, dtype):
    """NaN spreads as far as the filters reach, and those pixels count 0; an
    infinity is clipped."""
    x, y = images((3, 3, 150, 171), 8, dtype, dev)
    x[0, 1, 0, 0] = y[0, 2, 70, 63] = y[0, 0, 71, 64] = x[2, 0, 149, 170] = float("nan")
    x[1, 0, 20, 30], y[1, 1, 90, 90] = float("inf"), -float("inf")
    check(x, y, tol=TOL if dtype is torch.float32 else 2 * TOL, ppd=ppd)
    assert set(kernel_calls) == {"flip"}


def test_all_nan(dev, kernel_calls):
    x, y = images((1, 3, 40, 71), 8, torch.float32, dev)
    assert fa.flip(torch.full_like(x, float("nan")), y) == 0
    assert kernel_calls


def test_flat_colours(dev, kernel_calls):
    """On a flat area the edge and point filters give 0, not a rounding error, of
    which the metric would take the root."""
    g = torch.Generator().manual_seed(2)
    a, b = torch.rand(2, 200, 3, 1, 1, generator=g).expand(-1, -1, -1, 9, 11).to(dev)
    kw = dict(data_range=1.0, reduction="none")
    out, want = fa.flip(a, b, **kw), ref(a, b, **kw)
    assert (out - want).abs().max() < 2e-6
    a, b = (a * 255).byte(), (b * 255).byte()
    assert (fa.flip(a, b, reduction="none") - ref(a, b, reduction="none")).abs().max() < 2e-6
    assert torch.equal(fa.flip(a, a.clone(), reduction="none"), torch.zeros_like(out))
    assert kernel_calls


def test_identity(dev, kernel_calls):
    for dtype in (torch.uint8, torch.float32):
        x, _ = images((2, 3, 150, 171), 5, dtype, dev)
        out = fa.flip(x, x.clone(), reduction="none")
        assert torch.equal(out, torch.zeros(2, dtype=torch.float64, device=dev))
    assert kernel_calls


def test_symmetric_in_the_images(dev):
    x, y = images((1, 3, 75, 90), 6, torch.uint8, dev)
    a, b = fa.flip(x, y), fa.flip(y, x)
    assert abs(a - b) <= TOL * a


def test_layouts(dev, kernel_calls):
    """Views that start and stride anywhere score like their packed copies."""
    for dtype in (torch.uint8, torch.float32):
        x, y = images((2, 3, 101, 140), 7, dtype, dev)
        for cut in (slice(0, 128), slice(1, 129), slice(2, 101), slice(3, 131)):
            a = fa.flip(x[..., 5:, cut], y[..., 5:, cut], reduction="none")
            b = fa.flip(x[..., 5:, cut].clone(), y[..., 5:, cut].clone(), reduction="none")
            assert ((a - b).abs() <= 1e-12 * b).all()      # another order of summation
        a = fa.flip(x.flip(1), y.flip(1), reduction="none")
        assert (a > 0).all()
    assert set(kernel_calls) == {"flip"}


def test_reductions_and_batches(dev):
    x, y = images((3, 3, 70, 83), 9, torch.float32, dev)
    each = fa.flip(x, y, reduction="none")
    assert each.shape == (3,) and each.dtype == torch.float64
    mean = fa.flip(x, y)
    assert mean.shape == () and mean.dtype == torch.float64
    assert abs(mean - each.mean()) <= 1e-14 * mean
    for i in range(3):
        assert fa.flip(x[i:i + 1], y[i:i + 1]) == each[i]
        assert fa.flip(x[i], y[i]) == each[i]          # (C, H, W)


def test_result_is_not_shared(dev):
    x, y = images((1, 3, 40, 40), 10, torch.uint8, dev)
    a = fa.flip(x, y)
    keep = float(a)
    fa.flip(y, y)
    assert float(a) == keep


def test_float64_and_gradients_stay_in_torch(dev, kernel_calls):
    x, y = images((1, 3, 48, 56), 11, torch.float32, dev)
    want = ref(x, y)
    assert abs(fa.flip(x.double(), y.double()) - want) <= 1e-12 * want
    g = x.clone().requires_grad_(True)
    out = fa.flip(g, y)
    out.backward()
    assert g.grad is not None and torch.isfinite(g.grad).all() and g.grad.abs().sum() > 0
    assert abs(out.detach() - want) <= 1e-5 * want
    m = fa.flip(x, y, return_map=True)
    assert m.shape[-2:] == (48, 56)
    assert not kernel_calls


def test_disabled(dev, kernel_calls):
    x, y = images((1, 3, 48, 56), 12, torch.uint8, dev)
    with _iqa_native.disabled():
        a = fa.flip(x, y)
    assert not kernel_calls
    b = fa.flip(x, y)
    assert kernel_calls and abs(a - b) <= 1e-5 * a
