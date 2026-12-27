"""The native S-CIELAB kernels against the PyTorch path in float64."""

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = 2e-6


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
        return fa.scielab(x, y, dtype=torch.float64, **kw)


def check(x, y, tol=TOL, **kw):
    kw = dict(dict(data_range=1.0 if x.is_floating_point() else 255.0, reduction="none"), **kw)
    out, want = fa.scielab(x, y, **kw), ref(x, y, **kw)
    assert out.shape == want.shape and out.dtype == want.dtype == torch.float64
    assert out.device == x.device
    assert ((out - want).abs() <= tol * want.abs().clamp_min(0.1)).all(), (out, want)
    return out


# smallest, one strip and its neighbours, odd, wide, tall
@pytest.mark.parametrize("hw", [(1, 1), (1, 40), (40, 1), (2, 3), (5, 70), (31, 33), (32, 64), (33, 95), (150, 97), (301, 34)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_sizes(dev, kernel_calls, hw, dtype):
    # (a handful of pixels averages no rounding out)
    check(*images((2, 3, *hw), sum(hw), dtype, dev), tol=TOL if hw[0] * hw[1] > 100 else 2e-5)
    assert set(kernel_calls) == {"scielab"}


# each radius class of the CUDA kernel, and past the last one
@pytest.mark.parametrize("ppd", [12.0, 30.0, 40.0, 60.0, 90.0])
def test_viewing_distance(dev, kernel_calls, ppd):
    check(*images((1, 3, 200, 219), 4, torch.uint8, dev), ppd=ppd)
    assert kernel_calls or (dev == "cuda" and ppd > 66)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half(dev, kernel_calls, dtype):
    check(*images((1, 3, 90, 131), 3, dtype, dev))
    assert set(kernel_calls) == {"scielab"}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16], ids=["f32", "f16"])
@pytest.mark.parametrize("ppd", [30.0, 45.0, 60.0])
def test_nan(dev, kernel_calls, ppd, dtype):
    """NaN spreads as far as the filters reach, and those pixels count 0; an
    infinity is clipped."""
    x, y = images((3, 3, 150, 171), 8, dtype, dev)
    x[0, 1, 0, 0] = y[0, 2, 70, 63] = y[0, 0, 71, 64] = x[2, 0, 149, 170] = float("nan")
    x[1, 0, 20, 30], y[1, 1, 90, 90] = float("inf"), -float("inf")
    check(x, y, tol=TOL if dtype is torch.float32 else 2 * TOL, ppd=ppd)
    assert set(kernel_calls) == {"scielab"}


def test_all_nan(dev, kernel_calls):
    x, y = images((1, 3, 40, 71), 8, torch.float32, dev)
    assert fa.scielab(torch.full_like(x, float("nan")), y) == 0
    assert kernel_calls


def test_identity(dev, kernel_calls):
    for dtype in (torch.uint8, torch.float32):
        x, _ = images((2, 3, 150, 171), 5, dtype, dev)
        out = fa.scielab(x, x.clone(), reduction="none")
        assert torch.equal(out, torch.zeros(2, dtype=torch.float64, device=dev))
    assert kernel_calls


def test_symmetric_in_the_images(dev):
    x, y = images((1, 3, 75, 90), 6, torch.uint8, dev)
    a, b = fa.scielab(x, y), fa.scielab(y, x)
    assert abs(a - b) <= TOL * a


def test_layouts(dev, kernel_calls):
    """Views that start and stride anywhere score like their packed copies."""
    for dtype in (torch.uint8, torch.float32):
        x, y = images((2, 3, 101, 140), 7, dtype, dev)
        for cut in (slice(0, 128), slice(1, 129), slice(2, 101), slice(3, 131)):
            a = fa.scielab(x[..., 5:, cut], y[..., 5:, cut], reduction="none")
            b = fa.scielab(x[..., 5:, cut].clone(), y[..., 5:, cut].clone(), reduction="none")
            assert ((a - b).abs() <= 1e-12 * b).all()      # another order of summation
        a = fa.scielab(x.flip(1), y.flip(1), reduction="none")
        assert (a > 0).all()
    assert set(kernel_calls) == {"scielab"}


def test_reductions_and_batches(dev):
    x, y = images((3, 3, 70, 83), 9, torch.float32, dev)
    each = fa.scielab(x, y, reduction="none")
    assert each.shape == (3,) and each.dtype == torch.float64
    mean = fa.scielab(x, y)
    assert mean.shape == () and mean.dtype == torch.float64
    assert abs(mean - each.mean()) <= 1e-14 * mean
    for i in range(3):
        assert fa.scielab(x[i:i + 1], y[i:i + 1]) == each[i]
        assert fa.scielab(x[i], y[i]) == each[i]          # (C, H, W)


def test_result_is_not_shared(dev):
    x, y = images((1, 3, 40, 40), 10, torch.uint8, dev)
    a = fa.scielab(x, y)
    keep = float(a)
    fa.scielab(y, y)
    assert float(a) == keep


def test_float64_and_gradients_stay_in_torch(dev, kernel_calls):
    x, y = images((1, 3, 48, 56), 11, torch.float32, dev)
    want = ref(x, y)
    assert abs(fa.scielab(x.double(), y.double()) - want) <= 1e-12 * want
    g = x.clone().requires_grad_(True)
    out = fa.scielab(g, y)
    out.backward()
    assert g.grad is not None and torch.isfinite(g.grad).all() and g.grad.abs().sum() > 0
    assert abs(out.detach() - want) <= 1e-5 * want
    m = fa.scielab(x, y, return_map=True)
    assert m.shape[-2:] == (48, 56)
    assert not kernel_calls


def test_disabled(dev, kernel_calls):
    x, y = images((1, 3, 48, 56), 12, torch.uint8, dev)
    with _iqa_native.disabled():
        a = fa.scielab(x, y)
    assert not kernel_calls
    b = fa.scielab(x, y)
    assert kernel_calls and abs(a - b) <= 1e-5 * a
