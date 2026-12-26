"""The native MDSI kernels against the PyTorch path in float64."""

import contextlib
import math
import warnings
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native
from frame_analytics import functional as _fn

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def dev(request):
    if not _iqa_native.available(torch.zeros(1, device=request.param)):
        pytest.skip("no image-metric kernels")
    return request.param


@pytest.fixture
def kernel_calls(monkeypatch):
    """Names of the kernels that ran."""
    seen, call = [], _iqa_native.call

    def counted(t, name, sig, *args):
        call(t, name, sig, *args)
        if args[0] is not None:                # not the scratch size query
            seen.append(name)

    monkeypatch.setattr(_iqa_native, "call", counted)
    return seen


def images(shape, seed=0, dtype=torch.float32, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    n, c, h, w = shape
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    x = 0.5 + 0.3 * torch.sin(11 * xx + 6 * yy + ph)
    x = (x + 0.2 * torch.rand(shape, generator=g)).clamp(0, 1)
    y = (0.9 * x + 0.12 * torch.randn(shape, generator=g)).clamp(0, 1)
    if dtype is torch.uint8:
        x, y = (x * 255).round().byte(), (y * 255).round().byte()
    return x.to(device, dtype), y.to(device, dtype)


def L(x):
    return 1.0 if x.is_floating_point() else 255.0


def ref(x, y, **kw):
    on = _fn._COMPILE_ENABLED
    fa.set_compile_enabled(False)      # the same numbers without the compile time
    try:
        with _iqa_native.disabled():
            return fa.mdsi(x, y, dtype=torch.float64, **kw)
    finally:
        fa.set_compile_enabled(on)


def check(x, y, tol=5e-8, **kw):
    kw = dict(dict(data_range=L(x), reduction="none"), **kw)
    out, want = fa.mdsi(x, y, **kw), ref(x, y, **kw)
    assert out.shape == want.shape and out.dtype == want.dtype == torch.float64
    assert out.device == x.device
    assert (out - want).abs().max() < tol, (out, want)
    return out


# sizes: smallest, one tile and its neighbours, odd, and every decimation route
# (factor 1, 2, 3, 4 with and without a partial last box, 8)
@pytest.mark.parametrize("hw", [(1, 1), (2, 3), (14, 29), (15, 30), (33, 65), (385, 401),
                                (643, 660), (900, 1024), (901, 1027), (1920, 2048)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_sizes(dev, kernel_calls, hw, dtype):
    n = 2 if hw[0] < 600 else 1
    x, y = images((n, 3, *hw), sum(hw), dtype, dev)
    check(x, y)
    assert set(kernel_calls) == {"mdsi"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half(dev, kernel_calls, dtype):
    check(*images((1, 3, 90, 131), 3, dtype, dev))
    assert kernel_calls


@pytest.mark.parametrize("kw", [
    dict(gradient="sobel"), dict(downsample=False), dict(rho=2.0), dict(o=1.0), dict(q=0.5),
    dict(q=1.0), dict(alpha=0.0), dict(alpha=1.0), dict(c1=20.0, c2=200.0, c3=60.0),
    dict(rho=0.5, q=0.3, o=0.7, alpha=0.4)], ids=str)
def test_options(dev, kernel_calls, kw):
    check(*images((1, 3, 400, 391), 4, torch.uint8, dev), tol=1e-7, **kw)
    assert kernel_calls


@pytest.mark.parametrize("k", [1, 4])
def test_identity(dev, k):
    x, _ = images((2, 3, 130 * 2 * k, 301 * k), 5, torch.uint8, dev)
    assert torch.equal(fa.mdsi(x, x.clone(), data_range=255.0, reduction="none"),
                       torch.zeros(2, dtype=torch.float64, device=dev))
    flat = torch.full((1, 3, 64, 64), 0.4, device=dev)
    assert float(fa.mdsi(flat, flat.clone(), data_range=1.0)) == 0.0


def test_symmetric_layouts(dev, kernel_calls):
    """Crops, luma, channels-last and strided inputs."""
    x, y = images((2, 3, 410, 422), 6, torch.uint8, dev)
    for crop in (4, 5):
        check(x, y, crop_border=crop)
        cut = slice(crop, -crop)
        assert torch.equal(fa.mdsi(x, y, data_range=255.0, crop_border=crop),
                           fa.mdsi(x[..., cut, cut].clone(), y[..., cut, cut].clone(),
                                   data_range=255.0))
    check(x, y, luma="matlab", crop_border=3)
    check(x, y, luma=True)
    want = fa.mdsi(x, y, data_range=255.0, reduction="none")
    assert torch.equal(want, fa.mdsi(x.to(memory_format=torch.channels_last), y,
                                     data_range=255.0, reduction="none"))
    assert torch.equal(want[:1], fa.mdsi(x[:1], y[:1], data_range=255.0, reduction="none"))
    assert len(kernel_calls) >= 10


def test_unaligned_views(dev):
    """uint8 rows that do not start on a word."""
    x, y = images((1, 3, 1024, 1031), 7, torch.uint8, dev)
    for a in (1, 2, 7):
        check(x[..., a:a + 1024], y[..., a:a + 1024])


def test_grey(dev, kernel_calls):
    x, y = images((2, 1, 140, 150), 8, torch.float32, dev)
    with pytest.warns(UserWarning, match="triplicated"):
        out = fa.mdsi(x, y, data_range=1.0, reduction="none")
    assert kernel_calls
    with pytest.warns(UserWarning, match="triplicated"):
        want = ref(x, y, data_range=1.0, reduction="none")
    assert (out - want).abs().max() < 5e-8


def test_reductions(dev):
    x, y = images((3, 3, 70, 80), 9, torch.float32, dev)
    each = fa.mdsi(x, y, data_range=1.0, reduction="none")
    assert each.shape == (3,)
    assert torch.equal(fa.mdsi(x, y, data_range=1.0), each.mean())
    for r in ("mean", "sum"):
        one = fa.mdsi(x[:1], y[:1], data_range=1.0, reduction=r)
        assert one.shape == () and one == each[0]
    # a (C, H, W) pair scores like a batch of one
    assert fa.mdsi(x[0], y[0], data_range=1.0) == each[0]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("hw", [(40, 50), (65, 131), (400, 411), (641, 645)])
def test_non_finite(dev, value, hw):
    """In either image or in both, wherever it sits: finite only where PyTorch is."""
    h, w = hw
    spots = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (h // 2, w // 2), (31, 32)]
    x0, y0 = images((1, 3, h, w), 10, torch.float32, dev)
    options = ({}, dict(rho=2.0), dict(q=0.5), dict(q=0.3, rho=0.5))
    for where in ("x", "y", "xy"):
        x, y = x0.repeat(len(spots) + 1, 1, 1, 1), y0.repeat(len(spots) + 1, 1, 1, 1)
        for i, (r, c) in enumerate(spots):
            for t, name in ((x, "x"), (y, "y")):
                if name in where:
                    t[i, 1, r, c] = value
        for kw in options:
            out = fa.mdsi(x, y, data_range=1.0, reduction="none", **kw)
            assert torch.equal(out.isnan(), ref(x, y, data_range=1.0, reduction="none", **kw).isnan()), (
                where, kw, out)
            assert out[0].isnan() and out[-1].isfinite()


@pytest.mark.parametrize("gain", [4e3, 65535.0, 1e8, 1e14])
def test_far_out_of_range(dev, kernel_calls, gain):
    """Float samples far above the data range do not overflow the kernel."""
    x, y = images((1, 3, 90, 110), 13, torch.float32, dev)
    check(x * gain, y * gain, tol=2e-7)
    assert kernel_calls


def test_near_match(dev, kernel_calls):
    """1 - G^q keeps its digits when the images differ in the fifth decimal."""
    x, y = images((1, 3, 120, 131), 14, torch.float64)
    y = x + 1e-4 * (y - x)
    x, y = x.to(dev, torch.float32), y.to(dev, torch.float32)
    for kw in (dict(), dict(q=0.5), dict(q=0.3, rho=0.5), dict(q=1.0)):
        check(x, y, tol=5e-6, **kw)
    assert len(kernel_calls) == 4


def test_rho_range(dev, kernel_calls):
    """Powers float32 cannot hold go to the PyTorch path."""
    x, y = images((1, 3, 60, 70), 15, torch.float32, dev)
    y = x + 1e-2 * (y - x)
    for rho in (8.0, 20.0, 1e-3):
        check(x, y, tol=1e-3, rho=rho)
    assert not kernel_calls
    check(x, y, tol=1e-6, rho=2.0)
    assert kernel_calls


def test_pytorch_path_stays(dev, kernel_calls):
    x, y = images((1, 3, 48, 48), 11, torch.float32, dev)
    fa.mdsi(x.double(), y.double(), data_range=1.0)
    fa.mdsi(x, y, data_range=1.0, dtype=torch.float64)
    fa.mdsi(x, y, data_range=1.0, combination="mult")
    out = fa.mdsi(x, y.clone().requires_grad_(), data_range=1.0)
    assert out.requires_grad
    out.backward()
    assert not kernel_calls
    with torch.no_grad():
        fa.mdsi(x, y.clone().requires_grad_(), data_range=1.0)
    assert kernel_calls


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_graph_capture(dev, kernel_calls, dtype):
    if dev == "cpu":
        pytest.skip("CUDA only")
    shape = (1, 3, 1030, 1024)
    sm = fa.StreamingMetrics(shape, dtype=dtype, metrics=("mdsi",))
    assert sm._graph is not None and set(kernel_calls) == {"mdsi"}
    for seed in range(3):
        x, y = images(shape, seed, dtype)
        torch.full((1 << 20,), math.nan, device="cuda")      # reuses whatever was freed
        want = fa.mdsi(x.cuda(), y.cuda(), data_range=L(x))
        assert float(sm.update(x, y)["mdsi"]) == float(want)


def test_threads(dev):
    """Concurrent calls with different shapes, dtypes and options, each on its
    own stream."""
    jobs = []
    for i, kw in enumerate((dict(), dict(alpha=0.3), dict(rho=2.0), dict(q=0.5))):
        x, y = images((1 + i % 2, 3, 100 + 140 * i, 411), i, (torch.uint8, torch.float32)[i % 2], dev)
        kw = dict(kw, data_range=L(x), reduction="none")
        jobs.append((x, y, kw, fa.mdsi(x, y, **kw)))

    def work(t):
        with torch.cuda.stream(torch.cuda.Stream()) if dev == "cuda" else contextlib.nullcontext():
            got = [(fa.mdsi(x, y, **kw), want)
                   for x, y, kw, want in (jobs[(t + k) % 4] for k in range(40))]
            return all(torch.equal(a, b) for a, b in got)

    with ThreadPoolExecutor(4) as ex:
        assert all(ex.map(work, range(4)))


def test_declined_falls_back(dev, monkeypatch):
    def declined(*a):
        raise _iqa_native.Declined("test")

    x, y = images((1, 3, 48, 48), 12, torch.float32, dev)
    want = ref(x, y, data_range=1.0)
    monkeypatch.setattr(_iqa_native, "call", declined)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert abs(fa.mdsi(x, y, data_range=1.0) - want) < 1e-6
