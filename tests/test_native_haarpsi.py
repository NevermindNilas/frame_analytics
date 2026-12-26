"""The native HaarPSI kernels against the PyTorch path in float64."""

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
            return fa.haarpsi(x, y, dtype=torch.float64, **kw)
    finally:
        fa.set_compile_enabled(on)


def check(x, y, tol=None, **kw):
    # a handful of samples does not average float32 rounding out (the PyTorch
    # float32 path is off by up to 3.3e-7 on these)
    tol = tol or (1e-7 if x[0, 0].numel() > 2000 else 6e-7)
    kw = dict(dict(data_range=L(x), reduction="none"), **kw)
    out, want = fa.haarpsi(x, y, **kw), ref(x, y, **kw)
    assert out.shape == want.shape and out.dtype == want.dtype == torch.float64
    assert out.device == x.device
    assert (out - want).abs().max() < tol, (out, want)
    return out


# smallest, one tile and its neighbours, odd, wide, several tiles
@pytest.mark.parametrize("hw", [(16, 16), (17, 19), (31, 63), (32, 64), (33, 65), (65, 129),
                                (16, 1300), (700, 17), (241, 963), (480, 640)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_sizes(dev, kernel_calls, hw, dtype):
    for c in (3, 1):
        check(*images((2, c, *hw), sum(hw), dtype, dev))
    assert set(kernel_calls) == {"haarpsi"}


@pytest.mark.parametrize("hw", [(8, 8), (9, 11), (16, 32), (77, 131)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_no_subsample(dev, kernel_calls, hw, dtype):
    for c in (3, 1):
        check(*images((2, c, *hw), sum(hw), dtype, dev), subsample=False)
    assert kernel_calls


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half(dev, kernel_calls, dtype):
    check(*images((1, 3, 90, 131), 3, dtype, dev))
    assert kernel_calls


@pytest.mark.parametrize("kw", [dict(C=5.0), dict(C=300.0), dict(alpha=0.5), dict(alpha=6.0),
                                dict(alpha=9.0, C=10.0)], ids=str)
def test_options(dev, kernel_calls, kw):
    check(*images((1, 3, 200, 191), 4, torch.uint8, dev), **kw)
    assert kernel_calls


def test_identity(dev):
    """Exactly 1, also where every weight is zero."""
    for dtype in (torch.uint8, torch.float32):
        x, _ = images((2, 3, 130, 301), 5, dtype, dev)
        assert torch.equal(fa.haarpsi(x, x.clone(), data_range=L(x), reduction="none"),
                           torch.ones(2, dtype=torch.float64, device=dev))
    zero = torch.zeros((1, 3, 64, 64), device=dev)
    assert float(fa.haarpsi(zero, zero.clone(), data_range=1.0)) == 1.0


def test_no_weight(dev):
    """The weights are luma only: a pure chroma change of a black frame leaves
    them (next to) zero, and exactly zero without any luma gradient."""
    x = torch.zeros((1, 1, 64, 64), device=dev)
    y = torch.zeros((1, 1, 64, 64), device=dev)
    check(x, y)
    x, y = images((1, 3, 64, 64), 6, torch.float32, dev)
    check(x * 1e-3, y * 1e-3)


def test_layouts(dev, kernel_calls):
    """Crops, luma, channels-last and strided inputs."""
    x, y = images((2, 3, 210, 222), 6, torch.uint8, dev)
    for crop in (4, 5):
        check(x, y, crop_border=crop)
        cut = slice(crop, -crop)
        assert torch.equal(fa.haarpsi(x, y, data_range=255.0, crop_border=crop),
                           fa.haarpsi(x[..., cut, cut].clone(), y[..., cut, cut].clone(),
                                      data_range=255.0))
    check(x, y, luma="matlab", crop_border=3)
    want = fa.haarpsi(x, y, data_range=255.0, reduction="none")
    assert torch.equal(want, fa.haarpsi(x.to(memory_format=torch.channels_last), y,
                                        data_range=255.0, reduction="none"))
    assert torch.equal(want[:1], fa.haarpsi(x[:1], y[:1], data_range=255.0, reduction="none"))
    assert len(kernel_calls) >= 9


def test_reductions(dev):
    x, y = images((3, 3, 70, 80), 9, torch.float32, dev)
    each = fa.haarpsi(x, y, data_range=1.0, reduction="none")
    assert each.shape == (3,)
    assert torch.equal(fa.haarpsi(x, y, data_range=1.0), each.mean())
    one = fa.haarpsi(x[:1], y[:1], data_range=1.0)
    assert one.shape == () and one == each[0]
    assert fa.haarpsi(x[0], y[0], data_range=1.0) == each[0]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("hw", [(40, 50), (65, 131)])
def test_non_finite(dev, value, hw):
    """In either image or in both, wherever it sits: finite only where PyTorch is."""
    h, w = hw
    spots = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (h // 2, w // 2), (31, 32)]
    x0, y0 = images((1, 3, h, w), 10, torch.float32, dev)
    for where in ("x", "y", "xy"):
        x, y = x0.repeat(len(spots) + 1, 1, 1, 1), y0.repeat(len(spots) + 1, 1, 1, 1)
        for i, (r, c) in enumerate(spots):
            for t, name in ((x, "x"), (y, "y")):
                if name in where:
                    t[i, 1, r, c] = value
        for kw in ({}, dict(subsample=False)):
            out = fa.haarpsi(x, y, data_range=1.0, reduction="none", **kw)
            assert torch.equal(out.isnan(), ref(x, y, data_range=1.0, reduction="none", **kw).isnan()), (
                where, kw, out)
            assert out[0].isnan() and out[-1].isfinite()


@pytest.mark.parametrize("gain", [1e4, 1e8, 1e14])
def test_far_out_of_range(dev, kernel_calls, gain):
    """Float samples far above the data range do not overflow the kernel."""
    x, y = images((1, 3, 90, 110), 13, torch.float32, dev)
    check(x * gain, y * gain, tol=2e-7)
    assert kernel_calls


def test_infinite_data_range(dev):
    """Scales every sample to zero: a perfect score, not 0 / 0."""
    for dtype in (torch.uint8, torch.float32):
        check(*images((1, 3, 40, 50), 15, dtype, dev), data_range=math.inf)


def test_large_alpha(dev, kernel_calls):
    """The logistic's terms stay in range at full contrast and beyond it."""
    x = (images((1, 3, 64, 64), 14)[0] > 0.6).to(dev)
    for a in (17.0, 24.0):
        for t in (x.byte() * 255, x.float()):
            for sub in (True, False):
                check(t, t.max() - t, tol=1e-6, alpha=a, subsample=sub)
        check(x * 1e5, (~x) * 1e5, tol=1e-6, data_range=1.0, alpha=a)
    assert len(kernel_calls) == 10


def test_pytorch_path_stays(dev, kernel_calls):
    x, y = images((1, 3, 48, 48), 11, torch.float32, dev)
    fa.haarpsi(x.double(), y.double(), data_range=1.0)
    fa.haarpsi(x, y, data_range=1.0, dtype=torch.float64)
    fa.haarpsi(x, y, data_range=1.0, alpha=30.0)
    out = fa.haarpsi(x, y.clone().requires_grad_(), data_range=1.0)
    assert out.requires_grad
    out.backward()
    assert not kernel_calls
    with torch.no_grad():
        fa.haarpsi(x, y.clone().requires_grad_(), data_range=1.0)
    assert kernel_calls


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_graph_capture(dev, kernel_calls, dtype):
    if dev == "cpu":
        pytest.skip("CUDA only")
    shape = (1, 3, 130, 201)
    sm = fa.StreamingMetrics(shape, dtype=dtype, metrics=("haarpsi",))
    assert sm._graph is not None and set(kernel_calls) == {"haarpsi"}
    for seed in range(3):
        x, y = images(shape, seed, dtype)
        torch.full((1 << 20,), math.nan, device="cuda")      # reuses whatever was freed
        want = fa.haarpsi(x.cuda(), y.cuda(), data_range=L(x))
        assert float(sm.update(x, y)["haarpsi"]) == float(want)


def test_threads(dev):
    """Concurrent calls with different shapes, dtypes and options, each on its
    own stream."""
    jobs = []
    for i, kw in enumerate((dict(), dict(C=5.0), dict(subsample=False), dict(alpha=2.0))):
        x, y = images((1 + i % 2, 3, 100 + 40 * i, 211), i, (torch.uint8, torch.float32)[i % 2], dev)
        kw = dict(kw, data_range=L(x), reduction="none")
        jobs.append((x, y, kw, fa.haarpsi(x, y, **kw)))

    def work(t):
        with torch.cuda.stream(torch.cuda.Stream()) if dev == "cuda" else contextlib.nullcontext():
            got = [(fa.haarpsi(x, y, **kw), want)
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
        assert abs(fa.haarpsi(x, y, data_range=1.0) - want) < 1e-6
