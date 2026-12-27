"""The Butteraugli kernels against the PyTorch formulation."""

from __future__ import annotations

import contextlib
import math
import sys
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import _iqa_native, backend

mod = sys.modules["frame_analytics.butteraugli"]     # the name is the function in the package
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

pytestmark = pytest.mark.skipif(not _iqa_native.status()["cpu"], reason="no native kernels")


def pair(n, h, w, dev, noise=8.0, seed=3):
    """Smooth content plus texture, and a noisy copy: uint8 RGB."""
    g = torch.Generator().manual_seed(seed)
    low = torch.rand(n, 3, h // 12 + 2, w // 12 + 2, generator=g) * 255
    a = torch.nn.functional.interpolate(low, size=(h, w), mode="bilinear")
    a = a + 10 * torch.randn(n, 3, h, w, generator=g)
    b = a + noise * torch.randn(n, 3, h, w, generator=g)
    return tuple(t.clamp(0, 255).round().byte().to(dev) for t in (a, b))


@pytest.fixture(autouse=True)
def eager():
    """Keep torch.compile out of the reference path: it costs a minute."""
    fa.functional.set_compile_enabled(False)
    yield
    fa.functional.set_compile_enabled(True)


def truth(x, y, **kw):
    with _iqa_native.disabled():
        return fa.butteraugli(x, y, dtype=torch.float64, **kw)


def close(got, want, rel=3e-5):
    assert got.shape == want.shape
    assert ((got - want).abs() <= rel * want.abs() + 1e-6).all()


@pytest.fixture
def native(monkeypatch):
    """Fails the test when a call does not go through the kernel."""
    calls = []
    real = mod._native

    def spy(*a):
        out = real(*a)
        calls.append(a[0].shape)
        return out

    monkeypatch.setattr(mod, "_native", spy)
    yield calls
    assert calls, "the kernel was not used"


# Below 15 pixels there is no half scale, below 8 the image is padded.
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size", [(5, 23), (8, 8), (14, 40), (15, 15), (9, 131), (131, 9), (64, 64),
                                  (65, 129), (211, 263)])
def test_map_and_scores_match_float64(dev, size, native):
    x, y = pair(1, *size, dev)
    m = fa.butteraugli(x, y, data_range=255.0, return_map=True)
    assert m.shape == (1, 1, *size) and m.dtype == torch.float32
    close(m, truth(x, y, data_range=255.0, return_map=True), 5e-5)
    for p in (None, 3, 2.5):
        got = fa.butteraugli(x, y, data_range=255.0, pnorm=p)
        assert got.shape == () and got.dtype == torch.float64
        close(got, truth(x, y, data_range=255.0, pnorm=p))
    assert float(fa.butteraugli(x, y, data_range=255.0)) == float(m.max())


@pytest.mark.parametrize("dev", DEVICES)
def test_input_types_agree(dev, native):
    x, y = pair(2, 70, 90, dev)
    want = truth(x, y, data_range=255.0, reduction="none")
    for dt in (torch.uint8, torch.float32):
        close(fa.butteraugli(x.to(dt), y.to(dt), data_range=255.0, reduction="none"), want)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        fx, fy = (x / 255.0).to(dt), (y / 255.0).to(dt)
        close(fa.butteraugli(fx, fy, reduction="none"), truth(fx, fy, reduction="none"))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kw", [dict(intensity_target=250.0), dict(hf_asymmetry=1.7),
                                dict(xmul=2.0), dict(linear=True),
                                dict(xmul=0.5, hf_asymmetry=0.6, pnorm=3)])
def test_options(dev, kw, native):
    x, y = (t / 255.0 for t in pair(1, 83, 97, dev))
    close(fa.butteraugli(x, y, **kw), truth(x, y, **kw))
    u, v = ((255.0 * t).round().byte() for t in (x, y))
    close(fa.butteraugli(u, v, **kw), truth(u, v, **kw))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dt", [torch.uint8, torch.float32])
def test_identity(dev, dt, native):
    x = pair(2, 175, 233, dev)[0].to(dt)
    assert fa.butteraugli(x, x.clone(), data_range=255.0, return_map=True).abs().max() == 0
    assert fa.butteraugli(x, x.clone(), data_range=255.0, reduction="none").tolist() == [0.0] * 2


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_crop_and_reductions(dev, native):
    x, y = pair(3, 72, 100, dev)
    each = fa.butteraugli(x, y, data_range=255.0, reduction="none")
    assert each.shape == (3,)
    alone = [float(fa.butteraugli(x[i], y[i], data_range=255.0)) for i in range(3)]
    assert each.tolist() == alone
    assert float(fa.butteraugli(x, y, data_range=255.0)) == pytest.approx(sum(alone) / 3, abs=1e-12)
    a = fa.butteraugli(x, y, data_range=255.0, crop_border=5)
    b = fa.butteraugli(x[..., 5:-5, 5:-5].clone(), y[..., 5:-5, 5:-5].clone(), data_range=255.0)
    assert float(a) == float(b)
    # A layout with interleaved channels has to be packed first.
    c = fa.butteraugli(x.to(memory_format=torch.channels_last), y, data_range=255.0,
                       reduction="none")
    assert c.tolist() == alone
    # One channel stands for three.
    g = fa.butteraugli(x[:, :1], y[:, :1], data_range=255.0)
    close(g, truth(x[:, :1], y[:, :1], data_range=255.0))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size", [(64, 80), (12, 30), (5, 30)])
def test_nan_reaches_the_score(dev, size, native):
    x, y = (t / 255.0 for t in pair(1, *size, dev))
    y[0, 1, 3, 20] = float("nan")
    for off in (False, True):
        with _iqa_native.disabled() if off else contextlib.nullcontext():
            assert fa.butteraugli(x, y, return_map=True).isnan().any()
            for p in (None, 3, 2.5):
                assert fa.butteraugli(x, y, pnorm=p).isnan()
            both = mod._max_and_3norm(x, y)
            assert both[0].isnan() and both[1].isnan()


@pytest.mark.parametrize("dev", DEVICES)
def test_negative_xmul(dev):
    x, y = (t / 255.0 for t in pair(1, 40, 50, dev))
    close(fa.butteraugli(x, y, xmul=-3.0), truth(x, y, xmul=-3.0), 1e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_far_out_of_range(dev, native):
    x, y = (t / 255.0 for t in pair(1, 64, 80, dev))
    y[0, 1, 30, 40] = 1000.0
    close(fa.butteraugli(x, y), truth(x, y))
    norm = fa.butteraugli(x, y, pnorm=3)      # its 12th powers may leave float32
    assert norm.isinf() or abs(norm / truth(x, y, pnorm=3) - 1) < 3e-5


@pytest.mark.parametrize("dev", DEVICES)
def test_powers_that_just_fit(dev, native):
    """Float32 holds the 4p-th power of every pixel, but not the sum of a few."""
    x = torch.full((1, 3, 100, 120), 90, dtype=torch.uint8, device=dev)
    y = x + 60
    top = float(fa.butteraugli(x, y, data_range=255.0))
    kw = dict(data_range=255.0, pnorm=0.25 * math.log(1e38) / math.log(top))
    got = fa.butteraugli(x, y, **kw)
    assert got.isfinite()
    close(got, truth(x, y, **kw), 1e-4)


def test_baseline_isa_agrees(monkeypatch):
    """The library built without AVX2 computes the same score."""
    core = backend.load()
    if core.cpu_isa != "avx2":
        pytest.skip("the baseline library is the only one here")
    x, y = pair(1, 131, 150, "cpu")
    f = x.float(), y.float()
    want = float(truth(x, y, data_range=255.0))
    monkeypatch.setattr(core, "cpu_isa", "baseline")
    lib = _iqa_native._open("cpu", core)
    monkeypatch.setitem(_iqa_native._libs, "cpu", lib)
    monkeypatch.delitem(_iqa_native._fns, ("cpu", "butteraugli"), raising=False)
    got = [float(fa.butteraugli(*p, data_range=255.0)) for p in ((x, y), f)]
    same = float(fa.butteraugli(x, x.clone(), data_range=255.0))
    _iqa_native._fns.pop(("cpu", "butteraugli"))
    assert got == pytest.approx([want] * 2, rel=3e-5) and same == 0.0


@pytest.mark.parametrize("dev", DEVICES)
def test_falls_back_to_pytorch(dev, monkeypatch):
    def boom(*a):
        raise AssertionError("the kernel was called")

    monkeypatch.setattr(mod, "_native", boom)
    x, y = pair(1, 24, 32, dev)
    fa.butteraugli(x, y, data_range=255.0, dtype=torch.float64)
    fx, fy = (x / 255.0).requires_grad_(), y / 255.0
    fa.butteraugli(fx, fy, pnorm=3).backward()
    assert fx.grad.isfinite().all() and fx.grad.abs().sum() > 0

    def declined(*a):
        raise _iqa_native.Declined("test")

    monkeypatch.setattr(mod, "_native", declined)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = fa.butteraugli(x, y, data_range=255.0)
    close(got, truth(x, y, data_range=255.0), 1e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_long_batch(dev, native):
    """More images than are scored at a time (CUDA: about 2 MP of them)."""
    x, y = pair(35, 256, 256, dev)
    d = fa.butteraugli(x, y, data_range=255.0, reduction="none")
    for i in (0, 31, 32, 34):
        assert d[i] == fa.butteraugli(x[i:i + 1], y[i:i + 1], data_range=255.0)
