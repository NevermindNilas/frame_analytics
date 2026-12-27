"""The SSIMULACRA 2 kernels against the PyTorch formulation."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import _iqa_native, backend

mod = sys.modules["frame_analytics.ssimulacra2"]     # the name is the function in the package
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
        return fa.ssimulacra2(x, y, dtype=torch.float64, **kw)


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


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size", [(8, 8), (9, 131), (127, 10), (64, 64), (65, 129), (211, 263)])
def test_matches_float64(dev, size, native):
    x, y = pair(1, *size, dev)
    got = fa.ssimulacra2(x, y, data_range=255.0)
    assert got.shape == () and got.dtype == torch.float64
    assert abs(float(got) - float(truth(x, y, data_range=255.0))) < 2e-3


@pytest.mark.parametrize("dev", DEVICES)
def test_input_types_agree(dev, native):
    x, y = pair(2, 70, 90, dev)
    want = truth(x, y, data_range=255.0, reduction="none")
    for dt in (torch.uint8, torch.float32):
        got = fa.ssimulacra2(x.to(dt), y.to(dt), data_range=255.0, reduction="none")
        assert (got - want).abs().max() < 2e-3
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        fx, fy = (x / 255.0).to(dt), (y / 255.0).to(dt)
        got = fa.ssimulacra2(fx, fy, reduction="none")
        assert (got - truth(fx, fy, reduction="none")).abs().max() < 2e-3


@pytest.mark.parametrize("dev", DEVICES)
def test_identity(dev, native):
    x, _ = pair(2, 75, 133, dev)
    assert fa.ssimulacra2(x, x.clone(), data_range=255.0, reduction="none").tolist() == [100.0] * 2


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_crop_and_reductions(dev, native):
    x, y = pair(3, 72, 100, dev)
    each = fa.ssimulacra2(x, y, data_range=255.0, reduction="none")
    assert each.shape == (3,)
    alone = [float(fa.ssimulacra2(x[i], y[i], data_range=255.0)) for i in range(3)]
    assert each.tolist() == alone
    assert float(fa.ssimulacra2(x, y, data_range=255.0)) == pytest.approx(sum(alone) / 3, abs=1e-12)
    a = fa.ssimulacra2(x, y, data_range=255.0, crop_border=5)
    b = fa.ssimulacra2(x[..., 5:-5, 5:-5].clone(), y[..., 5:-5, 5:-5].clone(), data_range=255.0)
    assert float(a) == float(b)
    # A layout with interleaved channels has to be packed first.
    c = fa.ssimulacra2(x.to(memory_format=torch.channels_last), y, data_range=255.0,
                       reduction="none")
    assert c.tolist() == alone


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("bad", ["nan", "inf"])
def test_broken_frame_is_not_perfect(dev, bad, native):
    x, y = (t / 255.0 for t in pair(1, 64, 80, dev))
    y[0, 1, 30, 40] = float(bad)
    assert fa.ssimulacra2(x, y).isnan()
    with _iqa_native.disabled():
        assert fa.ssimulacra2(x, y).isnan()


def test_baseline_isa_agrees(monkeypatch):
    """The library built without AVX2 computes the same score."""
    core = backend.load()
    if core.cpu_isa != "avx2":
        pytest.skip("the baseline library is the only one here")
    x, y = pair(1, 131, 150, "cpu")
    f = x.float(), y.float()
    want = [float(truth(x, y, data_range=255.0))] * 2
    monkeypatch.setattr(core, "cpu_isa", "baseline")
    lib = _iqa_native._open("cpu", core)
    monkeypatch.setitem(_iqa_native._libs, "cpu", lib)
    monkeypatch.delitem(_iqa_native._fns, ("cpu", "ssimulacra2"), raising=False)
    got = [float(fa.ssimulacra2(*p, data_range=255.0)) for p in ((x, y), f)]
    _iqa_native._fns.pop(("cpu", "ssimulacra2"))
    assert got == pytest.approx(want, abs=2e-3)


@pytest.mark.parametrize("dev", DEVICES)
def test_falls_back_to_pytorch(dev, monkeypatch):
    def boom(*a):
        raise AssertionError("the kernel was called")

    monkeypatch.setattr(mod, "_native", boom)
    x, y = pair(1, 24, 32, dev)
    fa.ssimulacra2(x, y, data_range=255.0, dtype=torch.float64)
    fx, fy = (x / 255.0).requires_grad_(), y / 255.0
    fa.ssimulacra2(fx, fy).backward()
    assert fx.grad.isfinite().all() and fx.grad.abs().sum() > 0

    def declined(*a):
        raise _iqa_native.Declined("test")

    monkeypatch.setattr(mod, "_native", declined)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = float(fa.ssimulacra2(x, y, data_range=255.0))
    assert got == pytest.approx(float(truth(x, y, data_range=255.0)), abs=2e-3)
