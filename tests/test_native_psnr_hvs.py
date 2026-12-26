"""The PSNR-HVS kernels against the PyTorch path run in float64."""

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
from frame_analytics import _iqa_native as nat
from frame_analytics import psnrhvs

DEVICES = [d for d in ("cpu", "cuda") if d == "cpu" or torch.cuda.is_available()]
NAMES = ["mse_hvs", "mse_hvs_m", "psnr_hvs", "psnr_hvs_m"]

pytestmark = pytest.mark.skipif(not nat.status()["cpu"], reason="no image-metric kernels")


@pytest.fixture(autouse=True)
def _eager():
    fa.set_compile_enabled(False)
    yield
    fa.set_compile_enabled(True)


@contextlib.contextmanager
def torch_path(dtype=torch.float32):
    """The PyTorch path, its block arithmetic in ``dtype``."""
    prev, psnrhvs._COMPUTE = psnrhvs._COMPUTE, dtype
    psnrhvs._TBL_CACHE.clear()
    try:
        with nat.disabled(), torch.no_grad():
            yield
    finally:
        psnrhvs._COMPUTE = prev
        psnrhvs._TBL_CACHE.clear()


@contextlib.contextmanager
def count_calls(monkeypatch):
    calls, orig = [], nat.call
    monkeypatch.setattr(nat, "call", lambda *a, **k: (calls.append(a[1]), orig(*a, **k))[1])
    yield calls


def pair(n=1, c=3, h=64, w=96, seed=0, dtype=torch.uint8, dev="cpu"):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.linspace(0, 1, h).view(h, 1), torch.linspace(0, 1, w)
    x = 0.5 + 0.3 * torch.sin(14 * xx + 6 * yy) + 0.2 * (torch.rand(n, c, h, w, generator=g) - 0.5)
    y = (x + 0.06 * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if dtype == torch.uint8:
        return (x * 255).byte().to(dev), (y * 255).byte().to(dev), 255.0
    return x.to(dtype).to(dev), y.to(dtype).to(dev), 1.0


def check(name, x, y, L, rel=3e-7, **kw):
    fn = getattr(fa, name)
    got = fn(x, y, data_range=L, reduction="none", **kw)
    with torch_path(torch.float64):
        ref = fn(x.double(), y.double(), data_range=L, reduction="none", **kw)
    assert got.shape == ref.shape and got.dtype == ref.dtype and got.device == x.device
    # in dB a relative error of the MSE is an absolute one
    atol = 0.0 if name.startswith("mse") else 10 / math.log(10) * rel
    torch.testing.assert_close(got, ref, rtol=rel if not atol else 0.0, atol=atol)
    return got


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_matches_float64(dev, name, dtype, monkeypatch):
    with count_calls(monkeypatch) as calls:
        check(name, *pair(2, 3, 75, 133, dtype=dtype, dev=dev))
    assert "psnr_hvs" in calls


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["mse_hvs", "mse_hvs_m"])
@pytest.mark.parametrize("shape", [(1, 1, 8, 8), (1, 3, 15, 9), (3, 1, 8, 640), (2, 4, 200, 24),
                                   (1, 3, 270, 484)])
def test_sizes(dev, name, shape):
    check(name, *pair(*shape, dev=dev))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["mse_hvs", "mse_hvs_m"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_views_at_any_offset(dev, name, dtype):
    x, y, L = pair(2, 3, 90, 121, dtype=dtype, dev=dev)
    for t, l in ((1, 1), (3, 5), (8, 8), (0, 6)):
        cx, cy = x[..., t:t + 72, l:l + 80], y[..., t:t + 72, l:l + 80]
        got = getattr(fa, name)(cx, cy, data_range=L, reduction="none")
        want = getattr(fa, name)(cx.contiguous(), cy.contiguous(), data_range=L, reduction="none")
        assert torch.equal(got, want)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", NAMES)
def test_identity_batch_and_reduction(dev, name):
    x, y, L = pair(3, 3, 64, 72, dev=dev)
    fn = getattr(fa, name)
    same = fn(x, x.clone(), data_range=L, reduction="none")
    assert torch.equal(same, torch.full_like(same, 0.0 if name.startswith("mse") else math.inf))
    each = fn(x, y, data_range=L, reduction="none")
    assert each.shape == (3,) and each.dtype == torch.float64
    one = torch.stack([fn(x[i:i + 1], y[i:i + 1], data_range=L) for i in range(3)])
    assert one.shape == (3,)
    torch.testing.assert_close(each, one, rtol=1e-12, atol=0.0)
    mean = fn(x, y, data_range=L)
    assert mean.shape == ()
    torch.testing.assert_close(mean, each.mean(), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("dev", DEVICES)
def test_flat_and_step_blocks(dev):
    # no variance at all, and variance between the quadrants only
    x = torch.full((1, 1, 32, 32), 0.5, device=dev)
    y = x.clone()
    y[..., 4:] += 0.25
    y[..., 16:, :] += 0.1
    check("mse_hvs_m", x, y, 1.0)
    check("mse_hvs_m", y, x, 1.0)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["psnr_hvs", "psnr_hvs_m"])
def test_eps_and_nan(dev, name):
    x, y, L = pair(dtype=torch.float32, dev=dev)
    fn = getattr(fa, name)
    assert float(fn(x, x.clone(), data_range=L, eps=1e-10)) == pytest.approx(100.0)
    assert math.isnan(float(fn(x, y, data_range=L, eps=math.nan)))
    y[0, 1, 20, 33] = math.nan
    assert math.isnan(float(fn(x, y, data_range=L)))
    assert math.isnan(float(fn(y, x, data_range=L)))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("bad", [math.inf, -math.inf])
def test_infinite_samples(dev, name, bad):
    # one infinite sample: an infinite error, or NaN once a masking energy is
    # taken from it, whichever image has it
    x, y, L = pair(dtype=torch.float32, dev=dev)
    y[0, 1, 20, 33] = bad
    fn = getattr(fa, name)
    for a, b in ((x, y), (y, x)):
        got = fn(a, b, data_range=L)
        with torch_path():
            want = fn(a, b, data_range=L)
        assert torch.equal(got, want) or (got.isnan() and want.isnan())


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("name", ["mse_hvs", "mse_hvs_m"])
def test_scratch_memory_and_graph_replay(name):
    # the work buffer is whatever the allocator had, and a replay finds its own leftovers
    x, y, L = pair(3, 3, 200, 184, dev="cuda")
    score = lambda: getattr(fa, name)(x, y, data_range=L, reduction="none")
    want = score()
    for fill in (0, 1, 127, 255):
        junk = torch.full((1 << 20,), fill, dtype=torch.uint8, device="cuda")
        del junk
        assert torch.equal(score(), want)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = score()
    first = x.clone()
    for src in (first, 255 - first, first):
        x.copy_(src)
        graph.replay()
        assert torch.equal(out, score())
    assert torch.equal(out, want)


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_more_images_than_a_launch_takes(monkeypatch):
    monkeypatch.setattr(nat, "_warned", set())
    x, y, L = pair(65536, 1, 8, 8, dev="cuda")
    with pytest.warns(RuntimeWarning, match="PSNR-HVS kernel declined"):
        got = fa.mse_hvs(x, y, data_range=L, reduction="none")
    head = fa.mse_hvs(x[:-1], y[:-1], data_range=L, reduction="none")
    torch.testing.assert_close(got[:-1], head, rtol=1e-5, atol=0.0)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["mse_hvs", "mse_hvs_m"])
def test_other_inputs_take_the_torch_path(dev, name, monkeypatch):
    x, y, L = pair(dtype=torch.float32, dev=dev)
    fn = getattr(fa, name)
    with count_calls(monkeypatch) as calls, warnings.catch_warnings():
        warnings.simplefilter("error")
        wide = fn(x.double(), y.double(), data_range=L)
        yg = y.clone().requires_grad_(True)
        out = fn(x, yg, data_range=L)
        out.backward()
        assert not calls
        with torch.no_grad():
            got = fn(x, yg, data_range=L)
        assert calls
    assert yg.grad is not None and bool(yg.grad.abs().sum() > 0)
    torch.testing.assert_close(got, wide, rtol=1e-6, atol=0.0)
    torch.testing.assert_close(got, out.detach(), rtol=1e-6, atol=0.0)
