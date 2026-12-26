"""The DSS kernels against the PyTorch path run in float64."""

from __future__ import annotations

import math
import sys
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import _iqa_native as nat

DEVICES = [d for d in ("cpu", "cuda") if d == "cpu" or torch.cuda.is_available()]

pytestmark = pytest.mark.skipif(not nat.status()["cpu"], reason="no image-metric kernels")


@pytest.fixture(autouse=True)
def _eager():
    fa.set_compile_enabled(False)
    yield
    fa.set_compile_enabled(True)


@pytest.fixture
def calls(monkeypatch):
    seen, orig = [], nat.call
    monkeypatch.setattr(nat, "call", lambda *a, **k: (seen.append(a[1]), orig(*a, **k))[1])
    return seen


def pair(n=1, c=3, h=64, w=96, seed=0, dtype=torch.uint8, dev="cpu", noise=0.06):
    g = torch.Generator().manual_seed(seed)
    yy, xx = torch.linspace(0, 1, h).view(h, 1), torch.linspace(0, 1, w)
    x = 0.5 + 0.3 * torch.sin(14 * xx + 6 * yy) + 0.2 * (torch.rand(n, c, h, w, generator=g) - 0.5)
    y = (x + noise * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if dtype == torch.uint8:
        return (x * 255).byte().to(dev), (y * 255).byte().to(dev), 255.0
    return x.to(dtype).to(dev), y.to(dtype).to(dev), 1.0


def check(x, y, L, tol=2e-7, **kw):
    got = fa.dss(x, y, data_range=L, reduction="none", **kw)
    with nat.disabled(), torch.no_grad():
        ref = fa.dss(x.double(), y.double(), data_range=L, reduction="none",
                     dtype=torch.float64, **kw)
    assert got.shape == ref.shape and got.dtype == ref.dtype and got.device == x.device
    torch.testing.assert_close(got, ref, rtol=0.0, atol=tol)
    return got


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_matches_float64(dev, dtype, calls):
    check(*pair(2, 3, 135, 203, dtype=dtype, dev=dev))
    assert "dss" in calls


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("shape", [(1, 1, 8, 8), (1, 3, 8, 70), (1, 3, 90, 17), (2, 4, 57, 66),
                                   (3, 1, 120, 115), (2, 2, 760, 712), (1, 1, 1200, 1604)])
def test_sizes(dev, shape):
    # the last two pool their maps in one and in four parts on CUDA
    check(*pair(*shape, dev=dev))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kw", [
    dict(crop_border=5), dict(luma="bt709"), dict(luma="matlab", crop_border=3),
    dict(percentile=0.2), dict(percentile=1.0), dict(percentile=1e-6), dict(sigma_weight=1.0),
    dict(sigma_similarity=0.8)])
def test_options(dev, kw, calls):
    check(*pair(2, 3, 149, 180, dev=dev), **kw)
    assert "dss" in calls


@pytest.mark.parametrize("dev", DEVICES)
def test_pooling_of_uneven_maps(dev):
    # 135 x 150 blocks: fewer non-zero entries than are pooled, all of them in
    # one place, many equal entries, and pooling most or all of the map
    x, y, L = pair(1, 1, 1080, 1200, dtype=torch.float32, dev=dev)
    few = x.clone()
    few[..., 400:460, 300:500] = y[..., 400:460, 300:500]
    check(x, few, L)
    corner = x.clone()
    corner[..., :300, :400] = y[..., :300, :400]
    check(x, corner, L)
    tile = x[..., :64, :80].repeat(1, 1, 17, 15)[..., :1080, :]
    other = y[..., :64, :80].repeat(1, 1, 17, 15)[..., :1080, :]
    check(tile, other, L)
    check(x, y, L, percentile=0.6)
    check(x, y, L, percentile=1.0)


def checkerboard(side, dev):
    """Black and white 8x8 blocks, and the opposite image: every window away
    from the border has the same, largest, dissimilarity."""
    b = torch.arange(side, device=dev) // 8
    x = (b.view(side, 1) + b).remainder(2).float().expand(1, 1, side, side)
    return x, 1 - x


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("side", [440, 1024])          # select on the map; bracket it first
@pytest.mark.parametrize("percentile", [1e-9, 0.05, 1.0])
def test_equal_worst_samples(dev, side, percentile):
    x, y = checkerboard(side, dev)
    check(x, y, 1.0, percentile=percentile)
    # 0..255 samples called 0..1: the correlation term rounds to its limit, -1
    check(x * 255, y * 255, 1.0, percentile=percentile)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("shape", [(3, 3, 96, 104), (2, 1, 736, 800)])
def test_identity_batch_and_reduction(dev, shape):
    x, y, L = pair(*shape, dev=dev)
    same = fa.dss(x, x.clone(), data_range=L, reduction="none")
    assert torch.equal(same, torch.ones_like(same))
    each = fa.dss(x, y, data_range=L, reduction="none")
    assert each.shape == (shape[0],) and each.dtype == torch.float64
    one = torch.stack([fa.dss(x[i:i + 1], y[i:i + 1], data_range=L) for i in range(shape[0])])
    torch.testing.assert_close(each, one, rtol=2e-9, atol=0.0)
    for red in ("mean", "sum"):
        got = fa.dss(x, y, data_range=L, reduction=red)
        assert got.shape == ()
        torch.testing.assert_close(got, getattr(each, red)(), rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size", [(160, 200), (800, 960)])
def test_nan(dev, size):
    # pooled last, so a stray NaN does not reach the score; a NaN image does
    x, y, L = pair(1, 1, *size, dtype=torch.float32, dev=dev)
    y[0, 0, 20, 33] = math.nan
    check(x, y, L)
    y[:] = math.nan
    assert math.isnan(float(fa.dss(x, y, data_range=L)))


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("shape", [(2, 3, 120, 96), (1, 1, 800, 960), (3, 1, 600, 640)])
def test_scratch_memory_and_graph_replay(shape):
    # the work buffer is whatever the allocator had, and a replay finds its own leftovers
    x, y, L = pair(*shape, dev="cuda")
    score = lambda: fa.dss(x, y, data_range=L, reduction="none")
    want = score()
    for fill in (0, 1, 127, 255):
        junk = torch.full((64 << 20,), fill, dtype=torch.uint8, device="cuda")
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
def test_more_planes_than_a_launch_takes(monkeypatch):
    monkeypatch.setattr(nat, "_warned", set())
    x, y, L = pair(65536, 1, 8, 8, dev="cuda")
    with pytest.warns(RuntimeWarning, match="DSS kernel declined"):
        got = fa.dss(x, y, data_range=L, reduction="none")
    head = fa.dss(x[:-1], y[:-1], data_range=L, reduction="none")
    torch.testing.assert_close(got[:-1], head, rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("dev", DEVICES)
def test_no_subband_left(dev, calls):
    x, y, L = pair(dev=dev)
    with pytest.raises(RuntimeError):
        fa.dss(x, y, data_range=L, sigma_weight=0.2)
    assert not calls


@pytest.mark.parametrize("dev", DEVICES)
def test_other_calls_take_the_torch_path(dev, calls):
    x, y, L = pair(dtype=torch.float32, dev=dev)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wide = fa.dss(x.double(), y.double(), data_range=L)
        fa.dss(x, y, data_range=L, dtype=torch.float64)
        fa.dss(x, y, data_range=L, kernel_size=5)
        fa.dss(x, y, data_range=L, dct_size=4)
        fa.dss(x, y, data_range=L, sigma_weight=2.5)
        yg = y.clone().requires_grad_(True)
        out = fa.dss(x, yg, data_range=L)
        out.backward()
        assert not calls
        with torch.no_grad():
            got = fa.dss(x, yg, data_range=L)
        assert calls
    assert yg.grad is not None and bool(yg.grad.abs().sum() > 0)
    torch.testing.assert_close(got, wide, rtol=0.0, atol=1e-7)
