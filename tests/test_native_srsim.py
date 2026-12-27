"""SR-SIM / SR-SIMc kernels against the PyTorch formulation in float64."""

from __future__ import annotations

import math

import pytest
import torch

import native_spectral as ns
from frame_analytics import srsim, srsimc

BOTH = pytest.mark.parametrize("fn", [srsim, srsimc])


@pytest.fixture(params=ns.DEVICES)
def device(request):
    return request.param


@pytest.fixture
def calls(monkeypatch, device):
    return ns.Calls(monkeypatch, device)


# saliency maps of 64 x 64, with prime, composite and odd sides; the bilinear
# resize of tiny pictures; one row, one column
@BOTH
@pytest.mark.parametrize("hw", [(256, 256), (47, 61), (122, 150), (90, 700), (13, 16), (12, 15), (3, 9),
                                (2, 2), (1, 9), (9, 1), (24, 404)])
def test_sizes(calls, device, fn, hw):
    ns.check(calls, fn, (2, 3) + hw, device)


@BOTH
# box mean by 2, 4 and 5, edges repeated: by 5 a window can end four columns past the picture
@pytest.mark.parametrize("hw", [(401, 386), (1078, 1917), (1300, 1301)])
def test_downsampled(calls, device, fn, hw):
    ns.check(calls, fn, (1, 3) + hw, device, torch.uint8)


@BOTH
@pytest.mark.parametrize("hw", [(1537, 1799), (2305, 2311)])     # by 6 and 9: other pieces of the window
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_large_windows(calls, device, fn, hw, dtype):
    ns.check(calls, fn, (1, 3) + hw, device, dtype)


@BOTH
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_dtypes(calls, device, fn, dtype):
    ns.check(calls, fn, (1, 3, 70, 66), device, dtype)


@BOTH
def test_no_downsample(calls, device, fn):
    ns.check(calls, fn, (1, 3, 400, 420), device, torch.uint8, downsample=False)


@BOTH
def test_gray_and_luma(calls, device, fn):
    ns.check(calls, fn, (2, 1, 60, 77), device, torch.uint8)
    for luma in ("bt601", "bt709", "matlab"):
        ns.check(calls, fn, (1, 3, 60, 77), device, torch.uint8, luma=luma, crop_border=3)
        ns.check(calls, fn, (1, 3, 60, 77), device, luma=luma)


@pytest.mark.parametrize("weight", [0.0, 0.4, 2.0])
def test_chroma_weight(calls, device, weight):
    x, y, L, got = ns.check(calls, srsimc, (1, 3, 80, 77), device, torch.uint8, chroma_weight=weight)
    plain = calls.native(srsim, x, y, data_range=L, reduction="none")
    assert (abs(float(got) - float(plain)) < 1e-12) == (weight == 0.0)


def test_chroma_weight_nan(calls, device):
    x, y, L = ns.make_pair((1, 3, 40, 44), device)
    with torch.no_grad():
        assert srsimc(x, y, data_range=L, chroma_weight=float("nan")).isnan()


# spectra whose squares leave the range of float32; almost nothing but C in one image
@BOTH
@pytest.mark.parametrize("gains, tol", [((1e-40, 1e-40), 3e-4), ((1e18, 1e18), 1e-6), ((1.0, 1e4), 1e-6)])
def test_gain(calls, device, fn, gains, tol):
    x, y, L = ns.make_pair((1, 3, 90, 110), device)
    x, y = x * gains[0], y * gains[1]
    got = calls.native(fn, x, y, data_range=L)
    want = ns.reference(calls, fn, x, y, data_range=L)
    assert abs(float(got) - float(want)) < tol


@BOTH
def test_batch(calls, device, fn):
    ns.check_batch(calls, fn, (5, 3, 60, 52), device)


@BOTH
def test_views(calls, device, fn):
    ns.check_views(calls, fn, device)


@BOTH
def test_identity(calls, device, fn):
    x, _, _ = ns.make_pair((2, 3, 80, 75), device)
    ones = torch.ones(2, dtype=torch.float64, device=device)
    assert torch.equal(calls.native(fn, x, x.clone(), data_range=1.0, reduction="none"), ones)
    flat = torch.full((2, 3, 80, 75), 0.5, device=device)
    assert torch.equal(calls.native(fn, flat, flat.clone(), data_range=1.0, reduction="none"), ones)


def test_one_pixel_and_fallbacks(calls, device):
    ns.check_fallbacks(calls, srsim, device)
    ns.check_fallbacks(calls, srsimc, device)
    x, y, L = ns.make_pair((1, 3, 1, 1), device)              # PyTorch's, silently or not
    with pytest.warns(RuntimeWarning, match="SR-SIM"), torch.no_grad():
        got = srsim(x, y, data_range=L)
    assert float(got) == float(calls.torch(srsim, x, y, data_range=L))


PATTERNS = ["rectangle", "ramp", "bars", "checkerboard"]


def pattern_pair(name, h, w, change, dtype=torch.uint8, device="cpu"):
    """``(x, y, data_range)``: an exact pattern, and it blurred or partly lighter.
    Most of its spectrum is zero, where the saliency takes a logarithm."""
    x = torch.full((1, 3, h, w), 0.3)
    if name == "rectangle":
        x[..., h // 3:h // 2, w // 4:w // 2] = 0.8
    elif name == "ramp":
        x[:] = torch.arange(w) * 255 // w / 255
    elif name == "bars":
        for i in range(8):
            for c in range(3):
                x[:, c, :, i * w // 8:(i + 1) * w // 8] = 0.75 * (i >> c & 1)
    else:
        x[:] = 0.1 + 0.8 * ((torch.arange(h).view(-1, 1) // 32 + torch.arange(w) // 32) % 2)
    if change == "blur":
        y = torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    else:
        y = x.clone()
        y[..., :h // 2, :w // 2] += 0.05
    if dtype == torch.uint8:
        return (x * 255).round().byte().to(device), (y * 255).round().byte().to(device), 255.0
    return x.to(device, dtype), y.to(device, dtype), 1.0


@pytest.mark.parametrize("name", PATTERNS)
@pytest.mark.parametrize("hw", [(1080, 1920), (480, 640), (256, 256), (97, 113)])
def test_exact_patterns(calls, device, hw, name):
    """No worse than PyTorch in float32, unless the float64 score is itself not
    known any better: phases of coefficients that are zero are rounding noise."""
    g = torch.Generator(device).manual_seed(0)

    def nudge(t):
        t = t.double()
        return t * (1 + 4e-15 * torch.randn(t.shape, generator=g, device=device, dtype=t.dtype))

    for change, dtype, fn in (("blur", torch.uint8, srsim), ("shift", torch.uint8, srsimc),
                              ("blur", torch.float32, srsimc), ("shift", torch.float32, srsim)):
        x, y, L = pattern_pair(name, *hw, change, dtype, device)
        want = float(ns.reference(calls, fn, x, y, data_range=L))
        single = abs(float(calls.torch(fn, x, y, data_range=L)) - want)
        unsure = max(abs(float(ns.reference(calls, fn, nudge(x), nudge(y), data_range=L)) - want)
                     for _ in range(3))
        got = abs(float(calls.native(fn, x, y, data_range=L)) - want)
        assert got <= max(single, 10 * unsure, 1e-5), (change, dtype, got, single, unsure)
        assert got < 5e-3, (change, dtype, got, single, unsure)


@BOTH
def test_patterns_in_a_batch(calls, device, fn):
    """Patterns among pictures, in either image: each pair scores what it scores alone."""
    x, y, L = ns.make_pair((7, 3, 120, 164), device, torch.uint8)
    for i, name in ((1, "bars"), (2, "ramp"), (5, "checkerboard")):
        a, b, _ = pattern_pair(name, 120, 164, "shift", device=device)
        x[i] = a[0]
        if i != 2:
            y[i] = b[0]
    each = calls.native(fn, x, y, data_range=L, reduction="none")
    alone = torch.cat([calls.native(fn, x[i:i + 1], y[i:i + 1], data_range=L, reduction="none") for i in range(7)])
    assert torch.allclose(each, alone, rtol=0, atol=1e-12)
    assert torch.equal(calls.native(fn, x, x.clone(), data_range=L, reduction="none"), torch.ones_like(each))


@BOTH
def test_patterns_nonfinite(calls, device, fn):
    x, y, _ = pattern_pair("rectangle", 90, 101, "shift", torch.float32, device)
    for value in (math.nan, math.inf, -math.inf):
        for bad in (x, y):
            a, b = x.clone(), y.clone()
            (a if bad is x else b)[0, 1, 31, 32] = value
            assert calls.native(fn, a, b, data_range=1.0).isnan()


@pytest.mark.skipif("cuda" not in ns.DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("shape", [(1, 3, 1080, 1920), (2, 3, 97, 113)])
def test_patterns_work_memory_and_graph(calls, monkeypatch, device, shape):
    """The way patterns take, in poisoned memory and in a graph captured on a picture."""
    picture = ns.make_pair

    def pair(shape, device, dtype, seed=1):
        if seed == 0:
            return picture(shape, device, dtype, seed)
        x, y, L = pattern_pair(PATTERNS[seed], *shape[2:], "shift", dtype, device)
        return x.repeat(shape[0], 1, 1, 1), y.repeat(shape[0], 1, 1, 1), L

    monkeypatch.setattr(ns, "make_pair", pair)
    ns.check_work_memory(calls, monkeypatch, srsimc, shape)
    monkeypatch.setattr(ns, "make_pair", lambda shape, device, dtype, seed=0: pair(shape, device, dtype, seed))
    ns.check_graph(calls, srsimc, shape)


@BOTH
def test_nonfinite(calls, device, fn):
    ns.check_nonfinite(calls, fn, device)


def test_threads(calls, device):
    ns.check_threads(calls, srsim, device)


@pytest.mark.skipif("cuda" not in ns.DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("shape", [(1, 3, 1080, 1920), (3, 3, 97, 113)])
def test_work_memory_and_graph(calls, monkeypatch, device, shape):
    ns.check_work_memory(calls, monkeypatch, srsimc, shape)
    ns.check_graph(calls, srsimc, shape)
