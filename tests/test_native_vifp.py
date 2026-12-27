"""The fused VIFp kernels against the PyTorch formulation."""

import importlib

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native as nat

V = importlib.import_module("frame_analytics.vifp")   # the package attribute is the function
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    if not nat.available(torch.zeros(1, device=request.param)):
        pytest.skip(f"no image-metric kernels for {request.param}")
    return request.param


@pytest.fixture(autouse=True)
def _eager_reference():
    fa.set_compile_enabled(False)
    yield
    fa.set_compile_enabled(True)


@pytest.fixture
def calls(monkeypatch):
    """Names of the kernels that ran."""
    seen, orig = [], nat.call
    monkeypatch.setattr(nat, "call", lambda t, name, *a: (seen.append(name), orig(t, name, *a))[1])
    return seen


def pair(shape, dtype=torch.float32, device="cpu", seed=0, noise=0.05):
    g = torch.Generator().manual_seed(seed)
    n, c, h, w = shape
    yy, xx = torch.meshgrid(torch.linspace(0, 5, h), torch.linspace(0, 9, w), indexing="ij")
    x = 0.5 + 0.3 * torch.sin(xx + yy + torch.arange(n * c).view(n, c, 1, 1)) + 0.1 * torch.rand(shape, generator=g)
    y = x + noise * torch.randn(shape, generator=g)
    x, y = x.clamp(0, 1), y.clamp(0, 1)
    if dtype == torch.uint8:
        x, y = (x * 255).round(), (y * 255).round()
    return x.to(dtype).to(device), y.to(dtype).to(device)


def reference(x, y, L, num_scales=4, sigma_n_sq=2.0):
    """float64 evaluation of the float32 path's definition: its relative
    variance floor is 1e-5, the float64 path's 1e-12 (a different score)."""
    unit = (L / 255.0) ** 2
    x, y = x.double(), y.double()
    num = den = 0
    for s in range(num_scales):
        win = V._gaussian_1d((1 << (num_scales - s)) + 1, device=x.device, dtype=torch.float64)
        if s:
            x, y = (V._filter_nchw(t, win)[..., ::2, ::2] for t in (x, y))
        a, b = V._epi_chunk(V._moments(x, y, win, None), sigma_n_sq * unit, 1e-10 * unit, 1e-5)
        num, den = num + a.sum((1, 2)), den + b.sum((1, 2))
    return num / den


@pytest.mark.parametrize("shape", [(1, 3, 90, 131), (2, 1, 41, 200), (1, 2, 300, 129), (1, 1, 41, 41)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_matches_float64(device, shape, dtype, calls):
    x, y = pair(shape, dtype, device)
    L = 255.0 if dtype == torch.uint8 else 1.0
    got = fa.vifp(x, y, data_range=L, reduction="none")
    assert calls and got.dtype == torch.float64 and got.shape == (shape[0],)
    assert torch.allclose(got, reference(x, y, L), rtol=0, atol=6e-6)


@pytest.mark.parametrize("opt", [dict(num_scales=1), dict(num_scales=2), dict(num_scales=3),
                                 dict(sigma_n_sq=0.5)])
def test_options(device, opt, calls):
    x, y = pair((1, 3, 97, 150), torch.uint8, device)
    got = fa.vifp(x, y, data_range=255.0, reduction="none", **opt)
    assert calls
    assert torch.allclose(got, reference(x, y, 255.0, **opt), rtol=0, atol=6e-6)


def test_minimum_size(device):
    side = V._min_side(4)
    x, y = pair((1, 1, side, side), device=device)
    assert torch.allclose(fa.vifp(x, y, data_range=1.0, reduction="none"), reference(x, y, 1.0),
                          rtol=0, atol=6e-6)
    with pytest.raises(ValueError):
        fa.vifp(x[..., 1:], y[..., 1:], data_range=1.0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_narrow_floats(device, dtype):
    x, y = pair((1, 3, 80, 99), dtype, device)
    a = fa.vifp(x, y, data_range=1.0)
    assert float(a) == float(fa.vifp(x.float(), y.float(), data_range=1.0))


def test_identical_flat_and_offset(device):
    x, y = pair((2, 3, 70, 64), torch.uint8, device)
    assert fa.vifp(x, x.clone(), data_range=255.0, reduction="none").tolist() == [1.0, 1.0]
    mixed = torch.stack([x[0], y[1]])
    r = fa.vifp(x, mixed, data_range=255.0, reduction="none")
    assert r[0] == 1.0 and r[1] < 1.0
    # no variance anywhere: 1 for equal means, 0 otherwise
    flat = torch.full((1, 1, 64, 64), 0.5, device=device)
    bump = flat.clone()
    bump[..., 0, 0] += 1e-5
    for other in (flat + 0.1, bump):
        got = fa.vifp(flat, other, data_range=1.0)
        with nat.disabled():
            assert float(got) == float(fa.vifp(flat, other, data_range=1.0))


def test_batch_crop_luma_and_reduction(device):
    x, y = pair((3, 3, 120, 101), torch.uint8, device)
    kw = dict(data_range=255.0)
    each = fa.vifp(x, y, reduction="none", **kw)
    single = torch.stack([fa.vifp(x[i:i + 1], y[i:i + 1], **kw) for i in range(3)])
    # one thread cuts a batch and a single image into different tiles
    assert torch.allclose(each, single, rtol=0, atol=1e-9)
    mean = fa.vifp(x, y, **kw)
    assert mean.shape == () and abs(float(mean) - float(each.mean())) < 1e-12
    assert fa.vifp(x[:1], y[:1], **kw).shape == ()
    crop = fa.vifp(x, y, crop_border=7, reduction="none", **kw)
    inner = [t[..., 7:-7, 7:-7].contiguous() for t in (x, y)]
    assert torch.equal(crop, fa.vifp(*inner, reduction="none", **kw))
    luma = fa.vifp(x, y, luma="matlab", crop_border=4, reduction="none", **kw)
    with nat.disabled():
        old = fa.vifp(x, y, luma="matlab", crop_border=4, reduction="none", **kw)
    assert torch.allclose(luma, old, rtol=0, atol=1e-5)


@pytest.mark.parametrize("scale", [1e4, 3e5, 3e6, 3e7, 1e9, 1e15])
def test_far_out_of_range(device, scale, calls):
    """Products of three variances leave float32 from about 1e6 times the data
    range, single terms are too large to fold four at a time before that."""
    x, y = pair((2, 1, 64, 67), device=device)
    x[0], y[0] = x[0] * scale, y[0] * scale
    x[1, :, 20:30, 11:42] *= scale                       # both ways in one row
    got = fa.vifp(x, y, data_range=1.0, reduction="none")
    assert calls and torch.allclose(got, reference(x, y, 1.0), rtol=0, atol=1e-5)


def test_no_number_where_squares_overflow(device):
    x, y = pair((1, 1, 64, 64), device=device)
    assert torch.isnan(fa.vifp(x * 1e21, y * 1e21, data_range=1.0))


@pytest.mark.parametrize("L", [1e-9, 1e-5, 65535.0, 1e9])
def test_any_data_range(device, L):
    x, y = pair((1, 1, 64, 64), device=device)
    got = fa.vifp(x * L, y * L, data_range=L, reduction="none")
    assert torch.allclose(got, reference(x * L, y * L, L), rtol=0, atol=6e-6)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nan_and_inf_as_pytorch(device, bad, calls):
    """No plausible score for an image with a broken pixel."""
    x, y = pair((4, 1, 64, 75), device=device)
    x[1, 0, 30, 71] = bad
    y[2, 0, 30, 71] = bad
    x[3, 0, 0, 0] = y[3, 0, 0, 0] = bad
    got = fa.vifp(x, y, data_range=1.0, reduction="none")
    assert calls
    with nat.disabled():
        old = fa.vifp(x, y, data_range=1.0, reduction="none")
    assert torch.allclose(got, old, rtol=0, atol=1e-5, equal_nan=True)
    assert torch.isfinite(got[0]) and torch.isnan(got[2])


def test_scratch_is_never_read(device):
    """The buffers of one call reach the next as they are."""
    x, y = pair((1, 1, 64, 67), device=device)
    first = fa.vifp(x, y, data_range=1.0)
    fa.vifp(x * float("nan"), y, data_range=1.0)
    assert torch.equal(fa.vifp(x, y, data_range=1.0), first)


def test_other_paths_stay_pytorch(device, calls):
    x, y = pair((1, 1, 64, 64), device=device)
    fa.vifp(x.double(), y.double(), data_range=1.0)
    fa.vifp(x, y, data_range=1.0, dtype=torch.float64)
    y.requires_grad_(True)
    fa.vifp(x, y, data_range=1.0).backward()
    assert not calls and y.grad.abs().sum() > 0
    with torch.no_grad():
        fa.vifp(x, y, data_range=1.0)
    assert calls == ["vifp"] * len(calls) and calls
