"""The fused IW-SSIM kernels against the PyTorch formulation."""

import contextlib
import importlib
import types

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native as nat

I = importlib.import_module("frame_analytics.iwssim")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.fixture(params=DEVICES)
def device(request):
    if not nat.available(torch.zeros(1, device=request.param)):
        pytest.skip(f"no image-metric kernels for {request.param}")
    return request.param


@pytest.fixture(autouse=True)
def _eager_reference():
    threads = torch.get_num_threads()
    torch.set_num_threads(min(threads, 4))
    fa.set_compile_enabled(False)
    yield
    fa.set_compile_enabled(True)
    torch.set_num_threads(threads)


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


@contextlib.contextmanager
def _float32_guards():
    """The definition's variance floor and pseudo-inverse cutoff follow the
    working precision; a float64 reference needs those of float32."""
    finfo, pinv = torch.finfo, torch.linalg.pinv
    eps = finfo(torch.float32).eps
    torch.finfo = lambda dt=None: types.SimpleNamespace(eps=eps)
    torch.linalg.pinv = lambda a: pinv(a, rtol=a.shape[-1] * eps, hermitian=True)
    try:
        yield
    finally:
        torch.finfo, torch.linalg.pinv = finfo, pinv


def reference(x, y, L, **kw):
    with nat.disabled(), _float32_guards():
        return fa.iw_ssim(x, y, data_range=L, reduction="none", dtype=torch.float64, **kw)


@pytest.mark.parametrize("shape", [(1, 3, 180, 211), (2, 1, 177, 300), (1, 1, 301, 176)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32])
def test_matches_float64(device, shape, dtype, calls):
    x, y = pair(shape, dtype, device)
    L = 255.0 if dtype == torch.uint8 else 1.0
    got = fa.iw_ssim(x, y, data_range=L, reduction="none")
    assert calls and got.dtype == torch.float64 and got.shape == (shape[0],)
    assert torch.allclose(got, reference(x, y, L), rtol=0, atol=3e-7)


@pytest.mark.parametrize("opt", [
    dict(num_scales=2), dict(num_scales=3), dict(num_scales=6, scale_weights=[0.1, 0.2, 0.3, 0.2, 0.1, 0.1]),
    dict(sigma=1.1), dict(K=(0.02, 0.05)), dict(sigma_nsq=2.0), dict(scale_weights=[0.0, 0.5, 1.0, 0.2, 2.0])])
def test_options(device, opt, calls):
    side = 11 * 32 if opt.get("num_scales") == 6 else 190
    x, y = pair((1, 2, side, side + 9), torch.uint8, device)
    got = fa.iw_ssim(x, y, data_range=255.0, reduction="none", **opt)
    assert calls
    assert torch.allclose(got, reference(x, y, 255.0, **opt), rtol=0, atol=3e-7)


def test_minimum_size(device):
    for scales, side in ((5, 176), (2, 22)):
        x, y = pair((1, 1, side, side), device=device)
        got = fa.iw_ssim(x, y, data_range=1.0, num_scales=scales, reduction="none")
        assert torch.allclose(got, reference(x, y, 1.0, num_scales=scales), rtol=0, atol=1e-6)
        with pytest.raises(ValueError):
            fa.iw_ssim(x[..., 1:], y[..., 1:], data_range=1.0, num_scales=scales)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_narrow_floats(device, dtype):
    x, y = pair((1, 3, 180, 199), dtype, device)
    assert float(fa.iw_ssim(x, y, data_range=1.0)) == float(fa.iw_ssim(x.float(), y.float(), data_range=1.0))


def test_identical_and_degenerate(device):
    x, y = pair((2, 3, 180, 190), torch.uint8, device)
    assert fa.iw_ssim(x, x.clone(), data_range=255.0, reduction="none").tolist() == [1.0, 1.0]
    # no detail in the reference, half of it flat, and detail along one axis
    # only (a covariance without full rank)
    flat = torch.full((1, 1, 180, 190), 0.5, device=device)
    half = flat.clone()
    half[..., 90:] = pair((1, 1, 180, 100), device=device)[0]
    rows = flat + 0.2 * torch.rand((180, 1), generator=torch.Generator().manual_seed(3)).to(device)
    noisy = (flat + 0.1 * pair((1, 1, 180, 190), device=device)[1]).clamp(0, 1)
    for a, b in ((flat, flat + 0.1), (flat, noisy), (noisy, flat), (half, noisy), (rows, rows + 0.05 * noisy)):
        got = fa.iw_ssim(a, b, data_range=1.0, reduction="none")
        assert torch.allclose(got, reference(a, b, 1.0), rtol=0, atol=2e-5)


def test_batch_crop_luma_and_reduction(device):
    x, y = pair((3, 3, 200, 197), torch.uint8, device)
    kw = dict(data_range=255.0)
    each = fa.iw_ssim(x, y, reduction="none", **kw)
    single = torch.stack([fa.iw_ssim(x[i:i + 1], y[i:i + 1], **kw) for i in range(3)])
    assert torch.allclose(each, single, rtol=0, atol=2e-8)          # tiles depend on the batch size
    mean = fa.iw_ssim(x, y, **kw)
    assert mean.shape == () and abs(float(mean) - float(each.mean())) < 1e-12
    assert fa.iw_ssim(x[:1], y[:1], **kw).shape == ()
    crop = fa.iw_ssim(x, y, crop_border=7, reduction="none", **kw)
    inner = [t[..., 7:-7, 7:-7].contiguous() for t in (x, y)]
    assert torch.equal(crop, fa.iw_ssim(*inner, reduction="none", **kw))
    luma = fa.iw_ssim(x, y, luma="matlab", crop_border=4, reduction="none", **kw)
    assert torch.allclose(luma, reference(x, y, 255.0, luma="matlab", crop_border=4), rtol=0, atol=3e-7)


def test_nothing_in_common(device):
    """SSIM next to 0 at the coarsest scale: 1 - (1 - ssim) has no digits left."""
    noise = pair((1, 1, 180, 190), device=device)[1]
    black, white = torch.zeros_like(noise), torch.ones_like(noise)
    for a, b in ((black, noise), (black, white), (noise, black), (white, black)):
        got = fa.iw_ssim(a, b, data_range=1.0, reduction="none")
        assert torch.allclose(got, reference(a, b, 1.0), rtol=0, atol=1e-6)


@pytest.mark.parametrize("scale", [1e5, 3e6, 1e9, 1e12])
def test_far_out_of_range(device, scale, calls):
    """Factors too large to multiply two or three at a time, or for float32."""
    x, y = pair((1, 1, 180, 180), device=device)
    x, y = x * scale, y * scale
    got = fa.iw_ssim(x, y, data_range=1.0, reduction="none")
    assert calls and torch.allclose(got, reference(x, y, 1.0), rtol=0, atol=1e-5)


@pytest.mark.parametrize("gain", [30.0, 1e3, 1e5])
def test_one_image_far_brighter(device, gain):
    """y = x - (x - y) keeps no digit of y where x dwarfs it."""
    x, y = pair((1, 1, 180, 190), device=device, noise=0.2)
    bright = x.clone()
    bright[..., 50:120, 40:101] *= gain                  # odd edges: blocks on either side of them
    for a, b in ((bright, y), (y, bright), (bright[..., 45:, 41:], y[..., 45:, 41:])):
        got = fa.iw_ssim(a, b, data_range=1.0, reduction="none", num_scales=4)
        assert torch.allclose(got, reference(a, b, 1.0, num_scales=4), rtol=0, atol=1e-6)


def test_uint8_far_above_the_data_range(device):
    x, y = pair((1, 1, 180, 190), torch.uint8, device=device)
    y = y // 100
    got = fa.iw_ssim(x, y, data_range=1.0, reduction="none")
    assert torch.allclose(got, reference(x, y, 1.0), rtol=0, atol=1e-6)


def test_no_number_where_float32_ends(device):
    x, y = pair((1, 1, 180, 180), device=device)
    for scale in (1e15, 1e18, 1e25):
        assert torch.isnan(fa.iw_ssim(x * scale, y * scale, data_range=1.0))


def test_scratch_is_never_read(device):
    """The buffers of one call reach the next as they are."""
    x, y = pair((1, 1, 181, 203), device=device)
    first = fa.iw_ssim(x, y, data_range=1.0)
    fa.iw_ssim(x, y * float("nan"), data_range=1.0)
    assert torch.equal(fa.iw_ssim(x, y, data_range=1.0), first)


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_nan_propagates(device, bad):
    """In the reference too, where torch.linalg.eigh raises."""
    x, y = pair((3, 1, 180, 183), device=device)
    y[1, 0, 60, 70] = bad
    x[2, 0, 60, 182] = bad
    got = fa.iw_ssim(x, y, data_range=1.0, reduction="none")
    assert torch.isfinite(got[0]) and torch.isnan(got[1:]).all()


def test_other_paths_stay_pytorch(device, calls):
    x, y = pair((1, 1, 180, 180), device=device)
    fa.iw_ssim(x.double(), y.double(), data_range=1.0)
    fa.iw_ssim(x, y, data_range=1.0, dtype=torch.float64)
    for opt in (dict(num_scales=1), dict(win_size=9), dict(blk_size=5), dict(parent=False),
                dict(weight_mode="ratio"), dict(uniform_weights=True)):
        fa.iw_ssim(x, y, data_range=1.0, **opt)
    y.requires_grad_(True)
    fa.iw_ssim(x, y, data_range=1.0).backward()
    assert not calls and y.grad.abs().sum() > 0
    with torch.no_grad():
        fa.iw_ssim(x, y, data_range=1.0)
    assert calls and set(calls) == {"iw_ssim"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_graph_capture():
    """Nothing in the CUDA path waits for the device: a graph can hold it."""
    x, y = pair((1, 3, 180, 200), torch.uint8, "cuda")
    if not nat.available(x):
        pytest.skip("no kernels")
    fa.iw_ssim(x, y, data_range=255.0)                # the scratch size is cached
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fa.iw_ssim(x, y, data_range=255.0, reduction="none")
    x2, y2 = pair((1, 3, 180, 200), torch.uint8, "cuda", seed=5)
    x.copy_(x2)
    y.copy_(y2)
    graph.replay()
    assert torch.equal(out, fa.iw_ssim(x2, y2, data_range=255.0, reduction="none"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
class TestStreaming:
    """StreamingMetrics holds IW-SSIM in its graph when, and only when, the
    CUDA kernel takes the frames."""

    SHAPE = (1, 3, 180, 200)

    @pytest.fixture(autouse=True)
    def _kernels(self):
        if not nat.available(torch.zeros(1, device="cuda")):
            pytest.skip("no kernels")

    @pytest.mark.parametrize("metrics", [("iw_ssim",), ("psnr", "iw_ssim", "vifp", "ssim")])
    def test_captured(self, metrics):
        sm = fa.StreamingMetrics(self.SHAPE, metrics=metrics)
        assert sm.graph_captured
        for seed in (1, 2, 1):
            x, y = pair(self.SHAPE, torch.uint8, "cuda", seed=seed, noise=0.02 * seed)
            got = sm.update(x, y)
            assert got["iw_ssim"] == float(fa.iw_ssim(x, y, data_range=255.0))
            if "vifp" in metrics:
                assert got["vifp"] == float(fa.vifp(x, y, data_range=255.0))
                assert got["psnr"] == pytest.approx(float(fa.psnr(x, y, data_range=255.0)), abs=1e-4)

    def test_eager_without_kernels(self):
        x, y = pair(self.SHAPE, torch.uint8, "cuda")
        with nat.disabled():
            sm = fa.StreamingMetrics(self.SHAPE, metrics=("iw_ssim", "psnr"))
            got = sm.update(x, y)
            assert not sm.graph_captured
            assert got["iw_ssim"] == pytest.approx(float(fa.iw_ssim(x, y, data_range=255.0)), abs=1e-6)

    def test_eager_for_float64(self):
        x, y = pair(self.SHAPE, device="cuda")
        sm = fa.StreamingMetrics(self.SHAPE, metrics=("iw_ssim",), dtype=torch.float64, data_range=1.0)
        assert not sm.graph_captured
        assert sm.update(x.double(), y.double())["iw_ssim"] == pytest.approx(
            float(fa.iw_ssim(x.double(), y.double(), data_range=1.0)), abs=1e-9)
