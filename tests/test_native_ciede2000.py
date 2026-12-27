"""The native CIEDE2000 kernels against the PyTorch path in float64."""

import importlib

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = 3e-6
ciede2000_module = importlib.import_module("frame_analytics.ciede2000")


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
        return fa.ciede2000(x, y, dtype=torch.float64, **kw)


def check(x, y, tol=TOL, **kw):
    kw = dict(dict(data_range=1.0 if x.is_floating_point() else 255.0, reduction="none"), **kw)
    out, want = fa.ciede2000(x, y, **kw), ref(x, y, **kw)
    assert out.shape == want.shape and out.dtype == want.dtype == torch.float64
    assert out.device == x.device
    assert ((out - want).abs() <= tol * want.abs().clamp_min(0.1)).all(), (out, want)
    return out


# smallest, one strip and its neighbours, odd, wide, tall
@pytest.mark.parametrize("hw", [(1, 1), (2, 3), (7, 9), (31, 257), (130, 255), (512, 20)])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
def test_sizes(dev, kernel_calls, hw, dtype):
    # (a handful of pixels averages no rounding out)
    check(*images((2, 3, *hw), sum(hw), dtype, dev), tol=TOL if hw[0] * hw[1] > 100 else 2e-5)
    assert set(kernel_calls) == {"ciede2000"}


@pytest.mark.parametrize("kw", [dict(kL=2.0), dict(kC=0.5, kH=3.0), dict(data_range=200.0)], ids=str)
def test_options(dev, kernel_calls, kw):
    check(*images((1, 3, 120, 91), 4, torch.uint8, dev), **kw)
    assert set(kernel_calls) == {"ciede2000"}


def test_extreme_weights(dev, kernel_calls):
    x, y = images((1, 3, 60, 71), 4, torch.uint8, dev)
    for kw in (dict(kL=1e6, kC=1e6), dict(kC=1e-6, kH=1e-6), dict(kL=1e-6, kC=1e6)):
        check(x, y, tol=1e-5, **kw)
    assert set(kernel_calls) == {"ciede2000"}
    kernel_calls.clear()
    for kw in (dict(kL=float("inf")), dict(kC=float("inf"), kH=1e30)):
        check(x, y, tol=1e-5, **kw)
    assert not kernel_calls


def flat(colours, dev, dtype=torch.float32, hw=(4, 5)):
    """One flat image per colour."""
    return torch.as_tensor(colours).view(-1, 3, 1, 1).expand(-1, -1, *hw).to(dev, dtype)


def test_hand_picked_pairs(dev, kernel_calls):
    """Colours, one at a time: greys, primaries, near-equal and hue-wrapping pairs."""
    a = [(0, 0, 0), (255, 255, 255), (128, 128, 128), (255, 0, 0), (0, 0, 255),
         (0, 255, 0), (12, 13, 14), (200, 30, 90), (255, 254, 255), (10, 200, 199)]
    b = [(255, 255, 255), (254, 255, 254), (129, 128, 127), (254, 1, 0), (0, 3, 250),
         (255, 0, 255), (14, 13, 12), (200, 90, 30), (255, 255, 255), (9, 200, 201)]
    check(flat(a, dev, torch.uint8), flat(b, dev, torch.uint8), tol=5e-5)
    assert kernel_calls


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32], ids=["u8", "f32"])
@pytest.mark.parametrize("kind", ["any", "near", "grey", "white", "black", "primary"])
def test_random_colours(dev, kernel_calls, kind, dtype):
    """Every single colour, not only a mean over them. The hue of a grey is
    2e-5 of chroma, which 500 (fx - fy) in float32 does not resolve."""
    g = torch.Generator().manual_seed(1)
    a = torch.rand(1500, 3, generator=g)
    b = {"near": (a + 0.02 * torch.randn(1500, 3, generator=g)).clamp(0, 1),
         "grey": torch.rand(1500, 1, generator=g).expand(-1, 3),
         "white": torch.ones(1500, 3), "black": torch.zeros(1500, 3),
         "primary": torch.randint(0, 2, (1500, 3), generator=g).float()}.get(kind, a.flip(0))
    if dtype is torch.uint8:
        a, b = (a * 255).round(), (b * 255).round()
    x, y = flat(a, dev, dtype, (1, 1)), flat(b, dev, dtype, (1, 1))
    kw = dict(data_range=1.0 if dtype is torch.float32 else 255.0, reduction="none")
    assert (fa.ciede2000(x, y, **kw) - ref(x, y, **kw)).abs().max() < 1e-4
    assert kernel_calls


def test_near_black_colours(dev, kernel_calls):
    """Samples over the whole exponent range of float32, down to subnormals."""
    g = torch.Generator().manual_seed(3)
    a, b = (10.0 ** (-40 * torch.rand(2, 3000, 3, generator=g, dtype=torch.float64))).float()
    x, y = flat(a, dev, hw=(1, 1)), flat(b, dev, hw=(1, 1))
    kw = dict(data_range=1.0, reduction="none")
    assert (fa.ciede2000(x, y, **kw) - ref(x, y, **kw)).abs().max() < 1e-4
    assert kernel_calls


def test_published_pairs(dev, kernel_calls):
    """The pairs of Sharma et al. (2005) inside the sRGB gamut, but for those
    whose hues are opposite to the last digit: RGB cannot hold them."""
    pairs = torch.tensor([
        (50, 2.5, 0, 50, 0, -2.5, 4.3065), (50, 2.5, 0, 73, 25, -18, 27.1492),
        (50, 2.5, 0, 61, -5, 29, 22.8977), (50, 2.5, 0, 58, 24, 15, 19.4535),
        (50, 2.5, 0, 50, 3.1736, 0.5854, 1.0), (50, 2.5, 0, 50, 3.2972, 0, 1.0),
        (50, 2.5, 0, 50, 1.8634, 0.5757, 1.0), (50, 2.5, 0, 50, 3.2592, 0.3350, 1.0),
        (61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731),
        (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
        (36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146),
        (90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441),
        (90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381),
        (6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377),
        (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082)], dtype=torch.float64)

    def rgb(lab):
        fy = (lab[:, 0] + 16) / 116
        f = torch.stack([fy + lab[:, 1] / 500, fy, fy - lab[:, 2] / 200], 1)
        xyz = torch.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29))
        m = torch.tensor(ciede2000_module._SRGB_TO_XYZ, dtype=torch.float64)
        lin = (xyz * torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)) @ torch.linalg.inv(m).T
        v = torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp_min(1e-9) ** (1 / 2.4) - 0.055)
        assert (v >= 0).all() and (v <= 1).all()
        return v

    x, y = flat(rgb(pairs[:, :3]), dev), flat(rgb(pairs[:, 3:6]), dev)
    for a, b in ((x, y), (y, x)):
        got = fa.ciede2000(a, b, data_range=1.0, reduction="none").cpu()
        assert (got - pairs[:, 6]).abs().max() < 1e-4
    assert kernel_calls


def test_nan(dev, kernel_calls):
    """A pixel with a NaN counts 0, one with an infinity is clipped."""
    x, y = images((2, 3, 40, 57), 8, torch.float32, dev)
    x[0, 1, 7, 9] = y[1, 2, 39, 56] = y[1, 0, 0, 0] = float("nan")
    x[1, 0, 20, 30], y[0, 1, 3, 3] = float("inf"), -float("inf")
    check(x, y)
    check(torch.full_like(x, float("nan")), y)
    check(x.half(), y.half())
    assert set(kernel_calls) == {"ciede2000"}


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_half(dev, kernel_calls, dtype):
    check(*images((1, 3, 90, 131), 3, dtype, dev))
    assert set(kernel_calls) == {"ciede2000"}


def test_identity(dev, kernel_calls):
    for dtype in (torch.uint8, torch.float32):
        x, _ = images((2, 3, 150, 171), 5, dtype, dev)
        out = fa.ciede2000(x, x.clone(), reduction="none")
        assert torch.equal(out, torch.zeros(2, dtype=torch.float64, device=dev))
    assert kernel_calls


def test_symmetric_in_the_images(dev):
    x, y = images((1, 3, 75, 90), 6, torch.uint8, dev)
    a, b = fa.ciede2000(x, y), fa.ciede2000(y, x)
    assert abs(a - b) <= TOL * a


def test_layouts(dev, kernel_calls):
    """Views that start and stride anywhere score like their packed copies."""
    for dtype in (torch.uint8, torch.float32):
        x, y = images((2, 3, 101, 140), 7, dtype, dev)
        for cut in (slice(0, 128), slice(1, 129), slice(2, 101), slice(3, 131)):
            a = fa.ciede2000(x[..., 5:, cut], y[..., 5:, cut], reduction="none")
            b = fa.ciede2000(x[..., 5:, cut].clone(), y[..., 5:, cut].clone(), reduction="none")
            assert ((a - b).abs() <= 1e-8 * b).all()       # word and byte loads round apart
        a = fa.ciede2000(x.flip(1), y.flip(1), reduction="none")
        assert (a > 0).all()
    assert set(kernel_calls) == {"ciede2000"}


def test_reductions_and_batches(dev):
    x, y = images((3, 3, 70, 83), 9, torch.float32, dev)
    each = fa.ciede2000(x, y, reduction="none")
    assert each.shape == (3,) and each.dtype == torch.float64
    mean = fa.ciede2000(x, y)
    assert mean.shape == () and mean.dtype == torch.float64
    assert abs(mean - each.mean()) <= 1e-14 * mean
    for i in range(3):
        assert fa.ciede2000(x[i:i + 1], y[i:i + 1]) == each[i]
        assert fa.ciede2000(x[i], y[i]) == each[i]          # (C, H, W)


def test_result_is_not_shared(dev):
    x, y = images((1, 3, 40, 40), 10, torch.uint8, dev)
    a = fa.ciede2000(x, y)
    keep = float(a)
    fa.ciede2000(y, y)
    assert float(a) == keep


def test_float64_and_gradients_stay_in_torch(dev, kernel_calls):
    x, y = images((1, 3, 48, 56), 11, torch.float32, dev)
    want = ref(x, y)
    assert abs(fa.ciede2000(x.double(), y.double()) - want) <= 1e-12 * want
    g = x.clone().requires_grad_(True)
    out = fa.ciede2000(g, y)
    out.backward()
    assert g.grad is not None and torch.isfinite(g.grad).all() and g.grad.abs().sum() > 0
    assert abs(out.detach() - want) <= 1e-5 * want
    m = fa.ciede2000(x, y, return_map=True)
    assert m.shape[-2:] == (48, 56)
    assert not kernel_calls


def test_disabled(dev, kernel_calls):
    x, y = images((1, 3, 48, 56), 12, torch.uint8, dev)
    with _iqa_native.disabled():
        a = fa.ciede2000(x, y)
    assert not kernel_calls
    b = fa.ciede2000(x, y)
    assert kernel_calls and abs(a - b) <= 1e-5 * a
