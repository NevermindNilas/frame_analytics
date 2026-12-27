"""SSIM and MS-SSIM kernels against the portable float64 path."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_analytics as fa
from frame_analytics import backend
from frame_analytics import functional as impl

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
U8, F16, BF16, F32 = torch.uint8, torch.float16, torch.bfloat16, torch.float32

pytestmark = pytest.mark.skipif(backend.load() is None, reason="no native kernels")


def pair(shape, dtype, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    n, c, h, w = shape
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    x = (0.5 + 0.3 * torch.sin(9 * xx + 5 * yy + ph) + 0.2 * torch.rand(shape, generator=g)).clamp(0, 1)
    y = (x + 0.06 * torch.randn(shape, generator=g)).clamp(0, 1)
    if dtype == U8:
        x, y = (x * 255).round(), (y * 255).round()
    return x.to(dtype).to(device), y.to(dtype).to(device), 255.0 if dtype == U8 else 1.0


def ref(fn, x, y, L, **kw):
    """The portable path in float64, on the very samples the kernel sees."""
    x, y = x.cpu(), y.cpu()
    return fn(x.double(), y.double(), data_range=L, backend_hint="torch", **kw)


def close(got, want, tol):
    got, want = got.detach().cpu().double(), want.detach().cpu().double()
    assert got.shape == want.shape
    assert float((got - want).abs().max()) <= tol


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32])
@pytest.mark.parametrize("shape", [(1, 3, 97, 131), (2, 1, 64, 300), (3, 2, 45, 256), (1, 1, 11, 11),
                                   (1, 1, 11, 140), (1, 2, 139, 12), (1, 3, 270, 480)])
def test_ssim_matches_portable(device, dtype, shape):
    x, y, L = pair(shape, dtype, device)
    for red in ("mean", "none"):
        got = fa.ssim(x, y, data_range=L, reduction=red, backend_hint="native")
        close(got, ref(fa.ssim, x, y, L, reduction=red), 2e-7)
    m = fa.ssim(x, y, data_range=L, return_map=True, backend_hint="native")
    close(m, ref(fa.ssim, x, y, L, return_map=True), 2e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [3, 5, 7, 9, 11])
@pytest.mark.parametrize("dtype", [U8, F32])
def test_window_sizes(device, k, dtype):
    for h, w in ((k, k), (k + 1, k + 2), (75, 134)):
        x, y, L = pair((2, 3, h, w), dtype, device, k)
        kw = dict(win_size=k, sigma=0.3 * k)
        close(fa.ssim(x, y, data_range=L, backend_hint="native", **kw),
              ref(fa.ssim, x, y, L, **kw), 3e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, F32])
def test_ms_ssim_matches_portable(device, dtype):
    for shape in ((1, 3, 176, 208), (2, 1, 187, 301), (2, 3, 333, 178)):
        x, y, L = pair(shape, dtype, device, 3)
        for red in ("mean", "none"):
            got = fa.ms_ssim(x, y, data_range=L, reduction=red, backend_hint="native")
            close(got, ref(fa.ms_ssim, x, y, L, reduction=red), 2e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("scales", [1, 2, 3, 6])
@pytest.mark.parametrize("dtype", [U8, F32])
def test_ms_ssim_other_pyramids(device, scales, dtype):
    x, y, L = pair((1, 2, 40 * 2 ** (scales - 1) // 2 + 3, 25 * 2 ** (scales - 1)), dtype, device)
    w = [1.0 / scales] * scales
    close(fa.ms_ssim(x, y, data_range=L, weights=w), ref(fa.ms_ssim, x, y, L, weights=w), 2e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F32])
def test_deep_pyramid(device, dtype):
    """Small, and large enough for its levels to share memory on CUDA."""
    for shape in ((2, 1, 389, 520), (2, 1, 1031, 1100)):
        x, y, L = pair(shape, dtype, device)
        for n in (5, 8):
            kw = dict(weights=[1 / n] * n, win_size=3, sigma=0.8)
            close(fa.ms_ssim(x, y, data_range=L, **kw), ref(fa.ms_ssim, x, y, L, **kw), 3e-7)


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_ms_ssim_memory():
    """Two float32 levels at a time: not the whole pyramid."""
    x, y, _ = pair((1, 3, 1080, 1920), F32, "cuda")
    fa.ms_ssim(x, y, data_range=1.0)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    fa.ms_ssim(x, y, data_range=1.0)
    assert torch.cuda.max_memory_allocated() - before < 15.0 * 2 ** 20


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("v", [1e12, 1e16])
def test_samples_far_outside_the_range(device, v):
    """The products of the SSIM denominator overflow float32."""
    x, y, _ = pair((2, 1, 200, 211), F32, device)
    x[1, 0, 77, 100] = v
    for fn in (fa.ssim, fa.ms_ssim):
        close(fn(x, y, data_range=1.0, reduction="none"), ref(fn, x, y, 1.0, reduction="none"), 3e-6)
    m = fa.ssim(x, y, data_range=1.0, return_map=True)
    close(m, ref(fa.ssim, x, y, 1.0, return_map=True), 2e-5)


@pytest.mark.parametrize("device", DEVICES)
def test_nan_reaches_the_score(device):
    x, y, _ = pair((3, 1, 180, 190), F32, device)
    x[1, 0, 90, 91] = float("nan")
    for fn in (fa.ssim, fa.ms_ssim):
        assert fn(x, y, data_range=1.0, reduction="none").isnan().tolist() == [False, True, False]
        assert fn(x, y, data_range=1.0).isnan()
    # in the last row of an odd height only the first scale sees it
    x, y, _ = pair((2, 1, 181, 190), F32, device)
    x[1, 0, 180, 91] = float("nan")
    assert fa.ms_ssim(x, y, data_range=1.0, reduction="none").isnan().tolist() == [False, True]


@pytest.mark.parametrize("device", DEVICES)
def test_denominators_near_the_float32_limit(device):
    """CUDA's fast division gives 0 for a denominator of 2^126 and up."""
    x, y, _ = pair((1, 1, 180, 191), F32, device)
    for i in range(12):
        s = 10 ** (9 + i * 0.13)
        for fn in (fa.ssim, fa.ms_ssim):
            close(fn(x * s, y * s, data_range=1.0), ref(fn, x * s, y * s, 1.0), 3e-6)
        m = fa.ssim(x * s, y * s, data_range=1.0, return_map=True)
        close(m, ref(fa.ssim, x * s, y * s, 1.0, return_map=True), 1e-4)
        # float64 frames, float32 arithmetic
        d = [t.double() * s for t in (x, y)]
        close(fa.ssim(*d, data_range=1.0, dtype=F32), ref(fa.ssim, *d, 1.0), 3e-6)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32])
def test_extreme_data_range(device, dtype):
    """C1 * C2 leaves float32: a black area gave 0 / 0."""
    x, y, _ = pair((1, 1, 180, 191), dtype, device)
    x[..., :60, :] = y[..., :60, :] = 0
    for L in (1e-8, 1e-10, 1e-16, 1e11, 1e14):
        for fn in (fa.ssim, fa.ms_ssim):
            close(fn(x, y, data_range=L), ref(fn, x, y, L), 1e-6)


def test_constant_images_on_cpu():
    """The taps are added small ones first, which -ffast-math must not undo:
    then a constant stays that constant and its variance 0."""
    err = []
    for a in (0, 1, 16, 37, 64, 100, 128, 180, 235, 254, 255):
        for b in (0, 37, 128, 200, 255):
            x, y = (torch.full((1, 1, 33, 33), v, dtype=U8) for v in (a, b))
            err.append(abs(float(fa.ssim(x, y, data_range=255.0)) - float(ref(fa.ssim, x, y, 255.0))))
    assert sorted(err)[len(err) * 3 // 4] < 1e-6


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F16, BF16, F32])
def test_identical_images_score_exactly_one(device, dtype):
    for shape in ((1, 3, 181, 239), (2, 1, 192, 256)):
        x, _, L = pair(shape, dtype, device)
        for v in (x, torch.zeros_like(x)):
            assert float(fa.ssim(v, v.clone(), data_range=L)) == 1.0
            assert float(fa.ms_ssim(v, v.clone(), data_range=L)) == 1.0
            assert bool((fa.ssim(v, v.clone(), data_range=L, return_map=True) == 1).all())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", [U8, F32])
def test_batch_equals_single_and_views(device, dtype):
    x, y, L = pair((3, 3, 197, 213), dtype, device)
    for fn in (fa.ssim, fa.ms_ssim):
        both = fn(x, y, data_range=L, reduction="none")
        close(both, torch.stack([fn(x[i:i + 1], y[i:i + 1], data_range=L) for i in range(3)]), 1e-12
              if device == "cpu" else 2e-9)
        # a view that starts one element into its storage
        a, b = x[:1, :1, 1:], y[:1, :1, 1:]
        a1, b1 = (torch.cat([t.new_zeros(1), t.reshape(-1)])[1:].view_as(t) for t in (a, b))
        close(fn(a1, b1, data_range=L), fn(a.clone(), b.clone(), data_range=L), 1e-12
              if device == "cpu" else 2e-9)
        close(fn(x, y, data_range=L, crop_border=4), fn(x[..., 4:-4, 4:-4], y[..., 4:-4, 4:-4], data_range=L), 0)
        got = fn(x, y, data_range=L, luma="bt601", crop_border=3)
        close(got, fn(x, y, data_range=L, luma="bt601", crop_border=3, dtype=torch.float64), 3e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_unusual_constants(device):
    x, y, _ = pair((1, 3, 180, 190), U8, device)
    for L in (100.3, 1.0, 1e4):
        close(fa.ssim(x, y, data_range=L), ref(fa.ssim, x, y, L), 3e-6)
    x, y, _ = pair((1, 3, 180, 190), F32, device)
    for K in ((0.01, 0.03), (0.0, 0.03), (1e-9, 1e-9)):
        close(fa.ssim(x, y, K=K), ref(fa.ssim, x, y, 1.0, K=K), 2e-6)
    s = 1e-6
    close(fa.ssim(x * s, y * s, data_range=s), ref(fa.ssim, x, y, 1.0), 1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_float64_and_gradients_keep_their_paths(device):
    x, y, L = pair((1, 3, 180, 190), F32, device)
    for fn in (fa.ssim, fa.ms_ssim):
        want = ref(fn, x, y, L)
        close(fn(x.double(), y.double(), data_range=L), want, 1e-12)
        a = y.clone().requires_grad_()
        out = fn(x, a, data_range=L)
        out.backward()
        b = y.double().cpu().requires_grad_()
        fn(x.double().cpu(), b, data_range=L, backend_hint="torch").backward()
        close(out, want, 1e-6)
        close(a.grad, b.grad, 1e-7)


def test_bad_input_is_refused():
    x = torch.zeros(1, 3, 10, 64)
    with pytest.raises(ValueError):
        fa.ssim(x, x)
    with pytest.raises(ValueError):
        fa.ssim(x, x[..., 1:])


@pytest.mark.skipif("cuda" not in DEVICES, reason="needs CUDA")
def test_window_taps_never_come_from_the_device():
    win = impl.gaussian_window_1d(11, 1.5, device=torch.device("cuda", 0), dtype=F32)
    del_taps = win.__dict__.pop("_fa_taps", None)      # as on first use
    torch.cuda.set_sync_debug_mode("error")
    try:
        backend._host_taps(win)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    taps = list(win._fa_taps)
    assert del_taps is None or list(del_taps) == taps
    assert max(abs(a - b) for a, b in zip(taps, win.tolist())) < 6e-8


@pytest.mark.parametrize("size,sigma", [(3, 0.5), (5, 1.0), (7, 1.5), (9, 1.5), (11, 1.5), (11, 3.0)])
def test_window_taps_sum_to_one(size, sigma):
    win = impl.gaussian_window_1d(size, sigma, device=torch.device("cpu"), dtype=torch.float64)
    backend._host_taps(win)
    taps = list(win._fa_taps)
    assert taps == taps[::-1] and abs(math.fsum(taps) - 1.0) < 2e-9
    assert max(abs(a - b) for a, b in zip(taps, win.tolist())) < 6e-8


@pytest.mark.parametrize("device", DEVICES)
def test_no_rounding_bias_on_clipped_content(device):
    """Saturated areas: any error in the taps' sum becomes a variance there."""
    g = torch.Generator().manual_seed(5)
    x = (0.5 + 1.2 * torch.randn(1, 3, 25, 32, generator=g))
    x = torch.nn.functional.interpolate(x, scale_factor=8, mode="nearest").clamp(0, 1)
    y = (x + 0.3 * torch.randn(x.shape, generator=g)).clamp(0, 1)
    for fn in (fa.ssim, fa.ms_ssim):
        want = float(fn(x.double(), y.double(), data_range=1.0))
        got = float(fn(x.to(device), y.to(device), data_range=1.0, backend_hint="native"))
        assert abs(got - want) < 3e-7
