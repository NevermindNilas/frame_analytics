"""FSIM / FSIMc kernels against the PyTorch formulation in float64."""

from __future__ import annotations

import pytest
import torch

import native_spectral as ns
from frame_analytics import fsim, fsimc

BOTH = pytest.mark.parametrize("fn", [fsim, fsimc])


@pytest.fixture(params=ns.DEVICES)
def device(request):
    return request.param


@pytest.fixture
def calls(monkeypatch, device):
    return ns.Calls(monkeypatch, device)


# fixed two-radix lengths, mixed radices, primes small and large, twice a prime, one row / column
@BOTH
@pytest.mark.parametrize("hw", [(64, 64), (47, 61), (122, 35), (256, 240), (1, 9), (9, 1), (3, 2),
                                (1, 1), (45, 700), (113, 202)])
def test_sizes(calls, device, fn, hw):
    x, y, L = ns.make_pair((2, 3) + hw, device)
    got = calls.native(fn, x, y, data_range=L, reduction="none")
    want = ns.reference(calls, fn, x, y, data_range=L)
    assert torch.allclose(got, want, rtol=0, atol=1e-6, equal_nan=True)


@BOTH
@pytest.mark.parametrize("hw", [(384, 401), (650, 643)])          # downsampled by 2 and 3, zero padded
def test_downsampled(calls, device, fn, hw):
    ns.check(calls, fn, (1, 3) + hw, device, torch.uint8)
    if fn is fsim:                       # an offset that the zero padding does not get
        ns.check(calls, fn, (1, 3) + hw, device, torch.uint8, luma="matlab")


@BOTH
@pytest.mark.parametrize("hw", [(1537, 1799), (2305, 2311)])     # by 6 and 9: other pieces of the window
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.float32])
def test_large_windows(calls, device, fn, hw, dtype):
    ns.check(calls, fn, (1, 3) + hw, device, dtype)


@BOTH
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float16, torch.bfloat16, torch.float32])
def test_dtypes(calls, device, fn, dtype):
    ns.check(calls, fn, (1, 3, 70, 66), device, dtype)


def test_gray_and_luma(calls, device):
    ns.check(calls, fsim, (2, 1, 60, 77), device, torch.uint8)
    for luma in ("bt601", "bt709", "matlab"):
        ns.check(calls, fsim, (1, 3, 60, 77), device, torch.uint8, luma=luma, crop_border=3)
        ns.check(calls, fsim, (1, 3, 60, 77), device, luma=luma)


@BOTH
def test_batch(calls, device, fn):
    ns.check_batch(calls, fn, (5, 3, 60, 52), device)


def test_batch_in_chunks(calls, device):
    # larger than what the CPU kernel holds at once
    ns.check_batch(calls, fsim, (3, 3, 256, 250), device)


@BOTH
def test_views(calls, device, fn):
    ns.check_views(calls, fn, device)


@BOTH
def test_identity_and_flat(calls, device, fn):
    x, _, _ = ns.make_pair((2, 3, 80, 75), device)
    assert torch.equal(calls.native(fn, x, x.clone(), data_range=1.0, reduction="none"),
                       torch.ones(2, dtype=torch.float64, device=device))
    # no phase congruency anywhere pools to NaN; a flat picture next to a
    # textured one does not
    flat = torch.full((1, 3, 80, 75), 0.0, device=device)
    assert bool(calls.native(fn, flat, flat.clone(), data_range=1.0).isnan())
    got = calls.native(fn, x[:1], flat, data_range=1.0)
    want = ns.reference(calls, fn, x[:1], flat, data_range=1.0)
    assert abs(float(got) - float(want)) < 1e-6


# The noise threshold needs exact medians: ties, few distinct values, and maps
# whose values lie far apart must not mislead the selection.
@pytest.mark.parametrize("kind", ["two_level", "one_dot", "half_flat", "aliased"])
def test_medians(calls, device, kind):
    g = torch.Generator().manual_seed(3)
    x = torch.zeros(1, 1, 200, 190)
    if kind == "two_level":
        x[..., ::2, :] = 1.0
    elif kind == "one_dot":
        x[..., 100, 95] = 1.0
    elif kind == "aliased":            # along the lines the CUDA kernel samples: its bracket misses
        at = (torch.arange(190) - 7 * torch.arange(200).view(-1, 1)) % 5
        x[0, 0] = torch.tensor([0.0, 1.0, 0.1, 0.0, 0.6])[at] * torch.linspace(0, 1, 200).view(-1, 1) ** 2
    else:
        x[..., :120] = torch.rand((200, 120), generator=g)
    y = (x + 0.02 * torch.rand(x.shape, generator=g)).clamp(0, 1)
    x, y = x.to(device), y.to(device)
    got = calls.native(fsim, x, y, data_range=1.0)
    want = ns.reference(calls, fsim, x, y, data_range=1.0)
    single = calls.torch(fsim, x, y, data_range=1.0)
    assert abs(float(got) - float(want)) <= 1e-6 + 2 * abs(float(single) - float(want))


@BOTH
def test_fallbacks(calls, device, fn):
    ns.check_fallbacks(calls, fn, device)
    x, y, L = ns.make_pair((1, 3, 48, 40), device)
    before = calls.n
    with torch.no_grad():
        assert fn(x, y, data_range=L, return_map=True).shape == (1, 1, 48, 40)
    assert calls.n == before


@BOTH
def test_nonfinite(calls, device, fn):
    ns.check_nonfinite(calls, fn, device)


def test_threads(calls, device):
    ns.check_threads(calls, fsim, device)


@pytest.mark.skipif("cuda" not in ns.DEVICES, reason="needs CUDA")
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("shape", [(1, 3, 270, 480), (3, 3, 97, 113)])
def test_work_memory_and_graph(calls, monkeypatch, device, shape):
    ns.check_work_memory(calls, monkeypatch, fsimc, shape)
    ns.check_graph(calls, fsimc, shape)
