"""Shared checks of the native kernels behind FSIM, SR-SIM and VSI."""

from __future__ import annotations

import math
import sys
import threading
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from frame_analytics import _iqa_native, functional

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def make_pair(shape, device="cpu", dtype=torch.float32, seed=0, noise=0.05):
    """``(x, y, data_range)``: a smooth pattern plus noise, and a noisy copy."""
    n, c, h, w = shape
    g = torch.Generator().manual_seed(seed)
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    x = 0.5 + 0.3 * torch.sin(14 * xx + 6 * yy + ph) + 0.15 * (torch.rand(shape, generator=g) - 0.5)
    y = (x + noise * torch.randn(shape, generator=g)).clamp(0, 1)
    if dtype == torch.uint8:
        return (x * 255).round().byte().to(device), (y * 255).round().byte().to(device), 255.0
    return x.to(device=device, dtype=dtype), y.to(device=device, dtype=dtype), 1.0


class Calls:
    """Counts the kernel calls; turns a declined one into a failure."""

    def __init__(self, monkeypatch, device):
        x = torch.zeros(1, 1, 8, 8, device=device)
        if not _iqa_native.available(x):
            pytest.skip(f"no kernel library for {device}")
        self.n = 0
        real = _iqa_native.call

        def call(*args, **kw):
            self.n += 1
            return real(*args, **kw)

        monkeypatch.setattr(_iqa_native, "call", call)
        monkeypatch.setattr(_iqa_native, "_warned", set())           # every refusal warns
        monkeypatch.setattr(functional, "_COMPILE_ENABLED", False)   # the reference runs eagerly
        self.metric = None

    def native(self, fn, *args, **kw):
        before = self.n
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("error")
            out = fn(*args, **kw)
        assert self.n > before, "the kernel was not used"
        return out

    def torch(self, fn, *args, **kw):
        before = self.n
        with torch.no_grad(), _iqa_native.disabled():
            out = fn(*args, **kw)
        assert self.n == before
        return out


def reference(calls, fn, x, y, **kw):
    """The PyTorch path in float64, per image."""
    return calls.torch(fn, x.double() if x.is_floating_point() else x,
                       y.double() if y.is_floating_point() else y,
                       **dict(kw, dtype=torch.float64, reduction="none")).double()


def check(calls, fn, shape, device, dtype=torch.float32, tol=1e-6, seed=0, **kw):
    x, y, L = make_pair(shape, device, dtype, seed)
    got = calls.native(fn, x, y, data_range=L, reduction="none", **kw)
    want = reference(calls, fn, x, y, data_range=L, **kw)
    assert got.shape == want.shape == (shape[0],) and got.dtype == torch.float64
    assert torch.allclose(got, want, rtol=0, atol=tol), (got - want).abs().max()
    return x, y, L, got


def check_batch(calls, fn, shape, device, **kw):
    """A batch scores what its images score alone, and `mean` averages it."""
    x, y, L, each = check(calls, fn, shape, device, **kw)
    alone = torch.cat([calls.native(fn, x[i:i + 1], y[i:i + 1], data_range=L, reduction="none", **kw)
                       for i in range(shape[0])])
    assert torch.allclose(each, alone, rtol=0, atol=1e-12)
    mean = calls.native(fn, x, y, data_range=L, **kw)
    assert mean.shape == () and float(mean) == pytest.approx(float(each.mean()), abs=1e-14)
    one = calls.native(fn, x[:1], y[:1], data_range=L, **kw)
    assert one.shape == () and float(one) == float(alone[0])


def check_views(calls, fn, device, c=3):
    """A crop, given as an option, as a view and as a copy; 3-D and flipped input."""
    x, y, L = make_pair((2, c, 90, 101), device, torch.uint8)
    by_option = calls.native(fn, x, y, data_range=L, crop_border=6, reduction="none")
    xv, yv = x[..., 6:-6, 6:-6], y[..., 6:-6, 6:-6]
    assert torch.equal(by_option, calls.native(fn, xv, yv, data_range=L, reduction="none"))
    assert torch.equal(by_option, calls.native(fn, xv.contiguous(), yv, data_range=L, reduction="none"))
    single = calls.native(fn, xv[0], yv[0], data_range=L)
    assert float(single) == float(by_option[0])
    nhwc = calls.native(fn, xv.contiguous(memory_format=torch.channels_last), yv, data_range=L,
                        reduction="none")
    assert torch.equal(by_option, nhwc)


def check_fallbacks(calls, fn, device, c=3):
    """float64 work and gradients stay with PyTorch."""
    x, y, L = make_pair((1, c, 48, 56), device)
    before = calls.n
    wide = fn(x.double(), y.double(), data_range=L)
    assert calls.n == before
    assert abs(float(wide) - float(calls.native(fn, x, y, data_range=L))) < 1e-6
    before = calls.n
    x.requires_grad_(True)
    fn(x, y, data_range=L).backward()
    assert calls.n == before and x.grad is not None and bool(torch.isfinite(x.grad).all())
    with torch.no_grad():
        fn(x, y, data_range=L)
    assert calls.n > before
    before = calls.n
    x = x.detach()
    minus = torch._neg_view(-x)                           # -x in memory
    with torch.no_grad():
        got = fn(minus, y, data_range=L)
    assert calls.n == before
    assert abs(float(got) - float(calls.native(fn, x, y, data_range=L))) < 1e-5


def check_nonfinite(calls, fn, device):
    """One bad sample, in either image or both, makes the score NaN on every path."""
    x, y, _ = make_pair((1, 3, 65, 70), device)
    for value in (math.nan, math.inf, -math.inf):
        for where in ("x", "y", "xy"):
            a, b = x.clone(), y.clone()
            if "x" in where:
                a[0, 1, 31, 32] = value
            if "y" in where:
                b[0, 1, 31, 32] = value
            assert calls.native(fn, a, b, data_range=1.0).isnan(), (value, where)
            assert calls.torch(fn, a, b, data_range=1.0).isnan(), (value, where)


def check_threads(calls, fn, device):
    """Calls from several threads, on CUDA each with its own stream."""
    pairs = [make_pair((2, 3, 70 + 40 * i, 90), device, torch.uint8, seed=i) for i in range(3)]
    want = [calls.native(fn, x, y, data_range=L, reduction="none") for x, y, L in pairs]
    wrong = []

    @torch.no_grad()
    def work(i):
        x, y, L = pairs[i]
        with torch.cuda.stream(torch.cuda.Stream() if device == "cuda" else None):
            for _ in range(20):
                if not torch.equal(fn(x, y, data_range=L, reduction="none"), want[i]):
                    wrong.append(i)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong


def check_work_memory(calls, monkeypatch, fn, shape):
    """CUDA scratch memory: used within its bounds, whatever it held before."""
    x, y, L = make_pair(shape, "cuda", torch.uint8)
    want = calls.native(fn, x, y, data_range=L, reduction="none")
    real, guard, held = torch.empty, 4096, []

    def empty(size, *args, **kw):
        if kw.get("dtype") is not torch.uint8:
            return real(size, *args, **kw)
        held.append(real(size + 2 * guard, *args, **kw).fill_(255))      # NaN, as floats
        return held[-1][guard:-guard]

    with monkeypatch.context() as m:
        m.setattr(torch, "empty", empty)
        got = calls.native(fn, x, y, data_range=L, reduction="none")
    assert held and torch.equal(got, want)
    for b in held:
        assert bool((b[:guard] == 255).all()) and bool((b[-guard:] == 255).all())


def check_graph(calls, fn, shape):
    """A captured call replayed on new pictures."""
    x, y, L = make_pair(shape, "cuda", torch.uint8)
    calls.native(fn, x, y, data_range=L)                  # builds the tables
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = calls.native(fn, x, y, data_range=L, reduction="none")
    for seed in (1, 2):
        a, b, _ = make_pair(shape, "cuda", torch.uint8, seed)
        x.copy_(a)
        y.copy_(b)
        graph.replay()
        assert torch.equal(out, calls.native(fn, a, b, data_range=L, reduction="none"))
