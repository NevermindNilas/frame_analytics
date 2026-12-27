"""Shared by the kernel tests of the pyramid metrics (nlpd, adm_like, ms_gmsd):
the native kernel against the float64 PyTorch path."""

import math

import pytest
import torch

import frame_analytics as fa
from frame_analytics import _iqa_native, functional

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="needs CUDA"))]


class Kernel:
    """Runs one metric and counts its native calls."""

    def __init__(self, metric, device, monkeypatch):
        if not _iqa_native.available(torch.empty(1, device=device)):
            pytest.skip(f"no {device} kernel library")
        self.metric, self.device, self.calls = getattr(fa, metric), device, 0
        real = _iqa_native.call

        def call(*args):
            self.calls += 1
            return real(*args)

        monkeypatch.setattr(_iqa_native, "call", call)
        monkeypatch.setattr(functional, "_COMPILE_ENABLED", False, raising=False)

    def native(self, x, y, **kw):
        before = self.calls
        out = self.metric(x, y, **kw)
        assert self.calls > before, "the kernel was not used"
        return out

    def torch(self, x, y, **kw):
        before = self.calls
        with _iqa_native.disabled():
            out = self.metric(x, y, **kw)
        assert self.calls == before
        return out

    def check(self, x, y, tol=3e-6, **kw):
        """kernel == float64 reference; returns the per-image scores"""
        a = self.native(x, y, reduction="none", **kw)
        r = self.torch(x, y, reduction="none", **{**kw, "dtype": torch.float64})
        assert a.shape == r.shape == (x.shape[0],) and a.dtype == torch.float64
        torch.testing.assert_close(a, r, rtol=tol, atol=tol * 1e-2)
        return a


def images(n, c, h, w, dtype=torch.float32, device="cpu", seed=0):
    """A smooth texture and a noisy copy, on the dtype's own range."""
    g = torch.Generator().manual_seed(seed)
    x = torch.nn.functional.avg_pool2d(torch.rand((n, c, h + 2, w + 2), generator=g), 3, 1)
    x = (1.4 * x - 0.2).clamp(0, 1)
    y = (x + 0.07 * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if dtype == torch.uint8:
        x, y = (x * 255).round(), (y * 255).round()
    return x.to(dtype).to(device), y.to(dtype).to(device)


DTYPES = [torch.uint8, torch.float16, torch.bfloat16, torch.float32]


def peak(x):
    return 255.0 if x.dtype == torch.uint8 else 1.0


def check_odd_pixels(k, h, w, values=(math.nan, math.inf, -math.inf), tol=3e-6, **kw):
    """One pixel that is not finite, or far out of range, in either image or in
    both, scores what the PyTorch path makes of it, and no other image does."""
    x, y = images(1, 1, h, w)
    x[..., : w // 2] = y[..., : w // 2] = 0.5         # no detail there to hide a fault
    at = [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (3, 2), (h // 2, w // 4),
          (h // 2 + 1, w - 3), (h - 4, w // 2)]
    cases = [(p, v, who) for p in at for v in values for who in ("x", "y", "xy")]
    a, b = x.repeat(len(cases) + 1, 1, 1, 1), y.repeat(len(cases) + 1, 1, 1, 1)
    for i, ((r, c), v, who) in enumerate(cases):
        if "x" in who:
            a[i, 0, r, c] = v
        if "y" in who:
            b[i, 0, r, c] = v
    kw = dict(kw, data_range=1.0, reduction="none")
    want = k.torch(a, b, dtype=torch.float64, **kw)
    assert torch.isfinite(want[-1])
    torch.testing.assert_close(k.native(a.to(k.device), b.to(k.device), **kw).cpu(), want,
                               rtol=tol, atol=tol * 1e-2, equal_nan=True)
    return want[:-1]


def check_capture(k, x, y, **kw):
    """a captured CUDA graph scores what its inputs hold at each replay"""
    if k.device != "cuda":
        pytest.skip("CUDA graphs")
    kw = dict(kw, data_range=peak(x), reduction="none")
    a, b = x.clone(), y.clone()
    k.native(a, b, **kw)             # caches the scratch size
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = k.native(a, b, **kw)
    for p, q in ((x, y), (y, y), (y, x), (x, y)):
        a.copy_(p)
        b.copy_(q)
        graph.replay()
        got = out.clone()
        assert torch.equal(got, k.native(p, q, **kw))


def check_dispatch(k, x, y, **kw):
    """reductions, batches, views and the calls that belong to PyTorch"""
    kw = dict(kw, data_range=peak(x))
    each = k.native(x, y, reduction="none", **kw)
    mean = k.native(x, y, **kw)
    assert mean.shape == () and mean.dtype == torch.float64
    torch.testing.assert_close(mean, each.mean(), rtol=1e-12, atol=0)
    for i in range(x.shape[0]):
        one = k.native(x[i], y[i], **kw)
        assert one.shape == ()
        torch.testing.assert_close(one, each[i], rtol=1e-6, atol=1e-9)

    # a crop is read in place, other layouts through a copy
    a, b = x[..., 3:-2, 5:-4], y[..., 3:-2, 5:-4]
    want = k.native(a.contiguous(), b.contiguous(), reduction="none", **kw)
    torch.testing.assert_close(k.native(a, b, reduction="none", **kw), want, rtol=1e-6, atol=1e-9)
    a, b = x.to(memory_format=torch.channels_last), y.to(memory_format=torch.channels_last)
    torch.testing.assert_close(k.native(a, b, reduction="none", **kw), each, rtol=1e-6, atol=1e-9)

    before = k.calls
    f, g = x.float(), y.float()
    k.metric(f, g, dtype=torch.float64, **kw)
    leaf = g.clone().requires_grad_()
    k.metric(f, leaf, **kw).backward()
    assert k.calls == before, "float64 and gradients are the PyTorch path's"
    assert torch.isfinite(leaf.grad).all() and leaf.grad.abs().max() > 0
    with torch.no_grad():
        k.native(f, leaf, **kw)
