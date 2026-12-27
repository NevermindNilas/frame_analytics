"""XPSNR kernels against the portable path: the same bits on every device."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_analytics as fa
from frame_analytics import _video_native as vn

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and vn.load_cuda() is not None else [])
pytestmark = pytest.mark.skipif(vn.load_cpu() is None, reason="no native kernels")
U16 = getattr(torch, "uint16", None)


def clip(n, h, w, bd, seed=0):
    g = torch.Generator().manual_seed(seed)
    mx = (1 << bd) - 1
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    f = torch.arange(n, dtype=torch.float32).view(n, 1, 1, 1)
    x = 0.5 + 0.3 * torch.sin(9 * xx + 5 * yy + 0.3 * f) + 0.1 * torch.rand((n, 1, h, w), generator=g)
    y = x + 0.04 * torch.randn(x.shape, generator=g)
    return tuple((t.clamp(0, 1) * mx).round().to(torch.int32) for t in (x, y))


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(torch.as_tensor(a[k]).cpu(), torch.as_tensor(b[k]).cpu()), k


def both(r, d, dev, **kw):
    to = lambda p: [t.to(dev) for t in p] if isinstance(p, list) else p.to(dev)
    got = fa.xpsnr(to(r), to(d), backend="native", **kw)
    same(got, fa.xpsnr(r, d, backend="torch", **kw))
    return got


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("shape", [(3, 270, 481), (2, 64, 64), (2, 97, 131), (1, 17, 300), (2, 9, 11),
                                   (2, 1090, 100)])
@pytest.mark.parametrize("fps", [24, 60])
def test_matches_portable_path(dev, shape, fps):
    r, d = clip(*shape, 8)
    both(r, d, dev, bit_depth=8, fps=fps, return_pooled=True)
    both(r, d, dev, bit_depth=8, temporal=False)


@pytest.mark.parametrize("dev", DEVICES)
def test_high_resolution_filter(dev):
    # above 2048x1152 the activity is taken on a 2x downsampled frame
    r, d = clip(2, 1160, 2056, 10)
    both(r, d, dev, bit_depth=10, fps=50)


@pytest.mark.parametrize("dev", DEVICES)
def test_planes_dtypes_and_views(dev):
    for bd in (8, 10, 12, 16):
        r, d = clip(2, 120, 168, bd, bd)
        cr, cd = (t[..., ::2, ::2] for t in (r, d))
        want = fa.xpsnr([r, cr, cr], [d, cd, cd], bit_depth=bd, fps=60, backend="torch")
        kinds = [lambda t: t, lambda t: t.float() / ((1 << bd) - 1)]
        if bd < 16:
            kinds.append(lambda t: t.to(torch.int16))
        if bd == 8:
            kinds.append(lambda t: t.to(torch.uint8))
        if U16 is not None:
            kinds.append(lambda t: torch.from_numpy(t.numpy().astype(np.uint16)))
        for f in kinds:
            p = [[f(t).to(dev) for t in q] for q in ((r, cr, cr), (d, cd, cd))]
            same(fa.xpsnr(*p, bit_depth=bd, fps=60, backend="native"), want)


@pytest.mark.parametrize("dev", DEVICES)
def test_streaming_equals_one_pass(dev):
    r, d = (t.to(torch.uint8).to(dev) for t in clip(5, 144, 200, 8))
    for fps in (24, 60):
        whole = fa.xpsnr(r, d, fps=fps)["xpsnr_y"]
        m = fa.XPSNR(bit_depth=8, fps=fps)
        parts = [m(r[i:i + 1], d[i:i + 1])["xpsnr_y"] for i in range(5)]
        assert torch.equal(torch.cat(parts).cpu(), whole.cpu())


@pytest.mark.parametrize("dev", DEVICES)
def test_identity_and_illegal_samples(dev):
    r, d = clip(2, 130, 150, 10)
    out = fa.xpsnr(r.to(dev), r.to(dev), bit_depth=10)
    assert all(math.isinf(v) for v in out["xpsnr_y"].tolist())
    d[1, 0, 129, 149] = 1024
    for t in (torch.int32, torch.int16):
        with pytest.raises(ValueError):
            fa.xpsnr(r.to(t).to(dev), d.to(t).to(dev), bit_depth=10)


def test_declined_call_falls_back(monkeypatch):
    r, d = clip(2, 70, 90, 8)
    want = fa.xpsnr(r, d, bit_depth=8, backend="torch")

    def declines(*a, **k):
        raise vn._cabi.KernelError("not today")
    monkeypatch.setattr(vn, "xpsnr_wsse", declines)
    with pytest.warns(RuntimeWarning, match="not today"):
        same(fa.xpsnr(r, d, bit_depth=8), want)
    with pytest.raises(vn._cabi.KernelError):
        fa.xpsnr(r, d, bit_depth=8, backend="native")
