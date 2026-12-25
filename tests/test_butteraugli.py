"""Butteraugli: accuracy, contract and wiring.

``PINS`` are scores of libjxl's own ``butteraugli.cc`` (commit 191cf7e, built
from source) on a deterministic pair, so they do not depend on this package's
transcription of it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import functional
from frame_analytics import reference as ref

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# (h, w, amp), parameters, max-norm, 3-norm
PINS = [
    ((96, 128, 1), {}, 2.996442, 1.782613),
    ((61, 47, 3), {}, 7.612714, 4.581903),
    ((96, 128, 1), {"intensity_target": 250.0}, 3.911064, 2.312585),
    ((96, 128, 6), {"hf_asymmetry": 0.8, "xmul": 1.4}, 13.795153, 8.506847),
    ((6, 40, 2), {}, 4.325128, 3.148781),            # under 8 pixels: edge-extended
]


def make_pair(h, w, amp=1.0, shift=0):
    """uint8 ``(3,H,W)`` pair from integer hashing: no RNG stream to drift."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.int64)
    xs = xx + shift
    a, b = [], []
    for c in range(3):
        base = (128 + 70 * np.sin(xs / (9.0 + c)) * np.cos(yy / (7.0 + 2 * c))
                + 20 * np.sin((xs + yy) / (3.0 + c)))
        h32 = (((yy * 73856093) ^ (xs * 19349663) ^ (c * 83492791)) * 2654435761) & 0xFFFFFFFF
        noise = ((h32 >> 24) - 127.5) / 16.0 * amp
        a.append(np.clip(np.round(base), 0, 255))
        b.append(np.clip(np.round(a[-1] + noise), 0, 255))
    return np.stack(a).astype(np.uint8), np.stack(b).astype(np.uint8)


def tensors(*arrays, dev="cpu"):
    return tuple(torch.from_numpy(a).to(dev) for a in arrays)


@pytest.fixture
def eager(monkeypatch):
    monkeypatch.setattr(functional, "_COMPILE_ENABLED", False)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size,kw,want_max,want_3", PINS)
def test_matches_libjxl(dev, size, kw, want_max, want_3, eager):
    x, y = tensors(*make_pair(*size), dev=dev)
    assert float(fa.butteraugli(x, y, **kw)) == pytest.approx(want_max, abs=3e-5)
    assert float(fa.butteraugli(x, y, pnorm=3, **kw)) == pytest.approx(want_3, abs=1e-5)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("size", [(8, 8, 2), (15, 33, 2), (14, 40, 2), (5, 23, 2), (61, 47, 3)])
def test_map_matches_reference(dev, size, eager):
    a, b = make_pair(*size)
    want = ref.butteraugli_reference(a, b)
    x, y = tensors(a, b, dev=dev)
    got = fa.butteraugli(x, y, return_map=True, dtype=torch.float64)
    assert got.shape == (1, 1) + a.shape[1:]
    assert np.abs(got[0, 0].cpu().numpy() - want).max() < 1e-10
    got = fa.butteraugli(x, y, return_map=True)
    assert np.abs(got[0, 0].double().cpu().numpy() - want).max() < 3e-4


@pytest.mark.parametrize("dev", DEVICES)
def test_compiled_path_matches_reference_and_identity(dev):
    """Big enough to compile. One odd-sized batch covers it: each new shape
    costs tens of seconds."""
    pairs = [make_pair(101, 131, amp) for amp in (1, 3, 6)]
    x, y = tensors(np.stack([p[0] for p in pairs]), np.stack([p[1] for p in pairs]), dev=dev)
    got = fa.butteraugli(x, y, reduction="none")
    for g, (a, b) in zip(got.tolist(), pairs):
        assert g == pytest.approx(ref.butteraugli_reference(a, b).max(), abs=2e-4)
    assert torch.count_nonzero(fa.butteraugli(x, x.clone(), return_map=True)) == 0
    z = (x.float() / 255).requires_grad_(True)       # the training graph too
    loss = fa.butteraugli(x.float() / 255, z, pnorm=3)
    loss.backward()
    assert float(loss) == 0.0 and torch.count_nonzero(z.grad) == 0


@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.float16, torch.float64])
@pytest.mark.parametrize("dev", DEVICES)
def test_identity_is_exactly_zero(dev, dtype, eager):
    for shape in ((1, 3, 17, 23), (5, 3, 33, 37), (3, 3, 97, 131), (2, 3, 7, 9)):
        x = torch.rand(shape, generator=torch.Generator().manual_seed(shape[-1]))
        x = ((x * 255).round().to(dtype) if dtype == torch.uint8 else x.to(dtype)).to(dev)
        assert torch.count_nonzero(fa.butteraugli(x, x.clone(), return_map=True)) == 0
        assert float(fa.butteraugli(x, x.clone(), pnorm=3)) == 0.0


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_reduction_crop_gray_and_linear(dev, eager):
    p = [make_pair(40, 56, amp) for amp in (1, 5)]
    x, y = tensors(np.stack([p[0][0], p[1][0]]), np.stack([p[0][1], p[1][1]]), dev=dev)
    per = fa.butteraugli(x, y, reduction="none")
    assert per.shape == (2,) and per.dtype == torch.float64 and per[0] < per[1]
    assert float(fa.butteraugli(x, y)) == pytest.approx(float(per.mean()), abs=1e-12)
    for i in range(2):
        assert float(fa.butteraugli(x[i], y[i])) == pytest.approx(float(per[i]), abs=1e-4)
    assert float(fa.butteraugli(x, y, crop_border=4)) == pytest.approx(
        float(fa.butteraugli(x[..., 4:-4, 4:-4], y[..., 4:-4, 4:-4])), abs=1e-6)
    g = x[:, :1], y[:, :1]
    assert float(fa.butteraugli(*g)) == pytest.approx(
        float(fa.butteraugli(*(t.expand(-1, 3, -1, -1) for t in g))), abs=1e-6)
    lin = [torch.from_numpy(ref._s2_srgb_to_linear(t.cpu().numpy() / 255.0)).to(dev)
           for t in (x, y)]
    assert float(fa.butteraugli(*lin, linear=True)) == pytest.approx(
        float(fa.butteraugli(x, y, dtype=torch.float64)), abs=1e-9)


def test_gradient_matches_finite_differences(eager):
    a, b = (torch.from_numpy(t).double() / 255 for t in make_pair(24, 31, 2))
    v = torch.randn(b.shape, generator=torch.Generator().manual_seed(1), dtype=torch.float64)
    for pnorm in (None, 3.0):
        y = b.clone().requires_grad_(True)
        fa.butteraugli(a, y, pnorm=pnorm).backward()
        with torch.no_grad():
            fd = (fa.butteraugli(a, b + 1e-6 * v, pnorm=pnorm)
                  - fa.butteraugli(a, b - 1e-6 * v, pnorm=pnorm)) / 2e-6
        assert float((y.grad * v).sum()) == pytest.approx(float(fd), rel=1e-5)


def test_module_and_loss(eager):
    x, y = tensors(*make_pair(40, 56, 2))
    assert float(fa.BUTTERAUGLI()(x, y)) == float(fa.butteraugli(x, y))
    assert float(fa.BUTTERAUGLI().loss(x, y)) == float(fa.butteraugli(x, y, pnorm=3))
    assert float(fa.BUTTERAUGLI(pnorm=2).loss(x, y)) == float(fa.butteraugli(x, y, pnorm=2))


def test_not_symmetric(eager):
    x, y = tensors(*make_pair(40, 56, 4))
    assert float(fa.butteraugli(x, y)) != pytest.approx(float(fa.butteraugli(y, x)), rel=1e-2)


def test_rejects_bad_arguments():
    x, y = tensors(*make_pair(16, 16))
    for kw in ({"reduction": "sum"}, {"pnorm": 0}, {"intensity_target": 0},
               {"hf_asymmetry": -1}, {"data_range": 0}, {"dtype": torch.float16}):
        with pytest.raises(ValueError):
            fa.butteraugli(x, y, **kw)
    with pytest.raises(ValueError, match="channels"):
        fa.butteraugli(x[:2], y[:2])
    with pytest.raises(ValueError, match="shape"):
        fa.butteraugli(x, y[..., :-1])


@pytest.mark.parametrize("dev", DEVICES)
def test_streaming(dev):
    a, b = make_pair(48, 64, 2)
    sm = fa.StreamingMetrics((1, 3, 48, 64), device=dev,
                             metrics=("butteraugli", "butteraugli_3norm", "cvvdp", "psnr"))
    assert sm.graph_captured == (dev == "cuda")
    x, y = tensors(a[None], b[None], dev=dev)
    out = sm.update(a[None], b[None])
    assert out["butteraugli"] == pytest.approx(float(fa.butteraugli(x, y)), abs=1e-5)
    assert out["butteraugli_3norm"] == pytest.approx(
        float(fa.butteraugli(x, y, pnorm=3)), abs=1e-5)
    assert out["cvvdp"] == pytest.approx(float(fa.cvvdp(x, y)), abs=1e-5)
