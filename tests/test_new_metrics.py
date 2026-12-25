"""Contract tests for the 15 metrics added in 0.7.0.

Cheap invariants, not accuracy gates: identity values, distortion
monotonicity, data_range invariance, and reduction shapes. Sizes respect
each metric's documented minimum (pyramid metrics need room).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _rgb(h, w, seed=0, uint8=False, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    if uint8:
        return (torch.rand(1, 3, h, w, generator=g, device=device) * 255).byte()
    return torch.rand(1, 3, h, w, generator=g, device=device)


def _noisy(x, std=0.05, seed=1):
    g = torch.Generator(device=x.device).manual_seed(seed)
    return (x + std * torch.randn_like(x, generator=g)).clamp(0, 1)


# (name, size, identical_value, direction) with direction +1 means higher
# is better (distortion lowers the score), -1 means lower is better.
CASES = [
    ("ms_gmsd", 64, 0.0, -1),
    ("vifp", 256, 1.0, 1),
    ("iw_ssim", 256, 1.0, 1),
    ("dss", 64, 1.0, 1),
    ("nlpd", 64, 0.0, -1),
    ("fsim", 64, 1.0, 1),
    ("srsim", 64, 1.0, 1),
    ("vsi", 64, 1.0, 1),
    ("mdsi", 64, 0.0, -1),
    ("haarpsi", 64, 1.0, 1),
    ("adm_like", 64, 1.0, 1),
    ("psnr_hvs", 64, None, 1),
    ("psnr_hvs_m", 64, None, 1),
    ("ciede2000", 64, 0.0, -1),
    ("flip", 64, 0.0, -1),
    ("scielab", 64, 0.0, -1),
    ("butteraugli", 64, 0.0, -1),
    ("cvvdp", 64, 10.0, 1),
]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name,size,ident,direc", CASES)
def test_identity(dev, name, size, ident, direc):
    x = _rgb(size, size, uint8=True).to(dev)
    fn = getattr(fa, name)
    got = float(fn(x, x))
    if ident is None:  # psnr_hvs family: inf on identical input
        assert got == float("inf")
    elif ident == 0.0:
        assert abs(got) < 1e-6
    else:
        assert abs(got - ident) < 1e-4


@pytest.mark.parametrize("compiled", [True, False])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.float32, torch.float16, torch.float64])
@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["ciede2000", "flip", "scielab"])
def test_colour_identity_is_exactly_zero(name, dev, dtype, compiled, monkeypatch):
    # Exactly 0, not "small": the fused paths compare per-image quantities
    # that must come out of identical arithmetic for identical images (an
    # FMA contracted on one side of a difference once gave ~2e-6 on CUDA).
    from frame_analytics import functional

    monkeypatch.setattr(functional, "_COMPILE_ENABLED", compiled)
    fn = getattr(fa, name)
    for shape in ((1, 3, 17, 23), (1, 3, 33, 37), (5, 3, 33, 37), (2, 3, 64, 64),
                  (3, 3, 97, 131), (4, 3, 97, 131), (1, 3, 256, 320)):
        g = torch.Generator().manual_seed(shape[-1])
        x = torch.rand(shape, generator=g)
        x = (x * 255).round().to(torch.uint8) if dtype == torch.uint8 else x.to(dtype)
        x = x.to(dev)
        for kw in ({}, {"reduction": "none"}, {"return_map": True}):
            with torch.no_grad():
                got = fn(x, x.clone(), **kw)
            assert torch.count_nonzero(got) == 0, (shape, kw, float(got.abs().max()))
        if dtype != torch.uint8:
            xf = x if dtype == torch.float64 else x.float()
            y = xf.clone().requires_grad_(True)
            got = fn(xf, y)
            assert float(got) == 0.0, (shape, "autograd", float(got))
            got.backward()
            # the optimum: the gradient is 0 there too, not just finite
            assert torch.count_nonzero(y.grad) == 0, (shape, float(y.grad.abs().max()))


@pytest.mark.parametrize("dev", DEVICES)
def test_dss_identity_is_exactly_one(dev):
    for shape in ((1, 3, 64, 64), (2, 3, 61, 47)):
        x = torch.rand(shape, generator=torch.Generator().manual_seed(shape[-1])).to(dev)
        got = fa.dss(x, x.clone(), reduction="none")
        if dev == "cpu":    # CUDA's cuBLAS was ~7e-8 off already in 0.8.0
            assert torch.all(got == 1.0), got
        else:
            assert torch.allclose(got, torch.ones_like(got), atol=1e-6)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name,size,ident,direc", CASES)
def test_monotonic_noise(dev, name, size, ident, direc):
    if name.startswith("psnr_hvs"):
        pytest.skip("dB scale covered by identity inf test")
    x = _rgb(size, size).to(dev)
    fn = getattr(fa, name)
    mild = float(fn(x, _noisy(x, 0.02)))
    strong = float(fn(x, _noisy(x, 0.10)))
    assert mild != strong
    if direc > 0:
        assert mild > strong
    else:
        assert mild < strong


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["ms_gmsd", "vifp", "dss", "nlpd", "fsim",
                                  "srsim", "vsi", "mdsi", "haarpsi",
                                  "adm_like", "ciede2000", "flip", "scielab",
                                  "butteraugli", "cvvdp"])
def test_data_range_invariance(dev, name):
    size = 256 if name in ("vifp",) else 64
    fn = getattr(fa, name)
    x = _rgb(size, size).to(dev)
    y = _noisy(x, 0.03)
    a = float(fn(x, y, data_range=1.0))
    # exact rescale (no byte rounding: 1/255 quantization alone moves
    # sensitive metrics by ~1e-3, which is a test artifact, not a bug)
    b = float(fn(x * 255.0, y * 255.0, data_range=255.0))
    assert abs(a - b) < 5e-4, (name, a, b)


@pytest.mark.parametrize("dev", DEVICES)
def test_reduction_none_shapes(dev):
    xb = torch.cat([_rgb(64, 64), _rgb(64, 64)]).to(dev)
    yb = torch.cat([_rgb(64, 64, seed=9), _rgb(64, 64, seed=9)]).to(dev)
    for name in ["ms_gmsd", "dss", "nlpd", "fsim", "srsim", "vsi", "mdsi",
                 "haarpsi", "adm_like", "ciede2000", "flip", "scielab",
                 "butteraugli", "cvvdp"]:
        out = getattr(fa, name)(xb, yb, reduction="none")
        assert out.shape == (2,), (name, out.shape)


def test_module_wrappers_agree():
    x = _rgb(64, 64)
    y = _noisy(x, 0.03)
    pairs = [("MS_GMSD", "ms_gmsd"), ("VIFP", "vifp"), ("DSS", "dss"),
             ("NLPD", "nlpd"), ("FSIM", "fsim"), ("SRSIM", "srsim"),
             ("VSI", "vsi"), ("MDSI", "mdsi"), ("HAARPSI", "haarpsi"),
             ("ADM_LIKE", "adm_like"), ("CIEDE2000", "ciede2000"),
             ("FLIP", "flip"), ("SCIELAB", "scielab"),
             ("BUTTERAUGLI", "butteraugli"), ("CVVDP", "cvvdp")]
    for cls_name, fn_name in pairs:
        mod = getattr(fa, cls_name)()
        assert abs(float(mod(x, y)) - float(getattr(fa, fn_name)(x, y))) < 1e-9


def test_vapoursynth_registry_closed():
    pytest.importorskip("vapoursynth")
    from frame_analytics import vapoursynth as fa_vs

    feats = fa_vs.available_features()
    for name in ["psnr_hvs", "ciede2000", "ms_gmsd", "vifp", "iw_ssim",
                 "dss", "nlpd", "fsim", "srsim", "vsi", "mdsi",
                 "haarpsi", "adm_like", "psnr_hvs_m", "flip", "scielab",
                 "butteraugli", "cvvdp"]:
        assert name in feats, name


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("name", ["ciede2000", "flip", "scielab", "dss",
                                  "butteraugli", "cvvdp"])
def test_loss_against_an_inference_mode_target(name, dev):
    """A target made under torch.inference_mode (a dataloader, VapourSynth
    frames) with a prediction that requires grad."""
    g = torch.Generator().manual_seed(9)
    with torch.inference_mode():
        target = torch.rand(1, 3, 48, 48, generator=g).to(dev)
    pred = (torch.rand(1, 3, 48, 48, generator=g).to(dev) * 0.1 + 0.45).requires_grad_(True)
    getattr(fa, name)(target, pred).backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()
