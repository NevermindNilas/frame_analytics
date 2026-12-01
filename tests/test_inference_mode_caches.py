"""Caches filled under ``torch.inference_mode`` must not poison autograd.

Every metric caches device-side windows, filter banks or weights on first
use. If that first use happens inside ``torch.inference_mode`` (as the
VapourSynth filter does), a cached inference tensor would later make a
differentiable call fail with "Inference tensors cannot be saved for
backward". Runs in a fresh interpreter so the inference-mode calls really are the
ones that fill the caches.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]

METRICS = [
    ("mse", 64), ("psnr", 64), ("ssim", 64), ("ms_ssim", 256), ("gmsd", 64),
    ("l1", 64), ("charbonnier", 64), ("huber", 64), ("lpips", 64),
    ("ssimulacra2", 64), ("ms_gmsd", 64), ("vifp", 64), ("iw_ssim", 256),
    ("dss", 64), ("nlpd", 64), ("fsim", 64), ("srsim", 64), ("vsi", 64),
    ("mdsi", 64), ("haarpsi", 64), ("adm_like", 64), ("ciede2000", 64),
    ("flip", 64), ("scielab", 64),
]
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

SCRIPT = r"""
import sys, torch, frame_analytics as fa
dev, cases = sys.argv[1], [c.split(":") for c in sys.argv[2:]]
g = torch.Generator().manual_seed(0)
pairs = {}
for name, size in cases:
    x = torch.rand(1, 3, int(size), int(size), generator=g).to(dev)
    pairs[name] = (x, (x + 0.05 * torch.randn(x.shape, generator=g).to(dev)).clamp(0, 1))
# every cache gets filled under inference mode first ...
with torch.inference_mode():
    for name, _ in cases:
        getattr(fa, name)(*pairs[name])
        if name in ("psnr", "ssim", "mse"):
            getattr(fa, name)(*pairs[name], luma="bt601")
# ... and must still work under autograd afterwards
bad = []
for name, _ in cases:
    x, y = pairs[name]
    for kw in ({}, {"luma": "bt601"}) if name in ("psnr", "ssim", "mse") else ({},):
        xg = x.clone().requires_grad_(True)
        try:
            getattr(fa, name)(xg, y, **kw).sum().backward()
            assert xg.grad is not None and torch.isfinite(xg.grad).all()
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name}{kw}: {type(e).__name__}: {str(e)[:200]}")
print("BAD", *bad, sep="\n") if bad else print("ok")
"""


@pytest.mark.parametrize("dev", DEVICES)
def test_grad_after_inference_mode(dev):
    args = [f"{n}:{s}" for n, s in METRICS]
    r = subprocess.run([sys.executable, "-c", SCRIPT, dev, *args],
                       capture_output=True, text=True, cwd=ROOT, timeout=900)
    assert r.returncode == 0 and r.stdout.strip().endswith("ok"), \
        r.stdout[-3000:] + r.stderr[-2000:]
