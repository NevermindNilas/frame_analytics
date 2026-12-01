"""Float32 error distribution of pristine vs live code against a float64 truth.

``truth_perf_metrics`` reports the single worst element. For metrics whose
gradient has non-smooth points (clamps, ``maximum``, a square root near zero)
the worst element is whichever pixel a rounding difference pushed across a
branch, and it moves with any reordering of float32 arithmetic. This reports
quantiles of ``|g - g64| / max|g64|`` over all input-gradient elements, the
number of elements above 1e-3 of the scale, and the score error, per arm.

    python -m bench.truth_quantiles --ref DIR --device cpu flip:flip
"""
import argparse
import importlib
import json
import sys
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench_perf_metrics import load_snapshot  # noqa: E402
from bench.check_perf_metrics import inputs  # noqa: E402
from frame_analytics import functional  # noqa: E402


def run(fn, x, y, dt, kw):
    xg = x.to(dt).requires_grad_(True)
    yg = y.to(dt).requires_grad_(True)
    out = fn(xg, yg, data_range=1.0, **kw)
    gx, gy = torch.autograd.grad(out.sum(), (xg, yg), allow_unused=True)
    return out.detach().double(), torch.cat([gx.flatten(), gy.flatten()]).double()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--shape", default="2x3x192x200")
    ap.add_argument("--seeds", default="7,8,9")
    ap.add_argument("specs", nargs="+", help="module:function[:json-kwargs]")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    shape = tuple(int(v) for v in a.shape.split("x"))
    qs = torch.tensor([0.5, 0.99, 0.9999, 1.0], dtype=torch.float64)
    for spec in a.specs:
        parts = spec.split(":", 2)
        mod, fname = parts[0], parts[1]
        kw = json.loads(parts[2]) if len(parts) > 2 else {}
        old = getattr(load_snapshot(Path(a.ref), mod), fname)
        new = getattr(importlib.import_module(f"frame_analytics.{mod}"), fname)
        for seed in (int(s) for s in a.seeds.split(",")):
            x, y = inputs(shape, a.device, torch.float32, seed)
            functional.set_compile_enabled(False)
            to, tg = run(old, x, y, torch.float64, kw)
            scale = tg.abs().max().clamp_min(1e-300)
            for comp in (False, True):
                functional.set_compile_enabled(comp)
                for name, fn in (("old", old), ("new", new)):
                    o, g = run(fn, x, y, torch.float32, kw)
                    oe = float((o - to).abs().max() / to.abs().max().clamp_min(1e-300))
                    ge = (g - tg).abs() / scale
                    q = torch.quantile(ge.cpu(), qs).tolist()
                    print(f"{spec:30s} seed {seed} {name} {'comp ' if comp else 'eager'} "
                          f"out {oe:.2e}  grad q50 {q[0]:.1e} q99 {q[1]:.1e} "
                          f"q99.99 {q[2]:.1e} max {q[3]:.1e} n>1e-3 {int((ge > 1e-3).sum())}",
                          flush=True)


if __name__ == "__main__":
    main()
