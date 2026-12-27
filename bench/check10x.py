"""Accuracy gate for the native image-metric kernels.

For each case the kernel's float32 score and the PyTorch path's float32 score
are both compared with the PyTorch path run in float64. A metric passes when
the kernel's worst error is no larger than ``--slack`` times the PyTorch
path's worst error (or below ``--atol``) -- judged separately for ordinary
content and for the two ill-conditioned kinds (``flat``, ``clip``), whose
float32 error says nothing about the rest -- identical images score exactly what
the PyTorch path gives them, and no eligible call silently fell back.

    python bench/check10x.py --device cpu --metrics nlpd,vifp
    python bench/check10x.py --device cuda --metrics all --jobs 6

Metrics run in separate processes, ``--jobs`` at a time.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import math
import os
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# option sets beyond the defaults; add the ones a kernel claims to support
OPTIONS = {
    "mse": [], "psnr": [], "l1": [], "charbonnier": [], "huber": [], "ssim": [], "ms_ssim": [],
    "gmsd": [dict(downsample=False)], "gms": [dict(downsample=False)],
    "ms_gmsd": [dict(downsample=False), dict(weights=(0.2, 0.5, 0.3))],
    "vifp": [dict(num_scales=3), dict(sigma_n_sq=1.0)],
    "iw_ssim": [dict(weight_mode="ratio")],
    "dss": [dict(percentile=0.1)],
    "nlpd": [dict(scales=3)],
    "fsim": [], "fsimc": [], "srsim": [], "srsimc": [], "vsi": [],
    "mdsi": [dict(gradient="sobel"), dict(downsample=False), dict(rho=2.0, o=0.5),
             dict(q=0.5, alpha=0.8), dict(q=1.0), dict(c1=70.0, c2=90.0, c3=300.0)],
    "haarpsi": [dict(subsample=False), dict(C=5.0, alpha=3.0)],
    "adm_like": [dict(wavelet="db2_like")],
    "psnr_hvs": [], "psnr_hvs_m": [], "ciede2000": [dict(kL=2.0, kC=0.5)],
    "scielab": [dict(ppd=60), dict(ppd=40)], "flip": [dict(ppd=40), dict(ppd=120, exposure=0.5)],
    "lpips": [],
    "ssimulacra2": [], "butteraugli": [dict(pnorm=3), dict(intensity_target=250.0)],
    "cvvdp": [dict(display=d) for d in ("standard_fhd", "standard_hdr_pq", "standard_hdr_hlg")],
}
MIN_SIDE = {"ms_ssim": 176, "iw_ssim": 176, "cvvdp": 64}
NO_RANGE = {"mse", "l1", "charbonnier", "huber"}   # take raw values
RGB_ONLY = {"fsimc", "srsimc", "vsi", "mdsi", "ciede2000", "scielab", "flip"}

# modules whose PyTorch path computes in float32 whatever the input's dtype
# (their ``_COMPUTE``): the float64 reference has to switch that over
FLOAT32_CORE = {"psnr_hvs": "psnrhvs", "psnr_hvs_m": "psnrhvs"}


@contextlib.contextmanager
def float64_core(metric):
    if metric not in FLOAT32_CORE:
        yield
        return
    import torch
    mod = importlib.import_module("frame_analytics." + FLOAT32_CORE[metric])
    prev, mod._COMPUTE = mod._COMPUTE, torch.float64
    mod._TBL_CACHE.clear()
    try:
        yield
    finally:
        mod._COMPUTE = prev
        mod._TBL_CACHE.clear()


def images(n, c, h, w, kind, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    x = 0.5 + 0.3 * torch.sin(14 * xx + 6 * yy + ph) + 0.15 * (torch.rand((n, c, h, w), generator=g) - 0.5)
    if kind == "noise":
        y = x + 0.05 * torch.randn(x.shape, generator=g)
    elif kind == "blur":
        y = torch.nn.functional.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    elif kind == "faint":
        y = x + 0.004 * torch.randn(x.shape, generator=g)
    elif kind == "flat":        # flat halves, a step, and an offset: zero-variance windows
        x = torch.full((n, c, h, w), 0.5)
        x[..., w // 2:] = 0.75
        y = x.clone()
        y[..., : h // 2, :] += 0.1
    elif kind == "dark":
        x = x * 0.06
        y = x + 0.01 * torch.randn(x.shape, generator=g)
    elif kind == "clip":        # large saturated areas
        x = (x - 0.5) * 3 + 0.5
        y = x + 0.3 * torch.randn(x.shape, generator=g)
    else:
        raise ValueError(kind)
    return x.clamp(0, 1), y.clamp(0, 1)


class CountCalls:
    """The core libraries (fa_cpu, fa_cuda), counting kernel calls."""

    def __init__(self, ext, calls):
        self._ext, self._calls = ext, calls

    def __getattr__(self, name):
        v = getattr(self._ext, name)
        if name in ("cpu", "cuda") and v is not None:
            return CountCalls(v, self._calls)
        if not name.startswith(("fa_cpu_", "fa_cuda_")) or name.endswith(("num_threads", "pool_run")):
            return v

        def counted(*a):
            self._calls[0] += 1
            return v(*a)
        return counted


@contextlib.contextmanager
def pytorch_only():
    """Neither the core kernels nor the image-metric ones."""
    from frame_analytics import _iqa_native, backend
    prev, backend.load = backend.load, lambda force=False: None
    try:
        with _iqa_native.disabled():
            yield
    finally:
        backend.load = prev


def check(metric, device, slack, atol, verbose):
    import torch

    import frame_analytics as fa
    from frame_analytics import _iqa_native as nat
    from frame_analytics import backend

    torch.set_num_threads(int(os.environ.get("FA_CHECK_THREADS", "8")))
    fa.set_compile_enabled(False)          # same numbers, no compile time
    fn = getattr(fa, metric)
    params = inspect.signature(fn).parameters
    calls = [0]
    orig = nat.call

    def counted(*a, **k):
        calls[0] += 1
        return orig(*a, **k)

    nat.call = counted
    ext = backend.load()
    if ext is not None:
        wrapped = CountCalls(ext, calls)
        backend.load = lambda force=False: wrapped
    lo = MIN_SIDE.get(metric, 48)
    cases = []
    for kind in ("noise", "blur", "faint", "flat", "dark", "clip"):
        cases.append(((1, 3, 256, 320), kind, "f32", {}))
    for shape in ((1, 3, 540, 961), (2, 3, 257, 391), (3, 3, max(lo, 97), max(lo, 131)),
                  (1, 3, max(lo, 64), 700)):
        cases.append((shape, "noise", "u8", {}))
    cases.append(((1, 3, 1080, 1920), "noise", "u8", {}))
    cases.append(((1, 3, 200, 333), "noise", "f16", {}))
    if metric not in RGB_ONLY:
        cases.append(((2, 1, 270, 199), "noise", "u8", {}))
        cases.append(((2, 1, 270, 199), "blur", "f32", {}))
    for opt in OPTIONS.get(metric, []):
        cases.append(((1, 3, 301, 280), "noise", "u8", opt))
    if "crop_border" in params:
        cases.append(((2, 3, 280, 301), "noise", "u8", dict(crop_border=5)))
    if "luma" in params and metric != "fsimc":
        cases.append(((2, 3, 280, 301), "noise", "u8", dict(luma="matlab", crop_border=4)))

    worst: dict = {}
    ok, fell_back = True, 0
    for i, (shape, kind, dt, opt) in enumerate(cases):
        x, y = images(*shape, kind, 1000 + i)
        L = 1.0
        if dt == "u8":
            x, y, L = (x * 255).round().byte(), (y * 255).round().byte(), 255.0
        elif dt == "f16":
            x, y = x.half(), y.half()
        x, y = x.to(device), y.to(device)
        kw = dict(opt, reduction="none")
        if metric not in NO_RANGE:
            kw["data_range"] = L
        with warnings.catch_warnings(), torch.no_grad():
            warnings.simplefilter("error" if "FA_CHECK_STRICT" in os.environ else "ignore")
            calls[0] = 0
            new = fn(x, y, **kw)
            used = calls[0] > 0
            mean = fn(x, y, **dict(kw, reduction="mean"))
            same = fn(x, x.clone(), **kw)
            with pytorch_only():
                native = calls[0]
                k64 = dict(kw, dtype=torch.float64) if "dtype" in params else kw
                with float64_core(metric):
                    r64 = (fn(x.double(), y.double(), **k64) if dt != "u8" or "dtype" not in params
                           else fn(x, y, **k64))
                r32 = fn(x, y, **kw)
                same_ref = fn(x, x.clone(), **kw)
                # PSNR averages the squared error over the batch, not the dB
                mean_ref = (float(fn(x, y, **dict(kw, reduction="mean"))) if metric == "psnr"
                            else float(new.double().mean()))
                assert calls[0] == native, "the reference ran a kernel"
        en = float((new.double() - r64.double()).abs().max())
        eo = float((r32.double() - r64.double()).abs().max())
        finite = bool(torch.isfinite(new).all()) == bool(torch.isfinite(r64).all())
        if not math.isfinite(en) and finite and torch.equal(new.double().isinf(), r64.double().isinf()):
            en = eo = 0.0
        em = 0.0 if float(mean) == mean_ref else abs(float(mean) - mean_ref)
        ident = bool(((same.double() - same_ref.double()).abs() <= 1e-7).all()
                     or torch.equal(same.double(), same_ref.double()))
        if not ident:
            # the float32 PyTorch path may itself round away from the exact
            # score of identical images; hitting the float64 one is as good
            with warnings.catch_warnings(), torch.no_grad(), pytorch_only():
                warnings.simplefilter("ignore")
                same64 = (fn(x.double(), x.double(), **k64) if dt != "u8" or "dtype" not in params
                          else fn(x, x.clone(), **k64))
            ident = bool(((same.double() - same64.double()).abs() <= 1e-7).all())
        good = (finite and ident and new.shape == r64.shape and new.dtype == r32.dtype
                and not em > 1e-6 * max(1.0, abs(float(mean))))
        ok &= good
        fell_back += not used and not opt      # an option may be PyTorch-only
        group = kind if kind in ("flat", "clip") else "ordinary"
        wn, wo, ws = worst.get(group, (0.0, 0.0, 0.0))
        size = float(r64.double().abs().max())
        worst[group] = (max(wn, en), max(wo, eo), max(ws, size if math.isfinite(size) else 0.0))
        if verbose or not good or not used:
            print(f"  {metric:12s} {str(shape):20s} {kind:5s} {dt:3s} {str(opt):40s} "
                  f"score {float(r64.reshape(-1)[0]):.6f} err new {en:.1e} torch32 {eo:.1e}"
                  f"{'' if used else '  [PyTorch path]'}"
                  f"{'' if ident else f'  IDENTITY {same.tolist()} vs {same_ref.tolist()}'}"
                  f"{'' if good else '  <-- BAD'}")
    parts = []
    for group, (wn, wo, ws) in worst.items():
        # never finer than one float32 unit of the largest score
        limit = max(slack * wo, atol, 2.0 ** -23 * ws)
        ok &= wn <= limit
        parts.append(f"{group} {wn:.1e} (torch32 {wo:.1e}){'' if wn <= limit else ' <-- OVER'}")
    if fell_back:           # agreeing with itself proves nothing
        ok = False
        parts.append(f"NO KERNEL RAN in {fell_back} cases {nat.status()['errors'] or ''}")
    print(f"{'PASS' if ok else 'FAIL'}  {metric:12s} {device:4s} worst kernel error: " + ", ".join(parts))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--metrics", default="all")
    ap.add_argument("--slack", type=float, default=2.0)
    ap.add_argument("--atol", type=float, default=1e-7)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("-v", action="store_true")
    a = ap.parse_args()
    names = list(OPTIONS) if a.metrics == "all" else a.metrics.split(",")
    if len(names) == 1:
        sys.exit(0 if check(names[0], a.device, a.slack, a.atol, a.v) else 1)
    from concurrent.futures import ThreadPoolExecutor

    def one(m):
        r = subprocess.run([sys.executable, __file__, "--device", a.device, "--metrics", m,
                            "--slack", str(a.slack), "--atol", str(a.atol)]
                           + (["-v"] if a.v else []), capture_output=True, text=True)
        print(r.stdout + (r.stderr[-1500:] if r.returncode not in (0, 1) or not r.stdout else ""),
              end="", flush=True)
        return r.returncode == 0

    with ThreadPoolExecutor(a.jobs) as ex:
        res = list(ex.map(one, names))
    print(f"{sum(res)}/{len(res)} metrics pass")
    sys.exit(0 if all(res) else 1)


if __name__ == "__main__":
    main()
