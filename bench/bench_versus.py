"""PSNR, L1, SSIM, MS-SSIM and GMSD against other libraries, ms per call.

    python bench/bench_versus.py cuda
    python bench/bench_versus.py cpu ssim,gmsd

RGB uint8 frames for ours and the same frames as float32 for the others, which
do not take uint8 (PSNR on the CPU: one channel, as ``cv2.PSNR`` is used).
``F.l1_loss`` is timed with its conversion. Each figure is the fastest of five
groups of calls; the last columns are the ratios to ours.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

import kornia  # noqa: E402
import piq  # noqa: E402
import pytorch_msssim as pm  # noqa: E402
import torchmetrics.functional.image as tm  # noqa: E402

import frame_analytics as fa  # noqa: E402

SHAPES = [("512", 1, 512, 512), ("1080p", 1, 1080, 1920),
          ("1080p x8", 8, 1080, 1920), ("4K x8", 8, 2160, 3840)]


def timeit(fn, cuda, budget=0.25, groups=5):
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    fn()
    fn()
    sync()
    t0 = time.perf_counter()
    fn()
    sync()
    n = max(1, min(200, int(budget / groups / max(time.perf_counter() - t0, 1e-6))))
    for _ in range(n):
        fn()
    best = float("inf")
    for _ in range(groups):
        sync()
        t0 = time.perf_counter()
        for _ in range(n):
            fn()
        sync()
        best = min(best, (time.perf_counter() - t0) / n)
    return best * 1e3


def pair(n, c, h, w, dev):
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0, 200, w).view(1, 1, 1, w).expand(n, c, h, w)
    a = (ramp + 30 * torch.rand(n, c, h, w, generator=g)).clamp(0, 255)
    b = (a + 8 * torch.randn(n, c, h, w, generator=g)).clamp(0, 255)
    return a.byte().to(dev), b.byte().to(dev)


def cases(tag, n, h, w, dev):
    cuda, big = dev == "cuda", tag == "4K x8"
    r = {"data_range": 255.0}
    a, b = pair(n, 3 if cuda else 1, h, w, dev)
    x, y = a.float(), b.float()
    psnr = {
        "frame_analytics": lambda: fa.psnr(a, b, **r),
        "kornia": lambda: kornia.metrics.psnr(x, y, 255.0),
        "torchmetrics": lambda: tm.peak_signal_noise_ratio(x, y, **r),
        "piq": lambda: piq.psnr(x, y, **r),
    }
    if not cuda:
        import cv2
        import skimage.metrics as sk
        an, bn = a.numpy()[:, 0], b.numpy()[:, 0]
        psnr["cv2"] = lambda: [cv2.PSNR(p, q) for p, q in zip(an, bn)]
        psnr["scikit-image"] = lambda: [
            sk.peak_signal_noise_ratio(p, q, data_range=255) for p, q in zip(an, bn)]
    out = {"psnr": psnr}
    if big and not cuda:
        return out
    c, d = (a, b) if cuda else pair(n, 3, h, w, dev)
    u, v = c.float(), d.float()
    out["l1"] = {"frame_analytics": lambda: fa.l1(c, d),
                 "F.l1_loss": lambda: F.l1_loss(c.float(), d.float())}
    out["ssim"] = {
        "frame_analytics": lambda: fa.ssim(c, d, **r),
        "pytorch-msssim": lambda: pm.ssim(u, v, **r),
        "kornia": lambda: kornia.metrics.ssim(u, v, 11, 255.0).mean(),
    }
    if not big:     # 10-18 GiB of temporaries at 4K x8
        out["ssim"]["torchmetrics"] = lambda: tm.structural_similarity_index_measure(u, v, **r)
        out["ssim"]["piq"] = lambda: piq.ssim(u, v, downsample=False, **r)
    out["ms_ssim"] = {"frame_analytics": lambda: fa.ms_ssim(c, d, **r),
                      "pytorch-msssim": lambda: pm.ms_ssim(u, v, **r),
                      "piq": lambda: piq.multi_scale_ssim(u, v, **r)}
    out["gmsd"] = {"frame_analytics": lambda: fa.gmsd(c, d, **r),
                   "piq": lambda: piq.gmsd(u, v, **r)}
    return out


def main():
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
    rows = {}
    with torch.no_grad():
        for shape in SHAPES:
            for metric, fns in cases(*shape, dev).items():
                if only and metric not in only:
                    continue
                for lib, fn in fns.items():
                    rows.setdefault((metric, lib), {})[shape[0]] = timeit(fn, dev == "cuda")
            if dev == "cuda":
                torch.cuda.empty_cache()
    print(f"{'':25s}" + "".join(f"{s[0]:>11s}" for s in SHAPES))
    for (metric, lib), t in rows.items():
        ours = rows[metric, "frame_analytics"]
        print(f"{metric:8s} {lib:16s}"
              + "".join(f"{t[s[0]]:11.3f}" if s[0] in t else f"{'-':>11s}" for s in SHAPES)
              + "   " + " ".join(f"{t[k] / ours[k]:.1f}x" for k in t))


if __name__ == "__main__":
    main()
