"""Butteraugli and ColorVideoVDP: ms/call, peak memory, and the upstreams.

    python bench/bench_perceptual_vdp.py                       # ours, CUDA
    python bench/bench_perceptual_vdp.py --device cpu --sizes 512x512 1080x1920
    python bench/bench_perceptual_vdp.py --pycvvdp             # + pip install cvvdp

Every size runs in a process of its own: the compiled regions specialise on the
shape, so timing several in one process measures Dynamo's cache instead. The
first call (which compiles) is reported separately and kept out of the median.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SIZES = ["512x512", "720x1280", "1080x1920", "2160x3840"]


def pair(h, w, dev, n=1):
    import torch

    g = torch.Generator().manual_seed(0)
    a = torch.nn.functional.interpolate(torch.rand(n, 3, h // 8, w // 8, generator=g),
                                        size=(h, w), mode="bicubic").clamp(0, 1)
    b = (a + 0.03 * torch.randn(a.shape, generator=g)).clamp(0, 1)
    return tuple((t * 255).round().byte().to(dev) for t in (a, b))


def cases(args, h, w):
    import torch
    import frame_analytics as fa

    dev = args.device
    a, b = pair(h, w, dev)
    if args.child == "butteraugli":
        return lambda: fa.butteraugli(a, b), 1
    if args.child == "cvvdp":
        return lambda: fa.cvvdp(a, b), 1
    n = args.frames
    if args.child.endswith("video"):
        ca, cb = (t.expand(n, -1, -1, -1).contiguous() for t in (a, b))
    if args.child == "cvvdp video":
        return lambda: fa.cvvdp(ca, cb, fps=args.fps), n
    import pycvvdp
    m = pycvvdp.cvvdp(display_name="standard_4k", quiet=True, device=torch.device(dev))
    if args.child == "pycvvdp":
        return lambda: m.predict(b[0], a[0], dim_order="CHW")[0], 1
    return lambda: m.predict(cb, ca, dim_order="FCHW", frames_per_second=args.fps)[0], n


def child(args):
    import torch
    import frame_analytics as fa

    fa.set_compile_enabled(not args.eager)
    h, w = map(int, args.sizes[0].split("x"))
    cuda = args.device.startswith("cuda")
    sync = torch.cuda.synchronize if cuda else (lambda: None)
    fn, frames = cases(args, h, w)
    with torch.no_grad():
        t = time.perf_counter()
        value = float(fn())
        first = time.perf_counter() - t
        for _ in range(3 if frames == 1 else 1):
            fn()
        sync()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        ts, stop = [], time.perf_counter() + args.seconds
        while len(ts) < 3 or (time.perf_counter() < stop and len(ts) < 200):
            sync()
            t = time.perf_counter()
            fn()
            sync()
            ts.append((time.perf_counter() - t) * 1e3 / frames)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**20 if cuda else None
    print(json.dumps({"ms": statistics.median(ts), "first_s": first, "value": value,
                      "peak_mib": peak}))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sizes", nargs="+", default=SIZES)
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--frames", type=int, default=30, help="clip length in video mode")
    ap.add_argument("--seconds", type=float, default=2.0, help="timing budget per case")
    ap.add_argument("--eager", action="store_true", help="without torch.compile")
    ap.add_argument("--pycvvdp", action="store_true", help="also time upstream pycvvdp")
    ap.add_argument("--only", nargs="+", help="subset of the metric names")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        return child(args)
    names = ["butteraugli", "cvvdp", "cvvdp video"]
    if args.pycvvdp:
        names += ["pycvvdp", "pycvvdp video"]
    print(f"{'metric':15} {'size':>10} {'ms/frame':>9} {'first s':>8} {'peak MiB':>9} {'score':>10}")
    for name in args.only or names:
        for size in args.sizes:
            cmd = [sys.executable, __file__, "--child", name, "--device", args.device,
                   "--sizes", size, "--fps", str(args.fps), "--frames", str(args.frames),
                   "--seconds", str(args.seconds)] + (["--eager"] if args.eager else [])
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                err = (r.stderr.strip().splitlines() or ["?"])[-1]
                print(f"{name:15} {size:>10}   failed: {err[:90]}", flush=True)
                continue
            d = json.loads(r.stdout.strip().splitlines()[-1])
            mem = "-" if d["peak_mib"] is None else f"{d['peak_mib']:.0f}"
            print(f"{name:15} {size:>10} {d['ms']:9.2f} {d['first_s']:8.1f} {mem:>9} "
                  f"{d['value']:10.5f}", flush=True)


if __name__ == "__main__":
    main()
