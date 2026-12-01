"""Throughput of fa.cambi / fa.xpsnr against libvmaf's CLI and ffmpeg's xpsnr filter.

    python bench/bench_cambi_xpsnr.py [--device cpu|cuda] [--metric cambi|xpsnr|both]
                                      [--sizes 1080p,4k] [--rounds 5] [--batch 8]

Ours: ``--batch`` frames resident on the device per call, median over rounds,
fps = batch / time. Reference: the CLI on a y4m of ``--ref-frames`` frames
(``vmaf --threads N --feature cambi --no_prediction``; ``ffmpeg -lavfi xpsnr``),
wall time including process start-up and y4m reading, fps = frames / time.
Runs are interleaved (ours, ref, ours, ref ...) so a background load hits both.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import refclips as rc  # noqa: E402
from frame_analytics.cambi import cambi  # noqa: E402
from frame_analytics.xpsnr import xpsnr  # noqa: E402

SIZES = {"1080p": (1080, 1920), "4k": (2160, 3840), "720p": (720, 1280)}


def _sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def _time_ours(fn, dev, warm=2, reps=1):
    for _ in range(warm):
        fn()
    _sync(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    _sync(dev)
    return (time.perf_counter() - t0) / reps


def _time_cmd(cmd):
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-1000:])
    return time.perf_counter() - t0


def _clips(args, h, w, bd, n):
    """Generated clips, cached under --cache (generation is slow at 4K)."""
    key = f"{args.content}_{w}x{h}_{bd}b_{n}"
    path = Path(args.cache) / f"clip_{key}.npz" if args.cache else None
    if path is not None and path.exists():
        z = np.load(path)
        unpack = lambda a: [tuple(a[f"{i}_{p}"] for p in range(3)) for i in range(n)]
        return unpack({k[2:]: z[k] for k in z if k.startswith("r_")}), \
            unpack({k[2:]: z[k] for k in z if k.startswith("d_")})
    ref = rc.make_clip(args.content, h, w, bd, n, seed=3)
    dist = rc.distort(ref, bd, 2.0, seed=4)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        arrs = {}
        for tag, clip in (("r", ref), ("d", dist)):
            for i, fr in enumerate(clip):
                for p in range(3):
                    arrs[f"{tag}_{i}_{p}"] = fr[p]
        np.savez(path, **arrs)
    return ref, dist


@contextlib.contextmanager
def _locked(paths):
    """Hold the given flock files (shared-machine etiquette) only while timing."""
    fhs = []
    try:
        for p in paths:
            fh = open(p, "a")
            fcntl.flock(fh, fcntl.LOCK_EX)
            fhs.append(fh)
        yield
    finally:
        for fh in reversed(fhs):
            fcntl.flock(fh, fcntl.LOCK_UN)
            fh.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--metric", default="both")
    ap.add_argument("--sizes", default="1080p,4k")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ref-frames", type=int, default=48)
    ap.add_argument("--threads", type=int, default=24, help="vmaf --threads")
    ap.add_argument("--torch-threads", type=int, default=0)
    ap.add_argument("--bitdepth", type=int, default=8)
    ap.add_argument("--content", default="sky")
    ap.add_argument("--no-ref", action="store_true")
    ap.add_argument("--cache", default="", help="directory to cache generated clips in")
    ap.add_argument("--gen-only", action="store_true", help="generate/cache clips and exit")
    ap.add_argument("--lock", action="append", default=[],
                    help="flock file(s) to hold around each timed section")
    args = ap.parse_args()
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    dev = args.device
    bd = args.bitdepth
    print(f"device={dev} torch_threads={torch.get_num_threads()} batch={args.batch} "
          f"bit_depth={bd} content={args.content} vmaf --threads {args.threads}")
    with tempfile.TemporaryDirectory(prefix="fa_bench_") as td:
        td = Path(td)
        for size in args.sizes.split(","):
            h, w = SIZES[size]
            nref = args.ref_frames if h <= 1080 else max(16, args.ref_frames // 2)
            if args.no_ref:
                nref = args.batch
            ref, dist = _clips(args, h, w, bd, max(nref, args.batch))
            if args.gen_only:
                continue
            pr, pd = td / "ref.y4m", td / "dist.y4m"
            rc.write_y4m(pr, ref[:nref], bd)
            rc.write_y4m(pd, dist[:nref], bd)
            planes_r = [torch.from_numpy(np.stack([f[p] for f in ref[:args.batch]]).astype(np.int32))[:, None].to(dev)
                        for p in range(3)]
            planes_d = [torch.from_numpy(np.stack([f[p] for f in dist[:args.batch]]).astype(np.int32))[:, None].to(dev)
                        for p in range(3)]
            if bd == 8:
                planes_r = [p.to(torch.uint8) for p in planes_r]
                planes_d = [p.to(torch.uint8) for p in planes_d]
            else:
                planes_r = [p.to(torch.int16) for p in planes_r]
                planes_d = [p.to(torch.int16) for p in planes_d]
            jobs = []
            if args.metric in ("cambi", "both"):
                jobs.append(("cambi",
                             lambda: cambi(planes_d[0], bit_depth=bd, reduction="none"),
                             [rc.VMAF, "-r", str(pr), "-d", str(pd), "--feature", "cambi",
                              "--no_prediction", "--threads", str(args.threads), "-q",
                              "-o", os.devnull, "--json"]))
            if args.metric in ("xpsnr", "both"):
                jobs.append(("xpsnr",
                             lambda: xpsnr(planes_r, planes_d, bit_depth=bd, fps=25),
                             [rc.FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error",
                              "-i", str(pr), "-i", str(pd), "-lavfi", "xpsnr", "-f", "null", "-"]))
            for name, fn, cmd in jobs:
                ours, theirs = [], []
                with _locked(args.lock):
                    _time_ours(fn, dev, warm=2, reps=1)
                    for _ in range(args.rounds):
                        ours.append(_time_ours(fn, dev, warm=0, reps=1))
                        if not args.no_ref:
                            theirs.append(_time_cmd(cmd))
                t_o = statistics.median(ours)
                line = (f"{name:6s} {size:5s} ours {args.batch / t_o:9.1f} fps "
                        f"({t_o * 1e3:8.1f} ms / {args.batch} frames, spread "
                        f"{min(ours) * 1e3:.1f}-{max(ours) * 1e3:.1f})")
                if theirs:
                    t_r = statistics.median(theirs)
                    line += (f" | ref {nref / t_r:8.1f} fps ({t_r:.2f} s / {nref} frames)"
                             f" | speedup {(args.batch / t_o) / (nref / t_r):6.2f}x")
                print(line, flush=True)


if __name__ == "__main__":
    main()
