"""VMAF throughput: frame_analytics (CPU / CUDA) vs the vmaf CLI and ffmpeg.

    PYTHONPATH=. python bench/bench_vmaf.py --what fa-cpu|fa-cuda|cli|ffmpeg
        [--frames 48] [--batch 8] [--size 1080x1920] [--repeats 3]

fps = frames scored per second, median of ``--repeats`` runs, input already
decoded and resident (on the GPU for ``fa-cuda``). The CLI and ffmpeg numbers
include their y4m reading, which is a small part of their time. ``fa-*`` also
prints the first call's latency: with a fresh ``FA_BUILD_DIR`` that includes
the one-time build of the native library.

The float model needs a libvmaf built with ``-Denable_float=true``: point
``FA_VMAF_CLI`` at its ``vmaf`` and ``LD_LIBRARY_PATH`` at its ``lib/`` (ffmpeg
then picks the same library up).
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def make_clip(n, h, w):
    from validate_vmaf import _blocky, _natural
    rng = np.random.default_rng(0)
    nat = _natural(h, w, n, rng)
    ref = np.clip(np.round(nat), 0, 255).astype(np.uint8)
    dist = np.clip(np.round(_blocky(nat, 10.0)), 0, 255).astype(np.uint8)
    return ref, dist


def bench_fa(ref, dist, device, batch, repeats):
    import torch
    import frame_analytics as fa
    r = torch.from_numpy(ref).unsqueeze(1).to(device)
    d = torch.from_numpy(dist).unsqueeze(1).to(device)
    m = fa.VMAF()

    def run():
        m.reset()
        for i in range(0, r.shape[0], batch):
            m.update(r[i:i + batch], d[i:i + batch])
        m.flush()
        out = m.compute()
        if device == "cuda":
            torch.cuda.synchronize()
        return out

    t0 = time.perf_counter()
    run()       # warm up; the first call of a process may build the native library
    first = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        out = run()
        times.append(time.perf_counter() - t)
    full = fa.vmaf(r, d, reduction="none")
    assert torch.allclose(out, full), (out - full).abs().max()
    return ref.shape[0] / statistics.median(times), float(out.mean()), first


def bench_cli(ref, dist, repeats, threads, exe, model):
    from validate_vmaf import write_y4m
    with tempfile.TemporaryDirectory() as td:
        r, d = os.path.join(td, "r.y4m"), os.path.join(td, "d.y4m")
        write_y4m(r, ref, 8)
        write_y4m(d, dist, 8)
        cmd = [exe, "-r", r, "-d", d, "--threads", str(threads), "-q",
               "-o", os.devnull]
        if model:
            cmd += ["-m", f"path={model}"]
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            subprocess.run(cmd, check=True, capture_output=True)
            times.append(time.perf_counter() - t)
    return ref.shape[0] / statistics.median(times)


def bench_ffmpeg(ref, dist, repeats, threads, model):
    from validate_vmaf import write_y4m
    ff = shutil.which("ffmpeg")
    with tempfile.TemporaryDirectory() as td:
        r, d = os.path.join(td, "r.y4m"), os.path.join(td, "d.y4m")
        write_y4m(r, ref, 8)
        write_y4m(d, dist, 8)
        mspec = f"path={model}" if model else "version=vmaf_v0.6.1"
        cmd = [ff, "-hide_banner", "-loglevel", "error", "-i", d, "-i", r,
               "-lavfi", f"libvmaf=model='{mspec}':n_threads={threads}",
               "-f", "null", "-"]
        times = []
        for _ in range(repeats):
            t = time.perf_counter()
            subprocess.run(cmd, check=True, capture_output=True)
            times.append(time.perf_counter() - t)
    return ref.shape[0] / statistics.median(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--what", required=True)
    ap.add_argument("--frames", type=int, default=48)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--size", default="1080x1920")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--torch-threads", type=int, default=0,
                    help="fa-cpu: torch.set_num_threads (0 = torch's default)")
    ap.add_argument("--integer", action="store_true",
                    help="CLI/ffmpeg: libvmaf's default integer model instead of float")
    args = ap.parse_args()
    h, w = (int(v) for v in args.size.split("x"))
    ref, dist = make_clip(args.frames, h, w)
    from frame_analytics.vmaf import _MODEL_DIR
    model = None if args.integer else str(_MODEL_DIR / "vmaf_float_v0.6.1.json")
    tag = "integer vmaf_v0.6.1" if args.integer else "float vmaf_float_v0.6.1"
    if args.what in ("fa-cpu", "fa-cuda"):
        import torch
        if args.torch_threads:
            torch.set_num_threads(args.torch_threads)
        fps, mean, first = bench_fa(ref, dist, args.what[3:], args.batch, args.repeats)
        print(f"{args.what:8s} {h}x{w} x{args.frames} batch={args.batch} "
              f"threads={torch.get_num_threads()}: "
              f"{fps:7.1f} fps  (mean VMAF {mean:.4f}; first call {first:.2f} s)")
    elif args.what == "cli":
        exe = os.environ.get("FA_VMAF_CLI") or shutil.which("vmaf")
        fps = bench_cli(ref, dist, args.repeats, args.threads, exe, model)
        print(f"vmaf CLI {h}x{w} x{args.frames} threads={args.threads} ({tag}): {fps:7.1f} fps")
    elif args.what == "ffmpeg":
        fps = bench_ffmpeg(ref, dist, args.repeats, args.threads, model)
        print(f"ffmpeg libvmaf {h}x{w} x{args.frames} threads={args.threads} ({tag}): "
              f"{fps:7.1f} fps")
    else:
        raise SystemExit(f"unknown --what {args.what}")


if __name__ == "__main__":
    main()
