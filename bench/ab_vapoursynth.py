"""Paired A/B of the VapourSynth filter plumbing: pristine vs live ``vapoursynth.py``.

    python -m bench.ab_vapoursynth --ref DIR --size 1080p --frames 120 --rounds 5

``DIR`` holds the pristine ``vapoursynth.py``; it is imported as a sibling
module (``bench.bench_perf_metrics.load_snapshot``), so both arms score with
the same metric code and only the filter plumbing differs. Each round times a
full pass of ``--frames`` frames through each arm, in alternating order, on
looped cached source clips (``bench_vapoursynth._source``), after a warm-up
pass per arm. Reported: per-arm median fps and the median paired ratio
new/ref of the per-pass times with a 95% bootstrap CI.
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import vapoursynth as vs  # noqa: E402

from bench.bench_perf_metrics import load_snapshot  # noqa: E402
from bench.bench_vapoursynth import SIZES, _source, _time  # noqa: E402
from frame_analytics import vapoursynth as fa_vs  # noqa: E402

CASES = {
    "psnr": ("YUV420P8", ["psnr"]),
    "ssim": ("YUV420P8", ["ssim"]),
    "psnr+ssim+gmsd": ("YUV420P8", ["psnr", "ssim", "gmsd"]),
    "psnr_hvs+psnr_hvs_m": ("YUV420P8", ["psnr_hvs", "psnr_hvs_m"]),
    "psnr10": ("YUV420P10", ["psnr"]),
    "ciede2000_rgb": ("RGB24", ["ciede2000"]),
    "rgb_multi": ("RGB24", ["ciede2000", "psnr", "ssim"]),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--size", default="1080p", choices=[s[0] for s in SIZES])
    ap.add_argument("--frames", type=int, default=120)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--cases", default=",".join(CASES))
    ap.add_argument("--accelerator", default="auto")
    ap.add_argument("--threads", type=int, default=0, help="core.num_threads (0: default)")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    if a.threads:
        vs.core.num_threads = a.threads
    ref_vs = load_snapshot(Path(a.ref), "vapoursynth")
    _, w, h = next(s for s in SIZES if s[0] == a.size)
    rng = random.Random(1201)
    print(f"VapourSynth threads={vs.core.num_threads} size={a.size} frames={a.frames}")
    for case in a.cases.split(","):
        fmt_name, feats = CASES[case]
        fmt = getattr(vs, fmt_name)
        ref = _source(w, h, fmt, 1, False)
        dist = _source(w, h, fmt, 2, True)
        mods = {"ref": ref_vs, "new": fa_vs}

        def make(k):
            # a fresh node per pass: VapourSynth caches the frames a node has
            # produced, so a second pass over the same node would time nothing
            return mods[k].Metric(ref, dist, feats, accelerator=a.accelerator)

        # same scores (a few frames) before timing
        diffs = {}
        cr, cn = make("ref"), make("new")
        for i in range(4):
            fr, fn = cr.get_frame(i), cn.get_frame(i)
            for k in fr.props:
                if k in fn.props and isinstance(fr.props[k], float):
                    diffs[k] = max(diffs.get(k, 0.0), abs(fr.props[k] - fn.props[k]))
        for k in mods:
            _time(make(k), 16)
        t = {"ref": [], "new": []}
        for _ in range(a.rounds):
            order = list(mods)
            rng.shuffle(order)
            for k in order:
                secs, n = _time(make(k), a.frames)
                t[k].append(secs / n)
        ratios = [n_ / r_ for n_, r_ in zip(t["new"], t["ref"])]
        boot = sorted(statistics.median(rng.choices(ratios, k=len(ratios)))
                      for _ in range(2000))
        print(f"{case:22s} ref {1 / statistics.median(t['ref']):8.1f} fps  "
              f"new {1 / statistics.median(t['new']):8.1f} fps  time ratio "
              f"{statistics.median(ratios):.3f} [{boot[49]:.3f}, {boot[1949]:.3f}]  "
              f"max|d score| {max(diffs.values()) if diffs else 0:.2e}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
