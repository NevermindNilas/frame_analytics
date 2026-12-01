"""Paired, interleaved A/B timing with a bootstrap CI (structural pass, 2026-12).

Builds on :mod:`bench.bench_perf_metrics` (same inputs, snapshot loading and
compile-key namespacing). Each repetition times the live module ("new") and
the pristine snapshot ("ref") back to back, alternating which goes first, and
records the per-repetition ratio ``new/ref``. Reported: median latency of each
arm, the median paired ratio and its 95% percentile-bootstrap CI, and CUDA
peak extra allocation per arm.

    python -m bench.ab_structural --ref DIR --device cuda --metrics fsim \
        --shapes 1x3x256x256,1x3x1080x1920 --modes fwd,bwd --out ab.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench_perf_metrics import (  # noqa: E402
    make_inputs, one_call, peak_mem, resolve, timed)
from frame_analytics import functional  # noqa: E402


def boot_ci(ratios, n=2000, seed=0):
    rng = random.Random(seed)
    k = len(ratios)
    meds = sorted(statistics.median(rng.choices(ratios, k=k)) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--shapes", default="1x3x256x256,1x3x512x512,1x3x1080x1920")
    ap.add_argument("--modes", default="fwd,bwd")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--budget", type=float, default=4.0, help="max seconds per config")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    if a.no_compile:
        functional.set_compile_enabled(False)
    import time
    shapes = [tuple(int(v) for v in s.split("x")) for s in a.shapes.split(",")]
    sink = open(a.out, "a") if a.out else None
    for metric in a.metrics.split(","):
        arms = {"new": resolve(metric), "ref": resolve(metric, Path(a.ref))}
        for shape in shapes:
            x, y = make_inputs(shape, a.device)
            for mode in a.modes.split(","):
                try:
                    for fn in arms.values():
                        for _ in range(a.warmup):
                            one_call(fn, x, y, mode)
                    t = {"new": [], "ref": []}
                    t0 = time.perf_counter()
                    r = 0
                    while r < 5 or (r < a.reps and time.perf_counter() - t0 < a.budget):
                        order = ("new", "ref") if r % 2 == 0 else ("ref", "new")
                        for k in order:
                            t[k].append(timed(arms[k], x, y, mode, a.device))
                        r += 1
                    ratios = [p / q for p, q in zip(t["new"], t["ref"])]
                    lo, hi = boot_ci(ratios)
                    rec = {"metric": metric, "device": a.device, "shape": list(shape),
                           "mode": mode, "reps": r,
                           "new_med": statistics.median(t["new"]),
                           "ref_med": statistics.median(t["ref"]),
                           "new_min": min(t["new"]), "ref_min": min(t["ref"]),
                           "ratio_med": statistics.median(ratios), "ci": [lo, hi],
                           "new_peak": peak_mem(arms["new"], x, y, mode, a.device),
                           "ref_peak": peak_mem(arms["ref"], x, y, mode, a.device)}
                    pk = ("" if rec["new_peak"] is None else
                          f"  peak {rec['ref_peak']:.1f}->{rec['new_peak']:.1f}MiB")
                    msg = (f"ref {rec['ref_med']:8.3f} -> new {rec['new_med']:8.3f} ms  "
                           f"ratio {rec['ratio_med']:.3f} [{lo:.3f},{hi:.3f}] n={r}{pk}")
                except Exception as exc:
                    rec = {"metric": metric, "shape": list(shape), "mode": mode,
                           "error": f"{type(exc).__name__}: {exc}"[:300]}
                    msg = rec["error"]
                if sink:
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                print(f"{metric:12s} {a.device:4s} {'x'.join(map(str, shape)):14s} {mode:3s} {msg}",
                      flush=True)
            del x, y
            if a.device == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
