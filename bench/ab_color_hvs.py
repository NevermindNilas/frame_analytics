"""Paired, interleaved A/B timing with a bootstrap CI (color / HVS pass, 2026-12).

    python -m bench.ab_color_hvs --ref DIR --device cuda --metrics ciede2000,flip \
        --shapes 1x3x256x256,1x3x1080x1920 --modes fwd,bwd

``DIR`` holds pristine ``<module>.py`` files (``git show <rev>:frame_analytics/m.py``);
they load through :func:`bench.bench_perf_metrics.load_snapshot`, so the two arms
never share a compiled callable. Each sample times ``--calls`` back-to-back calls
of one arm (synchronised once on CUDA); arm order alternates per sample in a
seeded random order. Reported: per-arm median ms, the median of the per-sample
ratios new/ref and its 95% bootstrap CI (2000 resamples), and the extra peak
CUDA allocation of one call per arm.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
import warnings
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bench_perf_metrics import SPECS, make_inputs, resolve  # noqa: E402
from frame_analytics import functional  # noqa: E402

SPECS.setdefault("ciede2000_map", ("ciede2000", "ciede2000", {"return_map": True}))
SPECS.setdefault("mse_hvs_m", ("psnrhvs", "mse_hvs_m", {}))
SPECS.setdefault("flip_map", ("flip", "flip", {"return_map": True}))
SPECS.setdefault("scielab_none", ("scielab", "scielab", {"reduction": "none"}))


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def one_call(fn, x, y, mode):
    """``bench_perf_metrics.one_call``, but maps/vectors backpropagate their sum."""
    if mode == "fwd":
        with torch.no_grad():
            return fn(x, y)
    yg = y.detach().requires_grad_(True)
    out = fn(x, yg)
    out.sum().backward()
    return out


def peak_mem(fn, x, y, mode, device):
    if device != "cuda":
        return None
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    one_call(fn, x, y, mode)
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


def ab(arms, x, y, mode, device, samples, calls, warmup, rng):
    for fn in arms.values():
        for _ in range(warmup):
            one_call(fn, x, y, mode)
    _sync(device)
    t = {k: [] for k in arms}
    for _ in range(samples):
        order = list(arms)
        rng.shuffle(order)
        for k in order:
            _sync(device)
            t0 = time.perf_counter_ns()
            for _ in range(calls):
                one_call(arms[k], x, y, mode)
            _sync(device)
            t[k].append((time.perf_counter_ns() - t0) / 1e6 / calls)
    ratios = [n / r for n, r in zip(t["new"], t["ref"])]
    boot = sorted(statistics.median(rng.choices(ratios, k=len(ratios)))
                  for _ in range(2000))
    return {
        "ref_ms": statistics.median(t["ref"]), "new_ms": statistics.median(t["new"]),
        "ratio": statistics.median(ratios), "ci": [boot[49], boot[1949]],
        "ref_peak_mib": peak_mem(arms["ref"], x, y, mode, device),
        "new_peak_mib": peak_mem(arms["new"], x, y, mode, device),
        "raw": t,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--shapes", default="1x3x256x256,1x3x1080x1920")
    ap.add_argument("--modes", default="fwd,bwd")
    ap.add_argument("--samples", type=int, default=15)
    ap.add_argument("--calls", type=int, default=0, help="0: auto (~20 ms per sample)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    warnings.simplefilter("ignore")
    torch.set_num_threads(a.threads)
    if a.no_compile:
        functional.set_compile_enabled(False)
    rng = random.Random(20261201)
    sink = open(a.out, "a") if a.out else None
    for metric in a.metrics.split(","):
        arms = {"new": resolve(metric), "ref": resolve(metric, Path(a.ref))}
        for s in a.shapes.split(","):
            shape = tuple(int(v) for v in s.split("x"))
            x, y = make_inputs(shape, a.device)
            for mode in a.modes.split(","):
                calls = a.calls
                if not calls:
                    for fn in arms.values():
                        for _ in range(a.warmup):
                            one_call(fn, x, y, mode)
                    _sync(a.device)
                    t0 = time.perf_counter()
                    one_call(arms["ref"], x, y, mode)
                    _sync(a.device)
                    calls = max(1, min(50, int(0.02 / max(time.perf_counter() - t0, 1e-6))))
                r = ab(arms, x, y, mode, a.device, a.samples, calls, a.warmup, rng)
                rec = {"metric": metric, "device": a.device, "shape": list(shape),
                       "mode": mode, "calls": calls, "threads": a.threads,
                       "compile": not a.no_compile, **r}
                if sink:
                    sink.write(json.dumps(rec) + "\n")
                    sink.flush()
                pm = ""
                if r["ref_peak_mib"] is not None:
                    pm = f"  peak {r['ref_peak_mib']:7.1f} -> {r['new_peak_mib']:7.1f} MiB"
                print(f"{metric:13s} {a.device:4s} {s:14s} {mode:3s} "
                      f"ref {r['ref_ms']:9.3f}  new {r['new_ms']:9.3f} ms  "
                      f"ratio {r['ratio']:.3f} [{r['ci'][0]:.3f}, {r['ci'][1]:.3f}]{pm}",
                      flush=True)
            del x, y
            if a.device == "cuda":
                torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    sys.exit(main())
