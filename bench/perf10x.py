"""One harness for every metric: latency, peak memory and first-call cost.

Each arm (a source tree) runs in its own process, so two versions of the
package never share a compiled kernel, an allocator or a cache; with ``--ref``
the driver times the two warm processes *alternately*, call by call, so drift hits both. Peak memory is what one call needs above its inputs: CUDA
``max_memory_allocated`` on the device; on the host, ``VmHWM`` growth over a
heap trimmed of freed blocks. "kept" is the host memory the process holds on to
after the calls and did not hold before the first: scratch the kernels keep
between calls, the libraries' own pages, and torch.compile where it is used.

    python bench/perf10x.py --device cuda --metrics nlpd,vifp
    python bench/perf10x.py --ref ../frame_analytics-0.10 --device cpu --metrics all

Wrap CUDA runs in the shared GPU lock and CPU timings in the CPU bench lock.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]

# name -> (function, kwargs, kind); kind: rgb = image pair, y = luma clip
IMAGE = {
    "mse": ("mse", {}), "psnr": ("psnr", {}), "l1": ("l1", {}),
    "charbonnier": ("charbonnier", {}), "huber": ("huber", {}),
    "ssim": ("ssim", {}), "ms_ssim": ("ms_ssim", {}),
    "gmsd": ("gmsd", {}), "gms": ("gms", {}),
    "ms_gmsd": ("ms_gmsd", {}), "vifp": ("vifp", {}), "iw_ssim": ("iw_ssim", {}),
    "dss": ("dss", {}), "nlpd": ("nlpd", {}), "fsim": ("fsim", {}),
    "fsimc": ("fsimc", {}), "srsim": ("srsim", {}), "srsimc": ("srsimc", {}),
    "vsi": ("vsi", {}), "mdsi": ("mdsi", {}), "haarpsi": ("haarpsi", {}),
    "adm_like": ("adm_like", {}), "psnr_hvs": ("psnr_hvs", {}),
    "psnr_hvs_m": ("psnr_hvs_m", {}), "ciede2000": ("ciede2000", {}),
    "scielab": ("scielab", {}), "flip": ("flip", {}), "lpips": ("lpips", {}),
    "ssimulacra2": ("ssimulacra2", {}), "butteraugli": ("butteraugli", {}),
    "cvvdp": ("cvvdp", {}),
}
VIDEO = {
    "cvvdp_clip": ("cvvdp", {"fps": 24}), "vmaf": ("vmaf", {}),
    "cambi": ("cambi", {}), "xpsnr": ("xpsnr", {"fps": 24}),
}
NO_RANGE = {"mse", "l1", "charbonnier", "huber"}   # take raw values
NO_BWD = {"vmaf", "cambi", "xpsnr", "cvvdp_clip"}


def _hwm_kib(field="VmHWM"):
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def _trim():
    """Give freed heap blocks back, so that reusing them counts as growth."""
    try:
        import ctypes
        ctypes.CDLL(None).malloc_trim(0)
    except (OSError, AttributeError):     # not glibc
        pass


def worker(argv):
    tree, metric, device, shape, dtype, mode, threads = argv
    sys.path.insert(0, tree)
    import torch
    torch.set_num_threads(int(threads))
    import frame_analytics as fa
    assert Path(fa.__file__).resolve().parents[1] == Path(tree).resolve(), fa.__file__
    n, c, h, w = (int(v) for v in shape.split("x"))
    name, kw = (IMAGE.get(metric) or VIDEO[metric])
    if metric in ("vmaf", "cambi", "xpsnr"):
        c = 1
    g = torch.Generator().manual_seed(20261226)
    yy = torch.linspace(0, 1, h).view(1, 1, h, 1)
    xx = torch.linspace(0, 1, w).view(1, 1, 1, w)
    ph = torch.arange(n * c, dtype=torch.float32).view(n, c, 1, 1)
    x = 0.5 + 0.3 * torch.sin(12 * xx + 5 * yy + ph)
    x = (x + 0.15 * torch.rand((n, c, h, w), generator=g)).clamp_(0, 1)
    y = (x + 0.05 * torch.randn((n, c, h, w), generator=g)).clamp_(0, 1)
    kw = dict(kw)
    if dtype == "u8":
        x, y = (x * 255).round().byte(), (y * 255).round().byte()
        if metric in IMAGE and metric not in NO_RANGE:
            kw["data_range"] = 255.0
    elif metric in IMAGE and metric not in NO_RANGE:
        kw["data_range"] = 1.0
    x, y = x.to(device), y.to(device)
    fn = getattr(fa, name)
    cuda = device.startswith("cuda")

    args = (x,) if metric == "cambi" else (x, y)

    def call():
        if mode == "fwd":
            with torch.no_grad():
                return fn(*args, **kw)
        yg = y.detach().requires_grad_(True)
        out = fn(x, yg, **kw)
        out.sum().backward()
        return out

    def first(v):
        while isinstance(v, (tuple, list)):
            v = v[0]
        if isinstance(v, dict):
            v = next(iter(v.values()))
        return float(v.reshape(-1)[0]) if hasattr(v, "reshape") else float(v)

    sync = torch.cuda.synchronize if cuda else (lambda: None)
    _trim()
    rss0 = _hwm_kib("VmRSS")
    t0 = time.perf_counter()
    val = first(call())
    sync()
    cold = time.perf_counter() - t0
    hwm = (_hwm_kib() - rss0) / 1024
    for _ in range(3):
        call()
    sync()
    _trim()
    kept = (_hwm_kib("VmRSS") - rss0) / 1024
    print(json.dumps({"cold_s": cold, "value": val, "rss_mib": hwm, "kept_mib": kept}),
          flush=True)
    for line in sys.stdin:
        cmd = line.strip()
        if cmd == "t":
            # a burst, not one call: between pings the GPU clocks down and the
            # CPU pool parks, which is not how anybody runs a metric
            call()
            sync()
            ts, end = [], time.perf_counter() + 0.04
            while not ts or time.perf_counter() < end:
                t0 = time.perf_counter_ns()
                call()
                sync()
                ts.append((time.perf_counter_ns() - t0) / 1e6)
            print(statistics.median(ts), flush=True)
        elif cmd == "m":
            if cuda:
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                r = call()
                sync()
                print((torch.cuda.max_memory_allocated() - base) / 2**20, flush=True)
                del r
            else:
                # growth of a warm process: reset the high-water mark first
                _trim()
                with open("/proc/self/clear_refs", "w") as f:
                    f.write("5")
                r0 = _hwm_kib("VmRSS")
                r = call()
                print((_hwm_kib() - r0) / 1024, flush=True)
                del r
        elif cmd == "q":
            break


class Arm:
    def __init__(self, tree, *cfg, ref=False):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(tree)
        # one library cache per tree: in a shared one each arm rebuilds the
        # other's libraries on every run
        own = env.get("FA_BUILD_DIR") or str(Path.home() / ".cache/frame_analytics_bench/build")
        env["FA_BUILD_DIR"] = (env.get("FA_REF_BUILD_DIR") or own + "-ref") if ref else own
        self.p = subprocess.Popen(
            [sys.executable, str(HERE), "--worker", str(tree), *map(str, cfg)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=env)
        self.info = self._read()

    def _read(self):
        line = self.p.stdout.readline()
        if not line:
            err = self.p.stderr.read()
            raise RuntimeError(err.strip().splitlines()[-1][:300] if err.strip() else "worker died")
        return json.loads(line)

    def ask(self, cmd):
        self.p.stdin.write(cmd + "\n")
        self.p.stdin.flush()
        return self._read()

    def close(self):
        try:
            self.p.stdin.write("q\n")
            self.p.stdin.flush()
        except Exception:
            pass
        self.p.wait(timeout=60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", default=str(ROOT))
    ap.add_argument("--ref", default=None, help="pristine tree to A/B against")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--metrics", default="all")
    ap.add_argument("--shapes", default="1x3x1080x1920")
    ap.add_argument("--dtype", default="u8", help="u8 or f32 (comma list)")
    ap.add_argument("--modes", default="fwd")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--reps", type=int, default=25, help="max bursts per arm")
    ap.add_argument("--budget", type=float, default=2.0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = list(IMAGE) + list(VIDEO) if a.metrics == "all" else a.metrics.split(",")
    sink = open(a.out, "a") if a.out else None
    trees = {"new": Path(a.tree).expanduser().resolve()}
    if a.ref:
        trees["ref"] = Path(a.ref).expanduser().resolve()
    for m in names:
        for shape in a.shapes.split(","):
            for dt in a.dtype.split(","):
                for mode in a.modes.split(","):
                    if mode == "bwd" and (m in NO_BWD or dt == "u8"):
                        continue
                    rec = {"metric": m, "device": a.device, "shape": shape,
                           "dtype": dt, "mode": mode}
                    arms = {}
                    try:
                        for k, tr in trees.items():
                            arms[k] = Arm(tr, m, a.device, shape, dt, mode, a.threads,
                                          ref=k == "ref")
                        ts = {k: [] for k in arms}
                        t0 = time.perf_counter()
                        i = 0
                        while i < 5 or (i < a.reps and time.perf_counter() - t0 < a.budget):
                            for k in (list(arms) if i % 2 else list(arms)[::-1]):
                                ts[k].append(arms[k].ask("t"))
                            i += 1
                        for k, arm in arms.items():
                            rec[k] = {"med_ms": statistics.median(ts[k]), "min_ms": min(ts[k]),
                                      "n": i, "peak_mib": arm.ask("m"), **arm.info}
                        msg = "  ".join(
                            f"{k}: {v['med_ms']:9.3f} ms (min {v['min_ms']:9.3f}) "
                            f"{v['peak_mib']:8.1f} MiB (kept {v['kept_mib']:6.1f}) cold {v['cold_s']:6.1f}s"
                            for k, v in rec.items() if isinstance(v, dict))
                        if "ref" in rec:
                            # on a busy machine the medians drift apart; quote
                            # a ratio only where the two agree
                            msg += (f"  speedup {rec['ref']['med_ms'] / rec['new']['med_ms']:.2f}x"
                                    f" (min {rec['ref']['min_ms'] / rec['new']['min_ms']:.2f}x)"
                                    f"  dval {rec['new']['value'] - rec['ref']['value']:+.1e}")
                    except Exception as exc:
                        rec["error"] = str(exc)
                        msg = "ERROR " + str(exc)
                    finally:
                        for arm in arms.values():
                            try:
                                arm.close()
                            except Exception:
                                arm.p.kill()
                    if sink:
                        sink.write(json.dumps(rec) + "\n")
                        sink.flush()
                    print(f"{m:12s} {a.device:4s} {shape:14s} {dt:3s} {mode:3s} {msg}", flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        worker(sys.argv[2:])
    else:
        main()
