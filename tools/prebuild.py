"""Compile every native library into FA_BUILD_DIR, all of them at once.

    FA_BUILD_DIR=... python tools/prebuild.py

The package builds each library on first use, one after another; this is the
same build, run concurrently, for development and benchmarking.
"""

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = {
    "core": "from frame_analytics import _cabi as c; c._build_cached('{0}', "
            "[c._CSRC/'fa_cpu.cpp', c._CSRC/'fa_abi.h'], "
            "lambda o, d: c.cpu_compile_command(c._CSRC/'fa_cpu.cpp', o, {1}, d))",
    "cuda": "from frame_analytics import _cabi as c; c._build_cached('fa_cuda', "
            "[c._CSRC/'fa_cuda.cu', c._CSRC/'fa_abi.h'], "
            "lambda o, d: c.cuda_compile_command(c._CSRC/'fa_cuda.cu', o))",
    "iqa": "from frame_analytics import _cabi as c; c.iqa_library(cuda={0}, avx2={1})",
}
JOBS = {
    "fa_cpu": STEPS["core"].format("fa_cpu", False),
    "fa_cpu_avx2": STEPS["core"].format("fa_cpu_avx2", True),
    "fa_cuda": STEPS["cuda"],
    "fa_iqa_cpu": STEPS["iqa"].format(False, False),
    "fa_iqa_cpu_avx2": STEPS["iqa"].format(False, True),
    "fa_iqa_cuda": STEPS["iqa"].format(True, False),
}

if __name__ == "__main__":
    want = sys.argv[1:] or list(JOBS)
    t0 = time.time()
    procs = {k: subprocess.Popen([sys.executable, "-c", JOBS[k]], cwd=ROOT, text=True,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
             for k in want}
    bad = False
    for k, p in procs.items():
        out, _ = p.communicate()
        print(f"{'ok  ' if p.returncode == 0 else 'FAIL'} {k}")
        if p.returncode:
            bad = True
            print(out[-6000:])
    print(f"{time.time() - t0:.1f}s")
    sys.exit(bad)
