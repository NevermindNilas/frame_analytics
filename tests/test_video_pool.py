"""The thread pool of the fa_video_cpu kernels: it follows torch.set_num_threads
and survives fork()."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_analytics as fa
from frame_analytics import _video_native as vn

lib = vn.load_cpu()
pytestmark = pytest.mark.skipif(lib is None, reason="no native kernels")


def _clip(n=3, h=240, w=320):
    g = torch.Generator().manual_seed(0)
    x = torch.randint(40, 200, (n, 1, h, w), generator=g, dtype=torch.uint8)
    return x, (x + torch.randint(0, 9, x.shape, generator=g)).to(torch.uint8), x // 32 * 4 + 100


# (ref, dist, banded) -> scores
SCORES = {"vmaf": lambda r, d, b: fa.vmaf(r, d, reduction="none").tolist(),
          "cambi": lambda r, d, b: fa.cambi(b, reduction="none").tolist(),
          "xpsnr": lambda r, d, b: fa.xpsnr(r, d)["xpsnr_y"].tolist()}


@pytest.mark.parametrize("metric", list(SCORES))
def test_follows_set_num_threads(metric):
    x = _clip()
    before = torch.get_num_threads()
    try:
        scores = []
        for n in (2, 1, 5, 3, 24, 1, 4):          # shrink, grow, past the cores
            torch.set_num_threads(n)
            scores.append(SCORES[metric](*x))
        assert all(s == scores[0] for s in scores)
    finally:
        torch.set_num_threads(before)


def test_resizing_under_load():
    x = _clip()
    want = {m: f(*x) for m, f in SCORES.items()}
    bad, stop = [], threading.Event()

    def score(m):
        while not stop.is_set():
            v = SCORES[m](*x)
            if v != want[m]:
                bad.append((m, v))

    ts = [threading.Thread(target=score, args=(m,), daemon=True) for m in SCORES]
    for t in ts:
        t.start()
    try:
        for i in range(200):
            lib.fav_cpu_set_num_threads(1 + i * 7 % 13)
    finally:
        stop.set()
        for t in ts:
            t.join(20)
        lib.fav_cpu_set_num_threads(torch.get_num_threads())
    assert not any(t.is_alive() for t in ts), "a job never finished"
    assert not bad


_FORK = """
import os, sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, sys.argv[1])
import torch
from test_video_pool import SCORES, _clip
torch.set_num_threads(4)
x = _clip()
want = [f(*x) for f in SCORES.values()]
pid = os.fork()
if pid == 0:
    os._exit(0 if [f(*x) for f in SCORES.values()] == want else 3)
sys.exit(os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]))
"""


@pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "darwin", reason="fork()")
def test_scores_in_a_forked_child():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.Popen([sys.executable, "-c", _FORK, str(Path(__file__).parent)], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    try:
        out, _ = p.communicate(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)                       # the child too
        pytest.fail("a forked child never finished")
    assert p.returncode == 0, out
