"""The CPU kernels' shared thread pool: it follows torch.set_num_threads and
survives fork()."""

import os
import subprocess
import sys
import threading

import pytest
import torch

import frame_analytics as fa
from frame_analytics import backend

ext = backend.load()
pytestmark = pytest.mark.skipif(ext is None, reason="no native CPU kernels")


def _pair(h=360, w=500):
    g = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, h, w, generator=g)
    return x, (x + 0.05 * torch.randn(x.shape, generator=g)).clamp(0, 1)


@pytest.mark.parametrize("metric", ["ssim", "ms_gmsd"])
def test_follows_set_num_threads(metric):
    x, y = _pair()
    fn = getattr(fa, metric)
    before = torch.get_num_threads()
    try:
        scores = []
        for n in (2, 1, 5, 3, 24, 1, 4):          # shrink, grow, past the cores
            torch.set_num_threads(n)
            scores.append(float(fn(x, y, data_range=1.0)))
            assert ext.cpu.fa_cpu_num_threads() == n
        assert max(scores) - min(scores) <= 1e-7
    finally:
        torch.set_num_threads(before)


def test_resizing_under_load():
    x, y = _pair(200, 300)
    before = torch.get_num_threads()
    want = {m: float(getattr(fa, m)(x, y, data_range=1.0)) for m in ("ssim", "ms_gmsd")}
    bad, stop = [], threading.Event()

    def score(metric):
        while not stop.is_set():
            v = float(getattr(fa, metric)(x, y, data_range=1.0))
            if abs(v - want[metric]) > 1e-7:
                bad.append((metric, v))

    ts = [threading.Thread(target=score, args=(m,), daemon=True) for m in list(want) * 2]
    for t in ts:
        t.start()
    try:
        for i in range(300):
            ext.cpu.fa_cpu_set_num_threads(1 + i * 7 % 13)
    finally:
        stop.set()
        for t in ts:
            t.join(20)
        ext.cpu.fa_cpu_set_num_threads(before)
    assert not any(t.is_alive() for t in ts), "a job never finished"
    assert not bad


_FORK = """
import os, signal, sys, threading, torch, warnings
warnings.simplefilter("ignore")
import frame_analytics as fa
torch.set_num_threads(4)
x = torch.rand(1, 3, 300, 400); y = (x + 0.02).clamp(0, 1)
f = [lambda: float(fa.ssim(x, y, data_range=1.0)), lambda: float(fa.ms_gmsd(x, y, data_range=1.0))]
want = [g() for g in f]
def forked(again):
    pid = os.fork()
    if pid:
        return os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    signal.alarm(20)
    ok = [g() for g in f] == want and not (again and forked(False))
    os._exit(0 if ok else 3)
bad = forked(True)
stop = threading.Event()
def score():
    while not stop.is_set():
        f[0]()
t = threading.Thread(target=score)
t.start()
for i in range(20):              # at any point of a job of another thread
    bad = bad or forked(i % 5 == 0)
stop.set()
t.join()
sys.exit(bad)
"""


@pytest.mark.skipif(not hasattr(os, "fork") or sys.platform == "darwin", reason="fork()")
def test_scores_in_a_forked_child():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(fa.__file__)),
                                           os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-c", _FORK], env=env, timeout=60,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert r.returncode == 0, r.stdout
