"""VMAF kernels against the portable path and against each other: the same bits."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_analytics as fa
from frame_analytics import _video_native as vn

vm = sys.modules["frame_analytics.vmaf"]
CUDA = torch.cuda.is_available() and vn.load_cuda() is not None
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])
pytestmark = pytest.mark.skipif(vn.load_cpu() is None, reason="no native kernels")
needs_cuda = pytest.mark.skipif(not CUDA, reason="no CUDA kernels")
U16 = getattr(torch, "uint16", None)


def clip(kind, n, h, w, bd=8, seed=0):
    """(ref, dist) int32 code values, (N, 1, H, W)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    f = np.arange(n)[:, None, None]
    if kind == "noise":
        x = rng.random((n, h, w))
        y = x + 0.1 * rng.standard_normal((n, h, w))
    elif kind == "flat":         # every statistic at its threshold
        x = np.full((n, h, w), 0.5)
        y = x + (xx > w / 2) / 255.0
    elif kind == "extremes":     # black and white blocks, inverted here and there
        x = (((xx // 7 + yy // 5 + f) % 2) > 0).astype(float)
        y = np.where((xx + f) % 23 < 3, 1 - x, x)
    else:                        # texture that moves, blurred and with noise
        x = 0.5 + 0.2 * np.sin(xx / 5.0 + 0.7 * f) + 0.2 * np.cos(yy / 7.0 + xx / 31.0)
        y = 0.5 + 0.8 * (x - 0.5) + 0.02 * rng.standard_normal((n, h, w))
        x = x + 0.04 * rng.standard_normal((n, h, w))
    mx = (1 << bd) - 1
    return tuple(torch.from_numpy(np.round(np.clip(v, 0, 1) * mx).astype(np.int32))[:, None]
                 for v in (np.broadcast_to(x, (n, h, w)), y))


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        x, y = a[k].cpu(), b[k].cpu()
        assert x.dtype == y.dtype == torch.float64
        assert torch.equal(torch.nan_to_num(x, -1.0), torch.nan_to_num(y, -1.0)), (k, x, y)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kind,n,h,w", [("texture", 2, 32, 32), ("texture", 3, 67, 129),
                                        ("noise", 1, 35, 200), ("extremes", 2, 98, 33),
                                        ("flat", 2, 40, 64)])
def test_matches_portable_path(dev, kind, n, h, w, monkeypatch):
    # torch has no rcpss, so both divide
    monkeypatch.setattr(vm, "_USE_RCP", False)
    r, d = (t.to(torch.uint8).to(dev) for t in clip(kind, n, h, w))
    got = {e: fa.vmaf_features(r, d, exact=e) for e in (True, False)}
    monkeypatch.setattr(vm, "_native_acc", lambda *a, **k: None)
    same(got[True], fa.vmaf_features(r, d))
    for k, v in fa.vmaf_features(r, d, exact=False).items():   # sums in another order
        torch.testing.assert_close(got[False][k], v, rtol=1e-6, atol=1e-6, equal_nan=True)


@needs_cuda
@pytest.mark.parametrize("kind", ["texture", "noise", "extremes", "flat"])
def test_devices_agree(kind):
    r, d = (t.to(torch.uint8) for t in clip(kind, 3, 149, 210, seed=3))
    for e in (True, False):
        same(fa.vmaf_features(r, d, exact=e), fa.vmaf_features(r.cuda(), d.cuda(), exact=e))


@needs_cuda
def test_computed_reciprocal_is_the_table(monkeypatch):
    from frame_analytics import _video_cuda as vc
    dev = torch.device("cuda", torch.cuda.current_device())
    tab, bits = vc._rcp_table(dev)
    if bits != 64:
        pytest.skip("not an Intel table")
    r, d = (t.to(torch.uint8).to(dev) for t in clip("noise", 4, 300, 400, seed=5))
    a = fa.vmaf_features(r, d)
    monkeypatch.setitem(vc._RCP_DEV, str(dev), (tab, 11))
    same(a, fa.vmaf_features(r, d))


@pytest.mark.parametrize("dev", DEVICES)
def test_bit_depths_and_dtypes_agree(dev):
    for bd in (8, 10, 12, 16):
        r, d = clip("texture", 2, 53, 77, bd, bd)
        want = fa.vmaf_features(r, d, bit_depth=bd)
        kinds = [torch.int32] + ([torch.int16] if bd < 16 else [U16] if U16 else [])
        kinds += [torch.uint8] if bd == 8 else []
        for t in kinds:
            a, b = (torch.from_numpy(v.numpy().astype(str(t).split(".")[1])).to(dev)
                    for v in (r, d))
            same(fa.vmaf_features(a, b, bit_depth=bd), want)
    r, d = clip("texture", 2, 53, 77)
    same(fa.vmaf_features(*((t.to(torch.float32) / 255).to(dev) for t in (r, d))),
         fa.vmaf_features(*(t.to(torch.uint8).to(dev) for t in (r, d))))


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_equals_single(dev):
    """One frame and many take different routes on the GPU: a single frame's rows are cut into
    pieces, a big batch's are not."""
    r, d = (t.to(torch.uint8).to(dev) for t in clip("texture", 1, 70, 700, seed=9))
    n = 120 if dev == "cuda" else 9
    one = fa.vmaf(r, d, pairs=True, reduction="none", return_features=True)[1]
    many = fa.vmaf(r.expand(n, -1, -1, -1), d.expand(n, -1, -1, -1), pairs=True,
                   reduction="none", return_features=True)[1]
    same({k: v.expand(n) for k, v in one.items()}, many)


@pytest.mark.parametrize("dev", DEVICES)
def test_stream_and_chunks_equal_the_clip(dev, monkeypatch):
    r, d = (t.to(torch.uint8).to(dev) for t in clip("texture", 6, 48, 130, seed=2))
    whole = fa.vmaf_features(r, d)
    score = fa.vmaf(r, d, reduction="none")
    m = fa.VMAF(reduction="none")
    for i in range(6):
        m.update(r[i:i + 1], d[i:i + 1])
    m.flush()
    torch.testing.assert_close(m.compute(), score, rtol=0, atol=1e-10)
    assert float(fa.vmaf(r, d)) == pytest.approx(float(score.mean()), abs=1e-10)
    monkeypatch.setattr(vm, "_CHUNK_PIXELS", 2 * 48 * 130)
    same(fa.vmaf_features(r, d), whole)
    # planes with a row stride, and a view that has to be copied
    pad = torch.zeros(6, 1, 48, 160, dtype=torch.uint8, device=dev)
    a, b = pad.clone(), pad.clone()
    a[..., 3:133], b[..., 3:133] = r, d
    same(fa.vmaf_features(a[..., 3:133], b[..., 3:133]), whole)
    same(fa.vmaf_features(r.flip(-1).flip(-1), d.mT.contiguous().mT), whole)


@pytest.mark.parametrize("dev", DEVICES)
def test_identical_frames(dev):
    r, _ = clip("texture", 2, 64, 90)
    r = r.to(torch.uint8).to(dev)
    f = fa.vmaf_features(r, r)
    assert (f["adm2"] - 1).abs().max() < 1e-6
    assert all((f[f"vif_scale{s}"] - 1).abs().max() < 1e-6 for s in range(4))
    assert f["motion"][0] == 0 and f["motion"][1] > 0


@pytest.mark.parametrize("dev", DEVICES)
def test_float_ranges(dev, monkeypatch):
    """Float samples are scaled by the kernels, to the bits torch would give."""
    r, d = (t.to(torch.float32) for t in clip("texture", 2, 45, 70, seed=8))
    cases = [((r / 255).to(dev), (d / 255).to(dev), {}),
             (r.to(dev), d.to(dev), dict(data_range=255)),
             ((r * 4).to(dev), (d * 4).to(dev), dict(bit_depth=10)),
             ((r / 9).to(dev), (d / 9).to(dev), dict(data_range=30.0)),
             ((r / 255).double().to(dev), (d / 255).to(dev), {})]
    got = [fa.vmaf_features(a, b, **kw) for a, b, kw in cases]
    same(got[1], got[2])
    keep = vm._scale_of
    # the same, converted before the call
    monkeypatch.setattr(vm, "_to_luma", lambda t, *, _f=vm._to_luma, **kw:
                        (lambda x: vm._units(x, keep(x)))(_f(t, **kw)))
    for g, (a, b, kw) in zip(got, cases):
        same(g, fa.vmaf_features(a, b, **kw))


def _sums(r, d):
    """The kernels' result, still on the device: no synchronisation yet."""
    return vm._accumulate(r, d, 8, parts=("vif", "adm", "motion"))


@needs_cuda
def test_order_on_the_callers_stream():
    """VIF runs beside ADM and motion on a stream of the library's own.  The caller sees one
    stream: samples that are still on their way, and buffers reused right after the call."""
    r, d = (t.to(torch.uint8).cuda() for t in clip("texture", 2, 540, 960, seed=6))
    want = {k: v.clone() for k, v in _sums(r, d).items()}
    for stream in (torch.cuda.default_stream(), torch.cuda.Stream(), torch.cuda.Stream()):
        with torch.cuda.stream(stream):
            a, b, m = torch.zeros_like(r), torch.zeros_like(d), torch.ones(2500, 2500).cuda()
            for _ in range(3):
                for _ in range(8):
                    m = m @ m * 4e-4
                a.copy_(r)
                b.copy_(d)
                got = _sums(a, b)
                a.zero_()
                b.zero_()
                got = {k: v.clone() for k, v in got.items()}
                torch.full((64 << 20,), 255, dtype=torch.uint8, device="cuda")
                for k in ("vif", "adm", "sad"):
                    assert torch.equal(got[k], want[k]), k


@needs_cuda
def test_graph_capture():
    r, d = (t.to(torch.uint8).cuda() for t in clip("texture", 2, 270, 480, seed=7))
    want = {k: v.clone() for k, v in _sums(d, r).items()}
    a, b = r.clone(), d.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = _sums(a, b)
    a.copy_(d)
    b.copy_(r)
    g.replay()
    for k in ("vif", "adm", "sad"):
        assert torch.equal(out[k], want[k]), k


def test_falls_back_without_the_library(monkeypatch):
    r, d = (t.to(torch.uint8) for t in clip("texture", 2, 40, 56))
    want = fa.vmaf(r, d)
    monkeypatch.setenv("FA_NATIVE", "0")
    monkeypatch.setattr(vn, "load_cpu", lambda: None)
    assert float(fa.vmaf(r, d)) == pytest.approx(float(want), abs=1e-4)


@pytest.mark.parametrize("dev", DEVICES)
def test_neighbours_of_mixed_dtypes(dev):
    """A float reference with integer distorted frames, one frame at a time."""
    r, d = (t.to(dev) for t in clip("texture", 3, 48, 70, seed=4))
    r = r.to(torch.float32)
    kw = dict(bit_depth=8)
    whole = fa.vmaf_features(r, d.to(torch.float32), **kw)
    for q in (d.to(torch.uint8), d.to(torch.float32)):
        f = vm._score_with_neighbours(r[1:2], q[1:2], r[:1], r[2:3], **kw)
        assert float(f["motion"]) == float(whole["motion"][1])
        assert float(f["motion2"]) == float(whole["motion2"][1])


@needs_cuda
@pytest.mark.parametrize("parts", [("adm", "motion", "vif"), ("adm",), ("motion",), ("vif",)])
def test_native_finish_is_the_portable_one(parts):
    rng = np.random.default_rng(5)
    n, h, w = 9, 133, 210
    raw = np.exp(rng.uniform(-12, 16, (n, 33)))
    raw[2, 8:32] = 0.0                      # ADM below its limit
    raw[4, 8:14] = np.nan
    raw[5, 32] = np.nan
    raw[6, :8] = 0.0
    want = np.zeros((11, n))
    if "adm" in parts:
        adm2, scales = vm._adm_finish(raw[:, 8:32].reshape(n, 4, 6), h, w)
        want[0], want[1:5] = adm2, scales.T
    if "motion" in parts:
        m = vm._sad_finish(raw[:, 32], h, w)
        m[0] = 0.0
        want[5], want[6] = m, vm._motion2(m)
    if "vif" in parts:
        want[7:] = vm._vif_finish(raw[:, :8].reshape(n, 4, 2)).T
    got = vn.vmaf_finish(torch.from_numpy(raw), n, h, w, [p in parts for p in vm._ROWS], True)
    np.testing.assert_array_equal(got.numpy(), want)


@needs_cuda
@pytest.mark.parametrize("name", fa.available_vmaf_models())
def test_native_svm(name):
    m = vm.load_vmaf_model(name)
    table = torch.rand((11, 40), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    feats = dict(zip(vm.VMAF_FEATURE_NAMES, table))
    for kw in ({}, dict(enable_transform=True), dict(disable_clip=True)):
        a, b = m._predict_table(table, torch.device("cuda"), **kw), m.predict(feats, **kw)
        torch.testing.assert_close(a, b, rtol=0, atol=1e-10)
    # what the CPU's frames get: the very same as from the dict
    assert torch.equal(m._predict_table(table, torch.device("cpu")), m.predict(feats))
