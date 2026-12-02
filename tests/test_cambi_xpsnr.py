"""CAMBI (libvmaf 3.2.0) and XPSNR (ffmpeg) -- agreement with the reference tools.

Three layers:

* stored reference numbers (printed by ``vmaf`` / ``ffmpeg`` for the synthetic
  clips of ``bench/refclips.py``), checked on every backend -- fast, no
  binaries needed;
* live comparisons against ``/usr/bin/vmaf`` and ``/usr/bin/ffmpeg``, skipped
  when the tools are missing (the full matrix is ``bench/validate_cambi_xpsnr.py``);
* contract tests: backends agree bit for bit, streaming equals one pass,
  options and errors.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import frame_analytics as fa  # noqa: E402
import refclips as rc  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
BACKENDS = [("cpu", "torch"), ("cpu", "auto")] + (
    [("cuda", "torch"), ("cuda", "auto")] if torch.cuda.is_available() else [])


def _luma(clip, device="cpu"):
    return torch.from_numpy(np.stack([f[0].astype(np.int32) for f in clip]))[:, None].to(device)


def _planes(clip, device="cpu"):
    return [torch.from_numpy(np.stack([f[p].astype(np.int32) for f in clip]))[:, None].to(device)
            for p in range(3)]


def _chroma(h, w):
    return "444" if (h % 2 or w % 2) else "420"


# --------------------------------------------------------------------------- #
# CAMBI: stored libvmaf 3.2.0 output (6 decimals, as vmaf prints it)
# --------------------------------------------------------------------------- #

# (kind, h, w, bit depth, options, expected per frame)
CAMBI_STORED = [
    ("dark_bands", 240, 320, 8, {}, [12.406585, 12.395949]),
    ("banded_ramp", 217, 333, 10, {}, [22.775524, 22.944674]),
    ("sky_fine", 480, 640, 10, {}, [4.206819, 4.216474]),
    ("radial_bands", 360, 640, 8, {"max_log_contrast": 3}, [30.790831, 30.852814]),
    ("radial_bands", 360, 640, 8, {"eotf": "pq"}, [0.048385, 0.008891]),
    ("dark_bands", 360, 640, 10, {"window_size": 127}, [16.591560, 16.594962]),
    ("texture", 480, 854, 8, {"enc_width": 640, "enc_height": 360}, [0.000225, 0.000094]),
]


@pytest.mark.parametrize("dev,backend", BACKENDS)
@pytest.mark.parametrize("kind,h,w,bd,opts,expected", CAMBI_STORED)
def test_cambi_stored(dev, backend, kind, h, w, bd, opts, expected):
    if backend == "torch" and dev == "cpu" and h * w > 300_000:
        pytest.skip("portable CPU path is slow at this size")
    clip = rc.make_clip(kind, h, w, bd, 2, chroma=_chroma(h, w), seed=3)
    got = fa.cambi(_luma(clip, dev), bit_depth=bd, reduction="none", backend=backend, **opts)
    assert ["%.6f" % v for v in got.tolist()] == ["%.6f" % v for v in expected]


@pytest.mark.parametrize("dev", DEVICES)
def test_cambi_full_reference_stored(dev):
    ref = rc.make_clip("smooth_ramp", 360, 640, 8, 2, seed=3)
    dist = rc.distort(ref, 8, 0.0, quant=3)
    got = fa.cambi_full_reference(_luma(ref, dev), _luma(dist, dev), bit_depth=8,
                                  reduction="none", return_components=True)
    # libvmaf 3.2.0, full_ref=true: cambi / cambi_source / cambi_full_reference
    assert ["%.6f" % v for v in got["cambi"].tolist()] == ["0.009534", "0.013080"]
    assert ["%.6f" % v for v in got["cambi_full_reference"].tolist()] == ["0.000000", "0.000000"]
    np.testing.assert_allclose(got["cambi_full_reference"].cpu().numpy(),
                               (got["cambi"] - got["cambi_source"]).clamp_min(0).cpu().numpy())


def test_cambi_backends_bit_identical():
    """Every backend returns the same float64 per-scale pools up to summation order."""
    clip = rc.make_clip("sky", 270, 480, 10, 2, seed=1)
    x = _luma(clip)
    ref = fa.cambi(x, bit_depth=10, reduction="none", backend="torch")
    for dev, backend in BACKENDS:
        got = fa.cambi(x.to(dev), bit_depth=10, reduction="none", backend=backend).cpu()
        torch.testing.assert_close(got, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("dev", DEVICES)
def test_cambi_input_dtypes(dev):
    clip = rc.make_clip("radial_bands", 240, 320, 8, 1, seed=2)
    y8 = torch.from_numpy(clip[0][0])[None, None].to(dev)
    a = fa.cambi(y8, reduction="none")
    b = fa.cambi(y8.to(torch.int16), bit_depth=8, reduction="none")
    c = fa.cambi(y8.to(torch.int32), bit_depth=8, reduction="none")
    d = fa.cambi(y8.float() / 255.0, bit_depth=8, reduction="none")
    for t in (b, c, d):
        torch.testing.assert_close(t, a, rtol=0, atol=0)
    # 10-bit container holding 8-bit data << 2 is the same picture at 10 bits
    e = fa.cambi(y8.to(torch.int32) << 2, bit_depth=10, enc_bitdepth=8, reduction="none")
    torch.testing.assert_close(e, a, rtol=0, atol=0)


def test_cambi_errors():
    x = torch.randint(0, 255, (1, 1, 240, 320), dtype=torch.uint8)
    with pytest.raises(ValueError, match="C must be 1"):
        fa.cambi(x.expand(1, 3, 240, 320))
    with pytest.raises(ValueError, match="bit_depth"):
        fa.cambi(x.to(torch.int16))
    with pytest.raises(ValueError, match="outside"):
        fa.cambi(x.to(torch.int16) * 8, bit_depth=10)
    with pytest.raises(ValueError, match="216"):
        fa.cambi(x[..., :100, :100])
    with pytest.raises(ValueError, match="eotf"):
        fa.cambi(x, eotf="hlg")


def test_cambi_module():
    clip = rc.make_clip("dark_bands", 240, 320, 8, 2, seed=3)
    m = fa.CAMBI(bit_depth=8, reduction="none")
    np.testing.assert_allclose(m(_luma(clip)).numpy(), [12.406585, 12.395949], atol=5e-7)
    assert float(m(_luma(clip), _luma(clip)).max()) == 0.0


# --------------------------------------------------------------------------- #
# XPSNR: stored ffmpeg output
# --------------------------------------------------------------------------- #

# (kind, h, w, bit depth, chroma, fps, frames, noise, quant,
#  {plane: per-frame values as ffmpeg's stats file prints them (%.4f)},
#  {plane: sequence averages})
XPSNR_STORED = [
    ("texture", 240, 320, 8, "420", 25, 4, 3.0, 0,
     {"y": ["40.9427", "27.6037", "27.5146", "27.4918"],
      "u": ["40.9514", "27.5295", "27.5396", "27.4353"],
      "v": ["40.9711", "27.4207", "27.4494", "27.3877"]},
     {"y": "29.4378", "u": "29.4055", "v": "29.3301"}),
    # 4:2:2, 10-bit, 60 fps (second temporal difference), banding quantiser
    ("radial_bands", 360, 640, 10, "422", 60, 4, 1.5, 4,
     {"y": ["51.1720", "51.1626", "36.6005", "36.6077"],
      "u": ["51.5463", "51.5195", "36.9716", "36.9706"],
      "v": ["51.5230", "51.5399", "36.9660", "36.9489"]},
     {"y": "41.1357", "u": "41.5025", "v": "41.4907"}),
    # above 2048x1152: the 2x-downsampling high-pass
    ("noise", 1440, 2560, 8, "420", 30, 3, 6.0, 0,
     {"y": ["41.2680", "37.9142", "37.9065"],
      "u": ["41.2760", "37.9045", "37.9053"],
      "v": ["41.2747", "37.9128", "37.8944"]},
     {"y": "38.8921", "u": "38.8900", "v": "38.8887"}),
    # small 12-bit 4:4:4 frame (in-line min-smoothing of the weights)
    ("texture", 120, 176, 12, "444", 24, 3, 8.0, 0,
     {"y": ["55.2831", "41.5674", "41.7584"],
      "u": ["55.3366", "41.5722", "41.5587"],
      "v": ["55.2096", "41.6035", "41.5452"]},
     {"y": "44.3231", "u": "44.2403", "v": "44.2364"}),
]


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("case", XPSNR_STORED, ids=lambda c: f"{c[0]}-{c[2]}x{c[1]}-{c[3]}b")
def test_xpsnr_stored(dev, case):
    kind, h, w, bd, chroma, fps, n, noise, quant, per, avg = case
    ref = rc.make_clip(kind, h, w, bd, n, chroma=chroma, seed=5)
    dist = rc.distort(ref, bd, noise, seed=9, quant=quant)
    got = fa.xpsnr(_planes(ref, dev), _planes(dist, dev), bit_depth=bd, fps=fps,
                   return_pooled=True)
    for c, vals in per.items():
        assert ["%.4f" % v for v in got[f"xpsnr_{c}"].tolist()] == vals
    for c, v in avg.items():
        assert "%.4f" % float(got[f"xpsnr_{c}_avg"]) == v


@pytest.mark.parametrize("dev", DEVICES)
def test_xpsnr_streaming_matches_one_pass(dev):
    ref = rc.make_clip("texture", 240, 320, 8, 6, seed=5)
    dist = rc.distort(ref, 8, 3.0, seed=9)
    R, D = _planes(ref, dev), _planes(dist, dev)
    for fps in (25, 60):
        whole = fa.xpsnr(R, D, bit_depth=8, fps=fps, return_pooled=True)
        m = fa.XPSNR(bit_depth=8, fps=fps)
        parts = [m([p[a:b] for p in R], [p[a:b] for p in D]) for a, b in ((0, 1), (1, 4), (4, 6))]
        for c in "yuv":
            cat = torch.cat([p[f"xpsnr_{c}"] for p in parts])
            torch.testing.assert_close(cat, whole[f"xpsnr_{c}"], rtol=0, atol=0)
            assert m.pooled()[f"xpsnr_{c}"] == float(whole[f"xpsnr_{c}_avg"])


def test_xpsnr_identity_and_spatial_only():
    ref = rc.make_clip("texture", 240, 320, 8, 2, seed=5)
    R = _planes(ref)
    out = fa.xpsnr(R, R, bit_depth=8)
    assert all(math.isinf(v) for v in out["xpsnr_y"].tolist())
    dist = rc.distort(ref, 8, 3.0, seed=9)
    sp = fa.xpsnr(R[:1], _planes(dist)[:1], bit_depth=8, temporal=False)
    assert set(sp) == {"xpsnr_y"} and torch.isfinite(sp["xpsnr_y"]).all()


def test_xpsnr_444_tensor_equals_plane_list():
    ref = rc.make_clip("texture", 240, 320, 8, 3, chroma="444", seed=5)
    dist = rc.distort(ref, 8, 3.0, seed=9)
    a = fa.xpsnr(torch.cat(_planes(ref), 1), torch.cat(_planes(dist), 1), bit_depth=8)
    b = fa.xpsnr(_planes(ref), _planes(dist), bit_depth=8)
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=0, atol=0)


def test_xpsnr_errors():
    x = torch.zeros(1, 1, 64, 64, dtype=torch.int16)
    with pytest.raises(ValueError, match="bit_depth"):
        fa.xpsnr(x, x)
    with pytest.raises(ValueError, match="outside"):
        fa.xpsnr(x + 300, x, bit_depth=8)
    with pytest.raises(ValueError, match="shape"):
        fa.xpsnr(x, x[..., :32], bit_depth=8)


# --------------------------------------------------------------------------- #
# live comparisons (skipped without the binaries)
# --------------------------------------------------------------------------- #

@pytest.mark.skipif(not rc.have_vmaf(), reason="vmaf CLI not installed")
@pytest.mark.parametrize("dev", DEVICES)
def test_cambi_vs_libvmaf_live(dev, tmp_path):
    for kind, h, w, bd in (("sky", 360, 640, 8), ("banded_ramp", 217, 333, 10)):
        clip = rc.make_clip(kind, h, w, bd, 2, chroma=_chroma(h, w), seed=11)
        p = tmp_path / "c.y4m"
        rc.write_y4m(p, clip, bd, _chroma(h, w))
        want = rc.run_vmaf_cambi(p, p, tmp_path)["cambi"]
        got = fa.cambi(_luma(clip, dev), bit_depth=bd, reduction="none")
        assert ["%.6f" % v for v in got.tolist()] == ["%.6f" % v for v in want]


@pytest.mark.skipif(not rc.have_ffmpeg(), reason="ffmpeg not installed")
@pytest.mark.parametrize("dev", DEVICES)
def test_xpsnr_vs_ffmpeg_live(dev, tmp_path):
    for h, w, bd, fps in ((240, 320, 10, 25), (720, 1280, 8, 60)):
        ref = rc.make_clip("texture", h, w, bd, 3, seed=13)
        dist = rc.distort(ref, bd, 2.0, seed=14)
        pr, pd = tmp_path / "r.y4m", tmp_path / "d.y4m"
        rc.write_y4m(pr, ref, bd, fps=(fps, 1))
        rc.write_y4m(pd, dist, bd, fps=(fps, 1))
        per, meta, avg = rc.run_ffmpeg_xpsnr(pr, pd, tmp_path)
        got = fa.xpsnr(_planes(ref, dev), _planes(dist, dev), bit_depth=bd, fps=fps,
                       return_pooled=True)
        for c in "yuv":
            assert ["%f" % np.float32(v) for v in got[f"xpsnr_{c}"].tolist()] == \
                ["%f" % v for v in meta[c]]
            assert "%.4f" % float(got[f"xpsnr_{c}_avg"]) == "%.4f" % avg[c]


# --------------------------------------------------------------------------- #
# VapourSynth (ids 28 / 29)
# --------------------------------------------------------------------------- #

def test_vapoursynth_cambi_xpsnr():
    vs = pytest.importorskip("vapoursynth")
    fa_vs = pytest.importorskip("frame_analytics.vapoursynth")
    core = vs.core
    assert fa_vs.available_features()["cambi"] == 28
    assert fa_vs.available_features()["xpsnr"] == 29
    h, w, n = 240, 320, 4
    ref = rc.make_clip("texture", h, w, 10, n, seed=5)
    dist = rc.distort(ref, 10, 3.0, seed=9)

    def to_clip(c):
        base = core.std.BlankClip(width=w, height=h, format=vs.YUV420P10, length=n,
                                  fpsnum=60, fpsden=1)

        def fill(n, f):
            out = f.copy()
            for p in range(3):
                np.asarray(out[p])[...] = c[n][p]
            return out
        return core.std.ModifyFrame(base, base, fill)

    R, D = to_clip(ref), to_clip(dist)
    scored = fa_vs.Metric(R, D, [28, 29, "psnr"], accelerator="cpu",
                          options={"cambi": {"full_ref": True}})
    props = [dict(f.props) for f in scored.frames()]
    want_x = fa.xpsnr(_planes(ref), _planes(dist), bit_depth=10, fps=60)
    want_c = fa.cambi_full_reference(_luma(ref), _luma(dist), bit_depth=10, reduction="none",
                                     return_components=True)
    for k in range(n):
        for c in "yuv":
            assert props[k][f"xpsnr_{c}"] == float(want_x[f"xpsnr_{c}"][k])
        for name in ("cambi", "cambi_source", "cambi_full_reference"):
            assert props[k][name] == float(want_c[name][k])
        assert "psnr_y" in props[k]


def test_vapoursynth_vmaf_with_video_features():
    """VMAF (27) requested together with CAMBI/XPSNR still sees its neighbours."""
    vs = pytest.importorskip("vapoursynth")
    fa_vs = pytest.importorskip("frame_analytics.vapoursynth")
    core = vs.core
    h, w, n = 240, 320, 4
    ref = rc.make_clip("texture", h, w, 10, n, seed=5)
    dist = rc.distort(ref, 10, 3.0, seed=9)

    def to_clip(c):
        base = core.std.BlankClip(width=w, height=h, format=vs.YUV420P10, length=n,
                                  fpsnum=60, fpsden=1)

        def fill(n, f):
            out = f.copy()
            for p in range(3):
                np.asarray(out[p])[...] = c[n][p]
            return out
        return core.std.ModifyFrame(base, base, fill)

    R, D = to_clip(ref), to_clip(dist)
    alone = [dict(f.props) for f in fa_vs.Metric(R, D, ["vmaf"], accelerator="cpu").frames()]
    mixed = [dict(f.props) for f in
             fa_vs.Metric(R, D, ["vmaf", "xpsnr", "cambi"], accelerator="cpu").frames()]
    for a, b in zip(alone, mixed):
        for k in ("vmaf", "adm2", "motion2", "vif_scale0"):
            assert a[k] == b[k]
        assert "xpsnr_y" in b and "cambi" in b
    assert any(p["motion2"] > 0 for p in mixed[1:])


def test_xpsnr_stream_does_not_alias_a_reused_int32_buffer():
    g = torch.Generator().manual_seed(11)
    ref = torch.randint(0, 1024, (4, 1, 48, 64), generator=g, dtype=torch.int32)
    dist = (ref + torch.randint(-8, 9, ref.shape, generator=g)).clamp(0, 1023)
    want = fa.xpsnr(ref, dist, bit_depth=10, fps=50)["xpsnr_y"]
    m = fa.XPSNR(bit_depth=10, fps=50)
    rb, db = torch.empty_like(ref[:1]), torch.empty_like(dist[:1])
    got = []
    for i in range(4):
        rb.copy_(ref[i:i + 1]); db.copy_(dist[i:i + 1])      # one reused decode buffer
        got.append(m(rb, db)["xpsnr_y"])
    assert torch.equal(torch.cat(got), want)


def test_long_clips_are_chunked_with_identical_results(monkeypatch):
    xmod = sys.modules["frame_analytics.xpsnr"]
    cmod = sys.modules["frame_analytics.cambi"]
    g = torch.Generator().manual_seed(12)
    ref = torch.randint(0, 256, (5, 1, 240, 320), generator=g, dtype=torch.uint8)
    dist = (ref.int() + torch.randint(-3, 4, ref.shape, generator=g)).clamp(0, 255).byte()
    x1 = fa.xpsnr(ref, dist, fps=60, return_pooled=True)
    c1 = fa.cambi(dist, reduction="none")
    monkeypatch.setattr(xmod, "_CHUNK_PIXELS", 2 * 240 * 320)
    monkeypatch.setattr(cmod, "_CHUNK_PIXELS", 2 * 240 * 320)
    x2 = fa.xpsnr(ref, dist, fps=60, return_pooled=True)
    assert x1.keys() == x2.keys()
    for k in x1:
        assert torch.equal(torch.as_tensor(x1[k]), torch.as_tensor(x2[k])), k
    assert torch.equal(c1, fa.cambi(dist, reduction="none"))
