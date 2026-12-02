"""frame_analytics.vmaf against libvmaf's float VMAF.

The stored numbers below are libvmaf 3.2.1 (``-Denable_float=true``) scoring
the deterministic clips built by ``_clip`` -- no RNG, so they do not depend on
numpy's generator streams. ``bench/validate_vmaf.py`` is the full comparison
(many clip types, sizes, 8/10 bit, the CLI); when a float-enabled libvmaf is
reachable (``FA_LIBVMAF``) a live comparison runs here too.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa  # noqa: E402
from frame_analytics.vmaf import VMAF_FEATURE_NAMES, load_vmaf_model  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

# Absolute tolerances. With the native kernels every feature is bit-identical
# to libvmaf on the machine that ran it (they use the host's rcp_s, as libvmaf
# does); the stored numbers below come from an Intel CPU, whose reciprocal
# estimate an AMD one does not reproduce, and the torch fallback divides --
# either can move ADM by ~1e-7.
FEAT_TOL = 5e-7
MOTION_TOL = 1e-6
VMAF_TOL = 5e-5


def _clip(n, h, w, bpc):
    """``(ref, dist)`` integer arrays ``(n, h, w)``: smooth moving pattern plus
    deterministic texture; dist is quantised and smeared."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    ref, dist = [], []
    for t in range(n):
        base = (128 + 70 * np.sin((xx + t) / 7.0) * np.cos((yy - 0.5 * t) / 11.0)
                + 0.3 * (xx - w / 2))
        tex = ((xx * 7919 + yy * 104729) % 23) - 11
        r = base + tex
        q = np.round(r / 6.0) * 6.0
        dd = 0.25 * np.roll(q, 1, axis=1) + 0.5 * q + 0.25 * np.roll(q, -1, axis=1)
        dd = dd + (((xx * 31 + yy * 17 + t * 7) % 9) - 4) * 0.7
        ref.append(r)
        dist.append(dd)
    s = 1 << (bpc - 8)
    mx = (1 << bpc) - 1
    ref = np.clip(np.round(np.stack(ref) * s), 0, mx).astype(np.int64)
    dist = np.clip(np.round(np.stack(dist) * s), 0, mx).astype(np.int64)
    return ref, dist


# libvmaf 3.2.1 float features / scores for _clip(n, h, w, bpc). 50x61 gives
# an ADM band (13x16) with a border margin on one axis only.
REFERENCE = {
    (3, 50, 61, 8): {
        'adm2': [0.9673321158819886, 0.9678477388559846, 0.9660770514250357],
        'adm_scale0': [0.8686343632159592, 0.8687162206719503, 0.8688748392332845],
        'adm_scale1': [0.9340794323219803, 0.9276234482117068, 0.9246591720526368],
        'adm_scale2': [0.9754279628836374, 0.9743907522539613, 0.9678868897683636],
        'adm_scale3': [0.9906278437872699, 0.9941988581362984, 0.9955899027190465],
        'motion': [0.0, 4.445192337036133, 4.464423179626465],
        'motion2': [0.0, 4.445192337036133, 4.464423179626465],
        'vif_scale0': [0.47408027289211097, 0.4755114717850443, 0.47844274444522167],
        'vif_scale1': [0.9815738003715431, 0.9867187025188949, 0.9893592054231495],
        'vif_scale2': [0.9868515479217052, 0.9915518501796586, 0.9940971707032258],
        'vif_scale3': [0.9867201226628298, 0.9920876954219469, 0.9945250346320172],
        'vmaf_float_v0.6.1': [89.11466781826863, 95.18227186374705, 95.1393798831657],
        'vmaf_float_v0.6.1neg': [88.29419056769576, 94.52552018564135, 94.31367906246052],
        'vmaf_float_4k_v0.6.1': [93.41113985246506, 96.57783126678811, 96.4867357136088],
    },
    (4, 72, 88, 8): {
        'adm2': [0.9681739411909699, 0.9672457813993337, 0.9706863033639054, 0.9697152195210809],
        'adm_scale0': [0.871339314076848, 0.8693040035317571, 0.8698350892052017, 0.8709267027724857],
        'adm_scale1': [0.919012817726502, 0.9176196305621027, 0.9166742792876796, 0.9188727632154163],
        'adm_scale2': [0.9713237489982568, 0.9707404112346483, 0.9770597075285251, 0.9780802816435955],
        'adm_scale3': [0.9940405156379927, 0.9931534935740228, 0.9967198163396561, 0.993947476984503],
        'motion': [0.0, 4.495949745178223, 4.496416091918945, 4.488480091094971],
        'motion2': [0.0, 4.495949745178223, 4.488480091094971, 4.488480091094971],
        'vif_scale0': [0.48532683502262564, 0.48409951518619254, 0.4833971121918741, 0.48390621187899713],
        'vif_scale1': [0.9914871492786117, 0.9887764107228887, 0.989672734259757, 0.9904403966726514],
        'vif_scale2': [0.9955970241359743, 0.9937704265136428, 0.9944966128650409, 0.9947617570727627],
        'vif_scale3': [0.99646884242957, 0.9949743100892922, 0.9953161242794994, 0.9956833875610346],
        'vmaf_float_v0.6.1': [90.47349045221313, 95.44192337774274, 96.24067853851884, 96.07482375633712],
        'vmaf_float_v0.6.1neg': [89.76883965284205, 94.6664325294639, 95.36435013762053, 95.42503329562062],
        'vmaf_float_4k_v0.6.1': [94.36884649960206, 96.71245027890474, 97.35016627751136, 97.2068481871231],
    },
    (3, 67, 95, 10): {
        'adm2': [0.9705044070542954, 0.9702324745032835, 0.9724877590658015],
        'adm_scale0': [0.8700362184871819, 0.8720586699369881, 0.8710974088715764],
        'adm_scale1': [0.9180151916045226, 0.9164648172427692, 0.92289854132954],
        'adm_scale2': [0.9807348335032373, 0.9815689554453081, 0.9815529660105833],
        'adm_scale3': [0.995704034031709, 0.9943898932384677, 0.9969393544047426],
        'motion': [0.0, 4.434748649597168, 4.406639099121094],
        'motion2': [0.0, 4.406639099121094, 4.406639099121094],
        'vif_scale0': [0.48083719251071655, 0.48216694428672857, 0.4837663476770926],
        'vif_scale1': [0.9856673048145, 0.9855393175677103, 0.9873536562772489],
        'vif_scale2': [0.9923763081104962, 0.99207240245948, 0.993231622423833],
        'vif_scale3': [0.9930137646929836, 0.9924446517837109, 0.993596885023858],
        'vmaf_float_v0.6.1': [90.54093557345183, 95.69321271060856, 96.33038908061492],
        'vmaf_float_v0.6.1neg': [89.76267825519828, 94.71187894546004, 95.4422958616141],
        'vmaf_float_4k_v0.6.1': [94.49239710871996, 96.98728975070394, 97.47504921920708],
    },
}


def _tensors(ref, dist, bpc, device):
    dt = torch.uint8 if bpc == 8 else torch.int32
    r = torch.from_numpy(ref).to(dt).unsqueeze(1).to(device)
    d = torch.from_numpy(dist).to(dt).unsqueeze(1).to(device)
    return r, d


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("key", list(REFERENCE))
def test_matches_stored_libvmaf_numbers(device, key):
    n, h, w, bpc = key
    ref, dist = _clip(n, h, w, bpc)
    r, d = _tensors(ref, dist, bpc, device)
    want = REFERENCE[key]
    score, feats = fa.vmaf(r, d, bit_depth=bpc, reduction="none", return_features=True)
    for name in VMAF_FEATURE_NAMES:
        tol = MOTION_TOL if name.startswith("motion") else FEAT_TOL
        got = feats[name].cpu().numpy()
        np.testing.assert_allclose(got, want[name], rtol=0, atol=tol, err_msg=name)
    for model in ("vmaf_float_v0.6.1", "vmaf_float_v0.6.1neg", "vmaf_float_4k_v0.6.1"):
        got = fa.vmaf(r, d, bit_depth=bpc, model=model, reduction="none").cpu().numpy()
        np.testing.assert_allclose(got, want[model], rtol=0, atol=VMAF_TOL, err_msg=model)


def test_live_libvmaf_if_available():
    """Random clips against a float-enabled libvmaf (skipped without one)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import validate_vmaf as vv
    if not vv.libvmaf_available():
        pytest.skip("no float-enabled libvmaf (set FA_LIBVMAF)")
    from frame_analytics.vmaf import _MODEL_DIR
    rng = np.random.default_rng(7)
    for (n, h, w, bpc) in ((3, 50, 61, 8), (3, 64, 96, 10)):
        base = rng.uniform(0, (1 << bpc) - 1, (n, h, w))
        base = vv._box_blur(base, 3)
        ref = np.clip(np.round(base), 0, (1 << bpc) - 1).astype(np.int64)
        dist = np.clip(np.round(base + rng.normal(0, 3 << (bpc - 8), base.shape)),
                       0, (1 << bpc) - 1).astype(np.int64)
        lv = vv.libvmaf_reference(ref, dist, bpc, _MODEL_DIR / "vmaf_float_v0.6.1.json")
        r, d = _tensors(ref, dist, bpc, "cpu")
        score, feats = fa.vmaf(r, d, bit_depth=bpc, reduction="none", return_features=True)
        for name in VMAF_FEATURE_NAMES:
            tol = MOTION_TOL if name.startswith("motion") else FEAT_TOL
            np.testing.assert_allclose(feats[name].numpy(), lv[name], rtol=0, atol=tol,
                                       err_msg=name)
        np.testing.assert_allclose(score.numpy(), lv["vmaf"], rtol=0, atol=VMAF_TOL)


@pytest.mark.parametrize("device", DEVICES)
def test_streaming_equals_whole_clip(device):
    ref, dist = _clip(7, 48, 64, 8)
    r, d = _tensors(ref, dist, 8, device)
    whole = fa.vmaf(r, d, reduction="none")
    for chunks in ((1, 1, 1, 1, 1, 1, 1), (3, 4), (2, 2, 3), (7,)):
        m = fa.VMAF()
        got, i = [], 0
        for c in chunks:
            out = m.update(r[i:i + c], d[i:i + c])
            got.append(out)
            i += c
        got.append(m.flush())
        got = torch.cat([g.to(whole.device) for g in got])
        torch.testing.assert_close(got, whole, rtol=0, atol=1e-9)
        torch.testing.assert_close(m.compute().to(whole.device), whole, rtol=0, atol=1e-9)
    assert torch.allclose(fa.VMAF(reduction="none")(r, d), whole)


def test_motion2_definition():
    ref, _ = _clip(5, 40, 48, 8)
    r = torch.from_numpy(ref).to(torch.uint8).unsqueeze(1)
    m = fa.vmaf_motion(r, motion2=False)
    m2 = fa.vmaf_motion(r)
    assert m[0] == 0 and m2[0] == 0
    assert torch.equal(m2[1:-1], torch.minimum(m[1:-1], m[2:]))
    assert m2[-1] == m[-1]
    one = fa.vmaf_motion(r[:1])
    assert one.shape == (1,) and one[0] == 0


def test_input_conventions():
    ref, dist = _clip(2, 40, 48, 10)
    r10, d10 = _tensors(ref, dist, 10, "cpu")
    a = fa.vmaf(r10, d10, bit_depth=10, reduction="none")
    # float code values with bit_depth: identical
    b = fa.vmaf(r10.float(), d10.float(), bit_depth=10, reduction="none")
    assert torch.equal(a, b)
    # YUV 4:4:4: channel 0 is Y, chroma ignored
    yuv_r = torch.cat([r10, torch.full_like(r10, 512), torch.zeros_like(r10)], 1)
    yuv_d = torch.cat([d10, torch.zeros_like(d10), torch.full_like(d10, 3)], 1)
    c = fa.vmaf(yuv_r, yuv_d, bit_depth=10, yuv=True, reduction="none")
    assert torch.equal(a, c)
    # 8-bit: uint8 == float in 0..1
    ref8, dist8 = _clip(2, 40, 48, 8)
    r8, d8 = _tensors(ref8, dist8, 8, "cpu")
    e = fa.vmaf(r8, d8, reduction="none")
    f = fa.vmaf(r8.double() / 255.0, d8.double() / 255.0, reduction="none")
    torch.testing.assert_close(e, f, rtol=0, atol=1e-4)
    with pytest.raises(ValueError, match="bit_depth"):
        fa.vmaf(r10, d10)
    with pytest.raises(ValueError, match="yuv=True"):
        fa.vmaf(yuv_r, yuv_d, bit_depth=10)
    with pytest.raises(ValueError, match="at least"):
        fa.vmaf(r8[..., :20, :20], d8[..., :20, :20])
    with pytest.raises(ValueError, match="shape"):
        fa.vmaf(r8, d8[:1])


def test_identical_and_models():
    ref, _ = _clip(3, 48, 56, 8)
    r = torch.from_numpy(ref).to(torch.uint8).unsqueeze(1)
    v = fa.vmaf_vif(r, r)
    assert torch.allclose(v, torch.ones_like(v), atol=1e-6)
    adm2, sc = fa.vmaf_adm(r, r, return_scales=True)
    assert torch.allclose(adm2, torch.ones_like(adm2))
    assert set(fa.available_vmaf_models()) >= {
        "vmaf_float_v0.6.1", "vmaf_float_v0.6.1neg", "vmaf_float_4k_v0.6.1"}
    neg = load_vmaf_model("vmaf_float_v0.6.1neg")
    assert neg.adm_egl == 1.0 and neg.vif_egl == 1.0
    s4k = fa.vmaf(r, r, model="vmaf_float_4k_v0.6.1", reduction="none")
    assert torch.all(s4k <= 100.0) and torch.all(s4k > 95.0)
    with pytest.raises(FileNotFoundError):
        fa.vmaf(r, r, model="no_such_model")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_cpu():
    ref, dist = _clip(4, 72, 88, 8)
    rc, dc = _tensors(ref, dist, 8, "cpu")
    a, fa_cpu = fa.vmaf(rc, dc, reduction="none", return_features=True)
    b, fa_gpu = fa.vmaf(rc.cuda(), dc.cuda(), reduction="none", return_features=True)
    # same arithmetic on both devices
    torch.testing.assert_close(b.cpu(), a, rtol=0, atol=1e-9)
    for k in VMAF_FEATURE_NAMES:
        torch.testing.assert_close(fa_gpu[k].cpu(), fa_cpu[k], rtol=0, atol=0)


@pytest.mark.parametrize("fmt_name,bpc", [("YUV420P8", 8), ("YUV420P10", 10), ("GRAY8", 8)])
def test_vapoursynth_feature_27(fmt_name, bpc):
    vs = pytest.importorskip("vapoursynth")
    fa_vs = pytest.importorskip("frame_analytics.vapoursynth")
    core = vs.core
    fmt = getattr(vs, fmt_name)
    n, h, w = 5, 48, 64
    ref, dist = _clip(n, h, w, bpc)
    blank = core.std.BlankClip(width=w, height=h, format=fmt, length=n)
    dt = np.uint8 if bpc == 8 else np.uint16
    mid = 1 << (bpc - 1)

    def clip_of(arr):
        def sel(n, f):
            out = f.copy()
            np.asarray(out[0])[:] = arr[n].astype(dt)
            for p in range(1, out.format.num_planes):
                np.asarray(out[p])[:] = mid
            return out
        return core.std.ModifyFrame(blank, blank, sel)

    scored = fa_vs.Metric(clip_of(ref), clip_of(dist), 27, accelerator="cpu")
    r, d = _tensors(ref, dist, bpc, "cpu")
    want, feats = fa.vmaf(r, d, bit_depth=bpc, reduction="none", return_features=True)
    order = list(range(n))[::-1]          # out of order: neighbours are requested
    for i in order:
        props = scored.get_frame(i).props
        assert props["vmaf"] == pytest.approx(float(want[i]), abs=1e-9)
        for k in ("adm2", "motion2", "vif_scale0", "vif_scale3"):
            assert props[k] == pytest.approx(float(feats[k][i]), abs=1e-9), k
    assert fa_vs.available_features()["vmaf"] == 27
    one = fa_vs.VMAF(clip_of(ref)[:1], clip_of(dist)[:1], accelerator="cpu")
    assert one.get_frame(0).props["motion2"] == 0.0
    rgb = core.std.BlankClip(width=w, height=h, format=vs.RGB24, length=2)
    with pytest.raises(vs.Error, match="luma"):
        fa_vs.Metric(rgb, rgb, "vmaf")


def test_internal_chunking_is_invisible(monkeypatch):
    """Long clips are scored in chunks; the motion chain must cross them."""
    vm = sys.modules["frame_analytics.vmaf"]
    ref, dist = _clip(7, 48, 64, 8)
    r, d = _tensors(ref, dist, 8, "cpu")
    whole, fw = fa.vmaf(r, d, reduction="none", return_features=True)
    monkeypatch.setattr(vm, "_CHUNK_PIXELS", 3 * 48 * 64)
    chunked, fc = fa.vmaf(r, d, reduction="none", return_features=True)
    assert torch.equal(whole, chunked)
    for k in VMAF_FEATURE_NAMES:
        assert torch.equal(fw[k], fc[k]), k


def test_exact_false_is_close():
    ref, dist = _clip(3, 48, 64, 8)
    r, d = _tensors(ref, dist, 8, "cpu")
    a, fa_ = fa.vmaf(r, d, reduction="none", return_features=True)
    b, fb = fa.vmaf(r, d, reduction="none", return_features=True, exact=False)
    torch.testing.assert_close(a, b, rtol=0, atol=1e-3)
    for k in VMAF_FEATURE_NAMES:
        torch.testing.assert_close(fa_[k], fb[k], rtol=0, atol=1e-5)
    m = fa.vmaf_motion(r, exact=False)
    torch.testing.assert_close(m, fa_["motion2"], rtol=0, atol=1e-5)


# --------------------------------------------------------------------------- #
# native kernels vs the torch path
# --------------------------------------------------------------------------- #

def _native_available(device="cpu"):
    from frame_analytics import _video_native as vn
    lib = vn.load_cuda() if device == "cuda" else vn.load_cpu()
    return lib is not None


def _torch_path(monkeypatch):
    vm = sys.modules["frame_analytics.vmaf"]
    monkeypatch.setattr(vm, "_native_acc", lambda *a, **k: None)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", ["8bit", "10bit-odd", "yuv-strided", "float-units"])
def test_native_matches_torch_path(device, case, monkeypatch):
    """The native kernels and the torch path are the same arithmetic: bit for
    bit when both divide (``_USE_RCP = False``), ADM within the reciprocal
    estimate's reach otherwise."""
    if not _native_available(device):
        pytest.skip("native kernels unavailable")
    vm = sys.modules["frame_analytics.vmaf"]
    kw = {}
    if case == "8bit":
        ref, dist = _clip(3, 64, 80, 8)
        r, d = _tensors(ref, dist, 8, device)
    elif case == "10bit-odd":
        ref, dist = _clip(3, 67, 93, 10)
        r, d = _tensors(ref, dist, 10, device)
        r, d = r.to(torch.int16), d.to(torch.int16)
        kw["bit_depth"] = 10
    elif case == "yuv-strided":
        ref, dist = _clip(2, 48, 72, 8)
        r, d = _tensors(ref, dist, 8, device)
        r = torch.cat([r, torch.full_like(r, 128), torch.zeros_like(r)], 1)
        d = torch.cat([d, torch.zeros_like(d), torch.full_like(d, 9)], 1)
        kw["yuv"] = True
    else:
        ref, dist = _clip(2, 48, 72, 8)
        r = torch.from_numpy(ref / 255.0).unsqueeze(1).to(device)
        d = torch.from_numpy(dist / 255.0).unsqueeze(1).to(device)
    native = fa.vmaf_features(r, d, **kw)
    monkeypatch.setattr(vm, "_USE_RCP", False)
    native_div = fa.vmaf_features(r, d, **kw)
    _torch_path(monkeypatch)
    reference = fa.vmaf_features(r, d, **kw)
    for k in VMAF_FEATURE_NAMES:
        assert torch.equal(native_div[k], reference[k]), k
        if k.startswith("adm"):
            torch.testing.assert_close(native[k], reference[k], rtol=0, atol=1e-6)
        else:
            assert torch.equal(native[k], reference[k]), k


def test_native_chunks_and_streams_match(monkeypatch):
    """prev_blur handed between native calls and between native and torch
    calls carries the same motion chain."""
    if not _native_available():
        pytest.skip("native kernels unavailable")
    vm = sys.modules["frame_analytics.vmaf"]
    ref, dist = _clip(6, 40, 56, 8)
    r, d = _tensors(ref, dist, 8, "cpu")
    whole = fa.vmaf_motion(r, motion2=False)
    m = fa.VMAF(reduction="none")
    m.update(r[:2], d[:2])
    _torch_path(monkeypatch)
    m.update(r[2:4], d[2:4])                 # torch, continuing a native chain
    monkeypatch.undo()
    m.update(r[4:], d[4:])                   # native, continuing a torch chain
    m.flush()
    torch.testing.assert_close(m.compute(), fa.vmaf(r, d, reduction="none"), rtol=0, atol=1e-9)
    assert whole[0] == 0


def test_no_torch_compile_needed(monkeypatch):
    """Neither path needs torch.compile (the old Inductor path compiled for
    minutes at each new frame size)."""
    def boom(*a, **k):
        raise AssertionError("torch.compile called")
    monkeypatch.setattr(torch, "compile", boom)
    ref, dist = _clip(2, 270, 300, 8)
    r, d = _tensors(ref, dist, 8, "cpu")
    a = fa.vmaf(r, d, reduction="none")
    _torch_path(monkeypatch)
    b = fa.vmaf(r, d, reduction="none")
    torch.testing.assert_close(a, b, rtol=0, atol=1e-4)


def test_pairs_mode_scores_each_pair_as_its_own_clip():
    """pairs=True == scoring every pair alone (motion 0), batched."""
    g = torch.Generator().manual_seed(7)
    r = (torch.rand(5, 1, 64, 96, generator=g) * 255).round()
    d = (r + torch.randn(r.shape, generator=g) * 6).clamp(0, 255).round()
    batched = fa.vmaf(r, d, data_range=255.0, pairs=True, reduction="none")
    alone = torch.stack([fa.vmaf(r[i:i + 1], d[i:i + 1], data_range=255.0,
                                 reduction="none")[0] for i in range(5)])
    assert torch.equal(batched, alone)
    clip = fa.vmaf(r, d, data_range=255.0, reduction="none")
    assert clip[0] == batched[0] and not torch.equal(clip, batched)
    f = fa.vmaf_features(r, d, data_range=255.0, pairs=True)
    assert torch.count_nonzero(f["motion"]) == 0 and torch.count_nonzero(f["motion2"]) == 0
    m = fa.VMAF(data_range=255.0, pairs=True, reduction="none")
    assert torch.equal(m(r, d), batched)


def test_integer_rgb_with_luma_is_not_scaled_twice():
    g = torch.Generator().manual_seed(3)
    rgb = (torch.rand(2, 3, 64, 64, generator=g) * 255).round()
    noisy = (rgb + torch.randn(rgb.shape, generator=g) * 5).clamp(0, 255).round()
    want = fa.vmaf(fa.rgb_to_luma(rgb, "bt709", data_range=255.0),
                   fa.rgb_to_luma(noisy, "bt709", data_range=255.0), data_range=255.0)
    got = fa.vmaf(rgb.byte(), noisy.byte(), luma="bt709")
    assert abs(float(got) - float(want)) < 1e-9


def test_integer_range_checked_and_int16_16bit_read_unsigned():
    g = torch.Generator().manual_seed(4)
    r = torch.randint(0, 65536, (1, 1, 48, 48), generator=g, dtype=torch.int32)
    d = (r + torch.randint(-300, 300, r.shape, generator=g)).clamp(0, 65535)
    want = fa.vmaf(r, d, bit_depth=16)
    as_i16 = fa.vmaf(r.to(torch.int16), d.to(torch.int16), bit_depth=16)  # wraps to the same bits
    assert float(as_i16) == float(want)
    with pytest.raises(ValueError):
        fa.vmaf(r, d, bit_depth=10)              # samples above 1023
    with pytest.raises(ValueError):
        fa.vmaf(r - 40000, d, bit_depth=16)      # negative samples
    with pytest.raises(ValueError):
        fa.vmaf(r[:0], d[:0], bit_depth=16)      # no frames


def test_flush_ends_the_clip():
    g = torch.Generator().manual_seed(5)
    a = (torch.rand(3, 1, 64, 64, generator=g) * 255).round()
    b = (torch.rand(4, 1, 64, 64, generator=g) * 255).round()
    m = fa.VMAF(data_range=255.0)
    m.update(a, a + 1); m.flush()
    m.update(b, b + 1); m.flush()
    want = torch.cat([fa.vmaf(a, a + 1, data_range=255.0, reduction="none"),
                      fa.vmaf(b, b + 1, data_range=255.0, reduction="none")])
    assert torch.equal(m.compute(), want)
    assert m.update(a[:0], a[:0]).numel() == 0


def test_integer_rgb_follows_the_y_plane_rules():
    g = torch.Generator().manual_seed(6)
    rgb = torch.randint(0, 1024, (1, 3, 48, 48), generator=g, dtype=torch.int16)
    with pytest.raises(ValueError):
        fa.vmaf(rgb, rgb, luma="bt709")                 # int16 needs bit_depth
    with pytest.raises(ValueError):
        fa.vmaf(rgb, rgb, luma="bt709", bit_depth=8)    # samples above 255
    ok = fa.vmaf(rgb, rgb, luma="bt709", bit_depth=10)
    want = fa.vmaf(fa.rgb_to_luma(rgb.float(), "bt709", data_range=1023.0),
                   fa.rgb_to_luma(rgb.float(), "bt709", data_range=1023.0), bit_depth=10)
    assert float(ok) == float(want)
