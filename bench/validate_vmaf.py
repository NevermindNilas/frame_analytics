"""Validate frame_analytics.vmaf against libvmaf, frame by frame, feature by feature.

Two references, both libvmaf 3.2:

* ``libvmaf.so`` through ctypes -- full double precision for every feature
  (the CLI prints 6 decimals, which hides errors below 5e-7);
* the ``vmaf`` CLI itself on y4m files (``--feature float_vif --feature
  float_adm --feature float_motion -m path=<float model> --json``), so the
  check also covers the CLI's own y4m reading and model handling.

Clips: smooth gradients, white noise, blur, JPEG-like 8x8 blocking,
moving content (motion2), a dark/flat clip, natural-ish content
(skimage test images, panned), odd sizes, 8 and 10 bit.

    PYTHONPATH=. python bench/validate_vmaf.py [--device cpu|cuda] [--cli]
        [--quick] [--json out.json]

Prints the max |error| per feature per clip and for the VMAF score.
"""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# --------------------------------------------------------------------------- #
# libvmaf via ctypes
# --------------------------------------------------------------------------- #


class _VmafConfiguration(ctypes.Structure):
    _fields_ = [("log_level", ctypes.c_int), ("n_threads", ctypes.c_uint),
                ("n_subsample", ctypes.c_uint), ("cpumask", ctypes.c_uint64),
                ("gpumask", ctypes.c_uint64)]


class _VmafPicture(ctypes.Structure):
    _fields_ = [("pix_fmt", ctypes.c_int), ("bpc", ctypes.c_uint),
                ("w", ctypes.c_uint * 3), ("h", ctypes.c_uint * 3),
                ("stride", ctypes.c_ssize_t * 3), ("data", ctypes.c_void_p * 3),
                ("ref", ctypes.c_void_p), ("priv", ctypes.c_void_p)]


class _VmafModelConfig(ctypes.Structure):
    _fields_ = [("name", ctypes.c_char_p), ("flags", ctypes.c_uint64)]


_YUV420P = 1
_LIB = None


def libvmaf():
    """``libvmaf.so`` with the float extractors compiled in.

    Distribution builds usually leave them out (meson ``enable_float`` is
    off by default), so point ``FA_LIBVMAF`` at a ``-Denable_float=true``
    build; ``FA_VMAF_CLI`` likewise for the ``vmaf`` executable.
    """
    global _LIB
    if _LIB is None:
        name = os.environ.get("FA_LIBVMAF") or ctypes.util.find_library("vmaf") \
            or "libvmaf.so.3"
        lib = ctypes.CDLL(name)
        lib.vmaf_version.restype = ctypes.c_char_p
        cfg = _VmafConfiguration(0, 0, 0, 0, 0)
        ctx = ctypes.c_void_p()
        assert lib.vmaf_init(ctypes.byref(ctx), cfg) == 0
        ok = lib.vmaf_use_feature(ctx, b"float_vif", None) == 0
        lib.vmaf_close(ctx)
        if not ok:
            raise OSError(f"{name} was built without float features "
                          "(meson -Denable_float=true); set FA_LIBVMAF")
        _LIB = lib
    return _LIB


def libvmaf_available() -> bool:
    try:
        libvmaf()
        return True
    except (OSError, AssertionError):
        return False


def _fill(pic, plane, arr):
    h, w = arr.shape
    stride = pic.stride[plane]
    base = pic.data[plane]
    arr = np.ascontiguousarray(arr)
    rowbytes = arr.strides[0]
    src = arr.ctypes.data
    for i in range(h):
        ctypes.memmove(base + i * stride, src + i * rowbytes, rowbytes)


def libvmaf_reference(ref, dist, bpc=8, model_path=None, threads=0, debug=False,
                      cpumask=0):
    """Score ``(N, H, W)`` integer arrays with libvmaf; dict of per-frame arrays.

    Features: float_vif, float_adm, float_motion (+ the model's own features
    and score when ``model_path`` is given).
    """
    lib = libvmaf()
    n, h, w = ref.shape
    dt = np.uint8 if bpc == 8 else np.uint16
    cfg = _VmafConfiguration(0, threads, 0, cpumask, 0)
    ctx = ctypes.c_void_p()
    assert lib.vmaf_init(ctypes.byref(ctx), cfg) == 0
    model = ctypes.c_void_p()
    if model_path is not None:
        mcfg = _VmafModelConfig(b"vmaf", 0)
        assert lib.vmaf_model_load_from_path(ctypes.byref(model), ctypes.byref(mcfg),
                                             str(model_path).encode()) == 0
        assert lib.vmaf_use_features_from_model(ctx, model) == 0
    for feat in (b"float_vif", b"float_adm", b"float_motion"):
        d = ctypes.c_void_p()
        if debug and feat != b"float_motion":
            lib.vmaf_feature_dictionary_set(ctypes.byref(d), b"debug", b"true")
        assert lib.vmaf_use_feature(ctx, feat, d if debug else None) == 0
    neutral = 128 if bpc == 8 else 1 << (bpc - 1)
    # libvmaf's own 4:2:0 chroma is (w >> 1) x (h >> 1)
    chroma = np.full((h >> 1, w >> 1), neutral, dtype=dt)
    for i in range(n):
        pics = []
        for src in (ref[i], dist[i]):
            p = _VmafPicture()
            assert lib.vmaf_picture_alloc(ctypes.byref(p), _YUV420P, bpc, w, h) == 0
            _fill(p, 0, src.astype(dt))
            _fill(p, 1, chroma)
            _fill(p, 2, chroma)
            pics.append(p)
        assert lib.vmaf_read_pictures(ctx, ctypes.byref(pics[0]), ctypes.byref(pics[1]), i) == 0
    assert lib.vmaf_read_pictures(ctx, None, None, 0) == 0

    names = ["vif_scale0", "vif_scale1", "vif_scale2", "vif_scale3", "adm2",
             "adm_scale0", "adm_scale1", "adm_scale2", "adm_scale3", "motion",
             "motion2"]
    full = {
        "vif_scale0": b"VMAF_feature_vif_scale0_score",
        "vif_scale1": b"VMAF_feature_vif_scale1_score",
        "vif_scale2": b"VMAF_feature_vif_scale2_score",
        "vif_scale3": b"VMAF_feature_vif_scale3_score",
        "adm2": b"VMAF_feature_adm2_score",
        "adm_scale0": b"VMAF_feature_adm_scale0_score",
        "adm_scale1": b"VMAF_feature_adm_scale1_score",
        "adm_scale2": b"VMAF_feature_adm_scale2_score",
        "adm_scale3": b"VMAF_feature_adm_scale3_score",
        "motion": b"VMAF_feature_motion_score",
        "motion2": b"VMAF_feature_motion2_score",
    }
    if debug:
        for s in range(4):
            for k in ("vif_num", "vif_den", "adm_num", "adm_den"):
                nm = f"{k}_scale{s}"
                names.append(nm)
                full[nm] = nm.encode()
    out = {}
    val = ctypes.c_double()
    for nm in names:
        vals = np.full(n, np.nan)
        for i in range(n):
            if lib.vmaf_feature_score_at_index(ctx, full[nm], ctypes.byref(val), i) == 0:
                vals[i] = val.value
        out[nm] = vals
    if model_path is not None:
        vals = np.full(n, np.nan)
        for i in range(n):
            assert lib.vmaf_score_at_index(ctx, model, ctypes.byref(val), i) == 0
            vals[i] = val.value
        out["vmaf"] = vals
        lib.vmaf_model_destroy(model)
    lib.vmaf_close(ctx)
    return out


# --------------------------------------------------------------------------- #
# the vmaf CLI on y4m files
# --------------------------------------------------------------------------- #

def write_y4m(path, frames, bpc):
    n, h, w = frames.shape
    cs = "420jpeg" if bpc == 8 else f"420p{bpc}"
    dt = np.uint8 if bpc == 8 else np.dtype("<u2")
    neutral = 128 if bpc == 8 else 1 << (bpc - 1)
    chroma = np.full(((h + 1) // 2, (w + 1) // 2), neutral, dtype=dt)
    with open(path, "wb") as fh:
        fh.write(f"YUV4MPEG2 W{w} H{h} F25:1 Ip A1:1 C{cs}\n".encode())
        for f in frames:
            fh.write(b"FRAME\n")
            fh.write(f.astype(dt).tobytes())
            fh.write(chroma.tobytes())
            fh.write(chroma.tobytes())


def cli_reference(ref, dist, bpc, model_path, threads=0):
    exe = os.environ.get("FA_VMAF_CLI") or shutil.which("vmaf")
    if exe is None:
        return None
    with tempfile.TemporaryDirectory() as td:
        r, d, o = (os.path.join(td, x) for x in ("r.y4m", "d.y4m", "o.json"))
        write_y4m(r, ref, bpc)
        write_y4m(d, dist, bpc)
        cmd = [exe, "-r", r, "-d", d, "-m", f"path={model_path}:name=vmaf",
               "--feature", "float_vif", "--feature", "float_adm",
               "--feature", "float_motion", "--json", "-o", o, "-q"]
        if threads:
            cmd += ["--threads", str(threads)]
        try:
            subprocess.run(cmd, check=True, capture_output=True)
        except subprocess.CalledProcessError as exc:
            # libvmaf 3.2's y4m reader crashes on odd frame sizes (its 4:2:0
            # chroma copy overruns the (w>>1) x (h>>1) picture); the ctypes
            # reference above still covers those clips
            print(f"  vmaf CLI failed ({exc.returncode}); skipped", flush=True)
            return None
        doc = json.load(open(o))
    frames = doc["frames"]
    keys = frames[0]["metrics"].keys()
    return {k: np.array([f["metrics"][k] for f in frames]) for k in keys}


# --------------------------------------------------------------------------- #
# test clips
# --------------------------------------------------------------------------- #

def _natural(h, w, n, rng):
    try:
        from skimage import data
        img = data.astronaut()[..., 0].astype(np.float64) if (h * w) > 300 * 300 \
            else data.camera().astype(np.float64)
    except Exception:  # pragma: no cover
        yy, xx = np.mgrid[0:512, 0:512]
        img = 128 + 60 * np.sin(xx / 7.0) * np.cos(yy / 13.0)
    H, W = img.shape
    reps = (int(np.ceil((h + 4 * n) / H)) + 1, int(np.ceil((w + 4 * n) / W)) + 1)
    big = np.tile(img, reps)
    return np.stack([big[2 * i:2 * i + h, 3 * i:3 * i + w] for i in range(n)])


def _box_blur(x, k):
    from numpy.lib.stride_tricks import sliding_window_view
    p = k // 2
    xp = np.pad(x, ((0, 0), (p, p), (p, p)), mode="edge")
    return sliding_window_view(xp, (k, k), axis=(1, 2)).mean(axis=(-1, -2))


def _blocky(x, q):
    """JPEG-like: 8x8 DCT, coarse uniform quantisation of the coefficients."""
    from scipy.fft import dctn, idctn
    n, h, w = x.shape
    H8, W8 = (h // 8) * 8, (w // 8) * 8
    out = x.copy()
    blk = x[:, :H8, :W8].reshape(n, H8 // 8, 8, W8 // 8, 8).transpose(0, 1, 3, 2, 4)
    c = dctn(blk - 128, axes=(-2, -1), norm="ortho")
    qm = q * (1 + np.add.outer(np.arange(8), np.arange(8)) / 4.0)
    c = np.round(c / qm) * qm
    rec = idctn(c, axes=(-2, -1), norm="ortho") + 128
    out[:, :H8, :W8] = rec.transpose(0, 1, 3, 2, 4).reshape(n, H8, W8)
    return out


def make_clips(quick=False):
    """List of ``(name, ref, dist, bpc)``; values are integer code values."""
    rng = np.random.default_rng(1234)
    clips = []

    def add(name, ref8, dist8, bpc_list=(8, 10)):
        for bpc in bpc_list:
            s = 1 << (bpc - 8)
            mx = (1 << bpc) - 1
            if bpc == 8:
                r = np.clip(np.round(ref8), 0, mx)
                d = np.clip(np.round(dist8), 0, mx)
            else:   # genuinely 10-bit: no trailing zero bits
                r = np.clip(np.round(ref8 * s + rng.integers(0, s, ref8.shape)), 0, mx)
                d = np.clip(np.round(dist8 * s + rng.integers(0, s, ref8.shape)), 0, mx)
            clips.append((f"{name}/{bpc}bit", r.astype(np.int64), d.astype(np.int64), bpc))

    sizes = [(144, 176), (97, 131)] if quick else [(144, 176), (97, 131), (240, 352), (720, 1280)]
    for (h, w) in sizes:
        n = 4
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        grad = np.stack([16 + 200 * (xx / w) * (0.6 + 0.4 * yy / h) + 3 * i for i in range(n)])
        add(f"gradient+noise {h}x{w}", grad, grad + rng.normal(0, 3, grad.shape))
        nat = _natural(h, w, n, rng)
        add(f"natural+noise {h}x{w}", nat, nat + rng.normal(0, 6, nat.shape))
        add(f"natural+blur {h}x{w}", nat, _box_blur(nat, 5))
        add(f"natural+blocking {h}x{w}", nat, _blocky(nat, 12.0))
        if not quick:
            noise = rng.uniform(0, 255, (n, h, w))
            add(f"white noise {h}x{w}", noise, noise + rng.normal(0, 20, noise.shape))
            add(f"natural, enhanced {h}x{w}", nat,
                np.clip(128 + 1.3 * (nat - 128) + (nat - _box_blur(nat, 3)) * 0.8, 0, 255))
            flat = np.full((n, h, w), 64.0)
            flat[:, h // 3:h // 2, w // 3:w // 2] = 70
            add(f"flat {h}x{w}", flat, flat + rng.normal(0, 0.6, flat.shape))
            add(f"identical {h}x{w}", nat, nat, bpc_list=(8,))
    if not quick:
        h, w = 1080, 1920
        nat = _natural(h, w, 3, rng)
        add("natural+blocking 1080p", nat, _blocky(nat, 10.0), bpc_list=(8,))
        h, w = 2160, 3840
        nat = _natural(h, w, 2, rng)
        add("natural+noise 2160p", nat, nat + rng.normal(0, 4, nat.shape), bpc_list=(10,))
    return clips


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #

MODELS = {
    "vmaf_float_v0.6.1": None,
    "vmaf_float_v0.6.1neg": None,
    "vmaf_float_4k_v0.6.1": None,
}


def ours(ref, dist, bpc, device, model):
    import torch
    import frame_analytics as fa
    r = torch.from_numpy(ref.astype(np.float32)).unsqueeze(1).to(device)
    d = torch.from_numpy(dist.astype(np.float32)).unsqueeze(1).to(device)
    score, feats = fa.vmaf(r, d, bit_depth=bpc, model=model, reduction="none",
                           return_features=True)
    out = {k: v.cpu().numpy() for k, v in feats.items()}
    out["vmaf"] = score.cpu().numpy()
    return out


def summary_table(rows):
    """Markdown table: clip type x bit depth -> max error per column."""
    import re
    cols = ["vif_scale0", "vif_scale1", "vif_scale2", "vif_scale3", "adm2",
            "adm_scale0", "adm_scale1", "adm_scale2", "adm_scale3", "motion2"]
    groups = {}
    for r in rows:
        kind, bpc = r["clip"].rsplit("/", 1)
        kind = re.sub(r"\s*(\d+x\d+|1080p|2160p)$", "", kind)
        g = groups.setdefault((kind, bpc), {})
        for k, v in r.items():
            if k in cols or k == "vmaf" or k == "cli_vmaf":
                key = f"{k}[{r['model']}]" if k == "vmaf" else k
                g[key] = max(g.get(key, 0.0), v)
    vm = sorted({k for g in groups.values() for k in g if k.startswith("vmaf[")})
    head = ["clip", "bits", "vif s0..s3", "adm2", "adm s0..s3", "motion2"] + vm
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (kind, bpc), g in groups.items():
        vif = max(g.get(f"vif_scale{s}", 0.0) for s in range(4))
        adm = max(g.get(f"adm_scale{s}", 0.0) for s in range(4))
        cells = [kind, bpc, f"{vif:.1e}", f"{g.get('adm2', 0):.1e}", f"{adm:.1e}",
                 f"{g.get('motion2', 0):.1e}"] + [f"{g.get(k, float('nan')):.1e}" for k in vm]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--cli", action="store_true", help="also compare with the vmaf CLI")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default="vmaf_float_v0.6.1,vmaf_float_v0.6.1neg,vmaf_float_4k_v0.6.1")
    ap.add_argument("--json", default=None)
    ap.add_argument("--filter", default=None, help="only clips whose name contains this")
    args = ap.parse_args(argv)

    from frame_analytics.vmaf import _MODEL_DIR
    feats = ["vif_scale0", "vif_scale1", "vif_scale2", "vif_scale3", "adm2",
             "adm_scale0", "adm_scale1", "adm_scale2", "adm_scale3", "motion", "motion2"]
    report = []
    worst = {}
    for name, ref, dist, bpc in make_clips(args.quick):
        if args.filter and args.filter not in name:
            continue
        for mname in args.models.split(","):
            mpath = _MODEL_DIR / (mname + ".json")
            lv = libvmaf_reference(ref, dist, bpc, mpath)
            fa_out = ours(ref, dist, bpc, args.device, mname)
            row = {"clip": name, "model": mname}
            cols = (feats if mname == "vmaf_float_v0.6.1" else []) + ["vmaf"]
            for k in cols:
                e = float(np.max(np.abs(lv[k] - fa_out[k])))
                row[k] = e
                key = (k if k != "vmaf" else f"vmaf[{mname}]")
                worst[key] = max(worst.get(key, 0.0), e)
            if args.cli and mname == "vmaf_float_v0.6.1":
                cl = cli_reference(ref, dist, bpc, mpath)
                if cl is not None:
                    row["cli_vmaf"] = float(np.max(np.abs(cl["vmaf"] - fa_out["vmaf"])))
                    row["cli_vs_lib"] = float(np.max(np.abs(cl["vmaf"] - lv["vmaf"])))
                    worst["cli_vmaf"] = max(worst.get("cli_vmaf", 0.0), row["cli_vmaf"])
            row["vmaf_ref_mean"] = float(np.mean(lv["vmaf"]))
            report.append(row)
            print(f"{name:34s} {mname:22s} " + " ".join(
                f"{k}={row[k]:.1e}" for k in cols + (["cli_vmaf"] if "cli_vmaf" in row else []))
                + f"  (vmaf~{row['vmaf_ref_mean']:.2f})", flush=True)
    print("\nmax |error| per clip type and bit depth (over all sizes):")
    print(summary_table(report))
    print("\nmax |error| over all clips:")
    for k, v in worst.items():
        print(f"  {k:28s} {v:.3e}")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"rows": report, "worst": worst}, fh, indent=1)
    return worst


if __name__ == "__main__":
    main()
