"""Validate fa.cambi against libvmaf 3.2.0 and fa.xpsnr against ffmpeg's xpsnr filter.

    python bench/validate_cambi_xpsnr.py [--metric cambi|xpsnr|both] [--device cpu|cuda]
                                         [--backend auto|native|torch] [--quick]

Generates synthetic y4m clips (banded / smooth ramps, dark banding, dithering,
noise, natural-ish texture, flat; 8/10/12-bit; odd sizes; multi-frame motion),
runs ``vmaf --feature cambi`` / ``ffmpeg -lavfi xpsnr``, parses per-frame output
and prints the max error per case. Exit code 1 when any case misses tolerance.

Tolerances: libvmaf prints CAMBI with 6 decimals, so |ours - ref| <= 5e-7 (+1e-9
relative) is "exact"; ffmpeg's metadata prints float32 XPSNR with 6 decimals and
the stats file double with 4, compared at those precisions.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import refclips as rc  # noqa: E402
from frame_analytics.cambi import cambi, cambi_full_reference  # noqa: E402
from frame_analytics.xpsnr import xpsnr  # noqa: E402


def _luma_tensor(clip, device):
    return torch.from_numpy(np.stack([f[0].astype(np.int32) for f in clip]))[:, None].to(device)


def _planes_tensor(clip, device):
    return [torch.from_numpy(np.stack([f[p].astype(np.int32) for f in clip]))[:, None].to(device)
            for p in range(3)]


# --------------------------------------------------------------------------- #
# CAMBI
# --------------------------------------------------------------------------- #

_VMAF_OPT = {"enc_width": "enc_width", "enc_height": "enc_height",
             "enc_bitdepth": "enc_bitdepth", "window_size": "window_size",
             "topk": "cambi_topk", "tvi_threshold": "tvi_threshold",
             "vis_lum_threshold": "cambi_vis_lum_threshold",
             "max_log_contrast": "max_log_contrast", "eotf": "cambi_eotf",
             "high_res_speedup": "cambi_high_res_speedup",
             "src_width": "src_width", "src_height": "src_height"}


def cambi_cases(quick: bool):
    sizes = [(240, 320), (217, 333), (720, 1280)] if quick else \
        [(240, 320), (217, 333), (480, 640), (720, 1280), (1080, 1920)]
    kinds = ["banded_ramp", "smooth_ramp", "dark_bands", "radial_bands",
             "dithered_ramp", "texture", "noise", "flat", "sky", "sky_fine"]
    for bd in (8, 10):
        for (h, w) in sizes:
            for kind in kinds:
                if (h, w) == (1080, 1920) and kind not in ("texture", "banded_ramp", "dark_bands", "sky", "sky_fine"):
                    continue
                yield f"{kind} {w}x{h} {bd}b", kind, None, h, w, bd, {}, 2
    # bit depths 9/12/16 via y4m (vmaf reads 12 and 16; 9 is not a y4m depth)
    for bd in (12, 16):
        yield f"radial_bands 480x270 {bd}b", "radial_bands", None, 270, 480, bd, {}, 2
        yield f"texture 480x270 {bd}b", "texture", None, 270, 480, bd, {}, 2
    # options
    opts = [
        ({"max_log_contrast": 0}, "dark_bands"),
        ({"max_log_contrast": 3}, "radial_bands"),
        ({"max_log_contrast": 5}, "texture"),
        ({"eotf": "pq"}, "radial_bands"),
        ({"tvi_threshold": 0.01}, "dark_bands"),
        ({"vis_lum_threshold": 1.0}, "dark_bands"),
        ({"topk": 0.05}, "texture"),
        ({"topk": 1.0}, "radial_bands"),
        ({"window_size": 31}, "radial_bands"),
        ({"window_size": 127}, "dark_bands"),
        ({"enc_bitdepth": 8}, "radial_bands"),
    ]
    for o, kind in opts:
        for bd in (8, 10):
            tag = ",".join(f"{k}={v}" for k, v in o.items())
            yield f"{kind} 640x360 {bd}b [{tag}]", kind, None, 360, 640, bd, o, 2
    # encode-resolution decimation (upscaled encode scored at its native size)
    for (h, w), (eh, ew) in [((720, 1280), (540, 960)), ((480, 854), (360, 640)),
                             ((1080, 1920), (720, 1280)), ((360, 640), (360, 500))]:
        if quick and h == 1080:
            continue
        for bd in (8, 10):
            yield (f"texture {w}x{h}->{ew}x{eh} {bd}b", "texture", None, h, w, bd,
                   {"enc_width": ew, "enc_height": eh}, 2)
    # high-res speedup
    # 4K, the resolution CAMBI's window is defined at
    if not quick:
        for bd in (8, 10):
            yield f"sky 3840x2160 {bd}b", "sky", None, 2160, 3840, bd, {}, 2
    if not quick:
        yield ("banded_ramp 1920x1080 8b [hrs=1080]", "banded_ramp", None, 1080, 1920, 8,
               {"high_res_speedup": 1080}, 1)
    # full reference
    for bd in (8, 10):
        yield (f"full_ref smooth->banded 640x360 {bd}b", "smooth_ramp", "quant", 360, 640,
               bd, {}, 2)
        yield (f"full_ref sky_fine->banded 1280x720 {bd}b", "sky_fine", "quant", 720, 1280,
               bd, {}, 2)
        yield (f"full_ref texture->banded 640x360 {bd}b [src 480x270]", "texture", "quant",
               360, 640, bd, {"src_width": 480, "src_height": 270}, 2)


def run_cambi(args, work):
    worst = 0.0
    fails = 0
    rows = []
    for name, kind, distk, h, w, bd, opts, frames in cambi_cases(args.quick):
        if args.only not in name:
            continue
        chroma = "444" if (h % 2 or w % 2) else "420"
        ref = rc.make_clip(kind, h, w, bd, frames, chroma=chroma, seed=3)
        dist = ref
        full = distk is not None
        if full:
            dist = rc.distort(ref, bd, 0.0, quant=(1 << (bd - 8)) * 3)
        raw = None
        if bd > 12:
            pr, pd = work / "cambi_ref.yuv", work / "cambi_dist.yuv"
            rc.write_yuv(pr, ref, bd)
            rc.write_yuv(pd, dist, bd)
            raw = (w, h, chroma, bd)
        else:
            pr, pd = work / "cambi_ref.y4m", work / "cambi_dist.y4m"
            rc.write_y4m(pr, ref, bd, chroma)
            rc.write_y4m(pd, dist, bd, chroma)
        vopts = {_VMAF_OPT[k]: v for k, v in opts.items()}
        if full:
            vopts["full_ref"] = "true"
        t0 = time.perf_counter()
        refv = rc.run_vmaf_cambi(pr, pd, work, vopts or None, raw=raw)
        t_ref = time.perf_counter() - t0
        exp = {}
        for k, vals in refv.items():
            if "full_reference" in k:
                exp["cambi_full_reference"] = vals
            elif "source" in k:
                exp["cambi_source"] = vals
            elif k.startswith("cambi"):
                exp["cambi"] = vals
        xd = _luma_tensor(dist, args.device)
        kw = dict(bit_depth=bd, reduction="none", backend=args.backend, **opts)
        t0 = time.perf_counter()
        if full:
            got = cambi_full_reference(_luma_tensor(ref, args.device), xd,
                                       return_components=True, **kw)
        else:
            kw.pop("src_width", None)
            kw.pop("src_height", None)
            got = {"cambi": cambi(xd, **kw)}
        if args.device == "cuda":
            torch.cuda.synchronize()
        t_ours = time.perf_counter() - t0
        err = 0.0
        for k, vals in exp.items():
            g = got[k].double().cpu().numpy()
            e = np.abs(g - np.asarray(vals))
            tol = 5e-7 + 1e-9 * np.abs(np.asarray(vals))
            err = max(err, float(e.max()))
            # vmaf's JSON carries 6 decimals: the strings must agree
            if ["%.6f" % v for v in g] != ["%.6f" % v for v in vals] or (e > tol).any():
                fails += 1
                print(f"  MISMATCH {name} [{k}] ref={vals} ours={g.tolist()}")
        worst = max(worst, err)
        rows.append((name, exp["cambi"], err))
        print(f"{name:52s} ref={['%.6f' % v for v in exp['cambi']]} "
              f"maxerr={err:.2e}  (vmaf {t_ref:.2f}s, ours {t_ours:.2f}s)", flush=True)
    print(f"\nCAMBI: {len(rows)} cases, max abs error {worst:.3e}, {fails} mismatches")
    return fails


# --------------------------------------------------------------------------- #
# XPSNR
# --------------------------------------------------------------------------- #

def xpsnr_cases(quick: bool):
    frames = 4 if quick else 6
    sizes = [(240, 320), (480, 640), (720, 1280), (1080, 1920)]
    if not quick:
        sizes += [(1440, 2560), (2160, 3840), (200, 300), (120, 176), (48, 64)]
    for bd in (8, 10):
        for (h, w) in sizes:
            for kind, strength, quant in [("texture", 3.0, 0), ("radial_bands", 1.5, 4),
                                          ("noise", 6.0, 0)]:
                if h * w >= 2560 * 1440 and kind != "texture":
                    continue
                yield f"{kind} {w}x{h} {bd}b 25fps", kind, h, w, bd, frames, strength, quant, "420", "25"
    # 2nd-order temporal (>= 32 fps), 4:4:4 / 4:2:2, odd sizes (8-bit), 12-bit
    yield "texture 640x480 8b 60fps", "texture", 480, 640, 8, frames, 3.0, 0, "420", "60"
    yield "texture 1920x1080 10b 50fps", "texture", 1080, 1920, 10, frames, 2.0, 0, "420", "50"
    if not quick:
        yield "texture 3840x2160 8b 60fps", "texture", 2160, 3840, 8, 4, 3.0, 0, "420", "60"
    yield "texture 640x360 8b 444", "texture", 360, 640, 8, frames, 3.0, 0, "444", "25"
    yield "texture 640x360 10b 422", "texture", 360, 640, 10, frames, 3.0, 0, "422", "25"
    yield "texture 333x217 8b odd", "texture", 217, 333, 8, frames, 3.0, 0, "420", "25"
    yield "texture 1281x721 8b odd", "texture", 721, 1281, 8, frames, 3.0, 0, "420", "30"
    yield "radial 640x360 12b", "radial_bands", 360, 640, 12, frames, 8.0, 0, "420", "24"
    yield "identical 320x240 8b", "texture", 240, 320, 8, 3, 0.0, 0, "420", "25"


def run_xpsnr(args, work):
    worst_meta = worst_stats = 0.0
    fails = 0
    n = 0
    for name, kind, h, w, bd, frames, strength, quant, chroma, fps in xpsnr_cases(args.quick):
        if args.only not in name:
            continue
        ref = rc.make_clip(kind, h, w, bd, frames, chroma=chroma, seed=5)
        dist = rc.distort(ref, bd, strength, seed=9, quant=quant)
        pr = work / "x_ref.y4m"
        pd = work / "x_dist.y4m"
        rc.write_y4m(pr, ref, bd, chroma, fps=(int(fps), 1))
        rc.write_y4m(pd, dist, bd, chroma, fps=(int(fps), 1))
        t0 = time.perf_counter()
        per, meta, avg = rc.run_ffmpeg_xpsnr(pr, pd, work)
        t_ref = time.perf_counter() - t0
        t0 = time.perf_counter()
        got = xpsnr(_planes_tensor(ref, args.device), _planes_tensor(dist, args.device),
                    bit_depth=bd, fps=int(fps), return_pooled=True)
        t_ours = time.perf_counter() - t0
        n += 1
        em = es = 0.0
        bad = False
        for i, c in enumerate("yuv"):
            g = got[f"xpsnr_{c}"].cpu().numpy()
            ms = np.asarray(meta[c])
            g32 = g.astype(np.float32).astype(np.float64)
            fin = np.isfinite(ms)
            if (np.isfinite(g32) != fin).any():
                bad = True
            e1 = np.abs(g32[fin] - ms[fin]).max() if fin.any() else 0.0
            ps = np.asarray(per[c])
            e2 = np.abs(np.round(g[fin], 4) - ps[fin]).max() if fin.any() else 0.0
            em, es = max(em, e1), max(es, e2)
            # exactness = the printed strings agree: metadata is "%f" of a
            # float32, the stats file "%3.4f" of the double
            s_meta = ["%f" % np.float32(v) for v in g]
            r_meta = ["%f" % v for v in ms]
            s_stat = ["%.4f" % v for v in g]
            r_stat = ["%.4f" % v for v in ps]
            if s_meta != r_meta or s_stat != r_stat:
                bad = True
            ga = float(got[f"xpsnr_{c}_avg"])
            if c in avg and ("%.4f" % ga) != ("%.4f" % avg[c]):
                bad = True
                print(f"  avg mismatch {c}: ours {ga:.6f} ffmpeg {avg[c]}")
        if bad:
            fails += 1
            print(f"  MISMATCH {name}: meta={meta} ours={ {k: v.tolist() for k, v in got.items() if k.endswith(('y', 'u', 'v'))} }")
        worst_meta, worst_stats = max(worst_meta, em), max(worst_stats, es)
        print(f"{name:36s} y={['%.4f' % v for v in per['y']]} "
              f"err(meta,f32 6dp)={em:.1e} err(stats,4dp)={es:.1e}  avg y={avg.get('y')} "
              f"(ffmpeg {t_ref:.2f}s, ours {t_ours:.2f}s)", flush=True)
    print(f"\nXPSNR: {n} cases, max |err| vs metadata {worst_meta:.2e}, "
          f"vs stats file {worst_stats:.2e}, {fails} mismatches")
    return fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="both", choices=["cambi", "xpsnr", "both"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--backend", default="auto")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", default="", help="run only cases whose name contains this")
    args = ap.parse_args()
    fails = 0
    with tempfile.TemporaryDirectory(prefix="fa_validate_") as td:
        work = Path(td)
        if args.metric in ("cambi", "both"):
            if not rc.have_vmaf():
                print("vmaf not found; skipping CAMBI")
            else:
                fails += run_cambi(args, work)
        if args.metric in ("xpsnr", "both"):
            if not rc.have_ffmpeg():
                print("ffmpeg not found; skipping XPSNR")
            else:
                fails += run_xpsnr(args, work)
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
