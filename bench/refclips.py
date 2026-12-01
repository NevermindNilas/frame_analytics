"""Synthetic test clips + drivers for the reference tools (libvmaf CAMBI, ffmpeg XPSNR).

Shared by ``bench/validate_cambi_xpsnr.py`` and ``tests/test_cambi_xpsnr.py``.
Clips are planar YUV (``(T, 3 planes)`` numpy arrays), written as y4m.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

VMAF = shutil.which("vmaf") or "/usr/bin/vmaf"
FFMPEG = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"


def have_vmaf() -> bool:
    return Path(VMAF).exists()


def have_ffmpeg() -> bool:
    return Path(FFMPEG).exists()


# --------------------------------------------------------------------------- #
# y4m
# --------------------------------------------------------------------------- #

_CSP = {(8, "420"): "420jpeg", (8, "444"): "444", (8, "422"): "422"}


def write_y4m(path, planes: Sequence[Sequence[np.ndarray]], bit_depth: int,
              chroma: str = "420", fps: Tuple[int, int] = (25, 1)) -> None:
    """``planes[t] = (Y, U, V)`` uint8/uint16 arrays."""
    y0 = planes[0][0]
    h, w = y0.shape
    csp = _CSP.get((bit_depth, chroma), f"{chroma}p{bit_depth}")
    dt = np.uint8 if bit_depth <= 8 else np.dtype("<u2")
    with open(path, "wb") as fh:
        fh.write(f"YUV4MPEG2 W{w} H{h} F{fps[0]}:{fps[1]} Ip A1:1 C{csp}\n".encode())
        for fr in planes:
            fh.write(b"FRAME\n")
            for p in fr:
                fh.write(np.ascontiguousarray(p.astype(dt)).tobytes())


def chroma_shape(h: int, w: int, chroma: str) -> Tuple[int, int]:
    if chroma == "420":
        return (h + 1) // 2, (w + 1) // 2
    if chroma == "422":
        return h, (w + 1) // 2
    return h, w


# --------------------------------------------------------------------------- #
# content generators (luma only; chroma derived)
# --------------------------------------------------------------------------- #

def _rng(seed):
    return np.random.default_rng(seed)


def gen_luma(kind: str, h: int, w: int, bd: int, t: int = 0, seed: int = 0) -> np.ndarray:
    """One luma frame of ``kind`` at ``bd`` bits; ``t`` animates it."""
    mx = (1 << bd) - 1
    s = 1 << (bd - 8)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    r = _rng(seed * 1000 + t)
    if kind == "banded_ramp":          # coarse steps of a few code values: banding
        step = s
        base = 16 * s + (xx + 3 * t) / w * 80 * s
        v = np.floor(base / step) * step
    elif kind == "smooth_ramp":        # full precision ramp, no banding
        v = 16 * s + (xx + 0.5 * yy + 2 * t) / (w + 0.5 * h) * 200 * s
    elif kind == "dark_bands":         # banding in the dark, where the TVI is tight
        v = 64 * s / 4 + np.floor(((xx + yy + 5 * t) / (w + h)) * 12) * s
    elif kind == "radial_bands":
        cx, cy = w * (0.4 + 0.01 * t), h * 0.55
        d = np.hypot(xx - cx, yy - cy) / max(h, w)
        v = 40 * s + np.floor(d * 30) * (2 * s)
    elif kind == "noise":
        v = r.normal(128 * s, 30 * s, (h, w))
    elif kind == "dithered_ramp":
        v = 30 * s + (xx / w) * 40 * s + r.uniform(-1.0, 1.0, (h, w)) * s
    elif kind == "texture":            # natural-ish: smooth blobs + texture + flat sky
        k = 0.0
        for i in range(6):
            fx, fy, ph = r.uniform(1, 12, 3)
            k += np.sin(2 * np.pi * (fx * xx / w + fy * yy / h) + ph + 0.2 * t) / (i + 1)
        v = 110 * s + 35 * s * k
        sky = yy < h * 0.35
        v = np.where(sky, 150 * s + np.floor(yy / (h * 0.35) * 6) * s, v)
        v += r.normal(0, 2 * s, (h, w)) * (~sky)
    elif kind in ("sky", "sky_fine"):
        # dusk sky: a slow vertical gradient over most of the frame (quantised
        # at 8 bits for "sky" -- the classic banding source -- or at the
        # container depth for "sky_fine"), a moving glow, a textured horizon
        g = 40.0 + 70.0 * (yy / h) ** 1.4 + 12.0 * np.exp(
            -((xx - w * (0.3 + 0.02 * t)) ** 2 + (yy - h * 0.25) ** 2) / (0.08 * (w * w + h * h)))
        v = np.round(g) * s if kind == "sky" else g * s
        ground = yy > h * (0.72 + 0.03 * np.sin(xx / w * 9.0))
        tex = 90.0 + 25.0 * np.sin(xx / 7.0 + yy / 11.0) + r.normal(0, 6.0, (h, w))
        v = np.where(ground, tex * s, v)
    elif kind == "flat":
        v = np.full((h, w), 100.0 * s)
    else:
        raise ValueError(kind)
    return np.clip(np.round(v), 0, mx).astype(np.uint16 if bd > 8 else np.uint8)


def make_clip(kind: str, h: int, w: int, bd: int, frames: int, chroma: str = "420",
              seed: int = 0) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    ch, cw = chroma_shape(h, w, chroma)
    mx = (1 << bd) - 1
    out = []
    for t in range(frames):
        y = gen_luma(kind, h, w, bd, t, seed)
        r = _rng(seed + 77 + t)
        mid = 1 << (bd - 1)
        u = np.clip(mid + r.normal(0, 3 << (bd - 8), (ch, cw)) +
                    (np.arange(cw)[None] - cw / 2) * (1 << (bd - 8)) * 0.1, 0, mx)
        v = np.clip(mid - (np.arange(ch)[:, None] - ch / 2) * (1 << (bd - 8)) * 0.1
                    + 0 * u, 0, mx)
        dt = np.uint16 if bd > 8 else np.uint8
        out.append((y, u.round().astype(dt), v.round().astype(dt)))
    return out


def distort(clip, bd: int, strength: float, seed: int = 1, quant: int = 0):
    """Noise + optional quantisation (banding) applied to every plane."""
    mx = (1 << bd) - 1
    r = _rng(seed)
    out = []
    for fr in clip:
        pl = []
        for p in fr:
            q = p.astype(np.float64) + r.normal(0, strength, p.shape)
            if quant:
                q = np.floor(q / quant) * quant
            pl.append(np.clip(np.round(q), 0, mx).astype(p.dtype))
        out.append(tuple(pl))
    return out


# --------------------------------------------------------------------------- #
# libvmaf CAMBI
# --------------------------------------------------------------------------- #

def write_yuv(path, planes, bit_depth: int) -> None:
    """Raw planar frames (vmaf's y4m reader stops at 12 bits)."""
    dt = np.uint8 if bit_depth <= 8 else np.dtype("<u2")
    with open(path, "wb") as fh:
        for fr in planes:
            for p in fr:
                fh.write(np.ascontiguousarray(p.astype(dt)).tobytes())


def run_vmaf_cambi(ref_y4m, dist_y4m, workdir, options: Optional[Dict] = None,
                   threads: int = 1, raw: Optional[Tuple[int, int, str, int]] = None
                   ) -> Dict[str, List[float]]:
    """Per-frame ``{name: [values]}`` from ``vmaf --feature cambi=...``.

    ``raw=(w, h, "420"|"444", bit_depth)`` when the inputs are .yuv files.
    """
    opt = ""
    if options:
        opt = "=" + ":".join(f"{k}={v}" for k, v in options.items())
    out = Path(workdir) / f"vmaf_{os.getpid()}_{abs(hash((str(ref_y4m), str(dist_y4m), opt)))}.json"
    cmd = [VMAF, "-r", str(ref_y4m), "-d", str(dist_y4m), "--feature", "cambi" + opt,
           "--no_prediction", "--json", "-o", str(out), "--threads", str(threads), "-q"]
    if raw is not None:
        cmd += ["-w", str(raw[0]), "-h", str(raw[1]), "-p", raw[2], "-b", str(raw[3])]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"vmaf failed: {res.stderr[-2000:]}")
    doc = json.loads(out.read_text())
    out.unlink()
    vals: Dict[str, List[float]] = {}
    for fr in doc["frames"]:
        for k, v in fr["metrics"].items():
            vals.setdefault(k, []).append(float(v))
    return vals


# --------------------------------------------------------------------------- #
# ffmpeg XPSNR
# --------------------------------------------------------------------------- #

_STATS_RE = re.compile(r"XPSNR ([a-z]): *([-0-9.inf]+)")


def run_ffmpeg_xpsnr(ref_y4m, dist_y4m, workdir, fps: Optional[str] = None
                     ) -> Tuple[Dict[str, List[float]], Dict[str, List[float]], Dict[str, float]]:
    """``(per-frame stats-file values (4 dp), per-frame metadata (float32, 6 dp), averages)``.

    ffmpeg's first input is the "original" whose activity weights the error;
    the second is the reconstruction.
    """
    wd = Path(workdir)
    tag = f"{os.getpid()}_{abs(hash((str(ref_y4m), str(dist_y4m), fps)))}"
    stats = wd / f"xpsnr_{tag}.txt"
    meta = wd / f"xpsnr_meta_{tag}.txt"
    rate = []
    if fps:
        rate = ["-r", fps]
    cmd = [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error",
           *rate, "-i", str(ref_y4m), *rate, "-i", str(dist_y4m),
           "-lavfi", f"[0:v][1:v]xpsnr=stats_file={stats},metadata=mode=print:file={meta}",
           "-f", "null", "-"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {res.stderr[-2000:]}")
    per: Dict[str, List[float]] = {}
    avg: Dict[str, float] = {}
    text = stats.read_text()
    body, _, tail = text.partition("XPSNR average")
    for line in body.splitlines():
        for c, v in _STATS_RE.findall(line):
            per.setdefault(c, []).append(float(v))
    for c, v in re.findall(r" ([a-z]): *([-0-9.inf]+)", tail):
        avg[c] = float(v)
    m = re.search(r"minimum: *([-0-9.inf]+)", tail)
    if m:
        avg["min"] = float(m.group(1))
    md: Dict[str, List[float]] = {}
    for line in meta.read_text().splitlines():
        mm = re.match(r"lavfi\.xpsnr\.xpsnr\.([a-z])=([-0-9.inf]+)", line)
        if mm:
            md.setdefault(mm.group(1), []).append(float(mm.group(2)))
    stats.unlink()
    meta.unlink()
    return per, md, avg
