"""Accuracy gate.

Every backend is checked against `frame_analytics.reference` (float64,
literal ssim_index.m) and against scikit-image's independently written
implementation. Nothing ships unless it is inside the tolerances printed here.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import frame_analytics as fa
from frame_analytics import reference as ref

# tolerance on the *scalar* SSIM/PSNR value. Both are means over >=10^5
# samples, so this is far tighter than the ~1e-3 spread the paper's own
# subjective-score fits operate at.
TOL_SSIM = 5e-6
TOL_MAP = 5e-5
TOL_PSNR = 1e-6

# LPIPS is a sum of five means over feature maps, so float32 gives up a few ULP
# more than a single-pass metric does. Anything approaching 1e-05 would mean
# TF32 convolutions have crept back in -- see perceptual._no_tf32.
TOL_LPIPS = 5e-7
TOL_LPIPS64 = 1e-8

# SSIMULACRA 2 is a 0..100 score, so these are absolute score points. float32
# costs ~1e-4 of a point; libjxl's own float32 recursive blur wobbles by ~0.1
# against exact arithmetic, so this is an order of magnitude inside the spread
# the reference implementation has with itself.
TOL_SSIMULACRA2 = 5e-3
TOL_SSIMULACRA2_64 = 1e-8

# Butteraugli's max-norm is one pixel of an unbounded map, hence the looser
# float32 figure; cvvdp is a 0..10 JOD score.
TOL_BUTTERAUGLI = 2e-4
TOL_BUTTERAUGLI64 = 1e-10
TOL_CVVDP = 5e-6
TOL_CVVDP64 = 1e-11

RNG = np.random.default_rng(0xC0FFEE)


def make_pair(h, w, kind="natural", noise=8.0, seed=0):
    rng = np.random.default_rng(seed)
    if kind == "natural":
        # low-frequency base + texture: behaves like a photograph for the
        # local-variance terms, unlike uniform noise
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        base = (
            110
            + 60 * np.sin(xx / 37.0) * np.cos(yy / 53.0)
            + 40 * np.sin((xx + yy) / 17.0)
            + 25 * rng.standard_normal((h, w))
        )
        base = np.clip(base, 0, 255)
    elif kind == "uniform":
        base = rng.integers(0, 256, (h, w)).astype(np.float64)
    elif kind == "flat":
        base = np.full((h, w), 128.0)
    else:
        raise ValueError(kind)
    dist = np.clip(base + noise * rng.standard_normal((h, w)), 0, 255)
    return base.round(), dist.round()


def report(name, got, want, tol):
    err = abs(got - want)
    ok = err <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<44} got={got:.12f} "
          f"ref={want:.12f} |err|={err:.3e} tol={tol:.0e}")
    return ok


def main():
    print("backend:", fa.backend_status())
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    ok = True

    cases = [
        (64, 64, "uniform", 20.0),
        (127, 233, "natural", 8.0),
        (256, 256, "natural", 3.0),
        (512, 384, "natural", 25.0),
        (720, 1280, "natural", 12.0),
        (33, 41, "flat", 5.0),
    ]

    for h, w, kind, noise in cases:
        a, b = make_pair(h, w, kind, noise, seed=h * w)
        ssim_ref, map_ref = ref.ssim_reference(a, b, 255.0, return_map=True)
        mse_ref = ref.mse_reference(a, b)
        psnr_ref = ref.psnr_reference(a, b, 255.0)

        # scikit-image, configured to match the paper exactly
        try:
            from skimage.metrics import structural_similarity
            sk = structural_similarity(a, b, data_range=255.0, gaussian_weights=True,
                                       sigma=1.5, use_sample_covariance=False)
            ok &= report(f"[{h}x{w} {kind}] skimage vs reference", sk, ssim_ref, TOL_SSIM)
        except Exception as exc:
            print("  skip skimage:", exc)

        for dev in devices:
            au8 = torch.as_tensor(a, dtype=torch.uint8, device=dev)
            bu8 = torch.as_tensor(b, dtype=torch.uint8, device=dev)
            af = torch.as_tensor(a, dtype=torch.float32, device=dev)
            bf = torch.as_tensor(b, dtype=torch.float32, device=dev)

            for hint in ("torch", "auto"):
                tag = f"[{h}x{w} {kind}] {dev}/{hint}"
                v = float(fa.ssim(au8, bu8, data_range=255.0, backend_hint=hint))
                ok &= report(f"{tag} ssim uint8", v, ssim_ref, TOL_SSIM)
                v = float(fa.ssim(af, bf, data_range=255.0, backend_hint=hint))
                ok &= report(f"{tag} ssim fp32", v, ssim_ref, TOL_SSIM)

                m = fa.ssim(au8, bu8, data_range=255.0, return_map=True,
                            backend_hint=hint)
                merr = float((m.squeeze().double().cpu() -
                              torch.from_numpy(map_ref)).abs().max())
                mok = merr <= TOL_MAP
                ok &= mok
                print(f"  {'PASS' if mok else 'FAIL'}  {tag} ssim map "
                      f"max|err|={merr:.3e} tol={TOL_MAP:.0e}")

            ok &= report(f"[{h}x{w} {kind}] {dev} mse uint8",
                         float(fa.mse(au8, bu8)), mse_ref, 1e-9)
            ok &= report(f"[{h}x{w} {kind}] {dev} psnr uint8",
                         float(fa.psnr(au8, bu8)), psnr_ref, TOL_PSNR)

    # -- training metrics ------------------------------------------------- #
    print("\n  -- MS-SSIM / GMSD / pixel losses --")
    for h, w, kind, noise in [(200, 232, "natural", 8.0),
                              (257, 193, "natural", 20.0),
                              (176, 176, "uniform", 12.0)]:
        a, b = make_pair(h, w, kind, noise, seed=h + w)
        eps = (1e-6 * 255.0) ** 2
        want = {
            "ms_ssim": ref.ms_ssim_reference(a, b, 255.0),
            "gmsd": ref.gmsd_reference(a, b, 255.0, eps=eps),
            "l1": ref.l1_reference(a, b),
            "charbonnier": ref.charbonnier_reference(a, b),
            "huber": ref.huber_reference(a, b),
        }
        for dev in devices:
            x = torch.as_tensor(a, dtype=torch.uint8, device=dev)[None, None]
            y = torch.as_tensor(b, dtype=torch.uint8, device=dev)[None, None]
            for hint in ("torch", "auto"):
                tag = f"[{h}x{w} {kind}] {dev}/{hint}"
                got = {
                    "ms_ssim": float(fa.ms_ssim(x, y, data_range=255.0,
                                                backend_hint=hint)),
                    "gmsd": float(fa.gmsd(x, y, data_range=255.0,
                                          backend_hint=hint)),
                    "l1": float(fa.l1(x, y, backend_hint=hint)),
                    "charbonnier": float(fa.charbonnier(x, y, backend_hint=hint)),
                    "huber": float(fa.huber(x, y, backend_hint=hint)),
                }
                for k, v in got.items():
                    ok &= report(f"{tag} {k}", v, want[k],
                                 TOL_SSIM if k in ("ms_ssim", "gmsd") else 1e-6)

    # -- luma / border-crop reporting conventions -------------------------- #
    print("\n  -- Y-channel + crop_border (the SR reporting convention) --")
    rng = np.random.default_rng(99)
    rgb = rng.integers(0, 256, (3, 180, 220)).astype(np.float64)
    rgb2 = np.clip(rgb + 9 * rng.standard_normal((3, 180, 220)), 0, 255).round()
    for mode in ("bt601", "bt709", "matlab"):
        ya = ref.rgb_to_luma_reference(rgb, mode)
        yb = ref.rgb_to_luma_reference(rgb2, mode)
        for cb in (0, 4):
            la = ya[cb:ya.shape[0] - cb or None, cb:ya.shape[1] - cb or None]
            lb = yb[cb:yb.shape[0] - cb or None, cb:yb.shape[1] - cb or None]
            ws = ref.ssim_reference(la, lb, 255.0)
            wp = ref.psnr_reference(la, lb, 255.0)
            for dev in devices:
                xa = torch.as_tensor(rgb, dtype=torch.uint8, device=dev)[None]
                xb = torch.as_tensor(rgb2, dtype=torch.uint8, device=dev)[None]
                tag = f"[{mode} crop={cb}] {dev}"
                ok &= report(f"{tag} Y-SSIM",
                             float(fa.ssim(xa, xb, data_range=255.0, luma=mode,
                                           crop_border=cb)), ws, TOL_SSIM)
                ok &= report(f"{tag} Y-PSNR",
                             float(fa.psnr(xa, xb, data_range=255.0, luma=mode,
                                           crop_border=cb)), wp, 1e-5)

    # batch / multichannel consistency
    print("\n  -- batch & channel handling --")
    a1, b1 = make_pair(200, 300, "natural", 6.0, seed=1)
    a2, b2 = make_pair(200, 300, "natural", 30.0, seed=2)
    r1 = ref.ssim_reference(a1, b1)
    r2 = ref.ssim_reference(a2, b2)
    for dev in devices:
        xa = torch.as_tensor(np.stack([a1, a2])[:, None], dtype=torch.uint8, device=dev)
        xb = torch.as_tensor(np.stack([b1, b2])[:, None], dtype=torch.uint8, device=dev)
        per = fa.ssim(xa, xb, data_range=255.0, reduction="none").double().cpu().numpy()
        ok &= report(f"{dev} batch[0]", float(per[0]), r1, TOL_SSIM)
        ok &= report(f"{dev} batch[1]", float(per[1]), r2, TOL_SSIM)
        ok &= report(f"{dev} batch mean", float(fa.ssim(xa, xb, data_range=255.0)),
                     0.5 * (r1 + r2), TOL_SSIM)
        # 2-channel image = mean of the two per-channel SSIMs
        ca = torch.as_tensor(np.stack([a1, a2])[None], dtype=torch.uint8, device=dev)
        cb = torch.as_tensor(np.stack([b1, b2])[None], dtype=torch.uint8, device=dev)
        ok &= report(f"{dev} 2-channel mean", float(fa.ssim(ca, cb, data_range=255.0)),
                     0.5 * (r1 + r2), TOL_SSIM)

    # LPIPS. Small patches on purpose: the reference forward is a tap-by-tap
    # float64 numpy convolution, and the point of it is independence from the
    # torch path, not speed.
    print("\n  -- LPIPS (vs the float64 reference forward) --")
    lp_rng = np.random.default_rng(0x1B1B5)
    w64 = ref.load_lpips_weights()
    for h, w in ((64, 64), (72, 96)):
        a3 = lp_rng.integers(0, 256, (1, 3, h, w)).astype(np.float64)
        b3 = np.clip(a3 + 24.0 * lp_rng.standard_normal((1, 3, h, w)), 0, 255).round()
        want = float(ref.lpips_reference(a3, b3, data_range=255.0, weights=w64)[0])
        for dev in devices:
            ta = torch.as_tensor(a3, dtype=torch.uint8, device=dev)
            tb = torch.as_tensor(b3, dtype=torch.uint8, device=dev)
            ok &= report(f"{dev} lpips {h}x{w} fp32",
                         float(fa.lpips(ta, tb, data_range=255.0)), want, TOL_LPIPS)
            ok &= report(f"{dev} lpips {h}x{w} fp64",
                         float(fa.lpips(ta.double(), tb.double(), data_range=255.0,
                                        dtype=torch.float64)), want, TOL_LPIPS64)

    # SSIMULACRA 2. The reference marches libjxl's recursive Gaussian sample by
    # sample in python, so these stay small; what is being checked is that the
    # 11-tap FIR the torch path convolves with really is that recursion.
    print("\n  -- SSIMULACRA 2 (vs the float64 reference) --")
    s2_rng = np.random.default_rng(0x5217)
    for h, w in ((64, 64), (81, 97)):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        base = 128 + 60 * np.sin(xx / 9.0) * np.cos(yy / 7.0)
        a4 = np.stack([np.clip(base + 30 * np.sin(xx / 23.0), 0, 255),
                       np.clip(base * 0.8 + 40, 0, 255),
                       np.clip(base * 1.1 - 10, 0, 255)]).round()
        b4 = np.clip(a4 + 6.0 * s2_rng.standard_normal(a4.shape), 0, 255).round()
        want = ref.ssimulacra2_reference(a4, b4, 255.0)
        for dev in devices:
            ta = torch.as_tensor(a4, dtype=torch.uint8, device=dev)
            tb = torch.as_tensor(b4, dtype=torch.uint8, device=dev)
            ok &= report(f"{dev} ssimulacra2 {h}x{w} fp32",
                         float(fa.ssimulacra2(ta, tb, data_range=255.0)),
                         want, TOL_SSIMULACRA2)
            ok &= report(f"{dev} ssimulacra2 {h}x{w} fp64",
                         float(fa.ssimulacra2(ta, tb, data_range=255.0,
                                              dtype=torch.float64)),
                         want, TOL_SSIMULACRA2_64)

    print("\n  -- Butteraugli and ColorVideoVDP (vs the float64 references) --")
    p_rng = np.random.default_rng(0xBAC0)
    for h, w in ((64, 64), (81, 97)):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        base = 128 + 60 * np.sin(xx / 9.0) * np.cos(yy / 7.0)
        a5 = np.stack([np.clip(base + 30 * np.sin(xx / 23.0), 0, 255),
                       np.clip(base * 0.8 + 40, 0, 255),
                       np.clip(base * 1.1 - 10, 0, 255)]).round()
        b5 = np.clip(a5 + 6.0 * p_rng.standard_normal(a5.shape), 0, 255).round()
        clip = [np.stack([np.roll(t, 2 * i, axis=2) for i in range(7)]) for t in (a5, b5)]
        dmap = ref.butteraugli_reference(a5, b5)
        want = {"butteraugli": dmap.max(),
                "butteraugli p3": ref.butteraugli_pnorm_reference(dmap),
                "cvvdp": ref.cvvdp_reference(a5, b5),
                "cvvdp clip": ref.cvvdp_reference(*clip, fps=24)}
        for dev in devices:
            ta, tb, ca, cb = (torch.as_tensor(t, dtype=torch.uint8, device=dev)
                              for t in (a5, b5, *clip))
            for bits, dt in ((32, torch.float32), (64, torch.float64)):
                got = {"butteraugli": fa.butteraugli(ta, tb, dtype=dt),
                       "butteraugli p3": fa.butteraugli(ta, tb, pnorm=3, dtype=dt),
                       "cvvdp": fa.cvvdp(ta, tb, dtype=dt),
                       "cvvdp clip": fa.cvvdp(ca, cb, fps=24, dtype=dt)}
                for k, v in got.items():
                    tol = ((TOL_BUTTERAUGLI, TOL_BUTTERAUGLI64) if k[0] == "b"
                           else (TOL_CVVDP, TOL_CVVDP64))[bits == 64]
                    ok &= report(f"{dev} {k} {h}x{w} fp{bits}", float(v), float(want[k]), tol)

    # identity
    print("\n  -- degenerate cases --")
    for dev in devices:
        z = torch.randint(0, 256, (1, 1, 128, 128), dtype=torch.uint8, device=dev)
        ok &= report(f"{dev} ssim(x,x)", float(fa.ssim(z, z, data_range=255.0)), 1.0, 1e-6)
        ok &= report(f"{dev} mse(x,x)", float(fa.mse(z, z)), 0.0, 0.0)
        p = float(fa.psnr(z, z))
        good = p == float("inf")
        ok &= good
        print(f"  {'PASS' if good else 'FAIL'}  {dev} psnr(x,x) = {p}")

    print("\n" + ("ALL CHECKS PASSED" if ok else "*** FAILURES PRESENT ***"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
