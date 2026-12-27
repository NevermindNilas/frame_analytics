"""CAMBI kernels against the portable path: the same bits on every device."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import frame_analytics as fa
from frame_analytics import _video_native as vn

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() and vn.load_cuda() is not None else [])
pytestmark = pytest.mark.skipif(vn.load_cpu() is None, reason="no native kernels")
U16 = getattr(torch, "uint16", None)


def picture(kind, n, h, w, bd, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    mx = (1 << bd) - 1
    f = np.arange(n)[:, None, None]
    if kind == "bands":        # smooth: nearly every pixel is masked
        x = 0.2 + 0.3 * np.hypot(xx - 0.4 * w - 5 * f, yy - 0.5 * h) / max(h, w)
    elif kind == "blocks":     # flat blocks of close levels: many short runs
        q = rng.integers(0, 40, (n, h // 9 + 1, w // 11 + 1))
        x = 0.3 + np.repeat(np.repeat(q, 9, 1), 11, 2)[:, :h, :w] / 1023.0
    elif kind == "mixed":      # sky above texture
        x = 0.5 + 0.1 * yy / h + 0.02 * f
        x = np.where(yy > 0.6 * h, 0.5 + 0.3 * rng.standard_normal((n, h, w)), x)
    else:                      # noise: nothing is masked
        x = rng.random((n, h, w))
    x = np.broadcast_to(x, (n, h, w))
    return torch.from_numpy(np.round(np.clip(x, 0, 1) * mx).astype(np.int32))[:, None]


def same(a, b):
    a, b = a.detach().cpu(), b.detach().cpu()
    assert a.dtype == b.dtype == torch.float64
    assert torch.equal(a, b), (a - b).abs().max()


def both(x, dev, **kw):
    kw = dict(reduction="none", **kw)
    same(fa.cambi(x.to(dev), backend="native", **kw), fa.cambi(x, backend="torch", **kw))


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kind", ["bands", "blocks", "mixed", "noise"])
def test_matches_portable_path(dev, kind):
    both(picture(kind, 2, 217, 331, 10), dev, bit_depth=10)
    both(picture(kind, 1, 233, 64, 8).to(torch.uint8), dev)


@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("kw", [dict(topk=1.0), dict(topk=0.01), dict(max_log_contrast=0),
                                dict(max_log_contrast=4), dict(eotf="pq", vis_lum_threshold=1.0),
                                dict(window_size=127), dict(window_size=15), dict(window_size=1),
                                dict(vis_lum_threshold=30, tvi_threshold=0.05),
                                dict(enc_width=300, enc_height=218),
                                dict(enc_bitdepth=8), dict(tvi_threshold=0.05)])
def test_options(dev, kw):
    both(picture("bands", 1, 240, 322, 10, 1), dev, bit_depth=10, **kw)


@pytest.mark.parametrize("dev", DEVICES)
def test_window_of_one_with_far_apart_levels(dev):
    # rows whose levels do not fit the kernel's tables, and no padding to walk back over
    both(picture("noise", 1, 220, 260, 10), dev, bit_depth=10, window_size=1)
    x = picture("bands", 1, 220, 260, 10)
    x[..., 130:] = (x[..., 130:] + 600).clamp(max=1023)
    both(x, dev, bit_depth=10, window_size=1)


@pytest.mark.parametrize("dev", DEVICES)
def test_bit_depths_and_dtypes_agree(dev):
    for bd in (8, 9, 10, 12, 16):
        x = picture("mixed", 2, 219, 257, bd, bd)
        want = fa.cambi(x, bit_depth=bd, reduction="none", backend="torch")
        xs = [x, x.float() / ((1 << bd) - 1)]
        if bd < 16:
            xs.append(x.to(torch.int16))
        if bd == 8:
            xs.append(x.to(torch.uint8))
        if U16 is not None:
            xs.append(torch.from_numpy(x.numpy().astype(np.uint16)))
        for t in xs:
            same(fa.cambi(t.to(dev), bit_depth=bd, reduction="none", backend="native"), want)


@pytest.mark.parametrize("dev", DEVICES)
def test_batch_equals_single_and_views(dev):
    x = torch.cat([picture(k, 2, 240, 301, 10, i) for i, k in enumerate(("bands", "noise", "blocks"))])
    x = x.to(torch.int16).to(dev)
    kw = dict(bit_depth=10, reduction="none", backend="native")
    whole = fa.cambi(x, **kw)
    same(whole, torch.cat([fa.cambi(x[i:i + 1], **kw) for i in range(6)]))
    pad = torch.full((6, 1, 250, 320), 77, dtype=torch.int16, device=dev)
    pad[..., 3:243, 5:306] = x
    same(fa.cambi(pad[..., 3:243, 5:306], **kw), whole)
    same(fa.cambi(x[::2], **kw), whole[::2])
    # columns that are not next to each other
    wide = torch.stack([x, x.flip(0)], -1).flatten(-2)
    same(fa.cambi(wide[..., ::2], **kw), whole)
    same(fa.cambi(x.mT.contiguous().mT, **kw), whole)
    same(fa.cambi(x, bit_depth=10), whole.mean())


@pytest.mark.parametrize("dev", DEVICES)
def test_full_reference_and_flat_frames(dev):
    r, d = picture("noise", 2, 216, 240, 10), picture("bands", 2, 216, 240, 10)
    got = fa.cambi_full_reference(r.to(dev), d.to(dev), bit_depth=10, reduction="none",
                                  return_components=True)
    want = fa.cambi_full_reference(r, d, bit_depth=10, reduction="none", return_components=True,
                                   backend="torch")
    for k in want:
        same(got[k], want[k])
    flat = torch.full((1, 1, 216, 300), 400, dtype=torch.int32)
    both(flat, dev, bit_depth=10)
    assert float(fa.cambi(flat.to(dev), bit_depth=10)) == 0.0


@pytest.mark.parametrize("dev", DEVICES)
def test_illegal_samples_are_refused(dev):
    x = picture("bands", 2, 240, 300, 10)
    x[1, 0, 239, 299] = 1024
    for t in (x, x.to(torch.int16), x.float() / 1023):
        with pytest.raises(ValueError):
            fa.cambi(t.to(dev), bit_depth=10)
        with pytest.raises(ValueError):     # the resize would skip that sample
            fa.cambi(t.to(dev), bit_depth=10, enc_width=290, enc_height=230)
    nan = x.float() / 1023
    nan[1, 0, 239, 299] = float("nan")
    for dt in (torch.float32, torch.float16, torch.float64):
        with pytest.raises(ValueError):
            fa.cambi(nan.to(dt).to(dev), bit_depth=10)
    x[1, 0, 239, 299] = -1
    with pytest.raises(ValueError):
        fa.cambi(x.to(torch.int16).to(dev), bit_depth=10)
