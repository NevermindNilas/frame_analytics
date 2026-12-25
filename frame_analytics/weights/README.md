# Bundled weights

`lpips_alex_v0.1.pt` — 9.4 MiB, float32, everything `fa.lpips()` needs. Built by
`tools/build_lpips_weights.py`; checked in rather than generated at install
time, because generating it needs `torchvision` and `lpips` and no CI runner
has either.

Two upstream pieces, neither modified beyond being sliced out and repacked:

| part | source | license |
|---|---|---|
| conv trunk, `features[:12]` | torchvision `AlexNet_Weights.IMAGENET1K_V1` | BSD-3-Clause, `LICENSE.torchvision` |
| five 1×1 calibration convs | `richzhang/PerceptualSimilarity`, `lpips/weights/v0.1/alex.pth` | BSD-2-Clause, `LICENSE.PerceptualSimilarity` |

Both licenses permit binary redistribution with the notice attached, which is
what the two `LICENSE.*` files in this directory are. They ship in the wheel and
the sdist. `frame_analytics` itself is Apache-2.0; these weights are not, and
the terms above travel with them.

## Why it is 9.4 MiB and not 233

The checkpoint torchvision downloads for AlexNet is 233 MiB, ~94% of which is
the fully-connected classifier head. LPIPS taps five post-ReLU activations out
of the conv trunk and never touches the head, so only `features[:12]` is kept —
2,469,696 parameters. The trailing `MaxPool2d` goes too, since no tap follows
it. The calibration weights are the other 1,152 numbers.

Stored float32. float16 would halve it and move the metric in roughly the
fourth decimal, which is the decimal papers print.

## What is deliberately absent

The VGG16 trunk (56 MiB). It is the variant used as a *training* loss; the one
reported as a *metric* — and the one the LPIPS authors recommend — is AlexNet.
Point `FA_LPIPS_WEIGHTS` at a blob of the same layout to supply your own.

## VMAF models

`vmaf/vmaf_float_v0.6.1.json`, `vmaf/vmaf_float_4k_v0.6.1.json` and
`vmaf/vmaf_float_v0.6.1neg.json` are the libvmaf float VMAF models, copied
unmodified from libvmaf's `model/` directory (Netflix/vmaf 3.2.1; also what
distributions install to `/usr/share/model`). They are read by
`fa.vmaf()`. License: BSD+Patent (BSD-2-Clause-Patent), Netflix, Inc. --
`LICENSE.vmaf`, which ships with them in the wheel and the sdist.

## ColorVideoVDP

`cvvdp/cvvdp_parameters.json`, `cvvdp/csf_lut_weber_fixed_size.json`,
`cvvdp/display_models.json` and `cvvdp/color_spaces.json` are the fitted
parameters, castleCSF sensitivity table and display descriptions of
ColorVideoVDP 0.5.8, copied unmodified from `pycvvdp/vvdp_data/`
(gfxdisp/ColorVideoVDP). They are read by `fa.cvvdp()`. License: MIT --
`LICENSE.cvvdp`, which ships with them in the wheel and the sdist.

## Butteraugli

No data, only a notice: `frame_analytics/butteraugli.py` is ported from
libjxl's `lib/jxl/butteraugli/butteraugli.cc`. License: BSD-3-Clause --
`LICENSE.libjxl`.
