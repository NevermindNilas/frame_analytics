# Training

Every image metric is differentiable, and the SSIM family has a fused CUDA
backward rather than autograd over the portable path — which is where the memory goes:

```python
crit_ms = fa.MSSSIM(data_range=1.0)
crit_l1 = fa.L1()
loss = 0.84 * crit_ms.loss(pred, target) + 0.16 * crit_l1(pred, target)
loss.backward()
```

That mix is Zhao et al., *Loss Functions for Image Restoration with Neural
Networks* (2016) — the reason MS-SSIM is here at all. Both terms still reward
blur; add [LPIPS](metrics.md#lpips) if that matters for what you are training.

```python
loss = 0.84 * crit_ms.loss(pred, target) + 0.16 * crit_l1(pred, target) \
     + 0.10 * fa.LPIPS(data_range=1.0).loss(pred, target)
```

`fa.LPIPS` holds its 2.47M trunk weights as buffers, not parameters, so
`.parameters()` and `.state_dict()` are both empty: it cannot leak frozen
ImageNet weights into your optimiser or your checkpoint. The weights are also
shared process-wide per (trunk, device, dtype), so constructing several costs
nothing after the first.

MS-SSIM loss step, 1080p ×8, float32 RGB: **7.0 ms / 927 MiB** against
pytorch-msssim's 77.2 ms / 3763 MiB — **11× faster on 4.1× less memory**. The
fused backward recomputes the local moments instead of storing them, so nothing
full-resolution survives the forward pass at any of the five scales, and the
whole pyramid is one autograd node: each scale's pooling adjoint is folded into
the next-finer scale's backward kernel instead of running as its own pass.
Both figures include the 190 MiB gradient neither implementation can avoid;
see [Memory](performance.md#memory).

Gradients are verified two independent ways — against autograd over the portable
path, and against central differences on the float64 reference forward — both to
~1e-6 relative. The scalar-reduction backward issues no device→host sync, so it
does not stall the training pipeline.

Caveats:

- `GMSD.loss()` returns `1 − mean(GMS)`, not the deviation. `d√var/dvar` is
  unbounded as the variance goes to zero, which is exactly where a converging
  model lives; the mean is the well-behaved objective from the same map.
  `fa.gmsd()` still gives you the published metric.
- MS-SSIM's per-scale factors are clamped at zero, so on anti-correlated content
  the value **and its gradient** are exactly zero. Standard formulation, every
  implementation clamps — but MS-SSIM alone cannot pull a diverged model back.
  The L1 term above removes the dead zone.
- The native backward is CUDA, for float32, float16 and bfloat16 input — half
  frames are read as they are and get their gradient back in their own dtype,
  so a mixed-precision step pays no float32 copy (SSIM on float16 1080p ×8:
  4.0 ms / 657 MiB, against 51.5 ms / 4518 MiB through autograd). CPU,
  float64, uint8 and `downsample=True` fall back to autograd over the portable
  path.
- The fused SSIM and MS-SSIM backward is a kernel, not a graph, so
  `create_graph=True` (gradient penalties, HVPs, `torch.func.hessian`) raises
  rather than silently returning zeros; `GMSD.loss()` and the pixel losses
  support it. For a second derivative use `backend_hint="torch"` with
  `fa.set_compile_enabled(False)`.
- The gradients of the perceptual metrics (VIFp, IW-SSIM, NLPD, FSIM, MDSI,
  HaarPSI, FLIP, S-CIELAB, ...) run as `torch.compile`d regions; their native
  kernels only score. The price is paid once per input shape: the first
  VIFp/IW-SSIM loss step in a fresh process takes ~25-75 s on an RTX 3090.
  Inductor's on-disk cache makes later processes far cheaper. For a few
  gradients only, call `fa.set_compile_enabled(False)` first: the eager path
  gives the same numbers to float rounding, immediately.
