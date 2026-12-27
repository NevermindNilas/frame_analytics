"""FFT root tables and call plans for the FSIM, SR-SIM and VSI kernels."""

from __future__ import annotations

import ctypes
import math

import torch

from . import _iqa_native


def roots(n: int, device: torch.device, r1: int = 0, dtype=torch.float32) -> torch.Tensor:
    """``exp(-2 pi i k / n)``, k < n, as ``(n, 2)`` reals. With ``r1`` laid
    out for a CUDA kernel of the two radices ``r1`` and ``r2 = n / r1``: the
    root of ``i * j`` at ``j * r2 + i``."""
    k = torch.arange(n, dtype=torch.float64)
    if r1:
        k = (torch.arange(r1).view(-1, 1) * torch.arange(n // r1)).reshape(-1).double()
    a = -2.0 * math.pi * k / n
    return torch.stack([a.cos(), a.sin()], dim=1).to(device=device, dtype=dtype)


class Plan:
    """Everything about a kernel call that depends on shapes and options only:
    ``head`` and ``tail`` are the arguments after the image pair and before
    the result. Calls with one plan differ in their pointers alone."""

    __slots__ = ("name", "sig", "args", "keep", "work_bytes")

    def __init__(self, name: str, sig: str, args: tuple):
        self.name = name
        self.args = tuple(a.data_ptr() if isinstance(a, torch.Tensor) else
                          ctypes.addressof(a) if isinstance(a, ctypes.Array) else a for a in args)
        self.keep = args
        self.sig = sig.replace(" ", "")
        self.work_bytes = -1

    def __call__(self, x: torch.Tensor, y: torch.Tensor, n: int) -> torch.Tensor:
        """Run for ``n`` image pairs; ``(n,)`` float64 scores."""
        out = torch.empty(n, dtype=torch.float64, device=x.device)
        if not x.is_cuda:
            _iqa_native.call(x, self.name, "pp" + self.sig + "p", x, y, *self.args, out)
            return out
        sig = "pp" + self.sig + "ppp"
        if self.work_bytes < 0:                # asked once: a graph capture never repeats it
            need = ctypes.c_int64(0)
            _iqa_native.call(x, self.name, sig, x, y, *self.args, out, None, ctypes.addressof(need))
            self.work_bytes = max(1, need.value)
        work = torch.empty(self.work_bytes, dtype=torch.uint8, device=x.device)
        _iqa_native.call(x, self.name, sig, x, y, *self.args, out, work, None)
        return out
