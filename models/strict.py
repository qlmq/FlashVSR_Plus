"""Find fused kernels that quietly hand their work back to eager PyTorch.

The Triton kernels fall back to the eager code for inputs they cannot take.
The output stays right, so only the speed tells: one missing ``contiguous()``
(a transposed residual) once switched off every fused kernel of the DiT.
With FLASHVSR_STRICT_FUSED=1 each such fallback on the GPU is printed once
per kernel and input layout; with FLASHVSR_STRICT_FUSED=error it raises. For
checks during development; off by default.
"""

from __future__ import annotations

import os
import sys

import torch

_SEEN: set[tuple] = set()


def fell_back(kernel: str, x: torch.Tensor) -> None:
    """Report that ``kernel`` left ``x`` (a GPU tensor) to the eager code."""
    mode = os.environ.get("FLASHVSR_STRICT_FUSED", "").strip().lower()
    if mode in ("", "0") or not x.is_cuda:
        return
    key = (kernel, tuple(x.shape), tuple(x.stride()), x.dtype)
    if key in _SEEN:
        return
    _SEEN.add(key)
    message = (f"fused kernel {kernel} not used: shape {tuple(x.shape)}, "
               f"stride {tuple(x.stride())}, {x.dtype}")
    if mode == "error":
        raise RuntimeError(message)
    print(f"[strict fused] {message}", file=sys.stderr, flush=True)


__all__ = ["fell_back"]
