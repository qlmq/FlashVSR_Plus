"""Bit-exact fused element-wise ops for the DiT block (Triton, optional).

PyTorch evaluates ``x * (1 + scale) + shift`` and ``x + gate * y`` on
BF16/FP16 tensors as two kernels, each computing in float32 and rounding its
result to the storage dtype. The kernels below do the same two roundings in
one pass over memory, so their outputs are bit-identical to eager PyTorch
while reading/writing the large token tensors once instead of twice.
Everything falls back to the eager expressions when Triton or CUDA is
unavailable or the layout is unsupported.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None


if triton is not None:

    @triton.jit
    def _modulate_residual_kernel(
        a_ptr, b_ptr, vec_ptr, shift_ptr, out_ptr,
        rows, tokens, channels,
        sab, san, sbb, sbn, sob, son, svb, ssb,
        BLOCK_R: tl.constexpr, BLOCK_C: tl.constexpr, GATED: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R).to(tl.int64)
        col = tl.program_id(1).to(tl.int64) * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        mask = (row < rows)[:, None] & (col < channels)[None, :]
        batch = row // tokens
        token = row % tokens
        dtype = out_ptr.dtype.element_ty
        a = tl.load(a_ptr + (batch * sab + token * san)[:, None] + col[None, :], mask=mask)
        vec = tl.load(vec_ptr + (batch * svb)[:, None] + col[None, :], mask=mask)
        if GATED:
            # out = a + rnd(vec * b)   (x + gate * y)
            b = tl.load(b_ptr + (batch * sbb + token * sbn)[:, None] + col[None, :], mask=mask)
            product = (vec.to(tl.float32) * b.to(tl.float32)).to(dtype)
            result = (a.to(tl.float32) + product.to(tl.float32)).to(dtype)
        else:
            # out = rnd(a * vec) + shift   (x * (1 + scale) + shift)
            shift = tl.load(shift_ptr + (batch * ssb)[:, None] + col[None, :], mask=mask)
            product = (a.to(tl.float32) * vec.to(tl.float32)).to(dtype)
            result = (product.to(tl.float32) + shift.to(tl.float32)).to(dtype)
        tl.store(out_ptr + (batch * sob + token * son)[:, None] + col[None, :], result, mask=mask)


def _rows_ok(value: torch.Tensor) -> bool:
    return value.ndim == 3 and value.stride(-1) == 1


def _vector_ok(value: torch.Tensor, like: torch.Tensor) -> bool:
    # Per-(batch, channel) vectors shaped [B or 1, 1, C], channel-contiguous.
    return (
        value.ndim == 3
        and value.shape[1] == 1
        and value.shape[2] == like.shape[2]
        and value.shape[0] in (1, like.shape[0])
        and value.stride(-1) == 1
        and value.dtype == like.dtype
        and value.device == like.device
    )


def _usable(x: torch.Tensor) -> bool:
    return (
        triton is not None
        and x.is_cuda
        and x.dtype in (torch.bfloat16, torch.float16)
        and _rows_ok(x)
    )


def _launch(a, b, vec, shift, out, gated: bool) -> torch.Tensor:
    batch, tokens, channels = a.shape
    rows = batch * tokens
    block_r, block_c = 16, 256
    grid = (triton.cdiv(rows, block_r), triton.cdiv(channels, block_c))
    vec_stride = vec.stride(0) if vec.shape[0] > 1 else 0
    shift_stride = 0 if shift is None or shift.shape[0] == 1 else shift.stride(0)
    _modulate_residual_kernel[grid](
        a, a if b is None else b, vec, vec if shift is None else shift, out,
        rows, tokens, channels,
        a.stride(0), a.stride(1),
        0 if b is None else b.stride(0), 0 if b is None else b.stride(1),
        out.stride(0), out.stride(1),
        vec_stride, shift_stride,
        BLOCK_R=block_r, BLOCK_C=block_c, GATED=gated,
        enable_fp_fusion=False,
    )
    return out


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """``x * (1 + scale) + shift`` (bit-identical to the eager expression)."""
    factor = 1 + scale
    if _usable(x) and _vector_ok(factor, x) and _vector_ok(shift, x):
        return _launch(x, None, factor, shift, torch.empty_like(x), gated=False)
    return x * factor + shift


def gated_residual(
    x: torch.Tensor, gate: torch.Tensor, y: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``x + gate * y`` (bit-identical), optionally written into ``out``."""
    if (
        _usable(x) and _rows_ok(y) and y.shape == x.shape and y.dtype == x.dtype
        and _vector_ok(gate, x)
        and (out is None or (_rows_ok(out) and out.shape == x.shape and out.dtype == x.dtype))
    ):
        return _launch(x, y, gate, None, torch.empty_like(x) if out is None else out, gated=True)
    result = x + gate * y
    if out is not None:
        out.copy_(result)
        return out
    return result


__all__ = ["modulate", "gated_residual"]
