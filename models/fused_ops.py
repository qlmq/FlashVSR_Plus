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

import sys
from functools import lru_cache

import torch

from .strict import fell_back

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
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


    @triton.jit
    def _square_kernel(x_ptr, out_ptr, rows, cols, x_row_stride, BLOCK: tl.constexpr):
        # float32(x) ** 2 (PyTorch's pow(2) is x * x) into a contiguous buffer.
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        mask = col < cols
        x = tl.load(x_ptr + row * x_row_stride + col, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * cols + col, x * x, mask=mask)

    @triton.jit
    def _rms_scale_kernel(
        x_ptr, rstd_ptr, w_ptr, out_ptr, rows, cols, x_row_stride, BLOCK: tl.constexpr,
    ):
        # rnd(rnd(float32(x) * rstd) * weight), the two roundings of eager RMSNorm.
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        mask = col < cols
        dtype = out_ptr.dtype.element_ty
        x = tl.load(x_ptr + row * x_row_stride + col, mask=mask, other=0.0).to(tl.float32)
        normalized = (x * tl.load(rstd_ptr + row)).to(dtype)
        weight = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_ptr + row * cols + col, (normalized.to(tl.float32) * weight).to(dtype),
                 mask=mask)


    @triton.jit
    def _torch_mean_rstd(x_ptr, row, rmask, x_row_stride, eps, factor,
                         COLS: tl.constexpr, BM: tl.constexpr):
        # rsqrt(mean(x^2) + eps) per row, as eager PyTorch computes it. The sum
        # of squares follows torch.mean's CUDA reduction order for contiguous
        # float32 rows (ATen Reduce.cuh, found and verified bitwise on torch
        # 2.15): one warp per row, lane l adds float4 number l + 32k into one
        # accumulator per vector slot, the four are added in order, then
        # shuffle-down with offsets 16, 8, 4, 2, 1 (tl.sum cannot fix the
        # tree, so the lanes are split and added explicitly); the mean is the
        # sum times float(rows) / float(rows * cols). rsqrt is libdevice's, as
        # torch's.
        lane = tl.arange(0, 32)
        slot = tl.arange(0, 4)
        base = x_ptr + row[:, None, None] * x_row_stride + lane[None, :, None] * 4 + slot[None, None, :]
        acc = tl.zeros((BM, 32, 4), tl.float32)
        for k in tl.static_range(COLS // 128):
            v = tl.load(base + k * 128, mask=rmask[:, None, None], other=0.0).to(tl.float32)
            acc = acc + v * v
        s02, s13 = tl.split(tl.reshape(acc, (BM, 32, 2, 2)))
        a0, a2 = tl.split(s02)
        a1, a3 = tl.split(s13)
        v = ((a0 + a1) + a2) + a3
        v = tl.permute(tl.reshape(v, (BM, 2, 16)), (0, 2, 1))
        lo, hi = tl.split(v)
        v = lo + hi
        v = tl.permute(tl.reshape(v, (BM, 2, 8)), (0, 2, 1))
        lo, hi = tl.split(v)
        v = lo + hi
        v = tl.permute(tl.reshape(v, (BM, 2, 4)), (0, 2, 1))
        lo, hi = tl.split(v)
        v = lo + hi
        v = tl.permute(tl.reshape(v, (BM, 2, 2)), (0, 2, 1))
        lo, hi = tl.split(v)
        v = lo + hi
        v = tl.permute(tl.reshape(v, (BM, 2, 1)), (0, 2, 1))
        lo, hi = tl.split(v)
        v = lo + hi
        return libdevice.rsqrt(tl.reshape(v, (BM,)) * factor + eps)

    @triton.jit
    def _rms_norm_onepass_kernel(
        x_ptr, w_ptr, out_ptr, rows, x_row_stride, eps, factor,
        COLS: tl.constexpr, BM: tl.constexpr,
    ):
        # Eager RMSNorm in one pass. The output repeats _rms_scale_kernel's
        # two roundings (the second read of x hits the cache).
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        rstd = _torch_mean_rstd(x_ptr, row, rmask, x_row_stride, eps, factor, COLS, BM)
        col = tl.arange(0, 128)
        dtype = out_ptr.dtype.element_ty
        for k in tl.static_range(COLS // 128):
            x = tl.load(x_ptr + row[:, None] * x_row_stride + k * 128 + col[None, :],
                        mask=rmask[:, None], other=0.0).to(tl.float32)
            normalized = (x * rstd[:, None]).to(dtype)
            w = tl.load(w_ptr + k * 128 + col).to(tl.float32)
            tl.store(out_ptr + row[:, None] * COLS + k * 128 + col[None, :],
                     (normalized.to(tl.float32) * w[None, :]).to(dtype), mask=rmask[:, None])

    @triton.jit
    def _rms_rstd_kernel(
        x_ptr, out_ptr, rows, x_row_stride, eps, factor,
        COLS: tl.constexpr, BM: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        rstd = _torch_mean_rstd(x_ptr, row, rmask, x_row_stride, eps, factor, COLS, BM)
        tl.store(out_ptr + row, rstd, mask=rmask)


@lru_cache(maxsize=None)
def _mean_factor(rows: int, cols: int) -> float:
    # MeanOps multiplies the sum by float(outputs) / float(inputs), both
    # rounded to float32 first.
    return float(torch.tensor(rows, dtype=torch.float32)
                 / torch.tensor(rows * cols, dtype=torch.float32))


def _rms_norm_onepass(x, weight, eps, rows, cols, stride) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    block_rows = 1 if rows < 65536 else 4
    _rms_norm_onepass_kernel[(triton.cdiv(rows, block_rows),)](
        x, weight, out, rows, stride, float(eps), _mean_factor(rows, cols),
        COLS=cols, BM=block_rows, num_warps=8, enable_fp_fusion=False,
    )
    return out


def _rms_norm_threepass(x, weight, eps, rows, cols, stride) -> torch.Tensor:
    block = triton.next_power_of_2(cols)
    squares = torch.empty(x.shape, dtype=torch.float32, device=x.device)
    _square_kernel[(rows,)](
        x, squares, rows, cols, stride, BLOCK=block, num_warps=4, enable_fp_fusion=False,
    )
    rstd = torch.rsqrt(squares.mean(dim=-1, keepdim=True) + eps)
    del squares
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _rms_scale_kernel[(rows,)](
        x, rstd, weight, out, rows, cols, stride, BLOCK=block, num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def _same_values(a: torch.Tensor, b: torch.Tensor) -> bool:
    return bool(((a == b) | (a.isnan() & b.isnan())).all())


_ONEPASS_OK: dict[tuple, bool] = {}


def _onepass_ok(x, weight, eps, rows, cols, stride) -> bool:
    """Whether the one-pass kernel reproduces the three-pass result.

    torch.mean's reduction order is an ATen implementation detail that may
    change with the PyTorch version. Each new shape is checked once on its
    first input (and each width also on an input with outliers); on a
    mismatch a warning is printed and the three-pass path stays in use.
    """
    key = (x.device, x.dtype, rows, cols)
    ok = _ONEPASS_OK.get(key)
    if ok is not None:
        return ok
    ok = _same_values(_rms_norm_onepass(x, weight, eps, rows, cols, stride),
                      _rms_norm_threepass(x, weight, eps, rows, cols, stride))
    probe_key = (x.device, x.dtype, None, cols)
    if ok and probe_key not in _ONEPASS_OK:
        generator = torch.Generator(device=x.device).manual_seed(0)
        probe = torch.randn(257, cols, device=x.device, generator=generator)
        probe *= torch.rand(257, 1, device=x.device, generator=generator) * 64
        probe[::7, ::13] *= 100
        probe = probe.to(x.dtype)
        _ONEPASS_OK[probe_key] = _same_values(
            _rms_norm_onepass(probe, weight, eps, 257, cols, cols),
            _rms_norm_threepass(probe, weight, eps, 257, cols, cols),
        )
    ok = ok and _ONEPASS_OK.get(probe_key, True)
    if not ok:
        print(
            f"[fused ops] one-pass RMSNorm differs from PyTorch's reduction "
            f"(torch {torch.__version__}, {rows}x{cols}); using the three-pass path",
            file=sys.stderr, flush=True,
        )
    _ONEPASS_OK[key] = ok
    return ok


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """Eager RMSNorm (``models.attention.RMSNorm``) fused, or None when
    unsupported.

    Widths that are a multiple of 128 run in one Triton pass that reproduces
    torch.mean's reduction order (checked per shape, see ``_onepass_ok``);
    others square and scale in two Triton passes with the mean and rsqrt
    left to PyTorch on the same float32 values. Both are bit-identical to
    eager, which needs about 7 passes over a float32 copy of the tensor.
    """
    if (
        triton is None or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype or x.shape[-1] > 16384 or not x.numel()
    ):
        fell_back("rms_norm", x)
        return None
    cols = x.shape[-1]
    try:
        rows_2d = x.view(-1, cols)
    except RuntimeError:
        fell_back("rms_norm", x)
        return None
    if rows_2d.stride(1) != 1:
        fell_back("rms_norm", x)
        return None
    rows = rows_2d.shape[0]
    stride = rows_2d.stride(0) if rows > 1 else cols
    if cols % 128 == 0 and _onepass_ok(x, weight, eps, rows, cols, stride):
        return _rms_norm_onepass(x, weight, eps, rows, cols, stride)
    return _rms_norm_threepass(x, weight, eps, rows, cols, stride)


def rms_row_scale(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor | None:
    """The per-row ``rsqrt(mean(x^2) + eps)`` of eager RMSNorm (float32
    ``[rows]``) for kernels that apply the norm while reading ``x``, with the
    roundings of :func:`rms_norm` (bit-identical to it). None when the one-pass
    RMSNorm does not take ``x`` (``[1, rows, cols]``)."""
    if (
        triton is None or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype or x.ndim != 3 or x.shape[0] != 1 or x.stride(-1) != 1
        or x.shape[-1] % 128 or x.shape[-1] > 16384 or x.shape[1] < 2
    ):
        return None
    rows, cols = x.shape[1:]
    stride = x.stride(1)
    if not _onepass_ok(x, weight, eps, rows, cols, stride):
        return None
    out = torch.empty(rows, dtype=torch.float32, device=x.device)
    block_rows = 1 if rows < 65536 else 4
    _rms_rstd_kernel[(triton.cdiv(rows, block_rows),)](
        x, out, rows, stride, float(eps), _mean_factor(rows, cols),
        COLS=cols, BM=block_rows, num_warps=8, enable_fp_fusion=False,
    )
    return out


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
    fell_back("modulate", x)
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
    fell_back("gated_residual", x)
    result = x + gate * y
    if out is not None:
        out.copy_(result)
        return out
    return result


__all__ = ["gated_residual", "modulate", "rms_norm", "rms_row_scale"]
