"""INT4 activations for the W4A4 matrix products (``--dit-quant w4a4``, ``--lq-proj-dtype int4``).

Every row is rotated in groups of 256 values by a Hadamard matrix, which spreads outliers over
the group (H256 = H16 x H16: two 16-wide tensor-core products), and gets one scale per group.
The Triton kernels here do that in the pass that computes the row, so that nothing in between
is written to memory:

* :func:`quantize_layernorm`: ``LayerNorm(a + gate * r)`` with the DiT's modulation. The rounding
  steps are those of the separate operations, but the statistics are summed in another order, so
  that rare values differ in the last bit.
* :func:`quantize_rows`: the values as they are, or through the FFN's GELU.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import torch

from .strict import fell_back

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None

GROUP = 256


@dataclass
class Int4Activation:
    """Rotated rows, two values per byte."""

    qdata: torch.Tensor   # [rows, features / 2] uint8 (element 2i in the low nibble)
    scale: torch.Tensor   # [rows, features / 256] float32
    shape: torch.Size     # shape of the unquantized activation


if triton is not None:

    @triton.jit
    def store_int4(r, q_ptr, s_ptr, row, rmask, g, K: tl.constexpr, BM: tl.constexpr):
        # r: [BM, 256] float32 rotated values of group g -> symmetric INT4 with
        # one scale per row, packed two per byte.
        amax = tl.max(tl.abs(r), axis=1)
        scale = tl.maximum(amax / 7.0, 1e-30)
        tl.store(s_ptr + row * (K // 256) + g, scale, mask=rmask)
        q = tl.clamp(tl.extra.cuda.libdevice.rint(r / scale[:, None]), -8.0, 7.0).to(tl.int32)
        low, high = tl.split(tl.reshape(q, (BM, 128, 2)))
        packed = ((low & 15) | ((high & 15) << 4)).to(tl.uint8)
        col = tl.arange(0, 128)
        tl.store(q_ptr + row[:, None] * (K // 2) + g * 128 + col[None, :], packed,
                 mask=rmask[:, None])

    @triton.jit
    def rotate256(z, h, BM: tl.constexpr):
        # z: [BM, 256] BF16 values; returns z @ kron(H16, H16) in float32, in
        # the original column order. The first product has exact BF16 terms,
        # the second takes the float32 partial sums as TF32.
        y = tl.dot(tl.reshape(z.to(tl.bfloat16), (BM * 16, 16)), h.to(tl.bfloat16))
        y = tl.permute(tl.reshape(y, (BM, 16, 16)), (0, 2, 1))
        y = tl.dot(tl.reshape(y, (BM * 16, 16)), h, input_precision="tf32")
        y = tl.permute(tl.reshape(y, (BM, 16, 16)), (0, 2, 1))
        return tl.reshape(y, (BM, 256))

    @triton.jit
    def _layernorm_kernel(
        x_ptr, x_stride, w_ptr, b_ptr, vec_ptr, shift_ptr, h_ptr, q_ptr, s_ptr,
        rows, eps, a_ptr, a_stride, r_ptr, r_stride, gate_ptr,
        K: tl.constexpr, BM: tl.constexpr, AFFINE: tl.constexpr, MODULATE: tl.constexpr,
        RESIDUAL: tl.constexpr, GATED: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        col = tl.arange(0, 256)
        hi = tl.arange(0, 16)
        h = tl.load(h_ptr + hi[:, None] * 16 + hi[None, :])
        dtype = x_ptr.dtype.element_ty
        # Two-pass float32 statistics (the row stays in L2 between passes).
        total = tl.zeros((BM,), tl.float32)
        for g in tl.static_range(K // 256):
            if RESIDUAL:
                # x = a + r as eager BF16/FP16 addition (float32 sum, one
                # rounding), written out for the caller and read back below.
                a = tl.load(a_ptr + row[:, None] * a_stride + g * 256 + col[None, :],
                            mask=rmask[:, None], other=0.0)
                r = tl.load(r_ptr + row[:, None] * r_stride + g * 256 + col[None, :],
                            mask=rmask[:, None], other=0.0)
                if GATED:
                    # fused_ops.gated_residual: rnd(a + rnd(gate * r))
                    gate = tl.load(gate_ptr + g * 256 + col)
                    r = (gate.to(tl.float32)[None, :] * r.to(tl.float32)).to(dtype)
                x = (a.to(tl.float32) + r.to(tl.float32)).to(dtype)
                tl.store(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :], x,
                         mask=rmask[:, None])
            else:
                x = tl.load(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :],
                            mask=rmask[:, None], other=0.0)
            total += tl.sum(x.to(tl.float32), axis=1)
        if RESIDUAL:
            # The later passes read the sum back; make every thread's stores
            # visible to the whole block (each block owns its rows).
            tl.debug_barrier()
        mean = total / K
        squares = tl.zeros((BM,), tl.float32)
        for g in tl.static_range(K // 256):
            x = tl.load(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :],
                        mask=rmask[:, None], other=0.0)
            d = x.to(tl.float32) - mean[:, None]
            squares += tl.sum(d * d, axis=1)
        rstd = tl.math.rsqrt(squares / K + eps)
        for g in tl.static_range(K // 256):
            x = tl.load(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :],
                        mask=rmask[:, None], other=0.0)
            # Eager LayerNorm: float32 normalize (and affine), one rounding.
            y = (x.to(tl.float32) - mean[:, None]) * rstd[:, None]
            if AFFINE:
                y = (y * tl.load(w_ptr + g * 256 + col).to(tl.float32)[None, :]
                     + tl.load(b_ptr + g * 256 + col).to(tl.float32)[None, :])
            y = y.to(dtype)
            if MODULATE:
                # fused_ops.modulate: rnd(rnd(y * (1 + scale)) + shift)
                y = (y.to(tl.float32) * tl.load(vec_ptr + g * 256 + col).to(tl.float32)[None, :]).to(dtype)
                y = (y.to(tl.float32) + tl.load(shift_ptr + g * 256 + col).to(tl.float32)[None, :]).to(dtype)
            store_int4(rotate256(y, h, BM), q_ptr, s_ptr, row, rmask, g, K, BM)

    @triton.jit
    def _rows_kernel(x_ptr, x_stride, h_ptr, q_ptr, s_ptr, rows,
                     K: tl.constexpr, BM: tl.constexpr, GELU: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        col = tl.arange(0, 256)
        hi = tl.arange(0, 16)
        h = tl.load(h_ptr + hi[:, None] * 16 + hi[None, :])
        for g in tl.range(0, K // 256):
            x = tl.load(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :],
                        mask=rmask[:, None], other=0.0)
            if GELU:
                # F.gelu(approximate="tanh") in float32, rounded to the input dtype.
                v = x.to(tl.float32)
                cube = v * v * v
                inner = 0.7978845608028654 * (v + 0.044715 * cube)
                y = 0.5 * v * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
                x = y.to(x_ptr.dtype.element_ty)
            store_int4(rotate256(x, h, BM), q_ptr, s_ptr, row, rmask, g, K, BM)


@lru_cache(maxsize=None)
def hadamard16(device: torch.device) -> torch.Tensor:
    """The normalized regular Hadamard matrix H16; ``kron(H16, H16)`` rotates the weights."""
    h4 = torch.ones(4, 4, device=device) - 2 * torch.eye(4, device=device).flip(0)
    return (torch.kron(h4, h4) / 4).contiguous()


def _outputs(rows: int, features: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    return (torch.empty((rows, features // 2), dtype=torch.uint8, device=device),
            torch.empty((rows, features // GROUP), dtype=torch.float32, device=device))


def _takes(x: torch.Tensor) -> bool:
    return (triton is not None and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)
            and x.shape[-1] % GROUP == 0 and x.stride(-1) == 1)


def quantize_layernorm(
    x: torch.Tensor,
    norm: torch.nn.LayerNorm,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> Int4Activation | None:
    """``norm(x)`` (``* (1 + scale) + shift`` when given), or None when the
    inputs are not supported (the caller then takes separate steps).

    With ``residual`` the input is ``x + residual``, computed like eager
    addition and also stored to ``out`` (same shape and dtype as ``x``), which
    saves the separate addition pass and one read of the sum; with ``gate`` as
    well it is ``x + gate * residual`` (as ``fused_ops.gated_residual``).
    Nothing is written when None is returned."""
    batch, rows, features = x.shape
    added = residual is not None
    affine = norm.weight is not None
    modulate = shift is not None
    factor = 1 + scale if modulate else None
    vectors = [v for v in (gate, shift, factor) if v is not None]
    if (
        not _takes(x) or batch != 1 or not rows or tuple(norm.normalized_shape) != (features,)
        or (affine and norm.bias is None)
        or (added and (out is None or any(
            v.shape != x.shape or v.dtype != x.dtype or v.stride(-1) != 1 for v in (residual, out))))
        or (gate is not None and not added)
        or any(v.numel() != features or v.dtype != x.dtype for v in vectors)
    ):
        fell_back("INT4 rows (LayerNorm)", x)
        return None
    gate, shift, factor = (None if v is None else v.reshape(-1).contiguous()
                           for v in (gate, shift, factor))
    qdata, scales = _outputs(rows, features, x.device)
    source = out if added else x
    block_rows = 8

    def given(value):  # Triton takes no None
        return x if value is None else value

    _layernorm_kernel[(triton.cdiv(rows, block_rows),)](
        source, source.stride(1), given(norm.weight), given(norm.bias), given(factor), given(shift),
        hadamard16(x.device), qdata, scales, rows, float(norm.eps),
        x, x.stride(1), given(residual), given(residual).stride(1), given(gate),
        K=features, BM=block_rows, AFFINE=affine, MODULATE=modulate,
        RESIDUAL=added, GATED=gate is not None, num_warps=4, enable_fp_fusion=False,
    )
    return Int4Activation(qdata, scales, x.shape)


def quantize_rows(x: torch.Tensor, gelu: bool = False) -> Int4Activation | None:
    """``x`` (any leading shape), or ``gelu_tanh(x)``; None when unsupported."""
    flat = x.reshape(-1, x.shape[-1])
    if not _takes(x) or not _takes(flat) or not flat.shape[0]:
        return None
    rows, features = flat.shape
    qdata, scales = _outputs(rows, features, x.device)
    block_rows = 4 if gelu else 8  # 4 is the fastest for the FFN's rows of 8960
    _rows_kernel[(triton.cdiv(rows, block_rows),)](
        flat, flat.stride(0), hadamard16(x.device), qdata, scales, rows,
        K=features, BM=block_rows, GELU=gelu, num_warps=4, enable_fp_fusion=False,
    )
    return Int4Activation(qdata, scales, x.shape)


__all__ = ["GROUP", "Int4Activation", "hadamard16", "quantize_layernorm", "quantize_rows"]
