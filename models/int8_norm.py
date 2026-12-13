"""LayerNorm (+modulation) fused into the INT8 activation quantizer.

With ``--dit-quant int8`` every DiT Linear quantizes its input on the fly: comfy-kitchen
rotates each row in groups of 256 with a Hadamard matrix (ConvRot) and
quantizes it to INT8 with one scale per row. Three of those inputs are
``LayerNorm(x)`` (cross-attention), ``modulate(LayerNorm(x))`` (self-attention
Q/K/V and the FFN), which PyTorch computes as separate passes over the token
tensor. :func:`quantize_layernorm` does LayerNorm, modulation, rotation and
quantization in one Triton kernel and returns an :class:`Int8Activation`;
:class:`models.fast_paths.Int8Linear` then runs only the GEMM.

The LayerNorm and modulation keep the eager rounding steps (float32 math,
BF16 results), but the statistics are summed in a different order. The
rotation is exact on BF16 inputs (H256 = H16 x H16, applied as two 16-wide
tensor-core products: BF16 then TF32), where comfy-kitchen rounds on the
way; against a float64 reference 99.3% of the INT8 values match, versus
91.3% for the unfused path. The output is therefore not bit-identical.

:func:`quantize_gelu` does the same for the FFN's second Linear, whose input
is GELU(tanh) of the first one's output (comfy-kitchen applies it inside its
quantizer): float32 GELU rounded to BF16 like eager ``F.gelu``, then the
exact rotation. For a 4K tile (46080 x 8960) the kernel takes 2.8 ms instead
of 3.9 ms, and 99.4% of the INT8 values match a float64 reference, versus
90.6%. With the GPU at its power limit the fps does not change.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .strict import fell_back

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None

GROUP = 256
_BLOCK_ROWS = 8


@dataclass
class Int8Activation:
    """A row-wise INT8 activation, ConvRot-rotated, with its original shape."""

    qdata: torch.Tensor   # [rows, features] int8
    scale: torch.Tensor   # [rows, 1] float32
    shape: torch.Size     # shape of the unquantized activation


@dataclass
class Int4Activation:
    """INT4 activation for ``--dit-quant w4a4``: rotated like Int8Activation,
    one scale per row and group of 256 values, two values per byte."""

    qdata: torch.Tensor   # [rows, features / 2] uint8 (element 2i in the low nibble)
    scale: torch.Tensor   # [rows, features / 256] float32
    shape: torch.Size     # shape of the unquantized activation


if triton is not None:

    @triton.jit
    def _store_int4(r, q_ptr, s_ptr, row, rmask, g, K: tl.constexpr, BM: tl.constexpr):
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
    def _rotate256(z, h, BM: tl.constexpr):
        # z: [BM, 256] BF16 values; returns z @ kron(H16, H16) in float32, in
        # the original column order. The first product has exact BF16 terms,
        # the second takes the float32 partial sums as TF32.
        y = tl.dot(tl.reshape(z.to(tl.bfloat16), (BM * 16, 16)), h.to(tl.bfloat16))
        y = tl.permute(tl.reshape(y, (BM, 16, 16)), (0, 2, 1))
        y = tl.dot(tl.reshape(y, (BM * 16, 16)), h, input_precision="tf32")
        y = tl.permute(tl.reshape(y, (BM, 16, 16)), (0, 2, 1))
        return tl.reshape(y, (BM, 256))

    @triton.jit
    def _normalized_group(
        x_ptr, x_stride, w_ptr, b_ptr, vec_ptr, shift_ptr, row, rmask, col, g, mean, rstd,
        AFFINE: tl.constexpr, MODULATE: tl.constexpr,
    ):
        dtype = x_ptr.dtype.element_ty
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
        return y

    @triton.jit
    def _layernorm_quantize_kernel(
        x_ptr, x_stride, w_ptr, b_ptr, vec_ptr, shift_ptr, h_ptr, q_ptr, s_ptr,
        rows, eps, a_ptr, a_stride, r_ptr, r_stride, gate_ptr,
        K: tl.constexpr, BM: tl.constexpr, AFFINE: tl.constexpr, MODULATE: tl.constexpr,
        RESIDUAL: tl.constexpr, GATED: tl.constexpr, BITS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        col = tl.arange(0, 256)
        hi = tl.arange(0, 16)
        h = tl.load(h_ptr + hi[:, None] * 16 + hi[None, :])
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
                    r = (gate.to(tl.float32)[None, :] * r.to(tl.float32)).to(x_ptr.dtype.element_ty)
                x = (a.to(tl.float32) + r.to(tl.float32)).to(x_ptr.dtype.element_ty)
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
        if BITS == 4:
            # One scale per group: quantize each group as it is rotated.
            for g in tl.static_range(K // 256):
                y = _normalized_group(x_ptr, x_stride, w_ptr, b_ptr, vec_ptr, shift_ptr,
                                      row, rmask, col, g, mean, rstd, AFFINE, MODULATE)
                _store_int4(_rotate256(y, h, BM), q_ptr, s_ptr, row, rmask, g, K, BM)
        else:
            # Row absmax of the rotated values, then quantize (rotation recomputed).
            amax = tl.zeros((BM,), tl.float32)
            for g in tl.static_range(K // 256):
                y = _normalized_group(x_ptr, x_stride, w_ptr, b_ptr, vec_ptr, shift_ptr,
                                      row, rmask, col, g, mean, rstd, AFFINE, MODULATE)
                amax = tl.maximum(amax, tl.max(tl.abs(_rotate256(y, h, BM)), axis=1))
            scale = tl.maximum(amax / 127.0, 1e-30)
            tl.store(s_ptr + row, scale, mask=rmask)
            for g in tl.static_range(K // 256):
                y = _normalized_group(x_ptr, x_stride, w_ptr, b_ptr, vec_ptr, shift_ptr,
                                      row, rmask, col, g, mean, rstd, AFFINE, MODULATE)
                r = _rotate256(y, h, BM)
                q = tl.clamp(tl.extra.cuda.libdevice.rint(r / scale[:, None]), -128.0, 127.0)
                tl.store(q_ptr + row[:, None] * K + g * 256 + col[None, :], q.to(tl.int8),
                         mask=rmask[:, None])


    @triton.jit
    def _gelu_group(x_ptr, x_stride, row, rmask, col, g):
        x = tl.load(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :],
                    mask=rmask[:, None], other=0.0)
        # F.gelu(approximate="tanh") in float32, rounded to the input dtype.
        v = x.to(tl.float32)
        cube = v * v * v
        inner = 0.7978845608028654 * (v + 0.044715 * cube)
        y = 0.5 * v * (1.0 + tl.extra.cuda.libdevice.tanh(inner))
        return y.to(x_ptr.dtype.element_ty)

    @triton.jit
    def _gelu_quantize_kernel(
        x_ptr, x_stride, h_ptr, q_ptr, s_ptr, rows,
        K: tl.constexpr, BM: tl.constexpr, BITS: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        col = tl.arange(0, 256)
        hi = tl.arange(0, 16)
        h = tl.load(h_ptr + hi[:, None] * 16 + hi[None, :])
        if BITS == 4:
            for g in tl.range(0, K // 256):
                y = _gelu_group(x_ptr, x_stride, row, rmask, col, g)
                _store_int4(_rotate256(y, h, BM), q_ptr, s_ptr, row, rmask, g, K, BM)
        else:
            # Row absmax of the rotated values, then quantize (GELU and rotation
            # recomputed; the rows are still in L2).
            amax = tl.zeros((BM,), tl.float32)
            for g in tl.range(0, K // 256):
                y = _gelu_group(x_ptr, x_stride, row, rmask, col, g)
                amax = tl.maximum(amax, tl.max(tl.abs(_rotate256(y, h, BM)), axis=1))
            scale = tl.maximum(amax / 127.0, 1e-30)
            tl.store(s_ptr + row, scale, mask=rmask)
            for g in tl.range(0, K // 256):
                y = _gelu_group(x_ptr, x_stride, row, rmask, col, g)
                r = _rotate256(y, h, BM)
                q = tl.clamp(tl.extra.cuda.libdevice.rint(r / scale[:, None]), -128.0, 127.0)
                tl.store(q_ptr + row[:, None] * K + g * 256 + col[None, :], q.to(tl.int8),
                         mask=rmask[:, None])


if triton is not None:

    @triton.jit
    def _rows_int4_kernel(x_ptr, x_stride, h_ptr, q_ptr, s_ptr, rows,
                          K: tl.constexpr, BM: tl.constexpr):
        row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM).to(tl.int64)
        rmask = row < rows
        col = tl.arange(0, 256)
        hi = tl.arange(0, 16)
        h = tl.load(h_ptr + hi[:, None] * 16 + hi[None, :])
        for g in tl.range(0, K // 256):
            x = tl.load(x_ptr + row[:, None] * x_stride + g * 256 + col[None, :],
                        mask=rmask[:, None], other=0.0)
            _store_int4(_rotate256(x, h, BM), q_ptr, s_ptr, row, rmask, g, K, BM)


_HADAMARD16: dict = {}


def _hadamard16(device: torch.device) -> torch.Tensor:
    h = _HADAMARD16.get(device)
    if h is None:
        from comfy_kitchen.tensor.int8_utils import _build_hadamard

        # kron(H16, H16) is comfy-kitchen's normalized regular H256.
        h = _build_hadamard(16, device=device, dtype=torch.float32).contiguous()
        _HADAMARD16[device] = h
    return h


def quantize_layernorm(
    x: torch.Tensor,
    norm: torch.nn.LayerNorm,
    shift: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    *,
    residual: torch.Tensor | None = None,
    gate: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    bits: int = 8,
) -> Int8Activation | Int4Activation | None:
    """``norm(x)`` (``* (1 + scale) + shift`` when given) as an Int8Activation,
    or None when the inputs are not supported (the caller falls back).

    With ``residual`` the input is ``x + residual``, computed like eager
    addition and also stored to ``out`` (same shape and dtype as ``x``), which
    saves the separate addition pass and one read of the sum; with ``gate`` as
    well it is ``x + gate * residual`` (as ``fused_ops.gated_residual``).
    Nothing is written when None is returned. ``bits=4`` returns an
    Int4Activation (``--dit-quant w4a4``)."""
    if triton is None or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        fell_back("quantize_layernorm", x)
        return None
    batch, tokens, features = x.shape
    if batch != 1 or features % GROUP or x.stride(-1) != 1 or tuple(norm.normalized_shape) != (features,):
        fell_back("quantize_layernorm", x)
        return None
    use_residual = residual is not None
    if use_residual and (
        out is None or residual.shape != x.shape or out.shape != x.shape
        or residual.dtype != x.dtype or out.dtype != x.dtype
        or residual.stride(-1) != 1 or out.stride(-1) != 1
    ):
        fell_back("quantize_layernorm", x)
        return None
    if gate is not None:
        if not use_residual or gate.dtype != x.dtype or gate.numel() != features:
            fell_back("quantize_layernorm", x)
            return None
        gate = gate.reshape(-1).contiguous()
    affine = norm.weight is not None
    if affine and norm.bias is None:
        fell_back("quantize_layernorm", x)
        return None
    modulate = shift is not None
    if modulate:
        vec = (1 + scale).reshape(-1)
        shift = shift.reshape(-1)
        if vec.numel() != features or shift.numel() != features or vec.dtype != x.dtype:
            fell_back("quantize_layernorm", x)
            return None
    rows = tokens
    qdata, row_scale = _quantized_buffers(rows, features, bits, x.device)
    if rows:
        source = out if use_residual else x
        _layernorm_quantize_kernel[(triton.cdiv(rows, _BLOCK_ROWS),)](
            source, source.stride(1),
            norm.weight if affine else x, norm.bias if affine else x,
            vec if modulate else x, shift if modulate else x,
            _hadamard16(x.device), qdata, row_scale, rows, float(norm.eps),
            x, x.stride(1), residual if use_residual else x,
            residual.stride(1) if use_residual else x.stride(1),
            gate if gate is not None else x,
            K=features, BM=_BLOCK_ROWS, AFFINE=affine, MODULATE=modulate,
            RESIDUAL=use_residual, GATED=gate is not None, BITS=bits, num_warps=4,
            enable_fp_fusion=False,
        )
    if bits == 4:
        return Int4Activation(qdata, row_scale, x.shape)
    return Int8Activation(qdata, row_scale, x.shape)


def _quantized_buffers(rows: int, features: int, bits: int, device):
    if bits == 4:
        return (torch.empty((rows, features // 2), dtype=torch.uint8, device=device),
                torch.empty((rows, features // GROUP), dtype=torch.float32, device=device))
    return (torch.empty((rows, features), dtype=torch.int8, device=device),
            torch.empty((rows, 1), dtype=torch.float32, device=device))


def quantize_rows_int4(x: torch.Tensor) -> Int4Activation | None:
    """``x`` (any leading shape) as an Int4Activation, or None when unsupported."""
    if triton is None or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return None
    features = x.shape[-1]
    if features % GROUP or x.stride(-1) != 1:
        return None
    flat = x.reshape(-1, features)
    if flat.stride(-1) != 1:
        return None
    rows = flat.shape[0]
    qdata, scale = _quantized_buffers(rows, features, 4, x.device)
    if rows:
        _rows_int4_kernel[(triton.cdiv(rows, _BLOCK_ROWS),)](
            flat, flat.stride(0), _hadamard16(x.device), qdata, scale, rows,
            K=features, BM=_BLOCK_ROWS, num_warps=4, enable_fp_fusion=False,
        )
    return Int4Activation(qdata, scale, x.shape)


def quantize_gelu(x: torch.Tensor, bits: int = 8) -> Int8Activation | Int4Activation | None:
    """``gelu_tanh(x)`` as an Int8Activation (Int4Activation with ``bits=4``),
    or None when unsupported."""
    if triton is None or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        fell_back("quantize_gelu", x)
        return None
    features = x.shape[-1]
    if features % GROUP or x.stride(-1) != 1:
        fell_back("quantize_gelu", x)
        return None
    flat = x.reshape(-1, features)
    if flat.stride(-1) != 1:
        fell_back("quantize_gelu", x)
        return None
    rows = flat.shape[0]
    qdata, row_scale = _quantized_buffers(rows, features, bits, x.device)
    if rows:
        block_rows = 4  # fastest for 8960-wide rows on an RTX 4070 Ti Super
        _gelu_quantize_kernel[(triton.cdiv(rows, block_rows),)](
            flat, flat.stride(0), _hadamard16(x.device), qdata, row_scale, rows,
            K=features, BM=block_rows, BITS=bits, num_warps=4, enable_fp_fusion=False,
        )
    if bits == 4:
        return Int4Activation(qdata, row_scale, x.shape)
    return Int8Activation(qdata, row_scale, x.shape)


def int8_gemm(activation: Int8Activation, weight: torch.Tensor, weight_scale: torch.Tensor,
              bias: torch.Tensor | None, out_dtype: torch.dtype) -> torch.Tensor:
    """comfy-kitchen's CUTLASS INT8 GEMM + dequantization on a quantized input
    (the same kernel ``int8_linear`` runs after its own quantizer)."""
    from comfy_kitchen.backends import cuda as ckc

    x = activation.qdata
    rows, _ = x.shape
    n = weight.shape[0]
    device = x.device
    out = torch.empty((rows, n), dtype=out_dtype, device=device)
    scale = ckc._int8_weight_scale_arg(weight_scale, device)
    scale = scale if scale.numel() == n else scale.expand(n).contiguous()
    bias_arg = (ckc._gemm_vector_arg(bias, device, out_dtype) if bias is not None
                else ckc._empty_cuda_tensor(device, out_dtype))
    ok = ckc._C.cutlass_int8_dequant(
        ckc._wrap_for_dlpack(x), ckc._wrap_for_dlpack(weight),
        ckc._wrap_for_dlpack(activation.scale), ckc._wrap_for_dlpack(scale),
        ckc._wrap_for_dlpack(bias_arg), ckc._wrap_for_dlpack(out),
        ckc.DTYPE_TO_CODE[out_dtype], torch.cuda.current_stream(device).cuda_stream,
    )
    if not ok:
        raise RuntimeError("comfy-kitchen CUTLASS INT8 GEMM rejected the shape")
    return out.reshape(*activation.shape[:-1], n)


# Largest relative difference (Frobenius) between a layer's output from a
# fused quantizer and from the eager input it replaces. They differ only by
# rounding (INT8 below 0.01, INT4 below 1e-4 on random layers); a wrong
# rotation, scale or bias gives about 1.
PROBE_LIMIT = {8: 0.05, 4: 0.05}


@torch.no_grad()
def _probe(block, bits: int) -> str | None:
    """Check on small inputs that the fused quantizers feed this block's
    layers like the eager LayerNorm / GELU + the layer's own quantizer do,
    and for INT8 that the direct GEMM reproduces int8_linear. The rotation
    comes from a private comfy-kitchen function: INT8 compares it with the one
    in the layer's weights, W4A4 (which rotates its weights with it too) only
    needs it to be orthogonal."""
    try:
        layer = block.cross_attn.q
        weight = layer.weight_int4 if bits == 4 else layer.weight_int8
        device, dtype = weight.device, layer.out_dtype
        generator = torch.Generator(device=device).manual_seed(0)

        def sample(features: int, scale: float = 1.0) -> torch.Tensor:
            return (scale * torch.randn(1, 64, features, device=device, generator=generator)).to(dtype)

        rotation = _hadamard16(device)
        identity = torch.eye(16, device=device)
        if rotation.shape != (16, 16) or not torch.allclose(rotation @ rotation.T, identity, atol=1e-5):
            return "comfy-kitchen's Hadamard matrix is not an orthogonal 16x16 one"
        x = sample(layer.in_features, 3.0)
        if bits == 8:
            from comfy_kitchen.backends import cuda as ckc

            qdata, row_scale = ckc.quantize_int8_rowwise_convrot64(x.reshape(64, -1), GROUP)
            direct = int8_gemm(Int8Activation(qdata, row_scale, x.shape), layer.weight_int8,
                               layer.weight_scale, layer.bias, layer.out_dtype)
            if not torch.equal(direct, layer(x)):
                return "direct INT8 GEMM differs from int8_linear"
        shift, scale = (sample(layer.in_features, 0.3)[:, :1] for _ in range(2))
        hidden = sample(block.ffn.down.in_features)
        checks = (
            ("LayerNorm", layer, quantize_layernorm(x, block.norm3, bits=bits),
             lambda: layer(block.norm3(x))),
            ("LayerNorm + modulation", layer,
             quantize_layernorm(x, block.norm1, shift, scale, bits=bits),
             lambda: layer(block.norm1(x) * (1 + scale) + shift)),
            ("GELU", block.ffn.down, quantize_gelu(hidden, bits=bits),
             lambda: block.ffn.down(hidden, input_act="gelu_tanh")),
        )
        for name, target, activation, eager in checks:
            if activation is None:
                return f"the fused {name} quantizer does not take the layer's input"
            expected = eager().float()
            error = float((target(activation).float() - expected).norm() / expected.norm())
            if not error < PROBE_LIMIT[bits]:
                return f"the fused {name} quantizer is off by {error:.3f} (relative)"
    except Exception as error:  # private comfy-kitchen API: be defensive
        return f"{type(error).__name__}: {error}"
    return None


@torch.no_grad()
def enable_exact_int8_inputs(dit: torch.nn.Module) -> bool:
    """Let the INT8 Linear layers of every DiT block take activations that
    models.row_quant has quantized (with comfy-kitchen's exact bits), so that
    residuals, LayerNorm, modulation and quantization run in one pass. Off
    (False) when a layer does not qualify or the direct GEMM does not
    reproduce ``int8_linear``."""
    from .fast_paths import Int8Linear, QuantizedGeluFfn

    blocks = list(getattr(dit, "blocks", ()))

    def layers(block):
        ffn = block.ffn
        return (getattr(block.self_attn, "qkv_fused", None), block.cross_attn.q,
                *((ffn.up, ffn.down) if isinstance(ffn, QuantizedGeluFfn) else (None,)))

    if not blocks or not all(
        isinstance(layer, Int8Linear) and layer.convrot and layer.out_dtype == torch.bfloat16
        for block in blocks for layer in layers(block)
    ):
        return False
    try:
        from comfy_kitchen.backends import cuda as ckc

        generator = torch.Generator(device=blocks[0].cross_attn.q.weight_int8.device).manual_seed(0)
        for layer in layers(blocks[0]):
            x = torch.randn(64, layer.in_features, device=generator.device, generator=generator)
            x = x.to(layer.out_dtype)
            activation = Int8Activation(*ckc.quantize_int8_rowwise_convrot64(x, GROUP), x.shape)
            if not torch.equal(layer(activation), layer(x)):
                return False
    except Exception:  # private comfy-kitchen API: be defensive
        return False
    for block in blocks:
        block.exact_int8_inputs = True
        block.ffn.exact_gelu_quantize = True
    return True


def enable_int8_layernorm_fusion(dit: torch.nn.Module) -> str | None:
    """Fuse LayerNorm (+modulation) into the INT8 quantizer of every DiT block
    whose Linear layers are INT8. Returns None, or why it is not available."""
    from .fast_paths import Int4Linear, Int8Linear, QuantizedGeluFfn

    if triton is None:
        return "Triton is not available"
    blocks = list(getattr(dit, "blocks", ()))
    if any(isinstance(b.cross_attn.q, Int4Linear) for b in blocks):
        # --dit-quant w4a4: the same fusion with INT4 output.
        enabled = 0
        for block in blocks:
            if (
                isinstance(getattr(block.self_attn, "qkv_fused", None), Int4Linear)
                and isinstance(block.cross_attn.q, Int4Linear)
                and isinstance(block.ffn, QuantizedGeluFfn) and isinstance(block.ffn.up, Int4Linear)
            ):
                if not enabled:
                    problem = _probe(block, 4)
                    if problem:
                        return problem
                block.int8_layernorm_fusion = True
                block.quant_bits = 4
                enabled += 1
        return None if enabled else "no block qualifies"
    first = next((b for b in blocks if isinstance(b.cross_attn.q, Int8Linear)), None)
    if first is None:
        return "no INT8 DiT layers"
    if not first.cross_attn.q.convrot:
        return "ConvRot is off for these layers"
    enabled = 0
    for block in blocks:
        if (
            getattr(block.self_attn, "qkv_fused", None) is not None
            and isinstance(block.cross_attn.q, Int8Linear) and block.cross_attn.q.convrot
            and isinstance(block.ffn, QuantizedGeluFfn) and block.ffn.up.convrot
        ):
            if not enabled:
                problem = _probe(block, 8)
                if problem:
                    return problem
            block.int8_layernorm_fusion = True
            block.ffn.fused_gelu_quantize = True
            enabled += 1
    return None if enabled else "no block qualifies"


__all__ = [
    "Int4Activation", "Int8Activation", "quantize_rows_int4", "enable_exact_int8_inputs",
    "enable_int8_layernorm_fusion", "int8_gemm", "quantize_gelu",
    "quantize_layernorm",
]
