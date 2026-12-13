"""Opt-in speed-ups that change numerics slightly (not bit-identical).

* :func:`enable_fast_rmsnorm` runs RMSNorm as one fused Triton kernel per
  row block (its float32 sum order differs from eager, so rare elements
  differ by 1 BF16 ulp).
* :func:`convert_dit_linears_to_fp8` runs the DiT's large Linear layers as
  FP8 (e4m3) GEMMs with per-tensor scales via ``torch._scaled_mm``
  (Ada/Hopper). Each GEMM output has a few percent relative error, so the
  image quality visibly changes; experimental. The activation quantizer is
  comfy-kitchen's fused kernel when that package is installed.
* :func:`convert_dit_linears_to_int8` runs the same layers through
  comfy-kitchen's INT8 GEMM (per-channel weights, dynamic per-row
  activations, ConvRot Hadamard rotation); experimental.
* :func:`convert_dit_linears_to_w4a4` runs them as W4A4 GEMMs (INT4 weights
  and activations, models/int4_gemm.py); experimental, visibly less precise.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from . import fused_ops
from .strict import fell_back

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None

if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, rows, cols, x_row_stride, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        mask = col < cols
        x = tl.load(x_ptr + row * x_row_stride + col, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x * x, axis=0) / cols
        # Same rounding steps as the eager module: float32 normalize, cast to
        # the input dtype, then multiply by the weight in that dtype.
        normalized = (x * tl.math.rsqrt(mean + eps)).to(out_ptr.dtype.element_ty)
        weight = tl.load(w_ptr + col, mask=mask, other=0.0)
        out = (normalized.to(tl.float32) * weight.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * cols + col, out, mask=mask)


    @triton.jit
    def _rms_scale_kernel(x_ptr, out_ptr, cols, x_row_stride, eps, BLOCK: tl.constexpr):
        # The statistics of _rmsnorm_kernel (same reduction), rstd only.
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * x_row_stride + col, mask=col < cols, other=0.0).to(tl.float32)
        mean = tl.sum(x * x, axis=0) / cols
        tl.store(out_ptr + row, tl.math.rsqrt(mean + eps))


def rms_row_scale(norm, x: torch.Tensor) -> torch.Tensor | None:
    """The per-row ``rsqrt(mean(x^2) + eps)`` of ``norm`` (an RMSNorm, fast or
    not), for kernels that apply the norm while reading ``x`` (same values as
    ``norm(x)``). None when ``x`` is not supported."""
    from .attention import RMSNorm

    if RMSNorm.forward is not _fast_rmsnorm_forward:
        return fused_ops.rms_row_scale(x, norm.weight, norm.eps)
    if (
        triton is None or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16) or norm.weight.dtype != x.dtype
        or x.ndim != 3 or x.stride(-1) != 1 or x.shape[-1] > 16384
    ):
        return None
    batch, rows, cols = x.shape
    if batch != 1:
        return None
    out = torch.empty(rows, dtype=torch.float32, device=x.device)
    if rows:
        _rms_scale_kernel[(rows,)](
            x, out, cols, x.stride(1), norm.eps,
            BLOCK=triton.next_power_of_2(cols), num_warps=4, enable_fp_fusion=False,
        )
    return out


def _fast_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    weight = self.weight
    if (
        triton is None or not x.is_cuda
        or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype or x.shape[-1] > 16384
    ):
        fell_back("rms_norm (fast)", x)
        return _EAGER_RMSNORM_FORWARD(self, x)
    cols = x.shape[-1]
    # Rows may be strided (e.g. Q/K column slices of the fused QKV output);
    # the columns of a row must be contiguous.
    try:
        rows_2d = x.view(-1, cols)
    except RuntimeError:
        fell_back("rms_norm (fast)", x)
        return _EAGER_RMSNORM_FORWARD(self, x)
    if rows_2d.stride(1) != 1:
        fell_back("rms_norm (fast)", x)
        return _EAGER_RMSNORM_FORWARD(self, x)
    rows = rows_2d.shape[0]
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    if rows:
        _rmsnorm_kernel[(rows,)](
            x, weight, out, rows, cols, rows_2d.stride(0) if rows > 1 else cols, self.eps,
            BLOCK=triton.next_power_of_2(cols), num_warps=4,
            enable_fp_fusion=False,
        )
    return out


_EAGER_RMSNORM_FORWARD = None


def enable_fast_rmsnorm() -> None:
    """Replace ``RMSNorm.forward`` with the fused Triton kernel."""
    global _EAGER_RMSNORM_FORWARD
    from .attention import RMSNorm

    if triton is None:
        raise RuntimeError("--fast-norm needs Triton")
    if _EAGER_RMSNORM_FORWARD is None:
        _EAGER_RMSNORM_FORWARD = RMSNorm.forward
        RMSNorm.forward = _fast_rmsnorm_forward


_FP8_MAX = 448.0  # largest finite float8_e4m3fn


def _comfy_kitchen():
    try:
        import comfy_kitchen
    except ImportError:
        return None
    return comfy_kitchen


class Fp8Linear(nn.Module):
    """Linear layer computed as an FP8 GEMM with per-tensor scaling."""

    def __init__(self, linear: nn.Linear):
        super().__init__()
        weight = linear.weight.detach().float()
        scale = (weight.abs().amax() / _FP8_MAX).clamp_min(1e-12)
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        # Row-major [out, in]; ``.t()`` gives the column-major operand cuBLAS needs.
        self.register_buffer("weight_fp8", (weight / scale).to(torch.float8_e4m3fn))
        self.register_buffer("weight_scale", scale.reshape(()).float())
        bias = linear.bias
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.out_dtype = linear.weight.dtype
        self._ck = _comfy_kitchen()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if flat.shape[0] == 0:
            return x.new_empty(*shape[:-1], self.out_features)
        amax = flat.abs().amax().float()
        scale = (amax / _FP8_MAX).clamp_min(1e-12)
        if self._ck is not None and flat.is_contiguous():
            # One fused scale/clamp/cast pass instead of three eager kernels.
            quantized = self._ck.quantize_per_tensor_fp8(flat, scale)
        else:
            quantized = (flat / scale.to(flat.dtype)).clamp_(-_FP8_MAX, _FP8_MAX).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            quantized, self.weight_fp8.t(),
            scale_a=scale, scale_b=self.weight_scale,
            bias=self.bias, out_dtype=self.out_dtype,
        )
        return out.reshape(*shape[:-1], self.out_features)


class Int8Linear(nn.Module):
    """Linear layer computed by comfy-kitchen's INT8 GEMM.

    Weights: INT8 with one scale per output channel, Hadamard-rotated in
    groups of 256 (ConvRot) so outliers spread across the group. Activations
    are rotated and quantized per row on the fly inside the same call.
    """

    GROUP = 256

    def __init__(self, linear: nn.Linear, ck):
        super().__init__()
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.convrot = linear.in_features % self.GROUP == 0
        qdata, params = TensorWiseINT8Layout.quantize(
            linear.weight.detach(), is_weight=True, per_channel=True,
            convrot=self.convrot, convrot_groupsize=self.GROUP,
        )
        self.register_buffer("weight_int8", qdata.contiguous())
        self.register_buffer("weight_scale", params.scale)
        bias = linear.bias
        self.register_buffer("bias", None if bias is None else bias.detach().clone())
        self.out_dtype = linear.weight.dtype
        self._ck = ck

    def forward(self, x: torch.Tensor, input_act: str | None = None) -> torch.Tensor:
        """``input_act`` ("gelu_tanh") is applied to x inside the quantizer.
        ``x`` may also be an already quantized ``int8_norm.Int8Activation``."""
        from .int8_norm import Int8Activation, int8_gemm

        if isinstance(x, Int8Activation):
            return int8_gemm(x, self.weight_int8, self.weight_scale, self.bias, self.out_dtype)
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        if flat.shape[0] == 0:
            return x.new_empty(*shape[:-1], self.out_features)
        out = self._ck.int8_linear(
            flat.contiguous(), self.weight_int8, self.weight_scale, self.bias,
            self.out_dtype, convrot=self.convrot, convrot_groupsize=self.GROUP,
            input_act=input_act,
        )
        return out.reshape(*shape[:-1], self.out_features)


class Int4Linear(nn.Module):
    """Linear layer computed as a W4A4 GEMM (``--dit-quant w4a4``, experimental).

    Weights and activations are rotated in groups of 256 with the same
    Hadamard matrix as Int8Linear and quantized to INT4 with one scale per
    row and group of 256 (models.int4_gemm). About half the VRAM of INT8
    weights and the GEMM is 10-15% faster than INT8, but the output loses
    detail: per layer about 19.5 dB SNR against 42.5 dB for INT8.
    """

    GROUP = 256
    convrot = True

    def __init__(self, linear: nn.Linear):
        super().__init__()
        from .int4_gemm import quantize_weight, supported
        from .int8_norm import _hadamard16

        if not supported(linear.out_features, linear.in_features):
            raise ValueError("Int4Linear: unsupported shape")
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        h16 = _hadamard16(linear.weight.device)
        qdata, scale = quantize_weight(linear.weight.detach(), torch.kron(h16, h16))
        self.register_buffer("weight_int4", qdata)
        self.register_buffer("weight_scale", scale)
        bias = linear.bias
        self.register_buffer(
            "bias", None if bias is None else bias.detach().to(torch.bfloat16).clone())
        self.out_dtype = linear.weight.dtype

    def forward(self, x, input_act: str | None = None) -> torch.Tensor:
        """``x``: a tensor or an already quantized ``int8_norm.Int4Activation``;
        ``input_act`` ("gelu_tanh") is applied inside the quantizer."""
        from .int4_gemm import w4a4_gemm
        from .int8_norm import Int4Activation, quantize_gelu, quantize_rows_int4

        if not isinstance(x, Int4Activation):
            activation = (quantize_gelu(x, bits=4) if input_act == "gelu_tanh"
                          else quantize_rows_int4(x))
            if activation is None:
                raise RuntimeError("--dit-quant w4a4 needs CUDA, Triton and a BF16/FP16 input")
            x = activation
        shape = x.shape
        out = w4a4_gemm(x.qdata, x.scale, self.weight_int4, self.weight_scale, self.bias)
        return out.to(self.out_dtype).reshape(*shape[:-1], self.out_features)


def fuse_int4_linears(layers: list[Int4Linear]) -> Int4Linear | None:
    """One Int4Linear computing ``cat([layer(x) for layer in layers], -1)``
    (same weights and scales, so the same result as the separate layers)."""
    first = layers[0]
    if any(layer.in_features != first.in_features or (layer.bias is None) != (first.bias is None)
           or layer.out_dtype != first.out_dtype for layer in layers):
        return None
    fused = Int4Linear.__new__(Int4Linear)
    nn.Module.__init__(fused)
    fused.in_features = first.in_features
    fused.out_features = sum(layer.out_features for layer in layers)
    fused.out_dtype = first.out_dtype
    fused.register_buffer("weight_int4", torch.cat([layer.weight_int4 for layer in layers]))
    fused.register_buffer("weight_scale", torch.cat([layer.weight_scale for layer in layers]))
    fused.register_buffer(
        "bias", None if first.bias is None else torch.cat([layer.bias for layer in layers]))
    start = 0
    for layer in layers:
        stop = start + layer.out_features
        layer.weight_int4 = fused.weight_int4[start:stop]
        layer.weight_scale = fused.weight_scale[start:stop]
        if layer.bias is not None:
            layer.bias = fused.bias[start:stop]
        start = stop
    return fused


def fuse_int8_linears(layers: list[Int8Linear]) -> Int8Linear | None:
    """One Int8Linear computing ``cat([layer(x) for layer in layers], -1)``.

    Bit-identical to the separate layers: the per-output-channel weight
    quantization is unchanged, the shared input is rotated and quantized once
    instead of once per layer, and the INT32 accumulation is exact. The
    separate layers keep working on slices of the fused buffers (no extra
    VRAM). Returns None when the layers cannot share one GEMM.
    """
    first = layers[0]
    if any(
        layer.in_features != first.in_features or layer.convrot != first.convrot
        or layer.out_dtype != first.out_dtype
        or (layer.bias is None) != (first.bias is None)
        for layer in layers
    ):
        return None
    fused = Int8Linear.__new__(Int8Linear)
    nn.Module.__init__(fused)
    fused.in_features = first.in_features
    fused.out_features = sum(layer.out_features for layer in layers)
    fused.convrot = first.convrot
    fused.out_dtype = first.out_dtype
    fused._ck = first._ck
    fused.register_buffer("weight_int8", torch.cat([layer.weight_int8 for layer in layers]))
    fused.register_buffer("weight_scale", torch.cat([layer.weight_scale for layer in layers]))
    fused.register_buffer(
        "bias", None if first.bias is None else torch.cat([layer.bias for layer in layers])
    )
    start = 0
    for layer in layers:
        stop = start + layer.out_features
        layer.weight_int8 = fused.weight_int8[start:stop]
        layer.weight_scale = fused.weight_scale[start:stop]
        if layer.bias is not None:
            layer.bias = fused.bias[start:stop]
        start = stop
    return fused


class QuantizedGeluFfn(nn.Module):
    """``Linear -> GELU(tanh) -> Linear`` with the GELU folded into the second
    GEMM's activation quantizer (the 8960-wide GELU output never hits HBM)."""

    def __init__(self, up: Int8Linear | Int4Linear, down: Int8Linear | Int4Linear):
        super().__init__()
        self.up = up
        self.down = down

    # Set by int8_norm.enable_int8_layernorm_fusion (--fast-norm): GELU,
    # rotation and quantization in one Triton kernel (int8_norm.quantize_gelu).
    fused_gelu_quantize = False
    # Set by int8_norm.enable_exact_int8_inputs: the same bits as
    # comfy-kitchen's own GELU + quantization, in half the time.
    exact_gelu_quantize = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = self.up(x)
        if self.fused_gelu_quantize and not isinstance(self.down, Int4Linear):
            from .int8_norm import quantize_gelu

            activation = quantize_gelu(hidden)
            if activation is not None:
                del hidden
                return self.down(activation)
        elif self.exact_gelu_quantize:
            from .row_quant import quantize_rows

            activation = quantize_rows(hidden, "gelu_tanh")
            if activation is not None:
                del hidden
                return self.down(activation)
        return self.down(hidden, input_act="gelu_tanh")


def _fp8_supported(device: torch.device) -> bool:
    if device.type != "cuda" or not hasattr(torch, "_scaled_mm"):
        return False
    return torch.cuda.get_device_capability(device) >= (8, 9)


def convert_dit_linears_to_fp8(dit: nn.Module) -> int:
    """Swap the token-sized Linear layers of every DiT block for Fp8Linear.

    Converts self-attention Q/K/V/O, cross-attention Q/O and both FFN layers;
    the small context-side projections and everything outside the blocks
    keep their original precision. Returns the number of layers converted.
    """
    device = next(dit.parameters()).device
    if not _fp8_supported(device):
        raise RuntimeError("--dit-quant fp8 needs an Ada (sm_89) or newer CUDA GPU")
    return _convert_dit_linears(dit, Fp8Linear)


def convert_dit_linears_to_int8(dit: nn.Module) -> int:
    """Like :func:`convert_dit_linears_to_fp8`, with comfy-kitchen INT8 GEMMs."""
    ck = _comfy_kitchen()
    if ck is None:
        raise RuntimeError("--dit-quant int8 needs comfy-kitchen: pip install comfy-kitchen")
    device = next(dit.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("--dit-quant int8 needs a CUDA GPU")
    converted = _convert_dit_linears(dit, lambda layer: Int8Linear(layer, ck))
    for block in dit.blocks:
        ffn = block.ffn
        if (
            isinstance(ffn, nn.Sequential) and len(ffn) == 3
            and isinstance(ffn[0], Int8Linear) and isinstance(ffn[2], Int8Linear)
            and isinstance(ffn[1], nn.GELU) and ffn[1].approximate == "tanh"
            and ffn[2].convrot
        ):
            block.ffn = QuantizedGeluFfn(ffn[0], ffn[2])
        attention = block.self_attn
        projections = [getattr(attention, name, None) for name in ("q", "k", "v")]
        if all(isinstance(layer, Int8Linear) for layer in projections):
            # Q, K and V read the same input: one rotation + quantization and
            # one GEMM instead of three (bit-identical).
            attention.qkv_fused = fuse_int8_linears(projections)
    from .int8_norm import enable_exact_int8_inputs

    enable_exact_int8_inputs(dit)
    return converted


def convert_dit_linears_to_w4a4(dit: nn.Module) -> int:
    """Like :func:`convert_dit_linears_to_int8`, with W4A4 GEMMs (Int4Linear);
    needs Triton and an NVIDIA GPU (the GEMM is compiled with NVRTC)."""
    device = next(dit.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("--dit-quant w4a4 needs a CUDA GPU")
    from .int4_gemm import supported
    from .int8_norm import triton as _triton

    if _triton is None:
        raise RuntimeError("--dit-quant w4a4 needs Triton")

    def make(layer):
        if not supported(layer.out_features, layer.in_features):
            return layer
        return Int4Linear(layer)

    converted = _convert_dit_linears(dit, make)
    for block in dit.blocks:
        ffn = block.ffn
        if (
            isinstance(ffn, nn.Sequential) and len(ffn) == 3
            and isinstance(ffn[0], Int4Linear) and isinstance(ffn[2], Int4Linear)
            and isinstance(ffn[1], nn.GELU) and ffn[1].approximate == "tanh"
        ):
            block.ffn = QuantizedGeluFfn(ffn[0], ffn[2])
        attention = block.self_attn
        projections = [getattr(attention, name, None) for name in ("q", "k", "v")]
        if all(isinstance(layer, Int4Linear) for layer in projections):
            attention.qkv_fused = fuse_int4_linears(projections)
    return converted


def _convert_dit_linears(dit: nn.Module, make) -> int:
    blocks = getattr(dit, "blocks", None)
    if blocks is None:
        raise TypeError("expected a DiT with .blocks")
    device = next(dit.parameters()).device

    def eligible(layer) -> bool:
        return (
            isinstance(layer, nn.Linear)
            and layer.in_features % 16 == 0 and layer.out_features % 16 == 0
        )

    converted = 0
    for block in blocks:
        for module, names in (
            (block.self_attn, ("q", "k", "v", "o")),
            (block.cross_attn, ("q", "o")),
        ):
            for name in names:
                layer = getattr(module, name, None)
                if eligible(layer):
                    replacement = make(layer)
                    setattr(module, name, replacement)
                    converted += replacement is not layer
        for index, layer in enumerate(block.ffn):
            if eligible(layer):
                replacement = make(layer)
                block.ffn[index] = replacement
                converted += replacement is not layer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return converted


__all__ = [
    "Fp8Linear", "Int4Linear", "Int8Linear", "QuantizedGeluFfn", "convert_dit_linears_to_w4a4",
    "fuse_int4_linears", "convert_dit_linears_to_fp8", "fuse_int8_linears",
    "convert_dit_linears_to_int8", "enable_fast_rmsnorm",
]
