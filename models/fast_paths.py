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
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    import triton
    import triton.language as tl
except Exception:  # pragma: no cover - optional dependency
    triton = None

if triton is not None:

    @triton.jit
    def _rmsnorm_kernel(x_ptr, w_ptr, out_ptr, rows, cols, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        col = tl.arange(0, BLOCK)
        mask = col < cols
        x = tl.load(x_ptr + row * cols + col, mask=mask, other=0.0).to(tl.float32)
        mean = tl.sum(x * x, axis=0) / cols
        # Same rounding steps as the eager module: float32 normalize, cast to
        # the input dtype, then multiply by the weight in that dtype.
        normalized = (x * tl.math.rsqrt(mean + eps)).to(out_ptr.dtype.element_ty)
        weight = tl.load(w_ptr + col, mask=mask, other=0.0)
        out = (normalized.to(tl.float32) * weight.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * cols + col, out, mask=mask)


def _fast_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    weight = self.weight
    if (
        triton is None or not x.is_cuda or not x.is_contiguous()
        or x.dtype not in (torch.bfloat16, torch.float16)
        or weight.dtype != x.dtype or x.shape[-1] > 16384
    ):
        return _EAGER_RMSNORM_FORWARD(self, x)
    cols = x.shape[-1]
    rows = x.numel() // cols
    out = torch.empty_like(x)
    if rows:
        _rmsnorm_kernel[(rows,)](
            x, weight, out, rows, cols, self.eps,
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
        """``input_act`` ("gelu_tanh") is applied to x inside the quantizer."""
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


class Int8GeluFfn(nn.Module):
    """``Linear -> GELU(tanh) -> Linear`` with the GELU folded into the second
    GEMM's activation quantizer (the 8960-wide GELU output never hits HBM)."""

    def __init__(self, up: Int8Linear, down: Int8Linear):
        super().__init__()
        self.up = up
        self.down = down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(self.up(x), input_act="gelu_tanh")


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
        raise RuntimeError("--fp8 needs an Ada (sm_89) or newer CUDA GPU")
    return _convert_dit_linears(dit, Fp8Linear)


def convert_dit_linears_to_int8(dit: nn.Module) -> int:
    """Like :func:`convert_dit_linears_to_fp8`, with comfy-kitchen INT8 GEMMs."""
    ck = _comfy_kitchen()
    if ck is None:
        raise RuntimeError("--int8 needs comfy-kitchen: pip install comfy-kitchen")
    device = next(dit.parameters()).device
    if device.type != "cuda":
        raise RuntimeError("--int8 needs a CUDA GPU")
    converted = _convert_dit_linears(dit, lambda layer: Int8Linear(layer, ck))
    for block in dit.blocks:
        ffn = block.ffn
        if (
            isinstance(ffn, nn.Sequential) and len(ffn) == 3
            and isinstance(ffn[0], Int8Linear) and isinstance(ffn[2], Int8Linear)
            and isinstance(ffn[1], nn.GELU) and ffn[1].approximate == "tanh"
            and ffn[2].convrot
        ):
            block.ffn = Int8GeluFfn(ffn[0], ffn[2])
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
                    setattr(module, name, make(layer))
                    converted += 1
        for index, layer in enumerate(block.ffn):
            if eligible(layer):
                block.ffn[index] = make(layer)
                converted += 1
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return converted


__all__ = [
    "Fp8Linear", "Int8GeluFfn", "Int8Linear", "convert_dit_linears_to_fp8",
    "convert_dit_linears_to_int8", "enable_fast_rmsnorm",
]
