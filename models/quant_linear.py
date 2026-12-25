"""The DiT's large Linear layers as quantized matrix products (``--dit-quant``).

240 of them: self-attention Q, K, V and O, cross-attention Q and O and both of the FFN in each
of the 30 blocks. The rows of their weights and inputs are rotated in groups of 256 values by a
Hadamard matrix (ConvRot), which spreads outliers over the group, and quantized symmetrically.

* ``int8``: comfy-kitchen's GEMM, with one scale per row.
* ``w4a4``: INT4 weights and inputs (models/int4_gemm.py), with one scale per row and group. Half
  the memory of INT8 and a faster GEMM, but less precise: per layer 19.5 dB SNR against 42.5.

What computes an input (residual, LayerNorm, modulation, GELU) quantizes it in the same pass:
models/row_quant.py for INT8, models/int4_rows.py for INT4.
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn

from . import int4_rows, row_quant
from .int4_gemm import quantize_weight, w4a4_gemm
from .int4_rows import Int4Activation
from .row_quant import GROUP, Int8Activation


class QuantLinear(nn.Module):
    """``weight`` and ``weight_scale`` hold one row per output."""

    def __init__(self, weight: torch.Tensor, weight_scale: torch.Tensor, bias: torch.Tensor,
                 in_features: int, out_dtype: torch.dtype):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("weight_scale", weight_scale)
        self.register_buffer("bias", bias)
        self.in_features, self.out_features = in_features, weight.shape[0]
        self.out_dtype = out_dtype

    @classmethod
    def fuse(cls, layers: list) -> "QuantLinear":
        """One layer computing ``cat([layer(x) for layer in layers], -1)``.

        The same bits: the weights are quantized per output, the common input
        is rotated and quantized once instead of once per layer, and the INT32
        sums are exact. The separate layers keep working on slices of the fused
        buffers (no extra VRAM).
        """
        names = ("weight", "weight_scale", "bias")
        fused = cls(*(torch.cat([getattr(layer, name) for layer in layers]) for name in names),
                    layers[0].in_features, layers[0].out_dtype)
        start = 0
        for layer in layers:
            stop = start + layer.out_features
            for name in names:
                setattr(layer, name, getattr(fused, name)[start:stop])
            start = stop
        return fused


class Int8Linear(QuantLinear):
    # Whether the GEMM takes inputs that row_quant has quantized (_check_prepared_inputs).
    takes_prepared = False

    @classmethod
    def quantize(cls, linear: nn.Linear) -> "Int8Linear":
        from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

        weight, params = TensorWiseINT8Layout.quantize(
            linear.weight.detach(), is_weight=True, per_channel=True,
            convrot=True, convrot_groupsize=GROUP,
        )
        return cls(weight.contiguous(), params.scale, linear.bias.detach().clone(),
                   linear.in_features, linear.weight.dtype)

    def prepare(self, x: torch.Tensor) -> Int8Activation | None:
        """``gelu_tanh(x)`` as ``forward`` takes it, with the bits of comfy-kitchen's own
        quantizer in half the time; None to leave it to that."""
        return row_quant.quantize_rows(x, "gelu_tanh") if self.takes_prepared else None

    def forward(self, x: torch.Tensor | Int8Activation, input_act: str | None = None) -> torch.Tensor:
        """``input_act`` ("gelu_tanh") is applied to a tensor inside the quantizer."""
        if isinstance(x, Int8Activation):
            return self._multiply(x)
        import comfy_kitchen

        out = comfy_kitchen.int8_linear(
            x.reshape(-1, self.in_features).contiguous(), self.weight, self.weight_scale, self.bias,
            self.out_dtype, convrot=True, convrot_groupsize=GROUP, input_act=input_act,
        )
        return out.reshape(*x.shape[:-1], self.out_features)

    def _multiply(self, activation: Int8Activation) -> torch.Tensor:
        """The CUTLASS GEMM + dequantization that ``int8_linear`` runs after its quantizer."""
        from comfy_kitchen.backends import cuda as ckc

        x, count, device = activation.qdata, self.out_features, activation.qdata.device
        out = torch.empty((x.shape[0], count), dtype=self.out_dtype, device=device)
        scale = ckc._int8_weight_scale_arg(self.weight_scale, device)
        scale = scale if scale.numel() == count else scale.expand(count).contiguous()
        ok = ckc._C.cutlass_int8_dequant(
            *(ckc._wrap_for_dlpack(value) for value in (
                x, self.weight, activation.scale, scale,
                ckc._gemm_vector_arg(self.bias, device, self.out_dtype), out)),
            ckc.DTYPE_TO_CODE[self.out_dtype], torch.cuda.current_stream(device).cuda_stream,
        )
        if not ok:
            raise RuntimeError("comfy-kitchen CUTLASS INT8 GEMM rejected the shape")
        return out.reshape(*activation.shape[:-1], count)


class Int4Linear(QuantLinear):
    @classmethod
    def quantize(cls, linear: nn.Linear) -> "Int4Linear":
        h16 = int4_rows.hadamard16(linear.weight.device)
        weight, scale = quantize_weight(linear.weight.detach(), torch.kron(h16, h16))
        return cls(weight, scale, linear.bias.detach().to(torch.bfloat16).clone(),
                   linear.in_features, linear.weight.dtype)

    def prepare(self, x: torch.Tensor, gelu: bool = True) -> Int4Activation:
        """``gelu_tanh(x)``, or ``x``, as ``forward`` takes it."""
        activation = int4_rows.quantize_rows(x, gelu)
        if activation is None:
            raise RuntimeError("--dit-quant w4a4 needs CUDA, Triton and a BF16/FP16 input")
        return activation

    def forward(self, x: torch.Tensor | Int4Activation) -> torch.Tensor:
        if not isinstance(x, Int4Activation):
            x = self.prepare(x, gelu=False)
        out = w4a4_gemm(x.qdata, x.scale, self.weight, self.weight_scale, self.bias)
        return out.to(self.out_dtype).reshape(*x.shape[:-1], self.out_features)


class QuantizedFfn(nn.Module):
    """``Linear -> GELU(tanh) -> Linear`` with the GELU inside the second one's quantizer."""

    def __init__(self, up: QuantLinear, down: QuantLinear):
        super().__init__()
        self.up, self.down = up, down

    def forward(self, x) -> torch.Tensor:
        hidden = self.up(x)
        activation = self.down.prepare(hidden)
        if activation is None:
            return self.down(hidden, input_act="gelu_tanh")
        del hidden  # the largest tensor of the DiT
        return self.down(activation)


@torch.no_grad()
def _check_prepared_inputs(block) -> str | None:
    """Why the INT8 layers of ``block`` cannot take inputs quantized apart: their GEMM without
    its quantizer is a private function of comfy-kitchen, and has to reproduce ``int8_linear``."""
    try:
        from comfy_kitchen.backends import cuda as ckc

        for layer in (block.self_attn.qkv_fused, block.cross_attn.q, block.ffn.up, block.ffn.down):
            generator = torch.Generator(device=layer.weight.device).manual_seed(0)
            x = torch.randn(64, layer.in_features, device=layer.weight.device, generator=generator)
            x = x.to(layer.out_dtype)
            activation = Int8Activation(*ckc.quantize_int8_rowwise_convrot64(x, GROUP), x.shape)
            if not torch.equal(layer(activation), layer(x)):
                return "the INT8 GEMM differs from int8_linear"
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return None


def quantize_dit_linears(dit: nn.Module, kind: str) -> int:
    """Replace the token-sized Linear layers of every block by ``kind`` ("int8" or "w4a4") ones.

    The small context-side projections and everything outside the blocks keep
    their precision. Returns how many were replaced.
    """
    if next(dit.parameters()).device.type != "cuda":
        raise RuntimeError(f"--dit-quant {kind} needs a CUDA GPU")
    if kind == "int8":
        try:
            import comfy_kitchen  # noqa: F401
        except ImportError:
            raise RuntimeError(
                "--dit-quant int8 needs comfy-kitchen: pip install comfy-kitchen") from None
    elif int4_rows.triton is None:
        raise RuntimeError("--dit-quant w4a4 needs Triton")
    quantize = (Int8Linear if kind == "int8" else Int4Linear).quantize
    count = 0
    for block in dit.blocks:
        attention, cross = block.self_attn, block.cross_attn
        for module, names in ((attention, "qkvo"), (cross, "qo")):
            for name in names:
                setattr(module, name, quantize(getattr(module, name)))
                count += 1
        # Q, K and V read the same input: one quantization and one GEMM.
        projections = [attention.q, attention.k, attention.v]
        attention.qkv_fused = type(attention.q).fuse(projections)
        up, _, down = block.ffn
        block.ffn = QuantizedFfn(quantize(up), quantize(down))
        count += 2
    problem = _check_prepared_inputs(dit.blocks[0]) if kind == "int8" else None
    if problem is None:
        for block in dit.blocks:
            block.input_bits = 8 if kind == "int8" else 4
            if kind == "int8":
                block.ffn.down.takes_prepared = True
    else:
        print(f"[row quantizer] not used, comfy-kitchen quantizes the inputs in separate passes: "
              f"{problem}", file=sys.stderr, flush=True)
    torch.cuda.empty_cache()
    return count


__all__ = ["Int4Linear", "Int8Linear", "QuantizedFfn", "quantize_dit_linears"]
