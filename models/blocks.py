# Modified from the original FlashVSR+ (2026): fused modulation / gated residual, FFN token
#   slabs, residuals + LayerNorm + modulation (+ INT8 quantization) of each Linear input in one pass,
#   no division on the meta device at build time.
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import AttentionRuntime, CrossAttention, build_self_attention
from .config import AttentionConfig
from . import fused_ops, row_quant
from .int8_norm import quantize_layernorm


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class PendingResidual:
    """``x + gate * y`` left to whoever reads it, as consecutive token slabs
    of ``x`` and ``y``. :meth:`take` hands the tensors over, so that holding
    this object does not keep them alive."""

    def __init__(self, bases: list, gate: torch.Tensor, values: list):
        self.bases, self.gate, self.values = bases, gate, values

    def take(self) -> tuple[list, torch.Tensor, list]:
        taken = self.bases, self.gate, self.values
        self.bases = self.values = None
        return taken

    def resolve(self) -> torch.Tensor:
        bases, gate, values = self.take()
        if len(bases) == 1:
            return fused_ops.gated_residual(bases[0], gate, values[0])
        tokens = sum(base.shape[1] for base in bases)
        out = torch.empty((bases[0].shape[0], tokens, bases[0].shape[2]),
                          dtype=bases[0].dtype, device=bases[0].device)
        start = 0
        for base, value in zip(bases, values):
            stop = start + base.shape[1]
            fused_ops.gated_residual(base, gate, value, out=out[:, start:stop])
            start = stop
        return out


def _initial_modulation(rows: int, dim: int) -> torch.Tensor:
    """The modulation parameter's random start, ``randn / sqrt(dim)``.

    On the meta device (the DiT is built there and adopts the checkpoint's
    tensors, see inference/loading/loader.py) the value is never used, and the
    division would import torch._dynamo through the meta kernels (1 to 2 s per
    job), so it is skipped."""
    value = torch.randn(1, rows, dim)
    return value if value.is_meta else value / dim**0.5


class DiTBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        attention: AttentionConfig,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(dim, eps=eps)
        self.self_attn = build_self_attention(dim, num_heads, attention, eps)
        self.cross_attn = CrossAttention(dim, dim, num_heads, eps)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, dim),
        )
        self.modulation = nn.Parameter(_initial_modulation(6, dim))

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        time_modulation: torch.Tensor,
        runtime: AttentionRuntime,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation.to(dtype=time_modulation.dtype, device=time_modulation.device) + time_modulation
        ).chunk(6, dim=1)
        attention_output = self.self_attn(modulate(self.norm1(x), shift_msa, scale_msa), runtime)
        x = x + gate_msa * attention_output
        x = x + self.cross_attn(self.norm3(x), context, context_mask)
        ffn_output = self.ffn(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x + gate_mlp * ffn_output

    # Set by the quantization setup: every Linear fed by _linear_input takes
    # an int8_norm.Int8Activation (--dit-quant int8, see
    # int8_norm.enable_exact_int8_inputs).
    exact_int8_inputs = False

    def _linear_input(self, x, norm, shift=None, scale=None, *, residual=None, gate=None):
        """``(total, norm(total) * (1 + scale) + shift)`` for the next Linear,
        where ``total`` is ``x``, ``x + residual`` or ``x + gate * residual``.

        The second value is already quantized when the Linear layers are INT8
        / INT4. One pass where possible: with --fast-norm in the quantizers of
        models.int8_norm, else in models.row_quant with the exact bits of the
        separate steps below. ``x`` and ``residual`` may be lists of
        consecutive token slabs.
        """
        slabs = isinstance(x, (list, tuple))
        if slabs and len(x) == 1:
            x, residual, slabs = x[0], residual[0], False
        first = x[0] if slabs else x
        tokens = sum(part.shape[1] for part in x) if slabs else x.shape[1]
        total = None if residual is None else torch.empty(
            (first.shape[0], tokens, first.shape[2]), dtype=first.dtype, device=first.device)
        if getattr(self, "int8_layernorm_fusion", False):
            result = None if slabs else quantize_layernorm(
                x, norm, shift, scale, residual=residual, gate=gate, out=total,
                bits=getattr(self, "quant_bits", 8),  # 4 with --dit-quant w4a4
            )
        else:
            result = row_quant.layernorm(
                x, norm, shift, scale, residual=residual, gate=gate, out=total,
                quantize=self.exact_int8_inputs,
            )
        if result is not None:
            return (x if total is None else total), result
        if residual is None:
            total = x
        elif slabs:
            start = 0
            for part, addend in zip(x, residual):
                slab = total[:, start:start + part.shape[1]]
                if gate is None:
                    torch.add(part, addend, out=slab)
                else:
                    fused_ops.gated_residual(part, gate, addend, out=slab)
                start += part.shape[1]
        else:
            del total
            total = x + residual if gate is None else fused_ops.gated_residual(x, gate, residual)
        if residual is not None and getattr(self, "int8_layernorm_fusion", False):
            # The fused quantizer took the sum apart only.
            result = quantize_layernorm(total, norm, shift, scale, bits=getattr(self, "quant_bits", 8))
            if result is not None:
                return total, result
        value = norm(total)
        if shift is not None:
            value = fused_ops.modulate(value, shift, scale)
        return total, value

    def forward_stream(
        self,
        x: torch.Tensor | PendingResidual,
        context: torch.Tensor,
        time_modulation: torch.Tensor,
        runtime: AttentionRuntime,
        context_mask: torch.Tensor | None = None,
        *,
        defer_residual: bool = False,
    ) -> tuple[
        torch.Tensor | PendingResidual,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        """One block of the streaming DiT: ``(x, next KV cache)``.

        With ``defer_residual`` the final ``x + gate * ffn`` is returned as a
        PendingResidual, which the next block adds while normalizing its input
        (the same roundings, one pass less).
        """
        # The DiT passes the same time_modulation object for the whole job
        # (see FlashVSRDiT.forward_stream): add the block's modulation once.
        cached_mod = getattr(self, "_modulation_cache", None)
        if cached_mod is not None and cached_mod[0] is time_modulation:
            chunks = cached_mod[1]
        else:
            chunks = (
                self.modulation.to(dtype=time_modulation.dtype, device=time_modulation.device)
                + time_modulation
            ).chunk(6, dim=1)
            self._modulation_cache = (time_modulation, chunks)
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = chunks
        if isinstance(x, PendingResidual):
            bases, gate, values = x.take()
            x, attention_input = self._linear_input(
                bases, self.norm1, shift_msa, scale_msa, residual=values, gate=gate
            )
            del bases, values
        else:
            x, attention_input = self._linear_input(x, self.norm1, shift_msa, scale_msa)
        if hasattr(self.self_attn, "forward_stream"):
            attention_output, next_cache = self.self_attn.forward_stream(
                attention_input, runtime
            )
        else:
            attention_output = self.self_attn(attention_input, runtime)
            next_cache = None
        del attention_input
        x, cross_input = self._linear_input(
            x, self.norm3, residual=attention_output, gate=gate_msa
        )
        del attention_output
        cross = self.cross_attn(cross_input, context, context_mask)
        del cross_input
        # The FFN expansion (8960 channels in Wan/FlashVSR+) is the largest
        # transient in long-sequence stream inference: with
        # stream_ffn_chunk_tokens, token slabs run one after another, which
        # bounds it to [chunk_tokens, ffn_dim]. Numerically the same.
        tokens = x.shape[1]
        chunk_tokens = runtime.stream_ffn_chunk_tokens
        if chunk_tokens is None or tokens <= chunk_tokens:
            chunk_tokens = tokens
        output = None if defer_residual or chunk_tokens == tokens else torch.empty_like(x)
        bases, values = [], []
        for start in range(0, tokens, chunk_tokens):
            stop = min(start + chunk_tokens, tokens)
            base, ffn_input = self._linear_input(
                x[:, start:stop], self.norm2, shift_mlp, scale_mlp, residual=cross[:, start:stop]
            )
            value = self.ffn(ffn_input)
            del ffn_input
            if output is not None:
                # Written straight into the output, never concatenated.
                fused_ops.gated_residual(base, gate_mlp, value, out=output[:, start:stop])
            else:
                bases.append(base)
                values.append(value)
            del base, value
        del x, cross
        if output is not None:
            return output, next_cache
        pending = PendingResidual(bases, gate_mlp, values)
        del bases, values
        return (pending if defer_residual else pending.resolve()), next_cache


class OutputHead(nn.Module):
    def __init__(self, dim: int, out_channels: int, patch_size: tuple[int, int, int], eps: float):
        super().__init__()
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(dim, out_channels * patch_size[0] * patch_size[1] * patch_size[2])
        self.modulation = nn.Parameter(_initial_modulation(2, dim))

    def forward(self, x: torch.Tensor, timestep_embedding: torch.Tensor) -> torch.Tensor:
        # Same object for the whole job (see FlashVSRDiT.forward_stream).
        cached_mod = getattr(self, "_modulation_cache", None)
        if cached_mod is not None and cached_mod[0] is timestep_embedding:
            shift, scale = cached_mod[1]
        else:
            shift, scale = (
                self.modulation.to(dtype=timestep_embedding.dtype, device=timestep_embedding.device)
                + timestep_embedding[:, None]
            ).chunk(2, dim=1)
            self._modulation_cache = (timestep_embedding, (shift, scale))
        return self.proj(self.norm(x) * (1 + scale) + shift)
