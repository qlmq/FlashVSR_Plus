# Modified from the original FlashVSR+ (2026): fused modulation / gated residual, FFN token
#   slabs written in place, LayerNorm fused into the INT8 activation quantizer.
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import AttentionRuntime, CrossAttention, build_self_attention
from .config import AttentionConfig
from . import fused_ops
from .int8_norm import quantize_layernorm


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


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
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)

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

    def forward_stream(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        time_modulation: torch.Tensor,
        runtime: AttentionRuntime,
        context_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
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
        # --fast-norm with --dit-quant int8: LayerNorm + modulation run inside the INT8
        # quantizer of the following Linear (models.int8_norm).
        fuse = getattr(self, "int8_layernorm_fusion", False)
        bits = getattr(self, "quant_bits", 8)  # 4 with --dit-quant w4a4
        attention_input = (
            fuse and quantize_layernorm(x, self.norm1, shift_msa, scale_msa, bits=bits)
        ) or fused_ops.modulate(self.norm1(x), shift_msa, scale_msa)
        if hasattr(self.self_attn, "forward_stream"):
            attention_output, next_cache = self.self_attn.forward_stream(
                attention_input, runtime
            )
        else:
            attention_output = self.self_attn(attention_input, runtime)
            next_cache = None
        cross_input = None
        if fuse:
            # The gated self-attention residual is added inside the
            # cross-attention input's LayerNorm + INT8 quantizer (same bits
            # as fused_ops.gated_residual).
            summed = torch.empty_like(x)
            cross_input = quantize_layernorm(
                x, self.norm3, residual=attention_output, gate=gate_msa, out=summed, bits=bits
            )
            if cross_input is not None:
                x = summed
            del summed
        if cross_input is None:
            x = fused_ops.gated_residual(x, gate_msa, attention_output)
            cross_input = (fuse and quantize_layernorm(x, self.norm3, bits=bits)) or self.norm3(x)
        del attention_output
        cross = self.cross_attn(cross_input, context, context_mask)
        del cross_input
        chunk_tokens = runtime.stream_ffn_chunk_tokens
        chunked = chunk_tokens is not None and x.shape[1] > chunk_tokens
        if fuse and not chunked:
            # The cross-attention residual is added inside the FFN input's
            # LayerNorm + INT8 quantizer (same bits as ``x + cross``).
            summed = torch.empty_like(x)
            activation = quantize_layernorm(
                x, self.norm2, shift_mlp, scale_mlp, residual=cross, out=summed, bits=bits
            )
            if activation is not None:
                del cross
                return fused_ops.gated_residual(summed, gate_mlp, self.ffn(activation)), next_cache
        if fuse and chunked:
            summed = torch.empty_like(x)
            output = torch.empty_like(x)
            for start in range(0, x.shape[1], chunk_tokens):
                stop = min(start + chunk_tokens, x.shape[1])
                slab = summed[:, start:stop]
                activation = quantize_layernorm(
                    x[:, start:stop], self.norm2, shift_mlp, scale_mlp,
                    residual=cross[:, start:stop], out=slab, bits=bits,
                )
                if activation is None:
                    break
                part = self.ffn(activation)
                fused_ops.gated_residual(slab, gate_mlp, part, out=output[:, start:stop])
                del part
            else:
                del cross
                return output, next_cache
            del summed, output
        x = x + cross
        del cross
        if chunked:
            # The FFN expansion (8960 channels in Wan/FlashVSR+) is the
            # largest transient in long-sequence stream inference. Process
            # token slabs independently and concatenate only the final
            # model-width result. This is numerically the same inference
            # operation, with a bounded [chunk_tokens, ffn_dim] workspace.
            # Each slab's gated residual is written straight into the output,
            # so the FFN results are never concatenated (same values).
            output = torch.empty_like(x)
            for start in range(0, x.shape[1], chunk_tokens):
                stop = min(start + chunk_tokens, x.shape[1])
                slab = x[:, start:stop]
                part = self.ffn(
                    (fuse and quantize_layernorm(slab, self.norm2, shift_mlp, scale_mlp, bits=bits))
                    or fused_ops.modulate(self.norm2(slab), shift_mlp, scale_mlp)
                )
                fused_ops.gated_residual(
                    x[:, start:stop], gate_mlp, part, out=output[:, start:stop]
                )
                del part
            return output, next_cache
        ffn_output = self.ffn(
            (fuse and quantize_layernorm(x, self.norm2, shift_mlp, scale_mlp, bits=bits))
            or fused_ops.modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return fused_ops.gated_residual(x, gate_mlp, ffn_output), next_cache


class OutputHead(nn.Module):
    def __init__(self, dim: int, out_channels: int, patch_size: tuple[int, int, int], eps: float):
        super().__init__()
        self.patch_size = patch_size
        self.norm = nn.LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.proj = nn.Linear(dim, out_channels * patch_size[0] * patch_size[1] * patch_size[2])
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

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
