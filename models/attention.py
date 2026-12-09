# Modified from the original FlashVSR+ (2026): direct KV cache concatenation, RoPE into the
#   window layout, sol_attn and sage_block_sparse backends (FP16 V cache), fused Q/K/V projection.
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fused_ops
from .config import AttentionConfig
from .embeddings import apply_rope_3d, apply_rope_3d_windows
from .attention_backends import (
    build_sparse_layout,
    build_temporal_local_sparse_layout,
    run_attention,
)
from .attention_backends.sparse import partition_heads, reverse_heads
from .attention_backends.sparse import build_stream_sparse_layout
from .attention_backends.sol import stream_sol_attention
from .attention_backends.sage import stream_sage_attention

try:
    from flashvsr_attn import stream_block_sparse_attention
except ImportError:  # Optional inference-only backend.
    stream_block_sparse_attention = None


@dataclass
class AttentionRuntime:
    token_shape: tuple[int, int, int]
    frame_valid_mask: Optional[torch.Tensor] = None
    temporal_offset: int = 0
    stream_cache: Optional[tuple[torch.Tensor, torch.Tensor]] = None
    stream_topk: Optional[int] = None
    stream_cache_blocks: int = 3
    stream_block_size: int = 1
    stream_ffn_chunk_tokens: int | None = None
    stream_block_m: int = 128
    stream_compact_cache: bool = False
    stream_write_cache: bool = True
    stream_release_workspaces: bool = False


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Same values with the element-wise steps fused (Triton, CUDA).
        fused = fused_ops.rms_norm(x, self.weight, self.eps)
        if fused is not None:
            return fused
        value = x.float()
        value = value * torch.rsqrt(value.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return value.to(dtype=x.dtype) * self.weight


def build_block_causal_mask(
    token_shape: tuple[int, int, int],
    block_size_frames: int,
    device: torch.device,
    include_current_block: bool = True,
) -> torch.Tensor:
    frames, height, width = token_shape
    frame_blocks = torch.arange(frames, device=device).div(block_size_frames, rounding_mode="floor")
    token_blocks = frame_blocks.repeat_interleave(height * width)
    if include_current_block:
        return token_blocks[:, None] >= token_blocks[None, :]
    return token_blocks[:, None] > token_blocks[None, :]


class DenseSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, config: AttentionConfig, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.config = config
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps)
        self.norm_k = RMSNorm(dim, eps)

    def _project_qkv(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Q, K and V projections; one GEMM when --dit-quant int8 fused them (column
        slices of its output, bit-identical to the separate layers)."""
        fused = getattr(self, "qkv_fused", None)
        if fused is None:
            return self.q(x), self.k(x), self.v(x)
        return fused(x).split((self.q.out_features, self.k.out_features, self.v.out_features), dim=-1)

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, _ = x.shape
        return x.view(batch, tokens, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: torch.Tensor, runtime: AttentionRuntime) -> torch.Tensor:
        q = apply_rope_3d(self._heads(self.norm_q(self.q(x))), runtime.token_shape)
        k = apply_rope_3d(self._heads(self.norm_k(self.k(x))), runtime.token_shape)
        v = self._heads(self.v(x))
        mask = None
        if self.config.is_causal:
            mask = build_block_causal_mask(
                runtime.token_shape,
                self.config.causal.block_size_frames,
                x.device,
                self.config.causal.include_current_block,
            ).view(1, 1, x.shape[1], x.shape[1])
        if runtime.frame_valid_mask is not None:
            frames, height, width = runtime.token_shape
            valid = runtime.frame_valid_mask.bool().repeat_interleave(height * width, dim=-1)
            valid_mask = valid[:, None, :, None] & valid[:, None, None, :]
            mask = valid_mask if mask is None else (mask & valid_mask)
        output = run_attention(q, k, v, kernel=self.config.kernel, token_mask=mask)
        output = output.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)
        return self.o(output)

    def forward_stream(
        self, x: torch.Tensor, runtime: AttentionRuntime
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Dense attention over the current chunk and its bounded KV history."""
        frames, height, width = runtime.token_shape
        q_proj, k_proj, v_proj = self._project_qkv(x)
        q = apply_rope_3d(
            self._heads(self.norm_q(q_proj)),
            runtime.token_shape,
            temporal_offset=runtime.temporal_offset,
        )
        k = apply_rope_3d(
            self._heads(self.norm_k(k_proj)),
            runtime.token_shape,
            temporal_offset=runtime.temporal_offset,
        )
        v = self._heads(v_proj)
        del q_proj, k_proj, v_proj
        if runtime.stream_cache is not None:
            cache_k, cache_v = runtime.stream_cache
            k = torch.cat([cache_k.to(k), k], dim=2)
            v = torch.cat([cache_v.to(v), v], dim=2)
        output = run_attention(q, k, v, kernel=self.config.kernel)
        tokens_per_frame = height * width
        keep_frames = max(runtime.stream_cache_blocks, 1) * 2
        keep_tokens = min(k.shape[2], keep_frames * tokens_per_frame)
        next_cache = (k[:, :, -keep_tokens:].detach(), v[:, :, -keep_tokens:].detach())
        output = output.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)
        return self.o(output), next_cache


def _cache_prefixed(cache: torch.Tensor, current_shape, dtype: torch.dtype, device):
    """``[B,H,cached+blocks,...]`` holding ``cache`` in its leading blocks.

    Returns the whole tensor and the view of its trailing ``current_shape``
    blocks for the caller to fill, so that the whole equals
    ``torch.cat([cache.to(current), current], dim=2)`` without copying
    ``current`` a second time.

    The (possibly host-resident) cache is copied synchronously, so a reused
    host buffer may be overwritten as soon as this returns. The leading part
    is strided across (batch, head); a host->device copy into a strided
    target would be staged through a temporary GPU tensor, so each (batch,
    head) slab, contiguous on both sides, is copied on its own.
    """
    shape = list(current_shape)
    cached = cache.shape[2]
    shape[2] += cached
    output = torch.empty(shape, dtype=dtype, device=device)
    leading = output.view(-1, *shape[2:])
    source = cache.reshape(-1, *cache.shape[2:])
    for index in range(leading.shape[0]):
        leading[index, :cached].copy_(source[index])
    return output, output[:, :, cached:]


class BlockSparseSelfAttention(DenseSelfAttention):
    """Wan-style 3D-window draft mask with selectable sparse kernel."""

    def _standard_layout(self, q_windows, k_windows, grid_shape, window):
        return build_sparse_layout(q_windows, k_windows, grid_shape, window, self.config)

    def _stream_local_range(self) -> int | None:
        return self.config.sparse.local_range

    def forward(self, x: torch.Tensor, runtime: AttentionRuntime) -> torch.Tensor:
        q = apply_rope_3d(self._heads(self.norm_q(self.q(x))), runtime.token_shape)
        k = apply_rope_3d(self._heads(self.norm_k(self.k(x))), runtime.token_shape)
        v = self._heads(self.v(x))
        window = tuple(self.config.sparse.window_size)
        q_windows, padded_shape, grid_shape = partition_heads(q, runtime.token_shape, window)
        k_windows, _, _ = partition_heads(k, runtime.token_shape, window)
        v_windows, _, _ = partition_heads(v, runtime.token_shape, window)
        layout = self._standard_layout(q_windows, k_windows, grid_shape, window)
        batch, heads, blocks, block_tokens, head_dim = q_windows.shape
        q_flat = q_windows.view(batch, heads, blocks * block_tokens, head_dim)
        k_flat = k_windows.view(batch, heads, blocks * block_tokens, head_dim)
        v_flat = v_windows.view(batch, heads, blocks * block_tokens, head_dim)
        output = run_attention(
            q_flat,
            k_flat,
            v_flat,
            kernel=self.config.kernel,
            block_mask=layout.block_mask,
            block_token_size=layout.block_token_size,
        )
        output = output.reshape(batch, heads, blocks, block_tokens, head_dim)
        output = reverse_heads(output, runtime.token_shape, window, padded_shape)
        if runtime.frame_valid_mask is not None:
            frames, height, width = runtime.token_shape
            valid = runtime.frame_valid_mask.bool().repeat_interleave(height * width, dim=-1)
            output = output * valid[:, None, :, None].to(dtype=output.dtype)
        output = output.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)
        return self.o(output)

    def forward_stream(
        self, x: torch.Tensor, runtime: AttentionRuntime
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """FlashVSR 1.1 streaming attention with per-layer window KV cache."""
        return self._forward_stream_impl(x, runtime, use_cache=True)

    def _forward_stream_impl(
        self,
        x: torch.Tensor,
        runtime: AttentionRuntime,
        *,
        use_cache: bool,
        cache_temporal_windows: int | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        frames, height, width = runtime.token_shape
        expected = 4
        if frames != expected:
            raise ValueError(
                f"stream attention expects {expected} latent token frames, got {frames}"
            )
        window = tuple(self.config.sparse.window_size)
        if any(size % win for size, win in zip(runtime.token_shape, window)):
            raise ValueError(
                f"stream token shape {runtime.token_shape} must be divisible by {window}"
            )
        # RoPE writes Q/K straight into the window-partitioned layout (one
        # pass instead of rotate + permute copy; bit-identical).
        q_proj, k_proj, v_proj = self._project_qkv(x)
        q_windows = apply_rope_3d_windows(
            self._heads(self.norm_q(q_proj)),
            runtime.token_shape,
            window,
            temporal_offset=runtime.temporal_offset,
        )
        k_heads = self._heads(self.norm_k(k_proj))
        v_dtype = torch.float16 if self.config.kernel == "sage_block_sparse" else None
        k_full = v_full = k_tail = v_tail = None
        if use_cache and runtime.stream_cache is not None:
            # The current K/V blocks are written straight behind the cached
            # ones (RoPE / window partition output) instead of being copied
            # again to concatenate them. Bit-identical.
            cache_k, cache_v = runtime.stream_cache
            block_tokens = window[0] * window[1] * window[2]
            current = (
                k_heads.shape[0], self.num_heads, k_heads.shape[2] // block_tokens,
                block_tokens, self.head_dim,
            )
            k_full, k_tail = _cache_prefixed(cache_k, current, k_heads.dtype, k_heads.device)
            v_full, v_tail = _cache_prefixed(
                cache_v, current, v_dtype or v_proj.dtype, k_heads.device
            )
        k_windows = apply_rope_3d_windows(
            k_heads,
            runtime.token_shape,
            window,
            temporal_offset=runtime.temporal_offset,
            out=k_tail,
        )
        del k_heads
        v = self._heads(v_proj)
        del q_proj, k_proj, v_proj
        # sage_block_sparse runs P.V in FP16: partition V straight into FP16
        # (and cache it that way) instead of converting the whole cached +
        # current V every layer. The single bf16 -> fp16 rounding is the same,
        # so the output is bit-identical.
        v_windows, padded_shape, grid_shape = partition_heads(
            v, runtime.token_shape, window, dtype=v_dtype, out=v_tail,
        )
        if runtime.stream_release_workspaces:
            # Window partition has its own storage; the unpartitioned V is
            # no longer consumed by this inference-only path.
            del v
        if k_full is not None:
            k_windows, v_windows = k_full, v_full
            del k_tail, v_tail
        spatial = grid_shape[1] * grid_shape[2]
        ratio = self.config.sparse.topk_ratio or 2.0
        topk = runtime.stream_topk
        if topk is None:
            topk = int(spatial * spatial * ratio) - 1
        layout = build_stream_sparse_layout(
            q_windows,
            k_windows,
            temporal_windows=grid_shape[0],
            spatial_grid=(grid_shape[1], grid_shape[2]),
            topk=topk,
            cache_temporal_groups=(
                runtime.stream_cache_blocks
                if cache_temporal_windows is None
                else cache_temporal_windows
            ),
            temporal_block_size=runtime.stream_block_size,
            local_range=self._stream_local_range(),
            is_sparse=self.config.is_sparse,
        )
        batch, heads, query_blocks, block_tokens, head_dim = q_windows.shape
        key_blocks = k_windows.shape[2]
        # Keep the explicitly selected stream backends distinct:
        # ``block_sparse`` uses the BSA extension through run_attention(),
        # while ``triton_block_sparse`` uses the dedicated Triton kernel.
        use_triton_stream = self.config.kernel == "triton_block_sparse"
        if self.config.kernel == "sol_attn":
            # Experimental: comfy-kitchen Sol-Attn routes key blocks itself.
            output = stream_sol_attention(q_windows, k_windows, v_windows, layout.block_mask)
        elif self.config.kernel == "sage_block_sparse":
            # INT8 QK / FP16 P.V with the learned block mask (output changes slightly).
            # Stored straight in token order: no reverse permute / transpose.
            output = stream_sage_attention(
                q_windows, k_windows, v_windows, layout.block_mask,
                token_shape=runtime.token_shape, window=window,
            )
        elif use_triton_stream:
            if stream_block_sparse_attention is None:
                raise ImportError(
                    "kernel='triton_block_sparse' requires the optional "
                    "flashvsr-attn package; install it with "
                    "pip install -e /path/to/flashvsr_attn "
                    "--no-build-isolation --no-deps"
                )
            output = stream_block_sparse_attention(
                q_windows,
                k_windows,
                v_windows,
                layout.block_mask,
                ensure_nonempty=False,
                block_m=runtime.stream_block_m,
            )
        else:
            output = run_attention(
                q_windows.reshape(batch, heads, query_blocks * block_tokens, head_dim),
                k_windows.reshape(batch, heads, key_blocks * block_tokens, head_dim),
                v_windows.reshape(batch, heads, key_blocks * block_tokens, head_dim),
                kernel=self.config.kernel,
                block_mask=layout.block_mask,
                block_token_size=layout.block_token_size,
            )
        token_ordered = self.config.kernel == "sage_block_sparse"
        if not token_ordered:
            output = output.reshape(batch, heads, query_blocks, block_tokens, head_dim)
            output = reverse_heads(output, runtime.token_shape, window, padded_shape)
        next_cache = None
        if use_cache and runtime.stream_write_cache and runtime.stream_compact_cache:
            # The layout retains a contiguous suffix of complete temporal grids.
            # Clone into compact storage: a view would retain the entire KV cat.
            keep = layout.cache_indices.shape[2]
            next_cache = tuple(
                value[:, :, -keep:].detach().clone(memory_format=torch.contiguous_format)
                for value in (k_windows, v_windows)
            )
        elif use_cache and runtime.stream_write_cache:
            gather = layout.cache_indices[..., None, None].expand(
                -1, -1, -1, block_tokens, head_dim
            )
            next_cache = (
                torch.gather(k_windows, 2, gather).detach(),
                torch.gather(v_windows, 2, gather).detach(),
            )
        if not token_ordered:
            output = output.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)
        return self.o(output), next_cache


class SlidingLocalSelfAttention(BlockSparseSelfAttention):
    """Draft sparse spatial range with bidirectional fixed temporal groups."""

    def _standard_layout(self, q_windows, k_windows, grid_shape, window):
        return build_temporal_local_sparse_layout(
            q_windows, k_windows, grid_shape, window, self.config
        )

    def _stream_local_range(self) -> int | None:
        if self.config.sliding.spatial_mode == "local":
            return self.config.sliding.local_range
        return self.config.sparse.local_range

    def forward_stream(
        self, x: torch.Tensor, runtime: AttentionRuntime
    ) -> tuple[
        torch.Tensor,
        tuple[torch.Tensor, torch.Tensor] | None,
    ]:
        if runtime.stream_block_size != self.config.sliding.temporal_block_size:
            raise ValueError(
                "hybrid_sliding stream block size must match the training "
                "temporal block size"
            )
        if self.config.sliding.temporal_mode == "local":
            # Fully local replacement layers are self-contained in the
            # current four-latent group and do not persist KV.
            output, _ = self._forward_stream_impl(x, runtime, use_cache=False)
            return output, None
        if self.config.sliding.temporal_mode == "short_causal":
            return self._forward_stream_impl(
                x,
                runtime,
                use_cache=True,
                cache_temporal_windows=(
                    self.config.sliding.cache_temporal_windows
                ),
            )
        raise ValueError(
            "SlidingLocalSelfAttention requires temporal_mode local or "
            "short_causal"
        )


class CrossAttention(nn.Module):
    def __init__(self, dim: int, context_dim: int, num_heads: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(context_dim, dim)
        self.v = nn.Linear(context_dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = RMSNorm(dim, eps)
        self.norm_k = RMSNorm(dim, eps)

    def forward(self, x: torch.Tensor, context: torch.Tensor, context_mask: torch.Tensor | None = None):
        batch, tokens, dim = x.shape
        q = self.norm_q(self.q(x)).view(
            batch, tokens, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = self.norm_k(self.k(context)).view(
            batch, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(context).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        mask = None if context_mask is None else context_mask[:, None, None, :].bool()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(batch, tokens, dim))


def build_self_attention(dim: int, num_heads: int, config: AttentionConfig, eps: float):
    config.validate()
    if config.backend == "sliding_local":
        return SlidingLocalSelfAttention(dim, num_heads, config, eps)
    if config.is_sparse or config.backend == "sparse":
        return BlockSparseSelfAttention(dim, num_heads, config, eps)
    if config.backend == "dense":
        return DenseSelfAttention(dim, num_heads, config, eps)
    raise NotImplementedError(
        f"Attention backend={config.backend!r} is not implemented"
    )
