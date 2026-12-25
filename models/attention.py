# Modified from the original FlashVSR+ (2026): direct KV cache concatenation, RoPE into the
#   window layout, fp16_block_sparse and int8_block_sparse (INT8 KV cache) backends, fused Q/K/V
#   projection, Q/K RMSNorm inside RoPE, cached prompt K/V, deduplicated prompt keys.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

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
from .attention_backends import fp16, int8
from .attention_backends.sparse import (
    build_stream_sparse_layout, partition_heads, reverse_heads, windows_to_tokens,
)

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
    stream_write_cache: bool = True
    stream_release_workspaces: bool = False
    # Instead of stream_cache: the tensors of BlockSparseSelfAttention.prefixed_cache
    # (the cache already uploaded in front of the current blocks' space). Taken
    # (set to None) by the attention layer.
    stream_prefixed: Optional[tuple] = None
    # Stores the layer's next cache (called with views of K and V, right after
    # the attention) and returns what to keep; without it the views are cloned.
    stream_store_cache: Optional[Callable] = None
    # What int8_block_sparse subtracts from the keys: a layer -> its heads' means
    # over the first chunk. Belongs to the stream's caches (StreamState).
    stream_key_centers: dict = field(default_factory=dict)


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

    def row_scale(self, x: torch.Tensor) -> torch.Tensor | None:
        """What ``forward`` multiplies each row of ``x`` by before the weight, for the RoPE
        kernel, which then applies the norm while it reads ``x``; None when unsupported."""
        return fused_ops.rms_row_scale(x, self.weight, self.eps)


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
        """Q, K and V projections; one GEMM when --dit-quant int8 / w4a4 fused them
        (column slices of its output, bit-identical to the separate layers)."""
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


_CACHE_COPY_STREAMS: dict = {}


def _cache_copy_stream(device):
    """The side stream that uploads host KV caches (one per device)."""
    stream = _CACHE_COPY_STREAMS.get(device)
    if stream is None:
        stream = _CACHE_COPY_STREAMS[device] = torch.cuda.Stream(device)
    return stream


def _cache_prefixed(cache: torch.Tensor, current_shape, dtype: torch.dtype, device, copy_stream=None):
    """``[B,H,cached+blocks,...]`` holding ``cache`` in its leading blocks.

    Returns the whole tensor and the view of its trailing ``current_shape``
    blocks for the caller to fill, so that the whole equals
    ``torch.cat([cache.to(current), current], dim=2)`` without copying
    ``current`` a second time.

    The leading part is strided across (batch, head); a host->device copy
    into a strided target would be staged through a temporary GPU tensor, so
    each (batch, head) slab, contiguous on both sides, is copied on its own.

    Without ``copy_stream`` the cache is copied synchronously on the current
    stream. With it, the output is still allocated on the current stream (a
    block allocated on the copy stream would sit in that stream's own pool,
    which the compute stream's freed KV blocks cannot serve: 4K full-frame
    ran out of memory), the copy stream first waits for everything queued
    on the current stream (earlier users of the reused memory, and the wait
    for the previous chunk's D2H into the host buffer), and the copies run
    there asynchronously. The caller must make the current stream wait for
    the copy stream before reading the output; the host buffer is not
    rewritten before that (the D2H of the next cache is queued after this
    layer on the transfer stream).
    """
    shape = list(current_shape)
    cached = cache.shape[2]
    shape[2] += cached
    output = torch.empty(shape, dtype=dtype, device=device)
    leading = output.view(-1, *shape[2:])
    source = cache.reshape(-1, *cache.shape[2:])
    if copy_stream is not None:
        copy_stream.wait_stream(torch.cuda.current_stream(output.device))
        with torch.cuda.stream(copy_stream):
            for index in range(leading.shape[0]):
                leading[index, :cached].copy_(source[index], non_blocking=True)
    else:
        for index in range(leading.shape[0]):
            leading[index, :cached].copy_(source[index])
    return output, output[:, :, cached:]


class BlockSparseSelfAttention(DenseSelfAttention):
    """Wan-style 3D-window draft mask with selectable sparse kernel."""

    def _standard_layout(self, q_windows, k_windows, grid_shape, window):
        return build_sparse_layout(q_windows, k_windows, grid_shape, window, self.config)

    def _stream_local_range(self) -> int | None:
        return self.config.sparse.local_range

    def prefixed_cache(self, cache, x_shape, device, copy_stream=None) -> tuple:
        """``(k_full, k_tail, v_full, v_tail)`` for ``AttentionRuntime.stream_prefixed``:
        the cached K/V with space for the current chunk's blocks behind them
        (see _cache_prefixed). ``x_shape`` is the token tensor's shape."""
        return tuple(
            tensor
            for value, (shape, dtype) in zip(cache, self._kv_format(x_shape))
            for tensor in _cache_prefixed(value, shape, dtype, device, copy_stream=copy_stream)
        )

    def _kv_format(self, x_shape) -> tuple:
        """((shape, dtype) of K, the same of V) for the windows of one chunk."""
        window = self.config.sparse.window_size
        block_tokens = window[0] * window[1] * window[2]
        blocks = (x_shape[0], self.num_heads, x_shape[1] // block_tokens)
        if self.config.kernel == "int8_block_sparse":
            return (
                ((*blocks, int8.KEY_BYTES), torch.uint8), ((*blocks, int8.VALUE_BYTES), torch.uint8)
            )
        # x is not projected yet: the K/V dtype is the model's (checked in
        # _forward_stream_impl).
        return (((*blocks, block_tokens, self.head_dim), self.norm_k.weight.dtype),) * 2

    def _pack_qkv(self, q_proj, k_proj, v_proj, runtime, window, k_out, v_out) -> torch.Tensor:
        """int8_block_sparse: write the chunk's K and V windows in INT8 to ``k_out`` and
        ``v_out`` and return the Q windows. Q comes last: the windows of K are gone by
        then, and the caller frees the projections (one tensor for all three) right after."""
        int8.pack_values(v_proj, runtime.token_shape, v_out)

        def rotated(projected, norm):
            # The RMSNorm is applied inside the RoPE kernel where possible.
            scale = norm.row_scale(projected)
            return apply_rope_3d_windows(
                self._heads(projected if scale is not None else norm(projected)),
                runtime.token_shape, window, temporal_offset=runtime.temporal_offset,
                norm=None if scale is None else (scale, norm.weight),
            )

        k_windows = rotated(k_proj, self.norm_k)
        center = runtime.stream_key_centers.get(self)
        if center is None:
            center = k_windows.mean(dim=(2, 3), dtype=torch.float32)
            runtime.stream_key_centers[self] = center
        int8.pack_keys(k_windows, center, k_out)
        del k_windows
        return rotated(q_proj, self.norm_q)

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
        packed = self.config.kernel == "int8_block_sparse"
        k_full = v_full = k_tail = v_tail = None
        # x may be an Int8Activation / Int4Activation (quantized with its LayerNorm).
        x_device = x.device if isinstance(x, torch.Tensor) else x.qdata.device
        cache_ready = None
        # The current K/V blocks are written straight behind the cached ones
        # (RoPE / window partition output) instead of being copied again to
        # concatenate them. Bit-identical. With --kv-prefetch the DiT has
        # uploaded the cache in front of them already (stream_prefixed). Else
        # a host cache is uploaded on a side stream started before the Q/K/V
        # projection, so the copy overlaps that work instead of stalling the
        # CPU and the GPU queue every layer.
        if use_cache and runtime.stream_prefixed is not None:
            k_full, k_tail, v_full, v_tail = runtime.stream_prefixed
            runtime.stream_prefixed = None  # freed below, not with the runtime
        elif use_cache and runtime.stream_cache is not None:
            copy_stream = None
            if x_device.type == "cuda" and runtime.stream_cache[0].device.type == "cpu":
                copy_stream = _cache_copy_stream(x_device)
            k_full, k_tail, v_full, v_tail = self.prefixed_cache(
                runtime.stream_cache, x.shape, x_device, copy_stream
            )
            if copy_stream is not None:
                cache_ready = copy_stream.record_event()
        q_proj, k_proj, v_proj = self._project_qkv(x)
        k_pooled = None  # the mean of each key window, for the draft mask
        if packed:
            if k_full is None:
                k_full, v_full = k_tail, v_tail = [
                    torch.empty(shape, dtype=dtype, device=x_device)
                    for shape, dtype in self._kv_format(x.shape)
                ]
            q_windows = self._pack_qkv(q_proj, k_proj, v_proj, runtime, window, k_tail, v_tail)
            del q_proj, k_proj, v_proj
            if cache_ready is not None:
                torch.cuda.current_stream(x_device).wait_event(cache_ready)
            k_pooled = int8.key_means(k_full)
        else:
            # The Q/K RMSNorm is applied inside the RoPE kernel (only the
            # per-token rstd is computed first; same values).
            q_scale = self.norm_q.row_scale(q_proj)
            k_scale = self.norm_k.row_scale(k_proj) if q_scale is not None else None
            q_windows = apply_rope_3d_windows(
                self._heads(q_proj if q_scale is not None else self.norm_q(q_proj)),
                runtime.token_shape,
                window,
                temporal_offset=runtime.temporal_offset,
                norm=None if q_scale is None else (q_scale, self.norm_q.weight),
            )
            del q_scale
            k_heads = self._heads(k_proj if k_scale is not None else self.norm_k(k_proj))
            if k_full is not None and (
                k_heads.dtype != k_full.dtype or v_proj.dtype != v_full.dtype
            ):
                raise RuntimeError(
                    f"stream KV cache prepared as {k_full.dtype}/{v_full.dtype}, "
                    f"projection gave {k_heads.dtype}/{v_proj.dtype}"
                )
            if cache_ready is not None:
                torch.cuda.current_stream(x_device).wait_event(cache_ready)
            k_windows = apply_rope_3d_windows(
                k_heads,
                runtime.token_shape,
                window,
                temporal_offset=runtime.temporal_offset,
                out=k_tail,
                norm=None if k_scale is None else (k_scale, self.norm_k.weight),
            )
            del k_scale
            del k_heads
            v = self._heads(v_proj)
            del q_proj, k_proj, v_proj
            v_windows, _, _ = partition_heads(v, runtime.token_shape, window, out=v_tail)
            if runtime.stream_release_workspaces:
                # Window partition has its own storage; the unpartitioned V is
                # no longer consumed by this inference-only path.
                del v
        if k_full is not None:
            k_windows, v_windows = k_full, v_full
            del k_tail, v_tail
        grid_shape = tuple(size // win for size, win in zip(runtime.token_shape, window))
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
            k_pooled=k_pooled,
        )
        del k_pooled  # a view of k_full
        batch, heads, query_blocks, block_tokens, head_dim = q_windows.shape
        key_blocks = k_windows.shape[2]
        # Keep the explicitly selected stream backends distinct:
        # ``block_sparse`` uses the BSA extension through run_attention(),
        # while ``triton_block_sparse`` uses the dedicated Triton kernel.
        use_triton_stream = self.config.kernel == "triton_block_sparse"
        in_token_order = packed or self.config.kernel == "fp16_block_sparse"
        if in_token_order:
            attend = int8.stream_int8_attention if packed else fp16.stream_fp16_attention
            output = attend(q_windows, k_windows, v_windows, layout.block_mask, runtime.token_shape)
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
        if not in_token_order:
            # The token shape is divisible by the window (checked above).
            output = windows_to_tokens(
                output.reshape(batch, heads, query_blocks * block_tokens, head_dim),
                runtime.token_shape, window,
            )
        next_cache = None
        if use_cache and runtime.stream_write_cache:
            # The trailing blocks (complete temporal windows) are the next
            # cache. Offloaded caches go straight from these views to host
            # memory (stream_store_cache); a cache staying on the GPU is
            # copied so that it does not keep the whole window tensors
            # (0.9 GiB each at 4K full frame) alive.
            del q_windows
            start = key_blocks - layout.cache_blocks
            next_cache = (
                k_windows[:, :, start:].detach(), v_windows[:, :, start:].detach()
            )
            del k_windows, k_full, v_windows, v_full
            if runtime.stream_store_cache is not None:
                next_cache = runtime.stream_store_cache(next_cache)
            else:
                next_cache = tuple(
                    value.clone(memory_format=torch.contiguous_format) for value in next_cache
                )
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


_COUNT_BIASES: dict = {}


def _count_biases(count: int, dtype: torch.dtype) -> list[float]:
    """Logit biases, exactly representable in ``dtype``, whose exponentials
    sum to ``count`` as closely as one to three slots allow (a single
    log(count) rounded to bfloat16 is up to 1.6% off)."""
    key = (count, dtype)
    if key in _COUNT_BIASES:
        return _COUNT_BIASES[key]
    if count == 1:
        return [0.0]
    import math

    target = float(count)
    bits = torch.arange(-(2 ** 15), 2 ** 15, dtype=torch.int32).to(torch.int16)
    values = bits.view(dtype).double()
    values = values[torch.isfinite(values)]
    values = values[(values > math.log(target) - 6) & (values <= math.log(target))].unique()

    def rounded_log(x: torch.Tensor) -> torch.Tensor:
        return torch.log(x.clamp_min(1e-30)).to(dtype).double()

    one = rounded_log(torch.tensor(target, dtype=torch.float64))
    best = (abs(float(one.exp()) - target), [float(one)])
    rest = target - values.exp()
    ok = rest > 0
    second = rounded_log(rest)
    err = (values.exp() + second.exp() - target).abs().masked_fill(~ok, float("inf"))
    i = int(err.argmin())
    if float(err[i]) < best[0]:
        best = (float(err[i]), [float(values[i]), float(second[i])])
    if best[0] > 1e-5 * target:
        small = values[:: max(1, len(values) // 1500)]
        pair = small[:, None].exp() + small[None, :].exp()
        rest = target - pair
        third = rounded_log(rest)
        err = (pair + third.exp() - target).abs().masked_fill(rest <= 0, float("inf"))
        i = int(err.argmin())
        if float(err.flatten()[i]) < best[0]:
            a, b = divmod(i, len(small))
            best = (float(err.flatten()[i]), [float(small[a]), float(small[b]), float(third.flatten()[i])])
    _COUNT_BIASES[key] = best[1]
    return best[1]


_CONTEXT_PLAN: list = []


def _context_plan(context: torch.Tensor):
    """Gather indices and logit bias that attend to each distinct context row
    once, weighted by how often it occurs (the prompt is 61 tokens padded
    with 451 identical rows). None when there is little to gain."""
    if _CONTEXT_PLAN and _CONTEXT_PLAN[0] is context:
        return _CONTEXT_PLAN[1]
    plan = None
    if context.shape[0] == 1:
        rows = context[0]
        unique, inverse, counts = torch.unique(
            rows, dim=0, return_inverse=True, return_counts=True
        )
        if unique.shape[0] * 2 <= rows.shape[0]:
            first = torch.full((unique.shape[0],), rows.shape[0], dtype=torch.long, device=rows.device)
            first = first.scatter_reduce(
                0, inverse, torch.arange(rows.shape[0], device=rows.device), "amin"
            )
            slots, biases = [], []
            for row, count in zip(first.tolist(), counts.tolist()):
                for bias in _count_biases(count, context.dtype):
                    slots.append(row)
                    biases.append(bias)
            while len(slots) % 8:
                slots.append(slots[0])
                biases.append(float("-inf"))
            index = torch.tensor(slots, dtype=torch.long, device=context.device)
            bias = torch.tensor(biases, dtype=context.dtype, device=context.device)
            plan = (index, bias.view(1, 1, 1, -1))
    _CONTEXT_PLAN[:] = [context, plan]
    return plan


class CrossAttention(nn.Module):
    # --cross-attn-dedup: attend to repeated context rows once, with a logit
    # bias of log(count). Mathematically the same; the result changes by
    # rounding (relative 7e-4, like flash vs math attention).
    dedup_context = False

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
        k, v, bias = self._context_kv(context, context_mask)
        if bias is not None:
            mask = bias.expand(batch, self.num_heads, tokens, -1)
        else:
            mask = None if context_mask is None else context_mask[:, None, None, :].bool()
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(out.transpose(1, 2).reshape(batch, tokens, dim))

    def _context_kv(self, context: torch.Tensor, context_mask: torch.Tensor | None):
        """K/V of the context, kept while the same context tensor comes back
        (every chunk and tile of a job; DiT.forward_stream embeds it once)."""
        cached = getattr(self, "_context_cache", None)
        if (
            cached is not None and cached[0] is context and cached[1] is context_mask
        ):
            return cached[2:]
        bias = None
        source = context
        if self.dedup_context and context_mask is None and not torch.is_grad_enabled():
            plan = _context_plan(context)
            if plan is not None:
                index, bias = plan
                source = context.index_select(1, index)
        batch = source.shape[0]
        k = self.norm_k(self.k(source)).view(
            batch, -1, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = self.v(source).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        if not torch.is_grad_enabled():
            self._context_cache = (context, context_mask, k, v, bias)
        return k, v, bias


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
