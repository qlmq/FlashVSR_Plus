# Modified from the original FlashVSR+ (2026): KV cache offload to reusable pinned buffers, H2D
#   prefetch, GPU-resident layers, row-major residual stream, prompt embedded once per job, FP16
#   sums in the blocks (--dit-dtype fp16).
from __future__ import annotations

import copy
import math
from contextlib import contextmanager
from typing import Optional

import torch
import torch.nn as nn

from .attention import AttentionRuntime
from .blocks import DiTBlock, OutputHead, PendingResidual
from .conditioning import LQProjection
from .config import FlashVSRModelConfig
from .embeddings import sinusoidal_embedding_1d


@contextmanager
def _fp16_sums(enabled: bool):
    """FP16 matrix products add up in FP16 (1.5x as fast) instead of FP32."""
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_fp16_accumulation
    matmul.allow_fp16_accumulation = enabled or before
    try:
        yield
    finally:
        matmul.allow_fp16_accumulation = before


def _offload_cache(state, block_index: int, previous, next_cache, device):
    """Copy a layer's next K/V cache to host memory.

    ``next_cache``: GPU tensors, or views of the trailing blocks of the
    layer's window tensors; ``previous``: the layer's old host cache. Returns
    the host tensors and the event after which the next chunk may read them
    (None for synchronous copies). Keeps dtype and layout, so the cache is
    copied verbatim.
    """
    # Page-locked destinations make CUDA D2H copies asynchronous and avoid
    # the very slow pageable staging path. Copies are enqueued on the transfer
    # stream after the layer's attention; the next chunk waits on the
    # returned event before H2D.
    transfer_stream = getattr(state, "attention_cache_transfer_stream", None)
    current_stream = torch.cuda.current_stream(device) if device.type == "cuda" else None
    retire_after = None
    if transfer_stream is not None and current_stream is not None:
        transfer_stream.wait_stream(current_stream)
        # Every read of this layer's old host cache (the H2D before its
        # attention) precedes this point on the transfer stream.
        retire_after = transfer_stream.record_event()
    host_cache = []
    for cache_index, value in enumerate(next_cache):
        value = value.detach()
        host_value = None
        if getattr(state, "attention_cache_pin_memory", True):
            last = None if previous is None else previous[cache_index]
            host_buffers = getattr(state, "host_buffers", None)
            if host_buffers is not None:
                # The old contents of this buffer were this layer's previous
                # cache. Its last read (the H2D before this layer's attention,
                # on the compute, prefetch or cache copy stream; the compute
                # stream waited for it) is ordered before the transfer
                # stream's wait above, so the D2H below cannot overwrite it
                # early, and a replaced buffer is unregistered only after
                # ``retire_after``. (The pool itself falls back to pageable
                # memory with a message if pinning fails.)
                host_value = host_buffers.get(
                    (block_index, cache_index), value, retire_after=retire_after,
                )
            elif (
                getattr(state, "reuse_host_cache", False)
                and last is not None
                and last.device.type == "cpu"
                and last.is_pinned()
                and last.shape == value.shape
                and last.dtype == value.dtype
            ):
                # H2D consumption precedes the attention on the compute
                # stream. The transfer stream wait above prevents overwriting
                # a still-read source.
                host_value = last
            else:
                try:
                    host_value = torch.empty(value.shape, dtype=value.dtype, pin_memory=True)
                except RuntimeError:
                    # Gracefully fall back on systems with an insufficient
                    # pinned-memory limit. Correctness is unchanged; only
                    # transfer throughput degrades. A failed pin allocation
                    # cannot be queued on the transfer stream; copy
                    # synchronously from here on.
                    if transfer_stream is not None:
                        transfer_stream.synchronize()
                        transfer_stream = None
        if host_value is None:
            host_value = value.to(device="cpu")
        elif transfer_stream is not None:
            value.record_stream(transfer_stream)
            with torch.cuda.stream(transfer_stream):
                _copy_to_host(host_value, value)
        else:
            _copy_to_host(host_value, value)
        host_cache.append(host_value)
    ready_event = None
    if transfer_stream is not None:
        ready_event = transfer_stream.record_event()
    return tuple(host_cache), ready_event


def _copy_to_host(host: torch.Tensor, value: torch.Tensor) -> None:
    """``host.copy_(value, non_blocking=True)`` for a ``[B, H, blocks, ...]``
    value whose (batch, head) slabs are contiguous but apart: each slab is
    copied on its own (a strided copy would first gather them on the GPU)."""
    if value.is_contiguous():
        host.copy_(value, non_blocking=True)
        return
    for target, source in zip(host.flatten(0, 1), value.flatten(0, 1)):
        target.copy_(source, non_blocking=True)


class FlashVSRDiT(nn.Module):
    # --dit-dtype fp16: FP16 sums (_fp16_sums) in the blocks' large layers. The embeddings and the
    # head keep FP32 ones: they take no time, and half of the whole error came from them (PSNR
    # against an FP32 DiT 57.6 instead of 54.5 dB).
    fp16_sums = False

    def __init__(self, config: FlashVSRModelConfig):
        super().__init__()
        config.validate()
        self.config = config
        dit = config.dit
        self.dim = dit.dim
        self.freq_dim = dit.freq_dim
        self.patch_size = tuple(dit.patch_size)
        self.patch_embedding = nn.Conv3d(
            dit.in_channels, dit.dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(dit.text_dim, dit.dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dit.dim, dit.dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(dit.freq_dim, dit.dim), nn.SiLU(), nn.Linear(dit.dim, dit.dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dit.dim, dit.dim * 6))

        base_attention = copy.deepcopy(config.attention)
        if base_attention.backend == "hybrid_sliding":
            base_attention.backend = (
                "sparse"
                if (
                    base_attention.is_sparse
                    or base_attention.sparse.local_range is not None
                )
                else "dense"
            )
        if base_attention.is_causal:
            patch_t = self.patch_size[0]
            if not base_attention.causal.pad_to_block and base_attention.causal.block_size_frames % patch_t:
                raise ValueError("causal block_size_frames must be divisible by temporal patch size")
            base_attention.causal.block_size_frames = math.ceil(
                base_attention.causal.block_size_frames / patch_t
            )

        replacement_layers = set(config.replacement.layers)
        attentions = []
        for layer_index in range(dit.num_layers):
            attention = copy.deepcopy(base_attention)
            if layer_index in replacement_layers:
                if attention.sliding.spatial_mode == "local":
                    attention.sparse.local_range = attention.sliding.local_range
                if attention.sliding.temporal_mode == "local":
                    attention.backend = "sliding_local"
                    # Temporal locality uses equality between fixed groups,
                    # not the original causal <= relation.
                    attention.is_causal = False
                    attention.causal.block_size_frames = 1
                elif attention.sliding.temporal_mode == "short_causal":
                    # Keep a bounded causal bridge into the previous
                    # chunk. The specialized layout matches the one-window
                    # stream cache used by this layer.
                    attention.backend = "sliding_local"
                else:
                    # Spatial-only ablation: change only local_range. Keep
                    # the original causal mask and normal stream KV cache.
                    attention.backend = "sparse"
            attentions.append(attention)
        self.blocks = nn.ModuleList(
            DiTBlock(dit.dim, dit.num_heads, dit.ffn_dim, attention, dit.eps)
            for attention in attentions
        )
        self.head = OutputHead(dit.dim, dit.out_channels, self.patch_size, dit.eps)
        self.LQ_proj_in = (
            LQProjection(config.lq_projection, dit.dim) if config.lq_projection.enabled else None
        )

    def patchify(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        x = self.patch_embedding(x)
        shape = tuple(x.shape[2:])
        return x.permute(0, 2, 3, 4, 1).flatten(1, 3), shape

    def unpatchify(self, x: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        batch = x.shape[0]
        frames, height, width = shape
        pt, ph, pw = self.patch_size
        channels = self.config.dit.out_channels
        x = x.view(batch, frames, height, width, pt, ph, pw, channels)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(
            batch, channels, frames * pt, height * ph, width * pw
        )

    def forward(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        *,
        lq_video: Optional[torch.Tensor] = None,
        layer_conditions: Optional[list[torch.Tensor]] = None,
        frame_valid_mask: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(f"DiT input must be [B,C,F,H,W], got {x.shape}")
        if timestep.ndim == 0:
            timestep = timestep.expand(x.shape[0])
        time_embedding = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(dtype=x.dtype))
        time_modulation = self.time_projection(time_embedding).unflatten(1, (6, self.dim))
        context = self.text_embedding(context)
        x, token_shape = self.patchify(x)
        if lq_video is not None:
            if self.LQ_proj_in is None:
                raise ValueError("lq_video was provided but LQ projection is disabled")
            if layer_conditions is not None:
                raise ValueError("Provide lq_video or layer_conditions, not both")
            layer_conditions = self.LQ_proj_in(lq_video)
        if frame_valid_mask is not None and frame_valid_mask.shape[-1] != token_shape[0]:
            expected_frames = token_shape[0] * self.patch_size[0]
            if frame_valid_mask.shape[-1] != expected_frames:
                raise ValueError(
                    f"frame_valid_mask has {frame_valid_mask.shape[-1]} frames, expected "
                    f"{token_shape[0]} token frames or {expected_frames} input frames"
                )
            frame_valid_mask = frame_valid_mask.view(
                frame_valid_mask.shape[0], token_shape[0], self.patch_size[0]
            ).all(dim=-1)
        runtime = AttentionRuntime(
            token_shape=token_shape,
            frame_valid_mask=frame_valid_mask,
        )
        for block_index, block in enumerate(self.blocks):
            if layer_conditions is not None and block_index < len(layer_conditions):
                condition = layer_conditions[block_index].to(device=x.device, dtype=x.dtype)
                if condition.shape != x.shape:
                    raise ValueError(
                        f"LQ condition {block_index} has shape {condition.shape}, expected {x.shape}"
                    )
                x = x + condition
            x = block(x, context, time_modulation, runtime, context_mask)
        return self.unpatchify(self.head(x, time_embedding), token_shape)

    def forward_stream(
        self,
        x: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        *,
        layer_conditions: list[torch.Tensor],
        state,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Numerically compatible FlashVSR 1.1 streaming DiT forward."""
        # The runners pass the same timestep object for every chunk and tile
        # (one denoising step): compute the time embedding and modulation
        # once per job and hand the blocks the same object, so they can keep
        # their modulation chunks too. Same values.
        cached_time = getattr(self, "_time_cache", None)
        if cached_time is not None and cached_time[0] is timestep and cached_time[1] == x.dtype:
            time_embedding, time_modulation = cached_time[2], cached_time[3]
        else:
            source_timestep = timestep
            if timestep.ndim == 0:
                timestep = timestep.expand(x.shape[0])
            time_embedding = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, timestep).to(dtype=x.dtype)
            )
            time_modulation = self.time_projection(time_embedding).unflatten(1, (6, self.dim))
            self._time_cache = (source_timestep, x.dtype, time_embedding, time_modulation)
        # The prompt is the same tensor for every chunk and tile: embed it
        # once and hand the cross-attention layers the same object, so they
        # can keep its K/V too (see CrossAttention._context_kv). Same values.
        cached = getattr(self, "_context_cache", None)
        if cached is not None and cached[0] is context:
            context = cached[1]
        else:
            source = context
            context = self.text_embedding(context)
            self._context_cache = (source, context)
        x, token_shape = self.patchify(x)
        # patchify returns a channels-first view. Without this copy every
        # residual tensor inherits that layout, so the fused Triton
        # element-wise kernels fall back to eager and each Linear input is
        # copied first. Same values, about 10% less DiT time.
        x = x.contiguous()
        expected_frames = 4
        if token_shape[0] != expected_frames:
            raise ValueError(
                f"FlashVSR stream chunk {state.chunk_index} requires {expected_frames} "
                f"latent frames, got {token_shape[0]}"
            )
        if len(state.attention_cache) not in {0, len(self.blocks)}:
            raise ValueError("attention cache must be empty or contain one entry per DiT block")
        old_caches = state.attention_cache
        old_ready_events = getattr(state, "attention_cache_ready_events", [])
        # Move ownership out of the long-lived state before updating layers.
        # Each old layer cache is released immediately after that layer has
        # consumed it, instead of keeping complete old and new cache sets
        # alive until the end of the DiT forward.
        state.attention_cache = []
        state.attention_cache_ready_events = []
        next_caches = []
        next_ready_events = []
        offload_layers = getattr(state, "attention_cache_offload_layers", frozenset())
        if offload_layers and max(offload_layers) >= len(self.blocks):
            raise ValueError(
                f"stream cache offload layer index exceeds DiT depth {len(self.blocks)}"
            )
        prefetch_stream = getattr(state, "attention_cache_prefetch_stream", None)
        # x may be a PendingResidual between blocks.
        device, hidden_shape = x.device, x.shape
        if prefetch_stream is None or device.type != "cuda" or not old_caches:
            prefetch_stream = None
        prefetched: dict[int, tuple] = {}

        def prefetch(index: int) -> None:
            # Copy layer ``index``'s host cache to the GPU on the prefetch
            # stream so the transfer overlaps the current layer's compute. It
            # goes straight in front of the space for the layer's new K/V
            # (BlockSparseSelfAttention.prefixed_cache), allocated here on the
            # compute stream. Values are copied verbatim.
            if index >= len(old_caches) or old_caches[index] is None:
                return
            entry = old_caches[index]
            prefixed_cache = getattr(self.blocks[index].self_attn, "prefixed_cache", None)
            if prefixed_cache is None or not all(
                isinstance(t, torch.Tensor) and t.device.type == "cpu" and t.is_pinned()
                for t in entry
            ):
                return
            ready = old_ready_events[index] if old_ready_events else None
            if ready is not None:
                # The previous chunk's D2H into this host buffer must land first.
                prefetch_stream.wait_event(ready)
                old_ready_events[index] = None
            prefixed = prefixed_cache(entry, hidden_shape, device, prefetch_stream)
            prefetched[index] = (prefixed, prefetch_stream.record_event())

        if prefetch_stream is not None:
            prefetch(0)
        run_ahead = []
        for block_index, block in enumerate(self.blocks):
            if block_index < len(layer_conditions):
                if isinstance(x, PendingResidual):
                    x = x.resolve()
                condition = layer_conditions[block_index].to(device=device, dtype=x.dtype)
                if condition.shape != x.shape:
                    raise ValueError(
                        f"stream LQ condition {block_index} has {condition.shape}, expected {x.shape}"
                    )
                x = x + condition
                del condition
                if isinstance(layer_conditions, list):
                    layer_conditions[block_index] = None  # used once: free it
            prefixed = None
            cache = (
                None
                if not old_caches
                else old_caches[block_index]
            )
            if old_caches:
                old_caches[block_index] = None
                if old_ready_events:
                    ready_event = old_ready_events[block_index]
                    old_ready_events[block_index] = None
                else:
                    ready_event = None
            else:
                ready_event = None
            if block_index in prefetched:
                # The D2H of this layer's new cache (after its attention, on
                # the transfer stream) is ordered after this wait, so it
                # cannot overwrite the host buffer before the prefetch has
                # read it.
                prefixed, done = prefetched.pop(block_index)
                torch.cuda.current_stream(device).wait_event(done)
                ready_event = None
                del done
            if prefetch_stream is not None:
                prefetch(block_index + 1)
            if ready_event is not None and device.type == "cuda":
                # The previous chunk's D2H copy may still be in flight on
                # the transfer stream. This wait orders the host source before
                # the H2D copy performed by attention on the main stream.
                torch.cuda.current_stream(device).wait_event(ready_event)
            stored = []
            store_cache = None
            if block_index in offload_layers:
                def store_cache(next_cache, index=block_index, previous=cache, stored=stored):
                    host_cache, event = _offload_cache(
                        state, index, previous, next_cache, device
                    )
                    stored.append(event)
                    return host_cache
            runtime = AttentionRuntime(
                token_shape=token_shape,
                temporal_offset=4 * state.chunk_index,
                stream_cache=None if prefixed is not None else cache,
                stream_prefixed=prefixed,
                stream_store_cache=store_cache,
                stream_key_centers=state.attention_key_centers,
                stream_topk=state.attention_topk,
                stream_cache_blocks=state.attention_cache_blocks,
                stream_block_size=state.attention_block_size,
                stream_ffn_chunk_tokens=state.ffn_chunk_tokens,
                stream_block_m=state.attention_block_m,
                stream_write_cache=getattr(state, "write_cache", True),
                stream_release_workspaces=getattr(state, "release_attention_workspaces", False),
            )
            del prefixed  # the attention layer frees it once its KV is stored
            trace = state.memory_trace
            if trace is not None and device.type == "cuda":
                def cache_stats(value):
                    if value is None:
                        return {"tokens": 0, "bytes": 0, "device": None}
                    k, v = value
                    return {
                        "tokens": int(k.shape[2]),
                        "bytes": int(k.numel() * k.element_size() + v.numel() * v.element_size()),
                        "device": str(k.device),
                    }

                before_cache = cache_stats(cache)
                trace.append({
                    "chunk": int(state.chunk_index),
                    "layer": int(block_index),
                    "stage": "before",
                    "attention": type(block.self_attn).__name__,
                    "alloc_mib": torch.cuda.memory_allocated(device) / 1024**2,
                    "reserved_mib": torch.cuda.memory_reserved(device) / 1024**2,
                    "peak_alloc_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                    "x_tokens": int(hidden_shape[1]),
                    "old_cache_tokens": before_cache["tokens"],
                    "old_cache_bytes": before_cache["bytes"],
                    "old_cache_device": before_cache["device"],
                })
            try:
                # The next block adds this one's FFN residual while it reads
                # it, unless an LQ condition or the head comes in between.
                with _fp16_sums(self.fp16_sums):
                    x, next_cache = block.forward_stream(
                        x, context, time_modulation, runtime, context_mask,
                        defer_residual=(block_index + 1 < len(self.blocks)
                                        and block_index + 1 >= len(layer_conditions)),
                    )
            except Exception as error:
                if trace is not None and device.type == "cuda":
                    trace.append({
                        "chunk": int(state.chunk_index),
                        "layer": int(block_index),
                        "stage": "error",
                        "error_type": type(error).__name__,
                        "error": str(error).splitlines()[0],
                        "alloc_mib": torch.cuda.memory_allocated(device) / 1024**2,
                        "reserved_mib": torch.cuda.memory_reserved(device) / 1024**2,
                        "peak_alloc_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                    })
                raise
            # A cache is consumed only by the same layer on the next stream
            # chunk. Moving selected caches to host memory changes residency,
            # not mask construction or arithmetic. The attention layer stores
            # its cache itself (store_cache) as soon as it has run; this is
            # for layers that only return it.
            if block_index in offload_layers and next_cache is not None and not stored:
                next_cache = store_cache(next_cache)
            next_ready_events.append(stored[0] if stored else None)
            if trace is not None and device.type == "cuda":
                next_stats = cache_stats(next_cache)
                trace.append({
                    "chunk": int(state.chunk_index),
                    "layer": int(block_index),
                    "stage": "after",
                    "attention": type(block.self_attn).__name__,
                    "alloc_mib": torch.cuda.memory_allocated(device) / 1024**2,
                    "reserved_mib": torch.cuda.memory_reserved(device) / 1024**2,
                    "peak_alloc_mib": torch.cuda.max_memory_allocated(device) / 1024**2,
                    "next_cache_tokens": next_stats["tokens"],
                    "next_cache_bytes": next_stats["bytes"],
                    "next_cache_device": next_stats["device"],
                })
            next_caches.append(next_cache)
            del runtime, cache, store_cache
            if device.type == "cuda":
                # Keep the CPU at most one layer ahead of the GPU. The KV of a
                # layer is record_stream()ed to the transfer stream; freed by
                # the CPU before the GPU has run that layer, its block cannot
                # be reused until then, so many layers ahead the allocator
                # takes new memory (4K Balanced reserved 13.6 vs 12.2 GiB with
                # no limit). Waiting for the layer before this one does not
                # empty the queue: this one is queued already.
                run_ahead.append(torch.cuda.current_stream(device).record_event())
                if len(run_ahead) > 1:
                    run_ahead.pop(0).synchronize()
        state.attention_cache = next_caches
        state.attention_cache_ready_events = next_ready_events
        return self.unpatchify(self.head(x, time_embedding), token_shape)
