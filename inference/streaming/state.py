# Modified from the original FlashVSR+ (2026): host buffer pool and KV prefetch stream fields.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class StreamState:
    chunk_index: int = 0
    input_frame_offset: int = 0
    output_frame_offset: int = 0
    attention_cache: list[Any] = field(default_factory=list)
    attention_topk: int | None = None
    attention_cache_blocks: int = 3
    attention_block_size: int = 1
    decoder_state: Any = None
    # Filled only when InferenceConfig.profile_memory is enabled.
    memory_trace: list[dict[str, Any]] | None = None
    ffn_chunk_tokens: int | None = None
    attention_block_m: int = 128
    # Layer-local KV caches persisted on host memory between chunks.
    attention_cache_offload_layers: frozenset[int] = field(default_factory=frozenset)
    attention_cache_pin_memory: bool = True
    # Optional CUDA copy stream/event state used by pinned KV offload.
    attention_cache_ready_events: list[Any] = field(default_factory=list)
    attention_cache_transfer_stream: Any = None
    # Experimental exact-copy optimizations, selected by DiT-only benchmarks.
    compact_cache: bool = False
    reuse_host_cache: bool = False
    write_cache: bool = True
    release_attention_workspaces: bool = False
    # Optional HostBufferPool scope: offloaded KV is copied into one reusable,
    # exact-size page-locked buffer per (layer, k/v) instead of a fresh
    # caching-allocator block every chunk.
    host_buffers: Any = None
    # Optional CUDA stream that copies the next layer's host KV cache to the
    # GPU while the current layer computes (H2D prefetch, one layer ahead).
    attention_cache_prefetch_stream: Any = None
    # GPU buffers of that prefetch (two sets, used alternately), keyed by
    # ``layer % 2``. Created by the DiT when None; the tiled runner hands all
    # tiles the same dict, since tiles run one after another.
    attention_cache_prefetch_buffers: dict[int, Any] | None = None
