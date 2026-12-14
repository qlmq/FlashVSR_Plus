"""Spatially tiled (or full-frame) stream inference.

With ``tiling.full_frame`` a single tile covers the whole frame, padded to the
model's 128-pixel grid and cropped after decoding; every DiT layer's KV cache
lives in host memory between chunks, so 4K fits in 16 GB without tiling.

All tiles advance through the video together, one 4-latent stream chunk at a
time. Each tile owns its DiT KV cache, LQ-projection causal-conv cache and
TinyDecoder temporal memory; while another tile runs, that state is parked
in host memory. Decoded tile chunks are feather-blended into a full-frame
tensor in memory, temporally merged, color corrected against the
full-frame LQ reference and handed to the writer. No intermediate files.
"""

from __future__ import annotations

import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

import numpy as np
import torch

from inference.config import INPUT_MULTIPLE, TEMPORAL_DOWNSAMPLE
from inference.postprocessing import WaveletColorCorrector
from inference.output import quantize_frames, video_to_frames
from inference.preprocessing import TemporalVideoStream
from inference.preprocessing.input import lq_to
from inference.streaming import StreamState
from inference.streaming.gpu_memory import GpuMemory, ResidentBudget
from inference.streaming.host_memory import HostBufferPool, ScopedHostBuffers
from inference.tiling import (
    TileRegion, auto_tile_size, padded_extent, plan_tiles, tile_weights,
)
from inference.timing import ChunkProgress, StageTimer

from inference.streaming.parking import ParkedWeights
from models.lq_int8 import release_scratch

from .base import RunnerOutput
from .blending import Blend
from .stream import StreamRunner, _merge_segment_groups


class _FrameDownload:
    """Hands each chunk's integer frames to the writer without stalling the GPU.

    The frames are quantized on the GPU as before; instead of a synchronous
    copy to pageable memory (about 4.4 GB/s, 2 s per 180 4K 16-bit frames on
    the critical path) they go to a page-locked buffer on a side stream, so
    the copy engine overlaps the next chunk's compute. A worker thread waits
    for the copy, moves the frames into a numpy-owned array (the writer
    thread frees those; see video_to_frames) and appends them in chunk
    order. Two buffers alternate; reusing one first waits for its delivery,
    which also passes the writer's back-pressure on. Bit-identical.
    """

    SLOTS = 2

    def __init__(self, writer, pool: HostBufferPool, device: torch.device, capacity: int):
        self.writer = writer
        self.pool = pool
        self.capacity = capacity
        self.stream = torch.cuda.Stream(device=device)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-download")
        self.pending: list[Future | None] = [None] * self.SLOTS
        self.slot = 0
        self.host: torch.Tensor | None = None

    def begin(self, count: int, height: int, width: int, depth: int) -> None:
        self._wait(self.slot)
        dtype = torch.uint8 if depth == 8 else torch.uint16
        shape = (max(self.capacity, count), height, width, 3)
        self.host = self.pool.get(
            ("frames", self.slot), torch.empty(shape, dtype=dtype, device="meta")
        )[:count]

    def copy(self, start: int, frames: torch.Tensor) -> None:
        """Queue the D2H copy of quantized ``[F,H,W,3]`` frames at ``start``."""
        self.stream.wait_stream(torch.cuda.current_stream(frames.device))
        with torch.cuda.stream(self.stream):
            self.host[start:start + frames.shape[0]].copy_(frames, non_blocking=True)
        # The side stream still reads the frames after the caller drops them.
        frames.record_stream(self.stream)

    def submit(self) -> None:
        copied = torch.cuda.Event()
        copied.record(self.stream)
        self.pending[self.slot] = self.executor.submit(self._deliver, copied, self.host)
        self.host = None
        self.slot = (self.slot + 1) % self.SLOTS

    def _deliver(self, copied: torch.cuda.Event, host: torch.Tensor) -> None:
        copied.synchronize()
        frames = np.empty(
            tuple(host.shape), dtype=np.uint8 if host.dtype == torch.uint8 else np.uint16
        )
        torch.from_numpy(frames).copy_(host)
        self.writer.append_frames(frames)

    def _wait(self, slot: int) -> None:
        future, self.pending[slot] = self.pending[slot], None
        if future is not None:
            future.result()

    def close(self) -> None:
        """Wait for every delivery (re-raising a writer error)."""
        try:
            for slot in range(self.SLOTS):
                self._wait(slot)
        finally:
            for slot in range(self.SLOTS):
                future = self.pending[slot]
                if future is not None:
                    future.cancel()
            self.executor.shutdown(wait=True)


class _GpuBuffers:
    """One decoder sub-tile's temporal memory on the GPU, in buffers that stay put.

    In a memory pool of their own, which costs exactly their size. Kept where
    the decoder left them instead, the memories changed places every chunk and
    split the free space of PyTorch's cache: the decoder's workspace (3.9 GiB
    in one piece at 4K) no longer fit, and one more 0.74 GiB sub-tile could
    make the cache grow by 1.8 GiB.
    """

    def __init__(self, device: torch.device):
        self.device = device
        self.pool = torch.cuda.MemPool()
        self.tensors: dict[int, torch.Tensor] = {}

    def stash(self, index: int, value: torch.Tensor) -> torch.Tensor:
        buffer = self.tensors.get(index)
        if buffer is None:
            with torch.cuda.use_mem_pool(self.pool):
                buffer = torch.empty(value.shape, dtype=value.dtype, device=self.device)
            self.tensors[index] = buffer
        # The TensorRT decoder already leaves its result in the caller's
        # buffers after an even number of steps.
        if buffer.data_ptr() != value.data_ptr():
            buffer.copy_(value, non_blocking=True)
        return buffer


@dataclass
class _TileState:
    region: TileRegion
    weight: torch.Tensor | None
    stream: StreamState
    host: ScopedHostBuffers
    projection: dict[str, Any] = field(default_factory=dict)
    # Decoder sub-tile layout (regions, weights, weight sum) and the temporal
    # memory of each sub-tile, kept between chunks on the host, or on the GPU
    # for the sub-tiles in ``gpu_buffers`` (--decoder-mem-resident).
    decoder_plan: tuple | None = None
    decoder_mems: dict[int, list] = field(default_factory=dict)
    gpu_buffers: dict[int, _GpuBuffers] = field(default_factory=dict)

    def stash_memory(self, sub: int, index: int, value: torch.Tensor) -> torch.Tensor:
        """Put a sub-tile's memory where it waits for the next chunk."""
        if sub in self.gpu_buffers:
            return self.gpu_buffers[sub].stash(index, value)
        return self.host.stash(("decoder", sub, index), value)


class _DecoderMemories:
    """Which decoder sub-tiles keep their temporal memory on the GPU.

    --decoder-mem-resident: the first N, tile by tile; each saves a
    device-to-host and a host-to-device copy per chunk on the compute stream.
    """

    def __init__(self, tiles: list[_TileState], subtiles: list[list[int]], requested, device,
                 settle_chunks: int):
        # In the order in which they are kept.
        self.subtiles = [(tile, sub) for tile, indices in zip(tiles, subtiles) for sub in indices]
        self.total = len(self.subtiles)
        self.device = device
        self.resident = 0
        self.budget = None
        if device.type != "cuda":
            return
        if requested == "auto":
            self.budget = ResidentBudget(GpuMemory(device), self.total, settle_chunks)
        else:
            self._keep(self.total if requested == "all" else min(requested, self.total))

    def describe(self) -> str:
        auto = ""
        if self.budget is not None:
            limit = self.budget.note if self.resident < self.total else ""
            auto = f" (auto, limited by {limit})" if limit else " (auto)"
        return (f"Decoder: temporal memory of {self.resident} of {self.total} "
                f"sub-tiles kept on the GPU{auto}")

    def adjust(self) -> bool:
        """auto: follow the free memory; True if the number changed.

        Between chunks, with no GPU work queued.
        """
        if self.budget is None:
            return False
        largest = max((
            sum(x.nbytes for x in tile.decoder_mems.get(sub, ()) if x is not None)
            for tile, sub in self.subtiles
        ), default=0)
        count = self.budget.update(largest, torch.cuda.memory_reserved(self.device))
        if count == self.resident:
            return False
        self._keep(count)
        return True

    def _keep(self, count: int) -> None:
        """Keep the first ``count`` on the GPU, and move what is elsewhere."""
        for tile, sub in self.subtiles[self.resident:count]:
            tile.gpu_buffers[sub] = _GpuBuffers(self.device)
            if sub in tile.decoder_mems:
                self._move(tile, sub)
                # Freed before the next one moves: Windows counts both copies
                # against the same limit (commit_free).
                for index in range(len(tile.decoder_mems[sub])):
                    tile.host.drop(("decoder", sub, index))
        for tile, sub in self.subtiles[count:self.resident]:
            buffers = tile.gpu_buffers.pop(sub)
            self._move(tile, sub)
            del buffers  # with its pool, which empty_cache then returns
            torch.cuda.empty_cache()
        self.resident = count

    def _move(self, tile: _TileState, sub: int) -> None:
        tile.decoder_mems[sub] = [
            None if x is None else tile.stash_memory(sub, index, x)
            for index, x in enumerate(tile.decoder_mems[sub])
        ]
        torch.cuda.synchronize(self.device)


# DiT weights of at least this many bytes leave the GPU while a large frame is
# decoded: BF16 (2.6 GiB), not INT8 (1.4 GiB) or INT4.
PARK_DIT_BYTES = 2 << 30


_PROJECTION_STATE = ("_stream_cache1", "_stream_cache2", "_stream_clip_index")


class TiledStreamRunner(StreamRunner):
    def _new_stream_state(
        self, topk: int, offload_layers, transfer_stream, host, prefetch_stream=None
    ) -> StreamState:
        return StreamState(
            attention_topk=topk,
            attention_cache_blocks=int(self.config.sparse_kv_ratio),
            attention_block_size=self.config.block_size,
            memory_trace=None,
            ffn_chunk_tokens=self.config.stream_ffn_chunk_tokens,
            attention_block_m=self.config.stream_block_m,
            attention_cache_offload_layers=offload_layers,
            attention_cache_pin_memory=self.config.stream_cache_pin_memory,
            release_attention_workspaces=True,
            attention_cache_transfer_stream=transfer_stream,
            attention_cache_prefetch_stream=prefetch_stream,
            host_buffers=host,
        )

    def _activate(self, tile: _TileState, device: torch.device) -> None:
        projection = self.bundle.denoiser.LQ_proj_in
        projection.clear_cache()
        for name, value in tile.projection.items():
            if isinstance(value, torch.Tensor):
                # Pinned host buffer: queued on the compute stream without
                # stalling the CPU. The next D2H into it (_park) is queued
                # after this on the same stream.
                value = value.to(device, non_blocking=True)
            setattr(projection, name, value)
        # Attention layers copy host caches to the GPU on demand.

    def _park(self, tile: _TileState) -> None:
        # The KV needs nothing here: forward_stream already moved the
        # offloaded layers' to host buffers, and resident layers
        # (--kv-resident-layers) stay on the GPU.
        projection = self.bundle.denoiser.LQ_proj_in
        tile.projection = {}
        for name in _PROJECTION_STATE:
            value = getattr(projection, name, None)
            if isinstance(value, torch.Tensor):
                value = tile.host.stash(("projection", name), value)
            tile.projection[name] = value
        projection.clear_cache()

    def _decoder_plan(self, height: int, width: int) -> tuple:
        tiling = self.config.tiling
        limit_h, limit_w = tiling.decoder_tile_height, tiling.decoder_tile_width
        if not limit_h or (height <= limit_h and width <= limit_w):
            return [TileRegion(0, 0, 0, height, width)], [None], None
        regions = plan_tiles(height, width, limit_h, limit_w, tiling.decoder_min_overlap)
        weights, total = tile_weights(regions, height, width)
        return regions, weights, total

    def _decode(self, tile: _TileState, latents: torch.Tensor, lq: torch.Tensor, first: bool) -> Blend:
        """Decode one DiT tile's chunk, in decoder sub-tiles if it is large."""
        decoder = self.bundle.decoder
        if tile.decoder_plan is None:
            regions, weights, total = self._decoder_plan(tile.region.height, tile.region.width)
            device = latents.device
            tile.decoder_plan = (
                regions,
                [None if w is None else w.to(device) for w in weights],
                None if total is None else total.to(device),
            )
        regions, weights, total = tile.decoder_plan
        down = self.config.spatial_downsample
        parts = []
        for sub, weight in zip(regions, weights):
            # Each sub-tile resumes its own temporal memory; first=True resets.
            memory = tile.decoder_mems.get(sub.index)
            if memory is not None:
                decoder.module.mem = memory
            decoded = decoder.decode_stream_segment(
                latents[..., sub.top // down:sub.bottom // down, sub.left // down:sub.right // down],
                sub.crop(lq),
                first=first,
                keep_on_device=True,
                memory_stash=partial(tile.stash_memory, sub.index),
            ).video
            tile.decoder_mems[sub.index] = decoder.module.mem  # host or GPU buffers
            decoder.reset()
            parts.append((sub, decoded, weight))
        return Blend(parts, total, tile.region.height, tile.region.width)

    def _finish_frames(self, corrector, video, reference, shape, device, depth=8, download=None):
        """Color correct (optional) and quantize to ``[F,H,W,3]`` integers.

        ``video``: a tensor or a Blend, of which ``shape`` (frames, height,
        width) is used. Runs on ``device`` in frame batches; only uint8 (depth 8) or uint16
        (depth 16) frames reach the host, written straight into one array for
        the whole chunk (no per-batch arrays to concatenate). With
        ``download`` (a _FrameDownload) they go to the writer asynchronously
        and nothing is returned.
        """
        batch = self.config.tiling.color_batch_frames
        count, height, width = shape
        if download is not None:
            download.begin(count, height, width, depth)
            frames = None
        else:
            frames = np.empty(
                (count, height, width, 3), dtype=np.uint8 if depth == 8 else np.uint16
            )
        for start in range(0, count, batch):
            stop = min(start + batch, count)
            generated = (
                video.frames(start, stop, height, width) if isinstance(video, Blend)
                else video[:, :, start:stop].to(device)
            )
            integers = None
            if corrector is not None:
                # Through pinned staging on its own stream (_PinnedStaging).
                style = lq_to(reference[:, :, start:stop], device=device, dtype=torch.float32)
                if download is not None:
                    integers = corrector.to_frames(generated, style, depth)
                if integers is None:
                    generated = corrector(generated, style)
                del style
            if download is None:
                video_to_frames(generated, depth=depth, out=frames[start:stop])
            else:
                if integers is None:
                    integers = quantize_frames(generated, depth=depth)
                download.copy(start, integers)
            del generated, integers
        if download is not None:
            download.submit()
        return frames

    @torch.inference_mode()
    def run(
        self,
        lq_video: TemporalVideoStream,
        context: torch.Tensor | None,
        *,
        progress: Callable[[object], None] | None = None,
        segment_writer=None,
        output_frame_limit: int | None = None,
    ) -> RunnerOutput:
        if not isinstance(lq_video, TemporalVideoStream):
            raise TypeError("tiled inference consumes a TemporalVideoStream")
        if self.config.num_inference_steps != 1:
            raise ValueError("cached stream inference supports exactly one denoising step")
        input_stream = lq_video
        tiling = self.config.tiling
        first_frame = input_stream.window(0, 1)
        height, width = first_frame.shape[-2:]
        del first_frame
        if tiling.full_frame:
            # One tile covering the whole frame, padded up to the model's
            # 128-pixel grid (e.g. 2160 -> 2176) and cropped after decoding.
            pad_h = -height % INPUT_MULTIPLE
            pad_w = -width % INPUT_MULTIPLE
            regions = [TileRegion(0, 0, 0, height + pad_h, width + pad_w)]
            weights, weight_total = [None], None
        else:
            tile_height, tile_width = tiling.tile_height, tiling.tile_width
            if tiling.auto:
                tile_height, tile_width = auto_tile_size(
                    height, width, tiling.min_overlap, tiling.auto_max_pixels,
                    tiling.decoder_tile_height, tiling.decoder_tile_width,
                    tiling.decoder_min_overlap,
                )
            # An axis that fits in one tile is padded to the 128-pixel grid
            # and covered by that single tile (cropped after blending).
            pad_h = padded_extent(height, tile_height) - height
            pad_w = padded_extent(width, tile_width) - width
            regions = plan_tiles(
                height + pad_h, width + pad_w, tile_height, tile_width, tiling.min_overlap,
            )
            weights, weight_total = tile_weights(regions, height + pad_h, width + pad_w)
            # Blending runs on the GPU; keep the feather weights there.
            weights = [w.to(self.config.device) for w in weights]
            weight_total = weight_total.to(self.config.device)
        model_height, model_width = height + pad_h, width + pad_w
        single = len(regions) == 1
        tile_height, tile_width = regions[0].height, regions[0].width
        self._validate_video(torch.empty(1, 3, 1, tile_height, tile_width, device="meta"))

        device = torch.device(self.config.device)
        dtype = self._execution_dtype()
        timer = StageTimer(device)
        embedded = self._context(context, 1, device, dtype)
        spatial_windows = (tile_height // 16 // 8) * (tile_width // 16 // 8)
        topk = self.config.sparse_topk
        if topk is None:
            topk = int(spatial_windows * spatial_windows * self.config.sparse_topk_ratio) - 1
        # Offload every layer's KV to host memory as soon as the layer has
        # produced it. Copies run on a side stream overlapped with compute,
        # so the GPU never holds more than the active layer's cache. This is
        # what makes full-frame 4K fit in 16 GB, and for multiple tiles the
        # caches would have to be parked on the host anyway.
        # --kv-resident-layers keeps the first N layers' caches on the GPU
        # (one copy per tile) when VRAM allows.
        depth = len(self.bundle.denoiser.blocks)
        resident = min(tiling.kv_resident_layers, depth)
        offload_layers = frozenset(range(resident, depth))
        transfer_stream = (
            torch.cuda.Stream(device=device)
            if device.type == "cuda" and self.config.stream_cache_pin_memory
            else None
        )
        # H2D prefetch of the next layer's KV needs page-locked host buffers.
        prefetch_stream = (
            torch.cuda.Stream(device=device)
            if transfer_stream is not None and tiling.pin_memory and tiling.kv_prefetch
            else None
        )
        pool = HostBufferPool(tiling.pin_memory and self.config.stream_cache_pin_memory)
        if progress is not None:
            if single:
                padded = f" (padded to {model_width}x{model_height})" if pad_h or pad_w else ""
                progress(f"Full frame: {width}x{height}{padded}, no tiling")
            else:
                padded = f" (padded to {model_width}x{model_height})" if pad_h or pad_w else ""
                progress(
                    f"Tiling: {len(regions)} tiles of {tile_width}x{tile_height}"
                    f"{' (auto)' if tiling.auto else ''} "
                    f"for {width}x{height} output{padded}"
                )
            if resident:
                progress(
                    f"KV cache: {resident} layers resident on GPU, "
                    f"{len(offload_layers)} offloaded to host per layer"
                )
            else:
                progress(f"KV cache: all {len(offload_layers)} layers offloaded to host per layer")
            decoder_regions = self._decoder_plan(tile_height, tile_width)[0]
            if len(decoder_regions) > 1:
                progress(
                    f"Decoder: {len(decoder_regions)} sub-tiles of "
                    f"{decoder_regions[0].width}x{decoder_regions[0].height} per "
                    f"{tile_width}x{tile_height} region"
                )
        # Load or build the TensorRT decoder engines (one per sub-tile shape)
        # before the first chunk, so a first-time build is not counted as decoding.
        prepare = getattr(self.bundle.decoder, "prepare", None)
        if prepare is not None:
            shapes = sorted({
                (sub.height, sub.width)
                for region in regions
                for sub in self._decoder_plan(region.height, region.width)[0]
            })
            for sub_height, sub_width in shapes:
                prepare(sub_height, sub_width, progress)
        tiles = [
            _TileState(
                region, weight,
                self._new_stream_state(
                    topk, offload_layers, transfer_stream,
                    pool.scope("tile", region.index), prefetch_stream,
                ),
                pool.scope("tile", region.index),
            )
            for region, weight in zip(regions, weights)
        ]
        decoder_memories = _DecoderMemories(
            tiles,
            [[sub.index for sub in self._decoder_plan(tile.region.height, tile.region.width)[0]]
             for tile in tiles],
            tiling.decoder_mem_resident, device,
            # The attention's KV history is complete, and with it the job's
            # use of GPU memory; one more chunk for the encoder to start.
            settle_chunks=int(self.config.sparse_kv_ratio) + 2,
        )
        subtiles = decoder_memories.total
        if progress is not None and decoder_memories.resident:
            progress(decoder_memories.describe())
        color_config = self.config.color_correction
        corrector = (
            WaveletColorCorrector(levels=color_config.levels, chunk_size=tiling.color_batch_frames)
            if color_config.enabled else None
        )
        factor = TEMPORAL_DOWNSAMPLE // self.config.temporal_compression
        chunk_latents = self.config.streaming.chunk_latents
        timestep = self.bundle.scheduler.timesteps(1, device, dtype)[0]
        # One object for every chunk and tile: the DiT reuses its time
        # embedding and modulation (computed once per job, same values).
        timestep_batch = timestep.expand(1)
        generator = torch.Generator(device=device).manual_seed(self.config.seed)
        projection = self.bundle.denoiser.LQ_proj_in
        decoder = self.bundle.decoder
        down = self.config.spatial_downsample
        projection.clear_cache()
        decoder.reset()
        outputs = []
        produced_frames = 0
        process_count = 0
        pinned_peak = 0
        # The input windows are only read (cropped and uploaded per tile):
        # LazyWindows over the buffered input, padded and gathered only into
        # the page-locked upload buffers (no per-chunk CPU copies).
        chunks = input_stream.projection_chunks(chunk_latents, TEMPORAL_DOWNSAMPLE, lazy=True)
        download = (
            _FrameDownload(segment_writer, pool, device, 4 * chunk_latents)
            if segment_writer is not None and device.type == "cuda" else None
        )
        chunk_done = None
        # A large frame in one piece (--full-frame at 4K): weights wait in
        # host memory while other stages need the VRAM. The LQ projection's
        # (0.5 GiB, and its causal caches) are used only at the start of a
        # chunk. The DiT's (2.6 GiB) make room for the decoder; quantized they
        # are half as large, and parking them gained only 0.15 GiB.
        parked_projection = parked_dit = weight_stream = None
        if tiling.full_frame and subtiles > 1 and device.type == "cuda":
            weight_stream = torch.cuda.Stream(device=device)
            owned = [*projection.parameters(), *projection.buffers()]
            if getattr(projection, "_int8", None) is None:
                parked_projection = ParkedWeights(owned, pool, ("weights", "lq_projection"))
            owned = {id(tensor) for tensor in owned}
            denoiser = self.bundle.denoiser
            parked_dit = ParkedWeights(
                (tensor for tensor in (*denoiser.parameters(), *denoiser.buffers())
                 if id(tensor) not in owned),
                pool, ("weights", "dit"),
            )
            if parked_dit.nbytes < PARK_DIT_BYTES:
                parked_dit = None
        try:
            while True:
                started = time.perf_counter()
                if chunk_done is not None:
                    # Start a chunk only after the previous one's GPU work:
                    # with the lazy windows the CPU otherwise queues the next
                    # chunk's uploads under the previous chunk's tail, and the
                    # two chunks' buffers raise reserved VRAM by about 1 GiB
                    # (4K full-frame). Costs nothing measurable.
                    chunk_done.synchronize()
                    if decoder_memories.adjust() and progress is not None:
                        progress(decoder_memories.describe())
                with timer.stage("input"):
                    item = next(chunks, None)
                    if item is None:
                        break
                    process_index, projection_chunk, frame_offset, last_chunk = item
                    latent_offset = process_index * chunk_latents
                    decode_start = max(0, 4 * latent_offset - 3)
                    decode_stop = 4 * (latent_offset + chunk_latents) - 3
                    # Edge padding up to the model size (bottom / right rows
                    # and columns repeat the last ones) is applied lazily too.
                    decoder_lq = input_stream.lazy_window(decode_start, decode_stop)
                    projection_chunk = projection_chunk.padded(pad_h, pad_w)
                    decoder_lq_model = decoder_lq.padded(pad_h, pad_w)
                # One full-frame noise draw per chunk; tiles crop it so their
                # overlaps start from identical latent noise.
                noise = torch.randn(
                    1, self.config.latent_channels, chunk_latents,
                    model_height // down, model_width // down,
                    generator=generator, device=device, dtype=dtype,
                )
                parts = []
                for tile in tiles:
                    region = tile.region
                    for weights_out in (parked_projection, parked_dit):
                        if weights_out is not None:
                            weights_out.restore(device, weight_stream)
                    if not single or (parked_projection is not None and process_index):
                        with timer.stage("tile_swap"):
                            self._activate(tile, device)
                    with timer.stage("lq_projection"):
                        conditions = self._project_lq_chunk(
                            region.crop(projection_chunk), process_index,
                            device=device, dtype=dtype, frame_offset=frame_offset,
                        )
                    if parked_projection is not None:
                        with timer.stage("tile_swap"):
                            self._park(tile)
                            parked_projection.park(device)
                    with timer.stage("dit"):
                        current = noise[
                            ..., region.top // down:region.bottom // down,
                            region.left // down:region.right // down,
                        ].contiguous()
                        tile.stream.chunk_index = process_index
                        tile.stream.write_cache = not last_chunk
                        prediction = self.bundle.denoiser.forward_stream(
                            current, timestep_batch, embedded,
                            layer_conditions=conditions, state=tile.stream,
                        )
                        denoised = self.bundle.scheduler.step(prediction, timestep, current)
                        del conditions, current, prediction
                    if not single:
                        with timer.stage("tile_swap"):
                            self._park(tile)
                    release_scratch()  # INT8 / INT4 LQ projection buffers
                    if parked_dit is not None:
                        parked_dit.park(device)
                    with timer.stage("decoder"):
                        parts.append((region, self._decode(
                            tile, denoised, region.crop(decoder_lq_model),
                            first=(process_index == 0),
                        ), tile.weight))
                        del denoised
                del noise, decoder_lq_model
                # Blended per frame batch in _finish_frames.
                video = Blend(parts, weight_total, model_height, model_width)
                frame_count = video.count
                del parts
                # uint8 (or float16 with 16-bit input) on the host; color
                # correction normalizes it on device.
                reference = decoder_lq[:, :, :frame_count]
                if factor > 1:
                    with timer.stage("temporal_merge"):
                        first = process_index == 0
                        video = _merge_segment_groups(
                            video.frames(0, frame_count)[..., :height, :width], factor,
                            first=first, mode=self.config.temporal_merge,
                            sigma=self.config.temporal_gaussian_sigma,
                        )
                        frame_count = video.shape[2]
                        reference = _merge_segment_groups(
                            reference.materialize(), factor, first=first, mode="first",
                            sigma=self.config.temporal_gaussian_sigma,
                        )
                limit = output_frame_limit
                if input_stream.eof:
                    limit = (
                        input_stream.source_frames if limit is None
                        else min(limit, input_stream.source_frames)
                    )
                if limit is not None:
                    frame_count = min(frame_count, max(limit - produced_frames, 0))
                if frame_count:
                    with timer.stage("color" if corrector is not None else "quantize"):
                        frames = self._finish_frames(
                            corrector, video, reference[:, :, :frame_count],
                            (frame_count, height, width), device,
                            depth=getattr(segment_writer, "input_depth", 8),
                            download=download,
                        )
                    with timer.stage("write"):
                        if download is not None:
                            pass  # appended by the download worker
                        elif segment_writer is not None:
                            segment_writer.append_frames(frames)
                        else:
                            outputs.append(
                                torch.from_numpy(frames).permute(3, 0, 1, 2)
                                .float().div_(127.5).sub_(1.0).unsqueeze(0)
                            )  # depth 8 without a writer
                    del frames
                produced_frames += frame_count
                input_stream.release_before(decode_stop)
                process_count = process_index + 1
                pinned_peak = max(pinned_peak, pool.nbytes)
                if progress is not None:
                    progress(ChunkProgress(
                        index=process_count, tiles=len(tiles), frames=frame_count,
                        produced=produced_frames, seconds=time.perf_counter() - started,
                    ))
                del video, reference, decoder_lq, projection_chunk
                if device.type == "cuda":
                    chunk_done = torch.cuda.current_stream(device).record_event()
            if download is not None:
                with timer.stage("write"):
                    download.close()
                download = None
            result = None if segment_writer is not None else torch.cat(outputs, dim=2)
            outputs.clear()
        finally:
            if download is not None:
                try:
                    download.close()
                except BaseException:
                    pass  # the error that got us here is the one to report
            if transfer_stream is not None:
                transfer_stream.synchronize()
            if weight_stream is not None:
                try:  # leave the model as it was
                    for weights_out in (parked_projection, parked_dit):
                        if weights_out is not None:
                            weights_out.restore(device, weight_stream)
                except RuntimeError:
                    pass  # out of memory: the error that got us here is the one to report
                weight_stream.synchronize()
            for tile in tiles:
                tile.stream.attention_cache.clear()
                tile.stream.attention_cache_ready_events.clear()
                tile.projection.clear()
                tile.decoder_mems.clear()
                tile.gpu_buffers.clear()
            projection.clear_cache()
            decoder.reset()
            pool.close()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return RunnerOutput(
            result,
            {
                "runner": "tiled_stream",
                "full_frame": tiling.full_frame,
                "model_size": [model_height, model_width],
                "tiles": [
                    {"top": t.region.top, "left": t.region.left,
                     "height": t.region.height, "width": t.region.width}
                    for t in tiles
                ],
                "pinned_host_peak_mib": pinned_peak / 1024**2,
                "pinned_host_registered": pool.pin,
                "chunks": process_count,
                "source_frames": input_stream.source_frames,
                "input_frames": input_stream.expanded_frames,
                "output_frames": produced_frames,
                "input_buffer_peak_frames": input_stream.max_buffer_frames,
                "attention_topk": topk,
                "cache_offload_layers": sorted(offload_layers),
                "decoder_memories": decoder_memories.describe(),
                "tiny_decoder_execution_mode": getattr(decoder, "last_execution_mode", None),
                "timings": timer.as_dict(),
            },
        )
