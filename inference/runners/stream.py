# Modified from the original FlashVSR+ (2026): normalized LQ transfer (lq_to).
from __future__ import annotations

import time
import weakref
from typing import Callable

import numpy as np
import torch

from inference.config import TEMPORAL_DOWNSAMPLE
from inference.preprocessing import TemporalVideoStream, repeat_last_frame, truncate_video_frames
from inference.preprocessing.input import lq_to
from inference.streaming import StreamState
from inference.streaming.memory_policy import choose_stream_cache_offload
from inference.postprocessing import WaveletColorCorrector
from inference.timing import ChunkProgress

from models.lq_int8 import release_scratch

from .base import BaseRunner, RunnerOutput

# Untiled chunks take about 3 s at FHD: report progress at most this often
# (the tiled runner's 4K chunks take about 10 s and report every chunk).
PROGRESS_INTERVAL_SECONDS = 10.0
# Frames per GPU step when finishing a decoded segment (a multiple of the
# color corrector's chunk size, 16).
SEGMENT_SLICE_FRAMES = 16


def _move_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device=device, non_blocking=False)
    if isinstance(value, list):
        return [_move_tree(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_tree(item, device) for item in value)
    if isinstance(value, dict):
        return {key: _move_tree(item, device) for key, item in value.items()}
    return value


# Page-locked host copies of the DiT's parameters and buffers, made on the
# first offload. The weights never change during inference, so later
# offloads only drop the GPU copies (no device-to-host copy) and restores
# are pinned uploads: about 1.4 s -> 0.2 s per decode segment at FHD.
# Per module (dropped with it): (kind, name) -> host copy.
_PARKED: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _module_tensors(module):
    for owner in module.modules():
        for kind in ("_parameters", "_buffers"):
            for name, tensor in getattr(owner, kind).items():
                if tensor is not None:
                    yield owner, kind, name, tensor


def _park_module(module) -> None:
    for owner, kind, name, tensor in _module_tensors(module):
        if tensor.device.type != "cuda":
            continue
        copies = _PARKED.setdefault(owner, {})
        host = copies.get((kind, name))
        if host is None or host.shape != tensor.shape or host.dtype != tensor.dtype:
            host = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            host.copy_(tensor)
            copies[kind, name] = host
        if kind == "_parameters":
            tensor.data = host
        else:
            owner._buffers[name] = host


def _unpark_module(module, device) -> None:
    for owner, kind, name, tensor in _module_tensors(module):
        if tensor.device.type == "cuda":
            continue
        moved = tensor.to(device, non_blocking=tensor.is_pinned())
        if kind == "_parameters":
            tensor.data = moved
        else:
            owner._buffers[name] = moved


def _offload_dit(bundle, state, device):
    if state.attention_cache_transfer_stream is not None:
        state.attention_cache_transfer_stream.synchronize()
    state.attention_cache_ready_events.clear()
    state.attention_cache = _move_tree(state.attention_cache, "cpu")
    projection = bundle.denoiser.LQ_proj_in
    for name in ("_stream_cache1", "_stream_cache2"):
        setattr(projection, name, _move_tree(getattr(projection, name, None), "cpu"))
    _park_module(bundle.denoiser)
    release_scratch()  # INT8 / INT4 LQ projection buffers
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _restore_dit(bundle, state, device):
    _unpark_module(bundle.denoiser, device)
    # Attention copies each CPU cache on demand. Restoring all layers eagerly
    # would defeat the base auto-offload policy and cause a transient VRAM peak.


def _merge_segment_groups(value, factor, *, first, mode, sigma):
    if factor == 1:
        return value
    if first:
        head, tail = value[:, :, :1], value[:, :, 1:]
    else:
        head, tail = None, value
    if tail.shape[2] % factor:
        raise RuntimeError("decode segment is not aligned to temporal merge groups")
    tail = tail.reshape(value.shape[0], value.shape[1], -1, factor, *value.shape[-2:])
    if mode == "first":
        merged = tail[:, :, :, 0]
    else:
        positions = torch.arange(factor, device=value.device, dtype=torch.float32)
        weights = torch.exp(-0.5 * ((positions - (factor - 1) / 2) / sigma).square())
        weights = weights / weights.sum()
        merged = (tail.float() * weights.view(1, 1, 1, factor, 1, 1)).sum(dim=3).to(value.dtype)
    return merged if head is None else torch.cat((head, merged), dim=2)


class StreamRunner(BaseRunner):
    def _stream_noise_chunk(
        self,
        lq_video: torch.Tensor,
        latent_frames: int,
        *,
        generator: torch.Generator,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        batch, _, _, height, width = lq_video.shape
        return torch.randn(
            batch,
            self.config.latent_channels,
            latent_frames,
            height // self.config.spatial_downsample,
            width // self.config.spatial_downsample,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    @staticmethod
    def _append_conditions(
        accumulated: list[torch.Tensor] | None,
        current: list[torch.Tensor] | None,
    ) -> list[torch.Tensor] | None:
        if current is None:
            return accumulated
        if accumulated is None:
            return list(current)
        if len(accumulated) != len(current):
            raise ValueError("LQ projection returned inconsistent layer counts")
        return [torch.cat([old, new], dim=1) for old, new in zip(accumulated, current)]

    def _project_lq_chunk(
        self,
        lq_video: torch.Tensor,
        process_index: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        frame_offset: int = 0,
    ) -> list[torch.Tensor]:
        projection = getattr(self.bundle.denoiser, "LQ_proj_in", None)
        if projection is None or not hasattr(projection, "stream_forward"):
            raise TypeError("FlashVSR stream inference requires LQProjection.stream_forward")
        conditions = None
        # --lq-proj-dtype: convert the LQ pixels straight to the projection's dtype.
        dtype = getattr(projection, "compute_dtype", None) or dtype
        if process_index == 0:
            first = lq_to(lq_video[:, :, :1], device=device, dtype=dtype)
            conditions = self._append_conditions(
                conditions, projection.stream_forward(first)
            )
            del first
        chunk_latents = self.config.streaming.chunk_latents
        for inner in range(chunk_latents):
            latent_index = process_index * chunk_latents + inner
            start = 1 + latent_index * TEMPORAL_DOWNSAMPLE - frame_offset
            end = start + TEMPORAL_DOWNSAMPLE
            clip = lq_to(lq_video[:, :, start:end], device=device, dtype=dtype)
            conditions = self._append_conditions(
                conditions, projection.stream_forward(clip)
            )
            del clip
        if conditions is None:
            raise RuntimeError("LQ projection produced no stream conditions")
        return conditions

    def _finish_segment(self, video, lq, *, first, merge, limit, color, writer, outputs) -> int:
        """Temporal merge, frame limit, color correction and output of one
        decoded segment; returns the number of frames written.

        A segment on the GPU (one per decode_every latents, ~240 frames) is
        finished a few frames at a time there and only the integer frames of
        the whole segment cross to the host, in one writer call so encoding
        still overlaps the next segment's inference. Before, the segment and
        each intermediate (corrected, downscaled, float32 for quantization)
        were full host copies and color correction ran on the CPU.
        """
        reference = lq[:, :, :video.shape[2]]
        factor = TEMPORAL_DOWNSAMPLE // self.config.temporal_compression
        if merge and factor > 1:
            # LQ groups contain repeated source frames. Select one directly
            # to preserve the exact color reference.
            video = _merge_segment_groups(
                video, factor, first=first, mode=self.config.temporal_merge,
                sigma=self.config.temporal_gaussian_sigma)
            if not isinstance(reference, torch.Tensor):  # a LazyWindow
                reference = reference.materialize()
            reference = _merge_segment_groups(
                reference, factor, first=first, mode="first",
                sigma=self.config.temporal_gaussian_sigma)
        if limit is not None:
            video = video[:, :, :limit]
        count = video.shape[2]
        if writer is None or video.device.type != "cuda" or not count:
            if color is not None and count:
                video = color(video, lq_to(reference[:, :, :count], device=video.device,
                                           dtype=torch.float32))
            if writer is not None:
                writer.append(video)
            else:
                outputs.append(video.cpu())
            return count
        frames = None
        for start in range(0, count, SEGMENT_SLICE_FRAMES):
            stop = min(start + SEGMENT_SLICE_FRAMES, count)
            part = video[:, :, start:stop]
            if color is not None:
                part = color(part, lq_to(reference[:, :, start:stop], device=part.device,
                                         dtype=torch.float32))
            if frames is None:
                head = writer.to_frames(part)
                frames = np.empty((count, *head.shape[1:]), dtype=head.dtype)
                frames[:stop - start] = head
                del head
            else:
                writer.to_frames(part, out=frames[start:stop])
            del part
        writer.append_frames(frames)
        return count

    @torch.inference_mode()
    def run(
        self,
        lq_video: torch.Tensor | TemporalVideoStream,
        context: torch.Tensor | None,
        *,
        progress: Callable[[object], None] | None = None,
        segment_writer=None,
        output_frame_limit: int | None = None,
    ) -> RunnerOutput:
        input_stream = lq_video if isinstance(lq_video, TemporalVideoStream) else None
        if input_stream is not None:
            if self.config.decoder.decode_every == "auto":
                raise ValueError("Iterative input requires numeric decode_every")
            lq_video = input_stream.window(0, 1)
        self._validate_video(lq_video)
        if self.config.num_inference_steps != 1:
            raise ValueError("cached stream inference supports exactly one denoising step")
        source_frames = lq_video.shape[2]
        lq_video, frames = truncate_video_frames(
            lq_video, TEMPORAL_DOWNSAMPLE
        )
        device = torch.device(self.config.device)
        dtype = self._execution_dtype()
        embedded = self._context(context, lq_video.shape[0], device, dtype)
        spatial_windows = (lq_video.shape[-2] // 16 // 8) * (lq_video.shape[-1] // 16 // 8)
        topk = self.config.sparse_topk
        if topk is None:
            topk = int(spatial_windows * spatial_windows * self.config.sparse_topk_ratio) - 1
        offload_decision = choose_stream_cache_offload(
            self.config,
            self.bundle.denoiser,
            lq_video,
            device,
        )
        if progress is not None:
            progress(
                f"KV cache policy: {offload_decision.mode}; "
                f"offload {len(offload_decision.layers)} layers; {offload_decision.reason}"
            )
        offload_layers = frozenset(offload_decision.layers)
        state = StreamState(
            attention_topk=topk,
            attention_cache_blocks=int(self.config.sparse_kv_ratio),
            attention_block_size=self.config.block_size,
            memory_trace=[] if self.config.profile_memory else None,
            ffn_chunk_tokens=self.config.stream_ffn_chunk_tokens,
            attention_block_m=self.config.stream_block_m,
            attention_cache_offload_layers=offload_layers,
            attention_cache_pin_memory=self.config.stream_cache_pin_memory,
            # Q/K/V are released after window partitioning; this lowers the
            # live workspace during later sparse-mask and attention stages.
            # It does not alter any attention arithmetic or cache contents.
            release_attention_workspaces=True,
            attention_cache_transfer_stream=(
                torch.cuda.Stream(device=device)
                if device.type == "cuda"
                and offload_layers
                and self.config.stream_cache_pin_memory
                else None
            ),
        )
        # Retain a diagnostics handle for benchmark tooling. In normal mode
        # this is just the state object that is released at the end of run.
        self._last_state = state
        requested_latents = (frames - 1) // TEMPORAL_DOWNSAMPLE + 1
        chunk_latents = self.config.streaming.chunk_latents
        padded_latents = (
            (requested_latents + chunk_latents - 1) // chunk_latents
        ) * chunk_latents
        # LQ projection consumes four look-ahead pixel frames per latent. The
        # final incomplete region is aligned by repeating the last input frame.
        projection_frames = 1 + padded_latents * TEMPORAL_DOWNSAMPLE
        decoder_frames = padded_latents * TEMPORAL_DOWNSAMPLE - 3
        projection_video = None if input_stream is not None else repeat_last_frame(lq_video, projection_frames)
        decoder_video = None if input_stream is not None else projection_video[:, :, :decoder_frames]
        segment_color = None
        color_config = self.config.color_correction
        if self.config.decoder.decode_every != "auto" and color_config.enabled:
            segment_color = WaveletColorCorrector(
                levels=color_config.levels, chunk_size=color_config.chunk_size
            )
        process_count = padded_latents // chunk_latents
        timesteps = self.bundle.scheduler.timesteps(1, device, dtype)
        timestep = timesteps[0]
        # The same timestep object every chunk lets the DiT reuse its time
        # embedding and modulation (computed once per job, same values).
        timestep_batch = None
        generator = torch.Generator(device=device).manual_seed(self.config.seed)
        outputs = []
        pending_latents = []
        pending_count = 0
        decoded_latent_offset = 0
        decode_limit = self.config.decoder.decode_every
        total_decode_segments = (
            (padded_latents + decode_limit - 1) // decode_limit
            if decode_limit != "auto" and input_stream is None else None
        )
        if decode_limit == "auto":
            decode_limit = None
        projection = self.bundle.denoiser.LQ_proj_in
        projection.clear_cache()
        self.bundle.decoder.reset()
        chunks = (
            # LazyWindows: gathered, or resized on the GPU, only when uploaded.
            input_stream.projection_chunks(chunk_latents, TEMPORAL_DOWNSAMPLE, lazy=True)
            if input_stream is not None else (
                (index, projection_video, 0, index + 1 == process_count)
                for index in range(process_count)
            )
        )
        produced_frames = 0
        # Decoded segments stay on the GPU for color correction, downscaling
        # and quantization when they go to a writer (see _finish_segment).
        on_device = device.type == "cuda" and segment_writer is not None
        # Progress counts frames through the DiT: decoded output only appears
        # once per decode segment (or at the end with decode_every auto).
        repeat_factor = TEMPORAL_DOWNSAMPLE // self.config.temporal_compression
        source_limit = (frames - 1) // repeat_factor + 1
        progress_limit = output_frame_limit if input_stream is not None else (
            source_limit if output_frame_limit is None else min(source_limit, output_frame_limit))
        progress_frames = 0
        chunk_started = time.perf_counter()
        try:
            for process_index, projection_chunk, frame_offset, last_chunk in chunks:
                conditions = self._project_lq_chunk(
                    projection_chunk,
                    process_index,
                    device=device,
                    dtype=dtype,
                    frame_offset=frame_offset,
                )
                current = self._stream_noise_chunk(
                    lq_video,
                    chunk_latents,
                    generator=generator,
                    device=device,
                    dtype=dtype,
                )
                # No subsequent chunk can consume this cache. Avoid the final
                # KV gather/copy while preserving the denoiser output exactly.
                state.write_cache = not last_chunk
                if timestep_batch is None or timestep_batch.shape[0] != current.shape[0]:
                    timestep_batch = timestep.expand(current.shape[0])
                prediction = self.bundle.denoiser.forward_stream(
                    current,
                    timestep_batch,
                    embedded,
                    layer_conditions=conditions,
                    state=state,
                )
                denoised_chunk = self.bundle.scheduler.step(
                    prediction, timestep, current
                )
                # Kept on the GPU (about 5 MB a chunk at 1080p): a copy to the
                # host would wait for the whole chunk's GPU work.
                pending_latents.append(denoised_chunk.detach())
                pending_count += denoised_chunk.shape[2]
                del conditions, current, prediction, denoised_chunk
                if decode_limit is not None and pending_count >= decode_limit and not last_chunk:
                    segment = torch.cat(pending_latents, dim=2)
                    start = max(0, 4 * decoded_latent_offset - 3)
                    stop = 4 * (decoded_latent_offset + segment.shape[2]) - 3
                    decoder_lq = (
                        input_stream.lazy_window(start, stop) if input_stream is not None
                        else decoder_video[:, :, start:stop]
                    )
                    _offload_dit(self.bundle, state, device)
                    try:
                        decoded = self.bundle.decoder.decode_stream_segment(
                            segment, decoder_lq,
                            first=(decoded_latent_offset == 0),
                            keep_on_device=on_device,
                        )
                        written = self._finish_segment(
                            decoded.video, decoder_lq, first=(decoded_latent_offset == 0),
                            merge=True, limit=(
                                None if output_frame_limit is None
                                else max(output_frame_limit - produced_frames, 0)),
                            color=segment_color, writer=segment_writer, outputs=outputs,
                        )
                    finally:
                        _restore_dit(self.bundle, state, device)
                    produced_frames += written
                    if progress is not None and decode_limit is not None:
                        segment_number = decoded_latent_offset // decode_limit + 1
                        segment_label = str(segment_number)
                        if total_decode_segments is not None:
                            segment_label += f"/{total_decode_segments}"
                        progress(
                            f"Decode segment {segment_label} "
                            f"· {segment.shape[2]} latent · "
                            f"{written} output frames"
                        )
                    decoded_latent_offset += segment.shape[2]
                    pending_latents.clear()
                    pending_count = 0
                    if input_stream is not None:
                        input_stream.release_before(stop)
                    del segment, decoded, decoder_lq
                state.chunk_index = process_index + 1
                now = time.perf_counter()
                if progress is not None and (
                    last_chunk or now - chunk_started >= PROGRESS_INTERVAL_SECONDS
                ):
                    # Model frames through the DiT, as source frames (each is
                    # repeated with --temporal-compression 1 / 2).
                    through = TEMPORAL_DOWNSAMPLE * chunk_latents * state.chunk_index - 3
                    through = (through - 1) // repeat_factor + 1
                    if progress_limit is not None:
                        through = min(through, progress_limit)
                    progress(ChunkProgress(
                        index=state.chunk_index, tiles=1,
                        frames=max(0, through - progress_frames), produced=through,
                        seconds=now - chunk_started,
                    ))
                    progress_frames, chunk_started = through, now
            if input_stream is not None:
                frames = input_stream.expanded_frames
                source_frames = frames
                process_count = state.chunk_index
                requested_latents = (frames - 1) // TEMPORAL_DOWNSAMPLE + 1
                padded_latents = process_count * chunk_latents
                output_frame_limit = (
                    input_stream.source_frames if output_frame_limit is None
                    else min(output_frame_limit, input_stream.source_frames)
                )
                total_decode_segments = (padded_latents + decode_limit - 1) // decode_limit
            # DiT KV is not used by the decoder. Drop all 30 layers before
            # allocating the first VAE tile.
            if state.attention_cache_transfer_stream is not None:
                state.attention_cache_transfer_stream.synchronize()
            state.attention_cache.clear()
            state.attention_cache_ready_events.clear()
            projection.clear_cache()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if progress is not None and decode_limit is None:
                progress("DiT stream inference complete")
            if pending_count:
                segment = torch.cat(pending_latents, dim=2)
                start = max(0, 4 * decoded_latent_offset - 3)
                stop = 4 * (decoded_latent_offset + segment.shape[2]) - 3
                decoder_lq = (
                    input_stream.lazy_window(start, stop) if input_stream is not None
                    else decoder_video[:, :, start:stop]
                )
                if decode_limit is None:
                    decoded = self.bundle.decoder.decode(
                        segment, lq_video=decoder_video, stream=True,
                    )
                    written = self._finish_segment(
                        decoded.video, decoder_lq, first=(decoded_latent_offset == 0),
                        merge=False, limit=(
                            None if output_frame_limit is None
                            else max(output_frame_limit - produced_frames, 0)),
                        color=segment_color, writer=segment_writer, outputs=outputs,
                    )
                else:
                    _offload_dit(self.bundle, state, device)
                    try:
                        decoded = self.bundle.decoder.decode_stream_segment(
                            segment, decoder_lq,
                            first=(decoded_latent_offset == 0),
                            keep_on_device=on_device,
                        )
                        written = self._finish_segment(
                            decoded.video, decoder_lq, first=(decoded_latent_offset == 0),
                            merge=True, limit=(
                                None if output_frame_limit is None
                                else max(output_frame_limit - produced_frames, 0)),
                            color=segment_color, writer=segment_writer, outputs=outputs,
                        )
                    finally:
                        _restore_dit(self.bundle, state, device)
                produced_frames += written
                if progress is not None and decode_limit is not None:
                    segment_number = decoded_latent_offset // decode_limit + 1
                    progress(
                        f"Decode segment {segment_number}/{total_decode_segments} "
                        f"· {segment.shape[2]} latent · "
                        f"{written} output frames"
                    )
                pending_latents.clear()
                pending_count = 0
                if input_stream is not None:
                    input_stream.release_before(stop)
                del segment, decoded, decoder_lq
            video = (None if segment_writer is not None else torch.cat(outputs, dim=2))
            outputs.clear()
            if progress is not None:
                progress("TinyDecoder complete")
            if video is not None:
                video = video[:, :, :frames]
        finally:
            # Also release model-owned caches when a chunk or tile raises OOM;
            # empty_cache alone cannot free tensors still referenced here.
            if state.attention_cache_transfer_stream is not None:
                state.attention_cache_transfer_stream.synchronize()
            state.attention_cache.clear()
            state.attention_cache_ready_events.clear()
            projection.clear_cache()
            self.bundle.decoder.reset()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        return RunnerOutput(
            video,
            {
                "runner": "stream",
                "decode_every": self.config.decoder.decode_every,
                "input_streaming": input_stream is not None,
                "input_buffer_peak_frames": input_stream.max_buffer_frames if input_stream is not None else projection_frames,
                "chunks": process_count,
                "latent_schedule": f"{chunk_latents}",
                "source_frames": source_frames,
                "input_frames": frames,
                "output_frames": frames,
                "requested_latents": requested_latents,
                "padded_latents": padded_latents,
                "attention_topk": topk,
                "attention_cache_blocks": state.attention_cache_blocks,
                "attention_block_size": state.attention_block_size,
                "attention_cached_temporal_windows": state.attention_cache_blocks,
                "attention_cached_latent_frames": (
                    state.attention_cache_blocks
                    * self.config.sparse_window_size[0]
                ),
                "attention_cache_offload_layers": sorted(
                    state.attention_cache_offload_layers
                ),
                **offload_decision.metadata(),
                "tiny_decoder_execution_mode": getattr(
                    self.bundle.decoder, "last_execution_mode", None
                ),
                "tiny_decoder_auto_fallbacks": getattr(
                    self.bundle.decoder, "last_auto_fallbacks", 0
                ),
            },
        )
