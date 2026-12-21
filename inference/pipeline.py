# Modified from the original FlashVSR+ (2026): tiled / full-frame path, video encoder
#   configuration, --benchmark inference / encode (nothing saved) and input prefetch started
#   before model loading.
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from inference.config import TEMPORAL_DOWNSAMPLE, InferenceConfig
from inference.loading import ComponentFactories, ModelBundle, ModelPaths, build_model_bundle
from inference.output import (
    DiscardingVideoWriter,
    IncrementalVideoWriter,
    ShrinkingWriter,
    VideoEncoderConfig,
    mux_source_audio,
    remove_file,
    save_tensor_video,
    shrink_video,
    temporary_video_path,
)
from inference.preprocessing import (
    expand_for_temporal_compression,
    load_lq_video,
    iter_lq_video,
    get_lq_video_fps,
    TemporalVideoStream,
    merge_temporal_output,
)
from inference.preprocessing.input import PrefetchIterator
from inference.postprocessing import WaveletColorCorrector
from inference.request import InferenceRequest, InferenceResult
from inference.runners import StreamRunner, TiledStreamRunner
from inference.timing import TemporaryFile
from inference.randomness import set_inference_seed


class FlashVSRInferencePipeline:
    def __init__(self, config: InferenceConfig, bundle: ModelBundle):
        config.validate()
        self.config = config
        self.bundle = bundle
        color_config = config.color_correction
        self.color_corrector = (
            WaveletColorCorrector(
                levels=color_config.levels,
                chunk_size=color_config.chunk_size,
            )
            if color_config.enabled
            else None
        )
        self.runner = StreamRunner(config, bundle)
        self.tiled_runner = TiledStreamRunner(config, bundle)

    def infer(
        self,
        request: InferenceRequest | None = None,
        *,
        progress: Callable[[object], None] | None = None,
        video_encoder: VideoEncoderConfig | None = None,
        prefetched_input: PrefetchIterator | None = None,
        **kwargs,
    ) -> InferenceResult:
        """``progress`` receives text messages, ``ChunkProgress`` events and
        ``TemporaryFile`` announcements.

        ``prefetched_input`` is an :func:`open_tiled_input` reader for this
        request, started early (e.g. before the model was loaded). The
        pipeline takes ownership and closes it."""
        try:
            request = request or InferenceRequest(**kwargs)
            request.validate()
            video_encoder = video_encoder or VideoEncoderConfig()
            video_encoder.validate()
            set_inference_seed(self.config.seed)
            if not self.config.tiling.enabled and prefetched_input is not None:
                prefetched_input.close()
                prefetched_input = None
        except BaseException:
            if prefetched_input is not None:
                prefetched_input.close()
            raise
        if self.config.tiling.enabled:
            return self._infer_tiled(
                request, progress=progress, video_encoder=video_encoder,
                prefetched_input=prefetched_input,
            )
        input_stream = None
        expansion = None
        lq_video = None
        if self.config.decoder.decode_every != "auto":
            fps = get_lq_video_fps(request)
            chunk_frames = self.config.decoder.decode_every * self.config.temporal_compression
            input_stream = TemporalVideoStream(
                # uint8 (float16 for 16-bit input): a quarter of float32's
                # RAM; the runner normalizes windows with lq_to.
                iter_lq_video(
                    request, chunk_frames=chunk_frames,
                    first_chunk_frames=chunk_frames + 1, as_uint8=True,
                    resize_device=self.config.device,
                ),
                self.config.temporal_compression,
                TEMPORAL_DOWNSAMPLE,
            )
            model_input = input_stream
        else:
            lq_video, fps = load_lq_video(request, stream=True)
            expansion = expand_for_temporal_compression(
                lq_video, self.config.temporal_compression,
                model_compression=TEMPORAL_DOWNSAMPLE,
            )
            model_input = expansion.video
        discard = request.discard_output
        destination = (
            Path(request.output_path)
            if request.output_path is not None and not discard else None
        )
        audio_source = (
            Path(request.input_path)
            if destination is not None and request.input_path is not None
            and request.keep_audio
            else None
        )
        encoded_path = destination
        temporary_video = None
        if destination is not None and audio_source is not None:
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary_video = temporary_video_path(destination)
            encoded_path = temporary_video
            _announce(progress, temporary_video)
        if progress is not None:
            progress("Iterative input ready" if input_stream is not None else "Input preprocessing complete")
        incremental = (
            (destination is not None or discard)
            and self.config.decoder.decode_every != "auto"
            and self.config.temporal_compression in (1, 2, 4)
        )
        writer = None
        artifact = None
        output_path = None
        # Any failure or cancel (KeyboardInterrupt too) up to the final mux
        # stops the encoder and removes the video-only temporary file.
        try:
            try:
                if incremental:
                    writer = _make_writer(request, encoded_path, fps, video_encoder)
                    if request.output_height is not None:
                        writer = ShrinkingWriter(writer, request.output_height, request.output_width)
                output = self.runner.run(
                    model_input, request.context, progress=progress,
                    segment_writer=writer,
                    output_frame_limit=(expansion.source_frames if writer is not None and expansion is not None else None),
                )
            finally:
                if input_stream is not None:
                    input_stream.close()
            timeline = input_stream if input_stream is not None else expansion
            if writer is not None:
                writer.close()
                artifact = writer.verify()
                video = None
            else:
                if self.config.decoder.decode_every == "auto":
                    video = merge_temporal_output(
                        output.video,
                        expansion,
                        mode=self.config.temporal_merge,
                        gaussian_sigma=self.config.temporal_gaussian_sigma,
                    )
                else:
                    # Numeric decode intervals already merge each segment onto
                    # the source timeline inside StreamRunner.
                    video = output.video
                # The model input may contain repeated tail frames used only to
                # satisfy its temporal grid. Never expose those synthetic frames.
                video = video[:, :, : timeline.source_frames]
            color_config = self.config.color_correction
            if video is not None and self.color_corrector is not None and self.config.decoder.decode_every == "auto":
                reference = lq_video[:, :, : video.shape[2]]
                video = self.color_corrector(video, reference)
                if progress is not None:
                    progress("Color correction complete")
            elif self.color_corrector is not None and progress is not None:
                progress("Color correction complete (per decode segment)")
            if video is not None and request.output_height is not None:
                video = shrink_video(video, request.output_height, request.output_width)
            if video is not None and (destination is not None or request.benchmark == "encode"):
                # --benchmark encode: encoded_path is None (the null muxer).
                artifact = save_tensor_video(
                    video[0].permute(1, 0, 2, 3),
                    encoded_path,
                    fps,
                    encoder=video_encoder,
                )
                if progress is not None and destination is not None:
                    progress("Video saved")
            elif video is not None and request.benchmark == "inference":
                # Quantize and copy to the host like a real run.
                counter = _make_writer(request, None, fps, video_encoder)
                counter.append(video)
                artifact = counter.verify()
            if destination is not None and audio_source is not None and encoded_path is not None:
                mux_source_audio(encoded_path, audio_source, destination,
                                 frames=artifact["frames"], fps=fps,
                                 codec=video_encoder.codec,
                                 audio_fallback=video_encoder.audio_fallback,
                                 announce=lambda path: _announce(progress, path))
                if temporary_video is not None:
                    remove_file(temporary_video)
                if artifact is not None:
                    artifact["path"] = str(destination)
                output_path = str(destination)
            elif destination is not None and artifact is not None:
                output_path = str(destination)
        except BaseException:
            if writer is not None:
                writer.close(raise_errors=False, abort=True)
            if temporary_video is not None:
                remove_file(temporary_video)
            raise
        runner_metadata = dict(output.metadata)
        if "input_frames" in runner_metadata:
            runner_metadata["model_input_frames"] = runner_metadata.pop("input_frames")
        if "output_frames" in runner_metadata:
            runner_metadata["model_output_frames"] = runner_metadata.pop(
                "output_frames"
            )
        metadata = {
            **runner_metadata,
            "stream": True,
            "decoder": self.config.decoder.kind,
            "tiny_decoder_parallel_mode": (
                self.config.decoder.tiny_decoder_parallel_mode
                if self.config.decoder.kind == "tiny"
                else None
            ),
            "tiny_decoder_channels_last": (
                self.config.decoder.tiny_decoder_channels_last
                if self.config.decoder.kind == "tiny"
                else None
            ),
            "is_causal": self.config.is_causal,
            "is_sparse": self.config.is_sparse,
            "is_hybrid_sliding": self.config.is_hybrid_sliding,
            "attn_kernel": self.config.attn_kernel,
            "block_size": self.config.block_size,
            "sparse_local_range": self.config.sparse_local_range,
            "sliding_local_range": self.config.sliding_local_range,
            "sliding_temporal_block_size": (
                self.config.sliding_temporal_block_size
            ),
            "sliding_temporal_mode": self.config.sliding_temporal_mode,
            "sliding_spatial_mode": self.config.sliding_spatial_mode,
            "sliding_cache_temporal_windows": (
                self.config.sliding_cache_temporal_windows
            ),
            "num_inference_steps": self.config.num_inference_steps,
            "sigma_shift": self.config.sigma_shift,
            "replacement_layers": self.config.replacement_layers,
            "source_frames": timeline.source_frames,
            "effective_input_frames": timeline.effective_frames,
            "expanded_model_frames": timeline.expanded_frames,
            "source_fps": fps,
            "output_frames": (video.shape[2] if video is not None else int(artifact.get("frames", timeline.effective_frames) if artifact else timeline.effective_frames)),
            "temporal_compression": self.config.temporal_compression,
            "temporal_repeat_factor": timeline.repeat_factor,
            "temporal_merge": self.config.temporal_merge,
            "color_correction": {
                "enabled": color_config.enabled,
                "method": "wavelet",
                "levels": color_config.levels,
                "chunk_size": color_config.chunk_size,
            },
            "artifact": artifact,
        }
        result_frames = video.shape[2] if video is not None else int(artifact.get("frames", 0) if artifact else 0)
        if discard:
            output_path = None
        elif output_path is None and artifact:
            output_path = str(request.output_path)
        return InferenceResult(video, output_path, result_frames, fps, metadata)


    def _infer_tiled(
        self,
        request: InferenceRequest,
        *,
        progress: Callable[[object], None] | None,
        video_encoder: VideoEncoderConfig,
        prefetched_input: PrefetchIterator | None = None,
    ) -> InferenceResult:
        """Tiled path: full-res LQ is streamed, tiles merged in memory."""
        try:
            if request.height is None or request.width is None:
                raise ValueError("tiled inference requires an explicit output height and width")
            if request.output_height is not None:
                raise ValueError("tiled inference pads to its tile grid; no output downscale")
            fps = get_lq_video_fps(request)
            frames = (
                prefetched_input if prefetched_input is not None
                else open_tiled_input(self.config, request)
            )
        except BaseException:
            if prefetched_input is not None:
                prefetched_input.close()
            raise
        input_stream = TemporalVideoStream(
            frames, self.config.temporal_compression, TEMPORAL_DOWNSAMPLE,
        )
        discard = request.discard_output
        destination = (
            Path(request.output_path)
            if request.output_path is not None and not discard else None
        )
        audio_source = (
            Path(request.input_path)
            if destination is not None and request.input_path is not None
            and request.keep_audio
            else None
        )
        encoded_path = destination
        writer = None
        # Any failure or cancel (KeyboardInterrupt too) up to the final mux
        # stops the encoder and removes the video-only temporary file.
        try:
            try:
                if destination is not None:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if audio_source is not None:
                        encoded_path = temporary_video_path(destination)
                        _announce(progress, encoded_path)
                if discard or encoded_path is not None:
                    writer = _make_writer(request, encoded_path, fps, video_encoder)
                output = self.tiled_runner.run(
                    input_stream, request.context, progress=progress,
                    segment_writer=writer,
                )
            finally:
                input_stream.close()
            artifact = None
            timings = dict(output.metadata.get("timings", {}))
            if writer is not None:
                finalize_started = time.perf_counter()
                writer.close()
                if audio_source is None:
                    artifact = writer.verify()
                if request.benchmark != "inference":
                    timings["encode_finalize"] = time.perf_counter() - finalize_started
            output_path = None
            if destination is not None:
                if audio_source is not None:
                    mux_started = time.perf_counter()
                    # Both only read the encoded video: check it (0.6 s at
                    # 4K) while ffmpeg copies it.
                    with ThreadPoolExecutor(1, thread_name_prefix="verify") as pool:
                        verified = pool.submit(writer.verify)
                        mux_source_audio(encoded_path, audio_source, destination,
                                         frames=writer.frame_count, fps=fps,
                                         codec=video_encoder.codec,
                                         audio_fallback=video_encoder.audio_fallback,
                                         announce=lambda path: _announce(progress, path),
                                         ready=verified.result)
                    artifact = verified.result()
                    remove_file(encoded_path)
                    timings["mux"] = time.perf_counter() - mux_started
                    artifact["path"] = str(destination)
                output_path = str(destination)
                if progress is not None:
                    progress("Video saved")
        except BaseException:
            if writer is not None:
                writer.close(raise_errors=False, abort=True)
            if encoded_path is not None and encoded_path != destination:
                remove_file(encoded_path)
            raise
        video = output.video
        frames = video.shape[2] if video is not None else int(artifact["frames"])
        color_config = self.config.color_correction
        metadata = {
            **output.metadata,
            "timings": timings,
            "stream": True,
            "tiled": True,
            "decoder": self.config.decoder.kind,
            "attn_kernel": self.config.attn_kernel,
            "is_hybrid_sliding": self.config.is_hybrid_sliding,
            "source_fps": fps,
            "temporal_compression": self.config.temporal_compression,
            "temporal_merge": self.config.temporal_merge,
            "color_correction": {
                "enabled": color_config.enabled,
                "method": "wavelet",
                "levels": color_config.levels,
                "applied": "after_tile_merge",
            },
            "artifact": artifact,
        }
        return InferenceResult(video, output_path, frames, fps, metadata)


def _announce(progress, path) -> None:
    """Tell the caller about a temporary file this run creates (and removes),
    so a supervisor that has to kill the process can remove it."""
    if progress is not None:
        progress(TemporaryFile(str(path)))


def _make_writer(request: InferenceRequest, path, fps, video_encoder: VideoEncoderConfig):
    """The segment writer for a run: the encoder, or for --benchmark one that
    drops the frames before (inference) or after (encode) encoding."""
    if request.benchmark == "inference":
        return DiscardingVideoWriter(fps, encoder=video_encoder)
    if request.benchmark == "encode":
        return IncrementalVideoWriter(None, fps, encoder=video_encoder)
    return IncrementalVideoWriter(path, fps, encoder=video_encoder)


def open_tiled_input(config: InferenceConfig, request: InferenceRequest) -> PrefetchIterator:
    """Start reading the tiled path's input on a background thread.

    Frames are uint8 (or float16 for 16-bit input; 4x less RAM than
    float32), decoded and resized one chunk ahead of inference. Callers may
    start this before loading the model, so ffmpeg start-up and the first
    chunk overlap the load; pass the result to ``infer(prefetched_input=)``.
    """
    chunk_frames = config.streaming.chunk_latents * config.temporal_compression
    return PrefetchIterator(
        iter_lq_video(
            request, chunk_frames=chunk_frames,
            first_chunk_frames=chunk_frames + 1, as_uint8=True, resize_device=config.device,
        ),
        depth=1,
    )


def build_inference_pipeline(
    config: InferenceConfig,
    model_paths: ModelPaths | None = None,
    *,
    bundle: ModelBundle | None = None,
    factories: ComponentFactories | None = None,
) -> FlashVSRInferencePipeline:
    config.validate()
    if bundle is None:
        if model_paths is None:
            raise ValueError("Provide model_paths or a prebuilt ModelBundle")
        bundle = build_model_bundle(config, model_paths, factories)
    return FlashVSRInferencePipeline(config, bundle.eval())
