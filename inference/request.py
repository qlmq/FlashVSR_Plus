# Modified from the original FlashVSR+ (2026): input_depth (8 / 16-bit input decoding),
#   discard_output, output_height / output_width (final downscale), crop_size.
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class InferenceRequest:
    input_path: str | Path | None = None
    lq_video: torch.Tensor | None = None
    output_path: str | Path | None = None
    context: torch.Tensor | None = None
    height: int | None = None
    width: int | None = None
    # Final size when it differs from the processing size (height x width):
    # the output is downscaled to it just before encoding. Only smaller
    # sizes (no upscaling); not with tiling (it pads instead).
    output_height: int | None = None
    output_width: int | None = None
    max_frames: int | None = None
    fps: float | None = None
    # 8: decode file inputs as 8-bit RGB; 16: as 16-bit RGB (for 10/12-bit sources).
    input_depth: int = 8
    # False: the video only, written straight to output_path (the source's
    # audio is not muxed in; a front end adds it itself).
    keep_audio: bool = True
    # Benchmarking, nothing is saved. "inference": run everything up to the
    # encoder (color correction, quantization, host copy) and drop the
    # frames. "encode": also encode them, into ffmpeg's null muxer.
    benchmark: str | None = None

    @property
    def crop_size(self) -> tuple[int, int] | None:
        """(height, width) whose aspect ratio the input is center-cropped to.

        The final output's: a processing size with another aspect ratio
        (720x1280 runs at 768x1280) gets the output's picture stretched to
        it, and the final downscale undoes the stretch. None: the aspect
        ratio of the processing size itself.
        """
        if self.output_height is None or self.output_height * self.width == self.output_width * self.height:
            return None
        return self.output_height, self.output_width

    @property
    def discard_output(self) -> bool:
        return self.benchmark is not None

    def validate(self) -> None:
        if (self.input_path is None) == (self.lq_video is None):
            raise ValueError("Provide exactly one of input_path or lq_video")
        if self.lq_video is not None and self.lq_video.ndim != 5:
            raise ValueError("lq_video must be [B,C,F,H,W] or [B,F,C,H,W]")
        if self.lq_video is not None and self.lq_video.shape[0] != 1:
            raise ValueError("inference currently supports exactly one video (batch size 1)")
        if self.max_frames is not None and self.max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if self.fps is not None and self.fps <= 0:
            raise ValueError("fps must be positive")
        if self.input_depth not in (8, 16):
            raise ValueError("input_depth must be 8 or 16")
        if (self.height is None) != (self.width is None):
            raise ValueError("height and width must be provided together")
        if (self.output_height is None) != (self.output_width is None):
            raise ValueError("output_height and output_width must be provided together")
        if self.output_height is not None and (
            self.height is None
            or not 0 < self.output_height <= self.height
            or not 0 < self.output_width <= self.width
        ):
            raise ValueError("the output size must not exceed the processing size")
        if self.benchmark not in (None, "inference", "encode"):
            raise ValueError("benchmark must be None, 'inference' or 'encode'")


@dataclass
class InferenceResult:
    video: torch.Tensor | None
    output_path: str | None
    frames: int
    fps: float
    metadata: dict[str, Any] = field(default_factory=dict)
