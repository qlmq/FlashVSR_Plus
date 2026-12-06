# Modified from the original FlashVSR+ (2026): HEVC NVENC / x265 encoder settings, 10-bit and
#   BT.709 output, threaded writer.
"""Inference output serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import re
import shlex
import subprocess
import sys
import threading
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import torch


VIDEO_CODECS = ("hevc_nvenc", "libx265")
DEFAULT_VIDEO_CODEC = "hevc_nvenc"
# Containers that understand the "hvc1" sample entry (needed by Apple players).
HVC1_CONTAINERS = (".mp4", ".mov", ".m4v")

X265_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
X265_TUNES = ("none", "grain", "psnr", "ssim", "fastdecode", "zerolatency", "animation")
NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
NVENC_TUNES = ("none", "hq", "uhq", "ll", "ull", "lossless")
# 10-bit is spelled differently per encoder: x265 takes planar yuv420p10le,
# NVENC takes semi-planar p010le. Both are accepted on the CLI and mapped.
PIXEL_FORMATS = ("yuv420p10le", "p010le", "yuv420p", "yuv422p10le", "yuv444p10le")
_NVENC_PIXEL_FORMATS = {"yuv420p10le": "p010le", "p010le": "p010le", "yuv420p": "yuv420p"}
_X265_PIXEL_FORMATS = {
    "yuv420p10le": "yuv420p10le", "p010le": "yuv420p10le", "yuv420p": "yuv420p",
    "yuv422p10le": "yuv422p10le", "yuv444p10le": "yuv444p10le",
}

# Per-codec defaults, aimed at maximum practical quality for live action.
CODEC_DEFAULTS = {
    "hevc_nvenc": {"preset": "p7", "quality": 16.0, "tune": "hq"},
    "libx265": {"preset": "slow", "quality": 16.0, "tune": "none"},
}

# Live-action oriented x265 tuning applied on top of the preset:
# - aq-mode=3: auto-variance AQ with dark-scene bias (less banding in shadows)
# - psy-rd / psy-rdoq: keep grain and fine texture instead of smoothing it away
# - sao=0: SAO tends to blur high-frequency detail produced by super-resolution
# - deblock=-1,-1: slightly weaker deblocking to retain detail
# - rc-lookahead / bframes: better rate allocation for camera footage
DEFAULT_X265_TUNING = (
    "aq-mode=3",
    "aq-strength=0.8",
    "psy-rd=2.0",
    "psy-rdoq=1.0",
    "sao=0",
    "deblock=-1,-1",
    "rc-lookahead=60",
    "bframes=8",
)

# NVENC options applied on top of the preset (constant-quality VBR):
# - multipass fullres: full-resolution second pass for better bit allocation
# - spatial/temporal AQ: protect flat areas and static detail
# - rc-lookahead 20: modest lookahead, a few hundred MB of VRAM at 4K
# - bf 4: B-frames (supported for HEVC on Turing and newer)
# Each entry lists the accepted spellings of a private hevc_nvenc option; they
# differ between ffmpeg builds, so the one this ffmpeg knows is picked at run
# time and unsupported options are skipped with a warning.
DEFAULT_NVENC_OPTIONS = (
    (("rc",), "vbr"),
    (("multipass",), "fullres"),
    (("spatial-aq", "spatial_aq"), "1"),
    (("temporal-aq", "temporal_aq"), "1"),
    (("aq-strength", "aq_strength"), "8"),
    (("rc-lookahead", "rc_lookahead"), "20"),
)
# Generic AVCodecContext options, valid for every encoder.
GENERIC_NVENC_OPTIONS = ("-b:v", "0", "-bf", "4")


def _default_nvenc_summary() -> str:
    private = " ".join(f"-{names[0]} {value}" for names, value in DEFAULT_NVENC_OPTIONS)
    return f"{private} {' '.join(GENERIC_NVENC_OPTIONS)}"


_ENCODER_HELP_CACHE: dict[str, str | None] = {}
_WARNED_OPTIONS: set[str] = set()


def _encoder_help(codec: str) -> str | None:
    """Return `ffmpeg -h encoder=<codec>` output, or None if it cannot be read."""
    if codec not in _ENCODER_HELP_CACHE:
        try:
            completed = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-h", f"encoder={codec}"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30,
            )
            text = completed.stdout
            _ENCODER_HELP_CACHE[codec] = text if f"Encoder {codec}" in text else None
        except (OSError, subprocess.SubprocessError):
            _ENCODER_HELP_CACHE[codec] = None
    return _ENCODER_HELP_CACHE[codec]


def _encoder_option_names(help_text: str) -> set[str]:
    return set(re.findall(r"^  -(\S+)\s", help_text, flags=re.MULTILINE))


def _warn(message: str) -> None:
    print(f"[video encoder] {message}", file=sys.stderr, flush=True)


# RGB -> YUV with the BT.709 matrix (HD/4K) and matching tags, so players do
# not fall back to BT.601 and shift colors. setparams stamps the frames;
# ffmpeg derives the encoder VUI from frame properties.
_COLOR_FILTER = (
    "scale=out_color_matrix=bt709:out_range=tv"
    ":flags=lanczos+accurate_rnd+full_chroma_int,"
    "setparams=colorspace=bt709:color_primaries=bt709:color_trc=bt709:range=tv"
)


@dataclass(frozen=True)
class VideoEncoderConfig:
    """HEVC settings for the final output video.

    ``preset``, ``quality`` and ``tune`` default per codec (see
    CODEC_DEFAULTS) when left as None. ``quality`` is CRF for libx265 and CQ
    for hevc_nvenc. ``x265_params`` is appended after the built-in x265
    tuning; ``nvenc_options`` (raw ffmpeg options, e.g. "-bf 3") is appended
    after the built-in NVENC options. In both cases the later value wins.
    """

    codec: str = DEFAULT_VIDEO_CODEC
    preset: str | None = None
    quality: float | None = None
    tune: str | None = None
    pixel_format: str = "yuv420p10le"
    threads: int = 32
    x265_params: str = ""
    nvenc_options: str = ""

    def _resolved(self, key: str):
        value = getattr(self, key)
        return CODEC_DEFAULTS[self.codec][key] if value is None else value

    @property
    def resolved_preset(self) -> str:
        return self._resolved("preset")

    @property
    def resolved_quality(self) -> float:
        return float(self._resolved("quality"))

    @property
    def resolved_tune(self) -> str:
        return self._resolved("tune")

    @property
    def input_bit_depth(self) -> int:
        """Bits per channel piped to ffmpeg: 16 (rgb48) for >8-bit outputs."""
        return 16 if "10" in self.resolved_pixel_format else 8

    @property
    def resolved_pixel_format(self) -> str:
        table = _NVENC_PIXEL_FORMATS if self.codec == "hevc_nvenc" else _X265_PIXEL_FORMATS
        return table[self.pixel_format]

    def validate(self) -> None:
        if self.codec not in VIDEO_CODECS:
            raise ValueError(f"codec must be one of {VIDEO_CODECS}, got {self.codec!r}")
        nvenc = self.codec == "hevc_nvenc"
        presets = NVENC_PRESETS if nvenc else X265_PRESETS
        tunes = NVENC_TUNES if nvenc else X265_TUNES
        formats = _NVENC_PIXEL_FORMATS if nvenc else _X265_PIXEL_FORMATS
        if self.resolved_preset not in presets:
            raise ValueError(
                f"{self.codec} preset must be one of {presets}, got {self.resolved_preset!r}"
            )
        if self.resolved_tune not in tunes:
            raise ValueError(
                f"{self.codec} tune must be one of {tunes}, got {self.resolved_tune!r}"
            )
        if self.pixel_format not in formats:
            raise ValueError(
                f"{self.codec} pixel format must be one of {tuple(formats)}, "
                f"got {self.pixel_format!r}"
            )
        if not 0 <= self.resolved_quality <= 51:
            raise ValueError(f"quality must be in [0, 51], got {self.resolved_quality}")
        if self.threads < 1:
            raise ValueError(f"threads must be >= 1, got {self.threads}")

    def x265_param_string(self) -> str:
        params = [f"pools={self.threads}", *DEFAULT_X265_TUNING]
        params += [p.strip() for p in self.x265_params.split(":") if p.strip()]
        return ":".join(params)

    def _nvenc_default_args(self) -> list[str]:
        help_text = _encoder_help(self.codec)
        if help_text is None:
            # Cannot inspect this ffmpeg; use the primary spellings as-is.
            args = [a for names, value in DEFAULT_NVENC_OPTIONS for a in (f"-{names[0]}", value)]
            return args + list(GENERIC_NVENC_OPTIONS)
        available = _encoder_option_names(help_text)
        args: list[str] = []
        for names, value in DEFAULT_NVENC_OPTIONS:
            name = next((n for n in names if n in available), None)
            if name is None:
                if not self._warned(names[0]):
                    _warn(f"{self.codec}: this ffmpeg has no '-{names[0]}' option; skipped")
                continue
            args += [f"-{name}", value]
        return args + list(GENERIC_NVENC_OPTIONS)

    def _tune_supported(self) -> bool:
        if self.codec != "hevc_nvenc":
            return True
        help_text = _encoder_help(self.codec)
        if help_text is None or "tune" in _encoder_option_names(help_text):
            return True
        if not self._warned("tune"):
            _warn(f"{self.codec}: this ffmpeg has no '-tune' option; skipped")
        return False

    def _warned(self, key: str) -> bool:
        # Warn once per option per process.
        seen = _WARNED_OPTIONS
        if key in seen:
            return True
        seen.add(key)
        return False

    def preflight(self) -> None:
        """Encode a short synthetic clip to fail fast before model loading."""
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=1",
            "-c:v", self.codec, "-pix_fmt", self.resolved_pixel_format,
            *self.output_params(Path("preflight.mkv")),
            "-f", "null", "-",
        ]
        completed = subprocess.run(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"{self.codec} test encode failed with this ffmpeg:\n"
                + completed.stderr.strip()
            )

    def output_params(self, destination: Path) -> list[str]:
        params = ["-vf", _COLOR_FILTER, "-preset", self.resolved_preset]
        if self.codec == "hevc_nvenc":
            profile = "main10" if self.resolved_pixel_format == "p010le" else "main"
            params += [
                "-profile:v", profile,
                "-cq", f"{self.resolved_quality:g}",
                *self._nvenc_default_args(),
                *shlex.split(self.nvenc_options),
            ]
        else:
            params += [
                "-crf", f"{self.resolved_quality:g}",
                "-x265-params", self.x265_param_string(),
            ]
        if self.resolved_tune != "none" and self._tune_supported():
            params += ["-tune", self.resolved_tune]
        if destination.suffix.lower() in HVC1_CONTAINERS:
            params += ["-tag:v", "hvc1"]
        return params

    def describe(self) -> dict[str, Any]:
        info = {
            "codec": self.codec,
            "pixel_format": self.resolved_pixel_format,
            "preset": self.resolved_preset,
            "quality": self.resolved_quality,
            "tune": self.resolved_tune,
        }
        if self.codec == "hevc_nvenc":
            info["nvenc_options"] = " ".join(
                [*self._nvenc_default_args(), *shlex.split(self.nvenc_options)]
            )
        else:
            info["x265_params"] = self.x265_param_string()
        return info


def tensor_to_uint8_frame(
    frame: torch.Tensor, *, value_range: str = "neg_one_to_one"
) -> np.ndarray:
    if frame.ndim != 3:
        raise ValueError(f"Expected [C,H,W] or [H,W,C], got {frame.shape}")
    if frame.shape[0] in (1, 3) and frame.shape[-1] not in (1, 3):
        frame = frame.permute(1, 2, 0)
    if frame.shape[-1] == 1:
        frame = frame.repeat(1, 1, 3)
    value = frame.detach().float().cpu()
    if value_range == "neg_one_to_one":
        value = (value + 1.0) / 2.0
    elif value_range != "zero_to_one":
        raise ValueError(
            f"value_range must be 'neg_one_to_one' or 'zero_to_one', got {value_range!r}"
        )
    value = value.clamp(0, 1).numpy()
    return np.rint(value * 255.0).astype(np.uint8)


def tensor_to_uint8_frames(
    video: torch.Tensor, *, value_range: str = "neg_one_to_one"
) -> np.ndarray:
    if video.ndim == 5:
        if video.shape[0] != 1:
            raise ValueError("Pass one video at a time when saving")
        video = video[0]
    if video.ndim != 4:
        raise ValueError(f"Expected [F,C,H,W] or [B,C,F,H,W], got {video.shape}")
    if video.shape[0] in (1, 3) and video.shape[1] not in (1, 3):
        video = video.permute(1, 0, 2, 3)
    if video.shape[1] == 1:
        video = video.repeat(1, 3, 1, 1)
    return np.stack(
        [tensor_to_uint8_frame(frame, value_range=value_range) for frame in video]
    )


def video_to_frames(
    video: torch.Tensor, *, depth: int = 8, value_range: str = "neg_one_to_one"
) -> np.ndarray:
    """Quantize ``[1,3,F,H,W]`` to ``[F,H,W,3]`` uint8 (depth 8) or uint16 (16).

    Same float32 arithmetic and round-half-to-even as
    :func:`tensor_to_uint8_frame`, but vectorized and run where the video
    lives (the GPU), so only integer frames cross to the host. Depth 16 keeps
    the sub-8-bit gradations of the model output for 10-bit encodes.
    """
    if video.ndim != 5 or video.shape[0] != 1 or video.shape[1] != 3:
        raise ValueError("Expected one RGB video [1,3,F,H,W]")
    if depth not in (8, 16):
        raise ValueError(f"depth must be 8 or 16, got {depth}")
    value = video[0].permute(1, 2, 3, 0).float()
    if value_range == "neg_one_to_one":
        value = (value + 1.0) / 2.0
    elif value_range != "zero_to_one":
        raise ValueError(
            f"value_range must be 'neg_one_to_one' or 'zero_to_one', got {value_range!r}"
        )
    scale, dtype = (255.0, torch.uint8) if depth == 8 else (65535.0, torch.uint16)
    value = value.clamp_(0, 1).mul_(scale).round_().to(dtype)
    # Copy into a numpy-owned array rather than returning ``tensor.numpy()``:
    # the writer thread frees these, and torch-allocated CPU blocks freed on
    # another thread were never returned to the OS on Windows (RSS grew by
    # one chunk per chunk); numpy-owned memory is released normally.
    frames = np.empty(tuple(value.shape), dtype=np.uint8 if depth == 8 else np.uint16)
    torch.from_numpy(frames).copy_(value)
    return frames


def video_to_uint8_frames(video: torch.Tensor, *, value_range: str = "neg_one_to_one") -> np.ndarray:
    return video_to_frames(video, depth=8, value_range=value_range)


class IncrementalVideoWriter:
    """Append bounded CPU tensors to a single encoder session.

    Frames are piped to ffmpeg from a background thread, so encoding
    back-pressure overlaps inference. ``queue_chunks`` bounds how many
    appended chunks may wait in RAM.
    """

    _CLOSE = object()

    def __init__(self, path, fps, *, encoder: VideoEncoderConfig | None = None, queue_chunks: int = 2):
        self.destination = Path(path)
        self.destination.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self.encoder = encoder or VideoEncoderConfig()
        self.encoder.validate()
        # Frames are uint8 (rgb24) or, for >8-bit encodes, uint16 (rgb48le).
        self.input_depth = self.encoder.input_bit_depth
        # The ffmpeg process starts with the first frame (its size is needed).
        self.writer = None
        self.frame_count = 0
        self.first_frame = None
        self._error: BaseException | None = None
        self._closed = False
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, queue_chunks))
        self._thread = threading.Thread(target=self._consume, name="video-writer", daemon=True)
        self._thread.start()

    def _open(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        pix_fmt_in = "rgb48le" if frame.dtype == np.uint16 else "rgb24"
        # quality=None: no -qscale:v; rate control is set explicitly via
        # -crf / -cq. macro_block_size=1: never resize.
        self.writer = imageio_ffmpeg.write_frames(
            str(self.destination), (width, height),
            pix_fmt_in=pix_fmt_in, pix_fmt_out=self.encoder.resolved_pixel_format,
            fps=self.fps, quality=None, codec=self.encoder.codec, macro_block_size=1,
            output_params=self.encoder.output_params(self.destination),
        )
        self.writer.send(None)

    def _consume(self) -> None:
        while True:
            frames = self._queue.get()
            if frames is self._CLOSE:
                return
            if self._error is not None:
                continue  # drain without writing after a failure
            try:
                if self.writer is None:
                    self._open(frames[0])
                for frame in frames:
                    self.writer.send(np.ascontiguousarray(frame))
            except BaseException as error:
                self._error = error

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"video encoder failed: {self._error}") from self._error

    def append_frames(self, frames: np.ndarray) -> None:
        """Queue ``[F,H,W,3]`` uint8 or uint16 frames; the array must not be reused."""
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected [F,H,W,3] uint8 or uint16 frames")
        if self.frame_count and (frames.dtype == np.uint16) != (self.first_frame.dtype == np.uint16):
            raise ValueError("frame bit depth changed within one video")
        if self._closed:
            raise RuntimeError("writer is closed")
        self._check()
        if not len(frames):
            return
        if self.first_frame is None:
            self.first_frame = frames[0].copy()
        self.frame_count += len(frames)
        self._queue.put(frames)

    def append(self, video, *, value_range="neg_one_to_one"):
        # Explicitly accept [B,C,F,H,W], avoiding ambiguous short F dimensions.
        if video.ndim != 5 or video.shape[0] != 1:
            raise ValueError("Expected one video [1,C,F,H,W]")
        if not video.shape[2]:
            return
        if video.shape[1] == 1:
            video = video.repeat(1, 3, 1, 1, 1)
        self.append_frames(
            video_to_frames(video, depth=self.input_depth, value_range=value_range)
        )

    def close(self, *, raise_errors: bool = True):
        if not self._closed:
            self._closed = True
            self._queue.put(self._CLOSE)
            self._thread.join()
            try:
                if self.writer is not None:
                    self.writer.close()
            except BaseException as error:
                if self._error is None:
                    self._error = error
        if raise_errors:
            self._check()

    def verify(self):
        destination, fps = self.destination, self.fps
        frame_count, first_frame = self.frame_count, self.first_frame
        if first_frame is None:
            raise RuntimeError("No frames were written")
        height, width = first_frame.shape[:2]
        capture = cv2.VideoCapture(str(destination))
        ok, decoded_bgr = capture.read()
        saved_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        saved_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        saved_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        expected = (frame_count, width, height)
        actual = (saved_frames, saved_width, saved_height)
        if actual != expected:
            raise RuntimeError(
                f"Saved video round-trip mismatch for {destination}: {actual} != {expected}"
            )
        if not ok or decoded_bgr is None:
            raise RuntimeError(f"Could not decode the saved video: {destination}")
        if first_frame is None:
            raise RuntimeError("No frames were written")
        decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
        reference_rgb = first_frame.astype(np.float32)
        if first_frame.dtype == np.uint16:
            reference_rgb /= 257.0  # 16-bit full scale -> 8-bit full scale
        color_mae = float(
            np.mean(np.abs(decoded_rgb.astype(np.float32) - reference_rgb))
        )
        if color_mae > 40.0:
            raise RuntimeError(
                f"Saved video color verification failed for {destination}: MAE={color_mae:.2f}"
            )
        return {
            "path": str(destination),
            "frames": saved_frames,
            "width": width,
            "height": height,
            "fps": fps,
            **self.encoder.describe(),
            "input_bit_depth": int(first_frame.dtype.itemsize * 8),
            "first_frame_color_mae": color_mae,
        }


def save_tensor_video(
    video: torch.Tensor,
    path: str | Path,
    fps: float = 16,
    *,
    value_range: str = "neg_one_to_one",
    encoder: VideoEncoderConfig | None = None,
) -> dict[str, Any]:
    """Save an RGB tensor as HEVC and verify the first decoded frame."""
    if video.ndim == 4:
        if video.shape[0] in (1, 3) and video.shape[1] not in (1, 3):
            video = video.permute(1, 0, 2, 3)
        video = video.permute(1, 0, 2, 3).unsqueeze(0)
    writer = IncrementalVideoWriter(path, fps, encoder=encoder)
    try:
        writer.append(video, value_range=value_range)
    finally:
        writer.close()
    return writer.verify()


def mux_source_audio(
    video_path: str | Path,
    source_path: str | Path,
    destination: str | Path,
) -> None:
    """Copy the source audio stream when one exists, otherwise keep video-only."""
    video_path = Path(video_path)
    source_path = Path(source_path)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        ffmpeg,
        "-y",
        "-i", str(video_path),
        "-i", str(source_path),
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-c:v", "copy",
        "-c:a", "copy",
        "-shortest",
    ]
    if destination.suffix.lower() in HVC1_CONTAINERS:
        # Stream copy does not keep the codec tag; set hvc1 again here.
        command += ["-tag:v", "hvc1", "-movflags", "+faststart"]
    command.append(str(destination))
    completed = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Could not preserve source audio with ffmpeg: "
            + completed.stderr.splitlines()[-1]
        )


def add_video_encoder_args(parser) -> None:
    """Register the output video encoding options on an argparse parser."""
    defaults = VideoEncoderConfig()
    nv, x = CODEC_DEFAULTS["hevc_nvenc"], CODEC_DEFAULTS["libx265"]
    group = parser.add_argument_group("output video encoding (HEVC)")
    group.add_argument(
        "--video-codec", choices=VIDEO_CODECS, default=defaults.codec,
        help=f"HEVC encoder: GPU hevc_nvenc or CPU libx265 (default: {defaults.codec})",
    )
    group.add_argument(
        "--video-preset", choices=NVENC_PRESETS + X265_PRESETS, default=None,
        help=f"encoder preset; p1-p7 for hevc_nvenc, ultrafast-placebo for libx265 "
             f"(default: {nv['preset']} / {x['preset']})",
    )
    group.add_argument(
        "--video-quality", "--video-crf", dest="video_quality", type=float, default=None,
        help=f"CQ for hevc_nvenc, CRF for libx265; lower is higher quality "
             f"(default: {nv['quality']:g} / {x['quality']:g})",
    )
    group.add_argument(
        "--video-tune", choices=tuple(dict.fromkeys(NVENC_TUNES + X265_TUNES)), default=None,
        help=f"encoder tune; hq/uhq/... for hevc_nvenc, grain/... for libx265 "
             f"(default: {nv['tune']} / {x['tune']})",
    )
    group.add_argument(
        "--video-pix-fmt", choices=PIXEL_FORMATS, default=defaults.pixel_format,
        help="output pixel format; 10-bit reduces banding, mapped to p010le for "
             f"hevc_nvenc (default: {defaults.pixel_format})",
    )
    group.add_argument(
        "--video-threads", type=int, default=defaults.threads,
        help=f"libx265 thread pool size (default: {defaults.threads} for 16C/32T)",
    )
    group.add_argument(
        "--x265-params", default=defaults.x265_params,
        help="extra libx265 parameters 'key=value:key=value', overriding the built-in "
             f"tuning ({':'.join(DEFAULT_X265_TUNING)})",
    )
    group.add_argument(
        "--nvenc-options", default=defaults.nvenc_options,
        help="extra raw ffmpeg options for hevc_nvenc, e.g. \"-bf 3 -rc-lookahead 32\", "
             f"overriding the built-in options ({_default_nvenc_summary()})",
    )


def video_encoder_from_args(args) -> VideoEncoderConfig:
    encoder = VideoEncoderConfig(
        codec=args.video_codec,
        preset=args.video_preset,
        quality=args.video_quality,
        tune=args.video_tune,
        pixel_format=args.video_pix_fmt,
        threads=args.video_threads,
        x265_params=args.x265_params,
        nvenc_options=args.nvenc_options,
    )
    encoder.validate()
    encoder.preflight()
    return encoder
