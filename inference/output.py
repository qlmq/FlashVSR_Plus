# Modified from the original FlashVSR+ (2026): HEVC / H.264 / AV1 (NVENC, x265, x264, SVT-AV1) and FFV1
#   encoder settings, 10-bit and BT.709 output, threaded writer, in-place frame quantization.
"""Inference output serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import os
import queue
import re
import secrets
import shlex
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
import torch


X26X_PRESETS = (
    "ultrafast", "superfast", "veryfast", "faster", "fast",
    "medium", "slow", "slower", "veryslow", "placebo",
)
X265_TUNES = ("none", "grain", "psnr", "ssim", "fastdecode", "zerolatency", "animation")
X264_TUNES = (
    "none", "film", "animation", "grain", "stillimage", "psnr", "ssim", "fastdecode",
    "zerolatency",
)
NVENC_PRESETS = ("p1", "p2", "p3", "p4", "p5", "p6", "p7")
NVENC_TUNES = ("none", "hq", "uhq", "ll", "ull", "lossless")
H264_NVENC_TUNES = ("none", "hq", "ll", "ull", "lossless")  # uhq is HEVC / AV1 only
# SVT-AV1 (libsvtav1, CPU): presets 0 (slowest) to 13; the research presets
# -2 / -1 are left out. Tunes are SVT's own (passed as svtav1-params tune=N);
# IQ (3) supports only all-intra / low-delay and is not offered.
SVTAV1_PRESETS = tuple(str(level) for level in range(14))
SVTAV1_TUNES = ("vq", "psnr", "ssim", "ms-ssim", "vmaf")
_SVTAV1_TUNE_IDS = {"vq": 0, "psnr": 1, "ssim": 2, "ms-ssim": 4, "vmaf": 5}
# Without an explicit -maxrate, hevc_nvenc (ffmpeg 9, multipass + uhq) caps a
# 4K encode near 21 Mbps and ignores CQ (CQ 12-24 gave identical files). An
# explicit ceiling lets CQ work below it; 80 Mbps leaves CQ 16 nearly unrestricted
# at 4K 30 fps.
# h264_nvenc and av1_nvenc show no such cap and get no limit.
HEVC_NVENC_RATE_LIMIT = ("-maxrate", "80M", "-bufsize", "160M")
# What to do when the source audio cannot be copied into the output container
# as it is (DVD LPCM into any of mp4 / mkv / mov, TrueHD into mp4 / mov, FLAC
# and Opus into mov): stop before the run, or convert it (FLAC, ALAC and PCM
# are lossless; FLAC does not go into mov).
AUDIO_FALLBACKS = ("stop", "flac", "alac", "pcm", "aac")
AAC_BITRATE = "320k"
_AUDIO_FALLBACK_NAMES = {"flac": "FLAC", "alac": "ALAC", "pcm": "PCM", "aac": f"AAC {AAC_BITRATE}"}


@dataclass(frozen=True)
class CodecSpec:
    """What one ``--video-codec`` accepts and defaults to."""

    family: str                      # nvenc | x264 | x265 | svtav1 | ffv1
    presets: tuple[str, ...]
    tunes: tuple[str, ...]
    # Accepted --video-pix-fmt names -> the encoder's own pixel format.
    # 10-bit is spelled differently per encoder (NVENC: semi-planar p010le).
    pixel_formats: dict[str, str]
    pixel_format: str                # default (an accepted name)
    preset: str | None               # None: not applicable (lossless FFV1)
    quality: float | None
    tune: str | None
    extension: str                   # default output container
    hevc: bool = False               # needs the "hvc1" tag in MP4/MOV
    threads: int | None = None       # FFV1 threads (0 = ffmpeg's auto); None: not passed
    max_quality: int = 51            # upper bound of CQ / CRF
    nvenc_extra: tuple[str, ...] = ()  # codec-specific NVENC options (before --nvenc-options)

    @property
    def lossless(self) -> bool:
        return self.family == "ffv1"


_NVENC_HEVC_FORMATS = {"yuv420p10le": "p010le", "p010le": "p010le", "yuv420p": "yuv420p"}
# 10-bit H.264 NVENC needs an RTX 50 series GPU; the preflight test encode
# reports it on older GPUs.
_NVENC_H264_FORMATS = {
    "yuv420p": "yuv420p", "yuv444p": "yuv444p", "yuv420p10le": "p010le", "p010le": "p010le",
}
# AV1 NVENC (RTX 40 series and newer) encodes 4:2:0 only.
_NVENC_AV1_FORMATS = _NVENC_HEVC_FORMATS
_X26X_FORMATS = {
    "yuv420p10le": "yuv420p10le", "p010le": "yuv420p10le", "yuv420p": "yuv420p",
    "yuv422p10le": "yuv422p10le", "yuv444p10le": "yuv444p10le",
}
_X264_FORMATS = {**_X26X_FORMATS, "yuv444p": "yuv444p"}
# libsvtav1 encodes 4:2:0 only (main profile).
_SVTAV1_FORMATS = {"yuv420p10le": "yuv420p10le", "p010le": "yuv420p10le", "yuv420p": "yuv420p"}
_FFV1_FORMATS = {**_X26X_FORMATS, "yuv444p": "yuv444p"}

# Per-codec defaults. libx264 is the original FlashVSR+ output (imageio's
# writer: -preset veryfast, quality 5 = -crf 25, yuv420p, no tune, no
# parameters, threads left to x264). The other codecs, which the original does
# not have, default to roughly the same quality (estimated, not measured),
# HEVC / AV1 in 10 bits. A front end that wants more passes its own preset,
# quality, tune and parameters.
CODECS: dict[str, CodecSpec] = {
    "hevc_nvenc": CodecSpec("nvenc", NVENC_PRESETS, NVENC_TUNES, _NVENC_HEVC_FORMATS,
                            "yuv420p10le", "p4", 28.0, "hq", ".mp4", hevc=True,
                            nvenc_extra=HEVC_NVENC_RATE_LIMIT),
    "libx265": CodecSpec("x265", X26X_PRESETS, X265_TUNES, _X26X_FORMATS,
                         "yuv420p10le", "fast", 27.0, "none", ".mp4", hevc=True),
    "h264_nvenc": CodecSpec("nvenc", NVENC_PRESETS, H264_NVENC_TUNES, _NVENC_H264_FORMATS,
                            "yuv420p", "p4", 26.0, "hq", ".mp4"),
    # AV1 CQ runs 0-63.
    "av1_nvenc": CodecSpec("nvenc", NVENC_PRESETS, NVENC_TUNES, _NVENC_AV1_FORMATS,
                           "yuv420p10le", "p4", 33.0, "hq", ".mp4", max_quality=63),
    "libx264": CodecSpec("x264", X26X_PRESETS, X264_TUNES, _X264_FORMATS,
                         "yuv420p", "veryfast", 25.0, "none", ".mp4"),
    # SVT-AV1 on the CPU (needs an ffmpeg built with libsvtav1, e.g. a "full"
    # build via IMAGEIO_FFMPEG_EXE). CRF 0-63; VQ tune with variance boost.
    "libsvtav1": CodecSpec("svtav1", SVTAV1_PRESETS, SVTAV1_TUNES, _SVTAV1_FORMATS,
                           "yuv420p10le", "8", 32.0, "vq", ".mp4",
                           max_quality=63),
    # Lossless intra-only archive / editing format; MP4 players rarely know it.
    "ffv1": CodecSpec("ffv1", (), (), _FFV1_FORMATS,
                      "yuv420p10le", None, None, None, ".mkv", threads=0),
}
VIDEO_CODECS = tuple(CODECS)
DEFAULT_VIDEO_CODEC = "libx264"
# Containers that understand the "hvc1" sample entry (needed by Apple players).
HVC1_CONTAINERS = (".mp4", ".mov", ".m4v")
PIXEL_FORMATS = tuple(dict.fromkeys(f for spec in CODECS.values() for f in spec.pixel_formats))

# SVT-AV1 tuning on top of the preset and tune (VQ by default):
# - enable-variance-boost=1: more bits for low-contrast blocks (flat skin,
#   sky), which VQ / PSNR tuning otherwise starves
# - lp=5: level of parallelism, the same output. On 32 threads SVT picks 6 and
#   reserves 20 GiB at 4K, most of it unused, which Windows counts against RAM
#   plus page file; 5 reserves 12 GiB and encodes 6 to 13% slower on its own
DEFAULT_SVTAV1_TUNING = (
    "enable-variance-boost=1",
    "lp=5",
)

# FFV1 version 3: range coder with the large context model (smaller files),
# every frame a keyframe, 24 slices encoded in parallel, each with a CRC.
FFV1_OPTIONS = (
    "-level", "3", "-coder", "1", "-context", "1", "-g", "1", "-slices", "24",
    "-slicecrc", "1",
)

# NVENC options applied on top of the preset (constant-quality VBR):
# - multipass fullres: full-resolution second pass for better bit allocation
# - spatial/temporal AQ: protect flat areas and static detail
# - rc-lookahead 20: lookahead for rate allocation and temporal AQ. With
#   constant quality, 8 to 60 gave the same size and PSNR (within 0.005 dB),
#   while each extra frame costs VRAM (AV1 4K: about +2.2 GiB at 20 versus
#   +2.7 GiB at 32 and +3.2 GiB at 60)
# - b_ref_mode middle: half of the B-frames (AV1: every other one) serve as
#   references, which helps slow camera motion
# - bf 4: B-frames (supported for H.264 and, on Turing and newer, HEVC)
# The AQ options are left out with the lossless tune, which refuses them.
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
    (("b_ref_mode", "b-ref-mode"), "middle"),
)
# NVENC refuses adaptive quantization with the lossless tune.
NVENC_LOSSY_OPTIONS = ("spatial-aq", "temporal-aq", "aq-strength")
# Generic AVCodecContext options, valid for every encoder.
GENERIC_NVENC_OPTIONS = ("-b:v", "0", "-bf", "4")


def _default_nvenc_summary() -> str:
    private = " ".join(f"-{names[0]} {value}" for names, value in DEFAULT_NVENC_OPTIONS)
    return f"{private} {' '.join(GENERIC_NVENC_OPTIONS)}"


_ENCODER_HELP_CACHE: dict[str, str | None] = {}
_WARNED_OPTIONS: set[str] = set()


def _encoder_environment() -> dict[str, str]:
    """Environment of the encoding ffmpeg processes.

    The SVT-AV1 library logs its version and configuration ("Svt[info]: ...")
    to stderr on its own, regardless of ffmpeg's -v. SVT_LOG=2 keeps only its
    warnings and errors; a value set by the user wins.
    """
    return {"SVT_LOG": "2", **os.environ}


def _encoder_help(codec: str) -> str | None:
    """Return `ffmpeg -h encoder=<codec>` output, or None if it cannot be read."""
    if codec not in _ENCODER_HELP_CACHE:
        try:
            completed = subprocess.run(
                [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-h", f"encoder={codec}"],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, timeout=30,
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


def _color_filter(
    pixel_format: str, depth: int, frame_size: tuple[int, int] | None = None,
) -> str:
    """RGB (``depth`` bits) -> limited-range BT.709 YUV with zimg.

    Chroma is left-sited, which is how players read untagged 4:2:0 and 4:2:2.
    swscale centers it, so colors sat half a pixel left of the luma, and its
    16-bit RGB input came out too bright (10-bit white 943 instead of 940).
    zscale also stamps the frames with matrix, range, primaries, transfer and
    siting; ffmpeg derives the encoder's tags from them, so players do not
    fall back to BT.601. Only the matrix and range are converted: transfer
    and primaries are declared equal on both sides.

    zscale refuses to subsample odd sizes: with an odd ``frame_size``
    (height, width) the last row / column is doubled and cropped again.
    """
    planar = "gbrp16le" if depth == 16 else "gbrp"
    # zscale has no semi-planar output; ffmpeg repacks to p010le unchanged.
    target = "yuv420p10le" if pixel_format == "p010le" else pixel_format
    height, width = frame_size or (0, 0)
    pad = crop = ""
    if height % 2 or width % 2:
        bottom, right = height % 2, width % 2
        pad = (
            f"pad={width + right}:{height + bottom},"
            f"fillborders=right={right}:bottom={bottom}:mode=smear,"
        )
        crop = f",crop={width}:{height}:0:0:exact=1"
    return (
        f"format={planar},{pad}"
        "zscale=matrixin=709:rangein=full:transferin=709:primariesin=709"
        ":matrix=709:range=limited:transfer=709:primaries=709"
        f":chromal=left:filter=bicubic:dither=none,format={target}{crop}"
    )


@dataclass(frozen=True)
class VideoEncoderConfig:
    """Settings for the final output video.

    ``preset``, ``quality``, ``tune`` and ``pixel_format`` default per codec
    (see CODECS) when left as None. ``quality`` is CQ for the NVENC encoders
    and CRF for x264 / x265; FFV1 is lossless and takes none of the three.
    ``x265_params`` / ``x264_params`` are passed as they are (x264 and x265
    have no built-in tuning), ``svtav1_params`` after the built-in tune and
    tuning, ``nvenc_options`` (raw ffmpeg options, e.g. "-bf 3") after the
    built-in NVENC options; in every case the later value wins. ``threads``
    sizes the x265 pool and the x264 / FFV1 threads (None: x264 / x265 choose
    themselves, FFV1 gets 0 = ffmpeg's automatic count).
    ``audio_fallback`` (one of AUDIO_FALLBACKS) applies when the source audio
    cannot be copied into the output container.
    """

    codec: str = DEFAULT_VIDEO_CODEC
    preset: str | None = None
    quality: float | None = None
    tune: str | None = None
    pixel_format: str | None = None
    threads: int | None = None
    x265_params: str = ""
    x264_params: str = ""
    svtav1_params: str = ""
    nvenc_options: str = ""
    audio_fallback: str = "stop"

    @property
    def spec(self) -> CodecSpec:
        return CODECS[self.codec]

    def _resolved(self, key: str):
        value = getattr(self, key)
        return getattr(self.spec, key) if value is None else value

    @property
    def resolved_preset(self) -> str | None:
        return self._resolved("preset")

    @property
    def resolved_quality(self) -> float | None:
        value = self._resolved("quality")
        return None if value is None else float(value)

    @property
    def resolved_tune(self) -> str | None:
        return self._resolved("tune")

    @property
    def input_bit_depth(self) -> int:
        """Bits per channel piped to ffmpeg: 16 (rgb48) for >8-bit outputs."""
        return 16 if "10" in self.resolved_pixel_format else 8

    @property
    def resolved_pixel_format(self) -> str:
        return self.spec.pixel_formats[self._resolved("pixel_format")]

    @property
    def resolved_threads(self) -> int | None:
        return self._resolved("threads")

    @property
    def extension(self) -> str:
        return self.spec.extension

    def validate(self) -> None:
        if self.codec not in CODECS:
            raise ValueError(f"codec must be one of {VIDEO_CODECS}, got {self.codec!r}")
        if self.audio_fallback not in AUDIO_FALLBACKS:
            raise ValueError(
                f"audio fallback must be one of {AUDIO_FALLBACKS}, got {self.audio_fallback!r}"
            )
        spec = self.spec
        if spec.lossless:
            given = [name for name, value in (("preset", self.preset), ("quality", self.quality),
                                              ("tune", self.tune)) if value is not None]
            if given:
                raise ValueError(f"{self.codec} is lossless; {', '.join(given)} does not apply")
        else:
            if self.resolved_preset not in spec.presets:
                raise ValueError(
                    f"{self.codec} preset must be one of {spec.presets}, "
                    f"got {self.resolved_preset!r}"
                )
            if self.resolved_tune not in spec.tunes:
                raise ValueError(
                    f"{self.codec} tune must be one of {spec.tunes}, got {self.resolved_tune!r}"
                )
            if not 0 <= self.resolved_quality <= spec.max_quality:
                raise ValueError(f"{self.codec} quality must be in [0, {spec.max_quality}], "
                                 f"got {self.resolved_quality}")
        if self._resolved("pixel_format") not in spec.pixel_formats:
            raise ValueError(
                f"{self.codec} pixel format must be one of {tuple(spec.pixel_formats)}, "
                f"got {self.pixel_format!r}"
            )
        if spec.family == "svtav1":
            if self.threads is not None:
                raise ValueError("libsvtav1 does not take --video-threads; "
                                 "use --svtav1-params lp=N (level of parallelism)")
            if self.resolved_quality != int(self.resolved_quality):
                raise ValueError(f"libsvtav1 CRF must be an integer, got {self.resolved_quality:g}")
        if self.resolved_threads is not None and self.resolved_threads < (
                1 if spec.family == "x265" else 0):
            raise ValueError(f"threads must be >= 1 for x265, >= 0 (0 = auto) otherwise, "
                             f"got {self.resolved_threads}")

    def x265_param_string(self) -> str:
        """--x265-params, after pools= when --video-threads is given."""
        threads = self.resolved_threads
        params = [] if threads is None else [f"pools={threads}"]
        params += [p.strip() for p in self.x265_params.split(":") if p.strip()]
        return ":".join(params)

    def x264_param_string(self) -> str:
        """--x264-params, after threads= when --video-threads is given."""
        threads = self.resolved_threads
        params = [] if threads is None else [f"threads={threads}"]
        params += [p.strip() for p in self.x264_params.split(":") if p.strip()]
        return ":".join(params)

    def svtav1_param_string(self) -> str:
        params = [f"tune={_SVTAV1_TUNE_IDS[self.resolved_tune]}", *DEFAULT_SVTAV1_TUNING]
        params += [p.strip() for p in self.svtav1_params.split(":") if p.strip()]
        return ":".join(params)

    def _nvenc_default_args(self) -> list[str]:
        options = DEFAULT_NVENC_OPTIONS
        if self.resolved_tune == "lossless":
            options = tuple(o for o in options if o[0][0] not in NVENC_LOSSY_OPTIONS)
        help_text = _encoder_help(self.codec)
        if help_text is None:
            # Cannot inspect this ffmpeg; use the primary spellings as-is.
            args = [a for names, value in options for a in (f"-{names[0]}", value)]
            return args + list(GENERIC_NVENC_OPTIONS) + list(self.spec.nvenc_extra)
        available = _encoder_option_names(help_text)
        args: list[str] = []
        for names, value in options:
            name = next((n for n in names if n in available), None)
            if name is None:
                if not self._warned(f"{self.codec}:{names[0]}"):
                    _warn(f"{self.codec}: this ffmpeg has no '-{names[0]}' option; skipped")
                continue
            args += [f"-{name}", value]
        return args + list(GENERIC_NVENC_OPTIONS) + list(self.spec.nvenc_extra)

    def _nvenc_profile(self) -> str | None:
        if self.codec == "av1_nvenc":
            return None  # av1_nvenc has no -profile; main (8/10-bit 4:2:0) is implied
        if self.spec.hevc:
            return "main10" if self.resolved_pixel_format == "p010le" else "main"
        return {"p010le": "high10", "yuv444p": "high444p"}.get(self.resolved_pixel_format, "high")

    def _tune_supported(self) -> bool:
        if self.spec.family != "nvenc":
            return True
        help_text = _encoder_help(self.codec)
        if help_text is None or "tune" in _encoder_option_names(help_text):
            return True
        if not self._warned(f"{self.codec}:tune"):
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
        """Encode a short synthetic clip, so encoder problems stop the run
        before inference (run_stream runs it while the model loads)."""
        if self.spec.family == "svtav1" and _encoder_help(self.codec) is None:
            raise RuntimeError(
                f"{self.codec} is not in this ffmpeg ({imageio_ffmpeg.get_ffmpeg_exe()}). "
                "Set IMAGEIO_FFMPEG_EXE in .env to an ffmpeg built with libsvtav1 "
                "(for example a gyan.dev \"full\" build)."
            )
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
            "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=24:duration=1",
            "-c:v", self.codec, "-pix_fmt", self.resolved_pixel_format,
            *self.output_params(Path("preflight" + self.extension)),
            "-f", "null", "-",
        ]
        completed = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=_encoder_environment(),
        )
        if completed.returncode != 0:
            raise RuntimeError(
                f"{self.codec} test encode failed with this ffmpeg:\n"
                + completed.stderr.strip()
            )

    def output_params(
        self, destination: Path, frame_size: tuple[int, int] | None = None,
    ) -> list[str]:
        """ffmpeg output options; ``frame_size`` is (height, width)."""
        params = ["-vf", _color_filter(
            self.resolved_pixel_format, self.input_bit_depth, frame_size)]
        family = self.spec.family
        if family == "ffv1":
            params += [*FFV1_OPTIONS, "-threads", str(self.resolved_threads)]
        elif family == "nvenc":
            profile = self._nvenc_profile()
            params += [
                "-preset", self.resolved_preset,
                *(["-profile:v", profile] if profile else []),
                "-cq", f"{self.resolved_quality:g}",
                *self._nvenc_default_args(),
            ]
        elif family == "x265":
            x265_params = self.x265_param_string()
            params += [
                "-preset", self.resolved_preset,
                "-crf", f"{self.resolved_quality:g}",
                *(["-x265-params", x265_params] if x265_params else []),
            ]
        elif family == "svtav1":
            params += [
                "-preset", self.resolved_preset,
                "-crf", f"{int(self.resolved_quality)}",
                "-svtav1-params", self.svtav1_param_string(),
            ]
        else:
            x264_params = self.x264_param_string()
            params += [
                "-preset", self.resolved_preset,
                "-crf", f"{self.resolved_quality:g}",
                *(["-x264-params", x264_params] if x264_params else []),
            ]
        tune = self.resolved_tune
        # SVT-AV1's tune is part of -svtav1-params.
        if family != "svtav1" and tune not in (None, "none") and self._tune_supported():
            params += ["-tune", tune]
        if self.spec.hevc and destination.suffix.lower() in HVC1_CONTAINERS:
            params += ["-tag:v", "hvc1"]
        if family == "nvenc":
            # Last, so they override everything above (ffmpeg uses the last
            # value of an option), -tune included.
            params += shlex.split(self.nvenc_options)
        return params

    def describe(self) -> dict[str, Any]:
        info = {"codec": self.codec, "pixel_format": self.resolved_pixel_format}
        family = self.spec.family
        if family == "ffv1":
            info["lossless"] = True
            return info
        info.update(preset=self.resolved_preset, quality=self.resolved_quality,
                    tune=self.resolved_tune)
        if family == "nvenc":
            info["nvenc_options"] = " ".join(
                [*self._nvenc_default_args(), *shlex.split(self.nvenc_options)]
            )
        elif family == "x265":
            info["x265_params"] = self.x265_param_string()
        elif family == "svtav1":
            info["svtav1_params"] = self.svtav1_param_string()
        else:
            info["x264_params"] = self.x264_param_string()
        return info

    def summary(self) -> str:
        """One line for the console, e.g. 'libx264 · veryfast · crf 25 · yuv420p'."""
        if self.spec.lossless:
            return f"{self.codec} · lossless · {self.resolved_pixel_format}"
        preset = self.resolved_preset
        parts = [self.codec, f"preset {preset}" if self.spec.family == "svtav1" else preset]
        if self.resolved_tune not in (None, "none"):
            parts.append(self.resolved_tune)
        quality = "cq" if self.spec.family == "nvenc" else "crf"
        parts += [f"{quality} {self.resolved_quality:g}", self.resolved_pixel_format]
        return " · ".join(parts)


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
    video: torch.Tensor, *, depth: int = 8, value_range: str = "neg_one_to_one",
    out: np.ndarray | None = None,
) -> np.ndarray:
    """Quantize ``[1,3,F,H,W]`` to ``[F,H,W,3]`` uint8 (depth 8) or uint16 (16).

    Same float32 arithmetic and round-half-to-even as
    :func:`tensor_to_uint8_frame`, but vectorized and run where the video
    lives (the GPU), so only integer frames cross to the host. Depth 16 keeps
    the sub-8-bit gradations of the model output for 10-bit encodes.
    ``out``, a numpy array of the result's shape and dtype, receives the
    frames instead of a new array (e.g. a slice of a whole chunk's frames).
    """
    value = quantize_frames(video, depth=depth, value_range=value_range)
    # Copy into a numpy-owned array rather than returning ``tensor.numpy()``:
    # the writer thread frees these, and torch-allocated CPU blocks freed on
    # another thread were never returned to the OS on Windows (RSS grew by
    # one chunk per chunk); numpy-owned memory is released normally.
    np_dtype = np.uint8 if depth == 8 else np.uint16
    if out is None:
        out = np.empty(tuple(value.shape), dtype=np_dtype)
    elif out.shape != tuple(value.shape) or out.dtype != np_dtype:
        raise ValueError(f"out must be {np.dtype(np_dtype)} {tuple(value.shape)}, got {out.dtype} {out.shape}")
    torch.from_numpy(out).copy_(value)
    return out


def quantize_frames(
    video: torch.Tensor, *, depth: int = 8, value_range: str = "neg_one_to_one",
) -> torch.Tensor:
    """The integer frames of :func:`video_to_frames` as a contiguous
    ``[F,H,W,3]`` uint8 / uint16 tensor where ``video`` lives."""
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
    # Contiguous before the device-to-host copy (a strided copy is slower).
    return value.clamp_(0, 1).mul_(scale).round_().to(dtype).contiguous()


def shrink_video(video: torch.Tensor, height: int, width: int, *, chunk_frames: int = 8) -> torch.Tensor:
    """Downscale ``[1, C, F, H, W]`` to ``height x width`` (never larger).

    Bicubic with antialiasing (a proper low-pass for downscaling), on the GPU
    when there is one, a few frames at a time; the result keeps the input's
    dtype and device.
    """
    if video.shape[-2:] == (height, width):
        return video
    if height > video.shape[-2] or width > video.shape[-1]:
        raise ValueError("shrink_video only downscales")
    device = video.device
    if device.type != "cuda" and torch.cuda.is_available():
        device = torch.device("cuda")
    out = torch.empty((*video.shape[:3], height, width), dtype=video.dtype, device=video.device)
    for start in range(0, video.shape[2], chunk_frames):
        part = video[0, :, start:start + chunk_frames].transpose(0, 1)
        part = torch.nn.functional.interpolate(
            part.to(device=device, dtype=torch.float32), size=(height, width),
            mode="bicubic", antialias=True, align_corners=False,
        )
        out[0, :, start:start + chunk_frames] = part.transpose(0, 1).to(out.device, out.dtype)
    return out


class ShrinkingWriter:
    """Segment writer wrapper that downscales each appended video segment
    (see :func:`shrink_video`) before handing it to ``writer``."""

    def __init__(self, writer, height: int, width: int):
        self.writer = writer
        self.size = (height, width)

    def append(self, video, **kwargs):
        return self.writer.append(shrink_video(video, *self.size), **kwargs)

    def to_frames(self, video, *, out=None, value_range="neg_one_to_one"):
        return self.writer.to_frames(shrink_video(video, *self.size), out=out,
                                     value_range=value_range)

    def append_frames(self, frames, **kwargs):
        """Frames from to_frames (already downscaled)."""
        return self.writer.append_frames(frames, **kwargs)

    def __getattr__(self, name):
        return getattr(self.writer, name)


class _EncoderProcess:
    """ffmpeg encoding raw RGB frames from its stdin.

    The same command line as ``imageio_ffmpeg.write_frames``, which does not
    report ffmpeg's exit code: a failure while it writes out the last frames
    (disk full, ...) went unnoticed.
    """

    def __init__(self, target: str, size: tuple[int, int], *, pix_fmt_in: str, pix_fmt_out: str,
                 fps: float, codec: str, output_params: list[str]):
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{size[0]}x{size[1]}", "-pix_fmt", pix_fmt_in,
            "-r", str(Fraction(fps).limit_denominator()), "-i", "-", "-an",
            "-vcodec", codec, "-pix_fmt", pix_fmt_out, "-v", "warning", *output_params, target,
        ]
        self.command = subprocess.list2cmdline(command)
        # Its messages go to this process's stderr (none under pythonw). Own
        # process group: Ctrl+C reaches this process only, which then stops
        # ffmpeg itself (kill).
        try:
            stderr = None if sys.stderr is not None and sys.stderr.fileno() >= 0 else subprocess.DEVNULL
        except (AttributeError, OSError, ValueError):
            stderr = subprocess.DEVNULL if sys.platform == "win32" else None
        if sys.platform == "win32":
            hidden = subprocess.STARTUPINFO()  # no console window under pythonw
            hidden.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            group = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP, "startupinfo": hidden}
        else:
            group = {"start_new_session": True}
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr,
            env=_encoder_environment(), **group,
        )

    def write(self, frame: np.ndarray) -> None:
        try:
            self.process.stdin.write(np.ascontiguousarray(frame))
        except (OSError, ValueError) as error:
            raise RuntimeError(f"{error}; ffmpeg stopped (its message is above): {self.command}") from error

    def finish(self) -> None:
        """End of the video: wait for ffmpeg, which may hold many frames."""
        try:
            self.process.stdin.close()
        except OSError:
            pass  # it already exited; the exit code below tells why
        try:
            # Polled: Popen.wait() without a timeout cannot be interrupted on
            # Windows, so a cancel would wait for the encoder (SVT-AV1: ~20 s).
            while self.process.poll() is None:
                time.sleep(0.01)
        except BaseException:
            self.kill()
            raise
        code = self.process.returncode
        if code:
            raise RuntimeError(f"ffmpeg exit code {code} (its message is above): {self.command}")

    def kill(self) -> None:
        self.process.kill()
        self.process.wait()
        try:
            self.process.stdin.close()
        except OSError:
            pass


class IncrementalVideoWriter:
    """Append integer RGB frames (numpy) to a single encoder session.

    Frames are piped to ffmpeg from a background thread, so encoding
    back-pressure overlaps inference. ``queue_chunks`` bounds how many
    appended chunks may wait in RAM (a caller that lends its buffers, see
    append_frames, bounds them itself). With ``path`` None the encode goes to
    ffmpeg's null muxer (``--benchmark encode``): same encoder work, no file.
    """

    _CLOSE = object()

    def __init__(self, path, fps, *, encoder: VideoEncoderConfig | None = None, queue_chunks: int = 2):
        self.destination = Path(path) if path is not None else None
        if self.destination is not None:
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
        self._aborting = False
        self._dtype = None
        self._queue: queue.Queue = queue.Queue()
        self._room = threading.Semaphore(max(1, queue_chunks))
        self._thread = threading.Thread(target=self._consume, name="video-writer", daemon=True)
        self._thread.start()

    def _open(self, frame: np.ndarray) -> None:
        height, width = frame.shape[:2]
        pix_fmt_in = "rgb48le" if frame.dtype == np.uint16 else "rgb24"
        if self.destination is None:
            target = "-"
            output_params = [
                *self.encoder.output_params(Path(os.devnull), (height, width)), "-f", "null",
            ]
        else:
            target = str(self.destination)
            output_params = self.encoder.output_params(self.destination, (height, width))
        self.writer = _EncoderProcess(
            target, (width, height),
            pix_fmt_in=pix_fmt_in, pix_fmt_out=self.encoder.resolved_pixel_format,
            fps=self.fps, codec=self.encoder.codec, output_params=output_params,
        )

    def _consume(self) -> None:
        while True:
            item = self._queue.get()
            if item is self._CLOSE:
                return
            frames, ready, release = item
            if release is None:
                self._room.release()
            frame = None
            try:
                # After a failure or an abort the queue is only drained.
                if self._error is None and not self._aborting:
                    if ready is not None:
                        ready()
                    if self.writer is None:
                        self.first_frame = frames[0].copy()
                        self._open(self.first_frame)
                    for frame in frames:
                        if self._aborting:
                            break
                        self.writer.write(frame)
            except BaseException as error:
                self._error = error
            # Not kept in memory until the next ones arrive.
            del item, frames, frame
            if release is not None:
                release()

    def _check(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"video encoder failed: {self._error}") from self._error

    def append_frames(self, frames: np.ndarray, *, ready=None, release=None) -> None:
        """Queue ``[F,H,W,3]`` uint8 or uint16 frames.

        The array must not be reused, unless it is lent: ``release()`` then
        tells, from the writer thread, that the frames have been written (or
        dropped after a failure). ``ready()`` is called on that thread before
        they are read, e.g. to wait for their copy from the GPU.
        """
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected [F,H,W,3] uint8 or uint16 frames")
        if self.frame_count and frames.dtype != self._dtype:
            raise ValueError("frame bit depth changed within one video")
        if self._closed:
            raise RuntimeError("writer is closed")
        self._check()
        if not len(frames):
            return
        self._dtype = frames.dtype
        self.frame_count += len(frames)
        if release is None:
            # In steps: Windows does not interrupt a wait without a timeout,
            # and a cancel would have to wait for the encoder.
            while not self._room.acquire(timeout=0.1):
                pass
        self._queue.put((frames, ready, release))

    def to_frames(self, video, *, out=None, value_range="neg_one_to_one"):
        """The frames append would queue for ``video`` [1,C,F,H,W] (into ``out``)."""
        if video.shape[1] == 1:
            video = video.repeat(1, 3, 1, 1, 1)
        return video_to_frames(video, depth=self.input_depth, value_range=value_range, out=out)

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

    def close(self, *, raise_errors: bool = True, abort: bool = False):
        """Finish the encode, waiting for ffmpeg to write out what it holds.

        ``abort`` (after a failure or a cancel, which may have interrupted a
        close) drops the queued frames and kills ffmpeg instead; the file is
        left incomplete for the caller to remove. SVT-AV1 at 4K would
        otherwise encode for another ~20 s.
        """
        if abort or not self._closed:
            self._aborting = abort
            if not self._closed:
                self._closed = True
                self._queue.put(self._CLOSE)
            try:
                # In steps, see append_frames.
                while self._thread.is_alive():
                    if abort and self.writer is not None:
                        self.writer.kill()  # ends a write that waits for ffmpeg
                    self._thread.join(0.1)
                if self.writer is not None:
                    if abort:
                        self.writer.kill()
                    else:
                        self.writer.finish()
            except KeyboardInterrupt:
                raise  # a cancel, not an encoder failure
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
        if destination is None:
            # Null muxer: nothing to read back.
            return {
                "path": None,
                "frames": frame_count,
                "width": width,
                "height": height,
                "fps": fps,
                **self.encoder.describe(),
                "input_bit_depth": int(first_frame.dtype.itemsize * 8),
                "discarded": True,
            }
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


class DiscardingVideoWriter:
    """Writer interface without an encoder: frames are counted and dropped.

    For --benchmark inference runs. Frames arrive exactly as for a real
    encode (same 8/16-bit depth as the selected codec, already copied to the
    host), so only the ffmpeg encode and the file are left out.
    """

    def __init__(self, fps, *, encoder: VideoEncoderConfig | None = None):
        self.fps = float(fps)
        self.encoder = encoder or VideoEncoderConfig()
        self.input_depth = self.encoder.input_bit_depth
        self.frame_count = 0
        self.shape = None
        self.first_frame_dtype = None

    def append_frames(self, frames: np.ndarray, *, ready=None, release=None) -> None:
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype not in (np.uint8, np.uint16):
            raise ValueError("Expected [F,H,W,3] uint8 or uint16 frames")
        if len(frames):
            self.shape = frames.shape[1:3]
            self.first_frame_dtype = self.first_frame_dtype or frames.dtype
            self.frame_count += len(frames)
        if release is not None:
            release()  # nothing reads them

    def to_frames(self, video, *, out=None, value_range="neg_one_to_one"):
        if video.shape[1] == 1:
            video = video.repeat(1, 3, 1, 1, 1)
        return video_to_frames(video, depth=self.input_depth, value_range=value_range, out=out)

    def append(self, video, *, value_range="neg_one_to_one"):
        if video.ndim != 5 or video.shape[0] != 1:
            raise ValueError("Expected one video [1,C,F,H,W]")
        if video.shape[2]:
            if video.shape[1] == 1:
                video = video.repeat(1, 3, 1, 1, 1)
            self.append_frames(
                video_to_frames(video, depth=self.input_depth, value_range=value_range)
            )

    def close(self, *, raise_errors: bool = True, abort: bool = False):
        pass

    def verify(self):
        if not self.frame_count:
            raise RuntimeError("No frames were produced")
        height, width = self.shape
        return {
            "path": None,
            "frames": self.frame_count,
            "width": width,
            "height": height,
            "fps": self.fps,
            "discarded": True,
            "input_bit_depth": int(np.dtype(self.first_frame_dtype).itemsize * 8),
        }


def save_tensor_video(
    video: torch.Tensor,
    path: str | Path | None,
    fps: float = 16,
    *,
    value_range: str = "neg_one_to_one",
    encoder: VideoEncoderConfig | None = None,
) -> dict[str, Any]:
    """Encode an RGB tensor and verify the first decoded frame
    (``path`` None: encode into the null muxer, nothing is saved)."""
    if video.ndim == 4:
        if video.shape[0] in (1, 3) and video.shape[1] not in (1, 3):
            video = video.permute(1, 0, 2, 3)
        video = video.permute(1, 0, 2, 3).unsqueeze(0)
    writer = IncrementalVideoWriter(path, fps, encoder=encoder)
    try:
        writer.append(video, value_range=value_range)
        writer.close()
    except BaseException:
        writer.close(raise_errors=False, abort=True)
        raise
    return writer.verify()


# Folder for the video-only file encoded before the source audio is muxed in
# (set it in .env, e.g. on a fast or roomy drive); unset: the output folder.
TEMP_VIDEO_DIR_ENV = "FLASHVSR_TEMP_VIDEO_DIR"


def temporary_video_path(destination: str | Path) -> Path:
    """Unused path for the video-only encode of ``destination``.

    The file is named ``.<output name>.<random><ext>`` and goes in the folder
    given by the FLASHVSR_TEMP_VIDEO_DIR environment variable (created if
    missing), or next to the output when it is unset or empty.
    """
    destination = Path(destination)
    folder = os.environ.get(TEMP_VIDEO_DIR_ENV, "").strip()
    folder = Path(folder).expanduser() if folder else destination.parent
    folder.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{destination.stem}.", suffix=destination.suffix or ".mp4", dir=str(folder),
    )
    os.close(fd)
    path = Path(name)
    path.unlink()
    return path


def remove_file(path: str | Path, *, attempts: int = 30) -> bool:
    """Delete ``path`` if it exists; retries while Windows still reports it
    in use (an ffmpeg that was just killed). False if it could not."""
    for _ in range(attempts):
        try:
            Path(path).unlink(missing_ok=True)
            return True
        except PermissionError:
            time.sleep(0.1)
        except OSError:
            return False
    return False


def _stderr_tail(text: str | None, lines: int = 8) -> str:
    tail = [line for line in (text or "").splitlines() if line.strip()][-lines:]
    return "\n".join(tail) or "(ffmpeg gave no message)"


def _run_ffmpeg(arguments: list[str]) -> subprocess.CompletedProcess:
    # Never the inherited stdin: see run_stream._watch_cancel.
    return subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), *arguments],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        encoding="utf-8", errors="replace",
    )


def source_audio(path: str | Path) -> str | None:
    """ffmpeg's description of the first audio stream of ``path`` (e.g.
    "pcm_dvd, 48000 Hz, stereo, s32 (24 bit), 4608 kb/s"), or None."""
    completed = _run_ffmpeg(["-hide_banner", "-i", str(path)])
    for line in completed.stderr.splitlines():
        match = re.search(r"Stream #\d+:\d+\S*: Audio: (.+)", line)
        if match:
            return match.group(1).strip()
    return None


def _audio_name(description: str) -> str:
    return re.split(r"[\s,(]", description, maxsplit=1)[0]


def _audio_codec_args(fallback: str, description: str) -> list[str]:
    """ffmpeg options that convert the audio for ``fallback``."""
    if fallback == "pcm":
        # 24-bit for anything wider than 16-bit integer samples.
        wide = re.search(r"\((?:1[7-9]|2\d|3[0-2]) bit\)|\b(?:s32|s64|flt|dbl)p?\b", description)
        return ["-c:a", "pcm_s24le" if wide else "pcm_s16le"]
    if fallback == "aac":
        return ["-c:a", "aac", "-b:a", AAC_BITRATE]
    return ["-c:a", fallback]  # flac / alac


def _try_audio(source: str | Path, suffix: str, codec_args: list[str]) -> str | None:
    """Write 1 s of the source's first audio stream with ``codec_args`` into a
    file of the output's format: ffmpeg's error, or None if it worked. A file,
    not the null muxer: the container rejects the stream when it writes its
    header."""
    fd, name = tempfile.mkstemp(prefix="flashvsr-audio-check.", suffix=suffix)
    os.close(fd)
    try:
        completed = _run_ffmpeg([
            "-hide_banner", "-v", "error", "-i", str(source), "-map", "0:a:0",
            "-vn", "-sn", "-dn", "-t", "1", *codec_args, "-y", name,
        ])
    finally:
        remove_file(name)
    return None if completed.returncode == 0 else _stderr_tail(completed.stderr)


def check_source_audio(source: str | Path, destination: str | Path, fallback: str) -> str | None:
    """Before a run: can the source audio go into ``destination``'s container?

    Returns None when it is copied as it is (or there is none), a note when it
    will be converted (``fallback``), and raises when it can be neither, so a
    run never fails at the final mux after hours of inference.
    """
    description = source_audio(source)
    if description is None:
        return None
    suffix = Path(destination).suffix or ".mp4"
    copy_error = _try_audio(source, suffix, ["-c:a", "copy"])
    if copy_error is None:
        return None
    audio = _audio_name(description)
    if fallback == "stop":
        raise RuntimeError(
            f"ffmpeg: {copy_error}\n"
            f"The source audio ({audio}) cannot be copied into {suffix}. Convert it with "
            "--audio-fallback (flac / alac / pcm / aac) or write another container (--output)."
        )
    name = _AUDIO_FALLBACK_NAMES[fallback]
    convert_error = _try_audio(source, suffix, _audio_codec_args(fallback, description))
    if convert_error is not None:
        raise RuntimeError(
            f"ffmpeg: {convert_error}\n"
            f"The source audio ({audio}) cannot be copied into {suffix}, nor converted to "
            f"{name}. Choose another --audio-fallback or container (--output)."
        )
    return f"the source audio ({audio}) cannot be copied into {suffix}; converting it to {name}"


def _moov_reserve(frames: int, fps: float) -> int:
    """Bytes to keep free at the start of an mp4 / mov for its index (moov).

    The index grows with the video frames and audio packets: 0.6-1.6 KB per
    second measured at 30 fps with AAC, AC-3, DTS, FLAC and Opus. What is left
    over stays as an unused ``free`` box."""
    return 65536 + 32 * frames + int(2000 * frames / fps)


def mux_source_audio(
    video_path: str | Path,
    source_path: str | Path,
    destination: str | Path,
    *,
    frames: int,
    fps: float,
    codec: str = DEFAULT_VIDEO_CODEC,
    audio_fallback: str = "stop",
    announce=None,
    ready=None,
) -> None:
    """Add the source's first audio stream to the encoded video (``frames``
    at ``fps``, all kept), copied, or converted per ``audio_fallback`` when
    the container cannot take it as it is (check_source_audio tells before
    the run); no audio: video only.

    ffmpeg writes a temporary name next to ``destination`` (``announce(path)``
    is told it) that replaces ``destination`` only once complete, so a failed
    or interrupted mux leaves no broken file under the output's name and does
    not remove an earlier output. ``ready()`` is called before that: it may
    wait for a check of the video and raise.
    """
    video_path = Path(video_path)
    source_path = Path(source_path)
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Same extension: ffmpeg picks the container from it.
    partial = destination.with_name(
        f".{destination.stem}.{secrets.token_hex(4)}.partial{destination.suffix}"
    )
    if announce is not None:
        announce(partial)

    def mux(audio_args: list[str], *, reserve: bool = True) -> subprocess.CompletedProcess:
        command = [
            "-y",
            "-i", str(video_path),
            # Audio up to the end of the video (--max-frames). Not -shortest:
            # it also cuts the video when the audio ends first, and drops the
            # last 1 (AV1) to 4 (HEVC) frames when both end together.
            "-t", f"{frames / fps:.6f}",
            "-i", str(source_path),
            "-map", "0:v:0",
            "-map", "1:a:0?",
            "-c:v", "copy",
            *audio_args,
        ]
        if destination.suffix.lower() in HVC1_CONTAINERS:
            if CODECS[codec].hevc:
                # Stream copy does not keep the codec tag; set hvc1 again here.
                command += ["-tag:v", "hvc1"]
            # The index goes first, for players that read the file from the
            # start: into space kept for it, as faststart writes the whole
            # file a second time to make room.
            command += (["-moov_size", str(_moov_reserve(frames, fps))] if reserve
                        else ["-movflags", "+faststart"])
        command.append(str(partial))
        completed = _run_ffmpeg(command)
        if reserve and completed.returncode != 0 and "reserved_moov_size" in completed.stderr:
            return mux(audio_args, reserve=False)  # it did not fit
        return completed

    try:
        completed = mux(["-c:a", "copy"])
        if completed.returncode != 0 and audio_fallback != "stop":
            description = source_audio(source_path)
            if description is not None:
                completed = mux(_audio_codec_args(audio_fallback, description))
        if completed.returncode != 0:
            raise RuntimeError(
                "Could not add the source audio with ffmpeg:\n" + _stderr_tail(completed.stderr)
            )
        if ready is not None:
            ready()
    except BaseException:
        remove_file(partial)
        raise
    try:
        os.replace(partial, destination)
    except OSError as error:
        # Kept: it holds the whole result (the output may be open elsewhere).
        raise RuntimeError(
            f"Could not replace {destination} ({error}); the finished video is {partial}"
        ) from error


def add_video_encoder_args(parser) -> None:
    """Register the output video encoding options on an argparse parser."""
    defaults = VideoEncoderConfig()

    def per_codec(key: str) -> str:
        values = ((codec, getattr(spec, key)) for codec, spec in CODECS.items())
        return ", ".join(f"{codec} {value:g}" if isinstance(value, float) else f"{codec} {value}"
                         for codec, value in values if value is not None)

    group = parser.add_argument_group("output video encoding")
    group.add_argument(
        "--video-codec", choices=VIDEO_CODECS, default=defaults.codec,
        help="encoder: CPU libx264 / libx265 / libsvtav1, GPU h264_nvenc / hevc_nvenc / "
             "av1_nvenc (RTX 40 series and newer), or lossless ffv1 (written as .mkv by "
             f"default) (default: {defaults.codec}, as in the original FlashVSR+)",
    )
    group.add_argument(
        "--video-preset", choices=NVENC_PRESETS + X26X_PRESETS + SVTAV1_PRESETS, default=None,
        help=f"encoder preset; p1-p7 for NVENC, ultrafast-placebo for x264 / x265, 0 "
             f"(slowest)-13 for libsvtav1; not for ffv1 (default: {per_codec('preset')})",
    )
    group.add_argument(
        "--video-quality", type=float, default=None,
        help=f"CQ for NVENC (0-51, av1_nvenc 0-63), CRF for x264 / x265 (0-51) and "
             f"libsvtav1 (integer 0-63); lower is higher "
             f"quality; not for ffv1 "
             f"(default: {per_codec('quality')})",
    )
    group.add_argument(
        "--video-tune",
        choices=tuple(dict.fromkeys(NVENC_TUNES + X265_TUNES + X264_TUNES + SVTAV1_TUNES)),
        default=None,
        help=f"encoder tune; hq/uhq/... for NVENC (uhq: HEVC / AV1 only), film/grain/... for "
             f"x264, grain/... for x265, vq/psnr/ssim/ms-ssim/vmaf for libsvtav1; not for "
             f"ffv1 (default: {per_codec('tune')})",
    )
    group.add_argument(
        "--video-pix-fmt", choices=PIXEL_FORMATS, default=None,
        help="output pixel format; 10-bit reduces banding, mapped to p010le for NVENC; "
             "10-bit H.264 NVENC needs an RTX 50 series GPU "
             f"(default: {per_codec('pixel_format')})",
    )
    group.add_argument(
        "--video-threads", type=int, default=None,
        help="libx265 thread pool size (pools=), libx264 threads (threads=), ffv1 threads; "
             "0 = automatic (not for libx265); libsvtav1 takes --svtav1-params lp=N instead "
             "(default: chosen by x264 / x265, ffv1 0)",
    )
    group.add_argument(
        "--x265-params", default=defaults.x265_params,
        help="libx265 parameters 'key=value:key=value' (none built in; pools= from "
             "--video-threads comes first)",
    )
    group.add_argument(
        "--x264-params", default=defaults.x264_params,
        help="libx264 parameters 'key=value:key=value' (none built in; threads= from "
             "--video-threads comes first)",
    )
    group.add_argument(
        "--svtav1-params", default=defaults.svtav1_params,
        help="extra libsvtav1 parameters 'key=value:key=value', overriding the built-in "
             f"tune and tuning ({':'.join(DEFAULT_SVTAV1_TUNING)}); needs an ffmpeg with "
             "libsvtav1 (IMAGEIO_FFMPEG_EXE)",
    )
    group.add_argument(
        "--audio-fallback", choices=AUDIO_FALLBACKS, default=defaults.audio_fallback,
        help="when the source audio cannot be copied into the output container as it is "
             "(DVD LPCM into mp4 / mkv / mov, TrueHD into mp4 / mov, FLAC / Opus into mov; "
             "checked while the model loads): stop, or convert it to flac (lossless, not "
             "into mov), alac (lossless), pcm (lossless, 16 or 24-bit) or aac "
             f"({AAC_BITRATE}) (default: {defaults.audio_fallback})",
    )
    group.add_argument(
        "--nvenc-options", default=defaults.nvenc_options,
        help="extra raw ffmpeg options for the NVENC encoders, e.g. "
             "\"-bf 3 -rc-lookahead 48\", overriding the built-in options "
             f"({_default_nvenc_summary()}; hevc_nvenc also {' '.join(HEVC_NVENC_RATE_LIMIT)}; "
             "the AQ options are left out with --video-tune lossless)",
    )


def video_encoder_from_args(args, *, preflight: bool = True) -> VideoEncoderConfig:
    encoder = VideoEncoderConfig(
        codec=args.video_codec,
        preset=args.video_preset,
        quality=args.video_quality,
        tune=args.video_tune,
        pixel_format=args.video_pix_fmt,
        threads=args.video_threads,
        x265_params=args.x265_params,
        x264_params=getattr(args, "x264_params", ""),
        svtav1_params=getattr(args, "svtav1_params", ""),
        nvenc_options=args.nvenc_options,
        audio_fallback=getattr(args, "audio_fallback", "stop"),
    )
    encoder.validate()
    if preflight:
        encoder.preflight()
    return encoder
