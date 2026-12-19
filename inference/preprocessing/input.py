# Modified from the original FlashVSR+ (2026): ffmpeg decoding with color matrix / range / SAR
#   handling, 16-bit input, prefetching, frame count, pinned staging for LQ uploads, one probe
#   per path.
from __future__ import annotations

import atexit
import functools
import queue
import re
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from inference.request import InferenceRequest
from inference.streaming.host_memory import HostBufferPool


def _resize_tensor_video(
    value: torch.Tensor, height: int, width: int, crop_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Center-crop and resize a [B,C,F,H,W] tensor in its existing range.

    The crop has the aspect ratio of ``crop_size`` (height, width), by
    default the target's.
    """
    if height <= 0 or width <= 0:
        raise ValueError("target height and width must be positive")
    source_height, source_width = value.shape[-2:]
    if (source_height, source_width) == (height, width) and crop_size is None:
        return value
    crop_h, crop_w = crop_size or (height, width)
    source_aspect = source_height / source_width
    target_aspect = crop_h / crop_w
    if source_aspect < target_aspect:
        crop_width = max(1, int(source_height / crop_h * crop_w))
        left = max(0, (source_width - crop_width) // 2)
        value = value[..., :, left:left + crop_width]
    else:
        crop_height = max(1, int(source_width / crop_w * crop_h))
        top = max(0, (source_height - crop_height) // 2)
        value = value[..., top:top + crop_height, :]
    batch, channels, frames = value.shape[:3]
    flat = value.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, *value.shape[-2:])
    flat = F.interpolate(flat, size=(height, width), mode="bilinear", align_corners=False)
    return flat.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4)


def lq_to(value: torch.Tensor, *, device, dtype: torch.dtype) -> torch.Tensor:
    """Move an LQ window to ``device``/``dtype`` in the model's [-1, 1] range.

    uint8 windows (the compact form kept by tiled streaming) are normalized
    on the target device. The divisor is a one-element device tensor: CUDA
    turns division by a Python scalar into multiplication by its reciprocal,
    which rounds differently from the CPU loader; tensor division is IEEE
    exact, so the result is bit-identical to loading floats up front.
    """
    to_device = getattr(value, "to_device", None)
    if to_device is not None:
        # A LazyWindow over source frames: resized and normalized on the GPU.
        resized = to_device(device, dtype)
        if resized is not None:
            return resized
    value = _upload(value, device)
    if value.dtype == torch.uint8:
        value = value.to(device=device).float()
        divisor = _LQ_DIVISORS.get(value.device)
        if divisor is None:
            divisor = _LQ_DIVISORS[value.device] = torch.full(
                (1,), 127.5, dtype=torch.float32, device=value.device
            )
        return value.div_(divisor).sub_(1.0).to(dtype)
    return value.to(device=device, dtype=dtype)


_LQ_DIVISORS: dict = {}


class _PinnedStaging:
    """Reused page-locked buffer for host-to-device LQ uploads.

    The LQ windows are strided crops (tile, sub-tile, frame range) of a
    pageable host video. ``Tensor.to("cuda")`` on those first gathers them
    into a temporary pageable tensor and then copies synchronously at
    pageable speed (about 2.7 GB/s for a 3840x768 crop). Gathering into a
    reused pinned buffer and copying from there is several times faster.
    The bytes are unchanged, so results are bit-identical. The buffer comes
    from a HostBufferPool (exact size, freed when it grows) rather than the
    caching host allocator, which rounds up to powers of two and keeps
    outgrown blocks.

    Two buffers alternate and the copies run on their own stream, so the
    wait before reusing a buffer covers only its copy. An event on the
    compute stream made the CPU wait until all queued GPU work had finished,
    leaving the GPU idle while the next window was gathered.
    """

    def __init__(self):
        self.pool = HostBufferPool()
        self.buffers: list[torch.Tensor | None] = [None, None]
        self.copied: list[torch.cuda.Event | None] = [None, None]
        self.slot = 0
        self.stream: torch.cuda.Stream | None = None

    def upload(self, value: torch.Tensor, device: torch.device) -> torch.Tensor:
        nbytes = value.numel() * value.element_size()
        slot = self.slot = 1 - self.slot
        if self.copied[slot] is not None:
            # This buffer's previous upload must finish before it is rewritten.
            self.copied[slot].synchronize()
        buffer = self.buffers[slot]
        if buffer is None or buffer.numel() < nbytes:
            self.buffers[slot] = None
            buffer = self.buffers[slot] = self.pool.get(
                ("lq_upload", slot), torch.empty(nbytes, dtype=torch.uint8, device="meta"),
                retire_after=self.copied[slot],
            )
        staging = buffer[:nbytes].view(value.dtype).view(value.shape)
        fill_from(staging, value)
        if self.stream is None:
            self.stream = torch.cuda.Stream(device)
        current = torch.cuda.current_stream(device)
        # Allocated on the compute stream: PyTorch keeps one cache per stream,
        # and the copy stream's own cache held 0.76 GiB (4K full frame) that
        # the computation could never reuse. The block may have been freed by
        # compute work still queued, so the copy waits for the compute stream
        # to get here first (the CPU is at most two uploads ahead anyway).
        result = torch.empty(value.shape, dtype=value.dtype, device=device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            result.copy_(staging, non_blocking=True)
            copied = self.copied[slot] = torch.cuda.Event()
            copied.record(self.stream)
        current.wait_event(copied)
        return result


_STAGING: dict = {}


def fill_from(out: torch.Tensor, value) -> torch.Tensor:
    """``out.copy_(value)``, gathering a LazyWindow straight into ``out``."""
    if isinstance(value, torch.Tensor):
        return out.copy_(value)
    return value.copy_into(out)


def _upload(value: torch.Tensor, device) -> torch.Tensor:
    """Copy a host tensor to a CUDA ``device`` through pinned staging."""
    device = torch.device(device)
    if (
        value.device.type != "cpu"
        or device.type != "cuda"
        or not value.numel()
        or value.is_pinned()
    ):
        return value if isinstance(value, torch.Tensor) else value.materialize()
    if device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    staging = _STAGING.get(device)
    if staging is None:
        staging = _STAGING[device] = _PinnedStaging()
    with torch.cuda.device(device):
        return staging.upload(value, device)


_RESIZE_POOL: ThreadPoolExecutor | None = None


def _resize_pool() -> ThreadPoolExecutor:
    # PIL releases the GIL while resampling, so frames resize in parallel.
    global _RESIZE_POOL
    if _RESIZE_POOL is None:
        _RESIZE_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="lq-resize")
    return _RESIZE_POOL


# ffmpeg colorspace names -> swscale in_color_matrix values.
_COLOR_MATRICES = {
    "bt709": "bt709",
    "smpte170m": "bt601", "bt470bg": "bt601", "bt601": "bt601",
    "bt2020nc": "bt2020", "bt2020c": "bt2020",
    "smpte240m": "smpte240m", "fcc": "fcc",
}


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float | None
    color_matrix: str  # swscale name, e.g. "bt709" / "bt601"
    color_range: str   # "tv" (limited) or "pc" (full)
    pixel_aspect: float  # sample aspect ratio (SAR), 1.0 for square pixels
    matrix_tagged: bool
    # Field order reported by the container/codec ("top first", ...), or None.
    field_order: str | None = None
    pixel_format: str = ""
    duration: float | None = None  # container duration in seconds, if reported

    @property
    def estimated_frames(self) -> int | None:
        """Frame count estimated from duration x fps (None when unknown)."""
        if not self.duration or not self.fps:
            return None
        return max(1, int(round(self.duration * self.fps)))

    @property
    def bit_depth(self) -> int:
        """Bits per component of the source pixel format (8 when unknown)."""
        match = re.search(r"p(9|10|12|14|16)(?:le|be)?$", self.pixel_format)
        return int(match.group(1)) if match else (16 if "64" in self.pixel_format or "48" in self.pixel_format else 8)


@functools.lru_cache(maxsize=16)
def probe_video(path) -> VideoProbe:
    """Read size, frame rate, YUV matrix/range and SAR of the first video stream.

    Untagged streams use the usual convention: BT.709 for HD (height >= 720),
    BT.601 for SD (DVD); limited range unless the pixel format is yuvj*.

    Remembered per path for the process (a run probes its input for the output
    size, the report and the reader, 0.15 s each); errors are not remembered.
    """
    completed = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-i", str(path)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, errors="replace",
    )
    line = next((l for l in completed.stderr.splitlines() if " Video: " in l), None)
    if line is None:
        raise ValueError(f"Could not open input video: {path}")
    # The details may hold one level of nested parentheses, e.g.
    # "yuv420p10le(tv, bt709, top coded first (swapped))".
    match = re.search(
        r",\s*([a-z0-9_]+)(?:\(((?:[^()]|\([^()]*\))*)\))?,\s*(\d+)x(\d+)", line
    )
    if match is None:
        raise ValueError(f"Could not parse the video stream of {path}: {line.strip()}")
    pixel_format, details, width, height = match.group(1), match.group(2) or "", int(match.group(3)), int(match.group(4))
    tokens = [t.strip() for t in details.split(",") if t.strip()]
    color_range = "pc" if pixel_format.startswith("yuvj") else "tv"
    matrix = None
    for token in tokens:
        if token in ("tv", "pc"):
            color_range = token
            continue
        name = token.split("/")[0]
        if name in _COLOR_MATRICES and matrix is None:
            matrix = _COLOR_MATRICES[name]
    field_order = next(
        (t for t in tokens if t in ("top first", "bottom first", "top coded first (swapped)",
                                    "bottom coded first (swapped)")),
        None,
    )
    tagged = matrix is not None
    if matrix is None:
        matrix = "bt709" if height >= 720 else "bt601"
    sar = re.search(r"\[SAR (\d+):(\d+) DAR", line)
    pixel_aspect = 1.0
    if sar and int(sar.group(1)) > 0 and int(sar.group(2)) > 0:
        pixel_aspect = int(sar.group(1)) / int(sar.group(2))
    fps_match = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
    fps = float(fps_match.group(1)) if fps_match else None
    duration_match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", completed.stderr)
    duration = None
    if duration_match:
        hours, minutes, seconds = duration_match.groups()
        duration = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    return VideoProbe(
        width, height, fps, matrix, color_range, pixel_aspect, tagged, field_order,
        pixel_format, duration,
    )


class FrameCounter:
    """Counts the frames of the first video stream on a background thread.

    ``count`` is None until the exact number is known (it stays None when
    counting fails). ffprobe's container count comes first: instant for mp4 /
    mov, when ffprobe is on PATH. mkv has none, so its packets are counted with
    a stream copy to a null muxer. That decodes nothing but reads the whole
    file, about a minute for 10 GB on a hard disk, so nothing waits for it.
    """

    def __init__(self, path):
        self.path = str(Path(path).expanduser())
        self.count: int | None = None
        self._process: subprocess.Popen | None = None
        self._closed = False
        self._lock = threading.Lock()
        # The run may end first (an error, a cancel, --max-frames); ffmpeg
        # would go on reading the file after this process.
        atexit.register(self.close)
        threading.Thread(target=self._run, name="frame-count", daemon=True).start()

    def close(self) -> None:
        """Stop counting."""
        with self._lock:
            self._closed = True
            if self._process is not None:
                self._process.kill()

    def _run(self) -> None:
        self.count = self._container_count() or self._packet_count()

    def _container_count(self) -> int | None:
        ffprobe = shutil.which("ffprobe")
        if not ffprobe:
            return None
        out, _ = self._output(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames", "-of", "csv=p=0", self.path],
            timeout=30,
        )
        value = out.strip().split(",")[0]
        return int(value) if value.isdigit() else None

    def _packet_count(self) -> int | None:
        _, err = self._output(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", self.path,
             "-map", "0:v:0", "-c", "copy", "-f", "null", "-"],
        )
        counts = re.findall(r"frame=\s*(\d+)", err)
        return int(counts[-1]) or None if counts else None

    def _output(self, command: list[str], timeout: float | None = None) -> tuple[str, str]:
        """(stdout, stderr) of a command; empty when it fails or is stopped."""
        with self._lock:
            if self._closed:
                return "", ""
            try:
                process = self._process = subprocess.Popen(
                    command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE, text=True, errors="replace",
                )
            except OSError:
                return "", ""
        try:
            out, err = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            return "", ""
        return (out, err) if process.returncode == 0 else ("", "")


_ZSCALE_MATRICES = {
    "bt709": "709", "bt601": "170m", "bt2020": "2020_ncl", "smpte240m": "240m", "fcc": "fcc",
}


def _zscale_filter(probe: VideoProbe, depth: int = 16) -> str:
    """YUV -> planar RGB (8 or 16 bit) with zimg.

    zimg honours the chroma siting tag and converts exactly (swscale's 16-bit
    RGB maps limited-range white to 65283 instead of 65535). Only the matrix
    and range are converted: transfer and primaries are declared equal on
    both sides so no gamut/gamma conversion happens. 8-bit output is rounded
    (no dither), so identical frames always decode identically.
    """
    planar = "gbrp16le" if depth == 16 else "gbrp"
    if probe.pixel_format.startswith(("rgb", "bgr", "gbr")):
        return f"format={planar}"
    matrix = _ZSCALE_MATRICES.get(probe.color_matrix, "709")
    rangein = "full" if probe.color_range == "pc" else "limited"
    return (
        f"zscale=matrixin={matrix}:rangein={rangein}:transferin=709:primariesin=709"
        f":matrix={matrix}:range=full:transfer=709:primaries=709:filter=bicubic:dither=none"
        f",format={planar}"
    )


def iter_rgb_frames(path, probe: VideoProbe, max_frames: int | None = None, depth: int = 8):
    """Yield ``[H,W,3]`` RGB frames decoded by ffmpeg.

    ``depth`` 8 yields uint8 (rgb24); 16 yields uint16 (rgb48), which keeps
    the extra precision of 10/12-bit sources.

    The YUV->RGB conversion uses the stream's own matrix and range (OpenCV
    always assumed BT.601, shifting the colors of HD sources), and every
    decoded frame is passed through unchanged (no frame-rate conversion).
    """
    # zimg for both depths: swscale ignores the chroma siting tag (half a
    # pixel off at color edges for the usual "left" 4:2:0) and its 16-bit
    # RGB is slightly dark (see _zscale_filter).
    scale = _zscale_filter(probe, depth)
    frames = imageio_ffmpeg.read_frames(
        str(path), pix_fmt="rgb48le" if depth == 16 else "rgb24", bpp=6 if depth == 16 else 3,
        output_params=["-vf", scale, "-fps_mode", "passthrough", "-an", "-sn", "-dn"],
    )
    try:
        meta = next(frames)
        width, height = meta["size"]
        count = 0
        for data in frames:
            if max_frames is not None and count >= max_frames:
                break
            dtype = np.dtype("<u2") if depth == 16 else np.uint8
            yield np.frombuffer(data, dtype=dtype).reshape(height, width, 3)
            count += 1
    finally:
        frames.close()


def _crop_box(source_width, source_height, target_width, target_height, pixel_aspect):
    """Center-crop box ``(left, top, right, bottom)`` in source pixels, or None.

    The crop is chosen in display space: ``pixel_aspect`` (SAR) makes
    anamorphic sources such as 16:9 DVDs fill a 16:9 target.
    """
    display_width = source_width * pixel_aspect
    source_aspect = source_height / display_width
    target_aspect = target_height / target_width
    if source_aspect < target_aspect:
        crop_width = min(
            source_width,
            int(round(source_height / target_height * target_width / pixel_aspect)),
        )
        left = (source_width - crop_width) // 2
        return (left, 0, left + crop_width, source_height)
    if source_aspect > target_aspect:
        crop_height = min(source_height, int(round(display_width / target_width * target_height)))
        top = (source_height - crop_height) // 2
        return (0, top, source_width, top + crop_height)
    return None


def pil_center_crop_resize(
    frames: np.ndarray,
    target_height: int,
    target_width: int,
    *,
    resample: Image.Resampling = Image.Resampling.BILINEAR,
    pixel_aspect: float = 1.0,
    crop_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """Center crop to the requested aspect ratio and resize with PIL.

    This mirrors the geometry used by the original full-video inference path;
    all spatial image operations are deliberately performed by PIL. The crop
    is chosen in display space (see :func:`_crop_box`) and has the aspect
    ratio of ``crop_size`` (height, width), by default the target's.
    """
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected [F,H,W,3] RGB frames, got {frames.shape}")
    if target_height <= 0 or target_width <= 0:
        raise ValueError("target height and width must be positive")
    crop_height, crop_width = crop_size or (target_height, target_width)

    def resize(frame: np.ndarray) -> np.ndarray:
        image = Image.fromarray(frame, mode="RGB")
        source_width, source_height = image.size
        if crop_size is None and (source_width, source_height) == (target_width, target_height):
            return np.asarray(image)
        box = _crop_box(source_width, source_height, crop_width, crop_height, pixel_aspect)
        if box is not None:
            image = image.crop(box)
        image = image.resize((target_width, target_height), resample=resample)
        return np.asarray(image)

    if len(frames) > 1:
        output = list(_resize_pool().map(resize, frames))
    else:
        output = [resize(frame) for frame in frames]
    return np.ascontiguousarray(np.stack(output))


def high_depth_to_planes(
    frames: list,
    target_height: int | None,
    target_width: int | None,
    *,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
    pixel_aspect: float = 1.0,
    dtype=np.float16,
    crop_size: tuple[int, int] | None = None,
) -> np.ndarray:
    """uint16 ``[H,W,3]`` frames -> ``[3,F,H,W]`` array in [-1, 1].

    PIL has no 16-bit RGB mode, so each channel is resized as a float32 ("F")
    image with the same filter and crop as :func:`pil_center_crop_resize`,
    then normalized and written straight into the channel-first output (no
    intermediate stack or transpose copy). Values are clipped to [-1, 1] like
    the 8-bit path, whose uint8 output clips the filter overshoot.
    """
    count = len(frames)
    source_height, source_width = frames[0].shape[:2]
    if target_height is None:
        target_height, target_width = source_height, source_width
    if target_height <= 0 or target_width <= 0:
        raise ValueError("target height and width must be positive")
    same_size = crop_size is None and (
        (source_width, source_height) == (target_width, target_height)
    )
    crop_height, crop_width = crop_size or (target_height, target_width)
    box = None if same_size else _crop_box(
        source_width, source_height, crop_width, crop_height, pixel_aspect
    )
    out = np.empty((3, count, target_height, target_width), dtype=dtype)
    scale = np.float32(2.0 / 65535.0)
    one = np.float32(1.0)

    def work(index: int) -> None:
        frame = frames[index]
        for channel in range(3):
            plane = frame[..., channel].astype(np.float32)
            if not same_size:
                image = Image.fromarray(plane, mode="F")
                if box is not None:
                    image = image.crop(box)
                plane = np.array(image.resize((target_width, target_height), resample=resample))
            np.multiply(plane, scale, out=plane)
            np.subtract(plane, one, out=plane)
            np.clip(plane, -one, one, out=plane)
            out[channel, index] = plane

    if count > 1:
        list(_resize_pool().map(work, range(count)))
    else:
        work(0)
    return out


def load_lq_video(
    request: InferenceRequest,
    *,
    stream: bool = False,
) -> tuple[torch.Tensor, float]:
    request.validate()
    if request.lq_video is not None:
        value = request.lq_video
        if value.shape[1] != 3 and value.shape[2] == 3:
            value = value.permute(0, 2, 1, 3, 4)
        if value.shape[1] != 3:
            raise ValueError("lq_video channel dimension must be 3")
        if request.height is not None:
            value = _resize_tensor_video(
                value.float(), request.height, request.width, request.crop_size
            )
        if request.max_frames is not None:
            value = value[:, :, : request.max_frames]
        return value.float(), float(request.fps or 24)

    path = Path(request.input_path).expanduser()
    probe = probe_video(path)
    # The same rate as the other paths (OpenCV, as in the original): the
    # ffmpeg banner rounds it (23.98 for 24000/1001, which the encoder would
    # write as 1199/50 and the video would drift from its audio).
    fps = get_lq_video_fps(request, probe)
    frames = list(iter_rgb_frames(path, probe, request.max_frames, request.input_depth))
    if not frames:
        raise ValueError(f"No frames decoded from: {request.input_path}")
    if request.input_depth == 16:
        tensor = _frames_to_tensor(frames, request, stream=stream, pixel_aspect=probe.pixel_aspect)
        return tensor, fps
    array = np.stack(frames)
    if request.height is not None or request.width is not None:
        if request.height is None or request.width is None:
            raise ValueError("height and width must be provided together")
        array = pil_center_crop_resize(
            array,
            request.height,
            request.width,
            resample=(Image.Resampling.BICUBIC if stream else Image.Resampling.BILINEAR),
            pixel_aspect=probe.pixel_aspect,
            crop_size=request.crop_size,
        )
    tensor = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2).float()
    tensor = tensor.div(127.5).sub(1.0).permute(1, 0, 2, 3).unsqueeze(0)
    return tensor, fps


def get_lq_video_fps(request: InferenceRequest, probe: VideoProbe | None = None) -> float:
    """The input frame rate: ``request.fps``, else OpenCV's (exact, e.g.
    23.976023 for 24000/1001), else the ffmpeg banner's (rounded), else 24
    with a warning."""
    request.validate()
    if request.lq_video is not None:
        return float(request.fps or 24)
    if request.fps:
        return float(request.fps)
    path = Path(request.input_path).expanduser()
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Could not open input video: {request.input_path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
    finally:
        capture.release()
    if fps and fps > 0:
        return float(fps)
    if probe is None:
        probe = probe_video(path)
    if probe.fps:
        return float(probe.fps)
    print(
        f"[input] could not read the frame rate of {path.name}; writing the output at 24 fps",
        file=sys.stderr, flush=True,
    )
    return 24.0


def iter_lq_video(
    request: InferenceRequest, *, chunk_frames: int, stream: bool = True,
    first_chunk_frames: int | None = None,
    as_uint8: bool = False,
    resize_device=None,
):
    """Yield bounded ``[1,3,F,H,W]`` CPU windows from a video file.

    Windows are independent ownership units: callers may release each tensor
    before requesting the next one. The final short window is yielded as-is;
    temporal padding remains the runner's responsibility.
    ``first_chunk_frames`` allows the unique first frame plus one full
    look-ahead region to be read before the first decode segment.
    ``as_uint8`` yields decoded file frames compactly (4x less RAM than
    float32): uint8, or float16 in [-1, 1] with ``request.input_depth`` 16.
    Convert them with :func:`lq_to`. Tensor inputs are always yielded as float.
    With a CUDA ``resize_device`` (and ``stream`` and ``as_uint8``), frames
    that need no shrinking are yielded as decoded, in a
    ``gpu_resize.SourceFrames`` standing for the same window, for
    TemporalVideoStream: :func:`lq_to` then resizes them on the GPU.
    """
    request.validate()
    if chunk_frames <= 0:
        raise ValueError("chunk_frames must be positive")
    if first_chunk_frames is not None and first_chunk_frames <= 0:
        raise ValueError("first_chunk_frames must be positive")
    window_size = first_chunk_frames or chunk_frames
    if request.lq_video is not None:
        value = request.lq_video
        if value.shape[1] != 3 and value.shape[2] == 3:
            value = value.permute(0, 2, 1, 3, 4)
        if value.shape[1] != 3:
            raise ValueError("lq_video channel dimension must be 3")
        value = value[:, :, :request.max_frames] if request.max_frames else value
        if not value.shape[2]:
            raise ValueError("No frames in lq_video")
        start = 0
        while start < value.shape[2]:
            clip = value[:, :, start:start + window_size].float()
            if request.height is not None:
                clip = _resize_tensor_video(
                    clip, request.height, request.width, request.crop_size
                )
            yield clip
            start += window_size
            window_size = chunk_frames
        return
    path = Path(request.input_path).expanduser()
    probe = probe_video(path)
    aspect = probe.pixel_aspect
    frames = iter_rgb_frames(path, probe, request.max_frames, request.input_depth)
    count = 0
    batch = []
    to_gpu = None

    def window(batch):
        if to_gpu is not None:
            return to_gpu(batch)
        return _frames_to_tensor(
            batch, request, stream=stream, as_uint8=as_uint8, pixel_aspect=aspect
        )

    try:
        for frame in frames:
            if not count and resize_device is not None and stream and as_uint8:
                to_gpu = _source_windows(frame, request, aspect, torch.device(resize_device))
            count += 1
            batch.append(frame)
            if len(batch) == window_size:
                value = window(batch)
                batch.clear()
                yield value
                del value
                window_size = chunk_frames
        if batch:
            yield window(batch)
        if not count:
            raise ValueError(f"No frames decoded from: {request.input_path}")
    finally:
        frames.close()


def _source_windows(frame, request, pixel_aspect: float, device: torch.device):
    """A function turning decoded frames like ``frame`` into SourceFrames, or
    None when they must be resized on the CPU (no output size, shrinking)."""
    if device.type != "cuda" or request.height is None or request.width is None:
        return None
    if torch.cuda.get_device_capability(device) < (8, 0):
        return None
    height, width = frame.shape[:2]
    target = (request.height, request.width)
    box = None
    if request.crop_size is not None or (height, width) != target:
        crop_height, crop_width = request.crop_size or target
        box = _crop_box(width, height, crop_width, crop_height, pixel_aspect)
    left, top, right, bottom = box or (0, 0, width, height)
    source = (bottom - top, right - left)
    if source[0] > target[0] or source[1] > target[1]:
        return None
    from .gpu_resize import FrameResize, SourceFrames

    def on_cpu(frames) -> torch.Tensor:
        # The crop is done; crop_size = the source size makes these keep it all.
        if frames[0].dtype != np.uint8:
            planes = high_depth_to_planes(frames, *target, crop_size=source)
            return torch.from_numpy(planes).unsqueeze(0)
        array = pil_center_crop_resize(
            np.stack(frames), *target, resample=Image.Resampling.BICUBIC, crop_size=source,
        )
        return torch.from_numpy(np.ascontiguousarray(array.transpose(3, 0, 1, 2))).unsqueeze(0)

    resize = FrameResize(source, target, frame.dtype != np.uint8, on_cpu)
    return lambda frames: SourceFrames(
        [value[top:bottom, left:right] for value in frames], resize
    )


def _frames_to_tensor(frames, request, *, stream, as_uint8=False, pixel_aspect=1.0):
    if request.height is not None and request.width is None:
        raise ValueError("height and width must be provided together")
    resample = Image.Resampling.BICUBIC if stream else Image.Resampling.BILINEAR
    if frames[0].dtype != np.uint8:
        # 16-bit input: float16 in [-1, 1] keeps ~11 significant bits, more
        # than the BF16 model input. numpy-owned for the same reason as below.
        planes = high_depth_to_planes(
            frames, request.height, request.width, resample=resample,
            pixel_aspect=pixel_aspect, dtype=np.float16 if as_uint8 else np.float32,
            crop_size=request.crop_size,
        )
        return torch.from_numpy(planes).unsqueeze(0)
    array = np.stack(frames)
    if request.height is not None:
        array = pil_center_crop_resize(
            array, request.height, request.width, resample=resample, pixel_aspect=pixel_aspect,
            crop_size=request.crop_size,
        )
    if as_uint8:
        # Transpose with numpy so the tensor wraps numpy-owned memory: these
        # windows are produced on the prefetch thread and freed on the main
        # thread, and torch-allocated CPU blocks freed across threads were
        # never returned to the OS on Windows (RSS grew every chunk).
        return torch.from_numpy(np.ascontiguousarray(array.transpose(3, 0, 1, 2))).unsqueeze(0)
    return torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0).permute(1, 0, 2, 3).unsqueeze(0)


class PrefetchIterator:
    """Run an iterator in a background thread, ``depth`` items ahead.

    Input decoding and resizing then overlap GPU work. Exceptions are
    re-raised in the consumer; ``close()`` stops the producer and closes the
    wrapped generator on its own thread.
    """

    _DONE = object()

    def __init__(self, iterable, depth: int = 1):
        self._queue: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self._stop = threading.Event()
        self._source = iter(iterable)
        self._thread = threading.Thread(target=self._produce, name="lq-prefetch", daemon=True)
        self._thread.start()

    def _put(self, item) -> bool:
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _produce(self) -> None:
        try:
            for item in self._source:
                if not self._put((True, item)):
                    break
            else:
                self._put((True, self._DONE))
        except BaseException as error:  # propagate to the consumer
            self._put((False, error))
        finally:
            close = getattr(self._source, "close", None)
            if close is not None:
                close()

    def __iter__(self):
        return self

    def __next__(self):
        if self._stop.is_set():
            raise StopIteration
        ok, item = self._queue.get()
        if not ok:
            self._stop.set()
            raise item
        if item is self._DONE:
            self._stop.set()
            raise StopIteration
        return item

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._thread.join()
