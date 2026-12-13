"""Lightweight input probing for the GUI (ffmpeg only, no torch).

Mirrors what run_stream reports: size, fps, pixel format, SAR, exact frame
count, plus the output size / path a job's settings will produce.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path

OUTPUT_SUFFIX = "-flashvsrp"
TILE_ALIGN = 8        # inference.tiling.TILE_ALIGN

NO_VIDEO_STREAM = "No video stream found"  # English; translated when shown

VIDEO_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".m2ts", ".mts", ".ts", ".webm", ".wmv",
    ".mpg", ".mpeg", ".vob", ".m4v", ".flv",
}

_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0  # CREATE_NO_WINDOW


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg") or "ffmpeg"


# Counting packets reads the whole file (slow over a network); only a hung
# read should run into this.
COUNT_TIMEOUT = 1800.0
_running: set[subprocess.Popen] = set()
_lock = threading.Lock()
_closing = False


def _run(command: list[str], timeout: float) -> subprocess.CompletedProcess:
    with _lock:
        if _closing:
            raise subprocess.SubprocessError("closing")
        process = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", creationflags=_NO_WINDOW,
        )
        _running.add(process)
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise
    finally:
        with _lock:
            _running.discard(process)
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def cancel_all() -> None:
    """The window closes: end the running probes, which the process would
    otherwise wait for, and start no more."""
    global _closing
    with _lock:
        _closing = True
        for process in _running:
            process.kill()


def count_frames(path: str) -> int | None:
    """ffprobe's container count, else a packet count (no decoding)."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            done = _run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=nb_frames", "-of", "csv=p=0", path], timeout=30)
            value = done.stdout.strip().split(",")[0]
            if value.isdigit() and int(value) > 0:
                return int(value)
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        done = _run([ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", path,
                     "-map", "0:v:0", "-c", "copy", "-f", "null", "-"], timeout=COUNT_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    counts = re.findall(r"frame=\s*(\d+)", done.stderr)
    return int(counts[-1]) if done.returncode == 0 and counts and int(counts[-1]) > 0 else None


def probe(path: str) -> dict:
    """Input properties as a plain dict (``error`` set when unreadable)."""
    try:
        done = _run([ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", path], timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        return {"error": str(error)}
    line = next((l for l in done.stderr.splitlines() if " Video: " in l), None)
    if line is None:
        return {"error": NO_VIDEO_STREAM}
    # Mirrors inference.preprocessing.input.probe_video: the details may hold
    # one level of nested parentheses ("top coded first (swapped)").
    match = re.search(
        r",\s*([a-z0-9_]+)(?:\(((?:[^()]|\([^()]*\))*)\))?,\s*(\d+)x(\d+)", line
    )
    if match is None:
        return {"error": line.strip()}
    pixel_format, details = match.group(1), match.group(2) or ""
    info: dict = {
        "width": int(match.group(3)), "height": int(match.group(4)),
        "pixel_format": pixel_format,
        "codec": (re.search(r"Video: (\w+)", line) or [None, "?"])[1],
    }
    tokens = [t.strip() for t in details.split(",") if t.strip()]
    info["range"] = next((t for t in tokens if t in ("tv", "pc")),
                         "pc" if pixel_format.startswith("yuvj") else "tv")
    info["matrix"] = next((t.split("/")[0] for t in tokens if t.split("/")[0].startswith(
        ("bt709", "bt470", "smpte170", "bt2020", "smpte240"))), None)
    info["interlaced"] = next((t for t in tokens if "first" in t), None)
    sar = re.search(r"\[SAR (\d+):(\d+) DAR", line)
    info["sar"] = (int(sar.group(1)) / int(sar.group(2))
                   if sar and int(sar.group(1)) > 0 and int(sar.group(2)) > 0 else 1.0)
    fps = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
    info["fps"] = float(fps.group(1)) if fps else None
    depth = re.search(r"p(9|10|12|14|16)(?:le|be)?$", pixel_format)
    info["bit_depth"] = int(depth.group(1)) if depth else 8
    duration = re.search(r"Duration: (\d+):(\d+):([\d.]+)", done.stderr)
    if duration:
        h, m, s = duration.groups()
        info["duration"] = int(h) * 3600 + int(m) * 60 + float(s)
    info["frames"] = count_frames(path)
    return info


def output_size(info: dict, values: dict) -> tuple[int, int] | None:
    """(width, height) run_stream will produce (see resolve_output_size)."""
    height, width = values.get("height"), values.get("width")
    if height and width:
        return width, height
    if not (height or width) or "width" not in info:
        return None
    aspect = info["width"] * info.get("sar", 1.0) / info["height"]
    multiple = TILE_ALIGN  # untiled sizes off the 128 grid are processed larger, then downscaled

    def snap(value: float) -> int:
        return max(multiple, int(round(value / multiple)) * multiple)

    return (snap(height * aspect), height) if width is None else (width, snap(width / aspect))


def output_path(input_path: str, values: dict) -> Path:
    """Output file run_stream will write (see resolve_output_path)."""
    source = Path(input_path)
    if values.get("output"):
        return Path(values["output"])
    folder = Path(values["output_dir"]) if values.get("output_dir") else source.parent
    from gui.options import CODECS

    codec = values.get("video_codec") or "hevc_nvenc"
    extension = CODECS.get(codec, CODECS["hevc_nvenc"])["extension"]
    name = values.get("output_name") or f"{source.stem}{OUTPUT_SUFFIX}{extension}"
    if not Path(name).suffix:
        name += extension
    return folder / name


def expand_inputs(paths: list[str]) -> list[str]:
    """Files as given; folders contribute their video files (non-recursive)."""
    result = []
    for value in paths:
        path = Path(value)
        if path.is_dir():
            result += sorted(str(p) for p in path.iterdir()
                             if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
        elif path.is_file():
            result.append(str(path))
    return result
