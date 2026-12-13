"""Jobs, presets and the job-list model, with JSON persistence in gui/state."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from gui.i18n import tr
from gui.options import (
    default_values, diff_from_defaults, preset_keys, sanitize, saved_value_problems,
)

# FLASHVSR_GUI_STATE overrides the folder (e.g. to test without touching the real queue).
STATE_DIR = Path(os.environ.get("FLASHVSR_GUI_STATE") or Path(__file__).resolve().parent / "state")

WAITING, RUNNING, DONE, FAILED, CANCELED = "waiting", "running", "done", "failed", "canceled"
STATUS_LABELS = {  # English; translated when shown
    WAITING: "Waiting", RUNNING: "Running", DONE: "Done", FAILED: "Failed", CANCELED: "Canceled",
}
# The dot before each file name in the job list.
STATUS_COLORS = {
    WAITING: "#9e9e9e", RUNNING: "#1565c0", DONE: "#2e7d32", FAILED: "#c62828",
    CANCELED: "#8d6e63",
}


def format_size(size: int | None) -> str:
    if not size:
        return ""
    return f"{size / 1024**3:.2f} GB" if size >= 1024**3 else f"{size / 1024**2:.1f} MB"


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    return f"{hours:d}:{rest // 60:02d}:{rest % 60:02d}"


@dataclass
class Job:
    input: str
    values: dict
    preset: str = ""          # processing preset
    encode_preset: str = ""   # encoding preset
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = WAITING
    produced: int = 0
    total: int | None = None
    started: float | None = None   # epoch seconds
    finished: float | None = None
    # Wall-clock seconds of the reported chunks: the inference time so far,
    # without model loading.
    chunk_seconds: float = 0.0
    result: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    log: list = field(default_factory=list)

    @property
    def name(self) -> str:
        return Path(self.input).name

    @property
    def editable(self) -> bool:
        return self.status not in (RUNNING, DONE)

    def elapsed(self) -> float | None:
        if self.started is None:
            return None
        return (self.finished or time.time()) - self.started

    def fps(self) -> float | None:
        """Output frames per inference second: the final value once done
        (as run_stream reports it), else the average over the chunks so far."""
        if self.status == DONE and self.result.get("fps"):
            return self.result["fps"]
        if self.status == RUNNING and self.produced and self.chunk_seconds > 0:
            return self.produced / self.chunk_seconds
        return None

    def eta(self) -> float | None:
        fps = self.fps()
        if self.status != RUNNING or not fps or not self.total:
            return None
        return max(0, self.total - self.produced) / fps

    def time_left_text(self) -> str:
        """'0:36:47 left (until 16:42)' while the time left is known, else ''."""
        eta = self.eta()
        if eta is None:
            return ""
        until = time.strftime("%H:%M", time.localtime(time.time() + eta))
        return tr("{time} left (until {clock})").format(time=format_clock(eta), clock=until)

    def add_log(self, line: str) -> None:
        self.log.append(line)  # kept in full, across runs

    def reset(self) -> None:
        self.status, self.produced, self.started, self.finished = WAITING, 0, None, None
        self.chunk_seconds = 0.0
        self.result = {}

    def to_json(self) -> dict:
        data = asdict(self)
        data["values"] = diff_from_defaults(self.values)
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Job":
        values = default_values()
        values.update(data.get("values", {}))  # checked by saved_value_problems
        job = cls(input=data["input"], values=sanitize(values))
        for key in ("preset", "encode_preset", "id", "status", "produced", "total", "started", "finished",
                    "chunk_seconds", "result", "info", "log"):
            if key in data:
                setattr(job, key, data[key])
        if job.status == RUNNING:  # the app was closed mid-run
            job.status = CANCELED
        return job


# ---------------------------------------------------------------------------
# State files written by another version are not converted: a file with
# anything this version cannot use is renamed aside and left out, and the
# window reports it at start-up (LOAD_PROBLEMS) so the user can start over.
# ---------------------------------------------------------------------------

LOAD_PROBLEMS: list[str] = []


def _set_aside(path: Path, problems: list[str]) -> None:
    target = path.with_name(f"{path.stem}.incompatible-{time.strftime('%Y%m%d-%H%M%S')}{path.suffix}")
    path.replace(target)
    more = len(problems) - 8
    shown = problems[:8] + ([tr("{count} more").format(count=more)] if more > 0 else [])
    LOAD_PROBLEMS.append(f"{path.name} → {target.name}\n" + "\n".join(f"  - {p}" for p in shown))


def _saved_values(values: dict, defaults: dict | None, keys=None) -> dict:
    """Values stored as differences from ``defaults``, those of the version
    that saved them, as differences from today's: an option left at a default
    that has changed since keeps the value it had."""
    today = default_values()
    changed = {key: value for key, value in (defaults or {}).items()
               if key in today and value != today[key] and (keys is None or key in keys)}
    return {**changed, **values}


# ---------------------------------------------------------------------------
# Presets: stored as differences from the CLI defaults (saved along with
# them, see _saved_values). Processing presets
# hold every option but the encoder's; encoding presets hold only those, so
# the two are chosen and applied independently.
# ---------------------------------------------------------------------------

# The CLI defaults match the original FlashVSR+. "Quality" presets add only
# what never degrades the output (4K in one piece with --full-frame: about
# 12 GiB of GPU memory with AV1 NVENC, 28 GiB of RAM), the
# fused / FP16 Tiny Decoder and FP16 LQ projection (closer to FP32 than the
# original BF16) and 16-bit input for 10/12-bit sources. "Performance" presets add the
# options that trade a little accuracy for speed: fast-norm, INT8 DiT layers,
# the TensorRT decoder with INT8 MemBlocks (falls back to PyTorch without
# tensorrt) and INT8 LQ projection convolutions.
_LOSSLESS = {"color_correction": True, "input_depth": "auto",
             "decoder_fusion": True, "decoder_dtype": "fp16", "lq_proj_dtype": "fp16"}
_PERFORMANCE = {"fast_norm": True, "dit_quant": "int8", "decoder_tensorrt": True,
                "decoder_int8": True, "lq_proj_dtype": "int8",
                "attn_kernel": "sage_block_sparse", "kv_cache_blocks": 1}
# "Balanced" (between the two): the Performance options that cost the least
# accuracy for their speed; at 4K with the whole frame in one piece (no tiles;
# more coherent, about 8% slower than tiles) and with KV prefetch (6% faster;
# 13.6 GiB of GPU memory with AV1 NVENC. Not in "4K: Quality": 2-3% for
# 14.1 GiB). Left out: fast-norm (PSNR 46 dB for 6-7%), INT8 LQ projection
# (48.5 dB for 7-8%) and the shorter KV cache.
_BALANCED = {"dit_quant": "int8", "decoder_tensorrt": True, "decoder_int8": True,
             "attn_kernel": "sage_block_sparse"}
# "Fastest": everything that makes it faster, whatever it costs in quality
# (all of it visible): W4A4 DiT layers, every decoder convolution in INT8 and
# a smaller top-k budget for the 5 sparse attention layers and the prompt's
# padding tokens attended to as one in cross-attention, and W4A4 LQ
# projection convolutions.
_FASTEST = {**_PERFORMANCE, "dit_quant": "w4a4", "decoder_int8_all": True,
            "sparse_topk_ratio": 1.5, "cross_attn_dedup": True, "lq_proj_dtype": "int4"}
_FULL_FRAME_4K = {"height": 2160, "split": "full_frame"}
# Tile size chosen per video for the fewest processed pixels (at most
# 768x3840): 3 full-width 768-row tiles for 16:9, the fastest measured layout
# (RTX 4070 Ti Super); 3 tiles of 1024x2176 for 4:3, ~10% faster than
# 2944x768 strips. 768x3840 stays as the fixed size when auto is switched off.
# KV prefetch fits in VRAM with them (~2-3% faster). No GPU-resident KV
# layers: 4 of them ran out of VRAM on long videos.
_TILES_4K = {"height": 2160, "split": "tile", "tile_auto": True,
             "tile_height": 768, "tile_width": 3840, "kv_prefetch": True}
# FHD: Quality runs without tiles at a multiple of 128 (2048x1152) and shrinks
# to 1080 at the end; decode every 60 latents keeps the RAM flat on long videos.
# Balanced takes the whole frame in one piece and Performance one default
# 1152x2048 tile (both pad 1080 to 1152 internally, no final shrink); both keep
# every layer's KV cache in pinned RAM and need no decode-every.
_FHD = {"height": 1080, "decode_every": "60"}
_FULL_FRAME_FHD = {"height": 1080, "split": "full_frame"}
_TILES_FHD = {"height": 1080, "split": "tile"}
# The decoder's temporal memory stays on the GPU between chunks (same output)
# where it fits: FHD (one 1152x1920 region, 0.7 GiB) and 4K Fastest (six
# 768x2048 sub-tiles; with the AV1 NVENC encoder, itself 2.2 GiB at 4K, the
# GPU still peaks at 14.4 GiB). Not 4K Performance: 4 of its 6 sub-tiles were
# only 1.5% faster, and with AV1 NVENC the GPU ran out of memory (Windows then
# moves memory to shared GPU memory: 0.48 instead of 1.9 fps). 4K full frame
# would need about 3 GiB more and does not fit.
_ALL_DECODER_MEM = {"decoder_mem_resident": "all"}

BUILTIN_PRESETS = {
    "4K: Quality": {**_FULL_FRAME_4K, **_LOSSLESS},
    "4K: Balanced": {**_FULL_FRAME_4K, **_LOSSLESS, **_BALANCED, "kv_prefetch": True},
    "4K: Performance": {**_TILES_4K, **_LOSSLESS, **_PERFORMANCE},
    "4K: Fastest": {**_TILES_4K, **_LOSSLESS, **_FASTEST, **_ALL_DECODER_MEM},
    "FHD: Quality": {**_FHD, **_LOSSLESS},
    "FHD: Balanced": {**_FULL_FRAME_FHD, **_LOSSLESS, **_BALANCED, **_ALL_DECODER_MEM},
    "FHD: Performance": {**_TILES_FHD, **_LOSSLESS, **_PERFORMANCE, **_ALL_DECODER_MEM},
    "FHD: Fastest": {**_TILES_FHD, **_LOSSLESS, **_FASTEST, **_ALL_DECODER_MEM},
}


BUILTIN_ENCODE_PRESETS = {
    # Each codec at its CLI defaults (HEVC NVENC: p7 / uhq / CQ 16 / 10-bit;
    # H.264: 8-bit 4:2:0; AV1 NVENC: p7 / uhq / CQ 20 / 10-bit, RTX 40 and newer;
    # AV1 SVT: SVT-AV1 on the CPU, needs an ffmpeg with libsvtav1;
    # FFV1: lossless 10-bit 4:2:0 in .mkv).
    # Listed AV1, HEVC, H.264, FFV1, NVENC first within each codec.
    "AV1 NVENC": {"video_codec": "av1_nvenc"},
    "AV1 SVT": {"video_codec": "libsvtav1"},
    "HEVC NVENC": {},
    "HEVC x265": {"video_codec": "libx265"},
    "H.264 NVENC": {"video_codec": "h264_nvenc"},
    "H.264 x264": {"video_codec": "libx264"},
    "FFV1": {"video_codec": "ffv1"},
}

_STORES = {
    # kind: (file name, built-in presets, default preset)
    "process": ("presets.json", BUILTIN_PRESETS, "4K: Balanced"),
    "encode": ("encode_presets.json", BUILTIN_ENCODE_PRESETS, "AV1 NVENC"),
}


class PresetStore:
    def __init__(self, kind: str = "process", path: Path | None = None):
        file_name, builtin, default = _STORES[kind]
        self.kind = kind
        self.keys = preset_keys(kind)
        self.builtin = builtin
        self.path = path or STATE_DIR / file_name
        self.presets: dict[str, dict] = {name: dict(values) for name, values in builtin.items()}
        self.default = default
        if self.path.exists():
            problems = []
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
                # Built-in presets come from the code, so changes to them
                # reach the GUI; the file holds only the user's own (files
                # written before kept copies of the built-ins: ignored).
                saved = {name: _saved_values(values, data.get("defaults"), self.keys)
                         for name, values in data.get("presets", {}).items()
                         if name not in builtin}
                for name, values in saved.items():
                    problems += [tr("Preset \"{name}\": {problem}").format(name=name, problem=problem)
                                 for problem in saved_value_problems(values, self.keys)]
            except (ValueError, TypeError, AttributeError) as error:
                problems = [tr("Cannot read the file ({error})").format(error=error)]
            if problems:
                _set_aside(self.path, problems)
            else:
                self.presets.update({name: dict(values) for name, values in saved.items()})
                self.default = data.get("default", self.default)
        if self.default not in self.presets:
            self.default = next(iter(self.presets))

    def _own(self, values: dict) -> dict:
        return {k: v for k, v in values.items() if k in self.keys}

    def names(self) -> list[str]:
        return list(self.presets)

    def values(self, name: str) -> dict | None:
        """This kind's options (and only those) as set by preset ``name``."""
        if name not in self.presets:
            return None
        values = default_values()
        values.update(self.presets[name])
        return self._own(sanitize(values))

    def apply(self, name: str, values: dict) -> bool:
        """Overwrite this kind's options in a job's ``values``."""
        preset = self.values(name)
        if preset is None:
            return False
        values.update(preset)
        sanitize(values)
        return True

    def matches(self, name: str, values: dict) -> bool:
        preset = self.values(name)
        return preset is not None and all(values.get(k) == v for k, v in preset.items())

    def put(self, name: str, values: dict) -> None:
        if name in self.builtin:
            raise ValueError(f"built-in preset {name!r} cannot be overwritten")
        self.presets[name] = self._own(diff_from_defaults(values))
        self.save()

    def remove(self, name: str) -> None:
        if name in self.builtin:
            return
        self.presets.pop(name, None)
        if self.default == name:
            self.default = next(iter(self.presets), "")
        self.save()

    def save(self) -> None:
        """Write the default and the user's presets (not the built-ins)."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        own = {name: values for name, values in self.presets.items() if name not in self.builtin}
        data = {"default": self.default, "defaults": self._own(default_values()), "presets": own}
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.path)


# ---------------------------------------------------------------------------
# Job list model
# ---------------------------------------------------------------------------

COLUMNS = ("File", "Progress", "Time")  # English; translated when shown
PROGRESS_COLUMN = 1
_DOTS: dict[str, object] = {}


def _status_dot(status: str):
    """A small filled circle in the status color (cached QIcon)."""
    if status not in _DOTS:
        from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap

        size = 32  # drawn large and scaled down by the view
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(STATUS_COLORS.get(status, "#9e9e9e")))
        margin = size * 0.22
        painter.drawEllipse(margin, margin, size - 2 * margin, size - 2 * margin)
        painter.end()
        _DOTS[status] = QIcon(pixmap)
    return _DOTS[status]


def _job_tooltip(job: Job) -> str:
    lines = [job.input, tr("Status: {status}").format(
        status=tr(STATUS_LABELS.get(job.status, job.status)))]
    details = []
    fps = job.fps()
    if fps:
        details.append(f"{fps:.2f} fps")
    if job.status == RUNNING:
        details.append(job.time_left_text())
    details = [d for d in details if d]
    if details:
        lines.append(" · ".join(details))
    return "\n".join(lines)


class JobModel(QAbstractTableModel):
    def __init__(self, path: Path = STATE_DIR / "queue.json"):
        super().__init__()
        self.path = path
        self.jobs: list[Job] = []
        if path.exists():
            problems = []
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                items = [{**item, "values": _saved_values(item.get("values", {}), data.get("defaults"))}
                         for item in data.get("jobs", [])]
                for number, item in enumerate(items, 1):
                    name = Path(item["input"]).name
                    problems += [tr("Job {number} ({name}): {problem}").format(
                        number=number, name=name, problem=problem)
                                 for problem in saved_value_problems(item.get("values", {}))]
            except (ValueError, KeyError, TypeError, AttributeError) as error:
                problems = [tr("Cannot read the file ({error})").format(error=repr(error))]
            if problems:
                _set_aside(path, problems)
            else:
                self.jobs = [Job.from_json(item) for item in items]

    # -- Qt model -------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.jobs)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return tr(COLUMNS[section])
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        job = self.jobs[index.row()]
        column = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if column == 0:
                return job.name
            if column == PROGRESS_COLUMN:
                return job.produced
            if column == 2:
                if job.status == RUNNING or job.finished:
                    return format_clock(job.elapsed())
                return ""
        if role == Qt.ItemDataRole.DecorationRole and column == 0:
            return _status_dot(job.status)
        if role == Qt.ItemDataRole.ToolTipRole:
            return _job_tooltip(job)
        if role == Qt.ItemDataRole.UserRole:
            return job
        return None

    # -- edits ----------------------------------------------------------------
    def job_changed(self, job: Job) -> None:
        if job in self.jobs:
            row = self.jobs.index(job)
            self.dataChanged.emit(self.index(row, 0), self.index(row, len(COLUMNS) - 1))

    def add(self, jobs: list[Job]) -> None:
        if not jobs:
            return
        start = len(self.jobs)
        self.beginInsertRows(QModelIndex(), start, start + len(jobs) - 1)
        self.jobs += jobs
        self.endInsertRows()

    def remove(self, jobs: list[Job]) -> None:
        self.beginResetModel()
        self.jobs = [job for job in self.jobs if job not in jobs]
        self.endResetModel()

    def flags(self, index):
        flags = super().flags(index)
        if index.isValid():
            flags |= Qt.ItemFlag.ItemIsDragEnabled
        return flags

    def move_to(self, jobs: list[Job], row: int) -> None:
        """Move the given jobs, keeping their order, to before list row ``row``."""
        moving = [job for job in self.jobs if job in jobs]
        if not moving:
            return
        rest = [job for job in self.jobs if job not in jobs]
        at = sum(1 for job in self.jobs[:row] if job not in jobs)
        order = rest[:at] + moving + rest[at:]
        if order == self.jobs:
            return
        self.beginResetModel()
        self.jobs = order
        self.endResetModel()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"defaults": default_values(), "jobs": [job.to_json() for job in self.jobs]}
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.path)
