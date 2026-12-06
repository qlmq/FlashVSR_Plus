"""Jobs, presets and the job-list model, with JSON persistence in gui/state."""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from gui.options import OPTION_BY_KEY, default_values, diff_from_defaults, sanitize

# FLASHVSR_GUI_STATE overrides the folder (e.g. to test without touching the real queue).
STATE_DIR = Path(os.environ.get("FLASHVSR_GUI_STATE") or Path(__file__).resolve().parent / "state")
LOG_LIMIT = 20000  # lines kept per job

WAITING, RUNNING, DONE, FAILED, CANCELED = "waiting", "running", "done", "failed", "canceled"
STATUS_LABELS = {
    WAITING: "待機", RUNNING: "実行中", DONE: "完了", FAILED: "失敗", CANCELED: "中止",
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
    preset: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    status: str = WAITING
    produced: int = 0
    total: int | None = None
    started: float | None = None   # epoch seconds
    finished: float | None = None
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

    def eta(self) -> float | None:
        elapsed = self.elapsed()
        if self.status != RUNNING or not self.produced or not self.total or elapsed is None:
            return None
        return elapsed / self.produced * max(0, self.total - self.produced)

    def add_log(self, line: str) -> None:
        self.log.append(line)
        if len(self.log) > LOG_LIMIT:
            del self.log[: len(self.log) - LOG_LIMIT]

    def reset(self) -> None:
        self.status, self.produced, self.started, self.finished = WAITING, 0, None, None
        self.result = {}

    def to_json(self) -> dict:
        data = asdict(self)
        data["values"] = diff_from_defaults(self.values)
        return data

    @classmethod
    def from_json(cls, data: dict) -> "Job":
        values = default_values()
        values.update({k: v for k, v in data.get("values", {}).items() if k in OPTION_BY_KEY})
        job = cls(input=data["input"], values=sanitize(values))
        for key in ("preset", "id", "status", "produced", "total", "started", "finished",
                    "result", "info", "log"):
            if key in data:
                setattr(job, key, data[key])
        if job.status == RUNNING:  # the app was closed mid-run
            job.status = CANCELED
        return job


# ---------------------------------------------------------------------------
# Presets: stored as differences from the CLI defaults.
# ---------------------------------------------------------------------------

BUILTIN_PRESETS = {
    "4K tile": {"height": 2160, "split": "tile", "color_correction": True},
    "4K full-frame": {"height": 2160, "split": "full_frame", "color_correction": True},
    # comfy-kitchen INT8 DiT Linear layers: ~17% faster, PSNR-Y ~47 dB vs bf16.
    "4K tile INT8": {"height": 2160, "split": "tile", "color_correction": True, "int8": True},
    "4K full-frame INT8": {"height": 2160, "split": "full_frame", "color_correction": True,
                           "int8": True},
    # Fastest measured (RTX 4070 Ti Super): 3 full-width 768-row tiles + INT8
    # (0.863 fps against 0.839 for 2x2 tiles + INT8); KV prefetch fits in VRAM
    # with these tiles and adds ~3% (0.850-0.878 fps). 4 GPU-resident KV layers
    # trade ~2 GiB VRAM for ~2.4 GiB less pinned RAM (VRAM peak 10.7 GiB).
    "4K 最速": {"height": 2160, "split": "tile", "tile_height": 768, "tile_width": 3840,
                "color_correction": True, "int8": True, "kv_prefetch": True,
                "kv_resident_layers": 4},
}


class PresetStore:
    def __init__(self, path: Path = STATE_DIR / "presets.json"):
        self.path = path
        self.presets: dict[str, dict] = dict(BUILTIN_PRESETS)
        self.default = "4K tile"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            self.presets.update(data.get("presets", {}))
            self.default = data.get("default", self.default)
        if self.default not in self.presets:
            self.default = next(iter(self.presets))

    def names(self) -> list[str]:
        return list(self.presets)

    def values(self, name: str) -> dict | None:
        if name not in self.presets:
            return None
        values = default_values()
        values.update({k: v for k, v in self.presets[name].items() if k in OPTION_BY_KEY})
        return sanitize(values)

    def put(self, name: str, values: dict) -> None:
        self.presets[name] = diff_from_defaults(values)
        self.save()

    def remove(self, name: str) -> None:
        self.presets.pop(name, None)
        if self.default == name:
            self.default = next(iter(self.presets), "")
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"default": self.default, "presets": self.presets}
        self.path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Job list model
# ---------------------------------------------------------------------------

COLUMNS = ("ファイル", "状態", "進捗", "時間")
PROGRESS_COLUMN = 2


class JobModel(QAbstractTableModel):
    def __init__(self, path: Path = STATE_DIR / "queue.json"):
        super().__init__()
        self.path = path
        self.jobs: list[Job] = []
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.jobs = [Job.from_json(item) for item in data.get("jobs", [])]
            except (ValueError, KeyError):
                self.jobs = []

    # -- Qt model -------------------------------------------------------------
    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.jobs)

    def columnCount(self, parent=QModelIndex()) -> int:
        return len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole:
            return COLUMNS[section]
        return None

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        job = self.jobs[index.row()]
        column = index.column()
        if role == Qt.ItemDataRole.DisplayRole:
            if column == 0:
                return job.name
            if column == 1:
                return STATUS_LABELS.get(job.status, job.status)
            if column == 2:
                return job.produced
            if column == 3:
                if job.status == RUNNING:
                    eta = job.eta()
                    return format_clock(job.elapsed()) + (f" / 残り {format_clock(eta)}" if eta else "")
                return format_clock(job.elapsed()) if job.finished else ""
        if role == Qt.ItemDataRole.ToolTipRole and column == 0:
            return job.input
        if role == Qt.ItemDataRole.UserRole:
            return job
        if role == Qt.ItemDataRole.ForegroundRole and column == 1:
            from PySide6.QtGui import QColor

            return {
                RUNNING: QColor("#1565c0"), DONE: QColor("#2e7d32"),
                FAILED: QColor("#c62828"), CANCELED: QColor("#8d6e63"),
            }.get(job.status)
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

    def move(self, jobs: list[Job], step: int) -> None:
        """Move the given jobs up (-1) or down (+1) one place, as a block."""
        order = self.jobs[:]
        indices = sorted((order.index(j) for j in jobs), reverse=step > 0)
        for i in indices:
            j = i + step
            if 0 <= j < len(order) and order[j] not in jobs:
                order[i], order[j] = order[j], order[i]
        self.beginResetModel()
        self.jobs = order
        self.endResetModel()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"jobs": [job.to_json() for job in self.jobs]}
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temp.replace(self.path)
