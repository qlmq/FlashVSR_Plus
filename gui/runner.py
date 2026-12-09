"""Runs queued jobs one at a time as ``python -m inference.run_stream`` subprocesses."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from gui.i18n import tr
from gui.jobs import CANCELED, DONE, FAILED, RUNNING, WAITING, Job, format_size
from gui.options import to_args, validate

REPO_ROOT = Path(__file__).resolve().parents[1]
PROGRESS_PREFIX = "@@progress "  # inference.run_stream.PROGRESS_PREFIX


def python_exe() -> str:
    """The console python next to the running interpreter (not pythonw)."""
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return str(exe)


def command_for(job: Job) -> list[str]:
    return [python_exe(), "-u", "-m", "inference.run_stream", "--progress-json",
            *to_args(job.values, job.input)]


class QueueRunner(QObject):
    job_updated = Signal(object)          # Job: progress / status changed
    job_log = Signal(object, str)         # Job, line
    event = Signal(str, str)              # level (info|ok|error|warn), message
    running_changed = Signal(bool)

    def __init__(self, jobs_provider):
        super().__init__()
        self._jobs = jobs_provider        # callable returning the ordered job list
        self.process: QProcess | None = None
        self.current: Job | None = None
        self.active = False
        self._buffer = b""
        self._canceling = False

    # -- queue control --------------------------------------------------------
    def start(self) -> None:
        if self.active:
            return
        self.active = True
        self.running_changed.emit(True)
        self._next()

    def stop(self) -> None:
        """Stop the queue and kill the running job."""
        self.active = False
        if self.process is not None and self.current is not None:
            self._canceling = True
            self._kill()
        else:
            self.running_changed.emit(False)

    def _kill(self) -> None:
        pid = self.process.processId() if self.process is not None else 0
        if sys.platform == "win32" and pid:
            # Kill the whole tree (the ffmpeg encoder is a child of python).
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=0x08000000)
        elif self.process is not None:
            self.process.kill()

    def _next(self) -> None:
        if not self.active:
            self.running_changed.emit(False)
            return
        job = next((j for j in self._jobs() if j.status == WAITING), None)
        if job is None:
            self.active = False
            self.event.emit("ok", tr("The queue is finished"))
            self.running_changed.emit(False)
            return
        problems = validate(job.values)
        if problems:
            job.status = FAILED
            job.add_log(tr("Settings error: ") + " / ".join(problems))
            self.event.emit("error", tr("{name}: settings error ({problems})").format(
                name=job.name, problems=" / ".join(problems)))
            self.job_updated.emit(job)
            self._next()
            return
        self._launch(job)

    def _launch(self, job: Job) -> None:
        job.reset()
        job.status, job.started = RUNNING, time.time()
        job.total = job.info.get("frames")
        if job.values.get("max_frames") and job.total:
            job.total = min(job.total, job.values["max_frames"])
        # Earlier runs' lines stay above a separator.
        if job.log:
            job.add_log("")
        job.add_log("===== " + tr("Run started {time}").format(
            time=time.strftime("%Y-%m-%d %H:%M:%S")) + " =====")
        command = command_for(job)
        job.add_log("> " + subprocess.list2cmdline(command))
        self.current, self._buffer, self._canceling = job, b"", False

        process = QProcess(self)
        process.setWorkingDirectory(str(REPO_ROOT))
        env = QProcessEnvironment.systemEnvironment()
        for key, value in (("PYTHONUNBUFFERED", "1"), ("PYTHONIOENCODING", "utf-8"),
                           ("PYTHONUTF8", "1"), ("NO_COLOR", "1")):
            env.insert(key, value)
        process.setProcessEnvironment(env)
        process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._error)
        self.process = process
        self.event.emit("info", tr("Started: {name}").format(name=job.name))
        self.job_updated.emit(job)
        process.start(command[0], command[1:])

    # -- process I/O ----------------------------------------------------------
    def _read(self) -> None:
        if self.process is None:
            return
        self._buffer += bytes(self.process.readAllStandardOutput())
        *lines, self._buffer = self._buffer.split(b"\n")
        for raw in lines:
            self._line(raw.decode("utf-8", errors="replace").rstrip("\r"))

    def _line(self, line: str) -> None:
        job = self.current
        if job is None:
            return
        if line.startswith(PROGRESS_PREFIX):
            try:
                data = json.loads(line[len(PROGRESS_PREFIX):])
            except ValueError:
                return
            kind = data.get("event")
            if kind in ("start", "chunk"):
                if data.get("total_frames"):
                    job.total = data["total_frames"]
                job.produced = data.get("produced", job.produced)
                if kind == "chunk":
                    job.chunk_seconds += data.get("seconds") or 0.0
            elif kind == "done":
                job.result = data
                job.produced = data.get("frames", job.produced)
            self.job_updated.emit(job)
            return
        job.add_log(line)
        self.job_log.emit(job, line)

    def _error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart and self.current is not None:
            self._complete(FAILED, tr("Cannot start: {error}").format(
                error=self.process.errorString()))

    def _finished(self, exit_code: int, _status) -> None:
        if self.current is None:
            return
        self._read()
        if self._buffer:
            self._line(self._buffer.decode("utf-8", errors="replace"))
            self._buffer = b""
        if self._canceling:
            self._complete(CANCELED, tr("Canceled (a partial output file may remain)"))
        elif exit_code == 0 and self.current.result:
            self._complete(DONE, None)
        else:
            last = next((l for l in reversed(self.current.log) if l.strip()), "")
            self._complete(FAILED, tr("Exit code {code}: {line}").format(code=exit_code, line=last))

    def _complete(self, status: str, message: str | None) -> None:
        job = self.current
        job.status, job.finished = status, time.time()
        if status == DONE:
            r = job.result
            size_text = f" · {format_size(r.get('size_bytes'))}" if r.get("size_bytes") else ""
            self.event.emit(
                "ok",
                tr("Done: {name}").format(name=job.name)
                + f" · {r.get('fps', 0):.3f} fps · VRAM {r.get('vram_peak_gib')} GiB{size_text} → "
                + (r.get("output") or tr("(nothing saved: benchmark)")),
            )
        else:
            job.add_log(message or "")
            self.event.emit("warn" if status == CANCELED else "error", f"{job.name}: {message}")
        self.job_updated.emit(job)
        if self.process is not None:
            self.process.deleteLater()
        self.process, self.current = None, None
        self._next()

    @property
    def busy(self) -> bool:
        return self.current is not None


def environment_note() -> str:
    return f"python: {python_exe()} · cwd: {REPO_ROOT} · TEMP: {os.environ.get('TEMP', '')}"
