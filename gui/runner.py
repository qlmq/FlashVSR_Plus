"""Runs queued jobs one at a time as ``python -m inference.run_stream`` subprocesses."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QTimer, Signal

from gui import project_env
from gui.i18n import tr
from gui.jobs import CANCELED, DONE, FAILED, RUNNING, WAITING, Job, format_size
from gui.options import to_args, validate

REPO_ROOT = Path(__file__).resolve().parents[1]
PROGRESS_PREFIX = "@@progress "  # inference.run_stream.PROGRESS_PREFIX
# A canceled job stops its encoder and removes its temporary files itself;
# it is killed only if it has not exited after this long.
CANCEL_TIMEOUT_MS = 30_000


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
        self._forced = False
        self._temporaries: list[str] = []   # announced by the running job

    # -- queue control --------------------------------------------------------
    def start(self) -> None:
        if self.active:
            return
        self.active = True
        self.running_changed.emit(True)
        self._next()

    def stop(self, job: Job | None = None) -> bool:
        """Stop the queue and cancel the running job: ``job`` if given (the
        one the user confirmed), else whichever runs. False when ``job`` is
        no longer running (it ended meanwhile; the queue still stops after
        the current job).

        The job is asked to stop ("cancel" on its stdin), which stops its
        encoder and removes its temporary files; it is killed if it has not
        exited after CANCEL_TIMEOUT_MS.
        """
        self.active = False
        if self.process is None or self.current is None:
            self.running_changed.emit(False)
            return job is None
        if job is not None and job is not self.current:
            return False
        if not self._canceling:
            self._canceling = True
            process = self.process
            process.write(b"cancel\n")
            QTimer.singleShot(CANCEL_TIMEOUT_MS, lambda: self._force_stop(process))
        return True

    def _force_stop(self, process: QProcess) -> None:
        if process is self.process and self.current is not None:
            self._forced = True
            self._kill()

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
        self._forced, self._temporaries = False, []

        process = QProcess(self)
        process.setWorkingDirectory(str(REPO_ROOT))
        env = QProcessEnvironment.systemEnvironment()
        # run_stream applies .env itself (see gui.project_env).
        for key, value in project_env.REPLACED.items():
            if value is None:
                env.remove(key)
            else:
                env.insert(key, value)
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
                job.add_log(line)  # garbled (e.g. interleaved with ffmpeg output)
                self.job_log.emit(job, line)
                return
            kind = data.get("event")
            if kind == "temporary":
                self._temporaries.append(data.get("path") or "")
                return
            if kind in ("start", "chunk"):
                total = data.get("total_frames")
                # An estimate (the job is still counting) does not replace
                # the count made when the job was added.
                if total and (data.get("total_exact") or not job.total):
                    job.total = total
                job.produced = data.get("produced", job.produced)
                if kind == "chunk":
                    job.chunk_seconds += data.get("seconds") or 0.0
            elif kind == "done":
                job.result = data
                job.produced = data.get("frames", job.produced)
                job.total = job.produced  # it was estimated for some inputs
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
            if self._forced:
                left = self._remove_temporaries()
                message = tr("Canceled (stopped forcibly)")
                if left:
                    message += " " + tr("Could not remove: {files}").format(files=", ".join(left))
            else:
                self._remove_temporaries()  # normally already gone
                message = tr("Canceled")
            self._complete(CANCELED, message)
        elif exit_code == 0 and self.current.result:
            self._complete(DONE, None)
        else:
            last = next((l for l in reversed(self.current.log) if l.strip()), "")
            self._complete(FAILED, tr("Exit code {code}: {line}").format(code=exit_code, line=last))

    def _remove_temporaries(self) -> list[str]:
        """Delete the temporary files the job announced; the ones left."""
        left = []
        for name in self._temporaries:
            path = Path(name)
            for _ in range(30):  # a just-killed ffmpeg may still hold it
                try:
                    path.unlink(missing_ok=True)
                    break
                except PermissionError:
                    time.sleep(0.1)
                except OSError:
                    break
            if path.exists():
                left.append(str(path))
        return left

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
