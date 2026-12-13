"""Main window: job list | settings / job log / info, with the overall log below."""

from __future__ import annotations

import html
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QFileDialog, QHeaderView, QLabel, QMainWindow,
    QMenu, QMessageBox, QPlainTextEdit, QSizePolicy, QSplitter, QStyle, QStyledItemDelegate,
    QStyleOptionProgressBar, QTableView, QTabWidget, QTextBrowser, QToolBar, QToolButton, QWidget,
)

from gui import probe
from gui.i18n import tr
from gui.jobs import (
    CANCELED, COLUMNS, DONE, FAILED, LOAD_PROBLEMS, PROGRESS_COLUMN, RUNNING, STATE_DIR,
    STATUS_COLORS, STATUS_LABELS, Job, JobModel, PresetStore, format_clock, format_size,
)
from gui.options import PRESET_KINDS, sanitize
from gui.runner import QueueRunner, environment_note
from gui.preferences import PreferencesDialog
from gui.settings_panel import SettingsPanel
from gui.title_bar import TitleBar, WindowsFrame, custom_frame_wanted

LEVEL_COLORS = {"info": "#1565c0", "ok": "#2e7d32", "warn": "#ef6c00", "error": "#c62828"}


class _ProbeSignals(QObject):
    done = Signal(str, dict)


class _ProbeTask(QRunnable):
    def __init__(self, job_id: str, path: str):
        super().__init__()
        self.job_id, self.path = job_id, path
        self.signals = _ProbeSignals()

    def run(self) -> None:
        self.signals.done.emit(self.job_id, probe.probe(self.path))


class ProgressDelegate(QStyledItemDelegate):
    def paint(self, painter, option, index):
        job: Job = index.data(Qt.ItemDataRole.UserRole)
        bar = QStyleOptionProgressBar()
        bar.rect = option.rect.adjusted(2, 3, -2, -3)
        bar.minimum, bar.maximum = 0, max(1, job.total or 0)
        bar.progress = min(job.produced, bar.maximum)
        if job.status == DONE:
            bar.progress = bar.maximum
        bar.textVisible = True
        if job.total:
            percent = 100 * bar.progress // bar.maximum
            bar.text = f"{percent}%  {job.produced}/{job.total}"
        else:
            bar.text = f"{job.produced}" if job.produced else ""
        fps = job.fps()
        if fps:
            bar.text += f"  {fps:.2f} fps"
        bar.state = QStyle.StateFlag.State_Enabled | QStyle.StateFlag.State_Horizontal
        QApplication.style().drawControl(QStyle.ControlElement.CE_ProgressBar, bar, painter)


class JobTable(QTableView):
    """Job list: accepts dropped files and reorders the selected rows by drag and drop."""

    files_dropped = Signal(list)
    rows_dropped = Signal(int)  # move the selected jobs to before this row

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragDrop)
        # The drop position is drawn here as a line between rows; the view's own
        # indicator would also offer "onto a row", which has no meaning for a queue.
        self.setDropIndicatorShown(False)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.verticalHeader().setVisible(False)
        self.setAlternatingRowColors(True)
        self.setShowGrid(False)
        self._drop_row: int | None = None

    def _internal(self, event) -> bool:
        return event.source() is self

    def _row_at(self, pos) -> int:
        index = self.indexAt(pos)
        if not index.isValid():
            return self.model().rowCount()
        rect = self.visualRect(index)
        return index.row() + (1 if pos.y() > rect.center().y() else 0)

    def _set_drop_row(self, row: int | None) -> None:
        if row != self._drop_row:
            self._drop_row = row
            self.viewport().update()

    def dragEnterEvent(self, event):
        if self._internal(event) or event.mimeData().hasUrls():
            event.setDropAction(Qt.DropAction.CopyAction)
            event.accept()

    def dragMoveEvent(self, event):
        if self._internal(event):
            self._set_drop_row(self._row_at(event.position().toPoint()))
        elif not event.mimeData().hasUrls():
            return
        # Never MoveAction: the view would then delete the dragged rows itself.
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def dragLeaveEvent(self, event):
        self._set_drop_row(None)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        self._set_drop_row(None)
        if self._internal(event):
            self.rows_dropped.emit(self._row_at(event.position().toPoint()))
        else:
            paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
            if not paths:
                return
            self.files_dropped.emit(paths)
        event.setDropAction(Qt.DropAction.CopyAction)
        event.accept()

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._drop_row is None:
            return
        rows = self.model().rowCount()
        if rows == 0:
            return
        if self._drop_row < rows:
            y = self.rowViewportPosition(self._drop_row)
        else:
            y = self.rowViewportPosition(rows - 1) + self.rowHeight(rows - 1)
        painter = QPainter(self.viewport())
        painter.setPen(QPen(self.palette().highlight().color(), 2))
        painter.drawLine(0, y, self.viewport().width(), y)
        painter.end()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FlashVSR+")
        self.stores = {kind: PresetStore(kind) for kind in PRESET_KINDS}
        self.model = JobModel()
        self.runner = QueueRunner(lambda: self.model.jobs)
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(2)
        self._probe_tasks: dict[str, _ProbeTask] = {}
        self._quitting = False  # closing once the running job has stopped

        # -- widgets ----------------------------------------------------------
        self.table = JobTable(self)
        self.table.setModel(self.model)
        self.table.setItemDelegateForColumn(PROGRESS_COLUMN, ProgressDelegate(self.table))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 210), (2, 70)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(column, width)
        self.table.files_dropped.connect(self.add_files)
        self.table.rows_dropped.connect(self._move_selected_to)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._job_menu)

        self.settings_panel = SettingsPanel(self.stores, self)
        self.settings_panel.jobs_edited.connect(self._jobs_edited)
        self.settings_panel.presets_changed.connect(self._presets_changed)

        self.job_log = QPlainTextEdit(self)
        self.job_log.setReadOnly(True)
        self.job_log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.job_log.setStyleSheet("font-family: Consolas, 'MS Gothic', monospace;")
        self.info = QTextBrowser(self)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self.settings_panel, tr("Settings"))
        self.tabs.addTab(self.job_log, tr("Log"))
        self.tabs.addTab(self.info, tr("Info"))

        self.global_log = QPlainTextEdit(self)
        self.global_log.setReadOnly(True)

        self.top_split = QSplitter(Qt.Orientation.Horizontal, self)
        self.top_split.addWidget(self.table)
        self.top_split.addWidget(self.tabs)
        self.top_split.setStretchFactor(0, 2)
        self.top_split.setStretchFactor(1, 3)
        self.main_split = QSplitter(Qt.Orientation.Vertical, self)
        self.main_split.addWidget(self.top_split)
        self.main_split.addWidget(self.global_log)
        self.main_split.setStretchFactor(0, 4)
        self.main_split.setStretchFactor(1, 1)
        self.setCentralWidget(self.main_split)

        self._build_toolbar()
        # On Windows the toolbar goes into the title bar (gui/title_bar.py),
        # with the preferences button next to the minimize button.
        self._frame: WindowsFrame | None = None
        if custom_frame_wanted():
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint)
            self.title_bar = TitleBar(self, self.toolbar)
            self.title_bar.prefs_button.setToolTip(tr("Preferences"))
            self.title_bar.prefs_button.clicked.connect(self._preferences)
            self.setMenuWidget(self.title_bar)
            self._frame = WindowsFrame(self, self.title_bar)
        else:
            self.toolbar.addAction("⚙ " + tr("Preferences…"), self._preferences)
            self.addToolBar(self.toolbar)
        self._frame_installed = False

        # -- runner -----------------------------------------------------------
        self.runner.job_updated.connect(self._job_updated)
        self.runner.job_log.connect(self._job_log_line)
        self.runner.event.connect(self.log_event)
        self.runner.running_changed.connect(self._running_changed)

        self._save_timer = QTimer(self, singleShot=True, interval=400)
        self._save_timer.timeout.connect(self.model.save)
        self._tick = QTimer(self, interval=1000)
        self._tick.timeout.connect(self._refresh_running)
        self._tick.start()

        self._restore_window()
        self._running_changed(False)
        self.log_event("info", tr("Started ({note})").format(note=environment_note()))
        for job in self.model.jobs:
            # Again after an error: the file may be reachable now (a network
            # drive, a copy that was still running).
            if not job.info or job.info.get("error"):
                self._probe(job)
        self._selection_changed()
        if LOAD_PROBLEMS:
            QTimer.singleShot(0, self._report_load_problems)

    def _report_load_problems(self) -> None:
        """State files written by another version were set aside, not read."""
        for problem in LOAD_PROBLEMS:
            self.log_event("error", tr("Set aside a settings file that cannot be read: ")
                           + problem.splitlines()[0])
        QMessageBox.warning(
            self, tr("Cannot read the settings files"),
            tr("These settings files have entries this version cannot use. They were not "
               "read but renamed and kept; the GUI started with the initial settings.")
            + "\n" + tr("Folder: {path}").format(path=STATE_DIR) + "\n\n"
            + "\n\n".join(LOAD_PROBLEMS),
        )

    # -- toolbar ----------------------------------------------------------------
    def _build_toolbar(self) -> None:
        bar = self.toolbar = QToolBar("main", self)
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)

        def action(text, slot, shortcut=None):
            act = QAction(text, self)
            act.triggered.connect(slot)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            bar.addAction(act)
            return act

        action("＋ " + tr("Add…"), self._add_dialog, "Ctrl+O")
        bar.addSeparator()
        self.start_action = action("▶ " + tr("Start"), self.runner.start)
        self.stop_action = action("■ " + tr("Stop"), self._stop)
        bar.addSeparator()
        # Delete: the button removes the selected jobs, its menu removes by status.
        remove_selected = QAction("✕ " + tr("Remove"), self)
        remove_selected.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
        remove_selected.triggered.connect(self._remove_selected)
        remove_button = QToolButton(self)
        remove_button.setDefaultAction(remove_selected)
        remove_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        menu = QMenu(remove_button)
        menu.addAction(tr("Remove selected jobs"), self._remove_selected)
        menu.addSeparator()
        menu.addAction(tr("Remove finished jobs"), lambda: self._remove_by_status(
            (DONE,), tr("No finished jobs"), tr("Remove {count} finished job(s) from the list?"),
            tr("Removed {count} finished job(s)")))
        menu.addAction(tr("Remove failed and canceled jobs"), lambda: self._remove_by_status(
            (FAILED, CANCELED), tr("No failed or canceled jobs"),
            tr("Remove {count} failed or canceled job(s) from the list?"),
            tr("Removed {count} failed or canceled job(s)")))
        menu.addAction(tr("Remove all jobs"), lambda: self._remove_by_status(
            None, tr("No jobs"), tr("Remove all {count} job(s) from the list?"),
            tr("Removed {count} job(s)")))
        remove_button.setMenu(menu)
        bar.addWidget(remove_button)
        action("↺ " + tr("Requeue"), self._requeue)
        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        # Queue state | job counts, split like the toolbar's button groups.
        self.queue_label = QLabel(self)
        self.queue_label.setContentsMargins(6, 0, 6, 0)  # like a tool button's padding
        bar.addWidget(self.queue_label)
        self.counts_separator = bar.addSeparator()
        self.counts_label = QLabel(self)
        self.counts_label.setContentsMargins(6, 0, 6, 0)
        bar.addWidget(self.counts_label)

    def bring_to_front(self) -> None:
        """Another start of the GUI asked for this window."""
        if self.isMinimized():
            self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    # -- job list context menu ----------------------------------------------------
    @staticmethod
    def _job_output(job: Job) -> Path | None:
        """The job's output file if it exists: the saved one, else where it would go."""
        saved = job.result.get("output")
        path = Path(saved) if saved else probe.output_path(job.input, job.values)
        return path if path.is_file() else None

    def _job_menu(self, pos) -> None:
        jobs = self.selected_jobs()
        job = jobs[0] if len(jobs) == 1 else None  # one job only: disabled otherwise
        source = Path(job.input) if job is not None and Path(job.input).is_file() else None
        output = self._job_output(job) if job is not None else None
        menu = QMenu(self.table)
        for path, open_text, show_text in (
                (source, tr("Open source video"), tr("Show source video in Explorer")),
                (output, tr("Open output video"), tr("Show output video in Explorer"))):
            open_action = menu.addAction(open_text, lambda p=path: self._open_file(p))
            show_action = menu.addAction(show_text, lambda p=path: self._show_in_explorer(p))
            open_action.setEnabled(path is not None)
            show_action.setEnabled(path is not None)
            if path is source:
                menu.addSeparator()
        menu.exec(self.table.viewport().mapToGlobal(pos))

    @staticmethod
    def _open_file(path: Path) -> None:
        """Open with the program associated with the file type."""
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    @staticmethod
    def _show_in_explorer(path: Path) -> None:
        """Open the folder with the file selected (Windows), else just the folder."""
        if sys.platform == "win32":
            subprocess.Popen(f'explorer /select,"{path}"')
        else:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))

    def _preferences(self) -> None:
        PreferencesDialog(self.stores, STATE_DIR, self).exec()

    def _presets_changed(self) -> None:
        """A preset was saved or deleted in the settings panel."""
        self.settings_panel.reload_presets()
        self.settings_panel.refresh()

    # -- jobs -------------------------------------------------------------------
    def _add_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, tr("Add videos"), "",
            tr("Videos") + " (" + " ".join(f"*{e}" for e in sorted(probe.VIDEO_EXTENSIONS))
            + ");;" + tr("All files") + " (*)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths: list[str]) -> None:
        files = probe.expand_inputs(paths)
        names = {kind: store.default for kind, store in self.stores.items()}
        values = sanitize({})
        for kind, name in names.items():
            self.stores[kind].apply(name, values)
        jobs = [Job(input=path.replace("/", "\\"), values=dict(values),
                    preset=names["process"], encode_preset=names["encode"])
                for path in files]
        self.model.add(jobs)
        for job in jobs:
            self._probe(job)
        if jobs:
            self.log_event("info", tr("Added {count} job(s) (presets: {process} / {encode})").format(
                count=len(jobs), process=names["process"], encode=names["encode"]))
            first = self.model.jobs.index(jobs[0])
            self.table.selectRow(first)
        self._schedule_save()

    def _probe(self, job: Job) -> None:
        task = _ProbeTask(job.id, job.input)
        task.signals.done.connect(self._probed)
        self._probe_tasks[job.id] = task
        self.pool.start(task)

    def _probed(self, job_id: str, info: dict) -> None:
        self._probe_tasks.pop(job_id, None)
        job = next((j for j in self.model.jobs if j.id == job_id), None)
        if job is None:
            return
        job.info = info
        if info.get("error"):
            self.log_event("warn", tr("{name}: cannot read the input ({error})").format(
                name=job.name, error=tr(info["error"])))
        elif info.get("interlaced"):
            self.log_event("warn", tr("{name}: recorded as interlaced ({order})").format(
                name=job.name, order=info["interlaced"]))
        self.model.job_changed(job)
        if job in self.selected_jobs():
            self._show_info()
        self._schedule_save()

    def selected_jobs(self) -> list[Job]:
        rows = sorted({index.row() for index in self.table.selectionModel().selectedRows()})
        return [self.model.jobs[row] for row in rows if row < len(self.model.jobs)]

    def _reselect(self, jobs: list[Job]) -> None:
        selection = self.table.selectionModel()
        selection.clearSelection()
        for job in jobs:
            if job in self.model.jobs:
                row = self.model.jobs.index(job)
                selection.select(self.model.index(row, 0),
                                 selection.SelectionFlag.Select | selection.SelectionFlag.Rows)

    def _remove(self, jobs: list[Job]) -> None:
        jobs = [job for job in jobs if job.status != RUNNING]  # a running job is never removed
        if not jobs:
            return
        self.model.remove(jobs)
        self._selection_changed()
        self._update_queue_label()
        self._schedule_save()

    def _remove_selected(self) -> None:
        self._remove(self.selected_jobs())

    def _remove_by_status(self, statuses: tuple[str, ...] | None, none: str, question: str,
                          done: str) -> None:
        """Remove every job in ``statuses`` (all but the running one for None), after asking."""
        jobs = [job for job in self.model.jobs
                if job.status != RUNNING and (statuses is None or job.status in statuses)]
        if not jobs:
            self.log_event("info", none)
            return
        if QMessageBox.question(
                self, tr("Remove jobs"), question.format(count=len(jobs)) + "\n"
                + tr("(Output files are not deleted.)")) != QMessageBox.StandardButton.Yes:
            return
        self._remove(jobs)
        self.log_event("info", done.format(count=len(jobs)))

    def _move_selected_to(self, row: int) -> None:
        jobs = self.selected_jobs()
        if jobs:
            self.model.move_to(jobs, row)
            self._reselect(jobs)
            self._schedule_save()

    def _requeue(self) -> None:
        for job in self.selected_jobs():
            if job.status != RUNNING:
                job.reset()
                self.model.job_changed(job)
        self.settings_panel.refresh()
        self._update_queue_label()
        self._schedule_save()

    def _stop(self) -> None:
        # The queue keeps running while the question is open: cancel only the
        # job the user was asked about, not one that started meanwhile.
        job = self.runner.current
        if job is not None and QMessageBox.question(
                self, tr("Stop"), tr("Cancel the running job?")) != QMessageBox.StandardButton.Yes:
            return
        if not self.runner.stop(job):
            self.log_event(
                "info", tr("The job had already finished; the queue stops after the current job"))

    # -- selection / tabs -------------------------------------------------------
    def _selection_changed(self, *_args) -> None:
        jobs = self.selected_jobs()
        self.settings_panel.set_jobs(jobs)
        self._show_job_log()
        self._show_info()

    def _show_job_log(self) -> None:
        jobs = self.selected_jobs()
        self._log_job = jobs[0] if jobs else None
        self.job_log.setPlainText("\n".join(self._log_job.log) if self._log_job else "")
        self.job_log.verticalScrollBar().setValue(self.job_log.verticalScrollBar().maximum())

    def _show_info(self) -> None:
        jobs = self.selected_jobs()
        if not jobs:
            self.info.setHtml("")
            return
        job = jobs[0]
        rows = [(tr("Input"), job.input)]
        info = job.info
        if not info:
            rows.append(("", tr("Probing…")))
        elif info.get("error"):
            rows.append((tr("Error"), tr(info["error"])))
        else:
            sar = f" · SAR {info['sar']:.4g}" if abs(info.get("sar", 1) - 1) > 1e-3 else ""
            rows.append((tr("Video"), f"{info['width']}×{info['height']}{sar} · "
                                      f"{info.get('fps') or '?'} fps · {info.get('codec')}"))
            rows.append((tr("Frames"), f"{info.get('frames') or '?'}"
                         + (f" ({format_clock(info['duration'])})" if info.get("duration") else "")))
            rows.append((tr("Pixel format"), f"{info['pixel_format']} · {info['bit_depth']}-bit · "
                         f"{info.get('matrix') or tr('no matrix tag')} {info.get('range')}"))
            if info.get("interlaced"):
                rows.append((tr("Note"), tr("Interlaced ({order})").format(
                    order=info["interlaced"])))
            size = probe.output_size(info, job.values)
            rows.append((tr("Output size"), f"{size[0]}×{size[1]}" if size
                         else tr("(set the height or the width)")))
        rows.append((tr("Output"), tr("(nothing saved: benchmark)") if job.values.get("benchmark")
                     else str(probe.output_path(job.input, job.values))))
        rows.append((tr("Processing preset"), job.preset or "-"))
        rows.append((tr("Encoding preset"), job.encode_preset or "-"))
        rows.append((tr("Status"), tr(STATUS_LABELS.get(job.status, job.status))))
        result = job.result
        if result:
            rows += [
                (tr("Time"), tr("{total} (inference {inference})").format(
                    total=format_clock(result.get("total_seconds")),
                    inference=format_clock(result.get("inference_seconds")))),
                (tr("Speed"), tr("{fps} fps · {frames} frames").format(
                    fps=f"{result.get('fps', 0):.3f}", frames=result.get("frames"))),
                ("VRAM / RAM", f"{result.get('vram_peak_gib')} GiB / {result.get('ram_peak_gib')} GiB"),
            ]
            if result.get("size_bytes"):
                rows.append((tr("File size"), format_size(result["size_bytes"])))
        body = "".join(
            f"<tr><td style='color:gray;padding-right:14px'>{html.escape(k)}</td>"
            f"<td>{html.escape(str(v))}</td></tr>" for k, v in rows)
        extra = ("<p style='color:gray'>" + html.escape(tr(
            "({count} selected; showing the first)").format(count=len(jobs))) + "</p>"
            if len(jobs) > 1 else "")
        self.info.setHtml(f"<table cellspacing=4>{body}</table>{extra}")

    # -- runner callbacks -------------------------------------------------------
    def _job_updated(self, job: Job) -> None:
        self.model.job_changed(job)
        if job in self.selected_jobs():
            self.settings_panel.refresh()
            if job.status != RUNNING or job.result:
                self._show_info()
        if job.status != RUNNING or not job.produced:  # also when it starts
            self._schedule_save()
        self._update_queue_label()

    def _job_log_line(self, job: Job, line: str) -> None:
        if job is getattr(self, "_log_job", None):
            self.job_log.appendPlainText(line)

    def _running_changed(self, running: bool) -> None:
        self.start_action.setEnabled(not running)
        self.stop_action.setEnabled(running)
        self._update_queue_label()

    def _refresh_running(self) -> None:
        job = self.runner.current
        if job is not None:
            self.model.job_changed(job)
            self._update_queue_label()  # the time left

    def _update_queue_label(self) -> None:
        counts = {}
        for job in self.model.jobs:
            counts[job.status] = counts.get(job.status, 0) + 1
        parts = [f"{tr(STATUS_LABELS[s])} {counts[s]}" for s in STATUS_LABELS if counts.get(s)]
        state = tr("Queue running") if self.runner.active else tr("Queue stopped")
        self.queue_label.setText(state)
        # Dots in the job list's status colors; the names are in the tooltip.
        # The running job's time left follows its count.
        current = self.runner.current
        eta = current.eta() if current is not None else None
        items = []
        for status in STATUS_LABELS:
            if not counts.get(status):
                continue
            item = f"<span style='color:{STATUS_COLORS[status]}'>●</span>&nbsp;{counts[status]}"
            if status == RUNNING and eta is not None:
                item += "&nbsp;(" + html.escape(tr("{time} left").format(time=format_clock(eta))) + ")"
            items.append(item)
        self.counts_label.setText("&nbsp;&nbsp;&nbsp;".join(items))
        tip = "\n".join(parts)
        if current is not None and current.time_left_text():
            tip += "\n" + current.name + ": " + current.time_left_text()
        self.counts_label.setToolTip(tip)
        self.counts_separator.setVisible(bool(parts))
        self.counts_label.setVisible(bool(parts))

    def _jobs_edited(self, jobs: list[Job]) -> None:
        for job in jobs:
            self.model.job_changed(job)
        self._show_info()
        self._schedule_save()

    def log_event(self, level: str, message: str) -> None:
        color = LEVEL_COLORS.get(level, "black")
        stamp = datetime.now().strftime("%H:%M:%S")
        self.global_log.appendHtml(
            f"<span style='color:gray'>{stamp}</span> "
            f"<span style='color:{color}'>{html.escape(message)}</span>")

    # -- persistence ------------------------------------------------------------
    def _schedule_save(self) -> None:
        self._update_queue_label()
        self._save_timer.start()

    def _settings(self) -> QSettings:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        return QSettings(str(STATE_DIR / "window.ini"), QSettings.Format.IniFormat)

    def _restore_window(self) -> None:
        settings = self._settings()
        if settings.value("geometry"):
            self.restoreGeometry(settings.value("geometry"))
        else:
            self.resize(1400, 900)
        for key, splitter in (("top_split", self.top_split), ("main_split", self.main_split)):
            if settings.value(key):
                splitter.restoreState(settings.value(key))
            else:
                splitter.setSizes([560, 840] if splitter is self.top_split else [680, 220])
        # Job list column widths; skipped if the columns changed since they were saved.
        header = self.table.horizontalHeader()
        columns = settings.value("job_columns")
        if columns and settings.value("job_column_names") == "|".join(COLUMNS):
            header.restoreState(columns)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._frame is not None and not self._frame_installed:
            self._frame_installed = True
            self._frame.install()

    def nativeEvent(self, event_type, message):
        if self._frame is not None and self._frame_installed:
            handled, result = self._frame.handle(message)
            if handled:
                return True, result
        return super().nativeEvent(event_type, message)

    def _close_when_stopped(self, running: bool) -> None:
        if not running and not self.runner.busy:
            self.close()

    def closeEvent(self, event) -> None:
        if self.runner.busy:
            # Close once the job has stopped (it removes its temporary files;
            # killed after CANCEL_TIMEOUT_MS), so it is not saved as running.
            if not self._quitting:
                if QMessageBox.question(self, tr("Quit"), tr("Cancel the running job and quit?")) \
                        != QMessageBox.StandardButton.Yes:
                    event.ignore()
                    return
                self._quitting = True
                self.runner.running_changed.connect(self._close_when_stopped)
                self.runner.stop()
                self.log_event("info", tr("Stopping the running job…"))
            event.ignore()
            return
        settings = self._settings()
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("top_split", self.top_split.saveState())
        settings.setValue("main_split", self.main_split.saveState())
        settings.setValue("job_columns", self.table.horizontalHeader().saveState())
        settings.setValue("job_column_names", "|".join(COLUMNS))
        self.model.save()
        self.pool.clear()
        probe.cancel_all()
        event.accept()
