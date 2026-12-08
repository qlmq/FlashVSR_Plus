"""Main window: job list | settings / job log / info, with the overall log below."""

from __future__ import annotations

import html
import time
from datetime import datetime

from PySide6.QtCore import QObject, QRunnable, QSettings, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QFileDialog, QHeaderView, QLabel, QMainWindow,
    QMenu, QMessageBox, QPlainTextEdit, QSizePolicy, QSplitter, QStyle, QStyledItemDelegate,
    QStyleOptionProgressBar, QTableView, QTabWidget, QTextBrowser, QToolBar, QToolButton, QWidget,
)

from gui import probe
from gui.jobs import (
    CANCELED, COLUMNS, DONE, FAILED, LOAD_PROBLEMS, PROGRESS_COLUMN, RUNNING, STATE_DIR, STATUS_LABELS,
    Job, JobModel, PresetStore, format_clock, format_size,
)
from gui.options import PRESET_KINDS, sanitize
from gui.runner import QueueRunner, environment_note
from gui.settings_panel import PRESET_LABELS, SettingsPanel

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

        # -- widgets ----------------------------------------------------------
        self.table = JobTable(self)
        self.table.setModel(self.model)
        self.table.setItemDelegateForColumn(PROGRESS_COLUMN, ProgressDelegate(self.table))
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column, width in ((1, 64), (2, 150), (3, 150)):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(column, width)
        self.table.files_dropped.connect(self.add_files)
        self.table.rows_dropped.connect(self._move_selected_to)
        self.table.selectionModel().selectionChanged.connect(self._selection_changed)

        self.settings_panel = SettingsPanel(self.stores, self)
        self.settings_panel.jobs_edited.connect(self._jobs_edited)
        self.settings_panel.presets_changed.connect(self._reload_preset_choices)

        self.job_log = QPlainTextEdit(self)
        self.job_log.setReadOnly(True)
        self.job_log.setMaximumBlockCount(20000)
        self.job_log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.job_log.setStyleSheet("font-family: Consolas, 'MS Gothic', monospace;")
        self.info = QTextBrowser(self)

        self.tabs = QTabWidget(self)
        self.tabs.addTab(self.settings_panel, "設定")
        self.tabs.addTab(self.job_log, "ログ")
        self.tabs.addTab(self.info, "情報")

        self.global_log = QPlainTextEdit(self)
        self.global_log.setReadOnly(True)
        self.global_log.setMaximumBlockCount(5000)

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
        self.log_event("info", f"起動しました（{environment_note()}）")
        for job in self.model.jobs:
            if not job.info:
                self._probe(job)
        self._selection_changed()
        if LOAD_PROBLEMS:
            QTimer.singleShot(0, self._report_load_problems)

    def _report_load_problems(self) -> None:
        """State files written by another version were set aside, not read."""
        for problem in LOAD_PROBLEMS:
            self.log_event("error", "読み込めない設定ファイルを退避しました: " + problem.splitlines()[0])
        QMessageBox.warning(
            self, "設定ファイルを読み込めません",
            "このバージョンでは使えない項目があるため、次の設定ファイルを読み込まず、"
            "名前を変えて残しました（初期状態で起動しています）。\n"
            f"場所: {STATE_DIR}\n\n" + "\n\n".join(LOAD_PROBLEMS),
        )

    # -- toolbar ----------------------------------------------------------------
    def _build_toolbar(self) -> None:
        bar = QToolBar("main", self)
        bar.setMovable(False)
        bar.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(bar)

        def action(text, slot, shortcut=None):
            act = QAction(text, self)
            act.triggered.connect(slot)
            if shortcut:
                act.setShortcut(QKeySequence(shortcut))
            bar.addAction(act)
            return act

        action("＋ 追加…", self._add_dialog, "Ctrl+O")
        bar.addSeparator()
        self.start_action = action("▶ 開始", self.runner.start)
        self.stop_action = action("■ 停止", self._stop)
        bar.addSeparator()
        # Delete: the button removes the selected jobs, its menu removes by status.
        remove_selected = QAction("✕ 削除", self)
        remove_selected.setShortcut(QKeySequence(QKeySequence.StandardKey.Delete))
        remove_selected.triggered.connect(self._remove_selected)
        remove_button = QToolButton(self)
        remove_button.setDefaultAction(remove_selected)
        remove_button.setPopupMode(QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        menu = QMenu(remove_button)
        menu.addAction("選択したジョブを削除", self._remove_selected)
        menu.addSeparator()
        menu.addAction("完了したジョブを削除", lambda: self._remove_by_status((DONE,), "完了した"))
        menu.addAction("失敗・中止したジョブを削除",
                       lambda: self._remove_by_status((FAILED, CANCELED), "失敗・中止した"))
        menu.addAction("すべてのジョブを削除", lambda: self._remove_by_status(None, "すべての"))
        remove_button.setMenu(menu)
        bar.addWidget(remove_button)
        action("待機に戻す", self._requeue)
        bar.addSeparator()
        bar.addWidget(QLabel(" 追加時のプリセット ", self))
        self.new_presets: dict[str, QComboBox] = {}
        for kind in PRESET_KINDS:
            combo = QComboBox(self)
            combo.setMinimumWidth(140)
            combo.setToolTip(f"{PRESET_LABELS[kind]}プリセット")
            combo.currentTextChanged.connect(
                lambda name, k=kind: self._new_preset_changed(k, name))
            bar.addWidget(combo)
            self.new_presets[kind] = combo
        self._reload_preset_choices()
        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        self.queue_label = QLabel(self)
        bar.addWidget(self.queue_label)

    def _reload_preset_choices(self) -> None:
        for kind, combo in self.new_presets.items():
            store = self.stores[kind]
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(store.names())
            combo.setCurrentText(store.default)
            combo.blockSignals(False)
        self.settings_panel.reload_presets()
        self.settings_panel.refresh()

    def _new_preset_changed(self, kind: str, name: str) -> None:
        store = self.stores[kind]
        if name and name != store.default:
            store.default = name
            store.save()

    # -- jobs -------------------------------------------------------------------
    def _add_dialog(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "動画を追加", "",
            "動画 (" + " ".join(f"*{e}" for e in sorted(probe.VIDEO_EXTENSIONS)) + ");;すべて (*)")
        if paths:
            self.add_files(paths)

    def add_files(self, paths: list[str]) -> None:
        files = probe.expand_inputs(paths)
        names = {kind: combo.currentText() for kind, combo in self.new_presets.items()}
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
            self.log_event("info", f"{len(jobs)}件追加しました（プリセット: "
                                   f"{names['process']} / {names['encode']}）")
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
            self.log_event("warn", f"{job.name}: 入力を読めません（{info['error']}）")
        elif info.get("interlaced"):
            self.log_event("warn", f"{job.name}: インターレース（{info['interlaced']}）として記録されています")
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

    def _remove_by_status(self, statuses: tuple[str, ...] | None, label: str) -> None:
        """Remove every job in ``statuses`` (all but the running one for None), after asking."""
        jobs = [job for job in self.model.jobs
                if job.status != RUNNING and (statuses is None or job.status in statuses)]
        if not jobs:
            self.log_event("info", f"{label}ジョブはありません")
            return
        if QMessageBox.question(
                self, "ジョブの削除", f"{label}ジョブ {len(jobs)}件を一覧から削除しますか？"
                "（出力ファイルは削除しません）") != QMessageBox.StandardButton.Yes:
            return
        self._remove(jobs)
        self.log_event("info", f"{label}ジョブ {len(jobs)}件を削除しました")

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
        if self.runner.busy and QMessageBox.question(
                self, "停止", "実行中のジョブを中止しますか？") != QMessageBox.StandardButton.Yes:
            return
        self.runner.stop()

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
        rows = [("入力", job.input)]
        info = job.info
        if not info:
            rows.append(("", "調べています…"))
        elif info.get("error"):
            rows.append(("エラー", info["error"]))
        else:
            sar = f" · SAR {info['sar']:.4g}" if abs(info.get("sar", 1) - 1) > 1e-3 else ""
            rows.append(("映像", f"{info['width']}×{info['height']}{sar} · "
                                 f"{info.get('fps') or '?'} fps · {info.get('codec')}"))
            rows.append(("フレーム数", f"{info.get('frames') or '?'}"
                         + (f"（{format_clock(info['duration'])}）" if info.get("duration") else "")))
            rows.append(("画素形式", f"{info['pixel_format']} · {info['bit_depth']}-bit · "
                                    f"{info.get('matrix') or '行列タグなし'} {info.get('range')}"))
            if info.get("interlaced"):
                rows.append(("注意", f"インターレース（{info['interlaced']}）"))
            size = probe.output_size(info, job.values)
            rows.append(("出力サイズ", f"{size[0]}×{size[1]}" if size else "（高さか幅を指定してください）"))
        rows.append(("出力先", "（保存しない: 計測用）" if job.values.get("benchmark")
                     else str(probe.output_path(job.input, job.values))))
        rows.append(("プリセット", job.preset or "-"))
        rows.append(("エンコード", job.encode_preset or "-"))
        rows.append(("状態", STATUS_LABELS.get(job.status, job.status)))
        result = job.result
        if result:
            rows += [
                ("所要時間", f"{format_clock(result.get('total_seconds'))}（推論 "
                             f"{format_clock(result.get('inference_seconds'))}）"),
                ("速度", f"{result.get('fps', 0):.3f} fps · {result.get('frames')} フレーム"),
                ("VRAM / RAM", f"{result.get('vram_peak_gib')} GiB / {result.get('ram_peak_gib')} GiB"),
            ]
            if result.get("size_bytes"):
                rows.append(("ファイルサイズ", format_size(result["size_bytes"])))
        body = "".join(
            f"<tr><td style='color:gray;padding-right:14px'>{html.escape(k)}</td>"
            f"<td>{html.escape(str(v))}</td></tr>" for k, v in rows)
        extra = f"<p style='color:gray'>（{len(jobs)}件選択中・1件目を表示）</p>" if len(jobs) > 1 else ""
        self.info.setHtml(f"<table cellspacing=4>{body}</table>{extra}")

    # -- runner callbacks -------------------------------------------------------
    def _job_updated(self, job: Job) -> None:
        self.model.job_changed(job)
        if job in self.selected_jobs():
            self.settings_panel.refresh()
            if job.status != RUNNING or job.result:
                self._show_info()
        if job.status != RUNNING:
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

    def _update_queue_label(self) -> None:
        counts = {}
        for job in self.model.jobs:
            counts[job.status] = counts.get(job.status, 0) + 1
        parts = [f"{STATUS_LABELS[s]} {counts[s]}" for s in STATUS_LABELS if counts.get(s)]
        state = "処理中" if self.runner.active else "停止中"
        self.queue_label.setText(f"{state}　" + " · ".join(parts) + " ")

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

    def closeEvent(self, event) -> None:
        if self.runner.busy:
            if QMessageBox.question(self, "終了", "実行中のジョブを中止して終了しますか？") \
                    != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.runner.stop()
            deadline = time.time() + 10
            while self.runner.busy and time.time() < deadline:
                QApplication.processEvents()
                time.sleep(0.05)
        settings = self._settings()
        settings.setValue("geometry", self.saveGeometry())
        settings.setValue("top_split", self.top_split.saveState())
        settings.setValue("main_split", self.main_split.saveState())
        settings.setValue("job_columns", self.table.horizontalHeader().saveState())
        settings.setValue("job_column_names", "|".join(COLUMNS))
        self.model.save()
        event.accept()
