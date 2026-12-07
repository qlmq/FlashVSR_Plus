"""Settings form generated from gui.options, editing one or many jobs at once.

With several jobs selected, a field shows the shared value or "(混在)" when
they differ; changing a field writes only that option to every selected,
editable job. Labels marked ● differ from the job's preset (right-click to
restore the preset value). Processing and encoding presets are chosen,
applied and saved separately; each covers only its own options.
"""

from __future__ import annotations

import subprocess

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QDoubleValidator, QIntValidator
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QInputDialog, QLabel,
    QLineEdit, QMenu, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy,
    QTabWidget, QToolButton, QVBoxLayout, QWidget,
)

from gui.jobs import Job, PresetStore
from gui.options import (
    ENCODE_GROUP, GROUPS, OPTION_BY_KEY, OPTIONS, PRESET_KINDS, Option, preset_kind, sanitize,
    validate,
)
from gui.runner import command_for

MIXED = object()        # several jobs with different values
MIXED_TEXT = "(混在)"
MARK_COLOR = "#e67e22"
PRESET_LABELS = {"process": "処理", "encode": "エンコード"}


def job_preset(job: Job, kind: str) -> str:
    return job.preset if kind == "process" else job.encode_preset


def set_job_preset(job: Job, kind: str, name: str) -> None:
    if kind == "process":
        job.preset = name
    else:
        job.encode_preset = name


def _placeholder(option: Option, context: dict) -> str:
    text = option.placeholder
    return text(context) if callable(text) else text


class Field(QObject):
    """One option's editor widget."""

    edited = Signal(object)

    def __init__(self, option: Option, parent: QWidget):
        super().__init__(parent)
        self.option = option
        self._shown_text = ""
        kind = option.kind
        if kind == "bool":
            self.widget = self.check = QCheckBox(parent)
            self.check.clicked.connect(self._bool_clicked)
        elif kind == "choice":
            self.widget = self.combo = QComboBox(parent)
            self.combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
            self.combo.activated.connect(self._choice_activated)
        else:
            self.edit = QLineEdit(parent)
            if kind == "int":
                self.edit.setValidator(QIntValidator(-2**31, 2**31 - 1, self.edit))
            elif kind == "float":
                self.edit.setValidator(QDoubleValidator(self.edit))
            self.edit.editingFinished.connect(self._text_finished)
            if kind in ("dir", "file"):
                box = QWidget(parent)
                layout = QHBoxLayout(box)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.addWidget(self.edit, 1)
                browse = QPushButton("参照…", box)
                browse.clicked.connect(self._browse)
                layout.addWidget(browse)
                self.widget = box
            else:
                self.widget = self.edit
        if option.help:
            self.widget.setToolTip(option.help)

    # -- display --------------------------------------------------------------
    def show_value(self, value, context: dict) -> None:
        option = self.option
        if option.kind == "bool":
            self.check.blockSignals(True)
            if value is MIXED:
                self.check.setTristate(True)
                self.check.setCheckState(Qt.CheckState.PartiallyChecked)
            else:
                self.check.setTristate(False)
                self.check.setChecked(bool(value))
            self.check.blockSignals(False)
        elif option.kind == "choice":
            combo = self.combo
            combo.blockSignals(True)
            combo.clear()
            if value is MIXED:
                combo.addItem(MIXED_TEXT, "__mixed__")
            if option.nullable:
                combo.addItem(_placeholder(option, context), None)
            for choice in option.choices_for(context):
                combo.addItem(option.choice_labels.get(choice, str(choice)), choice)
            if value is MIXED:
                combo.setCurrentIndex(0)
            else:
                index = next((i for i in range(combo.count()) if combo.itemData(i) == value
                              and combo.itemData(i) != "__mixed__"), 0)
                combo.setCurrentIndex(index)
            combo.blockSignals(False)
        else:
            if value is MIXED:
                text, placeholder = "", MIXED_TEXT
            else:
                text = "" if value is None else (f"{value:g}" if isinstance(value, float) else str(value))
                placeholder = _placeholder(option, context)
            if not self.edit.hasFocus() or self.edit.text() != text:
                self.edit.setText(text)
            self.edit.setPlaceholderText(placeholder)
            self._shown_text = text

    # -- user edits -----------------------------------------------------------
    def _bool_clicked(self) -> None:
        if self.check.checkState() == Qt.CheckState.PartiallyChecked:
            self.check.setCheckState(Qt.CheckState.Checked)
        self.check.setTristate(False)
        self.edited.emit(self.check.isChecked())

    def _choice_activated(self, index: int) -> None:
        data = self.combo.itemData(index)
        if data != "__mixed__":
            self.edited.emit(data)

    def _text_finished(self) -> None:
        text = self.edit.text().strip()
        if text == self._shown_text:
            return  # unchanged (keeps "(混在)" fields untouched)
        option = self.option
        if text == "":
            if option.nullable:
                value = None
            elif option.kind in ("str",):
                value = ""
            else:
                self.edit.setText(self._shown_text)
                return
        elif option.kind == "int":
            value = int(text)
        elif option.kind == "float":
            value = float(text.replace(",", "."))
        else:
            value = text
        self._shown_text = text
        self.edited.emit(value)

    def _browse(self) -> None:
        start = self.edit.text() or ""
        if self.option.kind == "dir":
            path = QFileDialog.getExistingDirectory(self.widget, self.option.label, start)
        else:
            path, _ = QFileDialog.getSaveFileName(
                self.widget, self.option.label, start, "動画 (*.mp4 *.mkv *.mov);;すべて (*)")
        if path:
            self.edit.setText(path.replace("/", "\\"))
            self._text_finished()


class _Group(QWidget):
    """Collapsible titled section."""

    def __init__(self, title: str, collapsed: bool, parent: QWidget):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.button = QToolButton(self)
        self.button.setText(title)
        self.button.setCheckable(True)
        self.button.setChecked(not collapsed)
        self.button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.button.setStyleSheet("QToolButton { border: none; font-weight: bold; }")
        self.button.toggled.connect(self._toggle)
        layout.addWidget(self.button)
        self.body = QWidget(self)
        self.grid = QGridLayout(self.body)
        self.grid.setContentsMargins(18, 0, 0, 6)
        self.grid.setColumnStretch(1, 1)
        self.grid.setHorizontalSpacing(12)
        layout.addWidget(self.body)
        self._toggle(not collapsed)

    def _toggle(self, expanded: bool) -> None:
        self.button.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
        self.body.setVisible(expanded)


class SettingsPanel(QWidget):
    jobs_edited = Signal(list)       # jobs whose values changed
    presets_changed = Signal()

    def __init__(self, stores: dict[str, PresetStore], parent: QWidget | None = None):
        super().__init__(parent)
        self.stores = stores
        self.jobs: list[Job] = []
        self.fields: dict[str, Field] = {}
        self.labels: dict[str, QLabel] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)

        self.selection_label = QLabel(self)
        layout.addWidget(self.selection_label)
        self.notice = QLabel(self)
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color: #c62828;")
        layout.addWidget(self.notice)
        legend = QLabel(f"<span style='color:{MARK_COLOR}'>●</span> = プリセットと異なる値"
                        "（ラベルを右クリックで戻す）", self)
        legend.setStyleSheet("color: gray;")
        layout.addWidget(legend)

        # One tab per preset kind: its preset row above its option groups.
        self.kind_tabs = QTabWidget(self)
        layout.addWidget(self.kind_tabs, 1)
        self.preset_combos: dict[str, QComboBox] = {}
        groups: dict[str, _Group] = {}
        for kind in PRESET_KINDS:
            page = QWidget(self.kind_tabs)
            page_layout = QVBoxLayout(page)
            page_layout.setContentsMargins(6, 6, 6, 6)
            row = QHBoxLayout()
            row.addWidget(QLabel(f"{PRESET_LABELS[kind]}プリセット", page))
            combo = QComboBox(page)
            combo.setMinimumWidth(160)
            combo.setToolTip(
                f"選ぶと選択中のジョブの{PRESET_LABELS[kind]}設定をこのプリセットで上書きします")
            # activated: user choices only (also re-choosing the current one),
            # not the programmatic updates in refresh().
            combo.activated.connect(lambda _index, k=kind: self._apply_preset(k))
            row.addWidget(combo)
            self.preset_combos[kind] = combo
            for text, slot in (("保存…", self._save_preset), ("削除", self._delete_preset)):
                button = QPushButton(text, page)
                button.clicked.connect(lambda _=False, k=kind, f=slot: f(k))
                row.addWidget(button)
            row.addStretch(1)
            page_layout.addLayout(row)

            scroll = QScrollArea(page)
            scroll.setWidgetResizable(True)
            content = QWidget(scroll)
            content_layout = QVBoxLayout(content)
            content_layout.setSpacing(4)
            for title, collapsed in GROUPS:
                if (title == ENCODE_GROUP) != (kind == "encode"):
                    continue
                # The encoding tab holds a single group: show it expanded.
                groups[title] = _Group(title, collapsed and kind != "encode", content)
                content_layout.addWidget(groups[title])
            content_layout.addStretch(1)
            scroll.setWidget(content)
            page_layout.addWidget(scroll, 1)
            self.kind_tabs.addTab(page, PRESET_LABELS[kind])

        for option in OPTIONS:
            group = groups[option.group]
            row = group.grid.rowCount()
            label = QLabel(option.label, group.body)
            label.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            label.customContextMenuRequested.connect(
                lambda pos, key=option.key, lab=label: self._label_menu(key, lab, pos))
            if option.help:
                label.setToolTip(option.help)
            field = Field(option, group.body)
            field.edited.connect(lambda value, key=option.key: self._edited(key, value))
            field.widget.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            group.grid.addWidget(label, row, 0)
            group.grid.addWidget(field.widget, row, 1, Qt.AlignmentFlag.AlignLeft
                                 if option.kind in ("bool", "choice") else Qt.AlignmentFlag(0))
            self.fields[option.key] = field
            self.labels[option.key] = label

        # One label column width for every group so the fields line up.
        label_width = max(label.sizeHint().width() for label in self.labels.values()) + 16
        for group in groups.values():
            group.grid.setColumnMinimumWidth(0, label_width)

        layout.addWidget(QLabel("コマンド", self))
        self.command = QPlainTextEdit(self)
        self.command.setReadOnly(True)
        self.command.setMaximumHeight(64)
        layout.addWidget(self.command)
        self.reload_presets()
        self.set_jobs([])

    # -- public ---------------------------------------------------------------
    def reload_presets(self) -> None:
        for kind, combo in self.preset_combos.items():
            names = self.stores[kind].names()
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(names)
            if current in names:
                combo.setCurrentText(current)
            combo.blockSignals(False)

    def set_jobs(self, jobs: list[Job]) -> None:
        self.jobs = jobs
        self.refresh()

    def refresh(self) -> None:
        jobs = self.jobs
        editable = [job for job in jobs if job.editable]
        if not jobs:
            self.selection_label.setText("ジョブを選択してください")
        else:
            text = f"選択中: {len(jobs)}件"
            if len(editable) < len(jobs):
                text += f"（うち {len(jobs) - len(editable)}件は実行中・完了のため変更されません）"
            self.selection_label.setText(text)
        context = jobs[0].values if jobs else sanitize({})
        contexts = [job.values for job in jobs] or [context]
        marked: set[str] = set()
        for option in OPTIONS:
            field, label = self.fields[option.key], self.labels[option.key]
            values = [job.values.get(option.key, option.default) for job in jobs]
            if not values:
                value = option.default
            elif all(v == values[0] for v in values):
                value = values[0]
            else:
                value = MIXED
            field.show_value(value, context)
            field.widget.setEnabled(bool(editable) and any(option.is_enabled(c) for c in contexts))
            label.setEnabled(field.widget.isEnabled())
            differs = any(self._preset_value(job, option.key) is not _NONE
                          and self._preset_value(job, option.key) != job.values.get(option.key)
                          for job in jobs)
            label.setText(f"<span style='color:{MARK_COLOR}'>●</span> {option.label}"
                          if differs else option.label)
            if differs:
                marked.add(preset_kind(option.key))
        for index, kind in enumerate(PRESET_KINDS):
            self.kind_tabs.setTabText(
                index, PRESET_LABELS[kind] + (" ●" if kind in marked else ""))
        # Preset combos: the selection's common presets.
        for kind, combo in self.preset_combos.items():
            names = {job_preset(job, kind) for job in jobs}
            if len(names) == 1 and next(iter(names)) in self.stores[kind].names():
                combo.setCurrentText(next(iter(names)))
        problems = sorted({p for job in editable for p in validate(job.values)})
        self.notice.setText(" / ".join(problems))
        self.notice.setVisible(bool(problems))
        if jobs:
            line = subprocess.list2cmdline(command_for(jobs[0]))
            suffix = f"\n（{len(jobs)}件中1件目）" if len(jobs) > 1 else ""
            self.command.setPlainText(line + suffix)
        else:
            self.command.setPlainText("")

    # -- edits ----------------------------------------------------------------
    def _edited(self, key: str, value) -> None:
        # Switching on an option turns off the ones it excludes (FP8 / INT8), like radio buttons.
        updates = {key: value}
        if value is True:
            updates.update({other: False for other in OPTION_BY_KEY[key].excludes})
        # Changing e.g. the codec puts its dependent options back to their defaults.
        resets = {other: OPTION_BY_KEY[other].default for other in OPTION_BY_KEY[key].resets}
        changed = []
        for job in self.jobs:
            if job.editable and job.values.get(key) != value:
                job.values.update(resets)
            if job.editable and any(job.values.get(k) != v for k, v in updates.items()):
                job.values.update(updates)
                sanitize(job.values)
                changed.append(job)
        if changed:
            self.jobs_edited.emit(changed)
        self.refresh()

    def _preset_value(self, job: Job, key: str):
        kind = preset_kind(key)
        name = job_preset(job, kind)
        values = self.stores[kind].values(name) if name else None
        return _NONE if values is None else values.get(key)

    def _label_menu(self, key: str, label: QLabel, pos) -> None:
        kind = preset_kind(key)
        menu = QMenu(self)
        action = menu.addAction("プリセットの値に戻す")
        action.setEnabled(any(job.editable and job_preset(job, kind) for job in self.jobs))
        if menu.exec(label.mapToGlobal(pos)) is action:
            changed = []
            for job in self.jobs:
                name = job_preset(job, kind)
                preset = self.stores[kind].values(name) if name else None
                if job.editable and preset is not None and job.values.get(key) != preset[key]:
                    job.values[key] = preset[key]
                    sanitize(job.values)
                    changed.append(job)
            if changed:
                self.jobs_edited.emit(changed)
            self.refresh()

    # -- presets --------------------------------------------------------------
    def _apply_preset(self, kind: str) -> None:
        store = self.stores[kind]
        name = self.preset_combos[kind].currentText()
        if name not in store.names():
            return
        editable = [job for job in self.jobs if job.editable]
        # Ask only when the switch would discard values edited away from a preset.
        edited = [job for job in editable if job_preset(job, kind) in store.names()
                  and not store.matches(job_preset(job, kind), job.values)]
        if edited and QMessageBox.question(
                self, f"{PRESET_LABELS[kind]}プリセットの適用",
                f"{len(edited)}件のジョブでプリセットから変更した{PRESET_LABELS[kind]}設定が"
                f"あります。「{name}」で上書きしますか？") != QMessageBox.StandardButton.Yes:
            self.refresh()  # put the combo back to the jobs' preset
            return
        changed = []
        for job in editable:
            before = (dict(job.values), job_preset(job, kind))
            store.apply(name, job.values)
            set_job_preset(job, kind, name)
            if (job.values, name) != before:
                changed.append(job)
        if changed:
            self.jobs_edited.emit(changed)
        self.refresh()

    def _save_preset(self, kind: str) -> None:
        if not self.jobs:
            return
        store, combo = self.stores[kind], self.preset_combos[kind]
        title = f"{PRESET_LABELS[kind]}プリセットの保存"
        source = self.jobs[0]
        if len(self.jobs) > 1:
            QMessageBox.information(self, title,
                                    f"複数選択中のため、1件目（{source.name}）の設定を保存します。")
        name, ok = QInputDialog.getText(self, title, "名前:", text=combo.currentText())
        name = name.strip()
        if not ok or not name:
            return
        if name in store.names() and QMessageBox.question(
                self, title, f"「{name}」を上書きしますか？") != QMessageBox.StandardButton.Yes:
            return
        store.put(name, source.values)
        for job in self.jobs:
            if job.editable and store.matches(name, job.values):
                set_job_preset(job, kind, name)
        self.reload_presets()
        combo.setCurrentText(name)
        self.presets_changed.emit()
        self.jobs_edited.emit([job for job in self.jobs if job.editable])
        self.refresh()

    def _delete_preset(self, kind: str) -> None:
        store = self.stores[kind]
        name = self.preset_combos[kind].currentText()
        title = f"{PRESET_LABELS[kind]}プリセットの削除"
        if name in store.builtin:
            QMessageBox.information(self, title, "組み込みのプリセットは削除できません。")
            return
        if QMessageBox.question(self, title,
                                f"「{name}」を削除しますか？") != QMessageBox.StandardButton.Yes:
            return
        store.remove(name)
        self.reload_presets()
        self.presets_changed.emit()
        self.refresh()


_NONE = object()  # job without a (known) preset
