"""Preferences dialog: GUI language, accent color and the presets given to
newly added jobs."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox, QColorDialog, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QGroupBox,
    QHBoxLayout, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

from gui import i18n, theme
from gui.i18n import tr
from gui.jobs import PresetStore

RESTART_NOTE = "The language changes when the GUI is started again."


class PreferencesDialog(QDialog):
    def __init__(self, stores: dict[str, PresetStore], state_dir: Path, parent: QWidget):
        super().__init__(parent)
        self.stores = stores
        self.state_dir = state_dir
        self.setWindowTitle(tr("Preferences"))
        layout = QVBoxLayout(self)

        general = QGroupBox(tr("General"), self)
        form = QFormLayout(general)
        self.language = QComboBox(general)
        for code, name in i18n.languages().items():
            self.language.addItem(name, code)
        saved = i18n.saved_language(state_dir)
        self.language.setCurrentIndex(max(0, self.language.findData(saved)))
        form.addRow(tr("Language"), self.language)

        # Accent color: the system's, or one picked here (applied on OK).
        self.accent = theme.saved_accent(state_dir)
        self.use_system_accent = QCheckBox(tr("Use the system color"), general)
        self.use_system_accent.setChecked(not self.accent)
        self.accent_button = QPushButton(general)
        self.accent_button.setFixedWidth(90)
        self.accent_button.clicked.connect(self._pick_accent)
        self.use_system_accent.toggled.connect(self._show_accent)
        row = QHBoxLayout()
        row.addWidget(self.accent_button)
        row.addWidget(self.use_system_accent)
        row.addStretch(1)
        form.addRow(tr("Accent color"), row)
        self._show_accent()
        layout.addWidget(general)

        new_jobs = QGroupBox(tr("Presets for new jobs"), self)
        form = QFormLayout(new_jobs)
        self.presets: dict[str, QComboBox] = {}
        for kind, label in (("process", tr("Processing preset")),
                            ("encode", tr("Encoding preset"))):
            combo = QComboBox(new_jobs)
            combo.setMinimumWidth(200)
            combo.addItems(stores[kind].names())
            combo.setCurrentText(stores[kind].default)
            form.addRow(label, combo)
            self.presets[kind] = combo
        note = QLabel(tr("Videos added from now on start with these presets; jobs already in "
                         "the list keep theirs."), new_jobs)
        note.setWordWrap(True)
        note.setStyleSheet("color: gray;")
        form.addRow(note)
        layout.addWidget(new_jobs)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel, self)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _current_accent(self) -> str:
        return "" if self.use_system_accent.isChecked() else (
            self.accent or theme.system_accent().name())

    def _show_accent(self) -> None:
        """The button shows the color in use; it picks a color of one's own."""
        color = self._current_accent() or theme.system_accent().name()
        self.accent_button.setStyleSheet(
            f"QPushButton {{ background: {color}; border: 1px solid #888; min-height: 20px; }}")
        self.accent_button.setToolTip(color)

    def _pick_accent(self) -> None:
        start = QColor(self._current_accent() or theme.system_accent())
        color = QColorDialog.getColor(start, self, tr("Accent color"))
        if color.isValid():
            self.accent = color.name()
            self.use_system_accent.setChecked(False)
            self._show_accent()

    def accept(self) -> None:
        accent = self._current_accent()
        if accent != theme.saved_accent(self.state_dir):
            theme.save_accent(self.state_dir, accent)
            theme.apply_accent(accent)
        for kind, combo in self.presets.items():
            store, name = self.stores[kind], combo.currentText()
            if name and name != store.default:
                store.default = name
                store.save()
        code = self.language.currentData()
        if code != i18n.saved_language(self.state_dir):
            i18n.save_language(self.state_dir, code)
            # In the language now shown, then in the chosen one.
            message = tr(RESTART_NOTE)
            chosen = RESTART_NOTE if code == i18n.DEFAULT_LANGUAGE else \
                i18n.read_translation(code).get(RESTART_NOTE)
            if chosen and chosen != message:
                message += "\n" + chosen
            QMessageBox.information(self, tr("Language"), message)
        super().accept()
