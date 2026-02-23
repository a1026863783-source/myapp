"""Top control bar with start/stop and play-mode options."""

from __future__ import annotations

from typing import Dict, Optional

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QPushButton, QWidget


class ControlBar(QWidget):
    """Main runtime controls."""

    start_clicked = pyqtSignal()
    stop_clicked = pyqtSignal()
    mode_changed = pyqtSignal(str)  # auto | manual
    mode_manual_toggled = pyqtSignal(bool)
    single_game_toggled = pyqtSignal(bool)

    def __init__(self, ui_cfg: Optional[Dict] = None, parent=None):
        super().__init__(parent)
        ui_cfg = ui_cfg or {}

        self.layout = QHBoxLayout(self)
        self.layout.setContentsMargins(0, 6, 0, 6)
        self.layout.setSpacing(10)

        self.btn_start = QPushButton("启动")
        self.btn_start.setObjectName("PrimaryButton")
        self.btn_start.clicked.connect(self.on_start)

        self.btn_stop = QPushButton("停止")
        self.btn_stop.setObjectName("DangerButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.on_stop)

        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["自动出牌", "手动出牌"])
        self.combo_mode.currentIndexChanged.connect(self._emit_mode_changed)

        self.chk_single = QCheckBox("单局模式")
        self.chk_single.setToolTip("勾选：本局结束后自动停止")
        self.chk_single.toggled.connect(self._on_single_toggled)

        self.chk_continuous = QCheckBox("连续模式")
        self.chk_continuous.setToolTip("勾选：结算后自动点击继续游戏/开始游戏进入下一局")
        self.chk_continuous.toggled.connect(self._on_continuous_toggled)

        self.layout.addWidget(self.btn_start)
        self.layout.addWidget(self.btn_stop)
        self.layout.addSpacing(8)
        self.layout.addWidget(self.combo_mode, 0)
        self.layout.addWidget(self.chk_single, 0)
        self.layout.addWidget(self.chk_continuous, 0)
        self.layout.addStretch(1)

        saved_mode = str(ui_cfg.get("play_mode", "auto")).strip().lower()
        saved_single = bool(ui_cfg.get("single_game_default", False))
        saved_continuous = bool(ui_cfg.get("continuous_mode", not saved_single))
        if saved_single and saved_continuous:
            saved_continuous = False
        if (not saved_single) and (not saved_continuous):
            saved_continuous = True
        self.apply_preferences(saved_mode, saved_single, saved_continuous)

    def apply_preferences(self, mode: str, single_game: bool, continuous_mode: bool) -> None:
        """Apply persisted preferences without emitting signals."""
        mode = str(mode).strip().lower()

        self.combo_mode.blockSignals(True)
        self.combo_mode.setCurrentIndex(1 if mode == "manual" else 0)
        self.combo_mode.blockSignals(False)

        self.chk_single.blockSignals(True)
        self.chk_continuous.blockSignals(True)
        self.chk_single.setChecked(bool(single_game))
        self.chk_continuous.setChecked(bool(continuous_mode))
        self.chk_single.blockSignals(False)
        self.chk_continuous.blockSignals(False)

    def current_mode(self) -> str:
        return "manual" if self.combo_mode.currentIndex() == 1 else "auto"

    def is_single_game(self) -> bool:
        return bool(self.chk_single.isChecked())

    def is_continuous_mode(self) -> bool:
        return bool(self.chk_continuous.isChecked())

    def on_start(self) -> None:
        self.set_running_state()
        self.start_clicked.emit()

    def on_stop(self) -> None:
        self.set_stopped_state()
        self.stop_clicked.emit()

    def set_running_state(self) -> None:
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)

    def set_stopped_state(self) -> None:
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)

    def _emit_mode_changed(self, index: int) -> None:
        manual = int(index) == 1
        self.mode_changed.emit("manual" if manual else "auto")
        self.mode_manual_toggled.emit(manual)

    def _on_single_toggled(self, checked: bool) -> None:
        single = bool(checked)
        if single and self.chk_continuous.isChecked():
            self.chk_continuous.blockSignals(True)
            self.chk_continuous.setChecked(False)
            self.chk_continuous.blockSignals(False)
        elif (not single) and (not self.chk_continuous.isChecked()):
            self.chk_continuous.blockSignals(True)
            self.chk_continuous.setChecked(True)
            self.chk_continuous.blockSignals(False)
        self.single_game_toggled.emit(single)

    def _on_continuous_toggled(self, checked: bool) -> None:
        continuous = bool(checked)
        if continuous and self.chk_single.isChecked():
            self.chk_single.blockSignals(True)
            self.chk_single.setChecked(False)
            self.chk_single.blockSignals(False)
            self.single_game_toggled.emit(False)
        elif (not continuous) and (not self.chk_single.isChecked()):
            self.chk_single.blockSignals(True)
            self.chk_single.setChecked(True)
            self.chk_single.blockSignals(False)
            self.single_game_toggled.emit(True)
