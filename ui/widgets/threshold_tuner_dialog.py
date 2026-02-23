"""Dialog for fine-tuning recognition thresholds."""

from __future__ import annotations

from typing import Dict

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import (
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)


class ThresholdTunerDialog(QDialog):
    """Runtime threshold editor for played-area and bottom-card recognition."""

    apply_clicked = pyqtSignal(float, float, bool)

    def __init__(self, thresholds: Dict[str, float], parent=None):
        super().__init__(parent)
        self.setWindowTitle("识别阈值精调")
        self.resize(420, 220)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        tip = QLabel("数值越低越容易识别到牌，但误识别风险更高。")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #a8a8a8; font-size: 13px;")
        root.addWidget(tip)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft)
        form.setFormAlignment(Qt.AlignLeft)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)

        self.played_spin = self._build_spin(
            thresholds.get("played_card_match_threshold", 0.66),
            minimum=0.45,
            maximum=0.90,
        )
        self.bottom_spin = self._build_spin(
            thresholds.get("bottom_card_match_threshold", 0.14),
            minimum=0.00,
            maximum=1.00,
        )

        form.addRow("出牌区阈值", self.played_spin)
        form.addRow("三底牌阈值", self.bottom_spin)
        root.addLayout(form)

        btn_row = QHBoxLayout()
        self.btn_apply = QPushButton("仅应用")
        self.btn_apply.clicked.connect(lambda: self._emit_apply(False))
        self.btn_save = QPushButton("应用并保存")
        self.btn_save.setObjectName("PrimaryButton")
        self.btn_save.clicked.connect(lambda: self._emit_apply(True))
        btn_row.addWidget(self.btn_apply)
        btn_row.addWidget(self.btn_save)
        root.addLayout(btn_row)

    @staticmethod
    def _build_spin(value: float, minimum: float, maximum: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setDecimals(3)
        spin.setSingleStep(0.005)
        spin.setRange(minimum, maximum)
        spin.setValue(float(value))
        return spin

    def update_thresholds(self, thresholds: Dict[str, float]) -> None:
        self.played_spin.setValue(float(thresholds.get("played_card_match_threshold", self.played_spin.value())))
        self.bottom_spin.setValue(float(thresholds.get("bottom_card_match_threshold", self.bottom_spin.value())))

    def _emit_apply(self, persist: bool) -> None:
        played = float(self.played_spin.value())
        bottom = float(self.bottom_spin.value())

        self.apply_clicked.emit(played, bottom, bool(persist))
