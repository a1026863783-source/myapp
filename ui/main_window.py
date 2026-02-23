"""Main Window for the Dou Dizhu Automation UI."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

from PyQt5.QtCore import Qt, QMetaObject, QThread, QTimer
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QDialog,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.controller_worker import AutomationWorker
from ui.styles import DARK_STYLESHEET
from ui.widgets.calling_info_panel import CallingInfoPanel
from ui.widgets.control_bar import ControlBar
from ui.widgets.game_preview import GamePreview
from ui.widgets.info_panel import InfoPanel
from ui.widgets.log_console import LogConsole


class MainWindow(QMainWindow):

    def __init__(self, config: Dict[str, Any]):
        super().__init__()
        self.config = config
        self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.config_path = os.path.join(self.project_root, "config.json")

        self.setWindowTitle("斗地主自动化控制台")
        self.resize(960, 640)
        self.setStyleSheet(DARK_STYLESHEET)
        self.menuBar().hide()

        ui_cfg = self.config.get("ui", {})

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(4, 4, 4, 4)
        main_layout.setSpacing(4)

        self.control_bar = ControlBar(ui_cfg=ui_cfg)
        main_layout.addWidget(self.control_bar)

        self.content_splitter = QSplitter(Qt.Vertical)
        self.top_splitter = QSplitter(Qt.Horizontal)

        self.preview = GamePreview()
        
        self.preview_container = QWidget()
        preview_container_layout = QVBoxLayout(self.preview_container)
        preview_container_layout.setContentsMargins(0, 0, 0, 0)
        preview_container_layout.addWidget(self.preview, alignment=Qt.AlignTop | Qt.AlignLeft)

        self.calling_panel = CallingInfoPanel()
        self.info_panel = InfoPanel()

        self.top_splitter.addWidget(self.preview_container)
        self.top_splitter.addWidget(self.calling_panel)
        self.top_splitter.setStretchFactor(0, 3)
        self.top_splitter.setStretchFactor(1, 2)

        self.content_splitter.addWidget(self.top_splitter)
        self.content_splitter.addWidget(self.info_panel)
        self.content_splitter.setStretchFactor(0, 1)
        self.content_splitter.setStretchFactor(1, 1)

        main_layout.addWidget(self.content_splitter)

        self.log_console = LogConsole()  # hidden storage, opened via status bar button
        self._log_dialog: Optional[QDialog] = None
        self._log_text_view: Optional[QTextEdit] = None
        self._init_status_bar()

        self._setup_worker()
        self._connect_signals()
        self._apply_initial_runtime_preferences()
        QTimer.singleShot(0, self._apply_default_splitter_sizes)

        self._append_log("INFO", "UI 初始化完成，请点击启动。")

    def _init_status_bar(self) -> None:
        bar = self.statusBar()
        bar.setSizeGripEnabled(False)

        self.status_dot = QLabel()
        self.status_dot.setObjectName("StatusDot")
        self.status_dot.setFixedSize(10, 10)
        bar.addWidget(self.status_dot)

        self.status_log_lbl = QLabel("就绪")
        self.status_log_lbl.setStyleSheet("font-size: 13px; color: #8a8a8a;")
        bar.addWidget(self.status_log_lbl, 1)

        self.btn_show_logs = QPushButton("系统日志")
        self.btn_show_logs.clicked.connect(self._show_logs_dialog)
        bar.addPermanentWidget(self.btn_show_logs)

    def _show_logs_dialog(self) -> None:
        if self._log_dialog is None:
            self._log_dialog = QDialog(self)
            self._log_dialog.setWindowTitle("系统日志")
            self._log_dialog.resize(980, 620)
            layout = QVBoxLayout(self._log_dialog)
            self._log_text_view = QTextEdit()
            self._log_text_view.setReadOnly(True)
            self._log_text_view.setLineWrapMode(QTextEdit.NoWrap)
            self._log_text_view.setStyleSheet(
                "background-color: #1e1e1e; color: #d4d4d4; font-family: Consolas, monospace; font-size: 14px;"
            )
            layout.addWidget(self._log_text_view)

        if self._log_text_view is not None:
            self._log_text_view.setPlainText(self.log_console.text_edit.toPlainText())
            cursor = self._log_text_view.textCursor()
            cursor.movePosition(QTextCursor.End)
            self._log_text_view.setTextCursor(cursor)
        self._log_dialog.show()
        self._log_dialog.raise_()
        self._log_dialog.activateWindow()

    def _set_status_dot(self, running: bool) -> None:
        self.status_dot.setObjectName("StatusDotRunning" if running else "StatusDot")
        self.status_dot.setStyle(self.status_dot.style())  # force re-apply

    def _apply_initial_runtime_preferences(self) -> None:
        manual_mode = self.control_bar.current_mode() == "manual"
        self.worker.safe_mode = manual_mode
        self.worker.single_game = self.control_bar.is_single_game()

    def _apply_default_splitter_sizes(self) -> None:
        total_h = max(self.content_splitter.height(), 1)
        top_h = max(int(total_h * 0.48), 1)
        self.content_splitter.setSizes([top_h, max(total_h - top_h, 1)])

        top_w = max(self.top_splitter.width(), 1)
        left_w = max(int(top_w * 0.62), 1)
        self.top_splitter.setSizes([left_w, max(top_w - left_w, 1)])
        self._update_preview_target_size()

    def _update_preview_target_size(self) -> None:
        content_w = max(self.centralWidget().width(), 1)
        content_h = max(
            self.centralWidget().height() - self.control_bar.height() - self.statusBar().height(),
            1,
        )
        quadrant_w = max(int(content_w * 0.5), 1)
        quadrant_h = max(int(content_h * 0.5), 1)
        canvas_w = min(quadrant_w, int(quadrant_h * 16 / 9))
        canvas_w = max(canvas_w, 280)
        canvas_h = max(int(canvas_w * 9 / 16), 157)
        self.preview.set_target_canvas_size(canvas_w, canvas_h)

    def _setup_worker(self) -> None:
        self.worker_thread = QThread()
        self.worker = AutomationWorker(self.config)
        self.worker.moveToThread(self.worker_thread)
        self.worker_thread.start()

    def _connect_signals(self) -> None:
        self.control_bar.start_clicked.connect(self._start_automation)
        self.control_bar.stop_clicked.connect(self._stop_automation)
        self.control_bar.mode_changed.connect(self._on_mode_changed)
        self.control_bar.mode_manual_toggled.connect(self.worker.set_safe_mode, Qt.QueuedConnection)
        self.control_bar.single_game_toggled.connect(self.worker.set_single_game, Qt.QueuedConnection)
        self.control_bar.single_game_toggled.connect(self._on_single_game_toggled)


        self.worker.log_signal.connect(self._append_log)
        self.worker.state_update_signal.connect(self.info_panel.update_state)
        self.worker.state_update_signal.connect(self.calling_panel.update_state)
        self.worker.preview_update_signal.connect(self.preview.update_frame)
        self.worker.stopped_signal.connect(self._on_worker_stopped)

    def _append_log(self, level: str, message: str) -> None:
        self.log_console.append_log(level, message)
        text = f"[{level}] {message}"
        self.status_log_lbl.setText(text[:140])
        self.status_log_lbl.setToolTip(text)
        if self._log_text_view is not None and self._log_dialog is not None and self._log_dialog.isVisible():
            self._log_text_view.setPlainText(self.log_console.text_edit.toPlainText())
            cursor = self._log_text_view.textCursor()
            cursor.movePosition(QTextCursor.End)
            self._log_text_view.setTextCursor(cursor)

    def _start_automation(self) -> None:
        self._append_log("INFO", "正在启动自动化...")
        self.control_bar.set_running_state()
        self.info_panel.set_running(True)
        self._set_status_dot(True)
        QMetaObject.invokeMethod(self.worker, "start", Qt.QueuedConnection)

    def _stop_automation(self) -> None:
        self._append_log("INFO", "正在停止自动化...")
        self.control_bar.set_stopped_state()
        self.info_panel.set_running(False)
        self._set_status_dot(False)
        try:
            self.worker.request_stop()
        except Exception:
            pass
        QMetaObject.invokeMethod(self.worker, "stop", Qt.QueuedConnection)

    def _on_worker_stopped(self) -> None:
        self.control_bar.set_stopped_state()
        self.info_panel.set_running(False)
        self._set_status_dot(False)
        self._append_log("INFO", "自动化已停止")

    def _on_mode_changed(self, mode: str) -> None:
        mode_text = "手动出牌" if str(mode).strip().lower() == "manual" else "自动出牌"
        self._append_log("INFO", f"模式已切换: {mode_text}")
        self._save_ui_preferences()

    def _on_single_game_toggled(self, _enabled: bool) -> None:
        self._save_ui_preferences()

    def _save_ui_preferences(self) -> None:
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception:
            cfg = dict(self.config)

        ui_cfg = cfg.setdefault("ui", {})
        ui_cfg["play_mode"] = self.control_bar.current_mode()
        ui_cfg["single_game_default"] = self.control_bar.is_single_game()
        ui_cfg["continuous_mode"] = self.control_bar.is_continuous_mode()

        try:
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(cfg, f, ensure_ascii=False, indent=2)
            self.config = cfg
        except Exception as exc:
            self._append_log("WARN", f"保存 UI 配置失败: {exc}")

    def closeEvent(self, event) -> None:
        self._save_ui_preferences()
        try:
            self.worker.request_stop()
        except Exception:
            pass
        QMetaObject.invokeMethod(self.worker, "stop", Qt.QueuedConnection)
        self.worker_thread.quit()
        self.worker_thread.wait(2000)
        event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_preview_target_size()
