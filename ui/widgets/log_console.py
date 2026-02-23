
"""
Log Console Widget for displaying application logs.
"""
from PyQt5.QtCore import Qt, pyqtSlot
from PyQt5.QtGui import QColor, QTextCharFormat, QTextCursor
from PyQt5.QtWidgets import QGroupBox, QTextEdit, QVBoxLayout


class LogConsole(QGroupBox):
    def __init__(self, parent=None):
        super().__init__("系统日志", parent)
        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(10, 15, 10, 10)

        self.text_edit = QTextEdit()
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QTextEdit.NoWrap)
        self.text_edit.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4; font-family: Consolas, monospace;")
        
        self.layout.addWidget(self.text_edit)

        # Formats
        self.format_info = QTextCharFormat()
        self.format_info.setForeground(QColor("#d4d4d4"))

        self.format_warn = QTextCharFormat()
        self.format_warn.setForeground(QColor("#cca700"))

        self.format_error = QTextCharFormat()
        self.format_error.setForeground(QColor("#f48771"))

    @pyqtSlot(str, str)
    def append_log(self, level: str, message: str):
        """Append log message with color coding."""
        cursor = self.text_edit.textCursor()
        cursor.movePosition(QTextCursor.End)
        
        fmt = self.format_info
        if level == "WARN":
            fmt = self.format_warn
        elif level == "ERROR":
            fmt = self.format_error
        
        cursor.insertText(f"[{level}] {message}\n", fmt)
        
        # Auto-scroll
        sb = self.text_edit.verticalScrollBar()
        sb.setValue(sb.maximum())
