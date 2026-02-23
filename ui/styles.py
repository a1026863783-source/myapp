
"""
Modern Dark Theme for Dou Dizhu Automation UI.

Design tokens:
  - bg-base:    #121212
  - bg-surface: #1e1e1e
  - bg-card:    #252526
  - border:     #2e2e32
  - text:       #e0e0e0
  - text-muted: #8a8a8a
  - accent:     #4fc3f7  (light-blue 300)
  - accent-dim: #0288d1  (light-blue 700)
  - danger:     #ef5350
  - success:    #66bb6a
  - warning:    #ffa726
"""

DARK_STYLESHEET = """
/* ───────── Global ───────── */
QWidget {
    background-color: #121212;
    color: #e0e0e0;
    font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
    font-size: 14px;
}

/* ───────── GroupBox ───────── */
QGroupBox {
    border: 1px solid #2e2e32;
    border-radius: 10px;
    margin-top: 22px;
    padding-top: 10px;
    font-weight: bold;
    font-size: 13px;
    color: #eeeeee;
    background-color: #121212; /* Match window bg to avoid gray box residue */
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 14px;
    padding: 0 6px;
    color: #b0b0b0;
}

/* ───────── PushButton ───────── */
QPushButton {
    background-color: #262628;
    border: 1px solid #3a3a3e;
    border-radius: 8px;
    padding: 7px 16px;
    color: #d4d4d4;
    font-size: 14px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #333336;
    border-color: #4a4a4e;
}
QPushButton:pressed {
    background-color: #1a1a1c;
}
QPushButton:disabled {
    background-color: #161618;
    color: #505050;
    border-color: #222224;
}

QPushButton#PrimaryButton {
    background-color: #0288d1;
    border-color: #0277bd;
    color: #ffffff;
    font-weight: bold;
}
QPushButton#PrimaryButton:hover {
    background-color: #039be5;
}
QPushButton#PrimaryButton:pressed {
    background-color: #0277bd;
}
QPushButton#PrimaryButton:disabled {
    background-color: #1a3040;
    color: #406070;
    border-color: #1a2a38;
}

QPushButton#DangerButton {
    background-color: #c62828;
    border-color: #b71c1c;
    color: #ffffff;
    font-weight: bold;
}
QPushButton#DangerButton:hover {
    background-color: #e53935;
}
QPushButton#DangerButton:pressed {
    background-color: #b71c1c;
}
QPushButton#DangerButton:disabled {
    background-color: #3a1e1e;
    color: #7a5a5a;
    border-color: #4a2525;
}

/* ───────── Inputs ───────── */
QLineEdit, QTextEdit, QPlainTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {
    background-color: #1e1e1e;
    border: 1px solid #2e2e32;
    border-radius: 8px;
    padding: 5px 8px;
    color: #e0e0e0;
    font-size: 14px;
    selection-background-color: #0288d1;
}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus, QSpinBox:focus, QComboBox:focus {
    border-color: #4fc3f7;
}

QComboBox::drop-down {
    border: none;
    width: 24px;
}
QComboBox QAbstractItemView {
    background-color: #1e1e1e;
    border: 1px solid #2e2e32;
    border-radius: 6px;
    padding: 4px;
    selection-background-color: #0288d1;
    color: #e0e0e0;
}

/* ───────── CheckBox ───────── */
QCheckBox {
    spacing: 6px;
    color: #d0d0d0;
    font-size: 14px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 2px solid #3a3a3e;
    border-radius: 4px;
    background-color: #1a1a1c;
}
QCheckBox::indicator:checked {
    background-color: #0288d1;
    border-color: #0288d1;
}
QCheckBox::indicator:hover {
    border-color: #4fc3f7;
}

/* ───────── ScrollBar ───────── */
QScrollBar:vertical {
    border: none;
    background: transparent;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #3a3a3e;
    min-height: 24px;
    border-radius: 4px;
}
QScrollBar::handle:vertical:hover {
    background: #505054;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }

QScrollBar:horizontal {
    border: none;
    background: transparent;
    height: 8px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #3a3a3e;
    min-width: 24px;
    border-radius: 4px;
}
QScrollBar::handle:horizontal:hover {
    background: #505054;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }

/* ───────── Label ───────── */
QLabel {
    color: #c8c8c8;
    background: transparent;
}
QLabel#HeaderLabel {
    font-size: 16px;
    font-weight: bold;
    color: #f0f0f0;
}
QLabel#StatusLabel {
    color: #8a8a8a;
    font-size: 12px;
}
QLabel#ValueLabel {
    color: #ffffff;
    font-weight: bold;
}

/* ───────── TabWidget ───────── */
QTabWidget::pane {
    border: 1px solid #2e2e32;
    border-radius: 8px;
    background: #121212;
}
QTabBar::tab {
    background: #1a1a1c;
    border: 1px solid #2e2e32;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 8px 18px;
    margin-right: 2px;
    color: #707070;
    font-size: 13px;
}
QTabBar::tab:selected {
    background: #121212;
    color: #4fc3f7;
    font-weight: bold;
}
QTabBar::tab:hover:!selected {
    background: #222224;
    color: #b0b0b0;
}

/* ───────── ProgressBar ───────── */
QProgressBar {
    border: 1px solid #2e2e32;
    border-radius: 6px;
    text-align: center;
    background-color: #1a1a1c;
    color: #e0e0e0;
    font-size: 12px;
}
QProgressBar::chunk {
    background-color: #0288d1;
    border-radius: 5px;
}

/* ───────── StatusBar ───────── */
QStatusBar {
    background-color: #0d1117;
    border-top: 1px solid #1e1e22;
    font-size: 13px;
    color: #8a8a8a;
}
QStatusBar::item {
    border: none;
}
QStatusBar QPushButton {
    background-color: transparent;
    border: 1px solid #2e2e32;
    border-radius: 6px;
    padding: 3px 10px;
    font-size: 12px;
    color: #8a8a8a;
}
QStatusBar QPushButton:hover {
    background-color: #1e1e22;
    color: #d0d0d0;
}

/* ───────── Splitter ───────── */
QSplitter::handle {
    background-color: #121212;
}
QSplitter::handle:vertical {
    height: 3px;
    margin: 2px 40px;
    border-radius: 1px;
}
QSplitter::handle:horizontal {
    width: 3px;
    margin: 40px 2px;
    border-radius: 1px;
}
QSplitter::handle:hover {
    background-color: #4fc3f7;
}

/* ───────── Dialog ───────── */
QDialog {
    background-color: #121212;
}

/* ───────── Custom: Status Dot ───────── */
QLabel#StatusDot {
    font-size: 10px;
    min-width: 10px;
    max-width: 10px;
    min-height: 10px;
    max-height: 10px;
    border-radius: 5px;
    background-color: #505050;
}
QLabel#StatusDotRunning {
    font-size: 10px;
    min-width: 10px;
    max-width: 10px;
    min-height: 10px;
    max-height: 10px;
    border-radius: 5px;
    background-color: #66bb6a;
}
"""
