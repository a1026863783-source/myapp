"""
Dou Dizhu Automation UI Entry Point.
"""
import ctypes
import sys
import os

# Ensure project root is in path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# On some Windows setups (PyQt5 + Python 3.14), importing torch after PyQt
# can fail with WinError 1114. Preloading torch first avoids that path.
_TORCH_PRELOAD_STATUS = ""
if os.name == "nt":
    try:
        import torch  # type: ignore  # optional runtime dependency

        _TORCH_PRELOAD_STATUS = f"ok:{getattr(torch, '__version__', 'unknown')}"
    except Exception as exc:  # pragma: no cover - depends on local runtime
        _TORCH_PRELOAD_STATUS = f"fail:{exc}"

from PyQt5.QtWidgets import QApplication
from ui.main_window import MainWindow
from utils.config_loader import load_config
from utils.logger import setup_logger
from utils.performance import apply_runtime_performance_tuning


def _set_dpi_awareness() -> None:
    """Enable DPI awareness on Windows to keep capture/click coordinates stable."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        return
    except Exception:
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass


def main():
    # Load config
    try:
        config = load_config(os.path.join(project_root, "config.json"))
    except Exception as e:
        print(f"Error loading config: {e}")
        return

    # Setup basic file logging (still useful for debug)
    logger = setup_logger(config["logging"])
    apply_runtime_performance_tuning(config, logger)
    if _TORCH_PRELOAD_STATUS:
        if _TORCH_PRELOAD_STATUS.startswith("ok:"):
            logger.info(
                "预加载 torch 成功（用于规避 PyQt5 后导入 WinError 1114）: %s",
                _TORCH_PRELOAD_STATUS.split(":", 1)[1],
            )
        else:
            logger.warning(
                "预加载 torch 失败（仍可回退模板/KNN）: %s",
                _TORCH_PRELOAD_STATUS.split(":", 1)[1],
            )

    # Create App
    _set_dpi_awareness()
    app = QApplication(sys.argv)
    
    # Create Main Window
    window = MainWindow(config)
    window.show()
    
    sys.exit(app.exec_())

if __name__ == "__main__":
    main()
