"""Runtime performance tuning helpers."""

from __future__ import annotations

import logging
import os
import platform
from typing import Any, Dict


_WIN_PRIORITY_CLASS = {
    "idle": 0x00000040,
    "below_normal": 0x00004000,
    "normal": 0x00000020,
    "above_normal": 0x00008000,
    "high": 0x00000080,
    "realtime": 0x00000100,
}


def _set_windows_priority(level: str, logger: logging.Logger) -> None:
    try:
        import ctypes
    except Exception as exc:
        logger.warning("设置进程优先级失败（ctypes不可用）: %s", exc)
        return

    normalized = str(level or "above_normal").strip().lower()
    priority_class = _WIN_PRIORITY_CLASS.get(normalized, _WIN_PRIORITY_CLASS["above_normal"])

    kernel32 = ctypes.windll.kernel32
    process = kernel32.GetCurrentProcess()
    ok = kernel32.SetPriorityClass(process, priority_class)
    if not ok:
        logger.warning("设置进程优先级失败: level=%s", normalized)
        return
    logger.info("进程优先级已设置: %s", normalized)


def _configure_opencv(perf_cfg: Dict[str, Any], logger: logging.Logger) -> None:
    try:
        import cv2  # type: ignore
    except Exception as exc:
        logger.warning("OpenCV性能参数设置失败（cv2不可用）: %s", exc)
        return

    optimized = bool(perf_cfg.get("opencv_optimized", True))
    if optimized:
        try:
            cv2.setUseOptimized(True)
        except Exception:
            pass

    configured_threads = int(perf_cfg.get("opencv_threads", 0) or 0)
    if configured_threads <= 0:
        configured_threads = max(1, int(os.cpu_count() or 1))
    configured_threads = max(1, min(configured_threads, 64))

    try:
        cv2.setNumThreads(configured_threads)
        actual = configured_threads
        try:
            actual = int(cv2.getNumThreads())
        except Exception:
            pass
        logger.info(
            "OpenCV线程配置: threads=%d optimized=%s",
            actual,
            "on" if optimized else "off",
        )
    except Exception as exc:
        logger.warning("OpenCV线程设置失败: %s", exc)


def apply_runtime_performance_tuning(config: Dict[str, Any], logger: logging.Logger) -> None:
    """Apply optional CPU/perf tuning at startup."""
    perf_cfg = config.get("performance", {}) if isinstance(config, dict) else {}
    if not isinstance(perf_cfg, dict):
        perf_cfg = {}

    _configure_opencv(perf_cfg, logger)

    if not bool(perf_cfg.get("cpu_boost_enabled", True)):
        return

    system_name = platform.system().lower()
    level = str(perf_cfg.get("process_priority", "above_normal"))
    if system_name.startswith("win"):
        _set_windows_priority(level, logger)
