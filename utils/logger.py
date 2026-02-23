"""Logging setup and debug screenshot helpers."""

from __future__ import annotations

import logging
import os
from datetime import datetime
from typing import Any, Dict


def setup_logger(config: Dict[str, Any]) -> logging.Logger:
    """Configure root logger with file + console handlers."""
    os.makedirs("logs", exist_ok=True)
    os.makedirs(config.get("screenshot_dir", "logs/debug_screenshots"), exist_ok=True)

    level_name = str(config.get("level", "INFO")).upper()
    log_level = getattr(logging, level_name, logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    log_file = f"logs/app_{datetime.now().strftime('%Y%m%d')}.log"

    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # Prevent duplicated logs when setup_logger is called repeatedly.
    if root_logger.handlers:
        for handler in list(root_logger.handlers):
            root_logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(log_level)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    console_handler.setLevel(log_level)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    return root_logger


def save_debug_screenshot(img, name: str, screenshot_dir: str = "logs/debug_screenshots") -> str:
    """Save a PIL image for debugging and return saved path."""
    os.makedirs(screenshot_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = os.path.join(screenshot_dir, f"{name}_{timestamp}.png")
    img.save(filename)
    return filename
