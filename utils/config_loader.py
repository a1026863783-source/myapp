"""Configuration loading utilities."""

from __future__ import annotations

import json
import os
from typing import Any, Dict

import yaml


def load_config(path: str = "config.json") -> Dict[str, Any]:
    """Load JSON or YAML config file by extension."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"配置文件不存在: {path}")

    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    suffix = os.path.splitext(path)[1].lower()
    if suffix in {".yaml", ".yml"}:
        data = yaml.safe_load(content)
    else:
        data = json.loads(content)

    if not isinstance(data, dict):
        raise ValueError("配置内容必须是对象")

    return data
