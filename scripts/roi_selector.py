"""ROI 区域框选工具 - 在游戏窗口截图上框选各识别区域。

用法:
  python scripts/roi_selector.py

工具会截取游戏窗口，依次提示你框选：
  1. 手牌区 (hand)
  2. 左家出牌区 (played_left)
  3. 右家出牌区 (played_right)
  4. 自己出牌区 (played_me)
  5. 地主底牌区 (bottom_cards)

框选完成后输出百分比坐标，并可选择写入 config.json。
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import cv2
import numpy as np
import win32gui
from PIL import ImageGrab

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"

# 要框选的区域列表
REGIONS = [
    ("hand",         "手牌区"),
    ("played_left",  "左家出牌区"),
    ("played_right", "右家出牌区"),
    ("played_me",    "自己出牌区"),
    ("bottom_cards", "地主底牌区"),
]


def _set_dpi_awareness():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()


def _load_window_title() -> str:
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        title = cfg.get("window", {}).get("game_window_name", "")
        if title:
            return title
    return "腾讯欢乐斗地主"


def find_game_window(title: str):
    hwnd = win32gui.FindWindow(None, title)
    if not hwnd:
        hwnds = []
        def _cb(h, ctx):
            if title in win32gui.GetWindowText(h):
                ctx.append(h)
        win32gui.EnumWindows(_cb, hwnds)
        if hwnds:
            hwnd = hwnds[0]
    if not hwnd:
        return None
    rect = win32gui.GetWindowRect(hwnd)
    return (rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1])


def capture_window(title: str) -> np.ndarray | None:
    rect = find_game_window(title)
    if not rect:
        return None
    x, y, w, h = rect
    screen = ImageGrab.grab(bbox=(x, y, x + w, y + h))
    return cv2.cvtColor(np.array(screen), cv2.COLOR_RGB2BGR)


def select_roi(img: np.ndarray, region_label: str):
    """让用户在图上框选一个矩形，返回 (x, y, w, h) 像素坐标或 None"""
    win_name = f"框选: {region_label} (拖拽框选, Enter 确认, Esc 跳过)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    # 窗口大小适配屏幕
    img_h, img_w = img.shape[:2]
    scale = min(1.0, 1400 / img_w, 900 / img_h)
    disp_w, disp_h = int(img_w * scale), int(img_h * scale)
    cv2.resizeWindow(win_name, disp_w, disp_h)

    roi = cv2.selectROI(win_name, img, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(win_name)

    x, y, w, h = roi
    if w < 5 or h < 5:
        return None
    return (x, y, w, h)


def main():
    _set_dpi_awareness()
    title = _load_window_title()

    print(f"正在截取游戏窗口 [{title}] ...")
    img = capture_window(title)
    if img is None:
        print(f"[ERR] 未找到窗口: {title}")
        return

    img_h, img_w = img.shape[:2]
    print(f"窗口大小: {img_w} x {img_h}\n")

    results = {}

    for key, label in REGIONS:
        print(f">>> 请框选 [{label}] (Enter 确认, Esc 跳过)")
        roi = select_roi(img.copy(), label)
        if roi is None:
            print(f"    [跳过] {label}\n")
            continue

        x, y, w, h = roi
        # 转换为百分比坐标 [x_norm, y_norm, w_norm, h_norm]
        x_pct = round(x / img_w, 4)
        y_pct = round(y / img_h, 4)
        w_pct = round(w / img_w, 4)
        h_pct = round(h / img_h, 4)
        results[key] = [x_pct, y_pct, w_pct, h_pct]

        print(f"    {label}: pixel=({x},{y},{w},{h})  pct=[{x_pct}, {y_pct}, {w_pct}, {h_pct}]\n")

    if not results:
        print("没有框选任何区域，退出。")
        return

    # 显示汇总
    print("=" * 50)
    print("框选结果汇总 (百分比坐标 [x, y, w, h]):")
    print("=" * 50)
    for key, pct in results.items():
        label = dict(REGIONS).get(key, key)
        print(f"  {label:10s} ({key}): {pct}")

    # 同时输出适用于采集工具的 HAND_ROI 格式 (y_start, y_end, x_start, x_end)
    if "hand" in results:
        x, y, w, h = results["hand"]
        hand_roi = (round(y, 4), round(y + h, 4), round(x, 4), round(x + w, 4))
        print(f"\n采集工具 HAND_ROI = {hand_roi}")

    # 询问是否写入 config.json
    print()
    answer = input("是否将结果写入 config.json 的 recognition.regions? (y/N): ").strip().lower()
    if answer == "y":
        _write_to_config(results)
        print("[OK] 已写入 config.json")
    else:
        print("未写入，你可以手动复制上面的坐标。")

    # 写入采集工具可直接使用的 JSON
    roi_path = PROJECT_ROOT / "knn_roi.json"
    with open(roi_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[OK] ROI 坐标已保存到 {roi_path}")


def _write_to_config(results: dict):
    """将框选的区域写入 config.json"""
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = {}

    recog = cfg.setdefault("recognition", {})
    regions = recog.setdefault("regions", {})

    for key, pct in results.items():
        regions[key] = pct

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
