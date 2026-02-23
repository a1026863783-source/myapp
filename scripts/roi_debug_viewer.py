#!/usr/bin/env python3
"""Visualize configured ROI regions on a screenshot.

Usage examples:
  python scripts/roi_debug_viewer.py
  python scripts/roi_debug_viewer.py --show
  python scripts/roi_debug_viewer.py --image logs/frame.png --show
  python scripts/roi_debug_viewer.py --keys my_cards,top_cards,played_left,played_right
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.window_manager import WindowManager  # noqa: E402


Region = Tuple[float, float, float, float]
PixelRect = Tuple[int, int, int, int]


DEFAULT_REGIONS: Dict[str, Region] = {
    "my_cards": (0.15, 0.05, 0.85, 0.30),
    "left_cards": (0.05, 0.45, 0.30, 0.65),
    "top_cards": (0.35, 0.70, 0.65, 0.90),
    "buttons": (0.40, 0.05, 0.90, 0.20),
    "played_left": (0.18, 0.38, 0.38, 0.54),
    "played_right": (0.40, 0.55, 0.60, 0.70),
    "played_me": (0.38, 0.31, 0.62, 0.45),
    "landlord_badge_left": (0.02, 0.35, 0.25, 0.65),
    "landlord_badge_right": (0.75, 0.35, 0.98, 0.65),
    "landlord_badge_me": (0.05, 0.05, 0.65, 0.35),
    "system_pass_banner_left": (0.12, 0.42, 0.34, 0.60),
    "system_pass_banner_right": (0.39, 0.58, 0.61, 0.76),
    "system_pass_banner_me": (0.39, 0.32, 0.61, 0.50),
    "full_window": (0.0, 0.0, 1.0, 1.0),
}

DEFAULT_KEYS: List[str] = [
    "top_cards",
    "my_cards",
    "played_left",
    "played_right",
    "played_me",
    "landlord_badge_left",
    "landlord_badge_right",
    "landlord_badge_me",
]

REGION_LABELS: Dict[str, str] = {
    "top_cards": "底牌区",
    "my_cards": "手牌区",
    "played_left": "左家出牌区",
    "played_right": "右家出牌区",
    "played_me": "我方出牌区",
    "landlord_badge_left": "左侧地主标识",
    "landlord_badge_right": "右侧地主标识",
    "landlord_badge_me": "我方地主标识",
}

REGION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "top_cards": (0, 255, 255),            # yellow
    "my_cards": (0, 200, 0),               # green
    "played_left": (255, 130, 0),          # blue-ish orange
    "played_right": (255, 80, 80),         # red-ish
    "played_me": (255, 0, 180),            # magenta
    "landlord_badge_left": (0, 170, 255),  # orange
    "landlord_badge_right": (120, 200, 255),
    "landlord_badge_me": (180, 255, 120),
}


def _sanitize_region(region: Iterable[float]) -> Region:
    vals = [max(0.0, min(float(v), 1.0)) for v in region]
    if len(vals) != 4:
        raise ValueError(f"invalid region: {region}")
    x1, y1, x2, y2 = vals
    left, right = sorted((x1, x2))
    low, high = sorted((y1, y2))
    return left, low, right, high


def _load_config(config_path: Path) -> dict:
    if not config_path.exists():
        raise FileNotFoundError(f"config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_regions(recog_cfg: dict) -> Dict[str, Region]:
    regions = dict(DEFAULT_REGIONS)

    # Historical alias: bottom_cards_region -> top_cards
    custom_bottom = recog_cfg.get("bottom_cards_region")
    if isinstance(custom_bottom, (list, tuple)) and len(custom_bottom) == 4:
        regions["top_cards"] = _sanitize_region(custom_bottom)

    for key in list(regions.keys()):
        custom = recog_cfg.get(f"{key}_region")
        if isinstance(custom, (list, tuple)) and len(custom) == 4:
            regions[key] = _sanitize_region(custom)
        else:
            regions[key] = _sanitize_region(regions[key])
    return regions


def _region_to_pixels(region: Region, w: int, h: int, origin: str) -> PixelRect:
    x1, y1, x2, y2 = _sanitize_region(region)
    left = int(x1 * w)
    right = int(x2 * w)
    if origin == "bottom_left":
        top = int((1.0 - y2) * h)
        bottom = int((1.0 - y1) * h)
    else:
        top = int(y1 * h)
        bottom = int(y2 * h)

    left = max(0, min(left, max(w - 1, 0)))
    right = max(left + 1, min(right, w))
    top = max(0, min(top, max(h - 1, 0)))
    bottom = max(top + 1, min(bottom, h))
    return left, top, right, bottom


def _capture_from_window(config: dict) -> np.ndarray:
    wm = WindowManager(config)
    if not wm.find_window():
        title = config.get("window", {}).get("game_window_name", "")
        raise RuntimeError(f"未找到游戏窗口: {title}")
    pil_img = wm.capture_window()
    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def _draw_regions(img_bgr: np.ndarray, regions: Dict[str, Region], keys: List[str], origin: str) -> Tuple[np.ndarray, Dict[str, PixelRect]]:
    out = img_bgr.copy()
    h, w = out.shape[:2]
    rects: Dict[str, PixelRect] = {}

    for idx, key in enumerate(keys):
        if key not in regions:
            continue
        rect = _region_to_pixels(regions[key], w, h, origin)
        rects[key] = rect
        x1, y1, x2, y2 = rect
        color = REGION_COLORS.get(key, (40, 220, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        label_cn = REGION_LABELS.get(key, key)
        label = f"{idx + 1}.{label_cn}({key})"
        text_y = y1 - 8 if y1 > 24 else y1 + 20
        cv2.putText(
            out,
            label,
            (x1 + 4, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            color,
            2,
            cv2.LINE_AA,
        )

    info = f"ROI overlay | size={w}x{h} | origin={origin}"
    cv2.putText(out, info, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out, rects


def _print_summary(keys: List[str], regions: Dict[str, Region], rects: Dict[str, PixelRect]) -> None:
    print("=" * 90)
    print("ROI 坐标汇总")
    print("=" * 90)
    print(f"{'key':24s} {'norm[x1,y1,x2,y2]':35s} {'pixel[x1,y1,x2,y2]':30s}")
    print("-" * 90)
    for key in keys:
        if key not in regions:
            print(f"{key:24s} {'<missing>':35s} {'-':30s}")
            continue
        norm = regions[key]
        px = rects.get(key)
        norm_text = f"[{norm[0]:.4f}, {norm[1]:.4f}, {norm[2]:.4f}, {norm[3]:.4f}]"
        px_text = f"[{px[0]}, {px[1]}, {px[2]}, {px[3]}]" if px else "-"
        print(f"{key:24s} {norm_text:35s} {px_text:30s}")
    print("-" * 90)


def main() -> int:
    parser = argparse.ArgumentParser(description="Show configured ROI regions on a screenshot.")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--image", default="", help="Use a local screenshot instead of live window capture")
    parser.add_argument("--output", default="", help="Output overlay image path")
    parser.add_argument(
        "--keys",
        default=",".join(DEFAULT_KEYS),
        help="Comma-separated region keys to draw",
    )
    parser.add_argument("--show", action="store_true", help="Show overlay in an OpenCV window")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = (PROJECT_ROOT / config_path).resolve()
    cfg = _load_config(config_path)
    recog_cfg = cfg.get("recognition", {})

    region_origin = str(recog_cfg.get("region_origin", "bottom_left")).strip().lower()
    if region_origin not in {"bottom_left", "top_left"}:
        region_origin = "bottom_left"

    regions = _resolve_regions(recog_cfg)
    keys = [k.strip() for k in str(args.keys).split(",") if k.strip()]
    if not keys:
        keys = list(DEFAULT_KEYS)

    # Helpful hint when legacy config key exists but is not used by Recognizer.
    legacy_regions = recog_cfg.get("regions")
    if isinstance(legacy_regions, dict) and legacy_regions:
        print("[WARN] 检测到 recognition.regions（旧格式）。当前识别器实际读取 *_region 字段。")

    if str(args.image).strip():
        image_path = Path(str(args.image)).expanduser().resolve()
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            raise RuntimeError(f"无法读取图片: {image_path}")
        source_desc = f"image={image_path}"
    else:
        img_bgr = _capture_from_window(cfg)
        source_desc = "source=window_capture"

    overlay, rects = _draw_regions(img_bgr, regions, keys, region_origin)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_output = PROJECT_ROOT / "logs" / f"roi_overlay_{timestamp}.png"
    output_path = Path(args.output).expanduser() if str(args.output).strip() else default_output
    if not output_path.is_absolute():
        output_path = (PROJECT_ROOT / output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ok = cv2.imwrite(str(output_path), overlay)
    if not ok:
        raise RuntimeError(f"保存图片失败: {output_path}")

    _print_summary(keys, regions, rects)
    print(f"[OK] 已保存 ROI 可视化图: {output_path}")
    print(f"[INFO] {source_desc}, origin={region_origin}")

    if args.show:
        win_name = "ROI Debug Viewer (press any key to close)"
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.imshow(win_name, overlay)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

