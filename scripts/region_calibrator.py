#!/usr/bin/env python3
"""Interactive region calibration helper with normalized output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

FULL_REGION_KEYS: List[str] = [
    "my_cards",
    "played_left",
    "played_right",
    "played_me",
    "top_cards",
    "system_pass_banner_left",
    "system_pass_banner_right",
    "system_pass_banner_me",
    "landlord_badge_left",
    "landlord_badge_right",
    "landlord_badge_me",
    "buttons",
]

RIVAL_REGION_KEYS: List[str] = [
    "played_left",
    "played_right",
    "system_pass_banner_left",
    "system_pass_banner_right",
    "top_cards",
]

LEFT_PLAYED_REGION_KEYS: List[str] = [
    "played_left",
]

PROFILE_TO_KEYS = {
    "full": FULL_REGION_KEYS,
    "rival": RIVAL_REGION_KEYS,
    "left_played": LEFT_PLAYED_REGION_KEYS,
}


def _clamp_rect(x1: int, y1: int, x2: int, y2: int, width: int, height: int) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))
    left, right = sorted((x1, x2))
    top, bottom = sorted((y1, y2))
    return left, top, right, bottom


def _to_normalized_bottom_left(rect: Tuple[int, int, int, int], width: int, height: int) -> List[float]:
    x1, y1, x2, y2 = rect
    if width <= 0 or height <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [
        round(x1 / width, 4),
        round((height - y2) / height, 4),
        round(x2 / width, 4),
        round((height - y1) / height, 4),
    ]


def _draw_preview(canvas: np.ndarray, regions: Dict[str, Tuple[int, int, int, int]], current: str) -> np.ndarray:
    out = canvas.copy()
    for name, (x1, y1, x2, y2) in regions.items():
        color = (0, 220, 255) if name == current else (120, 200, 120)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            out,
            name,
            (x1 + 4, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    guide = "drag LMB to draw | n:next | p:prev | r:reset current | q:save&quit"
    cv2.putText(out, guide, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def run(image_path: Path, output_path: Path, region_keys: List[str]) -> int:
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"failed to read image: {image_path}")
        return 1

    h, w = img.shape[:2]
    regions: Dict[str, Tuple[int, int, int, int]] = {
        name: (int(0.1 * w), int(0.1 * h), int(0.2 * w), int(0.2 * h))
        for name in region_keys
    }
    idx = 0
    dragging = False
    start = (0, 0)

    window_name = "region-calibrator"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    def on_mouse(event, x, y, _flags, _param):
        nonlocal dragging, start
        key = region_keys[idx]
        if event == cv2.EVENT_LBUTTONDOWN:
            dragging = True
            start = (x, y)
            regions[key] = _clamp_rect(x, y, x, y, w, h)
        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            regions[key] = _clamp_rect(start[0], start[1], x, y, w, h)
        elif event == cv2.EVENT_LBUTTONUP and dragging:
            dragging = False
            regions[key] = _clamp_rect(start[0], start[1], x, y, w, h)

    cv2.setMouseCallback(window_name, on_mouse)

    while True:
        current = region_keys[idx]
        preview = _draw_preview(img, regions, current)
        cv2.imshow(window_name, preview)
        key = cv2.waitKey(30) & 0xFF

        if key == ord("n"):
            idx = (idx + 1) % len(region_keys)
        elif key == ord("p"):
            idx = (idx - 1) % len(region_keys)
        elif key == ord("r"):
            regions[current] = (int(0.1 * w), int(0.1 * h), int(0.2 * w), int(0.2 * h))
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()

    out = {
        "image": str(image_path),
        "region_origin": "bottom_left",
        "regions_px": {name: list(rect) for name, rect in regions.items()},
        "regions_norm": {name: _to_normalized_bottom_left(rect, w, h) for name, rect in regions.items()},
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"saved: {output_path}")
    print("normalized regions:")
    for name in region_keys:
        print(f"{name}: {out['regions_norm'][name]}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Interactive region calibration tool")
    parser.add_argument("--image", required=True, help="Screenshot path used for calibration")
    parser.add_argument(
        "--output",
        default="",
        help="Output JSON path",
    )
    parser.add_argument(
        "--profile",
        choices=("full", "rival", "left_played"),
        default="full",
        help="Calibration profile: full=all, rival=left/right play+pass+bottom, left_played=only left played area",
    )
    args = parser.parse_args()
    profile = str(args.profile).strip().lower()
    region_keys = PROFILE_TO_KEYS.get(profile, FULL_REGION_KEYS)
    output = str(args.output or "").strip()
    if not output:
        output = (
            "templates/_calibration/regions.json"
            if profile == "full"
            else (
                "templates/_calibration/rival_regions.json"
                if profile == "rival"
                else "templates/_calibration/regions.json"
            )
        )
    return run(Path(args.image), Path(output), region_keys)


if __name__ == "__main__":
    raise SystemExit(main())
