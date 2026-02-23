#!/usr/bin/env python3
"""Convert YOLO detection labels to folder-style classification dataset.

Default output format matches this project's KNN/CNN training dataset style:
    dataset_out/
      3/*.png
      4/*.png
      ...
      D/*.png   (big joker)
      X/*.png   (small joker)
"""

from __future__ import annotations

import argparse
import ast
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np


DEFAULT_CLASS_MAP: Dict[str, str] = {
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
    "10": "10",
    "j": "J",
    "q": "Q",
    "k": "K",
    "a": "A",
    "2": "2",
    "joker_black": "X",
    "black_joker": "X",
    "small_joker": "X",
    "joker_small": "X",
    "x": "X",
    "joker_red": "D",
    "red_joker": "D",
    "big_joker": "D",
    "joker_big": "D",
    "d": "D",
}

_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# HSV masks aligned with core/knn_engine.py and scripts/knn_collector.py.
_HSV_DARK_LOWER = np.array([0, 0, 0])
_HSV_DARK_UPPER = np.array([180, 255, 130])
_HSV_RED1_LOWER = np.array([0, 80, 100])
_HSV_RED1_UPPER = np.array([10, 255, 255])
_HSV_RED2_LOWER = np.array([170, 80, 100])
_HSV_RED2_UPPER = np.array([180, 255, 255])


def _normalize_name(name: str) -> str:
    return str(name).strip().replace("-", "_").replace(" ", "_").lower()


def _parse_names_from_data_yaml(path: Path) -> List[str]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    # Case A: names: ['a', 'b', ...]
    for raw in lines:
        line = raw.strip()
        if not line.startswith("names:"):
            continue
        _, _, rest = line.partition(":")
        rest = rest.strip()
        if rest.startswith("["):
            try:
                parsed = ast.literal_eval(rest)
            except Exception as exc:  # pragma: no cover - defensive parsing
                raise RuntimeError(f"Failed parsing names list in {path}: {exc}") from exc
            if isinstance(parsed, list) and parsed:
                return [str(x) for x in parsed]

    # Case B: names:
    #   - a
    #   - b
    names: List[str] = []
    in_names_block = False
    base_indent = 0
    for raw in lines:
        if not in_names_block:
            if raw.strip().startswith("names:"):
                in_names_block = True
                base_indent = len(raw) - len(raw.lstrip(" "))
            continue

        if not raw.strip():
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if indent <= base_indent and not raw.lstrip(" ").startswith("- "):
            break
        stripped = raw.strip()
        if stripped.startswith("- "):
            names.append(stripped[2:].strip().strip("'\""))

    if names:
        return names
    raise RuntimeError(f"Cannot parse class names from {path}")


def _find_image_for_label(stem: str, images_dir: Path) -> Optional[Path]:
    for ext in _IMAGE_EXTS:
        p = images_dir / f"{stem}{ext}"
        if p.exists():
            return p
    return None


def _to_xyxy(
    x_center: float,
    y_center: float,
    box_w: float,
    box_h: float,
    img_w: int,
    img_h: int,
    expand_ratio: float,
) -> Tuple[int, int, int, int]:
    cx = x_center * img_w
    cy = y_center * img_h
    bw = box_w * img_w
    bh = box_h * img_h

    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0

    if expand_ratio > 0.0:
        dx = bw * expand_ratio
        dy = bh * expand_ratio
        x1 -= dx
        y1 -= dy
        x2 += dx
        y2 += dy

    ix1 = max(0, int(round(x1)))
    iy1 = max(0, int(round(y1)))
    ix2 = min(int(img_w), int(round(x2)))
    iy2 = min(int(img_h), int(round(y2)))
    return ix1, iy1, ix2, iy2


def _preprocess_crop(crop_bgr: np.ndarray, mode: str, norm_size: int) -> np.ndarray:
    mode = str(mode).strip().lower()
    if mode == "color":
        if crop_bgr.shape[:2] != (norm_size, norm_size):
            crop_bgr = cv2.resize(crop_bgr, (norm_size, norm_size), interpolation=cv2.INTER_AREA)
        return crop_bgr

    if mode == "gray":
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        if gray.shape[:2] != (norm_size, norm_size):
            gray = cv2.resize(gray, (norm_size, norm_size), interpolation=cv2.INTER_AREA)
        return gray

    # Default: binary mode for compatibility with existing KNN/CNN dataset style.
    hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)
    mask_dark = cv2.inRange(hsv, _HSV_DARK_LOWER, _HSV_DARK_UPPER)
    mask_red1 = cv2.inRange(hsv, _HSV_RED1_LOWER, _HSV_RED1_UPPER)
    mask_red2 = cv2.inRange(hsv, _HSV_RED2_LOWER, _HSV_RED2_UPPER)
    mask = mask_dark | mask_red1 | mask_red2
    mask = cv2.dilate(mask, np.ones((2, 2), np.uint8), iterations=1)
    if mask.shape[:2] != (norm_size, norm_size):
        mask = cv2.resize(mask, (norm_size, norm_size), interpolation=cv2.INTER_NEAREST)
    return mask


def _iter_label_lines(path: Path) -> Iterable[Tuple[int, float, float, float, float]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    for idx, raw in enumerate(text.splitlines()):
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])
        except Exception:
            continue
        yield idx, cls, xc, yc, bw, bh


def _resolve_target_label(
    source_label: str,
    class_map: Dict[str, str],
    keep_unmapped: bool,
) -> Optional[str]:
    key = _normalize_name(source_label)
    if key in class_map:
        return class_map[key]
    if keep_unmapped:
        return source_label
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert YOLO labels to folder-style dataset.")
    parser.add_argument(
        "--yolo-dir",
        default="Poker-Detection.v10i.yolov8",
        help="YOLO dataset root containing data.yaml and split folders.",
    )
    parser.add_argument(
        "--output-dir",
        default="dataset_yolo_cards",
        help="Output dataset root in ImageFolder style.",
    )
    parser.add_argument(
        "--splits",
        default="train,valid,test",
        help="Comma-separated split names to convert.",
    )
    parser.add_argument(
        "--mode",
        choices=("binary", "gray", "color"),
        default="binary",
        help="Crop preprocessing mode.",
    )
    parser.add_argument(
        "--norm-size",
        type=int,
        default=32,
        help="Output sample width/height.",
    )
    parser.add_argument(
        "--expand-ratio",
        type=float,
        default=0.04,
        help="Expand bbox by this ratio of its own size before cropping.",
    )
    parser.add_argument(
        "--min-side",
        type=int,
        default=4,
        help="Drop crops with width/height smaller than this value.",
    )
    parser.add_argument(
        "--keep-unmapped",
        action="store_true",
        help="Keep unmapped source classes as-is (otherwise skip).",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete output directory before conversion.",
    )
    args = parser.parse_args()

    yolo_dir = Path(args.yolo_dir)
    output_dir = Path(args.output_dir)
    norm_size = max(8, int(args.norm_size))
    expand_ratio = max(0.0, float(args.expand_ratio))
    min_side = max(1, int(args.min_side))

    data_yaml = yolo_dir / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")

    class_names = _parse_names_from_data_yaml(data_yaml)
    class_map = {k: v for k, v in DEFAULT_CLASS_MAP.items()}

    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    if not splits:
        raise SystemExit("No valid splits provided.")

    if args.clean_output and output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_saved = 0
    total_skipped_unmapped = 0
    total_skipped_small = 0
    total_bad_image = 0
    total_bad_label = 0
    per_class = Counter()
    per_split = Counter()
    split_class_counter: Dict[str, Counter] = defaultdict(Counter)

    for split in splits:
        images_dir = yolo_dir / split / "images"
        labels_dir = yolo_dir / split / "labels"
        if not labels_dir.exists():
            print(f"[WARN] split={split} labels dir not found: {labels_dir}")
            continue
        if not images_dir.exists():
            print(f"[WARN] split={split} images dir not found: {images_dir}")
            continue

        label_files = sorted(labels_dir.glob("*.txt"))
        if not label_files:
            print(f"[WARN] split={split} no label files in {labels_dir}")
            continue

        for label_file in label_files:
            image_path = _find_image_for_label(label_file.stem, images_dir)
            if image_path is None:
                total_bad_image += 1
                continue
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None or image.size == 0:
                total_bad_image += 1
                continue
            img_h, img_w = image.shape[:2]

            for line_idx, cls_idx, xc, yc, bw, bh in _iter_label_lines(label_file):
                if cls_idx < 0 or cls_idx >= len(class_names):
                    total_bad_label += 1
                    continue

                src_label = class_names[cls_idx]
                target_label = _resolve_target_label(
                    source_label=src_label,
                    class_map=class_map,
                    keep_unmapped=bool(args.keep_unmapped),
                )
                if not target_label:
                    total_skipped_unmapped += 1
                    continue

                x1, y1, x2, y2 = _to_xyxy(
                    x_center=xc,
                    y_center=yc,
                    box_w=bw,
                    box_h=bh,
                    img_w=img_w,
                    img_h=img_h,
                    expand_ratio=expand_ratio,
                )
                if (x2 - x1) < min_side or (y2 - y1) < min_side:
                    total_skipped_small += 1
                    continue

                crop = image[y1:y2, x1:x2]
                if crop.size == 0:
                    total_skipped_small += 1
                    continue

                out_img = _preprocess_crop(crop, mode=args.mode, norm_size=norm_size)
                class_dir = output_dir / str(target_label)
                class_dir.mkdir(parents=True, exist_ok=True)

                # Include split and bbox index to keep names unique and traceable.
                out_name = (
                    f"{split}_{label_file.stem}_ln{line_idx:02d}_c{cls_idx}"
                    f"_x{x1}_y{y1}_w{x2-x1}_h{y2-y1}.png"
                )
                out_path = class_dir / out_name
                ok = cv2.imwrite(str(out_path), out_img)
                if not ok:
                    total_bad_image += 1
                    continue

                total_saved += 1
                per_class[target_label] += 1
                per_split[split] += 1
                split_class_counter[split][target_label] += 1

    print("=== Conversion Done ===")
    print(f"yolo_dir={yolo_dir}")
    print(f"output_dir={output_dir}")
    print(f"mode={args.mode} norm_size={norm_size}")
    print(f"saved={total_saved}")
    print(f"skipped_unmapped={total_skipped_unmapped}")
    print(f"skipped_small={total_skipped_small}")
    print(f"bad_image_or_io={total_bad_image}")
    print(f"bad_label={total_bad_label}")

    print("\n[Saved Per Split]")
    for split in splits:
        print(f"  {split}: {int(per_split.get(split, 0))}")

    print("\n[Saved Per Class]")
    for cls, count in sorted(per_class.items(), key=lambda x: x[0]):
        print(f"  {cls}: {count}")

    print("\n[Saved Per Split/Class]")
    for split in splits:
        counter = split_class_counter.get(split, Counter())
        if not counter:
            continue
        summary = ", ".join(f"{k}:{v}" for k, v in sorted(counter.items(), key=lambda x: x[0]))
        print(f"  {split}: {summary}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
