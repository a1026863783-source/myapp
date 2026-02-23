#!/usr/bin/env python3
"""Remap a downloaded YOLO dataset to this project's label conventions.

Input example:
  Poker-Detection.v10i.yolov8/
    data.yaml
    train|valid|test/{images,labels}

Output example:
  dataset_yolo_project/
    data.yaml
    train|valid|test/{images,labels}
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import yaml


_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_DEFAULT_CLASS_MAP: Dict[str, str] = {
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
    "landlord": "landlord_badge",
    "call": "call_landlord",
    "pass": "pass",
    "play": "play",
    "discard": "discard",
}

_PREFERRED_TARGET_ORDER: List[str] = [
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "10",
    "J",
    "Q",
    "K",
    "A",
    "2",
    "X",
    "D",
    "landlord_badge",
    "call_landlord",
    "pass",
    "play",
    "discard",
]

_BUTTON_CLASSES = {"call_landlord", "pass", "play", "discard"}


def _normalize_name(name: str) -> str:
    return str(name).strip().replace("-", "_").replace(" ", "_").lower()


def _load_names_from_data_yaml(path: Path) -> List[str]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    names = data.get("names")
    if isinstance(names, list):
        return [str(x) for x in names]
    if isinstance(names, dict):
        items: List[Tuple[int, str]] = []
        for key, value in names.items():
            try:
                idx = int(key)
            except Exception:
                continue
            items.append((idx, str(value)))
        items.sort(key=lambda x: x[0])
        return [v for _, v in items]
    raise RuntimeError(f"Unsupported 'names' format in {path}")


def _load_class_map(file_path: Optional[Path]) -> Dict[str, str]:
    mapping = {k: v for k, v in _DEFAULT_CLASS_MAP.items()}
    if file_path is None:
        return mapping
    custom = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(custom, dict):
        raise RuntimeError(f"Class map must be a JSON object: {file_path}")
    for key, value in custom.items():
        mapping[_normalize_name(str(key))] = str(value).strip()
    return mapping


def _find_image_for_label(stem: str, images_dir: Path) -> Optional[Path]:
    for ext in _IMAGE_EXTS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def _iter_label_rows(path: Path) -> Iterable[Tuple[int, float, float, float, float]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        try:
            cls_idx = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])
        except Exception:
            continue
        yield cls_idx, xc, yc, bw, bh


def _target_names_order(used_names: List[str]) -> List[str]:
    used_set = set(used_names)
    ordered: List[str] = [name for name in _PREFERRED_TARGET_ORDER if name in used_set]
    tail = sorted(name for name in used_set if name not in set(ordered))
    ordered.extend(tail)
    return ordered


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare YOLO dataset for this project.")
    parser.add_argument(
        "--src-dir",
        default="Poker-Detection.v10i.yolov8",
        help="Source YOLO dataset root.",
    )
    parser.add_argument(
        "--out-dir",
        default="dataset_yolo_project",
        help="Output YOLO dataset root with remapped labels.",
    )
    parser.add_argument(
        "--splits",
        default="train,valid,test",
        help="Comma-separated split names.",
    )
    parser.add_argument(
        "--class-map-file",
        default="",
        help="Optional JSON file to override/add source->target class mapping.",
    )
    parser.add_argument(
        "--keep-unmapped",
        action="store_true",
        help="Keep unmapped classes using source names.",
    )
    parser.add_argument(
        "--copy-empty-labels",
        action="store_true",
        help="Write empty label files when a source image has no kept boxes.",
    )
    parser.add_argument(
        "--clean-output",
        action="store_true",
        help="Delete out-dir before writing.",
    )
    parser.add_argument(
        "--cards-only",
        action="store_true",
        help="Only keep card/joker/landlord classes, drop button classes.",
    )
    args = parser.parse_args()

    src_dir = Path(args.src_dir)
    out_dir = Path(args.out_dir)
    data_yaml = src_dir / "data.yaml"
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml not found: {data_yaml}")

    class_map_file = Path(args.class_map_file) if str(args.class_map_file).strip() else None
    if class_map_file is not None and not class_map_file.exists():
        raise SystemExit(f"class map file not found: {class_map_file}")
    class_map = _load_class_map(class_map_file)

    src_names = _load_names_from_data_yaml(data_yaml)
    splits = [s.strip() for s in str(args.splits).split(",") if s.strip()]
    if not splits:
        raise SystemExit("No valid splits provided.")

    if args.clean_output and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: List[Dict] = []
    used_targets: List[str] = []
    stats = Counter()
    per_class = Counter()
    per_split = Counter()
    split_class = defaultdict(Counter)

    for split in splits:
        labels_dir = src_dir / split / "labels"
        images_dir = src_dir / split / "images"
        if not labels_dir.exists() or not images_dir.exists():
            print(f"[WARN] skip split={split}: missing images/labels folder")
            continue

        for label_file in sorted(labels_dir.glob("*.txt")):
            stats["label_files"] += 1
            image_path = _find_image_for_label(label_file.stem, images_dir)
            if image_path is None:
                stats["missing_image"] += 1
                continue

            mapped_rows: List[Tuple[str, float, float, float, float]] = []
            for cls_idx, xc, yc, bw, bh in _iter_label_rows(label_file):
                if cls_idx < 0 or cls_idx >= len(src_names):
                    stats["bad_class_index"] += 1
                    continue
                src_name = src_names[cls_idx]
                mapped_name = class_map.get(_normalize_name(src_name))
                if not mapped_name:
                    if args.keep_unmapped:
                        mapped_name = str(src_name).strip()
                    else:
                        stats["skipped_unmapped"] += 1
                        continue
                if args.cards_only and mapped_name in _BUTTON_CLASSES:
                    stats["skipped_button"] += 1
                    continue
                mapped_rows.append((mapped_name, xc, yc, bw, bh))
                used_targets.append(mapped_name)
                per_class[mapped_name] += 1
                per_split[split] += 1
                split_class[split][mapped_name] += 1

            stats["images_total"] += 1
            if mapped_rows:
                stats["images_with_labels"] += 1
            else:
                stats["images_empty_after_map"] += 1

            records.append(
                {
                    "split": split,
                    "image_path": image_path,
                    "label_stem": label_file.stem,
                    "rows": mapped_rows,
                }
            )

    target_names = _target_names_order(used_targets)
    if not target_names:
        raise SystemExit("No target labels produced. Check mapping/splits.")

    target_to_id = {name: idx for idx, name in enumerate(target_names)}

    for split in splits:
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)

    for rec in records:
        split = str(rec["split"])
        image_path = Path(rec["image_path"])
        rows = list(rec["rows"])

        out_image = out_dir / split / "images" / image_path.name
        shutil.copy2(image_path, out_image)
        stats["images_copied"] += 1

        out_label = out_dir / split / "labels" / f"{rec['label_stem']}.txt"
        if rows or args.copy_empty_labels:
            with out_label.open("w", encoding="utf-8") as f:
                for mapped_name, xc, yc, bw, bh in rows:
                    cls_id = target_to_id[mapped_name]
                    f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            stats["labels_written"] += 1

    # Use project-relative dataset root for cross-platform compatibility (WSL + Windows).
    dataset_root_name = out_dir.name
    out_data = {
        "path": dataset_root_name,
        "train": "train/images",
        "val": "valid/images" if "valid" in splits else "val/images",
        "test": "test/images" if "test" in splits else "",
        "nc": len(target_names),
        "names": target_names,
    }
    if "valid" not in splits and "val" in splits:
        out_data["val"] = "val/images"
    if "test" not in splits:
        out_data.pop("test", None)

    with (out_dir / "data.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump(out_data, f, sort_keys=False, allow_unicode=False)

    print("=== YOLO Dataset Prepared ===")
    print(f"src_dir={src_dir}")
    print(f"out_dir={out_dir}")
    print(f"splits={splits}")
    print(f"classes={len(target_names)}")
    print(f"target_names={target_names}")
    print("\n[Stats]")
    for key in sorted(stats.keys()):
        print(f"  {key}: {int(stats[key])}")

    print("\n[Per Split]")
    for split in splits:
        print(f"  {split}: {int(per_split.get(split, 0))}")

    print("\n[Per Class]")
    for name in target_names:
        print(f"  {name}: {int(per_class.get(name, 0))}")

    print("\n[Per Split/Class]")
    for split in splits:
        counter = split_class.get(split, Counter())
        if not counter:
            continue
        summary = ", ".join(f"{k}:{v}" for k, v in sorted(counter.items(), key=lambda x: x[0]))
        print(f"  {split}: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
