#!/usr/bin/env python3
"""Train a YOLO model on the project-adapted dataset."""

from __future__ import annotations

import argparse
from pathlib import Path


def _require_ultralytics():
    try:
        from ultralytics import YOLO  # type: ignore
    except Exception as exc:
        raise SystemExit(
            "ultralytics is required for YOLO training.\n"
            "Install with: python3 -m pip install ultralytics"
        ) from exc
    return YOLO


def main() -> int:
    parser = argparse.ArgumentParser(description="Train YOLO for this project.")
    parser.add_argument(
        "--data",
        default="dataset_yolo_project/data.yaml",
        help="Path to data.yaml for YOLO training.",
    )
    parser.add_argument(
        "--weights",
        default="yolov8n.pt",
        help="Base pretrained model or existing checkpoint.",
    )
    parser.add_argument("--epochs", type=int, default=80, help="Training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Input size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Training device, e.g. cpu / 0 / 0,1",
    )
    parser.add_argument("--workers", type=int, default=4, help="Dataloader workers.")
    parser.add_argument("--patience", type=int, default=30, help="Early-stop patience.")
    parser.add_argument(
        "--project",
        default="runs/yolo",
        help="Ultralytics project output directory.",
    )
    parser.add_argument(
        "--name",
        default="project_adapted",
        help="Ultralytics run name.",
    )
    parser.add_argument(
        "--export-onnx",
        action="store_true",
        help="Export best checkpoint to ONNX after training.",
    )
    args = parser.parse_args()

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise SystemExit(f"Training data yaml not found: {data_yaml}")
    project_dir = Path(args.project)
    if not project_dir.is_absolute():
        project_dir = Path.cwd() / project_dir

    YOLO = _require_ultralytics()

    model = YOLO(args.weights)
    model.train(
        data=str(data_yaml),
        epochs=max(1, int(args.epochs)),
        imgsz=max(64, int(args.imgsz)),
        batch=max(1, int(args.batch)),
        device=str(args.device),
        workers=max(0, int(args.workers)),
        patience=max(0, int(args.patience)),
        project=str(project_dir),
        name=str(args.name),
    )

    best_path: Path | None = None
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        best = getattr(trainer, "best", None)
        if best:
            best_path = Path(str(best))

    if best_path and best_path.exists():
        print(f"[OK] best checkpoint: {best_path}")
        if args.export_onnx:
            best_model = YOLO(str(best_path))
            export_path = best_model.export(format="onnx", opset=12, simplify=True)
            print(f"[OK] exported onnx: {export_path}")
    else:
        print("[WARN] best checkpoint path not found from trainer output.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
