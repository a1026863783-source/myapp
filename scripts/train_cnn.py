#!/usr/bin/env python3
"""Train a lightweight CNN card classifier from folder-style dataset.

Dataset format:
    dataset/
      3/*.png
      4/*.png
      ...
      D/*.png
      X/*.png

This script is designed for existing 32x32 binary card crops collected for KNN.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset, random_split
    from torchvision import datasets, transforms
except Exception as exc:  # pragma: no cover - runtime dependency
    raise SystemExit(
        "Missing dependencies: torch / torchvision. Install with:\n"
        "  pip install torch torchvision\n"
        f"Import error: {exc}"
    )


class SimpleCardCNN(nn.Module):
    """Compact CNN for 32x32 single-channel card glyphs."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, int(num_classes)),
        )

    def forward(self, x):  # type: ignore[override]
        x = self.features(x)
        x = self.classifier(x)
        return x


class _TransformView(Dataset):
    """Apply a transform on top of torchvision's class-index dataset."""

    def __init__(self, base: Dataset, transform):
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, label = self.base[index]
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_transforms(norm_size: int, augment: bool):
    common = [
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((norm_size, norm_size)),
    ]
    if augment:
        train_transform = transforms.Compose(
            common
            + [
                transforms.RandomAffine(
                    degrees=5,
                    translate=(0.05, 0.05),
                    scale=(0.90, 1.10),
                ),
                transforms.ToTensor(),
                transforms.RandomErasing(
                    p=0.30,
                    scale=(0.02, 0.10),
                    ratio=(0.3, 3.3),
                    value=0.0,
                ),
            ]
        )
    else:
        train_transform = transforms.Compose(common + [transforms.ToTensor()])

    eval_transform = transforms.Compose(common + [transforms.ToTensor()])
    return train_transform, eval_transform


def _build_loaders(
    dataset_dir: Path,
    norm_size: int,
    batch_size: int,
    num_workers: int,
    val_ratio: float,
    augment: bool,
    seed: int,
) -> Tuple[DataLoader, DataLoader, list]:
    # Use ImageFolder without transform first; we apply train/eval transforms via wrapper.
    base = datasets.ImageFolder(str(dataset_dir), transform=None)
    if len(base) == 0:
        raise RuntimeError(f"Dataset is empty: {dataset_dir}")

    classes = [str(x) for x in base.classes]
    train_tf, eval_tf = _build_transforms(norm_size=norm_size, augment=augment)

    val_count = int(round(len(base) * max(0.0, min(val_ratio, 0.9))))
    if val_count <= 0:
        train_subset = base
        val_subset = base
    elif val_count >= len(base):
        val_count = max(1, len(base) - 1)
        train_count = len(base) - val_count
        generator = torch.Generator().manual_seed(seed)
        train_subset, val_subset = random_split(base, [train_count, val_count], generator=generator)
    else:
        train_count = len(base) - val_count
        generator = torch.Generator().manual_seed(seed)
        train_subset, val_subset = random_split(base, [train_count, val_count], generator=generator)

    train_view = _TransformView(train_subset, train_tf)
    val_view = _TransformView(val_subset, eval_tf)

    train_loader = DataLoader(
        train_view,
        batch_size=max(1, int(batch_size)),
        shuffle=True,
        num_workers=max(0, int(num_workers)),
    )
    val_loader = DataLoader(
        val_view,
        batch_size=max(1, int(batch_size)),
        shuffle=False,
        num_workers=max(0, int(num_workers)),
    )
    return train_loader, val_loader, classes


def _evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += float(loss.item()) * int(labels.size(0))
            preds = torch.argmax(logits, dim=1)
            total += int(labels.size(0))
            correct += int((preds == labels).sum().item())
    avg_loss = (total_loss / total) if total > 0 else 0.0
    acc = (correct / total) if total > 0 else 0.0
    return avg_loss, acc


def main() -> int:
    parser = argparse.ArgumentParser(description="Train CNN card classifier from folder dataset.")
    parser.add_argument("--dataset-dir", default="dataset", help="Dataset root folder.")
    parser.add_argument("--output", default="cnn_model.pth", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Adam learning rate.")
    parser.add_argument("--norm-size", type=int, default=32, help="Input normalization size.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation ratio [0,1).")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--no-augment",
        action="store_true",
        help="Disable data augmentation (for pure overfit baseline).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device, e.g. cpu / cuda / cuda:0.",
    )
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    if not dataset_dir.exists():
        raise SystemExit(f"Dataset directory does not exist: {dataset_dir}")

    _seed_everything(int(args.seed))

    device = torch.device(str(args.device))
    if device.type.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but not available, falling back to CPU.")
        device = torch.device("cpu")

    train_loader, val_loader, classes = _build_loaders(
        dataset_dir=dataset_dir,
        norm_size=max(8, int(args.norm_size)),
        batch_size=max(1, int(args.batch_size)),
        num_workers=max(0, int(args.num_workers)),
        val_ratio=float(args.val_ratio),
        augment=(not bool(args.no_augment)),
        seed=int(args.seed),
    )

    model = SimpleCardCNN(num_classes=len(classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=float(args.lr))

    print(f"[INFO] classes({len(classes)}): {classes}")
    print(
        f"[INFO] train_start: samples_train={len(train_loader.dataset)} "
        f"samples_val={len(val_loader.dataset)} device={device}"
    )

    best_acc = -1.0
    best_state = None
    epochs = max(1, int(args.epochs))
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total = 0
        correct = 0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * int(labels.size(0))
            preds = torch.argmax(logits, dim=1)
            total += int(labels.size(0))
            correct += int((preds == labels).sum().item())

        train_loss = (total_loss / total) if total > 0 else 0.0
        train_acc = (correct / total) if total > 0 else 0.0
        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        print(
            f"[EPOCH {epoch:02d}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc*100:.2f}% "
            f"val_loss={val_loss:.4f} val_acc={val_acc*100:.2f}%"
        )

        if val_acc >= best_acc:
            best_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": classes,
            "norm_size": max(8, int(args.norm_size)),
            "arch": "SimpleCardCNN",
            "best_val_acc": float(best_acc),
        },
        str(out_path),
    )
    print(f"[DONE] saved checkpoint: {out_path} (best_val_acc={best_acc*100:.2f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
