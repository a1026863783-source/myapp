import argparse
import sys
import os
import time
import json
import shutil
import random
from collections import Counter
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import mss
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from core.cnn_engine import SimpleCardCNN

# Configuration
DATASET_DIR = Path("datasets/bottom_cards")
RAW_DIR = DATASET_DIR / "raw"
LABELED_DIR = DATASET_DIR / "labeled"
MODEL_PATH = "dipai_cnn.pth"
CONFIG_PATH = "config.json"
MIN_SAMPLES_PER_CLASS = 2

COLORS = {
    "info": (255, 255, 0),
    "success": (0, 255, 0),
    "warning": (0, 0, 255),
    "text": (255, 255, 255)
}

def ensure_dirs():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    LABELED_DIR.mkdir(parents=True, exist_ok=True)

def load_config():
    if not os.path.exists(CONFIG_PATH):
        print(f"Error: {CONFIG_PATH} not found.")
        sys.exit(1)
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_config(cfg):
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"Error saving config: {e}")

from core.window_manager import WindowManager

def get_region_rect(w, h, region_norm, origin="bottom_left"):
    """Convert normalized region to pixel coordinates relative to (w, h)."""
    x1_n, y1_n, x2_n, y2_n = region_norm
    
    # Calculate pixel coords
    left = int(x1_n * w)
    right = int(x2_n * w)
    
    if origin == "bottom_left":
        top = int((1.0 - y2_n) * h)
        bottom = int((1.0 - y1_n) * h)
    else:
        top = int(y1_n * h)
        bottom = int(y2_n * h)
        
    return {
        "left": left,
        "top": top,
        "width": right - left,
        "height": bottom - top
    }

# Augmentation Pipeline
def get_train_transforms(size=32):
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((size + 4, size + 4)),  # Resize slightly larger for crop
        transforms.RandomCrop(size),             # Random crop back to target size (shift)
        transforms.RandomRotation(5),            # Slight rotation (-5 to 5 deg)
        transforms.ColorJitter(brightness=0.3, contrast=0.3), # Handle faint/masked cards
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
    ])

def capture_mode():
    ensure_dirs()
    cfg = load_config()
    recog = cfg.get("recognition", {})
    region = recog.get("top_cards_region")
    origin = recog.get("region_origin", "bottom_left")
    
    # Ensure padding config exists
    if "bottom_cards_inner_padding" not in recog:
        recog["bottom_cards_inner_padding"] = {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
    padding = recog["bottom_cards_inner_padding"]

    if not region:
        print("Error: 'top_cards_region' not found in config.")
        return

    print("=== Collection Mode ===")
    print("Searching for game window...")
    
    try:
        wm = WindowManager(cfg)
        if not wm.find_window():
            print(f"Game window '{wm.window_name}' not found!")
            print("Please open the game and try again.")
            return
    except Exception as e:
        print(f"Window Manager Error: {e}")
        return

    print(f"Found: {wm.window_name}")
    print("1. GREEN BOX: Global ROI (Set in config)")
    print("2. CYAN BOX: Actual Capture Area (Adjustable)")
    print("--- Controls ---")
    print(" [W / S]       Adjust TOP padding")
    print(" [UP / DOWN]   Adjust BOTTOM padding")
    print(" [C]           Capture")
    print(" [Q]           Quit")
    print("NOTE: Click on the 'Collector' window to ensure it has focus!")
    print("----------------")

    with mss.mss() as sct:
        while True:
            # Update window position
            if not wm.is_window_ready():
                 if not wm.find_window():
                     print("Lost game window...")
                     time.sleep(1)
                     continue
            
            rect = wm.get_client_rect()
            w = rect[2] - rect[0]
            h = rect[3] - rect[1]
            
            if w < 100 or h < 100:
                print("Window too small/minimized")
                time.sleep(0.5)
                continue

            monitor = {"top": rect[1], "left": rect[0], "width": w, "height": h}
            
            try:
                scr = sct.grab(monitor)
            except Exception:
                continue
                
            img = np.array(scr)
            img_vis = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            
            # Calculate Global ROI
            roi = get_region_rect(w, h, region, origin)
            
            # Draw Global ROI (Green)
            rx = roi["left"]
            ry = roi["top"]
            rw = roi["width"]
            rh = roi["height"]
            
            cv2.rectangle(img_vis, (rx, ry), (rx + rw, ry + rh), (0, 255, 0), 2)
            
            # Visualize Individual Cards (Cyan)
            card_w = rw // 3
            for i in range(3):
                cx = rx + i * card_w
                cy = ry
                cw = card_w
                ch = rh
                
                # Apply Padding
                py1 = int(ch * padding['top'])
                py2 = int(ch * padding['bottom'])
                px1 = int(cw * padding['left'])
                px2 = int(cw * padding['right'])
                
                sx = cx + px1
                sy = cy + py1
                sw = cw - px1 - px2
                sh = ch - py1 - py2
                
                if sw > 0 and sh > 0:
                    cv2.rectangle(img_vis, (sx, sy), (sx + sw, sy + sh), (255, 255, 0), 1)

            # Info Overlay
            info_str = f"Top:{padding['top']:.3f} Bot:{padding['bottom']:.3f}"
            cv2.putText(img_vis, info_str, (rx, ry - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow("Collector - Game Window", img_vis)
            
            # Use waitKeyEx to capture Arrow Keys
            key = cv2.waitKeyEx(30)
            if key != -1:
                print(f"Key pressed: {key}")
            
            if key == 27 or key == ord('q'): # ESC or q
                break
            
            # Adjustments
            dirty = False
            step = 0.005
            
            if key == ord('w'): # Top Decrease -> Padding Decrease? No wait.
                # Previous logic:
                # W -> Move Top Edge UP -> Padding DECREASE
                padding['top'] = max(padding['top'] - step, 0.0)
                dirty = True
            elif key == ord('s'): # S -> Move Top Edge DOWN -> Padding INCREASE
                padding['top'] = min(padding['top'] + step, 0.5)
                dirty = True
            elif key == 2490368: # Arrow UP -> Move Bottom Edge UP -> Padding INCREASE
                padding['bottom'] = min(padding['bottom'] + step, 0.5)
                dirty = True
            elif key == 2621440: # Arrow DOWN -> Move Bottom Edge DOWN -> Padding DECREASE
                padding['bottom'] = max(padding['bottom'] - step, 0.0)
                dirty = True
                
            if dirty:
                recog["bottom_cards_inner_padding"] = padding
                save_config(cfg)
                
            if key == ord('c'):
                # Crop ROI
                img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                crop_img = img_bgr[ry:ry+rh, rx:rx+rw]
                if crop_img.size == 0: continue

                # Split and Save
                ch_total, cw_total = crop_img.shape[:2]
                card_w = cw_total // 3
                timestamp = int(time.time() * 1000)
                
                for i in range(3):
                    x_start = i * card_w
                    x_end = (i + 1) * card_w
                    if x_end <= x_start: continue
                    
                    # Base extraction
                    sub = crop_img[:, x_start:x_end]
                    sh, sw = sub.shape[:2]
                    
                    # Apply sub-padding
                    py1 = int(sh * padding['top'])
                    py2 = int(sh * padding['bottom'])
                    px1 = int(sw * padding['left'])
                    px2 = int(sw * padding['right'])
                    
                    # Validation
                    if (py1 + py2) >= sh or (px1 + px2) >= sw:
                        print("Warning: Padding too large, skipping crop.")
                        continue
                        
                    final_card = sub[py1:sh-py2, px1:sw-px2]
                    
                    fname = f"{timestamp}_{i}.png"
                    cv2.imwrite(str(RAW_DIR / fname), final_card)
                    print(f"Saved {fname}")

                # Feedback
                cv2.putText(img_vis, "CAPTURED!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Collector - Game Window", img_vis)
                cv2.waitKey(100)

    cv2.destroyAllWindows()

def labeling_mode():
    ensure_dirs()
    files = list(RAW_DIR.glob("*.png"))
    if not files:
        print("No raw images found. Run collection mode first.")
        return

    print("=== Labeling Mode ===")
    print("Keys:")
    print("  3-9, 0(10), j, q, k, a, 2")
    print("  x: Small Joker (Xiao Wang)")
    print("  d: Big Joker (Da Wang)")
    print("  Space: Skip / Delete (if bad image)")
    print("  Esc: Quit")

    mappings = {
        '0': '10', '1': 'A', '3': '3', '4': '4', '5': '5', '6': '6', '7': '7', 
        '8': '8', '9': '9', 'j': 'J', 'q': 'Q', 'k': 'K', 'a': 'A', '2': '2',
        'x': '小王', 'd': '大王'
    }

    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            continue

        scale = 4.0
        display_img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        
        while True:
            cv2.imshow("Labeler", display_img)
            key = cv2.waitKey(0) & 0xFF
            
            if key == 27: # Esc
                cv2.destroyAllWindows()
                return
            
            if key == 32: # Space - Delete/Skip
                os.remove(f)
                print(f"Deleted {f.name}")
                break
            
            char = chr(key).lower()
            if char in mappings:
                label = mappings[char]
                target_dir = LABELED_DIR / label
                target_dir.mkdir(exist_ok=True)
                shutil.move(str(f), str(target_dir / f.name))
                print(f"Labeled {f.name} -> {label}")
                break
            
    print("No more files.")
    cv2.destroyAllWindows()

class CardDataset(Dataset):
    def __init__(self, root_dir, size=32, transform=None):
        self.samples = []
        self.class_to_idx = {}
        self.classes = sorted([d.name for d in root_dir.iterdir() if d.is_dir()])
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}
        self.size = size
        self.transform = transform
        
        for cls_name in self.classes:
            cls_dir = root_dir / cls_name
            for img_path in cls_dir.glob("*.png"):
                self.samples.append((str(img_path), self.class_to_idx[cls_name]))

        print(f"Found {len(self.samples)} images across {len(self.classes)} classes: {self.classes}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = cv2.imread(path)
        if img is None:
            return torch.zeros((1, self.size, self.size)), label
            
        # Convert BGR to RGB for PIL
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            t_img = self.transform(img)
        else:
            img = cv2.resize(img, (self.size, self.size))
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            t_img = torch.from_numpy(gray).float() / 255.0
            t_img = t_img.unsqueeze(0)
        
        return t_img, label

def train_mode():
    if not LABELED_DIR.exists() or not any(LABELED_DIR.iterdir()):
        print("No labeled data found.")
        return

    # Use augmentation
    transform = get_train_transforms(size=32)
    dataset = CardDataset(LABELED_DIR, size=32, transform=transform)
    
    if len(dataset) == 0:
        print("Dataset empty.")
        return

    # Guard against highly imbalanced/empty classes producing unstable models.
    idx_to_class = {idx: cls_name for cls_name, idx in dataset.class_to_idx.items()}
    class_counts: Counter[str] = Counter()
    for _, label_idx in dataset.samples:
        class_name = idx_to_class.get(int(label_idx), "")
        if class_name:
            class_counts[class_name] += 1

    print("Class distribution:")
    for cls_name in dataset.classes:
        print(f"  {cls_name}: {class_counts.get(cls_name, 0)}")

    insufficient = [
        (cls_name, class_counts.get(cls_name, 0))
        for cls_name in dataset.classes
        if class_counts.get(cls_name, 0) < MIN_SAMPLES_PER_CLASS
    ]
    if insufficient:
        print(
            f"Error: insufficient samples detected (need >= {MIN_SAMPLES_PER_CLASS} per class)."
        )
        print(
            "Please collect more samples for: "
            + ", ".join(f"{cls}({cnt})" for cls, cnt in insufficient)
        )
        return
        
    loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device} with Augmentation (Shift, Rotate, Brightness, Contrast)")
    
    model = SimpleCardCNN(num_classes=len(dataset.classes))
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 50
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
        print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss/len(loader):.4f}, Acc: {100*correct/total:.2f}%")

    print(f"Saving model to {MODEL_PATH}...")
    state = {
        "model_state": model.state_dict(),
        "classes": dataset.classes,
        "norm_size": 32
    }
    torch.save(state, MODEL_PATH)
    print("Done.")

def main():
    parser = argparse.ArgumentParser(description="Dedicated Bottom Card CNN Tool")
    parser.add_argument("mode", choices=["collect", "label", "train"], help="Operation mode")
    args = parser.parse_args()

    if args.mode == "collect":
        capture_mode()
    elif args.mode == "label":
        labeling_mode()
    elif args.mode == "train":
        train_mode()

if __name__ == "__main__":
    main()
