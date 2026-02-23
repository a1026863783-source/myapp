"""Capture game screenshot, run YOLO detection, annotate regions and save."""
import json, sys, os, time
import cv2
import numpy as np

os.chdir(os.path.dirname(os.path.abspath(__file__)))

config = json.load(open("config.json", encoding="utf-8"))
recog_cfg = config.get("recognition", {})

# Load YOLO
from core.yolo_engine import YOLOEngine
engine = YOLOEngine(
    model_path=recog_cfg.get("yolo_model_path", "runs/yolo/cards_only_gpu/weights/best.pt"),
    device="cpu",
    conf_threshold=float(recog_cfg.get("yolo_conf_threshold", 0.35)),
    iou_threshold=float(recog_cfg.get("yolo_iou_threshold", 0.30)),
)

# Capture
from core.window_manager import WindowManager
wm = WindowManager(config)
screenshot = wm.capture_window()
if screenshot is None:
    print("ERROR: 无法截取游戏窗口")
    sys.exit(1)

img = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
h, w = img.shape[:2]
print(f"截图尺寸: {w}x{h}")

# Run YOLO on full image
all_dets = engine._detect_full_image(img)
print(f"\n=== YOLO 全图检测: {len(all_dets)} 个目标 ===")
for d in all_dets:
    print(f"  {d['value']:12s} conf={d['confidence']:.3f} pos={d['position']} bbox={d['bbox']}")

# Draw all detections on image
annotated = img.copy()
for d in all_dets:
    bx, by, bw, bh = d["bbox"]
    color = (0, 255, 0) if d["value"] != "landlord_badge" else (0, 0, 255)
    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), color, 2)
    label = f"{d['value']} {d['confidence']:.2f}"
    cv2.putText(annotated, label, (bx, by - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

# Parse regions and draw boundaries
region_origin = recog_cfg.get("region_origin", "top_left")
region_keys = {
    "my_cards_region": ("my_cards", (255, 0, 0)),
    "played_left_region": ("played_left", (255, 165, 0)),
    "played_right_region": ("played_right", (0, 165, 255)),
    "played_me_region": ("played_me", (255, 0, 255)),
    "top_cards_region": ("top_cards/底牌", (0, 255, 255)),
    "landlord_badge_left_region": ("badge_left", (128, 128, 255)),
    "landlord_badge_right_region": ("badge_right", (128, 128, 255)),
    "landlord_badge_me_region": ("badge_me", (128, 128, 255)),
}

for key, (name, color) in region_keys.items():
    raw = recog_cfg.get(key)
    if not raw or len(raw) != 4:
        continue
    left, top_or_bottom, right, bottom_or_top = [float(v) for v in raw]
    
    if region_origin == "bottom_left":
        # Convert from bottom-left origin to top-left
        x1 = int(left * w)
        y1 = int((1.0 - bottom_or_top) * h)
        x2 = int(right * w)
        y2 = int((1.0 - top_or_bottom) * h)
    else:
        x1 = int(left * w)
        y1 = int(top_or_bottom * h)
        x2 = int(right * w)
        y2 = int(bottom_or_top * h)
    
    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
    cv2.putText(annotated, name, (x1 + 2, y1 + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    # Count detections in this region
    in_region = [d for d in all_dets if x1 <= d["position"][0] <= x2 and y1 <= d["position"][1] <= y2]
    card_in_region = [d for d in in_region if d["value"] != "landlord_badge"]
    badge_in_region = [d for d in in_region if d["value"] == "landlord_badge"]
    
    print(f"\n区域 [{name}]: ({x1},{y1})-({x2},{y2})")
    if card_in_region:
        print(f"  牌: {[d['value'] for d in card_in_region]}")
    if badge_in_region:
        print(f"  地主标记: {['conf=%.2f' % d['confidence'] for d in badge_in_region]}")
    if not in_region:
        print(f"  空（无检测）")

# Save
os.makedirs("logs/debug_screenshots", exist_ok=True)
ts = time.strftime("%Y%m%d_%H%M%S")
out_path = f"logs/debug_screenshots/diag_{ts}.png"
cv2.imwrite(out_path, annotated)
raw_path = f"logs/debug_screenshots/raw_{ts}.png"
cv2.imwrite(raw_path, img)
print(f"\n已保存: {out_path} (标注) + {raw_path} (原图)")
