import cv2
import numpy as np
import mss
import json
import os
import sys
import time
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.window_manager import WindowManager

CONFIG_PATH = "../config.json"

def load_config():
    # Adjust path if running from tools dir
    cfg_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), CONFIG_PATH)
    if not os.path.exists(cfg_path):
        # Try absolute project root
        cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "config.json")
        
    if not os.path.exists(cfg_path):
        print(f"Error: config.json not found at {cfg_path}")
        sys.exit(1)
        
    with open(cfg_path, "r", encoding="utf-8") as f:
        return json.load(f), cfg_path

def save_config(cfg, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=4, ensure_ascii=False)
    print(f"Saved to {path}")

class RegionSelector:
    def __init__(self):
        self.drawing = False
        self.ix, self.iy = -1, -1
        self.cx, self.cy = -1, -1
        self.window_name = 'Game Region Selector'
        self.cfg, self.cfg_path = load_config()
        self.wm = None

    def get_normalized_coords(self, h, w):
        if self.ix == -1 or self.cx == -1: return None
        
        x1 = min(self.ix, self.cx)
        y1 = min(self.iy, self.cy)
        x2 = max(self.ix, self.cx)
        y2 = max(self.iy, self.cy)
        
        nx1 = x1 / w
        nx2 = x2 / w
        
        # Convert to Bottom-Left Origin
        ny1_screen = y1 / h
        ny2_screen = y2 / h
        
        bl_y_upper = 1.0 - ny1_screen
        bl_y_lower = 1.0 - ny2_screen
        
        return [float(f"{nx1:.4f}"), float(f"{bl_y_lower:.4f}"), float(f"{nx2:.4f}"), float(f"{bl_y_upper:.4f}")]

    def update_config(self, h, w):
        coords = self.get_normalized_coords(h, w)
        if not coords:
            print("No region selected!")
            return False
            
        if "recognition" not in self.cfg:
            self.cfg["recognition"] = {}
            
        old_roi = self.cfg["recognition"].get("top_cards_region", "Unknown")
        self.cfg["recognition"]["top_cards_region"] = coords
        
        print("-" * 40)
        print(f"Old ROI: {old_roi}")
        print(f"New ROI: {coords}")
        print("-" * 40)
        
        save_config(self.cfg, self.cfg_path)
        return True

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.ix, self.iy = x, y
            self.cx, self.cy = x, y

        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.cx, self.cy = x, y

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.cx, self.cy = x, y

    def run(self):
        print("Searching for game window...")
        try:
            self.wm = WindowManager(self.cfg)
            if not self.wm.find_window():
                print(f"Game window '{self.wm.window_name}' not found!")
                input("Press Enter to exit...")
                return
        except Exception as e:
            print(f"Error: {e}")
            return

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 1280, 720)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        print("\n=== Region Selector (Real-Time) ===")
        print("1. Draw a box around the BOTTOM CARDS.")
        print("2. Press 's' to SAVE.")
        print("3. Press 'q' to QUIT.")

        with mss.mss() as sct:
            while True:
                if not self.wm.is_window_ready():
                    if not self.wm.find_window():
                        time.sleep(1)
                        continue

                # Get client rect (screen absolute)
                rect = self.wm.get_client_rect()
                w = rect[2] - rect[0]
                h = rect[3] - rect[1]
                
                if w < 100 or h < 100:
                    time.sleep(0.5)
                    continue

                monitor = {"top": rect[1], "left": rect[0], "width": w, "height": h}
                
                try:
                    scr = sct.grab(monitor)
                    img = np.array(scr)
                    img_vis = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                    
                    # Draw current selection
                    if self.ix != -1 and self.cx != -1:
                        cv2.rectangle(img_vis, (self.ix, self.iy), (self.cx, self.cy), (0, 255, 0), 2)
                        
                        # Info text
                        coords = self.get_normalized_coords(h, w)
                        if coords:
                            info = f"ROI: {coords}"
                            cv2.putText(img_vis, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                    # UI Hints
                    cv2.putText(img_vis, "['s': SAVE]  ['q': QUIT]", (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    
                    cv2.imshow(self.window_name, img_vis)
                    
                    key = cv2.waitKey(20) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        if self.update_config(h, w):
                            # Flash success
                            cv2.putText(img_vis, "SAVED!", (w//2 - 50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)
                            cv2.imshow(self.window_name, img_vis)
                            cv2.waitKey(500)
                            break
                            
                except Exception as e:
                    continue

        cv2.destroyAllWindows()

if __name__ == '__main__':
    selector = RegionSelector()
    selector.run()
