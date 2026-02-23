"""KNN 样本采集工具 - 从游戏窗口截取手牌区域并生成训练样本。

用法:
  python scripts/knn_collector.py          # 采集模式（按 s 抓图，q 退出）
  python scripts/knn_collector.py --train  # 训练+实时识别模式
"""

from __future__ import annotations

import argparse
import ctypes
import json
import time
from pathlib import Path

import cv2
import numpy as np
import win32gui
from PIL import ImageGrab

# --------------- 项目路径 ---------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"

# --------------- 核心参数 ---------------
NORM_SIZE = (32, 32)

# HSV 阈值 —— 黑色数字（低亮度）
HSV_DARK_LOWER = np.array([0, 0, 0])
HSV_DARK_UPPER = np.array([180, 255, 130])

# HSV 阈值 —— 红色数字（红心/方块）
# 红色色相在 HSV 中分布在 0~10 和 170~180 两段
HSV_RED1_LOWER = np.array([0, 80, 100])
HSV_RED1_UPPER = np.array([10, 255, 255])
HSV_RED2_LOWER = np.array([170, 80, 100])
HSV_RED2_UPPER = np.array([180, 255, 255])

# 白色牌面背景阈值（低饱和 + 高亮度）
HSV_WHITE_BG_LOWER = np.array([0, 0, 145])
HSV_WHITE_BG_UPPER = np.array([180, 110, 255])
WHITE_BG_MIN_RATIO = 0.24
WHITE_BG_EXPAND_X = 0.60
WHITE_BG_EXPAND_Y = 0.55
WHITE_BG_SIDE_MIN_RATIO = 0.16
WHITE_BG_SIDE_BAND_RATIO = 0.22

# 大小王饱和度阈值
JOKER_SATURATION_THRESHOLD = 60

# 牌角截取高度比例：继续向下扩 2%，尽量框住牌花
RANK_HEIGHT_RATIO = 0.51

# 各区域相对窗口的百分比坐标 (y_start, y_end, x_start, x_end)
# 统一从 config.json > recognition > *_region 读取
_DEFAULT_ROIS = {
    "hand": (0.58, 0.90, 0.10, 0.90),
    "played_left": (0.29, 0.49, 0.14, 0.46),
    "played_right": (0.26, 0.49, 0.54, 0.86),
    "played_me": (0.47, 0.62, 0.21, 0.77),
    "bottom_cards": (0.0875, 0.1526, 0.4577, 0.5327),  # Updated from config (Top-Cards)
}

# config.json 中区域名到 recognizer base_regions 键名的映射
_CONFIG_REGION_KEYS = {
    "hand": "my_cards_region",
    "played_left": "played_left_region",
    "played_right": "played_right_region",
    "played_me": "played_me_region",
    "bottom_cards": "top_cards_region",
}


def _load_rois_from_config():
    """从 config.json > recognition 读取全部区域，返回 dict[str, (y_start, y_end, x_start, x_end)]"""
    rois = dict(_DEFAULT_ROIS)
    if not CONFIG_PATH.exists():
        return rois
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        recog = cfg.get("recognition", {})
        region_origin = str(recog.get("region_origin", "bottom_left")).strip().lower()
        for name, config_key in _CONFIG_REGION_KEYS.items():
            region = recog.get(config_key)
            if isinstance(region, (list, tuple)) and len(region) == 4:
                x1, y1, x2, y2 = [float(v) for v in region]
                if region_origin == "bottom_left":
                    # 转换为屏幕坐标 (y_start, y_end, x_start, x_end)
                    rois[name] = (1.0 - y2, 1.0 - y1, x1, x2)
                else:
                    rois[name] = (y1, y2, x1, x2)
    except Exception:
        pass
    return rois


_ALL_ROIS = _load_rois_from_config()
HAND_ROI = _ALL_ROIS["hand"]


def _set_dpi_awareness():
    """修复 Windows 125% 缩放导致的截图偏移"""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
        print("[OK] DPI 感知已开启")
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()
        print("[WARN] 使用旧版 DPI 感知")


def _load_window_title() -> str:
    """从 config.json 读取窗口标题"""
    if CONFIG_PATH.exists():
        try:
            with open(CONFIG_PATH, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            title = cfg.get("window", {}).get("game_window_name", "")
            if title:
                return title
        except Exception:
            pass
    return "腾讯欢乐斗地主"


def find_game_window(title: str):
    """查找游戏窗口，返回 (x, y, w, h) 或 None"""
    hwnd = win32gui.FindWindow(None, title)
    if not hwnd:
        hwnds: list = []

        def _cb(h, ctx):
            if title in win32gui.GetWindowText(h):
                ctx.append(h)

        win32gui.EnumWindows(_cb, hwnds)
        if hwnds:
            hwnd = hwnds[0]
    if not hwnd:
        return None
    rect = win32gui.GetWindowRect(hwnd)
    x, y = rect[0], rect[1]
    return (x, y, rect[2] - x, rect[3] - y)


def preprocess(img_bgr: np.ndarray):
    """HSV 提取 → 轮廓合并 → 归一化 32x32 特征

    返回 (features, visuals):
      features: list of 1D numpy arrays (flattened 32x32 binary)
      visuals: list of dicts with 'hsv', 'rect'
    """
    if img_bgr is None or img_bgr.size == 0:
        return [], []

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    # 黑色数字 mask（低亮度）
    mask_dark = cv2.inRange(hsv, HSV_DARK_LOWER, HSV_DARK_UPPER)
    # 红色数字 mask（红心/方块，红色色相两段）
    mask_red1 = cv2.inRange(hsv, HSV_RED1_LOWER, HSV_RED1_UPPER)
    mask_red2 = cv2.inRange(hsv, HSV_RED2_LOWER, HSV_RED2_UPPER)
    # 合并
    mask = mask_dark | mask_red1 | mask_red2

    kernel = np.ones((2, 2), np.uint8)
    mask = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_h, img_w = img_bgr.shape[:2]
    # 恢复最初逻辑：排除右边缘 5% 噪声
    x_right_limit = int(img_w * 0.95)

    valid_rects = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # 过滤太小的轮廓
        if h < 25 or w < 8 or (w * h) < 300:
            continue
        # 恢复最初逻辑：过滤右边缘噪声
        if (x + w) > x_right_limit:
            continue
        # 过滤左边缘噪声（背景杂色通常贴着左边且很窄）
        if x < 10 and w < 10:
            continue

        # 白底门控：只保留位于白色牌面背景上的候选，过滤游戏背景噪声
        pad_x = max(3, int(w * WHITE_BG_EXPAND_X))
        pad_y = max(3, int(h * WHITE_BG_EXPAND_Y))
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(img_w, x + w + pad_x)
        y2 = min(img_h, y + h + pad_y)
        bg_patch = hsv[y1:y2, x1:x2]
        if bg_patch.size == 0:
            continue
        white_mask = cv2.inRange(bg_patch, HSV_WHITE_BG_LOWER, HSV_WHITE_BG_UPPER)
        white_ratio = float(np.count_nonzero(white_mask)) / float(white_mask.size)
        if white_ratio < WHITE_BG_MIN_RATIO:
            continue

        # 四向白底门控：仅当上/下/左/右都存在足够白色背景时才保留
        px = x - x1
        py = y - y1
        pw = w
        ph = h
        band_w = max(2, int(pw * WHITE_BG_SIDE_BAND_RATIO))
        band_h = max(2, int(ph * WHITE_BG_SIDE_BAND_RATIO))

        top = white_mask[max(0, py - band_h) : py, px : px + pw]
        bottom = white_mask[py + ph : min(white_mask.shape[0], py + ph + band_h), px : px + pw]
        left = white_mask[py : py + ph, max(0, px - band_w) : px]
        right = white_mask[py : py + ph, px + pw : min(white_mask.shape[1], px + pw + band_w)]

        side_patches = [top, bottom, left, right]
        side_ok = True
        for sp in side_patches:
            if sp.size == 0:
                side_ok = False
                break
            side_ratio = float(np.count_nonzero(sp)) / float(sp.size)
            if side_ratio < WHITE_BG_SIDE_MIN_RATIO:
                side_ok = False
                break
        if not side_ok:
            continue

        valid_rects.append((x, y, w, h))
    valid_rects.sort(key=lambda r: r[0])

    # 恢复最初逻辑：两两合并相邻轮廓（确保在两个竖直牌边之间形成一个框）
    merged_rects = []
    skip_next = False
    for i in range(len(valid_rects)):
        if skip_next:
            skip_next = False
            continue
        x, y, w, h = valid_rects[i]
        if i < len(valid_rects) - 1:
            nx, ny, nw, nh = valid_rects[i + 1]
            if (nx - (x + w)) < 8:
                new_x = x
                new_y = min(y, ny)
                new_w = (nx + nw) - x
                new_h = max(y + h, ny + nh) - new_y
                merged_rects.append((new_x, new_y, new_w, new_h))
                skip_next = True
                continue
        merged_rects.append((x, y, w, h))

    features = []
    visuals = []
    for (x, y, w, h) in merged_rects:
        digit_roi = mask[y : y + h, x : x + w]
        resized = cv2.resize(digit_roi, NORM_SIZE, interpolation=cv2.INTER_NEAREST)
        feature = resized.flatten() // 255
        features.append(feature)
        hsv_crop = hsv[y : y + h, x : x + w]
        # JOKER 竖排文字特征：高宽比 > 1.8
        is_joker_shape = (h / max(w, 1)) > 1.8
        visuals.append({"hsv": hsv_crop, "rect": (x, y, w, h), "is_joker_shape": is_joker_shape})

    return features, visuals


def _label_with_joker_correction(raw_label, visual) -> str:
    """对大小王做形状+饱和度修正"""
    label = str(raw_label)
    # J 不参与与 D/X 的二次纠正，避免 J 被改判成王。
    if visual.get("is_joker_shape") and label in ("D", "X"):
        hsv_crop = visual.get("hsv")
        if hsv_crop is not None and hsv_crop.size > 0:
            s_mean = float(np.mean(hsv_crop[:, :, 1]))
            return "D" if s_mean > JOKER_SATURATION_THRESHOLD else "X"
    if label == "Joker":
        hsv_crop = visual.get("hsv")
        if hsv_crop is not None and hsv_crop.size > 0:
            s_mean = float(np.mean(hsv_crop[:, :, 1]))
            return "D" if s_mean > JOKER_SATURATION_THRESHOLD else "X"
    return label


def _train_knn_model(dataset_dir: Path):
    """从 dataset 目录训练 1-NN 模型"""
    from sklearn.neighbors import KNeighborsClassifier

    X, y = [], []
    subfolders = [f for f in dataset_dir.iterdir() if f.is_dir()]
    if not subfolders:
        print(f"[ERR] {dataset_dir} 里没有子文件夹!")
        print("  请先创建文件夹并分类 (如 3/, 4/, ..., A/, 2/, D/, X/)")
        return None

    print("\n=== 读取样本库 ===")
    for folder in sorted(subfolders, key=lambda p: p.name):
        label = folder.name
        pngs = list(folder.glob("*.png"))
        print(f"  {label}: {len(pngs)} 张")
        for png in pngs:
            img = cv2.imread(str(png), 0)
            if img is None:
                continue
            if img.shape != NORM_SIZE:
                img = cv2.resize(img, NORM_SIZE)
            X.append(img.flatten() // 255)
            y.append(label)

    if not X:
        print("[ERR] 没有有效图片")
        return None

    knn = KNeighborsClassifier(n_neighbors=1)
    knn.fit(X, y)
    print(f"[OK] KNN 训练完毕! 标签: {sorted(set(y))}, 样本数: {len(X)}")
    return knn


def collect_mode(window_title: str, dataset_dir: Path):
    """采集模式：实时预览手牌区并按 s 保存切片"""
    print("\n=== 进入采集模式 ===")
    print(f"窗口标题: {window_title}")
    print(f"保存目录: {dataset_dir}")
    print("按 's' 保存当前画面所有切片")
    print("按 'q' 退出\n")

    dataset_dir.mkdir(parents=True, exist_ok=True)

    win_name = "Preview (s=save, q=quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1200, 400)

    while True:
        rect = find_game_window(window_title)
        if not rect:
            print("[!] 未找到游戏窗口...", end="\r")
            time.sleep(1)
            continue

        wx, wy, ww, wh = rect
        rx = int(wx + ww * HAND_ROI[2])
        ry = int(wy + wh * HAND_ROI[0])
        rw = int(ww * (HAND_ROI[3] - HAND_ROI[2]))
        rh = int(wh * (HAND_ROI[1] - HAND_ROI[0]))

        # 只截取牌角数字部分（顶部 RANK_HEIGHT_RATIO），排除花色符号
        rh_rank = int(rh * RANK_HEIGHT_RATIO)
        screen = ImageGrab.grab(bbox=(rx, ry, rx + rw, ry + rh_rank))
        img_bgr = cv2.cvtColor(np.array(screen), cv2.COLOR_RGB2BGR)

        features, visuals = preprocess(img_bgr)

        preview = img_bgr.copy()
        for item in visuals:
            x, y, w, h = item["rect"]
            cv2.rectangle(preview, (x, y), (x + w, y + h), (0, 255, 0), 1)

        cv2.imshow(win_name, preview)

        key = cv2.waitKey(1)
        if key == ord("s"):
            ts = int(time.time() * 1000)
            if not features:
                print("[WARN] 画面中没找到数字，未保存")
            else:
                for i, feat in enumerate(features):
                    img_save = feat.reshape(NORM_SIZE) * 255
                    save_path = dataset_dir / f"raw_{ts}_{i}.png"
                    cv2.imwrite(str(save_path), img_save.astype(np.uint8))
                print(f"[OK] 保存了 {len(features)} 张切片到 {dataset_dir}")
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()


def train_and_monitor(window_title: str, dataset_dir: Path):
    """训练 KNN 并实时识别"""
    knn = _train_knn_model(dataset_dir)
    if knn is None:
        return

    print("\n=== 启动实时识别 (按 q 退出) ===")
    mon_name = "Live Monitor"
    cv2.namedWindow(mon_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(mon_name, 1200, 400)

    while True:
        rect = find_game_window(window_title)
        if not rect:
            time.sleep(1)
            continue

        wx, wy, ww, wh = rect
        rx = int(wx + ww * HAND_ROI[2])
        ry = int(wy + wh * HAND_ROI[0])
        rw = int(ww * (HAND_ROI[3] - HAND_ROI[2]))
        rh = int(wh * (HAND_ROI[1] - HAND_ROI[0]))

        screen = ImageGrab.grab(bbox=(rx, ry, rx + rw, ry + int(rh * RANK_HEIGHT_RATIO)))
        img_bgr = cv2.cvtColor(np.array(screen), cv2.COLOR_RGB2BGR)

        features, visuals = preprocess(img_bgr)

        results = []
        if features:
            preds = knn.predict(features)
            for i, label in enumerate(preds):
                label = _label_with_joker_correction(label, visuals[i])
                results.append(label)

                # 在图上画绿框+标签
                rx2, ry2, rw2, rh2 = visuals[i]["rect"]
                cv2.rectangle(img_bgr, (rx2, ry2), (rx2 + rw2, ry2 + rh2), (0, 255, 0), 2)
                display_label = results[-1]
                cv2.putText(
                    img_bgr,
                    str(display_label),
                    (rx2, max(ry2 - 5, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )

        output = " ".join(str(r) for r in results)
        # 调试：打印每个轮廓的详细信息
        debug_parts = []
        for i, v in enumerate(visuals):
            rx2, ry2, rw2, rh2 = v["rect"]
            ratio = rh2 / max(rw2, 1)
            lbl = results[i] if i < len(results) else "?"
            jk = "JK" if v.get("is_joker_shape") else ""
            debug_parts.append(f"{lbl}({rx2},{rw2}x{rh2},r={ratio:.1f}{jk})")
        print(f">> {output.ljust(50)} | {' '.join(debug_parts)}")

        cv2.imshow(mon_name, img_bgr)
        key = cv2.waitKey(1)
        if key == ord("q"):
            break
        elif key == ord("s"):
            ts = int(time.time() * 1000)
            if not features:
                print("[WARN] 画面中没找到数字，未保存")
            else:
                for i, feat in enumerate(features):
                    img_save = feat.reshape(NORM_SIZE) * 255
                    # 保存到 dataset 根目录，文件名带预测标签
                    pred_label = results[i] if i < len(results) else "unknown"
                    save_path = dataset_dir / f"raw_{ts}_{i}_{pred_label}.png"
                    cv2.imwrite(str(save_path), img_save.astype(np.uint8))
                print(f"[OK] 保存了 {len(features)} 张切片到 {dataset_dir} (文件名含预测结果)")
        time.sleep(0.1)

    cv2.destroyAllWindows()


def main():
    _set_dpi_awareness()
    default_title = _load_window_title()

    parser = argparse.ArgumentParser(description="KNN 样本采集与识别工具")
    parser.add_argument("--train", action="store_true", help="训练并启动实时识别")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_DIR), help="样本目录")
    parser.add_argument("--window-title", type=str, default=default_title, help="游戏窗口标题")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset)
    window_title = args.window_title or default_title

    if args.train:
        train_and_monitor(window_title, dataset_dir)
    else:
        collect_mode(window_title, dataset_dir)


if __name__ == "__main__":
    main()
