"""CNN-based card recognition engine.

This engine is a drop-in replacement for KNNEngine's classify interface:
it reuses the same contour extraction pipeline and swaps classifier from
nearest-neighbor to a lightweight CNN model.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from core.knn_engine import KNNEngine

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover - runtime optional dependency
    torch = None
    nn = None
    _TORCH_IMPORT_ERROR = exc
else:
    _TORCH_IMPORT_ERROR = None

logger = logging.getLogger(__name__)


_LABEL_MAP = {
    "d": "大王",
    "r": "大王",
    "x": "小王",
    "b": "小王",
    "red_joker": "大王",
    "redjoker": "大王",
    "black_joker": "小王",
    "blackjoker": "小王",
    "big_joker": "大王",
    "small_joker": "小王",
    "joker_big": "大王",
    "joker_small": "小王",
    "joker": "小王",
    "大王": "大王",
    "小王": "小王",
}

_JOKER_GENERIC_LABEL_KEYS = {
    "joker",
    "red_joker",
    "redjoker",
    "black_joker",
    "blackjoker",
    "big_joker",
    "bigjoker",
    "small_joker",
    "smalljoker",
    "joker_big",
    "joker_small",
    "d",
    "r",
    "x",
    "b",
    "大王",
    "小王",
}


if nn is not None:

    class SimpleCardCNN(nn.Module):
        """Compact CNN for 32x32 binary card glyph classification."""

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

else:

    class SimpleCardCNN:  # pragma: no cover - placeholder when torch is absent
        pass


class CNNEngine(KNNEngine):
    """CNN classifier on top of KNNEngine feature extraction pipeline."""

    def __init__(
        self,
        model_path: str,
        norm_size: int = 32,
        strict_mode: bool = True,
        min_confidence_floor: float = 0.80,
        joker_min_confidence: float = 0.86,
        top_cards_joker_saturation_threshold: float = 40.0,
        top_cards_stroke_dilate_kernel: int = 2,
        top_cards_stroke_dilate_iterations: int = 1,
        device: str = "cpu",
        joker_color_split_mode: str = "saturation",
        joker_rb_diff_threshold: float = 30.0,
        top_cards_joker_rb_diff_threshold: float = 30.0,
    ):
        self.model_path = Path(str(model_path))
        self.device_name = str(device or "cpu")
        self.device = None
        self.model: Optional[object] = None
        self.classes: List[str] = []
        self.joker_color_split_mode = str(joker_color_split_mode or "saturation").strip().lower()
        if self.joker_color_split_mode not in {"saturation", "rb_diff"}:
            logger.warning("未知 joker_color_split_mode=%s，回退 saturation", self.joker_color_split_mode)
            self.joker_color_split_mode = "saturation"
        self.joker_rb_diff_threshold = float(joker_rb_diff_threshold)
        self.top_cards_joker_rb_diff_threshold = float(top_cards_joker_rb_diff_threshold)
        super().__init__(
            dataset_dir=str(self.model_path.parent),
            norm_size=norm_size,
            strict_mode=strict_mode,
            min_confidence_floor=min_confidence_floor,
            max_distance_ratio=1.0,
            min_margin_ratio=0.0,
            min_fg_ratio=0.0,
            max_fg_ratio=1.0,
            joker_min_confidence=joker_min_confidence,
            top_cards_joker_saturation_threshold=top_cards_joker_saturation_threshold,
            top_cards_stroke_dilate_kernel=top_cards_stroke_dilate_kernel,
            top_cards_stroke_dilate_iterations=top_cards_stroke_dilate_iterations,
            label_cap_multiplier=1.0,
            label_cap_quantile=0.5,
        )

    def _train(self) -> bool:  # type: ignore[override]
        """Load trained CNN checkpoint."""
        if torch is None or nn is None:
            logger.warning("CNN 依赖未安装（torch/torchvision）: %s", _TORCH_IMPORT_ERROR)
            return False
        if not self.model_path.exists():
            logger.warning("CNN 模型文件不存在: %s", self.model_path)
            return False

        try:
            requested_device = torch.device(self.device_name)
            if requested_device.type.startswith("cuda") and not torch.cuda.is_available():
                logger.warning("指定了 CUDA 设备但当前不可用，回退 CPU")
                requested_device = torch.device("cpu")
            checkpoint = torch.load(str(self.model_path), map_location=requested_device)
        except Exception as exc:
            logger.warning("加载 CNN 模型失败: %s", exc)
            return False

        if not isinstance(checkpoint, dict):
            logger.warning("CNN 模型格式错误（应为 checkpoint dict）: %s", self.model_path)
            return False

        model_state = checkpoint.get("model_state") or checkpoint.get("state_dict") or checkpoint.get("model")
        classes = checkpoint.get("classes")
        if not isinstance(classes, (list, tuple)) or not classes:
            classes = self._extract_classes_from_map(checkpoint.get("map"))
        if not isinstance(model_state, dict) or not isinstance(classes, (list, tuple)) or not classes:
            logger.warning("CNN 模型缺少可用的权重与类别信息: %s", self.model_path)
            return False

        ckpt_norm = checkpoint.get("norm_size")
        if isinstance(ckpt_norm, int) and ckpt_norm > 0 and (self.norm_size[0] != int(ckpt_norm)):
            norm = int(ckpt_norm)
            self.norm_size = (norm, norm)
            self._feature_dim = int(norm * norm)
            logger.info("CNN 模型采用 checkpoint 归一化尺寸: %dx%d", norm, norm)

        try:
            model = SimpleCardCNN(num_classes=len(classes))
            model.load_state_dict(model_state)
            model.to(requested_device)
            model.eval()
        except Exception as exc:
            logger.warning("构建 CNN 模型失败: %s", exc)
            return False

        self.device = requested_device
        self.model = model
        self.classes = [str(v) for v in classes]
        self.is_trained = True
        logger.info(
            "CNN 引擎加载成功: classes=%d model=%s device=%s",
            len(self.classes),
            self.model_path,
            requested_device,
        )
        return True

    @staticmethod
    def _normalize_label(label: object) -> str:
        raw = str(label).strip()
        if not raw:
            return ""
        key = CNNEngine._label_key(raw)
        return _LABEL_MAP.get(key, raw)

    @staticmethod
    def _label_key(label: object) -> str:
        return str(label).strip().replace("-", "_").replace(" ", "_").lower()

    @staticmethod
    def _extract_classes_from_map(class_map: object) -> List[str]:
        if not isinstance(class_map, dict) or not class_map:
            return []

        entries: List[Tuple[int, str]] = []
        for k, v in class_map.items():
            idx = None
            label = None
            try:
                idx = int(v)
                label = str(k).strip()
            except Exception:
                pass
            if idx is None or not label:
                try:
                    idx = int(k)
                    label = str(v).strip()
                except Exception:
                    continue
            if idx < 0 or not label:
                continue
            entries.append((idx, label))

        if not entries:
            return []

        entries.sort(key=lambda item: item[0])
        return [label for _, label in entries]

    def _split_joker_by_color(self, visual: Dict, region_name: str) -> str:
        region_name = str(region_name or "").strip().lower()
        if self.joker_color_split_mode == "rb_diff":
            bgr_crop = visual.get("bgr")
            if isinstance(bgr_crop, np.ndarray) and bgr_crop.ndim == 3 and bgr_crop.shape[2] >= 3:
                rb_diff = float(np.mean(bgr_crop[:, :, 2]) - np.mean(bgr_crop[:, :, 0]))
                threshold = (
                    self.top_cards_joker_rb_diff_threshold
                    if region_name == "top_cards"
                    else self.joker_rb_diff_threshold
                )
                return "大王" if rb_diff > threshold else "小王"

        hsv_crop = visual.get("hsv")
        if isinstance(hsv_crop, np.ndarray) and hsv_crop.ndim == 3 and hsv_crop.shape[2] >= 2:
            s_mean = float(np.mean(hsv_crop[:, :, 1]))
            sat_threshold = (
                self.top_cards_joker_saturation_threshold
                if region_name == "top_cards"
                else 60.0
            )
            return "大王" if s_mean > sat_threshold else "小王"

        return "小王"

    def classify_region(
        self,
        img_cv: np.ndarray,
        region_bbox: Tuple[int, int, int, int],
        min_confidence: float = 0.0,
        region_name: str = "",
        split_cols: int = 0,
        inner_padding: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        if not self.is_trained or self.model is None or torch is None or self.device is None:
            return []

        x1, y1, x2, y2 = region_bbox
        region = img_cv[y1:y2, x1:x2]
        if region.size == 0:
            return []

        region_name = str(region_name or "").strip().lower()
        
        features = []
        visuals = []
        split_debug: Optional[Dict[str, object]] = None
        
        if split_cols > 0:
            # Fixed grid mode (matches train_bottom_cnn.py logic)
            rh, rw = region.shape[:2]
            card_w = rw // split_cols
            padding = inner_padding or {"top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0}
            split_debug = {
                "rh": int(rh),
                "rw": int(rw),
                "split_cols": int(split_cols),
                "card_w": int(card_w),
                "skip_nonpos": 0,
                "skip_empty": 0,
                "skip_preproc": 0,
                "last_exc": "",
            }
            
            for i in range(split_cols):
                cx = i * card_w
                cy = 0
                cw = card_w
                ch = rh
                
                # Apply padding
                py1 = int(ch * padding.get('top', 0.0))
                py2 = int(ch * padding.get('bottom', 0.0))
                px1 = int(cw * padding.get('left', 0.0))
                px2 = int(cw * padding.get('right', 0.0))
                
                sx = cx + px1
                sy = cy + py1
                sw = cw - px1 - px2
                sh = ch - py1 - py2
                
                if sw <= 0 or sh <= 0:
                    if split_debug is not None:
                        split_debug["skip_nonpos"] = int(split_debug.get("skip_nonpos", 0)) + 1
                    continue
                    
                crop_img = region[sy:sy+sh, sx:sx+sw]
                if crop_img.size == 0:
                    if split_debug is not None:
                        split_debug["skip_empty"] = int(split_debug.get("skip_empty", 0)) + 1
                    continue
                    
                # Preprocess for CNN (Resize -> Gray -> Norm)
                # Note: train script uses (size+4) then RandomCrop(size). 
                # For inference, we typically just Resize to target size.
                try:
                    resized = cv2.resize(crop_img, self.norm_size)
                    if resized.ndim == 2:
                        gray = resized
                    elif resized.ndim == 3 and resized.shape[2] == 3:
                        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    elif resized.ndim == 3 and resized.shape[2] == 4:
                        gray = cv2.cvtColor(resized, cv2.COLOR_BGRA2GRAY)
                    elif resized.ndim == 3 and resized.shape[2] > 4:
                        gray = cv2.cvtColor(resized[:, :, :3], cv2.COLOR_BGR2GRAY)
                    else:
                        gray = np.mean(resized, axis=-1).astype(np.uint8)
                    normalized = gray.astype(np.float32) / 255.0
                    features.append(normalized.flatten())
                    
                    # Store visual metadata for post-processing
                    visuals.append({
                        "rect": (sx, sy, sw, sh),
                        "bgr": crop_img,
                        "hsv": cv2.cvtColor(crop_img, cv2.COLOR_BGR2HSV),
                        "is_joker_shape": False # Grid mode assumes standard cards/jokers without shape heuristics
                    })
                except Exception as exc:
                    if split_debug is not None:
                        split_debug["skip_preproc"] = int(split_debug.get("skip_preproc", 0)) + 1
                        split_debug["last_exc"] = str(exc)
                    continue
        else:
            # Standard Contour Mode
            features, visuals = self._extract_features(region, region_name=region_name)

        if not features:
            if split_debug is not None and region_name == "top_cards":
                now_ts = time.time()
                if (now_ts - float(getattr(self, "_last_top_cards_split_empty_warn_ts", 0.0))) >= 2.0:
                    self._last_top_cards_split_empty_warn_ts = now_ts
                    logger.warning(
                        "底牌CNN分槽预处理为空: bbox=%s region=%dx%d split=%d card_w=%d skip(nonpos=%d,empty=%d,prep=%d) err=%s",
                        region_bbox,
                        int(split_debug.get("rw", 0)),
                        int(split_debug.get("rh", 0)),
                        int(split_debug.get("split_cols", 0)),
                        int(split_debug.get("card_w", 0)),
                        int(split_debug.get("skip_nonpos", 0)),
                        int(split_debug.get("skip_empty", 0)),
                        int(split_debug.get("skip_preproc", 0)),
                        str(split_debug.get("last_exc", "")),
                    )
            return []

        feature_vecs = np.asarray(features, dtype=np.float32)
        if feature_vecs.ndim != 2:
            return []

        try:
            input_tensor = torch.from_numpy(
                feature_vecs.reshape((-1, 1, self.norm_size[1], self.norm_size[0]))
            ).float()
            input_tensor = input_tensor.to(self.device)
            with torch.no_grad():
                logits = self.model(input_tensor)
                probs = torch.softmax(logits, dim=1)
                confs, pred_idx = torch.max(probs, dim=1)
            confidences = confs.detach().cpu().numpy().astype(float)
            pred_indices = pred_idx.detach().cpu().numpy().astype(int)
        except Exception as exc:
            logger.warning("CNN 推理失败: %s", exc)
            return []

        relaxed_non_hand = region_name in {"played_left", "played_right", "played_me", "top_cards"}
        strict_for_region = self.strict_mode and (not relaxed_non_hand)
        if strict_for_region:
            effective_min_conf = max(float(min_confidence), self.min_confidence_floor)
        elif relaxed_non_hand:
            if region_name == "top_cards":
                effective_min_conf = max(0.0, float(min_confidence))
            else:
                effective_min_conf = max(0.55, float(min_confidence) - 0.05)
        else:
            effective_min_conf = max(0.0, float(min_confidence))

        detections: List[Dict] = []
        class_count = len(self.classes)
        for i, label_idx in enumerate(pred_indices):
            if label_idx < 0 or label_idx >= class_count:
                continue
            confidence = float(confidences[i])
            if confidence < effective_min_conf:
                continue

            raw_label = self.classes[label_idx]
            label_key = self._label_key(raw_label)
            value = self._normalize_label(raw_label)
            should_split_joker = (
                confidence >= self.joker_min_confidence
                and (
                    visuals[i].get("is_joker_shape")
                    or label_key in _JOKER_GENERIC_LABEL_KEYS
                )
                and (
                    value in {"大王", "小王"}
                    or label_key in _JOKER_GENERIC_LABEL_KEYS
                )
            )
            if should_split_joker:
                value = self._split_joker_by_color(visuals[i], region_name)

            rx, ry, rw, rh = visuals[i]["rect"]
            abs_x = x1 + rx
            abs_y = y1 + ry
            cx = abs_x + rw // 2
            cy = abs_y + rh // 2

            detections.append(
                {
                    "value": value,
                    "position": (cx, cy),
                    "confidence": confidence,
                    "distance": float(max(0.0, 1.0 - confidence)),
                    "bbox": (abs_x, abs_y, rw, rh),
                }
            )

        if (not detections) and split_debug is not None and region_name == "top_cards":
            now_ts = time.time()
            if (now_ts - float(getattr(self, "_last_top_cards_split_empty_warn_ts", 0.0))) >= 2.0:
                self._last_top_cards_split_empty_warn_ts = now_ts
                conf_min = float(np.min(confidences)) if confidences.size > 0 else 0.0
                conf_max = float(np.max(confidences)) if confidences.size > 0 else 0.0
                pred_sample = pred_indices[:3].tolist() if pred_indices.size > 0 else []
                logger.warning(
                    "底牌CNN分槽推理后为空: bbox=%s feats=%d classes=%d conf[min=%.3f,max=%.3f] min_conf=%.3f pred_sample=%s",
                    region_bbox,
                    int(feature_vecs.shape[0]) if feature_vecs.ndim == 2 else 0,
                    int(class_count),
                    conf_min,
                    conf_max,
                    float(effective_min_conf),
                    pred_sample,
                )

        detections.sort(key=lambda d: d["position"][0])
        return detections
