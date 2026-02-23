"""YOLO-based card detection engine.

End-to-end object detection using ultralytics YOLOv8.
Provides the same ``classify_region`` interface as CNNEngine / KNNEngine
so it can be used as a drop-in replacement in the recognizer pipeline.

Key design: YOLO runs on the **full image** once, results are cached,
and ``classify_region`` filters cached detections by the requested region.
This avoids poor detection on small cropped regions.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    from ultralytics import YOLO as _YOLO  # type: ignore
except Exception as exc:  # pragma: no cover
    _YOLO = None
    _YOLO_IMPORT_ERROR = exc
else:
    _YOLO_IMPORT_ERROR = None

# Map YOLO class names to project-internal card values.
_YOLO_LABEL_MAP: dict[str, str] = {
    "3": "3", "4": "4", "5": "5", "6": "6", "7": "7",
    "8": "8", "9": "9", "10": "10",
    "J": "J", "Q": "Q", "K": "K", "A": "A", "2": "2",
    "X": "小王", "D": "大王",
    "landlord_badge": "landlord_badge",
}

# When top-cards ROI is calibrated around rank glyphs only, detection centers can
# fall slightly below ROI while card boxes still overlap it.
_TOP_CARDS_REGION_OVERLAP_RATIO = 0.08
_TOP_CARDS_REGION_OVERLAP_MIN_HEIGHT_PX = 6
_YOLO_JOKER_SAT_THRESHOLD = 42.0
_YOLO_JOKER_RB_DIFF_THRESHOLD = 24.0


class YOLOEngine:
    """YOLO detector that exposes a ``classify_region`` compatible interface."""

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        conf_threshold: float = 0.35,
        iou_threshold: float = 0.45,
    ):
        self.model_path: Path = Path(str(model_path))
        self.device_name: str = str(device or "cpu")
        self.conf_threshold: float = float(conf_threshold)
        self.iou_threshold: float = float(iou_threshold)
        self.model = None
        self.classes: list[str] = []
        self.is_trained: bool = False

        # Cache for full-image detection to avoid running YOLO per region.
        self._cache_img_id: int = 0
        self._cache_detections: list[dict] = []
        self._cache_ts: float = 0.0

        self._load()

    # ------------------------------------------------------------------
    def _load(self) -> None:
        if _YOLO is None:
            logger.warning("ultralytics 未安装，YOLO 引擎不可用: %s", _YOLO_IMPORT_ERROR)
            return
        if not self.model_path.exists():
            logger.warning("YOLO 模型文件不存在: %s", self.model_path)
            return
        try:
            self.model = _YOLO(str(self.model_path))
            self.classes = list(self.model.names.values()) if hasattr(self.model, "names") else []
            self.is_trained = True
            logger.info(
                "YOLO 引擎加载成功: classes=%d model=%s device=%s",
                len(self.classes), self.model_path, self.device_name,
            )
        except Exception as exc:
            logger.warning("YOLO 模型加载失败: %s", exc)

    # ------------------------------------------------------------------
    def _detect_full_image(self, img_cv: np.ndarray) -> list[dict]:
        """Run YOLO on full image and return all detections."""
        img_id = id(img_cv)
        if img_id == self._cache_img_id and self._cache_detections:
            return self._cache_detections

        if not self.is_trained or self.model is None:
            return []

        try:
            results = self.model.predict(
                source=img_cv,
                device=self.device_name,
                conf=self.conf_threshold,
                iou=self.iou_threshold,
                verbose=False,
            )
        except Exception as exc:
            logger.warning("YOLO 推理失败: %s", exc)
            return []

        if not results or len(results) == 0:
            return []

        result = results[0]
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            self._cache_img_id = img_id
            self._cache_detections = []
            return []

        detections: list[dict] = []
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            confidence = float(boxes.conf[i].item())
            if cls_id < 0 or cls_id >= len(self.classes):
                continue

            raw_label = self.classes[cls_id]
            value = _YOLO_LABEL_MAP.get(raw_label, raw_label)

            # Box in xyxy format (absolute coords in full image)
            bx1, by1, bx2, by2 = boxes.xyxy[i].cpu().numpy().astype(int)
            bw = int(bx2 - bx1)
            bh = int(by2 - by1)
            cx = int(bx1 + bw // 2)
            cy = int(by1 + bh // 2)

            detections.append({
                "value": value,
                "position": (cx, cy),
                "confidence": confidence,
                "distance": float(max(0.0, 1.0 - confidence)),
                "bbox": (int(bx1), int(by1), bw, bh),
            })

        self._cache_img_id = img_id
        self._cache_detections = detections
        self._cache_ts = time.time()
        return detections

    # ------------------------------------------------------------------
    def classify_region(
        self,
        img_cv: np.ndarray,
        region_bbox: tuple[int, int, int, int],
        min_confidence: float = 0.0,
        region_name: str = "",
        split_cols: int = 0,
        inner_padding: Optional[dict[str, float]] = None,
    ) -> list[dict]:
        """Filter full-image YOLO detections by region bbox.

        Parameters match ``CNNEngine.classify_region`` for compatibility.
        ``split_cols`` and ``inner_padding`` are accepted but ignored.
        """
        if not self.is_trained or self.model is None:
            return []

        all_dets = self._detect_full_image(img_cv)
        if not all_dets:
            return []

        x1, y1, x2, y2 = region_bbox
        # Respect caller-provided min_confidence while keeping model floor.
        effective_conf = max(float(self.conf_threshold), float(min_confidence or 0.0))
        normalized_region = str(region_name or "").strip().lower()

        filtered: list[dict] = []
        for d in all_dets:
            # Skip non-card classes
            if d["value"] == "landlord_badge":
                continue

            cx, cy = d["position"]
            if d["confidence"] < effective_conf:
                continue

            # Fast path: detection center is inside target region.
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                out = dict(d)
                if out.get("value") in {"大王", "小王"}:
                    out["value"] = self._split_joker_by_color(img_cv, out)
                filtered.append(out)
                continue

            # For landlord bottom cards, ROI is often calibrated on rank glyph
            # strip. Accept detections that substantially overlap the ROI.
            if normalized_region == "top_cards":
                bx1, by1, bw, bh = d.get("bbox", (0, 0, 0, 0))
                bw = int(max(0, bw))
                bh = int(max(0, bh))
                if bw <= 0 or bh <= 0:
                    continue
                bx2 = int(bx1 + bw)
                by2 = int(by1 + bh)
                overlap_w = max(0, min(int(x2), bx2) - max(int(x1), int(bx1)))
                overlap_h = max(0, min(int(y2), by2) - max(int(y1), int(by1)))
                overlap_area = overlap_w * overlap_h
                if overlap_area <= 0:
                    continue
                overlap_ratio = float(overlap_area) / float(max(1, bw * bh))
                if (
                    overlap_ratio >= float(_TOP_CARDS_REGION_OVERLAP_RATIO)
                    and overlap_h >= int(_TOP_CARDS_REGION_OVERLAP_MIN_HEIGHT_PX)
                ):
                    out = dict(d)
                    if out.get("value") in {"大王", "小王"}:
                        out["value"] = self._split_joker_by_color(img_cv, out)
                    filtered.append(out)

        filtered.sort(key=lambda det: det["position"][0])
        return filtered

    @staticmethod
    def _split_joker_by_color(img_cv: np.ndarray, det: dict) -> str:
        """Split joker label by color; red tends to big joker, dark tends to small."""
        try:
            bx1, by1, bw, bh = det.get("bbox", (0, 0, 0, 0))
            bw = int(max(1, bw))
            bh = int(max(1, bh))
            h, w = img_cv.shape[:2]
            x1 = max(0, min(int(bx1), max(w - 1, 0)))
            y1 = max(0, min(int(by1), max(h - 1, 0)))
            x2 = max(x1 + 1, min(x1 + bw, w))
            y2 = max(y1 + 1, min(y1 + bh, h))
            crop = img_cv[y1:y2, x1:x2]
            if crop.size == 0:
                return str(det.get("value", "小王"))

            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1].astype(np.float32)
            val = hsv[:, :, 2].astype(np.float32)
            mask = (val < 245.0) | (sat > 18.0)
            if int(np.count_nonzero(mask)) < 8:
                mask = np.ones_like(val, dtype=bool)

            sat_mean = float(np.mean(sat[mask]))
            b = crop[:, :, 0].astype(np.float32)
            r = crop[:, :, 2].astype(np.float32)
            rb_diff = float(np.mean((r - b)[mask]))

            if rb_diff >= float(_YOLO_JOKER_RB_DIFF_THRESHOLD):
                return "大王"
            if sat_mean >= float(_YOLO_JOKER_SAT_THRESHOLD):
                return "大王"
            return "小王"
        except Exception:
            return str(det.get("value", "小王"))
