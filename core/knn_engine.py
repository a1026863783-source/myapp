"""KNN-based card recognition engine.

Provides the same detection interface as template matching but uses
HSV contour extraction + KNN classification instead.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Default constants (overridable via config)
_DEFAULT_NORM_SIZE = 32
# HSV thresholds (synced with knn_collector.py)
_HSV_DARK_LOWER = np.array([0, 0, 0])
_HSV_DARK_UPPER = np.array([180, 255, 130])

# Red segments (0-10 and 170-180)
_HSV_RED1_LOWER = np.array([0, 80, 100])
_HSV_RED1_UPPER = np.array([10, 255, 255])
_HSV_RED2_LOWER = np.array([170, 80, 100])
_HSV_RED2_UPPER = np.array([180, 255, 255])

# Faded Red for masked bottom cards (lower Saturation/Value)
_HSV_RED_FADED1_LOWER = np.array([0, 20, 60])
_HSV_RED_FADED1_UPPER = np.array([10, 255, 255])
_HSV_RED_FADED2_LOWER = np.array([170, 20, 60])
_HSV_RED_FADED2_UPPER = np.array([180, 255, 255])

# Faded Dark for masked bottom cards (allow higher Value, strictly low Saturation)
_HSV_DARK_FADED_LOWER = np.array([0, 0, 130])
_HSV_DARK_FADED_UPPER = np.array([180, 70, 210])  # limit Saturation to avoid colors, limit Value to avoid pure white
# Very light low-saturation glyphs under white mask (top_cards only).
_HSV_GRAY_FADED_LOWER = np.array([0, 0, 165])
_HSV_GRAY_FADED_UPPER = np.array([180, 85, 255])

_TOP_CARDS_BLACKHAT_KERNEL = (7, 7)
_TOP_CARDS_BLACKHAT_THRESHOLD = 14
_TOP_CARDS_STROKE_DILATE_KERNEL = 2
_TOP_CARDS_STROKE_DILATE_ITERS = 1

_JOKER_SAT_THRESHOLD = 60
_TOP_CARDS_JOKER_SAT_THRESHOLD = 40
_MERGE_GAP = 8
# Stricter filtering to match collector
_MIN_CONTOUR_H = 12
_MIN_CONTOUR_W = 4
_MIN_CONTOUR_AREA = 60
_MAX_CONTOUR_W_RATIO = 0.48
_MAX_CONTOUR_ASPECT = 8.0
_MIN_CONTOUR_ASPECT = 0.25
_LEFT_EDGE_NOISE_RATIO = 0.02
_LEFT_EDGE_WIDE_RATIO = 0.16

_DEFAULT_STRICT_MODE = True
_DEFAULT_MIN_CONFIDENCE_FLOOR = 0.62
_DEFAULT_MAX_DISTANCE_RATIO = 0.64
_DEFAULT_MIN_MARGIN_RATIO = 0.0
_DEFAULT_MIN_FG_RATIO = 0.008
_DEFAULT_MAX_FG_RATIO = 0.930
_DEFAULT_JOKER_MIN_CONF = 0.72
_DEFAULT_LABEL_CAP_MULTIPLIER = 2.2
_DEFAULT_LABEL_CAP_QUANTILE = 0.98

# Map KNN folder labels to project-standard card values
_LABEL_MAP = {
    "D": "大王",
    "X": "小王",
    "Big_Joker": "大王",
    "Small_Joker": "小王",
    "Joker": "小王",  # fallback
}


class KNNEngine:
    """HSV + contour + KNN card recognizer.

    Drop-in replacement for template-matching in ``Recognizer``.
    Must be trained from labelled samples before use.
    """

    def __init__(
        self,
        dataset_dir: str,
        norm_size: int = _DEFAULT_NORM_SIZE,
        strict_mode: bool = _DEFAULT_STRICT_MODE,
        min_confidence_floor: float = _DEFAULT_MIN_CONFIDENCE_FLOOR,
        max_distance_ratio: float = _DEFAULT_MAX_DISTANCE_RATIO,
        min_margin_ratio: float = _DEFAULT_MIN_MARGIN_RATIO,
        min_fg_ratio: float = _DEFAULT_MIN_FG_RATIO,
        max_fg_ratio: float = _DEFAULT_MAX_FG_RATIO,
        joker_min_confidence: float = _DEFAULT_JOKER_MIN_CONF,
        top_cards_joker_saturation_threshold: float = _TOP_CARDS_JOKER_SAT_THRESHOLD,
        top_cards_stroke_dilate_kernel: int = _TOP_CARDS_STROKE_DILATE_KERNEL,
        top_cards_stroke_dilate_iterations: int = _TOP_CARDS_STROKE_DILATE_ITERS,
        label_cap_multiplier: float = _DEFAULT_LABEL_CAP_MULTIPLIER,
        label_cap_quantile: float = _DEFAULT_LABEL_CAP_QUANTILE,
    ):
        self.dataset_dir = Path(dataset_dir)
        self.norm_size = (norm_size, norm_size)
        self.strict_mode = bool(strict_mode)
        self.min_confidence_floor = max(0.0, min(float(min_confidence_floor), 0.999))
        self.max_distance_ratio = max(0.0, min(float(max_distance_ratio), 1.0))
        self.min_margin_ratio = max(0.0, min(float(min_margin_ratio), 1.0))
        self.min_fg_ratio = max(0.0, min(float(min_fg_ratio), 1.0))
        self.max_fg_ratio = max(self.min_fg_ratio, min(float(max_fg_ratio), 1.0))
        self.joker_min_confidence = max(self.min_confidence_floor, min(float(joker_min_confidence), 0.999))
        self.top_cards_joker_saturation_threshold = max(
            0.0,
            min(float(top_cards_joker_saturation_threshold), 255.0),
        )
        self.top_cards_stroke_dilate_kernel = max(
            1,
            min(int(top_cards_stroke_dilate_kernel), 5),
        )
        self.top_cards_stroke_dilate_iterations = max(
            0,
            min(int(top_cards_stroke_dilate_iterations), 3),
        )
        self.label_cap_multiplier = max(1.0, float(label_cap_multiplier))
        self.label_cap_quantile = max(0.5, min(float(label_cap_quantile), 0.995))
        self.knn: Optional[object] = None
        self._train_labels: Optional[np.ndarray] = None
        self._feature_dim = int(self.norm_size[0] * self.norm_size[1])
        self._max_distance = float(math.sqrt(float(max(1, self._feature_dim))))
        self._label_distance_caps: Dict[str, float] = {}
        self.is_trained = False
        self._train()

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _train(self) -> bool:
        """Load labelled samples from dataset_dir and fit 1-NN."""
        if not self.dataset_dir.exists():
            logger.warning("KNN 样本目录不存在: %s", self.dataset_dir)
            return False

        subfolders = [f for f in self.dataset_dir.iterdir() if f.is_dir()]
        if not subfolders:
            logger.warning("KNN 样本目录为空（无子文件夹）: %s", self.dataset_dir)
            return False

        X: list = []
        y: list = []
        for folder in subfolders:
            label = folder.name
            for png in folder.glob("*.png"):
                img = cv2.imread(str(png), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                if img.shape[:2] != self.norm_size:
                    img = cv2.resize(img, self.norm_size)
                X.append(img.flatten().astype(np.float32) / 255.0)
                y.append(label)

        if not X:
            logger.warning("KNN 样本为空，无法训练")
            return False

        from sklearn.neighbors import KNeighborsClassifier

        train_x = np.asarray(X, dtype=np.float32)
        train_y = np.asarray(y, dtype=object)

        self.knn = KNeighborsClassifier(n_neighbors=1)
        self.knn.fit(train_x, train_y)
        self._train_labels = train_y
        self._feature_dim = int(train_x.shape[1]) if train_x.ndim == 2 else self._feature_dim
        self._max_distance = float(math.sqrt(float(max(1, self._feature_dim))))
        self._label_distance_caps = self._build_label_distance_caps(train_x, train_y)
        self.is_trained = True
        logger.info(
            "KNN 引擎训练完毕，标签: %s，样本: %d，strict=%s, conf>=%.2f",
            sorted(set(y)),
            len(X),
            self.strict_mode,
            self.min_confidence_floor,
        )
        return True

    def _build_label_distance_caps(self, train_x: np.ndarray, train_y: np.ndarray) -> Dict[str, float]:
        """Estimate per-label maximal allowed NN distance from dataset itself."""
        caps: Dict[str, float] = {}
        if train_x.ndim != 2 or train_x.shape[0] < 3:
            return caps

        try:
            from sklearn.neighbors import NearestNeighbors
        except Exception:
            return caps

        labels = sorted(set(str(v) for v in train_y.tolist()))
        for label in labels:
            idx = np.where(train_y == label)[0]
            if idx.size < 4:
                continue
            vec = train_x[idx]
            n_neighbors = 2 if idx.size >= 2 else 1
            try:
                nbrs = NearestNeighbors(n_neighbors=n_neighbors)
                nbrs.fit(vec)
                distances, _ = nbrs.kneighbors(vec, return_distance=True)
            except Exception:
                continue

            if distances.size == 0:
                continue
            nearest_same = distances[:, 1] if distances.shape[1] > 1 else distances[:, 0]
            if nearest_same.size == 0:
                continue
            q = float(np.quantile(nearest_same, self.label_cap_quantile))
            cap = max(1e-6, q * self.label_cap_multiplier, self._max_distance * 0.08)
            caps[label] = float(cap)

        return caps

    # ------------------------------------------------------------------
    # Public API — same return format as _match_templates_in_region
    # ------------------------------------------------------------------

    def classify_region(
        self,
        img_cv: np.ndarray,
        region_bbox: Tuple[int, int, int, int],
        min_confidence: float = 0.0,
        region_name: str = "",
    ) -> List[Dict]:
        """Recognize cards inside *region_bbox* of *img_cv*.

        Parameters
        ----------
        img_cv : BGR ndarray (full screenshot)
        region_bbox : (x1, y1, x2, y2) absolute pixel region

        Returns
        -------
        List of dicts compatible with Recognizer detection format::

            {
                "value": "3",          # card rank label
                "position": (cx, cy),  # absolute center in full image
                "confidence": 0.93,    # derived from nearest-neighbor distance
                "bbox": (x, y, w, h), # absolute bbox in full image
            }
        """
        if not self.is_trained:
            return []

        x1, y1, x2, y2 = region_bbox
        region = img_cv[y1:y2, x1:x2]
        if region.size == 0:
            return []

        region_name = str(region_name or "").strip().lower()
        features, visuals = self._extract_features(region, region_name=region_name)
        if not features:
            return []

        feature_vecs = np.asarray(features, dtype=np.float32)
        preds = self.knn.predict(feature_vecs)
        distances = None
        neighbor_indices = None
        neighbor_count = 1
        if hasattr(self.knn, "kneighbors"):
            try:
                fit_x = getattr(self.knn, "_fit_X", None)
                fit_count = int(fit_x.shape[0]) if fit_x is not None and hasattr(fit_x, "shape") else 1
                neighbor_count = max(1, min(3, fit_count))
                distances, neighbor_indices = self.knn.kneighbors(
                    feature_vecs,
                    n_neighbors=neighbor_count,
                    return_distance=True,
                )
            except Exception:
                distances = None
                neighbor_indices = None

        detections: List[Dict] = []
        relaxed_non_hand = region_name in {"played_left", "played_right", "played_me", "top_cards"}
        strict_for_region = self.strict_mode and (not relaxed_non_hand)
        if strict_for_region:
            effective_min_conf = max(float(min_confidence), self.min_confidence_floor)
        elif relaxed_non_hand:
            # 非手牌区域放宽，但保留最低置信度下限。
            # 底牌区(top_cards)使用用户传入阈值，不再额外设置下限。
            if region_name == "top_cards":
                effective_min_conf = max(0.0, float(min_confidence))
            else:
                effective_min_conf = max(0.55, float(min_confidence) - 0.05)
        else:
            effective_min_conf = max(0.0, float(min_confidence))
        for i, raw_label in enumerate(preds):
            label = str(raw_label)
            nn_distance = float(distances[i][0]) if distances is not None else 0.0
            confidence = self._distance_to_confidence(nn_distance, self._feature_dim)
            if confidence < effective_min_conf:
                continue

            # Strict gate: reject far / ambiguous / out-of-class-distance candidates.
            if strict_for_region:
                distance_ratio = nn_distance / max(self._max_distance, 1e-6)
                if distance_ratio > self.max_distance_ratio:
                    continue

                label_cap = self._label_distance_caps.get(label)
                if label_cap is not None and nn_distance > float(label_cap):
                    continue

                if distances is not None and neighbor_count > 1 and distances.shape[1] > 1:
                    margin_ratio: Optional[float] = None
                    has_diff_label_neighbor = False
                    if neighbor_indices is not None and self._train_labels is not None:
                        for k in range(1, distances.shape[1]):
                            nei_idx = int(neighbor_indices[i][k])
                            if nei_idx < 0 or nei_idx >= self._train_labels.shape[0]:
                                continue
                            nei_label = str(self._train_labels[nei_idx])
                            if nei_label != label:
                                d2 = float(distances[i][k])
                                margin_ratio = (d2 - nn_distance) / max(self._max_distance, 1e-6)
                                has_diff_label_neighbor = True
                                break
                    # 如果拿不到邻居标签信息，再退化使用第2近邻；否则仅在“不同标签邻居”存在时应用门限。
                    if margin_ratio is None and neighbor_indices is None:
                        d2 = float(distances[i][1])
                        margin_ratio = (d2 - nn_distance) / max(self._max_distance, 1e-6)
                        has_diff_label_neighbor = True
                    if has_diff_label_neighbor and margin_ratio is not None and margin_ratio < self.min_margin_ratio:
                        continue
            elif relaxed_non_hand:
                # 非手牌仅保留宽松距离上限，底牌区再放宽一档。
                distance_ratio = nn_distance / max(self._max_distance, 1e-6)
                max_ratio = 0.94 if region_name == "top_cards" else 0.92
                if distance_ratio > max_ratio:
                    continue

            # Joker shape correction: only apply to joker-like labels.
            # Keep J independent from D/X to avoid J->joker false correction.
            if (
                confidence >= self.joker_min_confidence
                and visuals[i].get("is_joker_shape")
                and label in ("D", "X")
            ):
                hsv_crop = visuals[i]["hsv"]
                s_mean = float(np.mean(hsv_crop[:, :, 1]))
                sat_threshold = (
                    self.top_cards_joker_saturation_threshold
                    if region_name == "top_cards"
                    else _JOKER_SAT_THRESHOLD
                )
                label = "Big_Joker" if s_mean > sat_threshold else "Small_Joker"

            # Joker color split (standard case if label was already Joker)
            elif confidence >= self.joker_min_confidence and label == "Joker":
                hsv_crop = visuals[i]["hsv"]
                s_mean = float(np.mean(hsv_crop[:, :, 1]))
                sat_threshold = (
                    self.top_cards_joker_saturation_threshold
                    if region_name == "top_cards"
                    else _JOKER_SAT_THRESHOLD
                )
                label = "Big_Joker" if s_mean > sat_threshold else "Small_Joker"

            # Normalize label to project standard
            value = _LABEL_MAP.get(label, label)

            rx, ry, rw, rh = visuals[i]["rect"]
            abs_x = x1 + rx
            abs_y = y1 + ry
            cx = abs_x + rw // 2
            cy = abs_y + rh // 2

            detections.append(
                {
                    "value": value,
                    "position": (cx, cy),
                    "confidence": float(confidence),
                    "distance": nn_distance,
                    "bbox": (abs_x, abs_y, rw, rh),
                }
            )

        # Sort left to right
        detections.sort(key=lambda d: d["position"][0])
        return detections

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _extract_features(
        self, img_bgr: np.ndarray, region_name: str = ""
    ) -> Tuple[List[np.ndarray], List[Dict]]:
        """HSV threshold → contour detection → merge → normalize."""
        region_name = str(region_name or "").strip().lower()
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # Combine masks for black (low val) and red (two hue ranges)
        mask_dark = cv2.inRange(hsv, _HSV_DARK_LOWER, _HSV_DARK_UPPER)
        mask_red1 = cv2.inRange(hsv, _HSV_RED1_LOWER, _HSV_RED1_UPPER)
        mask_red2 = cv2.inRange(hsv, _HSV_RED2_LOWER, _HSV_RED2_UPPER)
        mask = mask_dark | mask_red1 | mask_red2

        # Special casing for "top_cards" (bottom cards) which might be faded/masked
        if region_name == "top_cards":
            mask_faded1 = cv2.inRange(hsv, _HSV_RED_FADED1_LOWER, _HSV_RED_FADED1_UPPER)
            mask_faded2 = cv2.inRange(hsv, _HSV_RED_FADED2_LOWER, _HSV_RED_FADED2_UPPER)
            mask_dark_faded = cv2.inRange(hsv, _HSV_DARK_FADED_LOWER, _HSV_DARK_FADED_UPPER)
            mask_gray_faded = cv2.inRange(hsv, _HSV_GRAY_FADED_LOWER, _HSV_GRAY_FADED_UPPER)
            # Black-hat highlights dark text strokes on bright/whitened overlays.
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            blackhat_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, _TOP_CARDS_BLACKHAT_KERNEL)
            blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, blackhat_kernel)
            _, mask_blackhat = cv2.threshold(
                blackhat, _TOP_CARDS_BLACKHAT_THRESHOLD, 255, cv2.THRESH_BINARY
            )
            # CLAHE + Otsu keeps dark glyphs visible under white overlay.
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray_enhanced = clahe.apply(gray)
            _, mask_otsu = cv2.threshold(
                gray_enhanced,
                0,
                255,
                cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
            )
            # Adaptive inverse threshold keeps thin dark glyph strokes under white mask.
            gray_blur = cv2.GaussianBlur(gray, (3, 3), 0)
            mask_adaptive = cv2.adaptiveThreshold(
                gray_blur,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV,
                15,
                3,
            )
            adaptive_gate = cv2.bitwise_or(mask_dark, mask_dark_faded)
            adaptive_gate = cv2.bitwise_or(adaptive_gate, mask_gray_faded)
            adaptive_gate = cv2.dilate(adaptive_gate, np.ones((3, 3), np.uint8), iterations=1)
            mask_adaptive = cv2.bitwise_and(mask_adaptive, adaptive_gate)
            otsu_gate = cv2.bitwise_or(adaptive_gate, mask_faded1 | mask_faded2)
            mask_otsu = cv2.bitwise_and(mask_otsu, otsu_gate)
            mask = (
                mask
                | mask_faded1
                | mask_faded2
                | mask_dark_faded
                | mask_gray_faded
                | mask_blackhat
                | mask_otsu
                | mask_adaptive
            )

        kernel = np.ones((2, 2), np.uint8)
        dilate_iters = 1
        mask = cv2.dilate(mask, kernel, iterations=dilate_iters)
        if region_name == "top_cards":
            # Bottom cards are physically smaller; thicken strokes so they align
            # better with the shared 32x32 hand-card KNN samples.
            if self.top_cards_stroke_dilate_iterations > 0:
                stroke_kernel = np.ones(
                    (self.top_cards_stroke_dilate_kernel, self.top_cards_stroke_dilate_kernel),
                    np.uint8,
                )
                mask = cv2.dilate(
                    mask,
                    stroke_kernel,
                    iterations=self.top_cards_stroke_dilate_iterations,
                )
            close_kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel, iterations=1)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        valid = []
        is_my_cards = region_name in {"", "my_cards"}
        is_top_cards = region_name == "top_cards"
        img_h, img_w = img_bgr.shape[:2]
        # Do not trim top_cards at the right edge: a tight ROI can otherwise drop
        # the third landlord bottom card near the boundary.
        if region_name == "top_cards":
            x_limit_right = img_w
        else:
            x_limit_right = int(img_w * 0.95)
        max_w_ratio = _MAX_CONTOUR_W_RATIO if is_my_cards else min(0.70, _MAX_CONTOUR_W_RATIO + 0.20)
        max_w = max(2, int(img_w * max_w_ratio))
        left_guard = max(1, int(img_w * _LEFT_EDGE_NOISE_RATIO))
        left_wide = max(10, int(img_w * _LEFT_EDGE_WIDE_RATIO))
        min_h = _MIN_CONTOUR_H
        min_w = _MIN_CONTOUR_W
        min_area = _MIN_CONTOUR_AREA
        min_aspect = _MIN_CONTOUR_ASPECT
        max_aspect = _MAX_CONTOUR_ASPECT
        if is_top_cards:
            # White overlay makes glyph strokes thinner and smaller in top_cards.
            min_h = max(10, _MIN_CONTOUR_H - 2)
            min_w = max(3, _MIN_CONTOUR_W - 1)
            min_area = max(36, int(_MIN_CONTOUR_AREA * 0.6))
            min_aspect = max(0.20, _MIN_CONTOUR_ASPECT - 0.05)
            max_aspect = max(9.2, _MAX_CONTOUR_ASPECT + 0.8)

        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            # Filter noise
            if h < min_h or w < min_w:
                continue
            if (w * h) < min_area:
                continue
            if w > max_w:
                continue
            aspect = (h / max(w, 1))
            if aspect < min_aspect or aspect > max_aspect:
                continue
            if x < 6 and w < 6:
                continue
            if (x + w) > x_limit_right:
                continue
            # 20 张牌场景中，最左侧边缘噪声+牌面组合常出现大块假轮廓，直接抑制
            if is_my_cards and x <= left_guard and w >= left_wide and h >= int(img_h * 0.72):
                continue
            valid.append((x, y, w, h))

        valid.sort(key=lambda r: r[0])

        # Merge adjacent contours (handles '10' split)
        merged = []
        skip = False
        for i in range(len(valid)):
            if skip:
                skip = False
                continue
            x, y, w, h = valid[i]
            if i < len(valid) - 1:
                nx, ny, nw, nh = valid[i + 1]
                if (nx - (x + w)) < _MERGE_GAP:
                    mx = x
                    my = min(y, ny)
                    mw = (nx + nw) - x
                    mh = max(y + h, ny + nh) - my
                    merged.append((mx, my, mw, mh))
                    skip = True
                    continue
            merged.append((x, y, w, h))

        features = []
        visuals = []
        for (x, y, w, h) in merged:
            roi = mask[y : y + h, x : x + w]
            if roi.size == 0:
                continue
            resized = cv2.resize(roi, self.norm_size, interpolation=cv2.INTER_NEAREST)
            fg_ratio = float(np.count_nonzero(resized)) / float(resized.size)
            min_fg = self.min_fg_ratio if is_my_cards else max(0.0, self.min_fg_ratio - 0.006)
            max_fg = self.max_fg_ratio if is_my_cards else min(1.0, self.max_fg_ratio + 0.04)
            # 前景比过滤只对手牌区严格生效；出牌区/底牌区容易受动画与缩放影响，放宽避免漏检
            if self.strict_mode and is_my_cards and (fg_ratio < min_fg or fg_ratio > max_fg):
                continue
            feat = resized.flatten().astype(np.float32) / 255.0
            features.append(feat)

            # Recalculate is_joker_shape for the MERGED rect
            is_joker_shape = (
                (h / w) > 1.85
                and h >= max(_MIN_CONTOUR_H, int(img_h * 0.18))
                and 0.08 <= fg_ratio <= 0.70
            ) if w > 0 else False

            visuals.append(
                {
                    "hsv": hsv[y : y + h, x : x + w],
                    "bgr": img_bgr[y : y + h, x : x + w],
                    "rect": (x, y, w, h),
                    "is_joker_shape": is_joker_shape,
                    "fg_ratio": fg_ratio,
                }
            )

        return features, visuals

    @staticmethod
    def _distance_to_confidence(distance: float, feature_dim: int) -> float:
        """Map 1-NN Euclidean distance to a normalized confidence in [0, 1]."""
        if feature_dim <= 0:
            return 0.0
        max_distance = float(np.sqrt(float(feature_dim)))
        if max_distance <= 1e-9:
            return 0.0
        ratio = max(0.0, min(float(distance) / max_distance, 1.0))
        return 1.0 - ratio
