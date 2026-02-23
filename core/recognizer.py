"""Template and feature-based recognition for game elements."""

from __future__ import annotations

import logging
import os
import time
from collections import Counter
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from core.cnn_engine import CNNEngine
from core.knn_engine import KNNEngine
from core.play_tracker import PlayedCardsTracker
from core.yolo_engine import YOLOEngine

RANK_ONLY_CARD_NAMES = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"]
CARD_TEMPLATE_MODES = {"rank_only", "legacy_suit"}
JOKER_CARD_NAMES = {"小王", "大王"}
JOKER_J_CONFLICT_NAMES = JOKER_CARD_NAMES | {"J"}
BUTTON_OVERLAP_CONFLICT_GROUPS = (("double", "super_double"),)
BUTTON_CONFUSABLE_MAP = {
    "double": ("super_double",),
    "super_double": ("double",),
}
FULL_WINDOW_PRIORITY_BUTTONS = {"game_over", "continue_game", "start_game"}


class Recognizer:
    """Recognizes cards/buttons and builds structured state from screenshots."""

    def __init__(self, window_manager, config: dict) -> None:
        self.window_mgr = window_manager
        self.config = config
        self.logger = logging.getLogger(__name__)

        recog_cfg = config.get("recognition", {})
        self.card_template_mode = str(recog_cfg.get("card_template_mode", "rank_only"))
        self.expected_start_hand_count = int(recog_cfg.get("expected_start_hand_count", 17))
        self.enable_played_card_tracking = bool(recog_cfg.get("enable_played_card_tracking", True))

        self.match_threshold = float(recog_cfg.get("match_threshold", 0.85))
        self.button_match_threshold = float(recog_cfg.get("button_match_threshold", self.match_threshold))
        self.played_card_match_threshold = float(
            recog_cfg.get("played_card_match_threshold", 0.80)
        )
        self.bottom_card_match_threshold = float(
            recog_cfg.get("bottom_card_match_threshold", self.played_card_match_threshold)
        )

        self.card_distance_threshold = int(recog_cfg.get("card_distance_threshold", 20))
        default_my_card_distance_threshold = max(
            6,
            min(
                self.card_distance_threshold,
                int(round(float(self.card_distance_threshold) * 0.67)),
            ),
        )
        self.my_card_distance_threshold = max(
            4,
            min(
                self.card_distance_threshold,
                int(recog_cfg.get("my_card_distance_threshold", default_my_card_distance_threshold)),
            ),
        )
        default_my_card_duplicate_distance = max(
            2,
            min(
                self.my_card_distance_threshold,
                int(round(float(self.my_card_distance_threshold) * 0.55)),
            ),
        )
        self.my_card_duplicate_distance_threshold = max(
            2,
            min(
                self.my_card_distance_threshold,
                int(
                    recog_cfg.get(
                        "my_card_duplicate_distance_threshold",
                        default_my_card_duplicate_distance,
                    )
                ),
            ),
        )
        self.my_card_duplicate_iou_threshold = max(
            0.55,
            min(float(recog_cfg.get("my_card_duplicate_iou_threshold", 0.82)), 0.98),
        )
        self.played_card_distance_threshold = int(recog_cfg.get("played_card_distance_threshold", 16))
        self.played_pair_duplicate_max_dx = max(
            4,
            int(
                recog_cfg.get(
                    "played_pair_duplicate_max_dx",
                    max(8, self.played_card_distance_threshold - 1),
                )
            ),
        )
        self.bottom_card_distance_threshold = int(
            recog_cfg.get(
                "bottom_card_distance_threshold",
                max(8, min(self.played_card_distance_threshold, 12)),
            )
        )
        self.enable_landlord_bottom_tracking = bool(recog_cfg.get("enable_landlord_bottom_tracking", True))
        self.bottom_card_region_margin = max(
            0.0,
            min(float(recog_cfg.get("bottom_card_region_margin", 0.03)), 0.20),
        )
        self.bottom_card_relaxed_threshold = max(
            0.0,
            min(
                self.bottom_card_match_threshold,
                float(
                    recog_cfg.get(
                        "bottom_card_relaxed_threshold",
                        max(0.0, self.bottom_card_match_threshold - 0.08),
                    )
                ),
            ),
        )
        self.bottom_card_relaxed_margin = max(
            self.bottom_card_region_margin,
            min(
                0.20,
                float(
                    recog_cfg.get(
                        "bottom_card_relaxed_margin",
                        self.bottom_card_region_margin + 0.03,
                    )
                ),
            ),
        )
        self.top_cards_hybrid_fallback = bool(recog_cfg.get("top_cards_hybrid_fallback", True))
        self.top_cards_hybrid_fallback_when_dedicated_cnn = bool(
            recog_cfg.get("top_cards_hybrid_fallback_when_dedicated_cnn", False)
        )
        self.top_cards_disable_template_fallback = bool(
            recog_cfg.get("top_cards_disable_template_fallback", True)
        )
        self.top_cards_force_dedicated_cnn = bool(
            recog_cfg.get("top_cards_force_dedicated_cnn", True)
        )
        self.top_cards_hybrid_min_cards = max(
            1,
            int(recog_cfg.get("top_cards_hybrid_min_cards", 3)),
        )
        self.top_cards_hybrid_low_confidence_trigger = max(
            0.0,
            min(
                float(recog_cfg.get("top_cards_hybrid_low_confidence_trigger", 0.24)),
                1.0,
            ),
        )
        self.top_cards_template_fallback_threshold = max(
            0.0,
            min(
                float(
                    recog_cfg.get(
                        "top_cards_template_fallback_threshold",
                        self.bottom_card_relaxed_threshold,
                    )
                ),
                1.0,
            ),
        )
        self.top_cards_template_fallback_margin = max(
            self.bottom_card_region_margin,
            min(
                0.25,
                float(
                    recog_cfg.get(
                        "top_cards_template_fallback_margin",
                        self.bottom_card_relaxed_margin,
                    )
                ),
            ),
        )
        self.top_cards_template_max_candidates = max(
            3,
            int(recog_cfg.get("top_cards_template_max_candidates", 8)),
        )
        self.enable_top_cards_template_bank = bool(
            recog_cfg.get("enable_top_cards_template_bank", True)
        )
        self.top_cards_template_dir = str(
            recog_cfg.get("top_cards_template_dir", "datasets/bottom_cards/labeled")
        ).strip()
        self.top_cards_template_rank_only_first = bool(
            recog_cfg.get("top_cards_template_rank_only_first", True)
        )
        self.top_cards_template_per_label_limit = max(
            1,
            min(int(recog_cfg.get("top_cards_template_per_label_limit", 12)), 32),
        )
        self.bottom_nine_q_shape_refine = bool(
            recog_cfg.get("bottom_nine_q_shape_refine", True)
        )
        self.bottom_nine_q_shape_min_score = max(
            -1.0,
            min(float(recog_cfg.get("bottom_nine_q_shape_min_score", 0.30)), 1.0),
        )
        self.bottom_nine_q_shape_margin = max(
            0.0,
            min(float(recog_cfg.get("bottom_nine_q_shape_margin", 0.03)), 1.0),
        )
        self.top_cards_cnn_empty_debug_probe = bool(
            recog_cfg.get("top_cards_cnn_empty_debug_probe", True)
        )
        self.top_cards_cnn_empty_debug_interval = max(
            0.0,
            float(recog_cfg.get("top_cards_cnn_empty_debug_interval", 2.0)),
        )
        self.top_cards_duplicate_consistency_check = bool(
            recog_cfg.get("top_cards_duplicate_consistency_check", True)
        )
        self.top_cards_duplicate_consistency_min_alt_conf = max(
            0.0,
            min(float(recog_cfg.get("top_cards_duplicate_consistency_min_alt_conf", 0.60)), 0.999),
        )
        self.top_cards_duplicate_consistency_mismatch_slots = max(
            1,
            min(int(recog_cfg.get("top_cards_duplicate_consistency_mismatch_slots", 2)), 3),
        )
        self.bottom_candidate_memory_seconds = max(
            0.0,
            float(recog_cfg.get("bottom_candidate_memory_seconds", 2.4)),
        )
        self.bottom_slot_merge_x_threshold = max(
            6,
            int(
                recog_cfg.get(
                    "bottom_slot_merge_x_threshold",
                    max(10, self.bottom_card_distance_threshold + 2),
                )
            ),
        )
        self.played_card_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("played_card_scale_min", 0.50)),
            float(recog_cfg.get("played_card_scale_max", 0.90)),
            float(recog_cfg.get("played_card_scale_step", 0.08)),
        )
        self.played_rank_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("played_rank_scale_min", self.played_card_scale_candidates[0])),
            float(recog_cfg.get("played_rank_scale_max", self.played_card_scale_candidates[-1])),
            float(recog_cfg.get("played_rank_scale_step", 0.04)),
        )
        self.played_joker_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("played_joker_scale_min", self.played_card_scale_candidates[0])),
            float(recog_cfg.get("played_joker_scale_max", self.played_card_scale_candidates[-1])),
            float(recog_cfg.get("played_joker_scale_step", 0.04)),
        )
        self.my_cards_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("my_cards_scale_min", 0.82)),
            float(recog_cfg.get("my_cards_scale_max", 1.06)),
            float(recog_cfg.get("my_cards_scale_step", 0.04)),
        )
        self.my_cards_scale_limit = max(0, int(recog_cfg.get("my_cards_scale_limit", 0)))
        self.button_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("button_scale_min", 0.82)),
            float(recog_cfg.get("button_scale_max", 1.08)),
            float(recog_cfg.get("button_scale_step", 0.04)),
        )
        self.button_scale_limit = max(0, int(recog_cfg.get("button_scale_limit", 0)))
        self.anchor_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("anchor_scale_min", 0.82)),
            float(recog_cfg.get("anchor_scale_max", 1.08)),
            float(recog_cfg.get("anchor_scale_step", 0.04)),
        )
        self.bottom_card_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("bottom_card_scale_min", 0.74)),
            float(recog_cfg.get("bottom_card_scale_max", 0.94)),
            float(recog_cfg.get("bottom_card_scale_step", 0.06)),
        )
        self.bottom_rank_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("bottom_rank_scale_min", self.bottom_card_scale_candidates[0])),
            float(recog_cfg.get("bottom_rank_scale_max", self.bottom_card_scale_candidates[-1])),
            float(recog_cfg.get("bottom_rank_scale_step", 0.04)),
        )
        self.bottom_joker_scale_candidates = self._build_scale_candidates(
            float(recog_cfg.get("bottom_joker_scale_min", self.bottom_card_scale_candidates[0])),
            float(recog_cfg.get("bottom_joker_scale_max", self.bottom_card_scale_candidates[-1])),
            float(recog_cfg.get("bottom_joker_scale_step", 0.04)),
        )
        self.played_scale_limit = max(0, int(recog_cfg.get("played_scale_limit", 0)))
        self.bottom_scale_limit = max(0, int(recog_cfg.get("bottom_scale_limit", 0)))
        self.joker_prefer_margin = float(recog_cfg.get("joker_prefer_margin", 0.03))
        self.joker_color_weight = float(recog_cfg.get("joker_color_weight", 0.12))
        self.button_overlap_iou_threshold = float(recog_cfg.get("button_overlap_iou_threshold", 0.35))
        self.button_conflict_margin = float(recog_cfg.get("button_conflict_margin", 0.02))
        self.button_search_mode = str(recog_cfg.get("button_search_mode", "region")).strip().lower()
        if self.button_search_mode not in {"region", "region_first", "full_window"}:
            self.logger.warning("未知 button_search_mode=%s，回退为 region", self.button_search_mode)
            self.button_search_mode = "region"
        # Optional per-button regions: recognition.button_<name>_region
        # e.g. button_play_region, button_pass_region ...
        self.button_region_strict = bool(recog_cfg.get("button_region_strict", False))
        self.button_region_name_map: Dict[str, str] = {}
        self.played_region_margin = max(0.0, min(float(recog_cfg.get("played_region_margin", 0.06)), 0.40))
        self.button_scan_interval = max(0.0, float(recog_cfg.get("button_scan_interval", 0.05)))
        self.hand_scan_interval_active = max(
            0.0,
            float(recog_cfg.get("hand_scan_interval_active", 0.05)),
        )
        self.hand_scan_interval_idle = max(0.0, float(recog_cfg.get("hand_scan_interval_idle", 0.8)))
        self.scan_hand_when_waiting = bool(recog_cfg.get("scan_hand_when_waiting", False))
        self.empty_hand_keep_seconds = max(0.0, float(recog_cfg.get("empty_hand_keep_seconds", 6.0)))
        self.empty_hand_keep_min_count = max(1, int(recog_cfg.get("empty_hand_keep_min_count", 4)))
        self.played_scan_interval = max(0.0, float(recog_cfg.get("played_scan_interval", 0.45)))
        self.bottom_scan_interval = max(0.0, float(recog_cfg.get("bottom_scan_interval", 1.2)))
        self.bottom_scan_interval_incomplete = max(
            0.0,
            float(recog_cfg.get("bottom_scan_interval_incomplete", min(0.25, self.bottom_scan_interval))),
        )
        self.bottom_scan_during_calling = bool(recog_cfg.get("bottom_scan_during_calling", True))
        self.bottom_scan_interval_calling = max(
            0.0,
            float(
                recog_cfg.get(
                    "bottom_scan_interval_calling",
                    min(
                        0.10,
                        self.bottom_scan_interval_incomplete
                        if self.bottom_scan_interval_incomplete > 0.0
                        else self.bottom_scan_interval,
                    ),
                )
            ),
        )
        self.bottom_lock_after_badge = bool(recog_cfg.get("bottom_lock_after_badge", True))
        self.bottom_lock_min_consistent_frames = max(
            1,
            min(int(recog_cfg.get("bottom_lock_min_consistent_frames", 1)), 6),
        )
        self.badge_scan_interval = max(0.0, float(recog_cfg.get("badge_scan_interval", 0.8)))
        self.landlord_badge_match_threshold = max(
            0.0,
            min(float(recog_cfg.get("landlord_badge_match_threshold", 0.68)), 0.90),
        )
        self.landlord_badge_sticky_seconds = max(
            0.0,
            float(recog_cfg.get("landlord_badge_sticky_seconds", 8.0)),
        )
        self.pass_banner_scan_interval = max(0.0, float(recog_cfg.get("pass_banner_scan_interval", 0.25)))
        self.target_active_scan_hz = max(
            0.0,
            float(recog_cfg.get("target_active_scan_hz", 0.0)),
        )
        if self.target_active_scan_hz > 0.0:
            min_interval = max(0.0, 1.0 / self.target_active_scan_hz)
            self.button_scan_interval = min(self.button_scan_interval, min_interval)
            self.hand_scan_interval_active = min(self.hand_scan_interval_active, min_interval)
            self.played_scan_interval = min(self.played_scan_interval, min_interval)
            self.pass_banner_scan_interval = min(self.pass_banner_scan_interval, min_interval)
            self.badge_scan_interval = min(self.badge_scan_interval, min_interval)
            self.bottom_scan_interval = min(self.bottom_scan_interval, min_interval)
            self.bottom_scan_interval_incomplete = min(self.bottom_scan_interval_incomplete, min_interval)
            self.bottom_scan_interval_calling = min(self.bottom_scan_interval_calling, min_interval)
            self.logger.info(
                "统一高频识别已启用: %.2f Hz (interval<=%.3fs)",
                self.target_active_scan_hz,
                min_interval,
            )
        self.scale_refresh_interval = max(0.05, float(recog_cfg.get("scale_refresh_interval", 0.25)))
        self.disable_recognition_validation = bool(
            recog_cfg.get("disable_recognition_validation", False)
        )
        self.enable_played_me_scan = bool(recog_cfg.get("enable_played_me_scan", False))
        self.break_scale_on_hit_non_hand = bool(recog_cfg.get("break_scale_on_hit_non_hand", True))
        self.adaptive_scale_probe_on_miss = bool(recog_cfg.get("adaptive_scale_probe_on_miss", True))
        self.adaptive_scale_probe_relax = max(
            0.0,
            min(0.15, float(recog_cfg.get("adaptive_scale_probe_relax", 0.05))),
        )
        self.enable_hand_low_count_probe = bool(recog_cfg.get("enable_hand_low_count_probe", True))
        self.hand_low_count_probe_threshold = max(
            0,
            int(recog_cfg.get("hand_low_count_probe_threshold", 3)),
        )
        self.max_hits_per_template_my_cards = max(
            2,
            int(recog_cfg.get("max_hits_per_template_my_cards", 6)),
        )
        self.max_hits_per_template_played = max(
            2,
            int(recog_cfg.get("max_hits_per_template_played", 4)),
        )
        self.max_hits_per_template_bottom = max(
            2,
            int(recog_cfg.get("max_hits_per_template_bottom", 3)),
        )
        self.system_pass_banner_match_threshold = float(
            recog_cfg.get("system_pass_banner_match_threshold", 0.75)
        )
        self.anchor_retry_interval = max(0.0, float(recog_cfg.get("anchor_retry_interval", 1.5)))
        self.use_anchor_calibration = bool(recog_cfg.get("use_anchor_calibration", True))
        self.bottom_cards_inner_padding = recog_cfg.get("bottom_cards_inner_padding")

        self.logger.info(
            "手牌去重策略: hand_dist=%d same_rank_dup_dist=%d same_rank_dup_iou=%.2f",
            int(self.my_card_distance_threshold),
            int(self.my_card_duplicate_distance_threshold),
            float(self.my_card_duplicate_iou_threshold),
        )
        
        # Validate padding structure
        if self.bottom_cards_inner_padding:
             if not isinstance(self.bottom_cards_inner_padding, dict):
                 self.bottom_cards_inner_padding = None
             else:
                 # Ensure keys exist
                 for k in ["top", "bottom", "left", "right"]:
                     if k not in self.bottom_cards_inner_padding:
                         self.bottom_cards_inner_padding[k] = 0.0

        self.region_origin = str(recog_cfg.get("region_origin", "bottom_left")).strip().lower()
        if self.region_origin not in {"top_left", "bottom_left"}:
            self.logger.warning("未知 region_origin=%s，回退为 bottom_left", self.region_origin)
            self.region_origin = "bottom_left"

        if self.card_template_mode not in CARD_TEMPLATE_MODES:
            self.logger.warning("未知 card_template_mode=%s，回退为 rank_only", self.card_template_mode)
            self.card_template_mode = "rank_only"

        self.base_regions: Dict[str, Tuple[float, float, float, float]] = {
            # Normalized regions in bottom-left origin by default.
            "my_cards": (0.15, 0.05, 0.85, 0.30),
            "left_cards": (0.05, 0.45, 0.30, 0.65),
            "top_cards": (0.35, 0.70, 0.65, 0.90),
            "buttons": (0.40, 0.05, 0.90, 0.20),
            "played_left": (0.18, 0.38, 0.38, 0.54),
            "played_right": (0.40, 0.55, 0.60, 0.70),
            "played_me": (0.38, 0.31, 0.62, 0.45),
            "landlord_badge_left": (0.02, 0.35, 0.25, 0.65),
            "landlord_badge_right": (0.75, 0.35, 0.98, 0.65),
            "landlord_badge_me": (0.05, 0.05, 0.65, 0.35),
            "landlord_badge_left_new": (0.02, 0.35, 0.25, 0.65),

            "system_pass_banner_left": (0.12, 0.42, 0.34, 0.60),
            "system_pass_banner_right": (0.39, 0.58, 0.61, 0.76),
            "system_pass_banner_me": (0.39, 0.32, 0.61, 0.50),
            "full_window": (0.0, 0.0, 1.0, 1.0),
        }
        custom_bottom_region = recog_cfg.get("bottom_cards_region")
        if isinstance(custom_bottom_region, (list, tuple)) and len(custom_bottom_region) == 4:
            self.base_regions["top_cards"] = self._sanitize_region(tuple(float(v) for v in custom_bottom_region))

        # Allow per-region overrides in config via "<region_name>_region".
        for region_key in list(self.base_regions.keys()):
            custom_region = recog_cfg.get(f"{region_key}_region")
            if isinstance(custom_region, (list, tuple)) and len(custom_region) == 4:
                self.base_regions[region_key] = self._sanitize_region(tuple(float(v) for v in custom_region))

        # Dynamic button-specific regions for acceleration.
        for cfg_key, custom_region in recog_cfg.items():
            if not (isinstance(cfg_key, str) and cfg_key.startswith("button_") and cfg_key.endswith("_region")):
                continue
            if not isinstance(custom_region, (list, tuple)) or len(custom_region) != 4:
                continue
            button_name = cfg_key[len("button_") : -len("_region")]
            if not button_name:
                continue
            region_name = f"button_{button_name}"
            self.base_regions[region_name] = self._sanitize_region(tuple(float(v) for v in custom_region))
            self.button_region_name_map[button_name] = region_name

        for region_key in list(self.base_regions.keys()):
            self.base_regions[region_key] = self._sanitize_region(self.base_regions[region_key])

        # ML engine settings: card_engine must be set before template loading
        self.card_engine = str(recog_cfg.get("card_engine", "template")).strip().lower()
        self.card_templates = self._load_card_templates() if self.card_engine != "knn" else {}
        self.top_cards_templates = self._load_top_cards_templates()
        self.button_templates = self._load_button_templates()
        self.anchor_template = self._load_anchor_template()
        self.landlord_badge_template = self._load_optional_template("landlord_badge_template", "templates/anchors/landlord_badge.png")
        self.system_pass_banner_template = self._load_optional_template(
            "system_pass_banner_template",
            "templates/anchors/system_pass_banner.png",
        )

        # ML engine (enabled via card_engine="knn" / "cnn" in config)
        self._knn_engine: Optional[KNNEngine] = None
        self._top_cards_cnn_engine: Optional[CNNEngine] = None
        self.knn_regions: set[str] = {"my_cards", "played_left", "played_right", "played_me", "top_cards"}
        self.knn_my_cards_raise_margin = max(
            0.0,
            min(float(recog_cfg.get("knn_my_cards_raise_margin", 0.05)), 0.20),
        )
        if self.card_engine in {"knn", "cnn", "yolo"}:
            self.knn_regions = {"my_cards", "played_left", "played_right", "played_me", "top_cards"}

            try:
                if self.card_engine == "yolo":
                    yolo_model_path = str(recog_cfg.get("yolo_model_path", "runs/yolo/cards_only_gpu/weights/best.pt"))
                    yolo_device = str(recog_cfg.get("yolo_device", "cpu"))
                    yolo_conf = max(0.0, min(float(recog_cfg.get("yolo_conf_threshold", 0.40)), 1.0))
                    yolo_iou = max(0.0, min(float(recog_cfg.get("yolo_iou_threshold", 0.45)), 1.0))
                    engine = YOLOEngine(
                        model_path=yolo_model_path,
                        device=yolo_device,
                        conf_threshold=yolo_conf,
                        iou_threshold=yolo_iou,
                    )
                    engine_name = "YOLO"
                    engine_source = f"model={yolo_model_path}"
                    engine_strict = False
                    engine_min_conf = yolo_conf
                elif self.card_engine == "knn":
                    knn_dataset = str(recog_cfg.get("knn_dataset_dir", "dataset"))
                    knn_norm = int(recog_cfg.get("knn_norm_size", 32))
                    knn_strict_mode = bool(recog_cfg.get("knn_strict_mode", True))
                    knn_min_confidence = max(0.0, min(float(recog_cfg.get("knn_min_confidence", 0.80)), 0.999))
                    knn_max_distance_ratio = max(
                        0.0, min(float(recog_cfg.get("knn_max_distance_ratio", 0.40)), 1.0)
                    )
                    knn_min_margin_ratio = max(
                        0.0, min(float(recog_cfg.get("knn_min_margin_ratio", 0.012)), 1.0)
                    )
                    knn_min_fg_ratio = max(0.0, min(float(recog_cfg.get("knn_min_fg_ratio", 0.05)), 1.0))
                    knn_max_fg_ratio = max(
                        knn_min_fg_ratio,
                        min(float(recog_cfg.get("knn_max_fg_ratio", 0.74)), 1.0),
                    )
                    knn_joker_min_conf = max(
                        knn_min_confidence,
                        min(float(recog_cfg.get("knn_joker_min_confidence", 0.86)), 0.999),
                    )
                    knn_top_cards_joker_sat_threshold = max(
                        0.0,
                        min(float(recog_cfg.get("knn_top_cards_joker_saturation_threshold", 40.0)), 255.0),
                    )
                    knn_top_cards_stroke_dilate_kernel = max(
                        1,
                        min(int(recog_cfg.get("knn_top_cards_stroke_dilate_kernel", 2)), 5),
                    )
                    knn_top_cards_stroke_dilate_iterations = max(
                        0,
                        min(int(recog_cfg.get("knn_top_cards_stroke_dilate_iterations", 1)), 3),
                    )
                    knn_label_cap_multiplier = max(
                        1.0,
                        float(recog_cfg.get("knn_label_cap_multiplier", 1.35)),
                    )
                    knn_label_cap_quantile = max(
                        0.5,
                        min(float(recog_cfg.get("knn_label_cap_quantile", 0.92)), 0.995),
                    )

                    engine = KNNEngine(
                        knn_dataset,
                        norm_size=knn_norm,
                        strict_mode=knn_strict_mode,
                        min_confidence_floor=knn_min_confidence,
                        max_distance_ratio=knn_max_distance_ratio,
                        min_margin_ratio=knn_min_margin_ratio,
                        min_fg_ratio=knn_min_fg_ratio,
                        max_fg_ratio=knn_max_fg_ratio,
                        joker_min_confidence=knn_joker_min_conf,
                        top_cards_joker_saturation_threshold=knn_top_cards_joker_sat_threshold,
                        top_cards_stroke_dilate_kernel=knn_top_cards_stroke_dilate_kernel,
                        top_cards_stroke_dilate_iterations=knn_top_cards_stroke_dilate_iterations,
                        label_cap_multiplier=knn_label_cap_multiplier,
                        label_cap_quantile=knn_label_cap_quantile,
                    )
                    engine_name = "KNN"
                    engine_source = f"dataset={knn_dataset}"
                    engine_strict = knn_strict_mode
                    engine_min_conf = knn_min_confidence
                else:
                    cnn_model_path = str(recog_cfg.get("cnn_model_path", "cnn_model.pth"))
                    cnn_device = str(recog_cfg.get("cnn_device", "cpu"))
                    cnn_norm = int(recog_cfg.get("cnn_norm_size", 32))
                    cnn_strict_mode = bool(recog_cfg.get("cnn_strict_mode", True))
                    cnn_min_confidence = max(0.0, min(float(recog_cfg.get("cnn_min_confidence", 0.80)), 0.999))
                    cnn_joker_min_conf = max(
                        cnn_min_confidence,
                        min(float(recog_cfg.get("cnn_joker_min_confidence", 0.86)), 0.999),
                    )
                    cnn_top_cards_joker_sat_threshold = max(
                        0.0,
                        min(float(recog_cfg.get("cnn_top_cards_joker_saturation_threshold", 40.0)), 255.0),
                    )
                    cnn_top_cards_stroke_dilate_kernel = max(
                        1,
                        min(int(recog_cfg.get("cnn_top_cards_stroke_dilate_kernel", 2)), 5),
                    )
                    cnn_top_cards_stroke_dilate_iterations = max(
                        0,
                        min(int(recog_cfg.get("cnn_top_cards_stroke_dilate_iterations", 1)), 3),
                    )
                    engine = CNNEngine(
                        model_path=cnn_model_path,
                        norm_size=cnn_norm,
                        strict_mode=cnn_strict_mode,
                        min_confidence_floor=cnn_min_confidence,
                        joker_min_confidence=cnn_joker_min_conf,
                        top_cards_joker_saturation_threshold=cnn_top_cards_joker_sat_threshold,
                        top_cards_stroke_dilate_kernel=cnn_top_cards_stroke_dilate_kernel,
                        top_cards_stroke_dilate_iterations=cnn_top_cards_stroke_dilate_iterations,
                        device=cnn_device,
                    )
                    engine_name = "CNN"
                    engine_source = f"model={cnn_model_path}"
                    engine_strict = cnn_strict_mode
                    engine_min_conf = cnn_min_confidence

                if engine.is_trained:
                    self._knn_engine = engine
                    self.logger.info(
                        "%s 引擎已加载 (%s, regions=%s, strict=%s, conf>=%.2f)",
                        engine_name,
                        engine_source,
                        sorted(self.knn_regions),
                        engine_strict,
                        engine_min_conf,
                    )
                else:
                    self.logger.warning("%s 模型未就绪，回退到模板匹配", engine_name)
                    self.card_engine = "template"
                    if not self.card_templates:
                        self.card_templates = self._load_card_templates()
            except Exception as exc:
                self.logger.warning("%s 引擎初始化失败: %s，回退到模板匹配", self.card_engine.upper(), exc)
                self.card_engine = "template"
                if not self.card_templates:
                    self.card_templates = self._load_card_templates()

        # Optional dedicated CNN for landlord bottom cards only.
        # It auto-loads dipai_cnn.pth when present, and can be overridden by config.
        self.enable_top_cards_dedicated_cnn = bool(recog_cfg.get("enable_top_cards_dedicated_cnn", True))
        top_cards_cnn_model_path = str(
            recog_cfg.get(
                "top_cards_cnn_model_path",
                recog_cfg.get("bottom_cnn_model_path", "dipai_cnn.pth"),
            )
        ).strip()
        top_cards_cnn_model_explicit = (
            "top_cards_cnn_model_path" in recog_cfg
            or "bottom_cnn_model_path" in recog_cfg
        )
        should_try_top_cards_cnn = self.enable_top_cards_dedicated_cnn and (
            self.card_engine in {"knn", "cnn"} or top_cards_cnn_model_explicit
        )
        if should_try_top_cards_cnn and top_cards_cnn_model_path:
            if os.path.exists(top_cards_cnn_model_path):
                try:
                    top_cnn_device = str(recog_cfg.get("top_cards_cnn_device", recog_cfg.get("cnn_device", "cpu")))
                    top_cnn_norm = int(recog_cfg.get("top_cards_cnn_norm_size", recog_cfg.get("cnn_norm_size", 32)))
                    top_cnn_strict_mode = bool(
                        recog_cfg.get("top_cards_cnn_strict_mode", recog_cfg.get("cnn_strict_mode", True))
                    )
                    top_cnn_min_confidence = max(
                        0.0,
                        min(
                            float(recog_cfg.get("top_cards_cnn_min_confidence", self.bottom_card_match_threshold)),
                            0.999,
                        ),
                    )
                    top_cnn_joker_min_conf = max(
                        top_cnn_min_confidence,
                        min(
                            float(recog_cfg.get("top_cards_cnn_joker_min_confidence", top_cnn_min_confidence)),
                            0.999,
                        ),
                    )
                    top_cnn_joker_sat_threshold = max(
                        0.0,
                        min(float(recog_cfg.get("top_cards_cnn_joker_saturation_threshold", 40.0)), 255.0),
                    )
                    top_cnn_joker_rb_diff_threshold = float(
                        recog_cfg.get("top_cards_cnn_joker_rb_diff_threshold", 30.0)
                    )
                    top_cnn_joker_split_mode = str(
                        recog_cfg.get("top_cards_cnn_joker_color_split_mode", "rb_diff")
                    )
                    top_cnn_stroke_dilate_kernel = max(
                        1,
                        min(int(recog_cfg.get("top_cards_cnn_stroke_dilate_kernel", 2)), 5),
                    )
                    top_cnn_stroke_dilate_iterations = max(
                        0,
                        min(int(recog_cfg.get("top_cards_cnn_stroke_dilate_iterations", 1)), 3),
                    )
                    self.top_cards_cnn_runtime_min_confidence = max(
                        0.0,
                        min(
                            float(
                                recog_cfg.get(
                                    "top_cards_cnn_runtime_min_confidence",
                                    top_cnn_min_confidence,
                                )
                            ),
                            0.999,
                        ),
                    )
                    top_engine = CNNEngine(
                        model_path=top_cards_cnn_model_path,
                        norm_size=top_cnn_norm,
                        strict_mode=top_cnn_strict_mode,
                        min_confidence_floor=top_cnn_min_confidence,
                        joker_min_confidence=top_cnn_joker_min_conf,
                        top_cards_joker_saturation_threshold=top_cnn_joker_sat_threshold,
                        top_cards_stroke_dilate_kernel=top_cnn_stroke_dilate_kernel,
                        top_cards_stroke_dilate_iterations=top_cnn_stroke_dilate_iterations,
                        device=top_cnn_device,
                        joker_color_split_mode=top_cnn_joker_split_mode,
                        joker_rb_diff_threshold=top_cnn_joker_rb_diff_threshold,
                        top_cards_joker_rb_diff_threshold=top_cnn_joker_rb_diff_threshold,
                    )
                    if top_engine.is_trained:
                        self._top_cards_cnn_engine = top_engine
                        self.knn_regions.add("top_cards")
                        self.logger.info(
                            "底牌专用CNN已加载 (model=%s, split=%s, rb_diff=%.1f)",
                            top_cards_cnn_model_path,
                            top_cnn_joker_split_mode,
                            top_cnn_joker_rb_diff_threshold,
                        )
                        self.logger.info(
                            "底牌专用CNN推理阈值: %.2f (UI底牌阈值=%.2f)",
                            self.top_cards_cnn_runtime_min_confidence,
                            self.bottom_card_match_threshold,
                        )
                    else:
                        self.logger.warning("底牌专用CNN未就绪: %s", top_cards_cnn_model_path)
                except Exception as exc:
                    self.logger.warning("底牌专用CNN初始化失败: %s", exc)
            elif top_cards_cnn_model_explicit:
                self.logger.warning("底牌专用CNN文件不存在: %s", top_cards_cnn_model_path)
        if not hasattr(self, "top_cards_cnn_runtime_min_confidence"):
            self.top_cards_cnn_runtime_min_confidence = max(
                0.0,
                min(
                    float(
                        recog_cfg.get(
                            "top_cards_cnn_runtime_min_confidence",
                            recog_cfg.get("top_cards_cnn_min_confidence", self.bottom_card_match_threshold),
                        )
                    ),
                    0.999,
                ),
            )

        self.current_scale: float = 1.0
        self._scaled_template_cache: Dict[Tuple[str, str, int], np.ndarray] = {}
        self._template_scale_preference: Dict[Tuple[str, str, str], float] = {}
        self._played_tracker = PlayedCardsTracker()
        self._latest_played_region_cards: Dict[str, List[str]] = {"left": [], "right": [], "me": []}
        self.played_region_motion_threshold = float(
            recog_cfg.get("played_region_motion_threshold", 2.2)
        )
        self.enable_played_region_motion_gate = bool(
            recog_cfg.get("enable_played_region_motion_gate", False)
        )
        self._played_region_thumbnails: Dict[str, Optional[np.ndarray]] = {
            "left": None,
            "right": None,
            "me": None,
        }
        self._top_cards_label_templates_cache: Dict[str, List[np.ndarray]] = {}
        self._top_cards_label_binary_templates_cache: Dict[str, List[np.ndarray]] = {}
        self._latest_hand_cards_positions: List[Dict] = []
        self._latest_landlord_bottom_cards_positions: List[Dict] = []
        self._bottom_cards_locked: bool = False
        self._bottom_lock_candidate_sig: Tuple[str, ...] = tuple()
        self._bottom_lock_candidate_hits: int = 0
        self._in_call_stage_ui: bool = False
        self._latest_landlord_badges: Dict[str, Dict] = {}
        self._latest_landlord_badges_ts: float = 0.0
        self._latest_system_pass_banner: Dict[str, Dict] = {}
        self._bottom_candidate_memory: List[Dict[str, float | str]] = []
        self._latest_button_positions: Dict[str, Dict] = {}
        self._last_hand_scan_ts: float = 0.0
        self._latest_non_empty_hand_ts: float = 0.0
        self._last_played_scan_ts: float = 0.0
        self._last_bottom_scan_ts: float = 0.0
        self._last_bottom_debug_probe_ts: float = 0.0
        self._last_badge_scan_ts: float = 0.0
        self._last_pass_banner_scan_ts: float = 0.0
        self._last_button_scan_ts: float = 0.0
        self._last_scale_refresh_ts: float = 0.0
        self._last_anchor_attempt_ts: float = 0.0
        self._last_anchor_warn_ts: float = 0.0

        self._warned_no_card_templates = False
        self._warned_no_button_templates = False
        self._warned_no_dedicated_bottom_cnn = False
        if self.button_region_name_map:
            self.logger.info(
                "加载了 %d 个按钮专属区域(button_region_strict=%s)",
                len(self.button_region_name_map),
                self.button_region_strict,
            )

    def reset_runtime_cache(self) -> None:
        """Clear round/runtime caches to avoid carrying stale recognition across restarts."""
        self._played_tracker.reset()
        self._latest_played_region_cards = {"left": [], "right": [], "me": []}
        self._played_region_thumbnails = {"left": None, "right": None, "me": None}

        self._latest_hand_cards_positions = []
        self._latest_non_empty_hand_ts = 0.0
        self._latest_landlord_bottom_cards_positions = []
        self._bottom_cards_locked = False
        self._bottom_lock_candidate_sig = tuple()
        self._bottom_lock_candidate_hits = 0
        self._in_call_stage_ui = False
        self._latest_landlord_badges = {}
        self._latest_landlord_badges_ts = 0.0
        self._latest_system_pass_banner = {}
        self._latest_button_positions = {}
        self._bottom_candidate_memory = []
        self._top_cards_label_templates_cache = {}
        self._top_cards_label_binary_templates_cache = {}

        self._last_hand_scan_ts = 0.0
        self._last_played_scan_ts = 0.0
        self._last_bottom_scan_ts = 0.0
        self._last_bottom_debug_probe_ts = 0.0
        self._last_badge_scan_ts = 0.0
        self._last_pass_banner_scan_ts = 0.0
        self._last_button_scan_ts = 0.0

    def _load_card_templates(self) -> Dict[str, np.ndarray]:
        """Load card templates from templates/cards with mode support."""
        template_dir = "templates/cards"

        if self.card_template_mode == "legacy_suit":
            templates = self._load_legacy_suit_card_templates(template_dir)
        else:
            templates = self._load_rank_only_card_templates(template_dir)
            if not templates:
                legacy_templates = self._load_legacy_suit_card_templates(template_dir)
                if legacy_templates:
                    self.logger.warning("未找到点数模板，已自动从 legacy_suit 模板降级加载")
                    templates = legacy_templates

        self.logger.info("加载了 %d 个牌模板（模式: %s）", len(templates), self.card_template_mode)
        return templates

    def _read_first_existing_template(
        self,
        template_dir: str,
        candidates: List[str],
    ) -> Tuple[Optional[np.ndarray], Optional[str]]:
        """Read first existing template image from candidate file list."""
        for filename in candidates:
            path = os.path.join(template_dir, filename)
            if not os.path.exists(path):
                continue
            img = cv2.imread(path)
            if img is None:
                self.logger.warning("模板读取失败: %s", path)
                continue
            return img, filename
        return None, None

    def _load_rank_only_card_templates(self, template_dir: str) -> Dict[str, np.ndarray]:
        """Load rank-only templates (no suit distinction except jokers)."""
        templates: Dict[str, np.ndarray] = {}

        for rank in RANK_ONLY_CARD_NAMES:
            img, used_filename = self._read_first_existing_template(
                template_dir,
                [f"{rank}.png", f"rank_{rank}.png", f"{rank.lower()}.png"],
            )
            if img is None:
                continue
            templates[rank] = img
            self.logger.debug("加载点数模板: %s <- %s", rank, used_filename)

        self._load_joker_templates(template_dir, templates)
        return templates

    def _load_legacy_suit_card_templates(self, template_dir: str) -> Dict[str, np.ndarray]:
        """Load suit templates but normalize output labels to rank-only values."""
        templates: Dict[str, np.ndarray] = {}
        suits = ["spade", "heart", "diamond", "club"]

        for rank in RANK_ONLY_CARD_NAMES:
            for suit in suits:
                filename = f"{suit}_{rank}.png"
                path = os.path.join(template_dir, filename)
                if not os.path.exists(path):
                    continue

                img = cv2.imread(path)
                if img is None:
                    self.logger.warning("模板读取失败: %s", path)
                    continue

                templates[rank] = img
                self.logger.debug("加载 legacy 花色模板并归一化: %s <- %s", rank, filename)
                break

        self._load_joker_templates(template_dir, templates)
        return templates

    def _load_joker_templates(self, template_dir: str, templates: Dict[str, np.ndarray]) -> None:
        """Load joker templates which are still color-sensitive by definition."""
        joker_files = {
            "小王": ["joker_small.png", "small_joker.png"],
            "大王": ["joker_big.png", "big_joker.png"],
        }
        for card_name, candidates in joker_files.items():
            img, used_filename = self._read_first_existing_template(template_dir, candidates)
            if img is None:
                continue
            templates[card_name] = img
            self.logger.debug("加载王模板: %s <- %s", card_name, used_filename)

    @staticmethod
    def _normalize_template_label(raw_label: str) -> str:
        """Normalize one template label to project rank tokens."""
        token = str(raw_label or "").strip()
        if not token:
            return ""
        low = token.lower()
        mapping = {
            "x": "小王",
            "small_joker": "小王",
            "smalljoker": "小王",
            "joker_small": "小王",
            "joker": "小王",
            "d": "大王",
            "big_joker": "大王",
            "bigjoker": "大王",
            "joker_big": "大王",
            "red_joker": "大王",
            "redjoker": "大王",
            "black_joker": "小王",
            "blackjoker": "小王",
        }
        if low in mapping:
            return mapping[low]
        up = token.upper()
        if up in {"3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"}:
            return up
        if token in {"小王", "大王"}:
            return token
        return ""

    @staticmethod
    def _synthesize_small_joker_from_big(big_template: np.ndarray) -> np.ndarray:
        """Create a darker low-saturation variant from big-joker template."""
        if big_template is None or big_template.size == 0:
            return big_template
        hsv = cv2.cvtColor(big_template, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.12
        hsv[:, :, 2] *= 0.72
        hsv = np.clip(hsv, 0.0, 255.0).astype(np.uint8)
        low_sat = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        gray = cv2.cvtColor(big_template, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return cv2.addWeighted(low_sat, 0.6, gray_bgr, 0.4, 0.0)

    def _load_top_cards_templates(self) -> Dict[str, np.ndarray]:
        """Load optional bottom-card dedicated template bank from labeled folders."""
        if not bool(getattr(self, "enable_top_cards_template_bank", True)):
            return {}
        root = str(getattr(self, "top_cards_template_dir", "") or "").strip()
        if not root or (not os.path.isdir(root)):
            return {}

        templates: Dict[str, np.ndarray] = {}
        try:
            label_dirs = sorted(
                [
                    name
                    for name in os.listdir(root)
                    if os.path.isdir(os.path.join(root, name))
                ]
            )
        except Exception:
            return {}

        for raw_label in label_dirs:
            normalized = self._normalize_template_label(raw_label)
            if not normalized:
                continue
            folder = os.path.join(root, raw_label)
            try:
                files = sorted(
                    [
                        f
                        for f in os.listdir(folder)
                        if os.path.isfile(os.path.join(folder, f))
                        and str(f).lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
                    ]
                )
            except Exception:
                continue
            if not files:
                continue
            first_path = os.path.join(folder, files[0])
            img = cv2.imread(first_path)
            if img is None:
                continue
            templates[normalized] = img

        if "小王" not in templates and "大王" in templates:
            try:
                templates["小王"] = self._synthesize_small_joker_from_big(templates["大王"])
                self.logger.info("底牌模板库缺少小王，已从大王模板合成小王模板")
            except Exception as exc:
                self.logger.warning("合成小王模板失败: %s", exc)

        if templates:
            self.logger.info(
                "加载了 %d 个底牌专用模板: %s",
                len(templates),
                sorted(templates.keys()),
            )
        return templates

    def _resolve_top_cards_template_bank(self) -> Dict[str, np.ndarray]:
        """Choose template bank for top-cards fallback, prefer dedicated bank."""
        dedicated = getattr(self, "top_cards_templates", {})
        if isinstance(dedicated, dict) and dedicated:
            return dedicated
        base = getattr(self, "card_templates", {})
        return base if isinstance(base, dict) else {}

    @staticmethod
    def _rank_only_top_cards_templates(templates: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Return top-cards templates without jokers for shape-first matching."""
        if not isinstance(templates, dict):
            return {}
        return {
            str(name): tpl
            for name, tpl in templates.items()
            if str(name).strip() and str(name).strip() not in JOKER_CARD_NAMES
        }

    def _load_top_cards_label_templates(self, label: str) -> List[np.ndarray]:
        """Load multiple raw templates for one label from bottom-card dataset."""
        normalized_label = self._normalize_template_label(label)
        if not normalized_label:
            return []

        cache = getattr(self, "_top_cards_label_templates_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._top_cards_label_templates_cache = cache
        cached = cache.get(normalized_label)
        if isinstance(cached, list):
            return cached

        root = str(getattr(self, "top_cards_template_dir", "") or "").strip()
        if (not root) or (not os.path.isdir(root)):
            cache[normalized_label] = []
            return []

        limit = max(1, int(getattr(self, "top_cards_template_per_label_limit", 12)))
        loaded: List[np.ndarray] = []
        try:
            label_dirs = sorted(
                [
                    name
                    for name in os.listdir(root)
                    if os.path.isdir(os.path.join(root, name))
                ]
            )
        except Exception:
            cache[normalized_label] = []
            return []

        for raw_dir in label_dirs:
            if self._normalize_template_label(raw_dir) != normalized_label:
                continue
            folder = os.path.join(root, raw_dir)
            try:
                files = sorted(
                    [
                        f
                        for f in os.listdir(folder)
                        if os.path.isfile(os.path.join(folder, f))
                        and str(f).lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".webp"))
                    ]
                )
            except Exception:
                continue
            for filename in files:
                img = cv2.imread(os.path.join(folder, filename))
                if img is None:
                    continue
                loaded.append(img)
                if len(loaded) >= limit:
                    break
            if len(loaded) >= limit:
                break

        cache[normalized_label] = loaded
        return loaded

    @staticmethod
    def _prepare_rank_shape_patch(patch: np.ndarray) -> Optional[np.ndarray]:
        """Convert card patch into stable binary glyph mask for shape matching."""
        if patch is None or patch.size == 0:
            return None
        try:
            if patch.ndim == 2:
                gray = patch
            elif patch.ndim == 3 and patch.shape[2] >= 3:
                gray = cv2.cvtColor(patch[:, :, :3], cv2.COLOR_BGR2GRAY)
            else:
                gray = np.mean(patch, axis=-1).astype(np.uint8)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            _, binary = cv2.threshold(
                gray,
                0,
                255,
                cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
            if int(np.count_nonzero(binary)) < max(12, int(binary.size * 0.02)):
                edges = cv2.Canny(gray, 40, 120)
                if int(np.count_nonzero(edges)) > 0:
                    binary = edges
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
            if int(np.count_nonzero(binary)) < 8:
                return None
            return binary
        except Exception:
            return None

    def _load_top_cards_label_binary_templates(self, label: str) -> List[np.ndarray]:
        """Load/cached binary shape templates for one bottom-card label."""
        normalized_label = self._normalize_template_label(label)
        if not normalized_label:
            return []

        cache = getattr(self, "_top_cards_label_binary_templates_cache", None)
        if not isinstance(cache, dict):
            cache = {}
            self._top_cards_label_binary_templates_cache = cache
        cached = cache.get(normalized_label)
        if isinstance(cached, list):
            return cached

        binaries: List[np.ndarray] = []
        for img in self._load_top_cards_label_templates(normalized_label):
            prepared = self._prepare_rank_shape_patch(img)
            if prepared is not None:
                binaries.append(prepared)
        cache[normalized_label] = binaries
        return binaries

    @staticmethod
    def _binary_patch_match_score(patch_bin: np.ndarray, tpl_bin: np.ndarray) -> float:
        """Score one binary patch vs template using corr + overlap."""
        if patch_bin is None or tpl_bin is None:
            return -1.0
        if patch_bin.size == 0 or tpl_bin.size == 0:
            return -1.0
        try:
            if patch_bin.shape[:2] != tpl_bin.shape[:2]:
                resized = cv2.resize(
                    patch_bin,
                    (int(tpl_bin.shape[1]), int(tpl_bin.shape[0])),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                resized = patch_bin
            corr = float(cv2.matchTemplate(resized, tpl_bin, cv2.TM_CCOEFF_NORMED)[0][0])
            corr = float(np.nan_to_num(corr, nan=-1.0, posinf=1.0, neginf=-1.0))

            patch_mask = resized > 0
            tpl_mask = tpl_bin > 0
            union = int(np.count_nonzero(patch_mask | tpl_mask))
            if union <= 0:
                overlap = 0.0
            else:
                overlap = float(np.count_nonzero(patch_mask & tpl_mask)) / float(union)
            return float(0.72 * corr + 0.28 * overlap)
        except Exception:
            return -1.0

    def _extract_top_cards_slot_patch(
        self,
        img_cv: np.ndarray,
        slot_idx: int,
        region_margin_norm: float,
        inner_padding: Optional[Dict[str, float]] = None,
    ) -> Optional[np.ndarray]:
        """Extract one of 3 fixed landlord-bottom slots from top_cards ROI."""
        if img_cv is None or img_cv.size == 0:
            return None
        h, w = img_cv.shape[:2]
        try:
            x1, y1, x2, y2 = self._get_scaled_region(
                "top_cards",
                w,
                h,
                region_margin_norm=float(region_margin_norm),
            )
        except Exception:
            return None
        region = img_cv[y1:y2, x1:x2]
        if region.size == 0:
            return None
        rh, rw = region.shape[:2]
        split_cols = 3
        idx = max(0, min(int(slot_idx), split_cols - 1))
        card_w = rw // split_cols
        if card_w <= 0:
            return None

        cx = idx * card_w
        cy = 0
        cw = card_w if idx < (split_cols - 1) else (rw - cx)
        ch = rh

        padding = (
            inner_padding
            if isinstance(inner_padding, dict)
            else (
                getattr(self, "bottom_cards_inner_padding", {})
                if isinstance(getattr(self, "bottom_cards_inner_padding", {}), dict)
                else {}
            )
        )
        py1 = int(ch * float(padding.get("top", 0.0) or 0.0))
        py2 = int(ch * float(padding.get("bottom", 0.0) or 0.0))
        px1 = int(cw * float(padding.get("left", 0.0) or 0.0))
        px2 = int(cw * float(padding.get("right", 0.0) or 0.0))

        sx = int(cx + px1)
        sy = int(cy + py1)
        sw = int(cw - px1 - px2)
        sh = int(ch - py1 - py2)
        if sw <= 0 or sh <= 0:
            return None

        crop = region[sy : sy + sh, sx : sx + sw]
        if crop.size == 0:
            return None
        return crop

    def _decide_bottom_nine_q_from_slot_patch(
        self,
        slot_patch: np.ndarray,
    ) -> Tuple[Optional[str], float, float]:
        """Classify one bottom slot as 9/Q by multi-template shape matching."""
        patch_bin = self._prepare_rank_shape_patch(slot_patch)
        if patch_bin is None:
            return None, -1.0, -1.0
        tpl_9 = self._load_top_cards_label_binary_templates("9")
        tpl_q = self._load_top_cards_label_binary_templates("Q")
        if (not tpl_9) or (not tpl_q):
            return None, -1.0, -1.0

        best_9 = max(self._binary_patch_match_score(patch_bin, tpl) for tpl in tpl_9)
        best_q = max(self._binary_patch_match_score(patch_bin, tpl) for tpl in tpl_q)
        if best_9 > best_q:
            return "9", float(best_9), float(best_q)
        if best_q > best_9:
            return "Q", float(best_9), float(best_q)
        return None, float(best_9), float(best_q)

    def _refine_bottom_cards_nine_q_with_slot_templates(
        self,
        img_cv: np.ndarray,
        cards: List[Dict],
        region_margin_norm: float,
        inner_padding: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """Slot-level 9/Q correction using multi-template bottom-card dataset."""
        if not bool(getattr(self, "bottom_nine_q_shape_refine", True)):
            return cards
        if len(cards) != 3:
            return cards
        current = sorted(cards, key=lambda c: int(c.get("position", (0, 0))[0]))
        current_values = [str(c.get("value", "")).strip() for c in current]
        if not any(v in {"9", "Q"} for v in current_values):
            return cards

        min_score = float(getattr(self, "bottom_nine_q_shape_min_score", 0.30))
        min_margin = float(getattr(self, "bottom_nine_q_shape_margin", 0.03))
        changed = False
        change_logs: List[str] = []

        for idx, cur_v in enumerate(current_values):
            if cur_v not in {"9", "Q"}:
                continue
            slot_patch = self._extract_top_cards_slot_patch(
                img_cv=img_cv,
                slot_idx=idx,
                region_margin_norm=float(region_margin_norm),
                inner_padding=inner_padding,
            )
            if slot_patch is None:
                continue
            predicted, score_9, score_q = self._decide_bottom_nine_q_from_slot_patch(slot_patch)
            if predicted is None or predicted == cur_v:
                continue
            best_score = max(float(score_9), float(score_q))
            if best_score < min_score:
                continue
            if abs(float(score_9) - float(score_q)) < min_margin:
                continue

            updated = dict(current[idx])
            updated["value"] = predicted
            updated["confidence"] = max(float(updated.get("confidence", 0.0) or 0.0), best_score)
            current[idx] = updated
            current_values[idx] = predicted
            changed = True
            change_logs.append(
                f"slot{idx+1}:{cur_v}->{predicted}(s9={score_9:.3f},sQ={score_q:.3f})"
            )

        if changed:
            self.logger.info("底牌9/Q槽位复核纠正: %s", " | ".join(change_logs))
        return current

    def _load_button_templates(self) -> Dict[str, np.ndarray]:
        """Load button templates from templates/buttons."""
        templates: Dict[str, np.ndarray] = {}
        template_dir = "templates/buttons"

        button_files = {
            "play": "btn_play.png",
            "pass": "btn_pass.png",
            "yaobuqi": "btn_yaobuqi.png",
            "no_double": "btn_no_double.png",
            "double": "btn_double.png",
            "super_double": "btn_super_double.png",
            "call_landlord": "btn_call_landlord.png",
            "no_call": "btn_no_call.png",
            "rob_landlord": "btn_rob_landlord.png",
            "no_rob": "btn_no_rob.png",
            "game_over": "btn_game_over.png",
            "continue_game": "btn_continue_game.png",
            "start_game": "btn_start_game.png",
        }

        for name, filename in button_files.items():
            path = os.path.join(template_dir, filename)
            if not os.path.exists(path):
                continue

            img = cv2.imread(path)
            if img is None:
                self.logger.warning("按钮模板读取失败: %s", path)
                continue
            templates[name] = img

        self.logger.info("加载了 %d 个按钮模板", len(templates))
        return templates

    def _load_anchor_template(self) -> Optional[np.ndarray]:
        """Load anchor template used for ORB calibration."""
        path = self.config["recognition"]["anchor_template"]
        if not os.path.exists(path):
            return None
        return cv2.imread(path)

    def _load_optional_template(self, config_key: str, default_path: str) -> Optional[np.ndarray]:
        """Load optional template from config path or fallback path."""
        recog_cfg = self.config.get("recognition", {})
        path = str(recog_cfg.get(config_key, default_path))
        if not os.path.exists(path):
            return None
        img = cv2.imread(path)
        if img is None:
            self.logger.warning("可选模板读取失败: %s", path)
            return None
        return img

    def calibrate(self, screenshot: Image.Image) -> bool:
        """Calibrate scale using anchor matching or window-size fallback."""
        now = time.time()
        if not self.use_anchor_calibration:
            if (
                self.current_scale <= 0
                or (now - self._last_scale_refresh_ts) >= self.scale_refresh_interval
            ):
                self.current_scale = self.window_mgr.get_window_scale()
                self._last_scale_refresh_ts = now
            return True

        if self.anchor_template is None:
            self.current_scale = self.window_mgr.get_window_scale()
            self.logger.info("使用窗口大小计算缩放: %.2fx", self.current_scale)
            return True

        if self._last_anchor_attempt_ts and (now - self._last_anchor_attempt_ts) < self.anchor_retry_interval:
            self.current_scale = self.window_mgr.get_window_scale()
            return True
        self._last_anchor_attempt_ts = now

        img_cv = self._to_cv(screenshot)

        orb = cv2.ORB_create()
        kp1, des1 = orb.detectAndCompute(self.anchor_template, None)
        kp2, des2 = orb.detectAndCompute(img_cv, None)

        if des1 is None or des2 is None:
            if (now - self._last_anchor_warn_ts) >= self.anchor_retry_interval:
                self.logger.warning("特征点检测失败，使用窗口大小")
                self._last_anchor_warn_ts = now
            self.current_scale = self.window_mgr.get_window_scale()
            return True

        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        if len(matches) < 10:
            if (now - self._last_anchor_warn_ts) >= self.anchor_retry_interval:
                self.logger.warning("匹配点不足，使用窗口大小")
                self._last_anchor_warn_ts = now
            self.current_scale = self.window_mgr.get_window_scale()
            return True

        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches[:10]])
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches[:10]])

        distances_src = np.linalg.norm(src_pts[1:] - src_pts[0], axis=1)
        distances_dst = np.linalg.norm(dst_pts[1:] - dst_pts[0], axis=1)

        scale_ratios = distances_dst / (distances_src + 1e-6)
        self.current_scale = float(np.median(scale_ratios))
        self._scaled_template_cache.clear()

        self.logger.info("锚点检测缩放: %.2fx", self.current_scale)
        return True

    @staticmethod
    def _to_cv(image: Image.Image) -> np.ndarray:
        """Convert PIL image to BGR ndarray."""
        return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)

    @staticmethod
    def _sanitize_region(region: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """Clamp normalized region into [0,1] and sort corners."""
        x1, y1, x2, y2 = [max(0.0, min(float(v), 1.0)) for v in region]
        left, right = sorted((x1, x2))
        low, high = sorted((y1, y2))
        return left, low, right, high

    def _has_card_recognizer(self) -> bool:
        """Return True when either template or ML card recognizer is available."""
        return (getattr(self, "_knn_engine", None) is not None) or bool(getattr(self, "card_templates", {}))

    def _has_bottom_card_recognizer(self) -> bool:
        """Return True when bottom-card recognition path is available."""
        if bool(getattr(self, "top_cards_force_dedicated_cnn", False)):
            return getattr(self, "_top_cards_cnn_engine", None) is not None
        if getattr(self, "_top_cards_cnn_engine", None) is not None:
            return True
        return self._has_card_recognizer()

    def _resolve_region_classifier_engine(self, region_name: str) -> Optional[KNNEngine]:
        """Pick ML engine for one region (supports dedicated top-cards CNN)."""
        normalized = str(region_name or "").strip().lower()
        if normalized == "top_cards":
            top_cards_engine = getattr(self, "_top_cards_cnn_engine", None)
            if top_cards_engine is not None:
                return top_cards_engine
            if bool(getattr(self, "top_cards_force_dedicated_cnn", False)):
                return None
        return getattr(self, "_knn_engine", None)

    def _resolve_button_search_regions(self) -> List[str]:
        """Resolve search regions used for button detection."""
        if self.button_search_mode == "full_window":
            return ["full_window"]
        if self.button_search_mode == "region_first":
            return ["buttons", "full_window"]
        return ["buttons"]

    def _resolve_button_search_regions_for_button(
        self,
        button_name: str,
        base_regions: Optional[List[str]] = None,
    ) -> List[str]:
        """Resolve search regions for one button, with post-game full-window override."""
        regions = list(base_regions) if isinstance(base_regions, list) else self._resolve_button_search_regions()
        button_region_map = getattr(self, "button_region_name_map", {})
        button_region_name = button_region_map.get(button_name)
        strict = bool(getattr(self, "button_region_strict", False))
        if button_region_name:
            if strict:
                regions = [button_region_name]
            else:
                regions = [button_region_name] + [r for r in regions if r != button_region_name]

        if (
            button_name in FULL_WINDOW_PRIORITY_BUTTONS
            and "full_window" not in regions
            and not (button_region_name and strict)
        ):
            regions = ["full_window"] + regions

        deduped: List[str] = []
        for region_name in regions:
            if region_name in deduped:
                continue
            deduped.append(region_name)
        return deduped

    def _get_scaled_region(
        self,
        region_name: str,
        img_width: int,
        img_height: int,
        region_margin_norm: float = 0.0,
    ) -> Tuple[int, int, int, int]:
        """Map a normalized region to absolute pixel coordinates."""
        x1, y1, x2, y2 = self._sanitize_region(self.base_regions[region_name])
        margin = max(float(region_margin_norm), 0.0)
        if margin > 0.0:
            x1 = max(0.0, x1 - margin)
            y1 = max(0.0, y1 - margin)
            x2 = min(1.0, x2 + margin)
            y2 = min(1.0, y2 + margin)
            x1, y1, x2, y2 = self._sanitize_region((x1, y1, x2, y2))

        left = int(x1 * img_width)
        right = int(x2 * img_width)

        if self.region_origin == "bottom_left":
            top = int((1.0 - y2) * img_height)
            bottom = int((1.0 - y1) * img_height)
        else:
            top = int(y1 * img_height)
            bottom = int(y2 * img_height)

        left = max(0, min(left, max(img_width - 1, 0)))
        right = max(left + 1, min(right, img_width))
        top = max(0, min(top, max(img_height - 1, 0)))
        bottom = max(top + 1, min(bottom, img_height))
        return left, top, right, bottom

    @staticmethod
    def _build_scale_candidates(scale_min: float, scale_max: float, scale_step: float) -> List[float]:
        """Build inclusive scale candidate list from range settings."""
        lower = max(0.1, min(scale_min, scale_max))
        upper = max(lower, max(scale_min, scale_max))

        if scale_step <= 0:
            if abs(upper - lower) < 1e-6:
                return [round(lower, 4)]
            return [round(lower, 4), round(upper, 4)]

        values: List[float] = []
        value = lower
        while value <= upper + 1e-9:
            values.append(round(value, 4))
            value += scale_step

        if not values:
            values = [round(lower, 4)]
        if abs(values[-1] - upper) > 1e-6:
            values.append(round(upper, 4))

        deduped = sorted(set(values))
        return deduped

    def _region_scale_candidates(self, region_name: str, namespace: str, card_name: str) -> List[float]:
        """Return template scale multipliers for a region."""
        return self._region_scale_candidates_ex(region_name, namespace, card_name, force_full_scale=False)

    def _scale_limit_for(self, region_name: str, namespace: str) -> int:
        """Configured scale limit for one namespace/region."""
        scale_limit = 0
        if namespace == "button":
            scale_limit = int(getattr(self, "button_scale_limit", 0))
        elif namespace == "card":
            if region_name == "my_cards":
                scale_limit = int(getattr(self, "my_cards_scale_limit", 0))
            elif region_name in {"played_left", "played_right", "played_me"}:
                scale_limit = int(getattr(self, "played_scale_limit", 0))
            elif region_name == "top_cards":
                scale_limit = int(getattr(self, "bottom_scale_limit", 0))
        return max(0, int(scale_limit))

    def _region_scale_candidates_ex(
        self,
        region_name: str,
        namespace: str,
        card_name: str,
        force_full_scale: bool = False,
    ) -> List[float]:
        """Return template scale multipliers for a region, optionally bypassing scale limit."""
        if namespace == "button":
            candidates = self.button_scale_candidates

        elif namespace == "anchor":
            candidates = self.anchor_scale_candidates

        elif namespace != "card":
            candidates = [1.0]

        elif region_name == "my_cards":
            candidates = self.my_cards_scale_candidates

        elif region_name in {"played_left", "played_right", "played_me"}:
            if card_name in JOKER_CARD_NAMES:
                candidates = self.played_joker_scale_candidates
            else:
                candidates = self.played_rank_scale_candidates
        elif region_name == "top_cards":
            if card_name in JOKER_CARD_NAMES:
                candidates = self.bottom_joker_scale_candidates
            else:
                candidates = self.bottom_rank_scale_candidates
        else:
            candidates = [1.0]

        pref_key = (namespace, region_name, card_name)
        pref_map = getattr(self, "_template_scale_preference", {})
        preferred = pref_map.get(pref_key) if isinstance(pref_map, dict) else None
        if preferred is None or len(candidates) <= 1:
            ordered_candidates = list(candidates)
        else:
            ordered_candidates = sorted(candidates, key=lambda s: abs(float(s) - float(preferred)))

        scale_limit = 0 if force_full_scale else self._scale_limit_for(region_name, namespace)
        if scale_limit > 0 and len(ordered_candidates) > scale_limit:
            return ordered_candidates[:scale_limit]
        return ordered_candidates

    def _max_hits_for_region(self, region_name: str, namespace: str) -> int:
        """Max number of peaks extracted per template in one region/scale."""
        if namespace != "card":
            return 1
        if region_name == "my_cards":
            return max(1, int(getattr(self, "max_hits_per_template_my_cards", 6)))
        if region_name in {"played_left", "played_right", "played_me"}:
            return max(1, int(getattr(self, "max_hits_per_template_played", 4)))
        if region_name == "top_cards":
            return max(1, int(getattr(self, "max_hits_per_template_bottom", 3)))
        return max(1, int(getattr(self, "max_hits_per_template_played", 4)))

    @staticmethod
    def _extract_top_hits(
        result: np.ndarray,
        threshold: float,
        max_hits: int,
        suppress_half_w: int,
        suppress_half_h: int,
    ) -> List[Tuple[int, int, float]]:
        """Extract top local peaks above threshold with suppression."""
        if max_hits <= 0:
            return []
        if result.size == 0:
            return []

        work = result.copy()
        hits: List[Tuple[int, int, float]] = []
        for _ in range(max_hits):
            _, max_val, _, max_loc = cv2.minMaxLoc(work)
            if float(max_val) < float(threshold):
                break
            x, y = int(max_loc[0]), int(max_loc[1])
            hits.append((x, y, float(max_val)))

            x1 = max(0, x - suppress_half_w)
            y1 = max(0, y - suppress_half_h)
            x2 = min(work.shape[1], x + suppress_half_w + 1)
            y2 = min(work.shape[0], y + suppress_half_h + 1)
            work[y1:y2, x1:x2] = -1.0

        return hits

    def _get_scaled_template(
        self,
        namespace: str,
        name: str,
        template: np.ndarray,
        scale_multiplier: float = 1.0,
    ) -> np.ndarray:
        """Scale and cache template by current scale."""
        effective_scale = max(self.current_scale * max(scale_multiplier, 0.1), 1e-3)
        scale_key = max(int(effective_scale * 1000), 1)
        cache_key = (namespace, name, scale_key)
        cached = self._scaled_template_cache.get(cache_key)
        if cached is not None:
            return cached

        th, tw = template.shape[:2]
        new_w = max(1, int(tw * effective_scale))
        new_h = max(1, int(th * effective_scale))
        scaled = cv2.resize(template, (new_w, new_h))
        self._scaled_template_cache[cache_key] = scaled
        return scaled

    def _match_templates_in_region(
        self,
        img_cv: np.ndarray,
        region_name: str,
        templates: Dict[str, np.ndarray],
        threshold: float,
        distance_threshold: int,
        namespace: str,
        region_margin_norm: float = 0.0,
        force_full_scale: bool = False,
    ) -> List[Dict]:
        """Match all templates in region and return deduplicated detections."""
        h, w = img_cv.shape[:2]
        x1, y1, x2, y2 = self._get_scaled_region(
            region_name,
            w,
            h,
            region_margin_norm=region_margin_norm,
        )
        region = img_cv[y1:y2, x1:x2]
        if region.size == 0:
            return []
        region_gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) if namespace == "card" else None
        detections: List[Dict] = []
        max_hits = self._max_hits_for_region(region_name, namespace)
        fast_break_on_hit = bool(
            bool(getattr(self, "break_scale_on_hit_non_hand", True))
            and namespace == "card"
            and region_name in {"played_left", "played_right", "played_me", "top_cards"}
        )

        for name, template in templates.items():
            scale_candidates = self._region_scale_candidates_ex(
                region_name,
                namespace,
                name,
                force_full_scale=force_full_scale,
            )
            best_scale_for_name: Optional[Tuple[float, float]] = None
            for scale_multiplier in scale_candidates:
                scaled_template = self._get_scaled_template(
                    namespace,
                    name,
                    template,
                    scale_multiplier=scale_multiplier,
                )

                if (
                    region.shape[0] < scaled_template.shape[0]
                    or region.shape[1] < scaled_template.shape[1]
                ):
                    continue

                if namespace == "card" and name not in JOKER_CARD_NAMES:
                    template_gray = cv2.cvtColor(scaled_template, cv2.COLOR_BGR2GRAY)
                    result = cv2.matchTemplate(region_gray, template_gray, cv2.TM_CCOEFF_NORMED)
                else:
                    result = cv2.matchTemplate(region, scaled_template, cv2.TM_CCOEFF_NORMED)
                suppress_half_w = max(2, min(distance_threshold, max(2, scaled_template.shape[1] // 2)))
                suppress_half_h = max(2, min(distance_threshold, max(2, scaled_template.shape[0] // 2)))
                hits = self._extract_top_hits(
                    result=result,
                    threshold=threshold,
                    max_hits=max_hits,
                    suppress_half_w=suppress_half_w,
                    suppress_half_h=suppress_half_h,
                )
                if not hits:
                    continue

                local_best = max(hit[2] for hit in hits)
                if best_scale_for_name is None or local_best > best_scale_for_name[0]:
                    best_scale_for_name = (float(local_best), float(scale_multiplier))

                for hx, hy, hconf in hits:
                    detections.append(
                        {
                            "value": name,
                            "position": (
                                x1 + hx + scaled_template.shape[1] // 2,
                                y1 + hy + scaled_template.shape[0] // 2,
                            ),
                            "confidence": float(hconf),
                            "bbox": (
                                x1 + hx,
                                y1 + hy,
                                scaled_template.shape[1],
                                scaled_template.shape[0],
                            ),
                            "scale_multiplier": float(scale_multiplier),
                        }
                    )

                if fast_break_on_hit:
                    break

            if best_scale_for_name is not None:
                pref_map = getattr(self, "_template_scale_preference", None)
                if isinstance(pref_map, dict):
                    pref_map[(namespace, region_name, name)] = float(best_scale_for_name[1])

        if namespace == "card":
            detections = self._resolve_joker_j_conflicts(
                detections,
                img_cv=img_cv,
                distance_threshold=distance_threshold,
            )

        deduped = self._remove_duplicates(
            detections,
            distance_threshold=distance_threshold,
            region_name=region_name,
        )
        if namespace == "card":
            deduped = self._cap_joker_count(deduped)
        deduped.sort(key=lambda d: d["position"][0])
        if (
            not deduped
            and (not force_full_scale)
            and self.adaptive_scale_probe_on_miss
            and self._scale_limit_for(region_name, namespace) > 0
        ):
            probe_threshold = max(0.50, float(threshold) - self.adaptive_scale_probe_relax)
            probed = self._match_templates_in_region(
                img_cv=img_cv,
                region_name=region_name,
                templates=templates,
                threshold=probe_threshold,
                distance_threshold=distance_threshold,
                namespace=namespace,
                region_margin_norm=region_margin_norm,
                force_full_scale=True,
            )
            if probed:
                self.logger.info(
                    "全尺度回探命中: region=%s namespace=%s hits=%d threshold %.2f->%.2f",
                    region_name,
                    namespace,
                    len(probed),
                    float(threshold),
                    float(probe_threshold),
                )
                return probed
        return deduped

    @staticmethod
    def _bbox_iou(bbox_a: Tuple[int, int, int, int], bbox_b: Tuple[int, int, int, int]) -> float:
        """Calculate IoU for two (x, y, w, h) boxes."""
        ax1, ay1, aw, ah = bbox_a
        bx1, by1, bw, bh = bbox_b
        ax2, ay2 = ax1 + aw, ay1 + ah
        bx2, by2 = bx1 + bw, by1 + bh

        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)

        if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
            return 0.0

        inter_area = float((inter_x2 - inter_x1) * (inter_y2 - inter_y1))
        area_a = float(max(aw, 0) * max(ah, 0))
        area_b = float(max(bw, 0) * max(bh, 0))
        union = area_a + area_b - inter_area
        if union <= 0:
            return 0.0
        return inter_area / union

    @staticmethod
    def _foreground_bgr_mean(img: np.ndarray) -> Optional[np.ndarray]:
        """Estimate foreground mean color while reducing background influence."""
        if img.size == 0:
            return None

        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]
        chroma_mask = (sat >= 30) & (val >= 40)

        if int(np.count_nonzero(chroma_mask)) >= 8:
            return img[chroma_mask].mean(axis=0)

        pixels = img.reshape(-1, 3)
        non_white = np.any(pixels < 235, axis=1)
        if int(np.count_nonzero(non_white)) < 8:
            return None
        return pixels[non_white].mean(axis=0)

    def _cluster_detections_by_distance(
        self,
        detections: List[Dict],
        distance_threshold: int,
    ) -> List[List[Dict]]:
        """Cluster detections by nearby center points."""
        groups: List[List[Dict]] = []
        sorted_dets = sorted(detections, key=lambda d: d["confidence"], reverse=True)
        for det in sorted_dets:
            det_pos = np.array(det["position"], dtype=np.float32)
            placed = False
            for group in groups:
                anchor_pos = np.array(group[0]["position"], dtype=np.float32)
                if float(np.linalg.norm(det_pos - anchor_pos)) < distance_threshold:
                    group.append(det)
                    placed = True
                    break
            if not placed:
                groups.append([det])
        return groups

    def _joker_color_similarity(self, detection: Dict, img_cv: np.ndarray) -> float:
        """Compute color similarity between matched region and joker template."""
        card_name = detection.get("value")
        if card_name not in JOKER_CARD_NAMES:
            return 0.0

        template = self.card_templates.get(card_name)
        if template is None:
            return 0.0

        x, y, w, h = detection["bbox"]
        if w <= 0 or h <= 0:
            return 0.0

        crop = img_cv[y : y + h, x : x + w]
        if crop.size == 0:
            return 0.0

        scale_multiplier = float(detection.get("scale_multiplier", 1.0))
        scaled_template = self._get_scaled_template(
            "card",
            card_name,
            template,
            scale_multiplier=scale_multiplier,
        )
        if crop.shape[:2] != scaled_template.shape[:2]:
            crop = cv2.resize(crop, (scaled_template.shape[1], scaled_template.shape[0]))

        crop_mean = self._foreground_bgr_mean(crop)
        tpl_mean = self._foreground_bgr_mean(scaled_template)
        if crop_mean is None or tpl_mean is None:
            return 0.0

        dist = float(np.linalg.norm(crop_mean - tpl_mean))
        return 1.0 / (1.0 + dist / 64.0)

    def _joker_candidate_score(self, detection: Dict, img_cv: np.ndarray) -> float:
        """Score joker candidates with confidence + color consistency bonus."""
        base = float(detection["confidence"])
        color_sim = self._joker_color_similarity(detection, img_cv)
        return base + self.joker_color_weight * color_sim

    def _choose_joker_or_j_candidate(self, candidates: List[Dict], img_cv: np.ndarray) -> Optional[Dict]:
        """Resolve J vs joker ambiguity for one spatial cluster."""
        best_by_name: Dict[str, Dict] = {}
        for det in candidates:
            name = str(det.get("value"))
            prev = best_by_name.get(name)
            if prev is None or float(det["confidence"]) > float(prev["confidence"]):
                best_by_name[name] = det

        j_candidate = best_by_name.get("J")
        joker_candidates = [
            best_by_name[name]
            for name in ("小王", "大王")
            if name in best_by_name
        ]

        if not joker_candidates:
            return j_candidate

        scored_jokers = sorted(
            (
                (self._joker_candidate_score(det, img_cv), det)
                for det in joker_candidates
            ),
            key=lambda item: item[0],
            reverse=True,
        )
        best_joker_score, best_joker = scored_jokers[0]
        if j_candidate is None:
            return best_joker

        j_score = float(j_candidate["confidence"])
        if best_joker_score + self.joker_prefer_margin >= j_score:
            return best_joker
        return j_candidate

    def _resolve_joker_j_conflicts(
        self,
        detections: List[Dict],
        img_cv: np.ndarray,
        distance_threshold: int,
    ) -> List[Dict]:
        """Bias close J vs joker conflicts toward joker with color tie-break."""
        if not detections:
            return detections

        groups = self._cluster_detections_by_distance(detections, distance_threshold=distance_threshold)
        resolved: List[Dict] = []

        for group in groups:
            has_j = any(det.get("value") == "J" for det in group)
            has_joker = any(det.get("value") in JOKER_CARD_NAMES for det in group)
            if not (has_j and has_joker):
                resolved.extend(group)
                continue

            chosen = self._choose_joker_or_j_candidate(
                [det for det in group if det.get("value") in JOKER_J_CONFLICT_NAMES],
                img_cv=img_cv,
            )
            resolved.extend(
                det
                for det in group
                if det.get("value") not in JOKER_J_CONFLICT_NAMES
            )
            if chosen is not None:
                resolved.append(chosen)

        return resolved

    def _cap_joker_count(self, cards: List[Dict]) -> List[Dict]:
        """Enforce physical constraint: each joker rank can appear at most once."""
        if not cards:
            return cards

        best_joker_by_name: Dict[str, Dict] = {}
        output: List[Dict] = []

        for card in cards:
            name = str(card.get("value"))
            if name not in JOKER_CARD_NAMES:
                output.append(card)
                continue

            prev = best_joker_by_name.get(name)
            if prev is None or float(card.get("confidence", 0.0)) > float(prev.get("confidence", 0.0)):
                best_joker_by_name[name] = card

        output.extend(best_joker_by_name.values())
        return output

    def _resolve_overlapping_button_conflicts(self, matches: Dict[str, Dict]) -> Dict[str, Dict]:
        """Suppress overlapping mutually-confusable button detections."""
        if not matches:
            return {}

        resolved = dict(matches)
        for left, right in BUTTON_OVERLAP_CONFLICT_GROUPS:
            left_match = resolved.get(left)
            right_match = resolved.get(right)
            if left_match is None or right_match is None:
                continue

            iou = self._bbox_iou(left_match["bbox"], right_match["bbox"])
            if iou < self.button_overlap_iou_threshold:
                continue

            left_conf = float(left_match["confidence"])
            right_conf = float(right_match["confidence"])
            if left_conf >= right_conf + self.button_conflict_margin:
                keep_name, drop_name = left, right
            elif right_conf >= left_conf + self.button_conflict_margin:
                keep_name, drop_name = right, left
            else:
                keep_name, drop_name = (left, right) if left_conf >= right_conf else (right, left)

            resolved.pop(drop_name, None)
            self.logger.debug(
                "按钮冲突消歧: %s vs %s (iou=%.2f) -> 保留 %s",
                left,
                right,
                iou,
                keep_name,
            )

        return resolved

    def _is_button_match_conflicted(
        self,
        img_cv: np.ndarray,
        button_name: str,
        target_match: Dict,
        search_regions: List[str],
    ) -> bool:
        """Return True when target match is overshadowed by confusable rival."""
        rivals = BUTTON_CONFUSABLE_MAP.get(button_name, ())
        if not rivals:
            return False

        for rival_name in rivals:
            rival_template = self.button_templates.get(rival_name)
            if rival_template is None:
                continue

            rival_match = self._find_best_template_in_regions(
                img_cv,
                region_names=search_regions,
                template=rival_template,
                template_name=rival_name,
                threshold=self.button_match_threshold,
                namespace="button",
            )
            if rival_match is None:
                continue

            iou = self._bbox_iou(target_match["bbox"], rival_match["bbox"])
            if iou < self.button_overlap_iou_threshold:
                continue

            if float(rival_match["confidence"]) > float(target_match["confidence"]) + self.button_conflict_margin:
                self.logger.debug(
                    "按钮 %s 与 %s 冲突且后者更可信(conf %.3f > %.3f)",
                    button_name,
                    rival_name,
                    float(rival_match["confidence"]),
                    float(target_match["confidence"]),
                )
                return True

        return False

    def _find_best_template_in_region(
        self,
        img_cv: np.ndarray,
        region_name: str,
        template: np.ndarray,
        template_name: str,
        threshold: float,
        namespace: str,
        region_margin_norm: float = 0.0,
        force_full_scale: bool = False,
    ) -> Optional[Dict]:
        """Find best single match for one template in region."""
        h, w = img_cv.shape[:2]
        x1, y1, x2, y2 = self._get_scaled_region(
            region_name,
            w,
            h,
            region_margin_norm=region_margin_norm,
        )
        region = img_cv[y1:y2, x1:x2]
        if region.size == 0:
            return None

        best_match: Optional[Dict] = None
        best_scale_multiplier: Optional[float] = None
        scale_candidates = self._region_scale_candidates_ex(
            region_name,
            namespace,
            template_name,
            force_full_scale=force_full_scale,
        )

        for scale_multiplier in scale_candidates:
            scaled_template = self._get_scaled_template(
                namespace,
                template_name,
                template,
                scale_multiplier=scale_multiplier,
            )
            if region.shape[0] < scaled_template.shape[0] or region.shape[1] < scaled_template.shape[1]:
                continue

            result = cv2.matchTemplate(region, scaled_template, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(result)
            if max_val < threshold:
                continue

            candidate = {
                "value": template_name,
                "position": (
                    x1 + max_loc[0] + scaled_template.shape[1] // 2,
                    y1 + max_loc[1] + scaled_template.shape[0] // 2,
                ),
                "confidence": float(max_val),
                "search_region": region_name,
                "template_scale_multiplier": float(scale_multiplier),
                "bbox": (
                    x1 + max_loc[0],
                    y1 + max_loc[1],
                    scaled_template.shape[1],
                    scaled_template.shape[0],
                ),
            }
            if best_match is None or float(candidate["confidence"]) > float(best_match["confidence"]):
                best_match = candidate
                best_scale_multiplier = float(scale_multiplier)

        if best_match is not None and best_scale_multiplier is not None:
            pref_map = getattr(self, "_template_scale_preference", None)
            if isinstance(pref_map, dict):
                pref_map[(namespace, region_name, template_name)] = float(best_scale_multiplier)
            return best_match

        if (
            (not force_full_scale)
            and self.adaptive_scale_probe_on_miss
            and self._scale_limit_for(region_name, namespace) > 0
        ):
            relaxed_threshold = max(0.50, float(threshold) - self.adaptive_scale_probe_relax)
            return self._find_best_template_in_region(
                img_cv=img_cv,
                region_name=region_name,
                template=template,
                template_name=template_name,
                threshold=relaxed_threshold,
                namespace=namespace,
                region_margin_norm=region_margin_norm,
                force_full_scale=True,
            )
        return best_match

    def _find_best_template_in_regions(
        self,
        img_cv: np.ndarray,
        region_names: List[str],
        template: np.ndarray,
        template_name: str,
        threshold: float,
        namespace: str,
        force_full_scale: bool = False,
    ) -> Optional[Dict]:
        """Find best match across multiple named regions."""
        best: Optional[Dict] = None
        for region_name in region_names:
            match = self._find_best_template_in_region(
                img_cv=img_cv,
                region_name=region_name,
                template=template,
                template_name=template_name,
                threshold=threshold,
                namespace=namespace,
                force_full_scale=force_full_scale,
            )
            if match is None:
                continue
            # region_first fast-path: once a non-full-window region hits, avoid
            # expensive fallback scan on the whole frame.
            if region_name != "full_window":
                return match
            if best is None or float(match["confidence"]) > float(best["confidence"]):
                best = match
        return best

    def _recognize_cards_in_region(
        self,
        img_cv: np.ndarray,
        region_name: str,
        threshold: float,
        distance_threshold: int,
        region_margin_norm: float = 0.0,
        force_full_scale: bool = False,
        split_cols: int = 0,
        inner_padding: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """Recognize cards in a named region."""
        # ML path: use HSV+contour+ML instead of template matching.
        ml_engine = self._resolve_region_classifier_engine(region_name)
        use_ml = ml_engine is not None and region_name in self.knn_regions
        if use_ml:
            h, w = img_cv.shape[:2]
            bbox = self._get_scaled_region(
                region_name, w, h, region_margin_norm=region_margin_norm,
            )
            if region_name == "my_cards":
                raise_margin = max(0.0, float(getattr(self, "knn_my_cards_raise_margin", 0.0)))
                if raise_margin > 0.0:
                    x1, y1, x2, y2 = bbox
                    raise_px = int(h * raise_margin)
                    y1 = max(0, y1 - raise_px)
                    bbox = (x1, y1, x2, y2)
            ml_threshold = max(0.0, min(float(threshold), 1.0))
            
            # Use fixed grid splitting if requested (e.g. for bottom cards)
            if split_cols > 0:
                cards = ml_engine.classify_region(
                    img_cv,
                    bbox,
                    min_confidence=ml_threshold,
                    region_name=region_name,
                    split_cols=split_cols,
                    inner_padding=inner_padding,
                )
            else:
                cards = ml_engine.classify_region(
                    img_cv,
                    bbox,
                    min_confidence=ml_threshold,
                    region_name=region_name,
                )
                
            cards = self._remove_duplicates(
                cards,
                distance_threshold=distance_threshold,
                region_name=region_name,
            )
            cards = self._cap_joker_count(cards)
            cards.sort(key=lambda d: d["position"][0])
            cards = self._sanitize_played_region_cards(cards, region_name=region_name)

            # White mask over landlord bottom cards can suppress KNN contours.
            # Also, very low-confidence 3-card hits are often wrong ranks.
            # In both cases, try template fallback and choose better candidate set.
            top_cards_template_bank = self._resolve_top_cards_template_bank()
            if (
                region_name == "top_cards"
                and bool(getattr(self, "top_cards_hybrid_fallback", True))
                and bool(top_cards_template_bank)
            ):
                if bool(getattr(self, "top_cards_disable_template_fallback", False)):
                    return cards

                dedicated_top_cards_cnn_active = (
                    getattr(self, "_top_cards_cnn_engine", None) is not None
                    and ml_engine is getattr(self, "_top_cards_cnn_engine", None)
                )
                if (
                    dedicated_top_cards_cnn_active
                    and (not bool(getattr(self, "top_cards_hybrid_fallback_when_dedicated_cnn", False)))
                ):
                    return cards

                min_cards = max(1, int(getattr(self, "top_cards_hybrid_min_cards", 3)))
                low_conf_trigger = max(
                    0.0,
                    min(float(getattr(self, "top_cards_hybrid_low_confidence_trigger", 0.0)), 1.0),
                )
                avg_knn_conf = (
                    sum(float(c.get("confidence", 0.0) or 0.0) for c in cards) / max(len(cards), 1)
                    if cards
                    else 0.0
                )
                need_fallback = len(cards) < min_cards
                low_conf_fallback = (
                    bool(cards)
                    and len(cards) >= min_cards
                    and low_conf_trigger > 0.0
                    and avg_knn_conf < low_conf_trigger
                )
                if not (need_fallback or low_conf_fallback):
                    return cards

                fallback_threshold = max(
                    0.0,
                    min(
                        float(
                            getattr(
                                self,
                                "top_cards_template_fallback_threshold",
                                ml_threshold,
                            )
                        ),
                        1.0,
                    ),
                )
                fallback_margin = max(
                    float(region_margin_norm),
                    float(
                        getattr(
                            self,
                            "top_cards_template_fallback_margin",
                            region_margin_norm,
                        )
                    ),
                )
                template_cards = self._match_templates_in_region(
                    img_cv,
                    region_name="top_cards",
                    templates=top_cards_template_bank,
                    threshold=fallback_threshold,
                    distance_threshold=distance_threshold,
                    namespace="card",
                    region_margin_norm=fallback_margin,
                    force_full_scale=True,
                )
                max_template_candidates = max(
                    3,
                    int(getattr(self, "top_cards_template_max_candidates", 8)),
                )
                if len(template_cards) > max_template_candidates:
                    self.logger.debug(
                        "忽略底牌模板回退结果：候选过多(%d > %d)",
                        len(template_cards),
                        max_template_candidates,
                    )
                    template_cards = []
                if template_cards:
                    template_cards = self._remove_duplicates(
                        template_cards,
                        distance_threshold=distance_threshold,
                    )
                    template_cards = self._cap_joker_count(template_cards)
                    template_cards.sort(key=lambda d: d["position"][0])

                    merged_cards = self._remove_duplicates(
                        cards + template_cards,
                        distance_threshold=distance_threshold,
                    )
                    merged_cards = self._cap_joker_count(merged_cards)
                    merged_cards.sort(key=lambda d: d["position"][0])
                    replacement_cards: Optional[List[Dict]] = None
                    replacement_mode = ""
                    if low_conf_fallback and len(template_cards) >= min_cards:
                        replacement_cards = template_cards
                        replacement_mode = "low_conf_template"
                    else:
                        if self._is_bottom_candidate_better(cards, template_cards):
                            replacement_cards = template_cards
                            replacement_mode = "template_better"
                        if self._is_bottom_candidate_better(cards, merged_cards):
                            if replacement_cards is None or self._is_bottom_candidate_better(
                                replacement_cards,
                                merged_cards,
                            ):
                                replacement_cards = merged_cards
                                replacement_mode = "merged_better"

                    if replacement_cards is not None:
                        self.logger.info(
                            "底牌混合识别回退生效[%s]: %d -> %d (ml阈值 %.2f, ml均值 %.2f, tpl阈值 %.2f)",
                            replacement_mode,
                            len(cards),
                            len(replacement_cards),
                            ml_threshold,
                            avg_knn_conf,
                            fallback_threshold,
                        )
                        cards = replacement_cards
            return cards

        if not self.card_templates:
            return []

        template_cards = self._match_templates_in_region(
            img_cv,
            region_name=region_name,
            templates=self.card_templates,
            threshold=threshold,
            distance_threshold=distance_threshold,
            namespace="card",
            region_margin_norm=region_margin_norm,
            force_full_scale=force_full_scale,
        )
        template_cards = self._sanitize_played_region_cards(template_cards, region_name=region_name)
        return template_cards

    def _region_motion_changed(
        self,
        img_cv: np.ndarray,
        region_name: str,
        cache_key: str,
        region_margin_norm: float = 0.0,
    ) -> bool:
        """Fast region-motion gate to skip expensive template matching on static frames."""
        h, w = img_cv.shape[:2]
        x1, y1, x2, y2 = self._get_scaled_region(
            region_name,
            w,
            h,
            region_margin_norm=region_margin_norm,
        )
        region = img_cv[y1:y2, x1:x2]
        if region.size == 0:
            self._played_region_thumbnails[cache_key] = None
            return True

        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (96, 48), interpolation=cv2.INTER_AREA)
        prev = self._played_region_thumbnails.get(cache_key)
        self._played_region_thumbnails[cache_key] = thumb

        if prev is None or not isinstance(prev, np.ndarray) or prev.shape != thumb.shape:
            return True

        diff = float(np.mean(cv2.absdiff(thumb, prev)))
        return diff >= self.played_region_motion_threshold

    def recognize_hand_cards(self, screenshot: Image.Image, threshold: Optional[float] = None) -> List[Dict]:
        """Recognize current hand cards from screenshot."""
        if not self._has_card_recognizer():
            if not self._warned_no_card_templates:
                self.logger.warning("无牌模板且 KNN 未就绪，手牌识别将返回空")
                self._warned_no_card_templates = True
            return []

        img_cv = self._to_cv(screenshot)
        effective_threshold = self.match_threshold if threshold is None else float(threshold)
        hand_distance_threshold = int(
            max(
                4,
                getattr(
                    self,
                    "my_card_distance_threshold",
                    getattr(self, "card_distance_threshold", 20),
                ),
            )
        )
        cards = self._recognize_cards_in_region(
            img_cv,
            region_name="my_cards",
            threshold=effective_threshold,
            distance_threshold=hand_distance_threshold,
        )
        prev_cached_count = len(self._latest_hand_cards_positions)
        if (
            self.enable_hand_low_count_probe
            and len(cards) <= self.hand_low_count_probe_threshold
            and (prev_cached_count == 0 or prev_cached_count >= 8)
        ):
            probe_threshold = max(0.58, effective_threshold - self.adaptive_scale_probe_relax)
            probed_cards = self._recognize_cards_in_region(
                img_cv,
                region_name="my_cards",
                threshold=probe_threshold,
                distance_threshold=hand_distance_threshold,
                force_full_scale=True,
            )
            if len(probed_cards) > len(cards):
                self.logger.info(
                    "手牌全尺度回探命中: %d -> %d (threshold %.2f -> %.2f)",
                    len(cards),
                    len(probed_cards),
                    effective_threshold,
                    probe_threshold,
                )
                cards = probed_cards

        max_reasonable_hand_count = max(self.expected_start_hand_count, 20)
        if len(cards) > max_reasonable_hand_count:
            self.logger.warning(
                "识别手牌数偏多: %d（预期起始=%d）",
                len(cards),
                self.expected_start_hand_count,
            )

        self.logger.debug("识别到 %d 张手牌", len(cards))
        return cards

    def recognize_hand_cards_subset(
        self,
        screenshot: Image.Image,
        values: List[str],
        threshold: Optional[float] = None,
    ) -> List[Dict]:
        """Recognize only selected ranks in hand region for fast incremental checks."""
        if not self._has_card_recognizer():
            return []

        unique_values = []
        for v in values or []:
            rank = str(v).strip()
            if not rank or rank in unique_values:
                continue
            if self._knn_engine is None and rank not in self.card_templates:
                continue
            unique_values.append(rank)
        if not unique_values:
            return []

        img_cv = self._to_cv(screenshot)
        effective_threshold = self.match_threshold if threshold is None else float(threshold)
        hand_distance_threshold = int(
            max(
                4,
                getattr(
                    self,
                    "my_card_distance_threshold",
                    getattr(self, "card_distance_threshold", 20),
                ),
            )
        )

        use_knn_for_hand = self._knn_engine is not None and "my_cards" in self.knn_regions
        if use_knn_for_hand:
            cards = self._recognize_cards_in_region(
                img_cv,
                region_name="my_cards",
                threshold=effective_threshold,
                distance_threshold=hand_distance_threshold,
            )
            wanted = set(unique_values)
            return [c for c in cards if str(c.get("value", "")) in wanted]

        templates = {k: self.card_templates[k] for k in unique_values if k in self.card_templates}
        if not templates:
            return []
        return self._match_templates_in_region(
            img_cv,
            region_name="my_cards",
            templates=templates,
            threshold=effective_threshold,
            distance_threshold=hand_distance_threshold,
            namespace="card",
        )

    def recognize_played_cards(self, screenshot: Image.Image) -> Dict[str, List[str]]:
        """
        Recognize played-card regions and emit one incremental event when changed.

        Returns:
            dict: {"player": "left|right|me", "cards": [...]} or {} when no event.
        """
        if not self.enable_played_card_tracking:
            return {}

        if not self._has_card_recognizer():
            return {}

        img_cv = self._to_cv(screenshot)
        threshold = self.played_card_match_threshold

        region_name_map = {
            "left": "played_left",
            "right": "played_right",
            "me": "played_me",
        }
        scan_players = ["left", "right"]
        if self.enable_played_me_scan:
            scan_players.append("me")

        region_cards = {
            "left": list(self._latest_played_region_cards.get("left", [])),
            "right": list(self._latest_played_region_cards.get("right", [])),
            "me": list(self._latest_played_region_cards.get("me", [])),
        }

        for player in scan_players:
            region_name = region_name_map[player]
            if self.enable_played_region_motion_gate:
                if not self._region_motion_changed(
                    img_cv,
                    region_name=region_name,
                    cache_key=player,
                    region_margin_norm=self.played_region_margin,
                ):
                    continue

            region_cards[player] = [
                c["value"]
                for c in self._recognize_cards_in_region(
                    img_cv,
                    region_name,
                    threshold,
                    self.played_card_distance_threshold,
                    region_margin_norm=self.played_region_margin,
                )
            ]

        # Guard against confusing landlord bottom cards as right-player played cards.
        bottom_cards = [
            c.get("value")
            for c in self._latest_landlord_bottom_cards_positions
            if isinstance(c, dict) and c.get("value") is not None
        ]
        if len(bottom_cards) == 3 and region_cards.get("right"):
            if Counter(region_cards["right"]) == Counter(bottom_cards):
                self.logger.debug(
                    "忽略疑似将地主底牌误识别为右家出牌: right=%s bottom=%s",
                    region_cards["right"],
                    bottom_cards,
                )
                region_cards["right"] = []

        self._latest_played_region_cards = {
            "left": list(region_cards["left"]),
            "right": list(region_cards["right"]),
            "me": list(region_cards["me"]),
        }

        event = self._played_tracker.update(region_cards)
        if not event:
            return {}

        event_cards = event.get("cards", [])
        if isinstance(event_cards, list) and not self._is_plausible_play_cards(event_cards):
            self.logger.debug("忽略疑似不合法出牌识别: %s", event)
            return {}

        self.logger.info("检测到场上出牌变化: %s", event)
        return event

    def _recognize_played_regions_snapshot(self, screenshot: Image.Image) -> Dict[str, List[str]]:
        """Recognize played-card regions directly without event/history validation."""
        if not self.enable_played_card_tracking:
            return {"left": [], "right": [], "me": []}
        if not self._has_card_recognizer():
            return {"left": [], "right": [], "me": []}

        img_cv = self._to_cv(screenshot)
        threshold = self.played_card_match_threshold
        region_name_map = {
            "left": "played_left",
            "right": "played_right",
            "me": "played_me",
        }
        scan_players = ["left", "right"]
        if self.enable_played_me_scan:
            scan_players.append("me")

        region_cards = {"left": [], "right": [], "me": []}
        for player in scan_players:
            region_name = region_name_map[player]
            
            if self.enable_played_region_motion_gate:
                if not self._region_motion_changed(
                    img_cv,
                    region_name=region_name,
                    cache_key=player,
                    region_margin_norm=self.played_region_margin,
                ):
                    # Motion check failed (no change), use cached result
                    region_cards[player] = list(self._latest_played_region_cards.get(player, []))
                    continue

            region_cards[player] = [
                c["value"]
                for c in self._recognize_cards_in_region(
                    img_cv,
                    region_name,
                    threshold,
                    self.played_card_distance_threshold,
                    region_margin_norm=self.played_region_margin,
                )
            ]
        return region_cards

    def _scan_bottom_cards_once(
        self,
        img_cv: np.ndarray,
        threshold: float,
        region_margin_norm: float,
        inner_padding: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """Run one bottom-card scan pass with split-grid hint when supported."""
        try:
            return self._recognize_cards_in_region(
                img_cv,
                region_name="top_cards",
                threshold=float(threshold),
                distance_threshold=self.bottom_card_distance_threshold,
                region_margin_norm=float(region_margin_norm),
                split_cols=3,
                inner_padding=inner_padding,
            )
        except TypeError as exc:
            # Unit tests may monkeypatch simplified recognizers without split args.
            if ("split_cols" not in str(exc)) and ("inner_padding" not in str(exc)):
                raise
            return self._recognize_cards_in_region(
                img_cv,
                region_name="top_cards",
                threshold=float(threshold),
                distance_threshold=self.bottom_card_distance_threshold,
                region_margin_norm=float(region_margin_norm),
            )

    def recognize_landlord_bottom_cards(self, screenshot: Image.Image) -> List[Dict]:
        """Recognize landlord bottom cards from the top-cards region."""
        if not self.enable_landlord_bottom_tracking:
            return []
        if not self._has_bottom_card_recognizer():
            if (
                bool(getattr(self, "top_cards_force_dedicated_cnn", False))
                and (not bool(getattr(self, "_warned_no_dedicated_bottom_cnn", False)))
            ):
                self.logger.warning("底牌识别已设置为仅专用CNN；当前专用CNN未就绪，底牌返回空")
                self._warned_no_dedicated_bottom_cnn = True
            return []
        cached_bottom_cards = getattr(self, "_latest_landlord_bottom_cards_positions", [])
        if isinstance(cached_bottom_cards, list) and len(cached_bottom_cards) == 3:
            played_regions = getattr(self, "_latest_played_region_cards", {})
            has_table_cards = (
                isinstance(played_regions, dict)
                and any(
                    isinstance(played_regions.get(player), list)
                    and any(str(c).strip() for c in played_regions.get(player, []))
                    for player in ("left", "right", "me")
                )
            )
            if has_table_cards:
                return list(cached_bottom_cards)

        img_cv = self._to_cv(screenshot)
        if not hasattr(self, "_bottom_candidate_memory"):
            self._bottom_candidate_memory = []

        # Use fixed grid splitting for bottom cards to match training data.
        inner_padding = getattr(self, "bottom_cards_inner_padding", None)
        effective_bottom_threshold = float(self.bottom_card_match_threshold)
        top_cards_engine = self._resolve_region_classifier_engine("top_cards")
        if (
            getattr(self, "_top_cards_cnn_engine", None) is not None
            and top_cards_engine is getattr(self, "_top_cards_cnn_engine", None)
        ):
            effective_bottom_threshold = min(
                effective_bottom_threshold,
                float(getattr(self, "top_cards_cnn_runtime_min_confidence", effective_bottom_threshold)),
            )

        scan_now = time.time()
        cards = self._scan_bottom_cards_once(
            img_cv=img_cv,
            threshold=effective_bottom_threshold,
            region_margin_norm=self.bottom_card_region_margin,
            inner_padding=inner_padding,
        )
        cards = self._select_best_bottom_cards(cards)
        cards = self._cross_check_bottom_cards(img_cv=img_cv, cards=cards, inner_padding=inner_padding)
        self._remember_bottom_candidates(cards, now_ts=scan_now)

        relaxed_pass_used = False
        relaxed_threshold = max(
            0.0,
            min(effective_bottom_threshold, float(getattr(self, "bottom_card_relaxed_threshold", effective_bottom_threshold))),
        )
        relaxed_margin = max(
            float(self.bottom_card_region_margin),
            min(
                0.25,
                max(
                    float(getattr(self, "bottom_card_relaxed_margin", self.bottom_card_region_margin)),
                    float(self.bottom_card_region_margin) + 0.08,
                ),
            ),
        )
        if len(cards) < 3:
            needs_relaxed_pass = (
                relaxed_threshold < (effective_bottom_threshold - 1e-6)
                or relaxed_margin > (float(self.bottom_card_region_margin) + 1e-6)
            )
            if needs_relaxed_pass:
                relaxed_pass_used = True
                relaxed_cards = self._scan_bottom_cards_once(
                    img_cv=img_cv,
                    threshold=relaxed_threshold,
                    region_margin_norm=relaxed_margin,
                    inner_padding=inner_padding,
                )
                relaxed_cards = self._select_best_bottom_cards(relaxed_cards)
                relaxed_cards = self._cross_check_bottom_cards(
                    img_cv=img_cv,
                    cards=relaxed_cards,
                    inner_padding=inner_padding,
                )
                self._remember_bottom_candidates(relaxed_cards, now_ts=scan_now)
                if self._is_bottom_candidate_better(cards, relaxed_cards):
                    cards = relaxed_cards

            fused_cards = self._select_best_bottom_cards(
                self._fuse_bottom_candidates(now_ts=scan_now)
            )
            if self._is_bottom_candidate_better(cards, fused_cards):
                cards = fused_cards

        template_fallback_used = False
        top_cards_template_bank = self._resolve_top_cards_template_bank()
        if (
            len(cards) < 3
            and str(getattr(self, "card_engine", "")).strip().lower() == "yolo"
            and bool(top_cards_template_bank)
        ):
            template_threshold = max(
                0.58,
                min(
                    0.92,
                    float(
                        getattr(
                            self,
                            "top_cards_template_fallback_threshold",
                            relaxed_threshold,
                        )
                    ),
                ),
            )
            def _collect_template_cards(template_bank: Dict[str, np.ndarray]) -> List[Dict]:
                if not template_bank:
                    return []
                output = self._match_templates_in_region(
                    img_cv=img_cv,
                    region_name="top_cards",
                    templates=template_bank,
                    threshold=template_threshold,
                    distance_threshold=self.bottom_card_distance_threshold,
                    namespace="card",
                    region_margin_norm=relaxed_margin,
                    force_full_scale=True,
                )
                if not output:
                    return []
                output = self._remove_duplicates(
                    output,
                    distance_threshold=self.bottom_card_distance_threshold,
                )
                output = self._cap_joker_count(output)
                return self._select_best_bottom_cards(output)

            template_candidates: List[List[Dict]] = []
            if bool(getattr(self, "top_cards_template_rank_only_first", True)):
                rank_only_bank = self._rank_only_top_cards_templates(top_cards_template_bank)
                rank_only_cards = _collect_template_cards(rank_only_bank)
                if rank_only_cards:
                    template_candidates.append(rank_only_cards)

            if (not template_candidates) or max(len(c) for c in template_candidates) < 3:
                full_template_cards = _collect_template_cards(top_cards_template_bank)
                if full_template_cards:
                    template_candidates.append(full_template_cards)

            template_cards: List[Dict] = []
            for candidate_cards in template_candidates:
                if self._is_bottom_candidate_better(template_cards, candidate_cards):
                    template_cards = candidate_cards

            if template_cards:
                self._remember_bottom_candidates(template_cards, now_ts=scan_now)
                template_fused_cards = self._select_best_bottom_cards(
                    self._fuse_bottom_candidates(now_ts=scan_now)
                )
                if self._is_bottom_candidate_better(template_cards, template_fused_cards):
                    template_fused_cards = template_cards
                avg_tpl_conf = (
                    sum(float(c.get("confidence", 0.0) or 0.0) for c in template_fused_cards)
                    / max(len(template_fused_cards), 1)
                )
                if (
                    len(template_fused_cards) == 3
                    and avg_tpl_conf >= template_threshold
                    and self._is_bottom_candidate_better(cards, template_fused_cards)
                ):
                    cards = template_fused_cards
                    template_fallback_used = True
        joker_guard_refined = False
        six_nine_refined = False
        nine_q_shape_refined = False
        if (
            len(cards) == 3
            and str(getattr(self, "card_engine", "")).strip().lower() == "yolo"
            and bool(top_cards_template_bank)
        ):
            verify_threshold = max(
                0.50,
                min(
                    0.90,
                    float(
                        getattr(
                            self,
                            "top_cards_template_fallback_threshold",
                            relaxed_threshold,
                        )
                    )
                    - 0.04,
                ),
            )
            joker_refined_cards = self._refine_bottom_cards_joker_with_rank_templates(
                img_cv=img_cv,
                cards=cards,
                templates=top_cards_template_bank,
                threshold=verify_threshold,
                region_margin_norm=relaxed_margin,
            )
            if [str(c.get("value", "")) for c in joker_refined_cards] != [str(c.get("value", "")) for c in cards]:
                cards = joker_refined_cards
                joker_guard_refined = True

            refined_cards = self._refine_bottom_cards_six_nine_with_templates(
                img_cv=img_cv,
                cards=cards,
                templates=top_cards_template_bank,
                threshold=verify_threshold,
                region_margin_norm=relaxed_margin,
            )
            if [str(c.get("value", "")) for c in refined_cards] != [str(c.get("value", "")) for c in cards]:
                cards = refined_cards
                six_nine_refined = True
        if (
            len(cards) == 3
            and str(getattr(self, "card_engine", "")).strip().lower() == "yolo"
        ):
            nine_q_shape_cards = self._refine_bottom_cards_nine_q_with_slot_templates(
                img_cv=img_cv,
                cards=cards,
                region_margin_norm=relaxed_margin,
                inner_padding=inner_padding,
            )
            if [str(c.get("value", "")) for c in nine_q_shape_cards] != [str(c.get("value", "")) for c in cards]:
                cards = nine_q_shape_cards
                nine_q_shape_refined = True
        if cards:
            values = [c["value"] for c in cards]
            confidences = [round(c.get("confidence", 0), 2) for c in cards]
            
            if len(values) == 3:
                self.logger.info(
                    "底牌识别成功: %s (置信度: %s, 阈值: %.2f, 宽松重扫=%s, 模板回退=%s, 小王防误判=%s, 易混牌复核=%s, 9Q槽位复核=%s, Padding: %s)",
                    values,
                    confidences,
                    effective_bottom_threshold,
                    "是" if relaxed_pass_used else "否",
                    "是" if template_fallback_used else "否",
                    "是" if joker_guard_refined else "否",
                    "是" if six_nine_refined else "否",
                    "是" if nine_q_shape_refined else "否",
                    inner_padding,
                )
            else:
                self.logger.info(
                    "底牌识别不完整(%d/3): %s (置信度: %s, 阈值: %.2f, 宽松重扫=%s, 模板回退=%s, 小王防误判=%s, 易混牌复核=%s, 9Q槽位复核=%s)",
                    len(values),
                    values,
                    confidences,
                    effective_bottom_threshold,
                    "是" if relaxed_pass_used else "否",
                    "是" if template_fallback_used else "否",
                    "是" if joker_guard_refined else "否",
                    "是" if six_nine_refined else "否",
                    "是" if nine_q_shape_refined else "否",
                )
        else:
            self.logger.info(
                "底牌识别为空 (阈值: %.2f, 宽松阈值: %.2f, 边距: %.3f/%.3f, Padding: %s)",
                effective_bottom_threshold,
                relaxed_threshold,
                float(self.bottom_card_region_margin),
                relaxed_margin,
                inner_padding,
            )
            # YOLO debug: report full-image detection count and region info
            if self.card_engine == "yolo":
                yolo_eng = getattr(self, "_knn_engine", None)
                if yolo_eng is not None and hasattr(yolo_eng, "_detect_full_image"):
                    h, w = img_cv.shape[:2]
                    bbox = self._get_scaled_region(
                        "top_cards", w, h, region_margin_norm=self.bottom_card_region_margin,
                    )
                    relaxed_bbox = self._get_scaled_region(
                        "top_cards", w, h, region_margin_norm=relaxed_margin,
                    )
                    all_d = yolo_eng._detect_full_image(img_cv)
                    cards_only = [d for d in all_d if d.get("value") != "landlord_badge"]
                    in_region = [
                        d
                        for d in cards_only
                        if bbox[0] <= d["position"][0] <= bbox[2]
                        and bbox[1] <= d["position"][1] <= bbox[3]
                    ]
                    in_relaxed = [
                        d
                        for d in cards_only
                        if relaxed_bbox[0] <= d["position"][0] <= relaxed_bbox[2]
                        and relaxed_bbox[1] <= d["position"][1] <= relaxed_bbox[3]
                    ]
                    self.logger.warning(
                        "底牌YOLO诊断: 全图检测=%d张牌, top_cards区域=%s 内=%d, "
                        "top_cards宽松区域=%s 内=%d, 近区域=%s",
                        len(cards_only),
                        bbox,
                        len(in_region),
                        relaxed_bbox,
                        len(in_relaxed),
                        [
                            (d["value"], d["position"])
                            for d in cards_only
                            if abs(d["position"][0] - (bbox[0] + bbox[2]) // 2) < w * 0.1
                            and abs(d["position"][1] - (bbox[1] + bbox[3]) // 2) < h * 0.1
                        ][:5],
                    )
            # Probe raw dedicated-CNN outputs at min_conf=0 to diagnose whether
            # failure is from thresholding or model/domain mismatch.
            if (
                bool(getattr(self, "top_cards_cnn_empty_debug_probe", True))
                and getattr(self, "_top_cards_cnn_engine", None) is not None
                and top_cards_engine is getattr(self, "_top_cards_cnn_engine", None)
            ):
                now_ts = time.time()
                if (now_ts - float(getattr(self, "_last_bottom_debug_probe_ts", 0.0))) >= float(
                    getattr(self, "top_cards_cnn_empty_debug_interval", 2.0)
                ):
                    self._last_bottom_debug_probe_ts = now_ts
                    try:
                        h, w = img_cv.shape[:2]
                        bbox = self._get_scaled_region(
                            "top_cards",
                            w,
                            h,
                            region_margin_norm=self.bottom_card_region_margin,
                        )
                        x1, y1, x2, y2 = bbox
                        bw = max(0, int(x2) - int(x1))
                        bh = max(0, int(y2) - int(y1))
                        slot_w = bw // 3 if bw > 0 else 0
                        self.logger.info(
                            "底牌CNN空结果探针ROI: bbox=%s size=%dx%d slot_w=%d",
                            bbox,
                            bw,
                            bh,
                            slot_w,
                        )
                        raw_cards = top_cards_engine.classify_region(
                            img_cv,
                            bbox,
                            min_confidence=0.0,
                            region_name="top_cards",
                            split_cols=3,
                            inner_padding=inner_padding,
                        )
                        raw_slots = [
                            f"{idx+1}:{str(c.get('value', '?'))}/{float(c.get('confidence', 0.0) or 0.0):.2f}"
                            for idx, c in enumerate(raw_cards[:3])
                        ]
                        if raw_slots:
                            self.logger.info(
                                "底牌CNN原始候选(未阈值过滤): %s",
                                " | ".join(raw_slots),
                            )
                        else:
                            self.logger.info("底牌CNN原始候选(未阈值过滤): 空")
                    except Exception as exc:
                        now_err = time.time()
                        if (now_err - float(getattr(self, "_last_bottom_probe_error_ts", 0.0))) >= 5.0:
                            self._last_bottom_probe_error_ts = now_err
                            self.logger.warning("底牌CNN空结果探针失败: %s", exc)
            
        return cards

    @staticmethod
    def _is_six_nine_confusable_pair(a: str, b: str) -> bool:
        left = str(a).strip()
        right = str(b).strip()
        return {left, right} == {"6", "9"}

    @staticmethod
    def _is_five_q_confusable_pair(a: str, b: str) -> bool:
        left = str(a).strip()
        right = str(b).strip()
        return {left, right} == {"5", "Q"}

    @staticmethod
    def _is_eight_three_confusable_pair(a: str, b: str) -> bool:
        left = str(a).strip()
        right = str(b).strip()
        return {left, right} == {"8", "3"}

    @staticmethod
    def _is_nine_q_confusable_pair(a: str, b: str) -> bool:
        left = str(a).strip()
        right = str(b).strip()
        return {left, right} == {"9", "Q"}

    @staticmethod
    def _is_joker_j_confusable_pair(a: str, b: str) -> bool:
        left = str(a).strip()
        right = str(b).strip()
        return (
            (left == "J" and right in JOKER_CARD_NAMES)
            or (right == "J" and left in JOKER_CARD_NAMES)
        )

    def _is_bottom_confusable_pair(self, a: str, b: str) -> bool:
        return (
            self._is_six_nine_confusable_pair(a, b)
            or self._is_five_q_confusable_pair(a, b)
            or self._is_eight_three_confusable_pair(a, b)
            or self._is_nine_q_confusable_pair(a, b)
        )

    def _refine_bottom_cards_joker_with_rank_templates(
        self,
        img_cv: np.ndarray,
        cards: List[Dict],
        templates: Dict[str, np.ndarray],
        threshold: float,
        region_margin_norm: float,
    ) -> List[Dict]:
        """Guard against J/joker confusion and masked non-joker misreads."""
        if len(cards) != 3 or not templates:
            return cards
        current = sorted(cards, key=lambda c: int(c.get("position", (0, 0))[0]))
        current_values = [str(c.get("value", "")).strip() for c in current]

        # Step A: correct J -> joker when template evidence strongly supports joker.
        j_to_joker_refined = False
        if any(v == "J" for v in current_values):
            joker_verify_templates = {
                name: templates[name]
                for name in ("J", "小王", "大王")
                if name in templates
            }
            if len(joker_verify_templates) >= 2:
                joker_template_cards = self._match_templates_in_region(
                    img_cv=img_cv,
                    region_name="top_cards",
                    templates=joker_verify_templates,
                    threshold=float(max(0.46, float(threshold) - 0.08)),
                    distance_threshold=self.bottom_card_distance_threshold,
                    namespace="card",
                    region_margin_norm=float(region_margin_norm),
                    force_full_scale=True,
                )
                if joker_template_cards:
                    joker_template_cards = self._remove_duplicates(
                        joker_template_cards,
                        distance_threshold=self.bottom_card_distance_threshold,
                    )
                    joker_template_cards = self._cap_joker_count(joker_template_cards)
                    joker_template_cards = self._select_best_bottom_cards(joker_template_cards)
                    if len(joker_template_cards) == 3:
                        joker_template_cards = sorted(
                            joker_template_cards,
                            key=lambda c: int(c.get("position", (0, 0))[0]),
                        )
                        alt_values = [str(c.get("value", "")).strip() for c in joker_template_cards]
                        mismatch_indices = [
                            idx
                            for idx, (cur_v, alt_v) in enumerate(zip(current_values, alt_values))
                            if cur_v != alt_v
                        ]
                        if mismatch_indices:
                            j_flip_indices = [
                                idx
                                for idx in mismatch_indices
                                if current_values[idx] == "J" and alt_values[idx] in JOKER_CARD_NAMES
                            ]
                            pairwise_ok = all(
                                self._is_joker_j_confusable_pair(current_values[idx], alt_values[idx])
                                for idx in mismatch_indices
                            )
                            if j_flip_indices and pairwise_ok:
                                alt_min_conf = min(
                                    float(joker_template_cards[idx].get("confidence", 0.0) or 0.0)
                                    for idx in j_flip_indices
                                )
                                cur_avg_conf = (
                                    sum(float(c.get("confidence", 0.0) or 0.0) for c in current) / 3.0
                                )
                                alt_avg_conf = (
                                    sum(float(c.get("confidence", 0.0) or 0.0) for c in joker_template_cards) / 3.0
                                )
                                if (
                                    alt_min_conf >= max(0.46, float(threshold) - 0.12)
                                    and alt_avg_conf + 0.015 >= cur_avg_conf
                                ):
                                    self.logger.info(
                                        "底牌J/王模板复核纠正: %s -> %s (cur_avg=%.2f alt_avg=%.2f)",
                                        current_values,
                                        alt_values,
                                        cur_avg_conf,
                                        alt_avg_conf,
                                    )
                                    current = joker_template_cards
                                    current_values = alt_values
                                    j_to_joker_refined = True

        rank_templates = self._rank_only_top_cards_templates(templates)
        if len(rank_templates) < 10:
            return current
        if j_to_joker_refined:
            return current
        if not any(v in JOKER_CARD_NAMES for v in current_values):
            return current

        template_cards = self._match_templates_in_region(
            img_cv=img_cv,
            region_name="top_cards",
            templates=rank_templates,
            threshold=float(max(0.45, float(threshold) - 0.06)),
            distance_threshold=self.bottom_card_distance_threshold,
            namespace="card",
            region_margin_norm=float(region_margin_norm),
            force_full_scale=True,
        )
        if not template_cards:
            return current
        template_cards = self._remove_duplicates(
            template_cards,
            distance_threshold=self.bottom_card_distance_threshold,
        )
        template_cards = self._cap_joker_count(template_cards)
        template_cards = self._select_best_bottom_cards(template_cards)
        if len(template_cards) != 3:
            return current

        template_cards = sorted(template_cards, key=lambda c: int(c.get("position", (0, 0))[0]))
        template_values = [str(c.get("value", "")).strip() for c in template_cards]
        mismatch_indices = [idx for idx, (cur, alt) in enumerate(zip(current_values, template_values)) if cur != alt]
        if not mismatch_indices:
            return current

        joker_flip_indices = [
            idx
            for idx in mismatch_indices
            if current_values[idx] in JOKER_CARD_NAMES and template_values[idx] not in JOKER_CARD_NAMES
        ]
        if not joker_flip_indices:
            return current
        if len(joker_flip_indices) != len(mismatch_indices):
            return current

        min_alt_conf = min(
            float(template_cards[idx].get("confidence", 0.0) or 0.0)
            for idx in joker_flip_indices
        )
        if min_alt_conf < max(0.50, float(threshold) - 0.10):
            return current

        cur_avg_conf = sum(float(c.get("confidence", 0.0) or 0.0) for c in current) / 3.0
        alt_avg_conf = sum(float(c.get("confidence", 0.0) or 0.0) for c in template_cards) / 3.0
        min_joker_conf = min(
            float(current[idx].get("confidence", 0.0) or 0.0)
            for idx in joker_flip_indices
        )
        if alt_avg_conf + 0.03 < cur_avg_conf and min_joker_conf >= 0.76:
            return current

        self.logger.info(
            "底牌小王防误判纠正: %s -> %s (cur_avg=%.2f alt_avg=%.2f)",
            current_values,
            template_values,
            cur_avg_conf,
            alt_avg_conf,
        )
        return template_cards

    def _refine_bottom_cards_six_nine_with_templates(
        self,
        img_cv: np.ndarray,
        cards: List[Dict],
        templates: Dict[str, np.ndarray],
        threshold: float,
        region_margin_norm: float,
    ) -> List[Dict]:
        """Use template verification to correct 6/9, 5/Q, 8/3, 9/Q confusions on bottom cards."""
        if len(cards) != 3 or not templates:
            return cards
        current = sorted(cards, key=lambda c: int(c.get("position", (0, 0))[0]))
        current_values = [str(c.get("value", "")).strip() for c in current]
        if not any(v in {"3", "5", "6", "8", "9", "Q"} for v in current_values):
            return cards
        verify_templates = {
            name: templates[name]
            for name in ("3", "5", "6", "8", "9", "Q")
            if name in templates
        }
        if len(verify_templates) < 2:
            return cards

        template_cards = self._match_templates_in_region(
            img_cv=img_cv,
            region_name="top_cards",
            templates=verify_templates,
            threshold=float(threshold),
            distance_threshold=self.bottom_card_distance_threshold,
            namespace="card",
            region_margin_norm=float(region_margin_norm),
            force_full_scale=True,
        )
        if not template_cards:
            return cards
        template_cards = self._remove_duplicates(
            template_cards,
            distance_threshold=self.bottom_card_distance_threshold,
        )
        template_cards = self._cap_joker_count(template_cards)
        template_cards = self._select_best_bottom_cards(template_cards)
        if len(template_cards) != 3:
            return cards

        template_cards = sorted(template_cards, key=lambda c: int(c.get("position", (0, 0))[0]))
        template_values = [str(c.get("value", "")).strip() for c in template_cards]
        mismatch_pairs = [
            (cur, alt)
            for cur, alt in zip(current_values, template_values)
            if cur != alt
        ]
        if not mismatch_pairs:
            return cards
        if not all(self._is_bottom_confusable_pair(cur, alt) for cur, alt in mismatch_pairs):
            return cards

        cur_avg_conf = sum(float(c.get("confidence", 0.0) or 0.0) for c in current) / 3.0
        alt_avg_conf = sum(float(c.get("confidence", 0.0) or 0.0) for c in template_cards) / 3.0
        alt_min_conf = min(float(c.get("confidence", 0.0) or 0.0) for c in template_cards)
        if alt_min_conf < max(0.45, float(threshold) - 0.10):
            return cards
        if alt_avg_conf + 0.015 < cur_avg_conf:
            return cards

        self.logger.info(
            "底牌易混牌模板复核纠正: %s -> %s (cur_avg=%.2f alt_avg=%.2f)",
            current_values,
            template_values,
            cur_avg_conf,
            alt_avg_conf,
        )
        return template_cards

    @staticmethod
    def _select_best_bottom_cards(cards: List[Dict]) -> List[Dict]:
        """Keep best bottom-card candidates with deterministic left-to-right order."""
        if len(cards) <= 3:
            return cards
        top3 = sorted(cards, key=lambda c: float(c.get("confidence", 0.0)), reverse=True)[:3]
        top3.sort(key=lambda c: c["position"][0])
        return top3

    def _cross_check_bottom_cards(
        self,
        img_cv: np.ndarray,
        cards: List[Dict],
        inner_padding: Optional[Dict[str, float]] = None,
    ) -> List[Dict]:
        """
        Dedicated-bottom strict guard:
        when dedicated model predicts duplicate-heavy tuple, ask main engine for
        a second opinion; if strongly inconsistent, return empty instead of a
        likely wrong tuple.
        """
        if not cards or len(cards) != 3:
            return cards
        if not bool(getattr(self, "top_cards_duplicate_consistency_check", True)):
            return cards

        values = [str(c.get("value", "")).strip() for c in cards]
        if len(set(values)) >= 3:
            return cards

        primary_engine = self._resolve_region_classifier_engine("top_cards")
        alt_engine = getattr(self, "_knn_engine", None)
        if alt_engine is None or alt_engine is primary_engine:
            return cards

        try:
            h, w = img_cv.shape[:2]
            bbox = self._get_scaled_region(
                "top_cards",
                w,
                h,
                region_margin_norm=self.bottom_card_region_margin,
            )
            alt_cards = alt_engine.classify_region(
                img_cv,
                bbox,
                min_confidence=0.0,
                region_name="top_cards",
                split_cols=3,
                inner_padding=inner_padding,
            )
        except Exception as exc:
            self.logger.debug("底牌一致性复核失败(忽略): %s", exc)
            return cards

        alt_cards = self._select_best_bottom_cards(
            self._remove_duplicates(
                alt_cards,
                distance_threshold=self.bottom_card_distance_threshold,
            )
        )
        if len(alt_cards) != 3:
            return cards

        alt_values = [str(c.get("value", "")).strip() for c in alt_cards]
        mismatch_slots = sum(1 for a, b in zip(values, alt_values) if a != b)
        alt_avg_conf = (
            sum(float(c.get("confidence", 0.0) or 0.0) for c in alt_cards) / 3.0
        )
        if (
            mismatch_slots >= int(getattr(self, "top_cards_duplicate_consistency_mismatch_slots", 2))
            and alt_avg_conf >= float(getattr(self, "top_cards_duplicate_consistency_min_alt_conf", 0.60))
        ):
            self.logger.warning(
                "底牌重复结果一致性未通过: dedicated=%s alt=%s mismatch=%d alt_avg=%.2f -> 返回空",
                values,
                alt_values,
                mismatch_slots,
                alt_avg_conf,
            )
            return []

        return cards

    @staticmethod
    def _is_plausible_play_cards(cards: List[str]) -> bool:
        """Cheap sanity filter for clearly impossible short combos."""
        norm = [str(c).strip() for c in (cards or []) if str(c).strip()]
        if not norm:
            return True
        if len(norm) == 1:
            return True
        cnt = Counter(norm)
        if len(norm) == 2:
            if len(cnt) == 1:
                return True
            return set(cnt.keys()) == {"小王", "大王"}
        if len(norm) == 3:
            return len(cnt) == 1
        return True

    def _sanitize_played_region_cards(self, cards: List[Dict], region_name: str) -> List[Dict]:
        """Clean short impossible combos for played regions to suppress stale-overlay noise."""
        normalized_region = str(region_name or "").strip().lower()
        if normalized_region not in {"played_left", "played_right", "played_me"}:
            return cards
        if not cards:
            return []

        ordered = sorted(cards, key=lambda d: int(d.get("position", (0, 0))[0]))
        values = [str(c.get("value", "")).strip() for c in ordered if str(c.get("value", "")).strip()]
        if len(values) <= 1:
            return ordered
        counter = Counter(values)

        def _best_single() -> List[Dict]:
            best = max(ordered, key=lambda c: float(c.get("confidence", 0.0) or 0.0))
            return [best]

        # Dou Dizhu short-shape sanity:
        # 2 cards => pair (same rank) or joker pair only.
        if len(values) == 2:
            valid_pair = (len(counter) == 1) or (set(counter.keys()) == {"小王", "大王"})
            if not valid_pair:
                self.logger.info("出牌区短组合清洗: %s -> 单张(%s)", values, normalized_region)
                return _best_single()
            if len(counter) == 1:
                try:
                    dx = abs(
                        int(ordered[0].get("position", (0, 0))[0]) -
                        int(ordered[1].get("position", (0, 0))[0])
                    )
                except Exception:
                    dx = 0
                # Extremely-close same-rank double hits are usually one-card duplicates.
                if dx <= int(getattr(self, "played_pair_duplicate_max_dx", 12)):
                    self.logger.info("出牌区同点短距重复清洗: %s (dx=%d)", values, dx)
                    return _best_single()
            return ordered

        # 3 cards => only triple is legal.
        if len(values) == 3 and len(counter) != 1:
            self.logger.info("出牌区三张杂牌清洗: %s -> 单张(%s)", values, normalized_region)
            return _best_single()

        return ordered

    @staticmethod
    def _is_bottom_candidate_better(current: List[Dict], candidate: List[Dict]) -> bool:
        """Return True when candidate bottom-cards set is preferable."""
        if len(candidate) > len(current):
            return True
        if len(candidate) < len(current):
            return False
        cur_conf = sum(float(c.get("confidence", 0.0) or 0.0) for c in current)
        cand_conf = sum(float(c.get("confidence", 0.0) or 0.0) for c in candidate)
        return cand_conf > (cur_conf + 1e-6)

    def _prune_bottom_candidate_memory(self, now_ts: Optional[float] = None) -> None:
        """Drop stale bottom-card candidates from temporal memory."""
        ttl = max(0.0, float(getattr(self, "bottom_candidate_memory_seconds", 0.0)))
        if ttl <= 0.0:
            self._bottom_candidate_memory = []
            return
        now = time.time() if now_ts is None else float(now_ts)
        self._bottom_candidate_memory = [
            item
            for item in self._bottom_candidate_memory
            if (now - float(item.get("ts", 0.0) or 0.0)) <= ttl
        ]

    def _remember_bottom_candidates(self, cards: List[Dict], now_ts: Optional[float] = None) -> None:
        """Append current bottom-card detections into temporal memory."""
        ttl = max(0.0, float(getattr(self, "bottom_candidate_memory_seconds", 0.0)))
        if ttl <= 0.0:
            return
        now = time.time() if now_ts is None else float(now_ts)
        self._prune_bottom_candidate_memory(now)
        for card in cards:
            if not isinstance(card, dict):
                continue
            pos = card.get("position")
            if not isinstance(pos, (list, tuple)) or len(pos) < 2:
                continue
            value = str(card.get("value", "")).strip()
            if not value:
                continue
            self._bottom_candidate_memory.append(
                {
                    "value": value,
                    "x": float(pos[0]),
                    "y": float(pos[1]),
                    "confidence": float(card.get("confidence", 0.0) or 0.0),
                    "ts": now,
                }
            )
        self._prune_bottom_candidate_memory(now)

    def _fuse_bottom_candidates(
        self,
        now_ts: Optional[float] = None,
        merge_x_override: Optional[int] = None,
    ) -> List[Dict]:
        """Fuse multi-frame bottom-card partial detections into stable slots."""
        self._prune_bottom_candidate_memory(now_ts=now_ts)
        memory = list(getattr(self, "_bottom_candidate_memory", []))
        if not memory:
            return []

        if merge_x_override is not None:
            merge_x = max(6, int(merge_x_override))
        else:
            merge_x = max(
                6,
                int(
                    getattr(
                        self,
                        "bottom_slot_merge_x_threshold",
                        max(10, int(getattr(self, "bottom_card_distance_threshold", 9)) + 2),
                    )
                ),
            )
        memory.sort(key=lambda item: float(item.get("x", 0.0) or 0.0))
        clusters: List[List[Dict[str, float | str]]] = []
        for item in memory:
            x = float(item.get("x", 0.0) or 0.0)
            if not clusters:
                clusters.append([item])
                continue
            prev_cluster = clusters[-1]
            prev_center_x = sum(float(c.get("x", 0.0) or 0.0) for c in prev_cluster) / max(len(prev_cluster), 1)
            if abs(x - prev_center_x) <= merge_x:
                prev_cluster.append(item)
            else:
                clusters.append([item])

        fused: List[Dict] = []
        for cluster in clusters:
            if not cluster:
                continue
            score_by_value: Dict[str, float] = {}
            for item in cluster:
                value = str(item.get("value", "")).strip()
                if not value:
                    continue
                conf = max(0.01, float(item.get("confidence", 0.0) or 0.0))
                score_by_value[value] = score_by_value.get(value, 0.0) + conf
            if not score_by_value:
                continue
            value, evidence = max(score_by_value.items(), key=lambda kv: (float(kv[1]), kv[0]))
            same_value_items = [
                item for item in cluster if str(item.get("value", "")).strip() == value
            ]
            if not same_value_items:
                same_value_items = cluster
            weight_sum = sum(max(0.01, float(item.get("confidence", 0.0) or 0.0)) for item in same_value_items)
            mean_x = sum(
                float(item.get("x", 0.0) or 0.0) * max(0.01, float(item.get("confidence", 0.0) or 0.0))
                for item in same_value_items
            ) / max(weight_sum, 1e-6)
            mean_y = sum(
                float(item.get("y", 0.0) or 0.0) * max(0.01, float(item.get("confidence", 0.0) or 0.0))
                for item in same_value_items
            ) / max(weight_sum, 1e-6)
            confidence = max(float(item.get("confidence", 0.0) or 0.0) for item in same_value_items)
            fused.append(
                {
                    "value": value,
                    "position": (int(round(mean_x)), int(round(mean_y))),
                    "confidence": confidence,
                    "_evidence": float(evidence),
                }
            )

        if len(fused) > 3:
            fused = sorted(fused, key=lambda item: float(item.get("_evidence", 0.0)), reverse=True)[:3]
        fused.sort(key=lambda item: int(item.get("position", (0, 0))[0]))
        for item in fused:
            item.pop("_evidence", None)
        return fused

    def _current_bottom_scan_interval(self, calling_ui: bool = False) -> float:
        """Use a faster cadence when bottom cards are empty/incomplete or in calling stage."""
        base_interval = max(0.0, float(getattr(self, "bottom_scan_interval", 0.0)))
        incomplete_interval = max(
            0.0,
            float(getattr(self, "bottom_scan_interval_incomplete", base_interval)),
        )
        latest_cards = getattr(self, "_latest_landlord_bottom_cards_positions", [])
        has_full_set = isinstance(latest_cards, list) and len(latest_cards) >= 3
        if has_full_set:
            interval = base_interval
        elif incomplete_interval <= 0.0:
            interval = base_interval
        else:
            interval = min(base_interval, incomplete_interval)

        if calling_ui:
            calling_interval = max(
                0.0,
                float(
                    getattr(
                        self,
                        "bottom_scan_interval_calling",
                        interval,
                    )
                ),
            )
            if calling_interval > 0.0:
                if interval <= 0.0:
                    interval = calling_interval
                else:
                    interval = min(interval, calling_interval)
        return interval

    def _detect_template_in_named_region(
        self,
        img_cv: np.ndarray,
        template: Optional[np.ndarray],
        region_name: str,
        threshold: float,
        template_name: str,
    ) -> Optional[Dict]:
        """Match one optional template in a named region."""
        if template is None:
            return None
        return self._find_best_template_in_region(
            img_cv=img_cv,
            region_name=region_name,
            template=template,
            template_name=template_name,
            threshold=threshold,
            namespace="anchor",
        )

    def _maybe_lock_bottom_cards(self) -> None:
        """Lock cached landlord bottom cards once badge appears with a full 3-card set."""
        if not bool(getattr(self, "bottom_lock_after_badge", True)):
            return
        if bool(getattr(self, "_bottom_cards_locked", False)):
            return
        latest_cards = getattr(self, "_latest_landlord_bottom_cards_positions", [])
        latest_badges = getattr(self, "_latest_landlord_badges", {})
        if not (isinstance(latest_cards, list) and len(latest_cards) == 3):
            self._bottom_lock_candidate_sig = tuple()
            self._bottom_lock_candidate_hits = 0
            return
        if not (isinstance(latest_badges, dict) and latest_badges):
            self._bottom_lock_candidate_sig = tuple()
            self._bottom_lock_candidate_hits = 0
            return

        values_sig = tuple(
            str(c.get("value", "")).strip()
            for c in sorted(
                latest_cards,
                key=lambda c: int(c.get("position", (0, 0))[0]),
            )
        )
        if values_sig == getattr(self, "_bottom_lock_candidate_sig", tuple()):
            self._bottom_lock_candidate_hits = int(getattr(self, "_bottom_lock_candidate_hits", 0)) + 1
        else:
            self._bottom_lock_candidate_sig = values_sig
            self._bottom_lock_candidate_hits = 1

        required_hits = max(1, int(getattr(self, "bottom_lock_min_consistent_frames", 1)))
        if int(getattr(self, "_bottom_lock_candidate_hits", 0)) < required_hits:
            return

        self._bottom_cards_locked = True
        self.logger.info(
            "底牌缓存已锁定: %s (地主标识=%s, 连续帧=%d)",
            [str(c.get("value", "")) for c in latest_cards],
            sorted(latest_badges.keys()),
            int(getattr(self, "_bottom_lock_candidate_hits", 0)),
        )

    def recognize_landlord_badges(self, screenshot: Image.Image) -> Dict[str, Dict]:
        """Detect landlord badge in left/right/me regions."""
        img_cv = self._to_cv(screenshot)
        h, w = img_cv.shape[:2]
        region_keys = (
            ("left", "landlord_badge_left"),
            ("right", "landlord_badge_right"),
            ("me", "landlord_badge_me"),
        )

        def _map_player_from_point(x: int, y: int, margin: float = 0.05) -> str:
            chosen_player = "right"
            best_dist = float("inf")
            for player, region_name in region_keys:
                try:
                    x1, y1, x2, y2 = self._get_scaled_region(
                        region_name,
                        w,
                        h,
                        region_margin_norm=margin,
                    )
                except Exception:
                    continue
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return player
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                dist = float(np.hypot(float(x) - cx, float(y) - cy))
                if dist < best_dist:
                    best_dist = dist
                    chosen_player = player
            return chosen_player

        # --- Template path (preferred): behaves like region-first button matching ---
        if self.landlord_badge_template is not None:
            threshold = float(getattr(self, "landlord_badge_match_threshold", 0.68))
            best_player: Optional[str] = None
            best_match: Optional[Dict] = None
            for player, region_name in region_keys:
                match = self._detect_template_in_named_region(
                    img_cv=img_cv,
                    template=self.landlord_badge_template,
                    region_name=region_name,
                    threshold=threshold,
                    template_name=f"landlord_badge_{player}",
                )
                if match is not None:
                    if best_match is None or float(match.get("confidence", 0.0)) > float(best_match.get("confidence", 0.0)):
                        best_match = match
                        best_player = player
            if best_player is not None and best_match is not None:
                self.logger.info(
                    "地主标记(模板): %s conf=%.2f pos=%s",
                    best_player,
                    float(best_match.get("confidence", 0.0)),
                    best_match.get("position"),
                )
                return {best_player: best_match}

            # Region miss fallback: one full-window probe then map to nearest badge region.
            global_threshold = max(0.50, threshold - 0.06)
            global_match = self._find_best_template_in_region(
                img_cv=img_cv,
                region_name="full_window",
                template=self.landlord_badge_template,
                template_name="landlord_badge_global",
                threshold=global_threshold,
                namespace="anchor",
            )
            if global_match is not None:
                gx, gy = global_match["position"]
                mapped_player = _map_player_from_point(int(gx), int(gy), margin=0.08)
                self.logger.info(
                    "地主标记(模板全图回退): %s conf=%.2f pos=%s",
                    mapped_player,
                    float(global_match.get("confidence", 0.0)),
                    global_match.get("position"),
                )
                return {mapped_player: global_match}

        # --- YOLO fallback: extract landlord_badge from full-image detections ---
        if self.card_engine == "yolo":
            yolo_engine = getattr(self, "_knn_engine", None)
            if yolo_engine is not None and hasattr(yolo_engine, "_detect_full_image"):
                all_dets = yolo_engine._detect_full_image(img_cv)
                badge_dets = [d for d in all_dets if d.get("value") == "landlord_badge"]
                if badge_dets:
                    best_det = max(
                        badge_dets,
                        key=lambda item: float(item.get("confidence", 0.0)),
                    )
                    bx, by = best_det.get("position", (0, 0))
                    best_player = _map_player_from_point(int(bx), int(by), margin=0.10)
                    self.logger.info(
                        "地主标记(YOLO): %s conf=%.2f pos=%s",
                        best_player,
                        float(best_det.get("confidence", 0.0)),
                        best_det.get("position"),
                    )
                    return {best_player: best_det}

        return {}

    def recognize_system_pass_banner(self, screenshot: Image.Image) -> Dict[str, Dict]:
        """Detect system pass banner in left/right/me announcement regions."""
        if self.system_pass_banner_template is None:
            return {}

        img_cv = self._to_cv(screenshot)
        out: Dict[str, Dict] = {}
        threshold = max(self.system_pass_banner_match_threshold, 0.65)
        region_keys = (
            ("left", "system_pass_banner_left"),
            ("right", "system_pass_banner_right"),
            ("me", "system_pass_banner_me"),
        )
        for player, region_name in region_keys:
            match = self._detect_template_in_named_region(
                img_cv=img_cv,
                template=self.system_pass_banner_template,
                region_name=region_name,
                threshold=threshold,
                template_name=f"system_pass_banner_{player}",
            )
            if match is not None:
                out[player] = match

        if out:
            return out

        # Fallback: search once on whole frame and map hit to nearest pass region.
        global_match = self._find_best_template_in_region(
            img_cv=img_cv,
            region_name="full_window",
            template=self.system_pass_banner_template,
            template_name="system_pass_banner_global",
            threshold=threshold,
            namespace="anchor",
        )
        if global_match is None:
            return {}

        h, w = img_cv.shape[:2]
        gx, gy = global_match["position"]
        chosen_player = "right"
        best_dist = float("inf")
        for player, region_name in region_keys:
            x1, y1, x2, y2 = self._get_scaled_region(region_name, w, h, region_margin_norm=0.05)
            if x1 <= gx <= x2 and y1 <= gy <= y2:
                chosen_player = player
                best_dist = -1.0
                break

            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            dist = float(np.hypot(gx - cx, gy - cy))
            if dist < best_dist:
                best_dist = dist
                chosen_player = player

        out[chosen_player] = global_match
        return out

    def recognize_buttons_with_positions(self, screenshot: Image.Image) -> Dict[str, Dict]:
        """Detect visible buttons with location/confidence metadata."""
        if not self.button_templates:
            if not self._warned_no_button_templates:
                self.logger.warning("无按钮模板，按钮识别将返回空")
                self._warned_no_button_templates = True
            return {}

        img_cv = self._to_cv(screenshot)
        out: Dict[str, Dict] = {}
        default_search_regions = self._resolve_button_search_regions()

        for btn_name, template in self.button_templates.items():
            search_regions = self._resolve_button_search_regions_for_button(
                btn_name,
                base_regions=default_search_regions,
            )
            match = self._find_best_template_in_regions(
                img_cv,
                region_names=search_regions,
                template=template,
                template_name=btn_name,
                threshold=self.button_match_threshold,
                namespace="button",
            )
            if match is not None:
                out[btn_name] = match

        resolved = self._resolve_overlapping_button_conflicts(out)
        if (
            resolved
            or (not self.adaptive_scale_probe_on_miss)
            or self._scale_limit_for("buttons", "button") <= 0
        ):
            return resolved

        relaxed_threshold = max(0.60, self.button_match_threshold - self.adaptive_scale_probe_relax)
        fallback_out: Dict[str, Dict] = {}
        for btn_name, template in self.button_templates.items():
            search_regions = self._resolve_button_search_regions_for_button(
                btn_name,
                base_regions=default_search_regions,
            )
            match = self._find_best_template_in_regions(
                img_cv,
                region_names=search_regions,
                template=template,
                template_name=btn_name,
                threshold=relaxed_threshold,
                namespace="button",
                force_full_scale=True,
            )
            if match is not None:
                fallback_out[btn_name] = match

        fallback_resolved = self._resolve_overlapping_button_conflicts(fallback_out)
        if fallback_resolved:
            self.logger.info(
                "按钮全尺度回探命中: %d个 (threshold %.2f -> %.2f)",
                len(fallback_resolved),
                self.button_match_threshold,
                relaxed_threshold,
            )
        return fallback_resolved

    def locate_button(self, screenshot: Image.Image, button_name: str) -> Optional[Dict]:
        """Locate one button from screenshot by name."""
        template = self.button_templates.get(button_name)
        if template is None:
            return None

        img_cv = self._to_cv(screenshot)
        search_regions = self._resolve_button_search_regions_for_button(button_name)
        match = self._find_best_template_in_regions(
            img_cv,
            region_names=search_regions,
            template=template,
            template_name=button_name,
            threshold=self.button_match_threshold,
            namespace="button",
        )
        if match is None:
            return None

        if self._is_button_match_conflicted(img_cv, button_name, match, search_regions=search_regions):
            return None
        return match

    def recognize_buttons(self, screenshot: Image.Image) -> List[str]:
        """Detect visible control buttons as a name list."""
        button_positions = self.recognize_buttons_with_positions(screenshot)
        names = sorted(button_positions.keys())
        if names:
            self.logger.debug("检测到按钮: %s", names)
        return names

    def _remove_duplicates(
        self,
        cards: List[Dict],
        distance_threshold: int = 20,
        region_name: str = "",
    ) -> List[Dict]:
        """Deduplicate overlapping detections by confidence."""
        if not cards:
            return []

        cards = sorted(cards, key=lambda c: c["confidence"], reverse=True)
        filtered: List[Dict] = []
        normalized_region = str(region_name or "").strip().lower()
        is_my_cards_region = normalized_region == "my_cards"
        my_dup_dist_th = max(
            2,
            int(
                getattr(
                    self,
                    "my_card_duplicate_distance_threshold",
                    max(2, int(distance_threshold) // 2),
                )
            ),
        )
        my_dup_iou_th = float(getattr(self, "my_card_duplicate_iou_threshold", 0.82))

        for card in cards:
            too_close = False
            for selected in filtered:
                dist = float(
                    np.linalg.norm(np.array(card["position"]) - np.array(selected["position"]))
                )
                if is_my_cards_region:
                    cur_value = str(card.get("value", "")).strip()
                    sel_value = str(selected.get("value", "")).strip()
                    # In hand area, never suppress near cards with different ranks.
                    if cur_value and sel_value and cur_value != sel_value:
                        continue
                    iou = 0.0
                    bbox_a = card.get("bbox")
                    bbox_b = selected.get("bbox")
                    if (
                        isinstance(bbox_a, (list, tuple))
                        and isinstance(bbox_b, (list, tuple))
                        and len(bbox_a) >= 4
                        and len(bbox_b) >= 4
                    ):
                        try:
                            iou = self._bbox_iou(
                                (
                                    int(bbox_a[0]),
                                    int(bbox_a[1]),
                                    int(bbox_a[2]),
                                    int(bbox_a[3]),
                                ),
                                (
                                    int(bbox_b[0]),
                                    int(bbox_b[1]),
                                    int(bbox_b[2]),
                                    int(bbox_b[3]),
                                ),
                            )
                        except Exception:
                            iou = 0.0
                    if iou >= my_dup_iou_th or dist < my_dup_dist_th:
                        too_close = True
                        break
                    continue

                if dist < distance_threshold:
                    too_close = True
                    break

            if not too_close:
                filtered.append(card)

        return filtered

    def get_current_state(self, mode: str = "full") -> Dict:
        """Capture and return full current recognition state."""
        mode = str(mode or "full").strip().lower()
        if mode not in {"full", "verify", "verify_play"}:
            mode = "full"

        screenshot = self.window_mgr.capture_window()

        self.calibrate(screenshot)
        now = time.time()
        t_start = now


        if (
            mode == "full"
            and self.disable_recognition_validation
        ):
            button_positions = self.recognize_buttons_with_positions(screenshot)
            self._latest_button_positions = button_positions
            self._last_button_scan_ts = now
        else:
            if (
                (not self._latest_button_positions)
                or (now - self._last_button_scan_ts) >= self.button_scan_interval
            ):
                self._latest_button_positions = self.recognize_buttons_with_positions(screenshot)
                self._last_button_scan_ts = now
            button_positions = self._latest_button_positions
        buttons = sorted(button_positions.keys())

        turn_buttons = {
            "play",
            "pass",
            "yaobuqi",
            "no_double",
            "double",
            "super_double",
            "call_landlord",
            "no_call",
            "rob_landlord",
            "no_rob",
        }
        is_my_turn = bool(turn_buttons & set(buttons))
        calling_ui = bool(
            {"call_landlord", "no_call", "rob_landlord", "no_rob", "no_double", "double", "super_double"}
            & set(buttons)
        )
        post_game_ui = bool({"game_over", "continue_game", "start_game"} & set(buttons))
        call_stage_buttons = {"call_landlord", "no_call", "rob_landlord", "no_rob"}
        call_stage_ui = bool(call_stage_buttons & set(buttons))
        if call_stage_ui and (not bool(getattr(self, "_in_call_stage_ui", False))):
            self._latest_landlord_bottom_cards_positions = []
            self._bottom_candidate_memory = []
            self._bottom_cards_locked = False
            self._bottom_lock_candidate_sig = tuple()
            self._bottom_lock_candidate_hits = 0
            self._latest_landlord_badges = {}
            self._latest_landlord_badges_ts = 0.0
        self._in_call_stage_ui = call_stage_ui

        if mode == "verify":
            return {
                "hand_cards": [],
                "hand_cards_positions": [],
                "played_cards": {},
                "played_cards_regions": self._latest_played_region_cards,
                "landlord_bottom_cards": [],
                "landlord_bottom_cards_positions": [],
                "landlord_badges": sorted(self._latest_landlord_badges.keys()),
                "landlord_badge_positions": self._latest_landlord_badges,
                "system_pass_banner_players": sorted(self._latest_system_pass_banner.keys()),
                "system_pass_banner_positions": self._latest_system_pass_banner,
                "buttons": buttons,
                "button_positions": button_positions,
                "turn_indicator": "my_turn" if is_my_turn else "waiting",
                "raw_recognition_no_validation": bool(self.disable_recognition_validation),
                "screenshot": screenshot,
            }

        if mode == "verify_play":
            hand_cards = self.recognize_hand_cards(screenshot)
            return {
                "hand_cards": [c["value"] for c in hand_cards],
                "hand_cards_positions": hand_cards,
                "played_cards": {},
                "played_cards_regions": self._latest_played_region_cards,
                "landlord_bottom_cards": [],
                "landlord_bottom_cards_positions": [],
                "landlord_badges": sorted(self._latest_landlord_badges.keys()),
                "landlord_badge_positions": self._latest_landlord_badges,
                "system_pass_banner_players": sorted(self._latest_system_pass_banner.keys()),
                "system_pass_banner_positions": self._latest_system_pass_banner,
                "buttons": buttons,
                "button_positions": button_positions,
                "turn_indicator": "my_turn" if is_my_turn else "waiting",
                "raw_recognition_no_validation": bool(self.disable_recognition_validation),
                "screenshot": screenshot,
            }

        if self.disable_recognition_validation:
            # -- Hand Cards Throttling --
            refresh_hand = False
            if not self._latest_hand_cards_positions:
                refresh_hand = True
            elif is_my_turn:
                refresh_hand = (now - self._last_hand_scan_ts) >= self.hand_scan_interval_active
            else:
                # Use idle interval when not my turn, or active if desired. 
                # Using active interval ensures responsiveness even in raw mode.
                refresh_hand = (now - self._last_hand_scan_ts) >= self.hand_scan_interval_active

            if refresh_hand:
                hand_cards = self.recognize_hand_cards(screenshot)
                self._latest_hand_cards_positions = hand_cards
                self._last_hand_scan_ts = now
                if hand_cards:
                    self._latest_non_empty_hand_ts = now
            else:
                hand_cards = self._latest_hand_cards_positions

            # -- Bottom Cards Throttling --
            landlord_bottom_cards: List[Dict] = []
            allow_bottom_scan = (
                (not post_game_ui)
                and (self.bottom_scan_during_calling or (not calling_ui))
                and (not bool(getattr(self, "_bottom_cards_locked", False)))
            )
            if allow_bottom_scan:
                bottom_scan_interval = self._current_bottom_scan_interval(calling_ui=calling_ui)
                if (not self._latest_landlord_bottom_cards_positions) or (
                    (now - self._last_bottom_scan_ts) >= bottom_scan_interval
                ):
                    landlord_bottom_cards = self.recognize_landlord_bottom_cards(screenshot)
                    self._latest_landlord_bottom_cards_positions = landlord_bottom_cards
                    self._last_bottom_scan_ts = now
                landlord_bottom_cards = self._latest_landlord_bottom_cards_positions
            else:
                if post_game_ui:
                    self._latest_landlord_bottom_cards_positions = []
                    self._bottom_candidate_memory = []
                    self._bottom_cards_locked = False
                    self._bottom_lock_candidate_sig = tuple()
                    self._bottom_lock_candidate_hits = 0
                landlord_bottom_cards = self._latest_landlord_bottom_cards_positions

            # -- Played Cards Throttling --
            played_cards: Dict[str, List[str]] = {}
            if not (calling_ui or post_game_ui):
                if (now - self._last_played_scan_ts) >= self.played_scan_interval:
                    self._latest_played_region_cards = self._recognize_played_regions_snapshot(screenshot)
                    self._last_played_scan_ts = now
            else:
                self._latest_played_region_cards = {"left": [], "right": [], "me": []}

            # -- Badges Throttling --
            if (now - self._last_badge_scan_ts) >= self.badge_scan_interval:
                self._latest_landlord_badges = self.recognize_landlord_badges(screenshot)
                self._latest_landlord_badges_ts = now if self._latest_landlord_badges else 0.0
                self._last_badge_scan_ts = now
            self._maybe_lock_bottom_cards()
            landlord_badges = self._latest_landlord_badges

            # -- Pass Banner Throttling --
            if (now - self._last_pass_banner_scan_ts) >= self.pass_banner_scan_interval:
                self._latest_system_pass_banner = self.recognize_system_pass_banner(screenshot)
                self._last_pass_banner_scan_ts = now
            system_pass_banner = self._latest_system_pass_banner

            return {
                "hand_cards": [c["value"] for c in hand_cards],
                "hand_cards_positions": hand_cards,
                "played_cards": played_cards,
                "played_cards_regions": self._latest_played_region_cards,
                "landlord_bottom_cards": [c["value"] for c in landlord_bottom_cards],
                "landlord_bottom_cards_positions": landlord_bottom_cards,
                "landlord_badges": sorted(landlord_badges.keys()),
                "landlord_badge_positions": landlord_badges,
                "system_pass_banner_players": sorted(system_pass_banner.keys()),
                "system_pass_banner_positions": system_pass_banner,
                "buttons": buttons,
                "button_positions": button_positions,
                "turn_indicator": "my_turn" if is_my_turn else "waiting",
                "raw_recognition_no_validation": True,
                "screenshot": screenshot,
            }

        # full mode: refresh heavy regions with lightweight throttling.
        refresh_hand = False
        if not self._latest_hand_cards_positions:
            refresh_hand = True
        elif is_my_turn:
            refresh_hand = (now - self._last_hand_scan_ts) >= self.hand_scan_interval_active
        elif calling_ui:
            refresh_hand = (now - self._last_hand_scan_ts) >= self.hand_scan_interval_idle
        elif self.scan_hand_when_waiting:
            refresh_hand = (now - self._last_hand_scan_ts) >= self.hand_scan_interval_idle
        else:
            refresh_hand = False
        if refresh_hand:
            prev_hand_cards = self._latest_hand_cards_positions
            prev_hand_count = len(prev_hand_cards)
            latest_hand_cards = self.recognize_hand_cards(screenshot)

            # Mitigate transient misses (e.g., K/6) by one relaxed rescan when
            # hand count suddenly drops by >=2 on my turn.
            if is_my_turn and prev_hand_count >= 10 and (len(latest_hand_cards) + 2) <= prev_hand_count:
                relaxed_threshold = max(0.68, self.match_threshold - 0.06)
                if relaxed_threshold < self.match_threshold:
                    relaxed_cards = self.recognize_hand_cards(screenshot, threshold=relaxed_threshold)
                    if len(relaxed_cards) > len(latest_hand_cards):
                        upper_bound = max(prev_hand_count + 1, self.expected_start_hand_count + 3)
                        if len(relaxed_cards) <= upper_bound:
                            self.logger.info(
                                "手牌识别回退生效: %d -> %d (threshold %.2f -> %.2f)",
                                len(latest_hand_cards),
                                len(relaxed_cards),
                                self.match_threshold,
                                relaxed_threshold,
                            )
                            latest_hand_cards = relaxed_cards

            if (
                not latest_hand_cards
                and prev_hand_count >= self.empty_hand_keep_min_count
                and not post_game_ui
            ):
                keep_due_to_age = (
                    self._latest_non_empty_hand_ts <= 0.0
                    or (now - self._latest_non_empty_hand_ts) <= self.empty_hand_keep_seconds
                )
                if keep_due_to_age:
                    self.logger.debug(
                        "手牌识别为空，沿用上一帧缓存(%d张)以抑制瞬时抖动",
                        prev_hand_count,
                    )
                    latest_hand_cards = prev_hand_cards

            self._latest_hand_cards_positions = latest_hand_cards
            if latest_hand_cards:
                self._latest_non_empty_hand_ts = now
            self._last_hand_scan_ts = now
            
            t_hand = time.time()
            if t_hand - t_start > 0.3:
                 self.logger.debug("Hand recognition took %.4fs", t_hand - t_start)

        hand_cards = self._latest_hand_cards_positions

        landlord_bottom_cards: List[Dict] = []
        # Debug trace for bottom card skipping
        # self.logger.debug("Bottom Scan Check: calling=%s post=%s interval=%.2f last=%.2f", calling_ui, post_game_ui, self.bottom_scan_interval, (now - self._last_bottom_scan_ts))

        allow_bottom_scan = (
            (not post_game_ui)
            and (self.bottom_scan_during_calling or (not calling_ui))
            and (not bool(getattr(self, "_bottom_cards_locked", False)))
        )
        if allow_bottom_scan:
            bottom_scan_interval = self._current_bottom_scan_interval(calling_ui=calling_ui)
            if (
                not self._latest_landlord_bottom_cards_positions
                or (now - self._last_bottom_scan_ts) >= bottom_scan_interval
            ):
                self._latest_landlord_bottom_cards_positions = self.recognize_landlord_bottom_cards(screenshot)
                self._last_bottom_scan_ts = now
            landlord_bottom_cards = self._latest_landlord_bottom_cards_positions
        else:
            if post_game_ui:
                self._latest_landlord_bottom_cards_positions = []
                self._bottom_candidate_memory = []
                self._bottom_cards_locked = False
                self._bottom_lock_candidate_sig = tuple()
                self._bottom_lock_candidate_hits = 0
            landlord_bottom_cards = self._latest_landlord_bottom_cards_positions

        # Keep scanning rival played regions during non-my-turn windows too.
        # Otherwise two-rival transitions can be missed before my next decision.
        run_played_scan = (not calling_ui) and (not post_game_ui) and (
            (now - self._last_played_scan_ts) >= self.played_scan_interval
        )
        if is_my_turn and "play" in buttons and not ({"pass", "yaobuqi"} & set(buttons)):
            run_played_scan = False
        played_cards = {}
        if run_played_scan:
            t_p0 = time.time()
            played_cards = self.recognize_played_cards(screenshot)
            self._last_played_scan_ts = now
            t_p1 = time.time()
            if t_p1 - t_p0 > 0.3:
                 self.logger.info("Played cards recognition took %.4fs", t_p1 - t_p0)


        if (not self._latest_landlord_badges) or (now - self._last_badge_scan_ts) >= self.badge_scan_interval:
            detected_badges = self.recognize_landlord_badges(screenshot)
            if detected_badges:
                self._latest_landlord_badges = detected_badges
                self._latest_landlord_badges_ts = now
            else:
                sticky_seconds = max(0.0, float(getattr(self, "landlord_badge_sticky_seconds", 0.0)))
                keep_sticky = (
                    bool(self._latest_landlord_badges)
                    and sticky_seconds > 0.0
                    and (now - float(getattr(self, "_latest_landlord_badges_ts", 0.0))) <= sticky_seconds
                )
                if not keep_sticky:
                    self._latest_landlord_badges = {}
            self._last_badge_scan_ts = now
        self._maybe_lock_bottom_cards()
        landlord_badges = self._latest_landlord_badges

        if (now - self._last_pass_banner_scan_ts) >= self.pass_banner_scan_interval:
            self._latest_system_pass_banner = self.recognize_system_pass_banner(screenshot)
            self._last_pass_banner_scan_ts = now
        system_pass_banner = self._latest_system_pass_banner

        return {
            "hand_cards": [c["value"] for c in hand_cards],
            "hand_cards_positions": hand_cards,
            "played_cards": played_cards,
            "played_cards_regions": self._latest_played_region_cards,
            "landlord_bottom_cards": [c["value"] for c in landlord_bottom_cards],
            "landlord_bottom_cards_positions": landlord_bottom_cards,
            "landlord_badges": sorted(landlord_badges.keys()),
            "landlord_badge_positions": landlord_badges,
            "system_pass_banner_players": sorted(system_pass_banner.keys()),
            "system_pass_banner_positions": system_pass_banner,
            "buttons": buttons,
            "button_positions": button_positions,
            "turn_indicator": "my_turn" if is_my_turn else "waiting",
            "raw_recognition_no_validation": False,
            "screenshot": screenshot,
        }
