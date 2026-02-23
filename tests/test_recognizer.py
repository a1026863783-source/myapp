"""Unit tests for recognizer template pipeline."""

import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image

from core.recognizer import Recognizer


class DummyWindowManager:
    def __init__(self, screenshot: Image.Image):
        self._screenshot = screenshot

    def capture_window(self) -> Image.Image:
        return self._screenshot

    @staticmethod
    def get_window_scale() -> float:
        return 1.0


class DummyKNNEngine:
    def __init__(self, detections):
        self._detections = [dict(item) for item in detections]
        self.calls = []

    def classify_region(self, _img_cv, bbox, min_confidence=0.0, region_name=""):
        self.calls.append(
            {"bbox": bbox, "min_confidence": float(min_confidence), "region_name": str(region_name)}
        )
        out = []
        for item in self._detections:
            if float(item.get("confidence", 0.0)) >= float(min_confidence):
                out.append(dict(item))
        return out


class DummyPlayedTracker:
    def __init__(self):
        self.last_region_cards = None

    def update(self, region_cards):
        self.last_region_cards = region_cards
        return {}


def _make_template(height: int, width: int) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (20, 50, 80)
    cv2.line(img, (0, 0), (width - 1, height - 1), (230, 230, 230), 1)
    cv2.circle(img, (width // 2, height // 2), max(min(width, height) // 4, 1), (180, 50, 220), -1)
    return img


class RecognizerTests(unittest.TestCase):
    def test_cnn_engine_initializes_when_configured(self) -> None:
        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        config = {
            "recognition": {
                "anchor_template": "templates/anchors/game_logo.png",
                "card_engine": "cnn",
                "cnn_model_path": "cnn_model.pth",
                "use_anchor_calibration": False,
            }
        }
        wm = DummyWindowManager(screenshot)

        dummy_engine = type("DummyCNN", (), {"is_trained": True})()
        with patch("core.recognizer.CNNEngine", return_value=dummy_engine):
            rec = Recognizer(wm, config)

        self.assertIs(rec._knn_engine, dummy_engine)
        self.assertEqual(rec.card_engine, "cnn")

    def test_cnn_engine_fallbacks_to_template_when_unavailable(self) -> None:
        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        config = {
            "recognition": {
                "anchor_template": "templates/anchors/game_logo.png",
                "card_engine": "cnn",
                "cnn_model_path": "cnn_model.pth",
                "use_anchor_calibration": False,
            }
        }
        wm = DummyWindowManager(screenshot)

        dummy_engine = type("DummyCNN", (), {"is_trained": False})()
        with patch("core.recognizer.CNNEngine", return_value=dummy_engine):
            rec = Recognizer(wm, config)

        self.assertIsNone(rec._knn_engine)
        self.assertEqual(rec.card_engine, "template")

    def test_get_current_state_raw_mode_skips_validation_cache(self) -> None:
        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        config = {
            "recognition": {
                "anchor_template": "templates/anchors/game_logo.png",
                "disable_recognition_validation": True,
                "use_anchor_calibration": False,
            }
        }
        wm = DummyWindowManager(screenshot)
        rec = Recognizer(wm, config)

        rec.calibrate = lambda _s: True
        rec._latest_hand_cards_positions = [
            {"value": "K", "position": (40, 60), "confidence": 0.9, "bbox": (36, 48, 8, 14)}
        ]
        rec.recognize_buttons_with_positions = lambda _s: {
            "play": {"position": (100, 90), "confidence": 0.95}
        }
        rec.recognize_hand_cards = lambda _s, threshold=None: []
        rec.recognize_landlord_bottom_cards = lambda _s: [
            {"value": "A", "position": (70, 30), "confidence": 0.8, "bbox": (66, 22, 8, 14)}
        ]
        rec._recognize_played_regions_snapshot = lambda _s: {"left": ["3"], "right": [], "me": []}
        rec.recognize_landlord_badges = lambda _s: {}
        rec.recognize_system_pass_banner = lambda _s: {}

        state = rec.get_current_state()
        self.assertTrue(bool(state.get("raw_recognition_no_validation")))
        self.assertEqual(state.get("hand_cards"), [])
        self.assertEqual(state.get("landlord_bottom_cards"), ["A"])
        self.assertEqual(state.get("played_cards_regions", {}).get("left"), ["3"])

    def test_recognize_cards_buttons_and_locations(self) -> None:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                Path("templates/cards").mkdir(parents=True, exist_ok=True)
                Path("templates/buttons").mkdir(parents=True, exist_ok=True)
                Path("templates/anchors").mkdir(parents=True, exist_ok=True)

                card_tpl = _make_template(16, 12)
                btn_tpl = _make_template(14, 28)

                cv2.imwrite("templates/cards/3.png", card_tpl)
                cv2.imwrite("templates/buttons/btn_play.png", btn_tpl)

                canvas = np.zeros((180, 300, 3), dtype=np.uint8)

                # Place one hand card inside my_cards region.
                canvas[132:148, 100:112] = card_tpl
                # Place play button inside buttons region.
                canvas[150:164, 160:188] = btn_tpl

                screenshot = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

                config = {
                    "recognition": {
                        "anchor_template": "templates/anchors/game_logo.png",
                        "card_template_mode": "rank_only",
                        "match_threshold": 0.95,
                        "button_match_threshold": 0.95,
                        "played_card_match_threshold": 0.95,
                        "card_distance_threshold": 12,
                        "played_card_distance_threshold": 12,
                        "expected_start_hand_count": 17,
                        "enable_played_card_tracking": True,
                    }
                }

                wm = DummyWindowManager(screenshot)
                rec = Recognizer(wm, config)
                rec.current_scale = 1.0

                hand = rec.recognize_hand_cards(screenshot)
                self.assertTrue(any(c["value"] == "3" for c in hand))

                btns = rec.recognize_buttons_with_positions(screenshot)
                self.assertIn("play", btns)

                play_loc = rec.locate_button(screenshot, "play")
                self.assertIsNotNone(play_loc)
                self.assertGreaterEqual(play_loc["confidence"], 0.95)

                state = rec.get_current_state()
                self.assertIn("play", state["buttons"])
                self.assertIn("button_positions", state)
                self.assertIn("play", state["button_positions"])
            finally:
                os.chdir(cwd)

    def test_choose_joker_over_j_when_confidence_close(self) -> None:
        rec = object.__new__(Recognizer)
        rec.joker_prefer_margin = 0.03
        rec.joker_color_weight = 0.15
        rec._joker_color_similarity = (
            lambda detection, _img_cv: 1.0 if detection["value"] == "小王" else 0.0
        )

        candidates = [
            {"value": "J", "confidence": 0.90, "bbox": (10, 10, 20, 20), "position": (20, 20)},
            {"value": "小王", "confidence": 0.87, "bbox": (10, 10, 20, 20), "position": (20, 20)},
            {"value": "大王", "confidence": 0.86, "bbox": (10, 10, 20, 20), "position": (20, 20)},
        ]

        chosen = rec._choose_joker_or_j_candidate(
            candidates,
            img_cv=np.zeros((40, 40, 3), dtype=np.uint8),
        )
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["value"], "小王")

    def test_cap_joker_count_keeps_only_best_per_rank(self) -> None:
        rec = object.__new__(Recognizer)
        cards = [
            {"value": "小王", "confidence": 0.80, "position": (10, 20), "bbox": (4, 10, 12, 20)},
            {"value": "小王", "confidence": 0.92, "position": (50, 20), "bbox": (44, 10, 12, 20)},
            {"value": "大王", "confidence": 0.86, "position": (80, 20), "bbox": (74, 10, 12, 20)},
            {"value": "大王", "confidence": 0.84, "position": (110, 20), "bbox": (104, 10, 12, 20)},
            {"value": "A", "confidence": 0.95, "position": (140, 20), "bbox": (134, 10, 12, 20)},
        ]

        capped = rec._cap_joker_count(cards)
        values = [c["value"] for c in capped]
        self.assertEqual(values.count("小王"), 1)
        self.assertEqual(values.count("大王"), 1)
        self.assertIn("A", values)
        kept_small = [c for c in capped if c["value"] == "小王"][0]
        kept_big = [c for c in capped if c["value"] == "大王"][0]
        self.assertAlmostEqual(float(kept_small["confidence"]), 0.92, places=6)
        self.assertAlmostEqual(float(kept_big["confidence"]), 0.86, places=6)

    def test_remove_duplicates_my_cards_keeps_nearby_different_ranks(self) -> None:
        rec = object.__new__(Recognizer)
        rec.my_card_duplicate_distance_threshold = 4
        rec.my_card_duplicate_iou_threshold = 0.82

        cards = [
            {"value": "9", "confidence": 0.92, "position": (100, 100), "bbox": (92, 80, 20, 30)},
            {"value": "8", "confidence": 0.89, "position": (106, 100), "bbox": (98, 80, 20, 30)},
        ]

        deduped = rec._remove_duplicates(cards, distance_threshold=15, region_name="my_cards")
        self.assertEqual(len(deduped), 2)

    def test_remove_duplicates_my_cards_drops_same_rank_high_iou(self) -> None:
        rec = object.__new__(Recognizer)
        rec.my_card_duplicate_distance_threshold = 4
        rec.my_card_duplicate_iou_threshold = 0.82

        cards = [
            {"value": "9", "confidence": 0.92, "position": (100, 100), "bbox": (92, 80, 20, 30)},
            {"value": "9", "confidence": 0.88, "position": (101, 100), "bbox": (93, 80, 20, 30)},
        ]

        deduped = rec._remove_duplicates(cards, distance_threshold=15, region_name="my_cards")
        self.assertEqual(len(deduped), 1)

    def test_resolve_overlapping_double_buttons(self) -> None:
        rec = object.__new__(Recognizer)
        rec.logger = logging.getLogger("test.recognizer.button_conflict")
        rec.button_overlap_iou_threshold = 0.30
        rec.button_conflict_margin = 0.02

        matches = {
            "double": {
                "value": "double",
                "position": (100, 100),
                "confidence": 0.89,
                "bbox": (80, 90, 40, 20),
            },
            "super_double": {
                "value": "super_double",
                "position": (105, 100),
                "confidence": 0.84,
                "bbox": (70, 90, 70, 20),
            },
        }
        resolved = rec._resolve_overlapping_button_conflicts(matches)
        self.assertIn("double", resolved)
        self.assertNotIn("super_double", resolved)

    def test_locate_button_rejects_conflicted_double_match(self) -> None:
        rec = object.__new__(Recognizer)
        rec.logger = logging.getLogger("test.recognizer.locate_conflict")
        rec.button_templates = {
            "double": np.zeros((10, 20, 3), dtype=np.uint8),
            "super_double": np.zeros((10, 40, 3), dtype=np.uint8),
        }
        rec.button_match_threshold = 0.8
        rec.button_overlap_iou_threshold = 0.30
        rec.button_conflict_margin = 0.02
        rec.button_search_mode = "region"

        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)

        def fake_find_best(
            _img_cv=None,
            region_name=None,
            template=None,
            template_name=None,
            threshold=None,
            namespace=None,
            **_kwargs,
        ):
            _ = (region_name, template, threshold, namespace)
            if template_name == "double":
                return {
                    "value": "double",
                    "position": (100, 100),
                    "confidence": 0.86,
                    "bbox": (80, 90, 40, 20),
                }
            if template_name == "super_double":
                return {
                    "value": "super_double",
                    "position": (105, 100),
                    "confidence": 0.92,
                    "bbox": (70, 90, 70, 20),
                }
            return None

        rec._find_best_template_in_region = fake_find_best

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        self.assertIsNone(rec.locate_button(screenshot, "double"))

    def test_button_specific_region_is_prioritized(self) -> None:
        rec = object.__new__(Recognizer)
        rec.button_search_mode = "region"
        rec.button_region_name_map = {"play": "button_play"}
        rec.button_region_strict = False
        regions = rec._resolve_button_search_regions_for_button("play", base_regions=["buttons"])
        self.assertEqual(regions[0], "button_play")
        self.assertIn("buttons", regions)

    def test_button_specific_region_strict_disables_global_fallback(self) -> None:
        rec = object.__new__(Recognizer)
        rec.button_search_mode = "region"
        rec.button_region_name_map = {"start_game": "button_start_game"}
        rec.button_region_strict = True
        regions = rec._resolve_button_search_regions_for_button("start_game", base_regions=["buttons"])
        self.assertEqual(regions, ["button_start_game"])

    def test_button_region_first_falls_back_to_full_window(self) -> None:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                Path("templates/cards").mkdir(parents=True, exist_ok=True)
                Path("templates/buttons").mkdir(parents=True, exist_ok=True)
                Path("templates/anchors").mkdir(parents=True, exist_ok=True)

                btn_tpl = _make_template(14, 28)
                cv2.imwrite("templates/buttons/btn_play.png", btn_tpl)

                canvas = np.zeros((200, 320, 3), dtype=np.uint8)
                # Put button near top, outside default buttons region.
                canvas[40:54, 150:178] = btn_tpl
                screenshot = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

                config = {
                    "recognition": {
                        "anchor_template": "templates/anchors/game_logo.png",
                        "button_match_threshold": 0.95,
                        "button_search_mode": "region_first",
                    }
                }
                rec = Recognizer(DummyWindowManager(screenshot), config)
                rec.current_scale = 1.0

                match = rec.locate_button(screenshot, "play")
                self.assertIsNotNone(match)
                self.assertEqual(match.get("search_region"), "full_window")
            finally:
                os.chdir(cwd)

    def test_load_top_cards_templates_from_labeled_dir_and_synthesize_small_joker(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            d_dir = Path(temp_dir) / "D"
            q_dir = Path(temp_dir) / "Q"
            d_dir.mkdir(parents=True, exist_ok=True)
            q_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d_dir / "sample.png"), _make_template(20, 14))
            cv2.imwrite(str(q_dir / "sample.png"), _make_template(20, 14))

            rec = object.__new__(Recognizer)
            rec.logger = logging.getLogger("test.recognizer.top_cards_templates")
            rec.enable_top_cards_template_bank = True
            rec.top_cards_template_dir = temp_dir

            templates = rec._load_top_cards_templates()
            self.assertIn("大王", templates)
            self.assertIn("小王", templates)
            self.assertIn("Q", templates)
            self.assertEqual(templates["大王"].shape, templates["小王"].shape)

    def test_resolve_top_cards_template_bank_prefers_dedicated_bank(self) -> None:
        rec = object.__new__(Recognizer)
        rec.top_cards_templates = {"A": np.zeros((8, 8, 3), dtype=np.uint8)}
        rec.card_templates = {"K": np.zeros((8, 8, 3), dtype=np.uint8)}
        self.assertIs(rec._resolve_top_cards_template_bank(), rec.top_cards_templates)

    def test_recognize_landlord_badges_prefers_template_region_hits(self) -> None:
        rec = object.__new__(Recognizer)
        rec.logger = logging.getLogger("test.recognizer.landlord_badge_template")
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.landlord_badge_template = np.zeros((10, 10, 3), dtype=np.uint8)
        rec.landlord_badge_match_threshold = 0.58
        rec.card_engine = "yolo"
        rec._find_best_template_in_region = lambda **_kwargs: None
        rec._get_scaled_region = (
            lambda region_name, _w, _h, region_margin_norm=0.0: {
                "landlord_badge_left": (0, 30, 60, 90),
                "landlord_badge_right": (160, 30, 220, 90),
                "landlord_badge_me": (70, 85, 150, 120),
            }[str(region_name)]
        )

        def fake_detect_template(**kwargs):
            region_name = str(kwargs.get("region_name", ""))
            if region_name == "landlord_badge_right":
                return {"position": (188, 58), "confidence": 0.73}
            return None

        rec._detect_template_in_named_region = fake_detect_template

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        out = rec.recognize_landlord_badges(screenshot)
        self.assertEqual(list(out.keys()), ["right"])
        self.assertAlmostEqual(float(out["right"]["confidence"]), 0.73, places=6)

    def test_recognize_landlord_badges_template_global_fallback_maps_nearest_region(self) -> None:
        rec = object.__new__(Recognizer)
        rec.logger = logging.getLogger("test.recognizer.landlord_badge_global")
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.landlord_badge_template = np.zeros((10, 10, 3), dtype=np.uint8)
        rec.landlord_badge_match_threshold = 0.58
        rec.card_engine = "yolo"
        rec._detect_template_in_named_region = lambda **_kwargs: None
        rec._get_scaled_region = (
            lambda region_name, _w, _h, region_margin_norm=0.0: {
                "landlord_badge_left": (0, 30, 60, 90),
                "landlord_badge_right": (160, 30, 220, 90),
                "landlord_badge_me": (70, 85, 150, 120),
            }[str(region_name)]
        )

        def fake_find_best(**kwargs):
            if str(kwargs.get("region_name", "")) == "full_window":
                return {"position": (182, 56), "confidence": 0.66}
            return None

        rec._find_best_template_in_region = fake_find_best

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        out = rec.recognize_landlord_badges(screenshot)
        self.assertEqual(list(out.keys()), ["right"])
        self.assertAlmostEqual(float(out["right"]["confidence"]), 0.66, places=6)

    def test_played_region_uses_multi_scale_card_matching(self) -> None:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                Path("templates/cards").mkdir(parents=True, exist_ok=True)
                Path("templates/buttons").mkdir(parents=True, exist_ok=True)
                Path("templates/anchors").mkdir(parents=True, exist_ok=True)

                card_tpl = _make_template(24, 16)
                cv2.imwrite("templates/cards/7.png", card_tpl)

                canvas = np.zeros((200, 320, 3), dtype=np.uint8)
                scaled = cv2.resize(card_tpl, (12, 19))
                # Place one scaled card in played_me region.
                canvas[115:134, 146:158] = scaled

                screenshot = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
                config = {
                    "recognition": {
                        "anchor_template": "templates/anchors/game_logo.png",
                        "card_template_mode": "rank_only",
                        "match_threshold": 0.82,
                        "played_card_match_threshold": 0.82,
                        "card_distance_threshold": 12,
                        "played_card_distance_threshold": 12,
                        "played_card_scale_min": 0.8,
                        "played_card_scale_max": 0.8,
                        "played_card_scale_step": 0.1,
                        "enable_played_card_tracking": False,
                    }
                }

                rec = Recognizer(DummyWindowManager(screenshot), config)
                rec.current_scale = 1.0

                img_cv = rec._to_cv(screenshot)
                cards = rec._recognize_cards_in_region(
                    img_cv,
                    region_name="played_me",
                    threshold=0.82,
                    distance_threshold=12,
                )
                self.assertTrue(any(c["value"] == "7" for c in cards))
            finally:
                os.chdir(cwd)

    def test_top_cards_template_fallback_prefers_dedicated_top_cards_templates(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "K", "position": (30, 20), "confidence": 0.22, "bbox": (24, 12, 10, 14)},
            ]
        )
        rec.knn_regions = {"top_cards"}
        rec.card_templates = {"K": np.ones((12, 8, 3), dtype=np.uint8)}
        rec.top_cards_templates = {"K": np.zeros((12, 8, 3), dtype=np.uint8)}
        rec.region_origin = "top_left"
        rec.base_regions = {"top_cards": (0.0, 0.0, 1.0, 1.0)}
        rec.top_cards_hybrid_fallback = True
        rec.top_cards_hybrid_min_cards = 3
        rec.top_cards_hybrid_low_confidence_trigger = 0.0
        rec.top_cards_template_fallback_threshold = 0.22
        rec.top_cards_template_fallback_margin = 0.08
        rec.logger = logging.getLogger("test.recognizer.top_cards_tpl_bank_priority")

        seen = {}

        def fake_match_templates(
            _img_cv,
            region_name,
            templates,
            threshold,
            distance_threshold,
            namespace,
            region_margin_norm=0.0,
            force_full_scale=False,
        ):
            _ = (
                region_name,
                threshold,
                distance_threshold,
                namespace,
                region_margin_norm,
                force_full_scale,
            )
            seen["templates"] = templates
            return []

        rec._match_templates_in_region = fake_match_templates

        _ = rec._recognize_cards_in_region(
            img_cv=np.zeros((60, 120, 3), dtype=np.uint8),
            region_name="top_cards",
            threshold=0.14,
            distance_threshold=12,
            region_margin_norm=0.03,
        )

        self.assertIs(seen.get("templates"), rec.top_cards_templates)

    def test_bottom_region_uses_separate_rank_and_joker_scales(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_rank_scale_candidates = [0.46, 0.49, 0.52]
        rec.bottom_joker_scale_candidates = [0.27, 0.31, 0.35]
        rec.played_rank_scale_candidates = [0.8]
        rec.played_joker_scale_candidates = [0.6]

        self.assertEqual(
            rec._region_scale_candidates("top_cards", "card", "10"),
            [0.46, 0.49, 0.52],
        )
        self.assertEqual(
            rec._region_scale_candidates("top_cards", "card", "小王"),
            [0.27, 0.31, 0.35],
        )

    def test_recognize_cards_in_region_with_margin(self) -> None:
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            os.chdir(temp_dir)
            try:
                Path("templates/cards").mkdir(parents=True, exist_ok=True)
                Path("templates/buttons").mkdir(parents=True, exist_ok=True)
                Path("templates/anchors").mkdir(parents=True, exist_ok=True)

                card_tpl = _make_template(24, 16)
                cv2.imwrite("templates/cards/7.png", card_tpl)

                canvas = np.zeros((200, 320, 3), dtype=np.uint8)
                # Slightly above default played_me box, but within +0.06 margin.
                canvas[102:121, 146:158] = cv2.resize(card_tpl, (12, 19))
                screenshot = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))

                config = {
                    "recognition": {
                        "anchor_template": "templates/anchors/game_logo.png",
                        "card_template_mode": "rank_only",
                        "played_card_match_threshold": 0.82,
                        "played_card_scale_min": 0.8,
                        "played_card_scale_max": 0.8,
                        "played_card_scale_step": 0.1,
                    }
                }
                rec = Recognizer(DummyWindowManager(screenshot), config)
                rec.current_scale = 1.0
                img_cv = rec._to_cv(screenshot)

                no_margin = rec._recognize_cards_in_region(
                    img_cv,
                    region_name="played_me",
                    threshold=0.82,
                    distance_threshold=12,
                    region_margin_norm=0.0,
                )
                with_margin = rec._recognize_cards_in_region(
                    img_cv,
                    region_name="played_me",
                    threshold=0.82,
                    distance_threshold=12,
                    region_margin_norm=0.06,
                )
                self.assertFalse(any(c["value"] == "7" for c in no_margin))
                self.assertTrue(any(c["value"] == "7" for c in with_margin))
            finally:
                os.chdir(cwd)

    def test_get_scaled_region_bottom_left_origin(self) -> None:
        rec = object.__new__(Recognizer)
        rec.region_origin = "bottom_left"
        rec.base_regions = {"sample": (0.10, 0.20, 0.30, 0.40)}
        self.assertEqual(rec._get_scaled_region("sample", 1000, 500), (100, 300, 300, 400))

    def test_get_scaled_region_top_left_origin(self) -> None:
        rec = object.__new__(Recognizer)
        rec.region_origin = "top_left"
        rec.base_regions = {"sample": (0.10, 0.20, 0.30, 0.40)}
        self.assertEqual(rec._get_scaled_region("sample", 1000, 500), (100, 100, 300, 200))

    def test_current_bottom_scan_interval_prefers_incomplete_interval_until_full_set(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_scan_interval = 1.2
        rec.bottom_scan_interval_incomplete = 0.12
        rec.bottom_scan_interval_calling = 0.05
        rec._latest_landlord_bottom_cards_positions = []
        self.assertAlmostEqual(rec._current_bottom_scan_interval(), 0.12, places=6)

        rec._latest_landlord_bottom_cards_positions = [
            {"value": "Q", "position": (1, 1), "confidence": 0.8},
            {"value": "8", "position": (2, 1), "confidence": 0.8},
        ]
        self.assertAlmostEqual(rec._current_bottom_scan_interval(), 0.12, places=6)

        rec._latest_landlord_bottom_cards_positions = [
            {"value": "Q", "position": (1, 1), "confidence": 0.8},
            {"value": "8", "position": (2, 1), "confidence": 0.8},
            {"value": "6", "position": (3, 1), "confidence": 0.8},
        ]
        self.assertAlmostEqual(rec._current_bottom_scan_interval(), 1.2, places=6)
        self.assertAlmostEqual(rec._current_bottom_scan_interval(calling_ui=True), 0.05, places=6)

    def test_maybe_lock_bottom_cards_requires_badge_and_full_set(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_lock_after_badge = True
        rec._bottom_cards_locked = False
        rec._latest_landlord_bottom_cards_positions = [
            {"value": "Q", "position": (1, 1), "confidence": 0.8},
            {"value": "8", "position": (2, 1), "confidence": 0.8},
            {"value": "6", "position": (3, 1), "confidence": 0.8},
        ]
        rec._latest_landlord_badges = {}
        rec.logger = logging.getLogger("test.recognizer.bottom_lock")

        rec._maybe_lock_bottom_cards()
        self.assertFalse(rec._bottom_cards_locked)

        rec._latest_landlord_badges = {"left": {"confidence": 0.7, "position": (10, 10)}}
        rec._maybe_lock_bottom_cards()
        self.assertTrue(rec._bottom_cards_locked)

    def test_maybe_lock_bottom_cards_respects_min_consistent_frames(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_lock_after_badge = True
        rec.bottom_lock_min_consistent_frames = 2
        rec._bottom_cards_locked = False
        rec._bottom_lock_candidate_sig = tuple()
        rec._bottom_lock_candidate_hits = 0
        rec._latest_landlord_bottom_cards_positions = [
            {"value": "Q", "position": (1, 1), "confidence": 0.8},
            {"value": "8", "position": (2, 1), "confidence": 0.8},
            {"value": "6", "position": (3, 1), "confidence": 0.8},
        ]
        rec._latest_landlord_badges = {"right": {"confidence": 0.7, "position": (10, 10)}}
        rec.logger = logging.getLogger("test.recognizer.bottom_lock_consistency")

        rec._maybe_lock_bottom_cards()
        self.assertFalse(rec._bottom_cards_locked)
        self.assertEqual(rec._bottom_lock_candidate_hits, 1)

        rec._maybe_lock_bottom_cards()
        self.assertTrue(rec._bottom_cards_locked)
        self.assertEqual(rec._bottom_lock_candidate_hits, 2)

    def test_knn_region_applies_threshold_and_keeps_distinct_hand_slots(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "A", "position": (30, 40), "confidence": 0.94, "bbox": (20, 30, 10, 12)},
                {"value": "A", "position": (36, 42), "confidence": 0.88, "bbox": (26, 31, 10, 12)},
                {"value": "K", "position": (90, 40), "confidence": 0.62, "bbox": (82, 30, 10, 12)},
            ]
        )
        rec.knn_regions = {"my_cards"}
        rec.card_templates = {}
        rec.region_origin = "top_left"
        rec.base_regions = {"my_cards": (0.0, 0.0, 1.0, 1.0)}

        cards = rec._recognize_cards_in_region(
            img_cv=np.zeros((120, 200, 3), dtype=np.uint8),
            region_name="my_cards",
            threshold=0.70,
            distance_threshold=12,
        )
        self.assertEqual(len(cards), 2)
        self.assertEqual([c["value"] for c in cards], ["A", "A"])
        self.assertEqual(rec._knn_engine.calls[0]["bbox"], (0, 0, 200, 120))
        self.assertAlmostEqual(rec._knn_engine.calls[0]["min_confidence"], 0.70, places=6)

    def test_knn_my_cards_raise_margin_expands_bbox_upward(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "A", "position": (30, 40), "confidence": 0.92, "bbox": (20, 30, 10, 12)},
            ]
        )
        rec.knn_regions = {"my_cards"}
        rec.card_templates = {}
        rec.region_origin = "top_left"
        rec.base_regions = {"my_cards": (0.0, 0.40, 1.0, 0.80)}
        rec.knn_my_cards_raise_margin = 0.10

        _ = rec._recognize_cards_in_region(
            img_cv=np.zeros((100, 200, 3), dtype=np.uint8),
            region_name="my_cards",
            threshold=0.70,
            distance_threshold=12,
        )
        self.assertEqual(rec._knn_engine.calls[0]["bbox"], (0, 30, 200, 80))

    def test_knn_region_caps_duplicate_jokers(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "小王", "position": (24, 36), "confidence": 0.91, "bbox": (18, 28, 12, 18)},
                {"value": "小王", "position": (72, 36), "confidence": 0.87, "bbox": (66, 28, 12, 18)},
                {"value": "大王", "position": (110, 36), "confidence": 0.92, "bbox": (104, 28, 12, 18)},
                {"value": "A", "position": (148, 36), "confidence": 0.90, "bbox": (142, 28, 12, 18)},
            ]
        )
        rec.knn_regions = {"my_cards"}
        rec.card_templates = {}
        rec.region_origin = "top_left"
        rec.base_regions = {"my_cards": (0.0, 0.0, 1.0, 1.0)}

        cards = rec._recognize_cards_in_region(
            img_cv=np.zeros((120, 200, 3), dtype=np.uint8),
            region_name="my_cards",
            threshold=0.70,
            distance_threshold=12,
        )
        values = [c["value"] for c in cards]
        self.assertEqual(values.count("小王"), 1)
        self.assertEqual(values.count("大王"), 1)
        self.assertIn("A", values)

    def test_top_cards_prefers_dedicated_cnn_engine(self) -> None:
        rec = object.__new__(Recognizer)
        primary = DummyKNNEngine(
            [{"value": "Q", "position": (24, 36), "confidence": 0.91, "bbox": (18, 28, 12, 18)}]
        )
        dedicated = DummyKNNEngine(
            [{"value": "A", "position": (64, 36), "confidence": 0.93, "bbox": (58, 28, 12, 18)}]
        )
        rec._knn_engine = primary
        rec._top_cards_cnn_engine = dedicated
        rec.knn_regions = {"my_cards", "top_cards"}
        rec.card_templates = {}
        rec.region_origin = "top_left"
        rec.base_regions = {"top_cards": (0.0, 0.0, 1.0, 1.0)}
        rec.top_cards_hybrid_fallback = False

        cards = rec._recognize_cards_in_region(
            img_cv=np.zeros((80, 160, 3), dtype=np.uint8),
            region_name="top_cards",
            threshold=0.7,
            distance_threshold=12,
        )
        self.assertEqual([c["value"] for c in cards], ["A"])
        self.assertEqual(len(primary.calls), 0)
        self.assertEqual(len(dedicated.calls), 1)

    def test_recognize_hand_cards_subset_uses_knn_without_templates(self) -> None:
        rec = object.__new__(Recognizer)
        rec.logger = logging.getLogger("test.recognizer.knn_subset")
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "A", "position": (20, 40), "confidence": 0.93, "bbox": (16, 34, 8, 12)},
                {"value": "Q", "position": (40, 40), "confidence": 0.91, "bbox": (36, 34, 8, 12)},
                {"value": "K", "position": (60, 40), "confidence": 0.89, "bbox": (56, 34, 8, 12)},
            ]
        )
        rec.knn_regions = {"my_cards"}
        rec.card_templates = {}
        rec.match_threshold = 0.70
        rec.card_distance_threshold = 12
        rec.region_origin = "top_left"
        rec.base_regions = {"my_cards": (0.0, 0.0, 1.0, 1.0)}
        rec._to_cv = lambda _image: np.zeros((80, 160, 3), dtype=np.uint8)

        screenshot = Image.fromarray(np.zeros((80, 160, 3), dtype=np.uint8))
        subset = rec.recognize_hand_cards_subset(screenshot, ["A", "K"])
        self.assertEqual([c["value"] for c in subset], ["A", "K"])

    def test_recognize_played_cards_allows_knn_without_templates(self) -> None:
        rec = object.__new__(Recognizer)
        rec.enable_played_card_tracking = True
        rec.card_templates = {}
        rec._knn_engine = object()
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.played_card_match_threshold = 0.7
        rec.played_card_distance_threshold = 12
        rec.played_region_margin = 0.0
        rec.enable_played_me_scan = False
        rec.enable_played_region_motion_gate = False
        rec._latest_played_region_cards = {"left": [], "right": [], "me": []}
        rec._latest_landlord_bottom_cards_positions = []
        rec._played_tracker = DummyPlayedTracker()
        rec.logger = logging.getLogger("test.recognizer.knn_played")

        def fake_recognize(_img_cv, region_name, _threshold, _distance_threshold, **_kwargs):
            if region_name == "played_left":
                return [{"value": "7"}]
            if region_name == "played_right":
                return [{"value": "8"}]
            return []

        rec._recognize_cards_in_region = fake_recognize

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        event = rec.recognize_played_cards(screenshot)
        self.assertEqual(event, {})
        self.assertEqual(rec._played_tracker.last_region_cards["left"], ["7"])
        self.assertEqual(rec._played_tracker.last_region_cards["right"], ["8"])

    def test_recognize_bottom_cards_allows_knn_without_templates(self) -> None:
        rec = object.__new__(Recognizer)
        rec.enable_landlord_bottom_tracking = True
        rec.card_templates = {}
        rec._knn_engine = object()
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.bottom_card_match_threshold = 0.7
        rec.bottom_card_distance_threshold = 10
        rec.bottom_card_region_margin = 0.0
        rec.bottom_card_relaxed_threshold = 0.6
        rec.bottom_card_relaxed_margin = 0.05
        rec.logger = logging.getLogger("test.recognizer.knn_bottom")
        rec._recognize_cards_in_region = lambda *_args, **_kwargs: [
            {"value": "3", "position": (10, 20), "confidence": 0.82},
            {"value": "4", "position": (30, 20), "confidence": 0.91},
            {"value": "5", "position": (50, 20), "confidence": 0.88},
            {"value": "6", "position": (70, 20), "confidence": 0.65},
        ]

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        cards = rec.recognize_landlord_bottom_cards(screenshot)
        self.assertEqual([c["value"] for c in cards], ["3", "4", "5"])

    def test_recognize_bottom_cards_uses_relaxed_rescan_on_incomplete(self) -> None:
        rec = object.__new__(Recognizer)
        rec.enable_landlord_bottom_tracking = True
        rec.card_templates = {}
        rec._knn_engine = object()
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.bottom_card_match_threshold = 0.48
        rec.bottom_card_relaxed_threshold = 0.42
        rec.bottom_card_distance_threshold = 9
        rec.bottom_card_region_margin = 0.02
        rec.bottom_card_relaxed_margin = 0.05
        rec.logger = logging.getLogger("test.recognizer.knn_bottom_single_pass")
        rec._bottom_candidate_memory = []
        rec.top_cards_force_dedicated_cnn = False

        calls = []

        def fake_recognize(
            _img_cv,
            region_name,
            threshold,
            distance_threshold,
            region_margin_norm=0.0,
            force_full_scale=False,
        ):
            _ = region_name
            calls.append(
                {
                    "threshold": float(threshold),
                    "distance_threshold": int(distance_threshold),
                    "margin": float(region_margin_norm),
                    "force_full_scale": bool(force_full_scale),
                }
            )
            return [{"value": "3", "position": (10, 20), "confidence": 0.80}]

        rec._recognize_cards_in_region = fake_recognize

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        cards = rec.recognize_landlord_bottom_cards(screenshot)
        self.assertEqual([c["value"] for c in cards], ["3"])
        self.assertEqual(len(calls), 2)
        self.assertFalse(bool(calls[0]["force_full_scale"]))
        self.assertAlmostEqual(float(calls[0]["threshold"]), 0.48, places=6)
        self.assertAlmostEqual(float(calls[0]["margin"]), 0.02, places=6)
        self.assertAlmostEqual(float(calls[1]["threshold"]), 0.42, places=6)
        self.assertAlmostEqual(float(calls[1]["margin"]), 0.10, places=6)

    def test_recognize_bottom_cards_works_with_dedicated_cnn_only(self) -> None:
        rec = object.__new__(Recognizer)
        rec.enable_landlord_bottom_tracking = True
        rec.card_templates = {}
        rec._knn_engine = None
        rec._top_cards_cnn_engine = DummyKNNEngine(
            [
                {"value": "7", "position": (20, 20), "confidence": 0.82, "bbox": (14, 12, 12, 16)},
                {"value": "9", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "A", "position": (72, 20), "confidence": 0.86, "bbox": (66, 12, 12, 16)},
            ]
        )
        rec.knn_regions = {"top_cards"}
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.bottom_card_match_threshold = 0.7
        rec.bottom_card_distance_threshold = 10
        rec.bottom_card_region_margin = 0.0
        rec.logger = logging.getLogger("test.recognizer.bottom_dedicated_only")
        rec.region_origin = "top_left"
        rec.base_regions = {"top_cards": (0.0, 0.0, 1.0, 1.0)}
        rec.top_cards_hybrid_fallback = False

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        cards = rec.recognize_landlord_bottom_cards(screenshot)
        self.assertEqual([c["value"] for c in cards], ["7", "9", "A"])

    def test_recognize_bottom_cards_reuses_cached_full_set_after_table_play(self) -> None:
        rec = object.__new__(Recognizer)
        rec.enable_landlord_bottom_tracking = True
        rec.logger = logging.getLogger("test.recognizer.bottom_cache_after_play")
        rec._has_bottom_card_recognizer = lambda: True
        rec._latest_landlord_bottom_cards_positions = [
            {"value": "9", "position": (20, 20), "confidence": 0.82, "bbox": (14, 12, 12, 16)},
            {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
            {"value": "K", "position": (72, 20), "confidence": 0.86, "bbox": (66, 12, 12, 16)},
        ]
        rec._latest_played_region_cards = {"left": ["6"], "right": [], "me": []}
        rec._to_cv = lambda _image: (_ for _ in ()).throw(AssertionError("should not scan"))

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        cards = rec.recognize_landlord_bottom_cards(screenshot)
        self.assertEqual([c["value"] for c in cards], ["9", "A", "K"])

    def test_refine_bottom_cards_six_nine_with_templates_replaces_confusable_slot(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_card_distance_threshold = 10
        rec.logger = logging.getLogger("test.recognizer.bottom_6_9_refine")
        rec._remove_duplicates = lambda cards, distance_threshold=10: list(cards)
        rec._cap_joker_count = lambda cards: list(cards)
        rec._match_templates_in_region = lambda **_kwargs: [
            {"value": "9", "position": (20, 20), "confidence": 0.88, "bbox": (14, 12, 12, 16)},
            {"value": "A", "position": (46, 20), "confidence": 0.90, "bbox": (40, 12, 12, 16)},
            {"value": "K", "position": (72, 20), "confidence": 0.89, "bbox": (66, 12, 12, 16)},
        ]

        refined = rec._refine_bottom_cards_six_nine_with_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=[
                {"value": "6", "position": (20, 20), "confidence": 0.72, "bbox": (14, 12, 12, 16)},
                {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
            ],
            templates={
                "6": np.zeros((12, 8, 3), dtype=np.uint8),
                "9": np.zeros((12, 8, 3), dtype=np.uint8),
            },
            threshold=0.56,
            region_margin_norm=0.08,
        )
        self.assertEqual([c["value"] for c in refined], ["9", "A", "K"])

    def test_refine_bottom_cards_six_nine_with_templates_ignores_non_confusable_changes(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_card_distance_threshold = 10
        rec.logger = logging.getLogger("test.recognizer.bottom_6_9_guard")
        rec._remove_duplicates = lambda cards, distance_threshold=10: list(cards)
        rec._cap_joker_count = lambda cards: list(cards)
        rec._match_templates_in_region = lambda **_kwargs: [
            {"value": "8", "position": (20, 20), "confidence": 0.91, "bbox": (14, 12, 12, 16)},
            {"value": "A", "position": (46, 20), "confidence": 0.90, "bbox": (40, 12, 12, 16)},
            {"value": "K", "position": (72, 20), "confidence": 0.89, "bbox": (66, 12, 12, 16)},
        ]
        original = [
            {"value": "6", "position": (20, 20), "confidence": 0.77, "bbox": (14, 12, 12, 16)},
            {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
            {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
        ]

        refined = rec._refine_bottom_cards_six_nine_with_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=original,
            templates={
                "6": np.zeros((12, 8, 3), dtype=np.uint8),
                "9": np.zeros((12, 8, 3), dtype=np.uint8),
            },
            threshold=0.56,
            region_margin_norm=0.08,
        )
        self.assertEqual([c["value"] for c in refined], ["6", "A", "K"])

    def test_refine_bottom_cards_confusable_with_templates_replaces_eight_three_slot(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_card_distance_threshold = 10
        rec.logger = logging.getLogger("test.recognizer.bottom_8_3_refine")
        rec._remove_duplicates = lambda cards, distance_threshold=10: list(cards)
        rec._cap_joker_count = lambda cards: list(cards)
        rec._match_templates_in_region = lambda **_kwargs: [
            {"value": "3", "position": (20, 20), "confidence": 0.86, "bbox": (14, 12, 12, 16)},
            {"value": "A", "position": (46, 20), "confidence": 0.88, "bbox": (40, 12, 12, 16)},
            {"value": "K", "position": (72, 20), "confidence": 0.87, "bbox": (66, 12, 12, 16)},
        ]

        refined = rec._refine_bottom_cards_six_nine_with_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=[
                {"value": "8", "position": (20, 20), "confidence": 0.74, "bbox": (14, 12, 12, 16)},
                {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
            ],
            templates={
                "3": np.zeros((12, 8, 3), dtype=np.uint8),
                "8": np.zeros((12, 8, 3), dtype=np.uint8),
            },
            threshold=0.56,
            region_margin_norm=0.08,
        )
        self.assertEqual([c["value"] for c in refined], ["3", "A", "K"])

    def test_refine_bottom_cards_confusable_with_templates_replaces_nine_q_slot(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_card_distance_threshold = 10
        rec.logger = logging.getLogger("test.recognizer.bottom_9_q_refine")
        rec._remove_duplicates = lambda cards, distance_threshold=10: list(cards)
        rec._cap_joker_count = lambda cards: list(cards)
        rec._match_templates_in_region = lambda **_kwargs: [
            {"value": "9", "position": (20, 20), "confidence": 0.87, "bbox": (14, 12, 12, 16)},
            {"value": "A", "position": (46, 20), "confidence": 0.89, "bbox": (40, 12, 12, 16)},
            {"value": "K", "position": (72, 20), "confidence": 0.88, "bbox": (66, 12, 12, 16)},
        ]

        refined = rec._refine_bottom_cards_six_nine_with_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=[
                {"value": "Q", "position": (20, 20), "confidence": 0.73, "bbox": (14, 12, 12, 16)},
                {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
            ],
            templates={
                "9": np.zeros((12, 8, 3), dtype=np.uint8),
                "Q": np.zeros((12, 8, 3), dtype=np.uint8),
            },
            threshold=0.56,
            region_margin_norm=0.08,
        )
        self.assertEqual([c["value"] for c in refined], ["9", "A", "K"])

    def test_refine_bottom_cards_nine_q_slot_templates_switches_q_to_nine(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_nine_q_shape_refine = True
        rec.bottom_nine_q_shape_min_score = 0.30
        rec.bottom_nine_q_shape_margin = 0.03
        rec.logger = logging.getLogger("test.recognizer.bottom_9_q_slot_refine")
        rec._extract_top_cards_slot_patch = lambda **_kwargs: np.zeros((34, 32, 3), dtype=np.uint8)
        rec._decide_bottom_nine_q_from_slot_patch = lambda _patch: ("9", 0.74, 0.58)

        refined = rec._refine_bottom_cards_nine_q_with_slot_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=[
                {"value": "Q", "position": (20, 20), "confidence": 0.70, "bbox": (14, 12, 12, 16)},
                {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
            ],
            region_margin_norm=0.08,
            inner_padding=None,
        )
        self.assertEqual([c["value"] for c in refined], ["9", "A", "K"])

    def test_refine_bottom_cards_nine_q_slot_templates_respects_margin(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_nine_q_shape_refine = True
        rec.bottom_nine_q_shape_min_score = 0.30
        rec.bottom_nine_q_shape_margin = 0.03
        rec.logger = logging.getLogger("test.recognizer.bottom_9_q_slot_margin")
        rec._extract_top_cards_slot_patch = lambda **_kwargs: np.zeros((34, 32, 3), dtype=np.uint8)
        rec._decide_bottom_nine_q_from_slot_patch = lambda _patch: ("9", 0.64, 0.62)

        refined = rec._refine_bottom_cards_nine_q_with_slot_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=[
                {"value": "Q", "position": (20, 20), "confidence": 0.70, "bbox": (14, 12, 12, 16)},
                {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
            ],
            region_margin_norm=0.08,
            inner_padding=None,
        )
        self.assertEqual([c["value"] for c in refined], ["Q", "A", "K"])

    def test_refine_bottom_cards_joker_with_rank_templates_corrects_j_to_small_joker(self) -> None:
        rec = object.__new__(Recognizer)
        rec.bottom_card_distance_threshold = 10
        rec.logger = logging.getLogger("test.recognizer.bottom_joker_j_refine")
        rec._remove_duplicates = lambda cards, distance_threshold=10: list(cards)
        rec._cap_joker_count = lambda cards: list(cards)
        rec._rank_only_top_cards_templates = lambda templates: {
            k: v for k, v in templates.items() if k not in {"小王", "大王"}
        }
        calls = {"n": 0}

        def fake_match(**_kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return [
                    {"value": "小王", "position": (20, 20), "confidence": 0.83, "bbox": (14, 12, 12, 16)},
                    {"value": "A", "position": (46, 20), "confidence": 0.90, "bbox": (40, 12, 12, 16)},
                    {"value": "K", "position": (72, 20), "confidence": 0.89, "bbox": (66, 12, 12, 16)},
                ]
            return []

        rec._match_templates_in_region = fake_match

        refined = rec._refine_bottom_cards_joker_with_rank_templates(
            img_cv=np.zeros((120, 220, 3), dtype=np.uint8),
            cards=[
                {"value": "J", "position": (20, 20), "confidence": 0.68, "bbox": (14, 12, 12, 16)},
                {"value": "A", "position": (46, 20), "confidence": 0.84, "bbox": (40, 12, 12, 16)},
                {"value": "K", "position": (72, 20), "confidence": 0.83, "bbox": (66, 12, 12, 16)},
            ],
            templates={
                "J": np.zeros((12, 8, 3), dtype=np.uint8),
                "A": np.zeros((12, 8, 3), dtype=np.uint8),
                "K": np.zeros((12, 8, 3), dtype=np.uint8),
                "小王": np.zeros((12, 8, 3), dtype=np.uint8),
            },
            threshold=0.56,
            region_margin_norm=0.08,
        )
        self.assertEqual([c["value"] for c in refined], ["小王", "A", "K"])

    def test_recognize_hand_cards_uses_my_card_distance_threshold(self) -> None:
        rec = object.__new__(Recognizer)
        rec.logger = logging.getLogger("test.recognizer.my_card_distance_threshold")
        rec._has_card_recognizer = lambda: True
        rec._to_cv = lambda _image: np.zeros((120, 220, 3), dtype=np.uint8)
        rec.match_threshold = 0.7
        rec.card_distance_threshold = 15
        rec.my_card_distance_threshold = 9
        rec.enable_hand_low_count_probe = False
        rec.hand_low_count_probe_threshold = 6
        rec._latest_hand_cards_positions = []
        rec.adaptive_scale_probe_relax = 0.05
        rec.expected_start_hand_count = 17

        calls = []

        def fake_recognize(
            _img_cv,
            region_name,
            threshold,
            distance_threshold,
            **_kwargs,
        ):
            calls.append(
                {
                    "region_name": str(region_name),
                    "threshold": float(threshold),
                    "distance_threshold": int(distance_threshold),
                }
            )
            return [
                {"value": "9", "position": (30, 80), "confidence": 0.82, "bbox": (24, 70, 12, 18)},
                {"value": "9", "position": (41, 80), "confidence": 0.79, "bbox": (35, 70, 12, 18)},
            ]

        rec._recognize_cards_in_region = fake_recognize

        screenshot = Image.fromarray(np.zeros((120, 220, 3), dtype=np.uint8))
        cards = rec.recognize_hand_cards(screenshot)
        self.assertEqual(len(cards), 2)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["region_name"], "my_cards")
        self.assertEqual(calls[0]["distance_threshold"], 9)

    def test_top_cards_knn_incomplete_uses_template_fallback(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "K", "position": (30, 20), "confidence": 0.22, "bbox": (24, 12, 10, 14)},
            ]
        )
        rec.knn_regions = {"top_cards"}
        rec.card_templates = {"K": np.zeros((12, 8, 3), dtype=np.uint8)}
        rec.region_origin = "top_left"
        rec.base_regions = {"top_cards": (0.0, 0.0, 1.0, 1.0)}
        rec.top_cards_hybrid_fallback = True
        rec.top_cards_hybrid_min_cards = 3
        rec.top_cards_template_fallback_threshold = 0.14
        rec.top_cards_template_fallback_margin = 0.08
        rec.logger = logging.getLogger("test.recognizer.top_cards_hybrid")

        template_calls = []

        def fake_match_templates(
            _img_cv,
            region_name,
            templates,
            threshold,
            distance_threshold,
            namespace,
            region_margin_norm=0.0,
            force_full_scale=False,
        ):
            _ = templates
            template_calls.append(
                {
                    "region_name": str(region_name),
                    "threshold": float(threshold),
                    "distance_threshold": int(distance_threshold),
                    "namespace": str(namespace),
                    "margin": float(region_margin_norm),
                    "force_full_scale": bool(force_full_scale),
                }
            )
            return [
                {"value": "K", "position": (30, 20), "confidence": 0.21, "bbox": (24, 12, 10, 14)},
                {"value": "A", "position": (56, 20), "confidence": 0.34, "bbox": (50, 12, 10, 14)},
                {"value": "8", "position": (82, 20), "confidence": 0.31, "bbox": (76, 12, 10, 14)},
            ]

        rec._match_templates_in_region = fake_match_templates

        cards = rec._recognize_cards_in_region(
            img_cv=np.zeros((60, 120, 3), dtype=np.uint8),
            region_name="top_cards",
            threshold=0.14,
            distance_threshold=12,
            region_margin_norm=0.03,
        )

        self.assertEqual([c["value"] for c in cards], ["K", "A", "8"])
        self.assertEqual(len(template_calls), 1)
        self.assertEqual(template_calls[0]["region_name"], "top_cards")
        self.assertEqual(template_calls[0]["namespace"], "card")
        self.assertTrue(template_calls[0]["force_full_scale"])
        self.assertAlmostEqual(template_calls[0]["threshold"], 0.14, places=6)
        self.assertAlmostEqual(template_calls[0]["margin"], 0.08, places=6)

    def test_top_cards_template_fallback_threshold_not_clamped_by_knn(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "K", "position": (30, 20), "confidence": 0.22, "bbox": (24, 12, 10, 14)},
            ]
        )
        rec.knn_regions = {"top_cards"}
        rec.card_templates = {"K": np.zeros((12, 8, 3), dtype=np.uint8)}
        rec.region_origin = "top_left"
        rec.base_regions = {"top_cards": (0.0, 0.0, 1.0, 1.0)}
        rec.top_cards_hybrid_fallback = True
        rec.top_cards_hybrid_min_cards = 3
        rec.top_cards_hybrid_low_confidence_trigger = 0.0
        rec.top_cards_template_fallback_threshold = 0.26
        rec.top_cards_template_fallback_margin = 0.08
        rec.logger = logging.getLogger("test.recognizer.top_cards_threshold_decouple")

        template_calls = []

        def fake_match_templates(
            _img_cv,
            region_name,
            templates,
            threshold,
            distance_threshold,
            namespace,
            region_margin_norm=0.0,
            force_full_scale=False,
        ):
            _ = (templates, distance_threshold, namespace, region_margin_norm, force_full_scale)
            template_calls.append({"region_name": str(region_name), "threshold": float(threshold)})
            return []

        rec._match_templates_in_region = fake_match_templates

        _ = rec._recognize_cards_in_region(
            img_cv=np.zeros((60, 120, 3), dtype=np.uint8),
            region_name="top_cards",
            threshold=0.14,
            distance_threshold=12,
            region_margin_norm=0.03,
        )

        self.assertEqual(len(template_calls), 1)
        self.assertEqual(template_calls[0]["region_name"], "top_cards")
        self.assertAlmostEqual(template_calls[0]["threshold"], 0.26, places=6)

    def test_top_cards_low_confidence_full_count_prefers_template(self) -> None:
        rec = object.__new__(Recognizer)
        rec._knn_engine = DummyKNNEngine(
            [
                {"value": "3", "position": (28, 20), "confidence": 0.16, "bbox": (22, 12, 10, 14)},
                {"value": "7", "position": (54, 20), "confidence": 0.15, "bbox": (48, 12, 10, 14)},
                {"value": "9", "position": (80, 20), "confidence": 0.17, "bbox": (74, 12, 10, 14)},
            ]
        )
        rec.knn_regions = {"top_cards"}
        rec.card_templates = {"K": np.zeros((12, 8, 3), dtype=np.uint8)}
        rec.region_origin = "top_left"
        rec.base_regions = {"top_cards": (0.0, 0.0, 1.0, 1.0)}
        rec.top_cards_hybrid_fallback = True
        rec.top_cards_hybrid_min_cards = 3
        rec.top_cards_hybrid_low_confidence_trigger = 0.24
        rec.top_cards_template_fallback_threshold = 0.22
        rec.top_cards_template_fallback_margin = 0.08
        rec.logger = logging.getLogger("test.recognizer.top_cards_low_conf")

        def fake_match_templates(
            _img_cv,
            region_name,
            templates,
            threshold,
            distance_threshold,
            namespace,
            region_margin_norm=0.0,
            force_full_scale=False,
        ):
            _ = (
                region_name,
                templates,
                threshold,
                distance_threshold,
                namespace,
                region_margin_norm,
                force_full_scale,
            )
            return [
                {"value": "A", "position": (28, 20), "confidence": 0.15, "bbox": (22, 12, 10, 14)},
                {"value": "K", "position": (54, 20), "confidence": 0.15, "bbox": (48, 12, 10, 14)},
                {"value": "Q", "position": (80, 20), "confidence": 0.15, "bbox": (74, 12, 10, 14)},
            ]

        rec._match_templates_in_region = fake_match_templates

        cards = rec._recognize_cards_in_region(
            img_cv=np.zeros((60, 120, 3), dtype=np.uint8),
            region_name="top_cards",
            threshold=0.14,
            distance_threshold=12,
            region_margin_norm=0.03,
        )

        self.assertEqual([c["value"] for c in cards], ["A", "K", "Q"])


if __name__ == "__main__":
    unittest.main()
