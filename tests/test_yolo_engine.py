"""Unit tests for YOLO engine region filtering."""

from __future__ import annotations

import unittest

import numpy as np

from core.yolo_engine import YOLOEngine


class YOLOEngineRegionFilterTests(unittest.TestCase):
    def _make_engine(self, detections):
        engine = object.__new__(YOLOEngine)
        engine.is_trained = True
        engine.model = object()
        engine.conf_threshold = 0.35
        engine._detect_full_image = lambda _img_cv: [dict(d) for d in detections]
        return engine

    def test_top_cards_accepts_overlap_when_center_is_outside(self) -> None:
        engine = self._make_engine(
            [
                {
                    "value": "A",
                    "position": (160, 190),  # center below ROI
                    "confidence": 0.82,
                    "bbox": (130, 130, 70, 80),  # overlaps ROI top strip
                }
            ]
        )
        img_cv = np.zeros((360, 640, 3), dtype=np.uint8)
        cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(120, 100, 210, 150),
            min_confidence=0.0,
            region_name="top_cards",
        )
        self.assertEqual([c["value"] for c in cards], ["A"])

    def test_non_top_cards_still_require_center_inside(self) -> None:
        engine = self._make_engine(
            [
                {
                    "value": "A",
                    "position": (160, 190),  # center below ROI
                    "confidence": 0.82,
                    "bbox": (130, 130, 70, 80),  # overlaps ROI top strip
                }
            ]
        )
        img_cv = np.zeros((360, 640, 3), dtype=np.uint8)
        cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(120, 100, 210, 150),
            min_confidence=0.0,
            region_name="played_left",
        )
        self.assertEqual(cards, [])

    def test_region_filter_honors_min_confidence(self) -> None:
        engine = self._make_engine(
            [
                {
                    "value": "8",
                    "position": (150, 120),
                    "confidence": 0.52,
                    "bbox": (134, 104, 32, 32),
                }
            ]
        )
        img_cv = np.zeros((360, 640, 3), dtype=np.uint8)
        cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(120, 100, 210, 150),
            min_confidence=0.64,
            region_name="played_left",
        )
        self.assertEqual(cards, [])

    def test_joker_color_split_promotes_red_to_big_joker(self) -> None:
        engine = self._make_engine(
            [
                {
                    "value": "小王",
                    "position": (150, 120),
                    "confidence": 0.88,
                    "bbox": (140, 110, 24, 24),
                }
            ]
        )
        img_cv = np.zeros((260, 420, 3), dtype=np.uint8)
        img_cv[110:134, 140:164] = (20, 20, 220)  # BGR, red-dominant
        cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(120, 100, 210, 150),
            min_confidence=0.0,
            region_name="played_left",
        )
        self.assertEqual([c["value"] for c in cards], ["大王"])

    def test_joker_color_split_keeps_dark_as_small_joker(self) -> None:
        engine = self._make_engine(
            [
                {
                    "value": "大王",
                    "position": (150, 120),
                    "confidence": 0.88,
                    "bbox": (140, 110, 24, 24),
                }
            ]
        )
        img_cv = np.zeros((260, 420, 3), dtype=np.uint8)
        img_cv[110:134, 140:164] = (30, 30, 30)  # dark/low-saturation
        cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(120, 100, 210, 150),
            min_confidence=0.0,
            region_name="played_left",
        )
        self.assertEqual([c["value"] for c in cards], ["小王"])


if __name__ == "__main__":
    unittest.main()
