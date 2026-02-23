"""Unit tests for KNN engine threshold behaviors."""

import unittest
from unittest.mock import patch

import numpy as np

from core.knn_engine import KNNEngine


class _DummyKNN:
    def __init__(self, distance: float, label: str = "A") -> None:
        self._distance = float(distance)
        self._label = str(label)
        self._fit_X = np.zeros((1, 4), dtype=np.float32)

    def predict(self, feature_vecs: np.ndarray) -> np.ndarray:
        return np.array([self._label] * int(feature_vecs.shape[0]), dtype=object)

    def kneighbors(self, feature_vecs: np.ndarray, n_neighbors: int = 1, return_distance: bool = True):
        _ = (n_neighbors, return_distance)
        rows = int(feature_vecs.shape[0])
        distances = np.full((rows, 1), self._distance, dtype=np.float32)
        indices = np.zeros((rows, 1), dtype=np.int32)
        return distances, indices


class KNNEngineTests(unittest.TestCase):
    @staticmethod
    def _make_engine(distance: float, label: str = "A") -> KNNEngine:
        engine = object.__new__(KNNEngine)
        engine.is_trained = True
        engine.knn = _DummyKNN(distance=distance, label=label)
        engine.strict_mode = True
        engine.min_confidence_floor = 0.62
        engine.max_distance_ratio = 0.64
        engine.min_margin_ratio = 0.0
        engine.min_fg_ratio = 0.008
        engine.max_fg_ratio = 0.93
        engine.joker_min_confidence = 0.80
        engine.top_cards_joker_saturation_threshold = 40.0
        engine._feature_dim = 4
        engine._max_distance = float(np.sqrt(4.0))
        engine._label_distance_caps = {}
        engine._train_labels = None
        engine._extract_features = lambda _region, region_name="": (
            [np.zeros((4,), dtype=np.float32)],
            [
                {
                    "rect": (1, 1, 6, 12),
                    "hsv": np.zeros((12, 6, 3), dtype=np.uint8),
                    "is_joker_shape": False,
                }
            ],
        )
        return engine

    def test_top_cards_threshold_has_no_hard_floor(self) -> None:
        engine = self._make_engine(distance=1.60)  # confidence ~= 0.20
        img_cv = np.zeros((80, 120, 3), dtype=np.uint8)

        cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(0, 0, 120, 80),
            min_confidence=0.14,
            region_name="top_cards",
        )

        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0]["value"], "A")
        self.assertGreater(cards[0]["confidence"], 0.14)
        self.assertLess(cards[0]["confidence"], 0.30)

    def test_top_cards_joker_uses_lower_saturation_threshold(self) -> None:
        engine = self._make_engine(distance=0.2, label="Joker")
        hsv_crop = np.zeros((12, 6, 3), dtype=np.uint8)
        hsv_crop[:, :, 1] = 45  # Between top_cards(40) and default(60)
        engine._extract_features = lambda _region, region_name="": (
            [np.zeros((4,), dtype=np.float32)],
            [
                {
                    "rect": (1, 1, 6, 12),
                    "hsv": hsv_crop,
                    "is_joker_shape": True,
                }
            ],
        )

        img_cv = np.zeros((80, 120, 3), dtype=np.uint8)
        top_cards = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(0, 0, 120, 80),
            min_confidence=0.14,
            region_name="top_cards",
        )
        played = engine.classify_region(
            img_cv=img_cv,
            region_bbox=(0, 0, 120, 80),
            min_confidence=0.14,
            region_name="played_left",
        )

        self.assertEqual(top_cards[0]["value"], "大王")
        self.assertEqual(played[0]["value"], "小王")

    def test_init_accepts_top_cards_stroke_dilate_config(self) -> None:
        with patch.object(KNNEngine, "_train", return_value=False):
            engine = KNNEngine(
                dataset_dir="/tmp/not_used",
                top_cards_stroke_dilate_kernel=3,
                top_cards_stroke_dilate_iterations=2,
            )

        self.assertEqual(engine.top_cards_stroke_dilate_kernel, 3)
        self.assertEqual(engine.top_cards_stroke_dilate_iterations, 2)


if __name__ == "__main__":
    unittest.main()
