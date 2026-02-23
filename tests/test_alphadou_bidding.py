"""Unit tests for AlphaDou bidding adapter."""

from __future__ import annotations

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from backend.alphadou_bidding import AlphaDouBidAdapter, score_to_bid_level


class AlphaDouBiddingTests(unittest.TestCase):
    def test_score_to_bid_level_matches_alphadou_thresholds(self) -> None:
        self.assertEqual(score_to_bid_level(-1.0), 0)
        self.assertEqual(score_to_bid_level(-0.1), 0)
        self.assertEqual(score_to_bid_level(-0.09), 1)
        self.assertEqual(score_to_bid_level(0.0), 1)
        self.assertEqual(score_to_bid_level(0.01), 2)
        self.assertEqual(score_to_bid_level(0.1), 2)
        self.assertEqual(score_to_bid_level(0.11), 3)

    def test_predict_should_call_uses_min_level_env(self) -> None:
        adapter = AlphaDouBidAdapter(Path("/tmp/not_used.pkl"))
        adapter.predict_bid_level = Mock(return_value=2)

        with patch.dict(os.environ, {"PERFECTDOU_ALPHADOU_CALL_MIN_LEVEL": "2"}):
            self.assertTrue(adapter.predict_should_call([3, 3, 3]))

        with patch.dict(os.environ, {"PERFECTDOU_ALPHADOU_CALL_MIN_LEVEL": "3"}):
            self.assertFalse(adapter.predict_should_call([3, 3, 3]))

    def test_predict_bid_level_returns_none_when_model_unavailable(self) -> None:
        adapter = AlphaDouBidAdapter(Path("/tmp/missing_alphadou_bid_weights.pkl"))
        self.assertIsNone(adapter.predict_bid_level([3, 4, 5, 6]))

    def test_predict_bid_level_can_be_disabled_by_env(self) -> None:
        adapter = AlphaDouBidAdapter(Path("/tmp/does_not_matter.pkl"))

        with patch.dict(os.environ, {"PERFECTDOU_DISABLE_ALPHADOU_BID": "1"}):
            self.assertIsNone(adapter.predict_bid_level([3, 4, 5, 6]))


if __name__ == "__main__":
    unittest.main()
