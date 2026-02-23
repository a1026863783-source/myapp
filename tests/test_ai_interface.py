"""Unit tests for AI backend interface."""

import unittest
from unittest.mock import Mock, patch

import requests

from core.ai_interface import AIInterface


class AIInterfaceTests(unittest.TestCase):
    @patch("core.ai_interface.requests.post")
    def test_decide_success(self, mock_post: Mock) -> None:
        response = Mock()
        response.status_code = 200
        response.json.return_value = {"action": "pass"}
        mock_post.return_value = response

        ai = AIInterface("http://localhost:5000/decide", timeout=3)
        out = ai.decide({"my_hand": ["3"]})

        self.assertEqual(out, {"action": "pass"})
        mock_post.assert_called_once()

    def test_validate_play_with_duplicate_cards(self) -> None:
        ai = AIInterface("http://localhost:5000/decide")
        state = {"my_hand": ["5", "5", "6"]}

        valid = ai._validate_decision({"action": "play", "cards": ["5", "5"]}, state)
        self.assertEqual(valid["action"], "play")

        with self.assertRaises(ValueError):
            ai._validate_decision({"action": "play", "cards": ["5", "5", "5"]}, state)

    def test_validate_call_bid_level_range(self) -> None:
        ai = AIInterface("http://localhost:5000/decide")
        state = {"my_hand": []}

        out = ai._validate_decision({"action": "call", "value": True, "bid_level": 3}, state)
        self.assertEqual(out["bid_level"], 3)

        with self.assertRaises(ValueError):
            ai._validate_decision({"action": "call", "value": True, "bid_level": 4}, state)

    @patch("core.ai_interface.requests.post")
    def test_decide_non_retryable_status_raises_runtime(self, mock_post: Mock) -> None:
        response = Mock()
        response.status_code = 400
        response.json.return_value = {"error": "bad request"}
        mock_post.return_value = response

        ai = AIInterface("http://localhost:5000/decide", timeout=3, max_retries=3)

        with self.assertRaises(RuntimeError):
            ai.decide({"my_hand": []})

        # Non-retryable status should fail fast.
        mock_post.assert_called_once()

    @patch("core.ai_interface.time.sleep")
    @patch("core.ai_interface.requests.post")
    def test_retry_on_timeout_then_success(self, mock_post: Mock, _mock_sleep: Mock) -> None:
        ok = Mock()
        ok.status_code = 200
        ok.json.return_value = {"action": "pass"}

        mock_post.side_effect = [requests.Timeout(), ok]

        ai = AIInterface(
            "http://localhost:5000/decide",
            timeout=1,
            max_retries=2,
            backoff_initial=0.0,
            backoff_max=0.0,
        )

        out = ai.decide({"my_hand": []})

        self.assertEqual(out, {"action": "pass"})
        self.assertEqual(mock_post.call_count, 2)

    @patch("core.ai_interface.time.sleep")
    @patch("core.ai_interface.requests.post")
    def test_retry_on_retryable_status_then_success(self, mock_post: Mock, _mock_sleep: Mock) -> None:
        err = Mock()
        err.status_code = 503
        err.json.return_value = {"error": "unavailable"}

        ok = Mock()
        ok.status_code = 200
        ok.json.return_value = {"action": "pass"}

        mock_post.side_effect = [err, ok]

        ai = AIInterface(
            "http://localhost:5000/decide",
            timeout=1,
            max_retries=1,
            backoff_initial=0.0,
            backoff_max=0.0,
        )

        out = ai.decide({"my_hand": []})

        self.assertEqual(out, {"action": "pass"})
        self.assertEqual(mock_post.call_count, 2)

    @patch("core.ai_interface.time.sleep")
    @patch("core.ai_interface.requests.post")
    def test_retry_exhausted_raises(self, mock_post: Mock, _mock_sleep: Mock) -> None:
        mock_post.side_effect = requests.Timeout()

        ai = AIInterface(
            "http://localhost:5000/decide",
            timeout=1,
            max_retries=1,
            backoff_initial=0.0,
            backoff_max=0.0,
        )

        with self.assertRaises(RuntimeError):
            ai.decide({"my_hand": []})

        self.assertEqual(mock_post.call_count, 2)


if __name__ == "__main__":
    unittest.main()
