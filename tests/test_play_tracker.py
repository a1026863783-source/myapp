"""Unit tests for played-card delta tracking."""

import unittest

from core.play_tracker import PlayedCardsTracker


class PlayedCardsTrackerTests(unittest.TestCase):
    def test_first_update_bootstraps_without_event(self) -> None:
        tracker = PlayedCardsTracker()
        event = tracker.update({"left": ["3"], "right": [], "me": []})
        self.assertIsNone(event)

    def test_no_change_no_event(self) -> None:
        tracker = PlayedCardsTracker()
        tracker.update({"left": ["3"], "right": [], "me": []})
        event = tracker.update({"left": ["3"], "right": [], "me": []})
        self.assertIsNone(event)

    def test_changed_non_empty_region_emits_event(self) -> None:
        tracker = PlayedCardsTracker()
        tracker.update({"left": [], "right": [], "me": []})
        event = tracker.update({"left": ["7", "7"], "right": [], "me": []})
        self.assertEqual(event, {"player": "left", "cards": ["7", "7"]})

    def test_clear_only_change_is_ignored(self) -> None:
        tracker = PlayedCardsTracker()
        tracker.update({"left": ["8"], "right": [], "me": []})
        event = tracker.update({"left": [], "right": [], "me": []})
        self.assertIsNone(event)

    def test_multiple_changes_prefers_more_cards(self) -> None:
        tracker = PlayedCardsTracker()
        tracker.update({"left": [], "right": [], "me": []})
        event = tracker.update({"left": ["9"], "right": ["K", "K"], "me": []})
        self.assertEqual(event, {"player": "right", "cards": ["K", "K"]})


if __name__ == "__main__":
    unittest.main()
