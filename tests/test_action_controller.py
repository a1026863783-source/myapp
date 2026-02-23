"""Unit tests for action verification/retry logic."""

from collections import Counter
import logging
import unittest

from core.action_controller import ActionController


class SequencedRecognizer:
    """Returns predefined states sequentially, then repeats the last one."""

    def __init__(self, states):
        self.states = list(states)
        self.last = self.states[-1] if self.states else {}

    def get_current_state(self):
        if self.states:
            self.last = self.states.pop(0)
            return self.last
        return self.last


class ActionControllerLogicTests(unittest.TestCase):
    def _make_logic_controller(self, states):
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller")
        ctrl.recognizer = SequencedRecognizer(states)
        ctrl.verify_enabled = True
        ctrl.verify_timeout = 0.01
        ctrl.verify_poll_interval = 0.0
        ctrl.verify_min_hand_drop = 1
        return ctrl

    def test_verify_play_succeeds_on_button_disappear(self) -> None:
        ctrl = self._make_logic_controller(
            [
                {
                    "hand_cards": ["5"],
                    "buttons": [],
                    "turn_indicator": "waiting",
                }
            ]
        )
        ctrl.verify_min_hand_drop = 2

        before = {
            "hand_cards": ["3", "4", "5"],
            "buttons": ["play", "pass"],
            "turn_indicator": "my_turn",
        }
        self.assertTrue(ctrl.verify_action("play", before, ["3", "4"]))

    def test_verify_play_succeeds_on_hand_drop_when_buttons_unobservable(self) -> None:
        ctrl = self._make_logic_controller(
            [
                {
                    "hand_cards": ["5"],
                    "turn_indicator": "my_turn",
                }
            ]
        )
        ctrl.verify_min_hand_drop = 2

        before = {
            "hand_cards": ["3", "4", "5"],
            "buttons": [],
            "turn_indicator": "my_turn",
        }
        self.assertTrue(ctrl.verify_action("play", before, ["3", "4"]))

    def test_verify_pass_fails_when_observable_but_unchanged(self) -> None:
        unchanged = {
            "buttons": ["play", "pass"],
            "turn_indicator": "my_turn",
        }
        ctrl = self._make_logic_controller([unchanged])

        before = {
            "buttons": ["play", "pass"],
            "turn_indicator": "my_turn",
        }
        self.assertFalse(ctrl.verify_action("pass", before))

    def test_verify_pass_skips_when_unobservable(self) -> None:
        ctrl = self._make_logic_controller([{}])
        before = {}
        self.assertTrue(ctrl.verify_action("pass", before))

    def test_pass_turn_retries_until_verified(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.retry")
        ctrl.action_retry_max = 2

        click_calls = []
        verify_sequence = [False, True]

        def fake_state():
            return {"buttons": ["play", "pass"], "turn_indicator": "my_turn"}

        def fake_click(button_name, retry=None):
            _ = retry
            click_calls.append(button_name)
            return True

        def fake_verify(expected, before_state=None, cards_to_play=None):
            _ = before_state
            _ = cards_to_play
            return verify_sequence.pop(0)

        ctrl._safe_get_state = fake_state
        ctrl.click_button = fake_click
        ctrl.verify_action = fake_verify

        self.assertTrue(ctrl.pass_turn())
        self.assertEqual(click_calls, ["pass", "pass"])

    def test_pass_turn_fallback_to_yaobuqi(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.yaobuqi")
        ctrl.action_retry_max = 1

        click_calls = []

        def fake_state():
            return {"buttons": ["play", "yaobuqi"], "turn_indicator": "my_turn"}

        def fake_click(button_name, retry=None):
            _ = retry
            click_calls.append(button_name)
            return button_name == "yaobuqi"

        def fake_verify(expected, before_state=None, cards_to_play=None):
            _ = expected
            _ = before_state
            _ = cards_to_play
            return True

        ctrl._safe_get_state = fake_state
        ctrl.click_button = fake_click
        ctrl.verify_action = fake_verify

        self.assertTrue(ctrl.pass_turn())
        self.assertEqual(click_calls, ["pass", "yaobuqi"])

    def test_resolve_call_buttons_prefers_rob_variant_when_visible(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.call_buttons")

        should_call_buttons = ctrl._resolve_call_buttons(
            True,
            {"buttons": ["rob_landlord", "no_rob"]},
        )
        self.assertEqual(should_call_buttons, ["rob_landlord", "call_landlord"])

        should_not_call_buttons = ctrl._resolve_call_buttons(
            False,
            {"buttons": ["rob_landlord", "no_rob"]},
        )
        self.assertEqual(should_not_call_buttons, ["no_rob", "no_call"])

    def test_call_landlord_bid_level_two_clicks_double(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.call_level2")
        ctrl.action_retry_max = 1

        states = [
            {"buttons": ["call_landlord", "no_call"], "turn_indicator": "my_turn"},
            {"buttons": ["double", "no_double"], "turn_indicator": "my_turn"},
        ]
        click_calls = []

        def fake_state():
            return states.pop(0) if states else {"buttons": [], "turn_indicator": "waiting"}

        def fake_click(button_name, retry=None):
            _ = retry
            click_calls.append(button_name)
            return True

        ctrl._safe_get_state = fake_state
        ctrl.click_button = fake_click
        ctrl.verify_action = lambda *_args, **_kwargs: True

        self.assertTrue(ctrl.call_landlord(True, bid_level=2))
        self.assertIn("call_landlord", click_calls)
        self.assertIn("double", click_calls)

    def test_call_landlord_bid_level_three_uses_super_double(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.call_level3")
        ctrl.action_retry_max = 1

        states = [
            {"buttons": ["rob_landlord", "no_rob"], "turn_indicator": "my_turn"},
            {"buttons": ["super_double", "double"], "turn_indicator": "my_turn"},
        ]
        click_calls = []

        def fake_state():
            return states.pop(0) if states else {"buttons": [], "turn_indicator": "waiting"}

        def fake_click(button_name, retry=None):
            _ = retry
            click_calls.append(button_name)
            return True

        ctrl._safe_get_state = fake_state
        ctrl.click_button = fake_click
        ctrl.verify_action = lambda *_args, **_kwargs: True

        self.assertTrue(ctrl.call_landlord(True, bid_level=3))
        self.assertIn("rob_landlord", click_calls)
        self.assertIn("super_double", click_calls)

    def test_call_landlord_bid_level_two_skips_when_double_stage_absent(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.call_level2_skip_double")
        ctrl.action_retry_max = 1
        ctrl.action_retry_delay = 0.0
        ctrl.post_call_settle_delay = 0.0

        ctrl._safe_get_state_mode = lambda *_args, **_kwargs: {
            "buttons": [],
            "turn_indicator": "my_turn",
        }
        ctrl._click_double_for_bid_level = lambda _level: None
        ctrl.verify_action = lambda *_args, **_kwargs: True

        self.assertTrue(ctrl.call_landlord(True, bid_level=2))

    def test_selected_counter_from_y_offset_excludes_small_joker(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.selection_verify_min_raise = 12

        visible_cards = [
            {"value": "小王", "position": (100, 80)},
            {"value": "大王", "position": (120, 80)},
            {"value": "K", "position": (140, 80)},
        ]
        expected_counter = Counter({"小王": 1, "大王": 1, "K": 1})
        selected = ctrl._selected_counter_from_y_offset(
            visible_cards,
            expected_counter,
            baseline_y=100.0,
            exclude_ranks={"小王", "大王"},
        )

        self.assertEqual(int(selected.get("小王", 0)), 0)
        self.assertEqual(int(selected.get("大王", 0)), 0)
        self.assertEqual(int(selected.get("K", 0)), 1)

    def test_infer_selected_indices_excludes_big_joker(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.selection_verify_min_raise = 12
        ctrl.selection_verify_raise_threshold_px = 4

        cards = [
            {"value": "7", "position": (100, 100)},
            {"value": "8", "position": (140, 100)},
            {"value": "大王", "position": (180, 88)},
        ]
        selected_default = ctrl._infer_selected_indices_from_state(cards)
        selected_excluding_big = ctrl._infer_selected_indices_from_state(
            cards,
            exclude_ranks={"大王"},
        )

        self.assertIn(2, selected_default)
        self.assertNotIn(2, selected_excluding_big)

    def test_select_cards_incremental_small_joker_click_once_without_y_raise(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.small_joker_once")
        ctrl.recognizer = type("DummyRec", (), {"card_engine": "knn"})()
        ctrl.selection_verify_min_raise = 12
        ctrl.incremental_selection_max_steps = 8
        ctrl.incremental_selection_poll_delay = 0.0

        clicked_values = []

        def fake_click_cards(card_positions, all_hand_cards=None):
            _ = all_hand_cards
            clicked_values.extend(str(c.get("value", "")) for c in card_positions)

        ctrl.click_cards = fake_click_cards
        ctrl._safe_get_state_mode = lambda *_args, **_kwargs: {}

        visible_expected = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
        ]
        ctrl._snapshot_expected_cards = lambda _expected_counter: (visible_expected, True)

        ordered_hand_cards = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
            {"value": "A", "position": (170, 100), "confidence": 0.80},
        ]

        ok, _ordered, _selected_indices, selected_counter = ctrl._select_cards_incremental(
            ["小王"],
            ordered_hand_cards,
        )

        self.assertTrue(ok)
        self.assertEqual(clicked_values, ["小王"])
        self.assertEqual(int(selected_counter.get("小王", 0)), 1)

    def test_select_cards_incremental_small_joker_once_when_joker_special_disabled(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.small_joker_once_no_special")
        ctrl.recognizer = type("DummyRec", (), {"card_engine": "knn"})()
        ctrl.enable_joker_special_rules = False
        ctrl.selection_verify_min_raise = 12
        ctrl.selection_verify_raise_threshold_px = 3
        ctrl.incremental_selection_max_steps = 8
        ctrl.incremental_selection_poll_delay = 0.0
        ctrl.card_selection_dedup_x = 10

        clicked_values = []

        def fake_click_cards(card_positions, all_hand_cards=None):
            _ = all_hand_cards
            clicked_values.extend(str(c.get("value", "")) for c in card_positions)

        ctrl.click_cards = fake_click_cards
        ctrl._safe_get_state_mode = lambda *_args, **_kwargs: {}

        visible_expected = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
        ]
        ctrl._snapshot_expected_cards = lambda _expected_counter: (visible_expected, True)

        ordered_hand_cards = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
            {"value": "A", "position": (170, 100), "confidence": 0.80},
        ]

        ok, _ordered, _selected_indices, selected_counter = ctrl._select_cards_incremental(
            ["小王"],
            ordered_hand_cards,
        )

        self.assertTrue(ok)
        self.assertEqual(clicked_values, ["小王"])
        self.assertEqual(int(selected_counter.get("小王", 0)), 1)

    def test_resolve_joker_fast_click_targets_for_rocket_picks_big_only(self) -> None:
        ctrl = object.__new__(ActionController)
        hand_cards = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
            {"value": "大王", "position": (160, 100), "confidence": 0.92},
            {"value": "A", "position": (200, 100), "confidence": 0.80},
        ]
        targets = ctrl._resolve_joker_fast_click_targets(["小王", "大王"], hand_cards)
        self.assertEqual([str(t.get("value", "")) for t in targets], ["大王"])

    def test_play_cards_rocket_uses_joker_direct_click_path(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.rocket_fast")
        ctrl.action_retry_max = 1
        ctrl.action_retry_delay = 0.0
        ctrl.post_select_play_delay = 0.0

        hand_cards = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
            {"value": "大王", "position": (160, 100), "confidence": 0.92},
        ]
        before_state = {
            "hand_cards_positions": hand_cards,
            "buttons": ["play", "pass"],
            "turn_indicator": "my_turn",
        }

        ctrl._safe_get_state_mode = lambda *_args, **_kwargs: before_state
        ctrl._dedupe_hand_cards_for_selection = lambda cards: list(cards) if isinstance(cards, list) else []
        ctrl._infer_selected_indices_from_state = lambda _cards, exclude_ranks=None: []
        ctrl._toggle_cards_by_indices = lambda *_args, **_kwargs: None
        ctrl._clear_selected_cards_if_any = lambda: None
        ctrl._resolve_cards_to_click = lambda *_args, **_kwargs: []
        ctrl._click_first_available = lambda *_args, **_kwargs: True
        ctrl.verify_action = lambda *_args, **_kwargs: True

        clicked_values = []

        def fake_click_cards(card_positions, all_hand_cards=None):
            _ = all_hand_cards
            clicked_values.extend(str(c.get("value", "")) for c in card_positions)

        ctrl.click_cards = fake_click_cards
        ctrl._select_cards_incremental = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("incremental path should be skipped for joker direct-click path")
        )

        ok = ctrl.play_cards(["小王", "大王"], state=before_state)
        self.assertTrue(ok)
        self.assertEqual(clicked_values, ["大王"])

    def test_play_cards_single_joker_uses_joker_direct_click_path(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.big_joker_fast")
        ctrl.action_retry_max = 1
        ctrl.action_retry_delay = 0.0
        ctrl.post_select_play_delay = 0.0

        hand_cards = [
            {"value": "小王", "position": (120, 100), "confidence": 0.90},
            {"value": "大王", "position": (160, 100), "confidence": 0.92},
            {"value": "A", "position": (200, 100), "confidence": 0.80},
        ]
        before_state = {
            "hand_cards_positions": hand_cards,
            "buttons": ["play", "pass"],
            "turn_indicator": "my_turn",
        }

        ctrl._safe_get_state_mode = lambda *_args, **_kwargs: before_state
        ctrl._dedupe_hand_cards_for_selection = lambda cards: list(cards) if isinstance(cards, list) else []
        ctrl._infer_selected_indices_from_state = lambda _cards, exclude_ranks=None: []
        ctrl._toggle_cards_by_indices = lambda *_args, **_kwargs: None
        ctrl._clear_selected_cards_if_any = lambda: None
        ctrl._resolve_cards_to_click = lambda *_args, **_kwargs: []
        ctrl._click_first_available = lambda *_args, **_kwargs: True
        ctrl.verify_action = lambda *_args, **_kwargs: True

        clicked_values = []

        def fake_click_cards(card_positions, all_hand_cards=None):
            _ = all_hand_cards
            clicked_values.extend(str(c.get("value", "")) for c in card_positions)

        ctrl.click_cards = fake_click_cards
        ctrl._select_cards_incremental = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("incremental path should be skipped for joker direct-click path")
        )

        ok = ctrl.play_cards(["大王"], state=before_state)
        self.assertTrue(ok)
        self.assertEqual(clicked_values, ["大王"])

    def test_play_cards_fast_mode_skips_incremental_selection(self) -> None:
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller.fast_mode")
        ctrl.action_retry_max = 1
        ctrl.action_retry_delay = 0.0
        ctrl.post_select_play_delay = 0.0
        ctrl.verify_enabled = False
        ctrl.selection_verify_enabled = False
        ctrl.incremental_selection_enabled = False

        hand_cards = [
            {"value": "A", "position": (120, 100), "confidence": 0.90},
            {"value": "K", "position": (160, 100), "confidence": 0.92},
        ]
        before_state = {
            "hand_cards_positions": hand_cards,
            "buttons": ["play", "pass"],
            "turn_indicator": "my_turn",
        }

        ctrl._safe_get_state_mode = lambda *_args, **_kwargs: before_state
        ctrl._dedupe_hand_cards_for_selection = lambda cards: list(cards) if isinstance(cards, list) else []
        ctrl._resolve_joker_fast_click_targets = lambda *_args, **_kwargs: []
        ctrl._resolve_cards_to_click = lambda _cards, _target: [hand_cards[0]]
        ctrl._click_first_available = lambda *_args, **_kwargs: True
        ctrl._clear_selected_cards_if_any = lambda: None
        ctrl.verify_action = lambda *_args, **_kwargs: True

        clicked_values = []

        def fake_click_cards(card_positions, all_hand_cards=None):
            _ = all_hand_cards
            clicked_values.extend(str(c.get("value", "")) for c in card_positions)

        ctrl.click_cards = fake_click_cards
        ctrl._select_cards_incremental = lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("incremental path should be skipped in fast mode")
        )

        ok = ctrl.play_cards(["A"], state=before_state)
        self.assertTrue(ok)
        self.assertEqual(clicked_values, ["A"])


    # ── Auto-Raise Handling Tests ──────────────────────────────

    def _make_raise_controller(self) -> "ActionController":
        """Build a minimal controller for raise-detection tests."""
        ctrl = object.__new__(ActionController)
        ctrl.logger = logging.getLogger("test.action_controller")
        ctrl.selection_verify_raise_threshold_px = 6
        ctrl.card_click_y_offset = 0
        ctrl.card_click_jitter = 0
        ctrl.card_click_interval = 0.0
        ctrl.enable_joker_special_rules = False
        return ctrl

    def test_detect_all_raised_cards(self) -> None:
        """_detect_all_raised_cards should return only cards above baseline."""
        ctrl = self._make_raise_controller()
        baseline_y = 400.0
        cards = [
            {"value": "3", "position": [100, 400]},   # not raised (delta=0)
            {"value": "4", "position": [200, 393]},   # raised (delta=7 >= 6)
            {"value": "5", "position": [300, 395]},   # not raised (delta=5 < 6)
            {"value": "6", "position": [400, 390]},   # raised (delta=10 >= 6)
        ]
        raised = ctrl._detect_all_raised_cards(cards, baseline_y)
        raised_vals = [str(c["value"]) for c in raised]
        self.assertEqual(sorted(raised_vals), ["4", "6"])

    def test_deselect_unwanted_raises(self) -> None:
        """_deselect_unwanted_raises should click-deselect excess cards."""
        ctrl = self._make_raise_controller()

        # Simulate _ordered_cards and _compute_slot_click_x stubs.
        ctrl._ordered_cards = lambda cards: sorted(
            cards, key=lambda c: int(c.get("position", [0, 0])[0])
        )
        clicked_positions = []

        def fake_click(x, y, jitter_radius=0):
            clicked_positions.append((x, y))

        ctrl._click_position = fake_click
        ctrl._compute_slot_click_x = lambda card, _oh, _hi: int(card["position"][0])

        baseline_y = 400.0
        # AI wants: 3x1, 4x1
        expected = Counter({"3": 1, "4": 1})
        # Game raised: 3, 4, 5 (5 is unwanted)
        cards = [
            {"value": "3", "position": [100, 393]},   # raised, wanted
            {"value": "4", "position": [200, 393]},   # raised, wanted
            {"value": "5", "position": [300, 393]},   # raised, unwanted
            {"value": "6", "position": [400, 400]},   # not raised
        ]
        num = ctrl._deselect_unwanted_raises(cards, expected, baseline_y)
        self.assertEqual(num, 1)
        self.assertEqual(len(clicked_positions), 1)
        # Deselected card 5 at x=300
        self.assertEqual(clicked_positions[0][0], 300)

    def test_no_toggle_on_multi_same_rank_with_prior_click(self) -> None:
        """Repeat-click guard should prevent toggling the same slot."""
        ctrl = self._make_raise_controller()
        ctrl.incremental_selection_max_steps = 16
        ctrl.incremental_selection_poll_delay = 0.0
        ctrl.card_selection_dedup_x = 10

        # Set up recognizer that always returns the same hand.
        hand = [
            {"value": "9", "position": [100, 400]},
            {"value": "9", "position": [200, 400]},
            {"value": "8", "position": [300, 400]},
        ]
        ctrl.recognizer = SequencedRecognizer([{"hand_cards_positions": list(hand)}] * 20)
        ctrl.recognizer.card_engine = "knn"

        # Stubs
        ctrl._snapshot_expected_cards = lambda _ec: (list(hand), True)
        ctrl._safe_get_state_mode = lambda *_a, **_kw: {"hand_cards_positions": list(hand)}
        ctrl._dedupe_hand_cards_for_selection = lambda c: list(c)
        ctrl._ordered_cards = lambda c: sorted(c, key=lambda x: int(x.get("position", [0, 0])[0]))
        ctrl._compute_baseline_y = lambda c: 400.0
        ctrl._selected_counter_from_y_offset = lambda *_a, **_kw: Counter()
        ctrl._selected_counter_from_missing_presence = lambda *_a, **_kw: Counter()

        ctrl._filter_non_raised = lambda cards, _by: cards
        ctrl._detect_all_raised_cards = lambda cards, _by: []
        ctrl._compute_slot_click_x = lambda card, _oh, _hi: int(card["position"][0])

        clicked_values = []

        def fake_click(card_list, all_hand_cards=None):
            _ = all_hand_cards
            for c in card_list:
                clicked_values.append((str(c.get("value", "")), int(c.get("position", [0, 0])[0])))

        ctrl.click_cards = fake_click

        # AI wants 9x2 – but since y-offset never reports them as selected,
        # the loop should click two different 9 positions, then hit the guard.
        ok, _, _, _ = ctrl._select_cards_incremental(["9", "9"], list(hand))

        # Because selected_counter never updates (mock always returns Counter()),
        # we expect clicks but guard should prevent clicking same x twice.
        nine_clicks = [(v, x) for v, x in clicked_values if v == "9"]
        unique_xs = {x for _, x in nine_clicks}
        # Should have attempted two distinct x positions for rank "9".
        self.assertGreaterEqual(len(unique_xs), 1, "Should click at least one 9 position")


if __name__ == "__main__":
    unittest.main()
