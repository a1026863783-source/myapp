"""Unit tests for state machine behavior."""

import unittest

from core.state_machine import GamePhase, StateMachine


class StateMachineTests(unittest.TestCase):
    def test_phase_transitions_and_action_gate(self) -> None:
        sm = StateMachine()

        sm.update_state(
            {
                "hand_cards": ["3♠"],
                "buttons": ["call_landlord"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.CALLING)
        self.assertTrue(sm.should_take_action())

        sm.update_state(
            {
                "hand_cards": ["3♠"],
                "buttons": ["play"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.PLAYING)
        self.assertFalse(sm.should_take_action())

        sm.update_state(
            {
                "hand_cards": [],
                "buttons": ["game_over"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.GAME_OVER)

    def test_continue_or_start_button_is_game_over_phase(self) -> None:
        sm = StateMachine()

        sm.update_state(
            {
                "hand_cards": [],
                "buttons": ["continue_game"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.GAME_OVER)

        sm.update_state(
            {
                "hand_cards": [],
                "buttons": ["start_game"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.GAME_OVER)

    def test_reset_state_when_new_game_starts_after_game_over(self) -> None:
        sm = StateMachine()

        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "landlord_badges": ["me"],
                "landlord_bottom_cards": ["Q", "8", "6"],
                "played_cards": {"player": "left", "cards": ["7♠"]},
                "buttons": ["game_over"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.GAME_OVER)
        self.assertEqual(len(sm.played_cards_history), 1)
        self.assertEqual(sm.my_position, "landlord")

        sm.update_state(
            {
                "hand_cards": ["3"] * 17,
                "buttons": ["call_landlord", "no_call"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.CALLING)
        self.assertEqual(len(sm.played_cards_history), 0)
        self.assertEqual(sm.landlord_bottom_cards, [])
        self.assertIsNone(sm.my_position)

    def test_played_history_updates_last_played_and_last_played_by(self) -> None:
        sm = StateMachine()

        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "me", "cards": ["7♠"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.last_played_cards, ["7♠"])
        self.assertEqual(sm.last_played_by, "me")

        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "left", "cards": ["8♠", "8♥"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.last_played_cards, ["8♠", "8♥"])
        self.assertEqual(sm.last_played_by, "left")
        self.assertEqual(len(sm.played_cards_history), 2)

    def test_rob_buttons_and_yaobuqi_phase_detection(self) -> None:
        sm = StateMachine()

        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "buttons": ["rob_landlord", "no_rob"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.CALLING)
        self.assertTrue(sm.should_take_action())

        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "buttons": ["yaobuqi"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.PLAYING)
        self.assertTrue(sm.should_take_action())

    def test_double_buttons_are_calling_phase(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "buttons": ["double", "super_double"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.get_current_phase(), GamePhase.CALLING)
        self.assertTrue(sm.should_take_action())

    def test_context_structure(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A♠", "A♥"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )

        ctx = sm.get_game_context()
        self.assertEqual(ctx["phase"], "playing")
        self.assertEqual(ctx["my_hand"], ["A♠", "A♥"])
        self.assertTrue(ctx["is_my_turn"])
        self.assertIn("last_played_by", ctx)

    def test_landlord_badge_updates_my_position(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "landlord_badges": ["me"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord")
        self.assertEqual(sm.my_position_id, 1)

        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "landlord_badges": ["left"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord_down")
        self.assertEqual(sm.my_position_id, 2)

        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "landlord_badges": ["right"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord_up")
        self.assertEqual(sm.my_position_id, 0)

    def test_hand_and_bottom_evidence_overrides_badge_false_positive(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A"] * 20,
                "landlord_bottom_cards": ["Q", "8", "6"],
                "landlord_badges": ["left"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord")
        self.assertEqual(sm.my_position_id, 1)

    def test_opening_play_from_me_corrects_wrong_badge_role(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A"] * 17,
                "landlord_badges": ["left"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord_down")

        sm.update_state(
            {
                "hand_cards": ["A"] * 16,
                "played_cards": {"player": "me", "cards": ["K"]},
                "buttons": ["play", "pass"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.my_position, "landlord")
        self.assertEqual(sm.my_position_id, 1)

    def test_infer_position_from_opening_rival_sequence_when_badge_missing(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A"] * 17,
                "played_cards": {"player": "right", "cards": ["8"]},
                "buttons": ["pass", "play"],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": ["A"] * 17,
                "played_cards": {"player": "left", "cards": ["3"]},
                "buttons": ["pass", "play"],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": ["A"] * 17,
                "buttons": ["pass", "play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord_up")
        self.assertEqual(sm.my_position_id, 0)

    def test_infer_position_from_single_rival_opening_play_when_badge_missing(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A"] * 17,
                "played_cards": {"player": "left", "cards": ["K"]},
                "buttons": ["pass", "play"],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": ["A"] * 17,
                "buttons": ["pass", "play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.my_position, "landlord_down")
        self.assertEqual(sm.my_position_id, 2)

    def test_dedup_same_play_event_within_round(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "left", "cards": ["8♠", "8♥"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "left", "cards": ["8♠", "8♥"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(len(sm.played_cards_history), 1)
        self.assertEqual(sm.last_played_cards, ["8♠", "8♥"])
        self.assertEqual(sm.last_played_by, "left")

    def test_system_pass_banner_recorded_once_per_round(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "system_pass_banner_players": ["right"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": [],
                "system_pass_banner_players": ["right"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.played_cards_history, [{"player": "right", "cards": []}])

        sm.update_state(
            {
                "hand_cards": [],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        sm.update_state(
            {
                "hand_cards": [],
                "system_pass_banner_players": ["right"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(
            sm.played_cards_history,
            [{"player": "right", "cards": []}, {"player": "right", "cards": []}],
        )

    def test_same_player_same_cards_allowed_after_intervening_action(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "left", "cards": ["Q"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "right", "cards": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "left", "cards": ["Q"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )

        self.assertEqual(
            sm.played_cards_history,
            [
                {"player": "left", "cards": ["Q"]},
                {"player": "right", "cards": []},
                {"player": "left", "cards": ["Q"]},
            ],
        )

    def test_region_fallback_records_play_only_on_region_change(self) -> None:
        sm = StateMachine()
        data = {
            "hand_cards": [],
            "played_cards_regions": {"left": [], "right": ["9"], "me": []},
            "buttons": [],
            "turn_indicator": "waiting",
        }
        sm.update_state(data)
        self.assertEqual(sm.played_cards_history, [{"player": "right", "cards": ["9"]}])

    def test_region_fallback_records_multi_player_changes_in_turn_order(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": [], "right": [], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )

        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": ["7"], "right": ["5", "5", "5", "3"], "me": []},
                "buttons": ["play", "pass"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(
            sm.played_cards_history,
            [
                {"player": "right", "cards": ["5", "5", "5", "3"]},
                {"player": "left", "cards": ["7"]},
            ],
        )
        self.assertEqual(sm.last_played_cards, ["7"])
        self.assertEqual(sm.last_played_by, "left")

    def test_region_fallback_non_my_turn_uses_right_then_left_order(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": [], "right": [], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )

        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": ["8"], "right": ["Q"], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(
            sm.played_cards_history,
            [
                {"player": "right", "cards": ["Q"]},
                {"player": "left", "cards": ["8"]},
            ],
        )
        self.assertEqual(sm.last_played_cards, ["8"])
        self.assertEqual(sm.last_played_by, "left")

    def test_region_fallback_ignores_landlord_bottom_cards_on_right(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["Q", "8", "6"],
                "played_cards_regions": {"left": [], "right": ["Q", "8", "6"], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.played_cards_history, [])
        self.assertEqual(sm.last_played_cards, [])
        self.assertIsNone(sm.last_played_by)

    def test_region_fallback_supplements_incremental_play_event(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": [], "right": [], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )

        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "right", "cards": ["5", "5", "5", "3"]},
                "played_cards_regions": {"left": ["7"], "right": ["5", "5", "5", "3"], "me": []},
                "buttons": ["play", "pass"],
                "turn_indicator": "my_turn",
            }
        )

        self.assertEqual(
            sm.played_cards_history,
            [
                {"player": "right", "cards": ["5", "5", "5", "3"]},
                {"player": "left", "cards": ["7"]},
            ],
        )

    def test_incremental_left_event_does_not_break_right_left_turn_order(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": [], "right": [], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )

        # Same frame includes both rivals, but incremental tracker reports left first.
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "left", "cards": ["2"]},
                "played_cards_regions": {"left": ["2"], "right": ["K"], "me": []},
                "buttons": ["play", "pass"],
                "turn_indicator": "my_turn",
            }
        )

        self.assertEqual(
            sm.played_cards_history,
            [
                {"player": "right", "cards": ["K"]},
                {"player": "left", "cards": ["2"]},
            ],
        )
        self.assertEqual(sm.last_played_cards, ["2"])
        self.assertEqual(sm.last_played_by, "left")

    def test_landlord_bottom_cards_keep_last_full_set_on_partial_updates(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["Q", "8", "6"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["Q", "8", "6"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["Q", "8", "6"])

        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["Q", "8"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["Q", "8", "6"])

    def test_landlord_bottom_cards_accept_first_full_hit(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["K", "7", "4"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["K", "7", "4"])

    def test_landlord_bottom_cards_switch_applies_immediately(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["Q", "8", "6"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["Q", "8", "6"])

        sm.update_state(
            {
                "hand_cards": [],
                "landlord_bottom_cards": ["A", "K", "3"],
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["A", "K", "3"])

    def test_landlord_bottom_cards_do_not_switch_after_play_started(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A"] * 20,
                "landlord_badges": ["me"],
                "landlord_bottom_cards": ["Q", "8", "6"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["Q", "8", "6"])

        sm.update_state(
            {
                "hand_cards": ["A"] * 19,
                "played_cards": {"player": "me", "cards": ["Q"]},
                "buttons": ["play", "pass"],
                "turn_indicator": "waiting",
            }
        )

        sm.update_state(
            {
                "hand_cards": ["A"] * 19,
                "landlord_bottom_cards": ["小王", "8", "6"],
                "buttons": ["play", "pass"],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.landlord_bottom_cards, ["Q", "8", "6"])

    def test_two_rival_pass_banners_reset_to_new_trick(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards": {"player": "right", "cards": ["7"]},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.last_played_cards, ["7"])
        self.assertEqual(sm.last_played_by, "right")

        sm.update_state(
            {
                "hand_cards": [],
                "system_pass_banner_players": ["left", "right"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(sm.last_played_cards, [])
        self.assertIsNone(sm.last_played_by)

    def test_context_exposes_position_id_map(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": ["A♠"],
                "landlord_badges": ["me"],
                "buttons": ["play"],
                "turn_indicator": "my_turn",
            }
        )
        ctx = sm.get_game_context()
        self.assertEqual(ctx["my_position_id"], 1)
        self.assertEqual(ctx["position_id_map"]["landlord_up"], 0)
        self.assertEqual(ctx["position_id_map"]["landlord"], 1)
        self.assertEqual(ctx["position_id_map"]["landlord_down"], 2)

    def test_record_my_action_keeps_following_right_left_commit_order(self) -> None:
        sm = StateMachine()
        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": ["Q"], "right": [], "me": []},
                "buttons": [],
                "turn_indicator": "waiting",
            }
        )
        self.assertEqual(sm.played_cards_history, [{"player": "left", "cards": ["Q"]}])

        sm.record_my_action("play", ["7"])

        sm.update_state(
            {
                "hand_cards": [],
                "played_cards_regions": {"left": ["Q"], "right": ["8"], "me": []},
                "buttons": ["play", "pass"],
                "turn_indicator": "my_turn",
            }
        )
        self.assertEqual(
            sm.played_cards_history,
            [
                {"player": "left", "cards": ["Q"]},
                {"player": "me", "cards": ["7"]},
                {"player": "right", "cards": ["8"]},
                {"player": "left", "cards": ["Q"]},
            ],
        )


if __name__ == "__main__":
    unittest.main()
