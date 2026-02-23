"""Game state machine for Dou Dizhu automation."""

from __future__ import annotations

from collections import Counter
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

POSITION_NAME_TO_ID: Dict[str, int] = {
    "landlord_up": 0,
    "landlord": 1,
    "landlord_down": 2,
}
POSITION_ID_TO_NAME: Dict[int, str] = {v: k for k, v in POSITION_NAME_TO_ID.items()}
LOCAL_TURN_CYCLE_BY_ROLE: Dict[str, Tuple[str, str, str]] = {
    # User-facing seats with fixed camera:
    # - me: bottom
    # - left/right: rivals on left/right avatar positions
    # Landlord cycle is always 1 -> 2 -> 0.
    "landlord": ("me", "right", "left"),
    "landlord_down": ("left", "me", "right"),
    "landlord_up": ("right", "left", "me"),
}
PREV_PLAYER_IN_LOCAL_CYCLE: Dict[str, str] = {
    # me <- left <- right <- me
    "me": "left",
    "left": "right",
    "right": "me",
}


class GamePhase(Enum):
    """High-level game phases."""

    WAITING = "waiting"
    CALLING = "calling"
    PLAYING = "playing"
    GAME_OVER = "game_over"
    ERROR = "error"


class StateMachine:
    """Tracks recognized state and computes actionable game context."""

    def __init__(self) -> None:
        self.current_phase: GamePhase = GamePhase.WAITING
        self.my_position: Optional[str] = None
        self.my_position_id: Optional[int] = None
        self.my_hand: List[str] = []
        self.played_cards_history: List[Dict[str, Any]] = []
        self.current_turn: Optional[str] = None
        self.last_played_cards: List[str] = []
        self.last_played_by: Optional[str] = None
        self.landlord_bottom_cards: List[str] = []
        self._last_committed_action_key: Optional[
            Tuple[str, str, Tuple[Tuple[str, int], ...]]
        ] = None
        self._last_region_signatures: Dict[str, Tuple[Tuple[str, int], ...]] = {
            "left": tuple(),
            "right": tuple(),
            "me": tuple(),
        }
        self._passed_since_last_play: Set[str] = set()
        self.remaining_counts: Dict[str, int] = {"me": 17, "left": 17, "right": 17}
        self.global_known_cards: Counter = Counter()



    def _update_card_counts(self) -> None:
        """
        Recalculate remaining card counts based on:
        1. Known initial state (17 or 20 cards)
        2. Played history
        """
        # Determine initial counts based on landlord position
        # Default: 17 for everyone
        initial_counts = {"me": 17, "left": 17, "right": 17}
        
        if self.my_position == "landlord":
            initial_counts["me"] = 20
        elif self.my_position == "landlord_up":
            # Turn order is landlord -> landlord_down -> landlord_up.
            # With me at bottom, "right" is my next player.
            initial_counts["right"] = 20
        elif self.my_position == "landlord_down":
            # With me at bottom, "left" is my previous player.
            initial_counts["left"] = 20
        
        # Calculate reductions
        reductions = Counter()
        for action in self.played_cards_history:
            p = action.get("player")
            c = action.get("cards", [])
            if p in initial_counts and c:
                reductions[p] += len(c)
        
        # Apply reductions
        self.remaining_counts = {
            p: max(0, initial_counts[p] - reductions[p])
            for p in initial_counts
        }

        # Update global played/known cards for the UI counter
        # Start with my hand (known)
        self.global_known_cards = Counter(self.my_hand)
        
        # Add landlord bottom cards when they are not already part of my visible hand.
        if self.my_position != "landlord":
            self.global_known_cards.update(self.landlord_bottom_cards)

        # Add all played cards
        for action in self.played_cards_history:
            self.global_known_cards.update(action.get("cards", []))

    def _get_local_turn_cycle(self) -> Tuple[str, str, str]:
        """Return local player cycle based on resolved role."""
        role = str(self.my_position or "").strip().lower()
        return LOCAL_TURN_CYCLE_BY_ROLE.get(role, ("me", "right", "left"))

    def _resolve_commit_priority(self, incoming_turn: Optional[str]) -> Tuple[str, str, str]:
        """
        Resolve commit priority for same-frame multi-player updates.

        In this game UI, between two of my turns rivals act in fixed order:
        right -> left. We keep this priority for both my_turn and waiting to
        preserve temporal consistency when frames are skipped.
        """
        cycle = self._get_local_turn_cycle()
        try:
            me_idx = cycle.index("me")
        except ValueError:
            return ("right", "left", "me")
        first = cycle[(me_idx + 1) % 3]
        second = cycle[(me_idx + 2) % 3]
        return (first, second, "me")

    def _expire_previous_region_signature(self, player: str) -> None:
        """
        Expire predecessor region signature once next player action is committed.

        This suppresses stale previous-turn overlays being reused as a new action
        when recognition misses the visual clear frame.
        """
        prev_player = PREV_PLAYER_IN_LOCAL_CYCLE.get(player)
        if not prev_player:
            return
        if prev_player in self._last_region_signatures:
            self._last_region_signatures[prev_player] = tuple()

    def _update_landlord_bottom_cards(self, recognized_bottom: List[str]) -> None:
        """Accept landlord bottom cards only when 3 cards are visible."""
        normalized = [str(c) for c in recognized_bottom if str(c).strip()]
        if len(normalized) != 3:
            return
        if (
            isinstance(self.landlord_bottom_cards, list)
            and len(self.landlord_bottom_cards) == 3
            and self.current_phase == GamePhase.PLAYING
        ):
            # After actual play starts, bottom area is often partially masked.
            # Keep the previously established full set to avoid post-mask overwrite.
            has_non_pass_play = any(
                isinstance(item, dict)
                and isinstance(item.get("cards"), list)
                and len(item.get("cards", [])) > 0
                for item in self.played_cards_history
            )
            if has_non_pass_play and normalized != self.landlord_bottom_cards:
                return
        self.landlord_bottom_cards = list(normalized)

    def update_state(self, recognized_data: Dict[str, Any]) -> None:
        """Update internal state from recognizer output."""
        if self.current_phase == GamePhase.GAME_OVER and self._should_reset_after_game_over(recognized_data):
            self.reset_for_new_game()
        frame_action_keys: Set[Tuple[str, str, Tuple[Tuple[str, int], ...]]] = set()

        incoming_turn = recognized_data.get("turn_indicator")
        self._maybe_rotate_round(incoming_turn)

        buttons = recognized_data.get("buttons", [])
        button_set: Set[str] = set(buttons) if isinstance(buttons, list) else set()
        incoming_hand_raw = recognized_data.get("hand_cards", [])
        incoming_hand: List[str] = []
        if isinstance(incoming_hand_raw, list):
            incoming_hand = [str(card) for card in incoming_hand_raw if str(card).strip()]
        if incoming_hand:
            self.my_hand = incoming_hand
        elif {"game_over", "continue_game", "start_game"} & button_set:
            self.my_hand = []
        # Keep last non-empty hand on transient OCR misses to avoid empty-context glitches.
        landlord_bottom = recognized_data.get("landlord_bottom_cards", [])
        if isinstance(landlord_bottom, list):
            self._update_landlord_bottom_cards(landlord_bottom)
        landlord_badges = recognized_data.get("landlord_badges", [])
        if isinstance(landlord_badges, list):
            normalized_badges = [str(b).strip().lower() for b in landlord_badges]
            hand_count = len(self.my_hand) if isinstance(self.my_hand, list) else 0
            has_full_bottom = isinstance(self.landlord_bottom_cards, list) and len(self.landlord_bottom_cards) == 3
            force_landlord_by_hand = hand_count >= 20 or (hand_count >= 18 and has_full_bottom)

            # Strong self evidence overrides occasional badge false-positives.
            if force_landlord_by_hand or "me" in normalized_badges:
                self.my_position = "landlord"
                self.my_position_id = 1
            elif "left" in normalized_badges and "right" not in normalized_badges:
                # Left landlord => my role is landlord_down in 1->2->0 cycle.
                self.my_position = "landlord_down"
                self.my_position_id = 2
            elif "right" in normalized_badges and "left" not in normalized_badges:
                # Right landlord => my role is landlord_up in 1->2->0 cycle.
                self.my_position = "landlord_up"
                self.my_position_id = 0
            elif self.my_position is None and force_landlord_by_hand:
                self.my_position = "landlord"
                self.my_position_id = 1
        if self.my_position is None:
            hand_count = len(self.my_hand) if isinstance(self.my_hand, list) else 0
            has_full_bottom = isinstance(self.landlord_bottom_cards, list) and len(self.landlord_bottom_cards) == 3
            if hand_count >= 20 or (hand_count >= 18 and has_full_bottom):
                self.my_position = "landlord"
                self.my_position_id = 1

        # Always process region snapshots first so that same-frame multi-player
        # changes can be committed in deterministic turn order.
        self._update_played_from_regions(recognized_data, frame_action_keys)
        # Then supplement with incremental single-event tracker output.
        # Use event fallback only when region snapshots are empty/absent to avoid
        # duplicate cross-frame commits from two parallel channels.
        played_cards = recognized_data.get("played_cards")
        region_cards = recognized_data.get("played_cards_regions", {})
        has_non_empty_region_snapshot = False
        if isinstance(region_cards, dict):
            for player in ("left", "right", "me"):
                cards = region_cards.get(player, [])
                if isinstance(cards, list) and any(str(c).strip() for c in cards):
                    has_non_empty_region_snapshot = True
                    break
        if played_cards and (not has_non_empty_region_snapshot):
            self._update_played_history(played_cards, frame_action_keys)

        pass_players = recognized_data.get("system_pass_banner_players", [])
        normalized_pass_players: List[str] = []
        if isinstance(pass_players, list):
            for player in pass_players:
                player_label = str(player).strip().lower()
                if player_label in {"left", "right", "me"} and player_label not in normalized_pass_players:
                    normalized_pass_players.append(player_label)
            pass_priority = self._resolve_commit_priority(incoming_turn)
            ordered_pass_players = [p for p in pass_priority if p in normalized_pass_players]
            for player_label in ordered_pass_players:
                self._record_action(
                    player=player_label,
                    cards=[],
                    action="pass",
                    frame_action_keys=frame_action_keys,
                )
        if incoming_turn == "my_turn":
            rival_passes = {p for p in normalized_pass_players if p in {"left", "right"}}
            if len(rival_passes) >= 2:
                # Both rivals passed; next move should be a new trick.
                self.last_played_cards = []
                self.last_played_by = None

        if (
            incoming_turn == "my_turn"
            and isinstance(buttons, list)
            and "play" in buttons
            and "pass" not in buttons
            and "yaobuqi" not in buttons
        ):
            # New trick: with only "play" visible there is no rival constraint now.
            self.last_played_cards = []
            self.last_played_by = None

        if incoming_turn == "my_turn" and self.last_played_by == "me":
            # Fallback for clients where pass banners/buttons are intermittent:
            # once turn returns to me and no rival play is confirmed, treat as new trick.
            self.last_played_cards = []
            self.last_played_by = None

        self._update_phase(recognized_data)
        self._infer_position_from_play_sequence(incoming_turn)
        self.current_turn = incoming_turn

        # Recalculate counts
        self._update_card_counts()

    def _update_phase(self, data: Dict[str, Any]) -> None:
        """Infer the game phase from visible controls/indicators."""
        buttons = data.get("buttons", [])

        calling_buttons = {
            "call_landlord",
            "no_call",
            "rob_landlord",
            "no_rob",
            "no_double",
            "double",
            "super_double",
        }
        if calling_buttons & set(buttons):
            self.current_phase = GamePhase.CALLING
        elif "play" in buttons or "pass" in buttons or "yaobuqi" in buttons:
            self.current_phase = GamePhase.PLAYING
        elif {"game_over", "continue_game", "start_game"} & set(buttons):
            self.current_phase = GamePhase.GAME_OVER

    def _infer_position_from_play_sequence(self, incoming_turn: Optional[str]) -> None:
        """
        Infer landlord seat from opening play sequence when badge detection misses.

        In fixed-seat UI, turn cycle is always landlord -> farmer_a -> farmer_b.
        So if the first observed rival play before my turn is from:
        - right: my role is landlord_up
        - left:  my role is landlord_down
        """
        if self.current_phase != GamePhase.PLAYING:
            return

        play_actions: List[Dict[str, Any]] = []
        for item in self.played_cards_history:
            if not isinstance(item, dict):
                continue
            player = str(item.get("player", "")).strip().lower()
            cards = item.get("cards", [])
            if player not in {"left", "right", "me"}:
                continue
            if not (isinstance(cards, list) and cards):
                continue
            play_actions.append({"player": player})

        if not play_actions:
            return

        # Strong correction: if opening effective play is from me, I must be landlord.
        first_player = str(play_actions[0].get("player", "")).strip().lower()
        if first_player == "me":
            self.my_position = "landlord"
            self.my_position_id = 1
            return

        if self.my_position is not None:
            return
        if str(incoming_turn or "").strip().lower() != "my_turn":
            return

        if isinstance(self.my_hand, list) and len(self.my_hand) >= 20:
            self.my_position = "landlord"
            self.my_position_id = 1
            return

        landlord_player: Optional[str] = None
        if len(play_actions) >= 2:
            prev_player = str(play_actions[-2].get("player", "")).strip().lower()
            last_player = str(play_actions[-1].get("player", "")).strip().lower()
            if prev_player in {"left", "right"} and last_player in {"left", "right"} and prev_player != last_player:
                landlord_player = prev_player
        if landlord_player is None and len(play_actions) == 1:
            sole_player = str(play_actions[0].get("player", "")).strip().lower()
            if sole_player in {"left", "right"}:
                landlord_player = sole_player

        if landlord_player == "right":
            self.my_position = "landlord_up"
            self.my_position_id = 0
        elif landlord_player == "left":
            self.my_position = "landlord_down"
            self.my_position_id = 2

    def reset_for_new_game(self) -> None:
        """Clear round-local state after one match ends."""
        self.current_phase = GamePhase.WAITING
        self.my_position = None
        self.my_position_id = None
        self.my_hand = []
        self.played_cards_history = []
        self.current_turn = None
        self.last_played_cards = []
        self.last_played_by = None
        self.landlord_bottom_cards = []
        self._last_committed_action_key = None
        self._last_region_signatures = {
            "left": tuple(),
            "right": tuple(),
            "me": tuple(),
        }
        self._passed_since_last_play = set()
        self.remaining_counts = {"me": 17, "left": 17, "right": 17}
        self.global_known_cards = Counter()

    def _should_reset_after_game_over(self, recognized_data: Dict[str, Any]) -> bool:
        """Detect whether a new round has started after a game-over screen."""
        buttons = recognized_data.get("buttons", [])
        button_set = set(buttons) if isinstance(buttons, list) else set()

        if {"call_landlord", "no_call", "rob_landlord", "no_rob"} & button_set:
            return True
        if {"play", "pass", "yaobuqi"} & button_set:
            return True

        hand_cards = recognized_data.get("hand_cards", [])
        if (
            isinstance(hand_cards, list)
            and len(hand_cards) >= 17
            and not ({"game_over", "continue_game", "start_game"} & button_set)
        ):
            return True
        return False

    def should_take_action(self) -> bool:
        """Whether the bot should issue an action now."""
        return self.current_turn == "my_turn" and self.current_phase in {
            GamePhase.CALLING,
            GamePhase.PLAYING,
        }

    def record_my_action(self, action: str, cards: Optional[List[str]] = None) -> None:
        """
        Commit my own executed action to history immediately.

        This keeps frontend/backend history aligned even when played_me region
        recognition is intermittent on some frames.
        """
        act = str(action or "").strip().lower()
        card_list = [str(c) for c in (cards or []) if str(c).strip()]
        if act == "play":
            self._record_action(player="me", cards=card_list, action="play")
            return
        if act == "pass":
            self._record_action(player="me", cards=[], action="pass")
            return

    def get_current_phase(self) -> GamePhase:
        """Return the current phase."""
        return self.current_phase

    def get_game_context(self) -> Dict[str, Any]:
        """Build context payload expected by the AI backend."""
        # Ensure we have defaults if called before first update
        if not hasattr(self, "remaining_counts"):
            self.remaining_counts = {"me": 17, "left": 17, "right": 17}
        if not hasattr(self, "global_known_cards"):
            self.global_known_cards = Counter()

        return {
            "phase": self.current_phase.value,
            "my_position": self.my_position,
            "my_position_id": self.my_position_id,
            "my_hand": self.my_hand,
            "landlord_bottom_cards": self.landlord_bottom_cards,
            "played_history": self.played_cards_history,
            "last_played": self.last_played_cards,
            "last_played_by": self.last_played_by,
            "is_my_turn": self.should_take_action(),
            "position_id_map": dict(POSITION_NAME_TO_ID),
            "remaining_counts": self.remaining_counts,
            "global_known_cards": dict(self.global_known_cards),
        }

    def _update_played_history(
        self,
        played_cards: Dict[str, Any],
        frame_action_keys: Optional[Set[Tuple[str, str, Tuple[Tuple[str, int], ...]]]] = None,
    ) -> None:
        """Append one played-cards event and update last non-self move."""
        player = str(played_cards.get("player", "")).strip().lower()
        cards = played_cards.get("cards", [])
        self._record_action(
            player=player,
            cards=cards,
            action="play",
            frame_action_keys=frame_action_keys,
        )

    @staticmethod
    def _cards_signature(cards: List[str]) -> Tuple[Tuple[str, int], ...]:
        """Build deterministic signature for de-duplication."""
        return tuple(sorted(Counter(cards).items()))

    @staticmethod
    def _is_plausible_play(cards: List[str]) -> bool:
        """Cheap sanity filter for obviously impossible recognition combos."""
        if not cards:
            return True
        norm = [str(c).strip() for c in cards if str(c).strip()]
        if not norm:
            return False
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

    def _maybe_rotate_round(self, incoming_turn: Optional[str]) -> None:
        """Reset short-term dedupe marker when turn returns to me."""
        if incoming_turn == "my_turn" and self.current_turn != "my_turn":
            self._last_committed_action_key = None

    def _record_action(
        self,
        player: str,
        cards: Any,
        action: str,
        frame_action_keys: Optional[Set[Tuple[str, str, Tuple[Tuple[str, int], ...]]]] = None,
    ) -> None:
        """Record one action while suppressing immediate duplicate frame noise."""
        alias_map = {"top": "left"}
        player = alias_map.get(str(player).strip().lower(), str(player).strip().lower())
        if player not in {"left", "right", "me"}:
            return

        card_list = [str(c) for c in cards] if isinstance(cards, list) else []
        if action == "play" and card_list and not self._is_plausible_play(card_list):
            return
        if action == "pass":
            if player in self._passed_since_last_play:
                return
        if action == "play" and card_list:
            self._passed_since_last_play.clear()
        elif action == "pass":
            self._passed_since_last_play.add(player)
        action_key = (player, action, self._cards_signature(card_list))
        if frame_action_keys is not None:
            if action_key in frame_action_keys:
                return
            frame_action_keys.add(action_key)
        if action_key == self._last_committed_action_key:
            return
        self._last_committed_action_key = action_key

        self.played_cards_history.append({"player": player, "cards": card_list})
        if action == "play" and card_list:
            self.last_played_cards = card_list
            self.last_played_by = player
        # Region signatures are maintained from recognizer snapshots.
        # Force-expiring predecessor signatures can replay stale overlays
        # as repeated "new plays" on subsequent frames.

    def _update_played_from_regions(
        self,
        recognized_data: Dict[str, Any],
        frame_action_keys: Optional[Set[Tuple[str, str, Tuple[Tuple[str, int], ...]]]] = None,
    ) -> None:
        """Fallback play extraction using region snapshots when delta event is missing."""
        region_cards = recognized_data.get("played_cards_regions", {})
        if not isinstance(region_cards, dict):
            return

        pass_players: Set[str] = set()
        raw_pass_players = recognized_data.get("system_pass_banner_players", [])
        if isinstance(raw_pass_players, list):
            for player in raw_pass_players:
                player_label = str(player).strip().lower()
                if player_label in {"left", "right", "me"}:
                    pass_players.add(player_label)

        next_signatures: Dict[str, Tuple[Tuple[str, int], ...]] = {}
        changed_non_empty: List[Tuple[str, List[str]]] = []

        for player in ("left", "right", "me"):
            raw_cards = region_cards.get(player, [])
            cards = [str(c) for c in raw_cards] if isinstance(raw_cards, list) else []
            signature = self._cards_signature(cards)
            next_signatures[player] = signature
            if not cards:
                continue

            # If pass banner is visible for this player, treat non-empty region cards
            # as stale overlay/residual and do not commit a play event.
            if player in pass_players:
                continue

            if signature == self._last_region_signatures.get(player, tuple()):
                continue

            # Guard against reading landlord bottom cards as rival table play.
            if (
                player == "right"
                and len(cards) == 3
                and len(self.landlord_bottom_cards) == 3
                and Counter(cards) == Counter(self.landlord_bottom_cards)
            ):
                continue

            changed_non_empty.append((player, cards))

        self._last_region_signatures = next_signatures
        if not changed_non_empty:
            return

        changed_map = {player: cards for player, cards in changed_non_empty}
        incoming_turn = str(recognized_data.get("turn_indicator", "")).strip().lower()
        order = self._resolve_commit_priority(incoming_turn)
        for player in order:
            cards = changed_map.get(player)
            if cards is None:
                continue
            self._record_action(
                player=player,
                cards=cards,
                action="play",
                frame_action_keys=frame_action_keys,
            )
