"""Played-card event tracker based on per-region card snapshots."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Tuple

PLAYERS = ("left", "right", "me")


def _signature(cards: List[str]) -> Tuple[Tuple[str, int], ...]:
    """Canonical signature for a card list, preserving multiplicity."""
    return tuple(sorted(Counter(cards).items()))


class PlayedCardsTracker:
    """Tracks played-card regions and emits delta events."""

    def __init__(self) -> None:
        self._initialized = False
        self._snapshot: Dict[str, Tuple[Tuple[str, int], ...]] = {p: tuple() for p in PLAYERS}

    def reset(self) -> None:
        """Clear snapshots, typically at game restart."""
        self._initialized = False
        self._snapshot = {p: tuple() for p in PLAYERS}

    def update(self, region_cards: Dict[str, List[str]]) -> Optional[Dict[str, List[str]]]:
        """
        Update snapshots and return one played-cards event if detected.

        Args:
            region_cards: {"left": [...], "right": [...], "me": [...]}

        Returns:
            dict or None: {"player": <left/right/me>, "cards": [...]} when a likely
            new play is detected; otherwise None.
        """
        normalized: Dict[str, List[str]] = {}
        signatures: Dict[str, Tuple[Tuple[str, int], ...]] = {}

        for player in PLAYERS:
            cards = list(region_cards.get(player, []))
            normalized[player] = cards
            signatures[player] = _signature(cards)

        if not self._initialized:
            self._initialized = True
            self._snapshot = signatures
            return None

        changed_players = [p for p in PLAYERS if signatures[p] != self._snapshot[p]]
        self._snapshot = signatures
        if not changed_players:
            return None

        # Ignore pure clear events; they do not map to a "player played cards".
        non_empty_changed = [p for p in changed_players if normalized[p]]
        if not non_empty_changed:
            return None

        # Prefer the changed region with most cards to reduce false positives.
        chosen = max(non_empty_changed, key=lambda p: len(normalized[p]))
        return {"player": chosen, "cards": normalized[chosen]}
