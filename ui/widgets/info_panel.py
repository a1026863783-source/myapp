"""Bottom information panel: card counter + upper/lower/me actions."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, Iterable, List

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QGridLayout, QGroupBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget


class CardRef:
    ORDER = ["D", "X", "2", "A", "K", "Q", "J", "T", "9", "8", "7", "6", "5", "4", "3"]
    DISPLAY = {
        "D": "大",
        "X": "小",
        "T": "10",
        "2": "2",
        "A": "A",
        "K": "K",
        "Q": "Q",
        "J": "J",
        "9": "9",
        "8": "8",
        "7": "7",
        "6": "6",
        "5": "5",
        "4": "4",
        "3": "3",
    }
    TOTAL_COUNTS = {
        "D": 1,
        "X": 1,
        "2": 4,
        "A": 4,
        "K": 4,
        "Q": 4,
        "J": 4,
        "T": 4,
        "9": 4,
        "8": 4,
        "7": 4,
        "6": 4,
        "5": 4,
        "4": 4,
        "3": 4,
    }


def _normalize_card_token(token: object) -> str:
    text = str(token).strip()
    if not text:
        return ""

    text = text.replace("♠", "").replace("♥", "").replace("♦", "").replace("♣", "")
    text = text.replace("黑桃", "").replace("红桃", "").replace("方块", "").replace("梅花", "")
    text = text.upper()

    if text in {"D", "R", "BIG_JOKER", "BIGJOKER", "大王"}:
        return "D"
    if text in {"X", "B", "SMALL_JOKER", "SMALLJOKER", "小王"}:
        return "X"
    if text in {"10", "T"}:
        return "T"
    if text in {"J", "Q", "K", "A", "2", "3", "4", "5", "6", "7", "8", "9"}:
        return text
    return ""


def _iter_cards(source: object) -> Iterable[str]:
    if not isinstance(source, list):
        return []
    out: List[str] = []
    for token in source:
        norm = _normalize_card_token(token)
        if norm:
            out.append(norm)
    return out


def _display_card_token(token: object) -> str:
    norm = _normalize_card_token(token)
    if not norm:
        return ""
    return CardRef.DISPLAY.get(norm, norm)


class InfoPanel(QWidget):
    """Bottom board with card counter and player action summaries."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.is_running = False
        self._seen_history_len = 0
        self._pending_action_owner = ""
        self._last_non_empty_hand_display = ""

        self.layout = QVBoxLayout(self)
        self.layout.setContentsMargins(4, 4, 4, 4)
        self.layout.setSpacing(6)

        self._init_card_counter()
        self._init_player_status()
        self.layout.addStretch(1)

    def _init_card_counter(self) -> None:
        self.card_counter_group = QGroupBox("记牌器")
        self.card_counter_group.setMaximumHeight(138)
        root_layout = QHBoxLayout(self.card_counter_group)
        root_layout.setSpacing(6)
        root_layout.setContentsMargins(4, 8, 4, 4)

        bottom_box = QGroupBox("三底牌")
        bottom_layout = QVBoxLayout(bottom_box)
        bottom_layout.setContentsMargins(10, 10, 10, 10)
        self.bottom_cards_lbl = QLabel("- - -")
        self.bottom_cards_lbl.setAlignment(Qt.AlignCenter)
        self.bottom_cards_lbl.setStyleSheet("font-size: 24px; font-weight: bold; color: #ffffff;")
        bottom_layout.addWidget(self.bottom_cards_lbl)
        root_layout.addWidget(bottom_box, 1)

        grid_box = QWidget()
        layout = QGridLayout(grid_box)
        layout.setSpacing(3)
        layout.setContentsMargins(0, 0, 0, 0)

        self.card_labels: Dict[str, QLabel] = {}
        for i, card in enumerate(CardRef.ORDER):
            lbl_name = QLabel(CardRef.DISPLAY.get(card, card))
            lbl_name.setAlignment(Qt.AlignCenter)
            lbl_name.setStyleSheet(
                "font-size: 15px; font-weight: bold; color: #b0b0b0; background-color: #1e1e1e; border: 1px solid #2e2e32; border-radius: 4px;"
            )
            lbl_name.setFixedSize(30, 30)
            layout.addWidget(lbl_name, 0, i)

            lbl_count = QLabel(str(CardRef.TOTAL_COUNTS.get(card, 0)))
            lbl_count.setAlignment(Qt.AlignCenter)
            lbl_count.setStyleSheet("font-size: 15px; color: #9e9e9e; background-color: #161618; border: 1px solid #2e2e32; border-radius: 4px;")
            lbl_count.setFixedSize(30, 30)
            layout.addWidget(lbl_count, 1, i)
            self.card_labels[card] = lbl_count

        root_layout.addWidget(grid_box, 5)
        self.layout.addWidget(self.card_counter_group)

    @staticmethod
    def _create_player_box(title: str) -> QGroupBox:
        box = QGroupBox(title)
        box.setStyleSheet(
            """
            QGroupBox { 
                background-color: #1a1a1a; 
                border: 1px solid #2e2e32; 
                border-radius: 10px; 
                margin-top: 22px; 
                font-size: 16px; 
                font-weight: bold;
                color: #e0e0e0; 
            }
            QGroupBox::title {
                subcontrol-origin: margin; 
                subcontrol-position: top left; 
                left: 12px; 
                padding: 0 5px;
                color: #ffd54f; 
            }
            """
        )
        layout = QVBoxLayout(box)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)
        return box

    def _init_player_status(self) -> None:
        row = QWidget()
        h_layout = QHBoxLayout(row)
        h_layout.setContentsMargins(0, 0, 0, 0)
        h_layout.setSpacing(10)

        self.left_box = self._create_player_box("上家")
        self.left_box.setMinimumHeight(100)
        self.left_action_lbl = QLabel("本轮行动: -")
        self.left_action_lbl.setWordWrap(True)
        self.left_action_lbl.setStyleSheet("font-size: 18px; color: #4fc3f7; font-weight: bold;")
        self.left_box.layout().addWidget(self.left_action_lbl)
        h_layout.addWidget(self.left_box)

        self.right_box = self._create_player_box("下家")
        self.right_box.setMinimumHeight(100)
        self.right_action_lbl = QLabel("本轮行动: -")
        self.right_action_lbl.setWordWrap(True)
        self.right_action_lbl.setStyleSheet("font-size: 18px; color: #4fc3f7; font-weight: bold;")
        self.right_box.layout().addWidget(self.right_action_lbl)
        h_layout.addWidget(self.right_box)

        self.layout.addWidget(row)

        self.me_box = self._create_player_box("我方")
        me_layout = self.me_box.layout()
        self.me_intent_lbl = QLabel("我方动作: -")
        self.me_intent_lbl.setWordWrap(True)
        self.me_intent_lbl.setStyleSheet("font-size: 20px; color: #ffd54f; font-weight: bold;")
        me_layout.addWidget(self.me_intent_lbl)

        self.me_hand_lbl = QLabel("Waiting...")
        self.me_hand_lbl.setWordWrap(True)
        self.me_hand_lbl.setStyleSheet("font-size: 17px; color: #d0d0d0; letter-spacing: 1px;")
        me_layout.addWidget(self.me_hand_lbl)
        self.layout.addWidget(self.me_box)

    def set_running(self, running: bool) -> None:
        self.is_running = bool(running)

    @staticmethod
    def _clamp_known_counter(known: Counter) -> Counter:
        clamped = Counter()
        for card in CardRef.ORDER:
            clamped[card] = min(int(known.get(card, 0)), CardRef.TOTAL_COUNTS.get(card, 0))
        return clamped

    def _build_known_counter(self, context: Dict[str, Any]) -> Counter:
        known = Counter()
        known_from_ctx = context.get("global_known_cards")
        if isinstance(known_from_ctx, dict):
            for token, amount in known_from_ctx.items():
                norm = _normalize_card_token(token)
                if not norm:
                    continue
                try:
                    count = int(amount)
                except Exception:
                    continue
                if count > 0:
                    known[norm] += count
            return self._clamp_known_counter(known)

        for card in _iter_cards(context.get("my_hand", [])):
            known[card] += 1

        role = str(context.get("my_position") or "").strip().lower()
        if role != "landlord":
            for card in _iter_cards(context.get("landlord_bottom_cards", [])):
                known[card] += 1

        history = context.get("played_history", [])
        if isinstance(history, list):
            for item in history:
                if not isinstance(item, dict):
                    continue
                for card in _iter_cards(item.get("cards", [])):
                    known[card] += 1

        return self._clamp_known_counter(known)

    @staticmethod
    def _format_action_text(cards: object) -> str:
        if isinstance(cards, list) and cards:
            return "出牌: " + " ".join(str(c) for c in cards)
        return "不出"

    def _set_action_text(self, player: str, text: str) -> None:
        if player == "left":
            self.left_action_lbl.setText(f"本轮行动: {text}")
        elif player == "right":
            self.right_action_lbl.setText(f"本轮行动: {text}")

    def _clear_action_text(self, player: str) -> None:
        self._set_action_text(player, "-")

    def _reset_action_tracking(self) -> None:
        self._seen_history_len = 0
        self._pending_action_owner = ""
        self._clear_action_text("left")
        self._clear_action_text("right")

    @staticmethod
    def _local_turn_cycle(my_role: str) -> List[str]:
        role = str(my_role or "").strip().lower()
        if role == "landlord":
            return ["me", "right", "left"]
        if role == "landlord_down":
            return ["left", "me", "right"]
        if role == "landlord_up":
            return ["right", "left", "me"]
        return ["me", "right", "left"]

    def _update_recent_actions(self, context: Dict[str, Any]) -> None:
        history = context.get("played_history", [])
        if not isinstance(history, list):
            return

        if not history:
            self._clear_action_text("left")
            self._clear_action_text("right")
            self._seen_history_len = 0
            return

        role = str(context.get("my_position", "")).strip().lower()
        cycle = self._local_turn_cycle(role)
        next_player = {cycle[i]: cycle[(i + 1) % len(cycle)] for i in range(len(cycle))}

        indices_by_player: Dict[str, List[int]] = {"left": [], "right": [], "me": []}
        last_cards_by_player: Dict[str, List[str]] = {}
        for idx, item in enumerate(history):
            if not isinstance(item, dict):
                continue
            player = str(item.get("player", "")).strip().lower()
            if player not in {"left", "right", "me"}:
                continue
            cards = item.get("cards", [])
            card_list = [str(c) for c in cards] if isinstance(cards, list) else []
            indices_by_player[player].append(idx)
            last_cards_by_player[player] = card_list

        for rival in ("left", "right"):
            if rival not in last_cards_by_player:
                self._clear_action_text(rival)
                continue

            rival_indices = indices_by_player.get(rival, [])
            if not rival_indices:
                self._clear_action_text(rival)
                continue

            last_idx = rival_indices[-1]
            successor = next_player.get(rival)
            consumed = False
            if successor in {"left", "right", "me"}:
                for idx in indices_by_player.get(successor, []):
                    if idx > last_idx:
                        consumed = True
                        break

            if consumed:
                self._clear_action_text(rival)
            else:
                self._set_action_text(rival, self._format_action_text(last_cards_by_player[rival]))

        self._seen_history_len = len(history)

    def _update_actions_from_recognition(self, context: Dict[str, Any]) -> None:
        """
        Overlay real-time recognition results on top of history.
        
        Note: If recognition is empty (e.g. between turns or flicker), we generally
        preserve the history text set by _update_recent_actions rather than clearing it,
        so the user sees the last move until a new move arrives.
        """
        regions = context.get("recognized_played_regions", {})
        if not isinstance(regions, dict):
            regions = {}

        # If we have explicit real-time cards, show them.
        # Otherwise, do NOT clear; let _update_recent_actions history persist.
        for player in ("left", "right"):
            region_cards = regions.get(player, [])
            if isinstance(region_cards, list) and region_cards:
                self._set_action_text(player, self._format_action_text(region_cards))
                continue
            
            # Additional check: if pass banner is visible, show "Pass" immediately.
            pass_players = context.get("recognized_pass_banner_players", [])
            pass_set = set()
            if isinstance(pass_players, list):
                pass_set = {str(p).strip().lower() for p in pass_players}
            
            if player in pass_set:
                self._set_action_text(player, "不出")
                continue
            
            # Fallback: Do nothing. Keep history text.
            # self._clear_action_text(player)  <-- DISABLED to fix flashing/delay issues.

    def _set_landlord_titles(self, my_role: str) -> None:
        left_title = "上家"
        right_title = "下家"
        me_title = "我方"
        if my_role == "landlord":
            me_title = "我方 [地主]"
        elif my_role == "landlord_down":
            left_title = "上家 [地主]"
        elif my_role == "landlord_up":
            right_title = "下家 [地主]"
        self.left_box.setTitle(left_title)
        self.right_box.setTitle(right_title)
        self.me_box.setTitle(me_title)

    @staticmethod
    def _format_my_intent(decision: object, buttons: object) -> str:
        if not isinstance(decision, dict):
            return "-"
        action = str(decision.get("action", "")).strip().lower()
        button_set = set(buttons) if isinstance(buttons, list) else set()
        if action == "play":
            cards = decision.get("cards", [])
            if isinstance(cards, list) and cards:
                return "出牌: " + " ".join(str(c) for c in cards)
            return "出牌"
        if action == "pass":
            if "yaobuqi" in button_set and "pass" not in button_set:
                return "要不起"
            return "不出"
        if action == "call":
            level = int(decision.get("bid_level", 0) or 0)
            return "叫/抢地主" if level >= 1 else "不叫/不抢"
        return str(action)

    def update_state(self, context: Dict[str, Any]) -> None:
        if not isinstance(context, dict):
            return

        known_counter = self._build_known_counter(context)
        for card_char, total in CardRef.TOTAL_COUNTS.items():
            remaining = max(0, int(total) - int(known_counter.get(card_char, 0)))
            lbl = self.card_labels.get(card_char)
            if lbl is None:
                continue
            lbl.setText(str(remaining))
            if remaining == 0:
                lbl.setStyleSheet(
                    "font-size: 15px; color: #3a3a3a; background-color: #0e0e10; border: 1px solid #1a1a1c; border-radius: 4px;"
                )
            elif remaining == 1:
                lbl.setStyleSheet(
                    "font-size: 15px; color: #ff9800; background-color: #161618; border: 1px solid #2e2e32; border-radius: 4px; font-weight: bold;"
                )
            elif remaining == 2:
                lbl.setStyleSheet(
                    "font-size: 15px; color: #ffd54f; background-color: #161618; border: 1px solid #2e2e32; border-radius: 4px; font-weight: bold;"
                )
            elif remaining == 3:
                lbl.setStyleSheet(
                    "font-size: 15px; color: #e0e0e0; background-color: #161618; border: 1px solid #2e2e32; border-radius: 4px;"
                )
            else:
                lbl.setStyleSheet(
                    "font-size: 15px; color: #9e9e9e; background-color: #161618; border: 1px solid #2e2e32; border-radius: 4px;"
                )

        my_hand = context.get("my_hand", [])
        raw_mode = bool(context.get("recognized_raw_no_validation", False))
        if isinstance(my_hand, list):
            if my_hand:
                hand_text = " ".join(str(c) for c in my_hand)
                self._last_non_empty_hand_display = hand_text
                self.me_hand_lbl.setText(hand_text)
            else:
                if raw_mode:
                    self._last_non_empty_hand_display = ""
                    self.me_hand_lbl.setText("(Empty)")
                else:
                    phase = str(context.get("phase", "")).strip().lower()
                    if phase == "game_over":
                        self._last_non_empty_hand_display = ""
                        self.me_hand_lbl.setText("(Empty)")
                    elif self._last_non_empty_hand_display:
                        self.me_hand_lbl.setText(self._last_non_empty_hand_display)
                    else:
                        self.me_hand_lbl.setText("-")

        bottom_cards = context.get("landlord_bottom_cards", [])
        if raw_mode and isinstance(bottom_cards, list):
            if bottom_cards:
                display_cards = [_display_card_token(c) or str(c) for c in bottom_cards[:3]]
                while len(display_cards) < 3:
                    display_cards.append("-")
                self.bottom_cards_lbl.setText(" ".join(display_cards))
            else:
                self.bottom_cards_lbl.setText("- - -")
        elif isinstance(bottom_cards, list) and len(bottom_cards) == 3:
            display_cards = [_display_card_token(c) or str(c) for c in bottom_cards[:3]]
            self.bottom_cards_lbl.setText(" ".join(display_cards))
        else:
            self.bottom_cards_lbl.setText("- - -")

        role = str(context.get("my_position") or "").strip().lower()
        self._set_landlord_titles(role)

        history = context.get("played_history", [])
        if isinstance(history, list) and history:
            self._update_recent_actions(context)
        else:
            self._reset_action_tracking()

        # Always let recognition-layer signals override baseline immediately,
        # so UI action text tracks the current game window with minimal lag.
        self._update_actions_from_recognition(context)

        buttons = context.get("buttons", [])
        decision = context.get("last_decision")
        self.me_intent_lbl.setText("我方动作: " + self._format_my_intent(decision, buttons))
