"""Calling-phase information panel."""

from __future__ import annotations

from typing import Any, Dict, List

from PyQt5.QtCore import pyqtSlot
from PyQt5.QtWidgets import QGridLayout, QGroupBox, QLabel, QVBoxLayout


class CallingInfoPanel(QGroupBox):
    """Shows bidding score/recommendation beside game preview."""

    _BUTTON_CN = {
        "call_landlord": "叫地主",
        "no_call": "不叫",
        "rob_landlord": "抢地主",
        "no_rob": "不抢",
        "no_double": "不加倍",
        "double": "加倍",
        "super_double": "超级加倍",
        "play": "出牌",
        "pass": "不出",
        "yaobuqi": "要不起",
    }

    def __init__(self, parent=None):
        super().__init__("手牌分析", parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 16, 12, 12)
        root.setSpacing(10)

        self.phase_lbl = QLabel("阶段: -")
        self.phase_lbl.setStyleSheet("font-size: 20px; font-weight: bold; color: #e8e8e8;")
        root.addWidget(self.phase_lbl)

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        root.addLayout(grid)

        self.score_lbl = QLabel("-")
        self.suggest_lbl = QLabel("-")
        self.source_lbl = QLabel("-")
        self._cached_score_text = "-"
        self._cached_source_text = "-"

        key_style = "font-size: 16px; color: #bdbdbd;"
        val_style = "font-size: 18px; color: #ffffff; font-weight: bold;"

        for idx, (key, value) in enumerate(
            (
                ("手牌评分:", self.score_lbl),
                ("建议:", self.suggest_lbl),
                ("来源:", self.source_lbl),
            )
        ):
            key_lbl = QLabel(key)
            key_lbl.setStyleSheet(key_style)
            value.setStyleSheet(val_style)
            value.setWordWrap(True)
            grid.addWidget(key_lbl, idx, 0)
            grid.addWidget(value, idx, 1)

        self.manual_tip_lbl = QLabel("手动模式提示：等待建议后按提示点击")
        self.manual_tip_lbl.setStyleSheet("font-size: 15px; color: #8f8f8f;")
        self.manual_tip_lbl.setWordWrap(True)
        root.addWidget(self.manual_tip_lbl)
        root.addStretch(1)

    @staticmethod
    def _phase_text(phase: str) -> str:
        mapping = {
            "waiting": "等待开始",
            "calling": "叫牌阶段",
            "playing": "出牌阶段",
            "game_over": "结算阶段",
            "error": "异常",
        }
        return mapping.get(phase, phase or "-")

    @staticmethod
    def _suggestion_from_decision(decision: Dict[str, Any]) -> str:
        action = str(decision.get("action", "")).strip().lower()
        if action != "call":
            return "-"
        call_value = bool(decision.get("value", False))
        level = int(decision.get("bid_level", 0) or 0)
        if not call_value or level <= 0:
            return "不叫/不抢"
        if level == 1:
            return "叫/抢地主"
        if level == 2:
            return "叫/抢 + 加倍"
        return "叫/抢 + 超级加倍"

    @classmethod
    def _button_text(cls, name: str) -> str:
        btn = str(name or "").strip().lower()
        return cls._BUTTON_CN.get(btn, btn)

    @staticmethod
    def _first_visible(buttons: object, candidates: List[str]) -> str:
        if not isinstance(buttons, list):
            return ""
        visible = {str(btn).strip().lower() for btn in buttons}
        for candidate in candidates:
            key = str(candidate).strip().lower()
            if key in visible:
                return key
        return ""

    def _manual_hint_text(self, context: Dict[str, Any]) -> str:
        if not bool(context.get("analysis_manual_mode", False)):
            return "自动模式：由系统自动点击按钮。"

        decision = context.get("last_decision")
        if not isinstance(decision, dict):
            return "手动模式：等待建议后按提示点击按钮。"

        action = str(decision.get("action", "")).strip().lower()
        buttons = context.get("buttons", [])
        if action == "call":
            call_value = bool(decision.get("value", False))
            level = int(decision.get("bid_level", 0) or 0)
            if call_value and level >= 1:
                target = self._first_visible(buttons, ["rob_landlord", "call_landlord"])
                if target:
                    return f"手动模式：请点击【{self._button_text(target)}】。"

                if level >= 3:
                    dbl_candidates = ["super_double", "double", "no_double"]
                elif level == 2:
                    dbl_candidates = ["double", "super_double", "no_double"]
                else:
                    dbl_candidates = ["no_double", "double", "super_double"]
                target = self._first_visible(buttons, dbl_candidates)
                if target:
                    return f"手动模式：请点击【{self._button_text(target)}】。"
                return "手动模式：先点叫/抢地主，若进入加倍阶段再按建议点加倍按钮。"

            target = self._first_visible(buttons, ["no_rob", "no_call"])
            if target:
                return f"手动模式：请点击【{self._button_text(target)}】。"
            return "手动模式：请点击【不叫】或【不抢】。"

        if action == "play":
            cards = decision.get("cards", [])
            if isinstance(cards, list) and cards:
                cards_text = " ".join(str(card) for card in cards)
                return f"手动模式：先选牌 {cards_text}，再点【出牌】。"
            target = self._first_visible(buttons, ["play"])
            if target:
                return f"手动模式：请点击【{self._button_text(target)}】。"
            return "手动模式：请点击【出牌】。"

        if action == "pass":
            target = self._first_visible(buttons, ["yaobuqi", "pass"])
            if target:
                return f"手动模式：请点击【{self._button_text(target)}】。"
            return "手动模式：请点击【不出】或【要不起】。"

        return "手动模式：按当前建议执行对应按钮。"

    @pyqtSlot(dict)
    def update_state(self, context: Dict[str, Any]) -> None:
        if not isinstance(context, dict):
            return
        phase = str(context.get("phase", "")).strip().lower()
        self.phase_lbl.setText(f"阶段: {self._phase_text(phase)}")

        history = context.get("played_history", [])
        if (
            phase == "calling"
            and isinstance(history, list)
            and len(history) == 0
            and not isinstance(context.get("analysis_bid_score"), (int, float))
        ):
            self._cached_score_text = "-"
            self._cached_source_text = "-"

        bid_score = context.get("analysis_bid_score")
        if isinstance(bid_score, (int, float)):
            self._cached_score_text = f"{float(bid_score):.3f}"

        hand_count = int(context.get("analysis_score_hand_count", 0) or 0)
        role = str(context.get("my_position", "")).strip().lower()
        if role == "landlord":
            self._cached_source_text = "20张"
        elif role in {"landlord_up", "landlord_down"}:
            self._cached_source_text = "17张"
        elif hand_count in {17, 20}:
            self._cached_source_text = f"{hand_count}张"

        self.score_lbl.setText(self._cached_score_text)
        self.source_lbl.setText(self._cached_source_text)

        if phase == "calling":
            suggestion = str(context.get("analysis_bid_suggestion", "")).strip()
            if not suggestion:
                decision = context.get("last_decision")
                suggestion = (
                    self._suggestion_from_decision(decision)
                    if isinstance(decision, dict)
                    else "-"
                )
            self.suggest_lbl.setText(suggestion or "-")
        else:
            # Keep score in-game; clear recommendation after calling stage.
            self.suggest_lbl.setText("-")

        self.manual_tip_lbl.setText(self._manual_hint_text(context))
