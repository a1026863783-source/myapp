"""Input automation controller for card and button actions."""

from __future__ import annotations

from collections import Counter
from itertools import combinations
import logging
import random
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

try:
    import win32con
    import win32gui
except Exception as exc:  # pragma: no cover - environment dependent
    win32con = None
    win32gui = None
    _win32_import_error = exc
else:  # pragma: no cover - environment dependent
    _win32_import_error = None


PLAY_PHASE_BUTTONS = {"play", "pass", "yaobuqi"}
CALL_PHASE_BUTTONS = {"call_landlord", "no_call", "rob_landlord", "no_rob"}
DOUBLE_PHASE_BUTTONS = {"no_double", "double", "super_double"}
JOKER_EXCLUDED_RANKS = {
    "小王",
    "大王",
    "X",
    "D",
    "B",
    "R",
    "SMALL_JOKER",
    "BIG_JOKER",
    "SMALLJOKER",
    "BIGJOKER",
}


class ActionController:
    """Executes window-message based actions without moving system cursor."""

    def __init__(
        self,
        window_manager,
        recognizer,
        config: dict,
        on_state_observed: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.window_mgr = window_manager
        self.recognizer = recognizer
        self.config = config
        self.on_state_observed = on_state_observed
        self.logger = logging.getLogger(__name__)

        op_cfg = config["operation"]
        self.delay_min = float(op_cfg["click_delay_min"])
        self.delay_max = float(op_cfg["click_delay_max"])
        self.random_offset = int(op_cfg["random_offset"])
        self.card_click_jitter = max(0, int(op_cfg.get("card_click_jitter", 0)))
        self.card_click_x_offset = int(op_cfg.get("card_click_x_offset", 0))
        self.card_click_y_offset = int(op_cfg.get("card_click_y_offset", 0))
        self.card_slot_click_ratio = float(op_cfg.get("card_slot_click_ratio", 0.56))
        self.card_slot_click_ratio = min(max(self.card_slot_click_ratio, 0.45), 0.72)
        self.card_anchor_blend = float(op_cfg.get("card_anchor_blend", 0.65))
        self.card_anchor_blend = min(max(self.card_anchor_blend, 0.0), 1.0)
        self.card_min_gap = max(10, int(op_cfg.get("card_slot_min_gap", 24)))
        self.card_selection_dedup_x = max(4, int(op_cfg.get("card_selection_dedup_x", 10)))
        self.card_selection_min_dist_same_rank = max(
            4,
            int(
                op_cfg.get(
                    "card_selection_min_dist_same_rank",
                    max(6, self.card_min_gap // 3),
                )
            ),
        )
        self.selection_verify_min_raise = max(6, int(op_cfg.get("selection_verify_min_raise", 12)))
        # Effective y-offset threshold (pixels) for raised-card detection.
        # Keep configurable so different clients/resolutions can tune quickly.
        self.selection_verify_raise_threshold_px = max(
            1,
            int(op_cfg.get("selection_verify_raise_threshold_px", 4)),
        )
        self.selection_verify_enabled = bool(op_cfg.get("selection_verify_enabled", True))
        self.incremental_selection_enabled = bool(op_cfg.get("incremental_selection_enabled", True))
        self.incremental_selection_max_steps = max(
            2,
            int(op_cfg.get("incremental_selection_max_steps", 8)),
        )
        self.incremental_selection_poll_delay = max(
            0.0,
            float(op_cfg.get("incremental_selection_poll_delay", 0.01)),
        )
        self.incremental_fast_subset_threshold = float(
            op_cfg.get("incremental_fast_subset_threshold", 0.72)
        )
        # Conservative default: do not trust game auto-prediction as "already selected".
        # It can cause false positives and repeated play-button failures on some clients.
        self.enable_prediction_shortcut = bool(
            op_cfg.get("enable_prediction_shortcut", False)
        )
        # Joker special rules are intentionally disabled.
        # Keep this attribute for backward compatibility with older config/tests.
        self.enable_joker_special_rules = False

        self.button_retry = int(op_cfg.get("button_retry", 3))
        self.action_retry_max = int(op_cfg.get("action_retry_max", 2))
        self.button_retry_delay = max(0.0, float(op_cfg.get("button_retry_delay", 0.18)))
        self.action_retry_delay = max(0.0, float(op_cfg.get("action_retry_delay", 0.15)))
        self.card_click_interval = max(0.0, float(op_cfg.get("card_click_interval", 0.06)))
        self.post_select_play_delay = max(0.0, float(op_cfg.get("post_select_play_delay", 0.10)))
        self.post_call_settle_delay = max(0.0, float(op_cfg.get("post_call_settle_delay", 0.08)))
        self.double_stage_wait_timeout = max(
            0.1,
            float(op_cfg.get("double_stage_wait_timeout", 0.45)),
        )
        self.double_stage_poll_interval = max(
            0.02,
            float(op_cfg.get("double_stage_poll_interval", 0.05)),
        )

        self.verify_enabled = bool(op_cfg.get("verify_enabled", True))
        self.verify_timeout = float(op_cfg.get("verify_timeout", 1.5))
        self.verify_poll_interval = float(op_cfg.get("verify_poll_interval", 0.2))
        self.verify_min_hand_drop = int(op_cfg.get("verify_min_hand_drop", 1))

        if win32con is None or win32gui is None:
            raise RuntimeError(
                f"pywin32 不可用，无法执行窗口消息点击: {_win32_import_error}"
            )

    @staticmethod
    def _make_lparam(x: int, y: int) -> int:
        """Build LPARAM from client coordinates."""
        return ((int(y) & 0xFFFF) << 16) | (int(x) & 0xFFFF)

    def _window_to_client(self, window_x: int, window_y: int) -> Tuple[int, int]:
        """Convert window-local coords to client-area coords."""
        hwnd = getattr(self.window_mgr, "hwnd", None)
        if not hwnd:
            raise RuntimeError("窗口句柄无效，无法发送点击消息")
        screen_x, screen_y = self.window_mgr.window_to_screen(int(window_x), int(window_y))
        client_x, client_y = win32gui.ScreenToClient(hwnd, (int(screen_x), int(screen_y)))
        return int(client_x), int(client_y)

    def _click_position(
        self,
        window_x: int,
        window_y: int,
        jitter_radius: Optional[int] = None,
    ) -> None:
        """Send a left-click to window coordinates via Win32 messages."""
        radius = self.random_offset if jitter_radius is None else max(0, int(jitter_radius))
        if radius > 0:
            jitter_x = int(window_x) + random.randint(-radius, radius)
            jitter_y = int(window_y) + random.randint(-radius, radius)
        else:
            jitter_x = int(window_x)
            jitter_y = int(window_y)
        client_x, client_y = self._window_to_client(jitter_x, jitter_y)
        lparam = self._make_lparam(client_x, client_y)
        hwnd = self.window_mgr.hwnd
        if not hwnd:
            raise RuntimeError("窗口句柄无效，无法发送点击消息")

        win32gui.PostMessage(hwnd, win32con.WM_MOUSEMOVE, 0, lparam)
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONDOWN, win32con.MK_LBUTTON, lparam)
        time.sleep(random.uniform(0.01, 0.03))
        win32gui.PostMessage(hwnd, win32con.WM_LBUTTONUP, 0, lparam)
        time.sleep(random.uniform(self.delay_min, self.delay_max))

    def _safe_get_state(self, mode: str = "full") -> Dict[str, Any]:
        """Read recognizer state without propagating transient errors."""
        try:
            try:
                state = self.recognizer.get_current_state(mode=mode)
            except TypeError:
                # Backward-compatible for lightweight test doubles.
                state = self.recognizer.get_current_state()

            callback = getattr(self, "on_state_observed", None)
            if callable(callback):
                try:
                    callback(state)
                except Exception:
                    pass
            return state
        except Exception as exc:
            self.logger.warning("状态读取失败，跳过本次核验采样: %s", exc)
            return {}

    def _safe_get_state_mode(self, mode: str) -> Dict[str, Any]:
        """Call _safe_get_state with compatibility for monkeypatched test doubles."""
        try:
            return self._safe_get_state(mode)
        except TypeError:
            return self._safe_get_state()

    def _wait_until(self, predicate, timeout: Optional[float] = None, mode: str = "full") -> bool:
        """Poll recognizer state until predicate is true or timeout reached."""
        timeout_sec = self.verify_timeout if timeout is None else timeout
        timeout_sec = max(timeout_sec, 0.0)
        deadline = time.time() + timeout_sec

        while True:
            state = self._safe_get_state_mode(mode)
            if predicate(state):
                return True

            if time.time() >= deadline:
                return False

            time.sleep(max(self.verify_poll_interval, 0.0))

    @staticmethod
    def _buttons_set(state: Dict[str, Any]) -> Set[str]:
        buttons = state.get("buttons", [])
        return set(buttons) if isinstance(buttons, list) else set()

    @staticmethod
    def _hand_count(state: Dict[str, Any]) -> Optional[int]:
        hand = state.get("hand_cards")
        return len(hand) if isinstance(hand, list) else None

    @staticmethod
    def _cards_counter(cards: List[str]) -> Counter:
        return Counter(str(c) for c in cards if str(c).strip())

    @staticmethod
    def _normalize_joker_rank(token: object) -> str:
        text = str(token).strip()
        if not text:
            return ""
        text_u = text.upper()
        if text in {"小王"} or text_u in {"X", "B", "SMALL_JOKER", "SMALLJOKER"}:
            return "小王"
        if text in {"大王"} or text_u in {"D", "R", "BIG_JOKER", "BIGJOKER"}:
            return "大王"
        return ""

    @staticmethod
    def _ordered_cards(cards: List[Dict]) -> List[Dict]:
        return sorted(
            [card for card in cards if isinstance(card, dict) and "position" in card],
            key=lambda c: float(c["position"][0]),
        )

    def _dedupe_hand_cards_for_selection(self, cards: List[Dict]) -> List[Dict]:
        """Drop near-duplicate detections of the same rank to avoid double-click toggles."""
        ordered = self._ordered_cards(cards)
        if not ordered:
            return []

        deduped: List[Dict] = []
        for card in ordered:
            if not deduped:
                deduped.append(card)
                continue

            prev = deduped[-1]
            same_value = str(prev.get("value", "")) == str(card.get("value", ""))
            try:
                prev_x = int(prev["position"][0])
                cur_x = int(card["position"][0])
            except Exception:
                deduped.append(card)
                continue
            if not (same_value and abs(cur_x - prev_x) <= self.card_selection_dedup_x):
                deduped.append(card)
                continue

            prev_conf = float(prev.get("confidence", 0.0) or 0.0)
            cur_conf = float(card.get("confidence", 0.0) or 0.0)
            if cur_conf > prev_conf:
                deduped[-1] = card

        return deduped

    @staticmethod
    def _card_x(card: Dict) -> int:
        return int(card.get("position", [0, 0])[0])

    def _pick_distinct_rank_cards(self, candidates: List[Dict], need_count: int) -> List[Dict]:
        """Pick cards of the same rank with best confidence/separation combo."""
        ordered = self._ordered_cards(candidates)
        if need_count <= 0:
            return []
        if len(ordered) <= need_count:
            return ordered

        best_subset: List[Dict] = []
        best_score = float("-inf")
        idx_range = list(range(len(ordered)))

        for combo in combinations(idx_range, need_count):
            subset = [ordered[idx] for idx in combo]
            xs = [self._card_x(card) for card in subset]
            conf_sum = sum(float(card.get("confidence", 0.0) or 0.0) for card in subset)

            if len(xs) >= 2:
                pair_dists = [abs(xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs))]
                min_dist = min(pair_dists)
                spread = max(xs) - min(xs)
            else:
                min_dist = self.card_selection_min_dist_same_rank
                spread = 0

            dist_penalty = 0.0
            if min_dist < self.card_selection_min_dist_same_rank:
                dist_penalty = float(self.card_selection_min_dist_same_rank - min_dist) * 200.0

            # Confidence dominates; distance/spread are tie-breakers.
            score = conf_sum * 1000.0 + float(min_dist) * 8.0 + float(spread) - dist_penalty
            if score > best_score:
                best_score = score
                best_subset = subset

        best_subset.sort(key=self._card_x)
        return best_subset[:need_count]

    def _resolve_cards_to_click(
        self,
        ordered_hand_cards: List[Dict],
        cards_to_play: List[str],
    ) -> List[Dict]:
        """Resolve target card objects from recognized hand positions."""
        need = Counter(str(card) for card in cards_to_play if str(card).strip())
        if not need:
            return []

        picked: List[Dict] = []
        for rank, count in need.items():
            candidates = [card for card in ordered_hand_cards if str(card.get("value", "")) == rank]
            if len(candidates) < count:
                return []
            chosen = self._pick_distinct_rank_cards(candidates, count)
            if len(chosen) < count:
                return []
            picked.extend(chosen)

        picked.sort(key=self._card_x)
        return picked

    def _resolve_cards_to_click_with_fallback(
        self,
        state: Dict[str, Any],
        cards_to_play: List[str],
    ) -> Tuple[List[Dict], List[Dict], str]:
        """Resolve click targets with best-effort rescans for transient OCR drops."""
        hand_positions = state.get("hand_cards_positions", [])
        ordered_hand_cards = self._dedupe_hand_cards_for_selection(hand_positions)
        cards_to_click = self._resolve_cards_to_click(ordered_hand_cards, cards_to_play)
        if len(cards_to_click) == len(cards_to_play):
            return cards_to_click, ordered_hand_cards, "state"

        refreshed_state = self._safe_get_state_mode("verify_play")
        refreshed_hand = self._dedupe_hand_cards_for_selection(
            refreshed_state.get("hand_cards_positions", [])
        )
        refreshed_click = self._resolve_cards_to_click(refreshed_hand, cards_to_play)
        if len(refreshed_click) == len(cards_to_play):
            return refreshed_click, refreshed_hand, "verify_play"

        expected_counter = self._cards_counter(cards_to_play)
        subset_cards: List[Dict] = []
        subset_ok = False
        try:
            subset_cards, subset_ok = self._snapshot_expected_cards(expected_counter)
        except Exception:
            subset_cards, subset_ok = [], False
        if subset_ok and subset_cards:
            subset_ordered = self._ordered_cards(
                self._dedupe_hand_cards_for_selection(subset_cards)
            )
            subset_click = self._resolve_cards_to_click(subset_ordered, cards_to_play)
            if len(subset_click) == len(cards_to_play):
                return subset_click, subset_ordered, "subset"

        return cards_to_click, ordered_hand_cards, "state"

    def _resolve_joker_fast_click_targets(
        self,
        cards_to_play: List[str],
        ordered_hand_cards: List[Dict],
    ) -> List[Dict]:
        """Resolve direct-click targets for joker-only plays.

        For rocket (small+big joker), click only big joker and let game auto-select
        the paired small joker.
        """
        normalized_targets: List[str] = []
        for token in cards_to_play:
            rank = self._normalize_joker_rank(token)
            if not rank:
                return []
            normalized_targets.append(rank)
        if not normalized_targets:
            return []

        target_counter = Counter(normalized_targets)
        is_rocket = (
            len(normalized_targets) == 2
            and int(target_counter.get("小王", 0)) == 1
            and int(target_counter.get("大王", 0)) == 1
        )
        if is_rocket:
            big_candidates = [
                card
                for card in ordered_hand_cards
                if self._normalize_joker_rank(card.get("value", "")) == "大王"
            ]
            if not big_candidates:
                return []
            return self._ordered_cards(big_candidates)[:1]

        picked: List[Dict] = []
        for rank_name, need_count in target_counter.items():
            candidates = [
                card
                for card in ordered_hand_cards
                if self._normalize_joker_rank(card.get("value", "")) == rank_name
            ]
            if len(candidates) < int(need_count):
                return []
            picked.extend(self._ordered_cards(candidates)[: int(need_count)])

        return self._ordered_cards(picked)

    def _infer_selected_indices_from_state(
        self,
        cards: List[Dict],
        exclude_ranks: Optional[Set[str]] = None,
    ) -> List[int]:
        """
        Infer selected cards from one state by vertical offset.

        Selected cards are typically raised (smaller y) than the baseline row.
        """
        ordered = self._ordered_cards(cards)
        if len(ordered) < 2:
            return []

        ys: List[int] = []
        for card in ordered:
            pos = card.get("position")
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                ys.append(int(pos[1]))
        if len(ys) != len(ordered):
            return []

        ys_sorted = sorted(ys)
        q3_idx = int(max(0, min(len(ys_sorted) - 1, round((len(ys_sorted) - 1) * 0.75))))
        baseline_y = ys_sorted[q3_idx]
        recognizer = getattr(self, "recognizer", None)
        is_yolo = getattr(recognizer, "card_engine", "template") == "yolo"
        raise_threshold = max(
            1,
            int(
                getattr(
                    self,
                    "selection_verify_raise_threshold_px",
                    16 if is_yolo else max(4, int(getattr(self, "selection_verify_min_raise", 12)) // 2),
                )
            ),
        )
        excluded = {str(r).strip() for r in (exclude_ranks or set()) if str(r).strip()}

        selected_indices: List[int] = []
        for idx, card in enumerate(ordered):
            if str(card.get("value", "")).strip() in excluded:
                continue
            y = ys[idx]
            if (baseline_y - int(y)) >= raise_threshold:
                selected_indices.append(idx)
        return selected_indices

    def _snapshot_expected_cards(
        self,
        expected_counter: Counter,
    ) -> Tuple[List[Dict], bool]:
        """
        Fast snapshot of only expected ranks in hand.

        This avoids a full hand OCR pass after every single click.
        """
        if not expected_counter:
            return [], True

        subset_values = [rank for rank, cnt in expected_counter.items() if int(cnt) > 0]
        if not subset_values:
            return [], True

        try:
            screenshot = self.window_mgr.capture_window()
            subset_cards = self.recognizer.recognize_hand_cards_subset(
                screenshot,
                subset_values,
                threshold=self.incremental_fast_subset_threshold,
            )
        except Exception:
            return [], False

        deduped = self._dedupe_hand_cards_for_selection(subset_cards)
        return self._ordered_cards(deduped), True

    @staticmethod
    def _selected_counter_from_missing_presence(
        baseline_counter: Counter,
        expected_counter: Counter,
        visible_counter: Counter,
    ) -> Counter:
        """
        Infer selected target cards by disappearance from hand region.

        Rule: if target rank count drops in current hand snapshot, the missing copies
        are treated as raised/selected.
        """
        selected = Counter()
        for rank, need in expected_counter.items():
            base_cnt = int(baseline_counter.get(rank, 0))
            remain_cnt = int(visible_counter.get(rank, 0))
            missing_cnt = max(0, base_cnt - remain_cnt)
            if missing_cnt > 0:
                selected[rank] = min(int(need), missing_cnt)
        return selected

    def _compute_baseline_y(self, cards: List[Dict]) -> Optional[float]:
        """Compute baseline y for hand cards (Q3 of y values).

        When no cards are raised, Q3 is a robust estimate of the normal row.
        """
        ys: List[int] = []
        for card in cards:
            pos = card.get("position")
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                ys.append(int(pos[1]))
        if len(ys) < 2:
            return None
        ys.sort()
        q3_idx = int(max(0, min(len(ys) - 1, round((len(ys) - 1) * 0.75))))
        return float(ys[q3_idx])

    def _selected_counter_from_y_offset(
        self,
        visible_cards: List[Dict],
        expected_counter: Counter,
        baseline_y: float,
        exclude_ranks: Optional[Set[str]] = None,
    ) -> Counter:
        """Infer selected target cards by vertical y-offset from baseline.

        Cards whose center y is significantly above *baseline_y* (smaller y
        value in screen coords) are considered raised / selected.
        """
        excluded = {str(r).strip() for r in (exclude_ranks or set()) if str(r).strip()}
        recognizer = getattr(self, "recognizer", None)
        is_yolo = getattr(recognizer, "card_engine", "template") == "yolo"
        raise_threshold = max(
            1,
            int(
                getattr(
                    self,
                    "selection_verify_raise_threshold_px",
                    16 if is_yolo else max(4, int(getattr(self, "selection_verify_min_raise", 12)) // 2),
                )
            ),
        )
        selected: Counter = Counter()
        for card in visible_cards:
            value = str(card.get("value", ""))
            if value not in expected_counter:
                continue
            if value in excluded:
                continue
            pos = card.get("position")
            if not isinstance(pos, (list, tuple)) or len(pos) < 2:
                continue
            cy = int(pos[1])
            if (baseline_y - cy) >= raise_threshold:
                if selected.get(value, 0) < int(expected_counter[value]):
                    selected[value] += 1
        return selected

    def _filter_non_raised(
        self,
        cards: List[Dict],
        baseline_y: float,
    ) -> List[Dict]:
        """Return only cards at the baseline row (not raised)."""
        recognizer = getattr(self, "recognizer", None)
        is_yolo = getattr(recognizer, "card_engine", "template") == "yolo"
        raise_threshold = max(
            1,
            int(
                getattr(
                    self,
                    "selection_verify_raise_threshold_px",
                    16 if is_yolo else max(4, int(getattr(self, "selection_verify_min_raise", 12)) // 2),
                )
            ),
        )
        return [
            c for c in cards
            if baseline_y - int(c.get("position", [0, 0])[1]) < raise_threshold
        ]

    def _detect_all_raised_cards(
        self,
        cards: List[Dict],
        baseline_y: float,
    ) -> List[Dict]:
        """Return all cards whose centre-y is raised above baseline."""
        recognizer = getattr(self, "recognizer", None)
        is_yolo = getattr(recognizer, "card_engine", "template") == "yolo"
        # Configured threshold for normal cards
        base_threshold = max(
            1,
            int(
                getattr(
                    self,
                    "selection_verify_raise_threshold_px",
                    16 if is_yolo else max(4, int(getattr(self, "selection_verify_min_raise", 12)) // 2),
                )
            ),
        )
        raised: List[Dict] = []
        if cards and len(cards) > 0:
            self.logger.warning(
                "YOLO抖动查探(WARNING): baseline_y=%.1f, th=%.1f, cards=%s",
                baseline_y, base_threshold,
                [(c.get("value"), c.get("position")) for c in cards]
            )
        for c in cards:
            pos = c.get("position")
            if not isinstance(pos, (list, tuple)) or len(pos) < 2:
                continue
            if self._normalize_joker_rank(c.get("value", "")):
                continue

            if (baseline_y - int(pos[1])) >= base_threshold:
                raised.append(c)
        return raised

    def _deselect_unwanted_raises(
        self,
        visible_hand_cards: List[Dict],
        expected_counter: Counter,
        baseline_y: float,
    ) -> int:
        """Click-deselect cards raised by game prediction but not in AI target.

        Returns the number of cards deselected.
        """
        raised = self._detect_all_raised_cards(visible_hand_cards, baseline_y)
        if not raised:
            return 0

        # Count how many of each raised rank the AI actually needs.
        raised_counter: Counter = Counter()
        for c in raised:
            raised_counter[str(c.get("value", ""))] += 1

        # Identify excess: raised but not (fully) wanted by AI.
        unwanted: List[Dict] = []
        kept_counter: Counter = Counter()
        # Sort by x descending so we deselect from right to left (stable).
        for c in sorted(raised, key=lambda c: int(c.get("position", [0, 0])[0]), reverse=True):
            rank = str(c.get("value", ""))
            needed = int(expected_counter.get(rank, 0))
            already_kept = int(kept_counter.get(rank, 0))
            if already_kept < needed:
                kept_counter[rank] += 1
            else:
                unwanted.append(c)

        if not unwanted:
            return 0

        self.logger.info(
            "复位 %d 张游戏多余预测牌: %s",
            len(unwanted),
            [str(c.get("value", "")) for c in unwanted],
        )
        card_click_interval = max(0.0, float(getattr(self, "card_click_interval", 0.06)))
        ordered_hand = self._ordered_cards(visible_hand_cards)
        hand_index_by_id = {id(card): idx for idx, card in enumerate(ordered_hand)}
        for c in unwanted:
            window_x = self._compute_slot_click_x(c, ordered_hand, hand_index_by_id)
            window_y = int(c["position"][1]) + self.card_click_y_offset
            self._click_position(
                int(window_x),
                int(window_y),
                jitter_radius=self.card_click_jitter,
            )
            if card_click_interval > 0:
                time.sleep(card_click_interval)
        return len(unwanted)

    @staticmethod
    def _resolve_missing_targets_by_counter(
        source_cards: List[Dict],
        missing_counter: Counter,
        preferred_order: List[str],
    ) -> List[Dict]:
        """Resolve cards to click for still-missing targets from current visible cards."""
        if not source_cards or not missing_counter:
            return []

        need = Counter({k: int(v) for k, v in missing_counter.items() if int(v) > 0})
        if not need:
            return []

        picked: List[Dict] = []
        used_indices: Set[int] = set()

        for rank in preferred_order:
            if need.get(rank, 0) <= 0:
                continue
            for idx, card in enumerate(source_cards):
                if idx in used_indices:
                    continue
                value = str(card.get("value", "")).strip()
                if value != rank:
                    continue
                picked.append(card)
                used_indices.add(idx)
                need[rank] -= 1
                break

        if any(cnt > 0 for cnt in need.values()):
            return []
        picked.sort(key=lambda c: int(c.get("position", [0, 0])[0]))
        return picked

    def _select_cards_incremental(
        self,
        cards_to_play: List[str],
        ordered_hand_cards: List[Dict],
    ) -> Tuple[bool, List[Dict], List[int], Counter]:
        """
        Click one missing card at a time and re-check raised cards after each click.

        This prevents auto-complete from being toggled off by redundant second clicks.

        Strategy selection
        ------------------
        * **Template matching** – raised cards leave the ROI and "disappear",
          so we count the *drop* in visible copies (disappearance counting).
        * **KNN** – recognition is strong enough to detect partially-visible
          raised cards, so disappearance counting fails.  Instead we compare
          each card's centre-y against a baseline to detect elevation.

        Game auto-prediction handling
        -----------------------------
        After each click the game may auto-raise additional cards (predicted
        combination).  This method:
        1. Detects ALL raised cards (not just target ranks).
        2. If the raised set exactly matches the AI target → early-complete.
        3. If excess cards are raised → deselect the unwanted ones.
        4. If a target card was already raised by game prediction → skip it.
        """
        expected_counter = self._cards_counter(cards_to_play)
        if not expected_counter:
            return True, ordered_hand_cards, [], Counter()

        ordered_cards = self._ordered_cards(ordered_hand_cards)
        baseline_counter = self._cards_counter([str(c.get("value", "")) for c in ordered_cards])
        if any(int(baseline_counter.get(rank, 0)) < int(cnt) for rank, cnt in expected_counter.items()):
            return False, ordered_cards, [], Counter()

        # Decide strategy: y-offset for contour+ML engines (KNN/CNN),
        # disappearance for pure template mode.
        recognizer = getattr(self, "recognizer", None)
        use_y_offset = getattr(recognizer, "card_engine", "template") in {"knn", "cnn", "yolo"}
        # IMPORTANT: freeze baseline_y from the initial hand snapshot so that
        # game auto-raises do not shift the baseline upward and cause
        # subsequent raises to be undetected (toggle bug root cause).
        baseline_y = self._compute_baseline_y(ordered_cards) if use_y_offset else None
        excluded_y_ranks = {
            rank
            for rank in expected_counter
            if self._normalize_joker_rank(rank)
        }
        clicked_counter: Counter = Counter()

        # -- helper closures for the two strategies --
        def _infer_selected(cards_list: List[Dict]) -> Counter:
            """Pick strategy to infer selected counter from visible cards."""
            if use_y_offset and baseline_y is not None:
                selected = self._selected_counter_from_y_offset(
                    cards_list, expected_counter, baseline_y,
                    exclude_ranks=excluded_y_ranks,
                )
                if excluded_y_ranks:
                    vis_cnt = self._cards_counter([str(c.get("value", "")) for c in cards_list])
                    selected_by_missing = self._selected_counter_from_missing_presence(
                        baseline_counter,
                        expected_counter,
                        vis_cnt,
                    )
                    for rank in excluded_y_ranks:
                        selected[rank] = max(
                            int(selected.get(rank, 0)),
                            int(selected_by_missing.get(rank, 0)),
                            min(int(clicked_counter.get(rank, 0)), int(expected_counter.get(rank, 0))),
                        )
                return selected
            vis_cnt = self._cards_counter(
                [str(c.get("value", "")) for c in cards_list]
            )
            return self._selected_counter_from_missing_presence(
                baseline_counter, expected_counter, vis_cnt,
            )

        def _infer_all_raised(cards_list: List[Dict]) -> Counter:
            """Count ALL raised cards (regardless of whether they are targets)."""
            if not (use_y_offset and baseline_y is not None):
                return Counter()
            raised = self._detect_all_raised_cards(cards_list, baseline_y)
            return self._cards_counter([str(c.get("value", "")) for c in raised])

        def _pick_source(visible: List[Dict]) -> List[Dict]:
            """Choose clickable source cards (exclude already-raised in KNN)."""
            if use_y_offset and baseline_y is not None and visible:
                non_raised = self._filter_non_raised(visible, baseline_y)
                return non_raised if non_raised else visible
            return visible if visible else ordered_cards

        selected_indices: List[int] = []
        visible_expected_cards, observed_ok = self._snapshot_expected_cards(expected_counter)
        selected_counter = _infer_selected(visible_expected_cards) if observed_ok else Counter()

        if selected_counter == expected_counter:
            return True, ordered_cards, selected_indices, selected_counter

        max_steps = max(
            3,
            min(
                self.incremental_selection_max_steps,
                int(len(cards_to_play)) * 4 + 2,
            ),
        )
        recent_clicked_positions: List[Tuple[str, int]] = []
        for _ in range(max_steps):
            missing_counter = expected_counter - selected_counter
            if not missing_counter:
                return True, ordered_cards, selected_indices, selected_counter

            source_cards = _pick_source(visible_expected_cards)
            missing_targets = self._resolve_missing_targets_by_counter(
                source_cards,
                missing_counter,
                cards_to_play,
            )
            if not missing_targets and source_cards is not ordered_cards:
                missing_targets = self._resolve_missing_targets_by_counter(
                    ordered_cards,
                    missing_counter,
                    cards_to_play,
                )
            if not missing_targets:
                break

            next_target = missing_targets[0]
            clicked_rank = str(next_target.get("value", "")).strip()
            clicked_x: Optional[int] = None
            try:
                clicked_x = int(next_target.get("position", [0, 0])[0])
            except Exception:
                clicked_x = None

            if clicked_rank and clicked_x is not None and recent_clicked_positions:
                dedup_x = max(1, int(getattr(self, "card_selection_dedup_x", 10)))
                repeated_same_candidate = any(
                    (r == clicked_rank) and (abs(clicked_x - prev_x) <= dedup_x)
                    for r, prev_x in recent_clicked_positions
                )
                if repeated_same_candidate:
                    # Avoid toggling the same slot on transient y-offset misses.
                    # Guard covers both single-count and multi-count ranks.
                    if int(clicked_counter.get(clicked_rank, 0)) >= int(expected_counter.get(clicked_rank, 0)):
                        selected_counter[clicked_rank] = max(
                            int(selected_counter.get(clicked_rank, 0)),
                            int(expected_counter.get(clicked_rank, 0)),
                        )
                        if selected_counter == expected_counter:
                            return True, ordered_cards, selected_indices, selected_counter
                        continue
                    # For multi-count ranks where we haven't clicked enough yet,
                    # skip this exact position but don't break the loop.
                    continue

            self.click_cards([next_target], all_hand_cards=source_cards)
            if clicked_rank:
                clicked_counter[clicked_rank] += 1
            if clicked_rank and clicked_x is not None:
                recent_clicked_positions.append((clicked_rank, clicked_x))
            if self.incremental_selection_poll_delay > 0:
                time.sleep(self.incremental_selection_poll_delay)

            # -- Post-click: scan full hand to detect game auto-raises --
            refreshed_state = self._safe_get_state_mode("verify_play")
            refreshed_cards = self._dedupe_hand_cards_for_selection(
                refreshed_state.get("hand_cards_positions", [])
            )
            if refreshed_cards:
                # Check ALL raised cards (game auto-prediction awareness).
                if use_y_offset and baseline_y is not None:
                    all_raised_counter = _infer_all_raised(refreshed_cards)
                    if all_raised_counter:
                        # ── Early-complete: game prediction exactly matches AI target ──
                        if self.enable_prediction_shortcut and all_raised_counter == expected_counter:
                            self.logger.info(
                                "游戏预测完全匹配AI目标，跳过剩余点击: %s",
                                list(expected_counter.elements()),
                            )
                            return True, ordered_cards, selected_indices, expected_counter

                        # ── Deselect unwanted raises ──
                        excess = all_raised_counter - expected_counter
                        if excess:
                            num_deselected = self._deselect_unwanted_raises(
                                refreshed_cards,
                                expected_counter,
                                baseline_y,
                            )
                            if num_deselected > 0:
                                # Re-scan after deselecting.
                                if self.incremental_selection_poll_delay > 0:
                                    time.sleep(self.incremental_selection_poll_delay)
                                refreshed_state = self._safe_get_state_mode("verify_play")
                                refreshed_cards = self._dedupe_hand_cards_for_selection(
                                    refreshed_state.get("hand_cards_positions", [])
                                )

                # Update selected counter from refreshed cards.
                if refreshed_cards:
                    selected_counter = _infer_selected(refreshed_cards)
                    visible_expected_cards = [
                        c for c in refreshed_cards if str(c.get("value", "")) in expected_counter
                    ]
                else:
                    selected_counter = Counter()
            else:
                # Lightweight fallback: snapshot only expected ranks.
                visible_expected_cards, observed_ok = self._snapshot_expected_cards(expected_counter)
                if observed_ok:
                    selected_counter = _infer_selected(visible_expected_cards)
                else:
                    selected_counter = Counter()

            if selected_counter == expected_counter:
                return True, ordered_cards, selected_indices, selected_counter

        return selected_counter == expected_counter, ordered_cards, selected_indices, selected_counter

    def _compute_slot_click_x(
        self,
        card: Dict,
        ordered_hand: List[Dict],
        hand_index_by_id: Dict[int, int],
    ) -> int:
        """Compute stable click x for one card.

        Anchor-first strategy is more stable for dense overlapping hand cards.
        """
        anchor_x = int(card["position"][0])
        idx = hand_index_by_id.get(id(card))
        if idx is None or (not ordered_hand):
            return anchor_x + self.card_click_x_offset

        left_gap = None
        right_gap = None
        if idx > 0:
            try:
                left_gap = abs(anchor_x - int(ordered_hand[idx - 1]["position"][0]))
            except Exception:
                left_gap = None
        if idx + 1 < len(ordered_hand):
            try:
                right_gap = abs(int(ordered_hand[idx + 1]["position"][0]) - anchor_x)
            except Exception:
                right_gap = None

        neighbor_gaps = [g for g in (left_gap, right_gap) if isinstance(g, int) and g > 0]
        slot_gap = max(self.card_min_gap, min(neighbor_gaps) if neighbor_gaps else self.card_min_gap)
        slot_target_x = anchor_x + int(round(float(slot_gap) * float(self.card_slot_click_ratio)))
        blended_x = int(
            round(
                float(anchor_x) * float(self.card_anchor_blend)
                + float(slot_target_x) * (1.0 - float(self.card_anchor_blend))
            )
        )

        if right_gap is not None and right_gap > 0 and idx + 1 < len(ordered_hand):
            right_x = int(ordered_hand[idx + 1]["position"][0])
            max_x = max(anchor_x, right_x - max(2, int(right_gap * 0.20)))
            blended_x = min(blended_x, max_x)

        return int(blended_x + self.card_click_x_offset)

    def _toggle_cards_by_indices(
        self,
        before_cards: List[Dict],
        selected_indices: List[int],
    ) -> None:
        """Toggle currently selected cards off to recover before retry."""
        before_ordered = self._ordered_cards(before_cards)
        if not before_ordered or not selected_indices:
            return

        hand_index_by_id = {id(card): idx for idx, card in enumerate(before_ordered)}
        # Toggle from right to left to avoid accidental overlap toggles.
        for idx in sorted(set(selected_indices), reverse=True):
            if idx < 0 or idx >= len(before_ordered):
                continue
            card = before_ordered[idx]
            window_x = self._compute_slot_click_x(card, before_ordered, hand_index_by_id)
            window_y = int(card["position"][1]) + self.card_click_y_offset
            self._click_position(
                int(window_x),
                int(window_y),
                jitter_radius=self.card_click_jitter,
            )

    def _clear_selected_cards_if_any(self) -> None:
        """Best-effort cleanup of residual raised cards after failed play attempts."""
        state = self._safe_get_state_mode("verify_play")
        cards = self._dedupe_hand_cards_for_selection(state.get("hand_cards_positions", []))
        if not cards:
            return
        exclude_ranks = set(JOKER_EXCLUDED_RANKS)
        selected_indices = self._infer_selected_indices_from_state(
            cards,
            exclude_ranks=exclude_ranks,
        )
        if not selected_indices:
            return
        self.logger.info("清理残留选中牌: %d张", len(selected_indices))
        self._toggle_cards_by_indices(cards, selected_indices)

    def verify_action(
        self,
        expected: str,
        before_state: Optional[Dict[str, Any]] = None,
        cards_to_play: Optional[List[str]] = None,
    ) -> bool:
        """Verify action result using post-click state polling."""
        if not self.verify_enabled:
            return True

        baseline = before_state or self._safe_get_state()

        if expected == "play":
            return self._verify_play_result(baseline, cards_to_play or [])
        if expected == "pass":
            return self._verify_pass_result(baseline)
        if expected == "call":
            return self._verify_call_result(baseline)

        self.logger.warning("未知核验类型: %s，默认跳过", expected)
        return True

    def _verify_play_result(self, before_state: Dict[str, Any], cards_to_play: List[str]) -> bool:
        before_buttons = self._buttons_set(before_state)
        before_hand_count = self._hand_count(before_state)
        before_turn = before_state.get("turn_indicator")

        can_button_verify = bool(before_buttons & PLAY_PHASE_BUTTONS)
        can_hand_verify = bool(cards_to_play) and before_hand_count is not None and before_hand_count > 0
        can_turn_verify = before_turn == "my_turn"

        if not can_button_verify and not can_hand_verify and not can_turn_verify:
            self.logger.warning("无法可靠核验出牌结果（缺少可观测信号），跳过")
            return True

        required_drop = max(1, min(len(cards_to_play), max(self.verify_min_hand_drop, 1)))

        def predicate(state: Dict[str, Any]) -> bool:
            buttons = self._buttons_set(state)
            has_button_obs = "buttons" in state and isinstance(state.get("buttons"), list)
            has_turn_obs = "turn_indicator" in state
            button_done = (
                can_button_verify
                and has_button_obs
                and not (buttons & PLAY_PHASE_BUTTONS)
            )

            hand_done = False
            if can_hand_verify:
                current_hand_count = self._hand_count(state)
                if current_hand_count is not None and before_hand_count is not None:
                    hand_done = before_hand_count - current_hand_count >= required_drop
            turn_done = (
                can_turn_verify
                and has_turn_obs
                and state.get("turn_indicator") != "my_turn"
            )
            # When button observability exists, prioritize button disappearance.
            # This avoids false positives caused by temporary hand OCR drops after
            # selecting cards but before a successful "play" click.
            if can_button_verify and has_button_obs:
                return button_done or turn_done
            return button_done or hand_done or turn_done

        # When button observability exists, avoid expensive hand-recognition polling.
        verify_mode = "verify" if can_button_verify else "verify_play"
        extra_timeout = 0.0
        if len(cards_to_play) >= 3:
            extra_timeout = min(0.8, max(0.2, float(len(cards_to_play)) * 0.10))
        verified = self._wait_until(
            predicate,
            timeout=max(0.0, float(self.verify_timeout) + extra_timeout),
            mode=verify_mode,
        )
        if not verified:
            self.logger.warning("出牌后核验未通过（按钮未消失且手牌数量未明显下降）")
        return verified

    def _verify_play_with_rescue_click(
        self,
        before_state: Dict[str, Any],
        cards_to_play: List[str],
    ) -> bool:
        """Verify play and perform one rescue re-click when first verification fails."""
        if self.verify_action("play", before_state, cards_to_play):
            return True

        rescue_state = self._safe_get_state_mode("verify")
        if not self._click_first_available(["play"], state=rescue_state):
            return False
        if self.verify_action("play", rescue_state, cards_to_play):
            self.logger.info("出牌成功(补点确认)")
            return True
        return False

    def _verify_pass_result(self, before_state: Dict[str, Any]) -> bool:
        before_buttons = self._buttons_set(before_state)
        before_turn = before_state.get("turn_indicator")

        can_button_verify = bool(before_buttons & PLAY_PHASE_BUTTONS)
        can_turn_verify = before_turn == "my_turn"

        if not can_button_verify and not can_turn_verify:
            self.logger.warning("无法可靠核验不出结果（缺少可观测信号），跳过")
            return True

        def predicate(state: Dict[str, Any]) -> bool:
            buttons = self._buttons_set(state)
            has_button_obs = "buttons" in state and isinstance(state.get("buttons"), list)
            has_turn_obs = "turn_indicator" in state
            button_done = (
                can_button_verify
                and has_button_obs
                and not (buttons & PLAY_PHASE_BUTTONS)
            )
            turn_done = (
                can_turn_verify
                and has_turn_obs
                and state.get("turn_indicator") != "my_turn"
            )
            return button_done or turn_done

        verified = self._wait_until(predicate, mode="verify")
        if not verified:
            self.logger.warning("不出后核验未通过（仍像是我方回合）")
        return verified

    def _verify_call_result(self, before_state: Dict[str, Any]) -> bool:
        before_buttons = self._buttons_set(before_state)
        before_turn = before_state.get("turn_indicator")

        call_buttons = CALL_PHASE_BUTTONS | DOUBLE_PHASE_BUTTONS
        can_button_verify = bool(before_buttons & call_buttons)
        can_turn_verify = before_turn == "my_turn"

        if not can_button_verify and not can_turn_verify:
            self.logger.warning("无法可靠核验叫地主结果（缺少可观测信号），跳过")
            return True

        def predicate(state: Dict[str, Any]) -> bool:
            buttons = self._buttons_set(state)
            has_button_obs = "buttons" in state and isinstance(state.get("buttons"), list)
            has_turn_obs = "turn_indicator" in state
            button_done = can_button_verify and has_button_obs and not (buttons & call_buttons)
            turn_done = (
                can_turn_verify
                and has_turn_obs
                and state.get("turn_indicator") != "my_turn"
            )
            return button_done or turn_done

        verified = self._wait_until(predicate, mode="verify")
        if not verified:
            self.logger.warning("叫地主后核验未通过（按钮未变化）")
        return verified

    def click_cards(
        self,
        card_positions: List[Dict],
        all_hand_cards: Optional[List[Dict]] = None,
    ) -> None:
        """Select one or more cards by position."""
        self.logger.info("准备选中 %d 张牌", len(card_positions))
        card_click_interval = max(0.0, float(getattr(self, "card_click_interval", 0.15)))

        ordered_cards = self._ordered_cards(card_positions)
        ordered_hand = self._ordered_cards(all_hand_cards or ordered_cards)
        hand_index_by_id = {id(card): idx for idx, card in enumerate(ordered_hand)}
        last_click: Optional[Tuple[int, int]] = None
        for idx, card in enumerate(ordered_cards, start=1):
            window_x = self._compute_slot_click_x(card, ordered_hand, hand_index_by_id)
            window_y = int(card["position"][1]) + self.card_click_y_offset
            if last_click is not None:
                last_value = str(ordered_cards[idx - 2].get("value", "")) if idx >= 2 else ""
                this_value = str(card.get("value", ""))
                min_dx = 3
                if this_value and this_value == last_value:
                    min_dx = max(min_dx, self.card_selection_min_dist_same_rank)

                if abs(int(window_x) - int(last_click[0])) <= min_dx and abs(int(window_y) - int(last_click[1])) <= 3:
                    anchor_x = int(card["position"][0]) + self.card_click_x_offset
                    if abs(anchor_x - int(last_click[0])) > min_dx:
                        window_x = anchor_x
                    else:
                        direction = 1 if int(window_x) >= int(last_click[0]) else -1
                        window_x = int(last_click[0]) + direction * min_dx
            client_x, client_y = self._window_to_client(int(window_x), int(window_y))
            self.logger.debug(
                "选择第%d张牌: %s at window=(%d,%d) client=(%d,%d)",
                idx,
                card["value"],
                int(window_x),
                int(window_y),
                client_x,
                client_y,
            )
            self._click_position(
                int(window_x),
                int(window_y),
                jitter_radius=self.card_click_jitter,
            )
            last_click = (int(window_x), int(window_y))
            if card_click_interval > 0:
                time.sleep(card_click_interval)

    def click_button(self, button_name: str, retry: Optional[int] = None) -> bool:
        """Find and click the given button template."""
        attempts = self.button_retry if retry is None else retry
        button_retry_delay = max(0.0, float(getattr(self, "button_retry_delay", 0.5)))

        for attempt in range(attempts):
            try:
                screenshot = self.window_mgr.capture_window()
                self.recognizer.calibrate(screenshot)

                match = self.recognizer.locate_button(screenshot, button_name)
                if match is None:
                    self.logger.warning("按钮匹配失败: %s", button_name)
                    if attempt < attempts - 1:
                        if button_retry_delay > 0:
                            time.sleep(button_retry_delay)
                    continue

                btn_x, btn_y = int(match["position"][0]), int(match["position"][1])
                client_x, client_y = self._window_to_client(btn_x, btn_y)

                self.logger.info(
                    "点击按钮: %s at window=(%d,%d) client=(%d,%d), conf=%.2f",
                    button_name,
                    btn_x,
                    btn_y,
                    client_x,
                    client_y,
                    match["confidence"],
                )
                self._click_position(btn_x, btn_y, jitter_radius=0)
                return True
            except Exception as exc:
                self.logger.error("点击按钮失败: %s", exc)

            if attempt < attempts - 1:
                if button_retry_delay > 0:
                    time.sleep(button_retry_delay)

        return False

    def _click_button_from_state(self, state: Dict[str, Any], button_name: str) -> bool:
        """Click button using recognizer's latest cached button_positions."""
        button_positions = state.get("button_positions")
        if not isinstance(button_positions, dict):
            return False
        match = button_positions.get(button_name)
        if not isinstance(match, dict):
            return False

        position = match.get("position")
        if (
            not isinstance(position, (list, tuple))
            or len(position) != 2
            or not all(isinstance(v, (int, float)) for v in position)
        ):
            return False

        btn_x = int(position[0])
        btn_y = int(position[1])
        client_x, client_y = self._window_to_client(btn_x, btn_y)
        self.logger.info(
            "点击按钮(状态缓存): %s at window=(%d,%d) client=(%d,%d), conf=%.2f",
            button_name,
            btn_x,
            btn_y,
            client_x,
            client_y,
            float(match.get("confidence", 0.0)),
        )
        self._click_position(btn_x, btn_y, jitter_radius=0)
        return True

    def play_cards(self, cards_to_play: List[str], state: Optional[Dict[str, Any]] = None) -> bool:
        """Run full play flow: select cards, click play, verify, and retry if needed."""
        attempts = max(1, self.action_retry_max)
        action_retry_delay = max(0.0, float(getattr(self, "action_retry_delay", 0.4)))
        post_select_play_delay = max(0.0, float(getattr(self, "post_select_play_delay", 0.3)))
        fast_selection_mode = (
            (not bool(getattr(self, "selection_verify_enabled", True)))
            or (not bool(getattr(self, "incremental_selection_enabled", True)))
        )

        for attempt in range(1, attempts + 1):
            self.logger.info("执行出牌(尝试 %d/%d): %s", attempt, attempts, cards_to_play)

            before_state = (
                state
                if (attempt == 1 and isinstance(state, dict))
                else self._safe_get_state_mode("verify_play")
            )
            if cards_to_play:
                hand_positions = before_state.get("hand_cards_positions", [])
                has_enough_positions = isinstance(hand_positions, list) and len(hand_positions) >= len(cards_to_play)
                if not has_enough_positions:
                    # Only re-sample when input state lacks enough card positions.
                    # This avoids an expensive extra full scan every play attempt.
                    before_state = self._safe_get_state_mode("verify_play")
            if not cards_to_play:
                self.logger.info("未提供具体牌，尝试直接点击出牌按钮")
                if not self._click_first_available(["play"], state=before_state):
                    self.logger.warning("尝试%d点击出牌按钮失败", attempt)
                    if attempt < attempts:
                        if action_retry_delay > 0:
                            time.sleep(action_retry_delay)
                    continue
                if self._verify_play_with_rescue_click(before_state, cards_to_play):
                    self.logger.info("出牌成功")
                    return True
                self.logger.warning("尝试%d出牌核验失败，准备重试", attempt)
                if attempt < attempts:
                    if action_retry_delay > 0:
                        time.sleep(action_retry_delay)
                continue

            all_cards = before_state.get("hand_cards_positions", [])
            ordered_hand_cards = self._dedupe_hand_cards_for_selection(all_cards)

            # Always pre-clear raised cards (game auto-prediction residuals),
            # not just on retries.  This handles lingering raises from previous
            # rounds or from the game's prediction engine.
            if ordered_hand_cards and (not fast_selection_mode):
                exclude_ranks = set(JOKER_EXCLUDED_RANKS)
                selected_indices = self._infer_selected_indices_from_state(
                    ordered_hand_cards,
                    exclude_ranks=exclude_ranks,
                )
                if selected_indices:
                    self.logger.info("尝试%d先清理已选中牌: %d张", attempt, len(selected_indices))
                    self._toggle_cards_by_indices(ordered_hand_cards, selected_indices)
                    if self.incremental_selection_poll_delay > 0:
                        time.sleep(self.incremental_selection_poll_delay)
                    refreshed_state = self._safe_get_state_mode("verify_play")
                    ordered_hand_cards = self._dedupe_hand_cards_for_selection(
                        refreshed_state.get("hand_cards_positions", [])
                    )

            joker_fast_targets = self._resolve_joker_fast_click_targets(
                cards_to_play,
                ordered_hand_cards,
            )
            if joker_fast_targets:
                self.logger.info(
                    "尝试%d王牌直点: 目标=%s 点击=%s",
                    attempt,
                    cards_to_play,
                    [str(c.get("value", "")) for c in joker_fast_targets],
                )
                self.click_cards(joker_fast_targets, all_hand_cards=ordered_hand_cards)
                if post_select_play_delay > 0:
                    time.sleep(post_select_play_delay)

                if not self._click_first_available(["play"], state=before_state):
                    self.logger.warning("尝试%d点击出牌按钮失败", attempt)
                    self._clear_selected_cards_if_any()
                    if attempt < attempts and action_retry_delay > 0:
                        time.sleep(action_retry_delay)
                    continue

                if self._verify_play_with_rescue_click(before_state, cards_to_play):
                    self.logger.info("出牌成功")
                    return True

                self.logger.warning("尝试%d出牌核验失败，准备重试", attempt)
                self._clear_selected_cards_if_any()
                if attempt < attempts and action_retry_delay > 0:
                    time.sleep(action_retry_delay)
                continue

            cards_to_click, ordered_hand_cards, resolve_source = self._resolve_cards_to_click_with_fallback(
                before_state,
                cards_to_play,
            )

            if len(cards_to_click) != len(cards_to_play):
                self.logger.warning(
                    "尝试%d未找到全部目标牌: 需要%d张，找到%d张(来源=%s)",
                    attempt,
                    len(cards_to_play),
                    len(cards_to_click),
                    resolve_source,
                )
                if attempt < attempts:
                    if action_retry_delay > 0:
                        time.sleep(action_retry_delay)
                continue

            if fast_selection_mode:
                self.logger.info(
                    "尝试%d快速选牌: 直接点击目标牌并出牌（关闭逐张复查）",
                    attempt,
                )
                self.click_cards(cards_to_click, all_hand_cards=ordered_hand_cards)
                if post_select_play_delay > 0:
                    time.sleep(post_select_play_delay)

                if not self._click_first_available(["play"], state=before_state):
                    self.logger.warning("尝试%d点击出牌按钮失败", attempt)
                    if bool(getattr(self, "verify_enabled", True)):
                        self._clear_selected_cards_if_any()
                    if attempt < attempts and action_retry_delay > 0:
                        time.sleep(action_retry_delay)
                    continue

                if self._verify_play_with_rescue_click(before_state, cards_to_play):
                    self.logger.info("出牌成功")
                    return True

                self.logger.warning("尝试%d出牌核验失败，准备重试", attempt)
                if bool(getattr(self, "verify_enabled", True)):
                    self._clear_selected_cards_if_any()
                if attempt < attempts and action_retry_delay > 0:
                    time.sleep(action_retry_delay)
                continue

            expected_counter = self._cards_counter(cards_to_play)
            selected_counter = Counter()
            selected_indices: List[int] = []

            self.logger.info("尝试%d逐张点击并复查抬起状态", attempt)
            ok, checked_hand_cards, selected_indices, selected_counter = self._select_cards_incremental(
                cards_to_play,
                ordered_hand_cards,
            )
            ordered_hand_cards = checked_hand_cards
            if not ok:
                self.logger.warning(
                    "尝试%d增量选牌未达目标: 目标=%s 实际=%s",
                    attempt,
                    list(expected_counter.elements()),
                    list(selected_counter.elements()),
                )
                if selected_indices:
                    self._toggle_cards_by_indices(ordered_hand_cards, selected_indices)
                else:
                    self._clear_selected_cards_if_any()

                # Fallback: if incremental state inference is unstable, retry once
                # with direct-click path in the same attempt.
                self.logger.info("尝试%d回退到直接选牌路径", attempt)
                fallback_state = self._safe_get_state_mode("verify_play")
                fallback_hand = self._dedupe_hand_cards_for_selection(
                    fallback_state.get("hand_cards_positions", [])
                )
                fallback_click = self._resolve_cards_to_click(fallback_hand, cards_to_play)
                if len(fallback_click) == len(cards_to_play):
                    self.click_cards(
                        fallback_click,
                        all_hand_cards=fallback_hand if fallback_hand else ordered_hand_cards,
                    )
                    if post_select_play_delay > 0:
                        time.sleep(post_select_play_delay)

                    if self._click_first_available(["play"], state=fallback_state):
                        if self._verify_play_with_rescue_click(fallback_state, cards_to_play):
                            self.logger.info("出牌成功(回退路径)")
                            return True
                        self.logger.warning("尝试%d回退路径出牌核验失败", attempt)
                    else:
                        self.logger.warning("尝试%d回退路径点击出牌按钮失败", attempt)
                    self._clear_selected_cards_if_any()
                else:
                    self.logger.warning(
                        "尝试%d回退路径仍未找到全部目标牌: 需要%d张，找到%d张",
                        attempt,
                        len(cards_to_play),
                        len(fallback_click),
                    )

                if attempt < attempts and action_retry_delay > 0:
                    time.sleep(action_retry_delay)
                continue

            if post_select_play_delay > 0:
                time.sleep(post_select_play_delay)

            if not self._click_first_available(["play"], state=before_state):
                self.logger.warning("尝试%d点击出牌按钮失败", attempt)
                self._clear_selected_cards_if_any()
                if attempt < attempts:
                    if action_retry_delay > 0:
                        time.sleep(action_retry_delay)
                continue

            if self._verify_play_with_rescue_click(before_state, cards_to_play):
                self.logger.info("出牌成功")
                return True

            self.logger.warning("尝试%d出牌核验失败，准备重试", attempt)
            self._clear_selected_cards_if_any()
            if attempt < attempts:
                if action_retry_delay > 0:
                    time.sleep(action_retry_delay)

        self._clear_selected_cards_if_any()
        self.logger.error("出牌失败：已达到最大重试次数")
        return False

    def pass_turn(self, state: Optional[Dict[str, Any]] = None) -> bool:
        """Execute pass action with verification and retry."""
        attempts = max(1, self.action_retry_max)
        action_retry_delay = max(0.0, float(getattr(self, "action_retry_delay", 0.4)))

        for attempt in range(1, attempts + 1):
            self.logger.info("执行不出(尝试 %d/%d)", attempt, attempts)
            before_state = (
                state
                if (attempt == 1 and isinstance(state, dict))
                else self._safe_get_state_mode("verify")
            )

            if not self._click_pass_like_button(state=before_state):
                self.logger.warning("尝试%d点击不出按钮失败", attempt)
                if attempt < attempts:
                    if action_retry_delay > 0:
                        time.sleep(action_retry_delay)
                continue

            if self.verify_action("pass", before_state):
                self.logger.info("不出成功")
                return True

            self.logger.warning("尝试%d不出核验失败，准备重试", attempt)
            if attempt < attempts:
                if action_retry_delay > 0:
                    time.sleep(action_retry_delay)

        self.logger.error("不出失败：已达到最大重试次数")
        return False

    def call_landlord(
        self,
        should_call: bool,
        bid_level: Optional[int] = None,
        state: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Execute call/rob plus optional doubling decision from bid level."""
        level = self._normalize_bid_level(should_call, bid_level)
        should_call = level >= 1
        action_name_map = {
            0: "不叫/不抢",
            1: "叫地主/抢地主 + 不加倍",
            2: "叫地主/抢地主 + 加倍",
            3: "叫地主/抢地主 + 超级加倍",
        }
        action_name = action_name_map[level]
        attempts = max(1, self.action_retry_max)
        action_retry_delay = max(0.0, float(getattr(self, "action_retry_delay", 0.4)))
        post_call_settle_delay = max(0.0, float(getattr(self, "post_call_settle_delay", 0.2)))

        for attempt in range(1, attempts + 1):
            self.logger.info("执行%s(尝试 %d/%d)", action_name, attempt, attempts)
            before_state = (
                state
                if (attempt == 1 and isinstance(state, dict))
                else self._safe_get_state_mode("verify")
            )

            visible = self._buttons_set(before_state)
            if visible & CALL_PHASE_BUTTONS:
                candidates = self._resolve_call_buttons(should_call, before_state)
                clicked = self._click_first_available(candidates, state=before_state)
                if not clicked:
                    self.logger.warning(
                        "尝试%d点击%s按钮失败（候选: %s）",
                        attempt,
                        action_name,
                        candidates,
                    )
                    if attempt < attempts:
                        if action_retry_delay > 0:
                            time.sleep(action_retry_delay)
                    continue
                if post_call_settle_delay > 0:
                    time.sleep(post_call_settle_delay)

            if level >= 1:
                double_result = self._click_double_for_bid_level(level)
                if double_result is False:
                    self.logger.warning("尝试%d加倍阶段点击失败（bid_level=%d）", attempt, level)
                    if attempt < attempts:
                        if action_retry_delay > 0:
                            time.sleep(action_retry_delay)
                    continue

            if self.verify_action("call", before_state):
                self.logger.info("%s成功", action_name)
                return True

            self.logger.warning("尝试%d%s核验失败，准备重试", attempt, action_name)
            if attempt < attempts:
                if action_retry_delay > 0:
                    time.sleep(action_retry_delay)

        self.logger.error("%s失败：已达到最大重试次数", action_name)
        return False

    def _resolve_call_buttons(self, should_call: bool, before_state: Dict[str, Any]) -> List[str]:
        """Choose calling-phase button order by currently visible controls."""
        visible = self._buttons_set(before_state)
        if should_call:
            preferred, fallback = "rob_landlord", "call_landlord"
        else:
            preferred, fallback = "no_rob", "no_call"

        if preferred in visible:
            return [preferred, fallback]
        if fallback in visible:
            return [fallback, preferred]
        return [preferred, fallback]

    @staticmethod
    def _normalize_bid_level(should_call: bool, bid_level: Optional[int]) -> int:
        """Normalize bid level to [0..3] while preserving bool compatibility."""
        if isinstance(bid_level, bool):
            bid_level = int(bid_level)
        if isinstance(bid_level, int):
            return max(0, min(3, bid_level))
        return 1 if should_call else 0

    def _double_button_candidates_for_level(self, level: int) -> List[str]:
        """Map bid level to doubling button candidates."""
        if level <= 1:
            return ["no_double"]
        if level == 2:
            return ["double"]
        return ["super_double"]

    def _click_first_available(self, candidates: List[str], state: Optional[Dict[str, Any]] = None) -> bool:
        """Click the first candidate button that can be matched."""
        has_button_obs = bool(
            state
            and "buttons" in state
            and isinstance(state.get("buttons"), list)
        )
        visible_buttons = self._buttons_set(state or {}) if has_button_obs else set()
        has_pos_obs = bool(state and isinstance(state.get("button_positions"), dict))

        for button_name in candidates:
            if has_button_obs and has_pos_obs and button_name not in visible_buttons:
                continue

            if state and self._click_button_from_state(state, button_name):
                return True

            if self.click_button(button_name, retry=1):
                return True
        return False

    def _click_double_for_bid_level(self, level: int) -> Optional[bool]:
        """Click no-double/double/super-double according to bid level."""
        candidates = self._double_button_candidates_for_level(level)
        wait_timeout = max(0.0, float(getattr(self, "double_stage_wait_timeout", 0.6)))
        poll_interval = max(0.0, float(getattr(self, "double_stage_poll_interval", 0.15)))
        deadline = time.time() + wait_timeout

        while True:
            state = self._safe_get_state_mode("verify")
            visible = self._buttons_set(state)
            if not (visible & DOUBLE_PHASE_BUTTONS):
                if time.time() >= deadline:
                    self.logger.info("未进入加倍阶段，跳过加倍点击（候选: %s）", candidates)
                    return None
                if poll_interval > 0:
                    time.sleep(poll_interval)
                continue

            clicked = self._click_first_available(candidates, state=state)
            if clicked:
                return True

            for button_name in candidates:
                if button_name not in visible:
                    continue
                if self.click_button(button_name, retry=1):
                    return True
            self.logger.warning("检测到加倍阶段但点击失败（候选: %s）", candidates)
            return False

    def _click_pass_like_button(self, state: Optional[Dict[str, Any]] = None) -> bool:
        """Try pass-like buttons in order, supporting clients with 要不起."""
        return self._click_first_available(["pass", "yaobuqi"], state=state)

    def advance_to_next_game(self, state: Optional[Dict[str, Any]] = None) -> Optional[str]:
        """Click post-game buttons to continue/start a new match."""
        for button_name in ("continue_game", "start_game"):
            if self._click_first_available([button_name], state=state):
                return button_name
        return None
