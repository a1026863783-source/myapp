"""HTTP client for AI decision backend."""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Iterable, Optional, Set

import requests

DEFAULT_RETRY_STATUS_CODES = {408, 429, 500, 502, 503, 504}


class AIInterface:
    """Communicates with an AI service for move decisions."""

    def __init__(
        self,
        endpoint: str,
        timeout: int = 5,
        max_retries: int = 2,
        backoff_initial: float = 0.3,
        backoff_multiplier: float = 2.0,
        backoff_max: float = 2.0,
        backoff_jitter: float = 0.0,
        retry_status_codes: Optional[Iterable[int]] = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout = timeout

        self.max_retries = max(0, int(max_retries))
        self.backoff_initial = max(0.0, float(backoff_initial))
        self.backoff_multiplier = max(1.0, float(backoff_multiplier))
        self.backoff_max = max(0.0, float(backoff_max))
        self.backoff_jitter = max(0.0, float(backoff_jitter))

        if retry_status_codes is None:
            self.retry_status_codes: Set[int] = set(DEFAULT_RETRY_STATUS_CODES)
        else:
            self.retry_status_codes = {int(code) for code in retry_status_codes}

        self.logger = logging.getLogger(__name__)

    def decide(self, game_state: Dict[str, Any]) -> Dict[str, Any]:
        """Request and validate a decision from AI backend with retry logic."""
        payload = self.format_request(game_state)
        started = time.time()

        for attempt in range(self.max_retries + 1):
            try:
                response = requests.post(
                    self.endpoint,
                    json=payload,
                    timeout=self.timeout,
                    headers={"Content-Type": "application/json"},
                )
            except requests.Timeout as exc:
                if self._should_retry(attempt):
                    self._sleep_before_retry(attempt, "timeout")
                    continue
                raise RuntimeError("AI请求超时") from exc
            except requests.ConnectionError as exc:
                if self._should_retry(attempt):
                    self._sleep_before_retry(attempt, "connection_error")
                    continue
                raise RuntimeError(f"AI请求失败: {exc}") from exc
            except requests.RequestException as exc:
                raise RuntimeError(f"AI请求失败: {exc}") from exc

            status = response.status_code
            if status == 200:
                decision = self.parse_response(response, game_state)
                elapsed = time.time() - started
                if elapsed >= 0.8:
                    self.logger.warning("AI决策耗时较高: %.2fs", elapsed)
                else:
                    self.logger.info("AI决策耗时: %.2fs", elapsed)
                return decision

            if status in self.retry_status_codes and self._should_retry(attempt):
                self._sleep_before_retry(attempt, f"status_{status}")
                continue

            error_msg = f"AI返回错误状态码: {status}"
            try:
                error_msg += f", 响应: {response.text[:200]}"
            except Exception:
                pass
            try:
                import json
                error_msg += f", 请求: {json.dumps(payload, ensure_ascii=False)[:500]}"
            except Exception:
                pass
            raise RuntimeError(error_msg)

        raise RuntimeError("AI请求失败: 重试已耗尽")

    def parse_response(self, response: requests.Response, state: Dict[str, Any]) -> Dict[str, Any]:
        """Parse JSON response and validate decision schema/content."""
        try:
            decision = response.json()
        except ValueError as exc:
            raise RuntimeError("AI响应解析失败: 非JSON格式") from exc

        try:
            return self._validate_decision(decision, state)
        except Exception as exc:
            raise RuntimeError(f"AI请求失败: {exc}") from exc

    def _should_retry(self, attempt: int) -> bool:
        """Whether another retry is allowed after this attempt."""
        return attempt < self.max_retries

    def _sleep_before_retry(self, attempt: int, reason: str) -> None:
        """Sleep using exponential backoff before the next retry."""
        delay = self._compute_backoff(attempt)
        self.logger.warning(
            "AI请求失败，准备重试: reason=%s attempt=%d/%d delay=%.2fs",
            reason,
            attempt + 1,
            self.max_retries,
            delay,
        )
        if delay > 0:
            time.sleep(delay)

    def _compute_backoff(self, attempt: int) -> float:
        """Compute retry delay for attempt index."""
        delay = self.backoff_initial * (self.backoff_multiplier ** attempt)
        delay = min(delay, self.backoff_max)
        if self.backoff_jitter > 0:
            # Deterministic jitter is intentionally omitted for reproducibility.
            delay += self.backoff_jitter
        return delay

    def _validate_decision(self, decision: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """Validate action type and card legality against current hand."""
        action = decision.get("action")

        if action not in {"play", "pass", "call"}:
            raise ValueError(f"无效的action: {action}")

        if action == "play":
            cards = decision.get("cards", [])
            my_hand = state.get("my_hand", [])
            hand_count: Dict[str, int] = {}

            for card in my_hand:
                hand_count[card] = hand_count.get(card, 0) + 1

            for card in cards:
                if hand_count.get(card, 0) <= 0:
                    raise ValueError(f"要出的牌不在手牌中: {card}")
                hand_count[card] -= 1

        if action == "call" and "value" in decision and not isinstance(decision["value"], bool):
            raise ValueError("call 动作的 value 必须是布尔值")
        if action == "call" and "bid_level" in decision:
            level = decision["bid_level"]
            if isinstance(level, bool) or not isinstance(level, int) or level < 0 or level > 3:
                raise ValueError("call 动作的 bid_level 必须是 0~3 的整数")

        return decision

    def format_request(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Adapt request payload if backend format diverges in future."""
        return state
