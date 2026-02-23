"""AlphaDou bidding adapter with optional fallback semantics.

This module ports AlphaDou's supervised bidding model (`Net2`) so the backend
can reuse the same calling policy. If torch or model weights are unavailable,
callers can detect it via `None` return values and fallback to heuristics.
"""

from __future__ import annotations

import os
import threading
from collections import Counter
from pathlib import Path
from typing import List, Optional

try:
    import torch
    import torch.nn.functional as F
    from torch import nn
except Exception:  # pragma: no cover - exercised when torch is not installed.
    torch = None
    F = None
    nn = None


ENV_TO_INDEX = {
    3: 0,
    4: 1,
    5: 2,
    6: 3,
    7: 4,
    8: 5,
    9: 6,
    10: 7,
    11: 8,
    12: 9,
    13: 10,
    14: 11,
    17: 12,
    20: 13,
    30: 14,
}

DEFAULT_THRESHOLDS = (-0.1, 0.0, 0.1)


def env_to_onehot(cards: List[int]):
    """Convert env-card list to AlphaDou one-hot tensor shape [4, 15]."""
    if torch is None:
        raise RuntimeError("torch is not available")

    one_hot = torch.zeros((4, 15), dtype=torch.float32)
    counts = Counter(cards)

    for card, count in counts.items():
        idx = ENV_TO_INDEX.get(card)
        if idx is None:
            continue
        rows = min(4, int(count))
        if rows > 0:
            one_hot[:rows, idx] = 1.0

    return one_hot


def score_to_bid_level(score: float, one: float = -0.1, two: float = 0.0, three: float = 0.1) -> int:
    """Match AlphaDou threshold policy: score -> bid level [0, 1, 2, 3]."""
    if score > three:
        return 3
    if score > two:
        return 2
    if score > one:
        return 1
    return 0


def _read_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _read_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _read_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


if nn is not None:

    class _AlphaDouBidNet(nn.Module):
        """Network structure copied from AlphaDou `baseline/SLModel/BidModel.py::Net2`."""

        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(1, 16, kernel_size=(3,), padding=1)
            self.dense1 = nn.Linear(1020, 1024)
            self.dense2 = nn.Linear(1024, 512)
            self.dense3 = nn.Linear(512, 256)
            self.dense4 = nn.Linear(256, 128)
            self.dense5 = nn.Linear(128, 1)

        def forward(self, xi):
            x = xi.unsqueeze(1)
            x = F.leaky_relu(self.conv1(x))
            x = x.flatten(1, 2)
            x = torch.cat((x, xi), 1)
            x = F.leaky_relu(self.dense1(x))
            x = F.leaky_relu(self.dense2(x))
            x = F.leaky_relu(self.dense3(x))
            x = F.leaky_relu(self.dense4(x))
            x = self.dense5(x)
            return x

else:  # pragma: no cover - only for environments without torch.
    _AlphaDouBidNet = None


class AlphaDouBidAdapter:
    """Lazy loader and predictor for AlphaDou supervised bidding model."""

    def __init__(self, weights_path: Path):
        self.weights_path = Path(weights_path)
        self._model = None
        self._initialized = False
        self._lock = threading.Lock()
        self._load_error = ""

    @property
    def load_error(self) -> str:
        """Human-readable reason when model cannot be loaded."""
        return self._load_error

    def predict_should_call(self, my_hand: List[int]) -> Optional[bool]:
        """Return bool call decision, or None when model is unavailable."""
        bid_level = self.predict_bid_level(my_hand)
        if bid_level is None:
            return None

        min_level = _read_int_env("PERFECTDOU_ALPHADOU_CALL_MIN_LEVEL", 1)
        min_level = max(1, min(3, min_level))
        return bid_level >= min_level

    def predict_bid_level(self, my_hand: List[int]) -> Optional[int]:
        """Return AlphaDou bid level [0-3], or None when unavailable."""
        if _read_bool_env("PERFECTDOU_DISABLE_ALPHADOU_BID", False):
            return None

        model = self._ensure_model_loaded()
        if model is None:
            return None

        one, two, three = self._thresholds()
        score = self.predict_score(my_hand)
        if score is None:
            return None
        return score_to_bid_level(score, one=one, two=two, three=three)

    def predict_score(self, my_hand: List[int]) -> Optional[float]:
        """Return raw model score, or None when unavailable."""
        model = self._ensure_model_loaded()
        if model is None:
            return None

        if torch is None:
            return None

        with torch.no_grad():
            obs = torch.flatten(env_to_onehot(my_hand)).unsqueeze(0)
            result = model(obs)
        return float(result[0].item())

    def _thresholds(self):
        one = _read_float_env("PERFECTDOU_ALPHADOU_BID_ONE", DEFAULT_THRESHOLDS[0])
        two = _read_float_env("PERFECTDOU_ALPHADOU_BID_TWO", DEFAULT_THRESHOLDS[1])
        three = _read_float_env("PERFECTDOU_ALPHADOU_BID_THREE", DEFAULT_THRESHOLDS[2])
        return one, two, three

    def _ensure_model_loaded(self):
        if self._initialized:
            return self._model

        with self._lock:
            if self._initialized:
                return self._model
            self._initialized = True

            if torch is None:
                self._load_error = "torch not installed"
                return None

            if _AlphaDouBidNet is None:
                self._load_error = "AlphaDou bid network is unavailable"
                return None

            if not self.weights_path.exists():
                self._load_error = "AlphaDou bid weights not found: %s" % self.weights_path
                return None

            try:
                model = _AlphaDouBidNet()
                state_dict = torch.load(str(self.weights_path), map_location=torch.device("cpu"))
                model.load_state_dict(state_dict)
                model.eval()
                self._model = model
            except Exception as exc:
                self._load_error = "AlphaDou bid model load failed: %s" % exc
                self._model = None

            return self._model
