#!/usr/bin/env python3.7
"""HTTP backend that bridges frontend game-state requests to PerfectDou inference."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib import error as url_error
from urllib import request as url_request

try:
    from alphadou_bidding import AlphaDouBidAdapter, score_to_bid_level
except ImportError:  # pragma: no cover
    from backend.alphadou_bidding import AlphaDouBidAdapter, score_to_bid_level


BASE_DIR = Path(__file__).resolve().parents[1]
PD_ROOT = BASE_DIR / "PerfectDou-main"
if not PD_ROOT.exists():
    raise FileNotFoundError(f"PerfectDou-main directory not found: {PD_ROOT}")

# PerfectDou's binary encoder expects JSON resources in current working directory.
os.chdir(PD_ROOT)
if str(PD_ROOT) not in sys.path:
    sys.path.insert(0, str(PD_ROOT))

from perfectdou.evaluation.perfectdou_agent import PerfectDouAgent  # noqa: E402
from perfectdou.env import move_detector as md  # noqa: E402
from perfectdou.env import move_selector as ms  # noqa: E402
from perfectdou.env.game import InfoSet  # noqa: E402
from perfectdou.env.move_generator import MovesGener  # noqa: E402


POSITION_SET = {"landlord", "landlord_up", "landlord_down"}
POSITION_ID_TO_NAME = {
    0: "landlord_up",
    1: "landlord",
    2: "landlord_down",
}
POSITION_NAME_TO_ID = {v: k for k, v in POSITION_ID_TO_NAME.items()}
FULL_DECK = [
    *(v for i in range(3, 15) for v in [i] * 4),
    *([17] * 4),
    20,
    30,
]

RANK_TO_ENV = {
    "3": 3,
    "4": 4,
    "5": 5,
    "6": 6,
    "7": 7,
    "8": 8,
    "9": 9,
    "10": 10,
    "T": 10,
    "J": 11,
    "Q": 12,
    "K": 13,
    "A": 14,
    "2": 17,
    "X": 20,
    "B": 20,
    "SMALL_JOKER": 20,
    "小王": 20,
    "D": 30,
    "R": 30,
    "BIG_JOKER": 30,
    "大王": 30,
}

ENV_TO_FRONT = {
    3: "3",
    4: "4",
    5: "5",
    6: "6",
    7: "7",
    8: "8",
    9: "9",
    10: "10",
    11: "J",
    12: "Q",
    13: "K",
    14: "A",
    17: "2",
    20: "小王",
    30: "大王",
}

LEFT_RIGHT_POSITION_MAP = {
    "landlord": {"left": "landlord_up", "right": "landlord_down"},
    # Turn order in PerfectDou is landlord -> landlord_down -> landlord_up.
    # With player avatar fixed at bottom, left is previous actor and right is next actor.
    "landlord_up": {"left": "landlord_down", "right": "landlord"},
    "landlord_down": {"left": "landlord", "right": "landlord_up"},
}

_AGENT_LOCK = threading.Lock()
_AGENT_CACHE: Dict[str, PerfectDouAgent] = {}
_BID_ADAPTER_LOCK = threading.Lock()
_BID_ADAPTER: Optional[AlphaDouBidAdapter] = None


def resolve_alphadou_bid_weights_path() -> Path:
    """Resolve AlphaDou bid weight path from env or default location."""
    custom = os.getenv("PERFECTDOU_ALPHADOU_BID_WEIGHTS")
    if custom:
        p = Path(custom).expanduser()
        if not p.is_absolute():
            p = (BASE_DIR / p).resolve()
        return p
    return BASE_DIR / "AlphaDou-main" / "baseline" / "SLModel" / "bid_weights_new.pkl"


def get_bid_adapter() -> AlphaDouBidAdapter:
    """Lazily construct AlphaDou bidding adapter."""
    global _BID_ADAPTER
    with _BID_ADAPTER_LOCK:
        if _BID_ADAPTER is None:
            _BID_ADAPTER = AlphaDouBidAdapter(resolve_alphadou_bid_weights_path())
        return _BID_ADAPTER


def resolve_alphadou_bid_endpoint() -> str:
    """Return optional external AlphaDou bidding endpoint."""
    endpoint = str(os.getenv("PERFECTDOU_ALPHADOU_BID_ENDPOINT", "")).strip()
    if not endpoint:
        return ""
    if endpoint.endswith("/bid"):
        return endpoint
    return endpoint.rstrip("/") + "/bid"


def ask_remote_bid_level(my_hand: List[int]) -> Optional[int]:
    """Query optional external bidding service and return bid level [0..3]."""
    endpoint = resolve_alphadou_bid_endpoint()
    if not endpoint:
        return None

    payload = json.dumps({"my_hand": my_hand}).encode("utf-8")
    req = url_request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    timeout = float(os.getenv("PERFECTDOU_ALPHADOU_BID_TIMEOUT", "0.4"))

    try:
        with url_request.urlopen(req, timeout=timeout) as resp:
            if int(getattr(resp, "status", 200)) != 200:
                return None
            raw = resp.read().decode("utf-8")
    except (url_error.URLError, TimeoutError, ValueError):
        return None
    except Exception:
        return None

    try:
        data = json.loads(raw)
    except Exception:
        return None

    level = data.get("bid_level")
    if isinstance(level, bool):
        level = int(level)
    if isinstance(level, int):
        return max(0, min(3, level))

    should_call = data.get("should_call")
    if isinstance(should_call, bool):
        return 1 if should_call else 0
    value = data.get("value")
    if isinstance(value, bool):
        return 1 if value else 0

    return None


def normalize_card_token(token: object) -> str:
    """Normalize frontend card token to rank token accepted by this backend."""
    text = str(token).strip()
    if not text:
        return ""

    text = text.replace("♠", "").replace("♥", "").replace("♦", "").replace("♣", "")
    text = text.replace("黑桃", "").replace("红桃", "").replace("方块", "").replace("梅花", "")
    text = text.upper()

    if text in {"SJ", "SMALL", "SMALLJOKER", "SMALL_JOKER"}:
        return "SMALL_JOKER"
    if text in {"BJ", "BIG", "BIGJOKER", "BIG_JOKER"}:
        return "BIG_JOKER"

    return text


def parse_cards(cards: object) -> List[int]:
    """Parse card token list from frontend payload into env integer cards."""
    if not isinstance(cards, list):
        return []

    out: List[int] = []
    for token in cards:
        rank = normalize_card_token(token)
        if not rank:
            continue
        if rank not in RANK_TO_ENV:
            continue
        out.append(RANK_TO_ENV[rank])

    out.sort()
    return out


def parse_landlord_bottom_cards(payload: Dict) -> List[int]:
    """Parse landlord bottom cards and keep only trustworthy 3-card payloads."""
    cards = parse_cards(payload.get("landlord_bottom_cards", []))
    if len(cards) == 3:
        return cards
    return []


def is_valid_move(cards: List[int]) -> bool:
    """Return whether cards form a valid non-empty move type."""
    if not cards:
        return False
    move_type = md.get_move_type(sorted(cards)).get("type", md.TYPE_15_WRONG)
    return move_type != md.TYPE_15_WRONG


def to_front_cards(env_cards: List[int]) -> List[str]:
    """Convert env integer card list to frontend rank-only token list."""
    return [ENV_TO_FRONT.get(c, str(c)) for c in sorted(env_cards)]


def get_agent(position: str) -> PerfectDouAgent:
    """Lazily construct and cache PerfectDou agents by position."""
    with _AGENT_LOCK:
        if position not in _AGENT_CACHE:
            _AGENT_CACHE[position] = PerfectDouAgent(position)
        return _AGENT_CACHE[position]


def is_bomb(cards: List[int]) -> bool:
    """Detect basic bomb patterns for bomb_num feature."""
    if sorted(cards) == [20, 30]:
        return True
    return len(cards) == 4 and len(set(cards)) == 1


def infer_my_position(payload: Dict, my_hand: List[int]) -> str:
    """Infer model position from payload and fallback heuristics."""
    raw_id = payload.get("my_position_id")
    if isinstance(raw_id, bool):
        raw_id = None
    elif isinstance(raw_id, (int, float)):
        pos = POSITION_ID_TO_NAME.get(int(raw_id))
        if pos:
            return pos

    raw_pos = payload.get("my_position")
    if isinstance(raw_pos, (int, float)) and not isinstance(raw_pos, bool):
        pos = POSITION_ID_TO_NAME.get(int(raw_pos))
        if pos:
            return pos

    raw = str(raw_pos or "").strip().lower()
    if raw in {"0", "1", "2"}:
        pos = POSITION_ID_TO_NAME.get(int(raw))
        if pos:
            return pos
    if raw in POSITION_SET:
        return raw

    if raw == "farmer":
        default_farmer = os.getenv("PERFECTDOU_DEFAULT_FARMER_ROLE", "landlord_up")
        if default_farmer in {"landlord_up", "landlord_down"}:
            return default_farmer

    if len(my_hand) >= 18:
        return "landlord"

    return os.getenv("PERFECTDOU_DEFAULT_POSITION", "landlord_up")


def map_player_label_to_position(label: object, my_position: str) -> Optional[str]:
    """Map frontend history labels (me/left/right/roles) into model positions."""
    if isinstance(label, (int, float)) and not isinstance(label, bool):
        pos = POSITION_ID_TO_NAME.get(int(label))
        if pos:
            return pos

    lab = str(label or "").strip().lower()
    if not lab:
        return None

    if lab in {"0", "1", "2"}:
        return POSITION_ID_TO_NAME.get(int(lab))

    if lab in POSITION_SET:
        return lab

    if lab in {"me", "self", "myself"}:
        return my_position

    # Legacy alias: old frontend used "top" for the left-side rival seat.
    if lab in {"top"}:
        return LEFT_RIGHT_POSITION_MAP[my_position].get("left")

    if lab in {"left", "right"}:
        return LEFT_RIGHT_POSITION_MAP[my_position].get(lab)

    if lab in {"up", "landlord_up"}:
        return "landlord_up"
    if lab in {"down", "landlord_down"}:
        return "landlord_down"

    if lab in {"landlord", "lord"}:
        return "landlord"

    return None


def normalize_played_history(payload: Dict, my_position: str) -> List[Dict[str, object]]:
    """Normalize frontend played_history into backend-friendly entries."""
    raw_history = payload.get("played_history", [])
    if not isinstance(raw_history, list):
        return []

    out = []
    for item in raw_history:
        if not isinstance(item, dict):
            continue
        cards = parse_cards(item.get("cards", []))
        pos = map_player_label_to_position(item.get("player"), my_position)
        # Recognition noise can generate impossible combos (TYPE_15_WRONG).
        # Keep pass records ([]), but drop invalid non-empty plays.
        if cards and (not is_valid_move(cards)):
            continue

        out.append(
            {
                "player": str(item.get("player", "")),
                "position": pos,
                "cards": cards,
            }
        )

    return out


def generate_legal_actions(player_hand_cards: List[int], rival_move: List[int]) -> List[List[int]]:
    """Generate legal actions from current hand and rival move."""
    hand = sorted(player_hand_cards)
    rival = sorted(rival_move)

    mg = MovesGener(hand)
    rival_type = md.get_move_type(rival)
    rival_move_type = rival_type["type"]
    rival_move_len = rival_type.get("len", 1)

    moves: List[List[int]] = []

    if rival_move_type == md.TYPE_0_PASS:
        moves = mg.gen_moves()
    elif rival_move_type == md.TYPE_1_SINGLE:
        moves = ms.filter_type_1_single(mg.gen_type_1_single(), rival)
    elif rival_move_type == md.TYPE_2_PAIR:
        moves = ms.filter_type_2_pair(mg.gen_type_2_pair(), rival)
    elif rival_move_type == md.TYPE_3_TRIPLE:
        moves = ms.filter_type_3_triple(mg.gen_type_3_triple(), rival)
    elif rival_move_type == md.TYPE_4_BOMB:
        moves = ms.filter_type_4_bomb(mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb(), rival)
    elif rival_move_type == md.TYPE_5_KING_BOMB:
        moves = []
    elif rival_move_type == md.TYPE_6_3_1:
        moves = ms.filter_type_6_3_1(mg.gen_type_6_3_1(), rival)
    elif rival_move_type == md.TYPE_7_3_2:
        moves = ms.filter_type_7_3_2(mg.gen_type_7_3_2(), rival)
    elif rival_move_type == md.TYPE_8_SERIAL_SINGLE:
        moves = ms.filter_type_8_serial_single(
            mg.gen_type_8_serial_single(repeat_num=rival_move_len), rival
        )
    elif rival_move_type == md.TYPE_9_SERIAL_PAIR:
        moves = ms.filter_type_9_serial_pair(
            mg.gen_type_9_serial_pair(repeat_num=rival_move_len), rival
        )
    elif rival_move_type == md.TYPE_10_SERIAL_TRIPLE:
        moves = ms.filter_type_10_serial_triple(
            mg.gen_type_10_serial_triple(repeat_num=rival_move_len), rival
        )
    elif rival_move_type == md.TYPE_11_SERIAL_3_1:
        moves = ms.filter_type_11_serial_3_1(
            mg.gen_type_11_serial_3_1(repeat_num=rival_move_len), rival
        )
    elif rival_move_type == md.TYPE_12_SERIAL_3_2:
        moves = ms.filter_type_12_serial_3_2(
            mg.gen_type_12_serial_3_2(repeat_num=rival_move_len), rival
        )
    elif rival_move_type == md.TYPE_13_4_2:
        moves = ms.filter_type_13_4_2(mg.gen_type_13_4_2(), rival)
    elif rival_move_type == md.TYPE_14_4_22:
        moves = ms.filter_type_14_4_22(mg.gen_type_14_4_22(), rival)

    if rival_move_type not in [md.TYPE_0_PASS, md.TYPE_4_BOMB, md.TYPE_5_KING_BOMB]:
        moves = moves + mg.gen_type_4_bomb() + mg.gen_type_5_king_bomb()

    if len(rival) != 0:
        moves = moves + [[]]

    for move in moves:
        move.sort()

    # De-duplicate while preserving order.
    seen = set()
    uniq = []
    for move in moves:
        key = tuple(move)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(move)

    return uniq


def estimate_num_cards_left(
    my_position: str,
    my_hand: List[int],
    played_cards_by_pos: Dict[str, List[int]],
) -> Dict[str, int]:
    """Estimate remaining cards for each role from history and current hand."""
    left = {"landlord": 20, "landlord_up": 17, "landlord_down": 17}

    for pos in POSITION_SET:
        left[pos] = max(0, left[pos] - len(played_cards_by_pos.get(pos, [])))

    left[my_position] = max(0, len(my_hand))
    return left


def estimate_other_hand_cards(my_hand: List[int], played_history: List[Dict[str, object]]) -> List[int]:
    """Estimate unknown cards by subtracting seen cards from full deck."""
    c = Counter(FULL_DECK)

    for card in my_hand:
        if c[card] > 0:
            c[card] -= 1

    for item in played_history:
        for card in item["cards"]:
            if c[card] > 0:
                c[card] -= 1

    out = []
    for card, n in sorted(c.items()):
        out.extend([card] * max(0, n))
    return out


def build_all_handcards_estimate(
    my_position: str,
    my_hand: List[int],
    other_hand_cards: List[int],
    num_cards_left: Dict[str, int],
) -> Dict[str, List[int]]:
    """Split estimated unknown cards into two opponents by remaining counts."""
    all_cards = {pos: [] for pos in POSITION_SET}
    all_cards[my_position] = sorted(my_hand)

    unknown = list(sorted(other_hand_cards))
    for pos in POSITION_SET:
        if pos == my_position:
            continue
        need = max(0, int(num_cards_left.get(pos, 0)))
        all_cards[pos] = unknown[:need]
        del unknown[:need]

    return all_cards


def choose_simple_action(legal_actions: List[List[int]]) -> List[int]:
    """Fallback policy when model inference is unavailable."""
    non_pass = [a for a in legal_actions if len(a) > 0]
    if not non_pass:
        return []

    non_pass.sort(key=lambda a: (len(a), tuple(a)))
    return non_pass[0]


def call_landlord_heuristic(my_hand: List[int]) -> bool:
    """Simple heuristic for calling landlord when model has no bidding policy."""
    cnt = Counter(my_hand)
    score = 0.0

    score += 3.0 if 30 in cnt else 0.0
    score += 2.0 if 20 in cnt else 0.0
    score += 1.2 * cnt.get(17, 0)

    for card, n in cnt.items():
        if card in {20, 30}:
            continue
        if n == 4:
            score += 2.6
        elif n == 3:
            score += 0.9
        elif n == 2:
            score += 0.3

    threshold = float(os.getenv("PERFECTDOU_CALL_THRESHOLD", "5.0"))
    return score >= threshold


def resolve_bid_thresholds() -> Tuple[float, float, float]:
    """Read AlphaDou bidding thresholds from env with safe defaults."""
    defaults = (-0.1, 0.0, 0.1)
    names = (
        "PERFECTDOU_ALPHADOU_BID_ONE",
        "PERFECTDOU_ALPHADOU_BID_TWO",
        "PERFECTDOU_ALPHADOU_BID_THREE",
    )
    values: List[float] = []
    for name, default in zip(names, defaults):
        raw = os.getenv(name)
        if raw is None:
            values.append(float(default))
            continue
        try:
            values.append(float(raw))
        except ValueError:
            values.append(float(default))

    one, two, three = values
    if not (one < two < three):
        one, two, three = sorted(values)
        if one >= two:
            two = one + 1e-6
        if two >= three:
            three = two + 1e-6
    return float(one), float(two), float(three)


class PerfectDouDecisionService:
    """Converts frontend game context into PerfectDou inference decisions."""

    def decide(self, payload: Dict) -> Dict:
        phase = str(payload.get("phase", "playing")).strip().lower()
        if phase == "calling":
            my_hand = parse_cards(payload.get("my_hand", []))
            bid_level = ask_remote_bid_level(my_hand)
            bid_source = "remote_alphadou"
            bid_score: Optional[float] = None
            one, two, three = resolve_bid_thresholds()
            if bid_level is None:
                adapter = get_bid_adapter()
                bid_score = adapter.predict_score(my_hand)
                if bid_score is not None:
                    bid_level = score_to_bid_level(bid_score, one=one, two=two, three=three)
                    bid_source = "local_alphadou"
                else:
                    bid_level = adapter.predict_bid_level(my_hand)
                    bid_source = "local_alphadou"
            if bid_level is None:
                bid_level = 1 if call_landlord_heuristic(my_hand) else 0
                bid_source = "heuristic"

            bid_level = max(0, min(3, int(bid_level)))
            should_call = bid_level >= 1
            return {
                "action": "call",
                "value": should_call,
                "bid_level": bid_level,
                "debug": {
                    "phase": "calling",
                    "bid_source": bid_source,
                    "hand_count": len(my_hand),
                    "bid_score": bid_score,
                    "bid_thresholds": {"one": one, "two": two, "three": three},
                },
            }

        if phase != "playing":
            return {
                "action": "pass",
                "debug": {"phase": phase, "reason": "non_playing_phase"},
            }

        if payload.get("is_my_turn") is False:
            return {
                "action": "pass",
                "debug": {"phase": "playing", "reason": "not_my_turn"},
            }

        my_hand = parse_cards(payload.get("my_hand", []))
        if not my_hand:
            return {
                "action": "pass",
                "debug": {"phase": "playing", "reason": "empty_my_hand"},
            }
        landlord_bottom_cards = parse_landlord_bottom_cards(payload)

        my_position = infer_my_position(payload, my_hand)
        if my_position not in POSITION_SET:
            my_position = "landlord_up"

        history = normalize_played_history(payload, my_position)

        last_played = parse_cards(payload.get("last_played", []))
        last_played_by = map_player_label_to_position(payload.get("last_played_by"), my_position)

        # Frontend invariant: when only "play" is visible on my turn, this is a
        # new trick and there is no rival constraint to follow.
        # Do not backfill from history in this case, or backend may keep passing.
        buttons = payload.get("buttons", [])
        has_buttons = isinstance(buttons, list)
        only_play_button = has_buttons and ("play" in buttons) and ("pass" not in buttons) and ("yaobuqi" not in buttons)
        is_my_turn = bool(payload.get("is_my_turn")) or str(payload.get("turn_indicator", "")).strip().lower() == "my_turn"
        force_new_trick = is_my_turn and only_play_button
        if force_new_trick:
            last_played = []
            last_played_by = my_position

        if last_played and (not is_valid_move(last_played)):
            last_played = []
            last_played_by = None

        if not last_played and not force_new_trick:
            for item in reversed(history):
                if item["cards"]:
                    last_played = item["cards"]
                    last_played_by = item["position"]
                    break

        rival_move = []
        if last_played and last_played_by != my_position:
            rival_move = sorted(last_played)

        legal_actions = generate_legal_actions(my_hand, rival_move)
        non_pass_actions = [a for a in legal_actions if a]

        played_cards_by_pos = {pos: [] for pos in POSITION_SET}
        action_seq: List[List[int]] = []
        bomb_num = 0
        last_pid = my_position
        last_move_dict = {pos: [] for pos in POSITION_SET}

        for item in history:
            cards = item["cards"]
            action_seq.append(cards)
            pos = item["position"]
            if pos in POSITION_SET:
                played_cards_by_pos[pos].extend(cards)
                last_move_dict[pos] = cards
                if cards:
                    last_pid = pos
            if cards and is_bomb(cards):
                bomb_num += 1

        num_cards_left = estimate_num_cards_left(my_position, my_hand, played_cards_by_pos)
        other_hand_cards = estimate_other_hand_cards(my_hand, history)
        all_handcards = build_all_handcards_estimate(
            my_position, my_hand, other_hand_cards, num_cards_left
        )

        infoset = InfoSet(my_position)
        infoset.player_position = my_position
        infoset.player_hand_cards = sorted(my_hand)
        infoset.num_cards_left_dict = num_cards_left
        infoset.three_landlord_cards = landlord_bottom_cards
        infoset.card_play_action_seq = action_seq
        infoset.other_hand_cards = other_hand_cards
        infoset.legal_actions = legal_actions
        infoset.last_move = sorted(last_played)
        infoset.last_two_moves = (action_seq[-2:] if len(action_seq) >= 2 else ([[]] + action_seq))[-2:]
        infoset.last_move_dict = last_move_dict
        infoset.played_cards = played_cards_by_pos
        infoset.all_handcards = all_handcards
        infoset.last_pid = last_pid
        infoset.bomb_num = bomb_num

        action: List[int]
        try:
            agent = get_agent(my_position)
            action = sorted(agent.act(infoset))
            if action not in legal_actions:
                raise RuntimeError(
                    "model returned illegal action: "
                    f"action={to_front_cards(action)} "
                    f"legal={len(legal_actions)} "
                    f"non_pass={len(non_pass_actions)}"
                )
        except Exception as exc:
            raise RuntimeError(f"model inference failed: {exc}") from exc

        # Landlord-specific safety net: if model yields pass while a beat exists,
        # prefer a minimal legal non-pass to avoid persistent no-op loops.
        landlord_forced_non_pass = False
        if (not action) and rival_move and my_position == "landlord" and non_pass_actions:
            action = choose_simple_action(non_pass_actions)
            landlord_forced_non_pass = bool(action)

        # New trick cannot be a pass; enforce a legal non-pass fallback.
        if force_new_trick and not action and non_pass_actions:
            action = choose_simple_action(non_pass_actions)

        debug_info = {
            "phase": "playing",
            "my_position": my_position,
            "my_position_id": POSITION_NAME_TO_ID.get(my_position),
            "last_played": to_front_cards(sorted(last_played)),
            "last_played_by": last_played_by,
            "rival_move": to_front_cards(sorted(rival_move)),
            "force_new_trick": force_new_trick,
            "history_len": len(history),
            "legal_actions": len(legal_actions),
            "non_pass_actions": len(non_pass_actions),
            "bottom_cards": to_front_cards(sorted(landlord_bottom_cards)),
            "landlord_forced_non_pass": landlord_forced_non_pass,
        }

        if not action:
            return {
                "action": "pass",
                "debug": {
                    **debug_info,
                    "reason": "empty_action",
                },
            }

        return {
            "action": "play",
            "cards": to_front_cards(action),
            "debug": {
                **debug_info,
                "reason": "model_or_fallback_action",
            },
        }


class Handler(BaseHTTPRequestHandler):
    """HTTP handler exposing /health and /decide endpoints."""

    service = PerfectDouDecisionService()

    def _send_json(self, status: int, payload: Dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/decide":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(content_length) if content_length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("payload must be an object")
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"invalid json: {exc}"})
            return

        try:
            decision = self.service.decide(payload)
            self._send_json(HTTPStatus.OK, decision)
        except Exception as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"decision failed: {exc}"})

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="PerfectDou backend bridge server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=5000)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"PerfectDou backend listening on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
