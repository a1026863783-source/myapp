"""Template asset inventory and validation helpers."""

from __future__ import annotations

import os
from typing import Dict, List

SUITS = ["spade", "heart", "diamond", "club"]
RANKS = ["3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2"]
CARD_TEMPLATE_MODES = {"rank_only", "legacy_suit"}

REQUIRED_BUTTON_FILES = [
    "btn_play.png",
    "btn_pass.png",
    "btn_yaobuqi.png",
    "btn_no_double.png",
    "btn_double.png",
    "btn_super_double.png",
    "btn_call_landlord.png",
    "btn_no_call.png",
    "btn_rob_landlord.png",
    "btn_no_rob.png",
]
OPTIONAL_BUTTON_FILES = [
    "btn_game_over.png",
    "btn_continue_game.png",
    "btn_start_game.png",
]


def expected_card_files(card_template_mode: str = "rank_only") -> List[str]:
    """Return expected card template file names for the selected mode."""
    if card_template_mode not in CARD_TEMPLATE_MODES:
        raise ValueError(f"Unsupported card_template_mode: {card_template_mode}")

    if card_template_mode == "legacy_suit":
        files = [f"{suit}_{rank}.png" for suit in SUITS for rank in RANKS]
    else:
        files = [f"{rank}.png" for rank in RANKS]

    files.append("joker_small.png")
    files.append("joker_big.png")
    return files


def _existing_pngs(path: str) -> List[str]:
    if not os.path.isdir(path):
        return []
    return sorted(name for name in os.listdir(path) if name.lower().endswith(".png"))


def collect_template_status(
    anchor_template_path: str,
    card_template_mode: str = "rank_only",
) -> Dict[str, object]:
    """Collect template presence/missing status across cards/buttons/anchor."""
    if card_template_mode not in CARD_TEMPLATE_MODES:
        raise ValueError(f"Unsupported card_template_mode: {card_template_mode}")

    cards_dir = os.path.join("templates", "cards")
    buttons_dir = os.path.join("templates", "buttons")

    expected_cards = sorted(expected_card_files(card_template_mode))
    existing_cards = _existing_pngs(cards_dir)
    missing_cards = [f for f in expected_cards if f not in existing_cards]

    existing_buttons = _existing_pngs(buttons_dir)
    missing_required_buttons = [f for f in REQUIRED_BUTTON_FILES if f not in existing_buttons]
    missing_optional_buttons = [f for f in OPTIONAL_BUTTON_FILES if f not in existing_buttons]

    anchor_exists = os.path.exists(anchor_template_path)

    return {
        "cards": {
            "dir": cards_dir,
            "mode": card_template_mode,
            "expected": expected_cards,
            "existing": existing_cards,
            "missing": missing_cards,
        },
        "buttons": {
            "dir": buttons_dir,
            "required": REQUIRED_BUTTON_FILES,
            "optional": OPTIONAL_BUTTON_FILES,
            "existing": existing_buttons,
            "missing_required": missing_required_buttons,
            "missing_optional": missing_optional_buttons,
        },
        "anchor": {
            "path": anchor_template_path,
            "exists": anchor_exists,
        },
    }


def all_required_templates_ready(status: Dict[str, object]) -> bool:
    """Whether all required template assets are available."""
    cards = status["cards"]
    buttons = status["buttons"]
    anchor = status["anchor"]
    return (
        len(cards["missing"]) == 0
        and len(buttons["missing_required"]) == 0
        and bool(anchor["exists"])
    )


def format_status_report(status: Dict[str, object]) -> str:
    """Format status in concise, human-readable text."""
    cards = status["cards"]
    buttons = status["buttons"]
    anchor = status["anchor"]

    lines = [
        "Template Asset Status",
        f"- Card template mode: {cards['mode']}",
        f"- Cards: {len(cards['existing'])}/{len(cards['expected'])} present",
        f"- Required buttons: {len(buttons['required']) - len(buttons['missing_required'])}/{len(buttons['required'])} present",
        f"- Optional buttons: {len(buttons['optional']) - len(buttons['missing_optional'])}/{len(buttons['optional'])} present",
        f"- Anchor: {'present' if anchor['exists'] else 'missing'} ({anchor['path']})",
    ]

    if cards["missing"]:
        preview = ", ".join(cards["missing"][:8])
        suffix = " ..." if len(cards["missing"]) > 8 else ""
        lines.append(f"- Missing cards ({len(cards['missing'])}): {preview}{suffix}")

    if buttons["missing_required"]:
        lines.append(
            "- Missing required buttons ({}): {}".format(
                len(buttons["missing_required"]),
                ", ".join(buttons["missing_required"]),
            )
        )

    if buttons["missing_optional"]:
        lines.append(
            "- Missing optional buttons ({}): {}".format(
                len(buttons["missing_optional"]),
                ", ".join(buttons["missing_optional"]),
            )
        )

    return "\n".join(lines)


def render_capture_checklist(card_template_mode: str = "rank_only") -> str:
    """Return a markdown checklist for collecting templates."""
    if card_template_mode not in CARD_TEMPLATE_MODES:
        raise ValueError(f"Unsupported card_template_mode: {card_template_mode}")

    lines = [
        "# Template Capture Checklist",
        "",
        "## Cards (templates/cards)",
        f"- Mode: `{card_template_mode}`",
    ]

    for name in expected_card_files(card_template_mode):
        lines.append(f"- [ ] `{name}`")

    lines.append("")
    lines.append("## Buttons (templates/buttons)")
    for name in REQUIRED_BUTTON_FILES:
        lines.append(f"- [ ] `{name}` (required)")
    for name in OPTIONAL_BUTTON_FILES:
        lines.append(f"- [ ] `{name}` (optional)")

    lines.append("")
    lines.append("## Anchor")
    lines.append("- [ ] `templates/anchors/game_logo.png`")
    return "\n".join(lines) + "\n"
