#!/usr/bin/env python3
"""Guide and progress helper for collecting template assets."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.config_loader import load_config
from utils.template_assets import collect_template_status


CARD_CAPTURE_ORDER = [
    "3.png",
    "4.png",
    "5.png",
    "6.png",
    "7.png",
    "8.png",
    "9.png",
    "10.png",
    "J.png",
    "Q.png",
    "K.png",
    "A.png",
    "2.png",
    "joker_small.png",
    "joker_big.png",
]


def _task(
    rel_path: str,
    required: bool,
    category: str,
    hint: str,
) -> Dict[str, object]:
    return {
        "path": rel_path,
        "required": required,
        "category": category,
        "hint": hint,
    }


def build_tasks(status: Dict[str, object]) -> List[Dict[str, object]]:
    """Build missing-template tasks ordered by execution priority."""
    tasks: List[Dict[str, object]] = []

    anchor = status["anchor"]
    if not anchor["exists"]:
        tasks.append(
            _task(
                rel_path=str(anchor["path"]),
                required=True,
                category="anchor",
                hint="截取稳定不变的游戏界面锚点（如logo），避免动态元素。",
            )
        )

    buttons = status["buttons"]
    for name in buttons["missing_required"]:
        tasks.append(
            _task(
                rel_path=f"templates/buttons/{name}",
                required=True,
                category="button",
                hint="按钮需完整裁切，四周保留1-2像素边界，避免阴影和遮挡。",
            )
        )

    cards = status["cards"]
    order_map = {name: idx for idx, name in enumerate(CARD_CAPTURE_ORDER)}
    sorted_missing_cards = sorted(cards["missing"], key=lambda n: order_map.get(n, 10_000))
    for name in sorted_missing_cards:
        tasks.append(
            _task(
                rel_path=f"templates/cards/{name}",
                required=True,
                category="card",
                hint="同一批牌模板尽量来自同一缩放比例与同一皮肤主题。",
            )
        )

    for name in buttons["missing_optional"]:
        tasks.append(
            _task(
                rel_path=f"templates/buttons/{name}",
                required=False,
                category="button_optional",
                hint="可选按钮，后续补齐即可。",
            )
        )

    return tasks


def print_tasks(tasks: List[Dict[str, object]], root: Path) -> None:
    """Print current task list in readable order."""
    if not tasks:
        print("All template assets are complete.")
        return

    print("Missing template tasks:")
    for idx, t in enumerate(tasks, start=1):
        req = "required" if t["required"] else "optional"
        rel = str(t["path"])
        abs_path = root / rel
        print(f"{idx:02d}. [{req}] {rel}")
        print(f"    save-to: {abs_path}")
        print(f"    hint: {t['hint']}")


def load_status(config_path: Path, card_template_mode_override: str) -> Dict[str, object]:
    config = load_config(str(config_path))
    recog_cfg = config.get("recognition", {})
    anchor_path = str(recog_cfg.get("anchor_template", "templates/anchors/game_logo.png"))
    card_mode = card_template_mode_override or str(recog_cfg.get("card_template_mode", "rank_only"))
    return collect_template_status(anchor_template_path=anchor_path, card_template_mode=card_mode)


def main() -> int:
    parser = argparse.ArgumentParser(description="Template capture assistant")
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument(
        "--card-template-mode",
        choices=["rank_only", "legacy_suit"],
        default="",
        help="Override card_template_mode from config",
    )
    parser.add_argument("--next", action="store_true", help="Print next missing target only")
    parser.add_argument("--watch", action="store_true", help="Refresh progress until required items are complete")
    parser.add_argument("--interval", type=float, default=2.0, help="Refresh interval in seconds for --watch")
    parser.add_argument("--strict", action="store_true", help="Exit 1 if required items are still missing")
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = ROOT_DIR / config_path

    while True:
        status = load_status(config_path=config_path, card_template_mode_override=args.card_template_mode)
        tasks = build_tasks(status)

        required_missing = [t for t in tasks if t["required"]]
        if args.next:
            if tasks:
                print(tasks[0]["path"])
            else:
                print("all_done")
        else:
            print_tasks(tasks, ROOT_DIR)
            print(
                "\nProgress: required missing = %d, optional missing = %d"
                % (len(required_missing), len(tasks) - len(required_missing))
            )

        if not args.watch:
            break

        if not required_missing:
            print("Required templates are complete.")
            break

        time.sleep(max(args.interval, 0.2))
        if not args.next:
            print("\n--- refresh ---\n")

    if args.strict and required_missing:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
