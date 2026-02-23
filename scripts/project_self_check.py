#!/usr/bin/env python3
"""Project readiness checker for the Dou Dizhu automation stack."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple
from urllib import error as url_error
from urllib import request as url_request


ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils.config_loader import load_config
from utils.template_assets import all_required_templates_ready, collect_template_status, format_status_report


def run_unit_tests() -> Tuple[bool, str]:
    """Run unittest suite and return (ok, combined_output)."""
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-q"]
    proc = subprocess.run(
        cmd,
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


def _http_json(
    method: str,
    url: str,
    payload: Dict | None = None,
    timeout: float = 2.0,
) -> Dict:
    """Send HTTP request and parse response JSON."""
    data = None
    headers: Dict[str, str] = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = url_request.Request(url, data=data, headers=headers, method=method.upper())
    with url_request.urlopen(req, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    return json.loads(body or "{}")


def run_backend_smoke(base_url: str, timeout: float) -> Tuple[bool, List[str], List[str]]:
    """Run lightweight backend smoke checks against /health and /decide."""
    info: List[str] = []
    errors: List[str] = []

    base = base_url.rstrip("/")
    health_url = f"{base}/health"
    decide_url = f"{base}/decide"

    try:
        health = _http_json("GET", health_url, timeout=timeout)
        info.append(f"GET /health -> {health}")
        if health.get("status") != "ok":
            errors.append("health status is not ok")
    except (url_error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"GET /health failed: {exc}")
        return False, info, errors

    calling_payload = {
        "phase": "calling",
        "my_hand": ["大王", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3", "3", "4", "5"],
        "is_my_turn": True,
    }
    try:
        calling_resp = _http_json("POST", decide_url, payload=calling_payload, timeout=timeout)
        info.append(f"POST /decide (calling) -> {calling_resp}")
        action = calling_resp.get("action")
        if action not in {"call", "pass"}:
            errors.append("calling response action must be call/pass")
        if action == "call" and not isinstance(calling_resp.get("value"), bool):
            errors.append("calling response 'value' must be bool when action=call")
        if action == "call":
            level = calling_resp.get("bid_level")
            if isinstance(level, bool) or not isinstance(level, int) or level < 0 or level > 3:
                errors.append("calling response 'bid_level' must be int in [0,3] when action=call")
    except (url_error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"POST /decide calling failed: {exc}")

    playing_payload = {
        "phase": "playing",
        "my_position": "landlord",
        "my_hand": ["3", "3", "4", "4", "5", "5", "6", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "小王", "大王"],
        "played_history": [{"player": "left", "cards": ["7"]}],
        "last_played": ["7"],
        "is_my_turn": True,
    }
    try:
        playing_resp = _http_json("POST", decide_url, payload=playing_payload, timeout=timeout)
        info.append(f"POST /decide (playing) -> {playing_resp}")
        if playing_resp.get("action") not in {"play", "pass"}:
            errors.append("playing response action must be play/pass")
        if playing_resp.get("action") == "play":
            cards = playing_resp.get("cards")
            if not isinstance(cards, list):
                errors.append("playing response cards must be list when action=play")
    except (url_error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"POST /decide playing failed: {exc}")

    return len(errors) == 0, info, errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check project readiness")
    parser.add_argument("--config", default="config.json", help="Config file path")
    parser.add_argument("--skip-tests", action="store_true", help="Skip unittest checks")
    parser.add_argument(
        "--smoke-base-url",
        default="",
        help="Run backend smoke checks against this base URL (example: http://127.0.0.1:5000)",
    )
    parser.add_argument("--smoke-timeout", type=float, default=2.0, help="HTTP timeout for smoke checks")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when blockers are found")
    args = parser.parse_args()

    blockers: List[str] = []
    warnings: List[str] = []

    config = load_config(str(ROOT_DIR / args.config if not Path(args.config).is_absolute() else args.config))
    recog_cfg = config.get("recognition", {})
    anchor_path = str(recog_cfg.get("anchor_template", "templates/anchors/game_logo.png"))
    card_mode = str(recog_cfg.get("card_template_mode", "rank_only"))

    status = collect_template_status(anchor_path, card_mode)
    print("== Template Assets ==")
    print(format_status_report(status))
    print()

    if not all_required_templates_ready(status):
        blockers.append("模板资源未收集完整（cards/buttons/anchor 至少有一项缺失）")

    print("== Runtime Commands ==")
    py3 = shutil.which("python3")
    py37 = shutil.which("python3.7")
    print(f"- python3: {'ok' if py3 else 'missing'} ({py3 or '-'})")
    print(f"- python3.7: {'ok' if py37 else 'missing'} ({py37 or '-'})")
    print()

    if not py3:
        blockers.append("缺少 python3")
    if not py37:
        blockers.append("缺少 python3.7（PerfectDou 主后端需要）")

    if not args.skip_tests:
        print("== Unit Tests ==")
        tests_ok, tests_output = run_unit_tests()
        print("status:", "ok" if tests_ok else "failed")
        if tests_output:
            print(tests_output)
        print()
        if not tests_ok:
            blockers.append("单元测试未通过")
    else:
        warnings.append("已跳过单元测试")

    if args.smoke_base_url:
        print("== Backend Smoke ==")
        smoke_ok, smoke_info, smoke_errors = run_backend_smoke(args.smoke_base_url, args.smoke_timeout)
        for line in smoke_info:
            print("-", line)
        if smoke_errors:
            print("errors:")
            for err in smoke_errors:
                print("-", err)
        print("status:", "ok" if smoke_ok else "failed")
        print()
        if not smoke_ok:
            blockers.append("后端冒烟检查失败")

    print("== Summary ==")
    if blockers:
        print("blockers:")
        for item in blockers:
            print(f"- {item}")
    else:
        print("blockers: none")

    if warnings:
        print("warnings:")
        for item in warnings:
            print(f"- {item}")

    if blockers:
        print("\nnext:")
        print("- 1) 完成模板采集并保存到 templates/")
        print("- 2) 在 Windows 前端环境完成真机联调")
        print("- 3) 运行本脚本 + 后端冒烟，确认全部通过")

    if args.strict and blockers:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
