"""Entry point for Dou Dizhu automation system."""

from __future__ import annotations

import logging
import sys
import time
from typing import Any, Dict

from core.action_controller import ActionController
from core.ai_interface import AIInterface
from core.recognizer import Recognizer
from core.state_machine import GamePhase, StateMachine
from core.window_manager import WindowManager
from utils.config_loader import load_config
from utils.logger import save_debug_screenshot, setup_logger
from utils.performance import apply_runtime_performance_tuning
from utils.template_assets import (
    all_required_templates_ready,
    collect_template_status,
    format_status_report,
)


class MainController:
    """Main orchestrator that wires all modules together."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config = config
        self.logger = logging.getLogger(__name__)

        self.window_mgr = WindowManager(config)
        self.recognizer = Recognizer(self.window_mgr, config)
        self.state_machine = StateMachine()
        ai_cfg = config["ai_backend"]
        self.ai_interface = AIInterface(
            ai_cfg["endpoint"],
            ai_cfg["timeout"],
            max_retries=ai_cfg.get("max_retries", 2),
            backoff_initial=ai_cfg.get("retry_backoff_initial", 0.3),
            backoff_multiplier=ai_cfg.get("retry_backoff_multiplier", 2.0),
            backoff_max=ai_cfg.get("retry_backoff_max", 2.0),
            backoff_jitter=ai_cfg.get("retry_backoff_jitter", 0.0),
            retry_status_codes=ai_cfg.get("retry_status_codes", [408, 429, 500, 502, 503, 504]),
        )
        self.action_controller = ActionController(self.window_mgr, self.recognizer, config)

        self.running = False

    def initialize(self) -> bool:
        """Initialize all runtime components."""
        self.logger.info("=" * 50)
        self.logger.info("斗地主自动化系统启动")
        self.logger.info("=" * 50)

        if not self._check_template_assets():
            return False

        self.logger.info("步骤1: 查找游戏窗口...")
        if not self.window_mgr.find_window():
            self.logger.error("初始化失败：未找到游戏窗口")
            return False

        self.logger.info("步骤2: 启动窗口监控...")
        self.window_mgr.start_monitoring()

        self.logger.info("步骤3: 初始校准...")
        screenshot = self.window_mgr.capture_window()
        if not self.recognizer.calibrate(screenshot):
            self.logger.error("初始化失败：校准失败")
            return False

        self.logger.info("初始化完成")
        return True

    def run(self) -> None:
        """Run the continuous perception-decision-action loop."""
        self.running = True
        self.logger.info("开始游戏循环...")

        while self.running:
            try:
                recognized_data = self.recognizer.get_current_state()

                if self.config["logging"].get("save_screenshots", False):
                    save_debug_screenshot(
                        recognized_data["screenshot"],
                        "loop_state",
                        self.config["logging"].get("screenshot_dir", "logs/debug_screenshots"),
                    )

                self.state_machine.update_state(recognized_data)

                if not self.state_machine.should_take_action():
                    time.sleep(0.5)
                    continue

                game_context = self.state_machine.get_game_context()
                self.logger.info("当前阶段: %s", game_context["phase"])
                self.logger.info("我的手牌: %s", game_context["my_hand"])

                self.logger.info("请求AI决策...")
                try:
                    decision = self.ai_interface.decide(game_context)
                    self.logger.info("AI决策: %s", decision)
                except Exception as exc:
                    self.logger.error("AI决策失败: %s", exc)
                    time.sleep(1)
                    continue

                success = self._execute_decision(decision)
                if success:
                    self.logger.info("操作执行成功")
                else:
                    self.logger.warning("操作执行失败")

                time.sleep(1)
            except KeyboardInterrupt:
                self.logger.info("用户中断")
                break
            except Exception as exc:
                self.logger.error("主循环错误: %s", exc, exc_info=True)
                time.sleep(1)

        self.cleanup()

    def _execute_decision(self, decision: Dict[str, Any]) -> bool:
        """Dispatch backend action to controller."""
        action = decision.get("action")

        if action == "play":
            return self.action_controller.play_cards(decision.get("cards", []))
        if action == "pass":
            if self.state_machine.get_current_phase() == GamePhase.CALLING:
                return self.action_controller.call_landlord(False)
            return self.action_controller.pass_turn()
        if action == "call":
            return self.action_controller.call_landlord(
                decision.get("value", False),
                bid_level=decision.get("bid_level"),
            )

        self.logger.error("未知的操作类型: %s", action)
        return False

    def cleanup(self) -> None:
        """Release runtime resources."""
        self.logger.info("清理资源...")
        self.running = False
        self.window_mgr.stop_monitoring()
        self.logger.info("系统已停止")

    def _check_template_assets(self) -> bool:
        """Report template availability and enforce strict mode if configured."""
        recog_cfg = self.config.get("recognition", {})
        anchor_path = recog_cfg.get("anchor_template", "templates/anchors/game_logo.png")
        card_template_mode = recog_cfg.get("card_template_mode", "rank_only")
        require_full = bool(recog_cfg.get("require_full_templates", False))

        status = collect_template_status(anchor_path, card_template_mode)
        self.logger.info("\n%s", format_status_report(status))

        if require_full and not all_required_templates_ready(status):
            self.logger.error("初始化失败：模板不完整，且 require_full_templates=true")
            return False

        if not all_required_templates_ready(status):
            self.logger.warning("模板尚未采集完整，识别准确率会受影响")

        return True


def main() -> None:
    """Program entry."""
    config = load_config("config.json")
    logger = setup_logger(config["logging"])
    apply_runtime_performance_tuning(config, logger)

    try:
        controller = MainController(config)
        if not controller.initialize():
            logger.error("初始化失败，程序退出")
            sys.exit(1)
        controller.run()
    except Exception as exc:
        logger.error("程序异常: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
